#include <Arduino.h>
#include <stdint.h>
#include <stdlib.h>

// ==========================================================================
// ELECTRIC BRAKE CONTROLLER: live brake control from the Jetson GUI
// Arduino Mega 2560, 2x BTS7960, 2x incremental encoder, 2x limit switch
// ==========================================================================
// Same hardware, pins, direction flags, motor controller, homing and safety
// logic as the angle test sketch. What changed: nothing blocks any more, so the
// GUI can send a new brake angle at any moment (about 10 times a second) and
// the Arduino follows it while still watching the switches and the serial port.
//
// MODES
//   IDLE    motors off (both BTS7960 inputs 0 = motor short-braked)
//   HOMING  driving to the limit switches (H / H1 / H2), then to SAFE_SPOT_DEG
//   MOVE    a manual move (G / D / A) or the move after homing; back to IDLE when done
//   BRAKE   live brake control: follows T<deg> from the GUI and holds that angle
//
// SERIAL PROTOCOL (115200 baud, one command per line ending in "\n")
//   To the Arduino (from the GUI, or typed in the Serial Monitor):
//     E1          enable live brake control (both motors must be homed)
//     E0          disable it: the brake goes back to RELEASE_ANGLE_DEG, then IDLE
//     T<deg>      brake angle to hold, BRAKE mode only (e.g. T45.0)
//     K           keep-alive in BRAKE mode when there is no new T
//     X           stop both motors now (also leaves BRAKE mode)
//     H / H1 / H2         home both / motor 1 / motor 2           (not in BRAKE mode)
//     G<deg> D<deg> A<deg> go to angle / jog + / jog - (default 5)   (not in BRAKE mode)
//     Z           set both angles to 0 (clears "homed")             (not in BRAKE mode)
//     P / ?       readable status / help
//   From the Arduino (read by the GUI):
//     S,<mode>,<a1>,<a2>,<target>,<pwm1>,<pwm2>,<limits>,<homed>,<rehoming>   every STATUS_INTERVAL_MS
//         mode = I / H / M / B, angles in deg, pwm -255..255 (+ = pull),
//         limits and homed are bit masks (bit 0 = M1, bit 1 = M2), rehoming = 1 while
//         re-zeroing after a brake
//     E,<EVENT>[,<detail>]   READY, AUTO_HOME, AUTO_HOME_CANCELLED, HOMING, HOME_SWITCH, HOMED,
//         HOMING_FAILED, BRAKE_ON, BRAKE_OFF, COMMS_TIMEOUT, REHOME, REHOMED, REHOME_FAILED,
//         LIMIT_TRIP, ZEROED, OVERTRAVEL, STALL, MOVE_DONE, STOPPED, ZERO, ERR
//     Any other line (help, P output) is for people and is ignored by the GUI.
//
// HOMING (see section 4-R)
//   * At start: both motors home by themselves AUTO_HOME_DELAY_MS after power-on / reset.
//   * After every brake: once the brake is let go, the arm returns to the release angle,
//     touches the limit switch to re-zero, and returns to the release angle. A new brake
//     cancels this immediately.
//
// SAFETY
//   * Apart from the automatic homing at start, nothing moves by itself, and live braking
//     only runs after E1.
//   * BRAKE mode: if no T or K arrives for COMMS_TIMEOUT_MS (GUI closed, cable
//     pulled, ESP32 #1 data lost, ...) the brake is released and BRAKE mode ends.
//   * A limit switch pressed or an over-travel during any move stops both motors
//     and ends BRAKE mode.
//   * The mechanical hand brake works independently of all of this.
//   * Opening the USB port resets the Mega: homing is lost and E,READY is sent.
//
// Wiring summary (unchanged)
//   Motor 1 driver: RPWM -> D2, LPWM -> D3   (Timer3)
//   Motor 2 driver: RPWM -> D6, LPWM -> D7   (Timer4)
//   Encoder 1: A -> D18, B -> D19
//   Encoder 2: A -> D20, B -> D21            (D20/D21 are also the I2C pins)
//   Limit switch 1: D22 <-> GND, limit switch 2: D23 <-> GND
//   * R_EN and L_EN of BOTH BTS7960 must be tied HIGH.
//   * Mega GND, drivers, encoders, switches and the motor supply share one GND.
//   The encoder ISRs read PIND directly: only the exact pins above work.
//   Do NOT use D4 or D13 for PWM (Timer0, which millis() depends on).
// ==========================================================================

// ==========================================
// 1. PIN DEFINITIONS
// ==========================================

#define M1_RPWM  2    // Timer3 (OC3B)
#define M1_LPWM  3    // Timer3 (OC3C)
#define M2_RPWM  6    // Timer4 (OC4A)
#define M2_LPWM  7    // Timer4 (OC4B)

#define ENC1_PIN_A  18   // INT3 / PD3
#define ENC1_PIN_B  19   // INT2 / PD2
#define ENC2_PIN_A  20   // INT1 / PD1
#define ENC2_PIN_B  21   // INT0 / PD0

#define LIMIT1_PIN  22   // limit switch, motor 1 (INPUT_PULLUP)
#define LIMIT2_PIN  23   // limit switch, motor 2 (INPUT_PULLUP)

// Level the pin has when the switch is pressed (NO switch to GND = LOW, NC switch = HIGH)
const uint8_t LIMIT_ACTIVE_LEVEL = LOW;

// PWM frequency for Timer3 and Timer4: 0x01 = 31.4 kHz, 0x02 = 3.9 kHz, 0x03 = 490 Hz
const uint8_t PWM_PRESCALE_BITS = 0x02;

// ==========================================
// 2. PER-MOTOR DIRECTION FLAGS
// ==========================================
// A POSITIVE command must PULL and the encoder angle must INCREASE.
// Motor 1 pulls clockwise, motor 2 anticlockwise, so motor 2 is flipped.
const int8_t MOTOR_DIR[2] = {+1, -1};
const int8_t ENC_DIR[2]   = {+1, -1};

// ==========================================
// 3. CALIBRATION
// ==========================================

const float COUNTS_PER_REV = 12000.0;
const float TICKS_PER_DEG  = COUNTS_PER_REV / 360.0;

// ==========================================
// 4. MOTION TUNING (unchanged from the angle test)
// ==========================================

const float KP = 0.15;
const int MIN_PWM = 65;
const int MAX_PWM = 255;
const int TOLERANCE = 15;          // ticks (about 0.45 deg)

const float T_PRED = 0.08;
const float APPROACH_GAIN = 0.12;
const unsigned long SETTLE_MS = 120;

const bool  ACTIVE_BRAKE = true;
const int   BRAKE_PWM = 80;
const unsigned long BRAKE_MAX_MS = 150;
const float BRAKE_VEL_MIN = 150.0;

const float STALL_VEL_MAX = 30.0;
const float STALL_RAMP_PER_S = 120.0;
const float STALL_DECAY_PER_S = 60.0;
const unsigned long STALL_GRACE_MS = 150;

// --- Pulling against the brake load (new) ---
// Near full brake the cable / pad load is highest while the controller asks for the least
// PWM, so the arm used to crawl at under 1 deg/s (the stall boost above only reacts below
// 0.9 deg/s and then holds the arm at about that speed). When PULLING, the boost now reacts
// to a crawl, not just a stall:
//   "too slow" = slower than PULL_CRAWL_VEL, scaled down near the target by
//   PULL_CRAWL_PER_TICK x remaining error, so the last degree is still approached gently.
// The boost reacts after PULL_BOOST_GRACE_MS, rises at PULL_BOOST_RAMP_PER_S, and is kept
// (not reset) while the controller coasts near the target, so the arm does not stop short
// and start again from zero. Releasing (moving toward the switch) is unchanged.
// Precision is unchanged: same TOLERANCE, T_PRED prediction and SETTLE_MS.
const float PULL_CRAWL_VEL = 400.0;          // ticks/s (about 12 deg/s)
const float PULL_CRAWL_PER_TICK = 4.0;       // ticks/s per tick of remaining error
const unsigned long PULL_BOOST_GRACE_MS = 40;
const float PULL_BOOST_RAMP_PER_S = 800.0;

// The controller runs every CONTROL_PERIOD_US (the old sketch ran it with delay(5)),
// so the velocity filter and the tuning above behave exactly as before.
const unsigned long CONTROL_PERIOD_US = 5000;
const unsigned long HOMING_PERIOD_US  = 2000;

// A motor that has not settled this long after it was given a target stops driving
// (jammed / overloaded). It is tried again when the target changes.
const unsigned long STALL_STOP_MS = 8000;

// ==========================================
// 4-H. HOMING SETTINGS (unchanged)
// ==========================================
const float SAFE_SPOT_DEG           = 10.0;
const int   HOMING_PWM              = 90;
const float HOMING_MAX_DEG          = 200.0;
const float HOMING_WRONG_WAY_DEG    = 10.0;
const unsigned long HOMING_NOMOVE_MS = 1500;
const float HOMING_NOMOVE_DEG       = 2.0;
const float HOMING_RELEASE_MAX_DEG  = 30.0;
const unsigned long HOMING_TIMEOUT_MS = 25000;
const uint8_t LIMIT_DEBOUNCE_LOOPS  = 3;

// ==========================================
// 4-L. TRAVEL LIMITS (unchanged)
// ==========================================
const float MIN_ANGLE_DEG = -75.0;
const float MAX_ANGLE_DEG =  68.0;
const float OVERTRAVEL_MARGIN_DEG = 2.0;
const float HOMED_MIN_ANGLE_DEG = 2.0;
const float DEFAULT_JOG_DEG = 5.0;

// ==========================================
// 4-B. LIVE BRAKE CONTROL (new)
// ==========================================
// RELEASE_ANGLE_DEG: where the brake sits when it is not braking (E1, E0, timeout).
//   It must match the "none" angle in the GUI (BRAKE_ANGLE_DEG[0]).
// COMMS_TIMEOUT_MS: in BRAKE mode, release and leave BRAKE mode if the GUI sends
//   nothing (T or K) for this long. The GUI sends a T with every ESP32 #1 sample (~10 Hz).
// RETARGET_DEG: a new T only restarts the controller if it differs by more than this,
//   so repeating the same angle 10 times a second does not disturb the motors.
// HOLD_REENGAGE_DEG: a settled motor that is pulled back further than this (e.g. by
//   the brake cable) is driven back to the target.
const float RELEASE_ANGLE_DEG = SAFE_SPOT_DEG;
const unsigned long COMMS_TIMEOUT_MS = 500;
const unsigned long STATUS_INTERVAL_MS = 100;
const float RETARGET_DEG = 0.3;
const float HOLD_REENGAGE_DEG = 2.0;

// ==========================================
// 4-R. HOMING AT START AND AFTER EVERY BRAKE (new)
// ==========================================
// AUTO_HOME_ON_START: home both motors by itself AUTO_HOME_DELAY_MS after power-on / reset
//   (the GUI opening the USB port also resets the Mega). Any command except P / ? cancels it.
// REHOME_AFTER_BRAKE: in BRAKE mode, every time the brake is let go (a target back near the
//   release angle after one at least REHOME_TRIGGER_DEG above it), the arm first returns to the
//   release angle at normal speed, then creeps onto the limit switch to re-zero, then goes back
//   to the release angle. A new brake command cancels this at once: the old zero stays valid
//   until the switch is actually hit. If brake mode is switched off while braking (E0 or comms
//   timeout), the brake is released first and then a full homing runs.
// REHOME_MAX_DEG: give up if the switch is not found within this much travel from where the
//   creep started (it should be found after about RELEASE_ANGLE_DEG). Braking carries on and
//   E,REHOME_FAILED is reported.
const bool AUTO_HOME_ON_START = true;
const unsigned long AUTO_HOME_DELAY_MS = 2000;
const bool REHOME_AFTER_BRAKE = true;
const float REHOME_TRIGGER_DEG = 3.0;
const float REHOME_MAX_DEG = 25.0;

// ==========================================
// 5. STATE
// ==========================================

const uint8_t HS_IDLE    = 0;
const uint8_t HS_RELEASE = 1;
const uint8_t HS_SEEK    = 2;
const uint8_t HS_FOUND   = 3;
const uint8_t HS_FAILED  = 4;

const uint8_t MODE_IDLE   = 0;
const uint8_t MODE_HOMING = 1;
const uint8_t MODE_MOVE   = 2;
const uint8_t MODE_BRAKE  = 3;

struct Motor {
  uint8_t pinR;
  uint8_t pinL;
  uint8_t limitPin;
  int8_t  motorDir;
  int8_t  encDir;

  volatile long    ticks;
  volatile uint8_t lastEnc;

  int pwm;                      // last command, + = pull

  bool  homed;
  uint8_t homeState;
  uint8_t limitCount;
  long  homeStartTicks;
  unsigned long homeStartMs;

  long  startTicks;
  int   moveDir;
  long  lastTicks;
  unsigned long lastUs;
  float vel;
  bool  settling;
  unsigned long settleStart;
  bool  done;
  bool  stalled;
  unsigned long moveStartMs;
  bool  braking;
  unsigned long brakeStart;
  float stallBoost;
  unsigned long stallStart;
  unsigned long lastBoostMs;
};

Motor motors[2];

uint8_t mode = MODE_IDLE;
uint8_t moveMask = 3;           // motors taking part in the current move / brake mode
uint8_t homeMask = 3;
float targetDeg = 0.0;
long  targetTicks = 0;
unsigned long lastCmdMs = 0;    // last T or K in BRAKE mode
unsigned long homeT0 = 0;
unsigned long lastStepUs = 0;

// Re-homing after a brake (BRAKE mode only)
const uint8_t RH_NONE = 0;      // not re-homing
const uint8_t RH_WAIT = 1;      // brake let go: returning to the release angle
const uint8_t RH_SEEK = 2;      // creeping onto the limit switches to re-zero
uint8_t rehome = RH_NONE;
bool braked = false;            // the last brake target was a real brake (not the release angle)
bool homeAfterMove = false;     // run a full homing once the current MOVE finishes
bool autoHomePending = false;
unsigned long autoHomeAt = 0;

uint8_t limitIgnoreMask = 0;    // switches pressed when a move started (may be left)
uint8_t tripZeroMask = 0;
uint8_t tripCount[2] = {0, 0};
const bool ZERO_ON_LIMIT_TRIP = true;

const long RETARGET_TICKS = (long)(RETARGET_DEG * TICKS_PER_DEG);
const long HOLD_REENGAGE_TICKS = (long)(HOLD_REENGAGE_DEG * TICKS_PER_DEG);

void printHelp();
void stepHoming(struct Motor &m, int idx);
void startHoming(uint8_t mask);

// ==========================================
// 6. EVENTS (machine-readable lines for the GUI)
// ==========================================

void event(const __FlashStringHelper *name) {
  Serial.print(F("E,"));
  Serial.println(name);
}

void event(const __FlashStringHelper *name, int detail) {
  Serial.print(F("E,"));
  Serial.print(name);
  Serial.print(',');
  Serial.println(detail);
}

void event(const __FlashStringHelper *name, const __FlashStringHelper *detail) {
  Serial.print(F("E,"));
  Serial.print(name);
  Serial.print(',');
  Serial.println(detail);
}

// ==========================================
// 7. ENCODER ISRs (unchanged)
// ==========================================

static inline void quadUpdate(Motor &m, uint8_t enc) {
  uint8_t sum = (m.lastEnc << 2) | enc;
  if (sum == 0b1101 || sum == 0b0100 || sum == 0b0010 || sum == 0b1011) {
    m.ticks--;
  } else if (sum == 0b1110 || sum == 0b0111 || sum == 0b0001 || sum == 0b1000) {
    m.ticks++;
  }
  m.lastEnc = enc;
}

void handleEncoder1ISR() {
  uint8_t p = PIND;
  uint8_t enc = (((p >> 3) & 1) << 1) | ((p >> 2) & 1);
  quadUpdate(motors[0], enc);
}

void handleEncoder2ISR() {
  uint8_t p = PIND;
  uint8_t enc = (((p >> 1) & 1) << 1) | (p & 1);
  quadUpdate(motors[1], enc);
}

// ==========================================
// 8. RAW MOTOR CONTROL + SWITCHES (unchanged interlock)
// ==========================================

bool limitPressed(const Motor &m) {
  return digitalRead(m.limitPin) == LIMIT_ACTIVE_LEVEL;
}

void setMotor(Motor &m, int speed) {
  speed = constrain(speed, -255, 255);
  // HARD INTERLOCK: never drive further INTO the limit switch (negative = toward it).
  if (speed < 0 && limitPressed(m)) speed = 0;
  m.pwm = speed;
  int drive = speed * m.motorDir;
  if (drive > 0) {
    analogWrite(m.pinL, 0);
    analogWrite(m.pinR, drive);
  } else if (drive < 0) {
    analogWrite(m.pinR, 0);
    analogWrite(m.pinL, -drive);
  } else {
    analogWrite(m.pinR, 0);
    analogWrite(m.pinL, 0);
  }
}

void stopAll() {
  setMotor(motors[0], 0);
  setMotor(motors[1], 0);
}

uint8_t pressedMask() {
  uint8_t mask = 0;
  if (limitPressed(motors[0])) mask |= 1;
  if (limitPressed(motors[1])) mask |= 2;
  return mask;
}

uint8_t homedMask() {
  return (motors[0].homed ? 1 : 0) | (motors[1].homed ? 2 : 0);
}

bool bothHomed() {
  return motors[0].homed && motors[1].homed;
}

// Returns 0, or the motor number (1 / 2) whose switch was pressed during a move.
// A switch that was pressed when the move started is ignored until it is released
// (new: after that it is watched again, so coming back onto it still trips).
int limitTrip() {
  for (int i = 0; i < 2; i++) {
    uint8_t bit = 1 << i;
    bool pressed = limitPressed(motors[i]);
    if ((limitIgnoreMask & bit) && !pressed) limitIgnoreMask &= ~bit;
    bool hit = pressed && !(limitIgnoreMask & bit);
    if (hit) {
      if (tripCount[i] < 255) tripCount[i]++;
    } else {
      tripCount[i] = 0;
    }
    if (tripCount[i] >= LIMIT_DEBOUNCE_LOOPS) {
      stopAll();
      if (ZERO_ON_LIMIT_TRIP) {
        tripZeroMask = 0;
        for (int k = 0; k < 2; k++) {
          if (limitPressed(motors[k]) && !(limitIgnoreMask & (1 << k))) tripZeroMask |= (1 << k);
        }
        tripZeroMask |= bit;
      }
      tripCount[0] = 0;
      tripCount[1] = 0;
      return i + 1;
    }
  }
  return 0;
}

// ==========================================
// 9. READING THE ENCODERS (unchanged)
// ==========================================

long readTicks(const Motor &m) {
  long t;
  noInterrupts();
  t = m.ticks;
  interrupts();
  return t * m.encDir;
}

float angleDeg(const Motor &m) {
  return (float)readTicks(m) / TICKS_PER_DEG;
}

float averageAngleDeg() {
  return 0.5f * (angleDeg(motors[0]) + angleDeg(motors[1]));
}

void applyTripZero() {
  if (!tripZeroMask) return;
  for (int i = 0; i < 2; i++) {
    if (!(tripZeroMask & (1 << i))) continue;
    noInterrupts();
    motors[i].ticks = 0;
    interrupts();
    motors[i].homed = true;
    event(F("ZEROED"), i + 1);
  }
  tripZeroMask = 0;
  targetDeg = averageAngleDeg();
}

// Returns 0, or the motor number that is past MAX_ANGLE_DEG + margin (both stopped).
int overTravel(uint8_t mask) {
  for (int i = 0; i < 2; i++) {
    if (!(mask & (1 << i))) continue;
    if (angleDeg(motors[i]) > MAX_ANGLE_DEG + OVERTRAVEL_MARGIN_DEG) {
      stopAll();
      return i + 1;
    }
  }
  return 0;
}

// ==========================================
// 10. PER-MOTOR CONTROLLER (unchanged, plus stall / hold bookkeeping)
// ==========================================

void beginMove(Motor &m, long tTicks) {
  m.startTicks = readTicks(m);
  m.moveDir = (tTicks >= m.startTicks) ? 1 : -1;
  m.lastTicks = m.startTicks;
  m.lastUs = micros();
  m.vel = 0.0f;
  m.settling = false;
  m.settleStart = 0;
  m.done = false;
  m.stalled = false;
  m.moveStartMs = millis();
  m.braking = false;
  m.brakeStart = 0;
  m.stallBoost = 0.0f;
  m.stallStart = 0;
  m.lastBoostMs = millis();
}

void stepMotor(Motor &m, long tTicks) {
  if (m.done) {
    setMotor(m, 0);
    return;
  }

  long currentTicks = readTicks(m);

  unsigned long nowUs = micros();
  float dt = (nowUs - m.lastUs) / 1000000.0f;
  if (dt >= 0.001f) {
    float v = (float)(currentTicks - m.lastTicks) / dt;
    m.vel = 0.6f * m.vel + 0.4f * v;
    m.lastTicks = currentTicks;
    m.lastUs = nowUs;
  }

  long error = tTicks - currentTicks;

  if (labs(error) <= TOLERANCE) {
    setMotor(m, 0);
    m.braking = false;
    m.stallBoost = 0.0f;
    m.stallStart = 0;
    m.lastBoostMs = millis();
    if (!m.settling) {
      m.settling = true;
      m.settleStart = millis();
    }
    if (millis() - m.settleStart >= SETTLE_MS) m.done = true;
  } else {
    m.settling = false;

    float predictedError = (float)error - m.vel * T_PRED;
    bool crossing = (predictedError * (float)error <= 0.0f);
    bool pulling = (error > 0);      // driving toward more brake, against the load

    if (crossing) {
      bool towardTarget = (m.vel * (float)error) > 0.0f;
      if (ACTIVE_BRAKE && towardTarget && fabsf(m.vel) > BRAKE_VEL_MIN) {
        if (!m.braking) { m.braking = true; m.brakeStart = millis(); }
        if (millis() - m.brakeStart < BRAKE_MAX_MS) {
          setMotor(m, m.vel > 0 ? -BRAKE_PWM : BRAKE_PWM);
        } else {
          setMotor(m, 0);
        }
      } else {
        setMotor(m, 0);
      }
      // Releasing: the boost has done its job. Pulling: keep it, the load is still there
      // and would otherwise stop the arm short of the target.
      if (!pulling) m.stallBoost = 0.0f;
      m.stallStart = 0;
      m.lastBoostMs = millis();
    } else {
      m.braking = false;
      float cap = MIN_PWM + APPROACH_GAIN * (float)labs(error);
      if (cap > MAX_PWM) cap = MAX_PWM;

      float mag = KP * fabsf(predictedError);
      if (mag < MIN_PWM) mag = MIN_PWM;
      if (mag > cap) mag = cap;

      unsigned long nowMs = millis();
      float bdt = (nowMs - m.lastBoostMs) / 1000.0f;
      m.lastBoostMs = nowMs;
      if (bdt > 0.05f) bdt = 0.05f;
      // Pulling: "too slow" is a crawl (scaled down near the target); releasing: a stall
      float slowVel = STALL_VEL_MAX;
      unsigned long grace = STALL_GRACE_MS;
      float ramp = STALL_RAMP_PER_S;
      if (pulling) {
        slowVel = PULL_CRAWL_PER_TICK * (float)labs(error);
        if (slowVel > PULL_CRAWL_VEL) slowVel = PULL_CRAWL_VEL;
        if (slowVel < STALL_VEL_MAX) slowVel = STALL_VEL_MAX;
        grace = PULL_BOOST_GRACE_MS;
        ramp = PULL_BOOST_RAMP_PER_S;
      }
      if (fabsf(m.vel) < slowVel) {
        if (m.stallStart == 0) m.stallStart = nowMs;
        if (nowMs - m.stallStart > grace) m.stallBoost += ramp * bdt;
      } else {
        m.stallStart = 0;
        m.stallBoost -= STALL_DECAY_PER_S * bdt;
        if (m.stallBoost < 0.0f) m.stallBoost = 0.0f;
      }
      mag += m.stallBoost;
      if (mag > MAX_PWM) mag = MAX_PWM;

      setMotor(m, error > 0 ? (int)mag : -(int)mag);
    }
  }
}

// ==========================================
// 11. TARGETS AND TRACKING (new: replaces the blocking rotateToAngle)
// ==========================================

// Sets the angle the selected motors drive to and hold. With force = false (used
// by T) a target within RETARGET_DEG of the current one is ignored.
void setTarget(float deg, uint8_t mask, bool force) {
  float lo = bothHomed() ? HOMED_MIN_ANGLE_DEG : MIN_ANGLE_DEG;
  if (deg < lo) deg = lo;
  if (deg > MAX_ANGLE_DEG) deg = MAX_ANGLE_DEG;
  long t = (long)(deg * TICKS_PER_DEG + (deg >= 0 ? 0.5f : -0.5f));
  if (!force && mask == moveMask && labs(t - targetTicks) <= RETARGET_TICKS) return;

  targetDeg = deg;
  targetTicks = t;
  moveMask = mask;
  // Switches pressed right now may be left (e.g. just homed); all others are watched.
  limitIgnoreMask |= pressedMask();
  tripCount[0] = 0;
  tripCount[1] = 0;
  for (int i = 0; i < 2; i++) {
    if (mask & (1 << i)) {
      beginMove(motors[i], t);
    } else {
      setMotor(motors[i], 0);
      motors[i].done = true;
      motors[i].stalled = false;
    }
  }
}

// Stops a re-home in progress (the zero is only changed when the switch is actually hit).
void cancelRehome() {
  if (rehome == RH_SEEK) {
    for (int i = 0; i < 2; i++) motors[i].homeState = HS_IDLE;
  }
  rehome = RH_NONE;
}

void enableBrake() {
  if (mode == MODE_HOMING) { event(F("ERR"), F("homing in progress")); return; }
  if (!bothHomed()) { event(F("ERR"), F("home both motors first (H)")); return; }
  mode = MODE_BRAKE;
  lastCmdMs = millis();
  braked = false;
  homeAfterMove = false;
  cancelRehome();
  setTarget(RELEASE_ANGLE_DEG, 3, true);
  event(F("BRAKE_ON"));
}

// Leaves BRAKE mode: the brake returns to RELEASE_ANGLE_DEG, then the motors go idle.
// If it was braking (or re-homing), a full homing follows the release.
void disableBrake(const __FlashStringHelper *why) {
  if (mode != MODE_BRAKE) return;
  event(F("BRAKE_OFF"), why);
  bool wasBraking = braked || rehome != RH_NONE;
  cancelRehome();
  braked = false;
  if (bothHomed()) {
    mode = MODE_MOVE;
    homeAfterMove = REHOME_AFTER_BRAKE && wasBraking;
    setTarget(RELEASE_ANGLE_DEG, 3, true);
  } else {
    stopAll();
    mode = MODE_IDLE;
  }
}

// A brake angle from the GUI (T command). Decides between braking, letting go and re-homing.
void brakeTarget(float deg) {
  if (deg >= RELEASE_ANGLE_DEG + REHOME_TRIGGER_DEG) {
    // Braking: always wins. A re-home in progress is dropped and the controller restarted.
    if (rehome != RH_NONE) {
      cancelRehome();
      setTarget(deg, 3, true);
    } else {
      setTarget(deg, 3, false);
    }
    braked = true;
    return;
  }
  // Release angle (or close to it)
  if (braked && REHOME_AFTER_BRAKE) {
    braked = false;
    rehome = RH_WAIT;
    event(F("REHOME"), F("brake let go"));
    setTarget(deg, 3, true);
    return;
  }
  braked = false;
  if (rehome == RH_SEEK) return;          // creeping onto the switch: the repeated release angle is ignored
  setTarget(deg, 3, false);
}

void startRehomeSeek() {
  unsigned long now = millis();
  for (int i = 0; i < 2; i++) {
    Motor &m = motors[i];
    m.limitCount = 0;
    m.homeStartTicks = readTicks(m);
    m.homeStartMs = now;
    m.homeState = HS_SEEK;
  }
  rehome = RH_SEEK;
}

// One step of the creep onto the switches (same logic as homing, with a short travel limit).
void serviceRehomeSeek() {
  bool allFound = true;
  bool failed = false;
  for (int i = 0; i < 2; i++) {
    Motor &m = motors[i];
    if (m.homeState == HS_SEEK) {
      float travelDeg = (float)(m.homeStartTicks - readTicks(m)) / TICKS_PER_DEG;   // + = toward the switch
      if (travelDeg > REHOME_MAX_DEG) {
        setMotor(m, 0);
        m.homeState = HS_FAILED;
      } else {
        stepHoming(m, i);
      }
    }
    if (m.homeState == HS_SEEK) allFound = false;
    if (m.homeState == HS_FAILED) failed = true;
  }
  if (failed) {
    stopAll();
    cancelRehome();
    for (int i = 0; i < 2; i++) motors[i].homeState = HS_IDLE;
    event(F("REHOME_FAILED"), F("switch not found; braking continues on the old zero"));
    setTarget(RELEASE_ANGLE_DEG, 3, true);
    return;
  }
  if (!allFound) return;
  for (int i = 0; i < 2; i++) motors[i].homeState = HS_IDLE;
  rehome = RH_NONE;
  event(F("REHOMED"));
  setTarget(RELEASE_ANGLE_DEG, 3, true);   // the pressed switches may be left
}

void serviceTracking() {
  // Creeping onto the switches on purpose: the limit-trip check must not stop that.
  if (mode == MODE_BRAKE && rehome == RH_SEEK) {
    serviceRehomeSeek();
    return;
  }

  int trip = limitTrip();
  if (trip) {
    event(F("LIMIT_TRIP"), trip);
    applyTripZero();
    if (mode == MODE_BRAKE) event(F("BRAKE_OFF"), F("limit switch"));
    cancelRehome();
    braked = false;
    homeAfterMove = false;
    mode = MODE_IDLE;
    return;
  }
  int over = overTravel(moveMask);
  if (over) {
    event(F("OVERTRAVEL"), over);
    if (mode == MODE_BRAKE) event(F("BRAKE_OFF"), F("over-travel"));
    cancelRehome();
    braked = false;
    homeAfterMove = false;
    mode = MODE_IDLE;
    return;
  }

  unsigned long now = millis();
  bool allDone = true;
  for (int i = 0; i < 2; i++) {
    if (!(moveMask & (1 << i))) continue;
    Motor &m = motors[i];
    // Holding: a settled motor that has been pulled away from the target is driven back.
    if (m.done && !m.stalled && labs(readTicks(m) - targetTicks) > HOLD_REENGAGE_TICKS) {
      beginMove(m, targetTicks);
    }
    if (!m.done && now - m.moveStartMs > STALL_STOP_MS) {
      setMotor(m, 0);
      m.done = true;
      m.stalled = true;
      event(F("STALL"), i + 1);
    }
    stepMotor(m, targetTicks);
    if (!m.done) allDone = false;
  }

  // Brake let go and the arm is back at the release angle: now creep onto the switches
  if (mode == MODE_BRAKE && rehome == RH_WAIT && allDone) {
    startRehomeSeek();
    return;
  }

  if (mode == MODE_MOVE && allDone) {
    stopAll();
    mode = MODE_IDLE;
    event(F("MOVE_DONE"));
    if (homeAfterMove) {            // brake mode was switched off while braking: home now
      homeAfterMove = false;
      startHoming(3);
    }
  }
}

// ==========================================
// 12. HOMING (same logic, now non-blocking)
// ==========================================

void failHoming(Motor &m, int idx, const __FlashStringHelper *why) {
  setMotor(m, 0);
  m.homeState = HS_FAILED;
  Serial.print(F("E,HOMING_FAILED,M"));
  Serial.print(idx + 1);
  Serial.print(F(": "));
  Serial.println(why);
}

void stepHoming(Motor &m, int idx) {
  long ticks = readTicks(m);
  float travelDeg = (float)(ticks - m.homeStartTicks) / TICKS_PER_DEG;
  unsigned long elapsed = millis() - m.homeStartMs;

  if (limitPressed(m)) {
    if (m.limitCount < 255) m.limitCount++;
  } else {
    m.limitCount = 0;
  }

  float expectSign = (m.homeState == HS_RELEASE) ? +1.0f : -1.0f;
  float progressDeg = travelDeg * expectSign;

  if (progressDeg < -HOMING_WRONG_WAY_DEG) {
    failHoming(m, idx, F("encoder moved the wrong way (check MOTOR_DIR / ENC_DIR)"));
    return;
  }
  if (elapsed > HOMING_NOMOVE_MS && fabsf(travelDeg) < HOMING_NOMOVE_DEG) {
    failHoming(m, idx, F("motor not moving (power, R_EN/L_EN, HOMING_PWM, jam?)"));
    return;
  }

  if (m.homeState == HS_RELEASE) {
    if (m.limitCount == 0) {
      setMotor(m, 0);
      m.homeState = HS_SEEK;
      m.homeStartTicks = ticks;
      m.homeStartMs = millis();
      return;
    }
    if (progressDeg > HOMING_RELEASE_MAX_DEG) {
      failHoming(m, idx, F("switch still pressed after backing off (wiring / LIMIT_ACTIVE_LEVEL)"));
      return;
    }
    setMotor(m, +HOMING_PWM);
    return;
  }

  // HS_SEEK
  if (m.limitCount >= LIMIT_DEBOUNCE_LOOPS) {
    setMotor(m, 0);
    noInterrupts();
    m.ticks = 0;
    interrupts();
    m.homed = true;
    m.homeState = HS_FOUND;
    event(F("HOME_SWITCH"), idx + 1);
    return;
  }
  if (progressDeg > HOMING_MAX_DEG) {
    failHoming(m, idx, F("no limit switch within HOMING_MAX_DEG"));
    return;
  }
  setMotor(m, -HOMING_PWM);
}

void startHoming(uint8_t mask) {
  stopAll();
  homeMask = mask;
  homeT0 = millis();
  for (int i = 0; i < 2; i++) {
    Motor &m = motors[i];
    if (mask & (1 << i)) {
      m.homed = false;
      m.limitCount = 0;
      m.homeStartTicks = readTicks(m);
      m.homeStartMs = homeT0;
      m.homeState = limitPressed(m) ? HS_RELEASE : HS_SEEK;
    } else {
      m.homeState = HS_IDLE;
    }
  }
  mode = MODE_HOMING;
  event(F("HOMING"), mask);
}

void serviceHoming() {
  bool allDone = true;
  bool anyFailed = false;
  for (int i = 0; i < 2; i++) {
    Motor &m = motors[i];
    if (m.homeState == HS_RELEASE || m.homeState == HS_SEEK) stepHoming(m, i);
    if (m.homeState == HS_RELEASE || m.homeState == HS_SEEK) allDone = false;
    if (m.homeState == HS_FAILED) anyFailed = true;
  }

  if (anyFailed) {
    stopAll();
    for (int i = 0; i < 2; i++) motors[i].homeState = HS_IDLE;
    mode = MODE_IDLE;
    return;
  }
  if (millis() - homeT0 > HOMING_TIMEOUT_MS) {
    stopAll();
    for (int i = 0; i < 2; i++) motors[i].homeState = HS_IDLE;
    mode = MODE_IDLE;
    event(F("HOMING_FAILED"), F("overall timeout"));
    return;
  }
  if (!allDone) return;

  stopAll();
  for (int i = 0; i < 2; i++) motors[i].homeState = HS_IDLE;
  event(F("HOMED"), homeMask);
  mode = MODE_MOVE;
  setTarget(SAFE_SPOT_DEG, homeMask, true);   // the pressed switches may be left
}

// ==========================================
// 13. STATUS
// ==========================================

char modeChar() {
  switch (mode) {
    case MODE_HOMING: return 'H';
    case MODE_MOVE:   return 'M';
    case MODE_BRAKE:  return 'B';
    default:          return 'I';
  }
}

void sendStatus() {
  static unsigned long last = 0;
  unsigned long now = millis();
  if (now - last < STATUS_INTERVAL_MS) return;
  last = now;
  Serial.print(F("S,"));
  Serial.print(modeChar());
  Serial.print(',');
  Serial.print(angleDeg(motors[0]), 2);
  Serial.print(',');
  Serial.print(angleDeg(motors[1]), 2);
  Serial.print(',');
  Serial.print(targetDeg, 2);
  Serial.print(',');
  Serial.print(motors[0].pwm);
  Serial.print(',');
  Serial.print(motors[1].pwm);
  Serial.print(',');
  Serial.print(pressedMask());
  Serial.print(',');
  Serial.print(homedMask());
  Serial.print(',');
  Serial.println(rehome != RH_NONE ? 1 : 0);
}

void printStatus() {
  Serial.print(F("Mode: "));
  Serial.print(modeChar());
  Serial.print(F(" | M1: "));
  Serial.print(angleDeg(motors[0]), 2);
  Serial.print(F(" deg | M2: "));
  Serial.print(angleDeg(motors[1]), 2);
  Serial.print(F(" deg | target: "));
  Serial.print(targetDeg, 2);
  Serial.println(F(" deg"));
  for (int i = 0; i < 2; i++) {
    Serial.print(F("  Limit M"));
    Serial.print(i + 1);
    Serial.print(F(": "));
    Serial.print(limitPressed(motors[i]) ? F("PRESSED") : F("free"));
    Serial.print(F(" | "));
    Serial.println(motors[i].homed ? F("homed") : F("not homed"));
  }
}

void printHelp() {
  Serial.println(F("--- BRAKE CONTROLLER (type, then Enter) ---"));
  Serial.println(F("E1 / E0 brake mode on / off | T<deg> brake angle | K keep-alive | X stop"));
  Serial.println(F("H / H1 / H2 home | G<deg> go to | D<deg> / A<deg> jog | Z zero | P status | ? help"));
}

// ==========================================
// 14. COMMANDS
// ==========================================

void handleCommand(char *line) {
  while (*line == ' ') line++;
  if (*line == 0) return;
  char cmd = toupper(line[0]);
  char *arg = line + 1;
  while (*arg == ' ') arg++;
  bool hasArg = (*arg != 0);
  float val = atof(arg);
  static unsigned long lastTErrMs = 0;

  // Any real command cancels the automatic homing after power-on
  if (cmd != 'P' && cmd != '?' && autoHomePending) {
    autoHomePending = false;
    event(F("AUTO_HOME_CANCELLED"));
  }

  switch (cmd) {
    case 'T':
      if (mode != MODE_BRAKE) {
        // The GUI may still send a few T after brake mode ended: report at most once a second
        if (millis() - lastTErrMs > 1000) {
          lastTErrMs = millis();
          event(F("ERR"), F("T ignored: brake mode is off"));
        }
        break;
      }
      if (!hasArg) break;
      lastCmdMs = millis();
      brakeTarget(val);
      break;

    case 'K':
      if (mode == MODE_BRAKE) lastCmdMs = millis();
      break;

    case 'E':
      if (!hasArg) { event(F("ERR"), F("use E1 or E0")); break; }
      if (val >= 0.5f) enableBrake();
      else disableBrake(F("by command"));
      break;

    case 'X': {
      bool wasBrake = (mode == MODE_BRAKE);
      stopAll();
      cancelRehome();
      braked = false;
      homeAfterMove = false;
      for (int i = 0; i < 2; i++) {
        motors[i].homeState = HS_IDLE;
        motors[i].done = true;
      }
      mode = MODE_IDLE;
      targetDeg = averageAngleDeg();      // jogs continue from where the arm stopped
      event(F("STOPPED"));
      if (wasBrake) event(F("BRAKE_OFF"), F("stop"));
      break;
    }

    case 'H': {
      if (mode == MODE_BRAKE) { event(F("ERR"), F("switch brake mode off first (E0)")); break; }
      uint8_t mask = 3;
      if (hasArg) {
        if (arg[0] == '1') mask = 1;
        else if (arg[0] == '2') mask = 2;
        else { event(F("ERR"), F("use H, H1 or H2")); break; }
      }
      startHoming(mask);
      break;
    }

    case 'G':
    case 'D':
    case 'A': {
      if (mode == MODE_BRAKE || mode == MODE_HOMING) {
        event(F("ERR"), F("not while braking or homing"));
        break;
      }
      if (cmd == 'G' && !hasArg) { event(F("ERR"), F("use G<deg>")); break; }
      float step = hasArg ? val : DEFAULT_JOG_DEG;
      float deg = (cmd == 'G') ? val : (cmd == 'D' ? targetDeg + step : targetDeg - step);
      mode = MODE_MOVE;
      setTarget(deg, 3, true);
      break;
    }

    case 'Z':
      if (mode != MODE_IDLE) { event(F("ERR"), F("only when idle")); break; }
      noInterrupts();
      motors[0].ticks = 0;
      motors[1].ticks = 0;
      interrupts();
      motors[0].homed = false;
      motors[1].homed = false;
      targetDeg = 0.0;
      targetTicks = 0;
      event(F("ZERO"));
      break;

    case 'P':
      printStatus();
      break;

    case '?':
      printHelp();
      break;

    default:
      event(F("ERR"), F("unknown command (? for help)"));
  }
}

// Non-blocking line reader: collects characters until '\n' or '\r'.
void readSerial() {
  static char buf[32];
  static uint8_t len = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (len > 0) {
        buf[len] = 0;
        handleCommand(buf);
        len = 0;
      }
    } else if (len < sizeof(buf) - 1) {
      buf[len++] = c;
    }
  }
}

// ==========================================
// 15. SETUP
// ==========================================

void initMotor(Motor &m, uint8_t pinR, uint8_t pinL, uint8_t limitPin, int8_t motorDir, int8_t encDir) {
  m.pinR = pinR;
  m.pinL = pinL;
  m.limitPin = limitPin;
  m.motorDir = motorDir;
  m.encDir = encDir;
  m.ticks = 0;
  m.pwm = 0;
  m.homed = false;
  m.homeState = HS_IDLE;
  m.limitCount = 0;
  m.done = true;
  m.stalled = false;
  pinMode(pinR, OUTPUT);
  pinMode(pinL, OUTPUT);
  pinMode(limitPin, INPUT_PULLUP);
  analogWrite(pinR, 0);
  analogWrite(pinL, 0);
}

void setup() {
  Serial.begin(115200);

  TCCR3B = (TCCR3B & 0xF8) | PWM_PRESCALE_BITS;
  TCCR4B = (TCCR4B & 0xF8) | PWM_PRESCALE_BITS;

  initMotor(motors[0], M1_RPWM, M1_LPWM, LIMIT1_PIN, MOTOR_DIR[0], ENC_DIR[0]);
  initMotor(motors[1], M2_RPWM, M2_LPWM, LIMIT2_PIN, MOTOR_DIR[1], ENC_DIR[1]);

  pinMode(ENC1_PIN_A, INPUT_PULLUP);
  pinMode(ENC1_PIN_B, INPUT_PULLUP);
  pinMode(ENC2_PIN_A, INPUT_PULLUP);
  pinMode(ENC2_PIN_B, INPUT_PULLUP);

  motors[0].lastEnc = (digitalRead(ENC1_PIN_A) << 1) | digitalRead(ENC1_PIN_B);
  motors[1].lastEnc = (digitalRead(ENC2_PIN_A) << 1) | digitalRead(ENC2_PIN_B);

  attachInterrupt(digitalPinToInterrupt(ENC1_PIN_A), handleEncoder1ISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC1_PIN_B), handleEncoder1ISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC2_PIN_A), handleEncoder2ISR, CHANGE);
  attachInterrupt(digitalPinToInterrupt(ENC2_PIN_B), handleEncoder2ISR, CHANGE);

  noInterrupts();
  motors[0].ticks = 0;
  motors[1].ticks = 0;
  interrupts();
  targetDeg = 0.0;
  targetTicks = 0;
  mode = MODE_IDLE;

  printHelp();
  event(F("READY"));

  autoHomePending = AUTO_HOME_ON_START;
  autoHomeAt = millis() + AUTO_HOME_DELAY_MS;
}

// ==========================================
// 16. MAIN LOOP (never blocks)
// ==========================================

void loop() {
  readSerial();

  unsigned long nowUs = micros();
  if (mode == MODE_HOMING) {
    if (nowUs - lastStepUs >= HOMING_PERIOD_US) {
      lastStepUs = nowUs;
      serviceHoming();
    }
  } else if (mode == MODE_MOVE || mode == MODE_BRAKE) {
    // the creep onto the switches runs at the homing rate, normal tracking at the control rate
    unsigned long period = (rehome == RH_SEEK) ? HOMING_PERIOD_US : CONTROL_PERIOD_US;
    if (nowUs - lastStepUs >= period) {
      lastStepUs = nowUs;
      serviceTracking();
    }
  }

  // Homing by itself shortly after power-on / reset
  if (autoHomePending && mode == MODE_IDLE && (long)(millis() - autoHomeAt) >= 0) {
    autoHomePending = false;
    event(F("AUTO_HOME"));
    startHoming(3);
  }

  // Watchdog: the GUI went quiet while braking -> release and leave brake mode
  if (mode == MODE_BRAKE && millis() - lastCmdMs > COMMS_TIMEOUT_MS) {
    event(F("COMMS_TIMEOUT"));
    disableBrake(F("comms timeout"));
  }

  sendStatus();
}
