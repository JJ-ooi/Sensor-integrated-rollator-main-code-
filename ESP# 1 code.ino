#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include "esp_bt.h"
#include "Adafruit_VL53L0X.h"

// ================= PIN CONFIGURATION (ESP32) =================
#define IR_PIN_WHEEL        4   // GPIO 4 (Interrupt-capable)
#define I2C_SDA_PIN         18   // ESP32 Hardware SDA
#define I2C_SCL_PIN         19   // ESP32 Hardware SCL

// Default address for a single VL53L0X
#define ADDR_FRONT          0x29 

// ================= HARDWARE OBJECTS =================
Adafruit_VL53L0X loxFront = Adafruit_VL53L0X();

// ================= WHEEL & SPEED SETTINGS =================
const int SPOKES_PER_REV = 7;
// The IR sensor tracks the spokes at a 25mm radius (50mm diameter).
// We use 50.0 here instead of the 180mm outer wheel diameter.
const float WHEEL_DIAMETER_MM = 90.0; 
const float CIRCUMFERENCE_M = (WHEEL_DIAMETER_MM * 3.14159265359f) / 1000.0f;
const float DISTANCE_BETWEEN_SPOKES_M = CIRCUMFERENCE_M / SPOKES_PER_REV;   // about 0.081 m

// Fastest speed the rollator can realistically reach. Two spoke edges closer together than a
// spoke could possibly pass at this speed are electrical noise (chatter, ambient-light flicker),
// not spokes, so they are ignored. This is the key to avoiding the huge speed spikes.
// NOTE: the gap BETWEEN spokes is what matters here (about 29 ms at 10 km/h), not the width of
// one spoke (a few ms), so a debounce of 20-30 ms is safe even at high speed.
const float MAX_SPEED_MPS = 3.0f;                                            // about 10.8 km/h
const unsigned long MIN_SPOKE_GAP_US =
    (unsigned long)((DISTANCE_BETWEEN_SPOKES_M / MAX_SPEED_MPS) * 1000000.0f);   // about 27 ms
const unsigned long STOP_TIMEOUT_US = 1000000;   // no spoke for 1 s -> speed is 0

// Rolling buffer of the last spoke times (5 times = 4 gaps)
const int EDGE_BUFFER = 5;
volatile unsigned long spokeTimes_us[EDGE_BUFFER] = {0, 0, 0, 0, 0};
volatile int spokeIndex = 0;           // where the next spoke time will be written
volatile int validSpokeCount = 0;
volatile unsigned long lastEdgeMicros = 0;

portMUX_TYPE isrMux = portMUX_INITIALIZER_UNLOCKED;

// Telemetry timing
unsigned long lastPrintTime = 0;
const unsigned long PRINT_INTERVAL_MS = 100; // Send to Pi 10x a second

// ================= TOF TELEMETRY BUFFER =================
uint16_t distFront = 0;

// ================= INTERRUPT SERVICE ROUTINE =================
void IRAM_ATTR wheelSpokeISR() {
  unsigned long now = micros();
  // Ignore any edge that comes sooner than a real spoke could (noise / chatter)
  if (now - lastEdgeMicros > MIN_SPOKE_GAP_US) {
    portENTER_CRITICAL_ISR(&isrMux);
    spokeTimes_us[spokeIndex] = now;
    spokeIndex = (spokeIndex + 1) % EDGE_BUFFER;   // cycles 0 -> 1 -> ... -> 4 -> 0
    if (validSpokeCount < EDGE_BUFFER) validSpokeCount++;
    lastEdgeMicros = now;
    portEXIT_CRITICAL_ISR(&isrMux);
  }
}

// ================= WHEEL SPEED =================
// Speed from the MEDIAN of the recent gaps between spokes, so a single bad gap cannot move it.
float computeSpeedMps() {
  unsigned long t[EDGE_BUFFER];
  int count, idx;
  unsigned long lastEdge;

  portENTER_CRITICAL(&isrMux);
  count = validSpokeCount;
  idx = spokeIndex;
  lastEdge = lastEdgeMicros;
  for (int i = 0; i < EDGE_BUFFER; i++) t[i] = spokeTimes_us[i];
  portEXIT_CRITICAL(&isrMux);

  unsigned long sinceLast = micros() - lastEdge;

  // Wheel stopped: speed is 0, and forget the old spoke times so they cannot mix with new ones
  if (count == 0 || sinceLast > STOP_TIMEOUT_US) {
    if (count != 0) {
      portENTER_CRITICAL(&isrMux);
      if ((micros() - lastEdgeMicros) > STOP_TIMEOUT_US) {   // still no new spoke
        validSpokeCount = 0;
        spokeIndex = 0;
      }
      portEXIT_CRITICAL(&isrMux);
    }
    return 0.0f;
  }

  if (count < 2) return 0.0f;   // need at least one full gap between two spokes

  // Gaps between consecutive spokes, oldest to newest
  // (when the buffer is full, the oldest time is the one at spokeIndex)
  unsigned long gaps[EDGE_BUFFER - 1];
  int nGaps = count - 1;
  int start = (count < EDGE_BUFFER) ? 0 : idx;
  for (int i = 0; i < nGaps; i++) {
    unsigned long a = t[(start + i) % EDGE_BUFFER];
    unsigned long b = t[(start + i + 1) % EDGE_BUFFER];
    gaps[i] = b - a;   // unsigned subtraction is safe across micros() wrap-around
  }

  // Sort the (at most 4) gaps and take the median
  for (int i = 1; i < nGaps; i++) {
    unsigned long key = gaps[i];
    int j = i - 1;
    while (j >= 0 && gaps[j] > key) { gaps[j + 1] = gaps[j]; j--; }
    gaps[j + 1] = key;
  }
  unsigned long medianGap = (nGaps % 2 == 1) ? gaps[nGaps / 2]
                                             : (gaps[nGaps / 2 - 1] + gaps[nGaps / 2]) / 2;

  // Slowing down: the time since the last spoke is already much longer than the usual gap,
  // so let the speed fall smoothly instead of holding the old value until the 1 s timeout
  if (sinceLast > (medianGap + medianGap / 2)) medianGap = sinceLast;

  if (medianGap == 0) return 0.0f;
  return DISTANCE_BETWEEN_SPOKES_M / (medianGap / 1000000.0f);
}

// ================= SETUP =================
void setup() {
  // 1. Disable WiFi/Bluetooth for performance
  WiFi.mode(WIFI_OFF);
  btStop();
  esp_bt_controller_disable();
  esp_bt_controller_mem_release(ESP_BT_MODE_BTDM);

  Serial.begin(115200);
  while (!Serial && millis() < 3000); 

  // 2. Configure IR Wheel Sensor
  pinMode(IR_PIN_WHEEL, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(IR_PIN_WHEEL), wheelSpokeISR, FALLING);

  // 3. Initialize I2C Bus
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(400000); // 400 kHz Fast-Mode
  delay(10);

  // 4. Boot the single ToF Sensor
  if (!loxFront.begin(ADDR_FRONT, false, &Wire)) {
    Serial.println(F("[ERR] Failed to boot Front ToF! Check SDA/SCL wiring."));
    while (1);
  }
  loxFront.setMeasurementTimingBudgetMicroSeconds(20000); // 20 ms
  loxFront.startRangeContinuous();

  Serial.println(F("[OK] Radios OFF. Front ToF and Wheel IR Tachometer Initialized."));
}

// ================= LOOP =================
void loop() {
  // --- 1. READ FRONT TOF SENSOR ---
  if (loxFront.isRangeComplete()) {
    uint16_t d = loxFront.readRange();
    if (loxFront.readRangeStatus() != 4 && d > 0) {
      distFront = d;
    }
  }

  // --- 2. TELEMETRY & SPEED CALCULATION ---
  unsigned long now = millis();
  if (now - lastPrintTime >= PRINT_INTERVAL_MS) {
    lastPrintTime = now;

    float speed_mps = computeSpeedMps();

    // ==========================================================
    // Output exactly what the Raspberry Pi expects
    // ==========================================================
    Serial.print("Distance: ");
    Serial.print(distFront);
    Serial.print(" mm | Speed: ");
    Serial.print(speed_mps, 2);
    Serial.println(" m/s");
  }
}
