#include <Wire.h>
#include "Adafruit_VL53L0X.h"

Adafruit_VL53L0X loxLeft = Adafruit_VL53L0X();
Adafruit_VL53L0X loxRight = Adafruit_VL53L0X();

// XSHUT hardware control pins
const int XSHUT_LEFT = 19;
const int XSHUT_RIGHT = 18;

// I2C pins on ESP32
const int SDA_PIN = 21;
const int SCL_PIN = 22;

// Calibration offsets (mm)
const int OFFSET_LEFT_MM = -30;
const int OFFSET_RIGHT_MM = -30;

// Maximum physical distance threshold for rollator leg tracking (1.5 m)
const int MAX_VALID_DISTANCE_MM = 1500;
const int MIN_VALID_DISTANCE_MM = 40;

// Internal storage for latest valid distances
int lastLeftDist = -1;
int lastRightDist = -1;

void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println(F("\n--- Booting Dual VL53L0X: Long-Range Mode (Normal Timing) ---"));

  pinMode(XSHUT_LEFT, OUTPUT);
  pinMode(XSHUT_RIGHT, OUTPUT);

  // 1. Put both sensors into hardware standby
  digitalWrite(XSHUT_LEFT, LOW);
  digitalWrite(XSHUT_RIGHT, LOW);
  delay(10);

  // 2. Initialize I2C bus at 100 kHz (Standard Speed)
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000);

  // 3. Boot Left Sensor in Long Range Mode
  digitalWrite(XSHUT_LEFT, HIGH);
  delay(10);
  if (!loxLeft.begin(0x30, false, &Wire, Adafruit_VL53L0X::VL53L0X_SENSE_LONG_RANGE)) {
    Serial.println(F("[ERROR] Failed to boot Left Sensor! Check GPIO 19 / SDA / SCL."));
    while (1);
  }
  Serial.println(F("[OK] Left Sensor booted (Long-Range Optics, Addr: 0x30)"));

  // 4. Boot Right Sensor in Long Range Mode
  digitalWrite(XSHUT_RIGHT, HIGH);
  delay(10);
  if (!loxRight.begin(VL53L0X_I2C_ADDR, false, &Wire, Adafruit_VL53L0X::VL53L0X_SENSE_LONG_RANGE)) {
    Serial.println(F("[ERROR] Failed to boot Right Sensor! Check GPIO 18 / SDA / SCL."));
    while (1);
  }
  Serial.println(F("[OK] Right Sensor booted (Long-Range Optics, Addr: 0x29)"));

  // 5. Start Continuous Mode with normal default timing budgets (no 33ms restriction)
  loxLeft.startRangeContinuous();
  loxRight.startRangeContinuous();

  Serial.println(F("[SYSTEM READY] Normal continuous streaming active.\n"));
}

void loop() {
  bool newLeftData = false;
  bool newRightData = false;

  // Poll Left Sensor asynchronously
  if (loxLeft.isRangeComplete()) {
    uint16_t rawLeft = loxLeft.readRangeResult();
    if (rawLeft >= MIN_VALID_DISTANCE_MM && rawLeft <= MAX_VALID_DISTANCE_MM) {
      int calLeft = (int)rawLeft + OFFSET_LEFT_MM;
      lastLeftDist = (calLeft < 0) ? 0 : calLeft;
    } else {
      lastLeftDist = -1; // Sentinel for "Out of range"
    }
    newLeftData = true;
  }

  // Poll Right Sensor asynchronously
  if (loxRight.isRangeComplete()) {
    uint16_t rawRight = loxRight.readRangeResult();
    if (rawRight >= MIN_VALID_DISTANCE_MM && rawRight <= MAX_VALID_DISTANCE_MM) {
      int calRight = (int)rawRight + OFFSET_RIGHT_MM;
      lastRightDist = (calRight < 0) ? 0 : calRight;
    } else {
      lastRightDist = -1; // Sentinel for "Out of range"
    }
    newRightData = true;
  }

  // Broadcast when sensors update their measurement frames
  if (newLeftData || newRightData) {
    Serial.print("Left: ");
    if (lastLeftDist >= 0) {
      Serial.print(lastLeftDist);
      Serial.print(" mm");
    } else {
      Serial.print("Out of range");
    }

    Serial.print(" | ");

    Serial.print("Right: ");
    if (lastRightDist >= 0) {
      Serial.print(lastRightDist);
      Serial.println(" mm");
    } else {
      Serial.println("Out of range");
    }
  }

  // Small delay to prevent watchdog triggers
  delay(5);
}
