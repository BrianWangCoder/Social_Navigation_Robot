/*
 * MPU6050 - Pitch, Roll, Yaw (complementary filter)
 * Works on Arduino Uno/Nano/Mega and ESP32. No external libraries needed.
 *
 * Wiring:
 *   MPU6050   Uno/Nano   ESP32
 *   VCC   ->  5V/3.3V    3.3V
 *   GND   ->  GND        GND
 *   SDA   ->  A4         GPIO21
 *   SCL   ->  A5         GPIO22
 *   AD0   ->  GND (address 0x68)
 *
 * Keep the sensor still and flat during the ~2 s calibration at startup.
 * Note: Yaw is gyro-integrated only (no magnetometer), so it will drift slowly.
 */

#include <Wire.h>

const uint8_t MPU_ADDR = 0x68;

// Scale factors for the selected ranges
const float ACCEL_SCALE = 16384.0;  // LSB/g   for ±2g
const float GYRO_SCALE  = 131.0;    // LSB/°/s for ±250°/s

// Complementary filter weight (higher = trust gyro more)
const float ALPHA = 0.98;

float gyroBiasX = 0, gyroBiasY = 0, gyroBiasZ = 0;
float pitch = 0, roll = 0, yaw = 0;
unsigned long lastMicros;

void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

void readRaw(int16_t &ax, int16_t &ay, int16_t &az,
             int16_t &gx, int16_t &gy, int16_t &gz) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);                 // ACCEL_XOUT_H
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, (uint8_t)14);

  ax = (Wire.read() << 8) | Wire.read();
  ay = (Wire.read() << 8) | Wire.read();
  az = (Wire.read() << 8) | Wire.read();
  Wire.read(); Wire.read();         // skip temperature
  gx = (Wire.read() << 8) | Wire.read();
  gy = (Wire.read() << 8) | Wire.read();
  gz = (Wire.read() << 8) | Wire.read();
}

void calibrateGyro(int samples = 1000) {
  long sx = 0, sy = 0, sz = 0;
  int16_t ax, ay, az, gx, gy, gz;
  for (int i = 0; i < samples; i++) {
    readRaw(ax, ay, az, gx, gy, gz);
    sx += gx; sy += gy; sz += gz;
    delay(2);
  }
  gyroBiasX = sx / (float)samples;
  gyroBiasY = sy / (float)samples;
  gyroBiasZ = sz / (float)samples;
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  Wire.setClock(400000);

  writeReg(0x6B, 0x00);  // PWR_MGMT_1: wake up
  writeReg(0x1A, 0x03);  // CONFIG: DLPF ~44 Hz
  writeReg(0x1B, 0x00);  // GYRO_CONFIG: ±250 °/s
  writeReg(0x1C, 0x00);  // ACCEL_CONFIG: ±2 g
  delay(100);

  // Check connection
  Wire.beginTransmission(MPU_ADDR);
  if (Wire.endTransmission() != 0) {
    Serial.println("MPU6050 not found. Check wiring!");
    while (1) delay(1000);
  }

  Serial.println("Calibrating gyro... keep sensor still");
  calibrateGyro();
  Serial.println("Done.");

  // Initialise pitch/roll from accelerometer so we don't start at 0
  int16_t ax, ay, az, gx, gy, gz;
  readRaw(ax, ay, az, gx, gy, gz);
  float axg = ax / ACCEL_SCALE, ayg = ay / ACCEL_SCALE, azg = az / ACCEL_SCALE;
  roll  = atan2(ayg, azg) * RAD_TO_DEG;
  pitch = atan2(-axg, sqrt(ayg * ayg + azg * azg)) * RAD_TO_DEG;

  lastMicros = micros();
}

void loop() {
  int16_t ax, ay, az, gx, gy, gz;
  readRaw(ax, ay, az, gx, gy, gz);

  unsigned long now = micros();
  float dt = (now - lastMicros) / 1e6;
  lastMicros = now;

  // Convert to physical units
  float axg = ax / ACCEL_SCALE;
  float ayg = ay / ACCEL_SCALE;
  float azg = az / ACCEL_SCALE;
  float gxs = (gx - gyroBiasX) / GYRO_SCALE;  // °/s
  float gys = (gy - gyroBiasY) / GYRO_SCALE;
  float gzs = (gz - gyroBiasZ) / GYRO_SCALE;

  // Accelerometer angles
  float accRoll  = atan2(ayg, azg) * RAD_TO_DEG;
  float accPitch = atan2(-axg, sqrt(ayg * ayg + azg * azg)) * RAD_TO_DEG;

  // Complementary filter
  roll  = ALPHA * (roll  + gxs * dt) + (1 - ALPHA) * accRoll;
  pitch = ALPHA * (pitch + gys * dt) + (1 - ALPHA) * accPitch;

  // Yaw: gyro integration only (drifts over time)
  if (fabs(gzs) > 0.05) yaw += gzs * dt;   // small deadband reduces drift
  if (yaw > 180)  yaw -= 360;
  if (yaw < -180) yaw += 360;

  // Print at ~50 Hz
  static unsigned long lastPrint = 0;
  if (millis() - lastPrint >= 20) {
    lastPrint = millis();
    Serial.print("Pitch: "); Serial.print(pitch, 2);
    Serial.print("\tRoll: ");  Serial.print(roll, 2);
    Serial.print("\tYaw: ");   Serial.println(yaw, 2);
  }

  // Send 'r' over Serial to reset yaw to 0
  if (Serial.available() && Serial.read() == 'r') yaw = 0;
}