#ifndef IMU_H
#define IMU_H

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <stdint.h>

// MPU6050 configuration and safety constants (matched to saveParamsLogging.ino).
static const uint8_t MPU_ADDR = 0x68;
static const int I2C_SDA_PIN = 21;
static const int I2C_SCL_PIN = 22;
static const uint32_t I2C_FREQ_HZ = 400000;
static const uint8_t MPU_DLPF_CFG = 0x03;  // ~44 Hz DLPF
static const float GYRO_LSB_PER_DPS = 131.0f;
static const float COMP_FILTER_ALPHA = 0.98f;
static const int I2C_MAX_CONSEC_FAILS = 10;

static const float GYRO_STILL_STD_DPS = 0.5f;
static const float BIAS_WINDOW_ALPHA = 0.02f;
static const float BIAS_LEARN_RATE = 0.002f;

struct ImuState {
  int16_t raw_ax = 0, raw_ay = 0, raw_az = 0;
  int16_t raw_gx = 0, raw_gy = 0, raw_gz = 0;
  int last_i2c_err = 0;
  int i2c_fail_count = 0;
  int i2c_consec_fails = 0;

  float accel_pitch_deg = 0.0f;
  float pitch_deg = 0.0f;
  float gyro_pitch_dps = 0.0f;
  float gyro_yaw_dps = 0.0f;

  float gyro_offset_x = 0.0f;
  float gyro_offset_z = 0.0f;
  float bias_mean_x = 0.0f;
  float bias_var_x = 1e6f;
  float bias_mean_z = 0.0f;
  float bias_var_z = 1e6f;
  bool gyro_still = false;
  bool pitch_initialized = false;
};

inline void writeMPU(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission(true);
}

inline int readMPUByte(uint8_t reg) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return -1;
  if (Wire.requestFrom((uint8_t)MPU_ADDR, (size_t)1, true) < 1) return -1;
  return Wire.read();
}

inline void applyGyroOffsets(ImuState& imu, float off_x, float off_z) {
  imu.gyro_offset_x = off_x;
  imu.gyro_offset_z = off_z;
  imu.bias_mean_x = off_x;
  imu.bias_mean_z = off_z;
}

inline bool sampleGyro(
    int n, float max_std_dps, float* mean_x, float* mean_z, float* std_dps) {
  double sx = 0.0, sxx = 0.0, sz = 0.0, szz = 0.0;
  int got = 0;
  int consec_fails = 0;
  for (int i = 0; i < n; i++) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x43);
    bool ok = (Wire.endTransmission(false) == 0) &&
              (Wire.requestFrom((uint8_t)MPU_ADDR, (size_t)6, true) >= 6);
    if (!ok) {
      if (++consec_fails > 20) break;
      delay(2);
      continue;
    }
    consec_fails = 0;
    int16_t gx = (int16_t)((Wire.read() << 8) | Wire.read());
    (void)Wire.read();
    (void)Wire.read();
    int16_t gz = (int16_t)((Wire.read() << 8) | Wire.read());
    sx += gx;
    sxx += (double)gx * gx;
    sz += gz;
    szz += (double)gz * gz;
    got++;
    delay(2);
  }
  if (got < n / 2) {
    if (std_dps) *std_dps = -1.0f;
    return false;
  }
  double mx = sx / got;
  double mz = sz / got;
  double var_x = max(sxx / got - mx * mx, 0.0);
  double var_z = max(szz / got - mz * mz, 0.0);
  double std_x = sqrt(var_x) / GYRO_LSB_PER_DPS;
  double std_z = sqrt(var_z) / GYRO_LSB_PER_DPS;
  if (mean_x) *mean_x = (float)mx;
  if (mean_z) *mean_z = (float)mz;
  float max_std = (float)max(std_x, std_z);
  if (std_dps) *std_dps = max_std;
  return max_std < max_std_dps;
}

inline void initMPU(ImuState& imu) {
  unsigned long t0 = millis();
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN, I2C_FREQ_HZ);  // 400 kHz Fast-Mode I2C
  Wire.setTimeOut(10);

  int who = readMPUByte(0x75);
  Serial.printf("[INIT] MPU WHO_AM_I = 0x%02X%s\n", who & 0xFF, who < 0 ? " (NO RESPONSE)" : "");

  writeMPU(0x6B, 0x00);         // Wake MPU6050
  delay(100);
  writeMPU(0x1A, MPU_DLPF_CFG); // ~44 Hz DLPF
  writeMPU(0x1B, 0x00);         // +/-250 dps (131 LSB/dps)
  writeMPU(0x1C, 0x00);         // +/-2 g
  delay(50);

  float mx = 0.0f, mz = 0.0f, sd = 0.0f;
  sampleGyro(100, 1e9f, &mx, &mz, &sd);

  float best_x = 0.0f, best_z = 0.0f, best_sd = 1e9f;
  bool still = false;
  for (int attempt = 0; attempt < 5 && !still; attempt++) {
    still = sampleGyro(400, GYRO_STILL_STD_DPS, &mx, &mz, &sd);
    if (sd >= 0.0f && sd < best_sd) {
      best_sd = sd;
      best_x = mx;
      best_z = mz;
    }
    if (!still) {
      Serial.printf("[INIT] Gyro moving (std %.2f dps), retrying...\n", sd);
    }
  }
  if (best_sd < 1e9f) {
    applyGyroOffsets(imu, best_x, best_z);
  }
  imu.pitch_initialized = false;
  Serial.printf("[INIT] Gyro offset X=%.1f Z=%.1f raw, std %.2f dps%s (%lu ms)\n",
                imu.gyro_offset_x, imu.gyro_offset_z, best_sd,
                still ? "" : " WARNING: NOT STILL, send CAL_GYRO", millis() - t0);
}

inline void trackGyroBias(ImuState& imu) {
  float ex = (float)imu.raw_gx - imu.bias_mean_x;
  float ez = (float)imu.raw_gz - imu.bias_mean_z;
  imu.bias_mean_x += BIAS_WINDOW_ALPHA * ex;
  imu.bias_mean_z += BIAS_WINDOW_ALPHA * ez;
  imu.bias_var_x += BIAS_WINDOW_ALPHA * (ex * ex - imu.bias_var_x);
  imu.bias_var_z += BIAS_WINDOW_ALPHA * (ez * ez - imu.bias_var_z);

  const float still_var = (GYRO_STILL_STD_DPS * GYRO_LSB_PER_DPS) *
                          (GYRO_STILL_STD_DPS * GYRO_LSB_PER_DPS);
  imu.gyro_still = (imu.bias_var_x < still_var) && (imu.bias_var_z < still_var);
  if (imu.gyro_still) {
    imu.gyro_offset_x += BIAS_LEARN_RATE * (imu.bias_mean_x - imu.gyro_offset_x);
    imu.gyro_offset_z += BIAS_LEARN_RATE * (imu.bias_mean_z - imu.gyro_offset_z);
  }
}

inline bool i2cLost(const ImuState& imu) {
  return imu.i2c_consec_fails > I2C_MAX_CONSEC_FAILS;
}

inline bool readSensors(ImuState& imu, float dt_s) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  imu.last_i2c_err = Wire.endTransmission(false);
  if (imu.last_i2c_err != 0) {
    imu.i2c_fail_count++;
    imu.i2c_consec_fails++;
    return false;
  }

  size_t bytes = Wire.requestFrom((uint8_t)MPU_ADDR, (size_t)14, true);
  if (bytes < 14) {
    imu.last_i2c_err = 9;
    imu.i2c_fail_count++;
    imu.i2c_consec_fails++;
    return false;
  }
  imu.i2c_consec_fails = 0;

  imu.raw_ax = (int16_t)((Wire.read() << 8) | Wire.read());
  imu.raw_ay = (int16_t)((Wire.read() << 8) | Wire.read());
  imu.raw_az = (int16_t)((Wire.read() << 8) | Wire.read());
  (void)Wire.read();
  (void)Wire.read();
  imu.raw_gx = (int16_t)((Wire.read() << 8) | Wire.read());
  imu.raw_gy = (int16_t)((Wire.read() << 8) | Wire.read());
  imu.raw_gz = (int16_t)((Wire.read() << 8) | Wire.read());

  imu.accel_pitch_deg = atan2f((float)imu.raw_ay, (float)imu.raw_az) * 57.2957795f;
  imu.gyro_pitch_dps = ((float)imu.raw_gx - imu.gyro_offset_x) / GYRO_LSB_PER_DPS;
  imu.gyro_yaw_dps = ((float)imu.raw_gz - imu.gyro_offset_z) / GYRO_LSB_PER_DPS;

  if (!imu.pitch_initialized) {
    imu.pitch_deg = imu.accel_pitch_deg;
    imu.pitch_initialized = true;
  } else {
    imu.pitch_deg = COMP_FILTER_ALPHA * (imu.pitch_deg + imu.gyro_pitch_dps * dt_s) +
                    (1.0f - COMP_FILTER_ALPHA) * imu.accel_pitch_deg;
  }
  return true;
}

#endif  // IMU_H
