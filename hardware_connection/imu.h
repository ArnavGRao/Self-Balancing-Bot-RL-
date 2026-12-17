#ifndef IMU_H
#define IMU_H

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
};

// Phase 2A driver API declarations; full hardware implementation added in Phase 2C.
inline void applyGyroOffsets(ImuState& imu, float off_x, float off_z) {
  imu.gyro_offset_x = off_x;
  imu.gyro_offset_z = off_z;
  imu.bias_mean_x = off_x;
  imu.bias_mean_z = off_z;
}

inline bool sampleGyro(
    int n, float max_std_dps, float* mean_x, float* mean_z, float* std_dps) {
  (void)n;
  (void)max_std_dps;
  if (mean_x) *mean_x = 0.0f;
  if (mean_z) *mean_z = 0.0f;
  if (std_dps) *std_dps = 0.0f;
  return false;
}

inline void initMPU(ImuState& imu) {
  (void)imu;
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN, I2C_FREQ_HZ);
}

inline bool readSensors(ImuState& imu, float dt_s) {
  (void)imu;
  (void)dt_s;
  return false;
}

inline void trackGyroBias(ImuState& imu) {
  (void)imu;
}

#endif  // IMU_H
