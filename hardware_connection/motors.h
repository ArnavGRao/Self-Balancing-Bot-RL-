#ifndef MOTORS_H
#define MOTORS_H

#include <Arduino.h>
#include <math.h>
#include <stdint.h>

// NodeMCU ESP-32S pinout (matched to saveParamsLogging.ino).
#define PIN_MOTOR_ENA 25  // Left Motor PWM
#define PIN_MOTOR_IN1 26  // Left Motor Dir 1
#define PIN_MOTOR_IN2 27  // Left Motor Dir 2

#define PIN_MOTOR_IN3 32  // Right Motor Dir 1
#define PIN_MOTOR_IN4 33  // Right Motor Dir 2
#define PIN_MOTOR_ENB 14  // Right Motor PWM

#define PIN_ENCODER_L 34  // Left LM393 D0
#define PIN_ENCODER_R 35  // Right LM393 D0

// PWM, actuator safety, and encoder constants.
static const int PWM_FREQ = 1000;
static const int PWM_RES = 8;
static const int PWM_CH_A = 0;
static const int PWM_CH_B = 1;
static const int PWM_MAX_DEFAULT = 140;
static const int PWM_MAX_LIMIT = 230;

static const float MAX_SLEW_STEP = 20.0f;
static const float EFFORT_ZERO_ZONE = 1.0f;
static const unsigned long KICK_MS = 40;
static const unsigned long STALL_TIMEOUT_MS = 2000;

static const int ENCODER_SLOTS = 20;
static const float WHEEL_RADIUS_M = 0.0325f;

struct Wheel {
  uint8_t pin_en;
  uint8_t pin_a;
  uint8_t pin_b;
  bool has_encoder;
  int* start_db;
  int* run_db;
  float effort;
  int8_t dir;
  unsigned long dir_since;
  int signed_pwm;

  volatile long enc_abs_pulses;
  volatile long enc_signed_pulses;
  volatile int8_t enc_dir;
  long prev_enc_abs;
  long prev_enc_signed;
  long enc_abs_delta;
  long enc_signed_delta;
  float speed;
  unsigned long stall_timer;
};

// Phase 2A motor/encoder API declarations; full implementation added in Phase 2C.
inline void initMotors(int left_start_db, int left_run_db, int right_start_db, int right_run_db) {
  (void)left_start_db;
  (void)left_run_db;
  (void)right_start_db;
  (void)right_run_db;
}

inline void stopMotors() {}

inline void setMotors(float balance_effort, float steering_effort, bool armed, bool tripped) {
  (void)balance_effort;
  (void)steering_effort;
  if (!armed || tripped) {
    stopMotors();
  }
}

inline void IRAM_ATTR isrEncoderL() {}
inline void IRAM_ATTR isrEncoderR() {}

inline void runDeadbandCal(int side, int method) {
  (void)side;
  (void)method;
}

#endif  // MOTORS_H
