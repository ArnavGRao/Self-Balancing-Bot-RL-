#include <Wire.h>
#include "BluetoothSerial.h"
#include "esp_system.h"

#include "policy_weights.h"
#include "policy_net.h"
#include "imu.h"
#include "motors.h"

#if !defined(CONFIG_BT_ENABLED) || !defined(CONFIG_BLUEDROID_ENABLED)
#error Bluetooth is not enabled! Please run make menuconfig to enable it
#endif

static const char* BT_DEVICE_NAME = "ESP32_Balance_Bot";
static const float FALL_LIMIT_ANGLE = 45.0f;
static const unsigned long CONTROL_PERIOD_US = 10000;  // 100 Hz

BluetoothSerial SerialBT;
ImuState imu_state;
PolicyObsHistory obs_history;

int pwm_max = PWM_MAX_DEFAULT;
int left_start_db = 80;
int left_run_db = 80;
int right_start_db = 80;
int right_run_db = 80;

bool motors_armed = false;
bool safety_tripped = false;
bool stream_log = false;

unsigned long last_balance_us = 0;
String bt_rx_buffer = "";

void emitLogRow(unsigned long now_ms, unsigned long dt_us, float rl_action) {
  if (!stream_log) return;
  (void)now_ms;
  (void)dt_us;
  (void)rl_action;
}

void processCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "ARM") {
    safety_tripped = false;
    obs_history.reset();
    motors_armed = true;
    stream_log = true;
    last_balance_us = micros();
    SerialBT.println("ACK:ARMED");
  } else if (cmd == "DISARM") {
    motors_armed = false;
    stream_log = false;
    stopMotors();
    SerialBT.println("ACK:DISARMED");
  }
}

void pollBluetooth() {
  while (SerialBT.available()) {
    char c = (char)SerialBT.read();
    if (c == '\n') {
      processCommand(bt_rx_buffer);
      bt_rx_buffer = "";
    } else if (c != '\r') {
      bt_rx_buffer += c;
    }
  }
}

void setup() {
  Serial.begin(115200);
  initMotors(left_start_db, left_run_db, right_start_db, right_run_db);
  stopMotors();
  obs_history.reset();

  SerialBT.begin(BT_DEVICE_NAME);
  initMPU(imu_state);
  last_balance_us = micros();
}

void loop() {
  pollBluetooth();

  const unsigned long now_us = micros();
  if ((now_us - last_balance_us) >= CONTROL_PERIOD_US) {
    const unsigned long dt_us = now_us - last_balance_us;
    last_balance_us += CONTROL_PERIOD_US;
    if ((now_us - last_balance_us) > (2 * CONTROL_PERIOD_US)) {
      last_balance_us = now_us;
    }

    const float dt_s = 0.010f;
    readSensors(imu_state, dt_s);
    const float rl_action = (motors_armed && !safety_tripped)
                                ? policy_forward(obs_history.data())
                                : 0.0f;
    setMotors(rl_action, 0.0f, motors_armed, safety_tripped);
    emitLogRow(millis(), dt_us, rl_action);
  }
}
