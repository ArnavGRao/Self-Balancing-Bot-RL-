#ifndef POLICY_NET_H
#define POLICY_NET_H

#include <math.h>

#include "policy_weights.h"

// FIFO observation history buffer (POLICY_HISTORY_LEN steps of POLICY_STEP_OBS_DIM floats).
struct PolicyObsHistory {
  float buffer[POLICY_OBS_DIM];

  inline void reset() {
    for (int i = 0; i < POLICY_OBS_DIM; ++i) {
      buffer[i] = 0.0f;
    }
  }

  inline void push(const float step_obs[POLICY_STEP_OBS_DIM]) {
    for (int i = 0; i < (POLICY_HISTORY_LEN - 1) * POLICY_STEP_OBS_DIM; ++i) {
      buffer[i] = buffer[i + POLICY_STEP_OBS_DIM];
    }
    const int tail_offset = (POLICY_HISTORY_LEN - 1) * POLICY_STEP_OBS_DIM;
    for (int j = 0; j < POLICY_STEP_OBS_DIM; ++j) {
      buffer[tail_offset + j] = step_obs[j];
    }
  }

  inline const float* data() const {
    return buffer;
  }
};

inline float policy_activation(float z) {
  if (POLICY_ACTIVATION_ELU != 0) {
    if (z > 0.0f) return z;
    return expm1f(z < -40.0f ? -40.0f : z);
  }
  return tanhf(z);
}

// Lightweight C++ forward pass matching PyTorch / NumpyActorPolicy:
// normalize -> Dense(64)+act -> Dense(32)+act -> Dense(1) -> clamp[-1, 1].
inline float policy_forward(const float obs[POLICY_OBS_DIM]) {
  float x[POLICY_OBS_DIM];
  for (int i = 0; i < POLICY_OBS_DIM; ++i) {
    x[i] = (obs[i] - POLICY_OBS_MEAN[i]) / (POLICY_OBS_STD[i] + 1e-8f);
  }

  float h0[POLICY_H0_DIM];
  for (int i = 0; i < POLICY_H0_DIM; ++i) {
    float acc = POLICY_B0[i];
    for (int j = 0; j < POLICY_OBS_DIM; ++j) {
      acc += POLICY_W0[i][j] * x[j];
    }
    h0[i] = policy_activation(acc);
  }

  float h1[POLICY_H1_DIM];
  for (int i = 0; i < POLICY_H1_DIM; ++i) {
    float acc = POLICY_B1[i];
    for (int j = 0; j < POLICY_H0_DIM; ++j) {
      acc += POLICY_W1[i][j] * h0[j];
    }
    h1[i] = policy_activation(acc);
  }

  float out = POLICY_B2[0];
  for (int j = 0; j < POLICY_H1_DIM; ++j) {
    out += POLICY_W2[0][j] * h1[j];
  }
  if (out > 1.0f) return 1.0f;
  if (out < -1.0f) return -1.0f;
  return out;
}

#endif  // POLICY_NET_H
