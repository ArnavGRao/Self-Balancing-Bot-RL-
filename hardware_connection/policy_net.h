#ifndef POLICY_NET_H
#define POLICY_NET_H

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

// Lightweight C++ forward pass: Phase 2A scaffold (implemented and parity-verified in Phase 2B).
inline float policy_forward(const float obs[POLICY_OBS_DIM]) {
  (void)obs;
  return 0.0f;
}

#endif  // POLICY_NET_H
