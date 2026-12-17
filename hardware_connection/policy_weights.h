#ifndef POLICY_WEIGHTS_H
#define POLICY_WEIGHTS_H

// Auto-generated Actor weights, biases, and normalization statistics.
// Placeholder zero-initialized arrays created in Phase 2A; overwritten in Phase 2B.

static const int POLICY_STEP_OBS_DIM = 5;
static const int POLICY_HISTORY_LEN = 5;
static const int POLICY_OBS_DIM = POLICY_STEP_OBS_DIM * POLICY_HISTORY_LEN;
static const int POLICY_H0_DIM = 64;
static const int POLICY_H1_DIM = 32;
static const int POLICY_ACT_DIM = 1;
static const int POLICY_ACTIVATION_ELU = 1;

static const float POLICY_OBS_MEAN[POLICY_OBS_DIM] = {0.0f};
static const float POLICY_OBS_STD[POLICY_OBS_DIM] = {
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f
};

static const float POLICY_W0[POLICY_H0_DIM][POLICY_OBS_DIM] = {{0.0f}};
static const float POLICY_B0[POLICY_H0_DIM] = {0.0f};

static const float POLICY_W1[POLICY_H1_DIM][POLICY_H0_DIM] = {{0.0f}};
static const float POLICY_B1[POLICY_H1_DIM] = {0.0f};

static const float POLICY_W2[POLICY_ACT_DIM][POLICY_H1_DIM] = {{0.0f}};
static const float POLICY_B2[POLICY_ACT_DIM] = {0.0f};

#endif  // POLICY_WEIGHTS_H
