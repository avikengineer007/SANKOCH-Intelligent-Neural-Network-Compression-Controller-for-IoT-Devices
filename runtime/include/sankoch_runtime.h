#ifndef SANKOCH_RUNTIME_H
#define SANKOCH_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint16_t rung_id;
    uint32_t flash_bytes;
    uint32_t ram_bytes;
    uint32_t wc_latency_us;
    uint32_t energy_uj;
    uint16_t expected_acc_x10000;
} SankochRung;

typedef struct {
    uint32_t step;
    uint8_t battery_pct;
    uint32_t free_ram_bytes;
    int16_t temp_c_x10;
    uint32_t last_latency_us;
    uint16_t conf_x1000;
    int32_t feat_mean_x1000;
} SankochTelemetry;

#define SANKOCH_SWITCH_WINDOW 20U
#define SANKOCH_MAX_SWITCHES_PER_WINDOW 4U

typedef struct {
    const SankochRung *ladder;
    uint8_t num_rungs;
    uint32_t deadline_us;
    int16_t thermal_limit_c_x10;
    uint8_t current_idx;
    uint32_t last_switch_step;
    uint32_t min_dwell_steps;
    uint16_t conf_threshold_x1000;
    uint32_t switch_steps[SANKOCH_MAX_SWITCHES_PER_WINDOW];
    uint8_t switch_hist_len;
} SankochController;

void sankoch_ctrl_init(
    SankochController *ctrl,
    const SankochRung *ladder,
    uint8_t num_rungs,
    uint32_t deadline_us,
    int16_t thermal_limit_c_x10,
    uint32_t min_dwell_steps,
    uint16_t conf_threshold_x1000
);

uint32_t sankoch_effective_wc_latency_us(
    const SankochRung *rung,
    int16_t temp_c_x10,
    int16_t thermal_limit_c_x10
);

uint8_t sankoch_ctrl_step(
    SankochController *ctrl,
    const SankochTelemetry *tel,
    uint8_t *out_switched
);

int sankoch_unpack_bits(
    const uint8_t *packed,
    int32_t *out,
    uint32_t count,
    uint8_t bit_width
);

void sankoch_linear_int8(
    const int32_t *input,
    const int32_t *weights,
    const int32_t *bias,
    int32_t *output,
    uint32_t in_features,
    uint32_t out_features
);

int sankoch_consttime_eq(const uint8_t *a, const uint8_t *b, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* SANKOCH_RUNTIME_H */
