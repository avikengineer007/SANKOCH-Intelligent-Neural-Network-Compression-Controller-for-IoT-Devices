#include "sankoch_runtime.h"

void sankoch_ctrl_init(
    SankochController *ctrl,
    const SankochRung *ladder,
    uint8_t num_rungs,
    uint32_t deadline_us,
    int16_t thermal_limit_c_x10,
    uint32_t min_dwell_steps,
    uint16_t conf_threshold_x1000
) {
    ctrl->ladder = ladder;
    ctrl->num_rungs = num_rungs;
    ctrl->deadline_us = deadline_us;
    ctrl->thermal_limit_c_x10 = thermal_limit_c_x10;
    ctrl->current_idx = (num_rungs > 1U) ? (uint8_t)(num_rungs / 2U) : 0U;
    ctrl->last_switch_step = 0U;
    ctrl->min_dwell_steps = min_dwell_steps;
    ctrl->conf_threshold_x1000 = conf_threshold_x1000;
    ctrl->switch_hist_len = 0U;
}

uint32_t sankoch_effective_wc_latency_us(
    const SankochRung *rung,
    int16_t temp_c_x10,
    int16_t thermal_limit_c_x10
) {
    int16_t start = (int16_t)(thermal_limit_c_x10 - 150); /* limit - 15.0 C */
    if (temp_c_x10 <= start) {
        return rung->wc_latency_us;
    }
    if (temp_c_x10 >= thermal_limit_c_x10) {
        /* 1 / 0.45 ~= 2222 / 1000 */
        return (uint32_t)(((uint64_t)rung->wc_latency_us * 2222ULL) / 1000ULL);
    }
    int32_t delta = (int32_t)(temp_c_x10 - start);
    /* scale_x1000 = 1000 - (550 * delta) / 150 */
    int32_t scale_x1000 = 1000 - (550 * delta) / 150;
    if (scale_x1000 < 450) {
        scale_x1000 = 450;
    }
    return (uint32_t)(((uint64_t)rung->wc_latency_us * 1000ULL) / (uint64_t)scale_x1000);
}

static uint8_t is_rung_feasible(
    const SankochController *ctrl,
    uint8_t idx,
    const SankochTelemetry *tel
) {
    const SankochRung *r = &ctrl->ladder[idx];
    uint32_t wc = sankoch_effective_wc_latency_us(r, tel->temp_c_x10, ctrl->thermal_limit_c_x10);
    return (r->ram_bytes <= tel->free_ram_bytes && wc <= ctrl->deadline_us) ? 1U : 0U;
}

static uint8_t is_rate_limited(SankochController *ctrl, uint32_t step) {
    uint8_t kept = 0U;
    for (uint8_t i = 0U; i < ctrl->switch_hist_len; ++i) {
        if (step >= ctrl->switch_steps[i] && (step - ctrl->switch_steps[i]) < SANKOCH_SWITCH_WINDOW) {
            ctrl->switch_steps[kept++] = ctrl->switch_steps[i];
        }
    }
    ctrl->switch_hist_len = kept;
    return (kept >= SANKOCH_MAX_SWITCHES_PER_WINDOW) ? 1U : 0U;
}

uint8_t sankoch_ctrl_step(
    SankochController *ctrl,
    const SankochTelemetry *tel,
    uint8_t *out_switched
) {
    if (ctrl->num_rungs == 0U || ctrl->ladder == NULL) {
        if (out_switched != NULL) {
            *out_switched = 0U;
        }
        return 0U;
    }

    /* 1. Analyze: find lowest and highest feasible rung indices */
    uint8_t min_feas = 0U;
    uint8_t max_feas = 0U;
    uint8_t any_feas = 0U;
    for (uint8_t i = 0U; i < ctrl->num_rungs; ++i) {
        if (is_rung_feasible(ctrl, i, tel)) {
            if (!any_feas) {
                min_feas = i;
                any_feas = 1U;
            }
            max_feas = i;
        }
    }
    if (!any_feas) {
        min_feas = 0U;
        max_feas = 0U;
    }

    /* 2. Plan: rule-based safety policy */
    uint8_t target = max_feas;
    if (tel->battery_pct < 20U || tel->temp_c_x10 > (ctrl->thermal_limit_c_x10 - 80)) {
        target = min_feas;
    } else if (tel->conf_x1000 < ctrl->conf_threshold_x1000) {
        target = max_feas;
    } else if (tel->battery_pct < 45U) {
        target = (uint8_t)((min_feas + max_feas) / 2U);
    }

    /* 3. Execute: enforce dwell time + rate limit unless current rung violates safety */
    uint8_t must_evict = (is_rung_feasible(ctrl, ctrl->current_idx, tel) == 0U) ? 1U : 0U;
    uint8_t dwell_ok = (tel->step >= ctrl->last_switch_step + ctrl->min_dwell_steps) ? 1U : 0U;
    uint8_t rate_ok = (is_rate_limited(ctrl, tel->step) == 0U) ? 1U : 0U;

    uint8_t switched = 0U;
    if (target != ctrl->current_idx && (must_evict || (dwell_ok && rate_ok))) {
        ctrl->current_idx = target;
        ctrl->last_switch_step = tel->step;
        if (ctrl->switch_hist_len < SANKOCH_MAX_SWITCHES_PER_WINDOW) {
            ctrl->switch_steps[ctrl->switch_hist_len++] = tel->step;
        }
        switched = 1U;
    }

    if (out_switched != NULL) {
        *out_switched = switched;
    }
    return ctrl->current_idx;
}

int sankoch_unpack_bits(
    const uint8_t *packed,
    int32_t *out,
    uint32_t count,
    uint8_t bit_width
) {
    if (packed == NULL || out == NULL) {
        return -1;
    }
    if (bit_width == 8U) {
        for (uint32_t i = 0U; i < count; ++i) {
            out[i] = (int32_t)((int8_t)packed[i]);
        }
        return 0;
    }
    if (bit_width != 6U && bit_width != 4U && bit_width != 2U) {
        return -1;
    }

    int32_t offset = 1 << (bit_width - 1U);
    uint32_t mask = (1U << bit_width) - 1U;
    uint32_t acc = 0U;
    uint8_t acc_bits = 0U;
    uint32_t byte_idx = 0U;

    for (uint32_t i = 0U; i < count; ++i) {
        while (acc_bits < bit_width) {
            acc |= ((uint32_t)packed[byte_idx++]) << acc_bits;
            acc_bits = (uint8_t)(acc_bits + 8U);
        }
        uint32_t uval = acc & mask;
        acc >>= bit_width;
        acc_bits = (uint8_t)(acc_bits - bit_width);
        out[i] = (int32_t)uval - offset;
    }
    return 0;
}

void sankoch_linear_int8(
    const int32_t *input,
    const int32_t *weights,
    const int32_t *bias,
    int32_t *output,
    uint32_t in_features,
    uint32_t out_features
) {
    for (uint32_t o = 0U; o < out_features; ++o) {
        int32_t acc = (bias != NULL) ? bias[o] : 0;
        const int32_t *w_row = &weights[o * in_features];
        for (uint32_t i = 0U; i < in_features; ++i) {
            acc += input[i] * w_row[i];
        }
        output[o] = acc;
    }
}

int sankoch_consttime_eq(const uint8_t *a, const uint8_t *b, size_t len) {
    volatile uint8_t diff = 0U;
    for (size_t i = 0U; i < len; ++i) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return (diff == 0U) ? 1 : 0;
}
