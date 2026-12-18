/* UNTESTED ON HARDWARE: Example firmware skeleton for RP2040 (Pico SDK) / ESP32-S3 (ESP-IDF). */

#include <stdint.h>
#include "sankoch_runtime.h"

/* Platform hooks to be implemented per board BSP */
static uint8_t platform_read_battery_pct(void) { return 85U; }
static uint32_t platform_read_free_ram_bytes(void) { return 65536U; }
static int16_t platform_read_temp_c_x10(void) { return 365; }

void sankoch_firmware_loop_once(SankochController *ctrl, uint32_t step) {
    uint8_t switched = 0U;
    SankochTelemetry tel = {
        .step = step,
        .battery_pct = platform_read_battery_pct(),
        .free_ram_bytes = platform_read_free_ram_bytes(),
        .temp_c_x10 = platform_read_temp_c_x10(),
        .last_latency_us = 12000U,
        .conf_x1000 = 900U,
        .feat_mean_x1000 = 0
    };
    uint8_t active_rung = sankoch_ctrl_step(ctrl, &tel, &switched);
    (void)active_rung;
    (void)switched;
}
