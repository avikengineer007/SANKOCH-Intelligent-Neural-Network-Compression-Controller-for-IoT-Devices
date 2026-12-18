#include <stdio.h>
#include <stdlib.h>
#include "sankoch_runtime.h"

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

static void test_controller_latency_guard(void) {
    SankochRung ladder[3] = {
        {0U, 20000U, 16000U, 8000U, 700U, 8800U},
        {1U, 32000U, 32000U, 18000U, 1400U, 9600U},
        {2U, 48000U, 64000U, 34000U, 2800U, 9900U}
    };
    SankochController ctrl;
    sankoch_ctrl_init(&ctrl, ladder, 3U, 40000U, 850, 3U, 720U);

    uint8_t switched = 0U;
    /* High temperature (82.0 C) slows down rung 2 past 40ms deadline -> must pick <= rung 1 */
    SankochTelemetry hot_tel = {10U, 80U, 100000U, 820, 15000U, 900U, 0};
    uint8_t idx = sankoch_ctrl_step(&ctrl, &hot_tel, &switched);
    CHECK(idx <= 1U);
    CHECK(sankoch_effective_wc_latency_us(&ladder[idx], hot_tel.temp_c_x10, 850) <= 40000U);

    /* RAM contention (only 20KB free) -> must pick rung 0 */
    SankochTelemetry ram_tel = {15U, 80U, 20000U, 350, 15000U, 900U, 0};
    idx = sankoch_ctrl_step(&ctrl, &ram_tel, &switched);
    CHECK(idx == 0U);
}

static void test_bit_unpack_4bit_and_linear(void) {
    /* Values [-3, 2, -1, 5] in 4-bit offset (+8): [5, 10, 7, 13] -> 0xA5, 0xD7 */
    uint8_t packed[2] = {0xA5U, 0xD7U};
    int32_t out[4] = {0};
    int rc = sankoch_unpack_bits(packed, out, 4U, 4U);
    CHECK(rc == 0);
    CHECK(out[0] == -3);
    CHECK(out[1] == 2);
    CHECK(out[2] == -1);
    CHECK(out[3] == 5);

    int32_t inp[2] = {2, -4};
    int32_t bias[2] = {1, -2};
    int32_t lin_out[2] = {0};
    /* row 0: 2*(-3) + (-4)*2 + 1 = -13; row 1: 2*(-1) + (-4)*5 - 2 = -24 */
    sankoch_linear_int8(inp, out, bias, lin_out, 2U, 2U);
    CHECK(lin_out[0] == -13);
    CHECK(lin_out[1] == -24);
}

static void test_consttime_eq(void) {
    uint8_t a[4] = {1U, 2U, 3U, 4U};
    uint8_t b[4] = {1U, 2U, 3U, 4U};
    uint8_t c[4] = {1U, 2U, 3U, 5U};
    CHECK(sankoch_consttime_eq(a, b, 4U) == 1);
    CHECK(sankoch_consttime_eq(a, c, 4U) == 0);
}

int main(void) {
    test_controller_latency_guard();
    test_bit_unpack_4bit_and_linear();
    test_consttime_eq();
    printf("All SANKOCH C runtime unit tests passed.\n");
    return 0;
}
