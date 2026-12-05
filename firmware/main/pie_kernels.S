    .text
    .align 4

/*
 * void pie_dot32_s8_xK(const int8_t *w32, const int8_t * const *x_ptrs, int K, int32_t *out)
 * a2 = w32 (16-byte aligned, 32 int8 weights)
 * a3 = x_ptrs (array of K pointers, each 16-byte aligned, 32 int8 activations)
 * a4 = K (number of tokens, 1..8)
 * a5 = out (int32_t[K])
 */
    .global pie_dot32_s8_xK
    .type   pie_dot32_s8_xK, @function
pie_dot32_s8_xK:
    entry   a1, 32
    ee.vld.128.ip   q0, a2, 16      /* q0 = w[0..15] */
    ee.vld.128.ip   q1, a2, 16      /* q1 = w[16..31] */
    loopnez a4, .Ldot32_end
    l32i.n  a6, a3, 0               /* a6 = x_ptrs[b] */
    addi.n  a3, a3, 4
    ee.zero.accx
    ee.vld.128.ip   q2, a6, 16      /* q2 = x[0..15] */
    ee.vmulas.s8.accx q0, q2
    ee.vld.128.ip   q3, a6, 16      /* q3 = x[16..31] */
    ee.vmulas.s8.accx q1, q3
    rur.accx_0 a7
    s32i.n  a7, a5, 0
    addi.n  a5, a5, 4
.Ldot32_end:
    retw.n
    .size   pie_dot32_s8_xK, .-pie_dot32_s8_xK

/*
 * void pie_dot16_s8_xK(const int8_t *w16, const int8_t * const *x_ptrs, int byte_off, int K, int32_t *out)
 * a2 = w16 (16-byte aligned, 16 int8 weights)
 * a3 = x_ptrs (array of K base pointers, each 16-byte aligned)
 * a4 = byte_off (16-byte aligned offset into each x_ptrs[b])
 * a5 = K (number of tokens, 1..8)
 * a6 = out (int32_t[K])
 */
    .global pie_dot16_s8_xK
    .type   pie_dot16_s8_xK, @function
pie_dot16_s8_xK:
    entry   a1, 32
    ee.vld.128.ip   q0, a2, 16      /* q0 = w[0..15] */
    loopnez a5, .Ldot16_end
    l32i.n  a7, a3, 0
    addi.n  a3, a3, 4
    add.n   a7, a7, a4              /* a7 = x_ptrs[b] + byte_off */
    ee.zero.accx
    ee.vld.128.ip   q1, a7, 16      /* q1 = x[0..15] */
    ee.vmulas.s8.accx q0, q1
    rur.accx_0 a8
    s32i.n  a8, a6, 0
    addi.n  a6, a6, 4
.Ldot16_end:
    retw.n
    .size   pie_dot16_s8_xK, .-pie_dot16_s8_xK
