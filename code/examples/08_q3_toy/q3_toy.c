/*
 *  q3_toy.c -- the Q3_TOY quantization format from Chapter 8.
 *
 *  Standalone demonstration of the full quant pipeline:
 *    - reference quantize (round-to-nearest, min/max scale)
 *    - dequantize (round trip)
 *    - vec_dot against Q8_0 activations
 *    - imatrix-aware row quantizer (grid search around min/max)
 *
 *  This file does NOT plug into ggml's type registry. The book's
 *  Section 8.5 walks through the registry surgery; here we keep
 *  the math standalone so you can build and run with a single
 *  cc invocation and study the layout in isolation.
 *
 *  Compile:  cc -O2 -o q3_toy q3_toy.c -lm
 *  Run:      ./q3_toy
 */

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --- block layout --- */

#define QK3_TOY 32

typedef uint16_t ggml_half;  /* IEEE 754 half-precision storage type */

typedef struct {
    ggml_half d;                /*  2 bytes -- fp16 scale            */
    uint8_t   qh[QK3_TOY / 8];  /*  4 bytes -- high bit per code     */
    uint8_t   qs[QK3_TOY / 4];  /*  8 bytes -- low 2 bits per code   */
} block_q3_toy;                 /* 14 bytes total, 3.5 bpw           */

#define QK8_0 32
typedef struct {
    ggml_half d;
    int8_t    qs[QK8_0];
} block_q8_0;

/* --- fp16 helpers (compiler-portable, no F16C dependency) --- */

static ggml_half fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t  exp  = ((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (exp <= 0) {
        if (exp < -10) return (ggml_half) sign;
        mant |= 0x800000;
        uint32_t shift = (uint32_t) (1 - exp);
        uint32_t result = mant >> (shift + 13);
        if ((mant >> (shift + 12)) & 1) result += 1;
        return (ggml_half) (sign | result);
    } else if (exp >= 31) {
        return (ggml_half) (sign | 0x7c00 | (mant ? 0x200 : 0));
    }
    uint32_t result = sign | ((uint32_t) exp << 10) | (mant >> 13);
    if ((mant >> 12) & 1) result += 1;
    return (ggml_half) result;
}

static float fp16_to_fp32(ggml_half h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            int e = -1;
            do { e++; mant <<= 1; } while ((mant & 0x400) == 0);
            f = sign | ((uint32_t)(127 - 15 - e) << 23) | ((mant & 0x3ff) << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000 | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

/* --- Q3_TOY reference quantize --- */

void quantize_row_q3_toy_ref(const float * x, block_q3_toy * y, int64_t k) {
    assert(k % QK3_TOY == 0);
    const int nb = (int) (k / QK3_TOY);

    for (int i = 0; i < nb; i++) {
        float amax = 0.f;
        for (int j = 0; j < QK3_TOY; j++) {
            float v = fabsf(x[i * QK3_TOY + j]);
            if (v > amax) amax = v;
        }
        const float scale = amax > 0.f ? amax / 3.5f : 0.f;
        const float inv_scale = scale > 0.f ? 1.f / scale : 0.f;

        y[i].d = fp32_to_fp16(scale);
        memset(y[i].qh, 0, sizeof(y[i].qh));
        memset(y[i].qs, 0, sizeof(y[i].qs));

        for (int j = 0; j < QK3_TOY; j++) {
            int code = (int) roundf(x[i * QK3_TOY + j] * inv_scale) + 4;
            if (code < 0) code = 0;
            if (code > 7) code = 7;
            const int qs_byte = j / 4;
            const int qs_off  = (j % 4) * 2;
            const int qh_byte = j / 8;
            const int qh_off  = j % 8;
            y[i].qs[qs_byte] |= (uint8_t)((code & 0x3) << qs_off);
            y[i].qh[qh_byte] |= (uint8_t)(((code >> 2) & 0x1) << qh_off);
        }
    }
}

/* --- Q3_TOY dequantize --- */

void dequantize_row_q3_toy(const block_q3_toy * x, float * y, int64_t k) {
    assert(k % QK3_TOY == 0);
    const int nb = (int) (k / QK3_TOY);
    for (int i = 0; i < nb; i++) {
        const float scale = fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK3_TOY; j++) {
            const int qs_byte = j / 4;
            const int qs_off  = (j % 4) * 2;
            const int qh_byte = j / 8;
            const int qh_off  = j % 8;
            const int low  = (x[i].qs[qs_byte] >> qs_off) & 0x3;
            const int high = (x[i].qh[qh_byte] >> qh_off) & 0x1;
            const int code = (high << 2) | low;
            y[i * QK3_TOY + j] = scale * (float)(code - 4);
        }
    }
}

/* --- Q3_TOY vec_dot against Q8_0 --- */

void quantize_row_q8_0_ref(const float * x, block_q8_0 * y, int64_t k) {
    assert(k % QK8_0 == 0);
    const int nb = (int) (k / QK8_0);
    for (int i = 0; i < nb; i++) {
        float amax = 0.f;
        for (int j = 0; j < QK8_0; j++) {
            float v = fabsf(x[i * QK8_0 + j]);
            if (v > amax) amax = v;
        }
        const float scale = amax > 0.f ? amax / 127.f : 0.f;
        const float inv_scale = scale > 0.f ? 1.f / scale : 0.f;
        y[i].d = fp32_to_fp16(scale);
        for (int j = 0; j < QK8_0; j++) {
            int code = (int) roundf(x[i * QK8_0 + j] * inv_scale);
            if (code < -128) code = -128;
            if (code >  127) code =  127;
            y[i].qs[j] = (int8_t) code;
        }
    }
}

float vec_dot_q3_toy_q8_0(int n, const block_q3_toy * x, const block_q8_0 * y) {
    assert(n % QK3_TOY == 0);
    const int nb = n / QK3_TOY;

    float sumf = 0.f;
    for (int i = 0; i < nb; i++) {
        const float dx = fp16_to_fp32(x[i].d);
        const float dy = fp16_to_fp32(y[i].d);

        int32_t isum = 0;
        for (int j = 0; j < QK3_TOY; j++) {
            const int qs_byte = j / 4;
            const int qs_off  = (j % 4) * 2;
            const int qh_byte = j / 8;
            const int qh_off  = j % 8;
            const int low  = (x[i].qs[qs_byte] >> qs_off) & 0x3;
            const int high = (x[i].qh[qh_byte] >> qh_off) & 0x1;
            const int code = ((high << 2) | low) - 4;
            isum += (int32_t) code * (int32_t) y[i].qs[j];
        }
        sumf += dx * dy * (float) isum;
    }
    return sumf;
}

/* --- imatrix-aware row quantizer (grid search) --- */

size_t quantize_q3_toy(const float * src, block_q3_toy * y,
                       int64_t nrow, int64_t n_per_row,
                       const float * imatrix /* may be NULL */) {
    assert(n_per_row % QK3_TOY == 0);
    const int nb_per_row = (int)(n_per_row / QK3_TOY);

    for (int64_t r = 0; r < nrow; r++) {
        for (int b = 0; b < nb_per_row; b++) {
            const float * xb = src + r * n_per_row + b * QK3_TOY;
            block_q3_toy * yb = y + r * nb_per_row + b;

            float amax = 0.f;
            for (int j = 0; j < QK3_TOY; j++) {
                float v = fabsf(xb[j]);
                if (v > amax) amax = v;
            }
            float best_scale = amax / 3.5f;

            if (imatrix && amax > 0.f) {
                float best_err = INFINITY;
                for (int k = -8; k <= 8; k++) {
                    const float s = best_scale * (1.f + 0.02f * (float) k);
                    if (s <= 0.f) continue;
                    const float inv_s = 1.f / s;
                    float err = 0.f;
                    for (int j = 0; j < QK3_TOY; j++) {
                        int code = (int) roundf(xb[j] * inv_s) + 4;
                        if (code < 0) code = 0;
                        if (code > 7) code = 7;
                        const float dq = s * (float)(code - 4);
                        const float d  = xb[j] - dq;
                        const float w  = imatrix[b * QK3_TOY + j];
                        err += w * d * d;
                    }
                    if (err < best_err) { best_err = err; best_scale = s; }
                }
            }

            const float inv_scale = best_scale > 0.f ? 1.f / best_scale : 0.f;
            yb->d = fp32_to_fp16(best_scale);
            memset(yb->qh, 0, sizeof(yb->qh));
            memset(yb->qs, 0, sizeof(yb->qs));
            for (int j = 0; j < QK3_TOY; j++) {
                int code = (int) roundf(xb[j] * inv_scale) + 4;
                if (code < 0) code = 0;
                if (code > 7) code = 7;
                const int qs_byte = j / 4;
                const int qs_off  = (j % 4) * 2;
                const int qh_byte = j / 8;
                const int qh_off  = j % 8;
                yb->qs[qs_byte] |= (uint8_t)((code & 0x3) << qs_off);
                yb->qh[qh_byte] |= (uint8_t)(((code >> 2) & 0x1) << qh_off);
            }
        }
    }
    return (size_t) (nrow * nb_per_row * sizeof(block_q3_toy));
}

/* --- driver: round-trip MSE, dot product agreement, imatrix improvement --- */

static float frand(uint32_t * s) {
    *s = *s * 1664525u + 1013904223u;
    return ((int32_t)(*s >> 8) / 8388608.f) - 1.f;  /* uniform in [-1, 1) */
}

static float gauss(uint32_t * s) {
    /* Box-Muller, just enough for a smoke test */
    float u1 = (frand(s) + 1.f) * 0.5f;
    float u2 = (frand(s) + 1.f) * 0.5f;
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}

int main(void) {
    const int N = QK3_TOY * 8;     /* 256 elements */
    float src[N], dst[N];
    block_q3_toy q[8];
    block_q8_0   q8[8];
    uint32_t seed = 0xC0FFEE;

    /* fill with Gaussian-ish samples scaled by 0.1 */
    for (int i = 0; i < N; i++) src[i] = 0.1f * gauss(&seed);

    /* round-trip MSE */
    quantize_row_q3_toy_ref(src, q, N);
    dequantize_row_q3_toy(q, dst, N);
    double mse = 0.0;
    for (int i = 0; i < N; i++) {
        double e = src[i] - dst[i];
        mse += e * e;
    }
    mse /= N;
    printf("Q3_TOY round-trip MSE          = %.6f\n", mse);

    /* dot product correctness */
    float ref_x[N], ref_y[N];
    for (int i = 0; i < N; i++) ref_x[i] = src[i];
    for (int i = 0; i < N; i++) ref_y[i] = 0.05f * gauss(&seed);

    float scalar_dot = 0.f;
    for (int i = 0; i < N; i++) scalar_dot += ref_x[i] * ref_y[i];

    quantize_row_q8_0_ref(ref_y, q8, N);
    /* dequantize-and-redot is the natural reference for the quantized vec_dot */
    float deq_y[N];
    for (int i = 0; i < 8; i++) {
        float d = fp16_to_fp32(q8[i].d);
        for (int j = 0; j < QK8_0; j++) deq_y[i*QK8_0 + j] = d * q8[i].qs[j];
    }
    float qq_dot_ref = 0.f;
    for (int i = 0; i < N; i++) qq_dot_ref += dst[i] * deq_y[i];

    float fast = vec_dot_q3_toy_q8_0(N, q, q8);

    printf("scalar fp32 dot                = %.6f\n", scalar_dot);
    printf("dequant-then-dot reference     = %.6f\n", qq_dot_ref);
    printf("vec_dot_q3_toy_q8_0 (fast)     = %.6f\n", fast);
    printf("|fast - reference|             = %.6e\n", fabsf(fast - qq_dot_ref));

    /* imatrix improvement: synthesize an imatrix that emphasizes the first
     * sub-block, and verify the imatrix-quantized version reduces the
     * importance-weighted error. */
    const int nb_per_row = N / QK3_TOY;
    float * imat = calloc((size_t)(nb_per_row * QK3_TOY), sizeof(float));
    for (int j = 0; j < QK3_TOY; j++) imat[j] = 5.f;        /* heavy weight on block 0 */
    for (int j = QK3_TOY; j < nb_per_row * QK3_TOY; j++) imat[j] = 1.f;

    block_q3_toy q_minmax[8], q_imat[8];
    quantize_q3_toy(src, q_minmax, 1, N, NULL);
    quantize_q3_toy(src, q_imat,   1, N, imat);

    float dq_minmax[N], dq_imat[N];
    dequantize_row_q3_toy(q_minmax, dq_minmax, N);
    dequantize_row_q3_toy(q_imat,   dq_imat,   N);

    double err_minmax = 0.0, err_imat = 0.0;
    for (int j = 0; j < N; j++) {
        double d_mm = src[j] - dq_minmax[j];
        double d_im = src[j] - dq_imat[j];
        err_minmax += imat[j] * d_mm * d_mm;
        err_imat   += imat[j] * d_im * d_im;
    }
    printf("\nimportance-weighted error (min/max)   = %.6f\n", err_minmax);
    printf("importance-weighted error (imatrix)   = %.6f\n", err_imat);
    printf("imatrix improvement                   = %.2f%%\n",
           100.0 * (err_minmax - err_imat) / err_minmax);

    free(imat);

    /* sanity assertions for CI */
    if (mse > 0.001) {
        fprintf(stderr, "FAIL: MSE too high\n");
        return 1;
    }
    if (fabsf(fast - qq_dot_ref) > 1e-3f) {
        fprintf(stderr, "FAIL: vec_dot disagrees with reference\n");
        return 1;
    }
    printf("\nALL CHECKS PASSED\n");
    return 0;
}
