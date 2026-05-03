/*
 *  q4_0_dot.c -- side-by-side Q4_0 x Q8_0 dot product implementations
 *                from Chapter 10.
 *
 *  Provides:
 *    - dot_q4_0_q8_0_scalar     (reference)
 *    - dot_q4_0_q8_0_avx2       (when __AVX2__)
 *    - dot_q4_0_q8_0_avx512     (when __AVX512F__ and __AVX512BW__)
 *    - dot_q4_0_q8_0_neon       (when __ARM_NEON)
 *
 *  The driver runs all available implementations on the same data,
 *  asserts agreement to within fp rounding, and reports cycles per
 *  block via a microbenchmark.
 *
 *  Compile:  cc -O3 -march=native -o q4_0_dot q4_0_dot.c -lm
 *  Run:      ./q4_0_dot
 */

#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  #if defined(__AVX2__) || defined(__AVX512F__)
    #include <immintrin.h>
  #endif
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
  #include <arm_neon.h>
#endif

/* --- block layouts (matching ggml's ggml-common.h) --- */

#define QK4_0 32
#define QK8_0 32

typedef uint16_t ggml_half;

typedef struct {
    ggml_half d;
    uint8_t   qs[QK4_0 / 2];   /* 16 bytes: 32 4-bit codes packed two per byte */
} block_q4_0;

typedef struct {
    ggml_half d;
    int8_t    qs[QK8_0];
} block_q8_0;

/* --- fp16 helpers --- */

static ggml_half fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t  exp  = ((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (exp <= 0) {
        if (exp < -10) return (ggml_half) sign;
        mant |= 0x800000;
        uint32_t shift = (uint32_t)(1 - exp);
        uint32_t result = mant >> (shift + 13);
        if ((mant >> (shift + 12)) & 1) result += 1;
        return (ggml_half)(sign | result);
    } else if (exp >= 31) {
        return (ggml_half)(sign | 0x7c00 | (mant ? 0x200 : 0));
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
        if (mant == 0) f = sign;
        else {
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

/* --- quantizers (reference) --- */

static void quantize_row_q4_0_ref(const float * x, block_q4_0 * y, int64_t k) {
    const int nb = (int)(k / QK4_0);
    for (int i = 0; i < nb; i++) {
        float amax = 0.f;
        for (int j = 0; j < QK4_0; j++) {
            float v = fabsf(x[i * QK4_0 + j]);
            if (v > amax) amax = v;
        }
        const float scale = amax > 0.f ? amax / 7.f : 0.f;
        const float inv = scale > 0.f ? 1.f / scale : 0.f;
        y[i].d = fp32_to_fp16(scale);
        memset(y[i].qs, 0, sizeof(y[i].qs));
        for (int j = 0; j < QK4_0 / 2; j++) {
            int q0 = (int) roundf(x[i * QK4_0 + j] * inv) + 8;
            int q1 = (int) roundf(x[i * QK4_0 + j + QK4_0 / 2] * inv) + 8;
            if (q0 < 0) q0 = 0;
            if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0;
            if (q1 > 15) q1 = 15;
            y[i].qs[j] = (uint8_t)((q1 << 4) | q0);
        }
    }
}

static void quantize_row_q8_0_ref(const float * x, block_q8_0 * y, int64_t k) {
    const int nb = (int)(k / QK8_0);
    for (int i = 0; i < nb; i++) {
        float amax = 0.f;
        for (int j = 0; j < QK8_0; j++) {
            float v = fabsf(x[i * QK8_0 + j]);
            if (v > amax) amax = v;
        }
        const float scale = amax > 0.f ? amax / 127.f : 0.f;
        const float inv = scale > 0.f ? 1.f / scale : 0.f;
        y[i].d = fp32_to_fp16(scale);
        for (int j = 0; j < QK8_0; j++) {
            int code = (int) roundf(x[i * QK8_0 + j] * inv);
            if (code < -128) code = -128;
            if (code >  127) code =  127;
            y[i].qs[j] = (int8_t) code;
        }
    }
}

/* --- scalar reference dot product --- */

float dot_q4_0_q8_0_scalar(int n, const block_q4_0 * x, const block_q8_0 * y) {
    const int nb = n / QK4_0;
    float sumf = 0.f;
    for (int i = 0; i < nb; i++) {
        const float dx = fp16_to_fp32(x[i].d);
        const float dy = fp16_to_fp32(y[i].d);
        int32_t isum = 0;
        for (int j = 0; j < QK4_0 / 2; j++) {
            const int q0 = (x[i].qs[j] & 0x0F) - 8;
            const int q1 = (x[i].qs[j] >>   4) - 8;
            isum += (int32_t) q0 * (int32_t) y[i].qs[j];
            isum += (int32_t) q1 * (int32_t) y[i].qs[j + QK4_0 / 2];
        }
        sumf += dx * dy * (float) isum;
    }
    return sumf;
}

/* --- AVX2 implementation --- */

#if defined(__AVX2__)
static inline float hsum_float_8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

float dot_q4_0_q8_0_avx2(int n, const block_q4_0 * x, const block_q8_0 * y) {
    const int nb = n / QK4_0;
    __m256 acc = _mm256_setzero_ps();

    const __m256i lowmask = _mm256_set1_epi8(0x0F);
    const __m256i offset8 = _mm256_set1_epi8(8);

    for (int i = 0; i < nb; i++) {
        /* Load 16 packed bytes (32 nibbles), broadcast to both 128-bit
         * halves of a 256-bit register, mask the low and high nibbles
         * apart, and stitch the low-nibble half into the low 128 lane
         * and the high-nibble half into the high 128 lane. */
        const __m128i qs128   = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m256i qs_dup  = _mm256_set_m128i(qs128, qs128);
        const __m256i shifted = _mm256_srli_epi16(qs_dup, 4);
        const __m256i lo_lane = _mm256_and_si256(qs_dup,  lowmask);
        const __m256i hi_lane = _mm256_and_si256(shifted, lowmask);
        const __m256i qw_u    = _mm256_blend_epi32(lo_lane, hi_lane, 0xF0);
        const __m256i qw      = _mm256_sub_epi8(qw_u, offset8);

        /* load activations as 32 signed bytes */
        const __m256i qa = _mm256_loadu_si256((const __m256i *) y[i].qs);

        /* Widen qw and qa to int16, then multiply pairs and sum into int32.
         * Slightly more instructions than the maddubs+madd sign trick but
         * the math is unambiguous and the kernel still runs faster than
         * scalar. The maddubs path is left as an exercise in the chapter. */
        const __m256i qw_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(qw));
        const __m256i qw_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qw, 1));
        const __m256i qa_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(qa));
        const __m256i qa_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(qa, 1));

        /* madd_epi16 multiplies pairs of int16 and sums adjacent pairs into int32 */
        const __m256i p32_lo = _mm256_madd_epi16(qw_lo, qa_lo);
        const __m256i p32_hi = _mm256_madd_epi16(qw_hi, qa_hi);
        const __m256i p32   = _mm256_add_epi32(p32_lo, p32_hi);

        const float scale = fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(scale),
                              _mm256_cvtepi32_ps(p32), acc);
    }
    return hsum_float_8(acc);
}
#endif /* __AVX2__ */

/* --- AVX-512 implementation (with AVX-VNNI when available) --- */

#if defined(__AVX512F__) && defined(__AVX512BW__)
float dot_q4_0_q8_0_avx512(int n, const block_q4_0 * x, const block_q8_0 * y) {
    const int nb = n / QK4_0;
    __m512 acc = _mm512_setzero_ps();

    const __m256i lowmask256  = _mm256_set1_epi8(0x0F);
    const __m256i offset8_256 = _mm256_set1_epi8(8);

    for (int i = 0; i < nb; i++) {
        /* same nibble unpack as the AVX2 path */
        const __m128i qs128   = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m256i qs_dup  = _mm256_set_m128i(qs128, qs128);
        const __m256i shifted = _mm256_srli_epi16(qs_dup, 4);
        const __m256i lo_lane = _mm256_and_si256(qs_dup,  lowmask256);
        const __m256i hi_lane = _mm256_and_si256(shifted, lowmask256);
        const __m256i qw_u    = _mm256_blend_epi32(lo_lane, hi_lane, 0xF0);
        const __m256i qw      = _mm256_sub_epi8(qw_u, offset8_256);

        const __m256i qa = _mm256_loadu_si256((const __m256i *) y[i].qs);

        /* widen all 32 bytes to int16 in 512-bit registers */
        const __m512i qw16 = _mm512_cvtepi8_epi16(qw);
        const __m512i qa16 = _mm512_cvtepi8_epi16(qa);

        /* multiply int16 pairs and sum adjacent pairs into int32 lanes */
        const __m512i p32 = _mm512_madd_epi16(qw16, qa16);

        const float scale = fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d);
        acc = _mm512_fmadd_ps(_mm512_set1_ps(scale),
                              _mm512_cvtepi32_ps(p32), acc);
    }
    return _mm512_reduce_add_ps(acc);
}
#endif /* AVX-512 */

/* --- NEON implementation --- */

#if defined(__ARM_NEON)
float dot_q4_0_q8_0_neon(int n, const block_q4_0 * x, const block_q8_0 * y) {
    const int nb = n / QK4_0;
    float32x4_t acc = vdupq_n_f32(0.f);

    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t  off8    = vdupq_n_s8(8);

    for (int i = 0; i < nb; i++) {
        const uint8x16_t qs = vld1q_u8(x[i].qs);
        const int8x16_t  q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask_lo)), off8);
        const int8x16_t  q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)),     off8);

        const int8x16_t a0 = vld1q_s8(y[i].qs +  0);
        const int8x16_t a1 = vld1q_s8(y[i].qs + 16);

#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t p = vdupq_n_s32(0);
        p = vdotq_s32(p, q0, a0);
        p = vdotq_s32(p, q1, a1);
#else
        /* fallback: vmlal_s8 chain */
        int16x8_t p16_lo = vmull_s8(vget_low_s8(q0),  vget_low_s8(a0));
        p16_lo = vmlal_s8(p16_lo,  vget_high_s8(q0), vget_high_s8(a0));
        p16_lo = vmlal_s8(p16_lo,  vget_low_s8(q1),  vget_low_s8(a1));
        p16_lo = vmlal_s8(p16_lo,  vget_high_s8(q1), vget_high_s8(a1));
        int32x4_t p = vpaddlq_s16(p16_lo);
#endif

        const float scale = fp16_to_fp32(x[i].d) * fp16_to_fp32(y[i].d);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), scale);
    }
    return vaddvq_f32(acc);
}
#endif /* __ARM_NEON */

/* --- driver --- */

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static float gauss(uint32_t * s) {
    *s = *s * 1664525u + 1013904223u;
    float u1 = ((int32_t)(*s >> 8) / 8388608.f + 1.f) * 0.5f;
    *s = *s * 1664525u + 1013904223u;
    float u2 = ((int32_t)(*s >> 8) / 8388608.f + 1.f) * 0.5f;
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}

typedef float (*dot_fn)(int, const block_q4_0 *, const block_q8_0 *);

static double bench(const char * name, dot_fn fn, int n,
                    const block_q4_0 * w, const block_q8_0 * a) {
    /* Warmup */
    volatile float warm = 0.f;
    for (int i = 0; i < 100; i++) warm += fn(n, w, a);
    (void) warm;

    /* Time enough iterations to get a stable measurement */
    const int iters = 20000;
    double t0 = now_seconds();
    volatile float sink = 0.f;
    for (int i = 0; i < iters; i++) sink += fn(n, w, a);
    double dt = now_seconds() - t0;
    (void) sink;

    const int nb = n / QK4_0;
    double per_block_ns = (dt / iters / nb) * 1e9;
    printf("  %-12s  %10.2f us/call    %7.2f ns/block\n",
           name, dt * 1e6 / iters, per_block_ns);
    return per_block_ns;
}

int main(void) {
    const int N = 4096;   /* one row of a typical FFN matrix */
    const int nb = N / QK4_0;

    float * src_w = malloc(sizeof(float) * N);
    float * src_a = malloc(sizeof(float) * N);
    block_q4_0 * w = malloc(sizeof(block_q4_0) * nb);
    block_q8_0 * a = malloc(sizeof(block_q8_0) * nb);

    uint32_t seed = 0xCAFE;
    for (int i = 0; i < N; i++) src_w[i] = 0.05f * gauss(&seed);
    for (int i = 0; i < N; i++) src_a[i] = 1.0f * gauss(&seed);

    quantize_row_q4_0_ref(src_w, w, N);
    quantize_row_q8_0_ref(src_a, a, N);

    /* Correctness: every available kernel agrees with the scalar reference */
    float ref = dot_q4_0_q8_0_scalar(N, w, a);
    printf("scalar reference = %.6f\n", (double) ref);

#if defined(__AVX2__)
    {
        float v = dot_q4_0_q8_0_avx2(N, w, a);
        printf("avx2             = %.6f   |delta|=%.3e\n",
               (double) v, fabs((double)(v - ref)));
        if (fabsf(v - ref) > 1e-3f) {
            fprintf(stderr, "FAIL: avx2 disagrees\n"); return 1;
        }
    }
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
    {
        float v = dot_q4_0_q8_0_avx512(N, w, a);
        printf("avx512           = %.6f   |delta|=%.3e\n",
               (double) v, fabs((double)(v - ref)));
        if (fabsf(v - ref) > 1e-3f) {
            fprintf(stderr, "FAIL: avx512 disagrees\n"); return 1;
        }
    }
#endif

#if defined(__ARM_NEON)
    {
        float v = dot_q4_0_q8_0_neon(N, w, a);
        printf("neon             = %.6f   |delta|=%.3e\n",
               (double) v, fabs((double)(v - ref)));
        if (fabsf(v - ref) > 1e-3f) {
            fprintf(stderr, "FAIL: neon disagrees\n"); return 1;
        }
    }
#endif

    /* Benchmark */
    printf("\n--- microbenchmark, n=%d, nb=%d ---\n", N, nb);
    bench("scalar",  dot_q4_0_q8_0_scalar, N, w, a);
#if defined(__AVX2__)
    bench("avx2",    dot_q4_0_q8_0_avx2,   N, w, a);
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__)
    bench("avx512",  dot_q4_0_q8_0_avx512, N, w, a);
#endif
#if defined(__ARM_NEON)
    bench("neon",    dot_q4_0_q8_0_neon,   N, w, a);
#endif

    free(src_w); free(src_a); free(w); free(a);
    printf("\nALL CHECKS PASSED\n");
    return 0;
}
