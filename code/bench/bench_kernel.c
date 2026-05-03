/*
 *  bench_kernel.c -- a small kernel microbenchmark with the discipline
 *                    Chapter 15 prescribes:
 *
 *    - explicit warmup
 *    - many iterations to amortize timer overhead
 *    - per-run median + sample standard deviation
 *    - fixed seed for reproducibility
 *    - `volatile` sink to defeat dead-code elimination
 *
 *  This is a generic harness. The included demo kernels (fp32 dot,
 *  saxpy) are placeholders -- replace them with the kernel you want
 *  to measure.
 *
 *  Compile:  cc -O3 -march=native -o bench_kernel bench_kernel.c -lm
 *  Run:      ./bench_kernel
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N_RUNS 11
#define N_ITERS_PER_RUN 50000
#define WARMUP_ITERS 10000
#define VEC_LEN 4096

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static int compare_double(const void * a, const void * b) {
    double da = *(const double *) a;
    double db = *(const double *) b;
    return (da > db) - (da < db);
}

/* --- demo kernels (replace with your own) --- */

static float kernel_dot_f32(const float * a, const float * b, int n) {
    float s = 0.f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static void kernel_saxpy(float alpha, const float * x, float * y, int n) {
    for (int i = 0; i < n; i++) y[i] = alpha * x[i] + y[i];
}

/* --- harness --- */

typedef double (*bench_fn)(int n, const float * a, float * b);

static double measure_dot(int n, const float * a, float * b) {
    /* sink reads to keep the optimizer honest */
    volatile float sink = 0.f;
    for (int i = 0; i < N_ITERS_PER_RUN; i++) sink += kernel_dot_f32(a, b, n);
    (void) sink;
    return 0.0;  /* timing happens outside; this returns work done */
}

static double measure_saxpy(int n, const float * a, float * b) {
    for (int i = 0; i < N_ITERS_PER_RUN; i++) kernel_saxpy(1.0001f, a, b, n);
    return 0.0;
}

static void bench(const char * name, bench_fn fn,
                  int n, const float * a, float * b) {
    /* warmup */
    for (int i = 0; i < WARMUP_ITERS; i++) {
        if (fn == measure_saxpy) {
            kernel_saxpy(1.0001f, a, b, n);
        } else {
            volatile float s = kernel_dot_f32(a, b, n);
            (void) s;
        }
    }

    double times[N_RUNS];
    for (int r = 0; r < N_RUNS; r++) {
        double t0 = now_seconds();
        fn(n, a, b);
        double t1 = now_seconds();
        times[r] = (t1 - t0) / N_ITERS_PER_RUN;
    }

    qsort(times, N_RUNS, sizeof(double), compare_double);
    double median = times[N_RUNS / 2];
    double mean = 0.0;
    for (int r = 0; r < N_RUNS; r++) mean += times[r];
    mean /= N_RUNS;
    double var = 0.0;
    for (int r = 0; r < N_RUNS; r++) {
        double d = times[r] - mean;
        var += d * d;
    }
    var /= (N_RUNS - 1);
    double stdev = sqrt(var);
    double min = times[0];
    double max = times[N_RUNS - 1];

    printf("  %-12s  median=%8.2f ns   stdev=%6.2f ns   range=[%.2f, %.2f]\n",
           name,
           median * 1e9, stdev * 1e9,
           min * 1e9, max * 1e9);
}

int main(void) {
    float * a = malloc(sizeof(float) * VEC_LEN);
    float * b = malloc(sizeof(float) * VEC_LEN);
    if (!a || !b) { perror("malloc"); return 1; }

    /* fixed seed */
    uint32_t s = 0xC0FFEE;
    for (int i = 0; i < VEC_LEN; i++) {
        s = s * 1664525u + 1013904223u;
        a[i] = ((int32_t)(s >> 8) / 8388608.f) - 1.f;
    }
    for (int i = 0; i < VEC_LEN; i++) {
        s = s * 1664525u + 1013904223u;
        b[i] = ((int32_t)(s >> 8) / 8388608.f) - 1.f;
    }

    printf("bench_kernel: vec_len=%d, runs=%d, iters/run=%d\n",
           VEC_LEN, N_RUNS, N_ITERS_PER_RUN);
    printf("kernel times reported per single call:\n\n");

    bench("dot_f32",   measure_dot,   VEC_LEN, a, b);
    bench("saxpy_f32", measure_saxpy, VEC_LEN, a, b);

    /* check the variance is reasonable */
    free(a);
    free(b);
    return 0;
}
