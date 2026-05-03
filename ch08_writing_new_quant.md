# Chapter 8. Writing a New Quantization Type

The single best way to learn ggml's quantization system is to write a new quant. This chapter walks through that exercise end to end. We will design a small, deliberately simple format — call it `Q3_TOY` — implement its reference and SIMD code paths, plug it into the type registry, generate a GGUF that uses it, run it through a real model, and compare its quality against the production quants from Chapter 7. Then we will improve it with importance-matrix calibration and check whether the improvement matches what theory predicts.

Nothing in this chapter is meant to be upstreamed. `Q3_TOY` is not better than the existing quants; it is *legible*, which is more important for learning. By the end you will have touched every interface that a real quant has to satisfy, and the existing zoo will look like the natural endpoint of a small set of decisions rather than a wall of acronyms.

The chapter assumes you have a working ggml build (Chapter 2), understand the tensor and graph model (Chapter 3), can read GGUF (Chapter 5), and have internalized the design space (Chapter 6) and existing zoo (Chapter 7). The code listings target the standalone ggml repository; integrating into `llama.cpp`'s vendored copy follows the same pattern with one extra step we will note.

## 8.1 Designing the format

Before we write any code, we make four decisions: bits per weight, block size, scale layout, and whether to support an importance matrix. For `Q3_TOY` we choose:

- **3 bits per weight, symmetric, signed.** Values from −4 to +3. This is aggressive enough to be interesting and simple enough that the bit packing is tractable.
- **Block size 32.** Same as Q4_0 and Q8_0. Fits a SIMD register naturally.
- **One fp16 scale per block.** No sub-block hierarchy, no mins, no codebook. The simplest possible scale arrangement.
- **No imatrix support in the first pass.** We will add it in Section 8.7.

The bit-packing question deserves a moment. Thirty-two 3-bit codes fit in 96 bits — exactly 12 bytes — but the natural way to lay them out (bytes 0–2 hold codes 0–7, bytes 3–5 hold codes 8–15, etc.) is awkward to vectorize because no SIMD instruction set has a 3-bit shuffle. The standard workaround, used by `Q5_0`, is to split the bits across two fields: a low-2-bits field with two-codes-per-byte packing, and a single-high-bit field with eight-codes-per-byte packing. We adopt this:

- `qh`: 4 bytes — 32 high bits, one per code, packed eight-per-byte.
- `qs`: 8 bytes — 32 pairs of low bits, packed four-per-byte.

That gives us 2 + 4 + 8 = 14 bytes per 32 elements, or 3.5 bits per weight. The format trades one bit per weight of header overhead (the fp16 scale) for the convenience of a clean per-block scale; that overhead is identical to Q4_0's.

In header form:

```c
/* additions to ggml-common.h */

#define QK3_TOY 32

typedef struct {
    ggml_half d;                  //  2 bytes — fp16 scale
    uint8_t   qh[QK3_TOY/8];      //  4 bytes — high bits, 1 per code
    uint8_t   qs[QK3_TOY/4];      //  8 bytes — low 2 bits, 4 per byte
} block_q3_toy;
static_assert(sizeof(block_q3_toy) == 14, "wrong size");
```

The bit layout for `qs` is: byte `j` holds codes for elements `4*j`, `4*j+1`, `4*j+2`, `4*j+3`, in bit pairs `[1:0]`, `[3:2]`, `[5:4]`, `[7:6]`. The bit layout for `qh` is: byte `j` holds high bits for elements `8*j..8*j+7`, in bits `0..7`. We will need exactly this layout in both directions of code, so getting it written down here saves grief.

The reconstructed code is:

```
code = (high_bit << 2) | low_2_bits   ∈ [0, 7]
value = scale * (code - 4)            ∈ [-4*scale, 3*scale]
```

The "− 4" gives symmetry around zero. Calibration is min/max:

```
scale = max(|x|) / 3.5            (chose 3.5 to avoid clipping at code 7)
code  = round(x / scale) + 4
```

We will refine the scale in Section 8.7 with imatrix-weighted calibration. For now: simplest possible.

## 8.2 The type-traits surface

Before we implement the format, we need to know exactly what ggml expects of us. A new quant has to plug into two registries: the *general* type traits (used by code that needs to know type name, block size, and how to convert to/from fp32) and the *CPU* type traits (used by the CPU backend's matmul path to find the right vec_dot kernel and the right activation format).

In the source, the general table lives in `ggml.c` as a static array `type_traits[GGML_TYPE_COUNT]`:

```c
struct ggml_type_traits {
    const char             * type_name;
    int64_t                  blck_size;
    int64_t                  blck_size_interleave;
    size_t                   type_size;
    bool                     is_quantized;
    ggml_to_float_t          to_float;
    ggml_from_float_t        from_float_ref;
};
```

The CPU table lives in `ggml-cpu/ggml-cpu.c` as `type_traits_cpu[]`:

```c
struct ggml_type_traits_cpu {
    ggml_from_float_t        from_float;       // optimized quantize
    ggml_vec_dot_t           vec_dot;          // matmul inner loop
    enum ggml_type           vec_dot_type;     // activation format the vec_dot expects
    int64_t                  nrows;            // number of rows the vec_dot processes at once
};
```

Adding a new quant means:

1. Adding an enum value to `enum ggml_type` in `ggml.h`.
2. Adding entries to both traits arrays.
3. Implementing the four functions referenced by those entries: a `to_float` (dequantize), a `from_float_ref` (reference quantize), a `from_float` (optimized quantize, often identical to the reference), and a `vec_dot` (the matmul kernel).
4. Adding a GGUF integer code so files can declare tensors of the new type.
5. Adding tests.

The order in which we implement these matters. The reference paths first, then a smoke test, then the GGUF integration, then the optimized vec_dot, then the imatrix-aware quantizer. We will follow exactly that order.

> **Tip: respect the existing naming.**
>
> ggml's naming conventions for new types are tight: `block_<name>` for the struct, `quantize_row_<name>_ref` for the reference quantize, `dequantize_row_<name>` for the dequantize, `quantize_<name>` for the row-aware quantize that takes an imatrix, `ggml_vec_dot_<name>_<activation>` for the dot product. Type names are upper-snake-case (`Q3_TOY`, `IQ4_XS`); file paths use lower-snake-case. The repository's CI checks some of this with grep; reviewers will check the rest. Following the pattern is cheaper than fighting it.

## 8.3 The reference quantize and dequantize

We start with the simplest functions: round-to-nearest with a min/max scale. These will live in `ggml-quants.c`.

```c
/* additions to ggml-quants.c */

void quantize_row_q3_toy_ref(const float * x, block_q3_toy * y, int64_t k) {
    assert(k % QK3_TOY == 0);
    const int nb = k / QK3_TOY;

    for (int i = 0; i < nb; i++) {
        // 1. find the maximum absolute value in this block
        float amax = 0.f;
        for (int j = 0; j < QK3_TOY; j++) {
            const float v = fabsf(x[i*QK3_TOY + j]);
            if (v > amax) amax = v;
        }

        // 2. choose a scale; codes range from -4 to +3
        const float scale = amax > 0.f ? amax / 3.5f : 0.f;
        const float inv_scale = scale > 0.f ? 1.f / scale : 0.f;

        y[i].d = GGML_FP32_TO_FP16(scale);

        // 3. quantize and pack
        memset(y[i].qh, 0, sizeof(y[i].qh));
        memset(y[i].qs, 0, sizeof(y[i].qs));

        for (int j = 0; j < QK3_TOY; j++) {
            int code = (int) roundf(x[i*QK3_TOY + j] * inv_scale) + 4;
            if (code < 0) code = 0;
            if (code > 7) code = 7;

            // pack low 2 bits into qs (4 per byte)
            const int qs_byte = j / 4;
            const int qs_off  = (j % 4) * 2;
            y[i].qs[qs_byte] |= (code & 0x3) << qs_off;

            // pack high bit into qh (8 per byte)
            const int qh_byte = j / 8;
            const int qh_off  = j % 8;
            y[i].qh[qh_byte] |= ((code >> 2) & 0x1) << qh_off;
        }
    }
}

void dequantize_row_q3_toy(const block_q3_toy * x, float * y, int64_t k) {
    assert(k % QK3_TOY == 0);
    const int nb = k / QK3_TOY;

    for (int i = 0; i < nb; i++) {
        const float scale = GGML_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < QK3_TOY; j++) {
            const int qs_byte = j / 4;
            const int qs_off  = (j % 4) * 2;
            const int qh_byte = j / 8;
            const int qh_off  = j % 8;

            const int low  = (x[i].qs[qs_byte] >> qs_off) & 0x3;
            const int high = (x[i].qh[qh_byte] >> qh_off) & 0x1;
            const int code = (high << 2) | low;

            y[i*QK3_TOY + j] = scale * (float) (code - 4);
        }
    }
}
```

These functions are deliberately written for clarity. The optimized versions are the same shape with vectorized inner loops; we will write one in Chapter 10 once we have proper SIMD vocabulary.

Two implementation details deserve note. First, we handle `amax == 0` (a block of all zeros) by setting `scale = 0` and writing `0` codes; the dequant path will produce zeros. This is the correct behavior — zero blocks do happen (some attention masks, some pruned weights) — and the alternative of dividing by zero is, obviously, wrong. Second, we use `roundf` rather than truncation; round-to-nearest gives an unbiased quantizer, while truncation would consistently pull values toward zero and bias the output of every dot product.

## 8.4 The minimal vec_dot

The inner loop of a matmul against `Q3_TOY` weights is a "vec_dot": dot product of a row of weights against a single row of activations, producing an fp32 scalar. The activation row is in `Q8_0` (or whatever activation format we declare; we choose `Q8_0` for `Q3_TOY` because it is the simplest).

```c
/* in ggml-quants.c (or split into the right per-arch file in ggml-cpu/) */

void ggml_vec_dot_q3_toy_q8_0(int n, float * s, size_t bs,
                              const void * vx, size_t bx,
                              const void * vy, size_t by, int nrc) {
    (void) bs; (void) bx; (void) by; (void) nrc;
    assert(n % QK3_TOY == 0);

    const block_q3_toy * x = vx;
    const block_q8_0   * y = vy;
    const int nb = n / QK3_TOY;

    float sumf = 0.f;
    for (int i = 0; i < nb; i++) {
        const float dx = GGML_FP16_TO_FP32(x[i].d);
        const float dy = GGML_FP16_TO_FP32(y[i].d);

        int32_t isum = 0;
        for (int j = 0; j < QK3_TOY; j++) {
            const int qs_byte = j / 4;
            const int qs_off  = (j % 4) * 2;
            const int qh_byte = j / 8;
            const int qh_off  = j % 8;

            const int low  = (x[i].qs[qs_byte] >> qs_off) & 0x3;
            const int high = (x[i].qh[qh_byte] >> qh_off) & 0x1;
            const int code = ((high << 2) | low) - 4;     // signed weight code

            isum += (int32_t) code * (int32_t) y[i].qs[j];
        }
        sumf += dx * dy * (float) isum;
    }

    *s = sumf;
}
```

The pattern matters. Inside the block we sum into an integer accumulator; the dot product of a 4-bit-class weight code with an 8-bit activation code fits comfortably in `int32_t` for any reasonable block size. Only at the end of the block do we convert to float and apply the two scales. This is the canonical structure for every quantized vec_dot in ggml: int accumulator inside, fp accumulator outside. SIMD versions push the same structure into vector registers (Chapter 10).

The `nrc` parameter (number of rows computed) is for kernels that process multiple weight rows against one activation row — useful when the activation is reused. Our toy implementation handles only `nrc = 1`; production kernels typically support `nrc = 1` and a multi-row variant.

## 8.5 Wiring it into the registries

Now we add `Q3_TOY` to the type system. Three files need touching.

In `ggml.h`, add the enum value:

```c
enum ggml_type {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    /* ... existing types ... */
    GGML_TYPE_IQ4_NL  = 30,
    GGML_TYPE_Q3_TOY  = 31,         /* new */
    GGML_TYPE_COUNT,
};
```

The exact integer value matters because it is what ends up in the GGUF tensor info. Use the next available value; do not reuse a slot.

In `ggml.c`, add the entry to `type_traits[]`:

```c
[GGML_TYPE_Q3_TOY] = {
    .type_name              = "q3_toy",
    .blck_size              = QK3_TOY,
    .blck_size_interleave   = 0,
    .type_size              = sizeof(block_q3_toy),
    .is_quantized           = true,
    .to_float               = (ggml_to_float_t)   dequantize_row_q3_toy,
    .from_float_ref         = (ggml_from_float_t) quantize_row_q3_toy_ref,
},
```

In `ggml-cpu/ggml-cpu.c`, add the entry to `type_traits_cpu[]`:

```c
[GGML_TYPE_Q3_TOY] = {
    .from_float    = (ggml_from_float_t) quantize_row_q3_toy_ref,
    .vec_dot       = (ggml_vec_dot_t)    ggml_vec_dot_q3_toy_q8_0,
    .vec_dot_type  = GGML_TYPE_Q8_0,
    .nrows         = 1,
},
```

We point `from_float` at the same reference function as `from_float_ref` for now; once we add an imatrix-aware row quantizer in Section 8.7, we will swap that in. The `vec_dot_type` is the format the activation row will be quantized into before this kernel sees it; the runtime will arrange that conversion automatically for any matmul whose weight is `Q3_TOY`.

That is the full registry surface. Two arrays, two new entries each, plus the enum.

## 8.6 GGUF integration and a smoke test

A new ggml type does not automatically have a GGUF code, but it does in practice: the GGUF type code *is* the `ggml_type` enum value. As long as we add the enum value somewhere consistent — which we just did — any tool that writes a tensor with `dtype = GGML_TYPE_Q3_TOY` will produce a GGUF that any tool with the same enum mapping can read.

The catch is that `gguf-py` and `llama.cpp`'s GGUF writer have their own copies of the enum; they need updating too. In `gguf-py/gguf/constants.py` (or its current equivalent), find the `GGMLQuantizationType` enum and add a `Q3_TOY = 31`. In `llama.cpp/src/llama-arch.cpp` and `src/llama-quant.cpp`, add the new ftype string and dispatch code. This part is mechanical and exactly mirrors what was done for the most recently-added type; copying that PR as a reference is the fastest path.

With the registries updated, write a smoke test. Add to `ggml/tests/test-quantize.c` (the file may have been split or renamed; the test directory is the right place):

```c
static void test_q3_toy(void) {
    const int N = QK3_TOY * 8;
    float src[N], dst[N];
    block_q3_toy q[8];

    /* fill with values from a Gaussian-ish distribution */
    for (int i = 0; i < N; i++) src[i] = ((float) (i % 7) - 3.0f) * 0.1f;

    quantize_row_q3_toy_ref(src, q, N);
    dequantize_row_q3_toy(q, dst, N);

    /* reconstruction error should be bounded */
    double mse = 0.0;
    for (int i = 0; i < N; i++) {
        const double e = src[i] - dst[i];
        mse += e * e;
    }
    mse /= N;
    printf("Q3_TOY round-trip MSE = %.6f\n", mse);
    assert(mse < 0.1);
}
```

A round-trip on small synthetic data is the bare minimum. A proper test compares against the reference more rigorously, exercises the boundary cases (all-zero blocks, single-element-positive blocks), and runs the vec_dot against a known-correct fp32 reference.

To run it through a real model: convert TinyStories to fp16 GGUF, then run `llama-quantize` with a custom ftype that maps to Q3_TOY. You can add a new ftype enum value in `llama.cpp/src/llama.h`:

```c
LLAMA_FTYPE_MOSTLY_Q3_TOY = 31,
```

…and a case for it in `llama_tensor_get_type` in `src/llama-quant.cpp` that returns `GGML_TYPE_Q3_TOY` for every weight tensor. The simplest possible recipe: every tensor goes to Q3_TOY, no exceptions. This is intentionally bad (sensitive tensors get the same treatment as everything else) and will produce a noticeably degraded model — which is what we want for the imatrix experiment in the next section.

Quantize and run:

```
$ ./build/bin/llama-quantize models/tinystories-15M-f16.gguf \
                             models/tinystories-15M-Q3_TOY.gguf Q3_TOY
$ ./build/bin/llama-cli -m models/tinystories-15M-Q3_TOY.gguf \
                        -p "Once upon a time" -n 64
```

If you see fluent (if slightly degraded) text, your quant works end to end. If you see gibberish, the most common bug is a mismatched bit-packing between the quantize and dequantize sides — the `qs_byte`, `qs_off`, `qh_byte`, `qh_off` indexing has to agree on both sides. If you see a numeric assertion or NaN, check the all-zero-block path.

> **Warning: the `from_float_ref` vs. `from_float` distinction matters.**
>
> `from_float_ref` is the canonical reference quantizer. It is used by tests and by tools that need bit-exact reproducibility. `from_float` is the optimized version used at runtime; for activation quantization on the hot path, this can be a vectorized version that produces results within float-rounding-error of the reference but not bit-exact. The `from_float_ref` is what `quantize_q3_toy` (the row-aware imatrix-using quantizer) will diverge from when we add it. If your tests compare against `from_float_ref` and the tests pass, but production output differs from your expectation, suspect that `from_float` and `from_float_ref` have diverged in a way the test doesn't catch.

## 8.7 Adding imatrix calibration

The model produced in Section 8.6 will perform poorly. Q3_TOY at 3.5 bpw with min/max calibration is a thin layout, and uncalibrated low-bit quantizers leave a lot of quality on the table. The standard fix is *importance-matrix-aware* calibration: use a small calibration corpus to estimate, for each weight, how much its perturbation matters for the model's output, and choose scales that minimize importance-weighted error rather than uniform error.

The imatrix is computed once, offline, by running calibration text through the unquantized model. For each weight tensor `W ∈ R^{m × n}`, the imatrix entry `imp ∈ R^{n}` records, per input column, the average squared activation magnitude exercising that column. Weights that multiply rarely-large activations have low importance; weights that multiply consistently-large activations have high importance.

The math: instead of choosing `scale` to minimize unweighted block error, we minimize importance-weighted error. For block `i` covering elements `[i*32, (i+1)*32)`:

```
loss(scale) = Σ_j  imp[j] × (x[j] - quant(x[j]; scale))^2

scale*    = argmin_scale  loss(scale)
```

For fixed scale, the inner squared-error term is the standard quantization error; the difference is the per-column weighting. The minimization is performed by a small grid search around the min/max scale, evaluating the weighted MSE at each candidate and picking the best.

The row-aware quantizer signature in ggml takes the imatrix as an extra argument:

```c
size_t quantize_q3_toy(const float * src, void * dst,
                       int64_t nrow, int64_t n_per_row,
                       const float * imatrix);
```

The implementation:

```c
size_t quantize_q3_toy(const float * src, void * dst,
                       int64_t nrow, int64_t n_per_row,
                       const float * imatrix) {
    assert(n_per_row % QK3_TOY == 0);
    const int nb_per_row = n_per_row / QK3_TOY;
    block_q3_toy * y = (block_q3_toy *) dst;

    for (int64_t r = 0; r < nrow; r++) {
        for (int b = 0; b < nb_per_row; b++) {
            const float * xb = src + r * n_per_row + b * QK3_TOY;
            block_q3_toy * yb = y + r * nb_per_row + b;

            // 1. starting point: min/max scale
            float amax = 0.f;
            for (int j = 0; j < QK3_TOY; j++) {
                if (fabsf(xb[j]) > amax) amax = fabsf(xb[j]);
            }
            float best_scale = amax / 3.5f;

            // 2. grid search around the starting scale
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
                        const float dq = s * (float) (code - 4);
                        const float d  = xb[j] - dq;
                        const float w  = imatrix[b * QK3_TOY + j];
                        err += w * d * d;
                    }
                    if (err < best_err) { best_err = err; best_scale = s; }
                }
            }

            // 3. quantize with the chosen scale (same packing as before)
            const float inv_scale = best_scale > 0.f ? 1.f / best_scale : 0.f;
            yb->d = GGML_FP32_TO_FP16(best_scale);
            memset(yb->qh, 0, sizeof(yb->qh));
            memset(yb->qs, 0, sizeof(yb->qs));
            for (int j = 0; j < QK3_TOY; j++) {
                int code = (int) roundf(xb[j] * inv_scale) + 4;
                if (code < 0) code = 0;
                if (code > 7) code = 7;
                const int qs_byte = j / 4, qs_off = (j % 4) * 2;
                const int qh_byte = j / 8, qh_off = j % 8;
                yb->qs[qs_byte] |= (code & 0x3) << qs_off;
                yb->qh[qh_byte] |= ((code >> 2) & 0x1) << qh_off;
            }
        }
    }

    return nrow * nb_per_row * sizeof(block_q3_toy);
}
```

The grid is small — 17 candidates from 0.84× to 1.16× of the min/max scale — but enough to recover most of the available quality. Production K-quant code uses larger grids and more sophisticated objective functions (including Hessian-derived weighting); the structure is the same.

To collect an imatrix for a real model: `llama-imatrix` is the tool. It takes a model and a calibration corpus (the standard one is `wiki.train.raw`, around 100 MB of WikiText), runs forward passes, accumulates per-tensor importance, and writes a `.imatrix` file. `llama-quantize` can then take that `.imatrix` and pass it through to the row-quantizer:

```
$ ./build/bin/llama-imatrix \
       -m models/tinystories-15M-f16.gguf \
       -f corpus/wiki.train.raw -o tinystories.imatrix

$ ./build/bin/llama-quantize \
       --imatrix tinystories.imatrix \
       models/tinystories-15M-f16.gguf \
       models/tinystories-15M-Q3_TOY-imatrix.gguf Q3_TOY
```

Now compare: load the uncalibrated and the calibrated Q3_TOY models, run perplexity on a held-out corpus, look at the difference. On typical setups, imatrix-calibrated low-bit quants improve perplexity by 5–25% over their min/max counterparts. The improvement is biggest for the most aggressive quants (where the bit budget is tightest) and smallest near 8 bits (where the bit budget is comfortable already).

## 8.8 Validation: comparing against fp16

The final discipline before believing anything about a new quant: validate against a known-good reference. Three checks are worth doing.

**Per-tensor reconstruction error.** For each weight tensor in your quantized model, dequantize it back to fp32 and compute the mean squared error against the original fp16 tensor. Plot the distribution. On a working quant, the per-tensor MSE distribution should be unimodal and bounded; outlier tensors with much-larger MSE point to either a sensitive tensor that the recipe should protect or a bug in the kernel for that tensor's shape.

**Per-token logit divergence.** Run both the fp16 model and the quantized model on the same prompts and compare the output logits at the last position. The KL divergence between fp16 and quantized outputs should be small — typically below 0.1 nats for a well-calibrated 4-bit quant, below 1.0 nats for an aggressive 2-bit quant. If your KL is very large, you have a bug in calibration or a recipe that's too aggressive.

**Perplexity, on a real corpus.** This is the standard end-to-end metric. `llama-perplexity` reads a corpus file and computes the cross-entropy of the next-token prediction; lower is better. A new quant should be compared against (a) the fp16 baseline, (b) at least one production quant of similar bit budget. For Q3_TOY at 3.5 bpw, the natural comparisons are `Q3_K_S` (3.4 bpw) and `IQ3_XXS` (3.06 bpw). Expect Q3_TOY to be competitive with Q3_K_S after imatrix calibration and to lose noticeably to IQ3_XXS — which has a learned codebook that Q3_TOY lacks.

If your quant fails any of these checks, the bug is almost always in one of three places: bit packing (most common), scale handling (next most common), or sign extension somewhere in the int accumulator (rare but nasty). The fix discipline is to add a unit test for the failing case, fix the bug, and then re-run the perplexity comparison.

## 8.9 What real PRs look like

A new quant landing in ggml is a multi-week affair. The pattern across recent merges:

1. **Discussion issue** explaining the proposed format, why it is interesting, and what the bit/quality trade-off looks like in the proposer's measurements.
2. **Initial PR** with reference quantize, reference dequantize, vec_dot, registry entries, and a simple unit test. Reviewers focus on the layout and on whether the format is genuinely new (not redundant with existing options).
3. **CPU SIMD** — vectorized versions of the vec_dot for AVX2, AVX-512, NEON. Often a separate follow-up PR.
4. **CUDA** — a CUDA kernel for the new format. Usually a separate PR with its own reviewer.
5. **Metal, Vulkan, SYCL** — shaders for each. These tend to land slowly, opportunistically, by maintainers of those backends.
6. **GGUF integration** — tooling updates to `gguf-py`, `llama-quantize`, and the metadata writer.
7. **Quality benchmarks** — perplexity comparisons, posted in the PR, against the relevant existing quants.
8. **Recipe integration** — if the new format is expected to be used in a `_M`/`_L` recipe, the recipe code in `llama-quant.cpp` is updated.

The whole arc takes weeks to months and involves several dozen comments. The reviewers care most about: layout sanity (will this vectorize?), quality (does it actually beat existing options at this bit budget?), and code hygiene (does it follow conventions, does it pass CI?). A new format that can match an existing one's quality is interesting only if it has some *other* virtue — better SIMD layout, better fit for a specific architecture, better imatrix sensitivity. A new format that loses on every axis lands as a teaching exercise, not as a merge.

The takeaway is sobering and useful: writing a quant is most of a chapter; *getting one merged* is mostly about evidence, not code.

## 8.10 Where we are

You have, in this chapter, designed a small quantization format, implemented its reference quantize/dequantize and a CPU vec_dot, plugged it into the type registries, integrated it with GGUF, run it through a real model, and improved it with imatrix calibration. Along the way you have touched every interface a real quant has to satisfy.

The code in this chapter is not optimized. The vec_dot is a scalar inner loop; the bit packing is unrolled by hand rather than vectorized; the scale grid search is linear. Chapter 10 will take this same kernel and SIMD-vectorize it for AVX-512 and NEON, comparing against ggml's existing optimized paths.

Before that, Part IV's first chapter — Chapter 9 — looks at the CPU backend itself: the dispatch table, the thread pool, the per-op compute functions that call vec_dots like the one we just wrote. The CPU backend is ggml's largest single backend in code, and understanding its structure pays off across every quant we have just discussed.

---

## Sidebars

> **Tip: structure your initial PR for review, not for completeness.**
>
> The most successful "new quant" PRs land the reference paths and the type registry entries first, with a clear set of benchmarks attached, *before* writing CUDA or NEON kernels. This lets reviewers focus on the format itself — is the bit layout sane, does the math hold up, is the calibration sound — without being distracted by parallel kernels they'd rather review separately. CUDA, Metal, and Vulkan PRs land afterward, often by different reviewers. A 5,000-line PR with everything in it is slow to review; three 1,500-line PRs landed sequentially are fast. We will see this same pattern with backends in Chapter 13.

> **Note: imatrix and quality reproducibility.**
>
> Quants produced with an imatrix are reproducible only if the imatrix itself is reproducible. Same model, same calibration corpus, same code → same imatrix. This is why published GGUFs increasingly include the imatrix used to produce them (or a pointer to the calibration corpus) in the model card. If you ship a quantized model in production, save the imatrix alongside the GGUF; rerunning the quantization six months from now without it will produce slightly different weights and slightly different output.

> **Going Deeper: bit packing on big-endian architectures.**
>
> Our Q3_TOY layout is implicitly little-endian: the bytes assemble bits in a specific order, and on a big-endian machine the same in-memory bytes would decode to different codes. ggml's GGUF format supports a big-endian flavor, and if a quant is to work in that flavor, the bit-packing has to be either endian-independent (most layouts, including ours, are — bytes contain bits, not larger primitives) or explicitly handled at load time. Q3_TOY happens to be safe because it never reinterprets multi-byte primitives across the bit-packed boundary. Some quants are not, and there are dedicated byteswap routines in the GGUF reader for them. If you write a new quant, prefer the safe shape and avoid casting `qs` to `uint32_t *` for "fast" lane decoding — it works on x86 and ARM, but trips up on big-endian machines.

---

## Exercises

1. **Implement Q3_TOY end to end.** Follow the chapter: add the struct, the reference quantize/dequantize, the vec_dot, the registry entries, and the GGUF code. Write the smoke test from Section 8.6 and confirm round-trip MSE bounded. This exercise is the chapter; do it once, even if you abandon the result.

2. **Quality comparison.** Run perplexity on TinyStories at fp16, Q4_0, Q3_K_S, and Q3_TOY (without imatrix) and Q3_TOY (with imatrix). Tabulate. The Q3_TOY-with-imatrix should fall between Q3_K_S and Q4_0. If it does not, debug.

3. **Profile the vec_dot.** Run `llama-bench` on Q4_0 and on Q3_TOY for the same model. The Q3_TOY tokens-per-second number will be much lower because the vec_dot is scalar. Estimate, from Chapter 4's roofline arithmetic, what the speed *should* be if the vec_dot were fully memory-bound; the gap is the cost of a scalar implementation. Chapter 10 closes that gap.

4. **Investigate a sensitive tensor.** Quantize a Llama-3-8B (if you have the resources) to Q3_TOY with a uniform recipe. Run perplexity. Now make a `Q3_TOY_M` recipe that bumps `attn_v.weight` and `ffn_down.weight` to Q6_K. Run perplexity again. Quantify the improvement and compare it to the size cost. This is exactly the experiment that motivates the `_M` recipes in Chapter 7.

5. **Read a real PR.** Find the most recent PR in `llama.cpp` or `ggml` that added a new quantization type. Read the diff in full. Identify each interface from this chapter — reference quantize, dequantize, vec_dot, type registry entries, GGUF integration, tests — and check them off. Then look at the discussion: what did reviewers care about? What changed during review? This exercise is the most valuable single way to understand how the project actually maintains its quality bar.
