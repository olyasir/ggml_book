# Chapter 10. SIMD Intrinsics: AVX-512, AVX2, NEON, SVE, and RVV

This is the chapter the rest of the book points at. Quantization formats exist so that aggressive SIMD code can run on quantized weights. The CPU backend's structure exists so that those SIMD kernels can be cleanly dispatched. The benchmarking discipline from Chapter 2 exists so that you can tell whether your SIMD code is actually fast. All of it converges on a small number of inner loops — the *vec_dot* kernels — which are where the bytes meet the metal.

This chapter is in two parts. The first half is a SIMD primer aimed at readers who have not written intrinsics before; we will introduce vector registers, walk the x86 and ARM evolutions, explain dot-product instructions, and look at variable-length vector ISAs. The second half puts the primer to use: we will hand-vectorize the `Q4_0 × Q8_0` dot product in AVX2, AVX-512, and NEON, side by side, and then look at how ggml's real kernels extend the same pattern across the rest of the quant zoo.

If you have written intrinsics before, skim Sections 10.1 through 10.5 and start at Section 10.6.

## 10.1 The vector mental model

A SIMD instruction does the same arithmetic operation on several values at once. Where a scalar add takes two 32-bit floats and produces one 32-bit float, a SIMD add might take two registers of *eight* 32-bit floats each and produce a register of eight floats — eight scalar adds for the price of one instruction.

The values share a register. On x86, the relevant registers are 128 bits wide (`xmm0`...`xmm15`, with SSE), 256 bits (`ymm0`...`ymm15`, with AVX/AVX2), or 512 bits (`zmm0`...`zmm31`, with AVX-512). On ARM, NEON registers are 128 bits (`v0`...`v31`); SVE registers are variable width (128 to 2048 bits depending on the chip). RISC-V Vector also uses variable width. A register's interpretation depends on the instruction: a 256-bit AVX register can be eight `f32`, sixteen `f16`, four `f64`, thirty-two `u8` lanes — the bytes are the same; the operation chooses how to slice them.

Three primitive operations matter for ggml's hot loops:

- **Load and store.** Read or write a contiguous block of memory into or out of a vector register. Almost every SIMD loop starts and ends with one of these.
- **Element-wise arithmetic.** Add, subtract, multiply, fused-multiply-add (FMA), bitwise AND/OR, shift. The same operation applied to corresponding lanes.
- **Cross-lane operations.** Permute, shuffle, reduce, dot product. These touch lanes in a non-uniform way and are where the architectures differ most.

The first two are easy. The third is where the speedups live.

A SIMD register is not a primitive in C; the C type system has no native concept of "256-bit value." Each architecture exposes its registers as a compiler-defined intrinsic type: `__m256` (AVX), `__m512i` (AVX-512 integer), `float32x4_t` (NEON), `svfloat32_t` (SVE). You declare a variable of one of these types, pass it to intrinsic functions like `_mm256_loadu_ps` or `vld1q_f32`, and the compiler generates the corresponding machine instruction. The mental model is "C-with-vector-types"; the syntax is verbose but legible once you have done a few.

```c
/* fp32 dot product, AVX2, the simplest possible SIMD loop */
float dot_avx2(const float * x, const float * y, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 a = _mm256_loadu_ps(x + i);
        __m256 b = _mm256_loadu_ps(y + i);
        acc = _mm256_fmadd_ps(a, b, acc);    /* acc += a * b */
    }
    /* horizontal sum: collapse 8 lanes into 1 */
    float buf[8];
    _mm256_storeu_ps(buf, acc);
    float s = 0.f;
    for (int i = 0; i < 8; i++) s += buf[i];
    return s;
}
```

That is one of the simpler SIMD loops you will read in ggml — fp32 against fp32, no quantization, no bit packing. Eight FMAs per instruction, plus a horizontal reduction at the end. It is roughly 5× faster than the scalar version on a modern x86 chip. The quantized loops are more elaborate, but the shape is the same: load, do work in lanes, accumulate in lanes, reduce at the end.

> **Note: aligned vs. unaligned loads.**
>
> Modern x86 and ARM treat `_mm256_loadu_ps` (unaligned) and `_mm256_load_ps` (aligned, requiring 32-byte alignment) the same on the hot path; the unaligned variant carries no penalty when the address happens to be aligned. The library uses unaligned loads everywhere, which is the correct default — alignment guarantees from upstream are easy to violate accidentally, and the cost of always-unaligned is zero on machines manufactured in the last decade. On older chips (pre-Haswell, pre-Cortex-A57), unaligned loads were slower; if you target those, you may need aligned variants. For ggml's target audience, you don't.

## 10.2 The x86 evolution

x86 SIMD has accreted in roughly six generations, each adding instructions that matter for inference workloads. Knowing which generation introduced which feature is useful when reading `#ifdef __AVX2__`-style code.

**SSE (1999) and SSE2 (2001).** 128-bit `xmm` registers, basic element-wise float and integer operations. The baseline for "x86 has SIMD." Modern ggml builds assume at least SSE4.2; nobody targets pre-SSE x86 anymore.

**SSE4.1 / SSE4.2 (2007).** Added a long tail of useful instructions: `pmulld` (32-bit integer multiply), `phminposuw` (horizontal min for unsigned 16-bit), `pshufb` (byte shuffle within a 128-bit register). The byte shuffle is critical for table lookups — it is how the I-quant codebooks get accessed at speed.

**AVX (2011).** 256-bit `ymm` registers, but only for floating-point operations. Integer SIMD in AVX-1 still used 128-bit `xmm`. This is why some ggml integer kernels look split: the load was `xmm`-wide because that's all AVX-1 had.

**AVX2 (2013).** 256-bit integer SIMD. Critical instructions: `vpaddb`, `vpsubb` (256-bit byte ops), `vpshufb` (byte shuffle within each 128-bit lane), `vpmaddubsw` (multiply unsigned-byte × signed-byte, sum pairs into int16), `vpmaddwd` (multiply int16 × int16, sum pairs into int32). The combination of `vpmaddubsw` + `vpmaddwd` is the int8 dot-product idiom that drives every quantized matmul on AVX2.

**FMA (2013, paired with AVX2).** Fused multiply-add: `_mm256_fmadd_ps(a, b, c)` computes `a*b + c` in one instruction with one rounding. Higher accuracy than `mul`+`add`, and twice the throughput. Every dot product in ggml uses FMA on AVX2+ targets.

**AVX-512 (2017).** 512-bit `zmm` registers, eight more registers (`zmm16`...`zmm31`), masked operations (every instruction can take a mask register that gates per-lane execution), conflict detection. AVX-512 is fragmented: there is the base `AVX-512F`, plus extensions like `AVX-512BW` (byte/word), `AVX-512VBMI` (better byte permutes), `AVX-512VNNI` (int8 dot-product), and `AVX-512BF16` (bf16 arithmetic). Different chips have different subsets; the ggml build system has flags for each (`GGML_AVX512`, `GGML_AVX512_VBMI`, `GGML_AVX512_VNNI`, `GGML_AVX512_BF16`).

**AVX-VNNI (2021, on consumer chips).** The AVX-512 VNNI dot-product instruction (`vpdpbusd` — multiply unsigned-byte by signed-byte and accumulate four-at-a-time into an int32) backported to 256-bit width. This is in newer Intel and AMD chips and, when available, replaces the `vpmaddubsw + vpmaddwd` pair with a single instruction. A meaningful speedup on quantized matmul.

**AMX (2023).** Advanced Matrix Extensions: tile registers (1024 bytes of 16×64 byte storage) plus instructions that perform matrix multiplications on those tiles. AMX targets large-batch inference and is where Intel hopes to beat NVIDIA on certain workloads. ggml has AMX support for some quants and BLAS-style matmuls; see `ggml-cpu/amx/` for the implementations. AMX is potentially a step-change for prompt processing on Intel chips; for token generation (memory-bound), it does not change much.

The key insight: AVX2's `vpmaddubsw + vpmaddwd` pair is what makes 4-bit-weight × 8-bit-activation matmul fast on every Intel and AMD chip from 2013 onward. AVX-VNNI's `vpdpbusd` makes it faster still. AVX-512 VNNI extends both to 512-bit registers. Each generation halves the number of cycles needed for the same dot product.

> **Tip: how to know what your CPU has.**
>
> On Linux: `cat /proc/cpuinfo | grep flags | head -1`. Look for `avx2`, `avx512f`, `avx512_vnni`, `avx_vnni`, `f16c`, `fma`. On macOS Apple Silicon, none of those apply; you have NEON instead (and what flavor depends on the chip generation). On Windows, the `coreinfo` tool from Sysinternals or `Get-WmiObject` can list extensions. Cross-reference against your ggml build flags to make sure you are getting what you paid for.

## 10.3 ARM NEON and beyond

ARM's SIMD path is shorter and more uniform than x86's, partly because ARM is more recent in the high-performance computing space and partly because Apple's adoption of ARM standardized on a particular subset.

**NEON.** ARM's baseline SIMD ISA, originally designed for media workloads on phones. 128-bit registers (`v0`...`v31`), with intrinsics named `vXXXq_TYPE` ("q" for "quad-word", i.e., 128-bit; types like `s8`, `u8`, `s16`, `f32`, `f16`). The intrinsic header is `arm_neon.h`. NEON is the SIMD ISA on every ARM Cortex-A core from the Cortex-A8 (2005) onward, on every Apple A and M chip, on every Snapdragon, and on the various ARM-based servers (Graviton, Ampere, Grace).

**FP16 arithmetic.** ARMv8.2-A added the ability to do arithmetic on `f16` directly (not just convert to/from `f32`). On Apple Silicon and most server-grade ARM chips this is on; on older Cortex-A chips it may not be.

**DotProd (FEAT_DotProd).** ARMv8.4-A added the int8 dot-product instructions: `vdotq_s32` (and unsigned variants). These are the direct analogue of AVX-VNNI's `vpdpbusd` — multiply four pairs of int8s, accumulate four-at-a-time into an int32. Available on every Apple M-series chip from M1 onward, and on most modern server-grade ARM cores. ggml builds detect this with `__ARM_FEATURE_DOTPROD` and switch in the dot-product path.

**SVE and SVE2.** Scalable Vector Extension: variable-length vectors from 128 to 2048 bits, with code that does not need to know the actual width. The same instruction works on a Fujitsu A64FX (512-bit SVE) and an AWS Graviton 3 (256-bit SVE). The intrinsics use `sv` types and predicates. SVE is more common on server-class ARM than on Apple chips; ggml has SVE paths under conditional compilation.

**SME (Scalable Matrix Extension).** ARM's matrix-tile equivalent to Intel's AMX. Recent. ggml is gaining SME support; expect to see it in production over the next year or two.

The NEON dot product:

```c
/* fp32 dot product, NEON, the simplest possible SIMD loop */
float dot_neon(const float * x, const float * y, int n) {
    float32x4_t acc = vdupq_n_f32(0.f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t a = vld1q_f32(x + i);
        float32x4_t b = vld1q_f32(y + i);
        acc = vfmaq_f32(acc, a, b);          /* acc += a * b */
    }
    return vaddvq_f32(acc);                  /* horizontal sum */
}
```

Note `vaddvq_f32` — a single instruction for horizontal sum, more elegant than x86's "store and scalar reduce" idiom. NEON has horizontal reductions for several common cases; AVX has fewer.

## 10.4 The dot-product instruction, in detail

The single biggest performance lever for quantized inference is the int8 dot-product instruction. It deserves a closer look.

The classical AVX2 idiom for computing `Σ a_i * b_i` where `a` is unsigned 8-bit and `b` is signed 8-bit:

```c
__m256i a   = _mm256_loadu_si256(...);    /* 32 unsigned bytes */
__m256i b   = _mm256_loadu_si256(...);    /* 32 signed bytes */
__m256i p16 = _mm256_maddubs_epi16(a, b); /* 16 int16: pairs added */
__m256i p32 = _mm256_madd_epi16(p16, ones16); /* 8 int32: pairs added again */
__m256i acc = _mm256_add_epi32(acc, p32); /* accumulate into int32 vector */
```

Two pairs of instructions, one for the multiply-sum and one for the further accumulation, plus an `_mm256_set1_epi16(1)` set up outside the loop. The throughput is something like 2 cycles per 32-byte vector on Skylake-class chips.

The AVX-VNNI replacement:

```c
__m256i acc = _mm256_dpbusd_epi32(acc, a, b);
```

One instruction. Same throughput. Less register pressure (the `ones16` vector is gone). This is the difference AVX-VNNI buys.

The NEON DotProd equivalent:

```c
int32x4_t acc = vdotq_s32(acc, a, b);
```

Same shape, NEON version, signed-by-signed instead of unsigned-by-signed. On Apple M1+ this is a single-cycle instruction.

The presence or absence of these instructions is the single biggest variable in ggml's CPU performance across machines. A laptop with AVX-VNNI runs quantized inference 30–50% faster than the same laptop without it, on the exact same model and quant, because the inner loops shrink by an instruction. The ggml build system detects the feature at compile time, and there are runtime-dispatch paths for shipping binaries that don't know the target.

## 10.5 Variable-length vectors: SVE and RVV

A small but consequential digression: not every SIMD architecture has a fixed register width.

ARM's SVE and RISC-V's RVV both use *variable-length* vectors. The same compiled binary runs on a chip with 128-bit vectors and on a chip with 1024-bit vectors; the loop strides itself by whatever width the hardware reports. The intrinsics look slightly different — there's a "current vector length" set with an instruction (`whilelt` in SVE, `vsetvli` in RVV), and the loop is structured around that length:

```c
/* RVV: fp32 dot product */
float dot_rvv(const float * x, const float * y, int n) {
    vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.f, __riscv_vsetvlmax_e32m1());
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t a = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t b = __riscv_vle32_v_f32m1(y + i, vl);
        acc = __riscv_vfmacc_vv_f32m1(acc, a, b, vl);
        i += vl;
    }
    /* horizontal sum via reduction */
    vfloat32m1_t zero = __riscv_vfmv_v_f_f32m1(0.f, __riscv_vsetvlmax_e32m1());
    vfloat32m1_t r    = __riscv_vfredusum_vs_f32m1_f32m1(acc, zero, __riscv_vsetvlmax_e32m1());
    return __riscv_vfmv_f_s_f32m1_f32(r);
}
```

The syntax is heavier, but the result is one binary that runs efficiently on a wide range of hardware. SVE was designed for ARM HPC; RVV is the RISC-V community's bet on the same idea. ggml supports both, and the variable-length loops in `ggml-cpu/arch/riscv/` and the SVE paths in `ggml-cpu/arch/arm/` show how the patterns work in practice.

For the rest of this chapter we will focus on fixed-width SIMD (AVX2, AVX-512, NEON), which is what most readers will encounter first. The variable-length path is conceptually similar; the loop control is different.

## 10.6 Hand-vectorizing `Q4_0 × Q8_0`

Now the productive part. We will write the int8 dot product for `Q4_0` weights against `Q8_0` activations in three architectures, side by side. This is the kernel that drives token generation for `Q4_0`-quantized models, and it is structurally similar to the kernels for every other quantized format.

The math, recapped from Chapter 7. Per block of 32 elements:

```
Q4_0 weight i:    w_i = scale_w × (qw_i - 8)              qw_i ∈ [0, 15]
Q8_0 activation i: a_i = scale_a × qa_i                   qa_i ∈ [-128, 127]
dot product over 32 elements:
    s = scale_w × scale_a × Σ (qw_i - 8) × qa_i
      = scale_w × scale_a × (Σ qw_i × qa_i  −  8 × Σ qa_i)
```

Two int sums per block, one float multiply at the end. We can compute the second sum (`Σ qa_i`) once per block when we quantize the activation; it is what `block_q8_0` does *not* store but `block_q8_K` does. For `Q4_0`-against-`Q8_0`, we pay the activation sum per block.

In practice, the production kernel folds the `−8 × Σ qa_i` term into a precomputed activation sum (`bsums`), making the inner loop a pure unsigned-byte × signed-byte dot product. We will write the version that computes both sums for clarity, then note the optimization.

### 10.6.1 AVX2

```c
float dot_q4_0_q8_0_avx2(int n, const block_q4_0 * x, const block_q8_0 * y) {
    const int nb = n / QK4_0;
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; i++) {
        /* 1. unpack the 32 4-bit weights into 32 signed bytes (range -8..7) */
        const __m128i qs_packed = _mm_loadu_si128((const __m128i *) x[i].qs); /* 16 bytes */
        const __m256i qs_low  = _mm256_and_si256(_mm256_cvtepu8_epi16(qs_packed),
                                                 _mm256_set1_epi16(0x0F));
        /* qs_low: 16 int16 lanes, each holding low nibble of qs[j] (range 0..15) */

        const __m256i qs_high = _mm256_srli_epi16(_mm256_cvtepu8_epi16(qs_packed), 4);
        /* qs_high: 16 int16 lanes, each holding high nibble of qs[j] (range 0..15) */

        /* combine into 32 bytes: low nibbles in lanes [0..15], high in [16..31] */
        __m256i qw = _mm256_packus_epi16(qs_low, qs_high);
        /* center: subtract 8 */
        qw = _mm256_sub_epi8(qw, _mm256_set1_epi8(8));
        /* qw is now 32 signed int8 weights in [-8, 7] */

        /* 2. load the 32 int8 activations */
        const __m256i qa = _mm256_loadu_si256((const __m256i *) y[i].qs);

        /* 3. int8 dot product → int32 vector
              The classical AVX2 idiom: maddubs + madd. */
        const __m256i absqw = _mm256_abs_epi8(qw);              /* unsigned */
        const __m256i sgn   = _mm256_sign_epi8(qa, qw);         /* signed activation */
        const __m256i p16   = _mm256_maddubs_epi16(absqw, sgn); /* 16 int16 partials */
        const __m256i p32   = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
        /* p32: 8 int32 lanes summing pairs */

        /* 4. apply per-block scales and accumulate as float */
        const float scale_w = GGML_FP16_TO_FP32(x[i].d);
        const float scale_a = GGML_FP16_TO_FP32(y[i].d);
        const __m256 d = _mm256_set1_ps(scale_w * scale_a);
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p32), acc);
    }

    /* 5. horizontal reduction */
    return hsum_float_8(acc);   /* helper: sum 8 fp32 lanes into 1 */
}
```

Walk it slowly. The 4-bit weights live two-per-byte in `x[i].qs`; we load all 16 bytes, expand to 32 int16 lanes (so we can mask the low nibble cleanly), shift to get the high nibble, and pack the two halves together into 32 signed bytes by subtracting 8. Then the AVX2 idiom for int8 dot product produces an int32 vector. Convert to fp32, multiply by the per-block scale, accumulate. Six instructions in the hot loop after the loads, plus a couple of nibble-unpacking shuffles outside the dot product itself.

The `_mm256_abs_epi8` / `_mm256_sign_epi8` trick converts a signed-byte × signed-byte into an unsigned-byte × signed-byte for `vpmaddubsw`'s benefit. It is two extra instructions and a wash on most chips; the version in production ggml has alternatives that avoid the trick.

The hot loop runs about 8 cycles per block on a modern Skylake-class chip. A block is 32 elements; the bandwidth-derived bound for memory-bound inference is comparable, so this kernel runs at the roofline. On AVX-VNNI hardware, the `maddubs + madd` pair is replaced with a single `_mm256_dpbusd_epi32`, saving 1–2 cycles per block, which translates to a 10–20% throughput gain on token generation.

### 10.6.2 AVX-512

```c
float dot_q4_0_q8_0_avx512(int n, const block_q4_0 * x, const block_q8_0 * y) {
    const int nb = n / QK4_0;
    __m512 acc = _mm512_setzero_ps();

    /* Process two blocks per iteration: 64 weights + 64 activations = 1 zmm load each */
    for (int i = 0; i < nb; i += 2) {
        /* loads */
        const __m256i qs_pkd = _mm256_loadu_si256((const __m256i *) x[i].qs);
        /* qs_pkd: 32 bytes = 64 nibbles (two blocks) */

        /* unpack to 64 int8 weights, signed */
        const __m512i qw_lo = _mm512_and_si512(_mm512_cvtepu8_epi16(qs_pkd),
                                                _mm512_set1_epi16(0x0F));
        const __m512i qw_hi = _mm512_srli_epi16(_mm512_cvtepu8_epi16(qs_pkd), 4);
        __m512i qw = _mm512_packus_epi16(qw_lo, qw_hi);
        qw = _mm512_sub_epi8(qw, _mm512_set1_epi8(8));

        /* activations */
        const __m512i qa = _mm512_loadu_si512((const __m512i *) y[i].qs);

        /* dot product — AVX-512 VNNI single instruction */
        __m512i p32 = _mm512_setzero_si512();
        p32 = _mm512_dpbusd_epi32(p32, _mm512_abs_epi8(qw),
                                       _mm512_sign_epi8(qa, qw));

        /* p32 has 16 int32 lanes; group every 8 by block */
        /* per-block scales: pull from x[i].d, x[i+1].d, y[i].d, y[i+1].d */
        const float dw0 = GGML_FP16_TO_FP32(x[i].d), dw1 = GGML_FP16_TO_FP32(x[i+1].d);
        const float da0 = GGML_FP16_TO_FP32(y[i].d), da1 = GGML_FP16_TO_FP32(y[i+1].d);

        /* pack 8 lanes for block 0 with scale dw0*da0, and 8 for block 1 with dw1*da1 */
        __m512 d = _mm512_setr_ps(dw0*da0, dw0*da0, dw0*da0, dw0*da0,
                                  dw0*da0, dw0*da0, dw0*da0, dw0*da0,
                                  dw1*da1, dw1*da1, dw1*da1, dw1*da1,
                                  dw1*da1, dw1*da1, dw1*da1, dw1*da1);
        acc = _mm512_fmadd_ps(d, _mm512_cvtepi32_ps(p32), acc);
    }

    return _mm512_reduce_add_ps(acc);
}
```

Twice the lane width, two blocks per iteration, one VNNI instruction per dot product. On a chip with AVX-512 VNNI (Cascade Lake, Ice Lake, AMD Zen 4+), this is roughly twice the throughput of the AVX2 version. Notice `_mm512_reduce_add_ps` — a single horizontal reduction, no manual unroll needed.

### 10.6.3 NEON (with DotProd)

```c
float dot_q4_0_q8_0_neon(int n, const block_q4_0 * x, const block_q8_0 * y) {
    const int nb = n / QK4_0;
    float32x4_t acc = vdupq_n_f32(0.f);

    for (int i = 0; i < nb; i++) {
        /* unpack 32 4-bit weights into 32 signed bytes */
        const uint8x16_t qs_pkd = vld1q_u8(x[i].qs);
        const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
        const int8x16_t  qw_lo = vreinterpretq_s8_u8(vandq_u8(qs_pkd, mask_lo));
        const int8x16_t  qw_hi = vreinterpretq_s8_u8(vshrq_n_u8(qs_pkd, 4));
        const int8x16_t  qw0   = vsubq_s8(qw_lo, vdupq_n_s8(8));
        const int8x16_t  qw1   = vsubq_s8(qw_hi, vdupq_n_s8(8));

        /* load 32 int8 activations */
        const int8x16_t qa0 = vld1q_s8(y[i].qs +  0);
        const int8x16_t qa1 = vld1q_s8(y[i].qs + 16);

        /* int8 dot product, four pairs at a time, into int32 lanes */
        int32x4_t p = vdupq_n_s32(0);
        p = vdotq_s32(p, qw0, qa0);
        p = vdotq_s32(p, qw1, qa1);
        /* p has 4 int32 lanes summing 8 input bytes each */

        /* apply scales and accumulate */
        const float scale = GGML_FP16_TO_FP32(x[i].d) * GGML_FP16_TO_FP32(y[i].d);
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), scale);
    }

    return vaddvq_f32(acc);
}
```

The NEON version is, in some ways, the cleanest of the three. `vdotq_s32` does the int8 dot product directly; no `maddubs + madd` dance. The horizontal sum at the end is one instruction. Apple Silicon runs this kernel at close to memory bandwidth and represents one of the cleanest ggml backends to read.

For chips without DotProd — older ARM Cortex-As, the original Raspberry Pi — the kernel falls back to a `vmlal_s8` chain that multiplies int8s into int16s and accumulates. It is several times slower; if you are running ggml on hardware that old, the gap is one of the visible costs.

### 10.6.4 Side by side

| Architecture | Core inner loop | Cycles per 32-element block | Memory bandwidth utilization |
|---|---|---|---|
| Scalar fallback | for-loop, no SIMD | ~64 | low — compute-bound |
| AVX2 | maddubs + madd | ~6–8 | ~70% of L1 limit |
| AVX2 + AVX-VNNI | dpbusd | ~5–6 | ~85% of DRAM BW for tg |
| AVX-512 + VNNI | dpbusd at 64-byte width | ~3–4 | DRAM-limited |
| NEON | vmlal_s8 chain | ~12 | ~50% of DRAM BW |
| NEON + DotProd | vdotq_s32 | ~4 | DRAM-limited |

The numbers are approximate; absolute values vary by exact chip generation, micro-architecture, and surrounding code. The pattern is universal: each generation of dot-product instruction roughly halves the cycle cost of the kernel, and at the highest tier the kernel is bound by memory bandwidth, not compute.

This is the headline result of the SIMD work in ggml. On hardware with the modern dot-product instruction (any laptop from 2020 onward, any Apple Silicon, any decent ARM server), the inner loops are not the bottleneck — the *bandwidth* is, and there is no kernel-level speedup left to find. On older hardware the kernels themselves still have cycles to give back, and the architecture-specific paths in `ggml-cpu/arch/` are where they are wrung out.

## 10.7 The `ggml_vec_dot_q*_q8_*` family

The kernel we just wrote covers `Q4_0`. ggml has analogous kernels for every quant in the zoo. A non-exhaustive tour:

- `ggml_vec_dot_q4_0_q8_0` — the one we just wrote.
- `ggml_vec_dot_q4_1_q8_1` — Q4_1's asymmetric variant. Carries an extra per-block `min` term that has to be folded in.
- `ggml_vec_dot_q5_0_q8_0` — Q5_0; assembles the 5-bit code from the high-bit field and the low-nibble field, then proceeds as Q4_0.
- `ggml_vec_dot_q4_K_q8_K` — Q4_K against Q8_K. The hierarchical scale layout makes the per-block math more elaborate; the inner per-sub-block loop is similar in shape to Q4_0.
- `ggml_vec_dot_q6_K_q8_K` — Q6_K. Wider codes, separate ql and qh fields, signed sub-block scales.
- `ggml_vec_dot_iq2_xxs_q8_K` — IQ2_XXS. Each 16-bit code looks up 8 weights from the lattice; the lookup uses `vpshufb` (x86) or `vqtbl1q_s8` (NEON) to gather lattice entries into vector lanes.
- `ggml_vec_dot_iq4_nl_q8_0` — IQ4_NL. Codebook lookup via the same shuffle pattern as IQ2_XXS, into a 16-entry signed-byte table.

The pattern repeats: load weights, unpack/decode codes, load activations, int8 dot product, apply scales. The variation is in the unpack/decode stage. Every quant has its own unpack idiom, tuned to its bit layout and the available SIMD shuffles.

The architecture-specific files — `ggml-cpu/arch/x86/quants.c`, `ggml-cpu/arch/arm/quants.c`, similarly for SVE, RVV, AMX — together comprise some of the densest code in ggml. They are also some of the best-documented in inline comments, because the maintainers know exactly how tricky they are. Reading one or two end-to-end is the most productive single way to sharpen your intrinsics intuition.

## 10.8 Benchmarking SIMD code

A correct kernel that you cannot measure is not yet useful. Two pieces of discipline matter for SIMD work specifically.

**Isolate the kernel.** A tokens-per-second number from `llama-bench` measures the entire forward pass; speedups in a single kernel may or may not show up at that level depending on how much of the run that kernel was. For kernel-level work, write a microbenchmark that calls only the kernel, in a tight loop, on aligned data of a representative size. The companion repository's `bench/bench_kernel.c` is a starting point. Run that microbenchmark across implementations and report cycles per element.

**Watch what the compiler is doing.** GCC and clang with `-O3 -march=native` are aggressive: they will sometimes vectorize a scalar loop you wrote without you realizing, sometimes mis-vectorize, sometimes fail to vectorize a SIMD-by-intrinsics loop because of perceived aliasing. Always check the disassembly for hot kernels. `objdump -d -M intel build/path/to/object.o` (Linux) or `otool -tV` (macOS) will show you what the compiler emitted. If you wrote `_mm256_fmadd_ps` and you see `vfmadd231ps`, you got what you asked for. If you see a string of scalar instructions interleaved with vector loads, something went wrong.

**Pin frequency.** Modern CPUs change clock speed in response to thermal and power-management hints. Frequency scaling can produce 30% run-to-run differences. Set a fixed governor on Linux (`cpupower frequency-set -g performance`), plug in the laptop on macOS, and prefer dedicated benchmarking hardware where possible.

**Compare against scalar.** Always have a scalar reference. Always check that the SIMD kernel produces bit-identical (or, for fp, within-rounding-error) output relative to the scalar. A SIMD kernel that is fast and wrong is worse than a slow correct one.

## 10.9 Where we are

You have seen the design space of SIMD intrinsics, the x86 and ARM evolutions that brought us to today, the dot-product instruction that drives quantized inference, and three side-by-side hand-vectorized Q4_0 kernels that you can actually run. The pattern of "load, unpack, dot, scale, accumulate" extends to every other quant in the library; the ggml source is the cumulative wisdom of doing that pattern several dozen times across several architectures.

Chapter 11 picks up where the hand-written kernels stop. There are situations where a real BLAS — OpenBLAS, MKL, Apple Accelerate, Arm KleidiAI — beats ggml's hand-written code, and there are situations where it doesn't. We will quantify the difference, look at when each matters, and show how to enable the right BLAS path on a given system.

After that, Part V opens with the backend abstraction (Chapter 12) and tours the heterogeneous backends — CUDA, Metal, Vulkan, SYCL, ROCm, CANN — that take the same patterns and run them on every accelerator the maintainers can get their hands on. The math will be familiar; the syntax will change.

---

## Sidebars

> **Tip: `__attribute__((target("...")))` for runtime dispatch.**
>
> When you build a binary you intend to ship, you cannot use `-march=native` — different users have different CPUs. The conventional fix is multi-versioning: write the kernel three times (AVX2, AVX-512, scalar fallback) with different `__attribute__((target("avx2")))` annotations, plus a small dispatcher that picks at runtime based on `__builtin_cpu_supports`. ggml's source has examples of this pattern in `ggml-cpu/arch/x86/`. The cost is binary size; the benefit is that one build runs everywhere.

> **Note: AMX and the matrix-tile future.**
>
> Both Intel AMX and ARM SME extend the SIMD model with *matrix tiles*: small dedicated register files (1024 bytes for AMX, configurable for SME) that can be the source/destination of an entire matrix-multiply instruction. The instruction does, say, an 8×8 fp16 matmul in one issue. For prompt processing of large batches, this is a much bigger speedup than any vector instruction would give. ggml's AMX path lives in `ggml-cpu/amx/` and uses tiles for the largest matmuls; SME support is landing as the hardware matures. Expect the next decade of CPU SIMD progress to be more about tiles than about wider vectors.

> **Going Deeper: when to drop intrinsics for inline assembly.**
>
> Almost never. Modern compilers handle intrinsics extremely well; the schedule, register allocation, and spilling are usually optimal. Inline assembly trades that away for, in most cases, no benefit. The narrow exceptions: instructions the compiler cannot emit through intrinsics (some PMC counter accesses, certain barrier fences) and rare cases where you want to lock in a specific register allocation. If you find yourself drafting inline assembly for a hot loop, look first at whether the slowdown is actually from instruction selection or from something the compiler can't see (like an aliasing problem — `__restrict__` solves more "compiler is generating bad code" issues than inline asm does).

---

## Exercises

1. **Run the AVX2 kernel from Section 10.6.1.** Add it to your ggml fork as a custom vec_dot for a custom Q4_TOY (or replace the scalar Q3_TOY vec_dot from Chapter 8 with a SIMD version). Compare the throughput against the scalar baseline; you should see something between 4× and 8× depending on chip and bandwidth.

2. **Disassemble it.** Use `objdump -d` on the compiled object. Find the inner loop. Check that you see `vpmaddubsw`, `vpmaddwd`, and `vfmadd231ps` (or `vpdpbusd` if your build enables AVX-VNNI). If the instructions you wrote in intrinsics are not in the disassembly, something is wrong — investigate.

3. **A scalar correctness check.** Write a tight scalar reference for the Q4_0 dot product. For 100 random pairs of (Q4_0 row, Q8_0 row) at length 4096, compute the dot product both ways and assert agreement to within 1e-4. This is the test the production kernels run as part of CI.

4. **Time AVX2 vs. AVX-VNNI.** If you have access to an AVX-VNNI machine (recent Alder Lake / Raptor Lake / Sapphire Rapids), build with and without `-mavxvnni` and run `llama-bench`. Note the token-generation speedup. Predict the percentage from Section 10.6.4's table.

5. **Read an I-quant kernel.** Open `ggml-cpu/arch/x86/quants.c` (or your platform's equivalent) and find `ggml_vec_dot_iq4_nl_q8_0`. Identify the codebook lookup. Write down, in words, what each `_mm256_shuffle_epi8` is doing. The codebook lookup is the pattern that distinguishes I-quants from K-quants at the kernel level; understanding one will make the rest legible.

6. **Port one kernel to a missing architecture.** Pick any vec_dot whose RVV (or SME) implementation is missing or stub. Write a draft following the patterns from Section 10.6. You will not necessarily produce a merge-ready kernel, but the exercise of mapping a familiar algorithm onto a new ISA is the single best way to gain operational fluency in that ISA.
