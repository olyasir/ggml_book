# 10 — SIMD Kernels: Q4_0 × Q8_0 Across Architectures

A self-contained side-by-side implementation of the Q4_0 × Q8_0 dot product in **scalar C**, **AVX2**, **AVX-512**, and **NEON** (with DotProd path). Companion to **Chapter 10**.

## Build and run

```bash
make           # builds q4_0_dot
./q4_0_dot     # runs correctness checks + microbenchmark
```

The build uses `-march=native` so only the kernels your CPU supports compile in. On a machine with no AVX-512 you will see the scalar and AVX2 paths; on Apple Silicon you will see scalar and NEON; on a recent Intel server with AVX-512 VNNI all three x86 paths compile.

## Sample output

On an x86 laptop with AVX2 + AVX-VNNI (no AVX-512):

```
scalar reference = 59.128376
avx2             = 59.128399   |delta|=2.289e-05

--- microbenchmark, n=4096, nb=128 ---
  scalar              3.16 us/call      24.71 ns/block
  avx2                0.41 us/call       3.22 ns/block

ALL CHECKS PASSED
```

The `|delta|` on the AVX2 result is fp rounding error (~10⁻⁵), well within the tolerance the chapter's discipline section calls for.

## What this demonstrates

For each architecture, the same algorithm:

1. Load 16 packed Q4_0 bytes (32 4-bit codes).
2. Unpack into 32 signed bytes (subtract 8 for symmetry around zero).
3. Load 32 Q8_0 activations.
4. Compute the 32-element int8 dot product into an int32 accumulator.
5. Apply the per-block fp16 scales and FMA into a vector accumulator.
6. Horizontal-reduce at the end.

The interesting differences are in step 4:

- **Scalar:** explicit nibble extraction and an integer multiply-add loop.
- **AVX2:** widen int8 → int16, use `_mm256_madd_epi16` (multiply pairs of int16, sum into int32). The chapter discusses the alternative `maddubs+sign` idiom; we use `madd_epi16` here for clarity. Either reaches memory-bandwidth limits on this kernel.
- **AVX-512:** same pattern, twice the lane width via `_mm512_madd_epi16`. On AVX-512-VNNI hardware, `_mm512_dpbusd_epi32` is the production path (one fewer instruction); the chapter's Section 10.6.2 walks it.
- **NEON:** uses `vdotq_s32` (one int8 dot instruction, four int8 pairs at a time) on hardware with FEAT_DotProd; falls back to `vmull_s8 + vmlal_s8` chain otherwise.

## Cycles per block

Per **Chapter 10, Section 10.6.4**, the expected order on a tuned build:

| Path                  | Approx. ns/block | Notes                              |
|-----------------------|------------------|------------------------------------|
| scalar                | ~25–60           | reference; compute-bound           |
| AVX2 (no VNNI)        | ~3–4             | memory-bandwidth-bound on most ldr |
| AVX2 + AVX-VNNI       | ~2.5–3           | one fewer instruction per block    |
| AVX-512 + VNNI        | ~1.5–2           | doubled lane width                 |
| NEON + DotProd        | ~3–4             | comparable to AVX2 + VNNI          |

The bench harness reports the actual numbers on your hardware. For a memory-bound workload, the absolute number is bounded below by `(block size in bytes) / (DRAM bandwidth)` — a roofline calculation worth doing by hand.

## What this is NOT

- A production kernel. The upstream ggml `Q4_0` kernels are tighter (handle multiple blocks per loop iteration, prefetch, occasionally use the maddubs+sign trick to save one instruction). The book's Section 10.6 lays them out explicitly; reading the production sources after this example is much faster than starting cold.
- A multi-row kernel. Real matmul kernels accumulate against many output rows simultaneously to amortize activation reads. We focus on a single dot product for clarity.

## Verifying SIMD instructions made it into the binary

```bash
objdump -d q4_0_dot | grep -E 'vpmaddwd|vpaddd|vfmadd|vdotq' | head
```

You should see the vector instructions inside the inner loop. If you see only scalar instructions, your build did not pick up `-march=native` correctly.
