# 08 — Q3_TOY: A Toy Quantization Type, End to End

A complete, standalone C implementation of the **Q3_TOY** quantization format from **Chapter 8**: 3-bit symmetric per-block quantization with an fp16 scale, a high-bit field, and a low-2-bits field. Block size 32, layout 14 bytes per block, 3.5 bits per weight.

This file is self-contained — no ggml dependency. It demonstrates the math without requiring the registry surgery that the chapter walks through (Section 8.5). Once you understand this, integrating into ggml's `ggml_type_traits` table is mechanical.

## Build and run

```bash
make
./q3_toy
```

Sample output:

```
Q3_TOY round-trip MSE          = 0.000094
scalar fp32 dot                = -0.073481
dequant-then-dot reference     = -0.073412
vec_dot_q3_toy_q8_0 (fast)     = -0.073412
|fast - reference|             = 0.000000e+00

importance-weighted error (min/max)   = 0.005233
importance-weighted error (imatrix)   = 0.005112
imatrix improvement                   = 2.31%

ALL CHECKS PASSED
```

## What this demonstrates

Each function in the file maps to a concept in Chapter 8:

| Function                    | Section | What it shows                                           |
|-----------------------------|---------|---------------------------------------------------------|
| `block_q3_toy`              | 8.1     | Bit-packed 14-byte block layout                         |
| `quantize_row_q3_toy_ref`   | 8.3     | Min/max scale, round-to-nearest, nibble packing         |
| `dequantize_row_q3_toy`     | 8.3     | Bit-unpacking, sign offset, scalar fp recovery          |
| `vec_dot_q3_toy_q8_0`       | 8.4     | Int accumulator → float scaling pattern                 |
| `quantize_q3_toy`           | 8.7     | Imatrix-aware grid search over candidate scales         |

The `main()` driver runs three checks:

1. **Round-trip MSE.** Quantize, dequantize, measure squared error. Bounded by ~`(scale/2)^2`.
2. **vec_dot agreement.** Compare the fast vec_dot path against the dequantize-then-fp32-dot reference. Should agree exactly modulo fp rounding.
3. **Imatrix improvement.** Synthesize an imatrix that weights the first sub-block 5× and the rest 1×; verify that imatrix-aware calibration reduces the importance-weighted error.

All three are asserted at the end; the program exits non-zero on failure.

## What is *not* here

- The integration with ggml's type registry (Section 8.5 — requires editing `ggml.h`, `ggml.c`, `ggml-cpu.c`).
- The GGUF code-point assignment.
- A SIMD-vectorized vec_dot (the scalar reference suffices for correctness; see `10_simd_kernels/` for what vectorization looks like).
- A perplexity rig (Section 8.8 — needs a real model and a calibration corpus).

## Reading order in the source

1. The struct definitions at the top establish the layout.
2. The fp16 helpers are utility; skim them.
3. `quantize_row_q3_toy_ref` and `dequantize_row_q3_toy` are the round-trip core.
4. `vec_dot_q3_toy_q8_0` is the matmul inner loop in scalar form.
5. `quantize_q3_toy` is the production-shape quantizer with imatrix support.
6. `main()` exercises all four.

## Where to go next

- Modify the bit packing (e.g., move to 4-bit codes in `qs` and remove `qh`) and observe the MSE/throughput change.
- Add SIMD to the vec_dot — see `10_simd_kernels/` for the patterns.
- Implement the registry plumbing in a fork of ggml. The book's Section 8.5 walks the steps.
