# Chapter 11. Beyond Hand-Written Kernels

For thirty years, the answer to "how do I make a matrix multiplication fast" has been *use a BLAS*. BLAS — the Basic Linear Algebra Subprograms interface — is one of the oldest stable APIs in computing. Implementations of it (OpenBLAS, MKL, BLIS, Apple Accelerate, ATLAS, the various vendor-specific variants) are some of the most heavily tuned pieces of software on Earth, written by specialists, validated against decades of benchmarks. If you have a matmul to compute, the conventional wisdom is to hand it to BLAS and move on.

This chapter asks whether that conventional wisdom applies to ggml, and, when it does not, why. We will look at the BLAS interface, how ggml routes work to it (or doesn't), and when an external BLAS actually beats the hand-written kernels of Chapter 10. We will also look at two more recent libraries that occupy a similar niche from different angles: llamafile's `tinyBLAS`, born in the ggml ecosystem, and ARM's KleidiAI, born outside it.

The chapter is shorter than the SIMD chapter because the answer turns out to be: BLAS is a useful fallback for narrow shapes, but the workloads ggml cares about are mostly *outside* BLAS's sweet spot, and the hand-written kernels win more often than the conventional wisdom predicts.

## 11.1 What BLAS is, and what it gives you

BLAS is an interface, not a library. The interface defines, in a stable Fortran-style API, the operations everyone agrees a linear-algebra library should provide:

- **Level 1**: vector-vector ops (dot product, AXPY).
- **Level 2**: matrix-vector ops (GEMV).
- **Level 3**: matrix-matrix ops (GEMM).

The function names you will see most: `sgemm` (single-precision GEMM), `dgemm` (double-precision GEMM), `hgemm` (half-precision GEMM, on libraries that support it). For ggml, `sgemm` and `hgemm` are the two that matter.

`sgemm` computes `C = α A B + β C`, where A is `[M, K]`, B is `[K, N]`, C is `[M, N]`. There are options for transposing A, transposing B, and specifying leading dimensions of all three. The contract is purely numerical; the implementation can do whatever it wants underneath, and good implementations do quite a lot.

A modern `sgemm` from a tuned BLAS does, roughly:

1. **Pack** the input matrices into cache-friendly tile layouts.
2. **Tile** the output into cache-resident blocks.
3. For each output tile: **load** A and B panels, **compute** with vectorized inner kernels, **store** the tile.
4. **Multi-thread** across output tiles.

The packing step is what most readers underestimate. A naive matmul re-reads the inputs many times in cache-unfriendly orders; a packed matmul rewrites them once into contiguous, register-aligned layouts and then reuses the rewritten copy. The packing pass costs cycles, but for large enough matrices the savings on the inner loop dominate. For Level-3 GEMM with M, K, N all in the hundreds or more, this pays off enormously, and a tuned BLAS gets within a few percent of theoretical peak FLOPs.

The catch: the packing cost is fixed per call, regardless of how much computing happens inside. For a small matmul — say, batch size 1 in inference — the packing cost can exceed the time of the actual multiplication. BLAS has a *minimum size* below which it loses to a simpler approach.

## 11.2 How ggml uses (or doesn't use) BLAS

ggml has `GGML_BLAS` as a CMake option. When enabled, the build links against an external BLAS implementation (OpenBLAS, MKL, Accelerate — chosen by `GGML_BLAS_VENDOR`), and certain matmul ops route to that BLAS instead of running the hand-written CPU path.

The dispatch lives in `ggml-cpu/ggml-cpu-quants.c` and adjacent files. The logic, paraphrased:

```
if (weight tensor type is fp32 or fp16
    AND BLAS is enabled
    AND output batch dimension >= some threshold)
{
    convert weight to fp32 (if necessary)
    call sgemm
} else {
    use the hand-written quantized kernel
}
```

Two conditions matter.

First: **the weights are fp32 or fp16**. BLAS does not have quantized kernels. There is no `qgemm` that takes Q4_K weights. If you want to feed Q4_K weights through BLAS, you have to dequantize them to fp16 or fp32 first — and that dequantization is itself a memory-bandwidth-bound operation that throws away most of the value of having quantized weights in the first place. So BLAS only helps when the weights *aren't* quantized; for the most common ggml workload (Q4_K_M models), BLAS sits idle.

Second: **the batch dimension is large**. For batch size 1 — token generation, the dominant cost in chat workloads — the matmul is really a matrix-vector product (`gemv`, not `gemm`). BLAS's GEMV is faster than its GEMM in this regime, but its GEMV calling convention still costs more than ggml's hand-written kernel. For batch size in the hundreds — prompt processing of long inputs — BLAS's GEMM amortizes its setup cost and wins.

The empirical decision boundary, on most modern CPUs, is around batch size 32 to 64. Above that, BLAS wins for fp16/fp32 matmuls. Below that, the hand-written kernel wins. ggml's dispatch code uses a threshold around there.

> **Note: why ggml does not have its own packing.**
>
> A natural question reading this: if packing wins at large batches, why doesn't ggml just implement packing in its own kernels and skip BLAS entirely? It's a real engineering question and the answer has shifted over time. Some of ggml's recent matmul work (KleidiAI integration, AMX paths) does effectively introduce packing. But for the bulk of the inference workload — quantized weights, small batches — packing buys nothing because the bottleneck isn't compute. There is no point packing data you can't reuse enough to pay back the packing cost. As prompt-processing optimization continues to mature, expect to see more packing-style work in the CPU backend; it is mostly relevant for the compute-bound prompt-processing regime.

## 11.3 When BLAS actually helps

For an honest answer, run `llama-bench` on the same model with and without BLAS. The numbers below are illustrative for a Llama-3-8B model with both Q4_K_M and fp16 versions, on an Intel laptop with OpenBLAS.

| Workload                  | Without BLAS | With OpenBLAS | Δ          |
|---------------------------|--------------|---------------|------------|
| Q4_K_M, tg128 (batch 1)   | 11 tok/s     | 11 tok/s      | nil        |
| Q4_K_M, pp512 (batch 512) | 280 tok/s    | 280 tok/s     | nil        |
| fp16, tg128 (batch 1)     | 5.5 tok/s    | 5.6 tok/s     | nil        |
| fp16, pp512 (batch 512)   | 80 tok/s     | 145 tok/s     | +80%       |

The pattern is the one Section 11.2 predicted. For quantized models, BLAS does nothing (because the weights are not BLAS-shaped). For unquantized models in token generation, BLAS is roughly a wash (because the workload is too memory-bound for compute optimization to matter). For unquantized models in prompt processing — the one workload where BLAS's tuned GEMM kernels apply directly — there is a substantial win.

This is a useful reminder: the conventional wisdom about BLAS applies in a regime that is *not* the most common ggml workload. Ship users almost always run quantized models, almost always for token generation. The fp16-prompt-processing case where BLAS shines is a research and benchmarking case, not a production case.

## 11.4 The four BLAS implementations you will encounter

A short tour of the libraries `GGML_BLAS_VENDOR` knows about.

**OpenBLAS.** The most-used open-source BLAS implementation. Available on every Linux distribution; builds straightforwardly with `apt install libopenblas-dev` or equivalent. Under the hood it is a derivative of GotoBLAS, with hand-tuned assembly kernels for most x86 microarchitectures. Quality: very good on x86, decent on ARM. Choose this for production deployments on Linux unless you have a vendor-specific reason to use something else.

**Intel MKL.** Intel's BLAS implementation. Free for non-commercial use, available with the oneAPI Base Toolkit. On Intel chips, MKL beats OpenBLAS by a small margin (5–15%) on most matmul shapes, with the gap closing year by year as OpenBLAS improves. On AMD chips, MKL has historically been mediocre — it would detect AMD CPUs and fall back to a slower path; recent versions have softened this, but OpenBLAS is the safer choice on AMD. Choose MKL when you are on Intel hardware, are comfortable with its license, and care about every percent of throughput.

**Apple Accelerate.** Apple's BLAS implementation, shipped with macOS. On Apple Silicon, Accelerate is special: it uses AMX, Apple's matrix coprocessor, for some operations. AMX is a feature of Apple Silicon that is not exposed through public ARM ISA documentation; the only way to use it portably is through Accelerate. For fp32/fp16 matmul on Apple Silicon, Accelerate is meaningfully faster than what ggml's hand-written kernels can do without AMX. ggml's macOS Apple Silicon builds default to `GGML_BLAS=ON GGML_BLAS_VENDOR=Apple`.

**BLIS.** A research-quality BLAS implementation that exposes more knobs than OpenBLAS or MKL — packing parameters, kernel sizes, threading options. BLIS is what you would choose if you wanted to instrument or tune the BLAS path itself. Performance is comparable to OpenBLAS on most hardware. Choose this when you want to study or modify BLAS behavior.

## 11.5 Apple Silicon and AMX

The "AMX" name appears twice in this book and they are different things. Intel AMX is Advanced Matrix Extensions, the matrix-tile ISA introduced on Sapphire Rapids in 2023. Apple AMX is Apple's matrix coprocessor, present on Apple Silicon since the M1, exposed only through Accelerate.

Apple AMX has been documented through reverse-engineering (Maynard Handley's papers and a cluster of related blog posts), but Apple itself does not publish an ISA reference. The basic shape is similar to Intel's: a small set of tile registers (8 tiles of 32×32 or similar), fused matmul-accumulate instructions, configurable element types (fp32, fp16, bf16, int8). Throughput on the M2 Pro for AMX-using fp16 matmul is roughly 2× the throughput of NEON-only code on the same chip.

Because ggml cannot emit AMX instructions directly (no public intrinsics, no compiler support), the path for AMX on Apple Silicon goes through Accelerate. When `GGML_BLAS=ON GGML_BLAS_VENDOR=Apple`, the relevant matmuls call `cblas_sgemm` from Accelerate, which dispatches internally to AMX kernels. The result, on prompt processing of fp16 Llama-3-8B, is roughly 50% faster than the NEON-only ggml path on the same hardware.

For quantized matmul on Apple Silicon, AMX is unreachable: there is no quantized-weight kernel in Accelerate. The hand-written NEON DotProd kernel from Chapter 10 is the production path, and it runs at memory-bandwidth limits, so the absence of AMX in this regime is not a real loss.

The unified-memory architecture of Apple Silicon — one DRAM pool shared by CPU, GPU, and AMX — is also relevant. There is no PCIe transfer cost to think about; data accessed by any compute unit hits the same bandwidth. This makes hybrid CPU/GPU/AMX execution patterns viable in a way they are not on PCIe-attached accelerators. The Metal backend (Chapter 13) takes advantage of this; the BLAS path benefits indirectly because Accelerate's choices about which AMX dispatch to use can run alongside ggml's CPU and Metal work without contending for memory.

## 11.6 `tinyBLAS` and llamafile

In late 2023, the `llamafile` project (a llama.cpp-derived effort to ship single-file LLM executables) introduced `tinyBLAS`, a header-only BLAS-style library written specifically for inference shapes. The motivation: standard BLAS libraries are tuned for HPC workloads (large square matmuls, double precision), whereas inference matmuls have unusual shapes (one dimension is the batch, often small; weights are fp16; outputs are fp32) and standard BLAS implementations sometimes leave performance on the table for this profile.

`tinyBLAS` is a few thousand lines of C++ that implements `sgemm`, `hgemm`, and a handful of related functions, with kernels tuned for the "skinny" shapes typical of LLM inference. It supports x86 (AVX-512, AVX2) and ARM (NEON, with optional bf16). It is header-only, so consumers can drop it in without linking against an external library.

The relationship to ggml: parts of the `tinyBLAS` design have been borrowed back into ggml's CPU backend, and `tinyBLAS` is sometimes used directly via the llamafile fork. The pieces that have crossed: skinny-shape kernels (matmul where M or N is very small), bf16 paths, some x86 dispatch refinements. The maintainers of both projects are aware of and friendly to each other; the code drift is occasional and intentional.

For practical purposes: if you are using `llamafile` (the project, not the file format), you are getting `tinyBLAS`. If you are using `llama.cpp` directly, you are getting ggml's hand-written paths plus optionally a system BLAS. The performance gap between the two has narrowed considerably as ggml has absorbed lessons from `tinyBLAS`.

## 11.7 KleidiAI and the ARM matmul story

ARM's contribution to this picture is **KleidiAI**, a relatively new library of matmul kernels open-sourced by ARM specifically for AI workloads. It supplies hand-tuned NEON, SVE, and SME kernels for common inference shapes and dtype combinations: int8, fp16, bf16, with packing optimized for the small-batch case.

ggml has a KleidiAI integration. Builds with `GGML_CPU_KLEIDIAI=ON` use KleidiAI kernels for some matmul paths in place of (or alongside) the hand-written ones. The integration is recent and growing; KleidiAI is the de facto answer for "how do I get the most out of a modern ARM CPU on inference workloads," and ARM is investing in it as a product.

For Apple Silicon, KleidiAI does not (today) help much, because the AMX path through Accelerate is faster on the workloads where KleidiAI shines. For ARM servers (Graviton, Ampere, NVIDIA Grace) and for Android on Snapdragon, KleidiAI is a meaningful win. The ggml build picks it up automatically when available.

The pattern is the same one you have now seen multiple times: a high-quality external library of kernels, plus a dispatch decision in ggml about when to call it versus when to use the hand-written code. The dispatch is the interesting part. The kernels themselves are increasingly good across the board; the question is which one wins on which shape, on which chip, today.

## 11.8 When *not* to use BLAS

A summary, because it surprises people:

- **Quantized weights, any shape.** No BLAS implementation has quantized kernels. Use ggml's hand-written paths.
- **Token generation (batch size 1), any dtype.** The matmul is really a GEMV, and the BLAS overhead per call is significant relative to the work. Use ggml's hand-written paths.
- **fp16 / fp32 weights, prompt processing.** BLAS wins, often substantially. Enable `GGML_BLAS=ON`.
- **fp16 / fp32 weights, large batched server workloads.** BLAS wins.
- **Apple Silicon, fp16/fp32, any batch.** Accelerate wins (via AMX). Enable `GGML_BLAS=ON GGML_BLAS_VENDOR=Apple` and let it dispatch.
- **Modern ARM, int8 with KleidiAI.** Build with `GGML_CPU_KLEIDIAI=ON`. The ggml kernels are good; KleidiAI's are sometimes better.

The user-facing summary: for the "normal" llama.cpp use case (chat, quantized model, single-user latency-sensitive), BLAS is irrelevant. For the "heavy" use case (server, fp16 model, batched throughput-sensitive), it is essential. For Apple Silicon, the right BLAS is always on by default. For ARM Linux servers, KleidiAI is the right answer when available.

## 11.9 Where we are

Part IV is done. You have seen the CPU backend's structure (Chapter 9), the SIMD kernels that drive it (Chapter 10), and the ecosystem of external libraries that supplement it (this chapter). The picture is more complicated than "always use BLAS" or "never use BLAS"; it is "BLAS for large fp matmuls, hand-written for small or quantized, and the production code knows which is which."

Part V opens with the backend abstraction in Chapter 12 — the interface that lets ggml run the same graph on CPU, CUDA, Metal, Vulkan, or any of half a dozen other execution paths. We will see how the same `mul_mat` operator we just spent two chapters on the CPU side of gets dispatched to a CUDA kernel, a Metal shader, or a Vulkan compute pipeline, depending on where the tensors live. The patterns will be familiar; the languages will change.

---

## Sidebars

> **Tip: a quick BLAS sanity check.**
>
> If you have just added BLAS to a build and want to confirm it is being used, run `llama-bench -p 512 -n 0` (prompt processing only, no generation) on an unquantized model with and without `GGML_BLAS`. The "with" case should be visibly faster on Linux/x86 and substantially faster on macOS/Apple Silicon. If it isn't, check `cmake -LH | grep BLAS` to confirm the option took effect, then check that your model is actually fp16/fp32 (not quantized).

> **Note: BLAS thread interaction.**
>
> Both ggml and most BLAS implementations have their own threading. When they coexist, you must avoid double-counting threads. The standard pattern is to run ggml with `-t N` and tell BLAS to use one thread (`OMP_NUM_THREADS=1` or the BLAS-specific equivalent), letting ggml's outer loop handle parallelism. The alternative — let BLAS multi-thread — only makes sense for very large matmuls where the BLAS-internal threading can amortize its overhead. ggml's CMake configures the right thing automatically for the common cases; if you are deploying onto an unfamiliar setup, double-check by watching CPU utilization with both threading regimes.

> **Going Deeper: why some "small matmul" optimizations don't transfer.**
>
> A recurring theme in inference optimization research: a paper publishes a clever technique that yields large speedups on synthetic benchmarks, but the technique fails to translate to ggml in production. The most common reason is that the paper's "small matmul" is still much larger than the matmuls of typical inference (M=1, K=4096, N=14336), and the technique relies on assumptions (cache reuse, instruction-level parallelism, prefetching) that simply do not apply at batch size 1. Be wary of generalizing micro-benchmark wins to production. The companion to this advice: when a technique *does* work in production ggml, it is almost always because it reduces memory traffic, not because it improves arithmetic throughput.

---

## Exercises

1. **Reproduce Section 11.3's table** on your hardware. Build ggml twice — once with BLAS, once without — and run `llama-bench` for both Q4_K_M and fp16 of the same model, with `-p 512 -n 128 -t N`. Tabulate. Confirm the qualitative pattern (BLAS only matters for fp16 prompt processing).

2. **Compare BLAS vendors.** On Linux/x86, install both OpenBLAS and (if available) MKL. Build ggml with each. Run the fp16 prompt-processing benchmark on both. Note the gap. On Apple Silicon, do the same with Accelerate vs. an OpenBLAS build (you will have to install OpenBLAS via Homebrew). Note that Accelerate wins by more than an OpenBLAS-vs-MKL comparison would predict, because of AMX.

3. **Watch the BLAS threshold.** Modify the CPU backend's BLAS dispatch threshold (the constant that decides batch-size cutoff) and rerun benchmarks at several batch sizes between 1 and 64. Plot tokens-per-second as a function of batch size for the BLAS path and the hand-written path. The crossover point is the threshold the maintainers chose.

4. **Inspect a tinyBLAS kernel.** Clone llamafile and find `tinyBLAS.h`. Pick the AVX2 fp16 sgemm kernel. Compare its inner loop to ggml's fp16 fp32 mul_mat kernel for the same shape. Note where they overlap (FMAs, register tiling) and where they differ (packing pass, prefetching, masking). Both are good kernels; understanding why each chose what it chose is the lesson.

5. **Predict KleidiAI's effect.** If you have access to an ARM server (a Graviton instance is cheap), build ggml with and without KleidiAI on the same model and compare. Predict the percent speedup before measuring; check.
