# Chapter 9. The CPU Backend in Depth

The CPU backend is, by line count, the largest single backend in ggml. It is also the most read, because every contributor learns the library by reading it. Most of the architectural patterns you will see in the GPU backends — graph dispatch, threading, work splitting — are visible most clearly here, with the SIMD details still scoped to a manageable subset of files.

This chapter looks at how a forward pass runs on a CPU. We will trace the path from `ggml_graph_compute` down to a vectorized matmul inner loop. Along the way we will see the thread-pool design, the op-dispatch table, the per-op compute functions, the work-splitting pattern, and the macros that abstract over SIMD width. Chapter 10 picks up at the inner loop and looks at the SIMD code itself; this chapter is everything that surrounds it.

By the end you will be able to open `ggml-cpu/ggml-cpu.c` and follow the call graph for any operator without getting lost.

## 9.1 What `ggml_graph_compute` actually does

Recall from Chapter 3 that, after building a graph, the entry point to running it is `ggml_graph_compute_with_ctx` (or, on a backend, `ggml_backend_graph_compute`). On the CPU backend, that call expands to roughly four phases:

1. **Plan.** Walk the graph and decide how much working memory is needed (per-thread scratch, activation quantization buffers, fused-op staging). Allocate it.
2. **Spawn.** Hand the graph and the working memory to a thread pool. Each thread gets a thread index `ith` and the total thread count `nth`.
3. **Compute.** Each thread walks the graph in topological order, calling a per-op compute function for every node. The compute functions split work among threads using `ith` and `nth`. Synchronization between operators is implicit: every thread must finish operator `i` before any thread starts operator `i+1`.
4. **Tear down.** Release per-call resources (but not the thread pool; that persists across calls).

Two of these four phases — *plan* and *compute* — get most of the code. *Spawn* is fifty lines if you exclude the implementation of the thread pool. *Tear down* is twenty.

The unit of dispatch in phase 3 is a node-by-node loop:

```c
for (int n = 0; n < cgraph->n_nodes; n++) {
    struct ggml_tensor * node = cgraph->nodes[n];
    ggml_compute_forward(&params, node);
    /* implicit barrier: all threads sync here before next n */
}
```

`ggml_compute_forward` is a giant switch on `node->op`:

```c
static void ggml_compute_forward(struct ggml_compute_params * params,
                                 struct ggml_tensor * tensor) {
    switch (tensor->op) {
    case GGML_OP_DUP:        ggml_compute_forward_dup       (params, tensor); break;
    case GGML_OP_ADD:        ggml_compute_forward_add       (params, tensor); break;
    case GGML_OP_MUL:        ggml_compute_forward_mul       (params, tensor); break;
    case GGML_OP_MUL_MAT:    ggml_compute_forward_mul_mat   (params, tensor); break;
    case GGML_OP_SOFT_MAX:   ggml_compute_forward_soft_max  (params, tensor); break;
    case GGML_OP_ROPE:       ggml_compute_forward_rope      (params, tensor); break;
    /* ... about 80 cases total ... */
    default: GGML_ABORT("unknown op");
    }
}
```

Every case handles one operator. Each case is itself a sub-dispatch: most operators have several implementations depending on the dtype of the input tensors, the dtype of the output, and any modifiers (transposed, broadcasted). The pattern repeats:

```c
static void ggml_compute_forward_mul_mat(
        struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    switch (src0->type) {
    case GGML_TYPE_F32:    ggml_compute_forward_mul_mat_f32(params, dst); break;
    case GGML_TYPE_Q4_K:   ggml_compute_forward_mul_mat_q  (params, dst); break;
    case GGML_TYPE_Q8_0:   ggml_compute_forward_mul_mat_q  (params, dst); break;
    /* ... */
    }
}
```

The dispatch pattern looks heavy on paper — three nested switches before any arithmetic — but the cost is negligible at runtime. A 7B-model forward pass executes a few thousand operator nodes; a thousand switch-case dispatches at fifty cycles each is fifty microseconds in total, which is rounding error against the multi-second cost of the matmuls themselves.

> **Note: where to break in a debugger.**
>
> If you want to inspect any single operator's behavior, set a breakpoint on the `ggml_compute_forward_<op>` function for that op. Every node of that type will hit the breakpoint, with `params->ith` telling you which thread you are on and `tensor->src[*]` giving you the inputs. This is the canonical entry point for debugging an op-level issue, much more useful than breaking on `ggml_graph_compute`.

## 9.2 The thread pool

The thread pool is what executes the per-op compute functions in parallel. Two implementations live side by side: a built-in pool that ggml manages itself, and an OpenMP-based variant chosen at build time with `GGML_OPENMP=ON`. They expose the same shape — *N threads, each gets an index, the master thread waits for all to finish each operator* — and the user-facing API does not distinguish.

The built-in pool is a few hundred lines of code in `ggml-cpu/ggml-cpu.c`. At creation it spawns `n_threads - 1` worker threads and one "master" thread (the calling thread). All threads sit on a small set of atomic flags. When a graph compute starts, the master sets a "go" flag; workers see it, run their share of the work, and set a "done" flag; the master spins on the done flags until all are set, then advances to the next node.

The synchronization primitives are deliberately simple:

- Per-thread atomic state (`pending`, `running`, `done`).
- A shared atomic counter that workers increment when they finish a node.
- A spin-wait with a small back-off in the master thread.

There is no condition variable, no futex, no mutex on the hot path. The reason is that, for a typical graph, the time between operator dispatches is on the order of microseconds, and a futex sleep would dominate. The trade-off is that idle threads burn CPU during periods when the graph has nothing to compute (e.g., between user-supplied prompts in `llama-server`); ggml addresses this by allowing the pool to be paused/resumed between calls.

The OpenMP variant uses `#pragma omp parallel` regions around each per-op compute call, with `#pragma omp barrier` between operators. OpenMP runtimes have their own optimizations for short parallel regions and are often slightly faster on Linux; the built-in pool tends to win on macOS, where the system OpenMP is less aggressive. For most users, either works fine and the choice is invisible.

The number of threads is one of the most-tweaked knobs in the library. Three rules of thumb:

- **Use physical cores, not logical cores.** SMT (hyperthreading) usually does not help ggml's workload — both threads on a core compete for the same vector units. `nproc` lies; check `lscpu | grep -E 'CPU\(s\):|Core'`.
- **Pin threads to cores on hybrid CPUs.** Apple's P/E split, Intel's P/E split, and AMD's CCD topology can produce 30% performance differences depending on which threads land where. We will see this in Chapter 15.
- **Do not exceed the prompt batch size in token generation.** When generating one token at a time, only some operators (matmul, attention) saturate parallelism; others (small reductions, residual connections) waste threads. There is a soft optimum around the model's hidden dimension divided by the SIMD width.

> **Tip: see the work-distribution map.**
>
> Build ggml with `GGML_PERF=1` (or set `GGML_SCHED_DEBUG=1` in some recent builds) and run any inference. The compute log prints, for each op, how it split work among threads and how long each took. A row where one thread took 10 ms and another took 2 ms is a sign of poor work-splitting — usually a tile-size mismatch, occasionally a NUMA effect. We will return to this in Chapter 15.

## 9.3 The compute params

Every per-op compute function takes a `ggml_compute_params` struct. It is the runtime context for one operator on one thread:

```c
struct ggml_compute_params {
    int ith;                 // this thread's index, in [0, nth)
    int nth;                 // total threads working this operator
    size_t wsize;            // size of the per-thread scratch (or shared)
    void * wdata;            // the scratch buffer
    struct ggml_threadpool * threadpool;
};
```

`ith` and `nth` are how a compute function distributes work. The convention is that thread `ith` handles output rows `[ith * n_rows / nth, (ith+1) * n_rows / nth)`. For an operator producing an `[M, N]` output tensor, this means each thread computes a contiguous block of the M rows. The block boundaries are computed from `ith` and `nth` once per operator entry, so the pattern is a single divide and a couple of bounds checks, no per-element overhead.

`wdata` is shared scratch — typically used for things that need a temporary buffer larger than the stack will hold. The most common use: matmul against a quantized weight tensor needs to first quantize the activation row (typically into Q8_K or Q8_0), and that quantization is done into `wdata`. Threads cooperate on the quantization using `ith` and `nth` to split it; once done, every thread reads the same buffer when computing dot products. The barrier between operators is implicit — when the next op starts, all threads have already finished any writes the previous op needed.

`threadpool` is a pointer back to the pool itself, used by ops that need to issue a sub-barrier mid-operation. Most ops do not; the pattern is "split work, do work, return; the framework barriers." Some fused ops — flash attention is a notable example — internally have multiple phases that cannot proceed without a synchronization, and they call `ggml_threadpool_barrier` for that.

The struct is passed by pointer to every compute function. There is no global state for "current thread index" or "current work pointer"; everything is explicit. This makes the code a little verbose but avoids the entire family of bugs that come from re-entrant access to thread-local globals.

## 9.4 Inside `ggml_compute_forward_mul_mat`

The matrix multiplication operator is where the CPU backend earns its keep. For a 7B-model forward pass, matmuls account for the majority of cycles; for prompt processing, they account for nearly all of them. The compute function is one of the longest in the file and is the right place to study how a real op is implemented.

The high-level structure:

```c
static void ggml_compute_forward_mul_mat(
        struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];   // weights, often quantized
    const struct ggml_tensor * src1 = dst->src[1];   // activations, usually fp32

    const enum ggml_type type        = src0->type;
    const enum ggml_type vec_dot_type =
            type_traits_cpu[type].vec_dot_type;       // e.g., Q8_K for Q4_K weights

    /* 1. quantize the activations into vec_dot_type, in wdata, in parallel */
    if (src1->type != vec_dot_type) {
        quantize_to_vec_dot_type(params, src1, /* dst */ params->wdata);
        ggml_threadpool_barrier(params->threadpool);
    }

    /* 2. split output rows across threads */
    const int64_t nr0 = ne01;     // number of weight rows
    const int64_t nr1 = ne11;     // number of activation rows (batch dimension)
    const int64_t total = nr0 * nr1;
    const int64_t per_thread = (total + params->nth - 1) / params->nth;
    const int64_t row0 = params->ith * per_thread;
    const int64_t row1 = MIN(row0 + per_thread, total);

    /* 3. for each (weight_row, activation_row) pair assigned to this thread,
          run the vec_dot kernel. */
    for (int64_t r = row0; r < row1; r++) {
        const int64_t i_w = r / nr1;   // weight row
        const int64_t i_a = r % nr1;   // activation row
        const void * w_row = (const char *) src0->data + i_w * src0->nb[1];
        const void * a_row = (const char *) params->wdata + i_a * row_size(vec_dot_type, ne00);
        float * dst_ptr = (float *) dst->data + i_a * ne0 + i_w;
        type_traits_cpu[type].vec_dot(ne00, dst_ptr, /*stride*/0, w_row, 0, a_row, 0, 1);
    }
}
```

This is simplified — the real code handles row-major and column-major variants, broadcasting in the batch dimension, optional bias, and a handful of fast paths — but the shape is exactly this. Three steps: pre-quantize the activations into the format the kernel wants, split output rows across threads, run the vec_dot in a loop.

The pattern repeats for every operator that takes a quantized input. The vec_dot is the work; everything else is bookkeeping.

A few things deserve note.

**The activation quantization happens before the matmul, not inside it.** This is a deliberate choice. The activation row is the same across all weight rows in a matmul (every weight row is dotted against the *same* activation), so quantizing it once and reading it many times is much cheaper than quantizing per dot product. The quantization also vectorizes well, and ggml has specialized fast paths for the cost of `quantize_to_vec_dot_type`.

**The work split is over the cross product of weight rows × batch rows.** A single forward pass typically has batch size 1 (one token), so the split is just over weight rows. Prompt processing has batch sizes of hundreds to thousands, and the split goes across both — every thread gets a contiguous slice of (weight_row × batch_row) pairs. This keeps load balanced even when the batch is small relative to the thread count.

**The vec_dot dispatch is a function-pointer call through the type traits table.** That call is, in principle, a branch the CPU can predict; in practice, every call site sees one type, and the indirect branch predictor handles it well. The cost is negligible.

## 9.5 Cache blocking and tile sizes

Inside the row loop, the work for one `(weight_row, activation_row)` pair is a dot product of length `ne00` — typically the model's hidden dimension, `4096` for Llama-3-8B. At fp16 that is `8 KB`; at Q4_K that is `2.3 KB`. Both fit easily in L1 cache, and the vec_dot kernel typically runs at L1 bandwidth.

For prompt processing, where the matmul is more like `[B, K] × [K, N] → [B, N]` with `B` in the hundreds, naive row-by-row iteration would re-read the weight matrix `B` times. ggml addresses this in the same way every BLAS implementation does: it tiles the matmul. The output is divided into tiles small enough that the inputs fit in L2 cache; for each tile, both the weight panel and the activation panel are read once from DRAM, then reused for `tile_size` outputs. The result is that the weights are read from DRAM `(N / tile_size)` times instead of `B` times.

The tile sizes are tuned per architecture and per quant. They show up in `ggml-cpu.c` as constants like `MMQ_TILE_X`, `MMQ_TILE_Y`, and per-quant variants. Typical numbers are 32 to 128 in each dimension — small enough that a tile fits in L2, large enough that the loop overhead is amortized.

The tile sizes are *also* tuned to SIMD width. A tile that is 16 wide can be processed in one AVX-512 register; a tile that is 4 wide cannot. Picking tile dimensions that match the underlying vector width is one of the important pieces of polish in a fast matmul, and ggml has separate paths for 4, 8, and 16-element widths depending on the build.

This is the structure most BLAS libraries use. The difference in ggml is that its weights are usually quantized, which changes the shape of the inner loop: instead of "load fp16 weight, multiply, accumulate," the loop is "load quant block, dequantize-on-the-fly into vector registers, dot against quantized activation, accumulate as int, scale." We will see this loop in Chapter 10.

> **Going Deeper: why ggml's matmul is sometimes slower than BLAS, and sometimes faster.**
>
> A well-tuned BLAS (OpenBLAS, MKL, Accelerate) on fp16/fp32 matmul will beat ggml by 1.5–3× on a "pure" GEMM benchmark — large square matrices, both inputs unquantized. But that is not the workload ggml usually faces. For quantized weights against fp32/fp16 activations, BLAS does not have a kernel (none of the commercial BLAS libraries implement Q4_K × fp16). Forced to dequantize first, BLAS pays a memory-bandwidth penalty that a fused dequant-and-multiply kernel avoids. For batch-size-1 inference (the common token-generation case), even fp16 matmul is dominated by memory bandwidth, and the BLAS overhead per call exceeds the kernel time. The result is that BLAS wins on prompt processing of unquantized models and ggml wins on token generation of quantized models, which matches the empirical numbers in `llama-bench --pp512 vs. --tg128 -t N` runs across BLAS-on/off settings. We will benchmark this in Chapter 11.

## 9.6 The `GGML_F32_VEC` macros

Inside the inner loops, ggml needs to be portable across several SIMD instruction sets — AVX, AVX2, AVX-512, NEON, SVE, RVV — without writing the same algorithm five times. The library handles this with a small set of macros that abstract over the vector width and the available instructions.

```c
/* simplified from ggml-cpu/simd-mappings.h */

#if defined(__AVX512F__)
#define GGML_F32_VEC          __m512
#define GGML_F32_VEC_LOAD     _mm512_loadu_ps
#define GGML_F32_VEC_STORE    _mm512_storeu_ps
#define GGML_F32_VEC_FMA(a,b,c) _mm512_fmadd_ps(b, c, a)   /* a + b*c */
#define GGML_F32_EPR          16

#elif defined(__AVX2__)
#define GGML_F32_VEC          __m256
#define GGML_F32_VEC_LOAD     _mm256_loadu_ps
#define GGML_F32_VEC_STORE    _mm256_storeu_ps
#define GGML_F32_VEC_FMA(a,b,c) _mm256_fmadd_ps(b, c, a)
#define GGML_F32_EPR          8

#elif defined(__ARM_NEON)
#define GGML_F32_VEC          float32x4_t
#define GGML_F32_VEC_LOAD     vld1q_f32
#define GGML_F32_VEC_STORE    vst1q_f32
#define GGML_F32_VEC_FMA(a,b,c) vfmaq_f32(a, b, c)
#define GGML_F32_EPR          4

#else
#define GGML_F32_VEC          float
#define GGML_F32_VEC_LOAD(p)  (*(p))
#define GGML_F32_VEC_STORE(p,v) (*(p) = (v))
#define GGML_F32_VEC_FMA(a,b,c) ((a) + (b)*(c))
#define GGML_F32_EPR          1
#endif
```

`GGML_F32_EPR` ("elements per register") is the lane width of one vector. Loops that consume fp32 values walk through them `GGML_F32_EPR` at a time:

```c
GGML_F32_VEC sum = GGML_F32_VEC_LOAD(&zero);
for (int i = 0; i < n; i += GGML_F32_EPR) {
    GGML_F32_VEC a = GGML_F32_VEC_LOAD(x + i);
    GGML_F32_VEC b = GGML_F32_VEC_LOAD(y + i);
    sum = GGML_F32_VEC_FMA(sum, a, b);
}
```

The same loop compiles to AVX-512, AVX2, NEON, or scalar code depending on which path the preprocessor took. There is a corresponding family of macros for fp16, int8, int16, and the various mixed-width integer products; they all follow the same pattern.

This abstraction is portable but constraining. It works well when an algorithm decomposes cleanly into "load N elements, compute, store"; it works poorly when the algorithm needs architecture-specific instructions (table lookups, vector permutes, dot-product instructions). For the latter, the real kernels in ggml drop below the macros and write architecture-specific code directly. The vec_dot kernels we will dissect in Chapter 10 are the largest cluster of architecture-specific code in the library, precisely because the int8 dot products that drive matmul performance differ across architectures in important ways.

> **Note: where the macros stop and per-arch code begins.**
>
> Look at any operator's compute function. The simple ones (`add`, `mul`, `relu`, `silu`) use the `GGML_F32_VEC_*` macros end to end, and a single source file covers every architecture. The hard ones (`mul_mat` against a quantized type, `flash_attn_ext`, `rope`) have per-architecture variants in `ggml-cpu/arch/{x86,arm,...}/` (or the equivalent path in your checkout). The split is empirical: when the macros produce code within 5% of hand-written, the macros win for maintainability; when they fall behind by 30% or more, an architecture-specific path is added. The matmul falls in the second category, which is why Chapter 10 is its own chapter.

## 9.7 A measured walkthrough

To make the call graph concrete, follow a single matmul through `llama-cli` with timing instrumentation. The numbers below come from a single layer of Llama-3-8B-Q4_K_M on an Intel laptop; absolute timings vary by hardware but the proportions are stable.

A single token's `forward` pass calls roughly:

```
ggml_graph_compute            ────  10.2 ms total
  ├─ ggml_compute_forward     × 1700 nodes
  │   ├─ MUL_MAT (× ~200)     ────   8.4 ms (82% of total)
  │   ├─ ROPE (× 2)           ────   0.1 ms
  │   ├─ SOFT_MAX (× 32)      ────   0.3 ms
  │   ├─ ADD (× ~150)         ────   0.4 ms
  │   ├─ RMS_NORM (× ~70)     ────   0.5 ms
  │   ├─ SILU / GLU (× 32)    ────   0.2 ms
  │   ├─ GET_ROWS (× ~80)     ────   0.1 ms
  │   └─ other (× ~1100)      ────   0.2 ms
  └─ thread sync overhead      ────   0.0 ms
```

The matmul dominates by a wide margin. Within those 8.4 ms:

- Roughly 7.0 ms reading weights from DRAM.
- Roughly 1.0 ms in the vec_dot inner loop (compute, after data is in registers).
- Roughly 0.4 ms quantizing activations to Q8_K.

The inference is memory-bound: 70%+ of cycles are waiting on weight bytes. This is the regime Chapter 4 predicted, made concrete. Speeding up the vec_dot's compute would shave less than 10% off the total. Reducing the weight bytes — choosing a smaller quant, or a different per-tensor recipe — produces gains close to 1× in the size reduction.

You can replicate this kind of breakdown with `GGML_PERF=1` set at compile time, or with the `--debug` flag in some `llama-cli` builds, or with an external profiler. We will use this exact decomposition in the case study at the end of Chapter 15.

## 9.8 Where we are

The CPU backend is a thread pool, a dispatch table, a per-op compute function for every operator, and a small set of macros that abstract over SIMD width. The hot paths bottom out in vec_dot kernels that are written per architecture. The work-splitting pattern is uniform: every operator splits output rows over threads using `ith` and `nth`; the framework barriers between operators.

What is missing from this picture is the inner loop itself — the SIMD kernels that determine, in the end, how fast a forward pass runs. That is Chapter 10. We will take the `Q3_TOY` vec_dot from Chapter 8 and write AVX-512, AVX2, and NEON versions of it, comparing each against the scalar reference and against ggml's existing `Q4_0` kernel. Then we will look at the architecture-specific quirks that show up in the real kernels — table lookups, dot-product instructions, AMX, SVE, RVV — and at the benchmarking discipline that lets us tell a real speedup from a measurement artifact.

---

## Sidebars

> **Note: why `ggml-cpu.c` is a single file.**
>
> The CPU backend's master file is one of the longest C files most readers will have encountered — tens of thousands of lines, all in one translation unit. The maintainers have stuck with this layout for two reasons. First, link-time optimization across function boundaries is finicky in C; keeping the dispatcher and the per-op compute functions in one TU lets the compiler inline aggressively without LTO. Second, a single file makes the operator dispatch table easy to audit: every op's case in the switch is in the same file as its implementation, two scrolls away. Splitting into per-op files would scatter the operator definitions across the tree and make navigation worse, not better. Recent reorganizations have moved per-architecture kernels out into subdirectories, but the dispatch core remains in one file by design.

> **Tip: read one operator at a time.**
>
> The single-file layout makes the code intimidating to read top to bottom. Don't. Pick one operator, search for its `_compute_forward_` function, read it, follow into the architecture-specific paths it calls, and stop there. Then pick another. After ten operators, the patterns are visible: every op has a dispatch on input dtype, a work-split over output rows, a per-row compute. The patterns are the architecture; the per-op specifics are color.

> **Going Deeper: extending the operator set.**
>
> Adding a new operator is a small affair compared to adding a new quant. The steps: declare a new enum value in `ggml.h`'s `enum ggml_op`, add a constructor function (`ggml_<op>_inplace`, `ggml_<op>`), add a case to `ggml_compute_forward`, write the compute function. For the new op to run on backends other than CPU, add cases to the corresponding GPU dispatchers — but until you do, the op falls back to CPU automatically. This per-backend incremental approach is one of the things the backend abstraction (Chapter 12) buys you.

---

## Exercises

1. **Profile the dispatch.** Add `clock_gettime` calls around the switch in `ggml_compute_forward` and accumulate per-op time totals. Run a forward pass and print the totals. Confirm matmul dominates. Compare with `GGML_PERF=1` output if your build supports it.

2. **Watch the work split.** Modify the matmul compute function to print, for `ith == 0`, the row range each thread is computing. Run with `-t 1`, `-t 2`, `-t 4`, `-t 8`. The ranges should partition the output evenly. If they don't, find the bug.

3. **Find the inner loop.** From `ggml_compute_forward_mul_mat`, follow the call into the type-traits vec_dot for Q4_K_M. Read the actual implementation in `ggml-cpu/arch/x86/quants.c` (or your platform's equivalent). Identify, by name, every architecture-specific intrinsic it uses. We will explain each one in Chapter 10.

4. **Measure SMT.** Run `llama-bench` on your machine with `-t N` for `N` equal to physical cores and `N` equal to logical cores (twice that on most x86 chips). Predict whether SMT helps before measuring; check.

5. **Write a tiny op.** Add a new operator `GGML_OP_DOUBLE` that simply multiplies its input by 2 (use as an excuse to walk through the steps in the "Going Deeper" sidebar). Compile, test, and confirm it runs on CPU. The point is not the op; it is to make the dispatch chain familiar enough that adding to it is a 30-minute task rather than a half-day's reading.
