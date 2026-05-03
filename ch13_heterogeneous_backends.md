# Chapter 13. CUDA, Metal, Vulkan, SYCL, ROCm, and the Long Tail

The backend abstraction from Chapter 12 lets you talk about *a backend* in the abstract. This chapter is concrete. Each backend is a real piece of code, written in a real shader or kernel language, running on real silicon with its own performance characteristics, debugging tools, and personality. We will look at the four backends most readers will encounter — CUDA, Metal, Vulkan, SYCL — in depth, then make a quicker pass through HIP/ROCm, CANN, MUSA, and OpenCL. We will end with a case study that anyone who has worked across backends has lived: a numerical mismatch between CPU and GPU output, traced to a bug that does not surface until you have the right tooling.

The chapter is long because there is a real difference between "skim the README" and "understand a backend well enough to debug it." We will aim for the second. After this chapter, you will be able to open any backend's source directory, find the kernel for a given operator, understand its structure, and reason about why it performs the way it does.

## 13.1 The CUDA backend

CUDA is the largest single backend in ggml by code volume, and the most performant on the hardware that supports it (essentially every NVIDIA GPU since Volta). It also bears the most responsibility, because most ggml users with a discrete GPU have an NVIDIA one.

The source lives in `ggml/src/ggml-cuda/`. The directory contains roughly:

```
ggml-cuda.cu              — host-side dispatcher, backend interface
fattn-*.cu                — flash attention variants
mmq.cu                    — matrix multiply quantized (the MMQ family)
mmvq.cu                   — matrix-vector multiply quantized
mmf.cu                    — matrix multiply float
quantize.cu               — activation quantization on GPU
softmax.cu, rope.cu, etc. — per-op kernels
common.cuh                — shared device-side utilities
template-instances/       — per-quant generated instantiations
```

The host-side `ggml-cuda.cu` implements the backend interface from Chapter 12. The kernels in the other files run on the GPU. The split is the conventional CUDA-program structure.

### 13.1.1 The MMQ kernels

The most important file in the directory is `mmq.cu` and its instantiations. MMQ stands for "Matrix Multiplication Quantized." It is the fused dequantize-and-matmul kernel that runs whenever a quantized weight tensor meets an unquantized (or quantized-on-the-fly) activation tensor. Almost every matmul in a quantized model goes through MMQ.

The kernel structure mirrors what we saw on CPU in Chapter 10, with three differences. First, the loops are organized around CUDA's thread/warp/block hierarchy. Second, the dot-product is implemented using NVIDIA's tensor cores when possible. Third, the weight unpacking happens directly in registers, with each thread responsible for a slice of the dot product.

A walk-through of the MMQ kernel for `Q4_K`, simplified:

```cuda
template<int mmq_x, int mmq_y, int nwarps>
__device__ __forceinline__ void mma_q4_K_q8_K(
        const block_q4_K * x, const block_q8_K * y,
        float * sum_per_thread)
{
    /* Each warp loads a tile of y (activations) into shared memory */
    __shared__ block_q8_K y_tile[/* tile shape */];
    if (warp_id == 0) {
        load_q8_K_tile(y, y_tile);
    }
    __syncthreads();

    /* Each thread computes a sub-tile of the output by walking
       its assigned weight rows × activation cols. */
    for (int i = 0; i < mmq_y; i += /* tile shape */) {
        block_q4_K w = x[/* my row + i */];
        for (int j = 0; j < /* sub-block count */; j++) {
            /* unpack 32 4-bit weights from w.qs into 32 int8 values */
            int8_t w_unpacked[32];
            unpack_q4_K_subblock(w, j, w_unpacked);

            /* compute dot product with the corresponding activation slice */
            int sum = 0;
            for (int k = 0; k < 32; k++) {
                sum += w_unpacked[k] * y_tile[/* index */].qs[k];
            }

            /* apply per-sub-block scale */
            sum_per_thread[/* output index */] +=
                sum * /* recover scale from w.scales[j] */ * y_tile.d;
        }
    }
}
```

The actual code is more elaborate — it uses the `mma.sync` PTX instructions to invoke the tensor cores, it interleaves loads with computation to hide latency, and it uses warp-cooperative reductions for the final sum. But the shape is what you see here: load tiles of activations into shared memory, have each thread own a slice of the output, walk the weights and accumulate, apply scales, write back.

The performance is close to memory-bandwidth-bound on every NVIDIA GPU since Ampere. On an H100, a Llama-3-8B Q4_K_M model decodes at roughly 600–700 tokens per second, against a theoretical bandwidth-derived bound of about 740. The remaining 5–10% is kernel-launch overhead, scheduling, and the small amount of compute that is not perfectly overlapped with memory accesses.

### 13.1.2 Tensor cores and FlashAttention

NVIDIA's tensor cores are dedicated matrix-multiply units inside each streaming multiprocessor. They perform a small matmul (typically 16×16×16 or 16×8×32 in fp16) per cycle per core; aggregated across an entire GPU, they offer one to two orders of magnitude more throughput than the regular CUDA cores for matmul-shaped work.

ggml's CUDA backend uses tensor cores in two main places. The first is the MMQ kernels we just saw, when the activation type is fp16-compatible: the inner dot products are issued through `mma.sync` instructions targeting the tensor cores. The second is FlashAttention.

FlashAttention is a fused implementation of the attention block — softmax, masking, dropout, the QK^T matmul, the softmax-times-V matmul — that keeps intermediate values in SRAM rather than DRAM. The naive attention computation reads and writes the `[seq_len, seq_len]` attention matrix to DRAM; for long sequences this is the dominant cost. FlashAttention computes the result in tiles small enough to fit in shared memory, never materializing the full attention matrix.

ggml's CUDA backend has several FlashAttention variants in `fattn-*.cu`, distinguished by tile shape and which precision they target:

- `fattn-vec-f16.cu` — vector-style, fp16 path (used for batch size 1).
- `fattn-vec-f32.cu` — vector-style, fp32 path (more accurate, slower).
- `fattn-tile-f16.cu` — tiled, fp16 (used for prompt processing with small head sizes).
- `fattn-mma-f16.cu` — uses tensor-core MMA, fp16 (the production hot path on Ampere/Hopper).

The vector variants are tuned for "single token, long context" — token generation against a large KV cache. The tile/MMA variants are tuned for "many tokens, similar context" — prompt processing of a batch. The CUDA backend dispatches to whichever variant fits the current shape.

We will look at FlashAttention in detail in Chapter 14, including the math behind it. For this chapter, the point is that ggml's CUDA backend has multiple FlashAttention paths, all written by hand, all heavily tuned, and the choice between them is one of the more interesting bits of dispatch logic in the library.

### 13.1.3 cuBLAS and when to use it

NVIDIA ships cuBLAS, a closed-source BLAS implementation tuned for their GPUs. ggml uses cuBLAS for some matmul shapes — typically large fp16/fp32 matmuls in prompt processing — and the hand-written MMQ kernels for everything else.

The dispatch is the same kind we saw on CPU in Chapter 11: large enough batch + unquantized weights → cuBLAS; otherwise → MMQ. The thresholds are tuned per GPU generation. Recent CUDA backend revisions have narrowed the cases where cuBLAS wins, as MMQ has been extended to handle more shapes; on a current build, cuBLAS is mostly used for fp16 prompt-processing on H100-class hardware where its tensor-core utilization edges out the hand-written kernels.

### 13.1.4 The CUDA debugging story

Three tools matter for CUDA-backend work.

**`compute-sanitizer`** is NVIDIA's memcheck/race-checker for CUDA programs. It catches out-of-bounds accesses, race conditions on shared memory, and uninitialized memory reads. It runs the program at roughly 0.1× speed but produces precise reports. Run it on a small inference (`llama-cli -m small_model.gguf -p ... -n 8 --no-warmup`) when chasing memory bugs.

**`cuda-gdb`** is the GPU-aware debugger. You can break inside a CUDA kernel, inspect thread/block indices, examine register values per warp lane. It is essential for kernel correctness work. The interface is `gdb`-shaped, which makes it familiar.

**`ncu`** (Nsight Compute) is the kernel-level profiler. Per-kernel reports include occupancy, achieved bandwidth, achieved FLOPs, instruction issue rates. We will use `ncu` extensively in Chapter 15 (profiling). For this chapter, know that it exists; when we discuss "why is this kernel slow," `ncu` is what tells you.

> **Tip: don't optimize what `ncu` doesn't say is slow.**
>
> A common mistake when first profiling a CUDA kernel is to optimize for theoretical-best occupancy or FLOPs without checking what the kernel is actually waiting on. `ncu`'s "Memory Workload Analysis" section shows whether the kernel is bandwidth-bound, latency-bound, or compute-bound. If you are bandwidth-bound at 95% of HBM bandwidth, no kernel rewrite will help. The fix lives outside the kernel — smaller quant, prefix caching, FlashAttention. We will revisit this in Chapter 15.

## 13.2 The Metal backend

The Metal backend runs on Apple platforms — macOS, iPadOS, iOS, the Apple Silicon Macs and iPads, the iPhones. It is the second-largest backend after CUDA and produces the highest performance per watt by a wide margin (Apple Silicon's combination of unified memory, NEON, and the Metal compute path is hard to beat for inference at the edge).

The source lives in `ggml/src/ggml-metal/`:

```
ggml-metal.m              — Objective-C host code, backend interface
ggml-metal.metal          — kernels in MSL, compiled at runtime
ggml-metal-impl.h         — shared host/device definitions
```

The backend is one file of host code (Objective-C, which is what Apple's Metal API is written in) and one big file of kernels in Metal Shading Language (MSL). MSL is a C++14 dialect with restrictions for GPU execution — no recursion, no pointers to function-local data, only specific address spaces. The compilation model is unusual: the `.metal` source is parsed at runtime by the Metal driver and turned into device-specific machine code per session. This is fast (a few hundred milliseconds) and makes the kernels tunable per-device.

### 13.2.1 The unified memory advantage

Apple Silicon has *unified memory*: one DRAM pool shared by CPU, GPU, and Apple's Neural Engine. There is no separate VRAM, no PCIe transfer, no `cudaMemcpy`. A buffer allocated for the GPU is also visible to the CPU; a tensor on the GPU has a `data` pointer that is dereferenceable from host code (with appropriate synchronization).

For ggml, this is one of the most consequential platform differences. Hybrid CPU+GPU execution that on a PCIe-attached GPU costs cross-bus copies costs nothing on Apple Silicon: the CPU and GPU just take turns reading the same bytes. Many of the design decisions in `llama.cpp` — when to offload layers, how to size buffers — are different on Apple Silicon because of this.

The Metal backend exposes this through buffer types: a `MTLStorageModeShared` buffer (visible to both CPU and GPU) is the default for ggml's allocations. The CPU backend can write into it without copying; the Metal backend can read from it without copying. The only synchronization needed is at the kernel-launch boundary.

### 13.2.2 The kernel format

A Metal kernel is a function with `[[kernel]]` attribute, returning `void`, taking buffers and threadgroup positions as arguments:

```metal
kernel void kernel_mul_mat_q4_K_f32(
    device const block_q4_K * src0 [[buffer(0)]],
    device const float      * src1 [[buffer(1)]],
    device       float      * dst  [[buffer(2)]],
    constant int & ne00 [[buffer(3)]],
    /* ... more dimensions ... */
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 ntg   [[threads_per_threadgroup]])
{
    /* ... */
}
```

The annotations are how Metal's API binds buffers to kernel arguments. `[[threadgroup_position_in_grid]]` is the equivalent of CUDA's `blockIdx`; `[[thread_position_in_threadgroup]]` is `threadIdx`. The mental model maps almost directly to CUDA, with different names.

Inside the kernel, the operations are similar: load weights, unpack, dot against activations, accumulate, store. The MSL code is tighter than the equivalent CUDA because Apple's GPU architecture has different opinions about what is fast (smaller warps, less shared memory per group, more registers per thread). The best kernels are tuned by hand to those opinions, which is part of why the Metal kernels are sometimes a generation behind the CUDA ones — adapting to a new architecture takes time.

### 13.2.3 The performance picture

On a current Apple Silicon Mac (M2 Pro or M3 Pro, with 200+ GB/s of unified memory bandwidth), Metal-accelerated Llama-3-8B-Q4_K_M generates around 40–50 tokens per second. This is competitive with mid-range NVIDIA discrete GPUs and substantially faster than the same chip's NEON-only CPU path (which hits 15–20 tokens per second on the same model).

The performance wins come from three places: the GPU's higher arithmetic throughput on dot products, the unified memory's full bandwidth (rather than CPU-DRAM bandwidth, which is somewhat lower on Apple Silicon), and the fact that the GPU can keep matmul kernels resident while the CPU handles tokenization and sampling. There is no equivalent to PCIe-attached GPU's idle gaps.

The Metal backend's command-buffer batching is where the kernel-launch story differs from CUDA's. Metal kernel submissions are queued into a `MTLCommandBuffer`, which is then submitted as a unit to the GPU. The backend batches multiple ggml ops into one command buffer to amortize the submission cost; the boundary at which to flush is heuristic, tuned to Apple's GPU scheduler.

> **Note: capturing a Metal frame.**
>
> If you suspect a bug or a perf problem in the Metal backend, Xcode's "Capture GPU Frame" debugger is the right tool. It records every Metal API call during one frame (or one command-buffer submission), shows the kernels that ran, their argument bindings, and timing. The interface is mostly aimed at games but works fine for compute. Set `MTL_CAPTURE_ENABLED=1` in your environment, run the program, and Xcode will offer to capture.

## 13.3 The Vulkan backend

Vulkan is the "everywhere else" GPU backend. Where CUDA needs an NVIDIA GPU and Metal needs an Apple platform, Vulkan runs on AMD GPUs, Intel iGPUs and discrete cards (Arc), NVIDIA GPUs (as a secondary path), Adreno on Android phones, Mali on ARM SoCs, the Steam Deck, and any number of niche platforms. If you want one backend that runs on the most hardware, Vulkan is it.

The source is in `ggml/src/ggml-vulkan/`:

```
ggml-vulkan.cpp           — host code, backend interface
ggml-vulkan-shaders.cpp   — generated SPIR-V binaries (built from .comp files)
vulkan-shaders/*.comp     — kernels in GLSL
```

The Vulkan model is more verbose than CUDA's. A kernel is written in GLSL (or HLSL, less commonly), compiled to SPIR-V (a portable bytecode), then JIT-compiled to native instructions by the GPU driver. The host code creates a `VkPipeline` from the SPIR-V, allocates descriptor sets to bind buffers, fills push constants with small parameters, and dispatches via `vkCmdDispatch`. There is significant boilerplate.

### 13.3.1 A shader, in fragments

A Vulkan compute shader for `mul_mat_q4_0`, in GLSL:

```glsl
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer SrcWeights { uvec2 data[]; } x;
layout(set = 0, binding = 1) readonly buffer SrcAct     { i8vec4 data[]; } y;
layout(set = 0, binding = 2) writeonly buffer Dst       { float data[]; } dst;

layout(push_constant) uniform Params {
    int ne00, ne01, ne10, ne11;
} params;

void main() {
    /* one workgroup per output row; threads share work within the row */
    const uint row = gl_WorkGroupID.x;
    const uint tid = gl_LocalInvocationID.x;

    /* per-thread accumulator */
    float sum = 0.0;
    for (uint i = tid; i < params.ne00 / 32; i += 32) {
        /* load Q4_0 block, unpack, dot against Q8_0 activation block */
        /* ... */
    }

    /* warp-level reduction */
    for (uint offset = 16; offset > 0; offset /= 2) {
        sum += subgroupShuffleXor(sum, offset);
    }
    if (tid == 0) dst.data[row] = sum;
}
```

The GLSL is a recognizable cousin of the CUDA kernel: workgroup-and-thread indexing maps to CUDA's block-and-thread; readonly/writeonly buffers map to CUDA's `__restrict__` pointers; push constants map to small kernel arguments. The differences are syntactic.

The generation step matters. Each `.comp` file in `vulkan-shaders/` is compiled to a SPIR-V binary at *build time* by `glslc`, then embedded in the C++ source as a byte array. At runtime, the host code creates pipelines from these embedded binaries. This avoids shipping a GLSL compiler with the binary at the cost of larger executables.

### 13.3.2 Why Vulkan is hard to make fast

Vulkan is the hardest backend to optimize for, for two reasons.

First, the *driver* matters as much as the hardware. The same SPIR-V binary running on AMD's RADV (Linux open-source) driver vs. AMD's AMDVLK (Linux closed) vs. AMDGPU-PRO produces visibly different performance, despite running on the same hardware. The same is true for Intel's various Vulkan paths. Maintaining performance across drivers is a real ongoing cost.

Second, Vulkan has fewer specialized instructions exposed than CUDA. There is no equivalent of `mma.sync` (tensor core instructions); they are visible only through extensions, and not every driver supports the relevant extensions. ggml uses NVIDIA-specific extensions when available (`VK_NV_cooperative_matrix`, etc.) for tensor-core-like throughput; on AMD it uses the equivalent `VK_KHR_cooperative_matrix`; on others it falls back to pure-shader code.

The result: Vulkan performance is competitive with native backends on a *good* combination of GPU and driver and noticeably slower on a *bad* combination. A current AMD GPU on the latest RADV runs ggml's Vulkan backend at roughly 70% of the equivalent CUDA performance on similar-class NVIDIA hardware. An Intel iGPU on an older driver runs Vulkan at maybe half the speed it could.

### 13.3.3 RenderDoc

For Vulkan debugging, **RenderDoc** is the equivalent of Xcode's frame debugger. Capture a "frame" (here, one inference call), inspect every Vulkan API call, see the buffer bindings and the dispatched workgroups, view the input/output buffers as 2D textures or raw arrays. It is essential for tracking down argument-binding bugs, which are the most common source of "Vulkan kernel produces wrong output" issues.

> **Note: SPIR-V and the language frontier.**
>
> SPIR-V is the IR; GLSL is one front-end. There are others — HLSL via DXC, CUDA-style C++ via Clang's SPIR-V backend, and emerging frontends like Slang. ggml's Vulkan kernels are GLSL today, but nothing in the abstraction prevents adopting a different frontend for new shaders if it produces clearer code. The Slang language in particular has been discussed as a potential replacement; it would unify some of the divergence between CUDA and Vulkan kernels. Watch this space.

## 13.4 The SYCL backend

SYCL is Intel's answer to "a portable, high-level GPU programming model." The source language is C++ with extensions; the runtime targets Intel iGPUs, discrete Arc GPUs, and (with hardware vendor implementations) other GPUs too. The compiler is part of Intel's oneAPI toolkit.

The ggml SYCL backend lives in `ggml/src/ggml-sycl/`. Structurally it resembles CUDA — host dispatcher, per-op kernel files, similar division of labor — but the source is SYCL C++ rather than CUDA C++. The translation is mostly mechanical for kernels that don't use vendor-specific intrinsics; for kernels that do, the SYCL paths often have their own implementations.

The primary use case is Intel discrete GPUs (Arc A-series, the larger Data Center GPU Max series). On Intel Arc A770, ggml's SYCL backend runs Llama-3-8B-Q4_K_M at roughly 25 tokens per second — comparable to mid-range NVIDIA discrete cards. On Intel iGPUs (the integrated graphics in modern laptops), SYCL provides a non-trivial speedup over CPU but usually less than the latency benefit of running on the CPU's NEON/AVX paths and avoiding the iGPU dispatch overhead.

SYCL is the right answer when you have Intel discrete GPU silicon and want to use it. Outside that niche, the native backends are usually a better choice.

## 13.5 HIP/ROCm for AMD

AMD's HIP (Heterogeneous-Compute Interface for Portability) is a CUDA-clone API: most CUDA C++ code translates to HIP via search-and-replace (`cudaMalloc → hipMalloc`, `__global__` stays the same, etc.). The ROCm runtime is what runs HIP code on AMD GPUs.

ggml's HIP backend in `ggml/src/ggml-hip/` is largely auto-generated from the CUDA backend by a `hipify` pass. It runs on AMD's Instinct datacenter GPUs (MI200, MI250, MI300) and on AMD's consumer Radeon GPUs that ROCm supports (a moving target — historically only some cards qualify).

On supported AMD hardware, HIP performance is similar to CUDA on comparable NVIDIA hardware, with a few percent variation in either direction depending on the kernel. For users with AMD datacenter GPUs, HIP is the right backend. For users with consumer Radeon GPUs, HIP is a strong choice when supported by their card's ROCm version, with Vulkan as the alternative.

The split between Vulkan and HIP on AMD consumer cards is a frequent source of confusion. The short version: HIP is faster but supports fewer cards; Vulkan supports every card but is sometimes slower. Try HIP first if your card is on the supported list; otherwise Vulkan.

## 13.6 The long tail: CANN, MUSA, OpenCL

Three more backends round out the supported list.

**CANN** (Compute Architecture for Neural Networks) is Huawei's API for their Ascend NPUs. The Ascend is a non-trivial piece of silicon used in Huawei's data centers and increasingly in third-party servers in China. ggml's CANN backend is in `ggml/src/ggml-cann/`. It runs on Ascend 910/910B NPUs and supports a subset of ops; the rest fall back to CPU.

**MUSA** (Moore Threads Universal Software Architecture) is the API for Moore Threads' MTT GPUs, a Chinese consumer GPU line. The ggml MUSA backend in `ggml/src/ggml-musa/` is largely auto-generated from CUDA, similar to the HIP approach. Performance is comparable to mid-range NVIDIA hardware on supported workloads.

**OpenCL** is the elder statesman: a 2009 portable GPU compute API that has been superseded by CUDA on NVIDIA, by Metal on Apple, and largely by Vulkan and SYCL elsewhere. ggml's OpenCL backend exists primarily for Adreno GPUs on Android and a handful of other niches where neither Vulkan nor a vendor-native API is available. Performance is modest; the backend is maintained mostly as a compatibility path.

Each of these is documented in their respective directories. The pattern is consistent: a host-side dispatcher implementing the backend interface, plus per-op kernels in whatever language the platform requires. Reading one carefully prepares you for reading any of them.

## 13.7 Porting an op to a new backend: a checklist

If you want to add a new operator to a backend, or add a new backend to the library, the work has a fairly predictable shape. Distilled from the patterns visible in recent PRs:

1. **Find the canonical implementation.** Almost always the CPU implementation. Read it; understand the math, the tile pattern, and the dispatch on input dtype.

2. **Find a similar op already on your backend.** If you are porting `silu` to Metal, look at how `relu` or `gelu` is done. The shape will tell you the conventions for argument binding, threadgroup sizing, and output shape.

3. **Write the kernel.** Translate the math. Watch out for cross-architecture differences in numerical behavior — denormals, rounding, transcendentals. fp16 atomic adds, in particular, have different semantics across vendors.

4. **Wire up the dispatch.** Add a case in the backend's `compute_forward` or equivalent. Fill in the buffer arguments, set the launch dimensions, dispatch.

5. **Add `supports_op` reporting.** Update the backend's `supports_op` to return true for the new op (with appropriate dtype filtering).

6. **Test it.** Write a test in `tests/test-backend-ops.cpp` that runs the op on every backend and compares outputs. The test framework already exists; you fill in your shape.

7. **Benchmark it.** Compare against the CPU implementation. If your backend's version is slower, find out why before merging.

8. **Submit a PR.** Small, focused changes are easier to review than large ones; a single new op is a 200-line PR; a whole new backend is a multi-month, multi-PR project.

> **Tip: numerical reference is the CPU.**
>
> When you write a new GPU kernel, the CPU implementation is always the source of truth. The GPU kernel's output should agree with the CPU output to within a small tolerance (typically `1e-4` for fp16 work). If you see larger gaps, do not "tune the tolerance until it passes" — find the bug. The case study in Section 13.8 is exactly this scenario.

## 13.8 Case study: a numerical mismatch between CPU and CUDA

A real bug, paraphrased from the issue tracker:

> "I switched from CPU to CUDA and the output of my model changed. Same prompt, same seed, same model, very different completion. Is this a bug?"

The answer is "almost always yes," and tracking it down is one of the most useful exercises a backend developer can go through. We will walk one such investigation, simplified.

**Symptom.** CPU and CUDA produce different logits for the same input. The differences are small for early tokens, larger after a few hundred. Greedy decoding diverges by token ~5; sampling diverges immediately.

**Step 1: write a test.** The first thing to do, before anything else, is to write a small reproducer that compares CPU and CUDA output without involving the full chat loop. A test that loads the model on both backends, runs a single forward pass with a fixed input, and compares the logits. If the difference at this level is large (say, max element-wise difference > 0.1), the bug is in a specific op. If small (1e-3 or so), it might be expected fp16 vs. fp32 noise.

**Step 2: bisect to a layer.** With the test in hand, modify it to dump the activations after each transformer layer. Compare layer-by-layer. The first layer with a large divergence narrows the bug to one of a few ops in that layer.

**Step 3: bisect to an op.** Within that layer, dump the inputs and outputs of each op (`q_proj`, `k_proj`, `v_proj`, `softmax`, `attention`, `ffn_gate`, ...). The first op where CPU and CUDA disagree, given identical inputs, is the bug location.

**Step 4: read the kernel.** Read the CUDA kernel for the offending op carefully. Compare against the CPU implementation. Check, in particular: shape conventions, broadcasting, fp16 vs. fp32 accumulation, edge cases (empty rows, zero-magnitude inputs, etc.).

In the real bug this case study is based on, the issue was in a `softmax` kernel that accumulated in fp16. For inputs with very negative max values (the rest of the row was −∞ from masking), the fp16 accumulation underflowed to zero, then divided to produce NaN. The CPU implementation accumulated in fp32 and avoided the issue. The fix was a one-line change: switch the CUDA accumulator to fp32, costing a couple of percent throughput but removing the divergence.

The lesson: numerical mismatches are usually traceable to one specific op, and the bisection is more productive than scaling all of them at once. The diagnosis tools — print activations, compare layer-by-layer, read the kernel — are the same across backends. Once you have a good reproducer, the fix is often a few lines.

## 13.9 Where we are

You have toured the four major backends in detail (CUDA, Metal, Vulkan, SYCL), made a quick pass through the long tail (HIP, CANN, MUSA, OpenCL), seen the porting checklist that adds an op to a new backend, and walked through a case study debugging numerical disagreement. With Chapter 12's abstraction, this is the picture you need for production deployment work.

Chapter 14 picks up the most performance-critical operator class: attention. We will look at what FlashAttention is doing mathematically, why it is so much faster than the naive implementation, how ggml's CUDA, Metal, and Vulkan paths differ, and what the trade-offs are when you need attention with KV-cache quantization, paged layouts, or speculative decoding.

After that, Chapter 15 — the new chapter you asked for — pulls together everything in Parts III, IV, and V into a single profiling and optimization workflow. Then Chapter 16 (the llama.cpp deep dive) shows it all in production.

---

## Sidebars

> **Note: backends and Docker.**
>
> If you deploy ggml inside a container, the backend you get depends on what runtime libraries are visible inside the container. CUDA needs `nvidia-docker` (or the modern `--gpus` flag) to expose the GPU and the driver. ROCm needs the AMD Container Toolkit. Vulkan needs the appropriate ICD libraries and a device node passthrough. Metal does not work in containers (Apple does not virtualize the GPU). The most portable container is one that ships with the CPU backend and lets the host driver decide whether to add others; this is what most production deployments do.

> **Tip: cross-backend reproducibility.**
>
> If you need the same input to produce the same output across backends — for evaluation, regression testing, or scientific work — you need to be deliberate about a few things. Set the same seed for any sampler. Disable any backend-specific fast paths that change rounding (`GGML_CUDA_FORCE_MMQ` or analogous flags). Use fp32 accumulators where available. Even with all of this, perfect bit-identical output across CPU and GPU is rarely achievable, because the order of floating-point operations differs and floating-point addition is not associative. You can usually get within `1e-5` element-wise; bit-identical is a research project.

> **Going Deeper: the kernel generator.**
>
> Several of ggml's backends use code generation to produce per-quant kernel instantiations. The CUDA backend's `template-instances/` directory is filled with files generated from a small template per quant type. This is how adding a new quant flips on CUDA support without writing a new kernel by hand: the template gets re-instantiated for the new type. The same pattern shows up in Metal (with a Python script) and is being adopted by Vulkan. This is part of what makes adding a new quantization format tractable: kernels for it can be generated rather than written.

---

## Exercises

1. **Pick one backend and one op.** From the backend's source directory, find the file containing the kernel for `mul_mat_q4_0`. Read the kernel. Map every line to either an equivalent in the CPU SIMD code from Chapter 10 or to an architecture-specific concern (shared memory, descriptor sets, etc.).

2. **Profile a CUDA kernel with `ncu`.** Run any inference under `ncu --kernel-name mma_q4_K llama-cli ...`. From the report, identify the achieved bandwidth, the achieved compute throughput, and the bottleneck. Predict whether that kernel can be made faster without algorithmic changes.

3. **Run the same model across three backends.** On a machine that supports multiple, run Llama-3-8B-Q4_K_M on CPU, on CUDA (or Vulkan, or Metal), and time the difference. The qualitative pattern — GPU faster, but tokenization/sampling on CPU still costs — should be visible.

4. **Add a debug print to a kernel.** Pick the simplest kernel in a backend (say, `add` on Metal). Add a `printf` (yes, MSL supports it) that prints one element of the output. Recompile, run, see the output. The exercise is about the build/test loop more than the print itself.

5. **Read a real backend PR.** Find a recent PR that added a new backend to ggml (or that ported an op to a new backend). Identify each step of the porting checklist from Section 13.7 in the PR. The patterns from this chapter should be visible.
