# Chapter 14. FlashAttention, Fused Ops, and the Modern Inference Kernel

Attention is the operation that makes a transformer a transformer. It is also, for any moderately long context, the most memory-bound part of inference. The standard implementation produces an `[N × N]` attention matrix in DRAM, and reading and writing that matrix dominates the cycle budget. *FlashAttention*, introduced by Tri Dao and collaborators in 2022, is a reformulation that never materializes that matrix; the speedup, on long contexts, is one of the largest single algorithmic wins in modern inference.

This chapter is about what FlashAttention is doing, how ggml implements it, and a small constellation of related techniques — KV-cache quantization, speculative decoding, continuous batching — that interact with it. By the end you will be able to read `ggml_flash_attn_ext` and the per-backend kernels behind it without getting lost, and you will know which dial to turn for which kind of attention-related performance issue.

The chapter sits between the backend tour of Chapter 13 and the profiling chapter that follows. It needs Chapter 4's memory mental model and Chapter 12's backend abstraction. If those are not fresh, briefly revisit Section 4.1 (the roofline) and Section 12.5 (multi-backend execution); the rest of the chapter assumes them.

## 14.1 Attention, in arithmetic

A single attention head, mathematically, is:

```
S = Q K^T / sqrt(d)            ◄── Q is [N, d], K is [N, d], so S is [N, N]
P = softmax(S, axis=-1)        ◄── still [N, N], probabilities
O = P V                        ◄── V is [N, d], so O is [N, d]
```

`N` is the sequence length, `d` is the per-head dimension (typically 64 to 128). The output `O` is the same shape as the inputs.

Counting bytes for fp16:

- Inputs: `3 × N × d × 2 = 6Nd` bytes (Q, K, V).
- Intermediate `S`: `N × N × 2 = 2N²` bytes.
- Intermediate `P`: another `2N²` bytes (or written into `S`).
- Output: `2Nd` bytes.

For `N = 4096` and `d = 128`: inputs are 3 MB, the attention matrix is 32 MB. The matrix is *ten times larger than the inputs*. For `N = 16k`, the matrix is 512 MB — larger than most consumer GPUs' worth of activation memory. For `N = 128k`, it is gigabytes.

The standard implementation reads and writes that matrix. Two passes, write-then-read for `S → P` (the softmax), then read for `P × V`. Total DRAM traffic is roughly `2N²` bytes for the attention matrix alone, plus the input reads. On a memory-bound machine, this is what the time looks like — `2N²` bytes divided by bandwidth gives the lower bound on attention time.

Even worse, the `N²` term scales quadratically with sequence length. Doubling the context length quadruples the DRAM traffic. For a chat that runs to 32k tokens, the attention computation, naively implemented, is 64× more expensive than the same attention at 4k.

This is the regime FlashAttention attacks.

## 14.2 The FlashAttention insight

The observation: you do not need to materialize the full `[N × N]` matrix to compute `O`. You can compute `O` block by block, with each block reading a small slice of K and V and a slice of Q, and never writing the attention matrix to memory at all.

The trick is in the softmax. A normal softmax over a row of length `N` requires reading the whole row twice — once to find the max (for numerical stability), once to compute exponentials and divide by the sum. This is why a naive blocked algorithm fails: you cannot apply softmax to a block until you know the max and sum across all blocks.

But the softmax has an *online* form. As you stream blocks of `K` past the algorithm, you can maintain a *running max* `m` and a *running scale* `l` (the sum of exponentials), and update both whenever a block contributes a new max:

```
For each block i of K (size B_r):
    Compute partial scores S_i = (Q · K_i^T) / sqrt(d)        [B_q, B_r]
    Apply mask if applicable

    m_new = max(m_old, max(S_i, axis=-1))
    correction = exp(m_old - m_new)

    P_i = exp(S_i - m_new)
    l_new = l_old * correction + sum(P_i, axis=-1)

    O_new = (O_old * l_old * correction + P_i · V_i) / l_new
    m, l, O = m_new, l_new, O_new
```

Each iteration handles one block of `K` and `V`. The intermediate scores `S_i` are size `[B_q, B_r]` — small, fits in SRAM, never goes to DRAM. After the last block, `O` holds the correct attention output, and `m`, `l` are not needed anymore.

The DRAM traffic is now: read Q once (`2 N d` bytes), read K once (`2 N d`), read V once (`2 N d`), write O once (`2 N d`). Total `8Nd`, *linear* in `N` instead of quadratic. For long sequences, this is the entire game.

The compute side is unchanged — the same multiplies and adds happen, just in a different order. The arithmetic intensity *increases* (more compute per byte read), which is good: it shifts the workload toward compute-bound, where the hardware has more headroom.

> **Note: why the online softmax is correct.**
>
> The online softmax computes exactly the same softmax as the batched version, modulo floating-point reassociation. Each correction term `exp(m_old - m_new)` is precisely the rescaling needed to convert the previous partial result to use the new global max. After processing the last block, the running `l` is the true denominator and the running `O` is the true numerator divided by `l_new` — together, they are the softmax-times-V. The math is exact; the only loss is fp rounding from doing the operations in a different order than the textbook formula.

## 14.3 ggml's `flash_attn_ext`

ggml exposes FlashAttention as a single fused operator, `ggml_flash_attn_ext`. Its signature:

```c
struct ggml_tensor * ggml_flash_attn_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap);
```

`q`, `k`, `v` are the queries, keys, and values, shaped roughly `[head_dim, n_kv_heads, seq_len, batch]`. `mask` is an optional additive mask (typically `0` for visible positions and `-inf` for masked-out positions). `scale` is the `1/sqrt(d)` factor. `max_bias` is the slope parameter for ALiBi (a positional encoding used by some models). `logit_softcap` is a value used by Gemma and a few other architectures to soft-clip the attention scores before softmax.

The op encapsulates everything an attention block does. It does not materialize `S` or `P`. The output is the same shape as `q`, holding the attended-and-projected values. A consumer code path that previously computed attention as a sequence of `mul_mat`, `soft_max`, and `mul_mat` ops now computes it with one node, and the backend kernel handles every detail.

What "the kernel" is depends on the backend.

### 14.3.1 The CUDA kernel

The CUDA backend has several FlashAttention variants in `fattn-*.cu`. We sketched them in Chapter 13; they target different shapes:

- `fattn-vec-f16.cu` — single-token query against a long KV cache. Used for token generation.
- `fattn-tile-f16.cu` — multi-token query against KV. Used for prompt processing of moderate-length prompts.
- `fattn-mma-f16.cu` — uses tensor-core MMA instructions. Used for prompt processing on Ampere+ hardware.
- `fattn-vec-f32.cu`, `fattn-tile-f32.cu` — fp32 accumulation variants for accuracy-sensitive cases.

Each variant implements the online-softmax pattern, with different tile shapes and parallelization strategies. The vector kernels parallelize across query rows (one warp per query, walking the KV cache); the tile kernels parallelize across both query and key dimensions (tensor-core friendly). The dispatch logic in `ggml-cuda.cu` picks the variant based on shape, tensor-core availability, and the user's precision preference.

On long-context generation (a 32k-token chat session producing the next token), the CUDA FlashAttention kernel is roughly 4–8× faster than the equivalent unfused sequence of ops on the same hardware. That speedup is essentially all DRAM bandwidth saved.

### 14.3.2 The Metal kernel

ggml's Metal backend has FlashAttention in `ggml-metal.metal`. The structure mirrors the CUDA code: an outer loop over Q tiles, an inner loop over KV blocks, the online-softmax updates. Metal does not have tensor-core analogues exposed at the shader level (Apple's matrix coprocessor is hidden behind Accelerate, not accessible from Metal compute), so the kernel uses regular vector instructions. On Apple Silicon, this is still bandwidth-bound for long contexts, and the FlashAttention path significantly accelerates long-context inference.

### 14.3.3 The Vulkan kernel

The Vulkan backend's FlashAttention implementation is more recent and, at the time of writing, covers the most common cases — fp16 K/V, no logit softcap, no ALiBi — with falls-back-to-CPU for the rest. The shader uses `subgroupCooperativeMatrix` extensions where available (NVIDIA, AMD with the right drivers) for tensor-core-class throughput; on hardware without those extensions, it uses pure shader code at lower throughput.

Vulkan's FlashAttention is one of the most-watched backends from a performance perspective: the gap between Vulkan and CUDA on long-context inference closes substantially when the FlashAttention path is available. New extensions and driver improvements continue to narrow it.

### 14.3.4 The CPU "FlashAttention"

The CPU backend has its own implementation under the same name. The math is the same; the parallelization is different (over output rows, with each thread handling its share of Q). On CPU, the bottleneck is also memory bandwidth, and FlashAttention's reduced traffic produces a meaningful speedup over the unfused path.

There is one catch: the CPU FlashAttention kernel is *less* tuned than the CUDA one. For some workloads, the unfused sequence of ops, each with its own dedicated CPU kernel, is competitive or even faster. ggml's CPU dispatcher heuristically chooses; the user can force one or the other with environment flags.

## 14.4 KV-cache quantization

Recall from Chapter 4 that the KV cache is the largest single allocation in a long-running chat. For Llama-3-8B at 32k context, fp16 KV is 4 GB. The KV cache is also read on every attention step — the cost of attention scales with `N × d × sizeof(element)`, where `sizeof(element)` is the per-element size of K and V.

ggml supports quantizing the KV cache. The flags in `llama-cli` are `-ctk` (cache type for K) and `-ctv` (cache type for V). Common settings:

- `f16` — default. 2 bytes per element. No quality cost.
- `q8_0` — 1 byte per element plus a small per-block overhead. ~50% memory savings. Quality loss usually negligible.
- `q4_0` — ~0.5 bytes per element. ~75% memory savings. Quality loss small but visible.
- `iq4_nl` — same size as q4_0 with a non-linear codebook. Slightly better quality.

The asymmetry between K and V is worth highlighting. K is involved in the dot product `Q · K^T`, which is a standard matmul; quantizing K reduces precision uniformly across all positions, similar to quantizing weights. V is involved in `P · V`, where P (the post-softmax probabilities) is heavily peaked — a few large values dominate the sum. Quantizing V loses precision in the V values that get aggressively weighted, which can degrade output quality more than quantizing K.

For long-context deployments, the typical recipe is `-ctk q8_0 -ctv q8_0` (50% reduction with negligible quality cost) or `-ctk q4_0 -ctv f16` (75% K reduction, V untouched). Going further than this trades real quality, especially in coherence over long contexts.

The FlashAttention kernels handle quantized KV directly: K and V are unpacked inside the kernel as they are read, with the per-block scales applied. There is no separate dequantize-then-attend pass; the quantized layout is just the in-memory layout, and the kernel reads it block by block as it walks the KV cache. This is one of the more elegant pieces of integration in ggml — quantization-aware FlashAttention is a small change to the inner loops, not a separate path.

> **Tip: a 32k-token chat on a 16 GB GPU.**
>
> Llama-3-8B at Q4_K_M weights ≈ 4.5 GB. Activations and overhead ≈ 1 GB. KV cache at 32k context, fp16 = 4 GB. Total ≈ 9.5 GB. Fits, with margin. With `-ctk q8_0 -ctv q8_0`, KV drops to 2 GB; total ≈ 7.5 GB. With `-ctk q4_0 -ctv q4_0`, KV drops to 1 GB; total ≈ 6.5 GB. The quality difference between `f16 KV` and `q8_0 KV` is, in practice, hard to measure on chat benchmarks. The difference between `q8_0` and `q4_0` is visible on long-context recall tasks. Pick `q8_0` as the default; only go to `q4_0` if you need the memory.

## 14.5 Speculative decoding

A different angle on attention performance: instead of making each token cheaper, make the model emit several tokens per forward pass.

**Speculative decoding** uses a small *draft model* — a much faster, lower-quality LLM — to propose `k` tokens at a time. The main model then runs a single forward pass with those `k` proposed tokens as input, computing what the main model would have predicted for each position. If the main model agrees with the draft on token `i`, that token is accepted; if it disagrees, all subsequent draft tokens are rejected and the process restarts from the disagreement point with the main model's prediction.

The math: on average, `α × k` tokens are accepted per round, where `α` is the agreement rate (typically 0.6 to 0.9 for a well-matched draft and main pair). If the draft is `D` times faster than the main model, total throughput is roughly `(α × k) / (1 + k/D)` × the main-model rate, which can be 2–3× faster for good parameter choices.

In ggml-shaped systems, speculative decoding is implemented as a coordination layer above the main inference loop. `llama.cpp` has a `--draft` flag in `llama-cli` and `llama-speculative` that takes a smaller GGUF as the draft model. The draft model runs in parallel with the main model's verification step; the bookkeeping for KV-cache state during speculative cycles is non-trivial (the main model's KV cache has to be rolled back when tokens are rejected).

The interaction with FlashAttention: when the main model verifies `k` proposed tokens, the forward pass is a batch of size `k`, not 1. The attention shifts from the `gemv`-style "single query against long KV" regime to a "small batch of queries against long KV" regime. The CUDA backend's tile-shaped FlashAttention kernel handles this gracefully; the vector-shaped kernel is suboptimal at small batch sizes greater than 1. The dispatch logic detects the speculative-decoding case and chooses appropriately.

Speculative decoding helps token generation, which is the memory-bound regime where most user time is spent. It does not help prompt processing, which is already compute-bound. The companion technique for prompt processing is *prefix caching* (avoid recomputing the same prompt prefix across requests), which we will see in Chapter 16.

## 14.6 Continuous batching: where ggml stops

A different attack on inference latency, primarily relevant to multi-tenant serving: *continuous batching*.

The standard "static" batching pattern: when a request arrives, wait for a few more, then run them all together as a batch. Throughput is high; latency for the first request is bad (it waits for the batch to fill). Real users do not arrive at uniform rates; the batch-fill wait dominates the experience.

Continuous batching, popularized by vLLM, replaces the static batch with a dynamic pool. Every request that has finished its prompt processing is in a slot; on each forward pass, every active slot advances by one token. New requests join immediately when slots open up; finished requests free their slots. There is no batching delay; throughput is high because slots are typically full.

The hard part is the KV cache. Static batching has a uniform context length per batch element, so all the KV blocks fit in a contiguous buffer. With continuous batching, every slot has its own context length, growing over time, and slots come and go at different rates. The conventional fix is **PagedAttention**: KV cache is allocated in fixed-size pages, slots grab pages as they need them, and the attention kernel handles the page table during reads.

ggml has a *partial* version of this. `llama-server` supports `slots` — multiple concurrent decode streams — and can rotate KV cache regions among them. It does not have full PagedAttention; the KV cache is still organized as one buffer per slot, sized for that slot's maximum context. This works well up to a few dozen concurrent users and breaks down beyond that, because the per-slot KV cache fragments memory.

For high-tenancy serving, vLLM, SGLang, or TensorRT-LLM are the better tools. We will discuss this trade-off in Chapter 18 (the industry comparison). For single-user or low-tenancy workloads — the dominant ggml use case — the simpler slot-based approach is sufficient and the implementation cost is much lower.

## 14.7 Other fused operators

FlashAttention is the most complex fused op in ggml, but not the only one. A short tour of the rest.

**`ggml_rms_norm`** fuses the `x * (1 / sqrt(mean(x²) + ε)) * weight` chain into a single op. Saves a pass over the activation buffer and the temporary tensor for `mean(x²)`.

**`ggml_silu`, `ggml_gelu`, `ggml_swiglu`** are activation functions, fused into one op with the multiply-by-weight in the case of SwiGLU. SwiGLU is the gating used by the Llama family in the FFN; fusing the gate-and-up projections with the SiLU into one kernel avoids materializing intermediate activations.

**`ggml_rope`** (rotary position encoding) applies the per-dimension rotation in one pass. Fused with frequency tables and per-head scaling in some architecture variants.

**`ggml_add`-with-broadcast** handles residual connections and bias additions in one op, avoiding intermediate buffers.

The general pattern: when a sequence of element-wise ops produces an intermediate tensor that is read once and discarded, fusing the sequence into a single op saves the intermediate's memory traffic. This is a much smaller win per op than FlashAttention (the saved bytes are smaller), but it adds up over many layers. The per-op savings are part of why ggml's CPU backend is more competitive than its line count would suggest — most of the simple element-wise ops have fused implementations.

## 14.8 The pattern for adding a fused op

If you want to add a new fused op to ggml, the path is the same as for any new operator (Chapter 9, the "Going Deeper: extending the operator set" sidebar), with extra discipline.

1. **Identify the candidate.** A sequence of ops where (a) the intermediate tensors are large, (b) the intermediates are read exactly once before being thrown away, and (c) the operators in the sequence have natural per-element correspondence.

2. **Prove it on CPU.** Write the fused CPU kernel first. Measure against the unfused sequence. If the CPU win is small, the GPU win will be smaller still.

3. **Port to GPU.** Once the CPU version is established, the GPU kernels follow. Each backend independently; expect FlashAttention-shaped landing patterns where CUDA goes first and Vulkan/Metal follow.

4. **Validate end to end.** Numerical comparison against the unfused reference. Performance measurement on real models, not just synthetic benchmarks.

The bar is high. ggml's maintainers have rejected several plausible-looking fusions because the speedup did not materialize on real workloads. Fusing increases code complexity; it has to pay back.

## 14.9 Where we are

Attention's quadratic-in-context-length DRAM cost is what made long contexts intractable; FlashAttention's online-softmax reformulation is what made them tractable; ggml's `flash_attn_ext` operator and per-backend kernels are how that win is delivered to users. Around it sits a constellation of techniques — KV-cache quantization, speculative decoding, partial continuous batching — that each address a different bottleneck in the same regime.

What is missing from this picture is the workflow for *finding* which bottleneck you are hitting. A given model on a given machine might be throttled by KV-cache memory, or by KV-cache bandwidth, or by FlashAttention kernel inefficiency, or by sampling, or by tokenization, or by host-device transfers. Knowing which one requires a profiling discipline, and that is Chapter 15 — the new chapter you asked for, and the one that turns the previous twelve chapters into a usable optimization workflow.

---

## Sidebars

> **Note: FlashAttention 2 vs. 3.**
>
> The original FlashAttention paper introduced the online-softmax algorithm. FlashAttention 2 (2023) refined the parallelization to better use GPU warps and improved throughput by 2× on average. FlashAttention 3 (2024) targets Hopper's TMA (Tensor Memory Accelerator) and asynchronous warp specialization, with another 1.5–2× improvement on H100. ggml's CUDA kernels track these advances; the production CUDA path is FlashAttention 2-equivalent on Ampere and FlashAttention 3-equivalent on Hopper, when the right code paths are enabled. The Metal and Vulkan paths use the FlashAttention 2-style algorithm with platform-specific tuning.

> **Tip: when to disable FlashAttention.**
>
> `llama-cli` exposes `--flash-attn` as a flag; many builds default it to on. There are cases to turn it off: when the kernel produces numerical mismatches you need to debug, when running on hardware whose FlashAttention path is incomplete (some old GPUs), or when comparing against historical results that used the unfused implementation. Without flash attention the unfused sequence runs; for short contexts, the difference is small, and for debug work the unfused version is easier to reason about.

> **Going Deeper: paged attention as a next step for ggml.**
>
> ggml could, in principle, gain a paged attention kernel — KV cache organized as pages, attention reads through a page table. The reasons it has not are mostly product-shaped: ggml's user base is not the multi-tenant server crowd, and the engineering cost is high. The conversation appears periodically in the issue tracker; the answer is "not yet, and not as a priority." If your workload is multi-tenant high-throughput serving, vLLM is the better tool; if your workload is single-user low-latency, the page-table overhead would be wasted complexity.

---

## Exercises

1. **Time attention with and without FlashAttention.** Run `llama-bench` or `llama-cli` on the same long-context input with and without `--flash-attn`. Measure tokens-per-second for both. The gap, in percentage terms, is what FlashAttention is buying on your hardware for your context length.

2. **Quantize the KV cache.** Run a long-context generation (4096+ tokens) with `-ctk f16 -ctv f16`, then `-ctk q8_0 -ctv q8_0`, then `-ctk q4_0 -ctv q4_0`. Measure peak GPU/CPU memory and tokens-per-second. The memory shrinks as predicted; tokens-per-second usually rises (less bandwidth pressure on KV reads).

3. **Speculative decoding.** Try `llama-speculative` (or the `--draft` flag in `llama-cli`) with a smaller version of the same model family (TinyLlama as draft, Llama-3-8B as main, for example). Measure tokens-per-second; tune `-cd` (draft tokens) up and down to find the optimum on your hardware.

4. **Read a FlashAttention kernel.** Open `ggml-cuda/fattn-vec-f16.cu`. Identify the online-softmax updates: the running max `m`, the running scale `l`, the per-block correction. Map them to the algorithm in Section 14.2.

5. **Where does attention go?** Modify the CPU compute function to print, for each FlashAttention call, the shapes involved. Run on a long-context generation; observe how the dimensions evolve as the KV cache grows. The pattern is directly visible in the per-step shapes.
