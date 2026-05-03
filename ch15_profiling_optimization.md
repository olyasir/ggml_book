# Chapter 15. Profiling and Optimization

The previous twelve chapters have given you a vocabulary: tensors, graphs, mmap, quantization formats, SIMD intrinsics, backend buffers, FlashAttention. What they have not given you is a *workflow*. When a user reports that their inference is slow, what do you actually do? Where do you click? Which command do you run first? Which numbers tell you which kind of bottleneck you are facing?

This chapter answers those questions. It is the chapter that turns the previous twelve into something you can use under deadline. By the end you will have a reproducible procedure for taking a slow inference, finding why it is slow, fixing it, and being honest with yourself about whether the fix worked.

The discipline is more important than the tools. Profiling is mostly about not lying to yourself, and the most common ways inference engineers lie to themselves — measuring the wrong thing, optimizing what is already fast, declaring victory on a non-reproducible run — are easier to fall into than to avoid. We will name them as we go.

## 15.1 The mental model

Before any tool, the picture you should hold in your head when someone says "my inference is slow":

```
                              ┌─────────────────────────────┐
                              │        Application          │
                              │  (chat loop, RAG, agent)    │
                              └──────────────┬──────────────┘
                                             │
       ┌─────────────────────────────────────┼──────────────────────────┐
       │                                                                │
       │   tokens/sec                                                   │
       │   ▲                                                            │
       │   │                                                            │
       │   │     ┌─────────────────────────────┐                        │
       │   │     │  prompt processing          │                        │
       │   │     │  (compute-bound regime)     │  ← matmul throughput   │
       │   │     │                             │    BLAS, tensor cores   │
       │   │     │  ───────────                │                        │
       │   │     └─────────────────────────────┘                        │
       │   │                                                            │
       │   │                                                            │
       │   │       ┌──────────────────────┐                             │
       │   │       │  token generation    │                             │
       │   │       │  (memory-bound)      │  ← bandwidth, KV cache,     │
       │   │       │                      │    quant choice             │
       │   │       │  ──                  │                             │
       │   │       └──────────────────────┘                             │
       │   │                                                            │
       │   └─────────────────────────────────────►                       │
       │                  context length                                │
       │                                                                │
       └────────────────────────────────────────────────────────────────┘
```

Two regimes, separated by where the bottleneck is.

**Compute-bound** workloads — large prompts, big batches, prompt processing — are limited by the GPU/CPU's arithmetic throughput. The fix space is "use better kernels, better matmul, tensor cores, BLAS, fused ops." If your tokens/sec on prompt processing is below your hardware's theoretical compute, this is where the slack is.

**Memory-bound** workloads — single-token generation, the bulk of chat inference — are limited by DRAM bandwidth. The fix space is "read fewer bytes": smaller quant, KV-cache quantization, prefix caching, speculative decoding. Better kernels at this end produce zero speedup; the kernel is already waiting for memory.

Different bottleneck, different fix space. The single most common mistake is to apply a compute-side optimization to a memory-bound workload (or vice versa), conclude that "the optimization doesn't work," and try something else. Always know which regime you are in before reaching for a fix.

## 15.2 What to actually measure

A "tokens per second" number is a useful summary, but it hides several distinct quantities that mean different things to different stakeholders.

**Time to first token (TTFT).** From "user hits enter" to "first token appears on screen." Dominated by prompt-processing time, plus model load if it is cold, plus tokenization. Important for interactive chat: a long TTFT feels like a stuck UI even when the throughput is fine.

**Time per output token (TPOT).** The steady-state time between consecutive output tokens, after the first. Dominated by single-step token generation. The reciprocal is the "tokens per second" number you usually see. Important for both perceived fluency (slower than reading speed feels laggy) and for total response time on long answers.

**End-to-end latency.** TTFT plus the sum of all TPOTs. The single number a user perceives as "how long did this take."

**Throughput.** For a multi-tenant server, total tokens emitted per second across all users. Dominates capacity planning. Different from per-user latency: a server can have high throughput and bad TTFT if it is batching aggressively.

**p50, p95, p99 latency.** The median, 95th, and 99th percentile of the latencies above. The median tells you the typical case; p95 and p99 tell you the tail. A server with low median latency and high p99 has occasional cliffs that real users will notice.

**Prompt-cache hit ratio.** Fraction of incoming requests whose prompt prefix is already in the model's KV cache from a previous request. High hit ratio → low TTFT for repeat queries; zero hit ratio → every request pays prompt-processing cost. Worth tracking explicitly.

**Memory bandwidth utilization.** What percentage of the hardware's spec-sheet bandwidth your inference is achieving. For a memory-bound workload, this should be 70%+. If it is 30%, there is bandwidth on the table.

**Memory residency.** Peak memory used during a session. The high-water mark is what matters for capacity planning, not the average.

A productive measurement run produces a small dashboard with several of these. If you only collect "tokens/sec," you cannot diagnose whether a slow request is slow because TTFT is bad, TPOT is bad, or some specific request hit a tail.

> **Tip: report variance, not just median.**
>
> A common bad benchmark: "Llama-3-8B runs at 50 tokens/sec on my setup." Maybe. Was that one run? Five runs? A hundred? With the cache cold or warm? With other processes on the box? The honest report is "median X tokens/sec, p95 Y, over N runs of M tokens each, on a machine with [details]." The variance tells reviewers as much as the median, and the methodological details let someone reproduce.

## 15.3 CPU profiling

For CPU-only inference (or for the CPU side of a hybrid run), three tools cover most of the territory.

### 15.3.1 `perf stat` for the per-second view

`perf stat` is the first thing to reach for when you want to know what the CPU is doing during inference. A useful invocation:

```
$ perf stat -d -d -d -- ./build/bin/llama-cli -m model.gguf -p "..." -n 64
```

The output is a table of hardware counters: instructions executed, cycles consumed, IPC (instructions per cycle), L1/L2/L3 cache misses, branch mispredictions. The interesting numbers for inference work:

- **IPC (instructions per cycle).** A scalar IPC of 1–2 is normal; SIMD-heavy code can push higher (instructions retire many ops in parallel). An IPC of 0.3 means the CPU is stalled most of the time, usually on memory.
- **L1-dcache-load-misses.** The miss rate (misses per load) tells you whether your hot data fits in L1. For inference with quantized weights, weights miss L1 by definition (they live in DRAM); activations should hit. A high activation L1 miss rate suggests cache pollution, which usually means a tile-size or scheduling bug.
- **LLC-load-misses.** Last-level cache (L3 on most chips). High miss rate combined with high IPC means you are bandwidth-bound (which is fine for memory-bound workloads); high miss rate with low IPC means memory latency is dominating.
- **Branch-misses.** Should be very low (under 1%). High branch-miss rates suggest unpredictable dispatch — sometimes a sign of indirect calls in a hot loop.

The most useful single number from `perf stat` is the achieved memory bandwidth, which `perf stat` does not directly report but you can derive: `(LLC-load-misses × cache-line-size) / wall-time`. If that number is close to your DRAM's spec-sheet bandwidth, you are bandwidth-bound and the fix space is "fewer bytes," not "faster kernels."

### 15.3.2 `perf record` and flame graphs

When `perf stat` tells you *that* something is slow, `perf record` tells you *what* is slow.

```
$ perf record -F 999 -g -- ./build/bin/llama-cli -m model.gguf -p "..." -n 64
$ perf report -g
```

The `-F 999` sets a 999 Hz sampling rate; `-g` records call stacks. After the run, `perf report` shows a tree of where the program spent its time. For ggml, you will typically see most time in the matmul kernels (under whatever names they have on your platform: `ggml_vec_dot_q4_K_q8_K`, `mma_q4_K`, etc.).

Flame graphs are easier to read than `perf report`'s text. Use Brendan Gregg's `FlameGraph` scripts:

```
$ perf script | ./stackcollapse-perf.pl | ./flamegraph.pl > out.svg
```

Open the SVG in a browser. Wide bars are where time was spent; tall stacks are deep call chains. A typical flame graph for `llama-cli` shows a tall stack ending in matmul/dot-product kernels, with smaller bars for softmax, RoPE, sampling, and tokenization.

What to look for:

- **A bar that is wider than you expect.** If softmax is 15% of total time, that is unusual; the matmuls should dominate. Investigate.
- **Time in `cudaMemcpy` or backend transfers.** If you see significant time spent in copy operations on a hybrid CPU+GPU build, look at whether you can keep more data on one side.
- **Time in tokenization or sampling.** If the sampler is taking 5% of total time, it is worth optimizing; if 0.5%, it is not.

### 15.3.3 Platform-specific tools

On Linux x86, `perf` covers most needs and `vtune` (Intel's tool) goes deeper for Intel-specific workloads — top-down microarchitecture analysis, memory-access patterns at cache-line granularity, frontend bottlenecks. Free for non-commercial use.

On macOS, **Instruments** is the equivalent. The "Time Profiler" template captures stack samples; the "System Trace" template adds I/O and threading information. Instruments has a flame graph view built in. Apple Silicon's CPU performance counters are exposed through Instruments rather than through any analog of `perf stat`.

On Windows, **Windows Performance Recorder** plus **Performance Analyzer** are the equivalent stack. Less common in the ggml community but supported.

## 15.4 GPU profiling

The CPU tools above stop at "the GPU is doing something." For what the GPU is doing, you need backend-specific tools.

### 15.4.1 NVIDIA: `nsys` and `ncu`

For the CUDA backend, the workflow has two steps.

**`nsys` (NVIDIA Nsight Systems)** captures a timeline of an entire program. Kernels, memcpys, host-side activity, all in one view. Run:

```
$ nsys profile -o trace --stats=true ./build/bin/llama-cli -m model.gguf -p "..." -n 64
```

Open `trace.nsys-rep` in the Nsight Systems GUI (or read the auto-printed stats). You see a timeline:

- The CPU thread issuing kernels.
- The GPU's compute streams running them.
- Memory transfers (host-to-device, device-to-device).
- Idle gaps where the GPU is waiting for the CPU or vice versa.

Three things to look for:

- **GPU utilization.** Is the GPU busy continuously, or is it idle waiting for the CPU? A "busy 90% of the time" GPU is good; a "busy 30%" GPU points at host-side bottlenecks.
- **Kernel launch overhead.** If you see thousands of tiny kernels with gaps between them, you may be launch-bound — the time to dispatch each kernel exceeds its compute time. The fix is fusion or larger workloads.
- **Data movement.** Significant time in `cudaMemcpy` is a sign of a hybrid placement that is moving more than it should.

**`ncu` (NVIDIA Nsight Compute)** profiles individual kernels in detail.

```
$ ncu --target-processes all \
       --kernel-name regex:".*mma_q4_K.*" \
       --section MemoryWorkloadAnalysis \
       --section ComputeWorkloadAnalysis \
       ./build/bin/llama-cli -m model.gguf -p "..." -n 8
```

The output is per-kernel-launch: achieved memory bandwidth (vs. peak), achieved compute throughput (vs. peak), occupancy, register usage. The "Memory Workload Analysis" section directly tells you whether the kernel is bandwidth-bound. If the achieved-vs-peak ratio is 90%+, no kernel rewrite will help; the fix is upstream.

### 15.4.2 Apple: Metal Frame Capture

On Apple Silicon, the equivalent is Xcode's Metal Frame Capture. Set `MTL_CAPTURE_ENABLED=1`, run the program, capture in Xcode. The capture shows every Metal command buffer, every kernel dispatch, the memory bound to each, and timing per kernel. Less polished than `nsys` but adequate for diagnosing major issues.

The "Metal Performance HUD" can be enabled via developer settings to overlay live performance counters on a window — useful for interactive workloads, less so for CLI tools.

### 15.4.3 Vulkan: RenderDoc

For the Vulkan backend, **RenderDoc** captures every API call during a "frame" (here, one inference call), shows the kernels dispatched, the buffers bound, and per-kernel timing. It is the most useful tool for debugging Vulkan-specific issues — wrong buffer bindings, layout mismatches, descriptor set leaks — and also has decent profiling for performance work.

For pure performance, `ncu`-equivalent vendor tools exist for AMD (Radeon GPU Profiler) and for Intel (VTune's GPU mode), but RenderDoc is the cross-vendor first stop.

## 15.5 Application-level instrumentation

Sometimes the question isn't "what kernel is slow" but "where in the model is the time going." For that, ggml has its own per-op timing.

**`GGML_PERF=1` at compile time** enables per-operator timing. The CPU backend records, for every node in the graph, the time spent in its compute function. After a forward pass, the totals can be printed. This is the easiest way to see which operator types are dominating.

**`llama-bench --output sql`** writes its results to a SQLite database, suitable for plotting and comparing across runs. Useful when running parametric sweeps (different quants, different threads, different contexts).

**Per-op annotations.** When you suspect a specific op is slow, the most direct diagnostic is to wrap calls to that op's compute function with `clock_gettime` and print the deltas. Crude but immediate. For sub-op work (a specific kernel within an op), `perf record` or `ncu` is more productive.

**Custom counters.** If you are working in a server context and want to track metrics over time, the standard pattern is to expose counters via a `/metrics` endpoint in your server (Prometheus-compatible) and have the surrounding infrastructure collect and graph them. `llama-server` has the basic counters built in.

## 15.6 The eight-bottleneck catalog

Most "ggml is slow" reports decompose into one of eight bottlenecks. Each has a profiling signature and a fix. Knowing the catalog turns diagnosis from "stare at numbers and guess" into a quick triage.

### 15.6.1 Wrong build

The first thing to check, every time. Is the build using the right SIMD extensions? Is it `Release` mode? Is `GGML_NATIVE` on? Is `GGML_BLAS` on if you need it?

**Signature**: tokens/sec is dramatically below what other people report on similar hardware. `perf stat` shows low IPC and few SIMD instructions in the disassembly.

**Fix**: rebuild with `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON`, plus the right backend flags.

### 15.6.2 Thread contention

Too many threads, threads bouncing between cores, threads competing for cache.

**Signature**: tokens/sec drops or plateaus as `-t N` increases past a certain N; `perf stat` shows context-switches, false sharing in `perf record`.

**Fix**: cap threads at physical cores. Pin threads with `taskset`. Avoid SMT. On hybrid Intel chips, restrict to P-cores.

### 15.6.3 Implicit `ggml_cont`

A `permute` or `view` somewhere upstream of an op that needs contiguous input forces a copy.

**Signature**: `GGML_PERF` shows surprising time in `cont` ops; `perf record` shows time in memory copies that you can't account for.

**Fix**: trace the graph; remove the unnecessary permute, or restructure so the consumer is shape-compatible.

### 15.6.4 Memory-bandwidth saturation

The roofline analysis says you are reading bytes as fast as the hardware can deliver, but the workload demands more.

**Signature**: `perf stat`'s implied bandwidth (LLC misses × line size / time) is close to spec-sheet DRAM bandwidth. `ncu` shows kernels at 90%+ of peak bandwidth.

**Fix**: this is the regime where smaller quants help. Q4_K_M → IQ3_M, KV cache to q8_0, etc. Smaller bytes, faster reads. There is no kernel-side fix.

### 15.6.5 Kernel launch overhead

Many small kernels with dispatch gaps between them.

**Signature**: `nsys` timeline shows the GPU idle in narrow gaps between many short kernels; per-kernel time is in the microseconds.

**Fix**: fusion (FlashAttention is the textbook example). Larger batches. CUDA Graphs for repeating patterns.

### 15.6.6 Host-device transfers

Hybrid CPU+GPU build moves more data than necessary.

**Signature**: `nsys` shows `cudaMemcpy` taking significant time. The reported time may be more than 5% of total.

**Fix**: rebalance layers (move more or fewer to GPU). Pin the KV cache to one side. Use unified memory on Apple Silicon (which already does this) or pinned memory on PCIe systems for the unavoidable transfers.

### 15.6.7 Cache thrashing in a custom op

An op you wrote (or modified) is producing pathological access patterns.

**Signature**: `perf stat` shows high L1 miss rate even on small data; flame graph shows time in your op.

**Fix**: reorganize the inner loop for sequential access. Add prefetching if appropriate. Tile if reuse exists.

### 15.6.8 KV cache larger than L3

Long context with large KV cache; attention reads thrash the last-level cache.

**Signature**: tokens/sec drops as context length grows, faster than the linear-in-context-length expectation.

**Fix**: KV-cache quantization. FlashAttention if not already on. Sliding-window attention for some architectures.

The catalog covers most of the reports the maintainers see. After triaging into one of these eight, the fix is usually a one-line config change or a known recipe; the hard work is the diagnosis.

## 15.7 Optimization patterns

Once you know which bottleneck you are facing, the optimization recipes are reasonably standard.

**For memory-bound workloads (most token generation):** smaller quants are the biggest lever. KV-cache quantization is often free quality-wise. Speculative decoding when you have a fast draft model. Prefix caching for repeated prompts. Layer offloading to a faster memory tier (GPU VRAM, if available).

**For compute-bound workloads (most prompt processing):** BLAS or AMX paths for unquantized matmuls. Tensor-core kernels on supported NVIDIA hardware. Larger batches if the application allows it. Fused ops (FlashAttention, fused FFN).

**For host-side overhead:** fewer kernel launches via fusion. Reduce tokenization cost (cache the tokenizer's BPE state). Async sampling — start sampling token N+1 on the host while the GPU computes the next forward pass, when the architecture allows.

**For latency-sensitive workloads:** smaller models at higher precision often beat larger models at lower precision. Aggressive prefix caching. Speculative decoding tuned for low rejection rate (similar architecture between draft and main).

**For throughput-sensitive workloads:** batch up to the GPU's capacity. Continuous batching (vLLM, not ggml, for high-tenancy). Quantization aggressive enough to fit more concurrent users in memory.

These are not exhaustive but they cover the regular cases. The chapter's running message: pick a bottleneck before picking a fix.

## 15.8 Anti-patterns

The mistakes that come up most often, named so you can recognize them in your own work and in others'.

**Optimizing the wrong thing.** Spending a week tuning a kernel that runs 0.3% of the workload. Always check, with a profiler, that the thing you are about to optimize is actually slow.

**Microbenchmarks that don't survive integration.** A kernel that beats the existing one in a tight loop on synthetic data, but produces no end-to-end speedup. Usually because the original was already memory-bound and the "improvement" only sped up compute.

**A/B with one variable changed and one not noticed.** Compiler version, build type, kernel choice, thread count — change two at once and you cannot attribute the result to either.

**Cherry-picking the best run.** Reporting the fastest of five runs. Honest reporting uses median, with variance, over enough runs to be statistically meaningful.

**Reading throughput as an effect of a fix you applied to latency.** Or vice versa. They measure different things; do not equivocate.

**Comparing across hardware.** "I made the kernel 2× faster" — on what hardware? At what context length? With what build?

**Declaring victory before integration.** A speedup that holds in `bench_kernel` may not hold in `llama-bench`. Always validate at the level of the user-visible workload.

These are not invented; they appear regularly in PR discussions and issue reports. Naming them helps reviewers (and yourself) catch them earlier.

## 15.9 An end-to-end case study

To close, a complete optimization sweep on a representative workload. We start with a baseline and apply, in sequence, the fixes from the catalog. The numbers below come from a single Llama-3-8B-Q4_K_M run on a desktop with a mid-range NVIDIA GPU (the exact hardware doesn't matter; what matters is the sequence of fixes and their relative contributions).

**Baseline.** `cmake -B build -DCMAKE_BUILD_TYPE=Release` (no `GGML_NATIVE`, no `GGML_CUDA`). Run `llama-bench`. Result: `tg128 = 8 tok/s`. CPU only, generic build. Not representative of the hardware.

**Fix 1: build correctly.** Rebuild with `-DGGML_NATIVE=ON -DGGML_CUDA=ON`. Result: `tg128 = 32 tok/s`. 4× from using the hardware.

**Fix 2: thread tuning.** Run with `-t 8 --cpu-strict 1` (pinning to physical cores). Result: `tg128 = 35 tok/s`. Modest improvement; the workload was already mostly on the GPU.

**Fix 3: FlashAttention.** Add `--flash-attn`. At short context (128 tokens), no measurable change. At 8k context, `tg128 = 40 tok/s` (vs. 28 without FA). Long-context improvement is much larger.

**Fix 4: KV-cache quantization.** Add `-ctk q8_0 -ctv q8_0`. At 8k context, `tg128 = 45 tok/s`, KV memory cut in half. Quality unchanged in any noticeable way.

**Fix 5: speculative decoding.** Add a TinyLlama-1.1B draft model (`--model-draft`). For matched prompt-completion workloads, `tg128 = 75 tok/s` effective. For mismatched workloads, the speedup degrades; A/B test on your real workload.

The cumulative improvement from the bad baseline to the tuned configuration is roughly 9×. The first 4× came from a correct build. The next 1.4× came from FlashAttention and KV-cache quant on long context. The remaining 1.7× came from speculative decoding. Each step had a clear signature and a clear fix, found by the methods in this chapter.

A run with the same prompt, the same model, the same hardware but a slightly different sequence of fixes — perhaps speculative decoding before quantization — would produce different intermediate numbers but converge to the same final point. The order of fixes is less important than the discipline of finding which fix to apply.

## 15.10 Where we are

You have a workflow now. The mental model from Section 15.1 tells you which regime you are in; the dashboard from Section 15.2 tells you what to measure; Sections 15.3 and 15.4 tell you which tool to reach for; the catalog in Section 15.6 lists the most common bottlenecks with their signatures; Section 15.7 has the standard fixes. The discipline in Section 15.8 is what separates good profiling from the kind that produces persuasive but wrong conclusions.

Chapter 16 — the long-awaited llama.cpp deep dive — uses every piece of this profiling vocabulary. We will walk the entire codebase, see how each layer of the application contributes to the metrics we measure, and finish by adding a new model architecture end to end. After that, Chapter 17 covers the broader ecosystem; Chapter 18 compares ggml against the rest of the industry; Chapters 19 and 20 look at production lessons and the road ahead.

---

## Sidebars

> **Tip: keep a "perf log."**
>
> When you optimize a system, every time you run a benchmark, write the result down with the configuration in a single file (or a small spreadsheet). Three weeks later, when someone asks "did we test X?", the answer is in the log. Without the log, you will repeat experiments and second-guess your memory. The log does not need to be elaborate — a markdown file with one line per run, recording the build, the model, the flags, and the median number — but it has to be real and complete.

> **Note: when to bring out the heavy tools.**
>
> The progression CPU → GPU profiling → ncu → kernel rewrites is a ladder. Climb it only as far as the problem requires. Most issues are diagnosed at the `llama-bench` and `perf stat` rungs; relatively few need `ncu`; very few need full kernel-level instrumentation. Bringing out a heavy tool to find a build configuration issue is a waste; bringing out `llama-bench` to chase a microarchitecture-specific stall is a different kind of waste. Match the tool to the diagnosis.

> **Going Deeper: the value of a reproducer.**
>
> The single most-shared deliverable across optimization work is a *reproducer*: a script that takes your environment from "fresh checkout" to "the slow run." Three lines of bash, the right model URL, a fixed seed, the exact `llama-cli` invocation. With a reproducer, anyone can verify the issue, anyone can A/B test a proposed fix, and the fix has a clear acceptance criterion. Without one, every conversation starts with "what hardware are you on" and ends with "I can't reproduce." When you file a performance issue or a fix PR, attach a reproducer. When you investigate a slow workload, write one before you do anything else.

---

## Exercises

1. **Build your dashboard.** For your favorite model on your favorite hardware, collect: TTFT, TPOT, p50/p95 over 50 runs, peak memory, achieved bandwidth (computed from LLC misses on CPU or measured with `ncu` on GPU). Save this as a baseline. We will compare against it after Chapter 16.

2. **Find the bottleneck.** Run `perf stat -d` (or the equivalent on your platform) on a token-generation workload. Compute the implied memory bandwidth and compare to spec sheet. Predict whether you are memory-bound; verify by running the same workload at a smaller quant and seeing whether tokens-per-second scales as the bandwidth analysis predicts.

3. **A flame graph.** Capture a perf record + flame graph of a 64-token generation. Identify the top three by-time call paths. For each, decide whether the time is going to a productive place (matmul, attention) or to something that should be cheaper (tokenizer, sampler).

4. **The catalog in your code.** Pick one of the eight bottlenecks from Section 15.6 and induce it deliberately in a small test. For example: build with `GGML_NATIVE=OFF` and observe the speed difference; or run with `-t 64` on a 16-core box and watch the contention. Write down what the profiling signature looked like.

5. **The case study, on your hardware.** Reproduce Section 15.9 on your machine (with whatever model you have). The numbers will be different; the *shape* — wrong build is the largest single factor, FlashAttention helps long context, KV quant cuts memory — should be familiar.

6. **A reproducer.** Take any performance issue you have personally encountered (or invent one). Write a five-line bash script that demonstrates it from a fresh ggml checkout. Test that someone with no prior context can run it. The discipline of writing the reproducer often surfaces issues with your own diagnosis.
