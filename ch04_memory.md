# Chapter 4. Memory: The Real Bottleneck

There is a single fact that, if you internalize it, will reorganize the way you think about every other chapter in this book: **modern LLM inference is memory-bound, not compute-bound.** The bottleneck is not how fast your CPU or GPU can multiply numbers. The bottleneck is how fast it can read the model weights out of DRAM. Every clever thing ggml does — quantization, fused kernels, KV-cache layouts, mmap, the static memory planner — is, at root, an attempt to do less reading or to read more cheaply.

This chapter makes that fact concrete. We will start with the arithmetic that proves it, walk through how ggml uses `mmap` to load weights without copying them, look at what the memory planner does to graph activations, and end with the KV cache — the largest single allocation in any real LLM workload, and the reason a chat session that started fast becomes slow over time.

## 4.1 The roofline, briefly

Take a Llama-3-8B model in 4-bit quantization. The weight file is roughly 4.5 GB on disk. To generate a single token, the model needs to *read every weight at least once* — there is no way around it; every weight participates in some matmul on every forward pass. So the lower bound on the time to generate a token is:

```
  time_per_token  ≥  weights_size / memory_bandwidth
```

On a desktop CPU with 50 GB/s of DRAM bandwidth, that is `4.5 / 50 = 0.09 seconds`, or about 11 tokens per second, *assuming the matmuls themselves are infinitely fast*. On an Apple M2 Pro with roughly 200 GB/s of unified memory bandwidth, the bound is `4.5 / 200 = 0.0225 seconds`, or about 44 tokens per second. On an H100 with 3.35 TB/s of HBM, it is roughly 740 tokens per second.

These bounds match — within a factor of 1.5 to 2 — what real inference engines actually achieve on those machines. The arithmetic operations involved (matrix-vector products against quantized weights) are *not* the bottleneck; the data movement is. This is the regime called *memory-bound* in performance-engineering literature, and it has consequences.

The most important consequence: **anything that reduces weight size by a factor of K speeds up token generation by a factor of close to K**, until you are no longer memory-bound. A 7B model in fp16 (14 GB) generates tokens roughly half as fast as the same model in 4-bit (3.5 GB) on the same hardware, even though the arithmetic is more work in the 4-bit case (because of dequantization). This is the entire economic case for the quantization chapters that come next.

The second consequence: **the regime flips when you process many tokens at once.** Prompt processing, where a 1024-token prompt is processed in a single forward pass, computes 1024 outputs *per weight read*. The weights are read once and reused 1024 times across the batch. Now you are doing roughly 1024 times more arithmetic without doing more data movement, and the workload becomes *compute-bound*. This is why `pp512` (prompt processing of 512 tokens) is several times faster per token than `tg128` (token generation, one at a time) in `llama-bench` output. The same code, the same model — but a different bottleneck.

The roofline model, due to Williams, Waterman, and Patterson, plots achieved performance against arithmetic intensity (FLOPs per byte read). Workloads to the left of the "ridge point" are memory-bound; workloads to the right are compute-bound. For LLM inference, prompt processing and token generation sit on opposite sides of that ridge, and the engineering decisions you would make for one are different from those you would make for the other.

> **Tip: when someone tells you their model "isn't using the GPU".**
>
> A common observation: "I bought an expensive GPU and `nvidia-smi` shows utilization at 30%. The model must not be using the GPU efficiently." Usually the model is using the GPU as efficiently as it can and the GPU is *idle waiting for memory*. The fix is not "better kernels" — the kernels are already maxing out HBM bandwidth — but a smaller quant, or a longer batch, or a different KV-cache strategy. We will return to this in Chapter 14 (FlashAttention) and Chapter 15 (profiling).

## 4.2 `mmap`: weights without copying

A naive way to load a 4.5 GB GGUF file would be: open the file, allocate 4.5 GB of memory, read the file into the buffer, close the file. The first inference can begin once the read is complete. The problem is that on a cold cache, this takes seconds — every byte of the file has to traverse the disk-to-DRAM path before anything starts.

ggml does not do this. It uses `mmap` to map the file into the process's virtual address space, returning a pointer almost immediately. The kernel does not read any of the file's bytes yet. They are paged in *on demand*: when a memory access touches a page the kernel hasn't loaded, the kernel pauses the access, fetches the page from disk, and resumes. For sequential reads, the kernel also prefetches ahead, so a forward pass that touches the weights in order ends up reading the file at close to the disk's sequential bandwidth without the program having to manage that explicitly.

There are several consequences of this design.

**The process's reported memory usage looks alarming.** `top` will show the program with several gigabytes of "virtual" memory and a much smaller "resident" set. The virtual size includes the entire mmap'd file; the resident size is only the pages actually touched. If you have ever wondered why `llama-cli` claims 8 GB of memory but actually fits in 4 GB on a machine with not much more, this is why.

**The first token is slower than the rest.** The first forward pass page-faults its way through the weights, paying the disk-read cost. By the time the second token is generated, the relevant pages are warm in the page cache and the read cost vanishes. If you instrument `llama-cli` and graph wall time per token, you will see a clear initial spike for the first token and a flat line afterward. We will see this measurement in the case study at the end of this chapter.

**Multiple processes share the same memory.** Two `llama-cli` processes loading the same `.gguf` file each map the same pages. The kernel reference-counts those pages; only one copy lives in DRAM. If you are deploying multiple model replicas on one machine — or experimenting with several quantizations of the same model — `mmap` saves you from paying the memory cost twice. A naive `read`-based loader cannot do this.

**The OS handles eviction, not your program.** If the system runs low on memory and other processes need pages, the kernel can simply drop weight pages from the page cache; they're backed by the file on disk and can be re-read when next touched. This is "free" memory pressure relief. The downside is that on a memory-pressured system, your inference will become disk-bound mid-run, with weights paging back and forth.

**Only `mmap`-friendly file formats can do this.** A weight file laid out as concatenated, naturally aligned tensor blobs is `mmap`-friendly: the loader can hand a tensor's `data` pointer directly into the mapped region with no copy. A weight file that requires decoding (zip, hdf5 with compression, msgpack, anything that interleaves weight data with structure) cannot. GGUF is designed precisely so that, after a small header read, the bulk of the file can be `mmap`'d as raw tensor data. We will see the byte-level layout in Chapter 5.

> **Note: when not to mmap.**
>
> `mmap` shines on local files. For weights stored on a network filesystem — NFS, SMB, FUSE-mounted object storage — the page-fault model interacts badly with network latency and may produce hangs or timeouts. `llama.cpp` exposes a `--no-mmap` flag that falls back to a single read into a heap buffer; on slow filesystems, this is sometimes faster than the demand-paging path because the read is sequential and the I/O scheduler can issue a single large request. Default to `mmap`; benchmark `--no-mmap` when your weights are not on a local SSD.

In the source, the relevant code lives in `gguf.h` / `gguf.c` and in `llama.cpp`'s `llama_mmap` class. The latter is a small RAII wrapper around `mmap` (or `MapViewOfFile` on Windows, or a fallback `read` path) and produces a base pointer plus the length. The model-loading code then walks the GGUF tensor table and points each `ggml_tensor`'s `data` field into that base pointer at the right offset. No copy.

## 4.3 The activation memory plan

mmap solves the *weight* memory problem. It does nothing about *activation* memory — the intermediate tensors produced by every operator. For a single-token forward pass through Llama-3-8B, the activations across all layers add up to several hundred megabytes if allocated naively. The memory planner is what brings that down.

Recall from Chapter 3 that every non-leaf tensor in a graph carries an `op` field and `src` pointers. The planner walks the graph in topological order and, for each node, asks two questions:

1. When is this node first needed?
2. When is this node last needed (i.e., what is the latest consumer)?

The interval `[first_needed, last_needed]` is the node's *liveness range*. Two nodes whose liveness ranges do not overlap can share storage. This is the same observation that drives register allocation in compilers, but the units are tensors instead of scalars.

The implementation in `ggml-alloc.c` is a *first-fit* greedy allocator over a pool of buffers. For each tensor in topological order, it scans existing buffers for one whose last assigned tensor has gone dead, and assigns the new tensor to it; if no buffer is free, it grows the pool. The result is a small set of buffers, each cycled through several tensors, with the planner's job done at graph-build time and the runtime cost reduced to setting `data` pointers.

The planner has one wrinkle worth knowing about. Any tensor marked with `ggml_set_input` or `ggml_set_output` is treated as living forever; the planner will not reuse its buffer. This is what Chapter 3 was talking about when it said you have to mark outputs you want to read after compute. By default, the planner is aggressive: if your output tensor's last consumer is the final op, the planner sees no reason not to overwrite the output's bytes during the compute pass and will happily do so.

You can inspect the planner's decisions by setting the environment variable `GGML_DEBUG_ALLOC=1` (the exact name has shifted between versions; check `ggml-alloc.c` for the current spelling), which causes a per-tensor allocation report to be printed. For the tiny MLP from Chapter 3, this report shows two buffers — one of size 8 floats, one of size 2 floats — handling all five intermediate tensors. For a Llama-3-8B forward pass, it shows a few buffers totaling around a hundred megabytes, handling the thousands of intermediates produced by 32 transformer layers.

> **Going Deeper: why a graph-coloring approach instead of reference counting?**
>
> Reference counting works fine for an eager framework like PyTorch: when a tensor's refcount hits zero, you free it; the runtime allocator handles fragmentation. For a static graph, you can do better. Reference counting commits to a *temporal* lifetime — a tensor lives until its refcount drops — which is fine for compute but suboptimal for memory layout, because the next tensor allocated may pick a buffer that fragments the address space. A graph-coloring allocator can plan all assignments simultaneously, picking a layout that uses the smallest total footprint and consistent addresses across runs. This matters because the assigned addresses are then stable: the same forward pass, run a thousand times, hits the same cache lines for the same activations every time, and the CPU's branch predictor and cache prefetcher can adapt to it. With a runtime allocator, the addresses would shift run to run and the caches would lose this advantage.

## 4.4 The KV cache: the elephant in the room

The KV cache is the largest single allocation in a working LLM, and its memory behavior is where almost every "my chat got slow" complaint ends up.

The mechanism is straightforward. In a transformer, each layer's self-attention computes queries, keys, and values from the input. For autoregressive generation, the same keys and values would be recomputed on every step if you naively re-ran the model on the full prefix; instead, ggml — like every other LLM runtime — saves the keys and values produced for each token and reuses them. The "cache" is a per-layer buffer holding all the keys and values seen so far in this conversation.

The size of a KV cache, for a single conversation, is:

```
  kv_size = 2 (K and V)
          × n_layers
          × n_kv_heads
          × head_dim
          × seq_len
          × bytes_per_element
```

For Llama-3-8B with `n_layers = 32`, `n_kv_heads = 8`, `head_dim = 128`, in fp16 (2 bytes per element):

```
  per token: 2 × 32 × 8 × 128 × 2 = 131 072 bytes ≈ 128 KB / token
```

A 4096-token context costs roughly 512 MB of KV cache. An 8192-token context costs about 1 GB. A 32k context costs 4 GB. The *weights* of this model are 4.5 GB at 4-bit; the *KV cache* at 32k context is comparable.

This has several implications.

**Memory grows with conversation length.** A long chat session uses more memory than a short one for the same model. If you size your buffers for "Llama-3-8B with 4096-token context" you will be surprised when a user's 32k-token chat thread fails.

**Memory bandwidth grows with conversation length.** Every attention step reads the entire KV cache for the current sequence. The longer the sequence, the more bytes the model has to fetch per token. This is why a chat that started at 30 tokens/sec is at 8 tokens/sec by the time it has gone on for 20,000 tokens. The model is the same; the read cost is not.

**Quantizing the KV cache helps.** ggml supports KV-cache quantization (`-ctk`, `-ctv` flags in `llama-cli`). Storing K and V in 8-bit halves the cache size and the read bandwidth, at a small quality cost. Storing them in 4-bit quarters them, at a larger cost. We will discuss the trade-offs in Chapters 7 and 14.

**Layout matters.** The KV cache is a `[n_layers][seq_len][n_kv_heads][head_dim]` tensor. Different layouts trade off between attention-step bandwidth and append-step bandwidth. ggml's default layout is tuned for the dominant workload — large reads during attention with small appends per token — but the layout has been tweaked across releases as new attention algorithms (FlashAttention, paged attention) have appeared. We will look at this in Chapter 14.

**The KV cache is *not* in the activation plan.** It lives outside the planner, allocated once at session start, sized for the maximum context the user has configured. The planner's buffers are the *transient* activations of one forward pass; the KV cache is the *persistent* state of the conversation.

In ggml, the KV cache is allocated as a separate set of tensors associated with the model's context. In `llama.cpp`, the responsible class is `llama_kv_cache` (the file `src/llama-kv-cache*.cpp`), which manages the lifecycle, supports cache shifting (when the prefix slides to make room for new tokens), and supports prefix sharing across slots (when multiple decode streams share the same prompt). We will tour this code in Chapter 16.

> **Warning: do not size the KV cache to "max context" by default.**
>
> A surprisingly common mistake in production deployments is to allocate the KV cache for the model's maximum trained context length — `n_ctx_train`, perhaps 128k tokens — at every session start, "just in case." This is gigabytes of memory per session that almost no one uses, and on a server with multiple slots, it crashes you. The right approach is to size the KV cache for the *expected* context (with a margin) and either reject longer requests or grow on demand. The `-c` / `--ctx-size` flag in `llama-cli` and the `n_ctx` parameter in the C API both control this. Pick a number, do not pick the maximum.

## 4.5 NUMA, huge pages, and the things you do not want to debug

A memory-bound workload exposes everything the operating system does to your memory subsystem. Two things show up with enough frequency to be worth knowing about even if you never touch them.

**NUMA.** Multi-socket servers have non-uniform memory access: each CPU socket has its own DRAM, and accessing the *other* socket's DRAM costs roughly 1.5× the latency and 0.5× the bandwidth. If your inference threads run on socket 0 but the weights are mmap'd into socket 1's memory, every weight access pays this penalty. The fix is to bind threads and memory to the same socket — `numactl --cpunodebind=0 --membind=0 ./llama-cli ...` on Linux. ggml has some NUMA awareness (`--numa distribute` in `llama-cli`) that interleaves weight pages across sockets; whether that helps or hurts depends on the access pattern, the model size, and the kindness of the memory controller.

You will not encounter this on a laptop or on most cloud instances. You will encounter it on a bare-metal dual-socket server, and the symptom is "the model runs at half-speed on a more expensive machine."

**Huge pages.** The kernel manages memory in 4 KB pages. The TLB — the translation cache that maps virtual addresses to physical addresses — has a limited number of entries. For a 4.5 GB weight file, you need roughly a million pages, and the TLB cannot hold them all; every access can incur a TLB miss, which is a few extra cache lines of pagetable lookup.

The fix is huge pages: 2 MB or 1 GB pages, of which a few hundred or a few are enough to map the whole model. On Linux, *transparent huge pages* (THP) is on by default in many distributions and tries to use 2 MB pages opportunistically. Whether this helps for ggml depends on the kernel's THP policy, the file allocator's alignment, and the hardware. There are reproducible cases where huge pages give a 5–10% speedup; there are also cases where they hurt because of allocation overhead. The pragmatic advice is: do not change THP defaults unless you have measured.

**Page-cache pressure.** On a server running multiple processes, the page cache containing your weights can be evicted by another process's I/O. If you are running on a host with significant non-inference workload, you can pin the weight pages with `mlock` (passed via `--mlock` to `llama-cli`). This costs memory you cannot reclaim and is only sensible on dedicated inference hosts.

Each of these is a tail problem you do not need to think about until you do. The point of mentioning them here is that, when you eventually meet a "the same code is slow on this machine" mystery in Chapter 15's profiling chapter, NUMA, huge pages, and page-cache pressure are the candidates that hide outside any tool you would normally reach for.

## 4.6 A measured case study

To close the chapter, an experiment you can reproduce. Run `llama-cli` against the Llama-3-8B-Q4_K_M model and watch its memory and timing footprint. The numbers below are illustrative of what you will see on a 16 GB Apple M2 Pro; absolute values will differ on your machine, but the *shapes* of the curves are universal.

```
$ ./build/bin/llama-cli \
    -m models/llama-3.1-8b-instruct-Q4_K_M.gguf \
    -p "Tell me about ggml." -n 256 -c 4096
```

Watch `RES` (resident memory) in `top` from the start.

```
   t = 0.0 s  RES =   80 MB     # process started, weights mapped, none touched
   t = 0.5 s  RES =   95 MB     # mmap'd, header read, KV cache allocated
   t = 0.6 s  RES =  600 MB     # first matmul: K, Q projections paged in
   t = 0.9 s  RES = 2300 MB     # halfway through layers
   t = 1.4 s  RES = 4500 MB     # all weights paged in, first token emitted
   t = 1.5 s  RES = 4530 MB     # second token; KV cache grew by 128 KB
   t = 30 s   RES = 4560 MB     # after 256 tokens; KV cache grew by 32 MB
```

Two things are visible. The resident set jumps from 80 MB at start to 4.5 GB by the time the first token is emitted, because the first forward pass faults in every page of the weight file. Subsequent tokens add only the per-token KV-cache growth (about 128 KB per token, totaling 32 MB across 256 generated tokens).

Now graph the wall time per token:

```
   token  1: 1300 ms     # cold weights — paging dominates
   token  2:   42 ms
   token  3:   41 ms
   token  4:   41 ms
   ...
   token 50:   42 ms
   token 100:  44 ms
   token 200:  47 ms     # KV cache larger; attention reads more
   token 256:  49 ms
```

Token 1 paid the full disk-to-DRAM cost of 4.5 GB of weights at the SSD's bandwidth. Tokens 2–256 paid only the DRAM-to-cache cost of the same weights, plus a slowly growing KV-cache cost. The shape of this curve — a tall first bar followed by a flat tail with a slight upward slope — is the signature of memory-bound inference with mmap'd weights and a growing KV cache, and it shows up on every machine that runs ggml.

If you re-run the same command immediately:

```
   token  1:   85 ms     # weights still in page cache from previous run
   token  2:   42 ms
```

The first-token spike is gone. The page cache from the previous run is still warm, and `mmap` simply hands those pages back. Reboot, drop caches with `echo 3 > /proc/sys/vm/drop_caches` (Linux), or wait for the kernel to evict, and the spike returns.

This experiment is the running example for Chapter 15's case study. The skills it relies on — reading `RES`, timing per token, distinguishing cold from warm — are exactly the tools the profiling chapter will formalize.

## 4.7 Where we are

The library's stance on memory has three layers:

1. **mmap for weights.** Loaded lazily, shared across processes, evictable by the kernel, free copy avoidance. Costs a slow first token; nothing else.
2. **Static memory plan for activations.** Computed at graph-build time, reuses buffers within a forward pass, predictable and cache-friendly.
3. **Dedicated buffer for the KV cache.** Allocated once per session, grows linearly with context length, is the dominant memory cost beyond a few thousand tokens.

Each layer corresponds to a different *kind* of memory pressure: weights are read-only and shared, activations are short-lived and reused, KV cache is read-write and persistent. ggml gives each kind the allocator that suits it.

The next chapter takes the first layer apart. We will look at the GGUF file format byte-by-byte, write a minimal reader, and understand exactly what is on disk that `mmap` is making available to the running program.

---

## Sidebars

> **Going Deeper: arithmetic intensity, in numbers.**
>
> A matrix-vector multiplication of a `[4096, 4096]` weight matrix against a `[4096]` activation does:
>
> ```
> FLOPs = 2 × 4096 × 4096   ≈ 33.5 million
> bytes = 4096 × 4096 × 0.5 ≈   8.4 million  (4-bit weight)
> intensity = FLOPs / bytes ≈ 4
> ```
>
> Four FLOPs per byte. A modern desktop CPU at 100 GFLOPs and 50 GB/s has a ridge point of `100/50 = 2` FLOPs per byte; an H100 at 1000 TFLOPs and 3 TB/s has a ridge of `333` FLOPs per byte. The matvec sits well above the CPU's ridge (compute-bound on CPU, in principle) but well below the H100's (memory-bound on GPU). In practice the CPU rarely hits its peak FLOPs because of vectorization, decode, and dispatch overhead, so even on CPU a matvec is bandwidth-bound at small sizes. By contrast, a matrix-matrix multiply with a 1024-token batch has intensity around `2 × 1024 = 2048` FLOPs per byte, and is firmly compute-bound on every realistic hardware. This is the formal version of Section 4.1's claim about prompt vs. token generation.

> **Tip: a one-line memory diagnosis.**
>
> If you are debugging a memory issue in `llama.cpp`, try this first:
>
> ```
> $ /usr/bin/time -v ./build/bin/llama-cli -m model.gguf -p ... -n 64 2>&1 | grep -E '(Maximum resident|Major.*faults|Minor.*faults)'
> ```
>
> The "Maximum resident set size" tells you the high-water mark. The "Major page faults" count tells you how much disk I/O happened during the run; on a warm cache this should be zero. A non-zero major-fault count is the signature of either a cold cache or memory pressure evicting weight pages mid-run — both worth knowing about before you investigate further.

> **Note: pinned host memory and the GPU backends.**
>
> When the CPU and GPU backends are both in use, every transfer between them is a memcpy across the PCIe bus (or, on Apple Silicon, across the unified-memory boundary, which is essentially free). For PCIe systems, the transfer is faster if the host buffer is *pinned* — locked into physical memory so the GPU's DMA engine can read it without an extra copy. ggml's CUDA backend asks for pinned memory for staging buffers used in transfer; the cost is that pinned memory cannot be paged out, so over-allocating it on a small machine makes the OS unhappy. The relevant code is in `ggml-cuda/ggml-cuda.cu` around the `ggml_cuda_pool` definitions. We return to this in Chapter 13.

---

## Exercises

1. **Confirm the roofline on your hardware.** Run `llama-bench` on TinyStories and on a larger model (Llama-3-8B if it fits, otherwise a smaller open model) at Q4_K_M and at fp16. Compute, for each, the implied memory bandwidth: `weights_bytes / (1 / tg_tps)`. Compare against your machine's spec-sheet bandwidth. The ratio should be between 0.5 and 1.0 for well-optimized inference; smaller numbers indicate either a kernel inefficiency or another bottleneck. If you see a number above 1.0, you have probably miscounted the weights.

2. **Watch the page cache fill.** On Linux, run `vmstat 1` in another terminal while you start `llama-cli` from a cold cache (drop caches first if you have root). Note the `cache` column and the `bi` (block-in) column. The transition from "weights paging in" to "weights warm" should be visible in the data.

3. **Mmap vs. read.** Run `llama-cli` once with default mmap and once with `--no-mmap`. Compare the first-token latency on a cold cache and on a warm cache. Predict what each combination will look like before you measure, then check.

4. **Compute your KV cache footprint.** For the model you have loaded, look up `n_layers`, `n_kv_heads`, and `head_dim` (visible at the top of `llama-cli`'s startup output, or in `gguf-dump`). Compute the bytes-per-token of KV cache at fp16, q8, and q4. Compute the total KV-cache size at the largest context length you intend to support. Check that this fits inside your memory budget *plus* the weight size.

5. **Watch the planner.** Take the tiny MLP from Chapter 3 and add a printout of `t->data` for every intermediate tensor *after* compute. Note which tensors share addresses. Then make the MLP larger — add a second hidden layer, a third, a fourth — and observe how the number of distinct buffers stays small even as the number of tensors grows. This is the planner doing its job. Bonus: use `ggml_set_output` on a middle-layer tensor and observe the plan change.
