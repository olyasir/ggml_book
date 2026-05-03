# Chapter 12. The Backend Abstraction

For the first eleven chapters we have looked at ggml as if there were one place where computation happens — the CPU. That has been a useful simplification. The library actually has nine or so backends in active use (CPU, CUDA, Metal, Vulkan, SYCL, HIP, CANN, MUSA, OpenCL), with at least three more in various states of development. Every one of them implements the same operator set against the same tensor model. The mechanism that makes this work — that lets you build a graph once and execute it on whatever hardware happens to be available — is the **backend abstraction**.

This chapter is a tour of that abstraction. We will look at what a backend *is* in code, how memory is partitioned across backends, how the scheduler splits a graph and routes pieces to different devices, and how tensors move between backends when they have to. By the end you will be able to read `ggml-backend.h` and the per-backend implementations and trace how a single forward pass plays out across CPU and GPU.

This is also the chapter where the heterogeneous nature of ggml's design becomes load-bearing. The next two chapters (Chapter 13 on the specific backends, Chapter 14 on FlashAttention and fused ops) build on it. If you find yourself confused later in Part V about why a particular pattern looks the way it does, the answer is almost always in the backend abstraction.

## 12.1 Why a backend abstraction is hard

Before we look at how ggml does it, it helps to see what makes the problem hard. A naive abstraction might say: "Each op has a function pointer per backend; pick the function pointer based on the tensor's location." This is roughly what some early ML frameworks did. It runs into three problems immediately.

**Memory boundaries.** A CUDA tensor's data lives in GPU memory. A CPU tensor's data lives in host memory. An op that takes both as inputs cannot run on either backend without copying one of them. The abstraction has to model where memory lives, when it has to move, and who pays for the move.

**Async execution.** Modern GPUs do not run synchronously with the CPU. When you submit a kernel, it returns immediately; the kernel runs later. Two consecutive kernels can run in parallel, or in sequence, depending on dependencies. The abstraction has to model this without forcing the CPU to wait at every step.

**Partial coverage.** Not every op is implemented on every backend. The Vulkan backend may have `mul_mat` and `softmax` but not yet a fused `flash_attn_ext`. The abstraction has to allow falling back to a different backend (typically CPU) for ops that aren't yet ported, without making the rest of the graph slower.

ggml's answer to all three is the same shape: model the *device*, model the *memory*, and have a *scheduler* that knows about both. The implementation is in `ggml-backend.h` and `ggml-backend.cpp`, plus per-backend boilerplate.

## 12.2 The four core types

Four types do the work. They are all opaque to consumers — you interact with them through the public API — but you should know what each represents.

**`ggml_backend_t`** is a backend *instance*. A CUDA backend instance points at a specific GPU; a Metal backend instance points at a specific Metal device; the CPU backend instance is the CPU. If you have two GPUs, you have two CUDA backend instances. The struct holds function pointers for the operations the backend supports plus device-specific state (CUDA streams, Metal command queues, thread pools).

**`ggml_backend_buffer_type_t`** is a *kind* of memory. CUDA device memory is one buffer type; CUDA pinned host memory is another; CPU memory is a third; Metal-shared memory (visible to both CPU and GPU on Apple Silicon) is a fourth. Buffer types know how to allocate themselves, how big their tensor metadata overhead is, and what alignment they require.

**`ggml_backend_buffer_t`** is an *actual* allocation of a specific buffer type. When you call `ggml_backend_alloc_buffer(buft, size)`, you get a buffer of that kind, with `size` bytes available. Tensors are placed inside the buffer at specific offsets. The buffer owns the memory; freeing it frees every tensor that lives in it.

**`ggml_backend_sched_t`** is the *scheduler*. Given a graph and a list of backends, the scheduler decides which backend runs which node, inserts cross-backend copies where needed, and orchestrates the execution. This is the most consequential piece — the rest of the abstraction is plumbing; the scheduler is policy.

In a small picture:

```
ggml_backend_t        — a device   (one CUDA GPU, the CPU, ...)
    │
    └─▶ ggml_backend_buffer_type_t  — a kind of memory
              │
              └─▶ ggml_backend_buffer_t   — an actual allocation
                        │
                        └─▶ ggml_tensor             — placed in the buffer
```

A consumer of the library — like `llama.cpp` — typically creates one backend per device available, allocates a buffer per backend for the model weights (loading them from GGUF into the right buffer for each tensor), and creates a scheduler that owns all of them. From there it builds graphs and submits them; the scheduler does the rest.

## 12.3 Buffers: where tensors actually live

A `ggml_tensor` from Chapter 3 has a `data` pointer. That pointer points to *some* memory. Where exactly depends on which buffer the tensor was placed in.

For CPU tensors, the `data` pointer is a normal host pointer; you can read or write it from any thread, no special API. For CUDA tensors, the `data` pointer is a *device* pointer; dereferencing it from host code is undefined behavior. For Metal tensors, it is an `MTLBuffer` mapped into the host address space (on Apple Silicon's unified memory) or a device-only buffer (on older Macs); you can read it from host code only via `[buffer contents]`. For Vulkan tensors, it is a handle into a `VkDeviceMemory` allocation; the host has to map it through `vkMapMemory` to access it.

The library wraps this with a small set of functions:

```c
void ggml_backend_tensor_set(struct ggml_tensor * tensor,
                              const void * data, size_t offset, size_t size);
void ggml_backend_tensor_get(const struct ggml_tensor * tensor,
                              void * data, size_t offset, size_t size);
```

`ggml_backend_tensor_set` copies bytes from a host buffer into the tensor's storage; `ggml_backend_tensor_get` does the reverse. For a CPU tensor, these are `memcpy`. For a CUDA tensor, they are `cudaMemcpy`. For a Metal tensor on unified memory, they are `memcpy` (no actual transfer is happening; CPU and GPU share the bytes). The abstraction exists so that consumer code reading "load the GGUF weights into the model" does not have to branch on which backend each weight is going to.

> **Tip: when to use `ggml_backend_tensor_set` vs. direct `memcpy`.**
>
> If you know the tensor is on CPU, `memcpy` directly into `tensor->data` works and is faster than the wrapper (no function-pointer dispatch). If the tensor might be on any backend, use the wrapper. The crossover is usually at the model-loading boundary: the loader uses the wrapper because it does not know which backend each tensor will end up on; the runtime uses direct access for CPU tensors it created itself.

The buffer type tells the library how to allocate a buffer of a certain kind:

```c
ggml_backend_buffer_t buf =
    ggml_backend_alloc_buffer(buft, /*size=*/ 1024*1024*1024);
```

After this, `buf` is a 1 GB allocation in whatever memory `buft` represents. Tensors created with `no_alloc=true` and then assigned to this buffer (via `ggml_backend_alloc_ctx_tensors_from_buft` or similar) get their `data` pointers set to addresses inside the buffer, with the planner ensuring they don't overlap.

## 12.4 The scheduler: routing a graph across backends

The scheduler is the most consequential type in the abstraction. Its job: take a graph, take a list of backends, and produce an execution that uses the right backend for each node.

Three concepts drive the scheduler's behavior.

**Backend assignment.** Every node in the graph gets assigned to exactly one backend. The default policy is "use the backend that owns the input tensors." If a node's inputs are on CUDA, run it on CUDA. If on CPU, run it on CPU. If on a mix, pick the one that minimizes copies. There are explicit overrides (a user can pin a particular tensor to a particular backend), but the default policy handles most of the work.

**Splits.** A *split* is a contiguous run of nodes assigned to the same backend. If 30 nodes run on CUDA, then one node runs on CPU, then 50 nodes run on CUDA again, the scheduler sees three splits: CUDA-30-nodes, CPU-1-node, CUDA-50-nodes. Each split is dispatched as a unit to its backend; the backend processes the entire split before returning. Cross-backend transitions happen at split boundaries.

**Copies.** Between splits, tensors that need to cross backend boundaries are copied. If the CPU split needs an input that was produced by the previous CUDA split, the scheduler inserts a CUDA-to-host copy. If the next CUDA split needs an input the CPU produced, a host-to-CUDA copy is inserted. The copies are tracked as ordinary nodes in the scheduler's internal graph; they are scheduled, planned for memory, and executed like any other op.

The scheduler exposes:

```c
ggml_backend_sched_t ggml_backend_sched_new(
    ggml_backend_t * backends,
    ggml_backend_buffer_type_t * bufts,
    int n_backends,
    size_t graph_size,
    bool parallel);

bool ggml_backend_sched_alloc_graph(
    ggml_backend_sched_t sched,
    struct ggml_cgraph * graph);

enum ggml_status ggml_backend_sched_graph_compute(
    ggml_backend_sched_t sched,
    struct ggml_cgraph * graph);
```

The pattern is: build a graph, hand it to `ggml_backend_sched_alloc_graph` (which assigns backends to nodes and allocates the buffers needed for intermediates), then call `ggml_backend_sched_graph_compute` to execute it. The scheduler caches its assignment so subsequent calls with the same graph shape are nearly free; in steady-state inference, the assignment is computed once and the same graph topology is reused for every token.

## 12.5 A worked example: a hybrid CPU+GPU forward pass

Concrete example. Consider a Llama-3-8B model loaded with most layers on a CUDA GPU but a few layers (the input embedding, the output head) on the CPU. This is the actual configuration `llama.cpp` uses with the `--n-gpu-layers` flag less than full.

The graph for one token's forward pass, sketched:

```
                 token_id (int32, CPU)
                       │
                       ▼
          GET_ROWS(token_embd, token_id)        ◄─ CPU op, embedding on CPU
                       │ output: hidden state, fp32, on CPU
                       ▼
              ┌────────┴────────┐
              │ COPY: CPU → CUDA│
              └────────┬────────┘
                       ▼
          [block 0..N-2: full transformer, CUDA]
                       │ output: hidden state, fp32, on CUDA
                       ▼
              ┌────────┴────────┐
              │ COPY: CUDA → CPU│
              └────────┬────────┘
                       ▼
          MUL_MAT(output_proj, x)               ◄─ CPU op, output projection on CPU
                       │ output: logits, fp32, on CPU
                       ▼
                       ↓ to sampler
```

What the scheduler did:

1. Walked the graph, assigned each node a backend based on where its inputs live.
2. Identified three splits: a CPU split with the embedding, a CUDA split with most of the model, a CPU split with the output projection.
3. Inserted two cross-backend copies between the splits.
4. Allocated CUDA buffers for the intermediate tensors in the CUDA split, plus pinned-host buffers for the copies.
5. At execution time: ran the CPU embedding, kicked off the CUDA copy, scheduled the CUDA-side split (which itself involves dozens of kernel launches), kicked off the CUDA→host copy, ran the CPU output projection.

The cross-backend copies are the cost of this hybrid. Each is a `cudaMemcpy` of a `[1, hidden_size]` tensor — a few KB of bytes on the wire — and takes a few microseconds. Two of them add up to nothing relative to the matmuls in the CUDA split.

The benefit of the hybrid is that the embedding table and output projection — large tensors that are accessed once per token — can stay on CPU memory, freeing GPU memory for the layers that get accessed many times per token. For users who cannot fit the entire model in VRAM, this is the difference between "runs" and "doesn't run."

> **Note: when copies are NOT free.**
>
> The example above involves tiny per-step transfers (one hidden-state vector). The cost is microseconds per copy. There is a different regime where copies dominate: if you put *the entire KV cache* on the wrong side of the bus, every attention step copies megabytes. The scheduler will not naturally avoid this — it goes where the inputs are, and if you tell it the KV cache is on CPU it will dutifully keep accessing CPU memory from CUDA kernels. Be deliberate about KV-cache placement; we will see how `llama.cpp` handles this in Chapter 16.

## 12.6 Multi-GPU: row split vs. layer split

For users with two or more GPUs, the abstraction supports two natural ways to split a model.

**Layer split** (sometimes called *pipeline parallelism*). Different transformer layers go to different GPUs. The first 16 layers might be on GPU 0, the next 16 on GPU 1. At inference time, the hidden state is computed on GPU 0 for the first 16 layers, copied to GPU 1, and computed for the next 16 layers there. Cross-GPU transfers happen once per "stage" boundary; the rest of the work is local to each GPU.

The layer split is conceptually simple and works well when GPUs are connected by NVLink (fast peer-to-peer transfers) or by a fast PCIe topology. It does *not* increase parallelism — at any moment only one GPU is doing work — but it does increase the *capacity* (you can fit twice as much model on two GPUs as on one).

**Row split** (sometimes called *tensor parallelism*). Within each layer, the matmul weights are split across GPUs. For a `[K, N]` matrix, the first `N/2` columns go to GPU 0 and the second `N/2` to GPU 1. Both GPUs run the matmul on their slice; the results are concatenated by an all-gather across the GPUs.

Row split *does* increase parallelism — both GPUs are computing during every matmul — but it requires more communication (an all-gather per layer, rather than one transfer per stage). On NVLink-connected GPUs the all-gather is fast enough that row split wins. On PCIe-only GPUs, the communication overhead can erase the parallelism gain, and layer split wins instead.

ggml supports both via the `ggml_backend_sched_t` configuration. `llama.cpp` exposes them through the `--split-mode` flag: `layer` (default), `row`, and `none` (single GPU only). The scheduler does the routing transparently; the code that builds the model graph does not change.

For most users with one or two consumer GPUs and PCIe-attached cards, layer split is the right answer. For datacenter-class deployments with NVLink or NVSwitch, row split can be substantially faster. Apple Silicon's unified memory makes both choices nearly identical (no transfer cost between "GPUs," because there are no separate GPUs).

## 12.7 Async execution and the synchronization model

GPUs are asynchronous. When you launch a CUDA kernel, the call returns to the CPU before the kernel has finished. By the time you launch the next kernel, the first might still be running; CUDA queues both into a *stream*, which executes them in order as quickly as the GPU can.

The backend abstraction models this. Backends expose two synchronization primitives:

- `ggml_backend_synchronize(backend)` — block the calling thread until everything previously submitted to this backend has finished.
- Implicit synchronization via the scheduler at split boundaries.

For a single-backend graph, the model is straightforward: submit every op, then synchronize once at the end (or before reading any tensor's data on the host). For a multi-backend graph, the scheduler synchronizes at the boundaries — before a CPU split begins, the upstream GPU work has to be done; before a copy from CPU to GPU happens, the CPU work has to be done.

Inside a single GPU split, the scheduler does *not* synchronize. It submits every op in order, lets the GPU run them as it pleases, and only waits when crossing into a different backend. This is what allows the GPU to use its kernel-pipelining hardware and overlap successive ops.

There is a subtler form of async also available: backends can support multiple streams per backend instance, with the scheduler distributing ops across streams when they are independent. ggml's CUDA backend uses this for some opportunities — KV-cache writes can run on a separate stream from the matmul that produced them — but the bulk of the work is in the main stream. Aggressive multi-stream scheduling is the territory where vLLM and TensorRT-LLM live; ggml stays simpler.

## 12.8 Op coverage and graceful degradation

Not every backend has every op. New ops appear in the CUDA backend first (since CUDA contributors are the largest cohort), then propagate to Metal and Vulkan over weeks. Some ops never make it everywhere: very specialized fused kernels like flash attention have first-class CUDA implementations, more recent Metal implementations, and partial Vulkan implementations.

The abstraction handles this with a feature query. Each backend reports, via `ggml_backend_supports_op(backend, node)`, whether it can run a given op. The scheduler queries this when assigning nodes; if the preferred backend can't run an op, the node is reassigned to a fallback backend (usually CPU), with cross-backend copies inserted.

The result: a graph with one unsupported op falls back gracefully; the surrounding ops still run on the GPU; only the one unsupported op (and the data it touches) takes the CPU path. The user does not have to know which ops their backend supports; the scheduler routes around the gaps.

The cost is, of course, performance. A CPU fallback in the middle of a hot loop is ten or a hundred times slower than the GPU equivalent. If a backend is missing a critical op, the workload may run, but the user will notice. The bug-and-feature pattern in the issue tracker — "X model is slow on Vulkan" — is usually traceable to one or two ops that fall back to CPU; once those ops land on Vulkan, performance jumps. Chapter 13 has examples.

## 12.9 The implementation, in two screens

The internal API a backend has to implement is small. A new backend authors a struct populated with function pointers:

```c
struct ggml_backend_i {
    const char * (*get_name)(ggml_backend_t backend);
    void         (*free)    (ggml_backend_t backend);

    /* graph computation */
    enum ggml_status (*graph_compute)(ggml_backend_t backend,
                                       struct ggml_cgraph * cgraph);
    bool             (*supports_op)  (ggml_backend_t backend,
                                       const struct ggml_tensor * op);

    /* tensor IO */
    void (*set_tensor_async)(ggml_backend_t backend, struct ggml_tensor * tensor,
                              const void * data, size_t offset, size_t size);
    void (*get_tensor_async)(ggml_backend_t backend, const struct ggml_tensor * tensor,
                              void * data, size_t offset, size_t size);
    bool (*cpy_tensor_async)(ggml_backend_t backend_src, ggml_backend_t backend_dst,
                              const struct ggml_tensor * src, struct ggml_tensor * dst);

    /* synchronization */
    void (*synchronize)(ggml_backend_t backend);

    /* events (for streams that need them) */
    ggml_backend_event_t (*event_new) (ggml_backend_t backend);
    void                  (*event_free)(ggml_backend_event_t);
    void                  (*event_record)(ggml_backend_event_t, ggml_backend_t);
    void                  (*event_synchronize)(ggml_backend_event_t);
    void                  (*event_wait)(ggml_backend_t, ggml_backend_event_t);
};
```

Plus a buffer-type interface:

```c
struct ggml_backend_buffer_type_i {
    const char * (*get_name)(ggml_backend_buffer_type_t buft);
    ggml_backend_buffer_t (*alloc_buffer)(ggml_backend_buffer_type_t buft, size_t size);
    size_t (*get_alignment)(ggml_backend_buffer_type_t buft);
    size_t (*get_max_size)(ggml_backend_buffer_type_t buft);
    bool   (*is_host)(ggml_backend_buffer_type_t buft);
};
```

That's the complete contract. A new backend implements roughly a dozen functions; the scheduler does everything else. This is why ggml has so many backends — the per-backend cost is *implementation effort*, not interface design effort. New hardware vendors who want to support ggml know what to write, and the framework around them is already in place.

## 12.10 Where we are

The backend abstraction in ggml is the mechanism that makes "the same graph runs on any hardware" work. It models devices, memory, and routing; it inserts copies and falls back gracefully when needed; it allows a hybrid model that lives partly on CPU and partly on GPU; it scales to multiple GPUs with two different parallelism strategies.

What we have not done yet is look at the individual backend implementations. The next chapter does that. We will tour the CUDA, Metal, and Vulkan backends in detail, with side-by-side kernel comparisons; we will look at SYCL, ROCm, CANN, and MUSA at higher altitude; and we will work through a case study debugging a numerical mismatch between CPU and CUDA.

After that, Chapter 14 looks at FlashAttention and other fused operators — the place where backend-specific work has the largest performance impact.

---

## Sidebars

> **Note: backends are loaded dynamically.**
>
> Recent ggml builds load backends as separate shared libraries discovered at runtime. A binary built with `GGML_CUDA=ON` does not statically link against `libcuda.so`; it dlopens it at startup, which means the same binary runs on machines without a CUDA driver (it just won't see the CUDA backend at runtime). This is part of why `llama.cpp` ships single-binary builds that work on a wide range of machines: only the backends whose runtime libraries are present are actually loaded. The dynamic loading is in `ggml-backend-reg.cpp`; if you want to know what backends a given binary supports, run with `--verbose` and look for "register" lines.

> **Tip: `ggml_backend_dev_t` and the device API.**
>
> Recent versions add a `ggml_backend_dev_t` ("device") layer between the backend instance and the buffer type. A device represents a piece of hardware (a specific GPU, a specific CPU); it can produce a backend, list its buffer types, and report properties (memory size, compute capability). The intermediate type lets clients enumerate available hardware without committing to a backend yet — useful for "find the best GPU and put the model there" startup logic in `llama.cpp`. Earlier versions of the abstraction conflated devices and backends; the split is recent and incomplete in some places.

> **Going Deeper: why the scheduler is harder than it looks.**
>
> A naive scheduler that assigns each node to "wherever its inputs live" produces correct execution but pessimal performance. Real scheduling involves looking ahead: if running this node on CPU causes a copy, but its consumer also runs on CPU, the copy is wasted; running the original node on CPU is better. If a downstream consumer pulls the result back to GPU anyway, running the current node on GPU saves the copy entirely. ggml's scheduler does some of this lookahead — it forms splits and considers boundary costs — but the policy is heuristic, not optimal. There has been research into ML scheduling using ILP solvers and reinforcement learning; ggml has stayed simpler, with handcrafted heuristics that work well in practice for the workloads it sees. There is room for improvement here, and the issue tracker has periodic discussions about it.

---

## Exercises

1. **Read the backend interface.** Open `include/ggml-backend.h` (or your local equivalent). Identify the four core types from Section 12.2, the function-pointer interface from Section 12.9, and the public scheduler API from Section 12.4. Map each to the explanation in this chapter.

2. **Trace a hybrid run.** Run `llama-cli` on a Llama-3-8B with `-ngl 16` (only 16 layers on GPU). Add a verbose flag if needed. From the output, identify the two cross-backend copies per token. Estimate, from the dimensions involved, the bytes per copy.

3. **Layer split vs. row split.** If you have access to two GPUs, run the same model with `--split-mode layer` and `--split-mode row`. Run `llama-bench` for both. The relative speeds depend on your GPU interconnect: NVLink-equipped gets row-split as fast or faster; PCIe-only often gets layer-split faster.

4. **Check op coverage.** From a Vulkan build, run `llama-cli` with debug logging enabled and watch for "fallback to CPU" messages. Identify which ops fall back. Cross-reference against the Vulkan backend's `supports_op` function in `ggml-vulkan.cpp` — the gaps will be visible.

5. **A degenerate scheduler.** Modify the scheduler to assign every node to the CPU regardless of the inputs' backend. Predict what happens to performance and to memory usage. Run a small graph and confirm. This exercise is mostly an excuse to read the scheduler's policy code with intent.
