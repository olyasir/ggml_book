# Chapter 3. Tensors, Contexts, and the Computation Graph

The first time you read ggml, you will probably try to find the part of the library that looks like PyTorch. You will look for a function that takes two tensors and returns a third. You will look for an autograd graph. You will look for an `at::Tensor` analogue that "owns" its memory. None of these are quite there. The pieces are similar enough that the words match, but the shapes are different, and trying to build a mental model out of PyTorch parts will leave you confused for longer than necessary.

This chapter replaces that mental model with a working one. We will look at three things, in order: the `ggml_context`, which is where memory comes from; the `ggml_tensor`, which is what computation flows through; and the `ggml_cgraph`, which is what gets executed. Then we will build a complete forward pass — a tiny multilayer perceptron — by hand, watching every line. By the end, you should be able to read most of `simple-ctx.cpp` without help.

## 3.1 The context: memory as a bump allocator

In PyTorch, you allocate a tensor and the framework finds memory for it. In ggml, you allocate a *context*, and tensors come out of it.

```c
struct ggml_init_params params = {
    .mem_size   = 16 * 1024 * 1024,   /* 16 MB */
    .mem_buffer = NULL,
    .no_alloc   = false,
};

struct ggml_context * ctx = ggml_init(params);
```

That is it. You have asked the library for sixteen megabytes of memory, and what you get back is a handle that you will pass to nearly every other function in the library. Every tensor you create from now on lives somewhere inside that sixteen-megabyte block. When you call `ggml_free(ctx)` at the end, every tensor you created becomes invalid simultaneously.

The technical name for this pattern is a **bump allocator**, sometimes called an arena. The implementation is exactly as simple as it sounds: there is a pointer into the buffer, and `ggml_new_tensor` returns the current pointer and advances it by the size of the tensor (plus a small struct header). There is no `free` for individual tensors. There is no fragmentation, because nothing is ever freed. There is no metadata for the allocator to maintain. Allocation cost is one increment.

If you have spent your career in languages with garbage collectors or even in C with `malloc`, this should feel both refreshing and slightly worrying. The refreshing part is the speed and simplicity. The worrying part is the obvious question: what happens when sixteen megabytes runs out? The answer is that you crash, or — more accurately — `ggml_new_tensor` returns `NULL`, you forget to check, and *then* you crash. Picking the right size up front is part of the contract you sign with the library.

> **Note: why a bump allocator?**
>
> Inference is a workload where the lifetime of every tensor is known up front. The weights live for the lifetime of the program. The activations live for the duration of one forward pass. The KV cache lives for the duration of one conversation. None of these are user-controlled in the way that, say, the lifetime of an object in a long-running web server is. A general-purpose allocator pays for flexibility you don't need. A bump allocator gives you back exactly that cost — and, equally important, gives you predictability. The 5,000th token's allocation behaves identically to the first. There is no slow path, no fragmentation, no warm-up artifact. We will revisit this in Chapter 4 when we look at how the *real* memory planner — the one used for graph activations — extends the same idea.

The `mem_buffer` field is worth a sidebar. If you pass `NULL`, ggml will `malloc` a buffer of `mem_size` bytes for you. If you pass a pointer to memory you allocated yourself — for example, a region of shared memory, or a stack buffer, or a slice of a larger arena — ggml will use that memory directly and never call `malloc`. This is one of several places where the library hands you a knob that does not exist in higher-level frameworks. It matters when you are running on a system where `malloc` is unavailable, expensive, or where the memory has to be shared across processes.

The `no_alloc` flag is the third knob. When `no_alloc` is true, ggml will create tensor *metadata* (the `ggml_tensor` struct, with its shape and strides and op pointer) inside the context, but it will leave the tensor's `data` pointer set to `NULL`. The actual storage will be assigned later, by a *backend buffer* — the topic of Chapters 4 and 12. For now, take it on faith that this separation between "metadata" and "data" is what allows the same graph to be executed on a CPU, a GPU, or a mix of the two. Build the graph in a `no_alloc` context; let the backend assign data.

## 3.2 The tensor: shape, strides, and the op pointer

A `ggml_tensor` is a struct with about thirty fields. Most of them are bookkeeping. Five matter for understanding what is going on.

```c
struct ggml_tensor {
    enum ggml_type type;       // dtype: F32, F16, Q4_0, Q4_K, ...
    int64_t ne[GGML_MAX_DIMS]; // shape (number of elements per dim)
    size_t  nb[GGML_MAX_DIMS]; // strides in BYTES per dim

    enum ggml_op op;           // which operator produced this tensor
    struct ggml_tensor * src[GGML_MAX_SRC]; // the inputs to that op

    void * data;               // pointer to the storage
    char   name[GGML_MAX_NAME];
    /* ... and more ... */
};
```

`GGML_MAX_DIMS` is 4 in the canonical version. There has been pressure from various users to raise it; pushing past 4 has consequences for cache layout and SIMD code that we will see later. For now, accept that ggml tensors are at most rank-4. The convention is that `ne[0]` is the *innermost*, fastest-varying dimension — the dimension across which a row is laid out contiguously in memory. This is the opposite of NumPy's default but matches BLAS and is the right choice for matmul kernels.

`type` is the data type. `GGML_TYPE_F32` and `GGML_TYPE_F16` you will recognize. `GGML_TYPE_Q4_0`, `GGML_TYPE_Q4_K`, `GGML_TYPE_IQ2_XXS`, and a couple of dozen others are quantized formats; we will spend three chapters on those. For now: a quantized tensor still has a shape, but its bytes are organized into *blocks* rather than scalars, and you cannot index a single element by `ne[0]` alone.

`nb` is the stride array, in **bytes**. `nb[0]` is the size of one element (or one block, for quantized types). `nb[1]` is the offset between rows. `nb[2]` is the offset between matrices. And so on. The contiguous case is `nb[0] = sizeof(element); nb[1] = nb[0] * ne[0]; nb[2] = nb[1] * ne[1];` and most tensors you create with `ggml_new_tensor_*` are contiguous, but the library lets you make non-contiguous tensors by choosing the strides yourself. This is how *views* work, and it is the part of the tensor model most likely to bite you.

`op` and `src` are the part that PyTorch users will not have seen in this form. Every tensor in ggml carries, as part of its struct, a record of *which operator produced it* and *which other tensors were the inputs*. A tensor created by `ggml_mul_mat(ctx, a, b)` will have `op = GGML_OP_MUL_MAT` and `src[0] = a`, `src[1] = b`. A tensor created with `ggml_new_tensor_2d` — that is, a "leaf" tensor like a weight or an input — will have `op = GGML_OP_NONE` and all `src` slots `NULL`.

This is the computation graph, and it is stored *inside the tensors themselves*. There is no separate graph data structure that pairs nodes with edges; the edges are the pointers, and the nodes are the tensors. When you eventually build a `ggml_cgraph` later in this chapter, what you are doing is collecting the tensor nodes in topological order so the executor knows what order to compute them in. The graph already existed.

`data` is a pointer to the actual bytes. For a leaf tensor in a normal context, it points into the context's memory. For a leaf tensor in a `no_alloc` context, it is `NULL` until a backend buffer assigns it. For an intermediate tensor — the result of an operator — it points into a memory buffer assigned by the planner, which we will meet in Chapter 4. The point to internalize is that the *structure* of a tensor (its metadata, including its place in the computation graph) is decoupled from its *storage*.

> **Tip: the easiest way to read a ggml tensor in a debugger.**
>
> ```
> p ((struct ggml_tensor *) t)->ne
> p ((struct ggml_tensor *) t)->nb
> p ((struct ggml_tensor *) t)->name
> p ((struct ggml_tensor *) t)->op
> ```
>
> If you find yourself doing this often, ggml ships GDB pretty-printers in `ggml/scripts/`. Source them once and you can `p t` and see a sensible summary.

## 3.3 Operators do not compute

Here is the line that confuses every reader on first contact. When you write:

```c
struct ggml_tensor * c = ggml_add(ctx, a, b);
```

…no addition has happened. There is no point during this call where ggml looks at the bytes of `a` or `b`, runs an inner loop, and writes a sum to `c`. What this call does is:

1. Allocate a new `ggml_tensor` struct out of the context.
2. Set its shape to the broadcasted shape of `a` and `b`.
3. Set `op = GGML_OP_ADD`, `src[0] = a`, `src[1] = b`.
4. Return it.

The same is true of `ggml_mul`, `ggml_mul_mat`, `ggml_rope`, `ggml_soft_max`, and every other operator constructor. They build the graph. They do not run it. The actual work happens later, when the graph is *computed*, by `ggml_graph_compute_with_ctx` or one of its backend-specific cousins.

This is not unique to ggml. TensorFlow 1.x worked this way; JAX traces look similar; ONNX models are built up before they execute. What is unusual is that ggml exposes the graph-building and graph-executing steps as separate public API calls. There is no eager mode. There is no compile step that takes traced operations and fuses them. You build the graph yourself, you run the graph yourself, and the library is honest about which is which.

The benefit of this design is that, between graph construction and graph execution, the library has the entire computation laid out in front of it. It can plan memory for every intermediate, schedule operators across backends, fuse certain patterns, and decide which operators run where. We will see all of this in Chapters 4, 12, and 14.

The cost is that you cannot, in ggml, write a Python-style line that immediately produces a number. If you want to inspect intermediate values during development, the conventional approach is to set the tensor's name with `ggml_set_name`, build the rest of the graph as if you were going to run it, and then read the named tensor's `data` pointer after the graph runs. There is a `ggml_set_output` and `ggml_set_input` pair that marks tensors so they survive the memory planner's reuse pass, which we will need in a moment.

## 3.4 Views: when a "no-op" is actually a copy

Three operators do something different from the rest, and they cause more confusion per line of code than any other part of the API. They are `ggml_view_*`, `ggml_permute`, and `ggml_reshape`.

A *view* is a tensor that shares storage with another tensor. `ggml_view_1d(ctx, src, n, offset)` produces a tensor of size `n`, whose `data` pointer is `src->data + offset`. It does not copy. The cost is constant. The new tensor is, in every meaningful sense, a window onto the bytes of the old one, and writes to one are visible in the other.

A *permute* changes the order of the axes without moving bytes — that is, it changes the strides. `ggml_permute(ctx, t, 1, 0, 2, 3)` swaps axes 0 and 1. If `t` was a 4×8 row-major matrix, the result is an 8×4 tensor with the same data pointer and the same memory, but with `nb[0]` and `nb[1]` swapped so that what used to be a row is now a column. Reading element `[i, j]` of the permuted tensor reads element `[j, i]` of the original. No bytes have moved.

A *reshape* changes the shape without changing the strides — but only if the new shape is compatible with the old strides. `ggml_reshape_2d(ctx, t, m, n)` only works if `t` is already contiguous, because reinterpreting a non-contiguous tensor with a new shape would be a lie. If you try, ggml will assert.

The three together let you do a lot without copying. You can extract a row, swap axes, and reinterpret, all in O(1). The problem is that not every downstream operator can consume non-contiguous data. Many SIMD kernels are written with the assumption that `nb[0]` equals the size of one element and that rows are tightly packed. When you hand them a permuted tensor, they either fall back to a slow path or assert.

The escape hatch is `ggml_cont`. `ggml_cont(ctx, t)` produces a *new* tensor with the same shape as `t`, but contiguous in memory. It does this by making the result have an `op` of `GGML_OP_CONT`, with `t` as its source — that is, by inserting a copy node into the graph. At graph-execution time, the bytes are copied from their non-contiguous source layout into a contiguous destination. The cost is a memory-to-memory copy.

This means that the apparently free operations — view and permute — can become expensive if they sit upstream of an op that requires contiguity. The cost is paid when `ggml_cont` runs, not when the view or permute is created. A common bug is to write `ggml_permute(...)` thinking you have done nothing, then to discover at execution time that an implicit `ggml_cont` somewhere is dominating your inference loop.

> **Warning: the view-permute-reshape rules in five lines.**
>
> 1. `ggml_view_*` is always free; it shares storage.
> 2. `ggml_permute` is always free; it twists strides.
> 3. `ggml_reshape_*` is free *if and only if* the source is contiguous.
> 4. Many ops (matmul, attention) need contiguous-along-the-inner-axis inputs.
> 5. `ggml_cont` makes a copy. It is not free. Watch for it in profiles.

## 3.5 Building a graph: a tiny MLP

Time to put this together. We will build the forward pass of a single-hidden-layer MLP — input dimension 4, hidden dimension 8, output dimension 2 — and run it. The whole program is about forty lines. Read it once now; we will then go through it phrase by phrase.

```c
#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>

int main(void) {
    // 1. allocate a context
    struct ggml_init_params params = {
        .mem_size   = 16 * 1024 * 1024,
        .mem_buffer = NULL,
        .no_alloc   = false,
    };
    struct ggml_context * ctx = ggml_init(params);

    // 2. create the parameters and the input as leaf tensors
    struct ggml_tensor * W1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8); // [in=4, hid=8]
    struct ggml_tensor * b1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    struct ggml_tensor * W2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2); // [hid=8, out=2]
    struct ggml_tensor * b2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    struct ggml_tensor *  x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);

    ggml_set_name(W1, "W1"); ggml_set_name(b1, "b1");
    ggml_set_name(W2, "W2"); ggml_set_name(b2, "b2");
    ggml_set_name(x,  "x");

    // 3. fill the parameters with something
    for (int i = 0; i < 4*8; i++) ((float *) W1->data)[i] = 0.01f * (float) i;
    for (int i = 0; i < 8;   i++) ((float *) b1->data)[i] = 0.0f;
    for (int i = 0; i < 8*2; i++) ((float *) W2->data)[i] = 0.02f * (float) i;
    for (int i = 0; i < 2;   i++) ((float *) b2->data)[i] = 0.0f;
    for (int i = 0; i < 4;   i++) ((float *) x->data)[i]  = 1.0f;

    // 4. build the forward graph
    struct ggml_tensor * h = ggml_mul_mat(ctx, W1, x);    // [8]
    h = ggml_add(ctx, h, b1);                              // [8]
    h = ggml_relu(ctx, h);                                 // [8]
    struct ggml_tensor * y = ggml_mul_mat(ctx, W2, h);    // [2]
    y = ggml_add(ctx, y, b2);                              // [2]
    ggml_set_name(y, "y");

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    // 5. compute
    ggml_graph_compute_with_ctx(ctx, gf, /*n_threads=*/ 4);

    // 6. read the result
    const float * yd = (const float *) y->data;
    printf("y = [%f, %f]\n", yd[0], yd[1]);

    ggml_free(ctx);
    return 0;
}
```

Now the walk-through.

**Section 1** allocates a context. We asked for sixteen megabytes. This MLP needs nothing close to that — the parameters are well under a kilobyte — but ggml requires enough room not just for the tensor data but also for the tensor *metadata*, the graph, the memory plan, and the execution scratch. When you start, give yourself headroom and worry about tightening it later.

**Section 2** creates the leaf tensors. `ggml_new_tensor_2d(ctx, type, ne0, ne1)` creates a 2D tensor of the given dtype and shape, allocating both metadata and data out of the context. `ggml_new_tensor_1d` is the obvious 1D analogue. After this section, every leaf has `op = GGML_OP_NONE` and a `data` pointer aimed somewhere inside the context's buffer. The names are optional but make profiling and debugging dramatically easier.

A subtle point: ggml's convention is that for matrix-vector multiplication `ggml_mul_mat(W, x)`, the matrix `W` has shape `[ne0=in, ne1=out]` — input dimension first, output dimension second. This is the *transpose* of the matrix you would write on paper. The reason is that this layout makes each "output row" of `W` contiguous in memory, which is what the SIMD kernels want. When `ggml_mul_mat` runs, it computes one dot product per output element, sliding a vector across the contiguous innermost dimension. Get this wrong and your shapes look right but your numbers are nonsense.

**Section 3** is the only part of this program that touches raw memory directly. We are filling the leaf tensors with arbitrary values for the example. In a real program these would come from a loaded GGUF file (which we will see in Chapter 5) or from user input.

**Section 4** is where the graph is built. Each call — `ggml_mul_mat`, `ggml_add`, `ggml_relu` — produces a tensor whose `op` and `src` fields encode the operation that *will* be performed when the graph runs. Note that we are reusing the local C variable `h` to point at successive intermediate tensors; that is fine, because each new tensor is a separate object inside the context, and the graph-edge pointers (`src[0]`, `src[1]`) point at the previous one regardless of what the C variable does after.

`ggml_new_graph` allocates an empty graph object inside the context. `ggml_build_forward_expand` walks the input tensor's `src` pointers transitively and adds every reachable node to the graph in topological order. After this call, `gf` knows every operator that needs to run, and the order to run them in.

**Section 5** runs the graph. `ggml_graph_compute_with_ctx` is a convenience function that uses the CPU backend, allocates whatever scratch the graph needs out of the context, and walks every node to completion using the requested thread count. This is the only call in the program that actually does arithmetic.

**Section 6** reads the result by indexing into `y->data`. This works because, by default, the graph's output tensor's storage is preserved after compute. If the memory planner decided to reuse `y`'s buffer for an upstream temporary, the bytes would be gone. For graphs with named outputs you care about, mark them with `ggml_set_output(y)` before computing — it tells the planner to leave them alone.

Compile this with `-I/path/to/ggml/include` and link against `libggml`, run it, and you will see something like `y = [0.481600, 0.582400]`. If you change the leaf data and rerun, the result changes. If you do *not* call `ggml_graph_compute_with_ctx` and try to read `y->data` directly, you will read whatever happened to be in the planner's scratch — almost certainly garbage. The graph is data; running it is a separate verb.

## 3.6 What the planner does

We have skipped over the middle step. Between `ggml_build_forward_expand` and `ggml_graph_compute_with_ctx`, the library does a memory planning pass. Let us look at what it does, briefly, before Chapter 4 covers the topic in depth.

The graph has nodes: `mul_mat`, `add`, `relu`, `mul_mat`, `add`. Each non-leaf node produces a tensor that needs storage. If we naively allocated separate memory for every intermediate, our small graph would need (8 + 8 + 8 + 2 + 2) × 4 = 112 bytes of activation storage. For a 7B language model, the same naive approach would need many gigabytes.

The planner observes that the lifetimes of intermediates overlap only by the data dependencies in the graph. The output of the first `mul_mat` is consumed by the first `add` and then never used again. The output of the first `add` is consumed by `relu` and never used again. By scheduling these in topological order and reusing buffers as soon as their last consumer is done, the planner can compute the entire graph in a much smaller working set — for our MLP, two buffers, one of size 8 and one of size 2, are enough.

This is the *register-allocation analogue* for tensors. The planner is a graph-coloring pass that assigns memory addresses — not registers — to graph nodes, with the constraint that two simultaneously-live nodes cannot share an address. The constraint relaxation is exactly the one register allocators have used since the 1980s, applied at a coarser grain.

Once the planner has run, every intermediate tensor's `data` pointer has been set to point into a small set of reused buffers. The compute pass then walks the graph and runs each operator with confidence that its inputs and outputs are valid pointers.

If you are curious to see the plan in action, ggml can dump it. `ggml_graph_print(gf)` prints every node, its op, its sources, and the size of its output. After a compute pass, the addresses inside the planner's buffer can be inspected with the right debugger expression. For the MLP above, every intermediate ends up in one of two reused slots; we will look at this output in detail in the next chapter.

## 3.7 Where we are

You have seen four pieces.

The **context** is a bump allocator. Tensors and graphs come out of it; nothing inside it is freed individually.

The **tensor** is metadata: a shape, a stride array, a dtype, an op, source pointers, and a data pointer. Its storage is decoupled from its identity, which is why the same graph can run on different backends.

The **operator constructors** build the graph; they do not compute. Computation is a separate verb.

The **graph** is collected by `ggml_build_forward_expand`, planned by the memory planner, and executed by `ggml_graph_compute_with_ctx` or its backend cousins.

The next chapter takes the planner seriously. We will look at why inference is memory-bound rather than compute-bound, how `mmap` interacts with the page cache to make cold starts fast, and how the KV cache turns from a half-page sketch into the largest single allocation in a real LLM. Chapter 5 then moves on to GGUF, the file format that ties the weights of a real model to the leaf tensors we set by hand here.

---

## Sidebars

> **Going Deeper: where do views actually live?**
>
> A view tensor has its own `ggml_tensor` struct — its own metadata — but its `data` pointer aliases its source's storage. There is also a `view_src` field in the struct that records this aliasing explicitly, and a `view_offs` for the byte offset into the source. The graph executor uses these to detect aliasing during scheduling: if op A writes to a tensor and op B reads from a view of that tensor, they cannot run in parallel even though their tensors are nominally distinct. The `view_src` field is also what `ggml_cont` looks at to decide what to copy from. If you see an op that mysteriously serializes things in a profile, check whether two of its tensors share a `view_src`.

> **Tip: name everything.**
>
> Every `ggml_set_name` call costs nothing at runtime — the name lives in a 64-byte field on the tensor struct that is allocated whether you fill it or not. But every named tensor shows up in `ggml_graph_print`, in profiler output, and in error messages. A graph of 200 anonymous tensors is a stack trace; a graph of 200 named tensors is a chapter summary. Name your weights, name your activations, name your residuals. You will thank yourself in Chapter 9.

> **Note: rank-4 is enough, until it isn't.**
>
> `GGML_MAX_DIMS` is 4. A rank-4 tensor covers (batch, sequence, head, dim) for attention, or (batch, channel, height, width) for convolution. For most LLM and vision workloads, this is enough. It becomes awkward when you want to keep more dimensions — for example, in models with grouped-query attention where you have (batch, sequence, kv_head, head_per_group, dim). The conventional workaround is to fold two dimensions together with a reshape and accept that some kernels will need slightly more careful indexing. The maintainers have considered raising the limit; the cost is in cache layout, in the size of the `ne` and `nb` arrays embedded in every tensor, and in the SIMD kernels that hard-code the four-dimensional case.

---

## Exercises

1. **Manual broadcast.** Modify the MLP example so that the input `x` is a batch of three vectors — shape `[4, 3]` — and the network computes outputs for all three at once. Note where `ggml_mul_mat` does and does not do what you want; you may need a `ggml_cont` somewhere. After it works, print the shapes of every intermediate before and after the compute pass.

2. **A ReLU you wrote yourself.** Without using `ggml_relu`, build the same network using `ggml_max` against a zero tensor. The result should match. This exercise teaches two things: that the operator set is small enough to express things compositionally, and that the compositional version is slower because you have introduced an extra tensor and an extra op into the graph.

3. **Read `simple-ctx.cpp`.** Open `examples/simple-ctx/simple-ctx.cpp` in the ggml repository. Annotate every line with which of the four phases — context creation, leaf creation, graph building, compute — it belongs to. There is one line that does not fit any phase; identify it and explain why.

4. **Print the graph.** Add `ggml_graph_print(gf)` to the MLP example, just before the compute call. The output will tell you the size of every node, the op, and the source indices. Compare it against your reading of the graph-building code. Do all five non-leaf nodes appear? In the order you expect?

5. **Break the planner.** What happens if you set `params.mem_size` to something tiny — say, 4096 bytes — for the MLP example? Try it. Read the resulting failure mode (it may be a `NULL` return, an assertion, or a crash). Then think about what the smallest legal `mem_size` is, given the sizes of the leaf tensors, the graph, and the planner's bookkeeping. This is a useful intuition for sizing contexts in real applications.
