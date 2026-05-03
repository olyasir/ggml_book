# 03 — Tiny MLP Forward Pass

A 4 → 8 → 2 multilayer perceptron built by hand using ggml's API: context creation, leaf tensors, graph construction, compute, output read. Companion to **Chapter 3, Section 3.5**.

This is the only example that requires ggml as a dependency. The other examples (`05_mini_gguf`, `08_q3_toy`, `10_simd_kernels`) are standalone.

## Build

```bash
# Option A: clone ggml next to this repo
cd ../../..        # back to ggml_book/
cd ..              # parent of ggml_book/
git clone https://github.com/ggerganov/ggml.git
cd ggml_book/code/examples/03_tiny_mlp
cmake -B build -DGGML_NATIVE=ON
cmake --build build -j

# Option B: point at an existing ggml checkout
cmake -B build -DGGML_SOURCE_DIR=/path/to/ggml
cmake --build build -j
```

## Run

```bash
./build/tiny_mlp
```

Expected output (the exact values depend on ggml version):

```
graph nodes: 5
y = [0.481600, 0.582400]
```

## What this demonstrates

| Step                            | Lines | What it shows                                  |
|---------------------------------|-------|------------------------------------------------|
| `ggml_init`                     | 18-25 | Bump-allocator context (Section 3.1)           |
| `ggml_new_tensor_2d/_1d`        | 33-37 | Leaf tensors with shape and dtype (Section 3.2)|
| `ggml_set_name`                 | 39-42 | Names for debugging                            |
| Filling `t->data`               | 45-49 | Direct pointer writes to a CPU tensor          |
| `ggml_mul_mat / _add / _relu`   | 53-58 | Graph construction, no compute (Section 3.3)   |
| `ggml_set_output`               | 60    | Pin the result so the planner won't reuse it   |
| `ggml_new_graph + _build_forward_expand` | 62-63 | Topological collection (Section 3.5)|
| `ggml_graph_compute_with_ctx`   | 70    | The single call that actually computes         |
| `y->data` read                  | 73    | Reading back the result                        |

The convention worth remembering: `ggml_mul_mat(W, x)` expects `W` to have shape `[in, out]` (input dimension contiguous), which is the transpose of the paper convention. This is what makes the matmul kernels memory-friendly.

## Variants to try

The chapter's exercises ask you to:

1. Make `x` a batch of three vectors (shape `[4, 3]`) and watch the broadcasting.
2. Build the same network using `ggml_max` against a zero tensor instead of `ggml_relu`. The output should match; the graph should have one extra node.
3. Add `ggml_graph_print(gf)` before the compute call and read the per-node output.
4. Shrink `mem_size` until the program fails, and identify the smallest legal value.

Each takes a few minutes and exercises a different facet of the API.

## Why this is small

A real model has 32 layers, multi-head attention, RoPE, RMSNorm, SwiGLU. We are demonstrating the *pattern*, not the model. Once `ggml_mul_mat / _add / _relu` are familiar, the production graph builders in `llama.cpp/src/llama-graph.cpp` are readable; before, they are not.
