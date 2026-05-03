# Appendix B. Linear Algebra Cheatsheet for Inference

This appendix collects the linear algebra you need to read ggml-shaped code. It is not a substitute for a real linear algebra textbook; it is a reference for the specific operations that appear in transformer inference and the conventions ggml uses for them.

## B.1 Vectors, matrices, tensors

A *vector* is a 1D array of numbers. We will write `x ∈ R^n` for a vector of length `n`.

A *matrix* is a 2D array. `A ∈ R^{m × n}` is `m` rows and `n` columns.

A *tensor*, in the ML sense, is an N-dimensional array. ggml supports up to rank-4. The dimensions, by convention, are ordered with the *innermost* (fastest-varying, contiguous in memory) dimension first.

For a 2D tensor with shape `[ne0, ne1]` in ggml's convention:
- `ne0` is the number of columns (innermost, contiguous).
- `ne1` is the number of rows.

Indexing element `i, j` (row `i`, column `j`): the byte offset is `i * nb1 + j * nb0`, where `nb0` and `nb1` are the per-axis byte strides.

Note that this is the *opposite* of NumPy's default convention (which has the outermost dimension first). The ggml convention matches BLAS and is the right choice for the matmul kernels.

## B.2 The matrix-vector product

For `A ∈ R^{m × n}` and `x ∈ R^n`, the product `y = A x` is in `R^m`:

```
y_i = Σ_j A_{i,j} × x_j         for i = 0, ..., m-1
```

Each `y_i` is a *dot product* between row `i` of `A` and `x`. This is the operation that drives token generation: the model's weight matrices are dotted against the activation vector to produce the next layer's activation.

Memory access pattern: read each row of `A` once, multiply against `x` (which is reused across rows), produce one element of `y` per row. Total bytes read: `mn` (the matrix) plus `n` (the vector). Total bytes written: `m`.

For a quantized weight matrix, `A` is the quantized weights and `x` is the activation. ggml's vec_dot kernels (Chapter 10) implement exactly this inner loop.

## B.3 The matrix-matrix product (GEMM)

For `A ∈ R^{m × k}` and `B ∈ R^{k × n}`, `C = AB` is in `R^{m × n}`:

```
C_{i,j} = Σ_l A_{i,l} × B_{l,j}    for i = 0..m-1, j = 0..n-1
```

Each output element is a dot product. There are `m × n` of them, each costing `2k` operations, so total compute is `2mnk` operations.

Memory access pattern: read `A` (`mk` elements) and `B` (`kn` elements), write `C` (`mn` elements). With clever tiling, `A` and `B` are read into cache once and reused across many output elements.

In transformer inference, `m` is often small (the batch size, often 1) and `k`, `n` are the hidden dimensions (thousands). When `m = 1`, GEMM degenerates to GEMV — which is what most token generation actually computes.

## B.4 The dot product

The simplest of these, but the inner kernel of all of them.

```
s = x · y = Σ_i x_i × y_i        for x, y ∈ R^n
```

Cost: `2n` operations. Memory: read `2n` elements, write 1.

The dot product is what `ggml_vec_dot_*` kernels compute. SIMD-vectorized dot products are the hot loop of inference.

## B.5 Layer normalization

A normalization that centers and scales each example's activations.

```
μ = mean(x)               (scalar, mean across the vector)
σ² = mean((x - μ)²)       (scalar, variance)
x_norm = (x - μ) / sqrt(σ² + ε)
y = γ × x_norm + β        (γ, β are learnable per-element scales and biases)
```

Used in the original transformer paper and many older models. Modern LLMs use RMSNorm instead.

## B.6 RMSNorm

Root-mean-square normalization. Used by Llama, Mistral, Qwen, and most modern LLMs.

```
rms = sqrt(mean(x²) + ε)
x_norm = x / rms
y = γ × x_norm
```

Simpler than LayerNorm: no mean subtraction, no bias term. Conceptually what is left of LayerNorm when you remove the centering. Empirically, for transformers, the centering does not help much, and removing it saves compute and parameters.

The `ggml_rms_norm` op fuses the entire chain into one kernel.

## B.7 The softmax

Converts a vector of logits into a probability distribution.

```
softmax(x)_i = exp(x_i - max(x)) / Σ_j exp(x_j - max(x))
```

The `- max(x)` is for numerical stability: without it, `exp` of a large positive value overflows. Subtracting the max does not change the result (the term cancels in numerator and denominator) and bounds the largest exponent at zero.

In attention, softmax is applied row-wise to the attention matrix. In sampling, softmax converts the model's last-layer logits into a token distribution.

## B.8 Attention, in formulas

A single attention head, given queries `Q ∈ R^{n × d}`, keys `K ∈ R^{n × d}`, values `V ∈ R^{n × d}`:

```
S = Q K^T / sqrt(d)             (scores, shape n × n)
P = softmax(S, row-wise)        (probabilities, shape n × n)
O = P V                         (output, shape n × d)
```

The `1/sqrt(d)` scaling keeps the variance of the dot products bounded as `d` grows.

For autoregressive inference with a KV cache, `Q` is computed only for the current token (one row of length `d`), but `K` and `V` are the full cache (`n` rows each). The attention computation is:

```
S = Q K^T / sqrt(d)             (1 × n)
P = softmax(S)                  (1 × n)
O = P V                         (1 × d)
```

The cost is `O(nd)` for each of the two matmuls — linear in context length per token, which adds up to `O(n²d)` for generating `n` tokens against an `n`-token context.

FlashAttention computes the same `O` without ever materializing `S` or `P`. See Chapter 14.

## B.9 Multi-head attention

Run several attention heads in parallel, each with its own projection of the input into `Q`, `K`, `V`.

```
Q_h = X W^Q_h        for each head h
K_h = X W^K_h
V_h = X W^V_h
O_h = Attention(Q_h, K_h, V_h)
O = concat(O_0, ..., O_{H-1}) W^O
```

The original paper's formulation: H heads, each of dimension `d/H`, concatenated and projected back. Different heads can attend to different patterns.

**Grouped-query attention (GQA).** Modern LLMs (Llama-3) use fewer K and V heads than Q heads — say, 32 Q heads and 8 KV heads, with each KV head shared across 4 Q heads. Reduces KV-cache memory by 4× at small quality cost.

## B.10 Rotary position embeddings (RoPE)

Encodes token positions by rotating pairs of dimensions in the query and key vectors.

For each pair of dimensions `(i, i+1)`, given position `m`:

```
rotated_i     = q_i × cos(m θ_i) - q_{i+1} × sin(m θ_i)
rotated_{i+1} = q_i × sin(m θ_i) + q_{i+1} × cos(m θ_i)
```

The `θ_i` is a per-pair frequency: `θ_i = 1 / freq_base^(2i/d)`, where `freq_base` is typically 10000 or 500000.

The result: `rotated` is a 2D rotation of the original `(q_i, q_{i+1})` pair by an angle proportional to the position. When two tokens at different positions have their queries and keys rotated, the dot product between them depends on the *relative* position, not the absolute. RoPE is what gives modern transformers position awareness.

ggml's `ggml_rope_ext` op fuses the rotation across all pairs in one kernel.

## B.11 SwiGLU

The activation/gating used in the FFN of Llama, Mistral, and many derivatives.

```
gate = x W_gate + b_gate     (or no bias)
up   = x W_up + b_up
mid  = silu(gate) × up        (element-wise multiply)
y    = mid W_down + b_down
```

`silu(x) = x × sigmoid(x)`. The "gating" is the product of `silu(gate)` and `up`; both are linear projections of the same input. The hidden dimension of the FFN is typically `4×` the model's embedding dimension, so the gate-up-down structure is the largest single block of FFN parameters.

## B.12 Cosine similarity and normalization

For vectors `x`, `y`:

```
cos(x, y) = (x · y) / (||x|| × ||y||)
```

Where `||x|| = sqrt(x · x)`. Used in some embedding-model evaluations and retrieval (RAG) systems.

For normalized vectors (`||x|| = 1`), cosine similarity is just the dot product. Many embedding models output already-normalized vectors for this reason.

## B.13 Matrix factorizations briefly

Two factorizations that show up in inference contexts:

**Low-rank decomposition.** `W ≈ B A` where `B ∈ R^{m × r}` and `A ∈ R^{r × n}`, with `r << min(m, n)`. Used by LoRA: instead of storing a full `W` update, store the low-rank `B` and `A` factors.

**SVD (singular value decomposition).** `W = U Σ V^T`. Used in some quantization techniques, in pruning research, and in spectral analyses of trained models. Not a hot-loop operation in inference.

## B.14 What you do *not* need for ggml

Several pieces of linear algebra commonly taught are not central to inference:

- Matrix inverses. Inference does not invert matrices.
- Determinants and characteristic polynomials. Not used.
- Eigenvalues, except in research papers about model behavior. Not used at runtime.
- Tensor decompositions (Tucker, CP). Used in some research on model compression but not in production inference.

If you spent time learning these in college and don't remember them, that is fine — ggml does not need them.

## B.15 Numerical conventions

A few facts about how ggml handles numbers worth knowing.

**Float types.** `fp32` (32-bit IEEE 754), `fp16` (16-bit half-precision, 5 exponent / 10 mantissa bits), `bf16` (16-bit bfloat, 8 exponent / 7 mantissa bits). The choice affects dynamic range and precision; bf16 has fp32's range with fp16's storage.

**Accumulators.** Inner products are accumulated in higher precision than the inputs. An `int8 × int8` dot product accumulates in `int32`. An `fp16 × fp16` dot product, when the kernel is tuned, accumulates in `fp32` to avoid catastrophic cancellation. The result is then converted back.

**Stability.** Numerical stability is something the kernels actively manage. Softmax with the `-max` trick. RMSNorm with an `epsilon` to prevent division by zero. FlashAttention's online-softmax with running scaling. The patterns are recurring; assume any production kernel handles them.

**Determinism.** Floating-point addition is not associative. Different orders of summation produce different results. Different backends produce different results. ggml does not guarantee bit-exact reproducibility across backends, only within-rounding-error agreement. Plan accordingly if your application needs exact reproducibility (it probably does not).
