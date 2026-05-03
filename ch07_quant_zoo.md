# Chapter 7. The GGML Quant Zoo

We are now equipped to read ggml's actual quantization formats. Chapter 6 gave us the design space; this chapter walks through where ggml landed in it. By the end you will know, for any quant name you encounter — `Q4_0`, `Q4_K_M`, `IQ3_XXS`, `IQ4_NL`, and a dozen others — what its block looks like in memory, how many bits per weight it costs, what its quality is relative to fp16, and when to choose it.

The chapter is organized around the *block layout* in memory. ggml's quantization formats are all block-based; the block is the unit of metadata. Show me a block, and I can tell you how many bytes per element it costs, how many memory accesses a kernel needs to dequantize it, and what register pressure it creates on a SIMD machine. Block layouts are the right abstraction for understanding quantization performance.

We will start with the simplest blocks — `Q8_0`, `Q4_0` — and work up through `Q4_1`, `Q5_0`, the K-quants, and finally the I-quants. Then we will look at `Q4_K_M` and its `_S` / `_L` siblings as recipes that combine block formats. The chapter ends with a quality-versus-size table and a decision flowchart for choosing a quant.

## 7.1 Anatomy of a quantization block

Every block-based quant in ggml is a C struct, declared in `ggml-common.h` (or the `-quants` headers in some checkouts). The struct contains:

1. One or more **scale factors**, in fp16 or as packed integers.
2. Optionally a **zero-point** or **min** value, in fp16 or packed.
3. The **quantized weight codes**, packed at the chosen bit-width.

The block size — how many fp32 elements one block represents — is fixed per format. For Q4_0 it is 32 elements; for the K-quants it is 256 elements (a "super-block"). The block size is chosen as a compromise: smaller blocks give per-block scales tighter calibration (less precision wasted), but more blocks means more metadata overhead. 32 is a SIMD-natural unit on most architectures (one AVX/NEON register at fp32, or two at int8); 256 fits an L1 cache-line family well.

The library exposes, for each format, a small set of functions defined in `ggml-quants.h`:

```c
// Quantize an fp32 row into the format. The destination must hold
// (n_elements / block_size) blocks worth of bytes.
void quantize_row_q4_K_ref(const float * x, void * y, int64_t k);
size_t quantize_q4_K(const float * src, void * dst,
                     int64_t nrow, int64_t n_per_row,
                     const float * imatrix);

// Dequantize a row of blocks back to fp32. Used in tests and
// reference paths; the optimized matmul kernels do not normally
// dequantize as a separate step.
void dequantize_row_q4_K(const void * x, float * y, int64_t k);

// The dot product: a row of quantized weights against a row of
// quantized activations, producing an fp32 scalar.
void ggml_vec_dot_q4_K_q8_K(int n, float * s, size_t bs,
                            const void * vx, size_t bx,
                            const void * vy, size_t by, int nrc);
```

We will see all three for several formats below. The matmul fast path is the dot product, which we will dissect in Chapter 10. For this chapter the structure of the block is the focus.

## 7.2 `Q8_0` — the reference quant

`block_q8_0` is the simplest block layout in the library. It represents 32 fp32 elements with one fp16 scale and 32 signed int8 codes:

```c
#define QK8_0 32

typedef struct {
    ggml_half d;          //   2 bytes — fp16 scale
    int8_t    qs[QK8_0];  //  32 bytes — int8 codes
} block_q8_0;             //  34 bytes total
```

That is 34 bytes for 32 fp32 elements: `34 / 32 = 1.0625` bytes per weight, or 8.5 bits per weight. Compared to fp32 (4 bytes per weight) this is a 3.76× reduction; compared to fp16 (2 bytes per weight) it is 1.88×.

The dequantization is trivial:

```c
void dequantize_row_q8_0(const block_q8_0 * x, float * y, int64_t k) {
    const int nb = k / QK8_0;
    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < QK8_0; j++) {
            y[i*QK8_0 + j] = x[i].qs[j] * d;
        }
    }
}
```

The quantization is the symmetric min/max from Chapter 6: `scale = max(|x|) / 127`, codes are `round(x / scale)`, clipped to `[-128, 127]`. Pure round-to-nearest, no calibration data needed.

`Q8_0` exists for two reasons. First, as a near-lossless format for users who want maximum quality at minimum size — perplexity differences from fp16 are within measurement noise on most models. Second, and more importantly, as the format ggml uses *internally for activations* during the matmul of more aggressively quantized weights. The pattern is: weights live in the file as Q4_K or IQ3_S or whatever; at matmul time, the activation row is quantized on the fly to Q8_0, and the dot product is between the weight quant and Q8_0. The high-precision activation absorbs most of the dynamic-range pain that the weight quant would otherwise face.

You will see this in dispatch tables: `ggml_vec_dot_q4_K_q8_K`, `ggml_vec_dot_iq3_s_q8_K`, etc. The `_q8_K` suffix is a specific Q8 variant tuned for K-quants; we will meet it shortly.

> **Note: `ggml_half` and the fp16 scale.**
>
> `ggml_half` is a 16-bit unsigned integer that holds an IEEE 754 half-precision float. ggml stores scales as fp16 because fp32 would double the metadata cost and fp16's precision is more than enough to represent a scale factor. The library has macros `GGML_FP16_TO_FP32` and `GGML_FP32_TO_FP16` for the conversion; on x86 with F16C, on ARM with FP16 support, and on every modern GPU, the conversion is a single instruction.

## 7.3 `Q4_0` — symmetric 4-bit, no calibration

`block_q4_0` is the format that put ggml on the map. It represents 32 fp32 elements in 18 bytes:

```c
#define QK4_0 32

typedef struct {
    ggml_half d;             //  2 bytes — fp16 scale
    uint8_t   qs[QK4_0/2];   // 16 bytes — 32 nibbles, two per byte
} block_q4_0;                // 18 bytes total
```

`18 / 32 = 0.5625` bytes per weight, or 4.5 bits per weight. Each byte in `qs` packs two 4-bit codes; the convention is that the low nibble of `qs[j]` is the code for element `j`, and the high nibble is the code for element `j + 16`. This packing — splitting the 32 codes into halves rather than interleaving them — is a SIMD-friendly choice: a 16-byte load gets you 32 codes laid out as two 16-byte vectors, which is exactly what AVX2 and NEON want.

The dequantization:

```c
void dequantize_row_q4_0(const block_q4_0 * x, float * y, int64_t k) {
    const int nb = k / QK4_0;
    for (int i = 0; i < nb; i++) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < QK4_0/2; j++) {
            const int x0 = (x[i].qs[j] & 0x0F) - 8;   // low nibble  - 8
            const int x1 = (x[i].qs[j] >>   4) - 8;   // high nibble - 8
            y[i*QK4_0 + j           ] = x0 * d;
            y[i*QK4_0 + j + QK4_0/2 ] = x1 * d;
        }
    }
}
```

The "− 8" is what makes the quantizer symmetric. Codes are stored as unsigned 4-bit values (0 to 15), but they represent signed values in the range −8 to 7. The `Q4_0` calibration is min/max with no clipping: `scale = max(|x|) / 7`, code is `round(x / scale) + 8`. No calibration data is needed; you can quantize a tensor with no inputs other than the tensor itself.

Q4_0 was the first widely-used aggressive quant in the ecosystem and remains a useful reference. Modern ggml quants do better on quality for the same bit budget, but Q4_0 is still occasionally chosen for its simplicity: the dequantize is a single subtract-and-multiply per element, the kernel is short, and there is no calibration step.

## 7.4 `Q4_1` — asymmetric 4-bit

`block_q4_1` adds an explicit minimum value to handle distributions that aren't centered at zero:

```c
typedef struct {
    union {
        struct { ggml_half d, m; };
        uint32_t dm;                  //  4 bytes — d (scale) and m (min)
    };
    uint8_t qs[QK4_1/2];              // 16 bytes — 32 nibbles
} block_q4_1;                         // 20 bytes total
```

That is 20 bytes for 32 elements: `20 / 32 = 0.625` bytes per weight, or 5 bits per weight. The dequantization is:

```c
y[j] = qs[j] * d + m;
```

Codes are now interpreted as unsigned 4-bit (0 to 15), with `m` shifting them to the right place. The calibration is `m = min(x); d = (max(x) - min(x)) / 15;` codes are `round((x - m) / d)`.

Q4_1 is rarely the right choice for transformer weights, which are well-centered around zero. It is more useful for activations (which it is not used for in ggml's main paths) and for quantized formats from other ecosystems (PyTorch's QInt4 uses an asymmetric layout). It exists in ggml mostly for completeness and historical reasons.

## 7.5 `Q5_0`, `Q5_1` — squeezing in a fifth bit

`Q5_0` and `Q5_1` are 5-bit symmetric and asymmetric variants. The naive packing of 5-bit codes — 5 bits per element, two and a half elements per byte — is not SIMD-friendly. ggml splits the bits instead: 4 bits per element packed two-per-byte (the same `qs` layout as Q4_0), plus a fifth high bit packed one-per-element into a separate field:

```c
#define QK5_0 32
typedef struct {
    ggml_half d;             //  2 bytes — scale
    uint8_t   qh[4];         //  4 bytes — high bits, one per element
    uint8_t   qs[QK5_0/2];   // 16 bytes — low 4 bits, two per byte
} block_q5_0;                // 22 bytes total
```

`22 / 32 = 0.6875` bytes per weight, or 5.5 bits per weight. Reconstructing a 5-bit code requires reading both `qh` and `qs`, masking the right bits, and assembling the value:

```c
const int code = ((qh_bit << 4) | qs_low_or_high_nibble) - 16;
y[j] = code * d;
```

The "− 16" gives symmetry around zero. The bit-splitting trick is what makes this layout fast: SIMD code can load `qs` and `qh` separately, do the nibble unpacking on `qs` with shift-and-mask, and add the high bit from `qh` with a single OR. It is awkward in code but cheap on the metal.

`Q5_1` adds an explicit `m` minimum, the same way `Q4_1` extends `Q4_0`. It costs 24 bytes per block, 6 bits per weight.

5-bit quants are intermediate between 4-bit and 8-bit on the size/quality curve. They are less common in the wild than Q4_K_M (better quality at similar size) or Q8_0 (more headroom), but they fill a niche where fp16 is too big and 4-bit is too aggressive.

## 7.6 The K-quants — super-blocks and hierarchical scales

The K-quants are where ggml diverges from earlier quantization formats and earns its reputation for quality. The defining feature is a **two-level scale hierarchy**: a per-super-block fp16 scale, plus per-sub-block integer scales that are themselves quantized within the super-block.

The super-block size is 256 elements. A super-block contains 8 or 16 sub-blocks. Each sub-block has its own integer scale (and, depending on format, its own integer min). The fp16 scale at the super-block level is the multiplier that converts the integer sub-block scales back to absolute values.

The advantage of this layout is calibration tightness. A flat per-block scheme with 256-element blocks would suffer from outliers in any sub-region of the super-block; a flat per-block scheme with 32-element blocks would pay 8× the metadata. The hierarchy gets the calibration tightness of 32-element blocks at the metadata cost of 256-element blocks.

We will look at `block_q4_K` first, because it is the format you will encounter most.

### 7.6.1 `block_q4_K`

```c
#define QK_K 256

typedef struct {
    union {
        struct { ggml_half d, dmin; };
        uint32_t dm;
    };
    uint8_t scales[12];        // packed 6-bit sub-block scales and mins
    uint8_t qs[QK_K/2];        // 128 bytes — 256 quantized codes (4-bit)
} block_q4_K;                  // 144 bytes total
```

`144 / 256 = 0.5625` bytes per weight, or 4.5 bits per weight — exactly the same as `Q4_0`. The quality difference comes from how those 4.5 bits are spent.

The super-block has:

- `d`, an fp16 scale that multiplies all sub-block scales.
- `dmin`, an fp16 scale that multiplies all sub-block mins.
- 8 sub-blocks of 32 elements each.
- For each sub-block, a 6-bit integer `scale_i` and a 6-bit integer `min_i`.

The 8 sub-block scales and 8 sub-block mins together need `8 × 6 + 8 × 6 = 96` bits, which fits in 12 bytes. The packing scheme encodes them across the 12 bytes with bit-twiddling that the source code documents in detail; the result is that, given a sub-block index `i`, you can recover `scale_i` and `min_i` with a small fixed sequence of shift-and-mask operations.

For a sub-block `i`, the dequantized value of element `j ∈ [0, 32)` is:

```
value[i*32 + j] = d * scale_i * code[i*32 + j] - dmin * min_i
```

Where `code[i*32 + j]` is the 4-bit quantized code (0 to 15), unpacked from `qs`. There is no − 8 trick here; the quantizer is asymmetric within each sub-block, with `min_i` providing the offset.

This layout has several properties worth noting.

The **per-sub-block scale and min** mean each 32-element region has its own calibration, addressing the "what if a small region has different magnitudes" problem that flat per-block-256 would have.

The **6-bit packed sub-block scales** are themselves a quantization: the 8 floats `(d * scale_0, d * scale_1, ..., d * scale_7)` are summarized as 8 integers and one fp16. The fp16 effectively spans the dynamic range of the sub-block scales; the integers within select positions in that range. This nesting is what makes the hierarchy economical.

The **calibration** for K-quants in ggml's reference implementation is min/max within each sub-block, with the sub-block scales themselves chosen to fit the resulting per-sub-block scales. Optionally, an importance matrix is used to weight the per-element error during calibration; we will see this in Chapter 8.

The dequantization code for `block_q4_K` is roughly twice the line count of `Q4_0`'s, but most of the additional code is the bit-unpacking of the `scales` array. The hot path — the inner loop over the 256 elements — is still simple: unpack a code, multiply by the recovered per-sub-block scale, add the min, store the float. SIMD versions of this loop are the bulk of `ggml-quants.c`'s assembly footprint and the subject of Chapter 10.

### 7.6.2 `block_q5_K` and `block_q6_K`

`block_q5_K` is the 5-bit K-quant, structurally analogous to `Q4_K` but with an extra high-bit field for the fifth bit:

```c
typedef struct {
    union { struct { ggml_half d, dmin; }; uint32_t dm; };
    uint8_t scales[12];        // packed 6-bit sub-block scales and mins
    uint8_t qh[QK_K/8];        // 32 bytes — high bits
    uint8_t qs[QK_K/2];        // 128 bytes — low 4 bits
} block_q5_K;                  // 176 bytes — 5.5 bpw
```

The layout follows the same hierarchical scale scheme as `Q4_K`, with the bit-splitting trick from `Q5_0` for the fifth bit.

`block_q6_K` is the 6-bit K-quant. It uses 6 bits per weight directly — 4 bits in `ql` and 2 high bits in `qh` — and the sub-block scales are stored differently because, at 6 bits, the quantization is precise enough that asymmetric sub-block calibration is not needed:

```c
typedef struct {
    uint8_t  ql[QK_K/2];       // 128 bytes — low 4 bits
    uint8_t  qh[QK_K/4];       //  64 bytes — high 2 bits
    int8_t   scales[QK_K/16];  //  16 bytes — int8 sub-block scales
    ggml_half d;               //   2 bytes — super-block scale
} block_q6_K;                  // 210 bytes — 6.5625 bpw
```

The sub-block size for `Q6_K` is 16 elements (so 16 sub-blocks per super-block), and each sub-block carries a signed 8-bit scale. There is no separate min: the quantizer is symmetric within each sub-block.

`Q6_K` is the highest-quality K-quant short of `Q8_K`, with quality very close to fp16. It is what gets used for "sensitive" tensors in the M and L recipes — see Section 7.9.

### 7.6.3 `block_q3_K` and `block_q2_K`

The aggressive K-quants — `Q3_K` (3 bits per weight) and `Q2_K` (2 bits per weight) — push the same hierarchical scheme further. `block_q3_K` stores 256 codes in 110 bytes (3.4375 bpw), with sub-block scales packed at 6 bits each. `block_q2_K` stores 256 codes in 84 bytes (2.625 bpw), with even more aggressive scale packing.

At 2 and 3 bits per weight, uniform quantization starts to hurt. The codes are coarse enough that the rounding error is large compared to the values being represented, even with tight per-sub-block scales. The K-quants at these bit-widths produce models that work but are noticeably degraded. The I-quants — coming next — do better at the same bit budget by abandoning the uniform-quantizer assumption.

### 7.6.4 `Q8_K`: the K-quant family's high-precision sibling

`block_q8_K` is the activation-side companion of the K-quants. It uses 8-bit codes and 256-element super-blocks, with a single fp32 scale and a small set of 16-element sub-block sums precomputed for fast dot products:

```c
typedef struct {
    float    d;                // 4 bytes — fp32 scale
    int8_t   qs[QK_K];         // 256 bytes — int8 codes
    int16_t  bsums[QK_K/16];   // 32 bytes — sub-block sums
} block_q8_K;                  // 292 bytes — 9.125 bpw
```

The `bsums` are an optimization: dot products against `Q4_K` and similar use them to fold the per-sub-block min term into a precomputed sum, removing arithmetic from the hot loop. We will see this in Chapter 10.

`Q8_K` is essentially never used as a *weight* format. Its role is to be the activation format that the `ggml_vec_dot_q*_K_q8_K` kernels consume. When you load a Q4_K_M model and run a forward pass, on every matmul, the input activation row is quantized to Q8_K on the fly, and the dot products between the row's worth of Q4_K weights and that single Q8_K activation are what produce the output.

## 7.7 The I-quants — codebooks and importance

The I-quants (the `IQ*` family) are ggml's response to the question Chapter 6 raised: what if we abandon uniform quantization at low bit-widths, in favor of a non-uniform codebook tuned to the actual distribution of trained transformer weights?

The basic structure is similar to the K-quants — super-blocks of 256 elements with hierarchical scales — but the codes are no longer indices into evenly-spaced values. They are indices into a **lattice codebook**: a hand-designed table of representable vectors that fits the empirical distribution of weights better than uniform spacing.

The codebook is fixed in code (it is not stored in the file). The math behind it is a derivative of E8-lattice quantization from coding theory, with the lattice points chosen to densely cover regions of the weight distribution that are heavily populated. Practically, what this means is: a 2-bit I-quant (`IQ2_*`) does not represent each weight as one of 4 evenly-spaced values; it represents each *group of 8 weights* as one of, say, 256 lattice points (an 8-bit code), giving an effective 1 bit per weight while still expressing rich joint structure across the 8-element group.

### 7.7.1 `block_iq2_xxs` — the 2.0625-bit format

The smallest I-quant in regular use:

```c
#define QK_K 256

typedef struct {
    ggml_half d;          //  2 bytes — super-block scale
    uint16_t  qs[QK_K/8]; // 64 bytes — 32 16-bit codes (each codes for 8 elements)
} block_iq2_xxs;          // 66 bytes — 2.0625 bpw
```

That is 66 bytes for 256 weights — `66 / 256 = 0.258` bytes per weight, or 2.0625 bits per weight. Each 16-bit `qs` code represents 8 weight values via a codebook lookup. The fp16 super-block scale provides the magnitude.

Dequantization is a single codebook lookup followed by a multiply: for each 16-bit code, the dequantizer looks up an 8-element vector of small signed integers, then multiplies the whole vector by the super-block scale. The codebook is small (a few hundred entries times 8 elements) and lives in a header file in the ggml source tree.

`IQ2_XXS` is the most aggressive quantization in routine use. A Llama-3-8B at IQ2_XXS is around 2.5 GB on disk. Quality is degraded relative to fp16 but the model is still functional for many tasks. The format is essentially impossible to use without a calibration importance matrix; uncalibrated, the lattice does not match the model's weight distribution well enough.

### 7.7.2 The IQ family at large

The I-quant family fills out a continuum from 1.5 to 4.5 bits per weight, each with a different codebook tuned to the bit budget and a slightly different block layout:

| Format    | Bits per weight | Codebook structure       |
|-----------|-----------------|--------------------------|
| `IQ1_S`   | 1.5625          | Tiny lattice, per-group sign |
| `IQ1_M`   | 1.75            | Slightly larger lattice  |
| `IQ2_XXS` | 2.0625          | 8-element lattice points |
| `IQ2_XS`  | 2.3125          | Larger codebook          |
| `IQ2_S`   | 2.5             | Per-group scale + sign   |
| `IQ2_M`   | 2.7             | Better calibration recipe |
| `IQ3_XXS` | 3.0625          | 8-element lattice (3-bit) |
| `IQ3_S`   | 3.4375          | Larger lattice           |
| `IQ3_M`   | 3.6             | Recipe with some Q4_K     |
| `IQ4_NL`  | 4.5             | Non-Linear codebook      |
| `IQ4_XS`  | 4.25            | Smaller lattice          |

The naming is consistent within a family. `_XXS`, `_XS`, `_S`, `_M`, `_L` are size suffixes within a bit-width: `XXS` is the smallest (most aggressive), increasing toward larger sizes that spend more bits on metadata or on protecting sensitive tensors.

A particular note about `IQ4_NL`: "NL" stands for "Non-Linear." Despite being 4-bit (the same as `Q4_0` and `Q4_K`), `IQ4_NL` uses a non-uniform codebook of 16 hand-tuned values. The non-uniform codebook captures the empirical distribution of trained transformer weights better than evenly-spaced 4-bit codes. The result is, on most models, a quality slightly above `Q4_0` at the same bit cost, and competitive with `Q4_K` while being simpler in layout (no nested scales).

> **Going Deeper: where the I-quant codebooks come from.**
>
> The I-quant codebooks are not learned per-model; they are universal tables baked into the ggml source. They were designed by analyzing the distribution of weights across many trained transformers and choosing lattice points that minimize expected error against that distribution. A model whose weights are shaped very differently from a typical trained transformer (early-stopped, untrained, or from an unusual architecture family) may not benefit from the codebook as much. In practice, the lattice generalizes well across architectures within the LLM family — Llama, Qwen, Mistral, Gemma, Phi all use the same codebooks effectively. The codebooks live in `ggml-quants.c` as static `const` arrays; if you grep for `kgrid_2bit` or `iq2xxs_grid` in the source, you will find them.

## 7.8 The `_S`, `_M`, `_L` suffixes for K-quants

The names you will see most often in published quantizations are not the bare K-quant types but composite recipes: `Q4_K_M`, `Q4_K_S`, `Q5_K_M`, `Q3_K_L`, and so on. The trailing `_S`, `_M`, or `_L` is a recipe suffix:

- `_S` = "small" — the most aggressive recipe at this bit-width. All applicable tensors use the named K-quant with no exceptions.
- `_M` = "medium" — the default recipe. Most tensors use the named K-quant; "sensitive" tensors (typically `attn_v.weight` and `ffn_down.weight`, sometimes `attn_q.weight`) are bumped up to `Q6_K`.
- `_L` = "large" — even more sensitive tensors are bumped up to `Q6_K` or `Q8_0`.

For example, `Q4_K_M` means: Q4_K for most tensors, Q6_K for `attn_v.weight` and `ffn_down.weight`. The recipe spends a bit of extra storage on tensors that are empirically sensitive to quantization — the value projection in attention and the down-projection in the feedforward — and uses Q4_K for everything else. Total bit-cost is somewhere between pure Q4_K (4.5 bpw) and pure Q6_K (6.5 bpw), typically around 4.85 bpw for the full model.

The recipes are defined in `llama.cpp`'s quantize logic (`src/llama-quant.cpp`) and are revisited periodically when someone reports that a particular tensor in a particular architecture is sensitive in unusual ways. Adding a new recipe is a code change, not a file format change — the GGUF stores per-tensor dtypes that the recipe produced; a downstream loader does not need to know which recipe was used.

> **Tip: `_M` is the default for a reason.**
>
> If you are choosing a quant for the first time and are unsure, choose the `_M` variant. Empirically, `_M` recipes are within 0.05 perplexity of `_L` on most models and within 0.2 perplexity of pure `_S`. The size cost over `_S` is small (around 5%); the quality benefit is consistent. The community has converged on `_M` as the common default in published GGUFs.

## 7.9 Quality and size, in numbers

A representative table for a 7B-class model. Numbers in the *bpw* column are exact; perplexity is on a fixed corpus (WikiText-2, 512-token chunks) for one specific 7B model on one specific run, so absolute values vary but the *ranking* is robust across models and runs. "Δppl vs. fp16" is the perplexity increase relative to the fp16 model on the same evaluation.

| Quant      | bpw    | ~size of 7B | Δppl vs. fp16 | Use when…                     |
|------------|--------|-------------|---------------|-------------------------------|
| `Q8_0`     | 8.50   | 7.2 GB      | < 0.01        | quality > size; reference     |
| `Q6_K`     | 6.56   | 5.5 GB      | ~0.02         | "near-lossless" deployments   |
| `Q5_K_M`   | 5.68   | 4.8 GB      | ~0.05         | quality matters, modest size  |
| `Q5_K_S`   | 5.50   | 4.6 GB      | ~0.07         | size matters, ~Q5_K quality   |
| `Q4_K_M`   | 4.85   | 4.1 GB      | ~0.15         | the default                   |
| `Q4_K_S`   | 4.58   | 3.9 GB      | ~0.20         | size matters; standard floor  |
| `IQ4_NL`   | 4.50   | 3.8 GB      | ~0.18         | smaller than Q4_K_S, comparable Q |
| `IQ4_XS`   | 4.25   | 3.6 GB      | ~0.25         | between IQ4_NL and IQ3_M       |
| `Q4_0`     | 4.50   | 3.8 GB      | ~0.40         | legacy; rarely chosen         |
| `IQ3_M`    | 3.66   | 3.1 GB      | ~0.50         | aggressive, calibrated         |
| `IQ3_XXS`  | 3.06   | 2.6 GB      | ~0.80         | very aggressive               |
| `Q3_K_M`   | 3.91   | 3.3 GB      | ~0.60         | uniform alternative to IQ3    |
| `IQ2_M`    | 2.70   | 2.3 GB      | ~1.5          | extreme; quality degraded      |
| `IQ2_XXS`  | 2.06   | 1.8 GB      | ~3.0          | frontier; usable for some tasks |
| `IQ1_M`    | 1.75   | 1.5 GB      | ~6+           | research / novelty             |

A few observations:

The "knee" of the curve is around 4 to 5 bits per weight. Quality drops slowly from fp16 down to about 4.5 bpw, then begins to drop more sharply.

Within a bit-width, the I-quants generally beat the uniform K-quants when calibrated with an imatrix — `IQ4_XS` typically beats `Q4_K_S` despite using fewer bits — but the I-quants without calibration can be *worse* than their K-quant counterparts. Calibration is not optional for I-quants below 4 bits.

The recipe variants (`_M` suffix) are usually worth their size cost. The cost is ~5–10% in size; the perplexity benefit is consistent.

The 2-bit and 1-bit formats are usable, but the perplexity numbers are not the whole story: the *kind* of degradation at very low bit-widths is qualitatively different (more frequent factual mistakes, weaker long-context coherence) than at 4 bits (mostly fluent with occasional small errors). Choose them with eyes open.

## 7.10 A flowchart for choosing a quant

A practical decision tree for "which quant should I ship?" given a hardware constraint and a quality target.

```
Start: What's your hardware constraint?
│
├── "I have plenty of memory; quality is everything."
│   └──► Q8_0  (or fp16 if you really mean it)
│
├── "I have generous memory; want near-fp16 quality."
│   └──► Q6_K  or  Q5_K_M
│
├── "I want the standard production deploy."
│   └──► Q4_K_M   ◄── the answer for ~80% of cases
│
├── "I'm RAM-bound on a 16 GB box trying to fit a 13B."
│   ├── Try Q4_K_S or IQ4_XS first.
│   ├── If still too large, try IQ3_M.
│   └── Below that, you're trading quality for size; benchmark before shipping.
│
├── "I need to fit a 70B in 32 GB."
│   └──► IQ2_M  or  Q2_K  — both will degrade quality; A/B test.
│
└── "Edge device, < 4 GB."
    ├── Use a smaller model first (a 7B at Q4_K_M is often better than a 13B at IQ2).
    └── If the model is fixed: IQ3_M / IQ4_XS for 7B; IQ2 for 13B+.
```

The most important rule, implicit in the flowchart: **a smaller model at higher precision usually beats a larger model at lower precision** for the same bytes on disk. A 7B at Q4_K_M (~4 GB) typically outperforms a 13B at IQ2_XS (~3.5 GB) on quality benchmarks. Quantization is for fitting *the model you've already chosen* into less memory; it is not a way to "make a bigger model fit." The bigger model's parameter count is not a magic resource.

> **Warning: do not benchmark on perplexity alone.**
>
> Perplexity is a useful proxy for overall quality but it does not tell you what kind of mistakes a quantized model makes. Two quants with the same perplexity can have very different *failure modes*. For chat models, run a small set of evals you actually care about — instruction following, code generation, factual recall — at each candidate quant and inspect outputs. The cost is a few hours; the cost of shipping a model that scores fine on perplexity but cannot follow instructions is much larger.

## 7.11 What about per-tensor type variation?

You may have noticed: the recipe suffixes (`_M`, `_L`) imply that *different tensors in the same model can use different quants*. This is supported at the file format level — recall from Chapter 5 that the GGUF tensor info table stores a per-tensor dtype. The quantizer (`llama-quantize`) walks the model's tensor list, applies the recipe, and writes each tensor in whichever quant the recipe chose. The reader (`llama.cpp`) reads each tensor in its declared type and dispatches to the right kernel.

This per-tensor flexibility is one of the more useful features of the format. It lets a recipe spend bits where they matter without committing the whole model to a heavy quant. It also makes A/B-ing custom recipes straightforward: you can experiment with new policies (say, "Q6_K for layer 0 and the last layer; everything else Q4_K") by editing `llama_tensor_get_type` in `src/llama-quant.cpp` and rebuilding.

The cost is a small one: every kernel that operates on weight tensors must dispatch on type. We will see how that dispatch is structured in Chapter 9.

## 7.12 Where we are

We have walked the major block layouts in ggml: `Q8_0`, `Q4_0`/`Q4_1`, `Q5_0`/`Q5_1`, the K-quants (`Q2_K` through `Q6_K`), the activation-side `Q8_K`, and the I-quant family. We have seen the recipe layer (`_S`/`_M`/`_L`) that combines them. And we have a quality-versus-size table and a decision flowchart for choosing among them.

The next chapter takes the next step: we will write a new quantization type from scratch. Implementing a quant — even a toy one — exercises the full type-traits surface that ggml exposes: a reference quantize, a reference dequantize, a vec_dot for matmul, the file-format integration, the type registry, the tests. By the end of Chapter 8 you will have made a contribution-shaped change to the library, and the existing quants in this chapter will look much less mysterious.

---

## Sidebars

> **Note: sub-block size and SIMD width.**
>
> The 32-element sub-block is not arbitrary: it is one fp32 AVX register (8 lanes × 4 registers), one int8 AVX-VNNI vector, two NEON int8 vectors, or one half-warp on a CUDA GPU. The 256-element super-block is 8 such sub-blocks, giving the kernel an outer loop of length 8 — small enough to unroll, large enough to amortize per-super-block fp16 conversions. These numbers were not chosen by formula; they were chosen by experiment, and they happen to sit at intersections of multiple architectures' natural sizes. If you propose a new quant with a 24- or 48-element block size, expect to argue against this convergence.

> **Tip: dropping a custom recipe in.**
>
> If you want to experiment with a custom mix — say, Q5_K_M for the attention tensors and Q4_K_S for the FFN — open `src/llama-quant.cpp` in `llama.cpp`, find `llama_tensor_get_type`, and add a branch for your new ftype enum value. The function is a giant switch on the user's chosen quant level; per-tensor decisions live there. Rebuild, run `llama-quantize` with your new ftype, and compare perplexity. Most of the published recipes started as branches in this function.

> **Going Deeper: bf16 and fp8.**
>
> Two formats not yet in ggml's hot path but visible in ongoing PRs: bf16 (Brain Float 16) and fp8. bf16 has the same 8 exponent bits as fp32 with 7 mantissa bits, so it covers fp32's dynamic range at half the storage; it is increasingly the format of choice for activations on TPUs and some recent Intel/AMD hardware. fp8 (in two variants, E4M3 and E5M2) is what NVIDIA's H100 transformer engine uses natively. Both are useful as activation formats and as intermediate representations for compute, less useful as weight formats (they don't beat 4-bit in size and don't quite hit fp16 in quality). ggml has experimental support for bf16 and is gaining fp8 support on backends that have native instructions; expect to see them more in Chapter 13 and Chapter 19.

---

## Exercises

1. **Hex-dump a `Q4_0` block.** Take any model with at least one Q4_0 tensor (you can convert TinyStories specifically to Q4_0). Find a tensor's bytes (using the offset technique from Chapter 5). For one block: read `d` (first 2 bytes) as fp16, decode it. Then read `qs` (next 16 bytes) and decode each nibble as `(q & 0xF) - 8`. Multiply by `d` and you should get approximately the original fp32 weights. Cross-check by dequantizing through ggml's reference function.

2. **Compute the metadata overhead.** For Q4_K_M on a 7B model, compute the total bytes of metadata (super-block scales, sub-block scale-and-min packings) versus the total bytes of quantized codes. The ratio should match Section 7.6's claim that Q4_K spends roughly 12% of its bytes on metadata.

3. **Compare Q4_0 to Q4_K_S, in perplexity.** Quantize the same fp16 model to Q4_0 and Q4_K_S using `llama-quantize`. Run `llama-perplexity` on both with WikiText-2 (the script is in `scripts/`). The Q4_K_S model should have measurably lower perplexity at almost identical file size.

4. **Write a `_M` recipe by hand.** Open `src/llama-quant.cpp` and read `llama_tensor_get_type` for the `Q4_K_M` case. Notice which tensor names trigger the bump to `Q6_K`. Add a custom recipe (your own ftype) that bumps `attn_q.weight` *as well* to Q6_K. Quantize a model with it. Measure perplexity; predict whether the cost in size is worth the quality.

5. **Find the I-quant codebook.** In `ggml-quants.c`, locate the static array that holds the `IQ2_XXS` lattice. Note its size (in entries × elements per entry). Pick three random entries and convert them to fp32 by multiplying with a sample super-block scale. Look at the distribution of values: do you see anything beyond {0, ±1}? The structure you find is the lattice we discussed in Section 7.7.

6. **A flowchart by counterexample.** Find a published model where the community recommends a quant *other* than what Section 7.10's flowchart would suggest. Read the rationale (typically in a PR or a model card) and explain what's special about that model that the generic flowchart misses. This is good practice for reading model-specific quantization advice critically.
