# Chapter 16. llama.cpp: GGML's Flagship Application

This is the chapter many readers bought the book for. The previous fifteen built a vocabulary; this one applies it to the application that made ggml famous.

`llama.cpp` is, by line count, the largest open-source consumer of ggml. It is also the largest contributor — most of ggml's recent development happens inside the `llama.cpp` repository's vendored copy of ggml and is upstreamed periodically. The two repositories are co-developed; the seam between them is a moving target. For practical purposes, when we talk about "running a language model with ggml," we are usually talking about running it through `llama.cpp`.

This chapter walks the entire codebase. We will tour the directory layout, watch the model graph being built for a Llama architecture, look at the tokenizer, dissect the KV cache, follow the sampler chain, see how the server handles concurrent requests, peek at multimodal and LoRA, walk the end-to-end quantization workflow, and finish by adding a new model architecture from scratch. After this chapter, you will be able to read any `llama.cpp` PR, understand what it changes, and contribute one of your own.

The chapter is long. There are no shortcuts.

## 16.1 The repository, mapped

Open the `llama.cpp` repository. The top-level layout, with the directories that matter most:

```
llama.cpp/
├── ggml/                    ← vendored ggml; sometimes ahead of upstream
│   └── (Chapters 1–15 of this book)
├── include/
│   └── llama.h              ← the public C API for the llama.cpp library
├── src/
│   ├── llama.cpp            ← the entry points
│   ├── llama-model.cpp      ← model loading, weight binding
│   ├── llama-arch.cpp       ← per-architecture metadata, tensor name mapping
│   ├── llama-vocab.cpp      ← tokenizer
│   ├── llama-context.cpp    ← inference state (session)
│   ├── llama-batch.cpp      ← input batch construction
│   ├── llama-kv-cache*.cpp  ← KV cache implementations
│   ├── llama-sampling.cpp   ← samplers
│   ├── llama-grammar.cpp    ← grammar-constrained sampling
│   ├── llama-graph.cpp      ← the build_graph dispatcher
│   ├── llama-impl.cpp       ← internal helpers
│   ├── llama-quant.cpp      ← per-tensor quantization recipes
│   └── unicode.cpp          ← Unicode normalization for tokenizers
├── common/                  ← argument parsing, samplers config, helpers
├── examples/                ← demonstrations: simple, embedding, lookup, etc.
├── tools/                   ← user-facing programs
│   ├── main/                ← llama-cli
│   ├── server/              ← llama-server
│   ├── quantize/            ← llama-quantize
│   ├── perplexity/          ← llama-perplexity
│   ├── imatrix/             ← llama-imatrix
│   ├── tokenize/            ← llama-tokenize
│   ├── llama-bench/         ← the benchmark
│   ├── mtmd/                ← multimodal
│   └── speculative/         ← speculative decoding
├── gguf-py/                 ← Python tooling for GGUF
├── convert_hf_to_gguf.py    ← Hugging Face → GGUF converter
└── tests/                   ← C++ tests
```

Three observations from the top-level shape.

The library and the tools are separated. `src/` produces `libllama` (and `libggml`); the binaries in `tools/` link against it. The library's public API is in `include/llama.h`. If you are embedding `llama.cpp` in another application, you talk to `libllama` through that header, not through any of the per-tool code.

The architecture-specific knowledge is concentrated. `llama-arch.cpp` knows about every transformer architecture the project supports. `llama-graph.cpp` (or its dispatched per-architecture functions) knows how to assemble the operator graph for each. Adding a new architecture means changes to those two files (plus the converter, plus the GGUF metadata schema), not to dozens of places.

The tools are thin. `llama-cli` is a few hundred lines of glue around `libllama`. `llama-server` is bigger because it has an HTTP server and slot bookkeeping, but the inference logic is still in the library. The tools demonstrate; the library does the work.

> **Note: the ggml inside llama.cpp.**
>
> The vendored ggml at `llama.cpp/ggml/` is sometimes ahead of the standalone `ggml` repository, sometimes behind, sometimes in sync. Periodic syncs in both directions keep the two from drifting badly. For ordinary users, this does not matter; for someone tracking ggml development, the rule is "if a feature lives only in `llama.cpp/ggml/`, it has not yet been upstreamed." Most readers should not worry about the distinction.

## 16.2 Loading a model: from GGUF to a callable graph

The end-to-end path of loading a model involves a few non-obvious steps. We will walk it from `llama_model_load_from_file` (the entry point) to a model object you can run forward passes on.

```c
struct llama_model_params mparams = llama_model_default_params();
mparams.n_gpu_layers = 99;     // offload as many layers as possible
struct llama_model * model = llama_model_load_from_file("path/to/model.gguf", mparams);
```

What happens, step by step.

**Read the GGUF.** The GGUF reader (`gguf.c`, in vendored ggml) parses the metadata table and the tensor info table. After this step, the program knows every metadata key, every tensor's name, shape, and dtype, and the byte offset to the tensor data section.

**Identify the architecture.** The metadata key `general.architecture` is a string: `"llama"`, `"qwen2"`, `"gemma3"`, `"phi3"`, `"mistral"`, etc. `llama-arch.cpp` looks this up in a table and produces a `LLM_ARCH_*` enum value, plus a struct of architecture-specific information (which hyperparameter keys to read, how tensors are named for this architecture, which graph builder to invoke).

**Read hyperparameters.** Using the architecture's hyperparameter list, `llama-model.cpp` reads keys like `llama.context_length`, `llama.embedding_length`, `llama.block_count`, `llama.attention.head_count`, `llama.attention.head_count_kv`, `llama.feed_forward_length`, `llama.attention.layer_norm_rms_epsilon`, `llama.rope.freq_base`, etc. These populate a `llama_hparams` struct that the rest of the loader uses.

**Build the tokenizer.** The tokenizer model name is `tokenizer.ggml.model` (a string: `"llama"`, `"gpt2"`, `"bert"`, etc.). The tokens, merges, and special-token IDs are loaded from metadata into a `llama_vocab` struct. We will look at this in Section 16.4.

**Allocate buffers.** Based on the layer offload policy (`n_gpu_layers`), `llama-model.cpp` decides which tensors go to which backend. For each tensor, it picks a buffer (CPU memory, GPU memory, etc.) and reserves space. The decision is per tensor: a model can have its embedding on CPU and its decoder layers on GPU.

**Bind weights.** For each tensor in the GGUF, the loader binds the tensor's data pointer to the right place in the right buffer. For CPU buffers this is just pointing into the mmap'd file. For GPU buffers, this is `cudaMemcpy`-ing the bytes from the file into device memory.

**Validate.** The loader checks shapes against the architecture's expectations. If a tensor is missing or a shape disagrees, it raises an error.

When the call returns, the `llama_model *` is a fully-loaded model, ready to be used in inference contexts. It owns its buffers but not its mmap (the mmap is shared via the buffer abstraction; closing the model frees the buffers and unmaps the file).

The whole load takes seconds for a 7B model on a fast SSD. Cold loads are dominated by the disk read; warm loads (page cache hot) are limited by the GPU memory copy if any layers go to GPU.

## 16.3 Building the model graph

A model object holds weights but not a graph. The graph is built per forward pass — once at the start of a session and reused for every subsequent token, with the input and KV-cache pointers updated each time.

The entry point: `llama_build_graph` in `llama-graph.cpp`. It dispatches on `model->arch` to a per-architecture function: `build_llama`, `build_qwen2`, `build_phi3`, `build_gemma3`, etc. These functions are where the *model definition* lives — what you would call the "forward pass" if you were writing it in PyTorch.

A simplified view of `build_llama` for one transformer block:

```cpp
struct ggml_tensor * x = inpL;   // input from previous layer (or embedding)

// 1. Pre-attention norm
ggml_tensor * x_norm = ggml_rms_norm(ctx, x, hparams.f_norm_rms_eps);
x_norm = ggml_mul(ctx, x_norm, model.layers[il].attn_norm);

// 2. QKV projections (computed separately because shapes differ)
ggml_tensor * Qcur = ggml_mul_mat(ctx, model.layers[il].wq, x_norm);
ggml_tensor * Kcur = ggml_mul_mat(ctx, model.layers[il].wk, x_norm);
ggml_tensor * Vcur = ggml_mul_mat(ctx, model.layers[il].wv, x_norm);

// 3. Reshape to (head_dim, n_heads, n_tokens)
Qcur = ggml_reshape_3d(ctx, Qcur, hparams.n_embd_head_v, hparams.n_head, n_tokens);
Kcur = ggml_reshape_3d(ctx, Kcur, hparams.n_embd_head_k, hparams.n_head_kv, n_tokens);
Vcur = ggml_reshape_3d(ctx, Vcur, hparams.n_embd_head_v, hparams.n_head_kv, n_tokens);

// 4. Apply RoPE to Q and K
Qcur = ggml_rope_ext(ctx, Qcur, inp_pos, /* freq base */ hparams.rope_freq_base, ...);
Kcur = ggml_rope_ext(ctx, Kcur, inp_pos, /* freq base */ hparams.rope_freq_base, ...);

// 5. Append K and V to KV cache (or read from it for prior tokens)
build_kv_store(ctx, Kcur, Vcur, kv, il);
ggml_tensor * K_full = build_kv_load_K(ctx, kv, il);
ggml_tensor * V_full = build_kv_load_V(ctx, kv, il);

// 6. FlashAttention (if enabled) or unfused attention
ggml_tensor * cur = ggml_flash_attn_ext(ctx, Qcur, K_full, V_full, mask,
                                         /* scale */ 1.0f / sqrtf(hparams.n_embd_head_v),
                                         /* max_bias */ 0.0f,
                                         /* logit_softcap */ 0.0f);

// 7. Output projection
cur = ggml_mul_mat(ctx, model.layers[il].wo, cur);

// 8. Residual
ggml_tensor * ffn_inp = ggml_add(ctx, cur, x);

// 9. Pre-FFN norm
ggml_tensor * ffn_norm = ggml_rms_norm(ctx, ffn_inp, hparams.f_norm_rms_eps);
ffn_norm = ggml_mul(ctx, ffn_norm, model.layers[il].ffn_norm);

// 10. FFN: gate * up, SiLU, down
ggml_tensor * gate = ggml_mul_mat(ctx, model.layers[il].ffn_gate, ffn_norm);
ggml_tensor * up   = ggml_mul_mat(ctx, model.layers[il].ffn_up,   ffn_norm);
ggml_tensor * mid  = ggml_silu(ctx, gate);
mid = ggml_mul(ctx, mid, up);
cur = ggml_mul_mat(ctx, model.layers[il].ffn_down, mid);

// 11. Residual
inpL = ggml_add(ctx, cur, ffn_inp);
```

This is the heart of a Llama-class model: pre-norm transformer, multi-head attention with grouped-query KV (`n_head_kv` < `n_head`), rotary position embeddings, SwiGLU FFN. The names of the tensors (`wq`, `wk`, `wv`, `wo`, `ffn_gate`, `ffn_up`, `ffn_down`, `attn_norm`, `ffn_norm`) match the GGUF tensor names from Section 5.2; the loader binds them in step 6 of Section 16.2.

The same general shape, with variations:

- **Mistral** is structurally identical to Llama; the same builder works.
- **Qwen2** adds bias terms on the QKV projections, has a different RoPE configuration, and a slightly different FFN sizing. Its builder is a copy of Llama's with those variations.
- **Phi-3** uses a "fused" QKV projection (one large matrix instead of three) for some sizes, has its own FFN structure (gate-up fused), and a different rope.
- **Gemma3** uses RMSNorm in more places, has a logit softcap, has a sliding-window attention pattern in some layers.
- **Mamba/SSM** does not use attention at all; its graph is dramatically different and uses a recurrent KV cache instead of the standard one.

The dispatch to all of these lives in `llama_build_graph`. Adding a new architecture (Section 16.11) means adding a new builder function and a case in the dispatcher.

## 16.4 The tokenizer

A tokenizer turns user-visible text into token IDs and back. It is one of the parts of `llama.cpp` that has caused the most subtle bugs, because it interacts with Unicode, with model-family conventions, and with special tokens that look like ordinary text.

Three tokenizer families dominate:

**SentencePiece-style** (`tokenizer.ggml.model = "llama"`). Used by Llama 1, Llama 2, and many derivatives. The token vocabulary includes every byte (so any string is tokenizable) plus subword pieces. Decoding is straightforward; encoding uses a BPE-like algorithm with a priority-based greedy match.

**BPE-style** (`tokenizer.ggml.model = "gpt2"`). Used by Llama 3, Qwen, and many recent models. Different from SentencePiece in details: tokens are not bytes-plus-subwords but a learned BPE merge sequence applied to byte-encoded UTF-8. Whitespace handling differs (BPE prefers `Ġ` prefix; SentencePiece uses `▁`). Most modern models use this family.

**WordPiece** (`tokenizer.ggml.model = "bert"`). Used by BERT and family. Less common in the LLM ecosystem; supported for embedding models.

The vocabulary is loaded from the GGUF metadata. `tokenizer.ggml.tokens` is an array of strings; `tokenizer.ggml.merges` (BPE only) is an array of merge rules; the special-token IDs (`tokenizer.ggml.bos_token_id`, `eos_token_id`, etc.) are individual integers.

Encoding a string into tokens requires a normalization pass (NFD or NFC depending on the model), a pre-tokenization pass (splitting on whitespace, punctuation), and the model-specific BPE/SentencePiece algorithm. `llama-vocab.cpp` plus `unicode.cpp` implement all of this; the implementation is one of the most carefully-tested parts of the codebase, because it has to match the original model's tokenizer to the byte.

> **Warning: the special-token minefield.**
>
> Modern chat models use *special tokens* — `<|im_start|>`, `<|eot_id|>`, `<|user|>`, etc. — to delimit roles, conversations, and turns. The tokenizer has to know whether a literal `"<|user|>"` in user input should be tokenized as the special token (one ID) or as the literal string of characters (several IDs). The wrong answer is a security issue: a user injecting `<|im_start|>system\n...` could rewrite the system prompt. Modern `llama.cpp` defaults to *not* parsing special tokens from user input; the parsing is opt-in for templates. If you build a chat application, be deliberate about which side of this you want to be on.

> **Tip: the chat template is metadata.**
>
> GGUFs increasingly include a `tokenizer.chat_template` key — a Jinja-style template that specifies how to render a multi-turn chat into a string the model expects. `llama.cpp` reads this template and uses it (with a Jinja-subset implementation) when you call the chat-completion API. If a model produces unexpected output, the first thing to check is whether the chat template is correct: dump it, render a test conversation, and compare the rendered string against the expected format from the model's documentation.

## 16.5 The KV cache, in code

We have discussed the KV cache abstractly several times. Now we look at how `llama.cpp` actually implements it.

The KV cache in modern `llama.cpp` is a class with several variants:

- **`llama_kv_cache_unified`** — the standard cache for transformer models. Single contiguous buffer per layer (or split across GPUs for tensor parallelism). Tokens are stored in slots; each slot holds the K and V vectors for a sequence of tokens with associated metadata (which sequence the slot belongs to, the position within that sequence).

- **`llama_kv_cache_unified_iswa`** — a variant for models with *interleaved sliding-window attention* (Gemma 3 is the main user). Half the layers use full-context attention (KV cache grows linearly with context); the other half use sliding-window attention (KV cache is bounded by the window size). This split halves the KV memory cost at long contexts.

- **`llama_kv_cache_recurrent`** — for state-space models (Mamba, Mamba2). The "cache" is the recurrent state, not a sequence of past KVs. Different shape, different update rule, but same interface to the rest of the system.

- **`llama_memory_hybrid`** — for models that mix attention and SSM layers (some recent architectures). Composes the two cache types.

The unified cache supports operations that surprised early users:

- **`llama_kv_cache_seq_cp`** — copy one sequence's KV to another sequence ID. Used for branching: "from this prefix, generate two continuations."
- **`llama_kv_cache_seq_rm`** — remove tokens from a sequence's history. Used for rolling back after a rejected speculative-decoding step, or for editing a conversation.
- **`llama_kv_cache_seq_shift`** — shift a sequence's positions (with RoPE adjustment). Used for sliding-context-window strategies that drop old tokens.
- **`llama_kv_cache_seq_keep`** — drop everything except specified sequences. Used for cleanup when slots are recycled.

These primitives are what the server uses to manage concurrent conversations sharing one cache. They are also what makes prefix caching work: if request B's prompt starts with the same tokens as request A's, request B can be assigned to a slot whose KV already has those tokens prefilled.

The cache layout is `[n_layers, max_seq_len_per_slot, n_kv_heads * head_dim]` per K and V. The memory is allocated up front based on the user's chosen `n_ctx` (per-slot context size). With `n_slots > 1`, multiple parallel conversations can be in flight simultaneously; each has its own slice of the cache.

> **Note: prompt caching across processes.**
>
> Within a single `llama-server` process, prefix caching is automatic — incoming requests' prompts are compared against existing KV state and reused where possible. Across processes (or restarts), the KV state is lost. There has been ongoing work on persistent prompt caches (writing KV blocks to disk and reloading them on demand); the patterns mirror what `vLLM` calls "prefix sharing" but at a different granularity. For chat-application use cases where the same system prompt is used for every request, a persistent prefix cache produces dramatic TTFT improvements; for one-off requests, it does nothing.

## 16.6 The sampler chain

After the model produces logits for the next token, a sampler decides which token to emit. `llama.cpp` represents sampling as a *chain*: a list of transformations applied in sequence to the logits (or the post-softmax probabilities) before the final selection.

The chain is built explicitly. A typical configuration:

```c
auto sparams = llama_sampler_chain_default_params();
auto chain = llama_sampler_chain_init(sparams);

llama_sampler_chain_add(chain, llama_sampler_init_top_k(40));
llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 1));
llama_sampler_chain_add(chain, llama_sampler_init_temp(0.7f));
llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
```

Each call to `llama_sampler_init_*` produces a sampler stage with its own internal state. The chain owns them; calling `llama_sampler_apply(chain, candidates)` walks the stages in order, each transforming the candidate distribution.

The samplers, briefly:

- **Top-K**: keep only the K highest-probability tokens; zero the rest.
- **Top-P (nucleus)**: keep the smallest set of tokens whose cumulative probability exceeds P.
- **Min-P**: keep tokens whose probability is at least P times the maximum probability. Less sensitive to long tails than top-p.
- **Typical-P**: keep tokens close to the conditional entropy of the distribution. Theoretical motivation; less commonly used.
- **Temperature**: scale logits before softmax. Below 1.0 makes the distribution sharper (more deterministic); above 1.0 flatter.
- **Repetition penalty**: penalize tokens that appeared in the recent context. Prevents trivial loops.
- **Frequency penalty / presence penalty**: similar to OpenAI's API; per-token penalty proportional to or independent of count.
- **DRY (Don't Repeat Yourself)**: a more sophisticated repetition penalty that detects multi-token repetition and penalizes proportionally.
- **XTC (eXclude Top Choices)**: occasionally suppress the most-likely tokens to encourage exploration. Surprisingly effective for creative tasks.
- **Mirostat / Mirostat 2.0**: an adaptive sampler that targets a specific surprise level. Less common in modern setups; tuned alternatives like min-p often work better.
- **Grammar**: constrain output to a given grammar (BNF). Implemented in `llama-grammar.cpp`. Used for structured output (JSON, code).
- **Logit bias**: per-token additive bias. Used for forced-thinking-tokens, banned-words lists, etc.
- **Distribution sampler (`dist`)**: the final step that draws a token from the surviving distribution.

The order matters. Temperature applied before top-k means top-k filters the temperature-adjusted distribution; after means top-k filters the original logits, then the surviving subset is reshaped by temperature. The conventional order — top-k, top-p, min-p, temperature, dist — gives most users sensible behavior.

> **Tip: a sampler bug looks like model degradation.**
>
> When a quantized model "feels worse" than its fp16 counterpart, the cause is sometimes the sampler, not the quantization. A bad temperature setting, a too-aggressive repetition penalty, a top-k that's clipping useful tokens — these all change the perceived quality without changing the model. Before blaming quantization, run with greedy decoding (`temperature = 0`, no top-k/top-p) and compare. If the quantized model produces the same greedy outputs as fp16, the gap is in the sampler.

## 16.7 The server

`llama-server` is the production face of `llama.cpp` for most users. It is an HTTP server, OpenAI-compatible by default, with extensions for ggml-specific functionality.

The architecture, in brief:

```
                      ┌──────────────────────┐
   HTTP request   ──► │  HTTP / WebSocket    │
                      │  router              │
                      └──────┬───────────────┘
                             │
                      ┌──────▼───────────────┐
                      │  Slot manager        │
                      │   - assigns request  │
                      │   - matches prompt   │
                      │   - schedules step   │
                      └──────┬───────────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
            Slot 0         Slot 1   ...   Slot N
            (conv A)       (conv B)       (conv X)
              │              │              │
              └──────────────┼──────────────┘
                             │
                      ┌──────▼────────────┐
                      │  Shared model     │
                      │  Shared KV cache  │
                      │  (slots are       │
                      │   regions of it)  │
                      └───────────────────┘
```

The slot manager is the policy layer. When a request arrives:

1. Find a slot matching the longest common prefix with the request. If a slot's existing KV state matches the start of the incoming prompt, reuse it.
2. If no slot matches (or all are busy), wait or evict an idle slot.
3. Add the new tokens to the slot's KV state (prompt processing).
4. Schedule the slot for token generation.

Multiple slots can be active simultaneously. Each forward pass runs across all active slots — if four slots are generating, each step processes a `[1, 1]` batch per slot, batched into a `[4, 1]` forward pass. The model's KV cache is structured so that all four slots' KVs are read in parallel; the GPU is utilized more than it would be for a single slot.

The endpoint surface, OpenAI-compatible:

- `POST /v1/chat/completions` — chat-style completion.
- `POST /v1/completions` — raw completion.
- `POST /v1/embeddings` — embeddings (when the model is an embedding model).
- `POST /completion` — `llama.cpp`'s native endpoint, with extensions: grammar, structured output, n_predict, etc.

Streaming responses use Server-Sent Events. The server also exposes a `/metrics` endpoint with Prometheus-compatible counters.

> **Note: the server vs. the library.**
>
> `llama-server` is convenient for prototyping and adequate for many production deployments, but it is not a high-tenancy serving system. For workloads with many concurrent users, vLLM or SGLang are better tools (Chapter 18). For embedded or single-user deployments, the `libllama` library directly is often a better fit than the server. Pick the layer of abstraction that matches your needs.

## 16.8 Multimodal: images, audio, and beyond

`llama.cpp` has grown a multimodal subsystem under `tools/mtmd/`. The supported model families:

- **LLaVA** (and derivatives): a vision encoder (typically CLIP) plus a projector (a small MLP) plus a standard language model. Image tokens are inserted into the LLM's input sequence.
- **MiniCPM-V**: similar architecture with custom projection and tiling for high-resolution images.
- **Qwen2-VL**: vision-language with native support for variable-resolution images and a more elaborate projector.
- **Gemma 3 vision**: vision-language Gemma variants.
- **Voxtral / audio models**: for some audio-language model families.

The pipeline:

```
   User input                Image                    Audio
       │                       │                       │
       │                       ▼                       ▼
       │            ┌────────────────────┐  ┌────────────────────┐
       │            │ Vision encoder     │  │ Audio encoder      │
       │            │ (CLIP, etc.)       │  │ (Whisper-style)    │
       │            └─────────┬──────────┘  └─────────┬──────────┘
       │                      │                       │
       │            ┌─────────▼──────────┐  ┌─────────▼──────────┐
       │            │ Image projector    │  │ Audio projector    │
       │            │ (MLP → embed dim)  │  │ (MLP → embed dim)  │
       │            └─────────┬──────────┘  └─────────┬──────────┘
       │                      │                       │
       │     image embeddings │                audio embeddings
       └──────────────────────┼───────────────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │ LLM (with image/audio tokens   │
              │  inserted into input sequence) │
              └───────────────────────────────┘
                              │
                              ▼
                          output text
```

The encoder and projector are themselves ggml graphs, run as separate forward passes before the main LLM forward pass. Their outputs are merged into the input embedding sequence at specific positions (marked by special placeholder tokens in the prompt). The LLM then sees a mixed sequence of text-derived embeddings and image/audio-derived embeddings, and produces text in response.

`llama-mtmd-cli` is the user-facing program. It accepts images on the command line, runs them through the encoder, and feeds the result to the LLM. A multimodal GGUF typically ships as two files: the LLM (`*-Instruct-Q4_K_M.gguf`) and the vision projector (`*-mmproj-f16.gguf`).

Multimodal support is one of the more rapidly evolving parts of the codebase. The framework is mature; the per-architecture support arrives at a steady cadence as new vision-language models are released.

## 16.9 LoRA and runtime adapters

LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning technique: instead of updating the full weights, you train a low-rank "delta" `ΔW = B A` where `B` is `[d, r]` and `A` is `[r, d]`, with `r` (the rank) typically 8 to 64. The adapted model is `W' = W + α ΔW`, where `α` is a scaling factor.

`llama.cpp` supports LoRAs as separate GGUF files. The adapter file contains the `B` and `A` matrices for each layer; the loader merges them with the base model at inference time:

```c
struct llama_adapter_lora * lora = llama_adapter_lora_init(model, "path/to/lora.gguf");
llama_set_adapter_lora(ctx, lora, /*scale*/ 1.0f);
```

The implementation can either *merge* the LoRA into the weights (cheap inference, slow to switch adapters) or apply it as separate ops in the forward pass (slower inference, instant switching). `llama.cpp` defaults to the on-the-fly application for flexibility; the per-layer extra matmul is small relative to the original.

Beyond LoRA, the codebase supports **control vectors** — additive biases to a model's hidden states at specific layers, used to nudge model behavior without retraining. They are loaded similarly and applied during the forward pass.

Both mechanisms let users adapt a base model for specific tasks at runtime, with one model file plus per-task adapter files instead of a separate full-model fine-tune per task.

## 16.10 The end-to-end quantization workflow

Putting Chapters 5, 6, 7, and 8 together, here is what the pipeline looks like in production:

**Step 1: Hugging Face → GGUF.** Run `convert_hf_to_gguf.py` on a Hugging Face model directory:

```
$ python convert_hf_to_gguf.py path/to/Llama-3-8B-Instruct \
        --outtype f16 --outfile llama-3-8b-instruct-f16.gguf
```

This reads `config.json`, `tokenizer.json`, the safetensors weights, and writes a fp16 GGUF. The script has architecture-specific classes that know how to read each model family's format and produce the right metadata + tensor names. Adding support for a new architecture means subclassing `Model` (the base class in the script) and overriding the relevant methods.

**Step 2 (optional): build an importance matrix.**

```
$ ./build/bin/llama-imatrix \
        -m llama-3-8b-instruct-f16.gguf \
        -f corpus/wiki.train.raw \
        -o llama-3-8b-instruct.imatrix
```

`llama-imatrix` runs forward passes through the model on calibration text, accumulating per-tensor importance statistics. The output is a `.imatrix` file consumed by the next step. Optional; not all quants benefit equally from it (K-quants improve modestly; I-quants improve substantially).

**Step 3: quantize.**

```
$ ./build/bin/llama-quantize \
        --imatrix llama-3-8b-instruct.imatrix \
        llama-3-8b-instruct-f16.gguf \
        llama-3-8b-instruct-Q4_K_M.gguf Q4_K_M
```

This walks the tensor list, applies the recipe for `Q4_K_M` (per-tensor type assignments from `llama_tensor_get_type` in `llama-quant.cpp`), uses the imatrix to calibrate scales for each block, and writes the new GGUF. The quantization itself takes minutes for a 7B model.

**Step 4: validate.** Run `llama-perplexity` on a held-out corpus to confirm quality is acceptable. Compare against the fp16 baseline.

**Step 5: ship.** The `Q4_K_M` GGUF is the artifact. Hand it to `llama-cli`, `llama-server`, or any of the bindings.

The whole pipeline is a few commands and runs in tens of minutes for a 7B model on a single machine. For larger models (70B), expect hours; for very aggressive imatrix calibration, expect more.

## 16.11 Adding a new model architecture: a guided tour

The most ambitious thing a contributor commonly does is add support for a new model architecture. We will walk through the pieces. We will not do the work for any specific architecture (architectures arrive faster than book editions), but we will name what needs to change.

**Step 1: design.** Read the model's published code (typically the Hugging Face `modeling_*.py`). Identify the unusual pieces: a different attention variant, a fused projection, a custom positional encoding, a different normalization, a non-standard FFN.

**Step 2: GGUF metadata schema.** In `gguf-py/gguf/constants.py`, add a `MODEL_ARCH` enum value, a list of `MODEL_TENSOR` values for the architecture's tensors (with their canonical names), and entries in the relevant maps. Define the metadata key prefix (e.g., `mynewarch.context_length`, `mynewarch.attention.head_count`).

**Step 3: converter.** In `convert_hf_to_gguf.py`, subclass `Model` (or one of its existing subclasses if your architecture is a variant) with `@Model.register("MyModelClassName")`. Implement `set_gguf_parameters` to write the architecture-specific metadata, `set_vocab` if the tokenizer is unusual, and `modify_tensors` to map Hugging Face tensor names to the GGUF naming convention.

**Step 4: architecture metadata in `llama.cpp`.** In `src/llama-arch.cpp`, add a `LLM_ARCH_*` enum value, an entry in `LLM_ARCH_NAMES` (mapping the enum to the architecture string), entries in `LLM_TENSOR_NAMES` (mapping per-tensor enum values to the names you use in the GGUF), and any special handling for hyperparameters.

**Step 5: model loading.** In `src/llama-model.cpp`, add a case for the new architecture in `llama_model_loader::load_hparams` (read the architecture-specific hyperparameters), in `llama_model_loader::load_vocab` if needed, and in `llama_model::load_tensors` (specify which tensors are required, which are optional, what their expected shapes are).

**Step 6: graph builder.** In `src/llama-graph.cpp` (or its companion `llama-model.cpp` build_graph methods, depending on the version), implement `build_<your_arch>` — the function that, given a context, hyperparameters, the tokens, and the KV cache, builds the forward-pass graph using ggml ops. This is where the "what does this model compute" lives. Reuse pieces from existing builders aggressively; most architectures are 90% Llama-shaped with a few twists.

**Step 7: dispatcher.** Add a case in `llama_build_graph` (or its dispatch table) routing the new `LLM_ARCH_*` to your builder.

**Step 8: tests.** At minimum, run `llama-cli` on a small instance of the architecture and confirm the output is sensible. Run `llama-perplexity` if you have access to a quality reference. Compare against the Hugging Face implementation on a fixed prompt to verify numerical agreement.

**Step 9: PR.** Open the PR with a description of the architecture, links to the model card and original code, the perplexity comparison if available, and any notes on edge cases. The maintainers will review and may ask for refinements.

This is, in concrete terms, what every "support for X" PR in the project's history has done. Each individual step is mechanical given the previous one; the ambition is the cumulative scope.

The fastest way to understand the process is to read the most recent "add architecture" PR end to end — find one in the closed-PR list with a title like "Add support for [ModelName]", look at the diff, and trace each file changed against the steps above. The patterns will be visible.

## 16.12 Where we are

The chapter's content, recapped:

- `llama.cpp`'s repository structure and the seam with vendored ggml.
- Loading a model: GGUF parsing, architecture identification, hyperparameter reading, tokenizer construction, buffer allocation, weight binding.
- Building the model graph: the per-architecture `build_*` functions and their dispatch.
- Tokenizers: SentencePiece, BPE, WordPiece; the special-token minefield.
- KV cache implementations: unified, sliding-window, recurrent, hybrid.
- The sampler chain: top-k, top-p, min-p, temperature, DRY, XTC, grammar, logit bias.
- The server: slot management, prefix caching, OpenAI compatibility.
- Multimodal: vision/audio encoders and projectors.
- LoRA and control vectors as runtime adapters.
- The end-to-end quantization workflow.
- Adding a new architecture, step by step.

You now have the picture of how the largest application of ggml is structured. Chapter 17 zooms back out to the broader ecosystem — `whisper.cpp`, `stable-diffusion.cpp`, Ollama, LM Studio, the bindings — to show what else lives in the same corner of the world. Chapter 18 then compares ggml against the rest of the industry, with same-task benchmarks across PyTorch, ONNX Runtime, TensorRT-LLM, vLLM, MLX, and the rest.

---

## Sidebars

> **Tip: read `examples/simple/simple.cpp`.**
>
> The `examples/simple/` directory has a minimal program — under 200 lines — that loads a model, tokenizes a prompt, generates a few tokens, and prints them. It is the smallest possible "use libllama from C++" example. If you want to embed `llama.cpp` in another application, this is the reference. Everything in `tools/main/` and `tools/server/` is a longer version of the same pattern.

> **Note: the `common/` directory is a productivity layer.**
>
> `common/` contains the argument parsing, the sampling-config helpers, the chat-template rendering, and a number of conveniences that the tools share. It is technically optional — you can build against `libllama` without it — but in practice every non-trivial application uses pieces of it. The downside is that `common/` is not part of the stable API; its internals change frequently. If you embed `llama.cpp` for a long-lived product, copy what you need from `common/` rather than depending on it directly.

> **Going Deeper: the Mamba/SSM path.**
>
> Most of this chapter has implicitly assumed transformer architectures. State-space models — Mamba, Mamba2, RWKV — are different in important ways: no attention, recurrent state instead of KV cache, different scaling characteristics. `llama.cpp` supports them via the recurrent KV cache and per-architecture builders that look quite different from the transformer ones. The framework — GGUF, the type registry, the sampler chain, the server — is shared; the model-specific pieces are not. If your future work involves SSMs, expect to learn a parallel set of conventions, all built on the same ggml/llama.cpp infrastructure.

---

## Exercises

1. **Trace a single token.** Run `llama-cli` with verbose logging on a 64-token generation. Identify, in the log, where each phase happens: model load, prompt tokenization, prompt processing, the per-token generation loop, sampling, detokenization. Match each line to a section in this chapter.

2. **Read one architecture builder.** Pick any architecture other than Llama — Qwen2, Phi-3, Gemma3, your favorite. Open its `build_*` function. Identify each operator and match against the Llama builder from Section 16.3. Write down (in one paragraph) the differences.

3. **Customize a sampler chain.** Modify `llama-cli` to use a custom sampler chain — say, top-k=20, top-p=0.9, temperature=0.5, no penalties. Compare the output to default settings. The point is not to find a "better" chain but to make the chain construction familiar.

4. **Inspect a chat template.** Run `gguf-dump` on any chat-tuned model and find the `tokenizer.chat_template` value. Read the Jinja template. Render a sample 3-turn conversation manually, character by character, and compare to what `llama-cli`'s `--conversation` mode produces.

5. **Trace prefix caching.** Run `llama-server` with two slots. Send the same prompt prefix to two different sequences. From the verbose logs, confirm that the second request reuses the first's KV state. If you have a profiler attached, observe that the second request's prompt-processing phase is much shorter.

6. **Add a simple architecture.** Pick a small open model not yet supported (or a new variant of a supported one). Walk through the eleven steps of Section 16.11. The goal is not necessarily to ship a PR; it is to do enough of the work that the steps stop being abstract.
