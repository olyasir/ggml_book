# GGML in Practice: Tensor Computation, Quantization, and Edge Inference

*A working title for an O'Reilly-style book on ggml, llama.cpp, and the modern stack for portable LLM inference.*

---

## 0. Book Metadata

- **Working title:** *GGML in Practice*
- **Subtitle:** *Building Portable, High-Performance Inference Engines in C/C++*
- **Target length:** ~20 chapters, 4 appendices, ~500–550 pages
- **Code language:** C and C++17 (with sprinkles of Python, CUDA, Metal Shading Language, and inline asm/intrinsics)
- **Companion repo:** `ggml-in-practice/` with chapter-by-chapter examples, Dockerfiles, and benchmark harnesses
- **Style:** O'Reilly conventions — running examples, "Note/Tip/Warning" sidebars, end-of-chapter exercises, *Animal* TBD (the project mascot is a llama, but a less obvious choice — perhaps a *dik-dik* — keeps it distinct from `llama.cpp` branding)

### Target audience

1. Systems engineers shipping ML on edge / CPU / heterogeneous hardware.
2. Backend engineers integrating local LLMs into products (RAG, agents, on-device).
3. ML practitioners coming from PyTorch who need to understand "what happens after `.gguf`."
4. Performance engineers interested in SIMD, cache, and memory-bound kernels.

### Prerequisites

- Solid C, basic C++; comfort with build systems (CMake) and a debugger.
- Linear algebra at the level of "I know what a matmul is."
- *Not required:* prior CUDA, intrinsics, or compiler-internals experience.

### What the reader will be able to do by the end

- Read, modify, and contribute to the ggml and llama.cpp codebases.
- Write a custom ggml operator with a CPU SIMD path and a CUDA kernel.
- Add a new quantization type and benchmark it honestly.
- Choose between ggml/llama.cpp, ONNX Runtime, TensorRT-LLM, vLLM, MLX, ExecuTorch for a given deployment.
- Profile and debug an inference engine across CPU, GPU, and Metal/Vulkan backends.

---

## Part I — Foundations

### Chapter 1. Why GGML Exists

- The "PyTorch is for training, something else is for serving" split.
- A short history: whisper.cpp → llama.cpp → ggml as a standalone library.
- Design principles, reconstructed from the code:
  1. Single-file philosophy and zero hard dependencies.
  2. Static memory planning over dynamic allocation.
  3. Quantization as a first-class citizen, not an afterthought.
  4. Portability — *the same model file runs on a Raspberry Pi, an M-series Mac, and an H100.*
- Where ggml fits in the broader inference stack (figure: stack diagram with HuggingFace/transformers at the top, ggml at the bottom).
- **Sidebar:** "Why C and not Rust/Zig?" — pragmatic answers: ABI, cross-compilation maturity, contributor base.

### Chapter 2. Setting Up a GGML Workbench

- Cloning ggml; CMake options worth knowing (`GGML_CUDA`, `GGML_METAL`, `GGML_VULKAN`, `GGML_BLAS`, `GGML_NATIVE`, `GGML_AVX*`).
- Building the included `simple-ctx`, `simple-backend`, and `mnist` examples.
- Tooling: `perf`, `vtune`, `ncu`, `Instruments`, `compute-sanitizer`, `cuda-gdb`.
- A reproducible benchmark harness used throughout the rest of the book.
- **Exercise:** Build ggml with and without `-DGGML_NATIVE=ON`; compare a 1024×1024 fp32 matmul.

---

## Part II — The GGML Core

### Chapter 3. Tensors, Contexts, and the Computation Graph

- `ggml_context` and the bump allocator: what it is, why it exists, when it bites you.
- `ggml_tensor` anatomy: shape (`ne[4]`), strides (`nb[4]`), dtype, op, src, view source, data pointer.
- Views, permutations, and `ggml_cont` — when a "no-op" is actually a copy.
- Building a graph by hand: forward pass of a tiny MLP, step by step.
- `ggml_cgraph`, topological order, and `ggml_build_forward_expand`.
- **Sidebar:** "Why tensors are limited to 4 dimensions" — and how recent work pushes that.

### Chapter 4. Memory: The Real Bottleneck

- Why inference is memory-bound, not compute-bound (roofline plots for a 7B model on a desktop CPU).
- Memory mapping (`mmap`) of GGUF files: page cache, COW, and the "first token is slow" effect.
- Scratch buffers, KV-cache layout, and the cost of `realloc`.
- NUMA, huge pages, and pinned memory.
- **Case study:** instrumenting `llama.cpp` to show resident-set vs. virtual size during a long context fill.

### Chapter 5. The GGUF File Format

- Predecessors: GGML v1, GGJT, and why they were replaced.
- GGUF wire format: magic, version, metadata KV, tensor info, alignment, tensor data.
- Endianness, alignment, and the `general.alignment` key.
- Quantization metadata embedded in the file.
- Writing a minimal GGUF reader from scratch (~150 lines of C).
- Tools: `gguf-py`, `gguf-dump`, `convert_hf_to_gguf.py`.
- **Exercise:** Patch a metadata field in a GGUF without re-quantizing.

---

## Part III — Quantization

### Chapter 6. Quantization From First Principles

- Fixed-point vs. floating-point, dynamic range vs. precision.
- Per-tensor, per-channel, per-row, per-block schemes.
- Symmetric vs. asymmetric, signed vs. unsigned.
- Calibration: min/max, percentile, MSE, KL — and what each costs.
- Outlier handling: SmoothQuant, AWQ, GPTQ in one page each.

### Chapter 7. The GGML Quant Zoo

- The block layout pattern: `block_q4_0`, `block_q4_1`, `block_q5_K`, `block_q6_K`, `block_iq2_xxs`, etc.
- Round-trip: how `quantize_row_q4_K_ref` and `dequantize_row_q4_K` actually work.
- "K-quants" vs. "I-quants": super-blocks, importance matrices, and codebooks.
- **Walkthrough:** Q4_K_M layout in memory, byte by byte, with a hex dump.
- Choosing a quant: a flowchart and an honest perplexity vs. size table.
- **Sidebar:** "Why does Q4_K_M sometimes beat Q5_0 in perplexity?"

### Chapter 8. Writing a New Quantization Type

- The `ggml_type_traits` table: what the framework asks of you.
- A toy quant `Q3_TOY` end to end: reference quantize/dequantize, vec_dot, file format integration.
- Writing the importance-matrix-aware version (`imatrix`).
- Validating against fp16 reference; building a perplexity rig.
- Upstreaming: tests, naming conventions, and PR etiquette.

---

## Part IV — The CPU Backend and SIMD

### Chapter 9. The CPU Backend in Depth

- Thread pool design in `ggml-cpu`: work-stealing vs. static partition.
- Op dispatch table and the `ggml_compute_forward_*` functions.
- Tile sizes, blocking for L1/L2, and the `GGML_F32_VEC` macros.
- **Profile-driven walk** of a single matmul, from `ggml_graph_compute` down to a vectorized inner loop.

### Chapter 10. SIMD Intrinsics: AVX-512, AVX2, NEON, SVE, and RVV

- A 30-page intrinsics primer aimed at people who have *not* written SIMD before.
- x86: SSE → AVX → AVX2 → AVX-512 → AVX-VNNI / AVX-512-VNNI / AMX.
- ARM: NEON → SVE/SVE2 → SME; the `vmlaq_*` and `vdotq_*` families.
- RISC-V Vector (RVV) — why ggml cares.
- Hand-vectorizing a Q4_0 × fp32 dot product on three architectures, side by side.
- The `ggml_vec_dot_q*_q8_*` family explained.
- **Sidebar:** "Why we don't just use `#pragma omp simd` and call it a day."
- Benchmarking discipline: warmups, frequency scaling, `taskset`, `perf stat -d`.

### Chapter 11. Beyond Hand-Written Kernels

- BLAS pluggability: OpenBLAS, BLIS, Accelerate, MKL — when and why each helps.
- Apple Accelerate and AMX on Apple Silicon.
- llamafile's `tinyBLAS` and what ggml borrowed.
- KleidiAI and ARM's matmul kernels.
- When NOT to use BLAS (small batch, quantized, irregular shapes).

---

## Part V — Heterogeneous Backends

### Chapter 12. The Backend Abstraction

- `ggml-backend`: buffers, buffer types, devices, and schedulers.
- The async pattern: `ggml_backend_sched_t` and graph splits.
- Multi-GPU model parallelism with row-split and layer-split.
- How a tensor moves between CPU, CUDA, and Metal — and what that costs.
- **Diagram:** lifecycle of a forward pass on a hybrid CPU+GPU build.

### Chapter 13. CUDA, Metal, Vulkan, SYCL, ROCm, and the Long Tail

- **CUDA backend:** kernel layout in `ggml-cuda/`, fused MMQ kernels, FlashAttention, `cuBLAS` vs. handwritten.
- **Metal backend:** MSL shaders, `ggml-metal.metal`, command buffer batching, unified memory wins.
- **Vulkan backend:** GLSL → SPIR-V, push constants, descriptor sets, why Vulkan is the "everywhere else" backend.
- **SYCL/oneAPI** for Intel GPUs, **HIP/ROCm** for AMD, **CANN** for Huawei Ascend, **MUSA** for Moore Threads.
- A "porting your op to a new backend" checklist.
- **Case study:** debugging a numerical mismatch between CPU and CUDA backends.

### Chapter 14. FlashAttention, Fused Ops, and the Modern Inference Kernel

- Attention as a memory-bound operation; the FlashAttention insight.
- ggml's `ggml_flash_attn_ext` — what's fused, what isn't.
- KV-cache quantization (`-ctk`, `-ctv`).
- Speculative decoding and how it interacts with the graph.
- Continuous batching: ggml's stance vs. vLLM's PagedAttention.

---

## Part VI — Profiling, Optimization, and llama.cpp

### Chapter 15. Profiling and Optimization

The chapter that turns the previous twelve into a workflow. Readers leave able to take a slow inference, find why it's slow, and fix it.

- **15.1 The mental model.** Roofline for inference: compute-bound vs. memory-bound regimes. Why prompt processing and token generation sit on opposite sides of the roofline, and why the same code is "fast" on one and "slow" on the other.
- **15.2 Measuring the right thing.** Tokens/sec is not enough. TTFT, TPOT, p50/p95/p99, prompt-cache hit ratio, memory bandwidth utilization, kernel launch overhead. What each tells you and what fools you.
- **15.3 CPU profiling.** `perf stat -d` for IPC, cache misses, branch prediction. `perf record` + flame graphs for hotspot identification. `vtune` for microarchitecture-level analysis. Instruments on macOS. How to read a flame graph of `llama-cli` and recognize the matmul, the dequantize, the softmax.
- **15.4 GPU profiling.** `nsys` for whole-program timeline view; `ncu` for per-kernel occupancy, memory throughput, achieved vs. peak FLOPs. Metal Frame Capture and the Metal Performance HUD. Vulkan and RenderDoc. Reading a kernel timeline, identifying gaps, distinguishing "kernel slow" from "host->device transfer slow".
- **15.5 Application-level instrumentation.** `GGML_PERF`, the per-op timing in `ggml_graph_compute`, `llama-bench --output sql`. Adding your own timers without skewing the measurement.
- **15.6 The bottleneck catalog.** Eight failure modes that cover ~90% of "ggml is slow" reports, each with a signature in profiling output and a fix:
  1. Wrong build (`GGML_NATIVE=OFF`, debug build).
  2. Thread contention (too many threads, false sharing, NUMA).
  3. Implicit `ggml_cont` from a permute/view.
  4. Memory-bandwidth saturation (the wrong quant for the workload).
  5. Kernel launch overhead (small batch on GPU).
  6. Host-device transfers in a hybrid build.
  7. Cache thrashing in a custom op.
  8. KV-cache growth blowing past L3.
- **15.7 Optimization patterns.** Choosing a smaller quant on a memory-bound machine. Thread pinning. Increasing prompt batch. Prefix caching. Speculative decoding when it helps and when it hurts. KV-cache quantization. Offloading layers across CPU and GPU.
- **15.8 Anti-patterns.** Optimizations that look right and aren't: micro-benchmarks that don't survive integration, "obvious" kernel rewrites that hurt cache, threading that scales backwards.
- **15.9 A case study, end to end.** Take a real workload — Llama-3-8B at long context on a desktop with a mid-range GPU — and walk it from a 12 tok/s baseline to something defensible, naming each fix and its profiling signature. Every step reproducible from the companion repository.

### Chapter 16. llama.cpp: GGML's Flagship Application

This is the chapter the reader bought the book for. It takes the framework from Parts I–V and shows it in anger.

- **15.1 Repository tour.** `src/llama-*.cpp`, `examples/`, `tools/`, `common/`. What lives where and why.
- **15.2 The model graph.** Walking `llama_build_graph` for Llama-3 / Mistral / Qwen — embedding → RMSNorm → attention → SwiGLU → output. Where ggml ops map to transformer math.
- **15.3 Tokenizers.** SentencePiece, BPE, tiktoken-compatible; Unicode normalization, the special-tokens minefield, and `llama-vocab`.
- **15.4 The KV cache.** Layout, paged vs. contiguous, sliding window, RoPE caching, prompt reuse.
- **15.5 Sampling.** Greedy, top-k, top-p, min-p, mirostat, DRY, XTC — the sampler chain abstraction.
- **15.6 Batching and the server.** `llama-server`, OpenAI-compatible API, slots, parallel decoding.
- **15.7 Multimodal.** `llama.cpp` vision support (LLaVA, MiniCPM-V, Qwen2-VL) and how the projector graphs plug into ggml.
- **15.8 LoRA, control vectors, and runtime adapters.**
- **15.9 Speculative decoding and draft models.**
- **15.10 Quantization workflow end to end.** HF → `convert_hf_to_gguf.py` → `llama-quantize` with imatrix → eval.
- **15.11 Adding a new model architecture.** A guided tour using a recent PR as the example.
- **Case study:** porting a brand-new Hugging Face model to llama.cpp in one chapter.

### Chapter 17. The GGML Ecosystem Beyond llama.cpp

- `whisper.cpp` — encoder/decoder, mel spectrogram, streaming.
- `stable-diffusion.cpp`, `bark.cpp`, `mnist`, `gpt-2`, `sam.cpp`.
- `ollama`, `LM Studio`, `jan`, `koboldcpp`, `text-generation-webui` — wrappers and what they add.
- Bindings: `llama-cpp-python`, `node-llama-cpp`, Rust `llm`, Go `llama.go`.
- **Sidebar:** "When to fork llama.cpp vs. when to write against ggml directly."

---

## Part VII — GGML in the Industry

### Chapter 18. Comparing GGML to the Rest of the World

A serious, code-level comparison — not a marketing table.

| Stack | Sweet spot | Where it beats ggml | Where ggml wins |
|---|---|---|---|
| **PyTorch eager** | Research, training | Flexibility, ecosystem | Dependency-free deploy, mmap, quants |
| **PyTorch + `torch.compile` / Inductor** | Training + serving on GPU | Auto-fusion, dynamic shapes | Edge / CPU / non-CUDA hardware |
| **ONNX Runtime** | Cross-framework portability | EP plugin model, Windows ML | Quantization breadth, GPU+CPU symmetry |
| **TensorFlow Lite / LiteRT** | Mobile (Android in particular) | NNAPI, Play Services delegate | LLM-shaped workloads, K-quants |
| **TensorRT-LLM** | NVIDIA datacenter LLM serving | Raw H100/B200 throughput | Portability, ease of build, smaller models |
| **vLLM / SGLang** | Multi-tenant LLM serving | PagedAttention, throughput | Single-user, edge, CPU |
| **MLX** | Apple Silicon research | Lazy eval, NumPy-like API | Cross-platform, quant variety |
| **MLC-LLM / TVM** | Compiled models, WebGPU | Auto-tuning, browser deploy | Dev velocity, contributor mass |
| **ExecuTorch** | PyTorch → mobile pipeline | PyTorch parity, ATen ops | Mature LLM tooling today |
| **JAX / XLA** | TPUs, research at scale | Compiler, sharding | Anything outside Google's hardware |
| **OpenVINO** | Intel CPU/iGPU/NPU | Intel hardware tuning | Non-Intel hardware |
| **Apple Core ML** | iOS/macOS app store | OS integration, ANE | Open weights, debuggability |

For each row: a side-by-side example doing the same task (load Llama-3-8B-Instruct, generate 128 tokens), with build steps, latency, memory, and "what the developer experience felt like."

- **Section 17.x:** Honest weaknesses of ggml — graph-level optimization, dynamic shapes, training, distributed serving.
- **Section 17.y:** Where ggml is *uniquely good* — single-binary deployment, mmap-based cold start, breadth of quants, breadth of backends, contributor velocity.

### Chapter 19. Production Lessons

- Picking a quant for a given hardware/quality budget (decision tree).
- Latency budgets: TTFT vs. TPOT, prompt-cache hit ratios.
- Observability: logging tokens/sec, KV-cache occupancy, slot utilization.
- Safety/abuse: prompt injection, output filtering, watermarking — what ggml-based stacks do and don't give you.
- Licensing: MIT for ggml/llama.cpp, model licenses (Llama, Gemma, Qwen) you must read before shipping.
- Deployment patterns: sidecar, embedded library, serverless cold starts, WASM/WebGPU.

### Chapter 20. The Road Ahead

- Training in ggml (the `ggml-opt` work) — where it is and isn't.
- Distributed inference (RPC backend, tensor parallelism).
- Sparse and MoE models.
- New number formats: MXFP4, NVFP4, FP8, posit.
- The compiler question: will ggml stay handwritten or grow a code generator?
- Where to contribute, how PRs get reviewed, and the social contract of the project.

---

## Appendices

- **A. C and C++ Idioms Used Throughout ggml.** Flexible array members, X-macros, `_Generic`, tagged unions, the "single header" trick.
- **B. Linear Algebra Cheatsheet for Inference.** Just enough matmul, softmax, layer-norm, RoPE, and attention math to read the source.
- **C. Building for Exotic Targets.** Android (NDK), iOS, WASM/Emscripten, Raspberry Pi, RISC-V boards, AWS Graviton.
- **D. A Reading List.** Papers, blog posts, and PRs worth studying — annotated.

---

## Cross-cutting elements (every chapter)

- **Running example:** A small "TinyStories-15M" model used end-to-end so the reader can rebuild every figure on a laptop.
- **Sidebars:** "Note", "Tip", "Warning", and "Going Deeper" boxes in O'Reilly's voice.
- **Exercises:** 4–6 per chapter, with hints; solutions in the companion repo.
- **Diagrams:** memory layouts, graph topologies, hardware block diagrams. Drawn in a consistent style (suggested: TikZ + a small Python helper).
- **Reproducibility:** every benchmark in the book has a `make reproduce` target pinned to a ggml/llama.cpp commit hash.

---

## Suggested writing order (not reading order)

1. Chapters 3, 4, 5 first — the core abstractions; everything else cites them.
2. Chapters 6–8 next — quantization is the spine of the book.
3. Chapter 15 (llama.cpp) third — it grounds the abstractions and reveals what's missing from earlier chapters.
4. Chapters 9–11 (CPU/SIMD) and 12–14 (backends) next, in parallel.
5. Chapters 1, 2, 16, 17, 18, 19 last — once the technical core is stable.
6. Appendices and exercises in a final pass.

---

## Open questions to resolve before drafting

1. **Pin a ggml/llama.cpp commit** for the entire book, or track upstream and accept churn in the second printing? (Recommendation: pin, with an "upgrading" appendix online.)
2. **How much CUDA/Metal source to reproduce inline** vs. link to? (Recommendation: reproduce small, illustrative kernels; link to the full ones.)
3. **Training coverage** — full chapter, or fold into Chapter 19? (Depends on `ggml-opt` maturity at writing time.)
4. **Multimodal scope** — section in Ch. 15, or its own chapter? (Likely a section now; promote later if the area keeps growing.)
5. **Companion repo license** — MIT to match upstream, or Apache-2.0 for patent grant? (Recommendation: MIT.)
