# Appendix D. A Reading List

A book about a technical project teaches you to read the project. A reading list extends that further: the papers, blog posts, and source PRs whose ideas underlie ggml's design or whose alternatives illuminate it. Each entry below is annotated with what it adds to the picture this book has built. None are required; all are useful.

The list is organized by the part of the book each item supplements.

## D.1 Foundations and design

**"Attention Is All You Need"** (Vaswani et al., 2017). The original transformer paper. Read once even if you have read it before; the architecture has not fundamentally changed in eight years, and the intuitions in the paper hold up.

**"Language Models are Few-Shot Learners"** (Brown et al., 2020). The GPT-3 paper. Less for the technical details than for the moment it captures: when scaling alone became a defensible research direction. The economics of inference that ggml addresses are the consequences of this paper.

**"LLaMA: Open and Efficient Foundation Language Models"** (Touvron et al., 2023). The first open-weight serious LLM. The architecture (RoPE, RMSNorm, SwiGLU) is what most modern open models have inherited and is what `llama.cpp`'s graph builder targets directly.

**The original `whisper.cpp` README and PR history.** Read as a story of how ggml emerged. The project's design choices were made in public, and the issue tracker captures the reasoning.

## D.2 Quantization

**"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"** (Frantar et al., 2022). The Hessian-based per-layer quantization method that influences modern post-training quantization. Even if you do not implement GPTQ, the math is worth understanding.

**"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"** (Lin et al., 2023). Companion to GPTQ from the activation-saliency angle. The "protect the salient weights" idea threads through ggml's I-quant work.

**"SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"** (Xiao et al., 2023). The activation-weight rebalancing idea. Less directly used in ggml's quantizer but a useful baseline.

**The "K-quants" and "I-quants" PRs in `ggml`.** Search the closed PR list for "Q4_K", "IQ2_XXS", and similar. The discussions on those PRs are the closest thing to documentation of the quants' design rationale. Worth reading end to end.

**"BitNet: Scaling 1-bit Transformers for Large Language Models"** (Wang et al., 2023). The case that 1-bit weights, when trained for, can be competitive. Influences the future direction of low-bit ggml work.

**"The Era of 1-bit LLMs"** (Ma et al., 2024). Follow-up work pushing the BitNet direction further with ternary weights. Suggests that quantization-aware training will become increasingly important.

## D.3 Performance and SIMD

**"Roofline: An Insightful Visual Performance Model for Multicore Architectures"** (Williams, Waterman, Patterson, 2009). The roofline model that this book references throughout. A short paper; read it once for the formal statement of compute-bound vs. memory-bound.

**"What Every Programmer Should Know About Memory"** (Drepper, 2007). Long but worth the time. Memory hierarchies, cache lines, prefetching, NUMA — all explained at the level you need for performance work.

**Agner Fog's optimization manuals.** Five PDFs covering x86 microarchitecture, instruction tables, and optimization techniques. The reference for serious x86 SIMD work; `agner.org/optimize`.

**ARM's NEON Intrinsics Reference.** The canonical documentation for NEON. Searchable at `developer.arm.com/architectures/instruction-sets/intrinsics/`.

**"Deep Dive: AVX-512 VNNI on Apple Silicon"** (Maynard Handley, blog series). The reverse-engineering of Apple's AMX. Niche but the only thorough treatment outside Apple.

**`llama.cpp` PRs adding SIMD paths.** Pick any PR titled "Add NEON DotProd kernel for Q4_K" or similar. Reading them shows the actual development pattern of writing, validating, and benchmarking SIMD code.

## D.4 Backends and GPU programming

**"CUDA C++ Programming Guide"** (NVIDIA, current version). The reference. Long; skim the parts you need. The chapters on memory, on streams, and on tensor cores are the most relevant for ggml work.

**"Metal Shading Language Specification"** (Apple). The MSL language reference. Shorter than CUDA's; readable in an afternoon.

**"Vulkan Compute Shaders Tutorial"** (various). A few good tutorials online; pick one that targets your platform. The Khronos group's official Vulkan documentation is comprehensive but dry.

**"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"** (Dao et al., 2022). The original FlashAttention paper. Read for the online-softmax algorithm and the memory analysis. The math is more accessible than you might fear.

**"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"** (Dao, 2023). The improved version that ggml's tuned CUDA kernels target.

**"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"** (Shah et al., 2024). The Hopper-targeted version. Less essential for ggml's mainstream targets but illuminating.

## D.5 Application architecture

**"Efficient Memory Management for Large Language Model Serving with PagedAttention"** (Kwon et al., 2023). The vLLM paper. Read for the PagedAttention design and for the contrast with ggml's approach to KV cache management.

**"S-LoRA: Serving Thousands of Concurrent LoRA Adapters"** (Sheng et al., 2023). Multi-adapter serving at scale. Relevant when you imagine ggml's LoRA support evolving toward higher concurrency.

**"Efficiently Scaling Transformer Inference"** (Pope et al., 2022). Google's detailed analysis of inference scaling. Useful for understanding the dimensions across which inference systems differ.

**"Speculative Decoding"** papers, especially "Fast Inference from Transformers via Speculative Decoding" (Leviathan et al., 2023). The math behind the technique ggml supports.

## D.6 Industry context

**vLLM, SGLang, TensorRT-LLM, MLX documentation.** Reading the user-facing docs of competitors is one of the best ways to understand their design decisions. An afternoon spent reading the vLLM docs makes Chapter 18 considerably more concrete.

**"Software 2.0"** (Andrej Karpathy, 2017). A short blog post about why ML systems are different from traditional software. Relevant for thinking about what changes when "the software" includes multi-gigabyte weight files.

**"The Bitter Lesson"** (Rich Sutton, 2019). One page; read it. Why scaling tends to dominate hand-engineered features in ML. Useful context for the quant-vs-precision trade-off ggml manages.

## D.7 The ggml repository itself

The most useful single document for staying current is the `ggml` and `llama.cpp` repository activity itself.

**Closed PRs.** Filter by author, by file, by date range. Reading recent PRs is the fastest way to understand what is changing now.

**Discussions.** GitHub Discussions on both repos host design conversations that don't fit in issue threads. Some of the most interesting "what should ggml become" conversations live there.

**`docs/`** in `llama.cpp`. The user-facing documentation has grown over time; some pieces (the build guide, the GGUF spec, the server README) are good starting points for specific topics.

**Meet-up videos and conference talks.** Maintainers have given talks at various conferences; recordings are on YouTube. Useful for hearing the rationales explained in the maintainers' own voices.

## D.8 Communities

Reading is one part of staying connected; participating is another.

**The `ggml` and `llama.cpp` GitHub repos.** Star, watch (selectively), subscribe to releases.

**Hacker News.** Frequent threads on ggml and `llama.cpp` releases. The comments are often informed.

**Reddit r/LocalLLaMA.** Community oriented around running open LLMs locally. ggml-based tools dominate the discussion. Quality varies but the signal is good for spotting which models and quants are working in practice.

**Discord servers.** Several active ones around `llama.cpp`, Ollama, LM Studio. Useful for live questions but not searchable; do not use them as a knowledge store.

**The HuggingFace community.** Where many of the GGUF conversions are published. Reading model cards for popular conversions teaches you a lot about which quants are being chosen and why.

## D.9 What is *not* on this list

Several things one might expect that I have left off intentionally.

**Books on PyTorch or TensorFlow.** They teach a different style of work than ggml requires. If you need them, you know.

**General Linux performance books.** Brendan Gregg's books on systems performance are excellent; they are also broader than necessary for ggml-specific work. Read them if you need general performance fluency; for ggml's purposes, this book has covered the relevant subset.

**ML theory textbooks.** ggml runs models; it does not invent them. The theory is in research papers and in textbooks like Goodfellow et al.'s *Deep Learning*. Useful background but not part of the ggml-engineering critical path.

**Generic "AI books for managers" or "AI ethics primers."** Outside the scope. The technical material in this book is what it is; the broader social and operational context lives in other books.

## D.10 A closing note

Reading lists are easy to overcommit to. The list above contains fifty or so items; you do not need to read all of them. The pattern that works:

1. When you encounter something in the ggml source you do not understand, find the one or two items above that are most relevant. Read those.
2. When you are about to make a design decision, read the relevant items first. The decisions you make after reading are usually different from the ones you would make without.
3. When something is new in the project, find or write a short summary that ties it back to the existing literature. Either fits into your reading list or does not; build the list dynamically.

The point is to read with intent. A long list read passively teaches little; a short list read actively teaches a lot. Make the active list.

---

This is the final page of the book. The companion repository contains the running examples, the benchmark harnesses, the reproducer scripts, and updates as the project evolves. The pattern this book has tried to establish — reading principles before code, measuring before optimizing, contributing before forking — is the best preparation for whatever ggml looks like a year from now. The technical details will move; the disciplines will not.
