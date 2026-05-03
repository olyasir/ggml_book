# Chapter 20. The Road Ahead

A book about a fast-moving open-source project has a problem: between the time it is written and the time it is read, the project moves. We have managed that risk by writing against principles rather than versions. The principles change slowly. The kernels, the file paths, the names of operators — they move.

This chapter is about the parts of ggml that are *most* in motion. What is the project working on next? Where is the contributor base pushing? Which features that do not yet exist are likely to exist a year from now? The chapter is a snapshot of an ongoing thing; treat the predictions as informed but unverified, and check the issue tracker for the current state when it matters.

## 20.1 Training: from inference toolkit to general-purpose runtime?

ggml started as an inference library. The static memory plan, the absence of autograd, the operator set tuned for forward passes — all are inference-shaped. But the codebase has been growing training-adjacent features for a couple of years now, and the scope is widening.

The current state, in `ggml-opt`:

- A backward-pass infrastructure that can compute gradients for the existing operators.
- An optimizer abstraction (SGD, AdamW, others).
- Per-tensor parameter flags that mark which tensors should accumulate gradients.
- Support for fine-tuning small models end-to-end on CPU and GPU.

What works today: training small models from scratch (the `mnist` example does this), fine-tuning small LLMs (a few hundred million parameters), training LoRA adapters on top of larger models. What does not work yet: training large models from scratch (no implementation of the optimizer states + activation checkpointing memory tricks that PyTorch provides), distributed training across nodes, mixed-precision training with full fidelity to PyTorch's loss surfaces.

Where this is going: the ggml-opt work is unlikely to produce a competitor to PyTorch for large-scale training. The economics do not favor that — training is not the workload most contributors care about, and PyTorch's lead is entrenched. What is more likely: ggml becomes a comfortable place for *adapter training* (LoRA, QLoRA, control vectors), where the base model is frozen and only small additional parameters are trained. This is the workload that lets users customize a deployed model without leaving the inference stack — quantize once, fine-tune the adapter, deploy the combined model.

The interesting question for the next few years: do quantization-aware training (QAT) flows in ggml-opt produce models that are dramatically better at low bit-widths than post-hoc quantization? BitNet and the ternary-weight research direction suggest the answer is yes. If true, expect ggml to gain QAT support for the formats it serves: a 1.5-bit model, *trained* at 1.5 bits, may genuinely close the quality gap that post-hoc 1.5-bit cannot. That would change the deployment math substantially.

## 20.2 Distributed inference

For a 70B-class model, fitting it on a single machine is hard. Two GPUs help; one GPU plus large host memory works with offloading; one GPU and slow disk works in extremis. But "one host" is a real constraint, and there is a long tail of users who would rather use four cheap machines than one expensive one.

ggml has an RPC backend. The CMake flag is `GGML_RPC=ON`. It runs a small server on each remote machine and turns its compute into a backend that the local scheduler can use. From the user's perspective, the model is split across hosts; from each remote host's perspective, it is just running ggml against tensors that arrived over the network.

Today this works for layer-split parallelism (each node owns a contiguous range of layers). Tensor-parallel split (each node owns a slice of every layer's weights, with all-gathers per step) is theoretically possible but performance-sensitive to network latency in a way the layer split is not. Distributed inference is not yet a polished story, but the bones are there.

Where it goes: better pipeline parallelism, smarter scheduling that considers network bandwidth, potentially first-class tensor parallelism with the matmul kernels aware of the network. There is an open question about whether ggml wants to compete with vLLM and TensorRT-LLM in this space; the realistic answer is "no, but it wants to be usable for hobbyists and small deployments," which is a smaller target.

## 20.3 Sparse and Mixture-of-Experts models

Mixture-of-Experts (MoE) models, like Mixtral and DeepSeek-V2, route each token to a small subset of expert FFNs. The active parameters per forward pass are a fraction of the total parameter count — a 8x7B Mixtral has 47B parameters but activates only 13B per token.

ggml supports MoE today. The relevant ops (`ggml_mul_mat_id`, the experts dispatch) are in place; `llama.cpp` includes MoE-aware graph builders for Mixtral, DeepSeek, Qwen MoE variants, Phi-MoE.

The interesting tension: MoE inference is naturally batch-friendly (different tokens may activate different experts; batching makes the per-expert compute denser), and ggml is not. Today's MoE inference in ggml works at batch size 1, with decent but not optimal expert routing. Better batched MoE inference would require deeper changes to the scheduler. Whether this happens depends on whether the user base demands it.

Sparse models (in the structured-sparsity sense — pruned weights, low-rank approximations) are in a similar state. Some open-weight models with structured sparsity exist; ggml runs them but does not specially exploit the sparsity in its kernels. Production-quality sparse-aware kernels are a research direction more than a near-term certainty.

## 20.4 New number formats

The format landscape for inference is shifting. A short tour of the formats currently arriving on hardware and what each means for ggml.

**FP8** comes in two variants: E4M3 (4 exponent bits, 3 mantissa bits) for activations and E5M2 (5 exp, 2 mant) for gradients. NVIDIA's H100 has hardware support; AMD's MI300 too. ggml has experimental fp8 support; the interesting question is whether fp8 weights become standard for inference (offering near-fp16 quality at half the size, faster per matmul thanks to native hardware) or whether 4-bit quants like Q4_K continue to dominate (smaller and bandwidth-better, at slightly more quality cost).

**MXFP4 and NVFP4** are NVIDIA's micro-scaled 4-bit formats: 4-bit elements with shared per-block exponents. NVIDIA's Blackwell-generation hardware has native support. The ggml equivalent is `Q4_K`, which is a per-block-scaled 4-bit format with hierarchical scales — structurally similar but with a custom layout. Whether ggml adopts MXFP4 directly or continues with K-quants depends on how much the hardware-native format wins on Blackwell-class chips.

**bf16** is increasingly the activation format of choice on TPUs and modern x86. ggml has bf16 support in the backend abstraction; some kernels handle it natively, others convert to fp16 for compute. Expect this to become more uniform as bf16-capable hardware spreads.

**Microscaling formats** more generally — the OCP Microscaling Formats spec (MXFP8, MXFP6, MXFP4, MXINT8) — are a shared industry direction. Each combines a small-precision element with a small-block shared scale. ggml's K-quants are a sibling of this idea; the family-level adoption decision is still in motion.

**Posit numbers** were briefly fashionable a few years ago. They have not become production-relevant. ggml does not support them.

The pattern: hardware vendors are pushing for narrower numeric formats with hardware-accelerated dot products. ggml has its own custom format family (the K-quants and I-quants) that captured most of this design space ahead of the hardware. The question for the next few years is whether to converge on the industry-standard formats (gaining hardware acceleration, losing the calibration sophistication) or to keep custom formats (gaining quality, losing some hardware support).

## 20.5 The compiler question

The biggest open architectural question for ggml: will it stay handwritten, or will it grow a graph-level compiler?

The case for handwritten kernels: the maintainers know the hardware, the kernels are tight, the code is readable, the porting model (one operator at a time per backend) is contributor-friendly. Hand-written code can outperform compiled code on the specific shapes inference cares about. The current state of the art on most hardware backs this up.

The case for a compiler: shapes change. Every new model architecture brings slight variations; every new hardware brings new instructions and tile sizes. A compiler can adapt; handwritten kernels need someone to write them. As ggml adds backends and architectures, the matrix of "ops × backends × dtypes" grows quadratically. At some point, the manual approach hits a wall.

Two near-term directions are visible:

**Code generation for kernels.** Some backends (CUDA, Metal) already generate per-quant kernel instantiations from templates. This is a small step toward a compiler — the templates are written by hand, but the instantiations are generated. Expand this and you have a domain-specific compiler producing the kernels you would have hand-written.

**Pattern-fusion as a phase.** A compiler-style pass that recognizes graph patterns ("a `mul_mat` followed by a `add` followed by a `silu`") and replaces them with fused ops. ggml has manual fusion (Chapter 14) but no pass that does it automatically. This is an obvious next step that has been discussed.

What is *not* coming any time soon: a full ML compiler stack like XLA or TVM in ggml. The maintainers' philosophy values predictability, debuggability, and contributor velocity over compiler-level optimization. A future where ggml has a compiler is plausible; a future where ggml *replaces* its handwritten kernels with compiled ones is not.

## 20.6 Hardware and accelerators

The next two years will bring hardware that ggml does not yet target well:

**Apple's next chips.** M4 and beyond have new compute paths that are not yet fully exploited. Apple's Neural Engine remains opaque and inaccessible to ggml; the AMX coprocessor is partially exploited via Accelerate. Whether ggml can directly target the ANE depends on Apple's willingness to open its programming model — which they have not done historically.

**NVIDIA Blackwell and successors.** Native fp4 support, larger TMA buffers, bigger tensor cores. ggml's CUDA backend is keeping up; the question is the lag.

**AMD MI300 and beyond.** Increasingly competitive with NVIDIA on raw FLOPs. ROCm software ecosystem is improving; ggml's HIP backend tracks.

**Intel Gaudi.** Habana's Gaudi 2 and 3 are aimed at LLM inference. ggml does not target them today; whether it will is a function of Intel investing the engineering.

**Qualcomm Hexagon.** The NPU on Snapdragon mobile chips. Some ggml work has happened here via OpenCL; native Hexagon support has been discussed.

**Google TPU.** ggml does not target TPUs and is unlikely to. JAX/XLA is the canonical TPU runtime.

**RISC-V V-extension and SME.** Variable-length vector ISAs that ggml has growing support for. As RISC-V chips with respectable vector throughput ship in volume (a few years out), ggml's RVV path becomes more important.

**Neuromorphic and analog accelerators.** Far horizon. ggml is unlikely to be the first runtime on any of them.

The pattern: ggml is already on most of the relevant hardware. The future work is depth, not breadth — better kernels for hardware where ggml's path is currently the slow one.

## 20.7 The community and the social contract

A technical book usually ends with code. This one ends with people, because ggml is, by every measure that matters, a community-driven project. Understanding how the community works is part of understanding the project's trajectory.

**The maintainers.** A small core of developers — Georgi Gerganov foremost, plus a rotating cohort of others — review and merge most PRs. They do not have full-time funding; some have day jobs in adjacent companies, some are independent. Their attention is the rate-limiting resource.

**The contributors.** Hundreds of people have committed code. The most active dozen do most of the work. The long tail provides per-architecture ports, per-quant tuning, and an enormous number of bug reports.

**The reviewers' priorities.** From watching PRs: correctness first, performance second, readability third, code style fourth. A PR that breaks existing tests or produces wrong output will not merge regardless of how clever it is. A PR with subtle perf regressions will be asked to demonstrate net-positive effect on representative workloads. A PR with a thoughtful design but messy code will be asked to clean up.

**How to contribute well:** read the issue tracker for a few weeks before opening a PR; pick a small, scoped change; include benchmarks; respond promptly to review feedback; do not be defensive about changes the maintainers ask for. The cohort has a high signal-to-noise ratio in part because the maintainers are firm about what gets merged.

**How not to:** large PRs combining several unrelated changes, PRs without tests, PRs that benchmark only synthetic workloads, PRs that break a backend the contributor doesn't have hardware for, PRs that re-litigate previous design decisions.

**The funding situation.** ggml has some commercial sponsorship (a recent independent company has been formed around it) but most of the work is volunteer. The model has held up; whether it will hold at the scale the project has reached is an open question. Watch for a shift in development model — more full-time maintainers, more corporate involvement, possibly a foundation — over the next few years.

## 20.8 Where to contribute

If you have read this book end to end, you are well-positioned to contribute. Several places where help is consistently needed:

**Documentation.** Especially developer-facing docs explaining the abstractions. The ggml repository's user-facing docs are reasonable; the *developer* docs (how to add a backend, how to write a new op) are largely tribal knowledge. Writing them up is genuinely useful and a low-bar way to start.

**Testing.** The test suite is good but has gaps, especially around edge cases (empty tensors, very small or very large shapes, unusual dtype combinations). Writing tests against existing functionality is a useful contribution and surfaces bugs.

**Backend gaps.** Each non-CUDA backend has a list of unsupported ops (or imperfectly-supported ones). The Vulkan backend is the most actively-needing-help today; SYCL and HIP are also gappy in places.

**Architecture support.** New model architectures arrive constantly. Each needs a converter update, an architecture entry, and a graph builder. This is high-value, high-visibility work that can be done by someone with moderate experience.

**Quantization research.** New quants (especially I-quant family extensions and codebook designs) are an open research area. If you have ideas, the maintainers are receptive but expect rigorous evaluation.

**Performance work on edge hardware.** Mobile, embedded, RISC-V — these are receiving less love than the datacenter backends, and small contributions here disproportionately help users on resource-constrained devices.

**Multimodal.** The vision and audio support is growing fast and could use more contributors. Adding a new vision-language model or improving the projector pipeline is a meaningful contribution.

The pattern: the project is maintained well; the help that is needed is breadth, not depth. A new contributor can land a meaningful PR within their first month.

## 20.9 Closing

Six and a half years from now, when an updated edition of this book is written, much of what we have covered will have shifted. The K-quants may be replaced by something better. The CUDA backend may have been rewritten around a different API. New backends will have arrived; old ones will have been deprecated. `llama.cpp` may not be the largest application; whatever has displaced it will be.

What will not have changed: the design principles. A small library, in C, with a static graph, aggressive quantization, and broad hardware support, distributed by a community that values portability over peak datacenter throughput. Those principles produced ggml. They will produce its successor too, if a successor is needed. They are also, when you look at the broader inference landscape, *uncommon*: most ML frameworks make different trade-offs. ggml's bet — that the trade-offs it made are valuable enough to deserve a coherent runtime — has paid off so far. Whether it continues to is something you will watch over the years you use the library.

We have, in twenty chapters, walked from the smallest abstractions (a tensor, a context, a bump allocator) to the largest considerations (where the library sits in the industry, where it is going). Along the way you have written code: a tiny MLP, a GGUF reader, a quantization type, several SIMD kernels. You have profiled real inference, benchmarked it honestly, deployed it carefully. The accumulated knowledge is enough to read the codebase, to contribute changes, to reason about deployments, to choose intelligently among alternatives.

That is the goal. The library is a tool; this book is a tool for using the tool. The work that matters is what you do with both of them after the book is closed.

---

## Sidebars

> **Note: predictions are not certainties.**
>
> This chapter has named several "where this is likely going" directions. Predictions in technical fields are often wrong. The compiler-vs-handwritten question may resolve in either direction; the new number formats may land or be skipped; the training-in-ggml direction may flourish or stall. What is offered here is informed reading, not prophecy. Treat it as such.

> **Tip: stay current via the GitHub Releases page.**
>
> The single most efficient way to stay current with ggml and `llama.cpp` is to subscribe to the GitHub Releases atom feed for both repositories. Each tagged release ships with a short summary of changes — new quants, new architectures, performance improvements, breaking changes. Reading these as they ship keeps you ahead of the changes; not reading them produces "wait, when did that happen" surprises.

> **Going Deeper: contributing as a learning strategy.**
>
> The single best way to deepen your understanding of any codebase is to contribute a non-trivial change to it. The maintainer's review feedback teaches you the codebase's conventions in a way no book can. If you finish this book and want to go further, pick a small but real issue (a bug, a missing op on a backend, a documentation gap) and submit a fix. The review will teach you more than another chapter would.

---

## Exercises

1. **Read three open issues.** Pick three open issues from the ggml or `llama.cpp` issue tracker, ideally ones that look like feature work rather than bug reports. Read each in full. For each, write down what you would do if you were assigned it. The exercise builds judgment about scope and priority.

2. **Track a feature.** Pick one feature mentioned in this chapter (training, distributed, MoE, FP8, etc.). Find the corresponding issues and PRs. Build a one-page timeline of how the feature has evolved over the last twelve months, with dates and links. The exercise is in following an open-source process from the outside.

3. **Predict and verify.** Make three predictions about ggml's evolution over the next twelve months. Write them down with dates. Twelve months later, check. The discipline of explicit prediction sharpens your reading of where projects are going.

4. **Contribute something.** Pick the smallest possible useful contribution — a documentation fix, a typo, a missing test case, a clarifying comment. Submit a PR. Whether it merges is less important than the experience of going through the loop.

5. **Reflect.** You have, by reaching this point, read a textbook-length treatment of a substantial open-source project. Write one page on what you understand now that you didn't before. Save it. Re-read in six months. The act of self-assessment fixes knowledge in a way passive reading does not.
