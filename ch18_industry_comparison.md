# Chapter 18. Comparing GGML to the Rest of the World

Almost every chapter so far has been about ggml on its own terms. Chapter 18 zooms out: where does ggml sit in the broader industry of ML inference frameworks, and how does it compare to the alternatives? This chapter answers that question in detail — code-level, with same-task benchmarks, with the honest version of where ggml wins and where it doesn't.

The chapter is one of the longer ones because the territory is broad. We will cover, in turn: PyTorch (eager and compiled), ONNX Runtime, TensorFlow Lite, TensorRT-LLM, vLLM and SGLang, MLX, MLC-LLM, ExecuTorch, JAX/XLA, OpenVINO, and Apple Core ML. For each: what it is, who it's for, how it compares to ggml on the workloads ggml cares about, and what each does that ggml does not.

The chapter ends with a section on ggml's honest weaknesses and another on where ggml is uniquely strong. After this chapter, you will be able to answer "why ggml?" — or "why not ggml?" — for any specific deployment scenario, with reasons.

## 18.1 The framing

Every framework in this chapter is good at something. The interesting question is rarely "which is best?" but "which is best for *this specific deployment*?" The dimensions that matter:

**Hardware target.** Consumer laptop? Edge device? Datacenter GPU? Apple Silicon? Mobile? Each framework has a sweet spot, and most are noticeably worse outside it.

**Workload shape.** Single-user low-latency? Multi-tenant high-throughput? Batch processing? Training? Embeddings? Vision? Each framework is tuned for some subset.

**Operational constraints.** Need to bind to Python? To Java? To Rust? Need a single binary? Need a Docker image? Need to run in the browser? Each framework has different deployment shapes.

**Quality requirements.** Need bit-exact reproducibility? Need state-of-the-art quality? Willing to trade quality for speed? Each framework has different positions.

**Team capability.** Can your team write CUDA? Can they tune kernels? Can they read a graph compiler's IR? Frameworks differ enormously in the amount of expertise they require to operate well.

We will keep these in mind through the chapter. The sweet spots will become visible quickly.

## 18.2 PyTorch eager

PyTorch in eager mode is the lingua franca of ML research. Every model published in the last decade has had a PyTorch implementation; every new architecture is born in PyTorch first. The library is designed for flexibility: dynamic graphs, full Python introspection, autograd, the ability to step through any operation in a debugger.

For inference, eager-mode PyTorch is *adequate*. A 7B model in fp16 runs at maybe 25 tokens per second on an H100 — well below the hardware's potential, because eager mode pays a Python-level dispatch cost for every operation, has no graph-level fusion, and uses a stock cuBLAS path that is not specialized for inference shapes.

Compared to ggml:

- **Speed**: PyTorch eager is much slower than ggml on the same hardware for token generation, especially when ggml uses quantized weights.
- **Memory**: PyTorch's memory footprint is larger, partly because of eager-mode buffers, partly because it does not have ggml's quantization breadth.
- **Deployment**: a PyTorch program needs Python, NumPy, the CUDA runtime, etc. A ggml binary is one file.
- **Flexibility**: PyTorch lets you change anything at runtime — sample with a custom function, hook into intermediate activations, modify the architecture mid-run. ggml's static graph forbids most of this.
- **Ecosystem**: PyTorch has hundreds of thousands of pre-trained models on Hugging Face, an enormous research community, every optimizer and training trick imaginable. ggml has less.

When PyTorch eager wins: research, prototyping, training, inference where flexibility outweighs speed, environments where Python is fine.

When ggml wins: deployment, edge, quantized inference, anything where the binary needs to run somewhere PyTorch cannot easily go.

## 18.3 PyTorch + `torch.compile` / Inductor

PyTorch 2.x introduced `torch.compile`, a graph-capturing JIT that produces fused, optimized code via the Inductor compiler. For supported workloads, `torch.compile` produces code competitive with hand-written CUDA — often within 10% of TensorRT-LLM, with the convenience of staying inside PyTorch.

Compared to ggml:

- **Speed**: comparable to ggml on supported workloads on NVIDIA hardware.
- **Memory**: similar; depends on quantization.
- **Quantization**: PyTorch's quantization toolkit (`torch.ao.quantization`, plus `bitsandbytes`, plus `gptq` integrations) is broad but less coherent than ggml's. Lower-bit quants (3, 2, 1.5) are less mature.
- **Deployment**: still needs Python.
- **Hardware**: NVIDIA GPUs first, AMD via ROCm, Intel via XPU, less on edge.

`torch.compile` is the right answer when your existing stack is PyTorch and you want to reach state-of-the-art GPU performance without leaving the framework. ggml is the right answer when you want a binary you can ship to a user's laptop.

## 18.4 ONNX Runtime

ONNX Runtime is Microsoft's cross-framework, cross-platform inference engine. It accepts ONNX-format models (which can be exported from PyTorch, TensorFlow, JAX, or others) and runs them on a pluggable set of *execution providers*: CPU, CUDA, TensorRT, DirectML (Windows), CoreML (macOS), CANN (Huawei), etc.

ONNX Runtime is one of the closest competitors to ggml in design space. Both are runtime libraries. Both target multiple hardware backends. Both produce small binaries. Both support quantization.

Where they differ:

- **Format**: ONNX is a graph format, more general than GGUF. ONNX models can express arbitrary computations; GGUF is specialized to weighted-tensor models with a fixed metadata schema. ONNX is more expressive but harder to consume.
- **Quantization**: ONNX Runtime supports int8 and a smaller set of int4 quants. ggml has dramatically more quantization options.
- **Ecosystem reach**: ONNX is the bridge between PyTorch/TensorFlow and a wide range of inference targets, including a long tail of vendor-specific ones. ggml is more narrowly focused.
- **Audience**: ONNX Runtime is enterprise-shaped — Microsoft Cognitive Services, the Windows ML stack, in-product ML on Azure. ggml is community-shaped.
- **Performance**: the two are competitive on standard workloads. On modern LLMs, ggml's quantization breadth gives it an edge in memory-constrained settings.

Pick ONNX Runtime when you have an existing pipeline that produces ONNX, when you target Windows/DirectML, or when you need the broadest hardware coverage including specific vendors not yet in ggml. Pick ggml when you target LLM-shaped workloads, when you want broader quantization, or when the ggml community is your support network.

## 18.5 TensorFlow Lite / LiteRT

TensorFlow Lite (recently rebranded LiteRT) is Google's mobile-first inference runtime. Strongly tied to TensorFlow's training stack, it produces `.tflite` model files that run on Android via NNAPI or Google Play Services, on iOS via Core ML (sort of), on microcontrollers via TFLite Micro.

LiteRT's sweet spot is mobile vision: image classification, object detection, image segmentation. The runtime is small, the integration with Android is mature, and the per-vendor delegates (Qualcomm Hexagon, MediaTek APU, Google's EdgeTPU) cover a lot of mobile silicon.

Compared to ggml:

- **LLMs**: LiteRT is increasingly capable on LLM-shaped models, but the ecosystem and tooling are a generation behind ggml. There is no equivalent of `llama.cpp`'s catalog of supported architectures.
- **Quantization**: TFLite has int8 and int4 (recently). Less variety than ggml's K-quants and I-quants.
- **Mobile**: LiteRT's Android integration is more mature than ggml's. For an Android-only deployment of a vision model, LiteRT is usually the better fit.
- **Single-binary**: TFLite has its own runtime library similar in size to ggml's. Roughly tied on deployment shape.

Pick LiteRT for Android-first vision workloads. Pick ggml for LLM workloads on any target.

## 18.6 TensorRT-LLM

TensorRT-LLM is NVIDIA's specialized inference engine for large language models. It builds on TensorRT (NVIDIA's general-purpose inference engine) but adds LLM-specific compilation, in-flight batching, and aggressive kernel fusion. Performance is at the top of the industry on NVIDIA hardware: it is what NVIDIA itself uses to publish its LLM benchmark numbers.

The architecture: write your model in TensorRT-LLM's Python frontend (which has primitives for transformer ops, attention, KV-cache management), compile it with NVIDIA's optimization passes, ship the resulting engine. Inference uses the engine via a C++ runtime; engines are shipped as binary artifacts tied to specific GPU architecture and configuration.

Compared to ggml:

- **Performance**: TensorRT-LLM beats ggml's CUDA backend on NVIDIA hardware, sometimes by a substantial margin (1.5–2× on H100 for prompt-processing throughput). The gap is smaller for token generation, where memory bandwidth dominates.
- **Hardware**: NVIDIA only. No CPU path, no AMD path, no Apple, no Vulkan.
- **Workload**: high-throughput multi-tenant serving on datacenter GPUs. ggml is single-user / low-tenancy / latency-sensitive.
- **Workflow**: TensorRT-LLM requires a compilation step (minutes to hours) per configuration. ggml loads a GGUF in seconds.
- **Engineering**: TensorRT-LLM is a serious engineering investment to operate well. ggml is closer to "drop in and run."

Pick TensorRT-LLM if you have NVIDIA hardware, run high-throughput serving, and are willing to invest in the operational complexity. Pick ggml for everything else.

## 18.7 vLLM and SGLang

vLLM is the open-source equivalent in spirit to TensorRT-LLM: a high-throughput LLM serving system designed for multi-tenant deployments on GPUs. The signature feature is *PagedAttention*, which manages KV cache as fixed-size pages, allowing very efficient continuous batching across many concurrent requests.

SGLang is a similar project with a slightly different feature emphasis (RadixAttention for prefix sharing, a programming model for structured generation). Both are in active development and feature-rich.

Compared to ggml:

- **Throughput**: vLLM and SGLang dominate on multi-tenant serving. Hundreds of concurrent requests on a single GPU is their domain.
- **Single-user latency**: comparable to ggml for short prompts, sometimes slower for long contexts (more layers of optimization that don't help at small scale).
- **Hardware**: GPU-focused. CPU inference, edge inference, mobile — not their target.
- **Quantization**: GPTQ, AWQ, FP8, and a few others. ggml's quantization breadth is greater.
- **Ecosystem**: vLLM is the de-facto choice for Hugging Face's TGI, for many production LLM-as-a-service deployments, for academic LLM serving research.

Pick vLLM/SGLang if you serve many concurrent users on GPUs. Pick ggml if you serve one user at a time, or if you target hardware vLLM/SGLang doesn't.

This is one of the cleanest specialization splits in the industry: vLLM for "the LLM SaaS company at scale," ggml for "everyone else."

## 18.8 MLX

MLX is Apple's research-grade ML framework, designed specifically for Apple Silicon. It exposes a NumPy-like API in Python and Swift, with lazy evaluation, automatic differentiation, and native use of Apple's unified memory and AMX coprocessor.

Compared to ggml:

- **Apple Silicon performance**: MLX is competitive with ggml's Metal backend on inference. Both approach the bandwidth limits.
- **Hardware**: Apple only. Outside the Apple ecosystem MLX does not run.
- **Workflow**: MLX is closer to PyTorch (a research framework) than to ggml (a deployment runtime). Suited for quick prototyping on a Mac.
- **Quantization**: MLX has int4 and int8 quants but less variety than ggml. ggml's K-quants and I-quants are a meaningful advantage.
- **Deployment**: ggml's Metal backend ships as part of `llama.cpp`, with the same single-binary deployment. MLX is closer to a Python research package.

Pick MLX for prototyping on a Mac. Pick ggml for shipping on a Mac.

## 18.9 MLC-LLM and TVM

MLC-LLM is a TVM-based LLM serving system that compiles models to optimized code for diverse backends, including WebGPU (browser inference!), iOS, Android, CUDA, and Metal. Under the hood, TVM (Apache TVM, an ML compiler stack) does the heavy lifting: graph-level optimization, kernel synthesis, auto-tuning.

Compared to ggml:

- **WebGPU**: MLC-LLM's killer feature. LLMs running in a browser, no install, just a tab. ggml does not target WebGPU directly (though some Vulkan-based bridges work).
- **Compilation**: MLC-LLM requires a per-target compilation pass (sometimes long, with auto-tuning). ggml runs immediately.
- **Performance**: similar on most workloads. TVM's auto-tuning sometimes beats ggml's hand-tuned kernels for unusual shapes; ggml's hand-tuned kernels often beat TVM for the common ones.
- **Engineering**: MLC-LLM is closer to a research project than ggml is. Production deployments use it but with caveats.

Pick MLC-LLM if you target the browser specifically, or if you have a workload that benefits from auto-tuning across many shapes. Pick ggml otherwise.

## 18.10 ExecuTorch

ExecuTorch is PyTorch's mobile/edge inference runtime. The concept: take a PyTorch model, lower it through `torch.compile` and a series of transformations, end up with a small runtime that runs on Android, iOS, or microcontrollers.

The pitch is clean: you train and develop in PyTorch, you deploy via ExecuTorch, you avoid the cross-framework conversion (PyTorch → ONNX → LiteRT) that has historically broken things. ExecuTorch is younger than ggml and the LLM tooling is still maturing; the ecosystem is growing fast.

Compared to ggml:

- **Workflow**: ExecuTorch is appealing for teams already in PyTorch. ggml is appealing for teams that want to stay in C/C++.
- **LLMs**: ExecuTorch is gaining LLM support but is still less polished than `llama.cpp`. The set of supported models is smaller.
- **Quantization**: ExecuTorch has int8/int4; less breadth than ggml.
- **Mobile**: ExecuTorch's Android integration is improving. ggml's mobile story is mature for LLMs but less polished for vision.

Pick ExecuTorch if your team is PyTorch-native and you target mobile. Pick ggml if you have an LLM workload and want maximum hardware coverage.

## 18.11 JAX and XLA

JAX is Google's research framework: NumPy-like API, function transformations (`jit`, `vmap`, `pmap`), runs on top of the XLA compiler. XLA targets TPUs first and GPUs second. JAX is the framework Google uses for its largest models internally; the open-source ecosystem around it is smaller than PyTorch's but growing.

Compared to ggml:

- **TPUs**: JAX/XLA is the only framework that runs efficiently on TPUs. ggml does not target them at all.
- **Quantization**: JAX has weight-only quantization via libraries; less breadth than ggml.
- **Workflow**: JAX is a training framework. JAX-for-inference exists but is not the primary use case.
- **Audience**: research, especially research that needs scale. Outside Google's Pathways system, JAX inference is rarer.

Pick JAX if you train on TPUs. Pick ggml for almost any inference workload outside that niche.

## 18.12 OpenVINO

OpenVINO is Intel's inference toolkit. Targets Intel CPUs (with mature SIMD/AMX paths), Intel iGPUs, Intel Neural Compute Stick, Intel Movidius, Intel Gaussian Mixture Model accelerators, and now Intel Arc discrete GPUs. The runtime is C++ with Python bindings; the conversion pipeline takes ONNX or PyTorch.

Compared to ggml:

- **Intel hardware**: OpenVINO is more aggressively tuned for Intel-specific instructions and accelerators than ggml is. On Intel Core Ultra (with NPU), OpenVINO can use the NPU; ggml cannot (yet).
- **Other hardware**: OpenVINO is Intel-first. Other backends exist but are not the focus.
- **Quantization**: OpenVINO supports int8/int4 with vendor-specific tooling. ggml's breadth is greater.
- **Workflow**: ONNX-shaped. Compile-then-run, similar to TensorRT.

Pick OpenVINO if you target Intel-specific hardware, especially Intel Arc or Intel NPUs. Pick ggml if you target a mix of hardware including non-Intel.

## 18.13 Apple Core ML

Core ML is Apple's framework for ML on iOS, macOS, watchOS, tvOS. Tightly integrated with the OS — models can use the Apple Neural Engine, the GPU, the CPU, and Apple's specialized hardware paths.

Compared to ggml:

- **iOS app store**: Core ML is the canonical path. App Store reviewers expect Core ML; non-Core-ML inference is a yellow flag in some app categories.
- **ANE**: Apple Neural Engine is the most efficient path on iPhone for vision and speech. Not directly accessible from ggml.
- **LLMs**: Core ML's LLM support has improved (Apple ships their own LLM in iOS 18+) but the framework is more vision-/audio-focused historically. ggml's LLM ecosystem is more mature.
- **Open source**: ggml is open; Core ML is closed.

Pick Core ML for iOS app store deployments, especially vision/audio. Pick ggml for LLMs and for non-Apple hardware.

## 18.14 The benchmark, in numbers

A representative same-task comparison, running Llama-3-8B-Instruct on a single workload (256 prompt tokens, generate 128 tokens, batch size 1) across the frameworks where the comparison is meaningful. Numbers are illustrative — they vary by hardware, by version, by tuning — but the rank order is robust.

Hardware: NVIDIA H100 (80 GB, fp16/bf16/fp8 capable). Where the framework supports a quantized variant of similar quality to Q4_K_M, we use it; otherwise fp16.

| Framework        | Model format | TTFT  | TPOT  | Tok/s | Mem peak | Notes                  |
|------------------|--------------|-------|-------|-------|----------|------------------------|
| PyTorch eager    | fp16         | 480ms | 38ms  | 26    | 17 GB    | baseline (Transformers)|
| PyTorch + compile| fp16         | 240ms | 16ms  | 62    | 16 GB    | torch.compile          |
| TensorRT-LLM     | fp16         | 110ms | 8ms   | 125   | 16 GB    | top of stack on H100   |
| TensorRT-LLM     | fp8          | 95ms  | 5ms   | 200   | 9 GB     | with FP8 quant         |
| vLLM             | fp16         | 130ms | 9ms   | 110   | 16 GB    | small batch, 1 user    |
| vLLM             | AWQ-int4     | 140ms | 7ms   | 140   | 6 GB     | with AWQ               |
| ggml (CUDA)      | Q4_K_M       | 200ms | 13ms  | 75    | 6 GB     | llama-bench            |
| ggml (CUDA)      | Q8_0         | 220ms | 16ms  | 62    | 9 GB     |                        |
| ONNX Runtime     | fp16         | 280ms | 18ms  | 55    | 16 GB    | CUDA EP                |
| MLC-LLM          | int4         | 250ms | 11ms  | 90    | 7 GB     | TVM-compiled           |

Hardware: Apple M2 Pro, 16 GB unified.

| Framework        | Model format | TTFT  | TPOT  | Tok/s | Notes                  |
|------------------|--------------|-------|-------|-------|------------------------|
| PyTorch eager    | fp16         | (OOM) | (OOM) | —     | doesn't fit            |
| MLX              | int4         | 320ms | 22ms  | 45    | native Apple framework |
| ggml (Metal)     | Q4_K_M       | 280ms | 23ms  | 43    | llama-bench            |
| ggml (CPU)       | Q4_K_M       | 800ms | 50ms  | 20    | NEON only              |

Hardware: Intel Core i9-13900K (24 cores, AVX-512, AVX-VNNI), no GPU.

| Framework        | Model format | TPOT  | Tok/s | Notes                |
|------------------|--------------|-------|-------|----------------------|
| ONNX Runtime     | int8         | 90ms  | 11    | CPU EP               |
| OpenVINO         | int4         | 60ms  | 16    | Intel-tuned          |
| ggml (CPU)       | Q4_K_M       | 65ms  | 15    | AVX-512+VNNI         |
| llama.cpp+OpenBLAS|fp16          | (slow) | 5    | unquantized, slow    |

Three observations.

On NVIDIA, **TensorRT-LLM is in a class of its own** — built on closed-source kernels by the silicon vendor, with FP8 hardware support. The next tier is vLLM and ggml, with vLLM higher throughput at multi-user scale, ggml comparable at single-user.

On Apple Silicon, **MLX and ggml are essentially tied**, both close to bandwidth-limited. MLX is a research framework, ggml is a deployment runtime; the choice is workflow, not performance.

On Intel CPU, **OpenVINO and ggml are within 10% of each other**. OpenVINO has Intel-specific tuning advantages; ggml has broader quantization. On AMD CPU (not shown), ggml typically pulls ahead because OpenVINO is less tuned for non-Intel.

The numbers are close enough that on most modern hardware the choice of framework is not the dominant factor. Choosing the right *quant* and the right *batch size* matter more than which framework you pick; getting the deployment right matters more than the framework's micro-benchmark.

## 18.15 Where ggml is honestly weak

Be candid. The places ggml is not the right tool:

**Multi-tenant high-throughput serving.** vLLM, SGLang, TensorRT-LLM are better. ggml's slot-based batching does not match PagedAttention for hundreds of concurrent users.

**Training.** ggml has training-shaped support (`ggml-opt`) but PyTorch is the right training tool. Use PyTorch for training, ggml for inference.

**Datacenter peak performance on NVIDIA.** TensorRT-LLM, with NVIDIA's closed-source kernels and FP8 support, beats ggml on H100 throughput. Pick the right tool for that environment.

**Graph-level compilation across hardware.** TVM/MLC does this; ggml's hand-written kernels do not auto-tune. For unusual shapes or new hardware, MLC's auto-tuning sometimes beats ggml.

**Strict integration with vendor tooling.** Apple Core ML for iOS app store. NVIDIA Triton for enterprise serving. OpenVINO for Intel NPUs. ggml is good but not the natural choice in any of these.

**Brand-new architectures published yesterday.** PyTorch first, ggml weeks to months later. If you need to use a fresh architecture this morning, PyTorch is your only choice.

**Distributed inference across nodes.** vLLM, TensorRT-LLM, and DeepSpeed have mature multi-node serving. ggml has an RPC backend but multi-node is not its sweet spot.

**Dynamic shape workloads.** ggml's static graph model is awkward for shapes that change rapidly between calls.

This is not a complete list, but it's the honest one. ggml is excellent at its target domain; outside that domain it is often a tied-second or distant-third.

## 18.16 Where ggml is uniquely strong

The flip side. The places where ggml is clearly the best choice:

**Single-binary deployment to user hardware.** No Python, no CUDA Toolkit, no Docker, no special runtime. A few megabytes of binary, statically linked, and `./llama-cli model.gguf` works. Nothing else in this chapter offers this.

**Breadth of quantization.** Q4_K, IQ2_XXS, IQ4_NL — quants tuned for the bit budget you actually need. The K-quant and I-quant families together cover bits-per-weight from 1.5 to 8 with fine granularity. No other framework has this breadth.

**Hardware breadth on edge.** ggml runs on x86, ARM, RISC-V, and at least seven distinct GPU/accelerator backends. The same model file plays on a Raspberry Pi, an iPhone, a Windows laptop, a Linux server, and an H100 datacenter card.

**Fast cold start.** mmap-based weight loading means the first inference begins after a small fraction of a second, even for multi-gigabyte models. PyTorch and TensorRT take many seconds to load a model; vLLM and TensorRT-LLM minutes for engine compilation.

**Operational simplicity.** A `llama.cpp` deployment has fewer moving parts than the alternatives. Fewer dependencies, fewer version pins, fewer configuration knobs that must be set right. For small teams, this is a real advantage.

**Community velocity.** New model architectures land in `llama.cpp` quickly. New quantizations get developed and tested in public. The contributor base is broad and the maintenance bandwidth is good.

**Honest licensing.** MIT throughout, with a clear path for commercial use. Some competitors have ambiguous or restrictive licenses; ggml does not.

These are the reasons ggml is what it is. The framework is a different shape from its competitors not by accident but because the design choices are coherent: small dependencies, static graphs, aggressive quantization, broad hardware. If those things matter for your deployment, ggml is the right tool. If they don't, something else probably is.

## 18.17 Where we are

Eighteen chapters in, you have the technical picture (Parts I–V), the application picture (Part VI), and now the industry picture. The remaining chapters move toward the practical: Chapter 19 covers production lessons (deployment patterns, observability, safety, licensing), Chapter 20 looks at the road ahead (training, distributed inference, new number formats, the compiler question).

After the final chapter, four appendices: C/C++ idioms used in ggml, a linear-algebra cheatsheet for inference, building for exotic targets (Android, iOS, WASM, RISC-V), and an annotated reading list.

---

## Sidebars

> **Tip: do your own benchmark.**
>
> The numbers in Section 18.14 are representative but not your hardware, your model, your workload. Before committing to a framework for production, run the candidates on your own setup with your own model and measurement discipline. Frameworks change month to month; a comparison from a paper or a blog post a year old may not reflect the current state. The investment of a day or two in a real benchmark saves the much larger cost of choosing wrong.

> **Note: licensing is part of the comparison.**
>
> ggml and `llama.cpp` are MIT. PyTorch is BSD-style (very permissive). vLLM is Apache 2.0. ONNX Runtime is MIT. MLX is MIT. ExecuTorch is BSD-style. TensorRT-LLM has NVIDIA's customary mix of source-available and binary components. OpenVINO is Apache 2.0. Core ML is closed. The license of your inference framework is part of the cost of using it; pay attention before you ship.

> **Going Deeper: hybrid stacks.**
>
> Many production deployments use *more than one* framework. Train in PyTorch; convert to ONNX for cross-framework portability; fine-tune-deploy via TensorRT-LLM on datacenter; deploy with ggml on edge. There is no rule that says you must pick one. The tradeoffs in this chapter are about *single-deployment* choices; an organization can have several deployments and use different tools for each.

---

## Exercises

1. **Pick two frameworks, run the same task.** On your hardware, run a 7B Llama model in both ggml and one alternative (PyTorch, vLLM, MLX — whichever is comfortable). Measure tokens/sec, peak memory, time to first token. Are the numbers consistent with Section 18.14's relative rankings?

2. **Make a decision matrix.** For your current employer or a project you have personally shipped, build a table with rows for "deployment scenario" and columns for the frameworks. Score each cell from 1 to 5 on suitability. The exercise forces explicit comparisons.

3. **Find a counterexample.** Identify a real-world deployment (yours or someone else's) where the "right" framework per the dimensions in Section 18.1 is *not* what was actually chosen. Why? Often the answer is "we already had expertise in X" — a perfectly legitimate reason that a feature comparison doesn't capture.

4. **Read a benchmark paper critically.** Find an LLM benchmark paper that compares several inference frameworks. Identify, for each comparison, what was held constant and what wasn't. Common issues: different quants masquerading as the same, different hardware generations, different prompt lengths. Practice reading these critically.

5. **Estimate the gap to TensorRT-LLM.** For your hardware and workload, what fraction of TensorRT-LLM's throughput does ggml achieve? Given the operational difference (compile-and-deploy vs. drop-in binary), is that gap worth it for your use case?
