# Chapter 17. The GGML Ecosystem Beyond llama.cpp

llama.cpp is the largest application built on ggml, but it is far from the only one. The library is, by design, a tensor runtime — anything that can be expressed as a static computation graph against quantized weights can be ported to it, and a fair amount of work has been. This chapter is a tour of the rest of the ecosystem: the sister projects that share ggml's runtime, the wrapper applications that put a friendly face on it, and the language bindings that let it be called from Python, Go, JavaScript, and elsewhere.

The chapter is shorter than the llama.cpp one because the patterns are now familiar. Each project we discuss applies the abstractions of the previous sixteen chapters to a different model family or a different audience. Understanding any of them in detail is, after Chapter 16, an afternoon's reading.

## 17.1 whisper.cpp

`whisper.cpp` is the original ggml-based application. Georgi Gerganov's port of OpenAI's Whisper speech-recognition model in late 2022 was the project that produced ggml; `llama.cpp` followed a few months later. The two are siblings, with `llama.cpp` having grown larger but `whisper.cpp` continuing to mature in parallel.

The repository structure mirrors `llama.cpp`'s in miniature:

```
whisper.cpp/
├── ggml/                  ← vendored ggml
├── include/whisper.h      ← public C API
├── src/whisper.cpp        ← model loading, graph building, decoding
├── examples/              ← demos: cli, server, stream, talk
└── models/                ← scripts to download and convert models
```

Whisper is an encoder-decoder transformer. The encoder takes a mel-spectrogram (an audio representation produced by an FFT followed by a mel-filter bank) and produces an audio embedding. The decoder is autoregressive, like an LLM, and produces text tokens conditioned on the audio embedding. `whisper.cpp` builds two ggml graphs — one for the encoder, one for the decoder — and runs them in sequence.

The interesting parts that differ from `llama.cpp`:

**Audio preprocessing.** The mel-spectrogram is computed on CPU before any inference begins. The implementation is a few hundred lines of FFT plus mel-bank arithmetic; it lives in `whisper.cpp`'s `whisper.cpp` directly, not in ggml. There is some SIMD acceleration; not as aggressive as the ggml kernels, since this preprocessing is a small fraction of total time.

**The encoder runs once per chunk.** Whisper processes 30-second audio chunks. The encoder graph is built once per chunk, run once, and produces a fixed-size embedding. Token generation in the decoder is conditioned on this embedding for that chunk, and proceeds like ordinary LLM inference.

**Streaming.** `whisper.cpp` supports streaming — feeding audio incrementally and producing transcripts as the speaker continues. The challenge is that the encoder wants 30 seconds at a time; the streaming logic buffers, runs the encoder on overlapping windows, and stitches results. This is one of the more elaborate pieces of `whisper.cpp`'s code.

**Model variants.** Whisper comes in several sizes (tiny, base, small, medium, large, large-v2, large-v3, large-v3-turbo) plus distilled versions (`distil-whisper`). `whisper.cpp` supports all of them through GGUF conversion; the architecture is identical across sizes, only the dimensions differ.

For deployment, `whisper.cpp` produces a static binary similar to `llama.cpp`'s. The CLI tool transcribes a `.wav` to text; the server tool exposes an HTTP API; the streaming tool transcribes from a microphone in real time. Mobile applications use `whisper.cpp` extensively — it is small, fast, and runs entirely on-device, which is hard to achieve with cloud-based APIs.

## 17.2 stable-diffusion.cpp

`stable-diffusion.cpp` is the ggml port of the Stable Diffusion image-generation model family. Image generation is structurally different from language modeling: the model is a diffusion model, which iteratively denoises a noisy latent until an image emerges. Each denoising step is a forward pass through a U-Net (a convolutional network with self-attention), and dozens of steps are needed per image.

The ggml-relevant pieces:

**The U-Net is large.** Stable Diffusion 1.5's U-Net is around 860M parameters; SDXL's is 2.6B. Quantization works: the project supports Q4_K, Q5_K, Q8_0, fp16. Memory footprints scale similarly to language models.

**Multiple sub-models.** A typical Stable Diffusion run involves the U-Net, a VAE (variational autoencoder, for converting between pixel space and latent space), and a text encoder (CLIP or similar, for encoding the prompt). Each is its own ggml graph. The pipeline runs them in order.

**Convolutional ops.** The U-Net uses 2D convolutions extensively. ggml has a `ggml_conv_2d` op; stable-diffusion.cpp pushes on its performance more than language models do.

**Scheduler.** The diffusion process has a scheduler (DDIM, Euler, DPM-Solver, etc.) that determines how the denoising progresses. The scheduler is implemented in C++ outside ggml; it just calls the model graph repeatedly.

The user-facing tools generate images from text prompts, accept image-to-image transformations, do inpainting. Performance is competitive with PyTorch-based solutions on consumer GPUs and dramatically better on memory-constrained hardware (where PyTorch with full precision wouldn't fit). The project has not reached the polish level of `llama.cpp` — fewer contributors, less optimization on each backend — but is fully functional for the major use cases.

## 17.3 The model-specific ports

A handful of smaller ggml-based projects exist for specific models or architectures. They tend to follow the same pattern: a single repository, vendored ggml, model definition in C/C++, tools for common use cases. Some of them:

**`bark.cpp`** — port of Suno's Bark text-to-speech model. Uses a multi-stage architecture (semantic tokens → coarse audio tokens → fine audio tokens → waveform). Fully ported to ggml, with the staged generation matching the original.

**`sam.cpp`** — port of Meta's Segment Anything Model. SAM produces image segmentation masks; the ggml port works on CPU and GPU. Less commonly used than the others but a clean example of porting a non-language vision model.

**`gpt-2`, `mnist`, `simple`** — toy examples in the ggml repository itself. Less for production use, more as integration tests for ggml's API and as starting points for new ports.

**`mpt`, `falcon`, `replit`, etc.** — earlier-architecture-specific ports that mostly merged into `llama.cpp` once it grew the architecture-dispatch layer. A useful piece of history: before the `llama-arch.cpp` abstraction, every architecture had its own repository. The dispatch was the consolidation that made the ecosystem manageable.

The pattern that emerges: when a model family is complex enough to deserve its own decoding logic (Whisper's streaming, Stable Diffusion's scheduler), it gets its own repository. When it fits the standard transformer-LM pattern, it goes into `llama.cpp` as another architecture.

## 17.4 Ollama

`Ollama` is the most-used wrapper around `llama.cpp` today. It is a Go daemon that manages models (pulling them from a registry, storing them locally, listing them, removing them) and exposes an HTTP API (mostly its own, with some OpenAI compatibility) that internally calls `llama-server` or its own `llama.cpp`-derived runtime.

What Ollama adds to `llama.cpp`:

**Model management.** Ollama has a registry (`ollama.com`) that hosts pre-quantized GGUFs for popular models. `ollama pull llama3.2` downloads the model with sensible default quantization. Models are stored in a content-addressed local cache; the same model isn't downloaded twice.

**Modelfile.** A Dockerfile-style configuration that specifies a base model, a system prompt, sampling parameters, and a chat template. `ollama create my-assistant -f Modelfile` produces a derived model that combines the base GGUF with the configuration. The user can run `ollama run my-assistant` and get the configured behavior.

**API surface.** Ollama exposes a simple REST API for chat, completion, embeddings, and model management. It is a smaller surface than `llama-server`'s OpenAI-compatible API but more opinionated and often easier to use for application developers.

**A consistent UX.** The `ollama` CLI is a familiar command-line interface (`pull`, `run`, `list`, `rm`) that abstracts away GGUF-format details, model file locations, and command-line flag soup. The cost is a layer of indirection; the benefit is that `ollama run llama3.2` Just Works.

Under the hood, Ollama embeds its own copy of `llama.cpp` and calls into `libllama` directly (rather than launching `llama-server` as a subprocess). The integration tracks `llama.cpp` upstream closely. New `llama.cpp` features generally appear in Ollama within a few weeks.

For most users — particularly those who want to use a model and not think about how it works — Ollama is the right entry point. For users who want fine control, it is a layer to peel off; for production deployments where every detail matters, talking to `libllama` or `llama-server` directly is more transparent.

## 17.5 LM Studio, Jan, KoboldCpp

Three desktop applications that wrap `llama.cpp` for end-users:

**LM Studio** is a Mac/Windows/Linux desktop app with a polished UI. Discover models from Hugging Face, download, chat, run a local OpenAI-compatible server. Closed-source application; the inference engine is `llama.cpp`. Aimed at non-technical users who want a turnkey local-AI experience.

**Jan** is open-source competitor to LM Studio with similar feature set. Built on Tauri (Rust + web). Maintained by the same group that publishes some of the more popular Hugging Face GGUF conversions.

**KoboldCpp** is a fork of `llama.cpp` with a built-in web UI optimized for fiction writing and creative tasks. It exposes more advanced sampling options (DRY, XTC, mirostat) than other wrappers and is popular in the creative-writing community.

The pattern: a UI layer plus a `llama.cpp` backend. They differ on which models they default to, which sampling presets, what kind of UI affordances. None of them produce performance that `llama.cpp` itself doesn't; the differentiation is in user experience.

For an engineer reading this book, the practical question is: should I integrate one of these or talk to `llama.cpp` directly? The answer depends. If you want to ship a desktop application without writing UI code, embedding LM Studio or Jan is reasonable (when their licenses allow). If you want fine control over prompting, sampling, or the inference loop, `llama.cpp` directly is the better fit. The wrappers are not faster; they are more turnkey.

## 17.6 Language bindings

`libllama` exposes a C API. A small ecosystem of bindings makes that API available in other languages.

**`llama-cpp-python`** is the most-used binding. A Python wrapper around `libllama` that exposes the API in Pythonic form, plus a high-level `Llama` class that subsumes the common workflows. Comes with optional CUDA/Metal/Vulkan support via build flags. Used in Python applications, RAG pipelines, agent frameworks. `llama-cpp-python`'s release cadence trails `llama.cpp` by a few weeks; for bleeding-edge features, you may need to build from source against a newer `llama.cpp`.

**`node-llama-cpp`** is the equivalent in Node.js. Exposes the API for JavaScript/TypeScript applications, with extras for the JavaScript ecosystem (streaming, async iterators, Electron support).

**Rust bindings** (`llama-cpp-rs`, `mistralrs`) provide Rust-native APIs. Particularly attractive for embedding inference into Rust applications without the FFI boundary being awkward.

**Go bindings** (`go-llama.cpp`, others) for Go applications. Ollama itself is the largest user of a Go binding to `llama.cpp`.

**Java/Kotlin bindings** for Android applications. Less mature than the others; mobile inference on Android is a real use case but the ecosystem tools are still growing.

**Swift / Objective-C bindings** for iOS/macOS applications. Apple Silicon is a strong fit for ggml-based inference; the bindings let you embed it in apps without leaving the Apple toolchain.

The pattern is the same for each: cover the C API, add language-idiomatic conveniences, ship with reasonable defaults for build configuration. A new binding to a new language follows the same template.

> **Note: bindings vs. forks.**
>
> A binding *uses* `llama.cpp` as a library. A fork *modifies* `llama.cpp`. The distinction matters for maintenance: a binding that tracks upstream stays current; a fork that diverges has to merge changes manually. Several historical forks of `llama.cpp` (KoboldCpp included) have done this, and the merge cost is real. If you find yourself needing to modify ggml or `llama.cpp`, prefer upstreaming the change to forking — the maintainers are willing to discuss and accept reasonable additions.

## 17.7 When to fork, when to bind, when to use ggml directly

A practical decision tree, paraphrased from many issue-tracker conversations:

**You want to run LLM inference in your application, with conventional features.** Bind. Use `llama-cpp-python`, `node-llama-cpp`, or whatever fits your language. Talk to `libllama` through the bindings. Do not fork.

**You want a turnkey local-AI experience for end users.** Wrap. Embed Ollama, LM Studio, or one of the other applications. Talk to its REST API.

**You want production multi-tenant serving.** Use `llama-server` directly, or — if `llama-server`'s scheduling isn't sufficient — vLLM, SGLang, or TensorRT-LLM. Do not write your own server.

**You want to add a feature to `llama.cpp` that doesn't exist.** Contribute it to upstream. The bar for contributions is reasonable; the maintainers are responsive. A merged feature is much less work than a maintained fork.

**You want to add a new architecture or quant.** Contribute it to upstream (Section 16.11 for architectures, Chapter 8 for quants). Same logic.

**You want to use ggml for something that isn't a language model.** Write against ggml directly. Use the CMake flags, the GGUF format, the quantization formats; build your own application as a sibling to `llama.cpp`. This is what `whisper.cpp` and `stable-diffusion.cpp` do.

**You want to fork.** Be sure. A fork's value diminishes over time relative to upstream's progress, and merging changes back gets harder the longer you wait. Most forks in the ecosystem are either short-lived experiments or have very specific reasons (a closed-source modification, a vendor-specific accelerator, a UX layer that the maintainers explicitly do not want in mainline). If your fork is "I want to try changing X to see what happens," do that change as a branch in your local checkout, not a fork.

## 17.8 The shape of the ecosystem

A picture, with rough population sizes:

```
                              ┌──────────────────┐
                              │   ggml library   │
                              └──────────┬───────┘
                                         │
                  ┌──────────────────────┼──────────────────────┐
                  │                      │                      │
            ┌─────▼──────┐    ┌──────────▼──────────┐   ┌──────▼──────┐
            │ llama.cpp  │    │ whisper.cpp         │   │ sd.cpp etc. │
            │ (LLMs)     │    │ (speech)            │   │ (images...) │
            └─────┬──────┘    └─────────────────────┘   └─────────────┘
                  │
       ┌──────────┼─────────────────────┐
       │          │                     │
  ┌────▼────┐  ┌──▼─────────┐    ┌──────▼────────┐
  │ libllama│  │ llama-cli  │    │ llama-server  │
  │ (C API) │  │ (CLI tool) │    │ (HTTP server) │
  └────┬────┘  └────────────┘    └───────┬───────┘
       │                                 │
       │             ┌───────────────────┴───────────────────┐
       │             │                                       │
  ┌────▼─────┐  ┌────▼─────┐    ┌────────────┐    ┌─────────▼─┐
  │ llama-   │  │ Ollama   │    │ LM Studio  │    │ Apps that │
  │ cpp-     │  │ (model   │    │ Jan        │    │ embed the │
  │ python   │  │ daemon)  │    │ KoboldCpp  │    │ HTTP API  │
  └──────────┘  └──────────┘    └────────────┘    └───────────┘
       │            │                  │
  ┌────▼─────┐ ┌────▼─────┐    ┌──────▼──────┐
  │ Python   │ │ Ollama   │    │ Desktop     │
  │ apps,    │ │ users,   │    │ users       │
  │ RAG, etc.│ │ ollama-  │    │             │
  │          │ │ ui projs │    │             │
  └──────────┘ └──────────┘    └─────────────┘
```

Three concentric layers. The inner layer is the runtime (ggml, plus its application-specific consumers). The middle layer is the API surface — `libllama`, the CLI, the server. The outer layer is the user-facing tools — bindings, daemons, desktop apps.

The interesting feature: the inner layer's API is *small*. `libllama`'s C API is a few hundred functions, well-documented, stable. Everything in the outer layer is built on it. This is part of why the ecosystem can be so large with relatively few maintainers in the middle: the API contract is clear enough that hundreds of people can build against it without coordinating.

## 17.9 Where we are

This chapter mapped the ecosystem above ggml. The shape is: a runtime library at the bottom, a few application-specific projects (`llama.cpp`, `whisper.cpp`, `stable-diffusion.cpp`) implementing model-family logic, then wrappers and bindings layered above for end-users and other languages.

The next chapter, Chapter 18, looks outside this ecosystem entirely: it compares ggml against the rest of the inference industry — PyTorch, ONNX Runtime, TensorRT-LLM, vLLM, MLX, ExecuTorch, and others. We will run the same tasks across them and produce honest, reproducible numbers, then discuss where each one wins and loses. After that, Chapter 19 talks about production lessons (deployment patterns, observability, safety, licensing); Chapter 20 looks at the road ahead (training in ggml, distributed inference, new number formats, the compiler question).

---

## Sidebars

> **Tip: read the conversion script for any model you ship.**
>
> When you ship a model in production, you should know what the converter did to it. Open `convert_hf_to_gguf.py`, find the architecture class, read the `set_gguf_parameters` and `modify_tensors` methods. You will sometimes find that a hyperparameter is being set to a default that doesn't match what you expected, or that a tensor name is being renamed in a way you didn't anticipate. Catching these early avoids surprises in production.

> **Note: Ollama and llama.cpp are not always in sync.**
>
> Ollama vendors a specific commit of `llama.cpp` at any given time. New `llama.cpp` features (a new model architecture, a new quant, a kernel improvement) take time to flow into Ollama. The cadence is usually weeks, sometimes longer for major changes. If you need a feature that has just landed in `llama.cpp`, building `llama.cpp` directly is faster than waiting for Ollama to update.

> **Going Deeper: writing your own ggml application.**
>
> The pattern across `whisper.cpp`, `stable-diffusion.cpp`, and the smaller ports: vendor ggml as a subdirectory; write your model loading; write your graph builder; write your decoder/scheduler/inference loop; write a small set of CLI tools. The framework is the same; the model-specific logic is the new code. If you have a model you want to port that doesn't fit `llama.cpp`'s architecture-dispatch model — say, a vision encoder, a recommender system, an audio model — the right path is a sibling project in this style. The patterns from this book apply directly.

---

## Exercises

1. **Run whisper.cpp.** Clone, build, transcribe a short audio file. Compare the per-token time to `llama-cli`'s; note that audio model token-generation cost is similar to LLMs of comparable size, but the encoder cost is a fixed one-time hit per chunk.

2. **Use a binding.** Install `llama-cpp-python` and write a 10-line script that loads a model and generates 64 tokens. Confirm it works. Inspect the binding's source to see how it calls `libllama`.

3. **Map your own use case.** Take any AI feature you have actually shipped or are planning to ship. Decide, using the decision tree from Section 17.7, whether you should bind, wrap, fork, or write against ggml directly. Justify the choice in two paragraphs.

4. **Compare two wrappers.** Run the same prompt through `ollama run` and `llama-cli` with default settings. Note any differences in output. They will not be identical (different default sampling) but should be qualitatively similar; the differences tell you what assumptions each wrapper bakes in.

5. **Find a port.** Search GitHub for a ggml-based project you have not heard of. Read its README and source structure. Map it to the pattern from Section 17.3. The exercise is in pattern recognition, which gets faster as you do it more.
