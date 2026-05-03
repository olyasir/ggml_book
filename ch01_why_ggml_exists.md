# Chapter 1. Why GGML Exists

> *"The best way to understand a piece of software is to ask what it refuses to do."*

If you have come to ggml from the Python ML world, the first thing that will strike you is what the library *does not* contain. There is no autograd. There is no eager-mode tensor that records its history for backpropagation. There is no package manager, no plugin system, no IR, no DSL, no pickle format, no YAML, no Protobuf. There is, for many builds, no dynamic memory allocation at runtime once the model is loaded. The entire `ggml-cpu` backend, on a stripped-down build, can fit in a single statically linked executable measured in megabytes, and that executable will run on a machine where the words `pip install` produce an error.

This is not minimalism for its own sake. It is the visible shape of a set of design decisions that were made — sometimes deliberately, sometimes by happy accident — in service of one goal: **the same model file should run, well, on whatever hardware the user actually has.** That is the thesis of ggml. Everything else in the library follows from it.

This chapter explains why that thesis matters, where it came from, and what the consequences are. We will not write any ggml code yet. The next chapter sets up a workbench; the chapter after that opens the hood. Here, we are interested in motivation.

## 1.1 The training/serving split

For most of deep learning's modern history — call it 2012 to 2022 — the framework you used to train a model was also the framework you used to deploy it. You wrote PyTorch or TensorFlow during research, and at deployment time you either kept the same Python process running behind a web server or, if you were ambitious, exported to TorchScript or a SavedModel and ran it with the same library's C++ runtime. There were exceptions — TensorRT, ONNX Runtime, mobile runtimes — but the dominant path was a single framework cradle-to-grave.

That arrangement made sense for a long time. Training was the expensive, interesting part. Inference was an afterthought: you spun up an A100, you batched some requests, you served traffic. If your model was small enough to need to run anywhere else — on a phone, in a browser, on a Raspberry Pi — you were almost certainly working in computer vision or speech, and the model was small enough that the rough edges of TF-Lite or Core ML were tolerable.

Large language models broke this arrangement in two places at once.

The first break was **scale**. A 7-billion-parameter model in fp16 occupies fourteen gigabytes. Loaded naively, that exceeds the RAM of every laptop sold before 2020 and most sold today. The training-and-serving framework that lived comfortably with a 100-megabyte ResNet had no answer for a 14-gigabyte transformer beyond "buy a bigger GPU." For inference at the edge, that was no answer at all.

The second break was **demand**. Once it became clear that a language model was something a person would want running on their own machine — for privacy, for latency, for cost, for the sheer surprise of it — the audience for inference suddenly included people who had never installed CUDA in their lives. They had MacBooks. They had gaming PCs with consumer GPUs. They had Linux desktops running integrated graphics. They had phones. The framework that had grown up assuming a Python-and-NVIDIA datacenter was wrong about its environment in a way that no amount of tuning could fix.

Two responses emerged. The first, from inside the existing framework world, was to build serving stacks on top of PyTorch — vLLM, TensorRT-LLM, SGLang, TGI — that specialized hard for high-throughput multi-tenant inference on datacenter GPUs. These are excellent at what they do, and we will come back to them in Chapter 17. They are not, however, what runs on your laptop.

The second response was to take the problem from the other direction: write a tensor library small enough to live inside the application, with the assumption that the application is what gets shipped. That is ggml.

## 1.2 A short history

The story is shorter than you might expect.

In September 2022, Georgi Gerganov published `whisper.cpp`, a port of OpenAI's Whisper speech recognition model to C++. The port included a small handwritten tensor library — at that point a few thousand lines of code — that did just enough linear algebra to run the encoder and decoder. The library used SIMD intrinsics for the inner loops and a fixed memory pool for activations. There was no separate "framework"; the tensor code was part of the repository.

That tensor code's design was already unusual. It built a static computation graph up front, allocated memory for the whole graph in a single arena, and then walked the graph forward. There was nothing dynamic about it. This was natural for inference of a fixed-architecture model, and it cut out an enormous amount of the runtime machinery that PyTorch needs to support training and arbitrary user code.

In March 2023, Meta released LLaMA — the first competitive open-weight large language model. Within days, Gerganov published `llama.cpp`, applying the same approach. The repository spread the way only certain pieces of software ever do: a wave of forks, ports, and bindings, contributors arriving faster than the maintainers could review. Within weeks it ran on Apple Silicon via Metal, on Linux via CUDA, on Android, on Windows, and inside browsers. The same model weights — converted to a custom file format that would later become GGUF — played on all of them.

The tensor library was extracted into its own repository, `ggml`, sometime in 2023, with `whisper.cpp` and `llama.cpp` becoming its first two consumers. Other applications followed: `stable-diffusion.cpp`, `bark.cpp`, `sam.cpp`, and a long list of model-specific ports. The ggml repository today contains the core library, the backend abstractions for CPU, CUDA, Metal, Vulkan, SYCL, ROCm, CANN, and others, and a set of small example programs (`mnist`, `gpt-2`, `simple`) that exist mostly as integration tests and documentation.

The naming is worth a clarifying note, because it confuses everyone at first. **GGML** — the name — refers to two things. It is the name of the tensor library. It was *also*, briefly, the name of the file format used by `llama.cpp` and `whisper.cpp` to store quantized weights. That file format was replaced, twice, by formats called GGJT and finally **GGUF**. Today, `.gguf` is the file format you will encounter, and ggml is the library that reads it. We will hold that distinction carefully throughout the book.

## 1.3 Design principles, reconstructed from the code

ggml does not have a published design document. Its principles are visible only in the source — in what was kept simple, what was made fast, and what was refused. Reading a year of pull requests and listening to its maintainers in interviews and issue threads, four principles come into focus.

### 1.3.1 Single-file philosophy and zero hard dependencies

If you build the CPU backend of ggml with default options, the resulting static library depends on the C standard library, the math library, and nothing else. No BLAS. No OpenMP, although it can use it. No CUDA, no Vulkan headers, no Boost, no protobuf. The C++ that exists in the library is conservative; it sticks to a subset that compiles cleanly under old MSVC, old GCC, old clang, and the cross-compilers people use for embedded targets.

This is not because the maintainers dislike dependencies; it is because dependencies multiply the surface of "where will this run." A library that depends on a recent CMake, a recent compiler, and three system packages will run on the developer's laptop and will frustrate the user three times before they give up. A library that depends on libc will run on anything with a C compiler. The arithmetic of contributor patience favors the second one.

The cost of this principle is real. You will see, in later chapters, places where ggml reimplements something that a "real" library would import: a thread pool, a memory allocator, a small subset of BLAS. Some of that reimplementation is questionable. Some of it is necessary. The trade is consciously made.

### 1.3.2 Static memory planning over dynamic allocation

The second principle is one of the most consequential, and probably the most difficult for someone arriving from PyTorch to internalize.

In PyTorch, you write `c = a @ b` and a new tensor `c` springs into existence. Underneath, the framework called `cudaMalloc` or its CPU equivalent. When `c` goes out of scope, it is freed (or returned to a caching allocator). Every operation you express, large or small, can in principle allocate.

In ggml, you do not allocate tensors at the moment you compute on them. You allocate a *context* up front — a single contiguous block of memory — and you build the entire computation graph inside that context. The graph is a directed acyclic graph of operator nodes. Once the graph is built, ggml computes a schedule and assigns memory addresses to every intermediate tensor, reusing buffers wherever the lifetimes do not overlap. Then, and only then, the graph is executed.

The consequence is that the inference loop, once warm, allocates almost nothing. It reads from `mmap`-ed weights, computes through pre-assigned scratch space, writes to a pre-allocated KV cache, and emits a token. There is no garbage collector, no allocator contention, no fragmentation, no surprise OOM. On hardware with no virtual memory at all, this is the difference between "runs" and "does not run."

The cost is that dynamic shapes are awkward. ggml grew up running fixed-architecture models with bounded contexts. When the context grows, when a sequence ends, when a new request arrives, the graph has to be rebuilt or the buffers re-planned. Frameworks like vLLM, which were designed around continuous batching, have a more elegant story for these cases. We will revisit this trade-off in Chapter 17.

### 1.3.3 Quantization as a first-class citizen

Most ML frameworks treat quantization as a feature you turn on at the end. You train in fp32, you fine-tune, and then, almost as an afterthought, you reduce precision for deployment. The quantized path tends to be a slightly second-class one — fewer ops supported, more bugs, less attention.

In ggml, quantization is the *normal* path. The `.gguf` file you load is, in nearly every realistic case, quantized. The library defines several dozen quantization formats, and many of its highest-tuned kernels — both on CPU and GPU — operate directly on quantized data. They never dequantize the weights into fp16 or fp32 in memory; they read them in their compressed form, perform the dot product against a quantized activation, and produce a higher-precision output.

The reason is, again, the thesis. A 7B model in fp16 does not fit in 8 GB of RAM. A 7B model in 4-bit quantization does, with room to spare. If the goal is to run the same model on whatever hardware the user has, the format that runs on small machines is the format the library has to optimize first. The unquantized path is a checking and debugging path.

We will spend three chapters on this — Chapters 6, 7, and 8 — because it is the single largest concept that distinguishes ggml from the frameworks the reader has probably already used.

### 1.3.4 Portability as a hard constraint

The fourth principle is the one that shows up most visibly in the directory structure of the repository. Open `ggml/src/` and you will find, alongside `ggml-cpu/`, the directories `ggml-cuda/`, `ggml-metal/`, `ggml-vulkan/`, `ggml-sycl/`, `ggml-hip/`, `ggml-cann/`, `ggml-musa/`, `ggml-opencl/`, and a handful of others that come and go. Each is a backend implementation against a common abstraction defined in `ggml-backend.h`.

This is not unique to ggml — ONNX Runtime has its execution providers, TVM has its targets, every framework that has been around long enough grows backends. What is unusual is the surface area covered by a project of ggml's size. Vulkan, in particular, is the "everywhere else" backend: it runs on AMD, Intel, NVIDIA, mobile GPUs, the Steam Deck, on Linux and Windows and Android. The reason ggml has invested in Vulkan is the same reason it has invested in Metal and in CPU SIMD: any of those is the hardware some user actually has.

The consequence, again, is cost. Adding a new operator to ggml is not "write the math"; it is "write the math, then write the CUDA kernel, the Metal shader, the Vulkan compute shader, the SYCL version, the SIMD-optimized CPU paths." In practice, contributors land an op on one or two backends and others fill in the rest over time. The backend abstraction we will study in Chapter 12 is what makes that incremental approach tractable.

## 1.4 Where ggml fits in the inference stack

It helps to draw a picture.

```
   ┌────────────────────────────────────────────────────────────┐
   │  Application                                               │
   │   • chat UI, IDE plugin, voice assistant, agent runtime    │
   └─────────────────────────┬──────────────────────────────────┘
                             │
   ┌─────────────────────────┴──────────────────────────────────┐
   │  Wrapper / Server                                          │
   │   • Ollama, LM Studio, llama-server, llama-cpp-python      │
   │   • OpenAI-compatible HTTP, sampler defaults, model mgmt   │
   └─────────────────────────┬──────────────────────────────────┘
                             │
   ┌─────────────────────────┴──────────────────────────────────┐
   │  Model runtime  (llama.cpp, whisper.cpp, sd.cpp, ...)      │
   │   • tokenizer, model graph, KV cache, sampling             │
   └─────────────────────────┬──────────────────────────────────┘
                             │
   ┌─────────────────────────┴──────────────────────────────────┐
   │  ggml                                                      │
   │   • tensor, computation graph, memory planning             │
   │   • quantization formats and dequant/dot kernels           │
   │   • backend abstraction                                    │
   └──┬──────────┬─────────┬─────────┬─────────┬─────────┬──────┘
      │          │         │         │         │         │
   ┌──┴──┐   ┌───┴──┐   ┌──┴──┐   ┌──┴──┐   ┌──┴──┐   ┌──┴───┐
   │ CPU │   │ CUDA │   │Metal│   │Vulk.│   │SYCL │   │ ...  │
   │SIMD │   │  /   │   │     │   │     │   │ROCm │   │CANN  │
   │BLAS │   │cuBLAS│   │ MPS │   │     │   │     │   │MUSA  │
   └─────┘   └──────┘   └─────┘   └─────┘   └─────┘   └──────┘
                            │
                  ┌─────────┴──────────┐
                  │   Hardware         │
                  └────────────────────┘
```

The boundaries of this stack are softer than the diagram suggests. `llama.cpp` *is* the largest single consumer of ggml, and the two repositories are developed in tandem, with code occasionally moving back and forth across the boundary. Some of what an outsider would call "the ggml runtime" lives in `llama.cpp`'s source tree, and some of what an outsider would call "llama.cpp logic" lives as utilities in ggml. The line is moving slowly toward a cleaner separation, but you should not be surprised when you see it blur.

The wrapper layer above is where the explosion of products happens. Ollama is a Go daemon that manages models and exposes a friendly API around `llama.cpp`. LM Studio and Jan are desktop applications. `llama-cpp-python` is a Python binding that lets a PyTorch user invoke `llama.cpp` without leaving their notebook. Each of these adds a layer of UX, defaults, and policy on top of what is, fundamentally, the same engine. We will tour this ecosystem in Chapter 16.

## 1.5 What ggml is not

It is worth being explicit about what ggml *does not* try to be, because every choice it makes is the consequence of deliberately not being something else.

**ggml is not a training framework.** There is a `ggml-opt` module that supports optimization, and there are people doing real fine-tuning with it, and Chapter 19 will discuss where that work is going. But the library was not designed for training, the user base does not primarily train with it, and the kernels are tuned for inference shapes — typically small batch sizes, often batch size 1. If you need to train a 7B model, ggml is not the right tool. PyTorch is.

**ggml is not a high-throughput multi-tenant serving system.** It can run multiple parallel decoding slots in `llama-server`, and that works well, but it is not vLLM. Continuous batching with PagedAttention, prefix caching across thousands of tenants, fancy scheduler policies — those live in vLLM, SGLang, and TensorRT-LLM. ggml's sweet spot is single-user or low-tenant inference; theirs is large-scale serving.

**ggml is not a graph-level compiler.** It does not perform the kind of whole-program optimization that XLA, Inductor, or TVM do. It has fused kernels — `ggml_flash_attn_ext` is a notable example — but these are written by hand, not synthesized. If you need a compiler that takes a graph and produces optimal kernels for hardware it has never seen before, you want TVM or MLIR. ggml's bet is that handwritten kernels written by people who know the hardware, distributed by a single library, will outperform the compilers across the long tail of devices users actually own. That bet is unsettled and we will revisit it in Chapter 19.

**ggml is not a research platform.** Its value is in stability, predictability, and breadth of hardware support, not in being the easiest place to try a new architecture. New architectures arrive in PyTorch first; they show up in ggml weeks or months later, ported by contributors who write a model definition file and a converter. Chapter 15 will walk through what that port looks like.

These are not weaknesses to apologize for. They are the cost of being good at the thing the library is good at.

## 1.6 What the rest of the book will do

The next chapter sets up a working environment so you can run every example in the book. From Chapter 3 onward, the book is organized around the principles we have just sketched. You will see static memory planning made concrete in Chapters 3 and 4, the file format that ties everything together in Chapter 5, the quantization machinery in Chapters 6 through 8, the SIMD and CPU-tuning that makes the unquantized-looking code fast in Chapters 9 through 11, and the heterogeneous backends in Chapters 12 through 14. Then, in Chapter 15, we will spend a long, careful chapter inside `llama.cpp` itself, watching the principles in action on the application that made all of this matter.

By the end, you should be able to read a ggml pull request, understand what it changes, judge whether the change is correct, and — if you want to — contribute one of your own.

---

## Sidebars

> **Note: Why C and not Rust, Zig, or modern C++?**
>
> The question comes up in every issue thread. The honest answer has three parts.
>
> *Compiler reach.* Every operating system and every embedded toolchain ships a C compiler. The set of systems with a working C99 compiler is strictly larger than the set with a working Rust toolchain. For a library whose pitch is "runs on whatever the user has," that gap matters.
>
> *ABI stability.* C has a stable ABI on every platform that matters. Bindings in any other language — Python, Rust, Go, Java, JavaScript — talk to ggml over its C ABI. A C++ or Rust core would have made those bindings harder.
>
> *Contributor base.* ggml's contributors are not a curated set; they are whoever shows up. Whoever shows up knows C. The library's job is to be small enough that a new contributor can read most of it in a weekend, and a language with no strong opinions of its own makes that easier than a language with rich type-system features that have to be learned before the code makes sense.
>
> None of this is an argument that C is the *best* language; it is an argument that, for ggml's specific goals, it is the right one.

> **Tip: Read the `ggml-cpu` source before anything else.**
>
> There are dozens of files in the ggml repository, and a new reader can drown. The single most useful file to read first is `ggml/src/ggml-cpu/ggml-cpu.c`. It contains the dispatcher for nearly every operator and is the most direct path from "what does an op compute?" to "what does the hardware do?" The CUDA and Metal directories are larger and more specialized; the CPU file is the spine.

> **Warning: The repository moves faster than this book.**
>
> Between writing and publication, file paths in ggml shifted at least once: kernels were reorganized into per-architecture subdirectories, and some of the operator dispatch was split out of `ggml-cpu.c`. The companion repository pins a specific commit so the line numbers in the book match what you check out. When you eventually move to a newer commit, expect to spend an hour finding where things have moved. The structure will be familiar; the paths will not.

---

## Exercises

1. **Audit your machine.** Run `cat /proc/cpuinfo | grep flags | head -1` (Linux), `sysctl -a | grep machdep.cpu` (macOS), or the equivalent on Windows. Identify which SIMD instruction sets your CPU supports — SSE4.2, AVX, AVX2, AVX-512, NEON, SVE. Write the answer down; you will refer to it in Chapter 10.

2. **Estimate the memory footprint.** A Llama-3-8B model has roughly eight billion parameters. Compute the size in gigabytes when stored in fp32, in fp16, in 8-bit quantization, in 4-bit quantization. Compare against the RAM of the machine in front of you. Which formats fit?

3. **Read a release note.** Pick any tagged release of `llama.cpp` from the last six months. Read its release notes and pick one entry that mentions a kernel, a quant, or a backend change. Without yet reading the code, write down what you think the change does and why someone would want it. Save this; you will revisit it after Chapter 14.

4. **Find the principle in the code.** Clone the ggml repository, but do not build it yet. Open `include/ggml.h` and skim it. For each of the four principles in Section 1.3, find one place in the header where the principle is visible — a missing function, a struct layout, a comment, or an absence. There is no single right answer; the goal is to start reading C with intent.

5. **A counterfactual.** In one paragraph, describe what ggml would have to look like if its goal had been "run as fast as possible on a single H100" rather than "run the same model on whatever hardware the user has." Which design decisions would invert? This question will resurface in Chapter 17.
