# Preface

In early 2023, something strange happened to machine learning. For about a decade, the question "where do we run this model?" had a boring answer: a Linux server, ideally with an NVIDIA GPU, talking to PyTorch over a Python process. Training and inference shared the same stack. The fastest way to deploy a model was to take the same code you trained it with and put a Flask server in front of it.

Then a Bulgarian engineer named Georgi Gerganov ported Whisper to C++ over a long weekend, and a few months later did the same for LLaMA. The result was `whisper.cpp` and `llama.cpp` — two repositories that ran serious neural networks at useful speeds on a MacBook, with no Python, no CUDA, and no virtual environment. The tensor library underneath them was eventually extracted and named `ggml`.

What followed has been one of the more interesting natural experiments in our field. A pure-C tensor library, written largely in public on GitHub by a rotating cast of contributors, became the de facto runtime for a generation of open-weight language models. It runs on phones, on Raspberry Pis, on Apple Silicon, on data-center GPUs, and inside browsers via WebAssembly. The same `.gguf` file plays on all of them. Companies whose entire business is local AI — Ollama, LM Studio, Jan, and a long tail of startups — are wrappers around it.

This book is about how that stack works on the inside.

## Who this book is for

You are probably one of three readers.

The first is a **systems or backend engineer** who has been asked to "put a language model in the product" and has discovered that the answer is messier than `pip install`. You want to understand quantization not as a marketing term but as a layout in memory. You want to know whether to ship a CUDA build, a CPU build, both, or something else, and you want a defensible answer rather than a vibe.

The second is an **ML practitioner** who is comfortable in PyTorch but realizes that what happens after the `.safetensors` file leaves the training cluster is, at this point, a separate discipline. You can describe the math of attention but you have never written a SIMD intrinsic, and you suspect the gap between a 7B model running at 5 tokens per second and 50 tokens per second is hiding in there.

The third is a **performance engineer** — someone who reads `perf` output for fun, who has opinions about cache lines, who maybe wrote a BLAS kernel once. You don't need an introduction to AVX-512 or to the roofline model, but you do want a tour of how a real-world inference engine spends its cycles, with numbers.

The book serves all three. The early chapters move slowly enough that the first reader will not be lost; the SIMD and backend chapters go deep enough that the third will find something new.

## What you should already know

You should be comfortable with C — pointers, structs, manual memory management, the build system of your choice. The C++ in `llama.cpp` is conservative; if you can read modern C, you can read it. You should know what a matrix multiplication is and roughly why neural networks need a lot of them. You do **not** need to know CUDA, Metal, GPU programming in general, or compiler internals. This book teaches those where it needs them, against the grain of how textbooks usually teach them — by starting from a working program and asking what the hardware is doing.

You also do not need a GPU. Most of the running examples fit on a laptop. The chapters that require a GPU are flagged, and the companion repository includes Docker images and cloud setup notes so you can rent the hardware for a few dollars when needed.

## How this book is organized

The book is in seven parts.

Parts I and II establish what ggml *is* — its memory model, its computation graph, and the file format that ties everything together. Part III is the longest single thread in the book: quantization, from arithmetic first principles through ggml's K-quant and I-quant zoo, ending with you writing your own quantization type. Parts IV and V are the performance core: the CPU backend with hand-written SIMD intrinsics, then the heterogeneous backends — CUDA, Metal, Vulkan, SYCL, ROCm, CANN — and the abstractions that hold them together. Part VI is the chapter many readers will start with: a forensic walk through `llama.cpp`, the application that made ggml famous, including how to add a new model architecture to it. Part VII pulls back: an honest, code-level comparison of ggml against PyTorch, ONNX Runtime, TensorRT-LLM, vLLM, MLX, ExecuTorch, and the rest, followed by production lessons and a look at where the project is going.

The appendices cover C/C++ idioms used throughout the codebase, a linear-algebra cheatsheet for inference, build instructions for exotic targets (Android, iOS, WebAssembly, RISC-V), and an annotated reading list.

You can read this book in order, and that is the recommended path for the first three readers above. If you are in a hurry to ship something, Chapters 2, 5, 7, and 15 form a minimum viable subset: setup, the file format, choosing a quantization, and how `llama.cpp` works.

## Conventions

The usual O'Reilly conventions apply. `Constant width` is used for code, filenames, and command names. *Italic* introduces a new term. **Bold** marks emphasis. Sidebars labeled **Note**, **Tip**, and **Warning** carry small detours; longer asides labeled **Going Deeper** are optional and skippable on first reading.

Code listings give the file path as a comment on the first line when they come from the ggml or llama.cpp source tree, with a commit hash pinned in the companion repository. Where listings have been edited for length, that is marked explicitly.

Benchmarks in this book follow a consistent discipline: warmups, fixed CPU governor, three runs minimum, median reported. The hardware used for each measurement is named. We try not to publish numbers we cannot reproduce, and the companion repository contains a `make reproduce` target for every figure.

## On versions

ggml and llama.cpp are moving targets. Between the time this manuscript was finalized and the time you read it, kernels will have been rewritten, quants will have been added or deprecated, and entire backends will have appeared. The book is pinned to specific commits, listed in the companion repository, so that the line numbers and code samples line up with what you check out. The principles — the memory model, the quantization arithmetic, the way SIMD interacts with cache — change much more slowly than any individual file. When in doubt, trust the principles and check the code.

## Acknowledgments

This book exists because Georgi Gerganov decided to write the first version of `ggml.c` and put it on GitHub, and because hundreds of contributors have improved it since. Their names are in the git log of every chapter. Any errors here are mine.

## Companion repository

All code, benchmarks, datasets (or instructions to obtain them), and corrections live at `https://github.com/ggml-in-practice/book` *(placeholder; final URL listed on the book's catalog page)*. Pull requests for typos and clarifications are welcome.
