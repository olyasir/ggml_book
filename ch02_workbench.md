# Chapter 2. Setting Up a GGML Workbench

The shortest path between a reader and a working understanding of an unfamiliar codebase is, almost always, a build that succeeds on the first try, followed by a small program that runs. This chapter aims at exactly that. By the end, you will have a clone of ggml, a build that uses your CPU's SIMD extensions, a couple of the bundled example programs running, and a benchmark harness we will reuse for the rest of the book.

We will not yet write any new code. We will, however, look closely at the build system, because the build system is where ggml's portability story lives. The CMake options you choose decide which backends compile in, which quantization formats are available, which BLAS path is taken on CPU, and — most importantly — whether the binary you produce uses the SIMD instructions your hardware actually has. A surprising amount of the performance difference between "ggml is fast" and "ggml is slow" comes down to a single CMake flag.

## 2.1 What you need

The minimum kit is a C/C++ toolchain, CMake, and git. The rest is optional and depends on which backends you want to exercise.

**Required.**

- A C compiler that understands C99 and a C++ compiler that understands C++17. GCC 11+, clang 14+, or MSVC 2022 are all comfortable.
- CMake 3.14 or later.
- git.
- Roughly 2 GB of free disk space for the source tree, build artifacts, and a small model.

**Optional, depending on which backends you want.**

- **CUDA**: a recent NVIDIA driver and the CUDA Toolkit (12.x at the time of writing). On Linux, `nvidia-smi` should report your GPU before you start.
- **Metal**: macOS 13 or later on Apple Silicon. The Metal toolchain ships with Xcode Command Line Tools.
- **Vulkan**: the LunarG Vulkan SDK, plus a driver that exposes Vulkan compute. On Linux this is usually `mesa-vulkan-drivers` or the proprietary NVIDIA/AMD drivers; on Windows the GPU vendor's driver is enough.
- **SYCL**: Intel's oneAPI Base Toolkit, for Intel iGPUs and discrete Arc GPUs.
- **HIP/ROCm**: a recent ROCm install for AMD GPUs on Linux.

You do not need any of these to follow the first half of the book. The CPU backend is enough through Chapter 11.

**Profiling tools.** We will use `perf` on Linux, Instruments on macOS, and `vtune` (free for non-commercial use) where it helps. For GPUs: `nvidia-smi`, `nsys`, and `ncu` on NVIDIA; the Metal debugger inside Xcode; `radeontop` and `rocprof` on AMD. None of these are needed today. They show up in Chapters 9 onward.

## 2.2 Cloning the source

Two repositories matter for this book.

```
$ git clone https://github.com/ggerganov/ggml.git
$ git clone https://github.com/ggerganov/llama.cpp.git
```

The companion repository for the book pins both to specific commits so the line numbers cited in chapters line up with the source you are reading. To follow the book exactly, check out those commits:

```
$ cd ggml      && git checkout <ggml-pin>
$ cd llama.cpp && git checkout <llama-pin>
```

The pin hashes are in `companion/PINS` in the book's repository. When you eventually move to a newer commit — and you will — most of what is in this book stays correct, but some file paths and function names will have moved. The principles do not move; the geography does.

> **Note: the moving boundary between ggml and llama.cpp.**
>
> You will notice that `llama.cpp` ships a copy of ggml inside its own source tree, under `ggml/`. This is a deliberate vendoring of the library, not a submodule, and it is occasionally ahead of the standalone `ggml` repository — `llama.cpp` is where most of the active development lands first, and changes are periodically synced back. For most of this book, the difference does not matter. When it does, we will be explicit about which tree we are reading.

## 2.3 The CMake options that matter

You can build ggml with no flags and get a working CPU library, but you almost certainly do not want to. The defaults are conservative — they target a baseline CPU so that a binary built on one machine has some chance of running on another. For learning and for benchmarking, you want a build tuned to the machine in front of you.

Open `ggml/CMakeLists.txt` and `ggml/src/ggml-cpu/CMakeLists.txt` if you want the canonical list. The most important options, in roughly the order they affect the build:

`GGML_NATIVE` (default `ON` in standalone builds, `OFF` when ggml is vendored into another project). Passes `-march=native` (or the MSVC equivalent) to the compiler, which tells it to use whichever instruction set extensions the machine you are building on supports. On a 2023-era Intel laptop, this is the difference between an AVX2 build and an AVX-512 build, and that is the difference between, say, 30 and 50 tokens per second on a 7B model. **Turn this on for local builds. Turn it off when building binaries to distribute.**

`GGML_AVX`, `GGML_AVX2`, `GGML_AVX512`, `GGML_AVX512_VBMI`, `GGML_AVX512_VNNI`, `GGML_AVX512_BF16`, `GGML_AVX_VNNI`, `GGML_FMA`, `GGML_F16C`, `GGML_AMX_TILE`, `GGML_AMX_INT8`, `GGML_AMX_BF16`. Fine-grained controls for x86 SIMD. Use these when you want to target a specific microarchitecture without `-march=native` — for example, to build a redistributable binary that requires AVX2 but no more. Each flag flips on the corresponding `__AVX2__` etc. macro and gates the optimized code paths.

`GGML_CUDA`, `GGML_METAL`, `GGML_VULKAN`, `GGML_SYCL`, `GGML_HIP`, `GGML_CANN`, `GGML_MUSA`, `GGML_OPENCL`, `GGML_RPC`. Backend selectors. Each turns on a separate backend implementation. You can combine them; a single binary can carry, say, both CUDA and Vulkan and choose between them at runtime.

`GGML_BLAS`, `GGML_BLAS_VENDOR`. Use an external BLAS for selected matmul shapes. Vendors include `OpenBLAS`, `Apple` (Accelerate), `Intel10_64lp` (MKL), and a few others. Whether this helps is shape-dependent; for the small batch sizes typical of LLM inference, BLAS often *does not* beat ggml's hand-written kernels. We will benchmark this in Chapter 11.

`GGML_OPENMP`. Use OpenMP for the thread pool, instead of ggml's built-in pool. Default `ON` where available. Sometimes worth turning off for predictable thread affinity in benchmarks.

`GGML_LTO`. Link-time optimization. Slightly faster code, much slower link. Worth enabling for serious benchmarking, not for casual builds.

`GGML_CCACHE`. Use `ccache` if it is on the system. Recommended; ggml is not a small build.

`GGML_BUILD_TESTS`, `GGML_BUILD_EXAMPLES`. Build the test binaries and the example programs. Default is to build them in standalone ggml. We want them on.

> **Tip: read what the build is going to do before you build.**
>
> Run CMake with the `-LH` flag once on a fresh build directory and read the output:
>
> ```
> $ cmake -B build -LH | less
> ```
>
> It dumps every option, with its current value and a one-line description. This is a faster way to learn the configuration surface than reading the CMake files themselves.

## 2.4 A first build

A reasonable first build, on Linux or macOS, is:

```
$ cd ggml
$ cmake -B build -DGGML_NATIVE=ON -DGGML_BUILD_EXAMPLES=ON
$ cmake --build build -j
```

On macOS with Apple Silicon, the Metal backend is on by default and you should see lines about compiling `ggml-metal.metal` go past. On Linux with no GPU, you will get a CPU-only build. On Linux with a CUDA toolkit installed:

```
$ cmake -B build -DGGML_CUDA=ON -DGGML_NATIVE=ON -DGGML_BUILD_EXAMPLES=ON
$ cmake --build build -j
```

Add `-DGGML_VULKAN=ON` to also build the Vulkan backend, and so on for the others.

A successful build leaves a set of static libraries in `build/src/`, a few example binaries in `build/bin/`, and the test programs in `build/tests/`. The first binary worth running is one of the simplest — `simple-ctx`, in `examples/simple-ctx/`. It builds a small graph by hand, runs it on the CPU backend, and prints the result.

```
$ ./build/bin/simple-ctx
[2 8] [3 6 0 8 24 40 4 10] -> [...]
```

It is not meant to impress. It is meant to demonstrate that you have a working ggml build and to give you a six-line program you can read top-to-bottom in a minute. Read it. We will come back to it in Chapter 3.

A more interesting example is `mnist`, which trains and runs a small classifier on the MNIST digit dataset. Even more interesting, for our purposes, is `gpt-2`, which loads a small GPT-2 checkpoint in GGUF format and generates text. Both live under `examples/`. Each has a `README.md` that lists the data file you need to download.

If you also cloned `llama.cpp`, build it:

```
$ cd llama.cpp
$ cmake -B build -DGGML_NATIVE=ON
$ cmake --build build -j
```

This produces a forest of binaries in `build/bin/`. The two we will lean on heavily in this chapter are `llama-cli` (a command-line chat interface) and `llama-bench` (a benchmark runner). Most of the others — `llama-server`, `llama-quantize`, `llama-perplexity`, `llama-tokenize`, `llama-imatrix` — show up in later chapters.

To run anything interesting you need a model file. The smallest one we will use throughout the book is **TinyStories-15M** in GGUF, a 15-million-parameter language model that exists almost entirely so that authors of books like this one have something that fits in a couple of hundred megabytes and runs in under a second. The companion repository has a script that fetches a quantized GGUF of it; the file is roughly 30 MB at Q4_K_M.

```
$ ./companion/fetch_models.sh tinystories
$ ./build/bin/llama-cli -m models/tinystories-15M-Q4_K_M.gguf -p "Once upon a time" -n 64
```

If that prints a small fairy tale and exits cleanly, your environment is ready for the rest of the book.

## 2.5 The benchmark harness

Almost every chapter from here on includes a measurement of some kind. Without a consistent harness, those measurements would be hard to compare and impossible for you to reproduce. We will use `llama-bench` for end-to-end measurements and a small custom harness for kernel-level work; both are in the companion repository.

**`llama-bench`** comes with `llama.cpp`. Its job is to load a model, run a controlled mix of prompt-processing and token-generation, and report tokens per second with an error bar. A typical invocation:

```
$ ./build/bin/llama-bench -m models/llama-3.1-8b-instruct-Q4_K_M.gguf -p 512 -n 128 -t 8
```

`-p 512` is the prompt length; `-n 128` is the number of tokens to generate; `-t 8` is the thread count. The output is a markdown table: tokens per second for prompt processing (`pp512`) and for token generation (`tg128`), with sample standard deviations across multiple runs. This is the right tool whenever the question is "is the whole system faster after this change?"

**The custom harness** is for cases where you want to measure a single kernel — a quantized dot product, a single matmul, an attention block — without the rest of the model in the way. The companion repository has a directory `bench/` with a small program, `bench_kernel`, that takes a kernel name and shape on the command line and runs it with consistent warmups and statistics. Its source is short enough to read in one sitting and is a good first example of using ggml as a library directly.

The discipline that goes around both tools is more important than either tool itself.

> **Warning: most "ggml is slow" reports are bad benchmarks.**
>
> Three mistakes account for nearly all of them.
>
> *Mistake one: not pinning the CPU frequency.* On a laptop with thermal throttling and turbo boost, two consecutive runs can differ by 30%. Use `cpupower frequency-set -g performance` on Linux, or run on a desktop or rented cloud machine. On macOS, plug in the laptop and disable low-power mode. The more you can hold the CPU in a single power state, the less noise you measure.
>
> *Mistake two: not warming up.* The first run includes the disk read of the model file, page faults as `mmap` is exercised, and cold caches everywhere. The first inference is always slow. Discard it. `llama-bench` does this for you; if you write your own harness, do it yourself.
>
> *Mistake three: not pinning threads.* On a multi-socket or hybrid CPU (Intel P/E cores, Apple performance/efficiency cores), threads bouncing between cores produce wildly different numbers run to run. `taskset` on Linux, `taskpolicy` on macOS, or the `--cpu-mask` argument to `llama-bench` will hold them in place.
>
> A "good" benchmark, for the purposes of this book, means: same hardware, same governor, same thread pinning, same model, three runs minimum, median reported, and you can paste the command line into someone else's terminal and see roughly the same number.

## 2.6 Reading the source: a tour

Before we leave this chapter, a quick orientation. A new reader can drown in ggml's directory layout, and the time spent learning where things live pays back over and over.

```
ggml/
├── include/
│   ├── ggml.h              ← the public API — start here
│   ├── ggml-backend.h      ← the backend abstraction
│   ├── ggml-alloc.h        ← memory planning
│   ├── ggml-cpu.h          ← CPU-specific entry points
│   ├── ggml-cuda.h         ← CUDA backend public surface
│   ├── ggml-metal.h        ← Metal backend public surface
│   └── gguf.h              ← the GGUF reader/writer
├── src/
│   ├── ggml.c              ← the core: tensor, op definitions, graph
│   ├── ggml-alloc.c        ← memory planner
│   ├── ggml-backend.cpp    ← backend abstraction implementation
│   ├── ggml-quants.c       ← quantization arithmetic
│   ├── ggml-cpu/           ← CPU backend: dispatch + SIMD kernels
│   ├── ggml-cuda/          ← CUDA kernels and fused ops
│   ├── ggml-metal/         ← Metal shaders and host code
│   ├── ggml-vulkan/        ← Vulkan compute shaders
│   ├── ggml-sycl/          ← SYCL backend
│   ├── ggml-hip/           ← HIP/ROCm backend
│   ├── ggml-cann/          ← Huawei Ascend backend
│   ├── ggml-musa/          ← Moore Threads backend
│   └── ggml-opencl/        ← OpenCL backend
├── tests/                  ← unit tests for ops and backends
├── examples/               ← runnable example programs
└── CMakeLists.txt
```

Three files repay reading early.

**`include/ggml.h`** is the public surface of the library. Every type a consumer interacts with — `ggml_tensor`, `ggml_context`, `ggml_cgraph`, the operator constructors `ggml_add` / `ggml_mul_mat` / `ggml_rope` / etc. — is declared here. Its size is intimidating at first; do not try to memorize it. Skim until you have a sense of what kinds of things exist.

**`src/ggml.c`** is the implementation core. The dispatch table for every operator, the graph-building functions, the type traits for every quantization format — all here. It is one of the longer source files in any C project you have read, and that is part of the design: the author has made a deliberate choice to keep the cross-cutting concerns of the library in one translation unit.

**`src/ggml-cpu/ggml-cpu.c`** is the CPU backend's master file. The compute functions (`ggml_compute_forward_*`) for every operator live here, calling into SIMD-vectorized helpers in sibling files. If you want to know what the library actually *does* on a CPU, this is the file you read.

The CUDA, Metal, and Vulkan directories have a more conventional layout — a host file with the C++ glue, plus a directory of kernels (`.cu`, `.metal`, `.comp` respectively). We will tour them in detail in Chapter 13.

## 2.7 First measurements

To close, run a small experiment that will give you an honest picture of your hardware's baseline.

On the machine you intend to use for the rest of the book, with `GGML_NATIVE=ON`, run:

```
$ ./build/bin/llama-bench -m models/tinystories-15M-Q4_K_M.gguf \
    -p 128 -n 64 -t 1,2,4,8 -r 5
```

The output is a small table. Note three things.

First, the absolute numbers: `pp128` (prompt processing) is typically several times faster than `tg64` (token generation), because prompt processing is compute-bound across many tokens and token generation is memory-bound on a single token at a time. The gap between those two regimes is one of the central facts of LLM inference and we will return to it in Chapter 4.

Second, how the numbers scale with thread count. On most systems, you will see strong scaling up to the number of physical cores and weak or negative scaling beyond that. SMT (hyperthreading) typically does not help for ggml's workload. Note where your machine's cliff is.

Third, the variance — the `±` in `llama-bench`'s output. If it is more than a few percent, your environment is not stable enough for the comparisons we will do later. Re-read the warning sidebar above and try again.

Save the output. We will compare against it in Chapter 11 (when BLAS enters the picture), Chapter 14 (when we put a GPU under the same workload), and Chapter 17 (when other inference engines run the same model).

## 2.8 Where we are

You have a build, an example that runs, a benchmark harness, and a lay of the source. From here, we leave configuration behind and go inside the library.

Chapter 3 opens with the most fundamental data structure ggml has: the tensor. We will see how it is laid out, what views and strides mean, and how a computation graph is built from operator nodes. Chapter 4 picks up the second principle from Chapter 1 — static memory planning — and shows how it is implemented. Chapter 5 turns to GGUF, the file format, and walks the bytes of a real `.gguf` file end to end.

By the end of Part I, you will be able to read a small ggml program and predict what every line of it does to memory.

---

## Sidebars

> **Going Deeper: building for distribution.**
>
> The `GGML_NATIVE=ON` build is exactly what you do not want when shipping a binary to other people. The compiled code will use whichever instruction set extensions your build host supports, and on any machine without those extensions it will fault on the first vectorized instruction.
>
> The conventional fix is *runtime dispatch*: build several copies of the hot kernels — one per microarchitecture — and pick at startup based on `cpuid` or its equivalent. ggml does this for some kernels but not, today, for all of them, and the build system makes it more comfortable to ship per-architecture binaries than a single fat one. Production projects on top of ggml — Ollama, LM Studio — typically ship multiple binaries (an AVX2 build, an AVX-512 build, an ARM64 build) and choose between them in their installer. We will revisit this design choice in Chapter 18.

> **Tip: keep multiple build directories.**
>
> A pattern that pays off:
>
> ```
> build-cpu/        ← CPU only, GGML_NATIVE=ON, for fast iteration
> build-cuda/       ← + GGML_CUDA=ON, for GPU work
> build-debug/      ← Debug build with sanitizers, for tracking down bugs
> build-portable/   ← GGML_NATIVE=OFF, for a binary you can hand to someone
> ```
>
> Switching between them is a matter of changing one path. Ccache makes the second and subsequent builds cheap. Disk is also cheap; CMake reconfiguration time is not.

---

## Exercises

1. **Build with three configurations** of `GGML_NATIVE` and `-DCMAKE_BUILD_TYPE`: (a) `Release` with `GGML_NATIVE=ON`, (b) `Release` with `GGML_NATIVE=OFF`, (c) `Debug` with `GGML_NATIVE=ON`. Run `llama-bench` on TinyStories under each. Tabulate the tokens per second. The gap between (a) and (b) is the value of microarchitecture targeting; the gap between (a) and (c) is the cost of disabled optimizations. Both should surprise you a little.

2. **Inspect the binary.** On Linux, run `objdump -d build/bin/llama-cli | grep -E 'vfmadd|vpdpbusd|vmovdqa64' | head` on your `GGML_NATIVE=ON` build, then on the `GGML_NATIVE=OFF` build. The presence or absence of AVX-512 instructions tells you whether your build is using them. On macOS, use `otool -tV` and look for `fmla` (NEON) or AMX-related instructions.

3. **Read the simplest example.** Open `examples/simple-ctx/simple-ctx.cpp`. In one paragraph, explain what each of the following does: `ggml_init`, `ggml_new_tensor_2d`, `ggml_mul_mat`, `ggml_build_forward_expand`, `ggml_graph_compute_with_ctx`, `ggml_free`. Then run the program. The goal is not yet to understand *why* the API is shaped this way — that is Chapter 3 — but to confirm that the names line up with intuitions you already have.

4. **A reproducibility test.** Run `llama-bench` three times in a row, with a 30-second pause between runs, on the same machine and the same model. The variance in the three numbers is your noise floor. Anything you measure later that is smaller than this gap is not a real change.

5. **Find a backend.** Pick a backend from the list in Section 2.3 that your machine *cannot* run — for example, CUDA on a Mac, or Metal on a Linux box. Try to enable it (`-DGGML_CUDA=ON`) and observe the build error. Read the error. Decide, based on the message alone, whether the missing piece is a header, a runtime library, or hardware. This is a small exercise in reading toolchain errors with intent; the skill matters once we are debugging real backend issues in Chapter 13.
