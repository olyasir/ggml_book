# Companion Code for *GGML in Practice*

This directory holds the runnable code referenced throughout the book. Each example is a self-contained directory with a Makefile (or CMakeLists.txt where ggml is required), a brief README, and source files that match what is printed in the chapters.

The point of this code is to be **legible** rather than production-quality. The kernels are correct and the benchmarks are real, but the implementations are deliberately simpler than what ships in upstream ggml. The book uses them to teach the patterns; the upstream sources are the reference for production use.

## Layout

```
examples/
├── 03_tiny_mlp/       Chapter 3 — full forward pass of a 4×8×2 MLP
├── 05_mini_gguf/      Chapter 5 — minimal GGUF v3 reader (no ggml dependency)
├── 08_q3_toy/         Chapter 8 — Q3_TOY quantization round-trip + imatrix
└── 10_simd_kernels/   Chapter 10 — Q4_0×Q8_0 dot product, scalar/AVX2/AVX-512/NEON

bench/
└── bench_kernel.c     Generic kernel microbenchmark with warmup/median/stdev

companion/
└── fetch_models.sh    Download TinyStories and other small models for examples
```

## Quick start

The standalone examples (`05_mini_gguf`, `08_q3_toy`, `10_simd_kernels`, `bench`) require only a C compiler. From any of those directories:

```bash
make
./<binary>
```

The ggml-dependent example (`03_tiny_mlp`) needs ggml's headers and libraries. Easiest path:

```bash
git clone https://github.com/ggerganov/ggml.git
cd ggml && cmake -B build -DGGML_NATIVE=ON && cmake --build build -j
# then point the example's CMakeLists at it (see 03_tiny_mlp/README.md)
```

## What is *not* here

The book references several things that live upstream:

- The K-quant and I-quant block layouts. Read them in `ggml-common.h` and `ggml-quants.c`.
- The CUDA / Metal / Vulkan kernel implementations. Each backend is in its own subdirectory of `ggml/src/`.
- `llama.cpp`'s graph builders, sampler chain, and server. These are 50,000+ lines of code; reading them in place is more useful than copying them here.

What is here is a small set of **first principles in code form**. Once you can run and modify these, the upstream sources become readable.

## Building everything at once

A top-level build script runs every standalone example through its build and smoke test:

```bash
./build_all.sh
```

Output goes to each example's directory; binaries are gitignored.

## License

MIT. The code here is for learning; reuse it freely.
