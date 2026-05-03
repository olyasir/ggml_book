# Appendix C. Building for Exotic Targets

ggml's portability story is real but not free. Each "exotic" target — Android, iOS, WebAssembly, Raspberry Pi, RISC-V boards, AWS Graviton — has its own toolchain, its own packaging conventions, and its own set of gotchas. This appendix is a reference for what each looks like.

The advice here is necessarily abbreviated. Each target is a topic of its own; the goal is to get you started, not to make you an expert. The ggml repository's `examples/` and the `llama.cpp` repository's `docs/` directory have more detail when you need it.

## C.1 Android (NDK)

Android builds use the Android NDK (Native Development Kit). The toolchain is a cross-compiler that produces ARM (or x86, for emulators) binaries linked against Android's Bionic libc.

A working build:

```
$ export NDK=/path/to/android-ndk-r26
$ cmake -B build-android \
    -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-26 \
    -DGGML_OPENMP=OFF \
    -DGGML_LLAMAFILE=OFF
$ cmake --build build-android -j
```

`arm64-v8a` is the standard 64-bit ARM target; `armeabi-v7a` is the 32-bit one (rarely worth shipping anymore). `android-26` is API level 26 (Android 8); you can target lower, with caveats about which NDK features are available.

Notes:
- OpenMP support on Android is incomplete; ggml's built-in thread pool is the safer choice.
- The Android NDK's clang has good ARMv8 support including DotProd; Apple Silicon-style NEON kernels work directly.
- The Java side of an Android app loads the native library via `System.loadLibrary("ggml")`. Bindings like the JNI are application-specific.
- Vulkan on Android requires the device to expose Vulkan compute shaders. Most modern phones do; the ggml Vulkan path works once you have set up the SDK.

The companion repository's Android example is a `Hello World` that loads a TinyStories model and generates 64 tokens, packaged as a minimal Android app.

## C.2 iOS

iOS targets use Apple's Xcode toolchain and Swift Package Manager (or CocoaPods, or manual integration). Apple Silicon iPhones and iPads support Metal natively; older devices fall back to CPU.

```
$ cmake -B build-ios \
    -DCMAKE_SYSTEM_NAME=iOS \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON
$ cmake --build build-ios -j
```

The result is a static library you link into your iOS app. The `.metal` shader files are bundled with the library and loaded at runtime by the Metal runtime.

Notes:
- App Store review pays attention to model files. Models > 200 MB may trigger review questions; > 4 GB definitely will.
- Background memory limits on iOS are lower than they look — your app may be killed when backgrounded if it has multi-GB resident memory.
- The Metal Performance HUD can be enabled via Xcode for debugging.
- A subset of the `llama.cpp` examples have an iOS demo project; check `examples/llama.swiftui/`.

For Mac Catalyst (running an iOS app on a Mac), the same library typically works with a Catalyst toolchain target.

## C.3 WebAssembly (Emscripten)

WebAssembly lets ggml run in a browser. Memory is limited (typically up to 4 GB per WASM module), threads are limited (depends on the host environment), and SIMD support requires the WASM SIMD proposal (which all modern browsers now have).

```
$ source /path/to/emsdk/emsdk_env.sh
$ emcmake cmake -B build-wasm \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_OPENMP=OFF \
    -DGGML_NATIVE=OFF \
    -DGGML_BUILD_EXAMPLES=ON
$ cmake --build build-wasm -j
```

The result is a `.wasm` module plus a `.js` glue file. Load both in a browser, supply the model file (typically via `fetch` or from IndexedDB), and you have a chat application running entirely client-side.

Notes:
- WASM SIMD is roughly equivalent to SSE/SSE2 in throughput. Performance is several times slower than native.
- The browser's memory limit means you cannot easily run models above 2–3 GB.
- For real WebGPU acceleration, MLC-LLM is the better choice today. ggml's WASM path is CPU-only.
- Cold-start time is dominated by model download. For a 1 GB model on a typical broadband connection, expect 10+ seconds before inference begins.

A common deployment pattern: WASM for desktop browsers (sufficient performance, model fits), native iOS/Android for mobile (better performance, larger models), neither for embedded (use a real binary).

## C.4 Raspberry Pi and ARM SBCs

Raspberry Pi 4 and 5 are 64-bit ARM with NEON. Older models (Pi 3 and earlier) are 32-bit and slower. Modern ARM SBCs (Rock Pi, Orange Pi, etc.) follow similar patterns.

A native build:

```
$ cmake -B build -DGGML_NATIVE=ON
$ cmake --build build -j
```

Notes:
- The Pi 5's CPU has DotProd, so the modern NEON dot-product kernels apply. The Pi 4 does not, and uses the slower fallback.
- Memory is limited (1–8 GB depending on model). Plan quants accordingly: a Pi 5 with 8 GB can run 7B at Q4_K_M with margin.
- Storage is typically slow (SD card or USB-attached SSD). Cold-start times are dominated by disk read.
- Cross-compiling for the Pi from a faster machine is possible but the toolchain setup is finicky; native compilation on the Pi itself works fine for `Release` builds (under an hour).

For headless inference servers, a Pi 5 with 8 GB and a USB-attached NVMe is a reasonable budget option; expect a few tokens per second on a 7B Q4_K_M.

## C.5 RISC-V

RISC-V is the open-ISA architecture gaining traction in the open-hardware community and (slowly) in mainstream computing. Modern RISC-V chips with the V-extension (vector instructions) are starting to appear; ggml has RVV support in the CPU backend.

```
$ cmake -B build -DGGML_RVV=ON
$ cmake --build build -j
```

Notes:
- The RISC-V V-extension is a variable-length vector ISA (Chapter 10). The same binary runs on chips with different vector widths.
- RVV chips at the high end (Xuantie C910 and successors, BananaPi BPI-F3) achieve respectable performance on inference workloads.
- The toolchain is still immature relative to x86 and ARM; expect the occasional compiler oddity.
- The RISC-V community is small but motivated; if you find a bug, the fix often comes quickly.

For most readers, RISC-V is a future target rather than a current one. If you have a RISC-V board and want to play, ggml is one of the most-developed inference runtimes for it.

## C.6 AWS Graviton

Graviton 2, 3, and 4 are AWS's ARM-based server chips. They are interesting targets for ggml because the cost per token can be significantly lower than NVIDIA-based instances for some workloads.

A native build on a Graviton instance:

```
$ cmake -B build -DGGML_NATIVE=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS
$ cmake --build build -j
```

Notes:
- Graviton 3 and 4 have SVE (Scalable Vector Extension); ggml's SVE path applies.
- For large unquantized models (fp16) in prompt-processing-heavy workloads, OpenBLAS or KleidiAI gives substantial speedups.
- Per-vCPU performance varies across generations; benchmark on the specific instance type before committing capacity.
- For multi-tenant serving, vLLM is not yet as well-supported on ARM as on x86; ggml's Graviton path is sometimes the better choice for ARM-server deployments.

## C.7 Microcontrollers and embedded Linux

ggml on a microcontroller is at the edge of what's feasible. The library is portable enough to compile, but the resource budget (kilobytes to a few megabytes of RAM, slow CPUs without SIMD) is too tight for any model larger than a small classifier.

For embedded Linux (a Yocto-based image, a BusyBox system, an OpenWRT router with extra memory), a cross-compiled ggml works fine. The CPU may lack SIMD; ggml's scalar fallback runs but is slow.

For real microcontrollers (Cortex-M class), TensorFlow Lite Micro is the better tool. ggml is not designed for that scale.

## C.8 Cross-compilation considerations

Common across all the above:

**Reproducible builds.** Pin compiler versions, NDK versions, SDK versions. The same source on different toolchain versions can produce different binaries with different bug exposures. For shipped products, the toolchain version is part of the build artifact provenance.

**Architecture detection.** When `-DGGML_NATIVE=ON` is the wrong choice (because you are cross-compiling), explicit per-feature flags (`GGML_AVX2`, `GGML_NEON`, etc.) are the alternative. Set them based on the target's known capabilities.

**Static vs. dynamic linking.** For shipped binaries, static linking gives you a single artifact with no runtime dependencies. The cost is binary size; the benefit is operational simplicity. For libraries linked into other applications, dynamic linking is often the convention.

**Testing.** A cross-compiled binary has not been tested on the target until it has been tested on the target. CI for an exotic target needs an emulator (slow) or a physical device (logistically inconvenient). Set up at least one before promising production support.

**Debugging.** GDB works on all the targets above (with various pain levels). Address sanitizers work on most. The further you get from x86-Linux, the more of your debugging is by `printf`. Plan accordingly.

## C.9 A "lowest common denominator" build for distribution

If you want to ship one Linux binary that runs on a wide range of x86 hardware (back to Sandy Bridge, say), the canonical recipe is:

```
$ cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF \
    -DGGML_AVX=ON -DGGML_AVX2=ON \
    -DGGML_F16C=ON -DGGML_FMA=ON \
    -DGGML_SSE42=ON \
    -DGGML_OPENMP=OFF \
    -DBUILD_SHARED_LIBS=OFF
```

This produces a binary that requires AVX2 (a 2013 baseline) but no AVX-512. To include both AVX2 and AVX-512 paths in one binary, runtime dispatch is needed; the ggml build system has partial support but is not fully unified.

For ARM, the analogous recipe targets ARMv8.2 (Apple M1 baseline, fp16 arithmetic) without DotProd, with a separate optimized build for ARMv8.4+ (DotProd-equipped).

For maximum portability, ship multiple binaries and choose at install time. This is what `llama.cpp`'s release pipeline does.
