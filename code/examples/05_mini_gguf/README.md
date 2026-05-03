# 05 — Minimal GGUF Reader

A ~200-line C program that mmap's a `.gguf` file, walks its header, metadata table, and tensor info table, and prints them in human-readable form. No dependencies beyond libc.

Companion to **Chapter 5** (Section 5.3).

## Build and run

```bash
make
./mini_gguf path/to/model.gguf
```

Sample output:

```
GGUF v3  tensors=124  metadata=24  size=10.50 MB

=== Metadata ===
  general.architecture                          [str] = "llama"
  general.name                                  [str] = "TinyStories-15M"
  general.alignment                             [u32] = 32
  llama.context_length                          [u32] = 256
  llama.embedding_length                        [u32] = 320
  ...

=== Tensors (alignment=32, data starts at byte 49568) ===
  name                                          dtype    shape                   offset
  token_embd.weight                             Q4_K_M   320x32000               0
  blk.0.attn_norm.weight                        F32      320                     20480
  ...
```

## What this demonstrates

- The GGUF wire format: header (24 bytes), metadata table, tensor info table, alignment padding, tensor data.
- `mmap`-based loading: the file is mapped once, never copied.
- Length-prefixed strings, type-tagged values, and length-prefixed arrays.
- The `general.alignment` key driving the tensor data section's offset.

## What it does NOT do

- Decode quantized tensor data (you would need `ggml-quants.c` for that — see `08_q3_toy/` for a self-contained example of quantization arithmetic).
- Write GGUF files (use `gguf-py` from the `llama.cpp` repo).
- Validate the file is well-formed (a corrupt file may crash the reader).
- Handle big-endian GGUF files.

## Where to get a sample model

```bash
# from the companion/ directory at the top of this repo
../../companion/fetch_models.sh tinystories
./mini_gguf ../../companion/models/tinystories-15M-Q4_K_M.gguf
```

Or any GGUF you already have on disk.
