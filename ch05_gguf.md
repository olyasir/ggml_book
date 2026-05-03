# Chapter 5. The GGUF File Format

A model file is the boundary between two worlds. On one side sits the ecosystem that produces models — Python notebooks, training clusters, Hugging Face uploads, fine-tuning pipelines, the world where weights are produced. On the other side sits the runtime that consumes them — C and C++ code, edge devices, embedded applications, the world where weights are read. The file format is what crosses that boundary. If it is well designed, the consumer side can be small, fast, and self-contained. If it is poorly designed, the consumer side has to embed half of Python before it can read its own weights.

GGUF — *GGML Unified Format* — is ggml's answer. It is the file format you will interact with for every model you load. This chapter takes it apart. We will look at the predecessors that did not survive, walk the byte layout end-to-end, build a minimal reader from scratch in C, and tour the tooling that produces and inspects GGUF files. By the end you should be able to read any `.gguf` file with a hex editor and know what every byte is for.

## 5.1 Three formats, two retired

The path to GGUF runs through two predecessors that ggml has shed. Knowing about them is occasionally useful — old issue threads still reference them — but more importantly, knowing why they were replaced is a small lesson in the design of formats that cross language boundaries.

**GGML (the original format).** The first model files used by `whisper.cpp` and early `llama.cpp` were called, confusingly, GGML files — the same name as the library. The format was a header followed by tensor blobs: magic number, hyperparameters as a fixed C struct, then tensors in a known order. It worked, but the fixed struct meant that any change to the model — adding a hyperparameter, supporting a new architecture — required a new format version and a rebuild of every reader. The format encoded its schema by *position*, and position is the most fragile possible schema.

**GGJT.** The second iteration replaced the magic number to distinguish itself, added some alignment requirements so that tensor data could be `mmap`ed efficiently, and reorganized the tensor table for forward compatibility. It was an improvement, but the schema was still positional. New architectures meant new format versions. The community was producing a steady stream of GGJTv1, GGJTv2, GGJTv3 files, and tools were forever guessing which version they had in front of them.

**GGUF.** The current format, introduced in mid-2023, takes the lesson and inverts it. Instead of a fixed schema, GGUF uses a key-value metadata table at the top of the file. Adding a new hyperparameter does not change the format; it adds a key. Adding a new model architecture does not change the format; it stores the architecture name as a string and lets the reader pick how to interpret the rest. The format itself has not needed a breaking version bump in years, and the readers in `llama.cpp`, `whisper.cpp`, and the various third-party tools all read the same file without coordinated rebuilds.

The only "version 3" you will see in the wild is GGUF version 3. Older `.gguf` v1 and v2 files exist but are uncommon enough that this book will write only against v3.

> **Note: file extension and detection.**
>
> GGUF files use the `.gguf` extension by convention, but the file format can be detected by the four-byte magic at the start: the ASCII letters `G`, `G`, `U`, `F`. If you ever see a tool print `not a GGUF file` for a file that is, in fact, a GGUF file, the most common cause is a partial download — the magic is intact, but the file was truncated mid-tensor and `mmap` returns short-read errors during traversal.

## 5.2 The wire format, from the top

A GGUF file is, in order:

```
   ┌─────────────────────────────────────────────────────────┐
   │ 1. Header  (4 + 4 + 8 + 8 = 24 bytes, fixed)            │
   │     magic   "GGUF"      (4 bytes)                       │
   │     version  uint32     (4 bytes, currently 3)          │
   │     tensor_count   uint64                               │
   │     metadata_kv_count uint64                            │
   ├─────────────────────────────────────────────────────────┤
   │ 2. Metadata  (variable; metadata_kv_count entries)      │
   │     each entry:                                         │
   │       key:    string                                    │
   │       type:   uint32 (one of GGUF_TYPE_*)               │
   │       value:  bytes (depends on type)                   │
   ├─────────────────────────────────────────────────────────┤
   │ 3. Tensor info  (variable; tensor_count entries)        │
   │     each entry:                                         │
   │       name:        string                               │
   │       n_dims:      uint32                               │
   │       dims[n_dims]: uint64 each                         │
   │       dtype:       uint32 (a ggml_type)                 │
   │       offset:      uint64 (relative to tensor data area)│
   ├─────────────────────────────────────────────────────────┤
   │ 4. Padding to alignment                                 │
   ├─────────────────────────────────────────────────────────┤
   │ 5. Tensor data  (the bulk; bytes laid out per offsets)  │
   └─────────────────────────────────────────────────────────┘
```

That is the entire format. Let us go through each section in detail.

### 5.2.1 Header

Twenty-four bytes, fixed. The magic is ASCII `G G U F`, which on a little-endian machine reads as `0x46554747` if you load it as a `uint32_t`. The version is `3` for any file produced in the last couple of years.

`tensor_count` is the number of tensors in the file. For Llama-3-8B, this is somewhere around 290 — embedding, output projection, plus per-layer weights for 32 layers. `metadata_kv_count` is the number of metadata entries, typically a few hundred (a couple of dozen general entries plus the tokenizer's vocabulary).

All multi-byte integers in the file are little-endian. There is a "big-endian GGUF" variant for systems that need it (the magic is `GGUF` but the bytes are laid out big-endian), and the format supports it via a metadata key, but if you have not specifically asked for big-endian, you do not have it. We will assume little-endian throughout.

### 5.2.2 Metadata

The metadata section is the part that gives GGUF its forward compatibility. Each entry is a string key, a type tag, and a value whose bytes depend on the type tag.

A *string* in GGUF is a `uint64` length followed by that many UTF-8 bytes. There is no null terminator and no Pascal-style packing trick; just length-prefixed bytes.

The type tags are an enum:

```
GGUF_TYPE_UINT8   = 0
GGUF_TYPE_INT8    = 1
GGUF_TYPE_UINT16  = 2
GGUF_TYPE_INT16   = 3
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_UINT64  = 10
GGUF_TYPE_INT64   = 11
GGUF_TYPE_FLOAT64 = 12
```

For the scalar types, the value is just the bytes of the scalar in little-endian. For `BOOL`, the value is one byte (0 or 1).

For `STRING`, the value is a length-prefixed UTF-8 string as above.

For `ARRAY`, the value is:

```
   element_type:  uint32 (one of the GGUF_TYPE_* values)
   element_count: uint64
   elements:      element_count values, each formatted as the type says
```

Arrays cannot be of arrays, in the file format. (A practical limitation that matters mostly for tokenizer vocabularies, where a 128k-string array is laid out as 128k length-prefixed strings concatenated end to end.)

The convention for keys is a dotted, hierarchical naming scheme:

- `general.*` — applies to any model.
- `tokenizer.ggml.*` — applies to the tokenizer.
- `<arch>.*` — applies to a specific architecture, where `<arch>` is the value of `general.architecture` (e.g., `llama`, `qwen2`, `gemma3`, `phi3`).

A representative subset of what you will see in a Llama-3 GGUF:

```
general.architecture            = "llama"               (string)
general.name                    = "Meta-Llama-3-8B-Instruct"  (string)
general.file_type               = 15                    (uint32, encoding the quant)
general.quantization_version    = 2                     (uint32)
general.alignment               = 32                    (uint32)

llama.context_length            = 8192                  (uint32)
llama.embedding_length          = 4096                  (uint32)
llama.block_count               = 32                    (uint32)
llama.feed_forward_length       = 14336                 (uint32)
llama.attention.head_count      = 32                    (uint32)
llama.attention.head_count_kv   = 8                     (uint32)
llama.attention.layer_norm_rms_epsilon = 0.00001        (float32)
llama.rope.dimension_count      = 128                   (uint32)
llama.rope.freq_base            = 500000.0              (float32)

tokenizer.ggml.model            = "gpt2"                (string)
tokenizer.ggml.tokens           = ["!", ...]            (array of string, ~128k entries)
tokenizer.ggml.merges           = [...]                 (array of string, BPE merges)
tokenizer.ggml.bos_token_id     = 128000                (uint32)
tokenizer.ggml.eos_token_id     = 128009                (uint32)
```

Three keys deserve a closer look.

`general.architecture` is the string the runtime uses to dispatch to a specific model implementation. `llama.cpp` reads it, looks up the architecture in a registry, and selects the graph-building function for that architecture. New architectures are added by adding a string and a graph-builder; no format change is needed.

`general.alignment` is the byte alignment for the tensor data section. Typically 32, sometimes 64. It exists so that hardware that requires aligned loads (some GPU memcpy, some SIMD code) can mmap the file and access tensors directly without an extra copy. We will see how it is used in Section 5.2.4.

`general.file_type` is an integer encoding the dominant quantization format. It is informational — the actual dtype of each tensor is in the tensor info table — but it is what tools like `gguf-dump` print as "this is a Q4_K_M model." The mapping from integer to format name lives in the converter and in `llama.cpp`.

> **Tip: read the metadata before you debug anything.**
>
> If a model "doesn't work right" — produces gibberish, fails to load, gets shapes wrong — the fastest first step is to dump its metadata and read it. `gguf-dump --no-tensors model.gguf` (from the `gguf-py` package, distributed with `llama.cpp`) prints the entire metadata table. Roughly half of "broken model" issues turn out to be a wrong `general.architecture`, a mismatched `tokenizer.ggml.model`, or a quantization version the runtime doesn't support yet.

### 5.2.3 Tensor info

After the metadata, the tensor info table lists `tensor_count` entries, each describing one tensor. Each entry is:

```
   name:    string
   n_dims:  uint32
   dims:    uint64[n_dims]            // shape, ne[0] first
   dtype:   uint32                    // a ggml_type
   offset:  uint64                    // bytes into tensor data section
```

The `name` is the tensor's identifier in the model's graph. Naming conventions are by-architecture: for Llama, names follow a pattern like `blk.0.attn_q.weight`, `blk.0.attn_k.weight`, `blk.0.ffn_gate.weight`, `output.weight`. The runtime walks this table at load time and matches names to graph nodes.

`n_dims` is at most 4 — the same `GGML_MAX_DIMS` we saw in Chapter 3. The `dims` array gives the shape with `ne[0]` (the contiguous innermost dim) first.

`dtype` is the integer code for a `ggml_type`. The codes are stable; we will see the full list in Chapter 7.

`offset` is the position of the tensor's first byte, measured *relative to the start of the tensor data section* — not the start of the file. The tensor data section starts after section 4 (the alignment padding); given a base pointer to that section, `tensor_base + offset` is the first byte of the tensor's data. The size of the tensor's data is implied by the dtype and the shape.

Note what is *not* in the tensor info: there is no per-tensor metadata for things like quantization scales, importance matrices, or tensor-specific hyperparameters. All of that is either embedded in the tensor's data (for K-quants, the scales live inside the block layout — see Chapter 7) or stored in the file's top-level metadata.

### 5.2.4 The padding and the data section

Between the end of the tensor info table and the start of the tensor data, GGUF inserts enough zero bytes to align the start of tensor data to `general.alignment`. Within the tensor data section, every tensor begins at an offset that is a multiple of `general.alignment`. This is what lets the runtime `mmap` the file and hand a pointer directly to a SIMD kernel without intermediate copying — alignment is preserved by construction.

The contents of the tensor data section are the raw bytes of every tensor, packed end-to-end with alignment padding between them. There is no per-tensor header in this section; the offsets and sizes you need are entirely in the tensor info table at the top of the file.

For a Q4_K_M Llama-3-8B file, the tensor data section is roughly 4.5 GB, and the metadata + tensor info above it is a few megabytes. The "small thing at the front, huge thing at the back" layout is intentional: a reader that wants to do anything other than a full load — say, dump the metadata, list tensors, copy a single tensor, change a metadata field — only needs to read the first few megabytes.

## 5.3 A minimal GGUF reader, in C

To make this concrete, let us write a reader. The goal is the smallest C program that can open a GGUF file, read the metadata table, list the tensors, and hand a `mmap`-backed pointer to any tensor's data on request. This is roughly 150 lines, and most of it is bookkeeping.

```c
/*  mini_gguf.c  —  a minimal read-only GGUF v3 parser
 *
 *  Compile:  cc -O2 -o mini_gguf mini_gguf.c
 *  Use:      ./mini_gguf model.gguf
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

enum gguf_type {
    G_U8=0, G_I8, G_U16, G_I16, G_U32, G_I32, G_F32, G_BOOL,
    G_STR, G_ARR, G_U64, G_I64, G_F64,
};

/* A simple cursor over the mapped file. */
typedef struct { const uint8_t * p; const uint8_t * end; } cur_t;

static uint32_t rd_u32(cur_t * c) {
    uint32_t v; memcpy(&v, c->p, 4); c->p += 4; return v;
}
static uint64_t rd_u64(cur_t * c) {
    uint64_t v; memcpy(&v, c->p, 8); c->p += 8; return v;
}
static void rd_str(cur_t * c, const char ** out, uint64_t * len) {
    *len = rd_u64(c);
    *out = (const char *) c->p;
    c->p += *len;
}

/* Skip a metadata value of the given type (recursive for arrays). */
static void skip_value(cur_t * c, uint32_t type) {
    switch (type) {
    case G_U8: case G_I8: case G_BOOL:    c->p += 1; break;
    case G_U16: case G_I16:               c->p += 2; break;
    case G_U32: case G_I32: case G_F32:   c->p += 4; break;
    case G_U64: case G_I64: case G_F64:   c->p += 8; break;
    case G_STR: { uint64_t n = rd_u64(c); c->p += n; break; }
    case G_ARR: {
        uint32_t etype = rd_u32(c);
        uint64_t n     = rd_u64(c);
        for (uint64_t i = 0; i < n; i++) skip_value(c, etype);
        break;
    }
    default: fprintf(stderr, "unknown gguf type %u\n", type); exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s file.gguf\n", argv[0]); return 1; }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }

    struct stat st; fstat(fd, &st);
    const size_t fsize = st.st_size;
    const uint8_t * base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }

    cur_t c = { base, base + fsize };

    /* 1. header */
    if (memcmp(c.p, "GGUF", 4) != 0) { fprintf(stderr, "not a GGUF file\n"); return 1; }
    c.p += 4;
    uint32_t version  = rd_u32(&c);
    uint64_t n_tensor = rd_u64(&c);
    uint64_t n_kv     = rd_u64(&c);
    printf("GGUF v%u  tensors=%llu  metadata=%llu\n",
           version,
           (unsigned long long) n_tensor,
           (unsigned long long) n_kv);

    /* 2. metadata — print scalar values, summarize arrays */
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        const char * key; uint64_t klen;
        rd_str(&c, &key, &klen);
        uint32_t vtype = rd_u32(&c);

        printf("  %.*s  (type %u)", (int) klen, key, vtype);

        switch (vtype) {
        case G_U32: { uint32_t v = rd_u32(&c); printf(" = %u", v);
                      if (klen == strlen("general.alignment") &&
                          memcmp(key, "general.alignment", klen) == 0) {
                          alignment = v;
                      } break; }
        case G_F32: { float v;  memcpy(&v, c.p, 4); c.p += 4; printf(" = %g", v); break; }
        case G_STR: { const char * s; uint64_t n; rd_str(&c, &s, &n);
                      printf(" = \"%.*s\"", (int) (n > 60 ? 60 : n), s);
                      if (n > 60) printf(" …"); break; }
        default: skip_value(&c, vtype); printf(" (skipped)"); break;
        }
        printf("\n");
    }

    /* 3. tensor info */
    typedef struct {
        const char * name; uint64_t nlen;
        uint32_t n_dims;
        uint64_t dims[4];
        uint32_t dtype;
        uint64_t offset;
    } tinfo_t;
    tinfo_t * ti = calloc(n_tensor, sizeof(tinfo_t));

    for (uint64_t i = 0; i < n_tensor; i++) {
        rd_str(&c, &ti[i].name, &ti[i].nlen);
        ti[i].n_dims = rd_u32(&c);
        for (uint32_t d = 0; d < ti[i].n_dims; d++) ti[i].dims[d] = rd_u64(&c);
        ti[i].dtype  = rd_u32(&c);
        ti[i].offset = rd_u64(&c);
    }

    /* 4. align to data section */
    size_t header_end = (size_t) (c.p - base);
    size_t data_off   = (header_end + alignment - 1) & ~(alignment - 1);
    const uint8_t * tdata = base + data_off;

    /* 5. dump tensor table */
    printf("\n%-40s  %-6s  %-20s  %-10s  %s\n",
           "name", "dtype", "shape", "offset", "ptr");
    for (uint64_t i = 0; i < n_tensor; i++) {
        char shape[64] = ""; size_t pos = 0;
        for (uint32_t d = 0; d < ti[i].n_dims; d++) {
            pos += snprintf(shape + pos, sizeof(shape) - pos,
                            d == 0 ? "%llu" : "x%llu",
                            (unsigned long long) ti[i].dims[d]);
        }
        printf("  %-40.*s  %-6u  %-20s  %-10llu  %p\n",
               (int) ti[i].nlen, ti[i].name, ti[i].dtype, shape,
               (unsigned long long) ti[i].offset,
               (const void *) (tdata + ti[i].offset));
    }

    free(ti);
    munmap((void *) base, fsize);
    close(fd);
    return 0;
}
```

### 5.3.1 mmap and the tensor info loop

Two parts of this program are worth slowing down for: the single `mmap` call that opens the file for the rest of the program, and the per-tensor loop that walks the tensor info table. Everything else is byte-pushing.

#### A short detour into `mmap`

The line that gives the rest of the code its working surface is

```c
const uint8_t * base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
```

The contract is simple to state and easy to misread. After the call, `base` is a pointer such that `base[i]` is the *i*-th byte of the file. The whole file — all four-and-a-half gigabytes of a Q4_K_M Llama-3 — is now visible in the process's address space, and you can index into it like an ordinary array.

What does *not* happen is the interesting part. The kernel does not read four-and-a-half gigabytes from disk. It does not allocate four-and-a-half gigabytes of physical memory. All it does is record, in the page tables for this process, that the address range starting at `base` is backed by this file. Disk is touched only when you dereference a pointer in that range: the CPU traps on a page that has not been loaded yet, the kernel fault handler reads the corresponding 4 KB page from disk into the page cache, fixes up the page table, and your dereference completes. If you only ever read the metadata and the tensor info table — the first few megabytes — only those few pages are ever brought in, no matter how big the file is. This is *demand paging*, and it is what makes GGUF's "header at the front, weights at the back" layout cheap to inspect.

The second property that makes `mmap` essential rather than merely convenient is eviction. Because the kernel knows where each page came from on disk, it can drop pages from RAM under memory pressure and re-fault them in later if you touch them again. A 4 GB file mapped on a machine with 8 GB of RAM does not "consume" 4 GB in any committed sense — it consumes whatever portion you actually walk through, and the rest evaporates as soon as the kernel needs the pages for something else. Two processes mapping the same model file share the same physical pages, so the second `llama-cli` you start pays essentially no memory cost for the weights.

The flags used here are the conservative ones for a reader. `PROT_READ` makes the mapping read-only; any attempt to write through `base` is a segfault. `MAP_PRIVATE` says that *if* the mapping were writable, writes would be copy-on-write into anonymous pages and would never propagate back to the file. Together they guarantee we cannot accidentally damage the model. The `0` at the end is the offset within the file at which the mapping begins; we want byte zero. On Windows the equivalent dance is `CreateFileMapping` followed by `MapViewOfFile`, which is why most cross-platform loaders wrap this call in a thin abstraction.

The reason GGUF goes to the trouble of aligning the tensor data section to 32 (or 64) bytes is precisely so that the pointer `tdata + ti[i].offset` is suitable for direct use by aligned SIMD loads. With the file mmapped and the data aligned, a quantization kernel can read the raw bytes of a tensor straight out of the page cache. There is no `read()` call, no userspace buffer, no `memcpy` from disk into a heap allocation — *the pointer is the data*. This is the property that the rest of the ggml stack quietly depends on.

When the program is done it calls `munmap(base, fsize)` to drop the mapping. Forgetting that call leaks address space (not RAM, since the kernel reclaims pages on process exit anyway), but it is good hygiene in any program that opens more than one file in its lifetime.

#### The tensor info loop, line by line

By the time control reaches

```c
for (uint64_t i = 0; i < n_tensor; i++) {
    rd_str(&c, &ti[i].name, &ti[i].nlen);
    ti[i].n_dims = rd_u32(&c);
    for (uint32_t d = 0; d < ti[i].n_dims; d++) ti[i].dims[d] = rd_u64(&c);
    ti[i].dtype  = rd_u32(&c);
    ti[i].offset = rd_u64(&c);
}
```

the cursor `c.p` has been advanced past the magic, the version, the two counts, and the entire key-value metadata block, and now sits on the first byte of the tensor info table. The table is exactly `n_tensor` variable-length records placed back to back — no separator, no per-record length prefix at the table level. The reader knows to stop after `n_tensor` iterations because that count came from the header.

Each record describes one tensor and is parsed in five steps.

`rd_str(&c, &ti[i].name, &ti[i].nlen)` reads the tensor's name. In GGUF a string is a length-prefixed UTF-8 blob: an 8-byte little-endian length followed by that many bytes, with no NUL terminator. Two details matter here. First, `ti[i].name` is set to a pointer *into the mapped region*, not to a freshly allocated buffer; `rd_str` does not copy. Second, the length is carried separately in `nlen`, so when we eventually print a name we use `printf("%.*s", (int) ti[i].nlen, ti[i].name)` to honor it. The whole loop never copies a single byte of name data — the `tinfo_t` records are just bookmarks back into the file.

`ti[i].n_dims = rd_u32(&c)` reads the rank of the tensor. GGUF caps this at 4, the same `GGML_MAX_DIMS` that ggml itself uses, which is why `tinfo_t` declares `dims[4]`. The inner `for` loop then reads exactly `n_dims` 64-bit dimensions. The slots beyond `n_dims` stay as the zero that `calloc` left them. A 2-D weight matrix like `token_embd.weight` shows up as `dims[0]=320, dims[1]=32000, dims[2..3]=0`.

`ti[i].dtype = rd_u32(&c)` reads the storage dtype. This is the `ggml_type` enum: `0` is F32, `1` is F16, `2` is Q4_0, `12` is Q4_K, and so on. Chapter 7 enumerates the full set. The reader does not need to understand the dtypes in order to walk the table — it only needs to remember the value. The byte size of a tensor depends on both the shape and the dtype's row-block layout, which is information we do not need until we actually want to dequantize.

`ti[i].offset = rd_u64(&c)` reads the tensor's offset *within the data section*, not within the file. This is a deliberate choice: it lets the format tolerate small whole-file rewrites without recomputing every per-tensor offset. Insert a few bytes of metadata at the front, recompute `data_off` once at load time, and every `tdata + ti[i].offset` keeps pointing at the right bytes. The per-tensor offsets are independent of whatever lives above the data section.

After the five reads, the cursor has advanced by exactly the size of the record — variable, because the name length varies — and is positioned on the first byte of the next record. No bookkeeping is needed beyond letting the cursor walk forward; the schema is self-synchronizing in the same way the metadata block was.

A subtle point about cost: the loop allocates `n_tensor * sizeof(tinfo_t)` bytes on the heap, which for a 700-tensor model is about 50 KB, and otherwise touches only the few pages of the mapped file that hold the tensor info table. Tensor *data* is never read in this loop. That is why the program prints its table essentially instantly even on a 70 B parameter file: the giant tail of the file is in the mapping but unbrowsed, and the kernel never had any reason to fetch it.

This is enough to read any well-formed GGUF v3 file. Run it on the TinyStories file from Chapter 2:

```
$ ./mini_gguf models/tinystories-15M-Q4_K_M.gguf
GGUF v3  tensors=124  metadata=24
  general.architecture  (type 8) = "llama"
  general.name          (type 8) = "TinyStories-15M"
  general.alignment     (type 4) = 32
  ...
                                  name  dtype  shape    offset      ptr
  token_embd.weight                       12   320x32000  0          0x10428a000
  blk.0.attn_norm.weight                   0   320        ...
  ...
```

A few hundred lines of C, no library, no dependencies, and you have a working reader for the format that backs every model in the ggml ecosystem. The same code works on Linux, macOS, and (with a `MapViewOfFile`-shaped substitute for `mmap`) on Windows.

The reader does *not* know how to decode quantized tensor data — for that, you would need the dequantization routines from `ggml-quants.c`, which is the subject of Chapter 7. But the structural part of the format, the part that lets you discover what is in a file, is genuinely this small.

> **Going Deeper: why no checksums?**
>
> A frequent question on the issue tracker: GGUF has no per-tensor checksum, no whole-file checksum, no signature. A corrupted weight file simply produces wrong outputs, sometimes silently. There has been discussion of adding optional checksums, but the case against has held: a checksum mostly catches errors that the filesystem already catches (and on a sound filesystem, doesn't catch errors the filesystem doesn't already catch), it adds load time, and it duplicates a job that signing tools like `cosign` and `sha256sum` do better. The current convention is that distributors of GGUF files publish a SHA-256 alongside the file; the runtime trusts what it loads. If you operate in an environment where you need cryptographic guarantees about model provenance, run a checksum at download time and again at load time, separately from the runtime. We will revisit this in Chapter 19's discussion of supply chain.

## 5.4 Tools that produce and inspect GGUF

There are three pieces of tooling you will interact with most.

**`convert_hf_to_gguf.py`**, distributed with `llama.cpp`, is the canonical converter from a Hugging Face model directory to a GGUF file. It reads `config.json`, `tokenizer.json`, and the `.safetensors` weight files, decides which architecture they correspond to, and writes a GGUF file with the right metadata keys, the right tensor names, and the weights converted to fp16 or fp32 (the converter does not quantize; that is a separate step). The script has a per-architecture class structure: adding support for a new architecture means adding a subclass that knows the architecture's hyperparameter names, tensor name conventions, and any architecture-specific quirks. We will see this in Chapter 16.

**`llama-quantize`**, also from `llama.cpp`, takes an unquantized GGUF (typically fp16) and produces a quantized one. It walks the tensor table, applies the chosen quantization to each weight tensor, leaves a small set of "sensitive" tensors (output projection, embedding) at higher precision per the recipe, and writes a new GGUF. The quant level is the second argument: `Q4_0`, `Q4_K_M`, `Q5_K_S`, `Q8_0`, `IQ2_XS`, etc. Chapter 7 enumerates these.

**`gguf-dump`** (from the `gguf-py` package, in `llama.cpp/gguf-py/`) is the inspection tool. It prints the metadata, the tensor table, and optionally a hex dump of any tensor. Three flags worth knowing: `--no-tensors` skips the tensor list (useful when there are thousands), `--json` produces machine-readable output, and `--data` prints raw tensor bytes (rarely useful but occasionally diagnostic).

The Python package `gguf` is what we recommend for any tool that needs to read or *write* GGUF files outside the C/C++ ecosystem. It is a few hundred lines of Python and gives you the same primitives as the C reader above — open a file, walk metadata, walk tensors — plus a `GGUFWriter` class for emitting new files. The conversion script we mentioned uses it.

> **Tip: a tiny round-trip test.**
>
> A useful sanity check on a converter or a quantizer is to:
>
> 1. Load a GGUF file with `gguf-py`.
> 2. Walk every tensor and write its `name`, `shape`, `dtype`, and SHA-256 of its bytes.
> 3. Run the same walk through `mini_gguf` (the reader from Section 5.3, with a small SHA-256 routine added).
>
> The two listings should agree exactly. If they differ, you have either a bug in one reader, an alignment misunderstanding, or a corrupt file. This test pays for itself the first time it catches a converter bug before the model is published.

## 5.5 What changes (and what doesn't) when a new model architecture appears

Because GGUF is key-value, adding support for a new model architecture in the file format is a non-event. The new architecture writes its hyperparameters under a new prefix (`gemma3.attention.head_count`, `qwen2.expert_count`), names its tensors with whatever convention it likes, and the file is structurally identical to every other GGUF.

The work happens elsewhere. The converter needs a new class. The runtime — `llama.cpp` or whatever consumes the file — needs a graph-builder for the new architecture. The tokenizer may need new logic. But none of this touches the file format.

This is the practical payoff of a key-value schema. A typical month sees several new model architectures land in `llama.cpp`, and the GGUF format is unchanged through all of them. We will follow one such addition end-to-end in Chapter 16, when the llama.cpp deep-dive walks through "adding a new model" using a recent PR.

## 5.6 Where we are

You have seen, in three chapters of Part I:

- The tensor and graph abstractions (Chapter 3).
- How memory is managed at runtime, both for activations and for weights (Chapter 4).
- The file format that the runtime reads (Chapter 5).

These are the structural pieces. From here, the book starts looking at *what's in the bytes* — first quantization (Part III, three chapters), then the SIMD code that consumes those bytes on a CPU (Part IV, three chapters), then the heterogeneous backends that consume them on GPUs and accelerators (Part V, three chapters). Each of these has been implicit in this part and now gets explicit.

The next chapter starts that work from arithmetic first principles. Before we look at how Q4_K_M is laid out in memory, we need a clear, simple picture of what quantization *is*: where the precision goes, what calibration buys you, and why a 4-bit weight can ever be a useful approximation of a 16-bit one.

---

## Sidebars

> **Note: GGUF and the Hugging Face hub.**
>
> A growing number of models on the Hugging Face hub publish a GGUF version directly, often by community converters whose names you will recognize from `llama.cpp` issue threads. These files are routinely uploaded *alongside* the original `.safetensors`, not instead of them, because the GGUF is for runtime and the safetensors are for further fine-tuning or research. Trust the conversion only if you trust the converter; the hub does not validate that a GGUF in a repo's `gguf` directory actually corresponds to the safetensors in the same repo's root. We discuss safe ingestion patterns in Chapter 19.

> **Warning: do not edit a GGUF file in place without understanding alignment.**
>
> A common mistake when patching metadata: a writer changes the value of, say, `general.name` from `"foo"` to `"foo-v2"`. The metadata section grew by 3 bytes. The tensor data section's start offset is now wrong, and the tensor offsets stored in the tensor info section are relative to the *old* start. Patch the metadata in place by either (a) using `gguf-py`'s `GGUFWriter` to rewrite the whole file, or (b) editing only fields that are the same length as the old value (most numeric fields qualify; strings rarely do). Do not assume your hex editor knows what's going on.

> **Going Deeper: streaming GGUF writers.**
>
> The format's "metadata first, tensors last" layout has one inconvenience for writers: you need to know, when writing the tensor info table, the *offsets* into the tensor data section that comes after. The straightforward way is two passes — first compute total sizes, then write — which means you cannot stream a write directly to a pipe. The `GGUFWriter` in `gguf-py` does the two-pass dance for you. If you ever find yourself implementing a writer in another language, expect to do the same; do not try to "fix" the format to support single-pass writes, because the layout is the same layout that lets the *reader* be small and `mmap`-friendly.

---

## Exercises

1. **Build the reader.** Compile and run `mini_gguf.c` from Section 5.3 against the TinyStories model and at least one larger GGUF file you have on disk. Confirm the metadata and tensor table match what `gguf-dump` reports.

2. **Find an unfamiliar key.** In the metadata of a Llama-3 GGUF, find one key that you do not recognize. Look it up: read the GGUF specification (`docs/gguf.md` in `llama.cpp`) and find the first PR that introduced it. Write a one-paragraph explanation of what it does and which architecture(s) consume it.

3. **Patch a string safely.** Using `gguf-py`, write a 20-line Python script that loads a GGUF, changes `general.name` to a new string of your choice (any length), and writes a new GGUF. Verify that `mini_gguf` can read it. Confirm that the tensor data is bit-identical to the original.

4. **Hex-dump a tensor.** Pick a small tensor — an `attn_norm` is a good choice; they are tiny — and use the offset from the tensor info table plus the alignment-padded start of the tensor data section to compute the absolute file offset. Read those bytes with `xxd` or `hexdump -C` and verify that the size matches the dtype and shape. Bonus: for an fp32 tensor, interpret the bytes as floats and check they look like a normalization weight (small, around 1.0).

5. **Round-trip a quantized GGUF.** Run `llama-quantize` on the TinyStories fp16 file (you may need to convert from HF first) at three quants — Q8_0, Q4_K_M, IQ2_XS — and compare the file sizes. The ratios should match the bytes-per-weight of each quant, which we will compute formally in Chapter 7. Predict the perplexities; we will measure them in the exercises of Chapter 7.
