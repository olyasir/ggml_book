# Appendix A. C and C++ Idioms Used Throughout GGML

Reading ggml's source requires comfort with several C and C++ idioms that are uncommon in modern application code but standard in systems programming. This appendix is a reference for the patterns you will see repeatedly. Each entry names the idiom, shows it in context, and explains what it buys.

## A.1 The flexible array member

Used heavily for variable-length structures.

```c
struct ggml_cgraph {
    int n_nodes;
    int size;
    struct ggml_tensor * nodes[];   /* the flexible array member */
};
```

The `nodes[]` declaration with no size makes this struct have a "tail" whose length is determined at allocation time. You allocate `sizeof(ggml_cgraph) + size * sizeof(ggml_tensor*)` bytes and set `n_nodes`/`size` accordingly; the array is contiguous with the rest of the struct. One allocation instead of two; one cache line instead of two; one pointer to free.

The pattern is C99 standard. Earlier C used `nodes[1]` and over-allocated; that is the "struct hack" you may see in older code.

## A.2 X-macros for enum/string tables

Used everywhere an enum needs a corresponding string table.

```c
#define GGML_OP_TABLE \
    X(ADD,    "add") \
    X(MUL,    "mul") \
    X(MUL_MAT,"mul_mat") \
    /* ... */

enum ggml_op {
#define X(NAME, STR) GGML_OP_##NAME,
    GGML_OP_TABLE
#undef X
    GGML_OP_COUNT
};

static const char * GGML_OP_NAMES[] = {
#define X(NAME, STR) STR,
    GGML_OP_TABLE
#undef X
};
```

The same table generates the enum values and the string array. Add an entry once; both updates happen automatically. Without the X-macro pattern, the two would drift out of sync.

## A.3 Tagged unions

For variant types where the type is determined at runtime.

```c
struct gguf_kv {
    enum gguf_type type;
    union {
        uint8_t  u8;
        int32_t  i32;
        float    f32;
        struct gguf_string str;
        struct gguf_array  arr;
    } value;
};
```

The `type` field discriminates which member of the `union` is valid. Saves space when only one variant is ever active; requires care to always check `type` before reading `value`.

The C++ analogue (`std::variant`) is more type-safe but more verbose. ggml stays in C-shaped code.

## A.4 `_Generic` for type-dispatched macros

For the cases where the same macro should call different functions based on argument type.

```c
#define ggml_to_float(x) _Generic((x), \
    int8_t:  (float) (x), \
    int16_t: (float) (x), \
    int32_t: (float) (x), \
    float:   (x), \
    default: ggml_unsupported())
```

Compile-time type dispatch in C11. Less common than in C++ template-heavy code, but used in places where a single call site needs to handle several scalar types.

## A.5 The "init params" struct

For functions with many optional parameters, especially ones that may grow over time.

```c
struct ggml_init_params {
    size_t mem_size;
    void * mem_buffer;
    bool   no_alloc;
};

struct ggml_context * ggml_init(struct ggml_init_params params);
```

Pass-by-struct-value for parameters. Adding a field is ABI-compatible (struct grows, old callers' on-stack zero-init covers the new field with zero, which the function treats as the default). With a long parameter list, this would not be true.

A common variant is `ggml_X_default_params()`, returning a pre-filled struct that the caller modifies. Used heavily for `llama_context_params`, `llama_model_params`, etc.

## A.6 Opaque handles

Public API types are opaque pointers.

```c
typedef struct ggml_context * ggml_context_t;
typedef struct llama_model *  llama_model_t;
```

The struct is forward-declared in the header; the layout is private to the implementation. Callers can hold pointers, pass them around, free them, but cannot dereference into them.

This is what makes the C ABI stable across versions: the struct can grow, the layout can change, the field names can be renamed, and existing compiled callers continue to work.

## A.7 Function pointers as method tables

For the backend interface (Chapter 12).

```c
struct ggml_backend_i {
    const char * (*get_name)(ggml_backend_t);
    void         (*free)    (ggml_backend_t);
    enum ggml_status (*graph_compute)(ggml_backend_t, struct ggml_cgraph *);
    /* ... */
};

struct ggml_backend {
    struct ggml_backend_i iface;
    void * context;
};
```

Polymorphism via function pointers. Each concrete backend produces a `ggml_backend` instance whose `iface` holds the right function pointers and whose `context` is the backend-specific state. The framework calls through the `iface`; the concrete backend implements the methods.

This is how C does what C++ would do with virtual functions. The pattern is verbose but the costs and visibility are explicit.

## A.8 The single-translation-unit concession

Some files in ggml are very large — `ggml.c` and `ggml-cpu.c` in particular, both tens of thousands of lines.

The reason: the compiler can inline aggressively across functions in the same TU without LTO. For hot paths where a function-call boundary would be expensive, keeping everything in one file lets the compiler produce tighter code.

The cost is harder navigation. The convention partially compensates: every function's name encodes its op (`ggml_compute_forward_mul_mat`), so grep finds things quickly.

## A.9 Static-tabular dispatch

When a switch on a small enum gets large.

```c
static const struct ggml_type_traits type_traits[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32]   = { .type_name = "f32", /* ... */ },
    [GGML_TYPE_F16]   = { .type_name = "f16", /* ... */ },
    [GGML_TYPE_Q4_0]  = { .type_name = "q4_0", /* ... */ },
    /* ... */
};

const char * name = type_traits[type].type_name;
```

Designated initializers (C99) let you write the array out of order, indexed by enum value. The result is a constant table that maps enum to per-type data without a chain of if/else. Compiles to a single load.

## A.10 `assert` plus `static_assert`

Both are used extensively for invariants.

```c
assert(t->type == GGML_TYPE_F32);   /* runtime check */
static_assert(sizeof(block_q4_0) == 18, "wrong size"); /* compile-time check */
```

Runtime asserts are stripped in `Release` builds (`NDEBUG`). Static asserts cannot fail at runtime — they fail to compile. Use static asserts for facts that *must* hold (struct sizes, alignment); use runtime asserts for things you want to catch in debug builds.

## A.11 The `GGML_API` decorator

For symbols exported from the library.

```c
GGML_API struct ggml_tensor * ggml_add(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    struct ggml_tensor  * b);
```

Expands to `__declspec(dllexport)` on Windows, `__attribute__((visibility("default")))` on Linux/macOS, nothing in some builds. Marks a function as part of the public ABI; functions without it default to internal linkage in the right build configuration.

The pattern lets the library control what is exported without relying on link-time symbol stripping.

## A.12 Restrict pointers

Sparingly, in performance-critical code.

```c
void ggml_compute_forward_add_f32(
    const float * __restrict__ x,
    const float * __restrict__ y,
    float       * __restrict__ z,
    int64_t n);
```

`__restrict__` (or `restrict` in C99) tells the compiler that the pointers do not alias. Lets the compiler vectorize and reorder loads/stores more aggressively. Must be honest — if you call this with overlapping pointers, the behavior is undefined.

## A.13 Bit-tricks: nibble packing, sign extension

Quantization code lives on bit operations.

```c
const int low  = (qs[j]     ) & 0x0F;   /* low 4 bits */
const int high = (qs[j] >> 4) & 0x0F;   /* high 4 bits */
const int signed_low = low - 8;          /* center symmetric quant */
```

```c
const int8_t signed_extended = (int8_t)((uint8_t)code << 4) >> 4;
/* sign-extends a 4-bit signed code to 8 bits */
```

The patterns appear throughout the dequantize routines. Worth learning to read at a glance; the inner loops are dense with them.

## A.14 The `goto cleanup` pattern

For functions with multiple resource acquisitions and a single cleanup path.

```c
int load_something(void) {
    int ret = -1;
    void * a = malloc(...); if (!a) goto end;
    void * b = malloc(...); if (!b) goto cleanup_a;
    int fd  = open(...);    if (fd < 0) goto cleanup_b;
    /* ... use resources ... */
    ret = 0;
    close(fd);
cleanup_b: free(b);
cleanup_a: free(a);
end:       return ret;
}
```

Idiomatic C error handling. C++ handles this with RAII; in C, `goto` is the cleanest way to write it. ggml uses it where appropriate, especially in loaders.

## A.15 What ggml does *not* use

A few patterns that are conventional in modern C++ but absent (or rare) in ggml:

- **Exceptions.** ggml is C; `llama.cpp` is C++ but does not use exceptions. Errors are returned as enum values or NULL pointers.
- **Templates.** Some C++ code in `llama.cpp` uses templates lightly; the code prefers explicit specializations over heavy template metaprogramming.
- **Smart pointers.** `unique_ptr` and `shared_ptr` are rare. Resource lifetime is explicit.
- **Operator overloading.** Tensor operations are functions, not operators.
- **STL containers in hot paths.** `std::vector` shows up in setup code; the inner loops are arrays.

The style is "C with some C++ where useful." If you read ggml expecting modern idiomatic C++, you will find it idiosyncratic. If you read it as conservative systems C, the choices line up.

## A.16 Compiler diagnostics worth knowing

A few flags ggml's CI tends to use that are worth setting locally:

- `-Wall -Wextra -Wpedantic` — the standard "tell me about everything weird" flags.
- `-Wshadow` — warns about variable name shadowing. Catches subtle bugs.
- `-Wcast-align` — warns about pointer casts that increase alignment requirements.
- `-Wstrict-aliasing=2` — enforces strict aliasing rules. Important for the bit-tricks above.
- `-Werror=implicit-function-declaration` — catches missing prototypes.
- `-fsanitize=undefined,address` (debug builds) — runtime sanitizers. Catches a category of bugs that static analysis misses.

The `Release` build does not use sanitizers (they are slow), but a `Debug` build with sanitizers running through the test suite catches a significant fraction of regressions before they ship.
