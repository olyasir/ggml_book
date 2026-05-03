/*
 *  mini_gguf.c -- a minimal read-only GGUF v3 parser
 *
 *  Companion code for Chapter 5 of GGML in Practice.
 *
 *  Compile:  cc -O2 -o mini_gguf mini_gguf.c
 *  Use:      ./mini_gguf model.gguf
 *
 *  The program mmap's the file, walks the header, the metadata table,
 *  the tensor info table, and prints them in human-readable form.
 *  No external dependencies; works on Linux and macOS.
 */

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum gguf_type {
    G_U8 = 0, G_I8, G_U16, G_I16, G_U32, G_I32, G_F32, G_BOOL,
    G_STR, G_ARR, G_U64, G_I64, G_F64,
};

static const char * type_name(uint32_t t) {
    switch (t) {
    case G_U8:   return "u8";
    case G_I8:   return "i8";
    case G_U16:  return "u16";
    case G_I16:  return "i16";
    case G_U32:  return "u32";
    case G_I32:  return "i32";
    case G_F32:  return "f32";
    case G_BOOL: return "bool";
    case G_STR:  return "str";
    case G_ARR:  return "arr";
    case G_U64:  return "u64";
    case G_I64:  return "i64";
    case G_F64:  return "f64";
    default:     return "?";
    }
}

/* Names for the ggml_type codes used in tensor info. Subset of upstream;
 * unknown codes print as a number. Update as new types are added. */
static const char * ggml_type_name(uint32_t t) {
    switch (t) {
    case  0: return "F32";
    case  1: return "F16";
    case  2: return "Q4_0";
    case  3: return "Q4_1";
    case  6: return "Q5_0";
    case  7: return "Q5_1";
    case  8: return "Q8_0";
    case  9: return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 15: return "Q8_K";
    case 16: return "IQ2_XXS";
    case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";
    case 19: return "IQ1_S";
    case 20: return "IQ4_NL";
    case 21: return "IQ3_S";
    case 22: return "IQ2_S";
    case 23: return "IQ4_XS";
    case 24: return "I8";
    case 25: return "I16";
    case 26: return "I32";
    case 27: return "I64";
    case 28: return "F64";
    case 29: return "IQ1_M";
    case 30: return "BF16";
    default: {
        static char buf[16];
        snprintf(buf, sizeof(buf), "T%u", t);
        return buf;
    }
    }
}

typedef struct {
    const uint8_t * p;
    const uint8_t * end;
} cur_t;

static uint32_t rd_u32(cur_t * c) {
    uint32_t v;
    memcpy(&v, c->p, 4);
    c->p += 4;
    return v;
}

static uint64_t rd_u64(cur_t * c) {
    uint64_t v;
    memcpy(&v, c->p, 8);
    c->p += 8;
    return v;
}

static void rd_str(cur_t * c, const char ** out, uint64_t * len) {
    *len = rd_u64(c);
    *out = (const char *) c->p;
    c->p += *len;
}

/* Skip a metadata value of the given type. Recursive for arrays. */
static void skip_value(cur_t * c, uint32_t type) {
    switch (type) {
    case G_U8: case G_I8: case G_BOOL:    c->p += 1; break;
    case G_U16: case G_I16:               c->p += 2; break;
    case G_U32: case G_I32: case G_F32:   c->p += 4; break;
    case G_U64: case G_I64: case G_F64:   c->p += 8; break;
    case G_STR: { uint64_t n = rd_u64(c); c->p += n; break; }
    case G_ARR: {
        uint32_t etype = rd_u32(c);
        uint64_t n = rd_u64(c);
        for (uint64_t i = 0; i < n; i++) skip_value(c, etype);
        break;
    }
    default:
        fprintf(stderr, "unknown gguf type %u\n", type);
        exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s file.gguf\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }

    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); return 1; }
    const size_t fsize = st.st_size;

    const uint8_t * base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }

    cur_t c = { base, base + fsize };

    /* 1. header */
    if (memcmp(c.p, "GGUF", 4) != 0) {
        fprintf(stderr, "not a GGUF file (bad magic)\n");
        return 1;
    }
    c.p += 4;
    uint32_t version  = rd_u32(&c);
    uint64_t n_tensor = rd_u64(&c);
    uint64_t n_kv     = rd_u64(&c);
    printf("GGUF v%u  tensors=%llu  metadata=%llu  size=%.2f MB\n",
           version,
           (unsigned long long) n_tensor,
           (unsigned long long) n_kv,
           fsize / (1024.0 * 1024.0));
    printf("\n=== Metadata ===\n");

    /* 2. metadata */
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        const char * key;
        uint64_t klen;
        rd_str(&c, &key, &klen);
        uint32_t vtype = rd_u32(&c);

        printf("  %-44.*s [%-3s] ", (int) klen, key, type_name(vtype));

        switch (vtype) {
        case G_U8:   { uint8_t v = *c.p; c.p += 1; printf("= %u", v); break; }
        case G_I8:   { int8_t v; memcpy(&v, c.p, 1); c.p += 1; printf("= %d", v); break; }
        case G_BOOL: { uint8_t v = *c.p; c.p += 1; printf("= %s", v ? "true" : "false"); break; }
        case G_U16:  { uint16_t v; memcpy(&v, c.p, 2); c.p += 2; printf("= %u", v); break; }
        case G_I16:  { int16_t v; memcpy(&v, c.p, 2); c.p += 2; printf("= %d", v); break; }
        case G_U32:  { uint32_t v = rd_u32(&c); printf("= %u", v);
                       if (klen == strlen("general.alignment") &&
                           memcmp(key, "general.alignment", klen) == 0) {
                           alignment = v;
                       }
                       break; }
        case G_I32:  { int32_t v; memcpy(&v, c.p, 4); c.p += 4; printf("= %d", v); break; }
        case G_F32:  { float v; memcpy(&v, c.p, 4); c.p += 4; printf("= %g", (double) v); break; }
        case G_U64:  { uint64_t v = rd_u64(&c); printf("= %llu", (unsigned long long) v); break; }
        case G_I64:  { int64_t v; memcpy(&v, c.p, 8); c.p += 8; printf("= %lld", (long long) v); break; }
        case G_F64:  { double v; memcpy(&v, c.p, 8); c.p += 8; printf("= %g", v); break; }
        case G_STR: {
            const char * s; uint64_t n;
            rd_str(&c, &s, &n);
            uint64_t shown = n > 80 ? 80 : n;
            printf("= \"%.*s\"%s", (int) shown, s, n > 80 ? " ..." : "");
            break;
        }
        case G_ARR: {
            uint32_t etype = rd_u32(&c);
            uint64_t n = rd_u64(&c);
            printf("= [%llu of %s]", (unsigned long long) n, type_name(etype));
            for (uint64_t k = 0; k < n; k++) skip_value(&c, etype);
            break;
        }
        default:
            skip_value(&c, vtype);
            printf("(skipped)");
            break;
        }
        printf("\n");
    }

    /* 3. tensor info */
    typedef struct {
        const char * name;
        uint64_t nlen;
        uint32_t n_dims;
        uint64_t dims[4];
        uint32_t dtype;
        uint64_t offset;
    } tinfo_t;

    tinfo_t * ti = calloc(n_tensor, sizeof(tinfo_t));
    if (!ti) { perror("calloc"); return 1; }

    for (uint64_t i = 0; i < n_tensor; i++) {
        rd_str(&c, &ti[i].name, &ti[i].nlen);
        ti[i].n_dims = rd_u32(&c);
        for (uint32_t d = 0; d < ti[i].n_dims; d++) ti[i].dims[d] = rd_u64(&c);
        ti[i].dtype  = rd_u32(&c);
        ti[i].offset = rd_u64(&c);
    }

    /* 4. compute the start of the tensor data section (alignment-padded) */
    size_t header_end = (size_t) (c.p - base);
    size_t data_off   = (header_end + alignment - 1) & ~(alignment - 1);

    printf("\n=== Tensors (alignment=%llu, data starts at byte %zu) ===\n",
           (unsigned long long) alignment, data_off);
    printf("  %-44s  %-7s  %-22s  %-12s\n", "name", "dtype", "shape", "offset");
    for (uint64_t i = 0; i < n_tensor; i++) {
        char shape[64] = "";
        size_t pos = 0;
        for (uint32_t d = 0; d < ti[i].n_dims; d++) {
            pos += snprintf(shape + pos, sizeof(shape) - pos,
                            d == 0 ? "%llu" : "x%llu",
                            (unsigned long long) ti[i].dims[d]);
        }
        printf("  %-44.*s  %-7s  %-22s  %-12llu\n",
               (int) ti[i].nlen, ti[i].name,
               ggml_type_name(ti[i].dtype), shape,
               (unsigned long long) ti[i].offset);
    }

    free(ti);
    munmap((void *) base, fsize);
    close(fd);
    return 0;
}
