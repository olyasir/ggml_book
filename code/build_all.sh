#!/usr/bin/env bash
#
# build_all.sh -- build and smoke-test every standalone example.
#
# Skips 03_tiny_mlp (which needs ggml). Run that one separately
# after cloning ggml; see examples/03_tiny_mlp/README.md.

set -uo pipefail

cd "$(dirname "$0")"

GREEN='\033[0;32m'
RED='\033[0;31m'
RESET='\033[0m'

PASS=0
FAIL=0

build() {
    local name="$1"
    local dir="$2"
    echo
    echo "=== $name ==="
    pushd "$dir" >/dev/null
    if make >/dev/null 2>&1; then
        echo -e "${GREEN}build OK${RESET}"
        popd >/dev/null
        return 0
    else
        echo -e "${RED}BUILD FAILED${RESET}"
        make
        FAIL=$((FAIL + 1))
        popd >/dev/null
        return 1
    fi
}

run_test() {
    local name="$1"
    local dir="$2"
    local cmd="$3"
    pushd "$dir" >/dev/null
    if eval "$cmd" >/tmp/build_all_out 2>&1; then
        echo -e "${GREEN}test  OK${RESET}"
        tail -3 /tmp/build_all_out | sed 's/^/    /'
        PASS=$((PASS + 1))
    else
        echo -e "${RED}TEST FAILED${RESET}"
        cat /tmp/build_all_out
        FAIL=$((FAIL + 1))
    fi
    popd >/dev/null
}

# 05_mini_gguf: compile-only (no test file available without download)
build "examples/05_mini_gguf" "examples/05_mini_gguf" \
    && PASS=$((PASS + 1))

# 08_q3_toy: round-trip + vec_dot + imatrix checks
build "examples/08_q3_toy"        "examples/08_q3_toy"        \
    && run_test "examples/08_q3_toy" "examples/08_q3_toy" "./q3_toy"

# 10_simd_kernels: scalar + AVX2/AVX-512/NEON correctness + microbench
build "examples/10_simd_kernels"  "examples/10_simd_kernels"  \
    && run_test "examples/10_simd_kernels" "examples/10_simd_kernels" "./q4_0_dot"

# bench: harness with demo kernels
build "bench"                     "bench"                     \
    && run_test "bench"            "bench" "./bench_kernel"

echo
echo "===================="
printf 'Results: %b%d pass%b, %b%d fail%b\n' \
    "$GREEN" "$PASS" "$RESET" "$RED" "$FAIL" "$RESET"
echo "===================="
exit $FAIL
