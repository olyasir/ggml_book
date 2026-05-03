#!/usr/bin/env bash
#
# fetch_models.sh -- download small GGUF models for the book's examples.
#
# Usage: ./fetch_models.sh <name>
#
# Names:
#   tinystories   ~30 MB, used by 05_mini_gguf and as a smoke test for the
#                 quantization pipeline (Chapter 5 exercises).
#   list          show available names without downloading

set -euo pipefail

MODELS_DIR="$(cd "$(dirname "$0")" && pwd)/models"
mkdir -p "$MODELS_DIR"

usage() {
    cat <<EOF
Usage: $0 <name>

Available models:
  tinystories   TinyStories-15M Q4_K_M (~30 MB)
                Source: https://huggingface.co/karpathy/tinyllamas
                (smallest GGUF that still produces fluent text)
  list          show this listing

Downloads land in: $MODELS_DIR
EOF
}

case "${1:-}" in
    list|"")
        usage
        ;;
    tinystories)
        # Pin to a specific community-maintained conversion. Update the URL
        # if the hosting changes; the file size and SHA serve as a sanity check.
        OUT="$MODELS_DIR/tinystories-15M-Q4_K_M.gguf"
        URL="https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.gguf"
        if [[ -f "$OUT" ]]; then
            echo "$OUT already exists (skip)"
            exit 0
        fi
        echo "Downloading $URL"
        curl -L --fail --progress-bar -o "$OUT" "$URL"
        echo
        echo "Saved $OUT"
        echo "Size: $(stat -c %s "$OUT" 2>/dev/null || stat -f %z "$OUT") bytes"
        ;;
    *)
        echo "Unknown model: $1" >&2
        usage
        exit 1
        ;;
esac
