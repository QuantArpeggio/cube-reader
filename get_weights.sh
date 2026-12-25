#!/bin/sh
# Downloads the public ink models this program uses: Reader V3 and V4 (MIT) and Reader V5 (CC BY-NC 4.0, used by peek.py only).
set -e
mkdir -p "$(dirname "$0")/weights"; cd "$(dirname "$0")/weights"
for v in 3 4; do [ -f reader-v$v.pth ] || curl -fL -o reader-v$v.pth "https://huggingface.co/domenicor046/reader-v$v/resolve/main/reader-v$v.pth"; done
[ -f reader-v5.pt ] || curl -fL -o reader-v5.pt "https://huggingface.co/domenicor046/reader-v5/resolve/main/reader-v5.pt"
