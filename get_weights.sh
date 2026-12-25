#!/bin/sh
# Downloads the two public ink models (MIT) this program uses.
set -e
mkdir -p "$(dirname "$0")/weights"; cd "$(dirname "$0")/weights"
for v in 3 4; do curl -fL -o reader-v$v.pth "https://huggingface.co/domenicor046/reader-v$v/resolve/main/reader-v$v.pth"; done
