#!/bin/sh
# One command: fetch what is needed, then read a known line in PHerc. 1447 from a single starting point.
# Needs git, curl and Python with requirements.txt installed. Downloads about 130 MB of weights plus the scan chunks it touches.
set -e
cd "$(dirname "$0")"; PY=${PYTHON:-python3}
[ -d reader-v5 ] || { git clone -q https://github.com/DomRusso2/reader-v5; git -C reader-v5 checkout -q 6b9b3d21120c688786dc6e27746963b84d508aae; }
mkdir -p weights; [ -f weights/reader-v5.pt ] || curl -fL -o weights/reader-v5.pt https://huggingface.co/domenicor046/reader-v5/resolve/main/reader-v5.pt
V=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
"$PY" centre_line.py --volume $V --z 13318 13618 --out demo_centre.npy > /dev/null
"$PY" peek.py --volume $V/0 --centre demo_centre.npy --at 13468.5 2484.3 3600.5 --out demo_ink.png --mesh demo.tifxyz
