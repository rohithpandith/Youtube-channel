#!/usr/bin/env bash
# Build the scene, render all 840 frames on the GPU, add captions and encode the silent H.264 MP4.
# Usage: BLENDER=/path/to/blender ./render.sh [output.mp4]
set -euo pipefail
OUT="$(realpath -m "${1:-$(dirname "$0")/../../output/energy_inside_you.mp4}")"
mkdir -p "$(dirname "$OUT")"
cd "$(dirname "$0")"
BLENDER="${BLENDER:-blender}"
rm -rf frames
"$BLENDER" -b --python-exit-code 1 -P scene.py -- --out "$PWD/frames/" --render 1
python captions.py frames "$OUT"
