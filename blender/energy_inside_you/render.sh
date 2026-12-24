#!/usr/bin/env bash
# Build the scene, render all 840 frames on the GPU, add captions and encode the silent MP4.
# Usage: BLENDER=/path/to/blender ./render.sh [output.mp4]
set -euo pipefail
cd "$(dirname "$0")"
BLENDER="${BLENDER:-blender}"
OUT="${1:-../../output/energy_inside_you.mp4}"
"$BLENDER" -b -P scene.py -- --out "$PWD/frames/" --render 1
python captions.py frames "$OUT"
