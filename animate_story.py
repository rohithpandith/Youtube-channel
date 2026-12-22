#!/usr/bin/env python3
"""Animate every scene image of a story into a short clip (sXX.jpg -> sXX.mp4) with a free local video model.

Needs an NVIDIA GPU with 16 GB (e.g. T4) and `pip install -r requirements-gpu.txt`. About 7 minutes per scene on a T4.
make_story.py then plays the clips instead of the still images.
"""

import argparse
from pathlib import Path

from make_story import load_story
from shorts.animate import DEFAULT_MODEL, Animator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--story", required=True, help="Path to a story.json.")
    parser.add_argument("--scenes", help="Only these scene numbers, e.g. 1,4,7 (default: all without a clip).")
    parser.add_argument("--force", action="store_true", help="Re-animate scenes that already have a clip.")
    parser.add_argument("--steps", type=int, default=30, help="Denoising steps (more = better, slower).")
    parser.add_argument("--frames", type=int, default=81, help="Frames per clip at 24 fps (4n+1).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo or local folder of the model.")
    args = parser.parse_args()

    story = load_story(args.story)
    root = Path(args.story).resolve().parent
    wanted = {int(n) for n in args.scenes.split(",")} if args.scenes else None
    jobs = []
    for n, scene in enumerate(story["scenes"], 1):
        out = root / scene.get("clip", Path(scene["image"]).with_suffix(".mp4"))
        if (wanted and n not in wanted) or (out.exists() and not args.force and not wanted):
            continue
        motion = scene.get("motion") or scene.get("prompt", "")
        jobs.append((root / scene["image"], motion, out))
    if not jobs:
        print("Every scene already has a clip (use --force to redo them).")
        return
    print(f"Animating {len(jobs)} scene(s)")
    Animator(args.model, frames=args.frames, steps=args.steps, seed=args.seed).run(jobs)


if __name__ == "__main__":
    main()
