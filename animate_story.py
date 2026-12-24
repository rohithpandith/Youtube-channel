#!/usr/bin/env python3
"""Animate every scene image of a story into a short clip (sXX.jpg -> sXX.mp4) with a free local video model.

Needs an NVIDIA GPU with 16 GB (e.g. T4) and `pip install -r requirements-gpu.txt`. About 15 minutes per scene on a T4 at the default 704x1280.
make_story.py then plays the clips instead of the still images.
"""

import argparse
import sys
from pathlib import Path

from make_story import load_story
from shorts.animate import DEFAULT_MODEL, Animator
from shorts.story import scene_shots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--story", required=True, help="Path to a story.json.")
    parser.add_argument("--scenes", help="Only these scene numbers, e.g. 1,4,7 (default: all without a clip).")
    parser.add_argument("--force", action="store_true", help="Re-animate shots that already have a clip.")
    parser.add_argument("--steps", type=int, default=30, help="Denoising steps (more = better, slower).")
    parser.add_argument("--frames", type=int, default=65, help="Frames per clip at 24 fps (4n+1); 81 runs out of memory at 704x1280 on a T4.")
    parser.add_argument("--width", type=int, default=704, help="Clip width; the model is trained at 704x1280 and breaks down at lower sizes.")
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo or local folder of the model.")
    args = parser.parse_args()

    story = load_story(args.story)
    root = Path(args.story).resolve().parent
    wanted = {int(n) for n in args.scenes.split(",")} if args.scenes else None
    jobs, motions = [], {}
    for n, scene in enumerate(story["scenes"], 1):
        if wanted and n not in wanted:
            continue
        for shot in scene_shots(scene):
            out = root / shot.get("clip", Path(shot["image"]).with_suffix(".mp4"))
            motion = shot.get("motion") or scene.get("motion") or scene.get("prompt", "")
            if motions.setdefault(out, motion) != motion:
                sys.exit(f"Two shots with different motion would both write {out.name}; give one of them its own 'clip' name")
            if out.exists() and not args.force and not wanted:
                continue
            jobs.append((root / shot["image"], motion, out))
    if not jobs:
        print("Every scene already has a clip (use --force to redo them).")
        return
    print(f"Animating {len(jobs)} shot(s)")
    Animator(args.model, width=args.width, height=args.height, frames=args.frames, steps=args.steps, seed=args.seed).run(jobs)


if __name__ == "__main__":
    main()
