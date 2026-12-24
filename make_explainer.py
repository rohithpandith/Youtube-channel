#!/usr/bin/env python3
"""Render a flat-vector science-explainer Short (code-drawn shots, voice-over, phrase captions) from a JSON spec."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def load_spec(path: str) -> dict:
    try:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit(f"Spec not found: {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"Invalid JSON in {path}: {e}")
    if not spec.get("scenes"):
        sys.exit(f"{path} has no scenes")
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="Path to an explainer JSON spec, e.g. explainers/my_topic.json.")
    parser.add_argument("--output", help="Output MP4 path (default: output/<spec name>.mp4).")
    parser.add_argument("--preview", action="store_true", help="Fast half-resolution render to check the result.")
    parser.add_argument("--still", type=float, metavar="SECONDS", help="Only render one PNG frame at this time.")
    parser.add_argument("--no-music", action="store_true", help="Voice-over only, no background music.")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (the reference Shorts are 60).")
    args = parser.parse_args()

    spec = load_spec(args.spec)
    if spec.get("format") == "landscape":  # must be set before the renderer modules read the frame size
        os.environ["SHORTS_FORMAT"] = "landscape"
    from shorts import audio
    from shorts.flat import explainer, script
    from shorts.render import render

    root = Path(args.spec).resolve().parent
    timeline, samples = explainer.build(spec, root, music=not args.no_music)
    for warning in script.check([s["text"] for s in spec["scenes"]], timeline.duration):
        print(f"Script check: {warning}")
    output = args.output or f"output/{Path(args.spec).stem}{'_preview' if args.preview else ''}.mp4"
    scale, fps = (0.5, 24) if args.preview else (1.0, args.fps)
    if args.still is not None:
        out = render(timeline, str(Path(output).with_suffix(".png")), fps, scale, still=args.still)
        print(f"Saved frame at {args.still}s to {out}")
        return
    print(f"Rendering explainer ({timeline.duration:.1f}s, {fps} fps) -> {output}")
    with tempfile.TemporaryDirectory() as tmp:
        track = str(Path(tmp) / "voice.wav")
        audio.write_wav(track, samples)
        out = render(timeline, output, fps, scale, audio=track)
    print(f"Saved video to {out}")


if __name__ == "__main__":
    main()
