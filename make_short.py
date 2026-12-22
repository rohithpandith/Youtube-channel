#!/usr/bin/env python3
"""Render a code-drawn space animation (vertical 1080x1920 YouTube Short) from a spec file, optionally upload it."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from shorts import audio
from shorts.render import Timeline, render
from shorts.scenes import TEMPLATES


def load_spec(path: str) -> dict:
    try:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit(f"Spec not found: {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"Invalid JSON in {path}: {e}")
    if spec.get("template") not in TEMPLATES:
        sys.exit(f"Unknown template {spec.get('template')!r}; choose one of: {', '.join(TEMPLATES)}")
    return spec


def build_timeline(spec: dict) -> Timeline:
    views = TEMPLATES[spec["template"]](spec)
    return Timeline(views, watermark=spec.get("watermark"))


def make_short(spec_path: str, output: str | None = None, preview: bool = False, music: str | None = None,
               no_music: bool = False, still: float | None = None) -> Path:
    spec = load_spec(spec_path)
    timeline = build_timeline(spec)
    output = output or f"output/{Path(spec_path).stem}{'_preview' if preview else ''}.mp4"
    scale, fps = (0.5, 24) if preview else (1.0, 30)
    if still is not None:
        out = render(timeline, str(Path(output).with_suffix(".png")), fps, scale, still=still)
        print(f"Saved frame at {still}s to {out}")
        return out

    print(f"Rendering {spec['template']} ({timeline.duration:.1f}s, {fps} fps) -> {output}")
    with tempfile.TemporaryDirectory() as tmp:
        track, is_music = None, False
        if music:
            track, is_music = music, True
        elif not no_music and spec.get("music", True):
            swells = timeline.transition_times()
            for start, view in zip(timeline.starts, timeline.views):
                swells += [start + s for s in getattr(view, "transition_times", lambda: [])()]
            track = str(Path(tmp) / "pad.wav")
            audio.write_wav(track, audio.ambient_pad(timeline.duration + 0.5, swells))
        out = render(timeline, output, fps, scale, audio=track, audio_is_music=is_music)
    print(f"Saved video to {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="Path to a JSON spec, e.g. specs/milky_way_tour.json.")
    parser.add_argument("--output", help="Output MP4 path (default: output/<spec name>.mp4).")
    parser.add_argument("--preview", action="store_true", help="Fast half-resolution render to check the result.")
    parser.add_argument("--still", type=float, metavar="SECONDS", help="Only render one PNG frame at this time.")
    parser.add_argument("--music", help="Use this audio file (mp3/wav/m4a) instead of the generated ambient track.")
    parser.add_argument("--no-music", action="store_true", help="Render without any audio.")
    parser.add_argument("--upload", action="store_true", help="Upload to YouTube after rendering.")
    parser.add_argument("--title", help="Override the YouTube title from the spec.")
    parser.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private",
                        help="YouTube privacy status (default: private).")
    args = parser.parse_args()

    video = make_short(args.spec, args.output, args.preview, args.music, args.no_music, args.still)
    if not args.upload or args.still is not None:
        return

    from upload_video import upload_video

    meta = load_spec(args.spec).get("youtube", {})
    description = meta.get("description", "")
    if "#shorts" not in description.lower():
        description = f"{description}\n\n#Shorts".strip()
    upload_video(file=str(video), title=args.title or meta.get("title") or Path(args.spec).stem,
                 description=description, tags=meta.get("tags", []), category=meta.get("category", "28"),
                 privacy=args.privacy)


if __name__ == "__main__":
    main()
