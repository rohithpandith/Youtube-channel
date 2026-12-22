#!/usr/bin/env python3
"""Render a narrated, illustrated story Short (voice-over + scene images + word-by-word captions) from a story.json."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from shorts import audio
from shorts.render import render
from shorts.story import build, scene_shots


def load_story(path: str) -> dict:
    try:
        story = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit(f"Story not found: {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"Invalid JSON in {path}: {e}")
    if not story.get("scenes"):
        sys.exit(f"{path} has no scenes")
    return story


def generate_missing_images(story: dict, root: Path, model: str | None = None):
    """Create any scene image that doesn't exist yet with Gemini (needs GEMINI_API_KEY with billing)."""
    from shorts.imagegen import generate

    refs = [root / story["characters"]] if story.get("characters") and (root / story["characters"]).exists() else []
    for scene in story["scenes"]:
        for shot in scene_shots(scene):
            out = root / shot["image"]
            if out.exists():
                continue
            prompt = shot.get("prompt") or scene.get("prompt")
            if not prompt:
                sys.exit(f"{out} is missing and neither the shot nor the scene has a 'prompt' to generate it from")
            print(f"Generating {out} ...")
            generate(f"{prompt} {story.get('style', '')}", out, refs, model)


def make_story(story_path: str, output: str | None = None, preview: bool = False, still: float | None = None,
               no_music: bool = False) -> Path:
    story = load_story(story_path)
    if no_music:
        story["music"] = False
    root = Path(story_path).resolve().parent
    missing = [s["image"] for scene in story["scenes"] for s in scene_shots(scene) if not (root / s["image"]).exists()]
    if missing:
        sys.exit(f"Missing scene images: {', '.join(missing)} (run with --generate-images to create them)")
    timeline, samples = build(story, root)
    name = root.name if Path(story_path).name == "story.json" else Path(story_path).stem
    output = output or f"output/{name}{'_preview' if preview else ''}.mp4"
    scale, fps = (0.5, 24) if preview else (1.0, 30)
    if still is not None:
        out = render(timeline, str(Path(output).with_suffix(".png")), fps, scale, still=still)
        print(f"Saved frame at {still}s to {out}")
        return out
    print(f"Rendering story ({timeline.duration:.1f}s, {fps} fps) -> {output}")
    with tempfile.TemporaryDirectory() as tmp:
        track = str(Path(tmp) / "voice.wav")
        audio.write_wav(track, samples)
        out = render(timeline, output, fps, scale, audio=track)
    print(f"Saved video to {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--story", required=True, help="Path to a story.json, e.g. stories/space_sandwich/story.json.")
    parser.add_argument("--output", help="Output MP4 path (default: output/<story folder>.mp4).")
    parser.add_argument("--preview", action="store_true", help="Fast half-resolution render to check the result.")
    parser.add_argument("--still", type=float, metavar="SECONDS", help="Only render one PNG frame at this time.")
    parser.add_argument("--no-music", action="store_true", help="Voice-over only, no background music.")
    parser.add_argument("--generate-images", action="store_true",
                        help="Create missing scene images from their prompts with Gemini (paid, ~$0.03-0.07/image).")
    parser.add_argument("--image-model", help="Gemini image model (default: gemini-3.1-flash-image or $IMAGE_MODEL).")
    parser.add_argument("--upload", action="store_true", help="Upload to YouTube after rendering.")
    parser.add_argument("--privacy", choices=["private", "unlisted", "public"], default="private")
    args = parser.parse_args()

    if args.generate_images:
        from dotenv import load_dotenv

        load_dotenv()
        generate_missing_images(load_story(args.story), Path(args.story).resolve().parent, args.image_model)
    video = make_story(args.story, args.output, args.preview, args.still, args.no_music)
    if not args.upload or args.still is not None:
        return

    from upload_video import upload_video

    story = load_story(args.story)
    meta = story.get("youtube", {})
    description = meta.get("description", "")
    if "#shorts" not in description.lower():
        description = f"{description}\n\n#Shorts".strip()
    upload_video(file=str(video), title=meta.get("title") or story.get("title") or Path(args.story).parent.name,
                 description=description, tags=meta.get("tags", []), category=meta.get("category", "27"),
                 privacy=args.privacy)


if __name__ == "__main__":
    main()
