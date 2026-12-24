#!/usr/bin/env python3
"""Generate a video with Google's Veo model via the Gemini API."""

import argparse
import mimetypes
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

DEFAULT_MODEL = "veo-3.1-generate-preview"
DEFAULT_OUTPUT = "output/video.mp4"
DEFAULT_POLL_INTERVAL = 10
DEFAULT_TIMEOUT = 15 * 60


def get_client() -> genai.Client:
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit(
            "GEMINI_API_KEY is not set. Export it or add it to a .env file "
            "(get a key at https://aistudio.google.com/apikey)."
        )
    return genai.Client(api_key=api_key)


def load_image(path: str) -> types.Image:
    mime_type, _ = mimetypes.guess_type(path)
    if mime_type not in ("image/png", "image/jpeg", "image/webp"):
        sys.exit(f"Unsupported image type for {path!r}; use PNG, JPEG or WebP.")
    return types.Image(image_bytes=Path(path).read_bytes(), mime_type=mime_type)


def generate_video(
    prompt: str,
    output: str = DEFAULT_OUTPUT,
    duration: int | None = None,
    aspect_ratio: str = "16:9",
    resolution: str | None = None,
    negative_prompt: str | None = None,
    image_path: str | None = None,
    model: str | None = None,
    poll_interval: int = DEFAULT_POLL_INTERVAL,
    timeout: int = DEFAULT_TIMEOUT,
    client: genai.Client | None = None,
) -> Path:
    """Generate a video from a text prompt (optionally a starting frame) and save it to `output`."""
    client = client or get_client()
    model = model or os.environ.get("VEO_MODEL") or DEFAULT_MODEL

    config = types.GenerateVideosConfig(
        number_of_videos=1,
        aspect_ratio=aspect_ratio,
        duration_seconds=duration,
        resolution=resolution,
        negative_prompt=negative_prompt,
    )
    image = load_image(image_path) if image_path else None

    print(f"Starting Veo generation with {model} ...", flush=True)
    operation = client.models.generate_videos(
        model=model, prompt=prompt, image=image, config=config
    )

    start = time.monotonic()
    deadline = start + timeout

    def check_deadline() -> float:
        now = time.monotonic()
        if now >= deadline:
            sys.exit(f"Timed out after {int(now - start)}s waiting for {operation.name}.")
        return now

    while not operation.done:
        elapsed = check_deadline() - start
        print(f"  generating... {int(elapsed)}s elapsed", flush=True)
        time.sleep(min(poll_interval, deadline - check_deadline()))
        check_deadline()
        operation = client.operations.get(operation)
        check_deadline()

    if operation.error:
        sys.exit(f"Video generation failed: {operation.error}")

    response = operation.response or operation.result
    videos = response.generated_videos if response else None
    if not videos:
        reasons = getattr(response, "rai_media_filtered_reasons", None)
        detail = f" Filtered by safety policy: {reasons}" if reasons else ""
        sys.exit(f"Veo returned no video.{detail}")

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    video = videos[0].video
    client.files.download(file=video)
    video.save(str(out_path))
    print(f"Saved video to {out_path} ({int(time.monotonic() - start)}s)")
    return out_path


def add_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--prompt", required=True, help="Text prompt describing the video.")
    parser.add_argument(
        "--duration",
        type=int,
        choices=[4, 5, 6, 8],
        help="Clip length in seconds (Veo 3.x: 4, 6 or 8; Veo 2: 5-8). Defaults to the model's default.",
    )
    parser.add_argument(
        "--aspect-ratio",
        choices=["16:9", "9:16"],
        default="16:9",
        help="16:9 for landscape, 9:16 for YouTube Shorts (default: 16:9).",
    )
    parser.add_argument(
        "--resolution",
        choices=["720p", "1080p"],
        help="Output resolution (1080p may require 8s duration). Defaults to the model's default.",
    )
    parser.add_argument("--negative-prompt", help="Things to avoid in the video.")
    parser.add_argument("--image", help="Optional starting frame (PNG/JPEG/WebP) for image-to-video.")
    parser.add_argument("--model", help=f"Veo model (default: $VEO_MODEL or {DEFAULT_MODEL}).")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"Output path (default: {DEFAULT_OUTPUT}).")
    parser.add_argument(
        "--poll-interval", type=int, default=DEFAULT_POLL_INTERVAL, help="Seconds between status checks."
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT, help="Max seconds to wait for generation."
    )


def generation_kwargs(args: argparse.Namespace) -> dict:
    return dict(
        prompt=args.prompt,
        output=args.output,
        duration=args.duration,
        aspect_ratio=args.aspect_ratio,
        resolution=args.resolution,
        negative_prompt=args.negative_prompt,
        image_path=args.image,
        model=args.model,
        poll_interval=args.poll_interval,
        timeout=args.timeout,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_generation_args(parser)
    args = parser.parse_args()
    generate_video(**generation_kwargs(args))


if __name__ == "__main__":
    main()
