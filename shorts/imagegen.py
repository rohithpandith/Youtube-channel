"""Optional: generate missing scene images with Gemini's image model (needs GEMINI_API_KEY with billing)."""

import os
from pathlib import Path

DEFAULT_MODEL = "gemini-3.1-flash-image"


def generate(prompt: str, output: Path, references: list[Path] = (), model: str | None = None) -> Path:
    from google import genai
    from google.genai import types

    client = genai.Client()
    parts = [types.Part.from_bytes(data=Path(r).read_bytes(), mime_type=_mime(r)) for r in references]
    response = client.models.generate_content(
        model=model or os.environ.get("IMAGE_MODEL", DEFAULT_MODEL),
        contents=parts + [prompt],
        config=types.GenerateContentConfig(response_modalities=["IMAGE"],
                                           image_config=types.ImageConfig(aspect_ratio="9:16")),
    )
    for part in response.candidates[0].content.parts if response.candidates else []:
        if part.inline_data and part.inline_data.data:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(part.inline_data.data)
            return output
    raise RuntimeError(f"Gemini returned no image for: {prompt[:80]}...")


def _mime(path) -> str:
    return "image/png" if str(path).lower().endswith(".png") else "image/jpeg"
