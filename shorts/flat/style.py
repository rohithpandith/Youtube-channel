"""Measured style constants for the flat explainer look (see shorts/flat/reference/ for the raw measurements)."""

import json
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "reference"

# Background gradients (top, bottom) and accents, from k-means clusters of 10 reference Shorts.
BACKGROUNDS = {
    "night": ("#080730", "#141a7a"),
    "violet": ("#260b62", "#5b0e7a"),
    "sunny": ("#fde300", "#f7b500"),
    "sky": ("#14b6ea", "#8fe3e0"),
    "pink": ("#fa89aa", "#e85a9a"),
    "forest": ("#1b6f4c", "#22893e"),
    "ember": ("#3a0f2a", "#a8204f"),
    "deep": ("#02060a", "#1d478f"),
    # sampled from the reference Shorts' first and last pixel rows
    "lemon": ("#fef400", "#fdcb00"),
    "aqua": ("#09d5fb", "#97fad0"),
    "grape": ("#5f007c", "#8800b8"),
    "royal": ("#0c008a", "#3b3dba"),
    "sunset": ("#fd8bb3", "#2d0250"),
    "tangerine": ("#fda101", "#d34400"),
    "space": ("#021847", "#00086b"),
    "lilac": ("#e6e6fa", "#a68cf7"),
    # sampled from 8 long-form films (k-means over 240 frames): about half of all pixels are these darks
    "midnight": ("#09072c", "#1f0f46"),
    "indigo": ("#1f0f46", "#2e1778"),
    "abyss": ("#07020b", "#093e61"),
    "ocean": ("#093e61", "#1c87d2"),
    "lava": ("#6d1d21", "#d44915"),
}
ACCENTS = {
    "yellow": "#f4d408",
    "cyan": "#1ac1ee",
    "pink": "#f27caf",
    "crimson": "#d60d59",
    "orange": "#e76b11",
    "purple": "#8750df",
    "green": "#2ca036",
    "teal": "#2ee6d6",
    "white": "#ffffff",
    "ink": "#1b1235",
    # long-form accents (same k-means sample)
    "neon": "#1cc7e8",
    "rose": "#e46388",
    "magenta": "#ac2b64",
    "rust": "#d44915",
    "gold": "#f2a91a",
    "electric": "#6d25c3",
    "lavender": "#c076e9",
}
# Title-card outline colour per background (white letters, thick outline).
TITLE_OUTLINE = {"sunny": "#d60d59", "sky": "#2a35b0", "pink": "#7d1096", "forest": "#0d3b24"}
DEFAULT_TITLE_OUTLINE = "#5b1fd1"

CAPTION = {"y": 0.732, "size": 48, "max_words": 3, "color": "#ffffff", "outline": "#1b1235"}
TITLE = {"y": 0.16, "size": 120}


def color(value: str | None, default: str = "#ffffff") -> str:
    """Accent name or hex colour."""
    if not value:
        return default
    return ACCENTS.get(value, value)


def background(value) -> tuple[str, str]:
    """Background name or [top, bottom] hex pair."""
    if isinstance(value, (list, tuple)):
        return tuple(value)
    if value not in BACKGROUNDS:
        raise ValueError(f"Unknown background {value!r}; choose one of: {', '.join(BACKGROUNDS)} or [top, bottom]")
    return BACKGROUNDS[value]


def reference(name: str = "shorts") -> dict:
    """Measured reference bands: 'shorts' (vertical) or 'long' (16:9 long-form)."""
    return json.loads((REFERENCE / f"{name}.json").read_text())
