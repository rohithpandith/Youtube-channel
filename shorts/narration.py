"""Free text-to-speech with word timings, using Microsoft Edge neural voices (edge-tts, no API key)."""

import asyncio
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .audio import RATE

CACHE = Path("output/.tts_cache")
FALLBACK_VOICES = ["en-US-GuyNeural", "en-US-ChristopherNeural", "en-US-BrianNeural"]


@dataclass
class Speech:
    samples: np.ndarray  # (n, 2) float64 at audio.RATE
    words: list  # [start_s, end_s, text]

    @property
    def duration(self) -> float:
        return len(self.samples) / RATE


async def _stream(text: str, voice: str, rate: str, pitch: str):
    import edge_tts

    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, boundary="WordBoundary")
    audio, words = bytearray(), []
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
        elif chunk["type"] == "WordBoundary":
            start = chunk["offset"] / 1e7
            words.append([start, start + chunk["duration"] / 1e7, chunk["text"]])
    if not audio:
        raise RuntimeError("no audio received")
    return bytes(audio), words


def _fetch(text: str, voice: str, rate: str, pitch: str):
    errors = []
    for v in [voice] + [f for f in FALLBACK_VOICES if f != voice]:
        for attempt in range(3):
            try:
                return asyncio.run(_stream(text, v, rate, pitch))
            except Exception as e:  # the free service sometimes drops connections; retry, then try another voice
                errors.append(f"{v}: {e}")
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Text-to-speech failed:\n" + "\n".join(errors[-3:]))


def decode(path: str | Path) -> np.ndarray:
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2",
                          "-ar", str(RATE), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2).astype(np.float64)


def speak(text: str, voice: str, rate: str = "+0%", pitch: str = "+0Hz") -> Speech:
    """Synthesize `text` (cached on disk so re-renders don't hit the network)."""
    key = hashlib.sha1(json.dumps([text, voice, rate, pitch]).encode()).hexdigest()[:16]
    mp3, meta = CACHE / f"{key}.mp3", CACHE / f"{key}.json"
    if not (mp3.exists() and meta.exists()):
        audio, words = _fetch(text, voice, rate, pitch)
        CACHE.mkdir(parents=True, exist_ok=True)
        mp3.write_bytes(audio)
        meta.write_text(json.dumps(words))
    return Speech(decode(mp3), split_words(json.loads(meta.read_text())))


def split_words(words: list) -> list:
    """Split boundary tokens that hold several words (edge-tts merges "in 1932") into one timed entry per word,
    sharing the token's time in proportion to their lengths, so every spoken word can be a cue."""
    out = []
    for start, end, text in words:
        parts = text.split()
        total = sum(len(p) for p in parts) or 1
        t = start
        for p in parts:
            d = (end - start) * len(p) / total
            out.append([t, t + d, p])
            t += d
    return out
