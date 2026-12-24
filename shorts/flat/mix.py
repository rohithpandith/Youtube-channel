"""Voice + music mix at the measured loudness: music ~10 dB under the voice, master normalised with ffmpeg loudnorm."""

import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from ..audio import RATE, write_wav
from ..narration import decode

TARGET_LUFS = -14.0  # reference Shorts measure -11.7 .. -14.4 LUFS integrated; -14 is YouTube's playback target
TRUE_PEAK = -1.5
MUSIC_UNDER_VOICE_DB = 10.0
SFX_UNDER_VOICE_DB = 6.0  # effects sit under the voice but stay clearly audible


def rms_db(x: np.ndarray) -> float:
    active = x[np.abs(x).max(axis=1) > 1e-3] if x.ndim == 2 else x
    return 20 * np.log10(np.sqrt(np.mean(active ** 2)) + 1e-12) if len(active) else -120.0


def mix(voice: np.ndarray, music: np.ndarray | None = None, under_db: float = MUSIC_UNDER_VOICE_DB,
        effects: np.ndarray | None = None, sfx_under_db: float = SFX_UNDER_VOICE_DB,
        duck: np.ndarray | None = None) -> np.ndarray:
    """Music bed `under_db` below the voice; an effect at gain 0 dB (sfx.sound, RMS 0.25 while sounding) plays
    `sfx_under_db` below the voice, so per-effect gains stay absolute. `duck` (per-sample music gain) applies after
    the bed is levelled, so ducking never raises the music between cues."""
    out = voice.copy()
    if music is not None and len(music):
        n = min(len(out), len(music))
        gain = 10 ** ((rms_db(voice) - under_db - rms_db(music[:n])) / 20)
        out[:n] += music[:n] * gain * (duck[:n, None] if duck is not None else 1.0)
    if effects is not None and np.abs(effects).max() > 0:
        n = min(len(out), len(effects))
        out[:n] += effects[:n] * 10 ** ((rms_db(voice) - sfx_under_db) / 20) / 0.25
    return out


def normalize(samples: np.ndarray, lufs: float = TARGET_LUFS, true_peak: float = TRUE_PEAK) -> np.ndarray:
    """Loudness-normalise stereo samples (single-pass ffmpeg loudnorm)."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.wav", Path(tmp) / "out.wav"
        write_wav(str(src), samples / max(1.0, float(np.max(np.abs(samples)))))
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(src), "-af",
                        f"loudnorm=I={lufs}:TP={true_peak}:LRA=7", "-ar", str(RATE), str(dst)], check=True)
        out = decode(dst)
    return out[: len(samples)]


def duck_envelope(ducks: list[dict], total: int) -> np.ndarray:
    """Music gain per sample for `duck` cues: each eases down to `db` over `fade` s at its time `_t`, holds for `hold`
    s, then eases back over `release` s. Measured: the bed drops to near silence ~1.5 s before a big hit."""
    t = np.arange(total) / RATE
    g = np.ones(total)
    for d in ducks:
        fade, hold, rel = max(d.get("fade", 0.3), 1e-3), d.get("hold", 1.5), max(d.get("release", 0.2), 1e-3)
        t0 = d["_t"]
        down = np.clip((t - t0) / fade, 0, 1) * np.clip(1 - (t - t0 - fade - hold) / rel, 0, 1)
        g *= 1 - down * (1 - 10 ** (d.get("db", -40) / 20))
    return g
