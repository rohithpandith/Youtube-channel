"""Procedural ambient soundtrack (royalty-free, generated with numpy)."""

import wave

import numpy as np

RATE = 44100

# A minor add9 voicing spread over three octaves.
CHORD = [55.0, 110.0, 164.81, 220.0, 261.63, 329.63, 493.88]


def _lowpass(x: np.ndarray, size: int) -> np.ndarray:
    kernel = np.hanning(size)
    kernel /= kernel.sum()
    return np.convolve(x, kernel, mode="same")


def ambient_pad(duration: float, swells: list[float] = (), seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(duration * RATE)
    t = np.arange(n) / RATE
    out = np.zeros((n, 2), dtype=np.float64)
    for i, f in enumerate(CHORD):
        level = 0.5 if f < 100 else 1.0 / (1 + 0.35 * i)
        lfo_rate = rng.uniform(0.04, 0.12)
        lfo = 0.55 + 0.45 * np.sin(2 * np.pi * lfo_rate * t + rng.uniform(0, 2 * np.pi))
        for ch, detune in enumerate((-0.18, 0.21)):
            phase = rng.uniform(0, 2 * np.pi)
            tone = np.sin(2 * np.pi * (f + detune) * t + phase)
            tone += 0.18 * np.sin(2 * np.pi * 2 * (f + detune) * t + phase)
            out[:, ch] += level * lfo * tone
    shimmer = np.sin(2 * np.pi * 987.77 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t)) * 0.06
    out += shimmer[:, None]

    noise = _lowpass(rng.normal(0, 1, n), 400)
    for s in swells:
        env = np.exp(-((t - s) / 0.45) ** 2) * (t < s + 1.2)
        out += (noise * env * 2.2)[:, None]

    fade = np.minimum(1.0, np.minimum(t / 2.5, (duration - t) / 2.0)).clip(0, 1)
    out *= fade[:, None]
    out /= np.max(np.abs(out)) + 1e-9
    return out * 0.6


def write_wav(path: str, samples: np.ndarray):
    data = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(data.tobytes())
