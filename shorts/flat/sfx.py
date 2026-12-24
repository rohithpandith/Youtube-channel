"""Synthesised sound effects (free, original, deterministic) placed on narration words.

Measured on 7 long-form films: about 16-81 sound hits per minute (median ~33). Short pops land on each thing as it is
named or lights up, whooshes ride zooms and transitions, thumps and zaps sell failures and energy, and silence is
used as an effect. Use them where the picture changes, not on every word."""

import math

import numpy as np

from ..audio import RATE


def _t(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * RATE)) / RATE


def _env(t, attack, decay):
    return np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-np.maximum(t - attack, 0) / decay)


def _glide(t, f0, f1, k=1.0):
    """Phase of a tone gliding exponentially from f0 to f1 over len(t)."""
    span = max(t[-1], 1e-6)
    f = f0 * (f1 / f0) ** ((t / span) ** k)
    return 2 * np.pi * np.cumsum(f) / RATE


def _band(x, centre, q=1.2):
    """State-variable band-pass; `centre` may be a per-sample array (sweeps)."""
    centre = np.broadcast_to(np.asarray(centre, float), x.shape)
    f = 2 * np.sin(np.pi * np.clip(centre, 20, RATE / 6) / RATE)
    low = band = 0.0
    out = np.empty_like(x)
    damp = 1 / q
    for i in range(len(x)):
        high = x[i] - low - damp * band
        band += f[i] * high
        low += f[i] * band
        out[i] = band
    return out


def _lowpass(x, cutoff):
    a = math.exp(-2 * math.pi * cutoff / RATE)
    y, acc = np.empty_like(x), 0.0
    for i, v in enumerate(x):
        acc = (1 - a) * v + a * acc
        y[i] = acc
    return y


def pop(rng):
    t = _t(0.16)
    f = 760 * rng.uniform(0.9, 1.12)
    body = np.sin(_glide(t, f, f * 0.42, 0.5)) * _env(t, 0.002, 0.05)
    click = _band(rng.normal(0, 1, len(t)), 3200, 2) * _env(t, 0.0005, 0.006)
    return body + 0.5 * click


def tick(rng):
    t = _t(0.06)
    f = 2100 * rng.uniform(0.95, 1.05)
    return np.sin(2 * np.pi * f * t) * _env(t, 0.0008, 0.012) + 0.3 * np.sin(2 * np.pi * f * 2.7 * t) * _env(t, 0.0005, 0.006)


def whoosh(rng, length=0.7):
    t = _t(length)
    p = t / length
    sweep = 350 + 2600 * np.sin(np.pi * p) ** 1.5
    body = _band(rng.normal(0, 1, len(t)), sweep, 1.6)
    return body * np.sin(np.pi * p) ** 2.2


def thump(rng):
    t = _t(0.5)
    body = np.sin(_glide(t, 95, 42, 0.4)) * _env(t, 0.004, 0.11)
    knock = _lowpass(rng.normal(0, 1, len(t)), 900) * _env(t, 0.001, 0.02)
    return body + 0.6 * knock


def heartbeat(rng):
    out = np.zeros(int(0.75 * RATE))
    for at, k in ((0.0, 1.0), (0.2, 0.7)):
        s = thump(rng) * k
        i = int(at * RATE)
        out[i:i + len(s)] += s[: len(out) - i]
    return out


def zap(rng):
    t = _t(0.42)
    buzz = np.sign(np.sin(_glide(t, 140, 90) + 2.5 * np.sin(2 * np.pi * 37 * t))) * 0.5
    crackle = (rng.random(len(t)) < 0.012) * rng.normal(0, 1, len(t)) * 6
    x = _band(buzz + crackle, 1800 + 900 * np.sin(2 * np.pi * 9 * t), 0.9)
    return x * _env(t, 0.003, 0.14)


def sparkle(rng):
    out = np.zeros(int(0.9 * RATE))
    notes = [2093, 2349, 2637, 3136, 3520, 4186]
    for k in range(7):
        t = _t(0.45)
        f = notes[rng.integers(len(notes))] * rng.uniform(0.995, 1.005)
        ping = (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(2 * np.pi * f * 2.01 * t)) * _env(t, 0.002, 0.09)
        i = int(rng.uniform(0, 0.4) * RATE)
        out[i:i + len(ping)] += ping[: len(out) - i] * rng.uniform(0.5, 1.0)
    return out


def glint(rng):
    t = _t(0.9)
    f = 2637 * rng.uniform(0.98, 1.02)
    return (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 1.5 * t)) * _env(t, 0.002, 0.25)


def splash(rng):
    t = _t(0.7)
    wash = _lowpass(_band(rng.normal(0, 1, len(t)), 1400, 0.7), 4000) * _env(t, 0.004, 0.12)
    out = wash
    for k in range(5):
        bt = _t(0.05)
        f0 = rng.uniform(350, 700)
        bub = np.sin(_glide(bt, f0, f0 * 2.4)) * _env(bt, 0.002, 0.018)
        i = int(rng.uniform(0.05, 0.4) * RATE)
        out[i:i + len(bub)] += 0.6 * bub
    return out


def riser(rng, length=1.0):
    t = _t(length)
    p = t / length
    noise = _band(rng.normal(0, 1, len(t)), 250 * 14 ** p, 2.0)
    tone = np.sin(_glide(t, 220, 880, 1.6)) * 0.35
    return (noise + tone) * p ** 2.5 * np.minimum(1, (1 - p) * 40)


def shrink(rng):
    t = _t(0.6)
    tone = np.sin(_glide(t, 620, 150, 0.7)) * _env(t, 0.01, 0.22)
    fizz = _band(rng.normal(0, 1, len(t)), 3000, 1.5) * _env(t, 0.005, 0.12) * 0.25
    return tone + fizz


def boom(rng):
    t = _t(1.6)
    low = np.sin(_glide(t, 70, 32, 0.5)) * _env(t, 0.006, 0.45)
    rumble = _lowpass(rng.normal(0, 1, len(t)), 220) * _env(t, 0.01, 0.5) * 3
    return low + rumble


def swell(rng):
    t = _t(1.6)
    chord = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) / (1 + i) for i, f in enumerate((523.3, 659.3, 784.0, 1046.5)))
    return chord * np.sin(np.pi * np.minimum(t / 1.6, 1)) ** 2


def thunder(rng):
    """Close lightning strike: a sharp crack, then a long rolling low rumble that swells and fades (~3.5 s)."""
    t = _t(3.5)
    crack = (rng.normal(0, 1, len(t)) - _lowpass(rng.normal(0, 1, len(t)), 2000)) * _env(t, 0.002, 0.06) * 1.6
    roll = 0.6 + 0.4 * np.sin(2 * np.pi * 2.3 * t + rng.uniform(0, 6.28)) * np.sin(2 * np.pi * 0.9 * t)
    rumble = _lowpass(rng.normal(0, 1, len(t)), 160) * _env(t, 0.25, 1.1) * roll * 6
    return crack + rumble + np.sin(_glide(t, 55, 30, 0.6)) * _env(t, 0.01, 0.8) * 0.6


SOUNDS = {"pop": pop, "tick": tick, "whoosh": whoosh, "thump": thump, "heartbeat": heartbeat, "zap": zap,
          "sparkle": sparkle, "glint": glint, "splash": splash, "riser": riser, "shrink": shrink, "boom": boom, "swell": swell, "thunder": thunder}
LEVEL_DB = {"pop": -2, "tick": -6, "whoosh": -3, "thump": 0, "heartbeat": 0, "zap": -5, "sparkle": -6, "glint": -8,
            "splash": -3, "riser": -5, "shrink": -4, "boom": 0, "swell": -8, "thunder": -1}


def check(name: str):
    if name not in SOUNDS:
        raise ValueError(f"Unknown sound {name!r}; choose one of: {', '.join(SOUNDS)}")


def sound(name: str, seed: int = 0) -> np.ndarray:
    """Mono effect normalised to RMS 0.25 (over its audible part) times its house level."""
    check(name)
    x = SOUNDS[name](np.random.default_rng(seed)).astype(float)
    active = x[np.abs(x) > 0.02 * np.abs(x).max()]
    x *= 0.25 / (np.sqrt(np.mean(active ** 2)) + 1e-9) * 10 ** (LEVEL_DB[name] / 20)
    return x


def track(events, total: int) -> np.ndarray:
    """Stereo track of `total` samples from (seconds, name, gain_db, pan -1..1) events."""
    out = np.zeros((total, 2))
    for n, (at, name, gain, pan) in enumerate(sorted(events, key=lambda e: e[0])):
        x = sound(name, seed=n) * 10 ** (gain / 20)
        i = int(max(at, 0) * RATE)
        if i >= total:
            continue
        x = x[: total - i]
        a = (max(-1.0, min(1.0, pan)) + 1) * math.pi / 4
        out[i:i + len(x), 0] += x * math.cos(a) * math.sqrt(2)
        out[i:i + len(x), 1] += x * math.sin(a) * math.sqrt(2)
    return out
