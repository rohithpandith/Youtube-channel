"""Easing and motion curves for the flat explainer style. Everything is a pure function of time."""

import math

from ..draw import clamp01


def in_out(t: float) -> float:
    """Cubic ease-in-out; peak speed is 1.5x the average, inside the measured 1.4-2.4 band."""
    t = clamp01(t)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def out_back(t: float, overshoot: float = 1.6) -> float:
    """Ease-out that overshoots slightly and settles: the 'pop' used when objects appear."""
    t = clamp01(t)
    c = overshoot
    return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2


def progress(t: float, start: float, duration: float) -> float:
    return clamp01((t - start) / duration) if duration > 0 else float(t >= start)


def pop(t: float, start: float, duration: float = 0.35) -> float:
    """Scale factor 0 -> ~1.08 -> 1 for an object appearing at `start`."""
    return out_back(progress(t, start, duration))


def bob(t: float, amplitude: float = 10.0, period: float = 2.4, phase: float = 0.0) -> float:
    """Gentle vertical float (pixels)."""
    return amplitude * math.sin(2 * math.pi * (t / period + phase))


def breathe(t: float, amount: float = 0.025, period: float = 3.0, phase: float = 0.0) -> float:
    """Scale multiplier for idle 'alive' motion."""
    return 1 + amount * math.sin(2 * math.pi * (t / period + phase))


def blink(t: float, every: float = 3.7, phase: float = 0.0, length: float = 0.12) -> float:
    """Eye openness 1 (open) .. 0 (closed); a short blink every `every` seconds."""
    x = (t / every + phase) % 1.0 * every
    return 1.0 if x > length else abs(1 - 2 * x / length)


class Camera2D:
    """Push/pan camera for a shot. Defaults are the measured medians: ~6% zoom per second, ~0.05 widths per second pan."""

    def __init__(self, kind: str = "static", duration: float = 4.0, zoom_rate: float = 0.06, pan_rate: float = 0.05,
                 direction: tuple[float, float] = (1.0, 0.0), focus: tuple[float, float] = (0.5, 0.5)):
        if kind not in ("static", "push", "pull", "pan"):
            raise ValueError(f"Unknown camera {kind!r}; choose static, push, pull or pan")
        self.kind, self.duration = kind, duration
        self.zoom_rate, self.pan_rate = zoom_rate, pan_rate
        self.direction, self.focus = direction, focus

    def transform(self, t: float, width: float, height: float):
        """(zoom, dx, dy) at time t; motion eases in and out over the whole shot."""
        p = in_out(t / self.duration) if self.duration > 0 else 0.0
        if self.kind == "push":
            return 1 + self.zoom_rate * self.duration * p, 0.0, 0.0
        if self.kind == "pull":
            return 1 + self.zoom_rate * self.duration * (1 - p), 0.0, 0.0
        if self.kind == "pan":
            dist = self.pan_rate * self.duration * width
            dx, dy = self.direction
            return 1.0, -dx * dist * (p - 0.5), -dy * dist * (p - 0.5)
        return 1.0, 0.0, 0.0

    def apply(self, canvas, t: float, width: float, height: float, depth: float = 1.0):
        """`depth` scales the move for parallax: <1 for far layers, >1 for near ones."""
        zoom, dx, dy = self.transform(t, width, height)
        zoom = zoom ** depth
        fx, fy = self.focus[0] * width, self.focus[1] * height
        canvas.translate(fx + dx * depth, fy + dy * depth)
        canvas.scale(zoom, zoom)
        canvas.translate(-fx, -fy)


class CameraBeats:
    """Word-cued camera accents inside a shot, on top of its move: each beat eases to `zoom` (1 = no zoom) around
    `focus` over `duration` s and holds it; `shake` (px) adds a short decaying jolt. Measured: the camera holds most of
    the time and makes a small push-in (~10-15%) on the dramatic word, after the labels clear."""

    def __init__(self, beats=()):
        self.beats = list(beats)

    def transform(self, t: float, width: float, height: float):
        zoom, fx, fy, dx, dy, ox, oy = 1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0
        for b in self.beats:
            dt = t - b["_t"]
            if dt < 0:
                break
            x = dt / max(b.get("duration", 0.8), 1e-3)
            p = min(max(x, 0.0), 1.0) if b.get("ease") == "linear" else in_out(x)
            if "zoom" in b:
                bx, by = b.get("focus", (fx, fy))
                zoom += (b["zoom"] - zoom) * p
                fx, fy = fx + (bx - fx) * p, fy + (by - fy) * p
            if "offset" in b:  # travel (frame fractions), e.g. a long tracking move riding a falling bolt
                ox, oy = ox + (b["offset"][0] - ox) * p, oy + (b["offset"][1] - oy) * p
            if b.get("shake") and dt < 0.5:
                k = b["shake"] * (1 - dt / 0.5) ** 2
                dx += k * math.sin(dt * 71)
                dy += k * math.cos(dt * 53)
        return zoom, fx * width, fy * height, dx - ox * width, dy - oy * height

    def apply(self, canvas, t: float, width: float, height: float, depth: float = 1.0):
        if not self.beats:
            return
        zoom, fx, fy, dx, dy = self.transform(t, width, height)
        zoom = zoom ** depth
        canvas.translate(fx + dx * depth, fy + dy * depth)
        canvas.scale(zoom, zoom)
        canvas.translate(-fx, -fy)
