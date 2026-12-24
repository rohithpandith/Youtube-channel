"""Drawing helpers: fonts, colors, glowing stars, shaded planets, labels and particle layers."""

import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import skia

# Vertical Shorts by default; SHORTS_FORMAT=landscape (set before importing `shorts`) renders 16:9 long-form frames.
WIDTH, HEIGHT = (1920, 1080) if os.environ.get("SHORTS_FORMAT") == "landscape" else (1080, 1920)
FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"


@lru_cache(maxsize=None)
def typeface(weight: str = "regular") -> skia.Typeface:
    return skia.Typeface.MakeFromFile(str(FONT_DIR / f"Inter-{weight.capitalize()}.ttf"))


@lru_cache(maxsize=None)
def font(size: float, weight: str = "regular") -> skia.Font:
    f = skia.Font(typeface(weight), size)
    f.setSubpixel(True)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    return f


def hex_rgb(value) -> tuple[float, float, float]:
    if not isinstance(value, str):
        return tuple(value)
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))


def mix(a: str, b: str, t: float) -> tuple[float, float, float]:
    ra, rb = hex_rgb(a), hex_rgb(b)
    return tuple(x + (y - x) * t for x, y in zip(ra, rb))


def argb(color, alpha: float = 1.0) -> int:
    r, g, b = hex_rgb(color) if isinstance(color, str) else color
    clamp = lambda v: max(0, min(255, int(round(v * 255))))
    return skia.ColorSetARGB(clamp(alpha), clamp(r), clamp(g), clamp(b))


def paint(color="#ffffff", alpha: float = 1.0, stroke: float | None = None, blur: float = 0) -> skia.Paint:
    p = skia.Paint(AntiAlias=True, Color=argb(color, alpha))
    if stroke is not None:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeCap(skia.Paint.kRound_Cap)
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    return p


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def ease(t: float) -> float:
    t = clamp01(t)
    return t * t * (3 - 2 * t)


def ease_out(t: float) -> float:
    t = clamp01(t)
    return 1 - (1 - t) ** 3


def fade_window(t: float, start: float, end: float, fade: float = 0.5) -> float:
    """1 inside [start, end], easing in/out over `fade` seconds at each edge."""
    return ease((t - start) / fade) * ease((end - t) / fade)


# ---------------------------------------------------------------- text


def text(canvas, s, x, y, size, color="#ffffff", weight="regular", alpha=1.0, align="left") -> float:
    f = font(size, weight)
    w = f.measureText(s)
    if align == "center":
        x -= w / 2
    elif align == "right":
        x -= w
    canvas.drawString(s, x, y, f, paint(color, alpha))
    return w


def wrap(s: str, size: float, weight: str, max_width: float) -> list[str]:
    f = font(size, weight)
    lines, line = [], ""
    for word in s.split():
        candidate = f"{line} {word}".strip()
        if line and f.measureText(candidate) > max_width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def text_block(canvas, s, x, y, size, color="#ffffff", weight="bold", alpha=1.0, align="center",
               max_width=920, line_height=1.18, shadow=True) -> float:
    """Draws wrapped text with its first baseline at y; returns the y below the block."""
    for line in wrap(s, size, weight, max_width):
        if shadow:
            f = font(size, weight)
            w = f.measureText(line)
            lx = x - w / 2 if align == "center" else x
            canvas.drawString(line, lx, y + 3, f, paint("#000000", alpha * 0.7, blur=8))
        text(canvas, line, x, y, size, color, weight, alpha, align)
        y += size * line_height
    return y


def title_block(canvas, title, subtitle, color, alpha=1.0, x=64, y=250, slide=0.0):
    """Big colored title with a smaller grey subtitle, like a chapter card (top-left)."""
    if alpha <= 0:
        return
    x += slide
    text(canvas, title, x, y, 78, color, "bold", alpha)
    if subtitle:
        text(canvas, subtitle, x + 2, y + 52, 32, "#b9bccb", "regular", alpha)


def label_pill(canvas, s, x, y, color="#ffffff", alpha=1.0, size=26, sub=None) -> skia.Rect:
    """Rounded outline label centred on (x, y); optional small caption below."""
    if alpha <= 0:
        return skia.Rect.MakeXYWH(x, y, 0, 0)
    f = font(size, "medium")
    w = f.measureText(s)
    pad_x, h = 18, size * 1.6
    rect = skia.Rect.MakeXYWH(x - w / 2 - pad_x, y - h / 2, w + pad_x * 2, h)
    rr = skia.RRect.MakeRectXY(rect, h / 2, h / 2)
    canvas.drawRRect(rr, paint("#05060a", 0.72 * alpha))
    canvas.drawRRect(rr, paint(color, 0.9 * alpha, stroke=2))
    text(canvas, s, x, y + size * 0.36, size, color, "medium", alpha, "center")
    if sub:
        text(canvas, sub, x, rect.bottom() + size * 0.95, size * 0.72, "#9a9db0", "regular", alpha, "center")
    return rect


# ---------------------------------------------------------------- bodies


def glow_star(canvas, x, y, r, color, alpha=1.0):
    if alpha <= 0 or r <= 0:
        return
    center = skia.Point(x, y)
    halo = skia.Paint(AntiAlias=True)
    halo.setShader(skia.GradientShader.MakeRadial(
        center, r * 5, [argb(color, 0.55 * alpha), argb(color, 0.16 * alpha), argb(color, 0)], [0.0, 0.3, 1.0]))
    canvas.drawCircle(x, y, r * 5, halo)
    body = skia.Paint(AntiAlias=True)
    body.setShader(skia.GradientShader.MakeRadial(
        skia.Point(x - r * 0.2, y - r * 0.25), r * 1.3,
        [argb(mix(color, "#ffffff", 0.75), alpha), argb(mix(color, "#ffffff", 0.25), alpha), argb(color, alpha)],
        [0.0, 0.55, 1.0]))
    canvas.drawCircle(x, y, r, body)


def planet(canvas, x, y, r, color, light=(-1.0, 0.0), alpha=1.0, bands=None, rings=None, shade=0.88):
    """Sphere lit from screen direction `light` (unit vector from planet towards the light)."""
    if alpha <= 0 or r <= 0.4:
        return
    lx, ly = light
    if rings:
        _rings(canvas, x, y, r, rings, alpha, front=False)
    if r < 1.5:
        canvas.drawCircle(x, y, r, paint(color, alpha))
    else:
        canvas.save()
        clip = skia.Path()
        clip.addCircle(x, y, r)
        canvas.clipPath(clip, doAntiAlias=True)
        canvas.drawCircle(x, y, r, paint(color, alpha))
        if bands:
            n = len(bands)
            for i, band in enumerate(bands):
                y0 = y - r + 2 * r * i / n
                canvas.drawRect(skia.Rect.MakeLTRB(x - r, y0, x + r, y0 + 2 * r / n + 1),
                                paint(band, alpha * 0.55, blur=max(1, r * 0.04)))
        shading = skia.Paint(AntiAlias=True)
        shading.setShader(skia.GradientShader.MakeRadial(
            skia.Point(x + lx * r * 0.55, y + ly * r * 0.55), r * 1.75,
            [argb("#ffffff", 0.22 * alpha), argb("#000000", 0), argb("#000000", shade * alpha)],
            [0.0, 0.35, 1.0]))
        canvas.drawCircle(x, y, r, shading)
        canvas.restore()
        canvas.drawCircle(x, y, r, paint(mix(color, "#ffffff", 0.5), 0.12 * alpha, stroke=max(1, r * 0.02)))
    if rings:
        _rings(canvas, x, y, r, rings, alpha, front=True)


def _rings(canvas, x, y, r, rings, alpha, front):
    color = rings if isinstance(rings, str) else "#d8c9a3"
    tilt = 0.3
    canvas.save()
    canvas.translate(x, y)
    canvas.rotate(-14)
    canvas.scale(1, tilt)
    if front:
        canvas.clipRect(skia.Rect.MakeLTRB(-r * 3, 0, r * 3, r * 3 / tilt))
    for inner, outer, a in RING_BANDS:
        canvas.drawCircle(0, 0, r * (inner + outer) / 2, paint(color, a * alpha, stroke=max(0.8, r * (outer - inner))))
    canvas.restore()


RING_BANDS = [(1.24, 1.52, 0.45), (1.55, 1.95, 0.7), (2.02, 2.25, 0.4)]
RING_EXTENT = 2.25


def polyline(canvas, pts, color="#ffffff", alpha=0.3, width=1.6, closed=True):
    if alpha <= 0 or len(pts) < 2:
        return
    path = skia.Path()
    path.moveTo(*pts[0])
    for p in pts[1:]:
        path.lineTo(*p)
    if closed:
        path.close()
    canvas.drawPath(path, paint(color, alpha, stroke=width))


# ---------------------------------------------------------------- particles


class ParticleLayer:
    """Accumulates sub-pixel particles into a float buffer and draws them additively with a soft glow."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.h, self.w = ctx.phys_height, ctx.phys_width
        self.channels: list[tuple[np.ndarray, tuple]] = []

    def add(self, xy: np.ndarray, weight: np.ndarray, color: str):
        s = self.ctx.scale
        x, y = xy[:, 0] * s, xy[:, 1] * s
        keep = (x >= 0) & (x < self.w - 1) & (y >= 0) & (y < self.h - 1)
        x, y, wgt = x[keep], y[keep], weight[keep]
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        base = y0 * self.w + x0
        idx = np.concatenate([base, base + 1, base + self.w, base + self.w + 1])
        wts = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]) * np.tile(wgt, 4)
        buf = np.bincount(idx, weights=wts, minlength=self.w * self.h).astype(np.float32)
        self.channels.append((buf, hex_rgb(color)))

    def draw(self, canvas, glow: float = 0.8):
        if not self.channels:
            return
        rgb = np.zeros((self.h * self.w, 3), dtype=np.float32)
        for buf, color in self.channels:
            rgb += buf[:, None] * np.asarray(color, dtype=np.float32)
        rgb = 1.0 - np.exp(-rgb * 1.6)
        rgba = np.empty((self.h, self.w, 4), dtype=np.uint8)
        rgba[..., :3] = (rgb * 255).reshape(self.h, self.w, 3)
        rgba[..., 3] = rgba[..., :3].max(axis=2)
        image = skia.Image.fromarray(rgba, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kUnpremul_AlphaType)
        canvas.save()
        canvas.scale(1 / self.ctx.scale, 1 / self.ctx.scale)
        p = skia.Paint(BlendMode=skia.BlendMode.kPlus)
        canvas.drawImage(image, 0, 0, skia.SamplingOptions(skia.FilterMode.kLinear), p)
        if glow:
            g = skia.Paint(BlendMode=skia.BlendMode.kPlus, Alpha=int(255 * min(1, glow)))
            g.setImageFilter(skia.ImageFilters.Blur(6 * self.ctx.scale, 6 * self.ctx.scale))
            canvas.drawImage(image, 0, 0, skia.SamplingOptions(skia.FilterMode.kLinear), g)
        canvas.restore()


def starfield_image(ctx, seed: int, count: int = 900, band: dict | None = None, margin: int = 200) -> skia.Image:
    """Static background: sparse stars plus an optional tilted Milky-Way-like band."""
    rng = np.random.default_rng(seed)
    w, h = WIDTH + margin * 2, HEIGHT + margin * 2

    class _Ctx:
        scale = ctx.scale
        phys_width = int(w * ctx.scale)
        phys_height = int(h * ctx.scale)

    layer = ParticleLayer(_Ctx)
    xy = rng.random((count, 2)) * [w, h]
    layer.add(xy, rng.random(count) ** 3 * 2.5 + 0.15, "#dfe6ff")
    if band:
        n = band.get("count", 9000)
        angle = math.radians(band.get("angle", -22))
        along = rng.uniform(-w, w, n)
        across = rng.normal(0, band.get("width", 70), n) * (1 + 0.6 * rng.random(n))
        cx, cy = w / 2 + band.get("dx", 0), h / 2 + band.get("dy", -380)
        bx = cx + along * math.cos(angle) - across * math.sin(angle)
        by = cy + along * math.sin(angle) + across * math.cos(angle)
        layer.add(np.stack([bx, by], 1), rng.random(n) ** 2 * 1.6 + 0.15, band.get("color", "#cfd6ea"))
    surface = skia.Surface(layer.w, layer.h)
    c = surface.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    c.scale(ctx.scale, ctx.scale)
    layer.draw(c, glow=0.5)
    return surface.makeImageSnapshot()


def draw_background(canvas, ctx, image: skia.Image, dx: float = 0, dy: float = 0, alpha: float = 1.0, margin: int = 200):
    canvas.save()
    canvas.translate(-margin + dx, -margin + dy)
    canvas.scale(1 / ctx.scale, 1 / ctx.scale)
    canvas.drawImage(image, 0, 0, skia.SamplingOptions(skia.FilterMode.kLinear),
                     skia.Paint(Alpha=int(255 * clamp01(alpha))))
    canvas.restore()
