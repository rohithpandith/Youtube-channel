"""Flat-vector drawing primitives: gradient fills, two-tone shading, halos, wobbly blobs and cute faces.

Measured look: no dark outlines, most shapes carry a soft gradient, glow on bright objects, minimal texture."""

import math
from functools import lru_cache

import skia

from ..draw import FONT_DIR, argb, mix, paint
from . import motion


@lru_cache(maxsize=None)
def round_font(size: float, weight: int = 800) -> skia.Font:
    """Rounded geometric font (Nunito, OFL) used for titles, labels and captions."""
    f = skia.Font(skia.Typeface.MakeFromFile(str(FONT_DIR / f"Nunito-{weight}.ttf")), size)
    f.setSubpixel(True)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    return f


def lighter(color: str, k: float = 0.25):
    return mix(color, "#ffffff", k)


def darker(color: str, k: float = 0.25):
    return mix(color, "#000000", k)


def linear_paint(top, bottom, y0: float, y1: float, x: float = 0.0, alpha: float = 1.0) -> skia.Paint:
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeLinear([skia.Point(x, y0), skia.Point(x, y1)],
                                               [argb(top, alpha), argb(bottom, alpha)]))
    return p


def background(canvas, width: float, height: float, top: str, bottom: str):
    """Full-frame vertical gradient (the measured backgrounds are smooth gradients, never flat or textured)."""
    canvas.drawRect(skia.Rect.MakeWH(width, height), linear_paint(top, bottom, 0, height))


def halo(canvas, x: float, y: float, r: float, color, strength: float = 0.55, spread: float = 2.2):
    """Soft radial glow behind a bright object (measured half-radius ~3% of frame width)."""
    if strength <= 0 or r <= 0:
        return
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial(
        skia.Point(x, y), r * spread, [argb(color, strength), argb(color, strength * 0.35), argb(color, 0)],
        [r / (r * spread), 0.55, 1.0]))
    canvas.drawCircle(x, y, r * spread, p)


def shade(canvas, path: skia.Path, color, light=(-0.6, -0.8), amount: float = 0.22, alpha: float = 1.0):
    """Fill `path` with the flat two-tone look: a vertical gradient plus a darker crescent on the side away from the light."""
    b = path.getBounds()
    lx, ly = light
    canvas.drawPath(path, linear_paint(lighter(color, amount * 0.5), darker(color, amount * 0.3), b.top(), b.bottom(),
                                       b.centerX(), alpha))
    canvas.save()
    canvas.clipPath(path, doAntiAlias=True)
    shadow = skia.Path(path)
    shadow.offset(lx * b.width() * 0.16, ly * b.height() * 0.16)
    crescent = skia.Op(path, shadow, skia.PathOp.kDifference_PathOp)
    if crescent is not None:
        canvas.drawPath(crescent, paint(darker(color, amount), alpha))
    canvas.restore()


def ball(canvas, x: float, y: float, r: float, color, light=(-0.6, -0.8), alpha: float = 1.0, glow: float = 0.0):
    """Shaded sphere (planets, cells, atoms) with an optional halo and a small highlight."""
    if glow:
        halo(canvas, x, y, r, lighter(color, 0.3), glow * alpha)
    path = skia.Path()
    path.addCircle(x, y, r)
    shade(canvas, path, color, light, alpha=alpha)
    canvas.drawCircle(x + light[0] * r * 0.45, y + light[1] * r * 0.45, r * 0.16, paint("#ffffff", 0.35 * alpha))


def blob_path(x: float, y: float, r: float, t: float = 0.0, wobble: float = 0.06, seed: int = 0, points: int = 72) -> skia.Path:
    """Closed organic outline; deterministic in (t, seed)."""
    path = skia.Path()
    for i in range(points + 1):
        a = 2 * math.pi * i / points
        k = 1 + wobble * (math.sin(3 * a + seed + t * 1.3) * 0.6 + math.sin(5 * a - seed * 1.7 + t * 0.9) * 0.4)
        px, py = x + r * k * math.cos(a), y + r * k * math.sin(a)
        path.moveTo(px, py) if i == 0 else path.lineTo(px, py)
    path.close()
    return path


def blob(canvas, x, y, r, color, t=0.0, wobble=0.06, seed=0, alpha=1.0):
    shade(canvas, blob_path(x, y, r, t, wobble, seed), color, alpha=alpha)


def rounded_box(canvas, x, y, w, h, color, radius=None, alpha=1.0, shaded=True) -> skia.Rect:
    """Rounded rectangle centred on (x, y)."""
    rect = skia.Rect.MakeXYWH(x - w / 2, y - h / 2, w, h)
    radius = min(w, h) * 0.22 if radius is None else radius
    path = skia.Path()
    path.addRRect(skia.RRect.MakeRectXY(rect, radius, radius))
    if shaded:
        shade(canvas, path, color, amount=0.16, alpha=alpha)
    else:
        canvas.drawPath(path, paint(color, alpha))
    return rect


def ground_shadow(canvas, x, y, w, alpha=0.25):
    canvas.drawOval(skia.Rect.MakeXYWH(x - w / 2, y - w * 0.07, w, w * 0.14), paint("#000000", alpha, blur=w * 0.03))


def face(canvas, x, y, size, mood: str = "happy", t: float = 0.0, look=(0.0, 0.0), seed: float = 0.0):
    """Cute face: two dark eyes with glints and a simple mouth. `size` is roughly the face width."""
    eye_r = size * 0.11
    open_ = motion.blink(t, phase=seed)
    gx, gy = look[0] * eye_r * 0.35, look[1] * eye_r * 0.35
    for side in (-1, 1):
        ex, ey = x + side * size * 0.24, y - size * 0.06
        canvas.drawOval(skia.Rect.MakeXYWH(ex - eye_r + gx, ey - eye_r * open_ + gy, 2 * eye_r, 2 * eye_r * max(open_, 0.12)),
                        paint("#1b1235"))
        if open_ > 0.6:
            canvas.drawCircle(ex + gx - eye_r * 0.35, ey + gy - eye_r * 0.35, eye_r * 0.32, paint("#ffffff", 0.9))
        canvas.drawOval(skia.Rect.MakeXYWH(ex - eye_r * 1.1, ey + eye_r * 1.6, eye_r * 2.2, eye_r * 1.0), paint("#ff6f91", 0.35))
    mx, my, w = x, y + size * 0.2, size * 0.22
    mouth = skia.Path()
    if mood == "happy":
        mouth.moveTo(mx - w, my)
        mouth.quadTo(mx, my + w * 1.1, mx + w, my)
        canvas.drawPath(mouth, paint("#1b1235", stroke=size * 0.045))
    elif mood == "surprised":
        canvas.drawOval(skia.Rect.MakeXYWH(mx - w * 0.35, my - w * 0.2, w * 0.7, w * 0.9), paint("#1b1235"))
    elif mood == "worried":
        mouth.moveTo(mx - w * 0.8, my + w * 0.35)
        mouth.quadTo(mx, my - w * 0.45, mx + w * 0.8, my + w * 0.35)
        canvas.drawPath(mouth, paint("#1b1235", stroke=size * 0.045))
    elif mood == "dead":
        for side in (-1, 1):
            cx, cy, d = x + side * size * 0.24, y - size * 0.06, eye_r
            canvas.drawLine(cx - d, cy - d, cx + d, cy + d, paint("#1b1235", stroke=size * 0.05))
            canvas.drawLine(cx - d, cy + d, cx + d, cy - d, paint("#1b1235", stroke=size * 0.05))
    else:  # neutral
        canvas.drawLine(mx - w * 0.6, my + w * 0.2, mx + w * 0.6, my + w * 0.2, paint("#1b1235", stroke=size * 0.045))


def character(canvas, x, y, size, color, mood="happy", t=0.0, seed=0.0, wave: bool = False, look=(0.0, 0.0)):
    """Original bean-shaped mascot standing on (x, y) (feet). `size` is its height."""
    s = size * motion.breathe(t, 0.02, 2.6, seed)
    w, h = size * 0.62, s
    ground_shadow(canvas, x, y, w * 1.1)
    top = y - h
    arm_y = top + h * 0.58
    for side in (-1, 1):
        swing = math.sin(2 * math.pi * t / 0.9 + seed) * 22 if (wave and side == 1) else math.sin(t * 1.3 + seed + side) * 4
        canvas.save()
        canvas.translate(x + side * w * 0.46, arm_y)
        canvas.rotate(side * (25 + swing) - (60 if wave and side == 1 else 0))
        canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-w * 0.08, 0, w * 0.16, h * 0.32), w * 0.08, w * 0.08),
                         paint(darker(color, 0.12)))
        canvas.restore()
    body = skia.Path()
    body.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x - w / 2, top, w, h), w / 2, w / 2))
    shade(canvas, body, color)
    face(canvas, x, top + h * 0.3, w * 0.9, mood, t, look, seed)


def stars(canvas, width, height, t=0.0, count=90, seed=3, color="#ffffff"):
    """Sparse twinkling dots for dark space backgrounds."""
    for i in range(count):
        h1 = math.sin(i * 12.9898 + seed * 78.233) * 43758.5453
        h2 = math.sin(i * 39.3468 + seed * 11.135) * 24634.6345
        fx, fy = h1 - math.floor(h1), h2 - math.floor(h2)
        r = 1.5 + 3.0 * ((fx * 7.31) % 1) ** 3
        a = 0.35 + 0.45 * (0.5 + 0.5 * math.sin(t * (0.8 + fy) + i))
        canvas.drawCircle(fx * width, fy * height, r, paint(color, a))


def arrow(canvas, x0, y0, x1, y1, color="#ffffff", width=14.0, progress: float = 1.0, alpha=1.0):
    """Thick rounded arrow that draws itself from (x0, y0) as `progress` goes 0 -> 1."""
    if progress <= 0:
        return
    ex, ey = x0 + (x1 - x0) * progress, y0 + (y1 - y0) * progress
    canvas.drawLine(x0, y0, ex, ey, paint(color, alpha, stroke=width))
    ang = math.atan2(ey - y0, ex - x0)
    head = skia.Path()
    for a, d in ((0, width * 0.8), (2.4, width * 2.4), (-2.4, width * 2.4)):
        px, py = ex + d * math.cos(ang + a), ey + d * math.sin(ang + a)
        head.moveTo(px, py) if not head.countPoints() else head.lineTo(px, py)
    head.close()
    canvas.drawPath(head, paint(color, alpha))
