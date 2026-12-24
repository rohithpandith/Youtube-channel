"""Flat-vector drawing primitives: gradient fills, two-tone shading, halos, wobbly blobs and cute faces.

Measured look: no dark outlines, most shapes carry a soft gradient, glow on bright objects, minimal texture."""

import colorsys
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


SHADOW_TONE = "#2b0b5c"  # shadows shift toward indigo instead of grey (measured: no neutral-grey shading)
LIGHT_TONE = "#fffbea"


def hue_toward(color, target: float, degrees: float, sat: float = 0.0):
    """Rotate `color`'s hue up to `degrees` toward `target` (0-360) and nudge its saturation."""
    r, g, b = mix(color, color, 0)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    d = (target / 360 - h + 0.5) % 1.0 - 0.5
    h = (h + max(-degrees / 360, min(degrees / 360, d))) % 1.0
    return colorsys.hsv_to_rgb(h, max(0.0, min(1.0, s + sat)), v)


def lighter(color, k: float = 0.25):
    """Lit tone: paler and warmer (hue turns toward yellow, as the measured highlights do)."""
    return mix(hue_toward(color, 50, 40 * k), LIGHT_TONE, k)


def darker(color, k: float = 0.25):
    """Shadow tone: deeper and cooler, never grey (measured ~14-18 degrees of hue shift toward blue-violet)."""
    return mix(hue_toward(color, 255, 60 * k, 0.12 * k), SHADOW_TONE, k * 1.15)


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
    rim = skia.Path(path)
    rim.offset(-lx * b.width() * 0.05, -ly * b.height() * 0.05)
    lit = skia.Op(path, rim, skia.PathOp.kDifference_PathOp)
    if lit is not None:
        canvas.drawPath(lit, paint(lighter(color, 0.45), 0.75 * alpha))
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


def ground_shadow(canvas, x, y, w, alpha=0.3):
    canvas.drawOval(skia.Rect.MakeXYWH(x - w / 2, y - w * 0.07, w, w * 0.14), paint(SHADOW_TONE, alpha, blur=w * 0.03))


def face(canvas, x, y, size, mood: str = "happy", t: float = 0.0, look=(0.0, 0.0), seed: float = 0.0, mouth: bool = True):
    """Cute face: two dark eyes with glints and a simple mouth. `size` is roughly the face width.
    Moods: happy, surprised, worried (raised inner brows), sad (heavy half-closed lids), angry, dead, sleep, eyes
    (no mouth); anything else gets a flat mouth."""
    eye_r = size * 0.11
    if mood == "sleep":
        for side in (-1, 1):
            ex, ey = x + side * size * 0.24, y - size * 0.06
            lid = skia.Path()
            lid.moveTo(ex - eye_r, ey)
            lid.quadTo(ex, ey + eye_r * 1.0, ex + eye_r, ey)
            canvas.drawPath(lid, paint("#1b1235", stroke=size * 0.04))
            canvas.drawOval(skia.Rect.MakeXYWH(ex - eye_r * 1.1, ey + eye_r * 1.4, eye_r * 2.2, eye_r * 1.0), paint("#ff6f91", 0.35))
        return
    if mood == "dead":
        for side in (-1, 1):
            cx, cy, d = x + side * size * 0.24, y - size * 0.06, eye_r
            canvas.drawLine(cx - d, cy - d, cx + d, cy + d, paint("#1b1235", stroke=size * 0.05))
            canvas.drawLine(cx - d, cy + d, cx + d, cy - d, paint("#1b1235", stroke=size * 0.05))
        return
    open_ = motion.blink(t, phase=seed)
    gx, gy = look[0] * eye_r * 0.35, look[1] * eye_r * 0.35
    if mood == "sad":
        gy += eye_r * 0.3
    if mood == "surprised":
        eye_r *= 1.15
    for side in (-1, 1):
        ex, ey = x + side * size * 0.24, y - size * 0.06
        canvas.save()
        if mood == "sad":  # heavy upper lid: only the lower part of the eye shows, the lid edge tilts down outward
            lid = skia.Path()
            lid.moveTo(ex - eye_r * 1.4, ey - eye_r * (0.05 + 0.25 * side))
            lid.lineTo(ex + eye_r * 1.4, ey - eye_r * (0.05 - 0.25 * side))
            lid.lineTo(ex + eye_r * 1.4, ey + eye_r * 2)
            lid.lineTo(ex - eye_r * 1.4, ey + eye_r * 2)
            lid.close()
            canvas.clipPath(lid, doAntiAlias=True)
        canvas.drawOval(skia.Rect.MakeXYWH(ex - eye_r + gx, ey - eye_r * open_ + gy, 2 * eye_r, 2 * eye_r * max(open_, 0.12)),
                        paint("#1b1235"))
        if open_ > 0.6:
            canvas.drawCircle(ex + gx - eye_r * 0.35, ey + gy - eye_r * (0.0 if mood == "sad" else 0.35), eye_r * 0.32,
                              paint("#ffffff", 0.9))
        canvas.restore()
        if mood in ("worried", "sad", "angry"):  # brows: inner ends up = worried/sad, down = angry
            tilt = (-1 if mood == "angry" else 1) * eye_r * 0.45
            by = ey - eye_r * (1.55 if mood != "sad" else 0.75)
            canvas.drawLine(ex - side * eye_r * 0.1, by - tilt, ex + side * eye_r * 1.05, by + tilt * 0.4,
                            paint("#1b1235", stroke=size * 0.04))
        canvas.drawOval(skia.Rect.MakeXYWH(ex - eye_r * 1.1, ey + eye_r * 1.6, eye_r * 2.2, eye_r * 1.0), paint("#ff6f91", 0.35))
    if not mouth:
        return
    mx, my, w = x, y + size * 0.2, size * 0.22
    mouth = skia.Path()
    if mood == "happy":
        mouth.moveTo(mx - w, my)
        mouth.quadTo(mx, my + w * 1.1, mx + w, my)
        canvas.drawPath(mouth, paint("#1b1235", stroke=size * 0.045))
    elif mood == "surprised":
        canvas.drawOval(skia.Rect.MakeXYWH(mx - w * 0.35, my - w * 0.2, w * 0.7, w * 0.9), paint("#1b1235"))
    elif mood in ("worried", "sad", "angry"):
        mouth.moveTo(mx - w * 0.8, my + w * 0.35)
        mouth.quadTo(mx, my - w * 0.45, mx + w * 0.8, my + w * 0.35)
        canvas.drawPath(mouth, paint("#1b1235", stroke=size * 0.045))
    elif mood == "eyes":
        pass
    else:  # neutral
        canvas.drawLine(mx - w * 0.6, my + w * 0.2, mx + w * 0.6, my + w * 0.2, paint("#1b1235", stroke=size * 0.045))


def character(canvas, x, y, size, color, mood="happy", t=0.0, seed=0.0, wave: bool = False, look=(0.0, 0.0), hat=None):
    """Original bean-shaped mascot standing on (x, y) (feet). `size` is its height; `hat` (a colour) adds a brimmed hat."""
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
    if hat:
        canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x - w * 0.62, top + h * 0.02, w * 1.24, h * 0.05), h * 0.02,
                                               h * 0.02), paint(darker(hat, 0.1)))
        crown = skia.Path()
        crown.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x - w * 0.36, top - h * 0.17, w * 0.72, h * 0.21), w * 0.12, w * 0.12))
        shade(canvas, crown, hat, amount=0.2)
        canvas.drawRect(skia.Rect.MakeXYWH(x - w * 0.36, top - h * 0.03, w * 0.72, h * 0.04), paint(lighter(hat, 0.35), 0.8))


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


# ---------------------------------------------------------------- props and creatures

def tardigrade(canvas, x, y, size, color="#f4a886", t=0.0, curl: float = 0.0, mood="happy", seed=0.0, rim=None,
               legs=None, stride: float = 1.3):
    """Original cartoon water bear facing right, centred on (x, y); `size` is its body length.
    `curl` 0 -> 1 morphs it into a dried, sleeping 'tun' ball. `rim` adds a coloured back-light edge.
    Legs default to a neighbouring cooler hue with warm tips (one creature carries 4-5 tones, not one);
    `stride` is steps per second."""
    ink = "#5a2a3a"
    legs = legs or hue_toward(color, 280, 28, 0.08)
    tips = hue_toward(color, 30, 30, 0.1)
    if curl < 1:
        s = 1 - curl
        canvas.save()
        canvas.translate(x, y)
        canvas.scale(s, s * (1 + 0.025 * math.sin(t * 2.4 + seed)))
        L, H = size, size * 0.46
        for i in range(4):  # stubby legs with tiny claws, walking
            lx = -L * 0.32 + i * L * 0.215
            phase = 2 * math.pi * (t * stride + i * 0.25 + seed)
            lift = max(0.0, math.sin(phase)) * H * 0.1
            canvas.save()
            canvas.translate(lx, H * 0.15)
            canvas.rotate(12 * math.cos(phase) * min(1.0, stride / 1.3))
            leg = skia.Rect.MakeXYWH(-L * 0.06, -lift, L * 0.12, H * 0.6)
            canvas.drawRRect(skia.RRect.MakeRectXY(leg, L * 0.06, L * 0.06),
                             linear_paint(darker(legs, 0.3), tips, H * 0.2 - lift, H * 0.6 - lift))
            canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-L * 0.06, -lift, L * 0.05, H * 0.55),
                                                   L * 0.025, L * 0.025), paint(lighter(legs, 0.1), 0.6))
            claw = paint("#fff1e6", stroke=L * 0.016)
            claw.setStrokeCap(skia.Paint.kRound_Cap)
            for c in (-1, 0, 1):
                canvas.drawLine(c * L * 0.024, H * 0.58 - lift, c * L * 0.036, H * 0.67 - lift, claw)
            canvas.restore()
        body = skia.Path()
        for i in range(4):  # chubby segments
            seg = skia.Path()
            seg.addCircle(-L * 0.3 + i * L * 0.2, math.sin(t * 2 + i) * H * 0.02, H * (0.46 + 0.04 * (i in (1, 2))))
            body = skia.Op(body, seg, skia.PathOp.kUnion_PathOp)
        shade(canvas, body, color, amount=0.3)
        canvas.save()
        canvas.clipPath(body, doAntiAlias=True)
        band = skia.Path(body)  # hard cel shadow along the underside
        band.offset(0, -H * 0.2)
        under = skia.Op(body, band, skia.PathOp.kDifference_PathOp)
        if under is not None:
            canvas.drawPath(under, paint(darker(color, 0.28), 0.85))
        if rim:
            rim_light(canvas, body, rim, H * 0.07)
        canvas.drawOval(skia.Rect.MakeXYWH(-L * 0.5, H * 0.12, L * 1.0, H * 0.6), paint(lighter(color, 0.2), 0.45))  # belly
        for i in range(7):  # freckles
            h = math.sin(i * 12.9898 + 4.1) * 43758.5453
            f = h - math.floor(h)
            canvas.drawCircle(-L * 0.38 + i * L * 0.11, -H * (0.18 + 0.18 * f), H * (0.035 + 0.025 * f), paint(darker(color, 0.12), 0.7))
        mark = paint(lighter(color, 0.5), 0.8, stroke=H * 0.045)  # short light dashes: surface markings, like specks on a shell
        mark.setStrokeCap(skia.Paint.kRound_Cap)
        for i in range(6):
            h = math.sin(i * 78.233 + 1.7) * 43758.5453
            f = h - math.floor(h)
            mx, my = -L * 0.36 + i * L * 0.14, -H * (0.3 + 0.08 * f)
            canvas.drawLine(mx, my, mx + L * 0.025, my - H * 0.06, mark)
        canvas.restore()
        shine = paint(lighter(color, 0.65), 0.9, stroke=L * 0.022)
        shine.setStrokeCap(skia.Paint.kRound_Cap)
        for i in range(4):  # inner highlight stroke on each segment, lit from the top-left
            cr = H * (0.46 + 0.04 * (i in (1, 2))) * 0.78
            cx, cy = -L * 0.3 + i * L * 0.2, math.sin(t * 2 + i) * H * 0.02
            canvas.drawArc(skia.Rect.MakeXYWH(cx - cr, cy - cr, 2 * cr, 2 * cr), 200, 50, False, shine)
        for i in range(3):  # segment creases
            cx = -L * 0.2 + i * L * 0.2
            crease = skia.Path()
            crease.moveTo(cx, -H * 0.3)
            crease.quadTo(cx - L * 0.025, -H * 0.05, cx, H * 0.15)
            canvas.drawPath(crease, paint(darker(color, 0.22), 0.55, stroke=L * 0.011))
        hx = L * 0.4
        snout = skia.Path()
        snout.addCircle(hx + L * 0.11, H * 0.08, H * 0.15)
        shade(canvas, snout, lighter(color, 0.08), amount=0.15)
        if mood in ("worried", "sad", "angry"):  # small downturned mouth on the snout
            frown = skia.Path()
            mx0, my0 = hx + L * 0.135, H * 0.13
            frown.moveTo(mx0, my0)
            frown.quadTo(mx0 + H * 0.06, my0 - H * 0.07, mx0 + H * 0.12, my0)
            canvas.drawPath(frown, paint(ink, stroke=H * 0.035))
        else:
            open_mouth = mood == "surprised"
            canvas.drawOval(skia.Rect.MakeXYWH(hx + L * 0.135, H * (0.02 if open_mouth else 0.05),
                                               H * 0.1, H * (0.16 if open_mouth else 0.08)), paint(ink))
        face(canvas, hx - L * 0.06, -H * 0.12, H * 0.95, mood, t, (0.4, 0.0), seed, mouth=False)
        canvas.restore()
    if curl > 0:
        r = size * 0.26 * curl
        blob(canvas, x, y, r, color, t * 0.2, 0.05, int(seed * 7) + 2)
        for i in range(3):
            fy = y - r * 0.15 + (i - 1) * r * 0.42
            fold = skia.Path()
            fold.moveTo(x - r * 0.75, fy)
            fold.quadTo(x - r * 0.2, fy + r * 0.12, x + r * 0.15, fy)
            canvas.drawPath(fold, paint(darker(color, 0.25), 0.5, stroke=r * 0.04))
        shine = paint(lighter(color, 0.65), 0.9, stroke=r * 0.07)
        shine.setStrokeCap(skia.Paint.kRound_Cap)
        canvas.drawArc(skia.Rect.MakeXYWH(x - r * 0.72, y - r * 0.72, r * 1.44, r * 1.44), 195, 55, False, shine)
        if rim:
            ring = skia.Path()
            ring.addCircle(x, y, r * 0.98)
            rim_light(canvas, ring, rim, r * 0.12)
        face(canvas, x + r * 0.15, y + r * 0.05, r * 0.9, "sleep", t, seed=seed)


def cloud(canvas, x, y, size, color="#c9b8f5", t=0.0, mood=None, seed=0.0):
    """Puffy cloud centred on (x, y) with an optional face; `size` is its width."""
    path = skia.Path()
    for dx, dy, r in ((-0.28, 0.05, 0.2), (-0.05, -0.1, 0.27), (0.22, -0.02, 0.22), (0.36, 0.08, 0.15), (-0.4, 0.1, 0.13)):
        c = skia.Path()
        c.addCircle(x + dx * size + math.sin(t * 0.8 + dx * 9 + seed) * size * 0.006, y + dy * size, r * size)
        path = skia.Op(path, c, skia.PathOp.kUnion_PathOp)
    base = skia.Path()
    base.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x - size * 0.45, y, size * 0.9, size * 0.2), size * 0.1, size * 0.1))
    path = skia.Op(path, base, skia.PathOp.kUnion_PathOp)
    shade(canvas, path, color, light=(0.0, -1.0), amount=0.18)
    tops = skia.Path()  # 2-tone volume: lit puffs on top of the tinted base, plus one bright cap
    for dx, dy, r in ((-0.28, 0.05, 0.2), (-0.05, -0.1, 0.27), (0.22, -0.02, 0.22)):
        c = skia.Path()
        c.addCircle(x + dx * size - size * 0.02 + math.sin(t * 0.8 + dx * 9 + seed) * size * 0.006, y + dy * size - size * 0.04,
                    r * size * 0.82)
        tops = skia.Op(tops, c, skia.PathOp.kUnion_PathOp)
    tops = skia.Op(tops, path, skia.PathOp.kIntersect_PathOp)
    canvas.drawPath(tops, paint(lighter(color, 0.45), 0.9))
    canvas.drawOval(skia.Rect.MakeXYWH(x - size * 0.2, y - size * 0.3, size * 0.2, size * 0.08), paint(lighter(color, 0.85), 0.8))
    if mood:
        face(canvas, x, y + size * 0.02, size * 0.4, mood, t, seed=seed)


def landscape(canvas, x, y, size, color="#00c173", t=0.0, seed=0, haze="#9fe8ff"):
    """Layered hills whose horizon sits on y; far layers fade toward `haze` (aerial perspective).
    `size` is the width (use > 1 frame width under a moving camera)."""
    layers = ((mix(color, haze, 0.55), 0.09, -0.07), (mix(color, haze, 0.25), 0.06, -0.01), (color, 0.04, 0.06))
    for k, (col, amp, off) in enumerate(layers):
        path = skia.Path()
        path.moveTo(x - size / 2, y + size * 3)
        for i in range(61):
            u = i / 60
            px = x - size / 2 + u * size
            py = y + off * size - amp * size * (0.6 * math.sin(u * 7 + seed + k * 2.1) + 0.4 * math.sin(u * 13 + seed * 2 + k))
            path.lineTo(px, py)
        path.lineTo(x + size / 2, y + size * 3)
        path.close()
        b = path.getBounds()
        canvas.drawPath(path, linear_paint(lighter(col, 0.12), darker(col, 0.18), b.top(), b.top() + size * 0.5))
        if k < 2:  # little trees on the far layers
            for i in range(9):
                h = math.sin((i + k * 31) * 12.9898 + seed * 7.1) * 43758.5453
                f = h - math.floor(h)
                u = (i + f) / 9
                px = x - size / 2 + u * size
                py = y + off * size - amp * size * (0.6 * math.sin(u * 7 + seed + k * 2.1) + 0.4 * math.sin(u * 13 + seed * 2 + k))
                tr = size * (0.012 + 0.008 * k) * (0.8 + 0.5 * f)
                canvas.drawCircle(px, py - tr * 0.6, tr, paint(darker(col, 0.12)))
    for i in range(22):  # grass tufts on the front hill
        h = math.sin(i * 7.77 + seed * 3.1) * 43758.5453
        f = h - math.floor(h)
        gx, gy = x - size / 2 + (i + f) / 22 * size, y + size * (0.11 + 0.06 * f)
        for d in (-1, 0, 1):
            blade = paint(lighter(color, 0.25), stroke=size * 0.005)
            blade.setStrokeCap(skia.Paint.kRound_Cap)
            canvas.drawLine(gx, gy, gx + d * size * 0.009, gy - size * 0.024, blade)

def earth(canvas, x, y, size, color="#1f5bff", t=0.0, mood=None, glow=0.6):
    """Planet Earth: saturated ocean, drifting continents and clouds, cyan atmosphere rim; `size` is the diameter."""
    r = size / 2
    halo(canvas, x, y, r * 1.02, "#38d9ff", glow, 1.35)
    halo(canvas, x, y, r * 1.0, "#9ff6ff", glow * 0.8, 1.08)
    disc = skia.Path()
    disc.addCircle(x, y, r)
    canvas.drawPath(disc, paint(color))
    canvas.save()
    canvas.clipPath(disc, doAntiAlias=True)
    canvas.drawCircle(x - r * 0.25, y - r * 0.25, r * 0.9, paint(lighter(color, 0.18), 0.6))
    shift = (t * 0.02 % 1) * 2 * r
    for dx, dy, rr, sd in ((-0.45, -0.35, 0.32, 1), (0.25, -0.1, 0.4, 4), (-0.2, 0.45, 0.28, 7), (0.75, 0.5, 0.22, 2),
                           (-1.3, 0.0, 0.36, 5), (1.4, -0.4, 0.3, 3)):
        cx = (x + dx * r + shift - (x - 1.6 * r)) % (3.2 * r) + (x - 1.6 * r)
        land = blob_path(cx, y + dy * r, rr * r, 0.0, 0.22, sd)
        canvas.drawPath(land, paint("#2fd27a"))
        inner = blob_path(cx + rr * r * 0.1, y + dy * r + rr * r * 0.1, rr * r * 0.6, 0.0, 0.2, sd + 1)
        canvas.drawPath(inner, paint("#1fae62"))
    for dx, dy, w, sd in ((-0.5, -0.6, 0.22, 11), (0.3, 0.2, 0.26, 12), (-0.15, 0.7, 0.18, 13), (1.2, -0.1, 0.22, 14)):
        cx = (x + dx * r + shift * 1.4 - (x - 1.6 * r)) % (3.2 * r) + (x - 1.6 * r)
        canvas.save()
        canvas.translate(cx, y + dy * r)
        canvas.scale(1.0, 0.45)
        canvas.drawPath(blob_path(0, 0, w * r, 0.0, 0.25, sd), paint("#ffffff", 0.8))
        canvas.restore()
    night = skia.Path()
    night.addCircle(x + r * 0.55, y + r * 0.45, r * 1.05)
    night = skia.Op(disc, night, skia.PathOp.kIntersect_PathOp)
    canvas.drawPath(night, paint(SHADOW_TONE, 0.38))
    canvas.restore()
    canvas.drawCircle(x, y, r, paint("#7ff0ff", 0.9, stroke=r * 0.025))
    if mood:
        face(canvas, x, y, size * 0.5, mood, t)

def ruler(canvas, x, y, size, color="#ffd23f", t=0.0, label="1 mm"):
    """Ruler centred on (x, y); `size` is its length. Major ticks mark 10 equal steps."""
    h = size * 0.16
    rounded_box(canvas, x, y, size, h, color, radius=h * 0.18)
    for i in range(41):
        tx = x - size * 0.45 + i * size * 0.9 / 40
        tl = h * (0.45 if i % 10 == 0 else 0.28 if i % 5 == 0 else 0.16)
        canvas.drawLine(tx, y - h / 2, tx, y - h / 2 + tl, paint(darker(color, 0.55), stroke=size * 0.005))
    if label:
        font = round_font(h * 0.34)
        tw = font.measureText(label)
        canvas.drawString(label, x + size * 0.45 - tw, y + h * 0.36, font, paint(darker(color, 0.55)))


def drop(canvas, x, y, size, color="#38b6ff"):
    """Water drop centred on (x, y); `size` is its height."""
    r = size * 0.32
    path = skia.Path()
    path.moveTo(x, y - size / 2)
    path.cubicTo(x + r * 0.4, y - size * 0.2, x + r * 1.0, y + size * 0.05, x + r, y + size * 0.18)
    path.arcTo(skia.Rect.MakeXYWH(x - r, y + size * 0.18 - r, 2 * r, 2 * r), 0, 180, False)
    path.cubicTo(x - r, y + size * 0.05, x - r * 0.4, y - size * 0.2, x, y - size / 2)
    path.close()
    shade(canvas, path, color, amount=0.2)
    canvas.drawOval(skia.Rect.MakeXYWH(x - r * 0.55, y + size * 0.02, r * 0.3, r * 0.5), paint("#ffffff", 0.6))


def sun(canvas, x, y, size, color="#ffe500", t=0.0, mood=None):
    """Sun with a wide warm glow and thick rounded rays; `size` is the disc diameter."""
    r = size / 2
    halo(canvas, x, y, r, "#ff9d00", 0.75, 3.0)
    ray = paint(color, stroke=r * 0.2)
    ray.setStrokeCap(skia.Paint.kRound_Cap)
    for i in range(10):
        a = 2 * math.pi * i / 10 + t * 0.12
        k = 1.0 + 0.06 * math.sin(t * 3 + i)
        canvas.drawLine(x + r * 1.35 * math.cos(a), y + r * 1.35 * math.sin(a), x + r * 1.7 * k * math.cos(a),
                        y + r * 1.7 * k * math.sin(a), ray)
    ball(canvas, x, y, r, color)
    if mood:
        face(canvas, x, y + r * 0.1, size * 0.6, mood, t)

def snowflake(canvas, x, y, size, color="#e8f7ff", t=0.0):
    canvas.save()
    canvas.translate(x, y)
    canvas.rotate(t * 12)
    w = size * 0.06
    for i in range(6):
        canvas.rotate(60)
        canvas.drawLine(0, 0, 0, -size / 2, paint(color, stroke=w))
        for d in (0.22, 0.36):
            canvas.drawLine(0, -size * d, size * 0.1, -size * (d + 0.1), paint(color, stroke=w * 0.8))
            canvas.drawLine(0, -size * d, -size * 0.1, -size * (d + 0.1), paint(color, stroke=w * 0.8))
    canvas.restore()


def satellite(canvas, x, y, size, color="#d9dde8", t=0.0):
    """Small capsule with two solar panels; `size` is the full panel span."""
    canvas.save()
    canvas.translate(x, y)
    canvas.rotate(math.sin(t * 0.8) * 6)
    for side in (-1, 1):
        px = side * size * 0.3
        canvas.drawLine(side * size * 0.1, 0, px, 0, paint("#9aa3b5", stroke=size * 0.015))
        rect = skia.Rect.MakeXYWH(px - size * 0.17 if side < 0 else px, -size * 0.1, size * 0.17, size * 0.2)
        canvas.drawRect(rect, paint("#2a5bd7"))
        for k in range(1, 3):
            gx = rect.left() + rect.width() * k / 3
            canvas.drawLine(gx, rect.top(), gx, rect.bottom(), paint("#7fb2ff", 0.6, stroke=size * 0.006))
    rounded_box(canvas, 0, 0, size * 0.22, size * 0.28, color, radius=size * 0.08)
    canvas.drawCircle(0, -size * 0.04, size * 0.045, paint("#1b1235"))
    canvas.drawCircle(-size * 0.012, -size * 0.052, size * 0.014, paint("#ffffff", 0.8))
    canvas.restore()


def lander(canvas, x, y, size, color="#c9ced9", t=0.0, tilt: float = 0.0):
    """Four-legged Moon lander standing on (x, y); `size` is its width."""
    canvas.save()
    canvas.translate(x, y)
    canvas.rotate(tilt)
    for side in (-1, 1):
        canvas.drawLine(side * size * 0.2, -size * 0.3, side * size * 0.45, 0, paint("#8a91a3", stroke=size * 0.03))
        canvas.drawOval(skia.Rect.MakeXYWH(side * size * 0.45 - size * 0.07, -size * 0.02, size * 0.14, size * 0.04),
                        paint("#8a91a3"))
    rounded_box(canvas, 0, -size * 0.42, size * 0.5, size * 0.32, "#f2b632", radius=size * 0.05)
    ball(canvas, 0, -size * 0.66, size * 0.14, color)
    canvas.drawLine(0, -size * 0.8, 0, -size * 0.98, paint("#8a91a3", stroke=size * 0.02))
    canvas.drawCircle(0, -size * 0.99, size * 0.03, paint("#e0245e"))
    canvas.restore()


def moss(canvas, x, y, size, color="#4caf50", t=0.0, seed=0):
    """Soft mound of moss sitting on (x, y); `size` is its width."""
    for row, (n, shade_k, lift, rad) in enumerate(((7, 0.22, 0.16, 0.13), (9, 0.08, 0.07, 0.11), (11, -0.12, 0.0, 0.085))):
        col = darker(color, shade_k) if shade_k > 0 else lighter(color, -shade_k)
        for i in range(n):
            h = math.sin((i + row * 17) * 12.9898 + seed * 78.233) * 43758.5453
            f = h - math.floor(h)
            u = i / (n - 1) - 0.5
            bx = x + u * size * (0.8 - row * 0.05)
            by = y - size * lift * (1 - abs(u) * 1.2) - size * 0.02
            canvas.drawCircle(bx, by, size * rad * (0.8 + 0.4 * f) * (1 - abs(u) * 0.6), paint(col))
    for i in range(10):
        sx = x + (i / 9 - 0.5) * size * 0.7
        top = y - size * (0.3 - 0.12 * abs(i / 9 - 0.5) * 2)
        sway = math.sin(t * 1.5 + i) * size * 0.012
        canvas.drawLine(sx, top + size * 0.1, sx + sway, top, paint(lighter(color, 0.3), stroke=size * 0.01))
        canvas.drawCircle(sx + sway, top, size * 0.016, paint("#d9f27a"))


def leaf(canvas, x, y, size, color="#13b85a", t=0.0, seed=0):
    """Big foreground leaf, base at (x, y) pointing up; rotate/flip it to frame a shot. `size` is its length."""
    sway = math.sin(t * 0.9 + seed) * 2.5
    canvas.save()
    canvas.translate(x, y)
    canvas.rotate(sway)
    w = size * 0.42
    path = skia.Path()
    path.moveTo(0, 0)
    path.cubicTo(-w, -size * 0.25, -w * 0.8, -size * 0.8, 0, -size)
    path.cubicTo(w * 0.8, -size * 0.8, w, -size * 0.25, 0, 0)
    path.close()
    canvas.drawPath(path, paint(color))
    half = skia.Path()
    half.addRect(skia.Rect.MakeXYWH(0, -size, w * 1.2, size))
    shadow = skia.Op(path, half, skia.PathOp.kIntersect_PathOp)
    if shadow is not None:
        canvas.drawPath(shadow, paint(darker(color, 0.18)))
    vein = paint(lighter(color, 0.3), 0.8, stroke=size * 0.018)
    vein.setStrokeCap(skia.Paint.kRound_Cap)
    rib = skia.Path()
    rib.moveTo(0, size * 0.05)
    rib.quadTo(size * 0.03, -size * 0.5, 0, -size * 0.9)
    canvas.drawPath(rib, vein)
    vein.setStrokeWidth(size * 0.01)
    for i in range(1, 5):
        yy = -size * 0.18 * i
        for side in (-1, 1):
            canvas.drawLine(0, yy, side * w * (0.55 - 0.08 * i), yy - size * 0.1, vein)
    canvas.restore()


def light_rays(canvas, width, height, t=0.0, origin=(-0.15, -0.08), color="#ffffff", strength=0.16, count=6):
    """Soft god-rays fanning from a corner (the measured sunlit shots)."""
    ox, oy = origin[0] * width, origin[1] * height
    far = math.hypot(width, height) * 1.6
    for i in range(count):
        a = math.radians(28 + i * 9 + 2.5 * math.sin(t * 0.4 + i * 1.7))
        half = math.radians(1.8 + (i % 3) * 1.4)
        ray = skia.Path()
        ray.moveTo(ox, oy)
        ray.lineTo(ox + far * math.cos(a - half), oy + far * math.sin(a - half))
        ray.lineTo(ox + far * math.cos(a + half), oy + far * math.sin(a + half))
        ray.close()
        p = skia.Paint(AntiAlias=True)
        p.setShader(skia.GradientShader.MakeRadial(skia.Point(ox, oy), far * 0.7,
                                                   [argb(color, strength * (0.6 + 0.4 * (i % 2))), argb(color, 0)]))
        canvas.drawPath(ray, p)


def spotlight(canvas, width, height, x=0.5, y=0.45, color="#ffffff", strength=0.28):
    """Large soft radial glow behind the subject."""
    halo(canvas, x * width, y * height, width * 0.3, color, strength, 2.4)


def vignette(canvas, width, height, strength=0.35):
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial(skia.Point(width / 2, height * 0.45), height * 0.75,
                                               [argb(SHADOW_TONE, 0), argb(SHADOW_TONE, 0), argb(SHADOW_TONE, strength)],
                                               [0.0, 0.55, 1.0]))
    canvas.drawRect(skia.Rect.MakeWH(width, height), p)


def particles(canvas, width, height, t=0.0, count=40, color="#ffffff", seed=7, rise=0.02):
    """Slowly rising motes of light: adds the fine detail the measured frames have."""
    for i in range(count):
        h1 = math.sin(i * 12.9898 + seed * 78.233) * 43758.5453
        h2 = math.sin(i * 39.3468 + seed * 11.135) * 24634.6345
        fx, fy = h1 - math.floor(h1), h2 - math.floor(h2)
        y = ((fy - t * rise * (0.5 + fx)) % 1.0) * height
        x = fx * width + math.sin(t * 0.7 + i) * width * 0.01
        r = width * (0.002 + 0.006 * ((fx * 5.3) % 1) ** 2)
        canvas.drawCircle(x, y, r, paint(color, 0.25 + 0.4 * ((fy * 3.7) % 1)))


def cracked_ground(canvas, x, y, size, color="#ffb02e", t=0.0, seed=0):
    """Sun-baked cracked earth whose top edge sits on y; `size` is the width. Rows of rounded
    plates grow toward the viewer, separated by dark cracks."""
    base = skia.Rect.MakeXYWH(x - size / 2, y, size, size * 3)
    canvas.save()
    canvas.clipRect(base, doAntiAlias=True)
    canvas.drawRect(base, paint(darker(color, 0.5)))
    top = y
    for r_ in range(10):
        ch = size * 0.035 * (1.45 ** r_)
        cols = max(2, int(9 / (1.3 ** r_)))
        cw = size * 1.1 / cols
        for c in range(cols + 1):
            h = math.sin((r_ * 13 + c) * 12.9898 + seed * 78.233) * 43758.5453
            f = h - math.floor(h)
            cx = x - size * 0.55 + (c + 0.5 * (r_ % 2) - 0.25 + 0.3 * f) * cw
            plate = blob_path(cx, top + ch * 0.5, 1.0, 0.0, 0.18, seed + r_ * 7 + c)
            m = skia.Matrix()
            m.setScale(cw * 0.56, ch * 0.52, cx, top + ch * 0.5)
            plate.transform(m)
            canvas.drawPath(plate, paint(mix(color, "#ffd36b", 0.35 * f)))
            for k in range(2):  # little lit dashes: the long-form "detail marks" on big flat areas
                mx = cx - cw * (0.22 - 0.16 * k) + cw * 0.1 * f
                my = top + ch * (0.3 + 0.12 * k)
                canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(mx, my, cw * (0.14 - 0.05 * k), ch * 0.07),
                                                       ch * 0.035, ch * 0.035), paint(lighter(color, 0.45), 0.7))
            lip = skia.Path(plate)
            lip.offset(0, ch * 0.12)
            under = skia.Op(lip, plate, skia.PathOp.kDifference_PathOp)
            if under is not None:
                canvas.drawPath(under, paint(darker(color, 0.25)))
        top += ch
    canvas.restore()


def magnifier(canvas, x, y, size, fill="#ffffff", target=None, t=0.0):
    """Zoom-in callout: a circle of diameter `size` on (x, y) with a light cone to `target` (a point
    in the same space). Put the zoomed content in later elements with `clip` set to this circle."""
    r = size / 2
    if target is not None:
        tx, ty = target
        d = math.hypot(x - tx, y - ty)
        if d > r:
            a = math.atan2(y - ty, x - tx)
            off = math.asin(r / d)
            cone = skia.Path()
            cone.moveTo(tx, ty)
            k = math.sqrt(d * d - r * r)
            cone.lineTo(tx + k * math.cos(a - off), ty + k * math.sin(a - off))
            cone.lineTo(x, y)
            cone.lineTo(tx + k * math.cos(a + off), ty + k * math.sin(a + off))
            cone.close()
            canvas.drawPath(cone, paint("#ffffff", 0.18))
        canvas.drawCircle(tx, ty, size * 0.035, paint("#ffffff", 0.95, stroke=size * 0.012))
    canvas.drawCircle(x + size * 0.03, y + size * 0.04, r, paint(SHADOW_TONE, 0.35))
    canvas.drawCircle(x, y, r, paint(fill))
    canvas.drawCircle(x, y, r, paint("#ffffff", stroke=size * 0.035))
    canvas.drawArc(skia.Rect.MakeXYWH(x - r * 0.86, y - r * 0.86, r * 1.72, r * 1.72), 200, 45, False,
                   paint("#ffffff", 0.5, stroke=size * 0.02))


def lens(canvas, width, height, x, y, size, rim="#2c2560"):
    """Microscope view: everything outside a circle of diameter `size` on (x, y) goes dark.
    `x`, `y` are relative to the canvas origin as drawn, `width`/`height` cover the frame."""
    r = size / 2
    outside = skia.Path()
    outside.addRect(skia.Rect.MakeXYWH(-width * 2, -height * 2, width * 5, height * 5))
    hole = skia.Path()
    hole.addCircle(x, y, r)
    outside = skia.Op(outside, hole, skia.PathOp.kDifference_PathOp)
    canvas.drawPath(outside, paint("#0b0620", 0.96))
    canvas.drawCircle(x, y, r, paint(rim, stroke=size * 0.05))
    canvas.drawCircle(x, y, r * 0.975, paint(lighter(rim, 0.4), 0.8, stroke=size * 0.008))
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y), r, [argb(SHADOW_TONE, 0), argb(SHADOW_TONE, 0),
                                                                    argb(SHADOW_TONE, 0.35)], [0.0, 0.75, 1.0]))
    canvas.drawCircle(x, y, r, p)


def focus(canvas, width, height, x, y, size, amount=1.0, color="#05031a"):
    """Darken everything but a soft circle of diameter `size` on (x, y): pulls the eye to one subject mid-shot."""
    if amount <= 0:
        return
    r = size / 2
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y), r * 1.6, [argb(color, 0), argb(color, 0),
                                                                          argb(color, 0.82 * amount)], [0.0, 0.55, 1.0]))
    canvas.drawRect(skia.Rect.MakeXYWH(-width * 2, -height * 2, width * 5, height * 5), p)


def zap(canvas, x0, y0, x1, y1, color="#ffe500", width=12.0, progress=1.0, t=0.0, seed=0):
    """Zig-zag energy bolt (radiation, electricity) that shoots from (x0, y0) toward (x1, y1)."""
    if progress <= 0:
        return
    n = 8
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L, dx / L
    pts = []
    for i in range(int(n * progress) + 1):
        u = i / n
        a = (width * 2.2) * (1 if i % 2 else -1) * (0 < i < n)
        pts.append((x0 + dx * u + nx * a, y0 + dy * u + ny * a))
    path = skia.Path()
    path.moveTo(*pts[0])
    for pt in pts[1:]:
        path.lineTo(*pt)
    flicker = 0.85 + 0.15 * math.sin(t * 30 + seed)
    halo_p = paint(color, 0.35 * flicker, stroke=width * 2.6, blur=width * 0.8)
    canvas.drawPath(path, halo_p)
    core = paint(color, flicker, stroke=width)
    core.setStrokeJoin(skia.Paint.kRound_Join)
    core.setStrokeCap(skia.Paint.kRound_Cap)
    canvas.drawPath(path, core)
    canvas.drawPath(path, paint("#ffffff", 0.8 * flicker, stroke=width * 0.3))


def star4(canvas, x, y, r, color="#ffffff", alpha=1.0):
    path = skia.Path()
    for i in range(8):
        a = math.pi / 4 * i - math.pi / 2
        rr = r if i % 2 == 0 else r * 0.28
        px, py = x + rr * math.cos(a), y + rr * math.sin(a)
        path.moveTo(px, py) if i == 0 else path.lineTo(px, py)
    path.close()
    canvas.drawPath(path, paint(color, alpha))


def sparkles(canvas, x, y, size, color="#ffffff", t=0.0, count=9, seed=0):
    """Burst of twinkling four-point stars inside a circle of diameter `size`; `t` is time since it appeared."""
    for i in range(count):
        h1 = math.sin(i * 12.9898 + seed * 7.7) * 43758.5453
        h2 = math.sin(i * 78.233 + seed * 3.1) * 24634.6345
        f1, f2 = h1 - math.floor(h1), h2 - math.floor(h2)
        a = 2 * math.pi * f1
        d = size / 2 * (0.35 + 0.65 * f2)
        born = 0.05 * i
        if t < born:
            continue
        grow = motion.pop(t, born, 0.3)
        tw = 0.75 + 0.25 * math.sin(t * 6 + i * 2.1)
        star4(canvas, x + d * math.cos(a), y + d * math.sin(a), size * (0.03 + 0.04 * f2) * grow * tw, color)


def heat(canvas, x, y, size, color="#ffffff", t=0.0):
    """Rising heat shimmer: three wavy strokes over a hot surface; `size` is their height."""
    for k in (-1, 0, 1):
        path = skia.Path()
        for i in range(25):
            u = i / 24
            px = x + k * size * 0.35 + math.sin(u * 9 - t * 5 + k) * size * 0.06
            py = y - u * size
            path.moveTo(px, py) if i == 0 else path.lineTo(px, py)
        wave = paint(color, 0.55, stroke=size * 0.035)
        wave.setStrokeCap(skia.Paint.kRound_Cap)
        canvas.drawPath(path, wave)


def rim_light(canvas, path: skia.Path, color, width: float, away=(0.6, 0.8)):
    """Coloured back-light: a sliver of `color` along the edge of `path` facing away from the key light."""
    canvas.save()
    canvas.clipPath(path, doAntiAlias=True)
    inner = skia.Path(path)
    inner.offset(-away[0] * width, -away[1] * width)
    sliver = skia.Op(path, inner, skia.PathOp.kDifference_PathOp)
    if sliver is not None:
        canvas.drawPath(sliver, paint(color, 0.95))
    canvas.restore()


def cells(canvas, x, y, size, color="#7a2a9a", t=0.0, count=14, seed=0):
    """Dim field of drifting round cells (tissue, a petri dish, a microscope slide) filling a square of
    width `size` centred on (x, y): soft body, dotted membrane, darker nucleus with a lit edge."""
    for i in range(count):
        h = [math.sin((i + 1) * k * 12.9898 + seed * 4.1) * 43758.5453 for k in (1.0, 1.7, 2.3, 3.1)]
        f = [v - math.floor(v) for v in h]
        r = size * (0.06 + 0.07 * f[2])
        cx = x - size / 2 + f[0] * size + math.sin(t * 0.3 + i) * size * 0.01
        cy = y - size / 2 + f[1] * size + math.cos(t * 0.25 + i * 1.7) * size * 0.01
        body = blob_path(cx, cy, r, t * 0.2, 0.08, int(seed * 7 + i))
        tone = mix(color, SHADOW_TONE, 0.25 * f[3])
        canvas.drawPath(body, paint(darker(tone, 0.25), 0.9))
        inner = blob_path(cx - r * 0.06, cy - r * 0.06, r * 0.78, t * 0.2, 0.08, int(seed * 7 + i))
        canvas.drawPath(inner, paint(tone, 0.9))
        for j in range(10):
            a = 2 * math.pi * j / 10 + f[3]
            canvas.drawCircle(cx + r * 0.9 * math.cos(a), cy + r * 0.9 * math.sin(a), r * 0.05, paint(lighter(tone, 0.45), 0.7))
        canvas.drawCircle(cx + r * 0.15, cy + r * 0.1, r * 0.3, paint(darker(tone, 0.45)))
        canvas.drawArc(skia.Rect.MakeXYWH(cx + r * 0.15 - r * 0.24, cy + r * 0.1 - r * 0.24, r * 0.48, r * 0.48), 200, 60,
                       False, paint(lighter(tone, 0.5), 0.8, stroke=r * 0.05))


def _bell(w: float, h: float, lobes: int = 9, t: float = 0.0) -> skia.Path:
    """Jellyfish bell: a dome over a scalloped margin, centred on its margin line."""
    p = skia.Path()
    p.moveTo(-w / 2, 0)
    p.cubicTo(-w / 2, -h * 1.33, w / 2, -h * 1.33, w / 2, 0)
    step = w / lobes
    for i in range(lobes):
        x0 = w / 2 - i * step
        dip = h * (0.09 + 0.03 * math.sin(t * 3 + i))
        p.quadTo(x0 - step / 2, dip, x0 - step, 0)
    p.close()
    return p


def jellyfish(canvas, x, y, size, color="#9fd8ff", t=0.0, curl: float = 0.0, mood="happy", seed=0.0, rim=None,
              core="#ff3d5a", pulse: float = 0.8):
    """Original cartoon jellyfish centred on its bell (x, y); `size` is the bell width. A see-through bell (hue-shifted
    shading, glass highlight) over a glowing core, frilly oral arms and fine trailing tentacles that sway with each
    `pulse` (beats per second). `curl` 0 -> 1 shrinks it into a sleeping blob with the tentacles drawn in."""
    beat = 0.5 + 0.5 * math.sin(2 * math.pi * pulse * t + seed * 6)
    k = 1 - curl
    w = size * (1 + 0.07 * beat * k) * (1 - 0.35 * curl)
    h = size * 0.5 * (1 - 0.07 * beat * k) * (1 - 0.2 * curl)
    canvas.save()
    canvas.translate(x, y + size * 0.15 * curl)
    tent = hue_toward(color, 300, 25, 0.05)
    if k > 0.02:
        for i in range(11):  # fine tentacles, phase-delayed sway (a wave travelling down)
            u = i / 10 - 0.5
            px = u * w * 0.86
            length = size * (0.75 + 0.35 * math.sin(i * 7.1 + seed)) * k
            path = skia.Path()
            path.moveTo(px, 0)
            for j in range(1, 9):
                v = j / 8
                sway = math.sin(2 * math.pi * pulse * t - v * 4 + i + seed) * size * 0.06 * v
                path.lineTo(px * (1 + 0.25 * v) + sway, v * length)
            pt = paint(lighter(tent, 0.15), 0.55 * k, stroke=size * 0.012)
            pt.setStrokeCap(skia.Paint.kRound_Cap)
            canvas.drawPath(path, pt)
        for i in range(4):  # frilly oral arms in the core colour
            u = (i - 1.5) / 3
            arm = skia.Path()
            L = size * 0.55 * k
            arm.moveTo(u * w * 0.18 - size * 0.03, 0)
            for j in range(1, 7):
                v = j / 6
                sway = math.sin(2 * math.pi * pulse * t - v * 3 + i * 1.7 + seed) * size * 0.05 * v
                arm.lineTo(u * w * 0.3 * (1 + v) + sway - size * 0.035 * (1 - v), v * L)
            for j in range(6, 0, -1):
                v = j / 6
                sway = math.sin(2 * math.pi * pulse * t - v * 3 + i * 1.7 + seed) * size * 0.05 * v
                wig = math.sin(v * 22 + i) * size * 0.012
                arm.lineTo(u * w * 0.3 * (1 + v) + sway + size * 0.035 * (1 - v) + wig, v * L)
            arm.close()
            canvas.drawPath(arm, paint(mix(core, color, 0.35), 0.75 * k))
    lump = max(0.0, min(1.0, (curl - 0.45) / 0.55))  # the bell melts into a round cyst
    if lump > 0:
        canvas.saveLayerAlpha(None, int(255 * (1 - lump)))
    bell = _bell(w, h, 9, t)
    halo(canvas, 0, -h * 0.45, w * 0.45, lighter(color, 0.2), 0.35)
    shade(canvas, bell, color, amount=0.28, alpha=0.82)
    canvas.save()
    canvas.clipPath(bell, doAntiAlias=True)
    inner = _bell(w * 0.72, h * 0.7, 7, t)  # inner dome reads as the thick glassy wall
    inner.offset(0, -h * 0.08)
    canvas.drawPath(inner, paint(darker(hue_toward(color, 250, 18), 0.12), 0.45))
    cy = -h * 0.66
    halo(canvas, 0, cy, w * 0.13, core, 0.7, 1.9)  # glowing core (stomach), high in the bell
    cross = skia.Path()
    for a in range(4):
        ang = math.pi / 2 * a + math.pi / 4
        cross.addCircle(math.cos(ang) * w * 0.055, cy + math.sin(ang) * h * 0.1, w * 0.06)
    canvas.drawPath(cross, paint(core, 0.95))
    canvas.drawCircle(-w * 0.025, cy - h * 0.05, w * 0.028, paint(lighter(core, 0.5), 0.9))
    if rim:
        rim_light(canvas, bell, rim, size * 0.03)
    canvas.drawPath(bell, paint(lighter(color, 0.6), 0.9, stroke=size * 0.012))  # margin glint
    canvas.restore()
    gl = skia.Path()  # glass highlight, top-left
    gl.addArc(skia.Rect.MakeXYWH(-w * 0.38, -h * 1.12, w * 0.6, h * 1.1), 200, 55)
    hp = paint("#ffffff", 0.7, stroke=size * 0.035)
    hp.setStrokeCap(skia.Paint.kRound_Cap)
    canvas.drawPath(gl, hp)
    canvas.drawCircle(-w * 0.31, -h * 0.52, size * 0.018, paint("#ffffff", 0.75))
    if mood:
        face(canvas, w * 0.04, -h * 0.26, w * 0.4, "sleep" if curl > 0.6 else mood, t, (0.0, 0.0), seed)
    if lump > 0:
        canvas.restore()
        r = size * 0.24 * (0.6 + 0.4 * lump)
        cyst = blob_path(0, -r * 0.6, r, t * 0.5, 0.07, int(seed * 7))
        canvas.saveLayerAlpha(None, int(255 * lump))
        halo(canvas, 0, -r * 0.6, r, core, 0.3, 1.8)
        shade(canvas, cyst, mix(color, core, 0.25), amount=0.3)
        canvas.drawCircle(0, -r * 0.6, r * 0.32, paint(core, 0.6))
        canvas.drawCircle(-r * 0.35, -r * 0.95, r * 0.12, paint("#ffffff", 0.6))
        if mood:
            face(canvas, r * 0.05, -r * 0.45, r * 0.9, "sleep", t, (0.0, 0.0), seed)
        canvas.restore()
    canvas.restore()


def polyp(canvas, x, y, size, color="#ff8fa3", t=0.0, seed=0.0, count: int = 3, buds: float = 0.0, bud_color="#9fd8ff"):
    """Original hydroid polyp colony standing on (x, y): a root runner with `count` swaying stalks, each topped by a
    head with a ring of tentacles. `buds` 0 -> 1 grows tiny jellyfish buds on the stalks. `size` is its height."""
    canvas.save()
    canvas.translate(x, y)
    base = skia.Path()
    base.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-size * 0.42, -size * 0.04, size * 0.84, size * 0.06),
                                        size * 0.03, size * 0.03))
    shade(canvas, base, darker(color, 0.15), amount=0.25)
    for i in range(count):
        u = (i + 0.5) / count - 0.5
        bx = u * size * 0.7
        hgt = size * (0.75 + 0.25 * math.sin(i * 3.7 + seed))
        sway = math.sin(t * 0.9 + i * 1.3 + seed) * size * 0.05
        tx, ty = bx + sway + u * size * 0.15, -hgt
        stalk = skia.Path()
        stalk.moveTo(bx, 0)
        stalk.quadTo(bx + u * size * 0.05, -hgt * 0.5, tx, ty)
        canvas.drawPath(stalk, paint(darker(hue_toward(color, 20, 15), 0.15), stroke=size * 0.045))
        canvas.drawPath(stalk, paint(lighter(color, 0.25), 0.6, stroke=size * 0.015))
        if buds > 0:
            for j, v in enumerate((0.45, 0.68)):
                g = max(0.0, min(1.0, buds * 1.6 - j * 0.5))
                if g > 0:
                    sx = bx + (tx - bx) * v + (1 if (i + j) % 2 else -1) * size * 0.06 * g
                    sy = -hgt * v
                    jellyfish(canvas, sx, sy, size * 0.12 * g, bud_color, t, 0.0, None, seed + i + j, None,
                              "#ff3d5a", 1.2)
        head = skia.Path()
        head.addOval(skia.Rect.MakeXYWH(tx - size * 0.08, ty - size * 0.1, size * 0.16, size * 0.16))
        for a in range(9):  # tentacle crown
            ang = math.pi * (1.05 + 0.9 * a / 8) + math.sin(t * 1.4 + a + i) * 0.08
            ex, ey = tx + math.cos(ang) * size * 0.17, ty - size * 0.04 + math.sin(ang) * size * 0.17
            tp = paint(lighter(color, 0.2), stroke=size * 0.018)
            tp.setStrokeCap(skia.Paint.kRound_Cap)
            canvas.drawLine(tx, ty - size * 0.04, ex, ey, tp)
            canvas.drawCircle(ex, ey, size * 0.014, paint(lighter(color, 0.45)))
        shade(canvas, head, color, amount=0.3)
        canvas.drawCircle(tx, ty - size * 0.02, size * 0.035, paint(darker(color, 0.35), 0.8))
    canvas.restore()


def fish(canvas, x, y, size, color="#ff8a3d", t=0.0, mood="happy", seed=0.0, rim=None, mouth_open: float = 0.0):
    """Original cartoon fish centred at (x, y), facing right; `size` is its length. The tail beats and the body
    flexes with it; `mouth_open` 0 -> 1 opens a hungry jaw."""
    beat = math.sin(t * 7 + seed * 5)
    canvas.save()
    canvas.translate(x, y)
    canvas.rotate(beat * 2)
    L, H = size, size * 0.46
    tail = skia.Path()
    tx = -L * 0.42
    tail.moveTo(tx + L * 0.06, 0)
    tail.lineTo(tx - L * 0.2, -H * 0.5 + beat * H * 0.12)
    tail.quadTo(tx - L * 0.12, beat * H * 0.1, tx - L * 0.2, H * 0.5 + beat * H * 0.12)
    tail.close()
    fin_c = hue_toward(color, 330, 20)
    shade(canvas, tail, fin_c, amount=0.3)
    top = skia.Path()
    top.moveTo(-L * 0.15, -H * 0.4)
    top.quadTo(L * 0.0, -H * 0.85, L * 0.15, -H * 0.42)
    top.close()
    shade(canvas, top, fin_c, amount=0.3)
    body = skia.Path()
    m = 0.18 * mouth_open
    body.moveTo(L * 0.5, -H * m)
    body.cubicTo(L * 0.35, -H * 0.75, -L * 0.3, -H * 0.6, tx + L * 0.04, 0)
    body.cubicTo(-L * 0.3, H * 0.6, L * 0.35, H * 0.75, L * 0.5, H * m)
    if m:
        body.lineTo(L * 0.36, 0)
    body.close()
    shade(canvas, body, color, amount=0.28)
    canvas.save()
    canvas.clipPath(body, doAntiAlias=True)
    belly = skia.Path()
    belly.addOval(skia.Rect.MakeXYWH(-L * 0.35, H * 0.1, L * 0.8, H * 0.6))
    canvas.drawPath(belly, paint(lighter(hue_toward(color, 60, 15), 0.3), 0.8))
    for i in range(3):  # scale stripes
        sx = -L * 0.05 + i * L * 0.12
        canvas.drawLine(sx, -H * 0.6, sx - L * 0.04, H * 0.6, paint(darker(color, 0.15), 0.35, stroke=L * 0.025))
    if rim:
        rim_light(canvas, body, rim, size * 0.014)
    canvas.restore()
    side = skia.Path()
    side.moveTo(-L * 0.02, H * 0.08)
    side.quadTo(-L * 0.12, H * (0.3 + 0.08 * beat), -L * 0.2, H * 0.2)
    side.close()
    canvas.drawPath(side, paint(darker(fin_c, 0.1), 0.9))
    if mood:
        face(canvas, L * 0.26, -H * 0.12, H * 0.55, mood, t, (0.4, 0.0), seed, mouth=not m)
    canvas.restore()


def astronaut(canvas, x, y, size, color="#5f8f86", t=0.0, mood="neutral", seed=0.0, look=(0.0, 0.0), back: bool = False,
              flash: float = 0.0, flash_color="#e8fbff", skin="#c9785a", visor="#fff6c8", rim=None):
    """Original round-helmet explorer, head-and-shoulders, centred on the helmet at (x, y); `size` is the helmet width.
    Front view shows a face through the visor (mood, look, blinks); `back` shows the backpack side. `flash` 0 -> 1
    floods the visor with light and reflects a jagged bolt on the glass (the impact beat)."""
    r = size / 2
    canvas.save()
    canvas.translate(x, y)
    suit = color
    sh = skia.Path()  # shoulders
    sh.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-r * 1.9, r * 0.55, r * 3.8, r * 2.2), r * 0.9, r * 0.9))
    shade(canvas, sh, suit, amount=0.3)
    for sx in (-1, 1):  # shoulder lamps
        canvas.drawCircle(sx * r * 1.35, r * 1.05, r * 0.12, paint("#e9f25c"))
        halo(canvas, sx * r * 1.35, r * 1.05, r * 0.14, "#e9f25c", 0.5 + 0.3 * flash, 1.8)
    canvas.drawCircle(r * 0.7, r * 1.35, r * 0.13, paint(darker(suit, 0.25)))
    ring = skia.Path()  # neck ring
    ring.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-r * 0.85, r * 0.6, r * 1.7, r * 0.35), r * 0.17, r * 0.17))
    shade(canvas, ring, darker(suit, 0.2), amount=0.25)
    helm = skia.Path()
    helm.addCircle(0, 0, r)
    shade(canvas, helm, lighter(suit, 0.08), amount=0.3)
    for sx in (-1, 1):  # side bolts
        bolt = skia.Path()
        bolt.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(sx * r * 0.98 - r * 0.11, -r * 0.25, r * 0.22, r * 0.5),
                                            r * 0.08, r * 0.08))
        shade(canvas, bolt, darker(suit, 0.15), amount=0.2)
    if rim:
        rim_light(canvas, helm, rim, r * 0.06)
    if back:
        pack = skia.Path()
        pack.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-r * 0.75, r * 0.75, r * 1.5, r * 1.4), r * 0.25, r * 0.25))
        shade(canvas, pack, darker(suit, 0.12), amount=0.25)
        canvas.drawCircle(r * 0.35, r * 1.1, r * 0.08, paint("#ffb02e"))
        canvas.drawPath(helm, paint(lighter(suit, 0.5), 0.5 + 0.3 * flash, stroke=r * 0.05))
        canvas.restore()
        return
    vis = skia.Path()
    vis.addOval(skia.Rect.MakeXYWH(-r * 0.68, -r * 0.72, r * 1.36, r * 1.42))
    canvas.drawPath(vis, paint(visor))
    canvas.save()
    canvas.clipPath(vis, doAntiAlias=True)
    canvas.drawPath(vis, paint(mix(visor, flash_color, flash), 1.0))
    head = skia.Path()
    head.addOval(skia.Rect.MakeXYWH(-r * 0.5 + look[0] * r * 0.06, -r * 0.48, r * 1.0, r * 1.16))
    face_c = mix(skin, "#ffd9e0", 0.55 * flash)
    shade(canvas, head, face_c, amount=0.22)
    hair = skia.Path()
    hair.addOval(skia.Rect.MakeXYWH(-r * 0.56, -r * 0.62, r * 1.12, r * 0.5))
    canvas.drawPath(hair, paint(mix("#6fd6a8", flash_color, 0.4 * flash)))
    canvas.drawCircle(-r * 0.24, r * 0.27, r * 0.07, paint("#ff6f8f", 0.35))
    canvas.drawCircle(r * 0.24, r * 0.27, r * 0.07, paint("#ff6f8f", 0.35))
    face(canvas, look[0] * r * 0.1, r * 0.12 + look[1] * r * 0.05, r * 0.82, mood, t, look, seed)
    if flash > 0.01:  # light floods the glass, a bolt flickers across it
        canvas.drawPath(vis, paint(flash_color, 0.35 * flash))
        b = skia.Path()
        b.moveTo(r * 0.05, -r * 0.7)
        for px, py in ((r * 0.25, -r * 0.4), (r * 0.18, -r * 0.3), (r * 0.42, -r * 0.05), (r * 0.36, r * 0.02), (r * 0.62, r * 0.3)):
            b.lineTo(px, py)
        bp = paint("#ffffff", 0.6 * flash, stroke=r * 0.05)
        bp.setStrokeJoin(skia.Paint.kMiter_Join)
        bp.setImageFilter(skia.ImageFilters.Blur(r * 0.03, r * 0.03))
        canvas.drawPath(b, bp)
    canvas.restore()
    gl = skia.Path()  # glass highlight
    gl.addArc(skia.Rect.MakeXYWH(-r * 0.58, -r * 0.62, r * 1.16, r * 1.22), 200, 60)
    hp = paint("#ffffff", 0.75, stroke=r * 0.09)
    hp.setStrokeCap(skia.Paint.kRound_Cap)
    canvas.drawPath(gl, hp)
    canvas.drawPath(vis, paint(darker(suit, 0.35), stroke=r * 0.07))
    canvas.restore()


def _bolt_points(x0, y0, x1, y1, seed: float, depth: int = 6, rough: float = 0.22):
    """Jagged polyline from (x0, y0) to (x1, y1) by midpoint displacement (deterministic per seed)."""
    pts = [(x0, y0), (x1, y1)]
    k = 0
    for d in range(depth):
        out = [pts[0]]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            k += 1
            n = math.sin(seed * 91.7 + k * 12.9898) * 43758.5453 % 1.0 - 0.5
            L = math.hypot(bx - ax, by - ay)
            mx, my = (ax + bx) / 2, (ay + by) / 2
            nx, ny = -(by - ay) / (L + 1e-9), (bx - ax) / (L + 1e-9)
            out += [(mx + nx * n * L * rough * 2, my + ny * n * L * rough * 2), (bx, by)]
        pts = out
    return pts


def bolt(canvas, x0, y0, x1, y1, color="#e8fbff", width=14.0, progress=1.0, t=0.0, seed=0, branches: int = 4,
         halo_color="#2ee6c0", flicker: float = 0.25):
    """Branching lightning bolt growing from (x0, y0) toward (x1, y1) as `progress` goes 0 -> 1 (slow motion when it
    grows over seconds). Branches fork off as the tip passes them; a soft halo of `halo_color` lights the air."""
    if progress <= 0:
        return
    pts = _bolt_points(x0, y0, x1, y1, seed, 6, 0.12)
    n = max(2, int(len(pts) * min(progress, 1.0)))
    live = pts[:n]
    tip = live[-1]
    fl = 1 - flicker * (0.5 + 0.5 * math.sin(t * 37 + seed * 3)) * (0.5 + 0.5 * math.sin(t * 23))
    L = math.hypot(x1 - x0, y1 - y0)
    for i in range(0, n, max(1, n // 6)):
        halo(canvas, live[i][0], live[i][1], L * 0.09, halo_color, 0.16 * fl, 2.4)
    if progress < 1:
        halo(canvas, tip[0], tip[1], L * 0.018, "#ffffff", 0.3 * fl, 2.0)
    paths = []
    main = skia.Path()
    main.moveTo(*live[0])
    for p in live[1:]:
        main.lineTo(*p)
    paths.append((main, width))
    for b in range(branches):
        f = 0.2 + 0.6 * ((math.sin(seed * 7 + b * 3.3) * 999) % 1.0)
        i = int(len(pts) * f)
        if i >= n - 1:
            continue
        bx, by = pts[i]
        ang = math.atan2(y1 - y0, x1 - x0) + (0.7 if b % 2 else -0.7) * (0.7 + 0.5 * ((b * 0.37 + seed) % 1))
        bl = L * (0.18 + 0.15 * ((b * 0.61 + seed) % 1))
        grow = min(1.0, (n - i) / (len(pts) * 0.25))
        bp = _bolt_points(bx, by, bx + math.cos(ang) * bl, by + math.sin(ang) * bl, seed + b + 1, 4, 0.18)
        bp = bp[:max(2, int(len(bp) * grow))]
        path = skia.Path()
        path.moveTo(*bp[0])
        for p in bp[1:]:
            path.lineTo(*p)
        paths.append((path, width * 0.4))
    for path, w in paths:
        glow = paint(halo_color, 0.55 * fl, stroke=w * 3.2)
        glow.setImageFilter(skia.ImageFilters.Blur(w * 1.2, w * 1.2))
        canvas.drawPath(path, glow)
    for path, w in paths:
        core = paint(color, fl, stroke=w)
        core.setStrokeJoin(skia.Paint.kMiter_Join)
        core.setStrokeCap(skia.Paint.kRound_Cap)
        canvas.drawPath(path, core)
        canvas.drawPath(path, paint("#ffffff", fl, stroke=w * 0.4))


def storm_clouds(canvas, x, y, size, color="#340c73", t=0.0, seed=0, count: int = 14, rim="#5f33c4", glow=None,
                 aspect: float = 0.45, glow_strength: float = 0.35):
    """A cumulus bank `size` wide and about `size * aspect` tall centred on (x, y): a soft rounded base topped by
    domed puffs (bigger in the middle), darker underneath, with a thin lit rim on the puff tops; puffs breathe
    slowly. `glow` lights the bank from inside (lightning in the cloud)."""
    w, h = size, size * aspect
    rnd = lambda i, k: (math.sin((i + 1) * k * 12.9898 + seed * 7.1) * 43758.5453) % 1.0
    base = skia.Path()
    base.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x - w / 2, y - h * 0.1, w, h * 0.6), h * 0.3, h * 0.3))
    mass, puffs = base, []
    for i in range(count):
        u = (i + 0.5 * rnd(i, 1)) / count
        dome = math.sin(math.pi * u) ** 0.7
        br = h * (0.22 + 0.3 * dome) * (0.75 + 0.5 * rnd(i, 2)) * (1 + 0.025 * math.sin(t * 0.7 + i * 1.7))
        bx = x - w / 2 + u * w
        by = y - h * 0.1 - dome * h * 0.25 + br * 0.35 + (rnd(i, 3) - 0.5) * h * 0.15
        puffs.append((bx, by, br))
        c = skia.Path()
        c.addCircle(bx, by, br)
        mass = skia.Op(mass, c, skia.PathOp.kUnion_PathOp) or mass
    top, bottom = y - h * 0.75, y + h * 0.5
    canvas.drawPath(mass, linear_paint(lighter(color, 0.1), darker(color, 0.45), top, bottom))
    canvas.save()
    canvas.clipPath(mass, doAntiAlias=True)
    if glow and glow_strength > 0:
        halo(canvas, x, y + h * 0.05, w * 0.25, glow, min(glow_strength, 1.0), 2.0)
    for bx, by, br in puffs:  # mid-tone light on each puff, soft shadow where it sits on the bank
        canvas.drawCircle(bx - br * 0.2, by - br * 0.25, br * 0.6, paint(lighter(color, 0.18), 0.35, blur=br * 0.3))
        canvas.drawCircle(bx + br * 0.2, by + br * 0.95, br * 0.7, paint(darker(color, 0.35), 0.35, blur=br * 0.4))
    shifted = skia.Path(mass)
    shifted.offset(h * 0.03, h * 0.06)
    edge = skia.Op(mass, shifted, skia.PathOp.kDifference_PathOp)  # thin lit rim along the outer top edge only
    if edge:
        canvas.drawPath(edge, paint(rim, 0.75))
    canvas.restore()


def burst(canvas, x, y, size, color="#b9a3ff", t=0.0, core="#ffffff", rings: int = 3, pulse: float = 1.4, tilt: float = 0.45):
    """A blast opening seen at an angle: a bright core, a glowing elliptical well and rings pulsing outward
    (`pulse` per second). `tilt` squashes it vertically (0.45 = looking down at ~30 degrees)."""
    canvas.save()
    canvas.translate(x, y)
    canvas.scale(1, tilt)
    halo(canvas, 0, 0, size * 0.55, color, 0.9, 1.8)
    for i in range(rings):
        ph = (t * pulse + i / rings) % 1.0
        canvas.drawCircle(0, 0, size * (0.2 + 0.4 * ph), paint(lighter(color, 0.3), 0.5 * (1 - ph), stroke=size * 0.025))
    well = skia.Path()
    well.addCircle(0, 0, size * 0.42)
    canvas.drawPath(well, paint(darker(color, 0.25), 0.35, stroke=size * 0.05))
    halo(canvas, 0, 0, size * 0.25 * (1 + 0.08 * math.sin(t * 2 * math.pi * pulse)), core, 1.0, 1.6)
    canvas.restore()


def light_shafts(canvas, width, height, t=0.0, color="#7d5cff", count: int = 5, seed=0, strength: float = 0.18):
    """Soft vertical columns of light falling from the top, slowly breathing (distant storm glow)."""
    for i in range(count):
        r = (math.sin((i + 1) * 12.9898 + seed) * 43758.5453) % 1.0
        x = width * (0.1 + 0.8 * (i + r * 0.6) / count)
        w = width * (0.03 + 0.05 * r)
        a = strength * (0.6 + 0.4 * math.sin(t * (0.4 + r * 0.5) + i * 2))
        sh = skia.Paint(AntiAlias=True)
        sh.setShader(skia.GradientShader.MakeLinear([skia.Point(x, 0), skia.Point(x, height * 0.8)],
                                                    [argb(color, a), argb(color, 0.0)]))
        sh.setImageFilter(skia.ImageFilters.Blur(w * 0.4, 0))
        canvas.drawRect(skia.Rect.MakeXYWH(x - w / 2, 0, w, height * 0.8), sh)


def glider(canvas, x, y, size, color="#3b6fd6", t=0.0, seed=0.0):
    """Small winged sky creature (an original flapping manta-like silhouette) centred on (x, y)."""
    flap = math.sin(t * 5 + seed * 6)
    p = skia.Path()
    p.moveTo(-size * 0.5, flap * size * 0.18)
    p.quadTo(-size * 0.2, -size * 0.15, 0, -size * 0.05)
    p.quadTo(size * 0.2, -size * 0.15, size * 0.5, flap * size * 0.18)
    p.quadTo(size * 0.2, size * 0.05, size * 0.12, size * 0.12)
    p.lineTo(size * 0.02, size * 0.4)
    p.lineTo(-size * 0.04, size * 0.12)
    p.quadTo(-size * 0.2, size * 0.05, -size * 0.5, flap * size * 0.18)
    p.close()
    canvas.drawPath(p, paint(color, 0.9))
    canvas.drawPath(p, paint(lighter(color, 0.35), 0.5, stroke=size * 0.02))


# ------------------------------------------------------------------ long-form craft (measured on the storm study)
def _rnd(i, k, seed=0.0):
    return (math.sin((i + 1) * 12.9898 + k * 78.233 + seed * 7.1) * 43758.5453) % 1.0


@lru_cache(maxsize=None)
def _grain_shader(seed: int = 0) -> skia.Shader:
    """Tileable stipple: sparse bright specks, used to break up soft glows the way the long-form films do."""
    import numpy as np
    g = np.random.default_rng(seed).random((256, 256))
    a = ((g > 0.55) * g * 255).astype(np.uint8)
    rgba = np.ascontiguousarray(np.dstack([np.full_like(a, 255)] * 3 + [a]))
    img = skia.Image.fromarray(rgba, colorType=skia.kRGBA_8888_ColorType)
    return img.makeShader(skia.TileMode.kRepeat, skia.TileMode.kRepeat, skia.SamplingOptions())


def grain(canvas, width, height, t=0.0, strength: float = 0.06):
    """Film-grain overlay that shimmers 12 times a second; keep it faint (0.04-0.08)."""
    p = skia.Paint(Alphaf=strength, BlendMode=skia.BlendMode.kOverlay)
    p.setShader(_grain_shader(int(t * 12) % 4))
    canvas.drawRect(skia.Rect.MakeWH(width, height), p)


def glow_pool(canvas, x, y, r, color="#eb02cf", strength: float = 1.0, grain_amount: float = 0.35, t=0.0):
    """Saturated pool of light (magma, bioluminescence, light behind clouds) whose soft edge breaks into stipple
    instead of a smooth blur - the grain lives only inside the light."""
    rect = skia.Rect.MakeXYWH(x - r, y - r, 2 * r, 2 * r)
    canvas.saveLayer(rect)
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y), max(r, 1.0),
                                               [argb(color, strength), argb(color, strength * 0.85), argb(color, 0)],
                                               [0.0, 0.55, 1.0]))
    canvas.drawCircle(x, y, r, p)
    if grain_amount > 0:
        g = skia.Paint(Alphaf=grain_amount, BlendMode=skia.BlendMode.kDstOut)
        g.setShader(_grain_shader(int(t * 12) % 4))
        canvas.drawRect(rect, g)
    canvas.restore()


def zigzag(x0, y0, x1, y1, seed=0, turns: int = 6, swing: float = 0.35):
    """Angular path with hard alternating kinks (lightning, energy, cracks): each leg swings sideways by `swing`
    of the leg length, alternating sides, with jittered spacing."""
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    nx, ny = -(y1 - y0) / L, (x1 - x0) / L
    pts = [(x0, y0)]
    for i in range(1, turns):
        u = (i + (_rnd(i, 1, seed) - 0.5) * 0.6) / turns
        side = (1 if i % 2 else -1) * swing * L / turns * (0.6 + 0.8 * _rnd(i, 2, seed))
        pts.append((x0 + (x1 - x0) * u + nx * side, y0 + (y1 - y0) * u + ny * side))
    pts.append((x1, y1))
    return pts


def _partial(pts, k):
    if k >= 1:
        return list(pts)
    seg = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
    left, out = sum(seg) * max(k, 0.0), [pts[0]]
    for a, b, s in zip(pts, pts[1:], seg):
        if left >= s:
            out.append(b)
            left -= s
        else:
            f = left / s if s else 0
            out.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
            break
    return out if len(out) > 1 else [pts[0], pts[0]]


def _ribbon(pts, w0, w1):
    n, left, right = len(pts), [], []
    for i, (x, y) in enumerate(pts):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        d = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
        nx, ny = -(b[1] - a[1]) / d, (b[0] - a[0]) / d
        w = (w0 + (w1 - w0) * (i / max(n - 1, 1)) ** 2) / 2  # stays thick, then tapers fast to the tip
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    p = skia.Path()
    p.moveTo(*left[0])
    for q in left[1:] + right[::-1]:
        p.lineTo(*q)
    p.close()
    return p


def crackle(canvas, x, y, size, t, seed=0, color="#c8fbff", alpha: float = 0.85):
    """Three thin jittering sparks around a point, re-drawn 12 times a second."""
    frame = math.floor(t * 12)
    for j in range(3):
        a = _rnd(j, 3, seed) * 6.28 + frame * 0.7
        p = skia.Path()
        px, py = x, y
        p.moveTo(px, py)
        for k in range(4):
            a += (_rnd(k + j * 7, 4, seed + frame) - 0.5) * 1.6
            px += math.cos(a) * size / 4
            py += math.sin(a) * size / 4
            p.lineTo(px, py)
        canvas.drawPath(p, paint(color, alpha, stroke=max(1.2, size * 0.02)))


def ribbon_bolt(canvas, pts, progress=1.0, width=24.0, t=0.0, seed=0, glow="#53fff0", core="#ffffff",
                edge="#bffcff", glow_strength: float = 1.0, sparks: bool = True):
    """Thick flat lightning ribbon along an angular polyline (see `zigzag`), tapering to a point: a bright core
    inside a cyan edge, a tight blurred glow, small faint halos and crackling side sparks. `progress` reveals it
    from the first point, so a slow 0 -> 1 is a slow-motion strike."""
    pp = _partial(pts, progress)
    if len(pp) < 2 or all(p == pp[0] for p in pp):
        return
    w1 = width * 0.15 if progress >= 1 else width * 0.6
    for x, y in pp[::2]:
        halo(canvas, x, y, width * 2.2, glow, 0.14 * glow_strength, 2.0)
    body = _ribbon(pp, width, w1)
    canvas.drawPath(body, paint(glow, 0.55 * glow_strength, blur=width * 0.9))
    canvas.drawPath(body, paint(edge))
    canvas.drawPath(_ribbon(pp, width * 0.55, w1 * 0.5), paint(core))
    if sparks:
        for i in range(1, len(pp) - 1, 2):
            crackle(canvas, pp[i][0], pp[i][1], width * 3.5, t, seed + i)


PUFF_SHAPES = {  # outlines in units of `size` around the element centre
    "tower": [(-0.5, -0.45), (0.5, -0.5), (0.35, -0.25), (0.12, -0.2), (0.18, 0.5), (-0.2, 0.5), (-0.12, -0.2),
              (-0.4, -0.25)],
    "mound": [(-0.5, 0.25), (-0.3, -0.1), (0.0, -0.25), (0.3, -0.1), (0.5, 0.25)],
    "column": [(-0.15, -0.5), (0.15, -0.5), (0.2, 0.5), (-0.2, 0.5)],
    "blob": [(math.cos(a) * 0.5, math.sin(a) * 0.35) for a in [i * math.pi / 6 for i in range(12)]],
}


def _op(a, b, op):
    """Skia path boolean that returns None instead of raising on degenerate geometry."""
    try:
        return skia.Op(a, b, op)
    except RuntimeError:
        return None


def _inside(px, py, poly):
    hit = False
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
        if (ay > py) != (by > py) and px < ax + (bx - ax) * (py - ay) / (by - ay):
            hit = not hit
    return hit


def puff_mass(canvas, x, y, size, color="#1a0d2a", t=0.0, seed=0, shape="tower", count: int = 70,
              rim="#5f33c4", light=(-0.6, -0.8), progress: float = 1.0, puff: float = 0.06, glow=None,
              glow_strength: float = 0.0):
    """Cauliflower mass (thunderhead, ash plume, smoke, foliage) filling an outline with many small overlapping
    puffs: a darker body, puffs lit on the `light` side and a thin lit rim. `shape` is a preset name or a list of
    [x, y] points in units of `size`. `progress` grows it from the bottom up (rising plume). `glow` lights it from
    inside (lightning in a cloud, fire in smoke) without washing out the frame around it."""
    poly = PUFF_SHAPES[shape] if isinstance(shape, str) else [tuple(p) for p in shape]
    if sum(ax * by - bx * ay for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1])) < 0:
        poly = poly[::-1]  # same winding as the puff circles, so the union has no cancelled holes
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    puffs, i = [], 0
    while len(puffs) < count and i < count * 40:
        u, v = min(xs) + (max(xs) - min(xs)) * _rnd(i, 1, seed), min(ys) + (max(ys) - min(ys)) * _rnd(i, 2, seed)
        if _inside(u, v, poly):
            puffs.append((u, v, puff * (0.6 + 0.8 * _rnd(i, 3, seed)), True))
        i += 1
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):  # puffs on the outline make the bumpy silhouette
        L = math.hypot(bx - ax, by - ay)
        for j in range(max(1, int(L / (puff * 1.2)))):
            f = j / max(1, int(L / (puff * 1.2)))
            puffs.append((ax + (bx - ax) * f, ay + (by - ay) * f, puff * (0.7 + 0.6 * _rnd(j, 5, seed + ax)), False))
    top, bottom = min(ys), max(ys)
    cut = bottom - (bottom - top + puff * 2) * progress
    mass = skia.Path()
    live = []
    for u, v, r, inner in puffs:
        grow = min(1.0, max(0.0, (cut - v) / -(puff * 2) + 1)) if progress < 1 else 1.0
        if grow <= 0:
            continue
        rr = r * size * grow * (1 + 0.03 * math.sin(t * 0.8 + u * 9 + v * 7))
        live.append((x + u * size, y + v * size, rr, inner))
        mass.addCircle(x + u * size, y + v * size, rr)
    if not live:
        return
    core = skia.Path()  # fill the outline itself too (up to the growth line), so sparse puffs never leave holes
    core.addPoly([skia.Point(x + u * size * 0.92, y + v * size * 0.92) for u, v in poly], True)
    if progress < 1:
        core = _op(core, skia.Path.Rect(skia.Rect.MakeLTRB(x - size, y + (cut + puff) * size, x + size, y + size)),
                   skia.PathOp.kIntersect_PathOp)
    mass = (_op(mass, core, skia.PathOp.kUnion_PathOp) if core else None) or _op(mass, skia.Path(), skia.PathOp.kUnion_PathOp) or mass
    lx, ly = light
    shade, lit = darker(color, 0.4), lighter(color, 0.22)
    canvas.drawPath(mass, paint(color))
    canvas.save()
    canvas.clipPath(mass, doAntiAlias=True)
    lobes = [q for i, q in enumerate(live) if q[3] and _rnd(i, 7, seed) < 0.35]
    reach = max(abs((q[0] - x) * lx + (q[1] - y) * ly) for q in live) or 1.0
    for px, py, r, _ in sorted(lobes, key=lambda q: (q[0] - x) * lx + (q[1] - y) * ly):  # scalloped crevices
        f = 0.5 + 0.5 * ((px - x) * lx + (py - y) * ly) / reach  # lobes facing the light are lighter
        canvas.drawCircle(px, py, r * 1.15, paint(shade))
        canvas.drawCircle(px + lx * r * 0.2, py + ly * r * 0.2, r * 1.1, paint(mix(color, lit, 0.6 * f)))
    away = skia.Path(mass)
    away.offset(-lx * size * 0.035, -ly * size * 0.035)
    sunlit = _op(mass, away, skia.PathOp.kDifference_PathOp)
    if sunlit:
        canvas.drawPath(sunlit, paint(lit))
    if glow and glow_strength > 0:
        g = skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kScreen)
        g.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y), size * 0.6,
                                                   [argb(glow, min(1.0, glow_strength)), argb(glow, 0.0)], [0.0, 1.0]))
        canvas.drawPaint(g)
    if rim:
        sh = skia.Path(mass)
        sh.offset(-lx * size * 0.006, -ly * size * 0.006)
        edge = _op(mass, sh, skia.PathOp.kDifference_PathOp)
        if edge:
            canvas.drawPath(edge, paint(rim, 0.8))
    canvas.restore()


def puff_band(canvas, x0, y0, x1, y1, thickness, color="#2a0d52", inner="#3d1a78", dots="#6b3fd0", t=0.0, seed=0,
              side: int = 1, count: int = 60):
    """A band of overlapping puffs along a line (canyon walls of cloud, ridges, reefs, smoke trails): an outer row,
    a lighter inner row offset toward `side` (+1/-1 = which normal faces the viewer's open space) and dotted
    bubbles along the lit edge."""
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    nx, ny = -(y1 - y0) / L * side, (x1 - x0) / L * side
    outer, inside = skia.Path(), skia.Path()
    for i in range(count):
        u = i / (count - 1)
        px, py = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        b = 1 + 0.03 * math.sin(t * 0.9 + i)
        outer.addCircle(px - nx * thickness * 0.3, py - ny * thickness * 0.3, thickness * (0.45 + 0.3 * _rnd(i, 1, seed)) * b)
        inside.addCircle(px + nx * thickness * 0.05, py + ny * thickness * 0.05, thickness * (0.3 + 0.25 * _rnd(i, 2, seed)) * b)
    canvas.drawPath(outer, paint(color))
    canvas.drawPath(inside, paint(inner))
    for i in range(count):
        if dots and _rnd(i, 3, seed) < 0.45:
            u = i / (count - 1)
            canvas.drawCircle(x0 + (x1 - x0) * u + nx * thickness * 0.3, y0 + (y1 - y0) * u + ny * thickness * 0.3,
                              thickness * (0.12 + 0.1 * _rnd(i, 4, seed)), paint(dots, 0.9))


def vortex(canvas, x, y, size, color="#7e4cf0", t=0.0, core="#ffffff", rim="#14003b", spin: float = 0.35,
           tilt: float = 0.72, rings: int = 7):
    """A well seen at an angle (whirlpool, storm eye, drain, accretion disc): dark surround, glowing bowl with a
    bright core, and dashed arcs that orbit slower toward the rim (`spin` turns per second at the core)."""
    rx, ry = size / 2, size / 2 * tilt
    bowl = skia.Rect.MakeLTRB(x - rx, y - ry, x + rx, y + ry)
    canvas.drawOval(skia.Rect.MakeLTRB(x - rx * 1.25, y - ry * 1.25, x + rx * 1.25, y + ry * 1.25), paint(rim))
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y + ry * 0.1), rx,
                                               [argb(core, 1), argb(lighter(color, 0.5), 0.95), argb(color, 0.9),
                                                argb(darker(color, 0.5), 1)], [0, 0.2, 0.45, 1.0]))
    canvas.drawOval(bowl, p)
    canvas.save()
    canvas.translate(x, y)
    canvas.scale(1, tilt)
    for ring in range(rings):
        r = rx * (0.25 + 0.7 * ring / max(rings - 1, 1))
        a0 = math.degrees(t * spin * 2 * math.pi / (1 + ring * 0.6)) + ring * 47
        for k in range(3):
            arc = skia.Path()
            arc.addArc(skia.Rect.MakeXYWH(-r, -r, 2 * r, 2 * r), a0 + k * 120, 40 + 25 * _rnd(ring, k))
            canvas.drawPath(arc, paint(lighter(color, 0.6) if ring < rings // 2 else lighter(color, 0.25),
                                       0.6, stroke=max(2.0, size * 0.005)))
    canvas.restore()
    canvas.drawOval(bowl, paint(darker(color, 0.6), stroke=size * 0.02))


def _oval(cx, cy, w, h, rot=0.0) -> skia.Path:
    p = skia.Path()
    p.addOval(skia.Rect.MakeXYWH(cx - w / 2, cy - h / 2, w, h))
    if rot:
        p.transform(skia.Matrix.RotateDeg(rot, skia.Point(cx, cy)))
    return p


def _union(*paths) -> skia.Path:
    out = skia.Path()
    for p in paths:
        out = _op(out, p, skia.PathOp.kUnion_PathOp) or out
    return out


def dog(canvas, x, y, size, color="#e3a25a", t=0.0, mood="happy", seed=0.0, pose="sit", wag: float = 1.0,
        look=(0.4, 0.0), coat="#fff4e2", rim=None, stride: float = 1.4):
    """Original curly-tailed dog (Akita/Shiba look) standing on (x, y), facing right; `size` is its body length.
    `pose`: sit, walk (legs step at `stride` per second), jump (rears up to greet). `wag` is tail wags per second
    (0 = still). `coat` is the pale muzzle/chest/socks tone; `rim` a back-light edge."""
    L = size
    far = darker(color, 0.22)
    canvas.save()
    canvas.translate(x, y)
    if pose == "jump":
        canvas.rotate(-32)
        canvas.translate(L * 0.05, 0)
    breath = 1 + 0.015 * math.sin(t * 2.2 + seed)
    phase = 2 * math.pi * t * stride
    if pose == "sit":
        body = _union(_oval(-L * 0.14, -L * 0.22, L * 0.46, L * 0.42), _oval(L * 0.02, -L * 0.42, L * 0.34, L * 0.56, -22),
                      _oval(L * 0.13, -L * 0.64, L * 0.22, L * 0.32, 20))
        legs = [(L * 0.12, -L * 0.4, L * 0.13, 0.0, True), (L * 0.17, -L * 0.4, L * 0.17, 0.0, False)]
        head, tail, paws = (L * 0.2, -L * 0.8), (-L * 0.28, -L * 0.36), [(-L * 0.02, -L * 0.03)]
    else:
        body = _union(_oval(-L * 0.02, -L * 0.46, L * 0.74, L * 0.34 * breath), _oval(L * 0.3, -L * 0.58, L * 0.22, L * 0.3, 35))
        legs = []
        for i, (lx, back) in enumerate(((-L * 0.26, True), (L * 0.2, True), (-L * 0.2, False), (L * 0.26, False))):
            swing = math.sin(phase + i * math.pi / 2 + (math.pi if back else 0)) if pose == "walk" else 0.0
            if pose == "jump" and lx > 0:
                swing = 1.2
            legs.append((lx, -L * 0.42, lx + swing * L * 0.08, -L * 0.03 * max(0.0, swing), back))
        head, tail, paws = (L * 0.42, -L * 0.74), (-L * 0.3, -L * 0.6), []
    for lx0, ly0, lx1, ly1, back in legs:  # far legs first, a shade darker
        if not back:
            continue
        canvas.drawLine(lx0, ly0, lx1, ly1 - L * 0.02, _leg(far, L))
    wagr = 18 * math.sin(2 * math.pi * t * wag + seed) if wag else 0.0
    canvas.save()  # curled tail over the back
    canvas.translate(*tail)
    canvas.rotate(wagr)
    tp = skia.Path()
    tp.addCircle(0, -L * 0.1, L * 0.13)
    shade(canvas, tp, color, amount=0.25)
    canvas.drawArc(skia.Rect.MakeXYWH(-L * 0.07, -L * 0.17, L * 0.14, L * 0.14), 150, 250, False,
                   paint(coat, 0.9, stroke=L * 0.035))
    canvas.restore()
    shade(canvas, body, color, amount=0.28)
    canvas.save()
    canvas.clipPath(body, doAntiAlias=True)
    if pose == "sit":
        canvas.drawPath(_oval(L * 0.12, -L * 0.48, L * 0.14, L * 0.4, -18), paint(coat, 0.95))  # chest bib
    else:
        canvas.drawPath(_oval(L * 0.02, -L * 0.33, L * 0.6, L * 0.12), paint(coat, 0.85))  # pale belly
    if rim:
        rim_light(canvas, body, rim, L * 0.025)
    canvas.restore()
    for lx0, ly0, lx1, ly1, back in legs:
        if back:
            continue
        canvas.drawLine(lx0, ly0, lx1, ly1 - L * 0.02, _leg(color, L))
        canvas.drawCircle(lx1, ly1 - L * 0.03, L * 0.045, paint(coat))
    for px, py in paws:
        canvas.drawPath(_oval(px, py, L * 0.18, L * 0.07), paint(lighter(color, 0.05)))
        canvas.drawPath(_oval(px + L * 0.05, py, L * 0.08, L * 0.06), paint(coat))
    hx, hy = head
    tilt = 4 * math.sin(t * 0.9 + seed)
    canvas.save()
    canvas.translate(hx, hy)
    canvas.rotate(tilt)
    for ex, lean in ((-L * 0.09, -14), (L * 0.05, 12)):  # pointed ears
        ear = skia.Path()
        ear.moveTo(ex - L * 0.06, -L * 0.08)
        ear.lineTo(ex + lean * L * 0.002, -L * 0.25)
        ear.lineTo(ex + L * 0.07, -L * 0.09)
        ear.close()
        shade(canvas, ear, color, amount=0.2)
        inner = skia.Path()
        inner.moveTo(ex - L * 0.025, -L * 0.1)
        inner.lineTo(ex + lean * L * 0.0018, -L * 0.2)
        inner.lineTo(ex + L * 0.035, -L * 0.1)
        inner.close()
        canvas.drawPath(inner, paint(hue_toward(coat, 350, 30, 0.25), 0.9))
    skull = _union(_oval(0, 0, L * 0.34, L * 0.3), _oval(L * 0.15, L * 0.05, L * 0.2, L * 0.14))
    shade(canvas, skull, color, amount=0.22)
    canvas.save()
    canvas.clipPath(skull, doAntiAlias=True)
    canvas.drawPath(_oval(L * 0.13, L * 0.09, L * 0.3, L * 0.14), paint(coat))  # pale muzzle and cheeks
    canvas.drawPath(_oval(-L * 0.08, -L * 0.08, L * 0.05, L * 0.03), paint(coat, 0.8))  # brow spot
    if rim:
        rim_light(canvas, skull, rim, L * 0.02)
    canvas.restore()
    canvas.drawPath(_oval(L * 0.245, L * 0.02, L * 0.06, L * 0.045), paint("#2a1a22"))  # nose
    canvas.drawCircle(L * 0.235, L * 0.01, L * 0.008, paint("#ffffff", 0.7))
    mouth = skia.Path()
    if mood in ("happy", "surprised") and pose != "sit" or mood == "happy":
        mouth.moveTo(L * 0.14, L * 0.1)
        mouth.quadTo(L * 0.19, L * 0.15, L * 0.24, L * 0.08)
        canvas.drawPath(mouth, paint("#2a1a22", stroke=L * 0.012))
        if mood == "happy":
            canvas.drawPath(_oval(L * 0.19, L * 0.14, L * 0.05, L * 0.06), paint("#ff7a9a"))  # tongue
    else:
        mouth.moveTo(L * 0.14, L * 0.11)
        mouth.quadTo(L * 0.19, L * 0.09, L * 0.23, L * 0.1)
        canvas.drawPath(mouth, paint("#2a1a22", stroke=L * 0.01))
    face(canvas, L * 0.02, -L * 0.01, L * 0.26, mood, t, look, seed, mouth=False)
    canvas.restore()
    canvas.restore()


def _leg(color, L) -> skia.Paint:
    p = paint(color, stroke=L * 0.1)
    p.setStrokeCap(skia.Paint.kRound_Cap)
    return p


def train(canvas, x, y, size, color="#7a2f2a", t=0.0, seed=0, cars: int = 2, lights="#ffe7a3", band="#f1dcb0",
          lit: float = 1.0):
    """Side-view train standing on rails at (x, y), the lead car's nose at x and the rest trailing left; `size` is one
    car's length. Lit windows glow `lights` (scale with `lit` 0-1); a pale `band` runs along the cars."""
    L, H = size, size * 0.3
    canvas.save()
    canvas.translate(x, y)
    canvas.drawRect(skia.Rect.MakeLTRB(-L * cars - L, -L * 0.012, L * 0.6, L * 0.012), paint("#1b1530", 0.9))  # rail
    for c in range(cars):
        x0 = -L * (c + 1) + L * 0.02
        car = skia.Path()
        car.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x0, -H - L * 0.07, L * 0.96, H), L * 0.05, L * 0.05))
        if c == 0:
            nose = skia.Path()
            nose.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x0 + L * 0.6, -H - L * 0.07, L * 0.4, H), H * 0.45, H * 0.45))
            car = _union(car, nose)
        shade(canvas, car, color, light=(0.0, -1.0), amount=0.25)
        canvas.save()
        canvas.clipPath(car, doAntiAlias=True)
        canvas.drawRect(skia.Rect.MakeXYWH(x0, -L * 0.17, L * 1.1, H * 0.12), paint(band, 0.9))
        for w in range(6):
            wx = x0 + L * (0.06 + w * 0.15)
            win = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(wx, -H - L * 0.03, L * 0.1, H * 0.32), L * 0.015, L * 0.015)
            flick = 0.85 + 0.15 * math.sin(t * 3 + w + c * 2 + seed)
            canvas.drawRRect(win, paint(mix(darker(color, 0.5), lights, lit * flick)))
            if lit > 0.05:
                halo(canvas, wx + L * 0.05, -H + L * 0.02, L * 0.08, lights, 0.25 * lit, 1.6)
        for d in (0.24, 0.66):  # doors
            canvas.drawRect(skia.Rect.MakeXYWH(x0 + L * d, -H - L * 0.04, L * 0.008, H * 0.95), paint(darker(color, 0.35), 0.8))
        canvas.restore()
        canvas.drawRect(skia.Rect.MakeXYWH(x0 + L * 0.3, -H - L * 0.1, L * 0.3, L * 0.03), paint(darker(color, 0.4)))  # roof vent
        for wx in (0.15, 0.8):  # bogies and wheels
            canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x0 + L * (wx - 0.1), -L * 0.08, L * 0.2, L * 0.04),
                                                   L * 0.01, L * 0.01), paint("#231a33"))
            for k in (-0.05, 0.05):
                canvas.drawCircle(x0 + L * (wx + k), -L * 0.035, L * 0.03, paint("#2e2440"))
    canvas.restore()


def skyline(canvas, x, y, size, color="#24183f", t=0.0, seed=0, count: int = 12, windows="#ffd27a",
            lit: float = 0.6, height: float = 0.35):
    """Row of low city buildings standing on (x, y), `size` wide: flat and pitched roofs, a few glowing windows that
    flicker on and off slowly. Draw two rows (darker, smaller one behind) for depth."""
    w = size / count
    for i in range(count):
        r1, r2, r3 = _rnd(i, 1, seed), _rnd(i, 2, seed), _rnd(i, 3, seed)
        bw, bh = w * (0.8 + 0.5 * r1), size * height * (0.35 + 0.65 * r2)
        bx = x - size / 2 + i * w + w * 0.1
        tone = darker(color, 0.12) if i % 2 else color
        b = skia.Path()
        b.addRect(skia.Rect.MakeXYWH(bx, y - bh, bw, bh))
        if r3 > 0.55:  # pitched tile roof
            roof = skia.Path()
            roof.moveTo(bx - bw * 0.12, y - bh)
            roof.lineTo(bx + bw / 2, y - bh - bw * 0.3)
            roof.lineTo(bx + bw * 1.12, y - bh)
            roof.close()
            canvas.drawPath(roof, paint(darker(tone, 0.2)))
        canvas.drawPath(b, paint(tone))
        canvas.drawRect(skia.Rect.MakeXYWH(bx, y - bh, bw * 0.12, bh), paint(lighter(tone, 0.08), 0.6))
        cols, rows = max(1, int(bw / (w * 0.3))), max(1, int(bh / (w * 0.4)))
        for cx in range(cols):
            for ry in range(rows):
                k = _rnd(i * 31 + cx * 7 + ry, 4, seed)
                on = k < lit * (0.75 + 0.25 * math.sin(t * 0.3 + k * 40))
                if not on:
                    continue
                wx, wy = bx + bw * (0.2 + 0.6 * (cx + 0.5) / cols), y - bh + bh * (0.15 + 0.7 * (ry + 0.5) / rows)
                canvas.drawRect(skia.Rect.MakeXYWH(wx - w * 0.06, wy - w * 0.08, w * 0.12, w * 0.16), paint(windows, 0.85))


def lamp(canvas, x, y, size, color="#ffd27a", t=0.0, post="#1d1433", lit: float = 1.0):
    """Street lamp standing on (x, y), `size` tall, its head glowing `color` scaled by `lit`."""
    canvas.drawRect(skia.Rect.MakeXYWH(x - size * 0.02, y - size, size * 0.04, size), paint(post))
    canvas.drawRect(skia.Rect.MakeXYWH(x - size * 0.05, y - size * 0.04, size * 0.1, size * 0.04), paint(post))
    head = skia.Path()
    head.moveTo(x - size * 0.07, y - size * 0.98)
    head.lineTo(x + size * 0.07, y - size * 0.98)
    head.lineTo(x + size * 0.05, y - size * 1.1)
    head.lineTo(x - size * 0.05, y - size * 1.1)
    head.close()
    canvas.drawPath(head, paint(mix(darker(color, 0.5), color, lit)))
    canvas.drawRect(skia.Rect.MakeXYWH(x - size * 0.09, y - size * 1.14, size * 0.18, size * 0.04), paint(post))
    if lit > 0.02:
        halo(canvas, x, y - size * 1.04, size * 0.22, color, 0.45 * lit * (0.95 + 0.05 * math.sin(t * 7)), 2.4)


def weather(canvas, width, height, t=0.0, kind="rain", count: int = 80, color=None, seed=0):
    """Falling weather over the whole frame: rain (fast slanted streaks), snow (slow swaying flakes) or petals
    (tumbling pink blossoms)."""
    for i in range(count):
        fx, fy, fz = _rnd(i, 1, seed), _rnd(i, 2, seed), _rnd(i, 3, seed)
        near = 0.5 + fz
        if kind == "rain":
            py = ((fy + t * 1.6 * near) % 1.1 - 0.05) * height
            px = (fx * 1.2 - 0.1) * width + (py / height) * width * 0.08
            canvas.drawLine(px, py, px - width * 0.006 * near, py - height * 0.035 * near,
                            paint(color or "#a9c8ff", 0.25 + 0.3 * fz, stroke=width * 0.0016 * near))
        else:
            speed = 0.06 if kind == "snow" else 0.08
            py = ((fy + t * speed * near) % 1.1 - 0.05) * height
            px = fx * width + math.sin(t * 0.9 + i) * width * 0.02
            r = width * (0.003 + 0.004 * fz)
            if kind == "snow":
                canvas.drawCircle(px, py, r, paint(color or "#f4f7ff", 0.5 + 0.4 * fz))
            else:
                canvas.drawPath(_oval(px, py, r * 2.4, r * 1.4, (t * 90 + i * 40) % 360), paint(color or "#ffb3c8", 0.6 + 0.3 * fz))


def person(canvas, x, y, size, color="#3d4a7a", t=0.0, mood="happy", seed=0.0, skin="#f2b48a", hair="#2a1a2e",
           hair_style="short", pants="#2a2340", hat=None, glasses=False, mustache=False, walk: float = 0.0,
           arm="down", look=(0.0, 0.0), rim=None, shirt="#f4ead8"):
    """Original big-headed human standing on (x, y) (feet), `size` tall, facing the viewer. `color` is the coat;
    `hair_style`: short, bob, bun, bald; optional `hat` (colour of a brimmed hat), `glasses`, `mustache`. `walk` is
    strides per second (legs and arms swing, body bobs); `arm`: down, wave, hug (both arms open)."""
    H = size
    ph = 2 * math.pi * t * walk + seed
    swing = math.sin(ph) if walk else 0.0
    bob = -abs(math.sin(ph)) * H * 0.015 if walk else math.sin(t * 1.7 + seed) * H * 0.004
    canvas.save()
    canvas.translate(x, y + bob)
    shoe = darker(pants, 0.35)
    for side in (-1, 1):  # legs swing from the hip
        canvas.save()
        canvas.translate(side * H * 0.07, -H * 0.31)
        canvas.rotate(side * swing * 14)
        canvas.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-H * 0.05, 0, H * 0.1, H * 0.29), H * 0.04, H * 0.04),
                         paint(pants if side < 0 else darker(pants, 0.12)))
        canvas.drawPath(_oval(side * H * 0.015, H * 0.295, H * 0.13, H * 0.06), paint(shoe))
        canvas.restore()
    coat = skia.Path()
    coat.moveTo(-H * 0.16, -H * 0.68)
    coat.cubicTo(-H * 0.2, -H * 0.66, -H * 0.22, -H * 0.5, -H * 0.23, -H * 0.3)
    coat.quadTo(-H * 0.23, -H * 0.25, -H * 0.18, -H * 0.25)
    coat.lineTo(H * 0.18, -H * 0.25)
    coat.quadTo(H * 0.23, -H * 0.25, H * 0.23, -H * 0.3)
    coat.cubicTo(H * 0.22, -H * 0.5, H * 0.2, -H * 0.66, H * 0.16, -H * 0.68)
    coat.close()

    def draw_arm(side, up):
        canvas.save()
        canvas.translate(side * H * 0.19, -H * 0.64)
        if up == "wave":
            canvas.rotate(-side * (150 + 12 * math.sin(t * 9)))
        elif up == "hug":
            canvas.rotate(-side * (60 + 6 * math.sin(t * 3)))
        else:
            canvas.rotate(side * swing * 16 - side * 10)
        canvas.drawLine(0, 0, 0, H * 0.27, paint(darker(color, 0.08), stroke=H * 0.085))
        canvas.drawCircle(0, H * 0.3, H * 0.04, paint(skin))
        canvas.restore()
    draw_arm(-1, arm if arm in ("hug",) else "down")
    shade(canvas, coat, color, amount=0.26)
    canvas.save()
    canvas.clipPath(coat, doAntiAlias=True)
    lapel = skia.Path()
    lapel.moveTo(-H * 0.07, -H * 0.69)
    lapel.lineTo(0, -H * 0.52)
    lapel.lineTo(H * 0.07, -H * 0.69)
    lapel.close()
    canvas.drawPath(lapel, paint(shirt))
    canvas.drawLine(0, -H * 0.52, 0, -H * 0.25, paint(darker(color, 0.2), stroke=H * 0.006))
    for by in (-0.46, -0.37):
        canvas.drawCircle(H * 0.025, H * by, H * 0.008, paint(darker(color, 0.35)))
    if rim:
        rim_light(canvas, coat, rim, H * 0.012)
    canvas.restore()
    draw_arm(1, arm)
    canvas.drawRect(skia.Rect.MakeXYWH(-H * 0.035, -H * 0.73, H * 0.07, H * 0.06), paint(darker(skin, 0.12)))
    hx, hy, r = 0.0, -H * 0.86, H * 0.15
    tilt = 3 * math.sin(t * 0.8 + seed)
    canvas.save()
    canvas.translate(hx, hy)
    canvas.rotate(tilt)
    if hair_style == "bob":
        canvas.drawPath(_oval(0, r * 0.15, r * 2.35, r * 2.2), paint(darker(hair, 0.1)))
    if hair_style == "bun":
        canvas.drawCircle(0, -r * 1.05, r * 0.4, paint(hair))
    for side in (-1, 1):
        canvas.drawCircle(side * r * 0.97, r * 0.1, r * 0.2, paint(darker(skin, 0.08)))
    head = _oval(0, 0, r * 2, r * 2.05)
    shade(canvas, head, skin, amount=0.16)
    if hair_style != "bald":
        cap = skia.Path()
        cap.addArc(skia.Rect.MakeXYWH(-r * 1.04, -r * 1.06, r * 2.08, r * 2.1), 180, 180)
        cap.quadTo(r * 0.6, -r * 0.55, -r * 0.1, -r * 0.5)
        cap.quadTo(-r * 0.75, -r * 0.4, -r * 1.04, 0)
        cap.close()
        shade(canvas, cap, hair, amount=0.25)
        canvas.drawArc(skia.Rect.MakeXYWH(-r * 0.7, -r * 0.95, r * 0.8, r * 0.5), 200, 70, False,
                       paint(lighter(hair, 0.35), 0.6, stroke=r * 0.06))
    if rim:
        canvas.save()
        canvas.clipPath(head, doAntiAlias=True)
        rim_light(canvas, head, rim, r * 0.08)
        canvas.restore()
    face(canvas, 0, r * 0.15, r * 1.5, mood, t, look, seed, mouth=not mustache)
    if mustache:
        m = skia.Path()
        m.moveTo(-r * 0.32, r * 0.5)
        m.quadTo(0, r * 0.28, r * 0.32, r * 0.5)
        m.quadTo(0, r * 0.42, -r * 0.32, r * 0.5)
        canvas.drawPath(m, paint(hair))
        canvas.drawPath(m, paint(hair, stroke=r * 0.08))
    if glasses:
        for side in (-1, 1):
            canvas.drawCircle(side * r * 0.36, r * 0.08, r * 0.27, paint("#1b1235", 0.85, stroke=r * 0.05))
        canvas.drawLine(-r * 0.1, r * 0.06, r * 0.1, r * 0.06, paint("#1b1235", 0.85, stroke=r * 0.05))
    if hat:
        canvas.drawPath(_oval(0, -r * 0.62, r * 2.7, r * 0.42), paint(darker(hat, 0.12)))
        crown = skia.Path()
        crown.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-r * 0.78, -r * 1.42, r * 1.56, r * 0.85), r * 0.3, r * 0.3))
        shade(canvas, crown, hat, amount=0.22)
        canvas.drawRect(skia.Rect.MakeXYWH(-r * 0.78, -r * 0.82, r * 1.56, r * 0.16), paint(lighter(hat, 0.3), 0.85))
    canvas.restore()
    canvas.restore()
