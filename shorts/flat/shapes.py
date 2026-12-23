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
    if mood == "sleep":
        for side in (-1, 1):
            ex, ey = x + side * size * 0.24, y - size * 0.06
            lid = skia.Path()
            lid.moveTo(ex - eye_r, ey)
            lid.quadTo(ex, ey + eye_r * 1.0, ex + eye_r, ey)
            canvas.drawPath(lid, paint("#1b1235", stroke=size * 0.04))
            canvas.drawOval(skia.Rect.MakeXYWH(ex - eye_r * 1.1, ey + eye_r * 1.4, eye_r * 2.2, eye_r * 1.0), paint("#ff6f91", 0.35))
        return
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
    elif mood == "eyes":
        pass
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


# ---------------------------------------------------------------- props and creatures

def tardigrade(canvas, x, y, size, color="#f4a886", t=0.0, curl: float = 0.0, mood="happy", seed=0.0):
    """Original cartoon water bear facing right, centred on (x, y); `size` is its body length.
    `curl` 0 -> 1 morphs it into a dried, sleeping 'tun' ball."""
    ink = "#5a2a3a"
    if curl < 1:
        s = 1 - curl
        canvas.save()
        canvas.translate(x, y)
        canvas.scale(s, s * (1 + 0.025 * math.sin(t * 2.4 + seed)))
        L, H = size, size * 0.46
        for i in range(4):  # stubby legs with tiny claws, walking
            lx = -L * 0.32 + i * L * 0.215
            lift = max(0.0, math.sin(2 * math.pi * (t * 1.3 + i * 0.25 + seed))) * H * 0.1
            leg = skia.Rect.MakeXYWH(lx - L * 0.055, H * 0.15 - lift, L * 0.11, H * 0.45)
            canvas.drawRRect(skia.RRect.MakeRectXY(leg, L * 0.055, L * 0.055), paint(darker(color, 0.14)))
            for c in (-1, 0, 1):
                canvas.drawLine(lx + c * L * 0.022, H * 0.58 - lift, lx + c * L * 0.034, H * 0.68 - lift,
                                paint(ink, stroke=L * 0.013))
        body = skia.Path()
        for i in range(4):  # chubby segments
            seg = skia.Path()
            seg.addCircle(-L * 0.3 + i * L * 0.2, math.sin(t * 2 + i) * H * 0.02, H * (0.46 + 0.04 * (i in (1, 2))))
            body = skia.Op(body, seg, skia.PathOp.kUnion_PathOp)
        shade(canvas, body, color, amount=0.2)
        canvas.save()
        canvas.clipPath(body, doAntiAlias=True)
        canvas.drawOval(skia.Rect.MakeXYWH(-L * 0.5, H * 0.12, L * 1.0, H * 0.6), paint(lighter(color, 0.25), 0.6))  # belly
        for i in range(7):  # freckles
            h = math.sin(i * 12.9898 + 4.1) * 43758.5453
            f = h - math.floor(h)
            canvas.drawCircle(-L * 0.38 + i * L * 0.11, -H * (0.18 + 0.18 * f), H * (0.035 + 0.025 * f), paint(darker(color, 0.12), 0.7))
        canvas.restore()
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
        open_mouth = mood == "surprised"
        canvas.drawOval(skia.Rect.MakeXYWH(hx + L * 0.135, H * (0.02 if open_mouth else 0.05),
                                           H * 0.1, H * (0.16 if open_mouth else 0.08)), paint(ink))
        face(canvas, hx - L * 0.06, -H * 0.12, H * 0.95, mood if mood in ("dead", "sleep") else "eyes", t, (0.4, 0.0), seed)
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
    if mood:
        face(canvas, x, y + size * 0.02, size * 0.4, mood, t, seed=seed)


def landscape(canvas, x, y, size, color="#38b549", t=0.0, seed=0):
    """Layered hills whose horizon sits on y; `size` is the width (use > 1 frame width under a moving camera)."""
    far, mid, near = lighter(color, 0.35), color, darker(color, 0.12)
    for k, (col, amp, off, drift) in enumerate(((far, 0.08, -0.06, 0.0), (mid, 0.05, 0.0, 0.3), (near, 0.035, 0.07, 0.6))):
        path = skia.Path()
        path.moveTo(x - size / 2, y + size * 3)
        for i in range(61):
            u = i / 60
            px = x - size / 2 + u * size
            py = y + off * size - amp * size * (0.6 * math.sin(u * 7 + seed + k * 2.1) + 0.4 * math.sin(u * 13 + seed * 2 + k))
            path.lineTo(px, py)
        path.lineTo(x + size / 2, y + size * 3)
        path.close()
        canvas.drawPath(path, paint(col))
    for i in range(14):  # grass tufts on the front hill
        h = math.sin(i * 7.77 + seed * 3.1) * 43758.5453
        f = h - math.floor(h)
        gx, gy = x - size / 2 + (i + f) / 14 * size, y + size * (0.12 + 0.05 * f)
        for d in (-1, 0, 1):
            canvas.drawLine(gx, gy, gx + d * size * 0.008, gy - size * 0.022, paint(lighter(near, 0.2), stroke=size * 0.005))


def earth(canvas, x, y, size, color="#2f6fe0", t=0.0, mood=None, glow=0.5):
    """Planet Earth with drifting continents; `size` is the diameter."""
    r = size / 2
    halo(canvas, x, y, r, lighter(color, 0.3), glow)
    disc = skia.Path()
    disc.addCircle(x, y, r)
    shade(canvas, disc, color)
    canvas.save()
    canvas.clipPath(disc, doAntiAlias=True)
    shift = (t * 0.02 % 1) * 2 * r
    for dx, dy, rr, sd in ((-0.45, -0.35, 0.32, 1), (0.25, -0.1, 0.4, 4), (-0.2, 0.45, 0.28, 7), (0.75, 0.5, 0.22, 2),
                           (-1.3, 0.0, 0.36, 5), (1.4, -0.4, 0.3, 3)):
        cx = x + dx * r + shift
        cx = (cx - (x - 1.6 * r)) % (3.2 * r) + (x - 1.6 * r)
        canvas.drawPath(blob_path(cx, y + dy * r, rr * r, 0.0, 0.22, sd), paint("#3fbf5a"))
    canvas.drawCircle(x - r * 0.3, y - r * 0.3, r * 1.0, paint("#ffffff", 0.07))
    canvas.restore()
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


def sun(canvas, x, y, size, color="#ffd23f", t=0.0, mood=None):
    """Glowing sun with slowly turning rays; `size` is the disc diameter."""
    r = size / 2
    halo(canvas, x, y, r, "#ffb000", 0.6, 2.6)
    for i in range(12):
        a = 2 * math.pi * i / 12 + t * 0.15
        canvas.drawLine(x + r * 1.15 * math.cos(a), y + r * 1.15 * math.sin(a), x + r * 1.45 * math.cos(a),
                        y + r * 1.45 * math.sin(a), paint(color, 0.9, stroke=r * 0.09))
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
