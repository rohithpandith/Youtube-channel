"""Reference-matched elements: original code-drawn redraws of the look measured in long-form frames
(sitting/lying Akita with brushed fur, head-and-shoulders people, 3D-projected city blocks, head-on train,
1920s station). See README "Element kit"."""
import math, random
import skia
from ..draw import mix, paint
from .shapes import darker, lighter, hue_toward, shade, rim_light, _oval


# ---------- contour helpers ----------
def smooth(pts, n=10, closed=True):
    out, m = [], len(pts)
    rng = range(m) if closed else range(m - 1)
    for i in rng:
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[(i + 1) % m], pts[(i + 2) % m]
        if not closed:
            p0, p3 = pts[max(i - 1, 0)], pts[min(i + 2, m - 1)]
        for k in range(n):
            u = k / n
            out.append(tuple(0.5 * ((2 * p1[j]) + (-p0[j] + p2[j]) * u + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * u * u
                                    + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * u ** 3) for j in (0, 1)))
    return out


def poly(pts, closed=True):
    p = skia.Path()
    p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    if closed:
        p.close()
    return p


def _area(pts):
    return sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(len(pts))) / 2


def fur(pts, amp, spans, every=5, seed=0, lean=0.35):
    """Break the smooth contour into small swept tufts along fractional `spans` [(a, b), ...]."""
    rnd = random.Random(seed)
    sgn = 1 if _area(pts) > 0 else -1
    m, out = len(pts), []
    for i, p in enumerate(pts):
        f = i / m
        out.append(p)
        if i % every or not any(a <= f <= b for a, b in spans):
            continue
        q = pts[(i + 1) % m]
        tx, ty = q[0] - p[0], q[1] - p[1]
        d = math.hypot(tx, ty) or 1
        nx, ny = -ty / d * sgn, tx / d * sgn
        a = amp * (0.6 + 0.8 * rnd.random())
        out.append((p[0] - nx * a + tx / d * a * lean, p[1] - ny * a + ty / d * a * lean))
    return out


def blob(pts, scale, ox=0, oy=0, n=10, fur_amp=0, spans=(), seed=0):
    s = [(ox + x * scale, oy + y * scale) for x, y in smooth(pts, n)]
    if fur_amp:
        s = fur(s, fur_amp * scale, spans, seed=seed)
    return poly(s)


def fur_marks(canvas, region, color, n, seed=0, size=10.0, alpha=0.55, angle=70.0, spread=25.0):
    """Short tapered painted strokes scattered inside `region` (clip) - the brushed fur texture of their animals."""
    rnd = random.Random(seed)
    b = region.getBounds()
    canvas.save(); canvas.clipPath(region, doAntiAlias=True)
    for _ in range(n):
        x, y = rnd.uniform(b.left(), b.right()), rnd.uniform(b.top(), b.bottom())
        a = math.radians(angle + rnd.uniform(-spread, spread))
        L = size * rnd.uniform(0.6, 1.4); w = L * 0.22
        dx, dy = math.cos(a) * L, math.sin(a) * L
        px, py = -math.sin(a) * w, math.cos(a) * w
        p = skia.Path(); p.moveTo(x - px, y - py); p.quadTo(x + dx * 0.5 + px * 0.4, y + dy * 0.5 + py * 0.4, x + dx, y + dy)
        p.quadTo(x + dx * 0.5 - px * 0.2, y + dy * 0.5 - py * 0.2, x + px, y + py); p.close()
        canvas.drawPath(p, paint(color, alpha * rnd.uniform(0.6, 1.0)))
    canvas.restore()


def clipped(canvas, clip, draw):
    canvas.save(); canvas.clipPath(clip, doAntiAlias=True); draw(); canvas.restore()


# ---------- dog ----------
AKITA = dict(coat="#efdcbc", saddle="#d9ab76", pale="#fbf3e4", nose="#2a1c29", eye="#2b1a22")

BODY = [(-0.50, 0.0), (-0.57, -0.13), (-0.53, -0.30), (-0.43, -0.44), (-0.30, -0.57), (-0.16, -0.70), (-0.03, -0.80),
        (0.12, -0.78), (0.19, -0.66), (0.21, -0.52), (0.17, -0.38), (0.11, -0.24), (0.05, -0.05), (-0.12, 0.0)]
HEAD = [(-0.11, -0.84), (-0.10, -1.00), (-0.01, -1.10), (0.12, -1.13), (0.23, -1.08), (0.28, -1.00), (0.34, -0.965),
        (0.39, -0.92), (0.38, -0.86), (0.30, -0.82), (0.22, -0.75), (0.08, -0.72), (-0.06, -0.75)]
EAR_N = [(0.08, -1.09), (0.17, -1.27), (0.25, -1.05)]
EAR_F = [(-0.07, -1.01), (-0.06, -1.22), (0.05, -1.10)]


def _shadow(c, k=0.3):
    return darker(c, k)


def dog_head(canvas, mood="calm", t=0.0, look=(0.0, 0.0), c=AKITA, scale=1.0, rim=None, blink=True, seed=0):
    """Head in body units (dog sitting height = 1). Draws at current origin (dog coords)."""
    S = scale
    breathe = 0.004 * math.sin(t * 2.0 + seed)
    ear_back = {"sad": 0.06, "sleep": 0.05}.get(mood, 0.0)
    canvas.save()
    canvas.translate(0, breathe * S)
    for ear, col in ((EAR_F, darker(c["saddle"], 0.12)), (EAR_N, c["saddle"])):
        pts = [(x - ear_back * (1 if y < -1.15 else 0) * (1 + (ear is EAR_F)), y + ear_back * 0.6 * (y < -1.15)) for x, y in ear]
        e = poly([(x * S, y * S) for x, y in smooth(pts + [((pts[0][0] + pts[2][0]) / 2, pts[0][1] + 0.02)], 6)])
        canvas.drawPath(e, paint(col))
        cx = sum(p[0] for p in pts) / 3; cy = sum(p[1] for p in pts) / 3
        inner = [(cx + (x - cx) * 0.55, cy + (y - cy) * 0.55 + 0.015) for x, y in pts]
        canvas.drawPath(poly([(x * S, y * S) for x, y in smooth(inner + [((inner[0][0] + inner[2][0]) / 2, inner[0][1])], 5)]),
                        paint(hue_toward(darker(c["saddle"], 0.45), 340, 25)))
    head = blob(HEAD, S, fur_amp=0.008, spans=[(0.9, 1.0)], seed=seed + 3)
    canvas.drawPath(head, paint(c["coat"]))

    def detail():
        canvas.drawPath(_oval(0.08 * S, -1.06 * S, 0.34 * S, 0.2 * S, -8), paint(c["saddle"]))      # crown
        canvas.drawPath(_oval(-0.06 * S, -0.92 * S, 0.12 * S, 0.24 * S, 10), paint(c["saddle"], 0.85))  # back of head
        canvas.drawPath(_oval(0.30 * S, -0.845 * S, 0.24 * S, 0.13 * S, 4), paint(c["pale"]))        # muzzle
        canvas.drawPath(_oval(0.10 * S, -0.79 * S, 0.24 * S, 0.12 * S), paint(c["pale"]))          # cheek
        canvas.drawPath(_oval(0.06 * S, -0.745 * S, 0.34 * S, 0.06 * S), paint(_shadow(c["coat"], 0.14)))  # jaw shade
        fur_marks(canvas, head, darker(c["saddle"], 0.12), 26, seed + 13, 0.025 * S, 0.3, 20, 25)
        canvas.drawPath(_oval(0.0 * S, -0.80 * S, 0.22 * S, 0.12 * S, -20), paint(c["pale"]))  # cheek ruff
        if rim:
            rim_light(canvas, head, rim, 0.012 * S, away=(-0.7, -0.4))
    clipped(canvas, head, detail)
    # brow spot, eye
    ex, ey = 0.215 * S, -0.965 * S
    canvas.drawPath(_oval(ex - 0.005 * S, ey - 0.045 * S, 0.07 * S, 0.03 * S, -12), paint(c["pale"]))
    if mood == "sleep" or (blink and t > 0 and (t * 0.37 + seed + 0.5) % 1 < 0.04):
        p = skia.Path(); p.moveTo(ex - 0.03 * S, ey); p.quadTo(ex, ey + 0.015 * S, ex + 0.03 * S, ey - 0.004 * S)
        canvas.drawPath(p, paint(c["eye"], stroke=0.008 * S))
    else:
        h = {"sad": 0.042, "alert": 0.06, "happy": 0.04}.get(mood, 0.05)
        canvas.drawPath(_oval(ex, ey, 0.062 * S, h * S, -8), paint(lighter(c["coat"], 0.4)))   # light eye ring
        canvas.drawPath(_oval(ex + look[0] * 0.006 * S, ey + look[1] * 0.006 * S, 0.046 * S, (h - 0.012) * S, -8), paint(c["eye"]))
        canvas.drawCircle(ex + 0.01 * S, ey - 0.01 * S, 0.008 * S, paint("#ffffff", 0.9))
        if mood == "sad":  # heavy lid
            lid = _oval(ex, ey - 0.03 * S, 0.075 * S, 0.04 * S, 12)
            canvas.drawPath(lid, paint(c["coat"]))
            p = skia.Path(); p.moveTo(ex - 0.035 * S, ey - 0.01 * S); p.lineTo(ex + 0.035 * S, ey - 0.022 * S)
            canvas.drawPath(p, paint(darker(c["coat"], 0.5), stroke=0.006 * S))
    # nose + mouth
    canvas.drawPath(_oval(0.385 * S, -0.91 * S, 0.065 * S, 0.048 * S), paint(c["nose"]))
    canvas.drawCircle(0.375 * S, -0.922 * S, 0.008 * S, paint("#ffffff", 0.5))
    m = skia.Path()
    if mood == "happy":
        m.moveTo(0.37 * S, -0.865 * S); m.quadTo(0.31 * S, -0.80 * S, 0.25 * S, -0.835 * S)
        canvas.drawPath(m, paint(c["nose"], stroke=0.008 * S))
        canvas.drawPath(_oval(0.31 * S, -0.805 * S, 0.06 * S, 0.06 * S), paint("#e8708a"))
    else:
        m.moveTo(0.375 * S, -0.865 * S); m.quadTo(0.33 * S, -0.84 * S, 0.27 * S, -0.85 * S)
        canvas.drawPath(m, paint(darker(c["coat"], 0.6), stroke=0.007 * S))
    for i in range(3):  # whisker dots
        canvas.drawCircle((0.30 + 0.022 * i) * S, (-0.875 + 0.006 * i) * S, 0.0045 * S, paint(darker(c["coat"], 0.4)))
    canvas.restore()


def dog(canvas, x, y, size, t=0.0, mood="calm", c=AKITA, rim=None, look=(0, 0), seed=0, wag=0.0, light=(-0.6, -0.8)):
    """Sitting Akita facing right; `size` = sitting height in px; (x, y) = ground under the chest."""
    S = size
    canvas.save(); canvas.translate(x, y)
    far = darker(c["coat"], 0.18)
    # far front leg + paw
    canvas.drawPath(blob([(-0.04, -0.40), (0.04, -0.40), (0.03, -0.03), (-0.05, -0.03)], S, n=4), paint(far))
    canvas.drawPath(_oval(0.02 * S, -0.025 * S, 0.14 * S, 0.055 * S), paint(far))
    # tail (curled over the back)
    sw = 6 * math.sin(t * 2 * math.pi * wag) if wag else 0
    canvas.save(); canvas.translate(-0.40 * S, -0.52 * S); canvas.rotate(sw)
    tail = skia.Path(); tail.addCircle(0, 0, 0.10 * S)
    tp = paint(c["saddle"], stroke=0.085 * S)
    canvas.drawPath(tail, tp)
    canvas.drawArc(skia.Rect.MakeXYWH(-0.1 * S, -0.1 * S, 0.2 * S, 0.2 * S), 200, 160, False, paint(c["pale"], stroke=0.04 * S))
    canvas.restore()
    body = blob(BODY, S, fur_amp=0.014, spans=[(0.5, 0.75), (0.05, 0.3)], seed=seed)
    canvas.drawPath(body, paint(c["coat"]))
    haunch = blob([(-0.56, -0.05), (-0.58, -0.22), (-0.48, -0.38), (-0.30, -0.40), (-0.16, -0.30), (-0.12, -0.12), (-0.2, -0.02)], S)

    def body_detail():
        canvas.drawPath(blob([(-0.58, -0.2), (-0.5, -0.42), (-0.3, -0.6), (-0.1, -0.78), (0.0, -0.84), (-0.12, -0.6),
                              (-0.3, -0.46), (-0.48, -0.3)], S), paint(c["saddle"], 0.75))                                       # saddle
        canvas.drawPath(blob([(0.02, -0.74), (0.2, -0.68), (0.21, -0.45), (0.1, -0.22), (0.0, -0.4)], S,
                             fur_amp=0.015, spans=[(0.15, 0.6)], seed=seed + 1), paint(c["pale"]))  # chest bib
        canvas.drawPath(haunch, paint(lighter(c["coat"], 0.12)))
        hp = skia.Path(); hp.moveTo(-0.15 * S, -0.30 * S); hp.quadTo(-0.12 * S, -0.10 * S, -0.22 * S, -0.02 * S)
        canvas.drawPath(hp, paint(_shadow(c["coat"], 0.28), stroke=0.012 * S))   # haunch crease
        canvas.drawPath(_oval(-0.05 * S, -0.06 * S, 0.5 * S, 0.12 * S), paint(_shadow(c["coat"], 0.25)))  # belly shade
        canvas.drawPath(_oval(0.08 * S, -0.74 * S, 0.3 * S, 0.1 * S, -15), paint(_shadow(c["coat"], 0.2), 0.8))  # under-jaw shade
        fur_marks(canvas, body, darker(c["saddle"], 0.15), 70, seed + 11, 0.035 * S, 0.35, 60, 30)
        fur_marks(canvas, haunch, darker(c["coat"], 0.18), 18, seed + 12, 0.03 * S, 0.45, 110, 20)
        if rim:
            rim_light(canvas, body, rim, 0.014 * S, away=(-0.8, -0.3))
    clipped(canvas, body, body_detail)
    # back paw + near front leg
    canvas.drawPath(_oval(-0.24 * S, -0.03 * S, 0.24 * S, 0.065 * S), paint(c["pale"]))
    leg = blob([(0.05, -0.42), (0.15, -0.42), (0.145, -0.04), (0.055, -0.04)], S, n=4)
    canvas.drawPath(leg, paint(c["coat"]))
    clipped(canvas, leg, lambda: canvas.drawRect(skia.Rect.MakeLTRB(0.11 * S, -0.45 * S, 0.2 * S, 0), paint(_shadow(c["coat"], 0.15))))
    canvas.drawPath(_oval(0.125 * S, -0.03 * S, 0.16 * S, 0.06 * S), paint(c["pale"]))
    for k in range(2):
        canvas.drawLine((0.11 + k * 0.03) * S, -0.045 * S, (0.11 + k * 0.03) * S, -0.01 * S, paint(_shadow(c["pale"], 0.35), stroke=0.005 * S))
    dog_head(canvas, mood, t, look, c, S, rim, seed=seed)
    canvas.restore()


# ---------- towers ----------
def tower(canvas, x, y, w, h, color, t=0.0, seed=0, side=0.28, style="grid", lit=0.25, glow="#ffd88a",
          night=0.0, cap=True, shop=None, sign=None):
    """3/4-view building: front face (x..x+w), darker side face receding to the right by `side`*w.
    style: grid | bands | panes. `lit` = fraction of windows glowing at night."""
    rnd = random.Random(seed)
    sx, sy = w * side, w * side * 0.35
    front = skia.Rect.MakeLTRB(x, y - h, x + w, y)
    sidep = poly([(x + w, y), (x + w, y - h), (x + w + sx, y - h - sy), (x + w + sx, y - sy)])
    roof = poly([(x, y - h), (x + w, y - h), (x + w + sx, y - h - sy), (x + sx, y - h - sy)])
    canvas.drawPath(sidep, paint(darker(color, 0.28)))
    canvas.drawRect(front, paint(color))
    canvas.drawPath(roof, paint(lighter(color, 0.25)))
    win = lighter(color, 0.18) if night < 0.5 else darker(color, 0.12)
    cols = max(2, int(w / max(10, w * 0.12)))
    rows = max(3, int(h / (w / cols * 1.1)))
    gx, gy = w / cols, h / rows
    shop_h = gy * 1.2 if shop else 0
    for r in range(rows):
        yy = y - h + gy * 0.35 + r * gy
        if yy + gy * 0.5 > y - shop_h:
            break
        if style == "bands":
            canvas.drawRect(skia.Rect.MakeXYWH(x + w * 0.06, yy, w * 0.88, gy * 0.42), paint(win))
            continue
        for k in range(cols):
            wx = x + k * gx + gx * 0.22
            on = night and rnd.random() < lit
            col = glow if on else win
            ww, wh = (gx * 0.56, gy * 0.5) if style == "grid" else (gx * 0.78, gy * 0.7)
            canvas.drawRect(skia.Rect.MakeXYWH(wx, yy, ww, wh), paint(col, 1.0))
            if on:
                canvas.drawRect(skia.Rect.MakeXYWH(wx - ww * 0.5, yy - wh * 0.5, ww * 2, wh * 2), paint(glow, 0.12 * night, blur=ww))
    # side face window slits
    for r in range(rows):
        yy = y - h + gy * 0.35 + r * gy
        if yy + gy * 0.5 > y - shop_h:
            break
        canvas.drawPath(poly([(x + w + sx * 0.2, yy - sy * 0.2), (x + w + sx * 0.8, yy - sy * 0.8),
                              (x + w + sx * 0.8, yy - sy * 0.8 + gy * 0.4), (x + w + sx * 0.2, yy - sy * 0.2 + gy * 0.4)]),
                        paint(darker(win, 0.25)))
    if cap:
        canvas.drawRect(skia.Rect.MakeXYWH(x - w * 0.02, y - h - gy * 0.18, w * 1.04, gy * 0.22), paint(lighter(color, 0.12)))
        for i in range(rnd.randint(1, 3)):
            bw = w * rnd.uniform(0.1, 0.22)
            bx = x + rnd.uniform(0.05, 0.75) * w
            canvas.drawRect(skia.Rect.MakeXYWH(bx, y - h - gy * 0.18 - bw * 0.5, bw, bw * 0.5), paint(darker(color, 0.15)))
    if shop:
        canvas.drawRect(skia.Rect.MakeLTRB(x, y - shop_h, x + w, y), paint(darker(color, 0.35)))
        canvas.drawRect(skia.Rect.MakeLTRB(x + w * 0.08, y - shop_h * 0.8, x + w * 0.92, y), paint(shop, 0.35 + 0.6 * night))
        canvas.drawRect(skia.Rect.MakeLTRB(x - w * 0.03, y - shop_h - gy * 0.12, x + w * 1.03, y - shop_h + gy * 0.05),
                        paint(lighter(color, 0.3)))
    if sign:
        canvas.drawRect(skia.Rect.MakeXYWH(x + w * 0.25, y - h - gy * 0.9, w * 0.5, gy * 0.6), paint(sign))
    # vertical edge highlight on lit corner
    canvas.drawRect(skia.Rect.MakeXYWH(x, y - h, max(1.5, w * 0.02), h), paint(lighter(color, 0.3), 0.7))


# ---------- 3D box city ----------
class Cam:
    """Pinhole camera looking down +Z; `hy` horizon y on screen, `h` camera height, `f` focal px, `x` lateral pos."""
    def __init__(self, W, H, f=800.0, h=60.0, hy=None, x=0.0, z=0.0):
        self.W, self.H, self.f, self.h, self.hy, self.x, self.z = W, H, f, h, H * 0.4 if hy is None else hy, x, z

    def p(self, X, Y, Z):
        d = max(1e-3, Z - self.z)
        return (self.W / 2 + (X - self.x) * self.f / d, self.hy + (self.h - Y) * self.f / d)


def _quad(cam, a, b, c_, d):
    return poly([cam.p(*a), cam.p(*b), cam.p(*c_), cam.p(*d)])


def box_building(canvas, cam, X0, X1, Z0, Z1, Ht, color, seed=0, night=1.0, lit=0.15, glow="#ffd88a",
                 floors=None, cols=None, style="grid", haze=0.0, sky="#1a2152", shop=None, roof=True):
    """Axis-aligned building projected by `cam`; draws visible faces with window grids in true perspective."""
    rnd = random.Random(seed)
    col = mix(color, sky, haze) if haze else color
    side_c, top_c = darker(col, 0.3), lighter(col, 0.22)
    win = lighter(col, 0.16)
    floors = floors or max(3, int(Ht / 4.2))
    faces = []
    faces.append(("front", (X0, 0, Z0), (X1, 0, Z0), (X1, Ht, Z0), (X0, Ht, Z0), col, cols or max(2, int((X1 - X0) / 4))))
    if X0 > cam.x:
        faces.append(("side", (X0, 0, Z1), (X0, 0, Z0), (X0, Ht, Z0), (X0, Ht, Z1), side_c, max(2, int((Z1 - Z0) / 4))))
    elif X1 < cam.x:
        faces.append(("side", (X1, 0, Z0), (X1, 0, Z1), (X1, Ht, Z1), (X1, Ht, Z0), side_c, max(2, int((Z1 - Z0) / 4))))
    for name, a, b, c_, d, fc, ncol in faces:
        canvas.drawPath(_quad(cam, a, b, c_, d), paint(fc))
        wc = win if name == "front" else darker(win, 0.25)
        def lerp(u, v):
            bot = [a[i] + (b[i] - a[i]) * u for i in range(3)]
            top = [d[i] + (c_[i] - d[i]) * u for i in range(3)]
            return [bot[i] + (top[i] - bot[i]) * v for i in range(3)]
        shop_f = 1.4 if shop else 0
        for r in range(floors):
            v0 = (shop_f + r + 0.3) / (floors + shop_f)
            v1 = (shop_f + r + 0.75) / (floors + shop_f)
            if style == "bands":
                canvas.drawPath(_quad(cam, lerp(0.05, v0), lerp(0.95, v0), lerp(0.95, v1), lerp(0.05, v1)), paint(wc))
                continue
            for k in range(ncol):
                u0, u1 = (k + 0.22) / ncol, (k + (0.78 if style == "grid" else 0.9)) / ncol
                on = night > 0 and rnd.random() < lit
                q = _quad(cam, lerp(u0, v0), lerp(u1, v0), lerp(u1, v1), lerp(u0, v1))
                canvas.drawPath(q, paint(glow if on else wc, 1.0 if not on else 0.6 + 0.4 * night))
        if shop and name == "front":
            canvas.drawPath(_quad(cam, lerp(0, 0), lerp(1, 0), lerp(1, 1.2 / (floors + 1.4)), lerp(0, 1.2 / (floors + 1.4))),
                            paint(darker(col, 0.4)))
            canvas.drawPath(_quad(cam, lerp(0.1, 0), lerp(0.9, 0), lerp(0.9, 0.9 / (floors + 1.4)), lerp(0.1, 0.9 / (floors + 1.4))),
                            paint(shop, 0.5 + 0.5 * night))
    if roof and Ht < cam.h:
        canvas.drawPath(_quad(cam, (X0, Ht, Z0), (X1, Ht, Z0), (X1, Ht, Z1), (X0, Ht, Z1)), paint(top_c))
    # lit corner edge
    a, b = cam.p(X0 if X0 > cam.x else X1, 0, Z0), cam.p(X0 if X0 > cam.x else X1, Ht, Z0)
    canvas.drawLine(a[0], a[1], b[0], b[1], paint(lighter(col, 0.35), 0.8, stroke=max(1.0, cam.f / max(Z0 - cam.z, 1) * 0.4)))
    cap_a, cap_b = cam.p(X0, Ht, Z0), cam.p(X1, Ht, Z0)
    th = max(2.0, cam.f / max(Z0 - cam.z, 1) * 0.9)
    canvas.drawRect(skia.Rect.MakeLTRB(cap_a[0] - th * 0.3, cap_a[1] - th, cap_b[0] + th * 0.3, cap_a[1]), paint(lighter(col, 0.12)))


# ---------- people, medium close-up (cf. their sad couple) ----------
def bust(canvas, x, y, size, mood="calm", t=0.0, skin="#f2b48a", hair="#4a2414", style="short", jacket="#1d6f9a",
         shirt="#ffffff", look=(0.0, 0.0), seed=0, turn=0.0, rim=None, hand=False, earring=None):
    """Head-and-shoulders character; (x, y) = bottom centre, `size` = height to the top of the head.
    style: short | long | bun | cap. turn (-1..1) shifts features sideways (3/4 view)."""
    S = size
    br = 0.006 * math.sin(t * 1.8 + seed)
    sk_d = darker(skin, 0.22)
    canvas.save(); canvas.translate(x, y)
    hx, hy, hr = turn * 0.04 * S, -0.74 * S + br * S, 0.2 * S
    canvas.scale(1.0, 1.0)
    if style == "long":  # hair behind the shoulders
        canvas.drawPath(blob([(-0.22, -0.78), (-0.18, -0.95), (0, -1.0), (0.18, -0.95), (0.23, -0.75), (0.26, -0.45),
                              (0.18, -0.4), (0.0, -0.5), (-0.18, -0.42), (-0.25, -0.45)], S, hx), paint(darker(hair, 0.1)))
    # torso: jacket with shoulders
    torso = blob([(-0.42, 0.02), (-0.4, -0.3), (-0.3, -0.44), (-0.08, -0.5), (0.08, -0.5), (0.3, -0.44), (0.4, -0.3), (0.42, 0.02)], S)
    canvas.drawPath(torso, paint(jacket))
    def tdet():
        canvas.drawPath(blob([(-0.1, -0.5), (0.1, -0.5), (0.07, 0.05), (-0.07, 0.05)], S, n=4), paint(shirt))  # shirt front
        for side in (-1, 1):  # lapels
            canvas.drawPath(poly([(side * 0.09 * S, -0.49 * S), (side * 0.15 * S, -0.3 * S), (side * 0.07 * S, -0.18 * S),
                                  (side * 0.05 * S, 0.05 * S), (side * 0.03 * S, 0.05 * S), (side * 0.03 * S, -0.45 * S)]),
                            paint(darker(jacket, 0.2)))
            canvas.drawPath(blob([(side * 0.21, -0.27), (side * 0.33, -0.27), (side * 0.33, -0.15), (side * 0.27, -0.13), (side * 0.21, -0.15)], S, n=3), paint(darker(jacket, 0.22)))
        canvas.drawRect(skia.Rect.MakeLTRB(0.18 * S, -0.5 * S, 0.45 * S, 0.05 * S), paint(darker(jacket, 0.18)))  # shaded side
        for k in range(3):
            canvas.drawCircle(0.0, (-0.3 + 0.12 * k) * S, 0.009 * S, paint("#2a1a2a"))
        if rim:
            rim_light(canvas, torso, rim, 0.01 * S)
    clipped(canvas, torso, tdet)
    canvas.drawPath(poly([(-0.085 * S, -0.5 * S), (0, -0.44 * S), (0.085 * S, -0.5 * S), (0.06 * S, -0.56 * S), (-0.06 * S, -0.56 * S)]),
                    paint(shirt))  # collar
    canvas.drawRect(skia.Rect.MakeLTRB(-0.06 * S, -0.62 * S, 0.06 * S, -0.5 * S), paint(sk_d))  # neck
    # ears
    for side in (-1, 1):
        canvas.drawPath(_oval(hx + side * 0.19 * S, hy + 0.01 * S, 0.07 * S, 0.09 * S), paint(skin if side < 0 else sk_d))
        if earring and side > 0:
            canvas.drawCircle(hx + side * 0.19 * S, hy + 0.06 * S, 0.012 * S, paint(earring))
    head = _oval(hx, hy, 0.38 * S, 0.43 * S)
    canvas.drawPath(head, paint(skin))
    def hdet():
        canvas.drawPath(_oval(hx + 0.2 * S, hy + 0.02 * S, 0.16 * S, 0.5 * S), paint(sk_d, 0.6))  # shadow side
        canvas.drawPath(_oval(hx, hy + 0.21 * S, 0.3 * S, 0.06 * S), paint(sk_d, 0.5))  # jaw underside
        if rim:
            rim_light(canvas, head, rim, 0.008 * S)
    clipped(canvas, head, hdet)
    fx = hx + turn * 0.06 * S
    # eyes / brows / mouth per mood
    eh = {"sad": 0.05, "surprised": 0.07, "happy": 0.0}.get(mood, 0.055)
    blink = mood != "happy" and t > 0 and (t * 0.31 + seed * 0.37) % 1 < 0.035
    for side in (-1, 1):
        ex, ey = fx + side * 0.075 * S, hy + 0.01 * S
        if mood == "happy" or blink or mood == "sleep":
            p = skia.Path(); p.moveTo(ex - 0.03 * S, ey + (0.005 if mood != "happy" else 0.01) * S)
            p.quadTo(ex, ey + (0.02 if blink else -0.02) * S, ex + 0.03 * S, ey + 0.005 * S)
            canvas.drawPath(p, paint("#2a1428", stroke=0.012 * S))
        else:
            canvas.drawPath(_oval(ex + look[0] * 0.008 * S, ey + look[1] * 0.006 * S, 0.045 * S, eh * S), paint("#2a1428"))
            canvas.drawCircle(ex + 0.01 * S, ey - 0.012 * S, 0.008 * S, paint("#ffffff", 0.9))
            if mood == "sad":
                canvas.drawPath(_oval(ex, ey - 0.03 * S, 0.06 * S, 0.035 * S), paint(skin))  # lowered lid
                canvas.drawLine(ex - 0.028 * S, ey - 0.013 * S, ex + 0.028 * S, ey - 0.013 * S, paint("#2a1428", stroke=0.007 * S))
        bt = {"sad": 18, "worried": 22, "angry": -22, "surprised": 0}.get(mood, 4)
        canvas.save(); canvas.translate(ex, ey - 0.075 * S); canvas.rotate(side * bt)
        canvas.drawPath(_oval(0, 0, 0.07 * S, 0.018 * S), paint(darker(hair, 0.05)))
        canvas.restore()
    canvas.drawPath(_oval(fx + 0.012 * S, hy + 0.07 * S, 0.03 * S, 0.018 * S), paint(sk_d, 0.7))  # nose shadow
    m = skia.Path(); my = hy + 0.13 * S
    if mood == "happy":
        m.moveTo(fx - 0.05 * S, my - 0.01 * S); m.quadTo(fx, my + 0.05 * S, fx + 0.05 * S, my - 0.01 * S); m.close()
        canvas.drawPath(m, paint("#7a2a3a"))
    elif mood in ("sad", "worried"):
        m.moveTo(fx - 0.035 * S, my + 0.012 * S); m.quadTo(fx, my - 0.02 * S, fx + 0.035 * S, my + 0.012 * S)
        canvas.drawPath(m, paint("#5a2030", stroke=0.011 * S))
    elif mood == "surprised":
        canvas.drawPath(_oval(fx, my, 0.04 * S, 0.05 * S), paint("#7a2a3a"))
    else:
        m.moveTo(fx - 0.03 * S, my); m.quadTo(fx, my + 0.012 * S, fx + 0.03 * S, my)
        canvas.drawPath(m, paint("#5a2030", stroke=0.01 * S))
    canvas.drawPath(_oval(fx - 0.12 * S, hy + 0.08 * S, 0.06 * S, 0.03 * S), paint("#ff7a7a", 0.25))  # blush
    # hair
    if style in ("short", "cap", "bun", "long"):
        cap = blob([(-0.2, -0.72), (-0.21, -0.86), (-0.12, -0.96), (0.03, -0.99), (0.16, -0.94), (0.21, -0.82), (0.2, -0.72),
                    (0.15, -0.8), (0.06, -0.82), (0.02, -0.77), (-0.06, -0.83), (-0.14, -0.79)], S, hx, br * S)
        canvas.drawPath(cap, paint(hair))
        clipped(canvas, cap, lambda: canvas.drawPath(_oval(hx - 0.08 * S, -0.94 * S, 0.16 * S, 0.06 * S, -15), paint(lighter(hair, 0.25), 0.6)))
        if style == "bun":
            canvas.drawCircle(hx + 0.02 * S, -1.0 * S, 0.07 * S, paint(hair))
        if style == "long":
            for side in (-1, 1):
                canvas.drawPath(blob([(side * 0.2, -0.82), (side * 0.24, -0.6), (side * 0.22, -0.45), (side * 0.17, -0.55), (side * 0.17, -0.75)], S, hx),
                                paint(hair))
    if hand:  # arm raised, hand scratching the back of the head (worried)
        arm = skia.Path(); arm.moveTo(-0.33 * S, -0.38 * S); arm.lineTo(-0.44 * S, -0.72 * S)
        arm.lineTo(hx - 0.2 * S, hy - 0.15 * S)
        ap = paint(jacket, stroke=0.12 * S); ap.setStrokeCap(skia.Paint.kRound_Cap); ap.setStrokeJoin(skia.Paint.kRound_Join)
        canvas.drawPath(arm, ap)
        canvas.drawPath(_oval(hx - 0.17 * S, hy - 0.15 * S, 0.12 * S, 0.1 * S, 30), paint(skin))
    canvas.restore()


# ---------- dog lying down ----------
def dog_lie(canvas, x, y, size, t=0.0, mood="sleep", c=AKITA, rim=None, seed=0):
    """Akita lying down, head resting on the front paws, facing right; size = sitting-dog height units."""
    S = size
    br = 1 + 0.02 * math.sin(t * 1.6 + seed)
    canvas.save(); canvas.translate(x, y)
    canvas.save(); canvas.translate(-0.62 * S, -0.2 * S)
    canvas.drawPath(blob([(0, 0), (-0.12, -0.08), (-0.1, -0.18), (0.02, -0.16)], S, n=6), paint(c["saddle"]))  # tail curl
    canvas.restore()
    body = blob([(-0.7, 0.0), (-0.74, -0.14), (-0.62, -0.3 * br), (-0.3, -0.36 * br), (0.0, -0.34 * br), (0.2, -0.28),
                 (0.3, -0.12), (0.25, 0.0)], S, fur_amp=0.012, spans=[(0.15, 0.6)], seed=seed)
    canvas.drawPath(body, paint(c["coat"]))
    def det():
        canvas.drawPath(blob([(-0.72, -0.12), (-0.6, -0.32), (-0.25, -0.4), (0.05, -0.38), (-0.2, -0.26), (-0.55, -0.2)], S), paint(c["saddle"], 0.75))
        canvas.drawPath(_oval(-0.5 * S, -0.1 * S, 0.36 * S, 0.24 * S), paint(lighter(c["coat"], 0.12)))  # haunch
        canvas.drawPath(_oval(-0.2 * S, 0.0, 1.0 * S, 0.08 * S), paint(darker(c["coat"], 0.25)))
        fur_marks(canvas, body, darker(c["saddle"], 0.15), 50, seed + 11, 0.035 * S, 0.35, 10, 25)
        if rim:
            rim_light(canvas, body, rim, 0.014 * S, away=(-0.3, -0.9))
    clipped(canvas, body, det)
    for k, col in ((0, darker(c["pale"], 0.12)), (1, c["pale"])):  # front paws
        canvas.drawPath(_oval((0.36 + 0.05 * k) * S, (-0.035 + 0.01 * k) * S, 0.3 * S, 0.07 * S), paint(col))
    canvas.save(); canvas.translate(0.2 * S, 0.8 * S); canvas.rotate(6)
    dog_head(canvas, mood, t, (0, 0.5), c, S, rim, seed=seed)
    canvas.restore()
    canvas.restore()


# ---------- head-on train (cf. their train rushing at camera) ----------
def train_front(canvas, cx, cy, size, color="#3b5fa8", t=0.0, lit=1.0, light="#fff1b0", band="#e8e2d0", roof="#2a2f4a"):
    """Train seen nose-on; (cx, cy) = rail level centre; size = body width."""
    S = size
    canvas.save(); canvas.translate(cx, cy)
    canvas.drawPath(_oval(0, 0, 1.3 * S, 0.12 * S), paint("#000000", 0.25))
    body = blob([(-0.5, 0.0), (-0.52, -0.55), (-0.46, -0.9), (-0.3, -1.02), (0.3, -1.02), (0.46, -0.9), (0.52, -0.55), (0.5, 0.0)], S, n=8)
    canvas.drawPath(body, paint(color))
    def det():
        canvas.drawRect(skia.Rect.MakeLTRB(-0.6 * S, -1.1 * S, 0.6 * S, -0.92 * S), paint(roof))
        canvas.drawRect(skia.Rect.MakeLTRB(-0.6 * S, -0.48 * S, 0.6 * S, -0.36 * S), paint(band))
        canvas.drawRect(skia.Rect.MakeLTRB(0.3 * S, -1.1 * S, 0.6 * S, 0.0), paint(darker(color, 0.25)))
        canvas.drawRect(skia.Rect.MakeLTRB(-0.6 * S, -0.12 * S, 0.6 * S, 0.0), paint(darker(color, 0.4)))
    clipped(canvas, body, det)
    for sx in (-1, 1):  # windscreens
        w = blob([(sx * 0.05, -0.86), (sx * 0.38, -0.84), (sx * 0.36, -0.6), (sx * 0.06, -0.6)], S, n=4)
        canvas.drawPath(w, paint("#1c2340"))
        clipped(canvas, w, lambda: canvas.drawPath(poly([(sx * 0.1 * S, -0.9 * S), (sx * 0.2 * S, -0.9 * S), (sx * 0.05 * S, -0.55 * S), (sx * -0.05 * S, -0.55 * S)]), paint("#ffffff", 0.12)))
    canvas.drawRect(skia.Rect.MakeXYWH(-0.1 * S, -1.0 * S, 0.2 * S, 0.08 * S), paint("#1c2340"))
    canvas.drawRect(skia.Rect.MakeXYWH(-0.08 * S, -0.99 * S, 0.16 * S, 0.06 * S), paint(light, 0.4 + 0.5 * lit))
    for sx in (-1, 1):  # headlights
        hx, hy = sx * 0.32 * S, -0.22 * S
        canvas.drawCircle(hx, hy, 0.2 * S * lit, paint(light, 0.25 * lit, blur=0.1 * S))
        canvas.drawCircle(hx, hy, 0.05 * S, paint(light if lit > 0.1 else "#6a6a7a"))
    bump = skia.Rect.MakeLTRB(-0.42 * S, -0.12 * S, 0.42 * S, 0.02 * S)
    canvas.drawRect(bump, paint("#1d1f30"))
    for k in range(8):
        canvas.drawRect(skia.Rect.MakeXYWH((-0.36 + k * 0.1) * S, -0.09 * S, 0.035 * S, 0.08 * S), paint("#f2c230", 0.9))
    canvas.restore()


# ---------- 1920s station building ----------
def station(canvas, x, y, w, t=0.0, wall="#e9d3a6", timber="#5a3a3a", roof="#3c4a6e", night=0.0, glow="#ffcf7a",
            clock=True, sign="#f3ead6", seed=0):
    """Low wooden station front (x = left, y = ground, w = width) with hip roof, timber frame, lit doors, clock."""
    H = w * 0.32
    canvas.save(); canvas.translate(x, y)
    canvas.drawRect(skia.Rect.MakeLTRB(-w * 0.02, -H, w * 1.02, 0), paint(wall))
    canvas.drawRect(skia.Rect.MakeLTRB(w * 0.72, -H, w * 1.02, 0), paint(darker(wall, 0.15), 0.6))
    for k in range(9):  # timber posts
        px = w * k / 8
        canvas.drawRect(skia.Rect.MakeXYWH(px - w * 0.008, -H, w * 0.016, H), paint(timber))
    canvas.drawRect(skia.Rect.MakeLTRB(-w * 0.02, -H * 0.62, w * 1.02, -H * 0.58), paint(timber))
    for k in range(8):  # windows / doors
        x0 = w * k / 8 + w * 0.02
        if k in (3, 4):
            r = skia.Rect.MakeLTRB(x0, -H * 0.54, x0 + w / 8 - w * 0.04, 0)
        else:
            r = skia.Rect.MakeLTRB(x0, -H * 0.5, x0 + w / 8 - w * 0.04, -H * 0.18)
        canvas.drawRect(r, paint(mix(darker(wall, 0.45), glow, night * 0.85)))
        canvas.drawLine(r.centerX(), r.top(), r.centerX(), r.bottom(), paint(timber, stroke=w * 0.004))
        if night:
            canvas.drawRect(r.makeOutset(w * 0.03, w * 0.03), paint(glow, 0.12 * night, blur=w * 0.02))
    canvas.drawRect(skia.Rect.MakeLTRB(-w * 0.05, -H * 0.66, w * 1.05, -H * 0.6), paint(darker(roof, 0.1)))  # awning
    roofp = poly([(-w * 0.08, -H * 0.95), (w * 1.08, -H * 0.95), (w * 0.86, -H * 1.55), (w * 0.14, -H * 1.55)])
    canvas.drawPath(roofp, paint(roof))
    def rdet():
        for k in range(14):
            yy = -H * 0.95 - k * H * 0.045
            canvas.drawLine(-w * 0.1, yy, w * 1.1, yy, paint(lighter(roof, 0.12), 0.5, stroke=w * 0.003))
        canvas.drawRect(skia.Rect.MakeLTRB(w * 0.7, -H * 1.6, w * 1.1, -H * 0.9), paint(darker(roof, 0.2), 0.6))
    clipped(canvas, roofp, rdet)
    canvas.drawRect(skia.Rect.MakeLTRB(-w * 0.09, -H * 0.97, w * 1.09, -H * 0.92), paint(lighter(roof, 0.2)))
    if sign:
        canvas.drawRect(skia.Rect.MakeXYWH(w * 0.3, -H * 0.88, w * 0.4, H * 0.18), paint(sign))
        canvas.drawRect(skia.Rect.MakeXYWH(w * 0.3, -H * 0.88, w * 0.4, H * 0.18), paint(timber, stroke=w * 0.005))
        for k in range(4):  # abstract lettering
            canvas.drawRect(skia.Rect.MakeXYWH(w * (0.34 + k * 0.085), -H * 0.83, w * 0.05, H * 0.08), paint(timber, 0.85))
    if clock:
        cxk, cyk, r = w * 0.5, -H * 1.3, H * 0.17
        canvas.drawCircle(cxk, cyk, r * 1.15, paint(timber))
        canvas.drawCircle(cxk, cyk, r, paint("#fbf4e2"))
        for a, L in ((t * 6 - 90, 0.75), (t * 0.5 - 30, 0.5)):
            canvas.drawLine(cxk, cyk, cxk + math.cos(math.radians(a)) * r * L, cyk + math.sin(math.radians(a)) * r * L, paint(timber, stroke=r * 0.1))
    canvas.restore()


def city_street(canvas, width, height, t=0.0, seed=7, night=1.0, cam_h=95.0, horizon=0.24, sky=("#121a46", "#2a3474"),
                palette=("#58b7b4", "#8e7bc9", "#c47fb4", "#6f8fd6", "#e6a7c2", "#5fc3a9", "#9a86d8", "#4fa3c0"),
                drift=0.0, lit=0.05, ground="#3a4278", walk="#5a6198"):
    """Elevated view down a city avenue with a cross street: two rows of 3D blocks per side, street trees, lamps,
    a far skyline, haze with depth. `drift` moves the camera forward (world units/s) for a slow push."""
    r = random.Random(seed)
    hy = height * horizon
    p = skia.Paint(Shader=skia.GradientShader.MakeLinear([(0, 0), (0, hy * 1.2)], [skia.Color(*_rgb(sky[0])), skia.Color(*_rgb(sky[1]))]))
    canvas.drawRect(skia.Rect.MakeWH(width, height), p)
    for _ in range(9):
        canvas.drawPath(blob([(0, 0), (1, -0.4), (2.2, -0.2), (3, 0.1), (1.5, 0.3)], r.uniform(40, 80) * width / 1280,
                             r.uniform(0, width), r.uniform(0.04, 0.28) * hy * 3), paint(lighter(sky[0], 0.12), 0.7))
    cam = Cam(width, height, f=760 * width / 1280, h=cam_h, hy=hy, x=0, z=-40 + drift * t)
    canvas.drawRect(skia.Rect.MakeLTRB(0, hy, width, height), paint(ground))
    for sx_ in (-30, 30):
        canvas.drawPath(_quad(cam, (sx_ - 5, 0, cam.z + 1), (sx_ + 5, 0, cam.z + 1), (sx_ + 5, 0, 900), (sx_ - 5, 0, 900)), paint(walk))
    canvas.drawPath(_quad(cam, (-600, 0, 70), (600, 0, 70), (600, 0, 118), (-600, 0, 118)), paint(ground))
    for z in list(range(0, 66, 14)) + list(range(124, 900, 14)):
        if z > cam.z + 2:
            canvas.drawPath(_quad(cam, (-0.4, 0, z), (0.4, 0, z), (0.4, 0, z + 7), (-0.4, 0, z + 7)), paint(lighter(ground, 0.35)))
    items = []
    for sgn in (-1, 1):
        for row, (xa, xb) in enumerate(((34, 44), (110, 120))):
            z = -10 + row * 15
            while z < 600:
                d = r.uniform(25, 55)
                if 60 < z + d and z < 130:
                    z = 130 + r.uniform(4, 14)
                    continue
                x0 = r.uniform(xa, xb)
                X0, X1 = (x0, x0 + r.uniform(30, 60)) if sgn > 0 else (-x0 - r.uniform(30, 60), -x0)
                items.append((z, "b", (z, X0, X1, z + d, r.uniform(25, 110) * (1.6 if z > 250 else 1) + 50 * row,
                                       r.choice(palette), r.choice(["grid", "grid", "bands", "panes"]), r.random())))
                z += d + r.uniform(2, 8)
    for X in range(-300, 300, 34):
        z = 620 + r.uniform(0, 120)
        items.append((z, "b", (z, X, X + r.uniform(22, 32), 760, r.uniform(80, 260), r.choice(palette), "grid", 1.0)))
    for z in range(-20, 620, 22):
        for sx_ in (-30, 30):
            if not 62 < z < 126:
                items.append((z, "p", (z, sx_, "lamp" if (z + 20) % 44 == 0 else "tree", r.choice(["#3f7a6a", "#4a8a72", "#356a63"]))))
    items.sort(key=lambda it: -it[0])
    for i, (_, kind, it) in enumerate(items):
        if it[0] <= cam.z + 4:
            continue
        if kind == "p":
            z, px, what, leaf = it
            a = cam.p(px, 0, z); k = cam.f / (z - cam.z)
            if what == "tree":
                canvas.drawLine(a[0], a[1], a[0], a[1] - 5 * k, paint("#3a2c4a", stroke=0.5 * k))
                for dx, dy, rr in ((0, -7, 3.2), (-2, -5.5, 2.4), (2, -5.5, 2.4)):
                    canvas.drawCircle(a[0] + dx * k, a[1] + dy * k, rr * k, paint(leaf))
            else:
                canvas.drawLine(a[0], a[1], a[0], a[1] - 9 * k, paint("#262a50", stroke=0.35 * k))
                canvas.drawCircle(a[0], a[1] - 9 * k, 4 * k, paint("#ffd98a", 0.18 * night, blur=2 * k))
                canvas.drawCircle(a[0], a[1] - 9 * k, 0.7 * k, paint("#fff1c4"))
            continue
        z0, X0, X1, z1, Ht, col, style, shop = it
        haze = min(0.55, max(0.0, (z0 - cam.z - 120) / 900))
        box_building(canvas, cam, X0, X1, z0, z1, Ht, col, seed=i, night=night, lit=lit, haze=haze, sky=sky[1],
                     style=style, floors=max(3, int(Ht / 7)), shop="#ffe2a0" if shop < 0.5 and z0 < 300 else None)
    canvas.drawRect(skia.Rect.MakeWH(width, height), paint("#0b0e2c", 0.28 * night))


def _rgb(c):
    c = c.lstrip("#")
    return (255, int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
