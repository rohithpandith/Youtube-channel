"""Shot-to-shot transitions measured in long-form flat explainers (hard cut is the default).

Each runs over the first `duration` seconds of the incoming shot; the outgoing shot keeps animating underneath."""

import math

import skia

from ..draw import HEIGHT, WIDTH, paint
from . import motion, shapes, style

# Measured on the long-form films: the visible change spans ~0.8 s (median, 0.3-2 s), plus slow eased tails.
DURATIONS = {"dissolve": 1.0, "dip": 1.4, "flash": 0.6, "push": 1.0, "whip": 0.6, "wipe": 1.0, "iris": 1.2,
             "zoom_through": 1.6, "inset": 1.4, "expand": 1.2, "doors": 1.0, "sweep": 1.2}
TYPES = ("cut",) + tuple(DURATIONS)
_DIRS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


def parse(spec) -> dict | None:
    """Normalise a shot's `transition` field ("dissolve" or {"type": ..., ...}); None means a hard cut."""
    if not spec:
        return None
    t = {"type": spec} if isinstance(spec, str) else dict(spec)
    if t.get("type") not in TYPES:
        raise ValueError(f"Unknown transition {t.get('type')!r}; choose one of: {', '.join(TYPES)}")
    if t["type"] == "cut":
        return None
    t.setdefault("duration", DURATIONS[t["type"]])
    return t


def _layer(canvas, alpha=1.0, blur=(0.0, 0.0)):
    p = skia.Paint()
    p.setAlphaf(max(0.0, min(1.0, alpha)))
    if blur[0] > 0.3 or blur[1] > 0.3:
        p.setImageFilter(skia.ImageFilters.Blur(blur[0], blur[1], skia.TileMode.kClamp))
    canvas.saveLayer(None, p)


def _scaled(canvas, view, t, s, fx, fy, dx=0.0, dy=0.0):
    canvas.save()
    canvas.clipRect(skia.Rect.MakeXYWH(dx, dy, WIDTH, HEIGHT))
    canvas.translate(fx * WIDTH + dx, fy * HEIGHT + dy)
    canvas.scale(s, s)
    canvas.translate(-fx * WIDTH, -fy * HEIGHT)
    view.draw(canvas, t)
    canvas.restore()


def _card(canvas, view, t, cx, cy, s, radius, border="#ffffff"):
    """`view` shrunk by `s` into a rounded card centred on (cx, cy) px, with a white rim and soft shadow."""
    w, h = WIDTH * s, HEIGHT * s
    rect = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(cx - w / 2, cy - h / 2, w, h), radius, radius)
    shadow = paint("#05031a", 0.45, blur=18 * s + 4)
    r2 = skia.RRect(rect)
    r2.offset(0, 14 * s + 4)
    canvas.drawRRect(r2, shadow)
    canvas.save()
    canvas.clipRRect(rect, doAntiAlias=True)
    canvas.translate(cx - w / 2, cy - h / 2)
    canvas.scale(s, s)
    view.draw(canvas, t)
    canvas.restore()
    canvas.drawRRect(rect, paint(style.color(border, "#ffffff"), 1.0, max(4.0, 14 * s)))


def draw(canvas, tr: dict, old, t_old: float, new, t_new: float):
    """Composite `old` and `new` views for transition `tr` at shot-local time `t_new` (< tr['duration'])."""
    kind, d = tr["type"], tr["duration"]
    p = max(0.0, min(1.0, t_new / d))
    e = motion.in_out(p)
    fx, fy = tr.get("focus", (0.5, 0.5))
    if kind == "dissolve":
        old.draw(canvas, t_old)
        _layer(canvas, e)
        new.draw(canvas, t_new)
        canvas.restore()
    elif kind in ("dip", "flash"):
        (old.draw(canvas, t_old) if p < 0.5 else new.draw(canvas, t_new))
        c = style.color(tr.get("color"), "#09072c" if kind == "dip" else "#ffffff")
        a = 1 - abs(2 * p - 1)
        a = a ** (0.6 if kind == "dip" else 0.35)
        canvas.drawRect(skia.Rect.MakeWH(WIDTH, HEIGHT), paint(c, min(1.0, a * 1.05)))
    elif kind in ("push", "whip"):
        dx, dy = _DIRS.get(tr.get("direction", "left"), (-1, 0))
        ox, oy = dx * WIDTH * e, dy * HEIGHT * e
        speed = math.sin(math.pi * p) if kind == "whip" else 0.0
        blur = (abs(dx) * 60 * speed, abs(dy) * 60 * speed)
        _layer(canvas, 1.0, blur)
        _scaled(canvas, old, t_old, 1.0, 0.5, 0.5, ox, oy)
        _scaled(canvas, new, t_new, 1.0, 0.5, 0.5, ox - dx * WIDTH, oy - dy * HEIGHT)
        canvas.restore()
    elif kind == "wipe":
        old.draw(canvas, t_old)
        ang = math.radians(tr.get("angle", 70))
        nx, ny = math.cos(ang), math.sin(ang)
        span = abs(nx) * WIDTH + abs(ny) * HEIGHT
        offset = -span / 2 + span * e
        far = 3 * (WIDTH + HEIGHT)
        tx, ty = -ny, nx
        edge = (WIDTH / 2 + nx * offset, HEIGHT / 2 + ny * offset)
        path = skia.Path()
        path.moveTo(edge[0] + tx * far, edge[1] + ty * far)
        path.lineTo(edge[0] - tx * far, edge[1] - ty * far)
        path.lineTo(edge[0] - tx * far - nx * far, edge[1] - ty * far - ny * far)
        path.lineTo(edge[0] + tx * far - nx * far, edge[1] + ty * far - ny * far)
        path.close()
        canvas.save()
        canvas.clipPath(path, doAntiAlias=True)
        new.draw(canvas, t_new)
        canvas.restore()
        line = paint(style.color(tr.get("color"), "#ffffff"), math.sin(math.pi * p), 10)
        canvas.drawLine(edge[0] + tx * far, edge[1] + ty * far, edge[0] - tx * far, edge[1] - ty * far, line)
    elif kind == "iris":
        old.draw(canvas, t_old)
        r = e * math.hypot(max(fx, 1 - fx) * WIDTH, max(fy, 1 - fy) * HEIGHT) + tr.get("from", 0.0) * WIDTH * (1 - e)
        circle = skia.Path()
        circle.addCircle(fx * WIDTH, fy * HEIGHT, max(r, 1.0))
        canvas.save()
        canvas.clipPath(circle, doAntiAlias=True)
        new.draw(canvas, t_new)
        canvas.restore()
        ring = paint(style.color(tr.get("color"), "#ffffff"), 1 - e, 16 * (1 - e) + 2)
        canvas.drawCircle(fx * WIDTH, fy * HEIGHT, r, ring)
    elif kind == "zoom_through":
        # one continuous push: the camera dives into `focus` on the old shot and lands, decelerating, on the new one
        depth = tr.get("depth", 6.0)
        mix_p = min(1.0, max(0.0, (p - 0.35) / 0.35))
        if mix_p < 1:
            s_old = math.exp(math.log(depth) * min(1.0, p / 0.7) ** 2)
            speed = 2 * min(1.0, p / 0.7)
            _layer(canvas, 1.0, (18 * speed, 18 * speed))
            _scaled(canvas, old, t_old, s_old, fx, fy)
            canvas.restore()
        s_new = 1 + 0.6 * (1 - min(1.0, max(0.0, (p - 0.35) / 0.65))) ** 3
        _layer(canvas, motion.in_out(mix_p))
        shapes.background(canvas, WIDTH, HEIGHT, new.top, new.bottom)
        _scaled(canvas, new, t_new, 1 / s_new, 0.5, 0.5)
        canvas.restore()
    elif kind == "inset":
        new.draw(canvas, t_new)
        tx, ty = tr.get("to", (0.5, 0.4))
        size = tr.get("size", 0.42)
        s = 1 + (size - 1) * e
        cx = WIDTH * (0.5 + (tx - 0.5) * e)
        cy = HEIGHT * (0.5 + (ty - 0.5) * e)
        _card(canvas, old, t_old, cx, cy, s, 60 * e, tr.get("color", "#ffffff"))
    elif kind == "expand":
        old.draw(canvas, t_old)
        sx, sy = tr.get("from", (0.5, 0.4))
        size = tr.get("size", 0.42)
        s = size + (1 - size) * e
        cx = WIDTH * (sx + (0.5 - sx) * e)
        cy = HEIGHT * (sy + (0.5 - sy) * e)
        _card(canvas, new, t_new, cx, cy, s, 60 * (1 - e), tr.get("color", "#ffffff"))
    elif kind == "doors":
        old.draw(canvas, t_old)
        for side in (-1, 1):
            canvas.save()
            half = skia.Rect.MakeXYWH(0 if side < 0 else WIDTH / 2, 0, WIDTH / 2, HEIGHT)
            canvas.translate(side * (1 - e) * WIDTH / 2, 0)
            canvas.clipRect(half)
            new.draw(canvas, t_new)
            canvas.restore()
        seam = paint(style.color(tr.get("color"), "#ffffff"), 0.9 * (1 - e))
        canvas.drawRect(skia.Rect.MakeXYWH(WIDTH / 2 - 4 - (1 - e) * WIDTH / 2, 0, 8, HEIGHT), seam)
        canvas.drawRect(skia.Rect.MakeXYWH(WIDTH / 2 - 4 + (1 - e) * WIDTH / 2, 0, 8, HEIGHT), seam)
    elif kind == "sweep":
        (old.draw(canvas, t_old) if p < 0.5 else new.draw(canvas, t_new))
        dx = -1 if tr.get("direction", "right") == "left" else 1
        c = style.color(tr.get("color"), "#1f0f46")
        x = WIDTH * (0.5 + dx * (2.0 * e - 1.0) * 1.3)
        _sweeper(canvas, x, HEIGHT / 2, c)


def _sweeper(canvas, x, y, color):
    """A foreground silhouette (big leafy blob) that crosses the frame and hides the cut."""
    w = WIDTH * 1.3
    dark, light = shapes.darker(color, 0.25), shapes.lighter(color, 0.12)
    body = paint(color)
    canvas.drawRect(skia.Rect.MakeXYWH(x - w / 2, -50, w, HEIGHT + 100), body)
    for side in (-1, 1):
        for k in range(9):
            yy = HEIGHT * (k / 8)
            r = WIDTH * (0.16 + 0.07 * math.sin(k * 2.3 + side))
            canvas.drawCircle(x + side * w / 2, yy, r, body)
            canvas.drawCircle(x + side * (w / 2 + r * 0.25), yy + r * 0.2, r * 0.55, paint(dark))
            canvas.drawCircle(x + side * (w / 2 - r * 0.15), yy - r * 0.35, r * 0.35, paint(light))
