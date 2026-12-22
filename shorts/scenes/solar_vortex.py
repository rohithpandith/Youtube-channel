"""'Solar vortex' template: a close, constantly moving 3D camera rides along with the Sun as it travels through the
galaxy. Planets and the asteroid belt orbit the moving Sun, leaving looping spiral trails, and each planet carries a
leader-line label with its orbital speed."""

import math

import numpy as np
import skia

from ..camera import Camera
from ..draw import (HEIGHT, WIDTH, argb, draw_background, fade_window, paint, planet, polyline, starfield_image, text,
                    text_block)
from ..render import View

SUN_COLOR = "#ffc451"
KEYS = ("distance", "azimuth", "elevation", "roll", "fov")


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _spline(keys, t, name):
    """Catmull-Rom through camera keyframes so the camera never stops at a key."""
    ts = [k["t"] for k in keys]
    vs = [k[name] for k in keys]
    if t <= ts[0]:
        return vs[0]
    if t >= ts[-1]:
        return vs[-1]
    i = max(j for j in range(len(ts) - 1) if ts[j] <= t)
    u = (t - ts[i]) / (ts[i + 1] - ts[i])
    p0, p1, p2, p3 = vs[max(i - 1, 0)], vs[i], vs[i + 1], vs[min(i + 2, len(vs) - 1)]
    return 0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)


def _sun_glow(canvas, x, y, r, alpha=1.0):
    for radius, a in ((r * 14, 0.16), (r * 6, 0.35)):
        p = skia.Paint(AntiAlias=True)
        p.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y), radius,
                                                   [argb("#ff9a2e", a * alpha), argb("#ff7a1a", 0)], [0.0, 1.0]))
        canvas.drawCircle(x, y, radius, p)
    body = skia.Paint(AntiAlias=True)
    body.setShader(skia.GradientShader.MakeRadial(
        skia.Point(x - 0.2 * r, y - 0.25 * r), r * 1.25,
        [argb("#fffbe0", alpha), argb("#ffd34d", alpha), argb("#ff9f1c", alpha)], [0.0, 0.55, 1.0]))
    canvas.drawCircle(x, y, r, body)


def _halo(canvas, x, y, r, color, alpha):
    p = skia.Paint(AntiAlias=True)
    p.setShader(skia.GradientShader.MakeRadial(skia.Point(x, y), r * 2.4,
                                               [argb(color, 0.45 * alpha), argb(color, 0)], [0.35, 1.0]))
    canvas.drawCircle(x, y, r * 2.4, p)


class VortexView(View):
    def __init__(self, spec, seed=11):
        self.spec, self.seed = spec, seed
        self.duration = spec.get("seconds", 30)
        self.planets = spec["planets"]
        self.v = spec.get("sun_speed_units", 4.0)
        self.orbit_scale = spec.get("orbit_scale", 10.0)
        self.body_scale = spec.get("body_scale", 0.16)
        self.trail_s = spec.get("trail_seconds", 9.0)
        self.keys = spec["camera"]
        l, b = math.radians(spec.get("ecliptic_pole_l_deg", 96.4)), math.radians(spec.get("ecliptic_pole_b_deg", 29.8))
        # World axes: x toward the galactic center, y along the Sun's motion, z toward galactic north.
        n = np.array([math.cos(b) * math.cos(l), math.cos(b) * math.sin(l), math.sin(b)])
        self.u = _unit(np.cross([0.0, 0.0, 1.0], n))
        self.w = np.cross(n, self.u)
        belt = spec.get("belt", {})
        rng = np.random.default_rng(seed)
        count = belt.get("count", 700)
        r_in, r_out = belt.get("inner", 0.6) * self.orbit_scale, belt.get("outer", 0.72) * self.orbit_scale
        self.belt_r = rng.uniform(r_in, r_out, count)
        self.belt_a = rng.uniform(0, 2 * math.pi, count)
        self.belt_h = rng.normal(0, 0.12 * self.orbit_scale / 10, count)
        au = np.interp(self.belt_r, (r_in, r_out), (2.2, 3.3))
        self.belt_omega = 2 * math.pi / self._period({"period_years": au ** 1.5})
        self.belt_color = rng.random(count) < 0.55

    def setup(self, ctx):
        super().setup(ctx)
        self.background = starfield_image(ctx, self.seed, count=1600)

    def _period(self, p):
        return self.spec.get("earth_orbit_s", 1.6) * p["period_years"] ** self.spec.get("period_exponent", 0.4)

    def sun(self, tau):
        tau = np.asarray(tau, dtype=np.float64)
        return np.stack([np.zeros_like(tau), self.v * tau, np.zeros_like(tau)], -1)

    def planet_pos(self, k, p, tau):
        tau = np.asarray(tau, dtype=np.float64)
        a = (1.3 * k + 0.4 + 2 * math.pi * tau / self._period(p))[..., None]
        return self.sun(tau) + p["orbit"] * self.orbit_scale * (np.cos(a) * self.u + np.sin(a) * self.w)

    def camera(self, t):
        d, az, el, roll, fov = (_spline(self.keys, t, k) for k in KEYS)
        target = self.sun(t) + np.array([0.0, self.spec.get("lead", 0.0), 0.0])
        azr, elr = math.radians(az), math.radians(el)
        offset = np.array([math.cos(elr) * math.cos(azr), math.cos(elr) * math.sin(azr), math.sin(elr)])
        right = _unit(np.cross(-offset, [0.0, 0.0, 1.0]))
        up0 = np.cross(right, -offset)
        rr = math.radians(roll)
        up = math.cos(rr) * up0 + math.sin(rr) * right
        return Camera(target=target, distance=d, offset=offset, up=up, fov=fov,
                      center=(WIDTH / 2, HEIGHT * self.spec.get("center_y", 0.47))), az, el

    def draw(self, canvas, t):
        cam, az, el = self.camera(t)
        draw_background(canvas, self.ctx, self.background, dx=180 * math.sin(math.radians(az)),
                        dy=150 * math.sin(math.radians(el)) - 60)

        # Trails: older samples fade out; split wherever the path goes behind the camera.
        for k, p in enumerate(self.planets):
            n = int(np.clip(self.trail_s / self._period(p) * 60, 160, 900))
            tau = np.linspace(t - self.trail_s, t, n)
            xy, depth, _ = cam.project(self.planet_pos(k, p, tau))
            ok = depth > 0.5
            segs = 24
            for j in range(segs):
                lo, hi = j * n // segs, min(n, (j + 1) * n // segs + 1)
                sl = ok[lo:hi]
                if not sl.all():
                    continue
                a = 0.75 * ((j + 1) / segs) ** 1.6
                polyline(canvas, xy[lo:hi], "#e9ecff" if k % 2 else p["color"], a, 2.2, closed=False)

        sx, sy, sdepth, ss = cam.project_one(self.sun(t))
        motion_tip = self.sun(t) + np.array([0.0, self.spec.get("direction_marker", 14.0), 0.0])
        mx, my, mdepth, _ = cam.project_one(motion_tip)

        # Asteroid belt as small square particles.
        ang = self.belt_a + self.belt_omega * t
        pts = self.sun(t) + (self.belt_r * np.cos(ang))[:, None] * self.u + (self.belt_r * np.sin(ang))[:, None] * self.w
        pts = pts + self.belt_h[:, None] * np.cross(self.u, self.w)
        bxy, bdepth, bscale = cam.project(pts)
        size = np.clip(bscale * 0.09 * self.orbit_scale / 10, 2.0, 14.0)
        for color, mask in (("#7d8cff", self.belt_color), ("#c9cfe6", ~self.belt_color)):
            for lo, hi in ((0, 4), (4, 8), (8, 99)):
                m = mask & (bdepth > 0.5) & (size >= lo) & (size < hi)
                if m.any():
                    pnt = paint(color, 0.85)
                    pnt.setStrokeWidth(float(np.mean(size[m])))
                    pnt.setStrokeCap(skia.Paint.kSquare_Cap)
                    canvas.drawPoints(skia.Canvas.kPoints_PointMode, [skia.Point(*q) for q in bxy[m]], pnt)

        bodies = [(sdepth, "sun", None, None)]
        for k, p in enumerate(self.planets):
            pos = self.planet_pos(k, p, t)
            x, y, depth, s = cam.project_one(pos)
            if depth > 0.5:
                bodies.append((depth, "planet", p, (x, y, s)))
        la = fade_window(t, self.spec.get("labels_from", 1.2), self.duration + 1, 0.8)
        labels = []
        sun_r = min(260.0, max(10.0, self.spec.get("sun_size", 0.9) * ss))
        for depth, kind, p, geo in sorted(bodies, key=lambda b: -b[0]):
            if kind == "sun":
                if sdepth > 0.5:
                    _sun_glow(canvas, sx, sy, sun_r)
                continue
            x, y, s = geo
            r = min(240.0, max(5.0, self.body_scale * p.get("size", 1.0) * s))
            d = math.hypot(sx - x, sy - y) or 1.0
            _halo(canvas, x, y, r, p["color"], 1.0)
            planet(canvas, x, y, r, p["color"], ((sx - x) / d, (sy - y) / d), bands=p.get("bands"),
                   rings=p.get("rings"), shade=0.8)
            labels.append((x, y, r, p))

        placed = [(sx - 170, sy + sun_r + 10, sx + 170, sy + sun_r + 80)]
        if mdepth > 0.5 and sdepth > 0.5:
            polyline(canvas, [(sx, sy), (mx, my)], "#ffffff", 0.35 * la, 1.6, closed=False)
            canvas.drawCircle(mx, my, 9, paint("#d9dbe6", la))
            right = mx > WIDTH / 2
            tx = min(max(mx - 18 if right else mx + 18, 40), WIDTH - 40)
            w = text(canvas, self.spec.get("direction_label", "Direction of Sun's motion →"), tx, my + 8, 24,
                     "#ffffff", "medium", la, "right" if right else "left")
            placed.append((tx - w - 10, my - 24, tx + 10, my + 16) if right else (tx - 10, my - 24, tx + w + 10, my + 16))
        for x, y, r, p in sorted(labels, key=lambda b: b[1]):
            dx, dy = x - sx, y - sy
            n = math.hypot(dx, dy) or 1.0
            ox, oy = dx / n, dy / n
            side = 1 if ox >= 0 else -1
            lx = x + ox * (r + 46) + 30 * side
            if lx > WIDTH - 200:
                side = -1
            elif lx < 200:
                side = 1
            lx = min(max(x + ox * (r + 46) + 30 * side, 40), WIDTH - 40)
            ly = min(max(y + oy * (r + 46) - 34, 140), HEIGHT - 500)
            sign = 1 if oy >= 0 else -1
            ly0 = ly
            for k in range(25):
                cand = ly0 + sign * 62 * ((k + 1) // 2) * (1 if k % 2 else -1) if k else ly0
                if not 140 <= cand <= HEIGHT - 500:
                    continue
                box = (lx, cand - 30, lx + 190, cand + 32) if side > 0 else (lx - 190, cand - 30, lx, cand + 32)
                if not any(box[0] < q[2] and q[0] < box[2] and box[1] < q[3] and q[1] < box[3] for q in placed):
                    ly = cand
                    break
            else:
                ly = ly0
            box = (lx, ly - 30, lx + 190, ly + 32) if side > 0 else (lx - 190, ly - 30, lx, ly + 32)
            placed.append(box)
            polyline(canvas, [(x + ox * r, y + oy * r), (lx, ly)], "#ffffff", 0.45 * la, 1.4, closed=False)
            align = "left" if side > 0 else "right"
            tx = lx + 6 * side
            text(canvas, p["name"], tx, ly - 4, 26, "#ffffff", "bold", la, align)
            text(canvas, f"{p['speed_kms']:g} km/s", tx, ly + 24, 22, "#b9bdd0", "regular", la, align)
        if sdepth > 0.5:
            text(canvas, "Sun", sx, sy + sun_r + 40, 28, "#ffffff", "bold", la, "center")
            text(canvas, self.spec.get("sun_sub", "230 km/s around the galaxy"), sx, sy + sun_r + 70, 22, "#ffd99a",
                 "regular", la, "center")

        _scrims(canvas)
        if self.spec.get("hook"):
            a = fade_window(t, 0.0, self.spec.get("hook_end", 3.5), 0.4)
            text_block(canvas, self.spec["hook"], WIDTH / 2, 250, 66, "#ffffff", "bold", a)
        caps = self.spec.get("captions", [])
        for i, cap in enumerate(caps):
            end = cap.get("end", caps[i + 1]["start"] if i + 1 < len(caps) else self.duration)
            a = fade_window(t, cap["start"], end, 0.45)
            if a > 0:
                text_block(canvas, cap["text"], WIDTH / 2, 1540, 44, "#eef0f8", "medium", a)
        if self.spec.get("note"):
            text(canvas, self.spec["note"], WIDTH / 2, HEIGHT - 230, 24, "#8d90a3", "regular", 0.8, "center")


def _scrims(canvas):
    for top, bottom, flip in ((0, 420, True), (1380, HEIGHT, False)):
        p = skia.Paint()
        cols = [skia.ColorSetARGB(0, 0, 0, 0), skia.ColorSetARGB(170, 0, 0, 0)]
        p.setShader(skia.GradientShader.MakeLinear([skia.Point(0, top), skia.Point(0, bottom)],
                                                   cols[::-1] if flip else cols))
        canvas.drawRect(skia.Rect.MakeLTRB(0, top, WIDTH, bottom), p)


def build(spec):
    return [VortexView(spec)]
