"""'Solar motion' template: the Sun orbits the galaxy, planets orbit the Sun, so their real paths are spirals."""

import math

import numpy as np

from ..camera import Camera, circle_points
from ..draw import (HEIGHT, WIDTH, ParticleLayer, draw_background, ease, ease_out, fade_window, glow_star,
                    label_pill, paint, planet, polyline, starfield_image, text, text_block, title_block)
from ..render import View
from .star_tour import GROUP_COLORS, SUN_RADIUS_KPC, galaxy

SUN_COLOR = "#ffd27a"


def _captions(canvas, captions, t, duration, y=1530, size=44):
    for i, cap in enumerate(captions):
        start = cap.get("start", 0.0)
        end = cap.get("end", captions[i + 1]["start"] if i + 1 < len(captions) else duration)
        a = fade_window(t, start, end, 0.45)
        if a > 0:
            text_block(canvas, cap["text"], WIDTH / 2, y, size, "#eef0f8", "medium", a)


def _rotate_z(pts, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.stack([pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c, pts[:, 2]], 1)


class GalacticOrbitView(View):
    """Top-down galaxy turning clockwise (as seen from the north galactic pole) with the Sun riding along."""

    def __init__(self, spec, part, duration):
        self.spec, self.part, self.duration = spec, part, duration
        self.groups, model_sun = galaxy()
        self.spin = math.radians(part.get("spin_deg_per_s", -4.0))
        self.sun_angle = math.radians(part.get("sun_angle_deg", 285))
        self.offset = self.sun_angle - math.atan2(model_sun[1], model_sun[0])

    def draw(self, canvas, t):
        el = self.part.get("elevation", (68, 60))
        az = self.part.get("azimuth", (-90, -80))
        dist = self.part.get("distance", (48, 44))
        u = ease(t / self.duration)
        lerp = lambda a: a[0] + (a[1] - a[0]) * u
        cam = Camera(distance=lerp(dist), azimuth=lerp(az), elevation=lerp(el), center=(WIDTH / 2, HEIGHT * 0.40))
        rot = self.spin * t
        layer = ParticleLayer(self.ctx)
        for name, (pts, w) in self.groups.items():
            xy, depth, _ = cam.project(_rotate_z(pts, rot + self.offset))
            ok = depth > 0.5
            atten = np.clip(30.0 / np.maximum(depth[ok], 1e-3), 0.4, 2.0)
            layer.add(xy[ok], w[ok] * atten * 2.4, GROUP_COLORS[name])
        layer.draw(canvas, glow=0.9)
        cx, cy, _, s = cam.project_one((0, 0, 0))
        glow_star(canvas, cx, cy, 0.16 * s, "#ffe2b0", 0.9)

        ang = self.sun_angle + rot
        orbit = cam.project(circle_points(SUN_RADIUS_KPC, n=240))[0]
        la = fade_window(t, 0.8, self.duration + 1, 0.6)
        polyline(canvas, orbit, SUN_COLOR, 0.28 * la, 2.0)
        trail = np.linspace(ang - math.copysign(1.1, self.spin), ang, 60)
        trail_pts = np.stack([SUN_RADIUS_KPC * np.cos(trail), SUN_RADIUS_KPC * np.sin(trail), np.zeros(60)], 1)
        txy = cam.project(trail_pts)[0]
        for k in range(len(txy) - 1):
            polyline(canvas, txy[k:k + 2], SUN_COLOR, 0.9 * la * k / len(txy), 5.0, closed=False)
        sx, sy, _, _ = cam.project_one((SUN_RADIUS_KPC * math.cos(ang), SUN_RADIUS_KPC * math.sin(ang), 0))
        glow_star(canvas, sx, sy, 9, SUN_COLOR, max(0.5, la))
        if self.part.get("sun_label"):
            label_pill(canvas, self.part["sun_label"], sx, sy + 70, SUN_COLOR, la, 28, sub=self.part.get("sun_sub"))
        if self.part.get("center_label"):
            label_pill(canvas, self.part["center_label"], cx, cy - 0.9 * s, "#ffffff", la * 0.85, 24)

        if self.part.get("hook"):
            a = fade_window(t, 0.1, self.part.get("hook_end", self.duration - 0.4), 0.5)
            text_block(canvas, self.part["hook"], WIDTH / 2, 230, 70, "#ffffff", "bold", a)
        if self.part.get("title"):
            a = ease_out((t - 0.35) / 0.7)
            title_block(canvas, self.part["title"], self.part.get("subtitle"), SUN_COLOR, a, slide=-30 * (1 - a))
        if self.part.get("outro"):
            a = fade_window(t, 0.8, self.duration + 1, 0.6)
            text_block(canvas, self.part["outro"], WIDTH / 2, 230, 60, "#ffffff", "bold", a)
        _captions(canvas, self.part.get("captions", []), t, self.duration)
        _note(canvas, self.spec)


def _note(canvas, spec):
    if spec.get("note"):
        text(canvas, spec["note"], WIDTH / 2, HEIGHT - 230, 24, "#8d90a3", "regular", 0.8, "center")


def _planet_period_s(p, spec):
    """Animation seconds per orbit: real periods compressed so Mercury and Neptune both visibly move."""
    return spec.get("earth_orbit_s", 1.6) * p["period_years"] ** spec.get("period_exponent", 0.4)


class PlanetSpeedsView(View):
    """Planets orbiting a fixed Sun plus a bar chart of their mean orbital speeds."""

    def __init__(self, spec, part, duration, seed=21):
        self.spec, self.part, self.duration, self.seed = spec, part, duration, seed
        self.planets = spec["planets"]

    def setup(self, ctx):
        super().setup(ctx)
        self.background = starfield_image(ctx, self.seed, band={"angle": -18, "dy": -420})

    def draw(self, canvas, t):
        draw_background(canvas, self.ctx, self.background, dx=-t * 6, dy=t * 2)
        cam = Camera(distance=self.part.get("distance", 6.0), azimuth=-90 + 10 * t / self.duration,
                     elevation=self.part.get("elevation", 34), center=(WIDTH / 2, HEIGHT * 0.38))
        sx, sy, _, s = cam.project_one((0, 0, 0))
        for p in self.planets:
            polyline(canvas, cam.project(circle_points(p["orbit"]))[0], "#ffffff", 0.18, 1.4)
        bodies = []
        for k, p in enumerate(self.planets):
            ang = 1.1 * k + 0.6 + 2 * math.pi * t / _planet_period_s(p, self.spec)
            x, y, depth, ps = cam.project_one((p["orbit"] * math.cos(ang), p["orbit"] * math.sin(ang), 0))
            bodies.append((depth, x, y, ps, p))
        sun_depth = cam.project_one((0, 0, 0))[2]
        drawn_sun = False
        for depth, x, y, ps, p in sorted(bodies, key=lambda b: -b[0]):
            if not drawn_sun and depth < sun_depth:
                glow_star(canvas, sx, sy, 0.09 * s, SUN_COLOR)
                drawn_sun = True
            d = math.hypot(sx - x, sy - y) or 1.0
            r = 0.024 * p.get("size", 1.0) * ps
            planet(canvas, x, y, r, p["color"], ((sx - x) / d, (sy - y) / d), bands=p.get("bands"),
                   rings=p.get("rings"))
        if not drawn_sun:
            glow_star(canvas, sx, sy, 0.09 * s, SUN_COLOR)

        a = ease_out((t - 0.35) / 0.7)
        title_block(canvas, self.part["title"], self.part.get("subtitle"), SUN_COLOR, a, slide=-30 * (1 - a))
        self.draw_bars(canvas, t)
        _note(canvas, self.spec)

    def draw_bars(self, canvas, t):
        top, row = self.part.get("bars_y", 1230), 56
        vmax = max(p["speed_kms"] for p in self.planets)
        x0, width = 300, 500
        for k, p in enumerate(self.planets):
            a = ease_out((t - 1.0 - 0.18 * k) / 0.6)
            if a <= 0:
                continue
            y = top + k * row
            text(canvas, p["name"], x0 - 24, y + 11, 32, "#e6e8f0", "medium", a, "right")
            w = width * p["speed_kms"] / vmax * a
            canvas.drawRoundRect(skia_rect(x0, y - 14, x0 + max(w, 4), y + 14), 14, 14, paint(p["color"], 0.9 * a))
            text(canvas, f"{p['speed_kms']:g} km/s", x0 + w + 18, y + 10, 28, "#c9ccd8", "regular", a)


def skia_rect(l, t, r, b):
    import skia
    return skia.Rect.MakeLTRB(l, t, r, b)


class HelixView(View):
    """The Sun climbs up the screen; planets orbiting it trace helices (orbital plane ~60° to the Sun's path)."""

    def __init__(self, spec, part, duration, seed=31):
        self.spec, self.part, self.duration, self.seed = spec, part, duration, seed
        self.planets = spec["planets"]
        self.speed = part.get("sun_speed", 0.9)
        tilt = math.radians(90 - spec.get("orbit_to_path_deg", 60))
        normal = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
        self.u = np.cross([0.0, 1.0, 0.0], normal)
        self.u /= np.linalg.norm(self.u)
        self.v = np.cross(normal, self.u)

    def setup(self, ctx):
        super().setup(ctx)
        self.background = starfield_image(ctx, self.seed, count=1200)

    def position(self, p, k, tau):
        ang = 1.1 * k + 0.6 + 2 * math.pi * tau / _planet_period_s(p, self.spec)
        sun = np.stack([np.zeros_like(tau), np.zeros_like(tau), self.speed * tau], -1)
        return sun + p["orbit"] * (np.cos(ang)[..., None] * self.u + np.sin(ang)[..., None] * self.v)

    def draw(self, canvas, t):
        draw_background(canvas, self.ctx, self.background, dy=t * 60 * self.speed)
        u = ease(t / self.duration)
        az = self.part.get("azimuth", (-90, -40))
        el = self.part.get("elevation", (6, 22))
        cam = Camera(target=(0, 0, self.speed * t), distance=self.part.get("distance", 7.0),
                     azimuth=az[0] + (az[1] - az[0]) * u, elevation=el[0] + (el[1] - el[0]) * u,
                     center=(WIDTH / 2, HEIGHT * 0.48))
        trail_s = self.part.get("trail_seconds", 7.0)
        ta = ease_out(t / 1.0)

        sun_path = cam.project([(0, 0, self.speed * (t - trail_s * 1.4)), (0, 0, self.speed * t + 1.5)])[0]
        polyline(canvas, sun_path, SUN_COLOR, 0.25 * ta, 2.0, closed=False)
        for k, p in enumerate(self.planets):
            span = min(trail_s, t + trail_s * 0.4)
            tau = np.linspace(t - span, t, 220)
            xy = cam.project(self.position(p, k, tau))[0]
            segs = 22
            for j in range(segs):
                lo, hi = j * 10, min(len(xy), (j + 1) * 10 + 1)
                polyline(canvas, xy[lo:hi], p["color"], 0.75 * ta * ((j + 1) / segs) ** 1.6, 2.6, closed=False)
            snap = np.array([p["orbit"] * (math.cos(a) * self.u + math.sin(a) * self.v)
                             for a in np.linspace(0, 2 * math.pi, 120, endpoint=False)]) + [0, 0, self.speed * t]
            polyline(canvas, cam.project(snap)[0], "#ffffff", 0.07 * ta, 1.0)

        sx, sy, sdepth, s = cam.project_one((0, 0, self.speed * t))
        bodies = []
        for k, p in enumerate(self.planets):
            pos = self.position(p, k, np.array([t]))[0]
            x, y, depth, ps = cam.project_one(pos)
            bodies.append((depth, x, y, ps, p))
        drawn_sun = False
        for depth, x, y, ps, p in sorted(bodies, key=lambda b: -b[0]):
            if not drawn_sun and depth < sdepth:
                glow_star(canvas, sx, sy, 0.1 * s, SUN_COLOR)
                drawn_sun = True
            d = math.hypot(sx - x, sy - y) or 1.0
            r = 0.026 * p.get("size", 1.0) * ps
            planet(canvas, x, y, r, p["color"], ((sx - x) / d, (sy - y) / d), bands=p.get("bands"),
                   rings=p.get("rings"))
            if p.get("label_in_helix"):
                text(canvas, p["name"], x + r + 10, y + 8, 24, "#c9ccd8", "regular", 0.85 * ta)
        if not drawn_sun:
            glow_star(canvas, sx, sy, 0.1 * s, SUN_COLOR)

        if self.part.get("arrow_label"):
            aa = fade_window(t, 1.5, self.duration + 1, 0.6)
            tip = cam.project_one((0, 0, self.speed * t + 1.5))
            base = cam.project_one((0, 0, self.speed * t + 1.2))
            polyline(canvas, [(base[0], base[1]), (tip[0], tip[1])], SUN_COLOR, 0.9 * aa, 4, closed=False)
            dx, dy = tip[0] - base[0], tip[1] - base[1]
            n = math.hypot(dx, dy) or 1
            dx, dy = dx / n, dy / n
            head = [(tip[0] - 22 * dx + 12 * dy, tip[1] - 22 * dy - 12 * dx), (tip[0], tip[1]),
                    (tip[0] - 22 * dx - 12 * dy, tip[1] - 22 * dy + 12 * dx)]
            polyline(canvas, head, SUN_COLOR, 0.9 * aa, 4, closed=False)
            mid = cam.project_one((0, 0, self.speed * t + 1.3))
            label_pill(canvas, self.part["arrow_label"], mid[0] + 190, mid[1], SUN_COLOR, aa, 24,
                       sub=self.part.get("arrow_sub"))

        _bottom_scrim(canvas)
        a = ease_out((t - 0.35) / 0.7)
        title_block(canvas, self.part["title"], self.part.get("subtitle"), SUN_COLOR, a, slide=-30 * (1 - a))
        _captions(canvas, self.part.get("captions", []), t, self.duration)
        _note(canvas, self.spec)


def _bottom_scrim(canvas, top=1380):
    import skia
    p = skia.Paint()
    p.setShader(skia.GradientShader.MakeLinear([skia.Point(0, top), skia.Point(0, top + 220)],
                                               [skia.ColorSetARGB(0, 0, 0, 0), skia.ColorSetARGB(200, 0, 0, 0)]))
    canvas.drawRect(skia.Rect.MakeLTRB(0, top, WIDTH, HEIGHT), p)


VIEWS = {"galaxy": GalacticOrbitView, "planets": PlanetSpeedsView, "helix": HelixView}


def build(spec):
    return [VIEWS[part["view"]](spec, part, part["seconds"]) for part in spec["parts"]]
