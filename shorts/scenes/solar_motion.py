"""'Solar motion' template: one continuous shot that starts on the Milky Way and zooms into the Sun, which drags its
planets along as it orbits the galaxy, so each planet traces a spiral. Every planet carries a speed arrow."""

import math

import numpy as np

from ..camera import Camera, circle_points
from ..draw import (HEIGHT, WIDTH, ParticleLayer, draw_background, ease, fade_window, glow_star, label_pill, paint,
                    planet, polyline, starfield_image, text, text_block)
from ..render import View
from .star_tour import GROUP_COLORS, SUN_RADIUS_KPC, galaxy

SUN_COLOR = "#ffd27a"
Z = np.array([0.0, 0.0, 1.0])
BACKGROUND_SCROLL_SPEED = 20


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _nlerp(a, b, u):
    return _unit((1 - u) * np.asarray(a, dtype=np.float64) + u * np.asarray(b, dtype=np.float64))


def _frame(theta):
    """Unit vectors toward the galactic center, along the Sun's motion, and to galactic north (right-handed)."""
    theta = np.asarray(theta, dtype=np.float64)
    zero = np.zeros_like(theta)
    center = np.stack([-np.cos(theta), -np.sin(theta), zero], -1)
    motion = np.stack([np.sin(theta), -np.cos(theta), zero], -1)
    return center, motion, np.broadcast_to(Z, center.shape)


def _planet_period_s(p, spec):
    """Animation seconds per orbit: real periods compressed so Mercury and Neptune both visibly move."""
    return spec.get("earth_orbit_s", 1.6) * p["period_years"] ** spec.get("period_exponent", 0.4)


def _arrow(canvas, a, b, color, alpha, width=3.0, head=16):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy)
    if n < 2 or alpha <= 0:
        return
    dx, dy = dx / n, dy / n
    head = min(head, n * 0.6)
    polyline(canvas, [a, b], color, alpha, width, closed=False)
    polyline(canvas, [(b[0] - head * dx + 0.6 * head * dy, b[1] - head * dy - 0.6 * head * dx), b,
                      (b[0] - head * dx - 0.6 * head * dy, b[1] - head * dy + 0.6 * head * dx)],
             color, alpha, width, closed=False)


class JourneyView(View):
    """Camera starts above the galaxy, zooms onto the moving Sun and follows it; planets leave spiral trails."""

    def __init__(self, spec, duration, seed=31):
        self.spec, self.duration, self.seed = spec, duration, seed
        self.planets = spec["planets"]
        self.scale = spec.get("system_scale_kpc", 0.24)
        self.omega = -spec.get("sun_speed_kpc_s", 0.15) / SUN_RADIUS_KPC
        self.theta0 = math.radians(spec.get("sun_angle_deg", 285))
        self.groups, model_sun = galaxy()
        self.offset = self.theta0 - math.atan2(model_sun[1], model_sun[0])
        self.zoom = spec.get("zoom_s", [6.0, 15.0])
        self.kpc_per_kms = spec.get("arrow_kpc_per_kms", 0.0015)
        l, b = math.radians(spec.get("ecliptic_pole_l_deg", 96.4)), math.radians(spec.get("ecliptic_pole_b_deg", 29.8))
        self.pole = (math.cos(b) * math.cos(l), math.cos(b) * math.sin(l), math.sin(b))

    def setup(self, ctx):
        super().setup(ctx)
        self.background_margin = math.ceil(self.duration * BACKGROUND_SCROLL_SPEED / 2)
        self.background = starfield_image(ctx, self.seed, count=1400, margin=self.background_margin)

    def theta(self, tau):
        return self.theta0 + self.omega * np.asarray(tau, dtype=np.float64)

    def sun(self, tau):
        th = self.theta(tau)
        return SUN_RADIUS_KPC * np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], -1)

    def orbit_basis(self):
        """The ecliptic keeps a fixed orientation in space while the Sun circles the galaxy."""
        c, m, z = _frame(self.theta0)
        n = self.pole[0] * c + self.pole[1] * m + self.pole[2] * z
        u = _unit(np.cross(z, n))
        return u, np.cross(n, u)

    def planet_state(self, k, p, tau):
        tau = np.asarray(tau, dtype=np.float64)
        u, w = self.orbit_basis()
        a = (1.1 * k + 0.6 + 2 * math.pi * tau / _planet_period_s(p, self.spec))[..., None]
        r = p["orbit"] * self.scale
        pos = self.sun(tau) + r * (np.cos(a) * u + np.sin(a) * w)
        return pos, -np.sin(a) * u + np.cos(a) * w

    def camera(self, t):
        z0, z1 = self.zoom
        uz = ease((t - z0) / (z1 - z0))
        ut = ease((t - z0) / (0.4 * (z1 - z0)))
        c, m, z = _frame(self.theta(z0) + (self.omega * (t - z0)) * uz)
        el = math.radians(self.spec.get("galaxy_elevation_deg", 62))
        o_gal = -c * math.cos(el) + z * math.sin(el)
        follow = ease((t - z1) / max(1e-6, self.duration - z1))
        beta = math.radians(40 + (-20 - 40) * follow)
        o_sun = _unit(math.cos(beta) * -c + math.sin(beta) * z - 0.35 * m)
        pull = ease((t - (self.duration - 6)) / 6)
        dist = math.exp(math.log(46) + (math.log(1.6) - math.log(46)) * uz + math.log(1.8) * pull)
        target = self.sun(t) * ut
        cam = Camera(target=target, distance=dist, offset=_nlerp(o_gal, o_sun, uz), up=_nlerp(Z, m, uz),
                     center=(WIDTH / 2, HEIGHT * (0.42 + 0.13 * ut)))
        return cam, uz, m

    def draw(self, canvas, t):
        cam, uz, motion = self.camera(t)
        drift = (t - self.duration / 2) * BACKGROUND_SCROLL_SPEED
        draw_background(canvas, self.ctx, self.background, dy=drift, alpha=0.35 + 0.65 * uz,
                        margin=self.background_margin)

        layer = ParticleLayer(self.ctx)
        rot = self.omega * t + self.offset
        c, s_ = math.cos(rot), math.sin(rot)
        gal_w = 1.0 - 0.85 * ease((t - self.zoom[1] + 4) / 4)
        for name, (pts, w) in self.groups.items():
            rp = np.stack([pts[:, 0] * c - pts[:, 1] * s_, pts[:, 0] * s_ + pts[:, 1] * c, pts[:, 2]], 1)
            xy, depth, _ = cam.project(rp)
            ok = depth > 0.8
            atten = np.clip(30.0 / np.maximum(depth[ok], 1e-3), 0.4, 2.0)
            layer.add(xy[ok], w[ok] * atten * 2.4 * gal_w, GROUP_COLORS[name])
        layer.draw(canvas, glow=0.9)
        gx, gy, gdepth, gs = cam.project_one((0, 0, 0))
        ga = 1 - uz
        if gdepth > 0:
            glow_star(canvas, gx, gy, 0.16 * gs, "#ffe2b0", 0.9 * ga)
            label_pill(canvas, self.spec.get("center_label", "Galactic center"), gx, gy - 0.9 * gs, "#ffffff",
                       fade_window(t, 1.0, self.zoom[0] + 0.5, 0.6) * 0.85, 24)

        sun_now = self.sun(t)
        orbit = cam.project(circle_points(SUN_RADIUS_KPC, n=360))
        polyline(canvas, orbit[0][orbit[1] > 0.1], SUN_COLOR, 0.28 * ga, 2.0)
        span = 60 - 48 * uz
        tau = np.linspace(t - span, t + 2 * uz, 160)
        pxy, pdepth, _ = cam.project(self.sun(tau))
        for k in range(len(pxy) - 1):
            if pdepth[k] > 0.05 and pdepth[k + 1] > 0.05:
                fwd = tau[k] > t
                alpha = 0.25 * uz if fwd else (0.35 + 0.55 * ga) * k / len(pxy)
                polyline(canvas, pxy[k:k + 2], SUN_COLOR, alpha, 4.0 - 2.0 * uz, closed=False)

        sx, sy, sdepth, ss = cam.project_one(sun_now)
        neptune_px = max(p["orbit"] for p in self.planets) * self.scale * ss
        sa = ease((neptune_px - 40) / 200)
        bodies, arrows = [], []
        if sa > 0:
            u, w = self.orbit_basis()
            for p in self.planets:
                r = p["orbit"] * self.scale
                ring = sun_now + r * (np.cos(np.linspace(0, 2 * math.pi, 120))[:, None] * u
                                      + np.sin(np.linspace(0, 2 * math.pi, 120))[:, None] * w)
                polyline(canvas, cam.project(ring)[0], "#ffffff", 0.08 * sa, 1.0)
            trail_s = self.spec.get("trail_seconds", 6.0)
            for k, p in enumerate(self.planets):
                tau = np.linspace(t - trail_s, t, 200)
                xy = cam.project(self.planet_state(k, p, tau)[0])[0]
                segs = 20
                for j in range(segs):
                    lo, hi = j * 10, min(len(xy), (j + 1) * 10 + 1)
                    polyline(canvas, xy[lo:hi], p["color"], 0.8 * sa * ((j + 1) / segs) ** 1.5, 2.6, closed=False)
                pos, tangent = self.planet_state(k, p, t)
                x, y, depth, ps = cam.project_one(pos)
                tip = cam.project_one(pos + tangent * p["speed_kms"] * self.kpc_per_kms)
                bodies.append((depth, x, y, ps, p))
                arrows.append(((x, y), (tip[0], tip[1]), p))

        drawn_sun = False
        sun_r = max(8.0, 0.024 * ss)
        for depth, x, y, ps, p in sorted(bodies, key=lambda b: -b[0]):
            if not drawn_sun and depth < sdepth:
                glow_star(canvas, sx, sy, sun_r, SUN_COLOR)
                drawn_sun = True
            d = math.hypot(sx - x, sy - y) or 1.0
            planet(canvas, x, y, max(2.0, 0.026 * self.scale * p.get("size", 1.0) * ps), p["color"],
                   ((sx - x) / d, (sy - y) / d), alpha=sa, bands=p.get("bands"), rings=p.get("rings"))
        if not drawn_sun:
            glow_star(canvas, sx, sy, sun_r, SUN_COLOR)

        la = sa * fade_window(t, self.zoom[1] - 1.5, self.duration + 1, 0.8)
        for (x, y), tip, p in arrows:
            _arrow(canvas, (x, y), tip, p["color"], 0.95 * la)
        _legend(canvas, self.planets, la, self.spec.get("legend_title", "Speed around the Sun"))

        tip = cam.project_one(sun_now + motion * self.spec.get("sun_speed_kms", 230) * self.kpc_per_kms)
        _arrow(canvas, (sx, sy), (tip[0], tip[1]), SUN_COLOR, 0.95 * la, 5, 26)
        label_pill(canvas, f"Sun {self.spec.get('sun_speed_kms', 230):g} km/s", tip[0], tip[1] - 40, SUN_COLOR,
                   la, 28, sub=self.spec.get("sun_sub"))
        label_pill(canvas, "Sun", sx, sy + 60, SUN_COLOR, fade_window(t, 0.8, self.zoom[0] + 2, 0.6), 28,
                   sub=self.spec.get("galaxy_sun_sub"))

        _bottom_scrim(canvas, uz)
        if self.spec.get("hook"):
            a = fade_window(t, 0.1, self.spec.get("hook_end", 3.4), 0.5)
            text_block(canvas, self.spec["hook"], WIDTH / 2, 230, 70, "#ffffff", "bold", a)
        if self.spec.get("outro"):
            a = fade_window(t, self.spec.get("outro_start", self.duration - 4), self.duration + 1, 0.6)
            text_block(canvas, self.spec["outro"], WIDTH / 2, 230, 60, "#ffffff", "bold", a)
        _captions(canvas, self.spec.get("captions", []), t, self.duration)
        if self.spec.get("note"):
            text(canvas, self.spec["note"], WIDTH / 2, HEIGHT - 230, 24, "#8d90a3", "regular", 0.8, "center")


def _legend(canvas, planets, alpha, title, x0=56, y0=330, row=40, bar=170):
    if alpha <= 0:
        return
    text(canvas, title, x0, y0, 26, "#9a9db0", "medium", alpha)
    vmax = max(p["speed_kms"] for p in planets)
    for k, p in enumerate(planets):
        y = y0 + 44 + k * row
        canvas.drawCircle(x0 + 9, y - 9, 9, paint(p["color"], alpha))
        text(canvas, p["name"], x0 + 28, y, 26, "#e6e8f0", "medium", alpha)
        bx, w = x0 + 150, bar * p["speed_kms"] / vmax
        polyline(canvas, [(bx, y - 9), (bx + w, y - 9)], p["color"], 0.95 * alpha, 6, closed=False)
        text(canvas, f"{p['speed_kms']:g} km/s", bx + w + 12, y, 24, "#c9ccd8", "regular", alpha)


def _captions(canvas, captions, t, duration, y=1530, size=44):
    for i, cap in enumerate(captions):
        start = cap.get("start", 0.0)
        end = cap.get("end", captions[i + 1]["start"] if i + 1 < len(captions) else duration)
        a = fade_window(t, start, end, 0.45)
        if a > 0:
            text_block(canvas, cap["text"], WIDTH / 2, y, size, "#eef0f8", "medium", a)


def _bottom_scrim(canvas, alpha, top=1380):
    import skia
    p = skia.Paint()
    p.setShader(skia.GradientShader.MakeLinear([skia.Point(0, top), skia.Point(0, top + 220)],
                                               [skia.ColorSetARGB(0, 0, 0, 0),
                                                skia.ColorSetARGB(int(200 * alpha), 0, 0, 0)]))
    canvas.drawRect(skia.Rect.MakeLTRB(0, top, WIDTH, HEIGHT), p)


def build(spec):
    return [JourneyView(spec, spec.get("seconds", 44))]
