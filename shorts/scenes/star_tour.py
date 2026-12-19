"""'Star tour' template: Milky Way overview -> zoom into each star system -> back out."""

import math

import numpy as np

from ..camera import Camera, circle_points
from ..draw import (HEIGHT, WIDTH, ParticleLayer, draw_background, ease, ease_out, fade_window, glow_star,
                    label_pill, paint, planet, polyline, starfield_image, text, text_block, title_block)
from ..render import View

SUN_RADIUS_KPC = 8.2


def make_galaxy(seed: int = 3):
    """Point cloud of a barred spiral galaxy (units: kpc). Returns {group: (points, weights)} and the Sun position."""
    rng = np.random.default_rng(seed)
    groups = {}

    n = 30000
    r = 1.4 + rng.exponential(4.0, n)
    r = r[r < 16.5]
    arm = rng.integers(0, 4, len(r))
    theta = arm * (math.pi / 2) + np.log(r / 1.4) / math.tan(math.radians(13))
    sigma = 0.14 + 0.03 * r
    x = r * np.cos(theta) + rng.normal(0, sigma)
    y = r * np.sin(theta) + rng.normal(0, sigma)
    z = rng.normal(0, 0.09, len(r))
    groups["arms"] = (np.stack([x, y, z], 1), rng.uniform(0.2, 1.0, len(r)) ** 1.5)

    n = 12000
    r = rng.exponential(5.0, n)
    r = r[r < 17]
    a = rng.uniform(0, 2 * math.pi, len(r))
    groups["disk"] = (np.stack([r * np.cos(a), r * np.sin(a), rng.normal(0, 0.12, len(r))], 1),
                      rng.uniform(0.03, 0.18, len(r)))

    n = 9000
    bx, by, bz = rng.normal(0, 1.5, n), rng.normal(0, 0.7, n), rng.normal(0, 0.45, n)
    bar = math.radians(27)
    groups["bulge"] = (np.stack([bx * math.cos(bar) - by * math.sin(bar), bx * math.sin(bar) + by * math.cos(bar),
                                 bz], 1), rng.uniform(0.3, 1.0, n))

    sun_angle = math.radians(200)
    sun = np.array([SUN_RADIUS_KPC * math.cos(sun_angle), SUN_RADIUS_KPC * math.sin(sun_angle), 0.0])
    n = 700
    along = rng.uniform(-2.2, 2.2, n)
    tangent = np.array([-math.sin(sun_angle), math.cos(sun_angle), 0])
    radial = np.array([math.cos(sun_angle), math.sin(sun_angle), 0])
    spur = (sun + along[:, None] * tangent + (0.15 * along + rng.normal(0, 0.3, n))[:, None] * radial
            + rng.normal(0, 0.06, n)[:, None] * [0, 0, 1])
    groups["arms"] = (np.concatenate([groups["arms"][0], spur]),
                      np.concatenate([groups["arms"][1], rng.uniform(0.15, 0.5, n)]))
    return groups, sun


GROUP_COLORS = {"arms": "#cdd8ff", "disk": "#8f9bbd", "bulge": "#ffd6a0"}
_GALAXY_CACHE = {}


def galaxy(seed=3):
    if seed not in _GALAXY_CACHE:
        _GALAXY_CACHE[seed] = make_galaxy(seed)
    return _GALAXY_CACHE[seed]


def system_marker(sun, system, index):
    """Exaggerated galactic position of a system relative to the Sun (illustrative, not to scale)."""
    distance = float(system.get("distance_ly", 0))
    if distance <= 0:
        return sun.copy()
    angle = math.radians(system.get("direction_deg", 40 + 75 * index))
    reach = 0.35 + 0.9 * math.log10(1 + distance / 4) / math.log10(1 + 2000 / 4)
    return sun + reach * np.array([math.cos(angle), math.sin(angle), 0.0])


class GalaxyView(View):
    def __init__(self, spec, duration, hook=None, outro=None, azimuth=(150, 172), elevation=(48, 38),
                 distance=(30, 25), label_delay=1.2):
        self.spec = spec
        self.duration = duration
        self.hook, self.outro = hook, outro
        self.azimuth, self.elevation, self.distance = azimuth, elevation, distance
        self.label_delay = label_delay
        self.groups, self.sun = galaxy()
        self.markers = [system_marker(self.sun, s, i) for i, s in enumerate(spec["systems"])]

    def camera(self, t):
        u = ease(t / self.duration)
        lerp = lambda a: a[0] + (a[1] - a[0]) * u
        target = self.sun * 0.35
        return Camera(target=target, distance=lerp(self.distance), azimuth=lerp(self.azimuth),
                      elevation=lerp(self.elevation), center=(WIDTH / 2, HEIGHT * 0.53))

    def draw(self, canvas, t):
        cam = self.camera(t)
        layer = ParticleLayer(self.ctx)
        for name, (pts, w) in self.groups.items():
            xy, depth, _ = cam.project(pts)
            ok = depth > 0.5
            atten = np.clip(30.0 / np.maximum(depth[ok], 1e-3), 0.4, 2.0)
            layer.add(xy[ok], w[ok] * atten * 2.4, GROUP_COLORS[name])
        if self.spec.get("fermi_bubbles", True):
            self.draw_bubbles(canvas, cam, t)
        layer.draw(canvas, glow=0.9)

        cx, cy, _, s = cam.project_one((0, 0, 0))
        glow_star(canvas, cx, cy, 0.16 * s, "#ffe2b0", 0.9)
        a = fade_window(t, self.label_delay + 1.0, self.duration + 1, 0.5)
        label_pill(canvas, "Sagittarius A*", cx, cy + 0.9 * s, "#ffffff", a * 0.9, 24,
                   sub="our black hole · 4 million Suns")

        self.draw_systems(canvas, cam, t)

        if self.hook:
            a = fade_window(t, 0.1, self.duration - 0.6, 0.5)
            text_block(canvas, self.hook, WIDTH / 2, 230, 70, "#ffffff", "bold", a)
        if self.outro:
            a = fade_window(t, 1.0, self.duration + 1, 0.6)
            text_block(canvas, self.outro, WIDTH / 2, 230, 60, "#ffffff", "bold", a)
        if self.spec.get("note"):
            text(canvas, self.spec["note"], WIDTH / 2, HEIGHT - 230, 24, "#8d90a3", "regular", 0.8, "center")

    def draw_bubbles(self, canvas, cam, t):
        a = fade_window(t, 0.6, self.duration + 1, 0.8)
        if a <= 0:
            return
        color, radius = "#9b6bff", 3.4
        for sign in (1, -1):
            center = np.array([0, 0, sign * (radius + 0.2)])
            px, py, _, s = cam.project_one(center)
            canvas.drawCircle(px, py, radius * s, paint(color, 0.07 * a, blur=40))
            for k in range(1, 6):
                zz = radius * math.cos(math.pi * k / 6)
                ring = circle_points(radius * math.sin(math.pi * k / 6), (0, 0, center[2] + zz), 72)
                polyline(canvas, cam.project(ring)[0], color, 0.14 * a, 1.2)
            for k in range(6):
                ang = math.pi * k / 6
                phi = np.linspace(0, 2 * math.pi, 72, endpoint=False)
                pts = np.stack([radius * np.sin(phi) * math.cos(ang), radius * np.sin(phi) * math.sin(ang),
                                center[2] + radius * np.cos(phi)], 1)
                polyline(canvas, cam.project(pts)[0], color, 0.10 * a, 1.0)
        px, py, _, s = cam.project_one((0, 0, 2 * radius + 0.6))
        label_pill(canvas, "Fermi bubbles", px + 2.2 * radius * s / 2, max(py, 470 if self.hook else 330), "#b99cff",
                   a * 0.9, 24,
                   sub="gamma-ray glow · ~25,000 ly tall")

    def draw_systems(self, canvas, cam, t):
        systems = self.spec["systems"]
        if not systems:
            return
        screen = [cam.project_one(m)[:2] for m in self.markers]
        order = sorted(range(len(systems)), key=lambda i: screen[i][0])
        n = len(systems)
        row_y = min(HEIGHT - 420, max(y for _, y in screen) + 190)
        for rank, i in enumerate(order):
            sys_ = systems[i]
            a = fade_window(t, self.label_delay + 0.25 * rank, self.duration + 1, 0.4)
            mx, my = screen[i]
            glow_star(canvas, mx, my, 4.5, sys_.get("color", "#ffffff"), max(0.35, a))
            lx = 110 + (WIDTH - 220) * (rank + 0.5) / n
            ly = row_y + (70 if rank % 2 else 0)
            if a > 0:
                polyline(canvas, [(lx, ly - 20), (mx, my)], "#ffffff", 0.35 * a, 1.4, closed=False)
            label_pill(canvas, sys_["name"], lx, ly, sys_.get("color", "#ffffff"), a, 24)


class SystemView(View):
    def __init__(self, spec, system, duration, seed):
        self.spec, self.system, self.duration, self.seed = spec, system, duration, seed

    def setup(self, ctx):
        super().setup(ctx)
        self.background = starfield_image(ctx, self.seed, band={"angle": -20 + (self.seed % 3) * 6, "dy": -420})

    def bodies(self, t):
        out = []
        stars = self.system.get("stars", [{"color": self.system.get("color", "#ffd27a"), "size": 1.0}])
        star_pos = []
        for j, st in enumerate(stars):
            orbit = st.get("orbit", 0.0)
            ang = st.get("phase", j * math.pi) + 2 * math.pi * t / st.get("period_s", 9.0)
            pos = np.array([orbit * math.cos(ang), orbit * math.sin(ang), 0.0])
            star_pos.append(pos)
            out.append(("star", pos, st, None))
        for k, pl in enumerate(self.system.get("planets", [])):
            host = star_pos[pl["host"]] if "host" in pl else np.zeros(3)
            orbit = pl["orbit"]
            period = pl.get("period_s", 6.0 * (orbit / 0.35) ** 1.5)
            ang = pl.get("phase", 1.3 * k + 0.7) + 2 * math.pi * t / period
            out.append(("planet", host + [orbit * math.cos(ang), orbit * math.sin(ang), 0.0], pl, host))
        return out, star_pos

    def draw(self, canvas, t):
        draw_background(canvas, self.ctx, self.background, dx=-t * 7, dy=t * 2)
        cam_spec = self.system.get("camera", {})
        cam = Camera(distance=cam_spec.get("distance", 4.8), azimuth=-90 + 8 * t / self.duration,
                     elevation=cam_spec.get("elevation", 26), center=(WIDTH / 2, HEIGHT * 0.54))
        bodies, star_pos = self.bodies(t)

        for st in self.system.get("stars", []):
            if st.get("orbit"):
                polyline(canvas, cam.project(circle_points(st["orbit"]))[0], "#ffffff", 0.10, 1.3)
        for kind, pos, item, host in bodies:
            if kind == "planet":
                polyline(canvas, cam.project(circle_points(item["orbit"], host))[0], "#ffffff", 0.22, 1.6)

        star_screen = [cam.project_one(p)[:2] for p in star_pos]
        projected = []
        for kind, pos, item, host in bodies:
            x, y, depth, s = cam.project_one(pos)
            projected.append((depth, kind, x, y, s, item))
        for depth, kind, x, y, s, item in sorted(projected, key=lambda p: -p[0]):
            if kind == "star":
                glow_star(canvas, x, y, 0.08 * item.get("size", 1.0) * s, item.get("color", "#ffd27a"))
                continue
            sx, sy = min(star_screen, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
            d = math.hypot(sx - x, sy - y) or 1.0
            r = 0.028 * item.get("size", 1.0) * s
            planet(canvas, x, y, r, item.get("color", "#9fb4d8"), ((sx - x) / d, (sy - y) / d),
                   bands=item.get("bands"), rings=item.get("rings"))
            if item.get("label"):
                text(canvas, item["label"], x + r + 12, y + 8, 24, "#c9ccd8", "regular", 0.85)

        a = ease_out((t - 0.35) / 0.7)
        title_block(canvas, self.system["name"], self.system.get("subtitle"), self.system.get("color", "#ffffff"),
                    a, slide=-30 * (1 - a))
        if self.system.get("caption"):
            ca = fade_window(t, 1.2, self.duration - 0.3, 0.5)
            text_block(canvas, self.system["caption"], WIDTH / 2, 1530, 44, "#eef0f8", "medium", ca)


def build(spec):
    systems = spec["systems"]
    views = [GalaxyView(spec, spec.get("intro_seconds", 6.0), hook=spec.get("hook"))]
    for i, system in enumerate(systems):
        views.append(SystemView(spec, system, system.get("seconds", spec.get("system_seconds", 6.5)), seed=11 + i))
    views.append(GalaxyView(spec, spec.get("outro_seconds", 5.5), outro=spec.get("outro"), azimuth=(172, 186),
                            elevation=(38, 34), distance=(34, 38), label_delay=0.2))
    return views
