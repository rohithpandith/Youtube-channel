"""'Size comparison' template: objects lined up smallest to largest while the camera zooms out."""

import math

from ..draw import (HEIGHT, RING_EXTENT, WIDTH, draw_background, ease, ease_out, fade_window, glow_star, planet,
                    starfield_image, text, text_block, title_block)
from ..render import View

TARGET_RADIUS_PX = 250
CENTER_Y = HEIGHT * 0.53


def _fmt_ratio(r: float) -> str:
    if r < 1:
        return f"{r:.2g}"
    return f"{r:.1f}".rstrip("0").rstrip(".") if r < 10 else f"{r:,.0f}"


class SizeView(View):
    def __init__(self, spec):
        self.spec = spec
        self.objects = sorted(spec["objects"], key=lambda o: o["diameter_km"])
        self.hook_seconds = spec.get("hook_seconds", 2.5) if spec.get("hook") else 0.0
        self.step = spec.get("object_seconds", 4.0)
        self.zoom_seconds = min(1.8, self.step * 0.5)
        self.duration = self.hook_seconds + self.step * len(self.objects) + spec.get("end_seconds", 2.0)

        x, prev = 0.0, None
        self.radius, self.center = [], []
        for obj in self.objects:
            r = obj["diameter_km"] / 2
            half = r * (RING_EXTENT if obj.get("rings") else 1.0)
            if prev is not None:
                x += prev + half + r * 0.35
            self.radius.append(r)
            self.center.append(x)
            prev = half
        compare = spec.get("compare_to")
        self.compare = next((o for o in self.objects if o["name"] == compare), None)

    def setup(self, ctx):
        super().setup(ctx)
        self.background = starfield_image(ctx, 5, count=1100)

    def camera(self, t):
        """Returns (world x at screen centre, px per km, index of focused object, seconds into its step)."""
        local = t - self.hook_seconds
        i = max(0, min(len(self.objects) - 1, int(local // self.step))) if local > 0 else 0
        into = local - i * self.step
        scale_i = TARGET_RADIUS_PX / self.radius[i]
        if i == 0 or into >= self.zoom_seconds:
            return self.center[i], scale_i, i, into
        u = ease(into / self.zoom_seconds)
        scale_prev = TARGET_RADIUS_PX / self.radius[i - 1]
        scale = math.exp(math.log(scale_prev) + (math.log(scale_i) - math.log(scale_prev)) * u)
        cx = self.center[i - 1] + (self.center[i] - self.center[i - 1]) * u
        return cx, scale, i, into

    def subtitle(self, obj):
        parts = [f"{obj['diameter_km']:,} km wide"]
        if self.compare and obj is not self.compare:
            ratio = obj["diameter_km"] / self.compare["diameter_km"]
            parts.append(f"{_fmt_ratio(ratio)}× {self.compare['name']}")
        return obj.get("fact") or " · ".join(parts)

    def draw(self, canvas, t):
        draw_background(canvas, self.ctx, self.background, dx=-t * 5)
        cx, scale, focus, into = self.camera(t)
        light = (-0.8, -0.6)
        for j, obj in enumerate(self.objects):
            r = self.radius[j] * scale
            x = WIDTH / 2 + (self.center[j] - cx) * scale
            if r < 0.5 or x + r < -50 or x - r > WIDTH + 50:
                continue
            if obj.get("type") == "star":
                glow_star(canvas, x, CENTER_Y, r, obj.get("color", "#ffcf70"))
            else:
                planet(canvas, x, CENTER_Y, r, obj.get("color", "#9fb4d8"), light, bands=obj.get("bands"),
                       rings=obj.get("rings"))
            label_alpha = ease((r - 40) / 25) * (1 - ease((r - 700) / 200))
            if label_alpha > 0 and -80 < x < WIDTH + 80:
                ly = CENTER_Y + min(r, 520) + 80
                text(canvas, obj["name"], x, ly, 40, "#ffffff", "bold", label_alpha, "center")
                text(canvas, f"{obj['diameter_km']:,} km", x, ly + 44, 28, "#a7aabb", "regular", label_alpha,
                     "center")

        if self.hook_seconds:
            a = fade_window(t, 0.1, self.hook_seconds + 0.2, 0.4)
            text_block(canvas, self.spec["hook"], WIDTH / 2, 260, 72, "#ffffff", "bold", a)
        if t > self.hook_seconds:
            obj = self.objects[focus]
            a = ease_out((into - (self.zoom_seconds if focus else 0.2)) / 0.5)
            a *= 1 - ease((into - self.step + 0.35) / 0.35) if focus < len(self.objects) - 1 else 1
            title_block(canvas, obj["name"], self.subtitle(obj), obj.get("label_color", obj.get("color", "#ffffff")),
                        a, slide=-30 * (1 - a))
        if self.spec.get("outro"):
            end = self.hook_seconds + self.step * len(self.objects)
            a = fade_window(t, end - 1.0, self.duration + 1, 0.5)
            text_block(canvas, self.spec["outro"], WIDTH / 2, 1600, 54, "#ffffff", "bold", a)
        if self.spec.get("note"):
            text(canvas, self.spec["note"], WIDTH / 2, HEIGHT - 230, 24, "#8d90a3", "regular", 0.8, "center")

    def transition_times(self):
        return [self.hook_seconds + self.step * i for i in range(1, len(self.objects))]


def build(spec):
    return [SizeView(spec)]
