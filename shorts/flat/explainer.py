"""JSON-driven flat explainer Shorts: code-drawn shots that hard-cut on narration words, with phrase captions.

Coordinates are fractions of the frame (x of the width, y of the height); sizes are fractions of the width."""

import math
from pathlib import Path

import numpy as np
import skia

from ..audio import RATE, ambient_pad
from ..draw import HEIGHT, WIDTH
from ..narration import speak
from ..render import Timeline, View
from ..story import _norm, plain_text, shot_starts
from . import mix, motion, shapes, style, transitions, ui

FADE_OUT = 0.6


def cue_time(words, word: str, after: float = 0.0) -> float:
    """Start time of the first spoken `word` at or after `after` (scene-local seconds)."""
    target = _norm(word)
    for s, _, w in words:
        if s >= after - 1e-6 and _norm(w) == target:
            return s
    raise ValueError(f"Cue word {word!r} is not spoken in this scene after {after:.2f}s")


def _xy(e, key="pos", default=(0.5, 0.5)):
    x, y = e.get(key, default)
    return x * WIDTH, y * HEIGHT


def draw_element(canvas, e: dict, t: float):
    """Draw one element at shot-local time t (its timing fields are already resolved to shot-local seconds)."""
    start, end, kind = e.get("_start", 0.0), e.get("_end"), e["type"]
    if t < start or (end is not None and t > end):
        return
    if kind == "crowd":
        for m in e["_members"]:
            draw_element(canvas, m, t)
        return
    x, y = _xy(e)
    if e.get("drift"):  # steady travel (fraction of the frame per second), optionally wrapping inside `wrap` [x0, x1]
        x += e["drift"][0] * WIDTH * (t - start)
        y += e["drift"][1] * HEIGHT * (t - start)
        if e.get("wrap"):
            x0, x1 = e["wrap"][0] * WIDTH, e["wrap"][1] * WIDTH
            x = x0 + (x - x0) % (x1 - x0)
    if "_move_start" in e:
        tx, ty = _xy(e, "to")
        p = motion.in_out((t - e["_move_start"]) / e.get("move_duration", 1.0))
        x, y = x + (tx - x) * p, y + (ty - y) * p
    y += motion.bob(t, e.get("bob", 0.0), e.get("bob_period", 2.4), e.get("seed", 0) * 0.37)
    size = e.get("size", 0.2) * WIDTH
    color = style.color(e.get("color"), style.ACCENTS["yellow"])
    kind = e["type"]
    cued = bool(e.get("at") or e.get("delay"))
    popped = kind in PROPS + ("character", "ball", "blob", "box", "arrow", "image") and e.get("pop", cued)
    label_t = t if e.get("pop", cued) else 1e9
    s = motion.pop(t, start) if popped else 1.0
    if s <= 0:
        return
    canvas.save()
    if e.get("clip"):  # draw only inside a circle, e.g. the content of a magnifier (clips the blur too)
        cx, cy, cd = e["clip"]
        circle = skia.Path()
        circle.addCircle(cx * WIDTH, cy * HEIGHT, cd * WIDTH / 2 * 0.965)
        canvas.clipPath(circle, doAntiAlias=True)
    blur = e.get("blur", 0.0)
    if blur:  # depth of field for foreground/background layers
        layer = skia.Paint()
        layer.setImageFilter(skia.ImageFilters.Blur(blur, blur))
        canvas.saveLayer(None, layer)
    canvas.save()
    canvas.translate(x, y)
    canvas.scale(s, s)
    if e.get("squash") and "_move_start" in e:  # squash-and-stretch on landing: the squash sells the weight
        dt = t - e["_move_start"] - e.get("move_duration", 1.0)
        if dt >= 0:
            a = 0.3 * math.exp(-dt * 7) * math.cos(dt * 18)
            canvas.translate(0, size * 0.25 * a)
            canvas.scale(1 + a, 1 - a)
    canvas.rotate(e.get("spin", 0.0) * t + e.get("rotate", 0.0)
                  + e.get("sway", 0.0) * math.sin(2 * math.pi * (t / e.get("sway_period", 3.0) + e.get("seed", 0) * 0.29)))
    if e.get("flip"):
        canvas.scale(-1, 1)
    tint = lambda default: style.color(e.get("color"), default)
    if kind == "character":
        shapes.character(canvas, 0, 0, size, color, e.get("mood", "happy"), t, e.get("seed", 0), e.get("wave", False),
                         tuple(e.get("look", (0, 0))))
    elif kind == "ball":
        shapes.ball(canvas, 0, 0, size / 2, color, glow=e.get("glow", 0.0))
        if e.get("face"):
            shapes.face(canvas, 0, size * 0.05, size * 0.6, e["face"], t, seed=e.get("seed", 0))
    elif kind == "blob":
        shapes.blob(canvas, 0, 0, size / 2, color, t, e.get("wobble", 0.06), e.get("seed", 0))
        if e.get("face"):
            shapes.face(canvas, 0, size * 0.05, size * 0.6, e["face"], t, seed=e.get("seed", 0))
    elif kind == "box":
        shapes.rounded_box(canvas, 0, 0, size, e.get("height", e.get("size", 0.2)) * WIDTH, color)
    elif kind == "arrow":
        tx, ty = _xy(e, "to")
        p = motion.in_out((t - start) / e.get("draw", 0.6))
        shapes.arrow(canvas, 0, 0, tx - x, ty - y, color, e.get("width", 14), p)
    elif kind == "title":
        outline = style.color(e.get("outline"), style.DEFAULT_TITLE_OUTLINE)
        ui.title_card(canvas, e["lines"], 0, 0, e.get("text_size", style.TITLE["size"]), outline=outline, t=label_t, start=start)
    elif kind == "pill":
        ui.pill(canvas, e["text"], 0, 0, style.color(e.get("color"), style.ACCENTS["crimson"]), e.get("text_size", 48), label_t,
                start, sub=e.get("sub"))
    elif kind == "tag":
        ui.tag(canvas, e["text"], 0, 0, style.color(e.get("color"), style.ACCENTS["orange"]), e.get("text_size", 34), label_t, start)
    elif kind == "counter":
        ui.counter(canvas, 0, 0, e["value"], t, start, e.get("duration", 1.2), e.get("format", "{:,.0f}"),
                   e.get("text_size", 96), style.color(e.get("color"), "#ffffff"), start_value=e.get("from", 0.0))
    elif kind == "bar":
        ui.bar(canvas, -size / 2, 0, size, e.get("thickness", 30), e["value"], color, t, start)
    elif kind == "tardigrade":
        a, b = e.get("curl", (0.0, 0.0)) if isinstance(e.get("curl"), (list, tuple)) else (e.get("curl", 0.0),) * 2
        p = motion.in_out((t - e.get("_curl_start", start)) / e.get("curl_duration", 0.8))
        shapes.tardigrade(canvas, 0, 0, size, tint("#f4a886"), t, a + (b - a) * p, e.get("mood", "happy"), e.get("seed", 0),
                          style.color(e.get("rim")) if e.get("rim") else None,
                          style.color(e.get("legs")) if e.get("legs") else None, e.get("stride", 1.3))
    elif kind == "cells":
        shapes.cells(canvas, 0, 0, size, tint("#7a2a9a"), t, e.get("count", 14), e.get("seed", 0))
    elif kind == "drop":
        shapes.drop(canvas, 0, 0, size, tint("#38b6ff"))
    elif kind == "sun":
        shapes.sun(canvas, 0, 0, size, tint("#ffe500"), t, e.get("mood"))
    elif kind == "cloud":
        shapes.cloud(canvas, 0, 0, size, tint("#c9b8f5"), t, e.get("mood"), e.get("seed", 0))
    elif kind == "landscape":
        shapes.landscape(canvas, 0, 0, size, tint("#00c173"), t, e.get("seed", 0), style.color(e.get("haze"), "#9fe8ff"))
    elif kind == "leaf":
        shapes.leaf(canvas, 0, 0, size, tint("#13b85a"), t, e.get("seed", 0))
    elif kind == "cracked_ground":
        shapes.cracked_ground(canvas, 0, 0, size, tint("#ffb02e"), t, e.get("seed", 0))
    elif kind == "earth":
        shapes.earth(canvas, 0, 0, size, tint("#1f5bff"), t, e.get("mood"), e.get("glow", 0.6))
    elif kind == "magnifier":
        tx, ty = _xy(e, "target") if e.get("target") else (None, None)
        shapes.magnifier(canvas, 0, 0, size, tint("#ffffff"), None if tx is None else ((tx - x) / s, (ty - y) / s), t)
    elif kind == "focus":
        shapes.focus(canvas, WIDTH, HEIGHT, 0, 0, size, motion.in_out((t - start) / e.get("fade", 0.5)), tint("#05031a"))
    elif kind == "lens":
        shapes.lens(canvas, WIDTH, HEIGHT, 0, 0, size, tint("#2c2560"))
    elif kind == "zap":
        tx, ty = _xy(e, "to")
        p = motion.in_out((t - start) / e.get("draw", 0.35))
        shapes.zap(canvas, 0, 0, (tx - x) / s, (ty - y) / s, tint("#ffe500"), e.get("width", 12), p, t, e.get("seed", 0))
    elif kind == "sparkles":
        shapes.sparkles(canvas, 0, 0, size, tint("#ffffff"), t - start, e.get("count", 9), e.get("seed", 0))
    elif kind == "heat":
        shapes.heat(canvas, 0, 0, size, tint("#ffffff"), t)
    elif kind == "glow":
        shapes.halo(canvas, 0, 0, size / 2, tint("#ffffff"), e.get("strength", 0.6), e.get("spread", 2.2))
    elif kind == "ruler":
        shapes.ruler(canvas, 0, 0, size, tint("#ffd23f"), t)
    elif kind == "snowflake":
        shapes.snowflake(canvas, 0, 0, size, tint("#e8f7ff"), t)
    elif kind == "satellite":
        shapes.satellite(canvas, 0, 0, size, tint("#d9dde8"), t)
    elif kind == "lander":
        shapes.lander(canvas, 0, 0, size, tint("#c9ced9"), t)
    elif kind == "moss":
        shapes.moss(canvas, 0, 0, size, tint("#4caf50"), t, e.get("seed", 0))
    elif kind == "image":
        img = e["_image"]
        h = size * img.height() / img.width()
        canvas.drawImageRect(img, skia.Rect.MakeXYWH(-size / 2, -h / 2, size, h),
                             skia.SamplingOptions(skia.CubicResampler.Mitchell()))
    else:
        raise ValueError(f"Unknown element type {kind!r}")
    canvas.restore()
    if blur:
        canvas.restore()
    canvas.restore()


PROPS = ("glow", "cells", "magnifier", "zap", "sparkles", "heat", "tardigrade", "drop", "sun", "snowflake", "satellite", "lander", "moss", "cloud", "landscape", "earth", "ruler",
         "leaf", "cracked_ground")


def fixed(e: dict) -> bool:
    """Screen-fixed elements ignore the camera move (titles by default), so they never drift off-frame."""
    return e.get("fixed", e["type"] == "title")


ELEMENT_TYPES = ("character", "ball", "blob", "box", "arrow", "title", "pill", "tag", "counter", "bar", "image", "lens", "focus",
                 "crowd") + PROPS


def crowd_members(e: dict) -> list[dict]:
    """Expand a `crowd` into `count` copies of its `of` element scattered over `area` [x0, y0, x1, y1], each with its
    own size, seed and drift, so several things move at once (measured: ~2-3 independent movers per 2.5 s)."""
    x0, y0, x1, y1 = e.get("area", (0.0, 0.3, 1.0, 0.8))
    base = {k: v for k, v in e.items() if k not in ("type", "of", "count", "area", "pos", "size", "drift", "spread")}
    base.update(e.get("of", {"type": "tardigrade"}))
    n, size, spread = e.get("count", 5), e.get("size", 0.12), e.get("spread", 0.35)
    vx, vy = e.get("drift", (0.04, 0.0))
    out = []
    for i in range(n):
        r = [(math.sin((i + 1) * k * 12.9898 + e.get("seed", 0)) * 43758.5453) % 1.0 for k in (1, 2, 3, 4)]
        m = dict(base, pos=[x0 + (x1 - x0) * (i + 0.5 * r[0]) / n, y0 + (y1 - y0) * r[1]],
                 size=size * (1 - spread / 2 + spread * r[2]), seed=e.get("seed", 0) + i * 0.37 + r[3])
        m["drift"] = [vx * (0.7 + 0.6 * r[3]), vy * (0.7 + 0.6 * r[0])]
        m.setdefault("wrap", [x0 - 0.1, x1 + 0.1])
        if m["drift"][0] < 0:
            m["flip"] = True
        out.append(m)
    return out


class FlatShotView(View):
    hard_cut = True

    def __init__(self, shot: dict, duration: float):
        self.shot, self.duration = shot, duration
        self.transition = transitions.parse(shot.get("transition"))
        if self.transition:  # never run into the next cut; default lengths also leave the shot 30% to settle
            explicit = isinstance(shot["transition"], dict) and "duration" in shot["transition"]
            self.transition["duration"] = min(self.transition["duration"], (1.0 if explicit else 0.7) * duration)
        self.top, self.bottom = style.background(shot.get("background", "night"))
        self.camera = motion.Camera2D(shot.get("camera", "static"), duration, shot.get("zoom_rate", 0.06),
                                      shot.get("pan_rate", 0.05), tuple(shot.get("direction", (1, 0))),
                                      tuple(shot.get("focus", (0.5, 0.5))))

    def draw(self, canvas, t):
        shot = self.shot
        shapes.background(canvas, WIDTH, HEIGHT, self.top, self.bottom)
        if shot.get("spotlight"):
            sx, sy = shot["spotlight"] if isinstance(shot["spotlight"], (list, tuple)) else (0.5, 0.45)
            shapes.spotlight(canvas, WIDTH, HEIGHT, sx, sy, shapes.lighter(self.bottom, 0.6))
        if shot.get("rays"):
            shapes.light_rays(canvas, WIDTH, HEIGHT, t)
        if shot.get("stars"):
            canvas.save()
            self.camera.apply(canvas, t, WIDTH, HEIGHT)
            shapes.stars(canvas, WIDTH, HEIGHT, t)
            canvas.restore()
        for e in shot.get("elements", []):
            canvas.save()
            if not fixed(e):
                self.camera.apply(canvas, t, WIDTH, HEIGHT)
            draw_element(canvas, e, t)
            canvas.restore()
        if shot.get("particles"):
            shapes.particles(canvas, WIDTH, HEIGHT, t, int(shot["particles"]), style.color(shot.get("particle_color"), "#ffffff"))
        if shot.get("vignette", 0):
            shapes.vignette(canvas, WIDTH, HEIGHT, float(shot["vignette"]))


class ExplainerTimeline(Timeline):
    """Hard cuts by default (a shot may set `transition`), no fade-in, and short phrase captions."""

    def __init__(self, views, phrases, hidden: list[tuple[float, float]], caption: dict):
        super().__init__(views, transition=0.0)
        self.phrases, self.hidden, self.caption = phrases, hidden, caption
        self.phrase_starts = [p[0] for p in phrases]

    def _shot(self, i: int):
        """View i as seen on screen: blended with the shots before it while its transition runs (or holds)."""
        view, tr = self.views[i], getattr(self.views[i], "transition", None)
        if i == 0 or not tr:
            return view
        old, lag = self._shot(i - 1), float(self.starts[i] - self.starts[i - 1])

        class Blend:
            top, bottom = view.top, view.bottom

            def draw(_, canvas, local):
                if local < tr["duration"] or (tr["type"] == "inset" and tr.get("hold")):
                    transitions.draw(canvas, tr, old, local + lag, view, local)
                else:
                    view.draw(canvas, local)
        return Blend()

    def draw(self, canvas, t):
        i = int(np.searchsorted(self.starts, t, side="right") - 1)
        self._shot(i).draw(canvas, t - self.starts[i])
        k = int(np.searchsorted(self.phrase_starts, t, side="right")) - 1
        if k >= 0 and not any(a <= t < b for a, b in self.hidden):
            start, end, text = self.phrases[k]
            nxt = self.phrases[k + 1][0] if k + 1 < len(self.phrases) else end + 0.5
            if t < min(nxt, end + 0.5):
                c = self.caption
                ui.caption(canvas, text, WIDTH / 2, HEIGHT * c["y"], c["size"], c["color"], c["outline"])
        fade = (self.duration - t) / FADE_OUT
        if fade < 1:
            canvas.drawRect(skia.Rect.MakeWH(WIDTH, HEIGHT), skia.Paint(Color=skia.Color4f(0, 0, 0, 1 - max(fade, 0)).toColor()))


def _resolve(shot: dict, words, shot_start: float, root: Path) -> dict:
    """Copy a shot with element cue words turned into shot-local seconds."""
    shot = {**shot, "elements": [dict(e) for e in shot.get("elements", [])]}
    for e in shot["elements"]:
        if e.get("type") not in ELEMENT_TYPES:
            raise ValueError(f"Unknown element type {e.get('type')!r}; choose one of: {', '.join(ELEMENT_TYPES)}")
        local = lambda w: cue_time(words, w, shot_start) - shot_start
        e["_start"] = local(e["at"]) if e.get("at") else e.get("delay", 0.0)
        if e.get("until"):
            e["_end"] = cue_time(words, e["until"], shot_start + e["_start"] + 1e-3) - shot_start
        if e.get("to") and e["type"] not in ("arrow", "zap"):
            e["_move_start"] = local(e["move_at"]) if e.get("move_at") else e["_start"]
        if e.get("curl_at"):
            e["_curl_start"] = local(e["curl_at"])
        if e["type"] == "image":
            e["_image"] = skia.Image.open(str(root / e["path"]))
        if e["type"] == "crowd":
            e["_members"] = [dict(m, _start=e["_start"], **({"_end": e["_end"]} if "_end" in e else {}))
                             for m in crowd_members(e)]
    return shot


def build(spec: dict, root: Path, tts=speak, music: bool = True):
    """Return (timeline, stereo samples) for an explainer spec. `root` resolves image paths."""
    voice, rate, pitch = spec.get("voice", "en-US-GuyNeural"), spec.get("rate", "+10%"), spec.get("pitch", "+0Hz")
    gap = spec.get("gap", 0.15)
    caption = {**style.CAPTION, **spec.get("caption", {})}
    views, phrases, hidden, clips, t = [], [], [], [], 0.0
    for n, scene in enumerate(spec["scenes"]):
        speech = tts(plain_text(scene["text"]), voice, rate, pitch)
        duration = speech.duration + gap + scene.get("hold", 0.0)
        if n == len(spec["scenes"]) - 1:
            duration += spec.get("tail", 1.0)
        if scene.get("captions", True) is False:
            hidden.append((t, t + duration))
        else:
            phrases += ui.phrases([[t + s, t + e, w] for s, e, w in speech.words], caption["max_words"])
        clips.append((t, speech.samples))
        shots = scene.get("shots") or [scene]
        cuts = shot_starts(shots, speech.words, 0.0)
        for k, (shot, start) in enumerate(cuts):
            end = cuts[k + 1][1] if k + 1 < len(cuts) else duration
            views.append(FlatShotView(_resolve(shot, speech.words, start, root), end - start))
        t += duration
    timeline = ExplainerTimeline(views, phrases, hidden, caption)

    total = int((timeline.duration + 0.5) * RATE)
    voice_track = np.zeros((total, 2))
    for start, samples in clips:
        i = int(start * RATE)
        voice_track[i:i + len(samples)] += samples[: total - i]
    pad = ambient_pad(total / RATE, timeline.transition_times())[:total] if music and spec.get("music", True) else None
    return timeline, mix.normalize(mix.mix(voice_track, pad, spec.get("music_under_db", mix.MUSIC_UNDER_VOICE_DB)))
