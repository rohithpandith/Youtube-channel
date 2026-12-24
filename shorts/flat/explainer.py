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
from ..draw import hex_rgb
from . import mix, motion, refkit, sfx, shapes, style, transitions, ui

FADE_OUT = 0.6
ACTIONS = ("pulse", "shake", "jump", "wobble", "flash", "spin")
ACTION_LENGTH = {"pulse": 0.5, "shake": 0.5, "jump": 0.55, "wobble": 0.7, "flash": 0.6, "spin": 0.8}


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


def _hex(c) -> str:
    r, g, b = hex_rgb(c) if isinstance(c, str) else c
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(v * 255))) for v in (r, g, b))


def beat_state(e: dict, t: float, size: float):
    """Apply an element's word-cued `beats` at time t: returns (element with colour/mood swapped, effects dict).

    Lasting changes (`color`, `mood`, `scale`, `alpha`, `glow`) ease in over `fade` s and hold until a later beat
    changes them; `do` actions (pulse, shake, jump, wobble, flash, spin) play once over `duration` s."""
    fx = {"scale": 1.0, "dx": 0.0, "dy": 0.0, "rotate": 0.0, "alpha": 1.0, "glow": None, "glow_k": 0.0, "flash": 0.0}
    color, scale, alpha = e.get("color"), 1.0, 1.0
    mood = e.get("face") if e["type"] in ("ball", "blob") else e.get("mood")
    for b in e["_beats"]:
        dt = t - b["_t"]
        if dt < 0:
            break
        p = motion.in_out(dt / max(b.get("fade", 0.4), 1e-3))
        if "color" in b:
            new = style.color(b["color"])
            color = _hex(shapes.mix(style.color(color), new, p)) if color and p < 1 else new
        if "mood" in b:
            mood = "sleep" if dt < 0.1 and b["mood"] not in ("sleep", "dead") else b["mood"]  # a blink hides the swap
        if "scale" in b:
            scale += (b["scale"] - scale) * p
        if "alpha" in b:
            alpha += (b["alpha"] - alpha) * p
        if "glow" in b:
            if b["glow"]:
                new = style.color(b["glow"])
                lit = fx["glow"] and fx["glow_k"] > 0.01
                fx["glow"] = _hex(shapes.mix(style.color(fx["glow"]), new, p)) if lit and p < 1 else new
                fx["glow_k"] += (b.get("strength", 0.6) - fx["glow_k"]) * p
            else:
                fx["glow_k"] *= 1 - p
        act = b.get("do")
        if act:
            d = max(b.get("duration", ACTION_LENGTH[act]), 1e-3)
            q = dt / d
            if q < 1:
                if act == "pulse":
                    fx["scale"] *= 1 + b.get("amount", 0.12) * abs(math.sin(math.pi * q * b.get("repeat", 1)))
                elif act == "shake":
                    fx["dx"] += size * b.get("amount", 0.04) * math.sin(2 * math.pi * 7 * dt) * (1 - q)
                elif act == "jump":
                    fx["dy"] -= size * b.get("amount", 0.3) * 4 * q * (1 - q)
                elif act == "wobble":
                    fx["rotate"] += b.get("amount", 9) * math.sin(2 * math.pi * 3 * dt) * (1 - q)
                elif act == "flash":
                    fx["flash"] = max(fx["flash"], b.get("amount", 1.0) * (1 - q) ** 2 * min(1.0, dt / 0.06))
                    fx["flash_color"] = style.color(b.get("flash_color"), "#ffffff")
                elif act == "spin":
                    fx["rotate"] += b.get("amount", 360) * motion.in_out(q)
            elif act == "spin":  # a partial turn holds its final angle
                fx["rotate"] += b.get("amount", 360)
    if fx["flash"] and color:
        color = _hex(shapes.mix(style.color(color), fx["flash_color"], min(1.0, 0.55 * fx["flash"])))
    fx["scale"] *= scale
    fx["alpha"] = alpha
    out = dict(e, _beats=())
    if color:
        out["color"] = color
    if mood:
        out["face" if e["type"] in ("ball", "blob") else "mood"] = mood
    return out, fx


def light_level(e: dict, t: float) -> float:
    """Brightness of an element's light hits (`lit`): each snaps up over `rise` s, then decays toward `hold`
    with time constant `decay` (measured lightning hit: up in ~0.6 s, then lingers for seconds)."""
    k = 0.0
    for h in e.get("lit") or ():
        dt = t - h["_t"]
        if dt < 0:
            continue
        rise, top, hold = max(h.get("rise", 0.1), 1e-3), h.get("strength", 1.0), h.get("hold", 0.0)
        k += top * dt / rise if dt < rise else hold + (top - hold) * math.exp(-(dt - rise) / max(h.get("decay", 0.8), 1e-3))
    return k


def draw_element(canvas, e: dict, t: float):
    """Draw one element at shot-local time t (its timing fields are already resolved to shot-local seconds)."""
    start, end, kind = e.get("_start", 0.0), e.get("_end"), e["type"]
    if t < start or (end is not None and t > end):
        return
    fx = None
    if e.get("_beats") and kind != "crowd":
        e, fx = beat_state(e, t, e.get("size", 0.2) * WIDTH)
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
    popped = kind not in ("flash", "shafts", "bolt", "readout", "glow_pool", "puff_mass", "puff_band", "vortex") and kind in PROPS + ("character", "ball", "blob", "box", "arrow", "image") and e.get("pop", cued)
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
    if fx and fx["alpha"] < 1:
        canvas.saveLayerAlpha(None, int(255 * max(0.0, fx["alpha"])))
    canvas.save()
    canvas.translate(x, y)
    canvas.scale(s, s)
    if fx:
        canvas.translate(fx["dx"], fx["dy"])
        canvas.scale(fx["scale"], fx["scale"])
        canvas.rotate(fx["rotate"])
        if fx["glow_k"] > 0.01:
            shapes.halo(canvas, 0, 0, size * 0.45, fx["glow"], fx["glow_k"], 2.0)
        if fx["flash"] > 0.01:
            shapes.halo(canvas, 0, 0, size * 0.45, fx["flash_color"], 0.7 * fx["flash"], 1.8)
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
                         tuple(e.get("look", (0, 0))), style.color(e["hat"]) if e.get("hat") else None)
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
        p = motion.in_out((t - e.get("_curl_start", start)) / max(e.get("curl_duration", 0.8), 1e-3))
        shapes.tardigrade(canvas, 0, 0, size, tint("#f4a886"), t, a + (b - a) * p, e.get("mood", "happy"), e.get("seed", 0),
                          style.color(e.get("rim")) if e.get("rim") else None,
                          style.color(e.get("legs")) if e.get("legs") else None, e.get("stride", 1.3))
    elif kind == "jellyfish":
        a, b = e.get("curl", (0.0, 0.0)) if isinstance(e.get("curl"), (list, tuple)) else (e.get("curl", 0.0),) * 2
        p = motion.in_out((t - e.get("_curl_start", start)) / max(e.get("curl_duration", 0.8), 1e-3))
        shapes.jellyfish(canvas, 0, 0, size, tint("#9fd8ff"), t, a + (b - a) * p, e.get("mood", "happy"), e.get("seed", 0),
                         style.color(e.get("rim")) if e.get("rim") else None, style.color(e.get("core"), "#ff3d5a"),
                         e.get("pulse", 0.8))
    elif kind == "fish":
        shapes.fish(canvas, 0, 0, size, tint("#ff8a3d"), t, e.get("mood", "happy"), e.get("seed", 0),
                    style.color(e.get("rim")) if e.get("rim") else None, e.get("mouth", 0.0))
    elif kind == "polyp":
        a, b = e.get("buds", (0.0, 0.0)) if isinstance(e.get("buds"), (list, tuple)) else (e.get("buds", 0.0),) * 2
        p = motion.in_out((t - e.get("_buds_start", start)) / max(e.get("buds_duration", 1.5), 1e-3))
        shapes.polyp(canvas, 0, 0, size, tint("#ff8fa3"), t, e.get("seed", 0), e.get("count", 3), a + (b - a) * p,
                     style.color(e.get("bud_color"), "#9fd8ff"))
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
        shapes.ruler(canvas, 0, 0, size, tint("#ffd23f"), t, e.get("label", "1 mm"))
    elif kind == "snowflake":
        shapes.snowflake(canvas, 0, 0, size, tint("#e8f7ff"), t)
    elif kind == "satellite":
        shapes.satellite(canvas, 0, 0, size, tint("#d9dde8"), t)
    elif kind == "lander":
        shapes.lander(canvas, 0, 0, size, tint("#c9ced9"), t)
    elif kind == "moss":
        shapes.moss(canvas, 0, 0, size, tint("#4caf50"), t, e.get("seed", 0))
    elif kind == "astronaut":
        shapes.astronaut(canvas, 0, 0, size, tint("#5f8f86"), t, e.get("mood", "neutral"), e.get("seed", 0),
                         tuple(e.get("look", (0, 0))), e.get("back", False), light_level(e, t),
                         style.color(e.get("light_color"), "#e8fbff"), style.color(e.get("skin"), "#c9785a"),
                         style.color(e.get("visor"), "#fff6c8"), style.color(e.get("rim")) if e.get("rim") else None)
    elif kind == "bolt":
        tx, ty = _xy(e, "to")
        p0 = e.get("grown", 0.0)  # share already drawn when the shot opens
        p = p0 + (1 - p0) * min(1.0, max(0.0, (t - start) / max(e.get("grow", 0.25), 1e-3)) ** e.get("ease", 1.0))
        k = light_level(e, t) if e.get("lit") else 0.0
        fade = 1.0
        if e.get("life") is not None:  # a strike that dies away `life` s after it lands
            fade = 1 - min(1.0, max(0.0, (t - start - e.get("grow", 0.25) - e["life"]) / 0.35))
        if fade > 0:
            canvas.saveLayerAlpha(None, int(255 * fade))
            if e.get("style") == "ribbon":  # thick angular ribbon (long-form look); `path` pins the kinks
                pts = ([((px * WIDTH - x) / s, (py * HEIGHT - y) / s) for px, py in e["path"]] if e.get("path") else
                       shapes.zigzag(0, 0, (tx - x) / s, (ty - y) / s, e.get("seed", 0), e.get("turns", 6), e.get("swing", 0.35)))
                shapes.ribbon_bolt(canvas, pts, p, e.get("width", 24) * WIDTH / 1080 * (1 + 0.5 * k), t, e.get("seed", 0),
                                   style.color(e.get("halo"), "#53fff0"), tint("#ffffff"), style.color(e.get("edge"), "#bffcff"),
                                   1.0 + k, e.get("sparks", True))
            else:
                shapes.bolt(canvas, 0, 0, (tx - x) / s, (ty - y) / s, tint("#e8fbff"), e.get("width", 14) * (1 + k), p, t,
                            e.get("seed", 0), e.get("branches", 4), style.color(e.get("halo"), "#2ee6c0"), e.get("flicker", 0.25))
            canvas.restore()
    elif kind == "storm_clouds":
        k = light_level(e, t) if e.get("lit") else 0.0
        glow = e.get("glow") or ("#e8fbff" if k > 0 else None)
        shapes.storm_clouds(canvas, 0, 0, size, tint("#340c73"), t, e.get("seed", 0), e.get("count", 14),
                            style.color(e.get("rim"), "#5f33c4"), style.color(glow) if glow else None,
                            e.get("aspect", 0.45), (0.35 if e.get("glow") else 0.0) + 0.6 * k)
    elif kind == "burst":
        shapes.burst(canvas, 0, 0, size, tint("#b9a3ff"), t - start, style.color(e.get("core"), "#ffffff"),
                     e.get("rings", 3), e.get("pulse", 1.4), e.get("tilt", 0.45))
    elif kind == "glider":
        shapes.glider(canvas, 0, 0, size, tint("#3b6fd6"), t, e.get("seed", 0))
    elif kind == "shafts":
        canvas.translate(-x, -y)
        shapes.light_shafts(canvas, WIDTH, HEIGHT, t, tint("#7d5cff"), e.get("count", 5), e.get("seed", 0), e.get("strength", 0.18))
    elif kind == "flash":
        k = light_level({**e, "lit": e.get("lit") or [{"_t": start, "strength": e.get("strength", 0.9),
                                                       "rise": e.get("rise", 0.08), "decay": e.get("decay", 0.5)}]}, t)
        canvas.drawPaint(shapes.paint(tint("#ffffff"), min(1.0, k)))
    elif kind == "readout":
        ui.readout(canvas, e.get("lines", []), 0, 0, tint("#9fe8ff"), e.get("text_size", 30), t - start)
    elif kind == "glow_pool":
        k = light_level(e, t) if e.get("lit") else 0.0
        shapes.glow_pool(canvas, 0, 0, size / 2, tint("#eb02cf"), min(1.0, e.get("strength", 0.9) + k),
                         e.get("grain", 0.35), t)
    elif kind == "puff_mass":
        p = 1.0
        if e.get("grow"):
            p = motion.in_out((t - start) / e["grow"])
        k = light_level(e, t) if e.get("lit") else 0.0
        shapes.puff_mass(canvas, 0, 0, size, tint("#1a0d2a"), t, e.get("seed", 0), e.get("shape", "tower"),
                         e.get("count", 70), style.color(e.get("rim"), "#5f33c4") if e.get("rim", True) else None,
                         tuple(e.get("light", (-0.6, -0.8))), p, e.get("puff", 0.06),
                         style.color(e.get("glow"), "#9fd8ff"), 0.55 * k)
    elif kind == "puff_band":
        tx, ty = _xy(e, "to")
        shapes.puff_band(canvas, 0, 0, tx - x, ty - y, size, tint("#2a0d52"), style.color(e.get("inner"), "#3d1a78"),
                         style.color(e["dots"] if isinstance(e.get("dots"), str) else None, "#6b3fd0") if e.get("dots", True) else None, t, e.get("seed", 0),
                         e.get("side", 1), e.get("count", 60))
    elif kind == "vortex":
        shapes.vortex(canvas, 0, 0, size, tint("#7e4cf0"), t, style.color(e.get("core"), "#ffffff"),
                      style.color(e.get("rim"), "#14003b"), e.get("spin", 0.35), e.get("tilt", 0.72), e.get("rings", 7))
    elif kind == "person":
        shapes.person(canvas, 0, 0, size, tint("#3d4a7a"), t, e.get("mood", "happy"), e.get("seed", 0),
                      style.color(e.get("skin"), "#f2b48a"), style.color(e.get("hair"), "#2a1a2e"), e.get("hair_style", "short"),
                      style.color(e.get("pants"), "#2a2340"), style.color(e["hat"]) if e.get("hat") else None,
                      e.get("glasses", False), e.get("mustache", False), e.get("walk", 0.0), e.get("arm", "down"),
                      tuple(e.get("look", (0, 0))), style.color(e.get("rim")) if e.get("rim") else None,
                      style.color(e.get("shirt"), "#f4ead8"))
    elif kind == "dog":
        shapes.dog(canvas, 0, 0, size, tint("#e3a25a"), t, e.get("mood", "happy"), e.get("seed", 0), e.get("pose", "sit"),
                   e.get("wag", 1.0), tuple(e.get("look", (0.4, 0))), style.color(e.get("coat"), "#fff4e2"),
                   style.color(e.get("rim")) if e.get("rim") else None, e.get("stride", 1.4))
    elif kind == "train":
        shapes.train(canvas, 0, 0, size, tint("#7a2f2a"), t, e.get("seed", 0), e.get("cars", 2),
                     style.color(e.get("lights"), "#ffe7a3"), style.color(e.get("band"), "#f1dcb0"), e.get("light", 1.0))
    elif kind == "skyline":
        shapes.skyline(canvas, 0, 0, size, tint("#24183f"), t, e.get("seed", 0), e.get("count", 12),
                       style.color(e.get("windows"), "#ffd27a"), e.get("light", 0.6), e.get("height", 0.35))
    elif kind == "lamp":
        shapes.lamp(canvas, 0, 0, size, tint("#ffd27a"), t, style.color(e.get("post"), "#1d1433"),
                    min(1.0, e.get("strength", 0.6 if e.get("lit") else 1.0) + (light_level(e, t) if e.get("lit") else 0.0)))
    elif kind == "akita":
        coat = dict(refkit.AKITA, **{k: style.color(e[k]) for k in ("coat", "saddle", "pale") if e.get(k)})
        if e.get("color"):
            coat["coat"] = tint(coat["coat"])
        rim = style.color(e.get("rim")) if e.get("rim") else None
        if e.get("pose") == "lie":
            refkit.dog_lie(canvas, 0, 0, size, t, e.get("mood", "sleep"), coat, rim, e.get("seed", 0))
        else:
            refkit.dog(canvas, 0, 0, size, t, e.get("mood", "calm"), coat, rim, tuple(e.get("look", (0, 0))),
                       e.get("seed", 0), e.get("wag", 0.0))
    elif kind == "bust":
        refkit.bust(canvas, 0, 0, size, e.get("mood", "calm"), t, style.color(e.get("skin"), "#f2b48a"),
                    style.color(e.get("hair"), "#4a2414"), e.get("hair_style", "short"), tint("#1d6f9a"),
                    style.color(e.get("shirt"), "#ffffff"), tuple(e.get("look", (0, 0))), e.get("seed", 0),
                    e.get("turn", 0.0), style.color(e.get("rim")) if e.get("rim") else None, e.get("hand", False),
                    style.color(e.get("earring")) if e.get("earring") else None)
    elif kind == "station":
        k = light_level(e, t) if e.get("lit") else 0.0
        refkit.station(canvas, -size / 2, 0, size, t, tint("#e9d3a6"), style.color(e.get("timber"), "#5a3a3a"),
                       style.color(e.get("roof"), "#3c4a6e"), min(1.0, e.get("night", 0.0) + k),
                       style.color(e.get("glow"), "#ffcf7a"), e.get("clock", True))
    elif kind == "train_front":
        refkit.train_front(canvas, 0, 0, size, tint("#3b5fa8"), t, e.get("lights", 1.0))
    elif kind == "city_street":
        h = size * e.get("aspect", HEIGHT / WIDTH)
        canvas.translate(-size / 2, -h / 2)
        canvas.clipRect(skia.Rect.MakeWH(size, h))
        refkit.city_street(canvas, size, h, t, e.get("seed", 7), e.get("night", 1.0), e.get("cam_h", 95.0),
                           e.get("horizon", 0.24), drift=e.get("push", 0.0), lit=e.get("lit_windows", 0.05))
    elif kind == "image":
        img = e["_image"]
        h = size * img.height() / img.width()
        canvas.drawImageRect(img, skia.Rect.MakeXYWH(-size / 2, -h / 2, size, h),
                             skia.SamplingOptions(skia.CubicResampler.Mitchell()))
    else:
        raise ValueError(f"Unknown element type {kind!r}")
    canvas.restore()
    if fx and fx["alpha"] < 1:
        canvas.restore()
    if blur:
        canvas.restore()
    canvas.restore()


PROPS = ("astronaut", "bolt", "storm_clouds", "glow_pool", "puff_mass", "puff_band", "vortex", "burst", "glider", "shafts", "flash", "readout", "glow", "cells", "magnifier", "zap", "sparkles", "heat", "tardigrade", "drop", "sun", "snowflake", "satellite", "lander", "moss", "cloud", "landscape", "earth", "ruler",
         "leaf", "cracked_ground", "jellyfish", "polyp", "fish", "dog", "train", "skyline", "lamp", "person",
         "akita", "bust", "station", "train_front", "city_street")


def fixed(e: dict) -> bool:
    """Screen-fixed elements ignore the camera move (titles by default), so they never drift off-frame."""
    return e.get("fixed", e["type"] in ("title", "flash", "readout", "shafts"))


ELEMENT_TYPES = ("character", "ball", "blob", "box", "arrow", "title", "pill", "tag", "counter", "bar", "image", "lens", "focus",
                 "crowd") + PROPS


def crowd_members(e: dict) -> list[dict]:
    """Expand a `crowd` into `count` copies of its `of` element scattered over `area` [x0, y0, x1, y1], each with its
    own size, seed and drift, so several things move at once (measured: ~2-3 independent movers per 2.5 s)."""
    x0, y0, x1, y1 = e.get("area", (0.0, 0.3, 1.0, 0.8))
    base = {k: v for k, v in e.items() if k not in ("type", "of", "count", "area", "pos", "size", "drift", "spread", "sfx")}
    if "beats" in base:  # the crowd plays its beat sounds once, not once per member
        base["beats"] = [{k: v for k, v in b.items() if k != "sfx"} for b in base["beats"]]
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
        self.beats = motion.CameraBeats(shot.get("_camera_beats", ()))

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
            self.beats.apply(canvas, t, WIDTH, HEIGHT)
            shapes.stars(canvas, WIDTH, HEIGHT, t)
            canvas.restore()
        for e in shot.get("elements", []):
            canvas.save()
            if not fixed(e):
                depth = e.get("depth", 1.0)
                self.camera.apply(canvas, t, WIDTH, HEIGHT, depth)
                self.beats.apply(canvas, t, WIDTH, HEIGHT, depth)
            draw_element(canvas, e, t)
            canvas.restore()
        if shot.get("weather"):
            w = shot["weather"] if isinstance(shot["weather"], dict) else {"type": shot["weather"]}
            shapes.weather(canvas, WIDTH, HEIGHT, t, w.get("type", "rain"), w.get("count", 80),
                           style.color(w["color"]) if w.get("color") else None, w.get("seed", 0))
        if shot.get("particles"):
            shapes.particles(canvas, WIDTH, HEIGHT, t, int(shot["particles"]), style.color(shot.get("particle_color"), "#ffffff"))
        if shot.get("grain", 0):
            shapes.grain(canvas, WIDTH, HEIGHT, t, float(shot["grain"]))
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


def _sounds(spec, t: float, pan: float = 0.0) -> list[tuple]:
    """`sfx` field ("pop", {"sound": "pop", "gain": -3, "offset": 0.1, "pan": 0.4} or a list) -> timed events."""
    out = []
    for s in spec if isinstance(spec, list) else [spec] if spec else []:
        s = {"sound": s} if isinstance(s, str) else s
        sfx.check(s["sound"])
        out.append((t + s.get("offset", 0.0), s["sound"], s.get("gain", 0.0), s.get("pan", pan)))
    return out


def _cue(item: dict, local, default: float = 0.0) -> float:
    """Shot-local time of a beat/sound: its `at` word (if any) plus `delay` seconds."""
    return (local(item["at"]) if item.get("at") else default) + item.get("delay", 0.0)


def _resolve(shot: dict, words, shot_start: float, root: Path) -> dict:
    """Copy a shot with element cue words turned into shot-local seconds, and collect its sound effects."""
    shot = {**shot, "elements": [dict(e) for e in shot.get("elements", [])]}
    local = lambda w: cue_time(words, w, shot_start) - shot_start
    sounds = _sounds((shot.get("transition") or {}).get("sfx") if isinstance(shot.get("transition"), dict) else None, 0.0)
    for s in shot.get("sfx", []):
        sounds += _sounds({k: v for k, v in s.items() if k not in ("at", "delay")}, _cue(s, local))
    beats = []
    for b in shot.get("camera_beats", []):
        if "zoom" not in b and "shake" not in b and "offset" not in b:
            raise ValueError("A camera beat needs `zoom`, `offset` and/or `shake`")
        beats.append({**b, "_t": _cue(b, local)})
        if b.get("until"):  # a long move that lands exactly on a later word
            beats[-1]["duration"] = max(cue_time(words, b["until"], shot_start + beats[-1]["_t"] + 1e-3) - shot_start
                                        - beats[-1]["_t"], 1e-3)
        sounds += _sounds(b.get("sfx"), beats[-1]["_t"])
    shot["_camera_beats"] = sorted(beats, key=lambda b: b["_t"])
    for e in shot["elements"]:
        if e.get("type") not in ELEMENT_TYPES:
            raise ValueError(f"Unknown element type {e.get('type')!r}; choose one of: {', '.join(ELEMENT_TYPES)}")
        e["_start"] = _cue(e, local)
        if e.get("until"):
            e["_end"] = cue_time(words, e["until"], shot_start + e["_start"] + 1e-3) - shot_start
        if e.get("grow_until"):  # a bolt that reaches its end exactly on a word
            e["grow"] = max(cue_time(words, e["grow_until"], shot_start + e["_start"] + 1e-3) - shot_start - e["_start"], 1e-3)
        if e.get("lit"):
            e["lit"] = [{**h, "_t": _cue(h, local, e["_start"])} for h in e["lit"]]
            for h in e["lit"]:
                sounds += _sounds(h.get("sfx"), h["_t"])
        if e.get("to") and e["type"] not in ("arrow", "zap", "bolt", "puff_band"):
            e["_move_start"] = local(e["move_at"]) if e.get("move_at") else e["_start"]
        if e.get("curl_at"):
            e["_curl_start"] = local(e["curl_at"])
        if e.get("buds_at"):
            e["_buds_start"] = local(e["buds_at"])
        if e["type"] == "image":
            e["_image"] = skia.Image.open(str(root / e["path"]))
        pan = (e.get("pos", (0.5, 0.5))[0] - 0.5) * 0.8
        sounds += _sounds(e.get("sfx"), e["_start"], pan)
        if e.get("beats"):
            e["_beats"] = []
            for b in e["beats"]:
                if b.get("do") and b["do"] not in ACTIONS:
                    raise ValueError(f"Unknown beat action {b['do']!r}; choose one of: {', '.join(ACTIONS)}")
                e["_beats"].append({**b, "_t": _cue(b, local, e["_start"])})
                sounds += _sounds(b.get("sfx"), e["_beats"][-1]["_t"], pan)
            e["_beats"].sort(key=lambda b: b["_t"])
        if e["type"] == "crowd":
            members = _resolve({"elements": crowd_members(e)}, words, shot_start, root)
            e["_members"] = members["elements"]
            sounds += members["_sfx"]
    shot["_sfx"] = sounds
    return shot


def build(spec: dict, root: Path, tts=speak, music: bool = True):
    """Return (timeline, stereo samples) for an explainer spec. `root` resolves image paths."""
    voice, rate, pitch = spec.get("voice", "en-US-GuyNeural"), spec.get("rate", "+10%"), spec.get("pitch", "+0Hz")
    gap = spec.get("gap", 0.15)
    caption = {**style.CAPTION, **spec.get("caption", {})}
    views, phrases, hidden, clips, sounds, swells, ducks, t = [], [], [], [], [], [], [], 0.0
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
            resolved = _resolve(shot, speech.words, start, root)
            sounds += [(t + start + at, *rest) for at, *rest in resolved["_sfx"] if at < end - start]
            if isinstance(shot.get("transition"), dict) and shot["transition"].get("swell"):
                swells.append(t + start)
            local = lambda item: t + (cue_time(speech.words, item["at"], start) if item.get("at") else start) + item.get("delay", 0.0)
            swells += [local(w) for w in shot.get("swells", [])]
            ducks += [{**d, "_t": local(d)} for d in shot.get("duck", [])]
            views.append(FlatShotView(resolved, end - start))
        t += duration
    timeline = ExplainerTimeline(views, phrases, hidden, caption)

    total = int((timeline.duration + 0.5) * RATE)
    voice_track = np.zeros((total, 2))
    for start, samples in clips:
        i = int(start * RATE)
        voice_track[i:i + len(samples)] += samples[: total - i]
    pad = ambient_pad(total / RATE, swells)[:total] if music and spec.get("music", True) else None
    duck = mix.duck_envelope(ducks, len(pad)) if pad is not None and ducks else None
    effects = sfx.track(sounds, total) if sounds else None
    timeline.sounds = sorted(sounds)
    return timeline, mix.normalize(mix.mix(voice_track, pad, spec.get("music_under_db", mix.MUSIC_UNDER_VOICE_DB),
                                           effects, spec.get("sfx_under_db", mix.SFX_UNDER_VOICE_DB), duck))
