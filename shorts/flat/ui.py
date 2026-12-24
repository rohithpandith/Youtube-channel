"""On-screen text for the flat explainer style: title card, phrase captions, pill labels, tags and counters.

Caption geometry is measured from 10 reference Shorts: centred at 73% of the height, letters about 2% of the
height tall, white with a thin dark outline, 2-3 words per phrase (median 34% of the frame width)."""

import re

import skia

from ..draw import WIDTH, argb, clamp01, paint
from . import motion
from .shapes import darker, lighter, round_font


def _string(canvas, s, x, y, f, fill, stroke=None, stroke_w=0.0, shadow=0.0):
    w = f.measureText(s)
    x -= w / 2
    if shadow:
        canvas.drawString(s, x, y + shadow, f, paint("#000000", 0.35, blur=shadow))
    if stroke:
        p = skia.Paint(AntiAlias=True, Color=argb(stroke), Style=skia.Paint.kStroke_Style, StrokeWidth=stroke_w,
                       StrokeJoin=skia.Paint.kRound_Join)
        canvas.drawString(s, x, y, f, p)
    canvas.drawString(s, x, y, f, paint(fill))
    return w


def title_card(canvas, lines: list[str], x: float, y: float, size: float = 120, color: str = "#ffffff",
               outline: str = "#5b1fd1", t: float = 0.0, start: float = 0.0):
    """Big rounded title with a thick coloured outline and soft shadow, popping in line by line (the opening card).
    The size shrinks so the widest line fits in 88% of the frame width."""
    widest = max(round_font(size, 900).measureText(line) + size * 0.24 for line in lines)
    size *= min(1.0, WIDTH * 0.88 / widest)
    for i, line in enumerate(lines):
        s = motion.pop(t, start + 0.08 * i, 0.4)
        if s <= 0:
            continue
        canvas.save()
        canvas.translate(x, y + i * size * 1.02)
        canvas.scale(s, s)
        _string(canvas, line, 0, size * 0.36, round_font(size, 900), color, outline, size * 0.24, size * 0.08)
        canvas.restore()


def sticker(canvas, rr, color: str, size: float):
    """Label body lit from the top-left: hard down-right ink drop, top gloss, bottom shade and a faint die-cut rim."""
    k = size * 0.09
    canvas.drawRRect(rr.makeOffset(k, k * 1.4), paint(darker(color, 0.55)))
    canvas.drawRRect(rr, paint(color))
    canvas.save()
    canvas.clipRRect(rr, doAntiAlias=True)
    b = rr.rect()
    canvas.drawRRect(rr.makeOffset(0, -b.height() * 0.07), paint(darker(color, 0.18)))
    canvas.drawRRect(rr.makeOffset(0, b.height() * 0.07), paint(color))
    gloss = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(b.left() + b.height() * 0.3, b.top() + b.height() * 0.1,
                                                     b.width() - b.height() * 0.6, b.height() * 0.12),
                                  b.height() * 0.06, b.height() * 0.06)
    canvas.drawRRect(gloss, paint(lighter(color, 0.55), 0.55))
    canvas.restore()
    rim = skia.RRect(rr)
    rim.inset(k * 0.4, k * 0.4)
    canvas.drawRRect(rim, paint("#ffffff", 0.16, stroke=k * 0.35))


def pill(canvas, text: str, x: float, y: float, color: str = "#e0245e", size: float = 48, t: float = 1e9,
         start: float = 0.0, text_color: str = "#ffffff", sub: str | None = None, sub_color: str | None = None):
    """Rounded, filled label (e.g. 'Blood Circulation'); optional smaller line underneath."""
    s = motion.pop(t, start, 0.35)
    if s <= 0:
        return
    f = round_font(size, 800)
    w, h = f.measureText(text) + size * 1.2, size * 1.7
    canvas.save()
    canvas.translate(x, y)
    canvas.scale(s, s)
    rr = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-w / 2, -h / 2, w, h), h / 2, h / 2)
    sticker(canvas, rr, color, size)
    _string(canvas, text, 0, size * 0.36, f, text_color)
    if sub:
        _string(canvas, sub, 0, h / 2 + size * 1.0, round_font(size * 0.75, 800), sub_color or color)
    canvas.restore()


def tag(canvas, text: str, x: float, y: float, color: str = "#f39a1e", size: float = 34, t: float = 1e9, start: float = 0.0):
    """Small square-cornered label pinned to a part of a diagram (e.g. 'Lungs')."""
    s = motion.pop(t, start, 0.3)
    if s <= 0:
        return
    f = round_font(size, 800)
    w, h = f.measureText(text) + size * 0.8, size * 1.45
    canvas.save()
    canvas.translate(x, y)
    canvas.scale(s, s)
    sticker(canvas, skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-w / 2, -h / 2, w, h), size * 0.2, size * 0.2), color, size)
    _string(canvas, text, 0, size * 0.36, f, "#ffffff")
    canvas.restore()


def counter(canvas, x, y, value: float, t: float, start: float = 0.0, duration: float = 1.2, fmt: str = "{:,.0f}",
            size: float = 96, color: str = "#ffffff", outline: str = "#1b1235", start_value: float = 0.0):
    """Number that counts from `start_value` to `value` with an ease-out, then holds."""
    if t < start:
        return
    v = start_value + (value - start_value) * motion.out_back(clamp01((t - start) / duration), 0.0)
    _string(canvas, fmt.format(v), x, y + size * 0.36, round_font(size, 900), color, outline, size * 0.14)


def bar(canvas, x, y, w, h, value: float, color: str, t: float, start: float = 0.0, duration: float = 0.8,
        track: str = "#ffffff"):
    """Horizontal progress bar (left edge x) filling to `value` (0..1)."""
    rr = lambda width: skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y - h / 2, width, h), h / 2, h / 2)
    canvas.drawRRect(rr(w), paint(track, 0.25))
    p = motion.in_out(clamp01((t - start) / duration)) * clamp01(value)
    if p > 0:
        canvas.drawRRect(rr(max(h, w * p)), paint(color))


# ---------------------------------------------------------------- captions

SENTENCE_END = re.compile(r"[.!?,;:]$")


def phrases(words, max_words: int = 3, max_gap: float = 0.35) -> list[tuple[float, float, str]]:
    """Group timed words [start, end, text, ...] into short caption phrases.
    A phrase ends after `max_words` words, at punctuation, or before a pause longer than `max_gap`."""
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if (len(cur) >= max_words or SENTENCE_END.search(w[2]) or nxt is None or nxt[0] - w[1] > max_gap):
            out.append((cur[0][0], cur[-1][1], " ".join(x[2] for x in cur)))
            cur = []
    return out


def caption(canvas, text: str, x: float, y: float, size: float = 48, color: str = "#ffffff", outline: str = "#1b1235"):
    _string(canvas, text, x, y + size * 0.36, round_font(size, 800), color, outline, size * 0.2)


def readout(canvas, lines: list[str], x: float, y: float, color: str = "#9fe8ff", size: float = 30, t: float = 1e9,
            speed: float = 28.0):
    """Thin HUD readout (instrument data in a corner): a bracket line, then each line types on at `speed` chars/s."""
    f = round_font(size, 700)
    shown = t * speed
    p = skia.Paint(AntiAlias=True, Color=argb(color, 0.8), Style=skia.Paint.kStroke_Style, StrokeWidth=max(2.0, size * 0.08))
    canvas.drawLine(x - size * 0.5, y - size * 0.4, x - size * 0.5, y + size * 1.4 * len(lines) - size * 0.6, p)
    for i, line in enumerate(lines):
        n = int(min(len(line), max(0.0, shown)))
        shown -= len(line) + 4
        if n:
            canvas.drawString(line[:n], x, y + i * size * 1.4 + size * 0.36, f, paint(color, 0.9))
