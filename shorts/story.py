"""Narrated story Shorts: illustrated scenes with slow camera moves, a voice-over and word-by-word captions."""

import re
from pathlib import Path

import numpy as np
import skia

from .audio import RATE, ambient_pad
from .draw import HEIGHT, WIDTH, clamp01, ease_out, font
from .narration import Speech, speak
from .render import Timeline, View

# (zoom start, zoom end, (x, y) start, (x, y) end); x/y in -1..1 of the spare image margin.
MOVES = {
    "push_in": (1.04, 1.2, (0, 0), (0, -0.2)),
    "pull_out": (1.22, 1.04, (0, 0.2), (0, 0)),
    "pan_left": (1.14, 1.18, (0.8, 0), (-0.8, 0)),
    "pan_right": (1.14, 1.18, (-0.8, 0), (0.8, 0)),
    "rise": (1.16, 1.1, (0, 0.8), (0, -0.8)),
    "drift": (1.08, 1.16, (-0.4, 0.3), (0.4, -0.3)),
}
CYCLE = ["push_in", "pan_left", "pull_out", "pan_right", "rise", "drift"]
EMPHASIS = re.compile(r"\*([^*]+)\*")


def _norm(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower())


class ImageView(View):
    def __init__(self, path: Path, duration: float, move: str):
        if move not in MOVES:
            raise ValueError(f"Unknown move {move!r}; choose one of: {', '.join(MOVES)}")
        self.path, self.duration, self.move = path, duration, MOVES[move]

    def setup(self, ctx):
        super().setup(ctx)
        self.load()
        self.sampling = skia.SamplingOptions(skia.CubicResampler.Mitchell())
        vignette = skia.Paint(AntiAlias=True)
        vignette.setShader(skia.GradientShader.MakeRadial(
            skia.Point(WIDTH / 2, HEIGHT * 0.45), HEIGHT * 0.75,
            [skia.Color4f(0, 0, 0, 0).toColor(), skia.Color4f(0, 0, 0, 0.55).toColor()], [0.55, 1.0]))
        self.vignette = vignette

    def load(self):
        self.image = skia.Image.open(str(self.path))

    def frame(self, canvas, t, rect):
        canvas.drawImageRect(self.image, skia.Rect.MakeWH(self.image.width(), self.image.height()), rect, self.sampling)

    def draw(self, canvas, t):
        z0, z1, (x0, y0), (x1, y1) = self.move
        p = clamp01(t / self.duration)
        zoom = z0 + (z1 - z0) * p
        iw, ih = self.image.width(), self.image.height()
        s = max(WIDTH / iw, HEIGHT / ih) * zoom
        w, h = iw * s, ih * s
        sx, sy = (w - WIDTH) / 2, (h - HEIGHT) / 2
        cx = WIDTH / 2 - w / 2 - (x0 + (x1 - x0) * p) * sx
        cy = HEIGHT / 2 - h / 2 - (y0 + (y1 - y0) * p) * sy
        self.frame(canvas, t, skia.Rect.MakeXYWH(cx, cy, w, h))
        canvas.drawRect(skia.Rect.MakeWH(WIDTH, HEIGHT), self.vignette)


class ClipView(ImageView):
    """An animated scene clip, slowed down (with frame blending) to fill the narration, under a gentle camera move.
    If the clip is still too short it holds on its last frame."""

    MIN_SPEED = 0.6

    def __init__(self, path: Path, duration: float, move: str):
        super().__init__(path, duration, move)
        z0, z1, a, b = self.move
        self.move = (1 + (z0 - 1) / 2, 1 + (z1 - 1) / 2, a, b)  # the clip already moves; keep the camera subtle

    def load(self):
        import imageio_ffmpeg

        reader = imageio_ffmpeg.read_frames(str(self.path))
        meta = next(reader)
        w, h = meta["size"]
        self.fps = meta["fps"]
        self.frames = []
        for raw in reader:
            rgb = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            rgba = np.dstack([rgb, np.full((h, w), 255, np.uint8)])
            self.frames.append(skia.Image.fromarray(rgba, colorType=skia.kRGBA_8888_ColorType))
        if not self.frames:
            raise ValueError(f"No frames in {self.path}")
        self.image = self.frames[0]
        self.speed = max(self.MIN_SPEED, min(1.0, len(self.frames) / self.fps / max(self.duration, 1e-6)))

    def frame(self, canvas, t, rect):
        pos = min(max(t, 0.0) * self.speed * self.fps, len(self.frames) - 1)
        i = int(pos)
        src = skia.Rect.MakeWH(self.image.width(), self.image.height())
        canvas.drawImageRect(self.frames[i], src, rect, self.sampling)
        if pos > i and i + 1 < len(self.frames):
            blend = skia.Paint(Alphaf=pos - i)
            canvas.drawImageRect(self.frames[i + 1], src, rect, self.sampling, blend)


class StoryTimeline(Timeline):
    """Timeline that also pops each spoken word on screen as a big caption."""

    def __init__(self, views, words, transition, caption):
        super().__init__(views, transition=transition)
        self.words = words  # [start, end, text, emphasized]
        self.starts_w = [w[0] for w in words]
        self.caption = caption

    def draw(self, canvas, t):
        super().draw(canvas, t)
        i = int(np.searchsorted(self.starts_w, t, side="right")) - 1
        if i < 0:
            return
        start, end, word, emph = self.words[i]
        nxt = self.words[i + 1][0] if i + 1 < len(self.words) else end + 0.6
        if t > max(end + 0.35, min(nxt, end + 0.6)):
            return
        c = self.caption
        pop = 1 + 0.28 * (1 - ease_out(clamp01((t - start) / 0.12)))
        size = c["size"]
        f = font(size, "bold")
        while f.measureText(word) > WIDTH - 120 and size > 40:
            size -= 6
            f = font(size, "bold")
        x, y = WIDTH / 2, HEIGHT * c["y"]
        canvas.save()
        canvas.translate(x, y)
        canvas.scale(pop, pop)
        tw = f.measureText(word)
        shadow = skia.Paint(AntiAlias=True, Color=skia.Color4f(0, 0, 0, 0.6).toColor(),
                            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 10))
        canvas.drawString(word, -tw / 2 + 4, size * 0.36 + 8, f, shadow)
        stroke = skia.Paint(AntiAlias=True, Color=skia.ColorBLACK, Style=skia.Paint.kStroke_Style,
                            StrokeWidth=size * 0.16, StrokeJoin=skia.Paint.kRound_Join)
        canvas.drawString(word, -tw / 2, size * 0.36, f, stroke)
        fill = skia.Paint(AntiAlias=True, Color=skia.Color(*_rgb(c["emphasis_color"] if emph else c["color"])))
        canvas.drawString(word, -tw / 2, size * 0.36, f, fill)
        canvas.restore()


def _rgb(hex_color: str):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def plain_text(text: str) -> str:
    return EMPHASIS.sub(r"\1", text)


def build(story: dict, root: Path, tts=speak):
    """Return (timeline, stereo narration+music samples) for a story spec. `root` is the story folder."""
    voice = story.get("voice", "en-US-AndrewNeural")
    rate, pitch = story.get("rate", "+8%"), story.get("pitch", "+0Hz")
    gap, lead = story.get("gap", 0.25), story.get("lead", 0.3)
    views, words, clips, t = [], [], [], 0.0
    for n, scene in enumerate(story["scenes"]):
        speech: Speech = tts(plain_text(scene["text"]), voice, rate, pitch)
        emph = {_norm(w) for phrase in EMPHASIS.findall(scene["text"]) for w in phrase.split()}
        offset = lead if n == 0 else 0.0
        duration = offset + speech.duration + gap + scene.get("hold", 0.0)
        if n == len(story["scenes"]) - 1:
            duration += story.get("tail", 1.5)  # render() fades out the last 1.5 s; keep the final words before it
        for s, e, w in speech.words:
            words.append([t + offset + s, t + offset + e, w, any(_norm(x) in emph for x in w.split())])
        clips.append((t + offset, speech.samples))
        clip = root / scene.get("clip", Path(scene["image"]).with_suffix(".mp4"))
        view = ClipView if clip.exists() else ImageView
        views.append(view(clip if clip.exists() else root / scene["image"], duration,
                          scene.get("move", CYCLE[n % len(CYCLE)])))
        t += duration
    caption = {"size": 112, "y": 0.68, "color": "#ffffff", "emphasis_color": "#ffd23f", **story.get("caption", {})}
    timeline = StoryTimeline(views, words, story.get("transition", 0.3), caption)

    n = int((timeline.duration + 0.5) * RATE)
    voice_track = np.zeros((n, 2))
    for start, samples in clips:
        i = int(start * RATE)
        voice_track[i:i + len(samples)] += samples[: n - i]
    peak = np.max(np.abs(voice_track)) or 1.0
    mix = voice_track * (0.95 / peak)
    if story.get("music", True):
        pad = ambient_pad(n / RATE, timeline.transition_times())[:n]
        mix[: len(pad)] += pad * story.get("music_volume", 0.12)
    return timeline, np.clip(mix, -1, 1)
