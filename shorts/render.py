"""Frame loop: composes views with zoom cross-fades and streams frames to ffmpeg."""

import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import skia

from .draw import HEIGHT, WIDTH, ease, paint, text


@dataclass
class RenderContext:
    scale: float
    phys_width: int
    phys_height: int
    fps: int


class View:
    """One section of a video. Subclasses implement draw(canvas, t) with t in seconds since the view started."""

    duration: float = 5.0

    def setup(self, ctx: RenderContext):
        self.ctx = ctx

    def draw(self, canvas, t: float):
        raise NotImplementedError


class Timeline:
    def __init__(self, views: list[View], transition: float = 0.8, watermark: str | None = None):
        self.views = views
        self.transition = transition
        self.watermark = watermark
        self.starts = np.cumsum([0] + [v.duration for v in views[:-1]])
        self.duration = float(sum(v.duration for v in views))

    def transition_times(self) -> list[float]:
        return [float(s) for s in self.starts[1:]]

    def setup(self, ctx: RenderContext):
        for v in self.views:
            v.setup(ctx)

    def draw(self, canvas, t: float):
        canvas.clear(skia.ColorBLACK)
        i = int(np.searchsorted(self.starts, t, side="right") - 1)
        view, local = self.views[i], t - self.starts[i]
        remaining = view.duration - local
        half = self.transition / 2
        if i + 1 < len(self.views) and remaining < half and not getattr(self.views[i + 1], "hard_cut", False):
            p = ease((half - remaining) / self.transition)
            self._crossfade(canvas, view, local, self.views[i + 1], 0.0, p)
        elif i > 0 and local < half and not getattr(view, "hard_cut", False):
            p = ease((half + local) / self.transition)
            previous = self.views[i - 1]
            self._crossfade(canvas, previous, previous.duration, view, local, p)
        else:
            view.draw(canvas, local)
        if self.watermark:
            text(canvas, self.watermark, WIDTH / 2, HEIGHT - 150, 30, "#ffffff", "medium", 0.55, "center")
        fade = min(ease(t / 0.5), ease((self.duration - t) / 0.8))
        if fade < 1:
            canvas.drawRect(skia.Rect.MakeWH(WIDTH, HEIGHT), paint("#000000", 1 - fade))

    def _crossfade(self, canvas, outgoing, outgoing_time, incoming, incoming_time, progress):
        incoming_alpha = round(255 * progress)
        self._layer(canvas, outgoing, outgoing_time, 255 - incoming_alpha, 1 + 1.6 * progress)
        self._layer(canvas, incoming, incoming_time, incoming_alpha, 0.55 + 0.45 * progress)

    @staticmethod
    def _layer(canvas, view, local, alpha, zoom):
        if alpha == 0:
            return
        canvas.saveLayer(None, skia.Paint(Alpha=alpha, BlendMode=skia.BlendMode.kPlus))
        canvas.translate(WIDTH / 2, HEIGHT / 2)
        canvas.scale(zoom, zoom)
        canvas.translate(-WIDTH / 2, -HEIGHT / 2)
        view.draw(canvas, local)
        canvas.restore()


def render(timeline: Timeline, output: str, fps: int = 30, scale: float = 1.0, audio: str | None = None,
           audio_is_music: bool = False, still: float | None = None) -> Path:
    """Render the timeline to an MP4 (or a single PNG frame when `still` is a time in seconds)."""
    pw, ph = int(round(WIDTH * scale)) // 2 * 2, int(round(HEIGHT * scale)) // 2 * 2
    ctx = RenderContext(scale=pw / WIDTH, phys_width=pw, phys_height=ph, fps=fps)
    timeline.setup(ctx)

    pixels = np.zeros((ph, pw, 4), dtype=np.uint8)
    surface = skia.Surface(pixels, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    canvas = surface.getCanvas()

    def frame(t):
        canvas.save()
        canvas.scale(ctx.scale, ctx.scale)
        timeline.draw(canvas, t)
        canvas.restore()
        surface.flushAndSubmit() if hasattr(surface, "flushAndSubmit") else None

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if still is not None:
        frame(still)
        surface.makeImageSnapshot().save(str(out), skia.kPNG)
        return out

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{pw}x{ph}",
           "-r", str(fps), "-i", "-"]
    if audio:
        if audio_is_music:
            cmd += ["-stream_loop", "-1"]
        cmd += ["-i", audio]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(fps)]
    if audio:
        fade_start = max(0.0, timeline.duration - 1.5)
        cmd += ["-c:a", "aac", "-b:a", "192k", "-af", f"afade=t=out:st={fade_start:.2f}:d=1.5",
                "-t", f"{timeline.duration:.3f}", "-map", "0:v", "-map", "1:a"]
    partial = out.resolve().with_name(f".{out.stem}.{uuid.uuid4().hex}.partial{out.suffix}")
    cmd += ["-movflags", "+faststart", str(partial)]

    total = int(round(timeline.duration * fps))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    start = time.monotonic()
    try:
        for n in range(total):
            frame(n / fps)
            proc.stdin.write(pixels.tobytes())
            if n % fps == 0 or n == total - 1:
                elapsed = time.monotonic() - start
                eta = elapsed / (n + 1) * (total - n - 1)
                print(f"\r  rendering frame {n + 1}/{total}  (~{int(eta)}s left)   ", end="", flush=True)
    except BaseException:
        proc.stdin.close()
        proc.wait()
        partial.unlink(missing_ok=True)
        raise
    proc.stdin.close()
    code = proc.wait()
    print()
    if code != 0:
        partial.unlink(missing_ok=True)
        sys.exit(f"ffmpeg failed with exit code {code}")
    partial.replace(out)
    return out
