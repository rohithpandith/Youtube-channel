"""Burn bold top-safe-area captions onto the rendered frames and encode the silent H.264 MP4.

Usage: python captions.py FRAMES_DIR OUTPUT.mp4 [--ffmpeg PATH]
"""
import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS = 30
W, H = 1080, 1920
FONT = Path(__file__).resolve().parents[2] / "assets" / "fonts" / "Inter-Bold.ttf"
CYAN, AMBER, WHITE = (60, 220, 255), (255, 170, 60), (255, 255, 255)
TOP = 300  # below the Shorts top bar
# (start s, end s, headline, accent colour, small line)
CAPTIONS = [
    (0.15, 3.0, "ENERGY\nINSIDE YOU", CYAN, None),
    (3.0, 7.0, "TRILLIONS\nOF ATOMS", CYAN, None),
    (7.0, 12.0, "INVISIBLE\nFORCES", CYAN, None),
    (12.0, 15.0, "E = mc\u00b2", AMBER, None),
    (15.0, 22.0, "1.5 BILLION\nTONS OF TNT", AMBER, "THEORETICAL MASS-ENERGY OF 70 KG"),
    (22.0, 28.0, "ENERGY LOCKED\nIN MATTER", CYAN, None),
]


def caption_layer(text, accent, small, age):
    """RGBA overlay for one caption `age` seconds after it appears: punch in (scale 1.25 -> 1) with a glow."""
    pop = min(1.0, age / 0.22)
    scale = 1.25 - 0.25 * (1 - (1 - pop) ** 3)
    size = int(112 * scale)
    font = ImageFont.truetype(str(FONT), size)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    lines = text.split("\n")
    y = TOP
    boxes = []
    for i, line in enumerate(lines):
        w = d.textlength(line, font=font)
        boxes.append(((W - w) / 2, y, line, WHITE if i < len(lines) - 1 or len(lines) == 1 else accent))
        y += size * 1.06
    if len(lines) == 1:
        boxes[0] = boxes[0][:3] + (accent,)
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    for x, yy, line, col in boxes:
        g.text((x, yy), line, font=font, fill=col + (200,))
    glow = glow.filter(ImageFilter.GaussianBlur(18))
    for x, yy, line, col in boxes:
        d.text((x, yy), line, font=font, fill=col + (255,), stroke_width=3, stroke_fill=(5, 10, 20, 160))
    if small:
        f2 = ImageFont.truetype(str(FONT), 40)
        w = d.textlength(small, font=f2)
        d.text(((W - w) / 2, y + 22), small, font=f2, fill=CYAN + (235,), stroke_width=2, stroke_fill=(5, 10, 20, 160))
    out = Image.alpha_composite(glow, layer)
    alpha = int(255 * min(1.0, age / 0.08))
    if alpha < 255:
        out.putalpha(out.getchannel("A").point(lambda a: a * alpha // 255))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("output")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()
    frames = sorted(Path(a.frames).glob("*.png"))
    enc = subprocess.Popen([a.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
                            "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart", a.output],
                           stdin=subprocess.PIPE)
    cache = {}
    for path in frames:
        t = (int(path.stem) - 1) / FPS  # Blender names frames by number; frame 1 is t = 0
        img = Image.open(path).convert("RGBA").resize((W, H), Image.LANCZOS)
        for start, end, text, accent, small in CAPTIONS:
            if start <= t < end:
                age = t - start
                k = (text, round(min(age, 0.3), 3))
                if k not in cache:
                    cache[k] = caption_layer(text, accent, small, age)
                img = Image.alpha_composite(img, cache[k])
        enc.stdin.write(img.convert("RGB").tobytes())
    enc.stdin.close()
    enc.wait()
    print(f"Wrote {a.output} from {len(frames)} frames")


if __name__ == "__main__":
    main()
