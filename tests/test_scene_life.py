import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import scene_life  # noqa: E402


def write_video(path, frames, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                          "-r", "12", "-i", "-", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def test_counts_independent_movers_and_ignores_still_camera(tmp_path):
    w, h = 640, 360
    frames = []
    for i in range(60):
        f = np.full((h, w, 3), (90, 40, 30), np.uint8)
        for k, (x, y, vx) in enumerate([(60, 60, 4), (300, 200, -3), (500, 100, 2)]):
            cx = x + vx * i
            cv2.rectangle(f, (cx, y), (cx + 50, y + 50), (40 + 60 * k, 200, 255 - 70 * k), -1)
        frames.append(f)
    write_video(tmp_path / "m.mp4", frames, w, h)
    m = scene_life.motion(str(tmp_path / "m.mp4"), 0, 5)
    assert m["moving_parts"] >= 3
    assert m["windows_with_3plus_parts"] == 1.0
    assert m["camera_moving_windows"] == 0.0


def test_colour_ramp_counts_tones_and_hue_shift():
    img = np.full((200, 300, 3), (120, 90, 20), np.uint8)
    for i, c in enumerate([(60, 20, 150), (40, 50, 220), (60, 130, 250), (150, 200, 255)]):
        img[40:160, 40 + 50 * i:90 + 50 * i] = c
    r = scene_life.colour_frame(img)
    assert r["tones_per_family"] >= 1.5
    assert r["shadow_light_hue_shift_deg"] > 10
    assert r["accent_vs_background_hue_deg"] > 90
