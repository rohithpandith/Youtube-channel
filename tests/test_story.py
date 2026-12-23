import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from make_story import load_story  # noqa: E402
from shorts.audio import RATE  # noqa: E402
from shorts.narration import Speech  # noqa: E402
from shorts.render import render  # noqa: E402
from shorts.story import build, plain_text, shot_starts  # noqa: E402



def make_images(folder, *names):
    import skia

    for i, name in enumerate(names):
        pixels = np.zeros((300, 200, 4), np.uint8)
        pixels[..., i % 3] = np.linspace(60, 255, 300, dtype=np.uint8)[:, None]
        pixels[..., 3] = 255
        skia.Image.fromarray(pixels).save(str(folder / name), skia.kPNG)


def fake_tts(text, voice, rate, pitch):
    words = [[0.3 * i, 0.3 * i + 0.25, w.strip(",.")] for i, w in enumerate(text.split())]
    return Speech(np.zeros((int(0.3 * len(words) * RATE) + RATE // 2, 2)), words)


def test_story_builds(tmp_path):
    make_images(tmp_path, "s01.png", "s02.png", "s03.png")
    story_path = tmp_path / "story.json"
    story_path.write_text(json.dumps({"scenes": [
        {"text": "In *1965* an astronaut packed a secret snack for a very short trip.", "image": "s01.png"},
        {"text": "Nobody on the ground knew about it until the crew was already in orbit.", "image": "s02.png",
         "shots": [{"image": "s02.png"}, {"image": "s03.png", "at": "until"}]},
        {"text": "It became one of the strangest stories of the whole space race.", "image": "s03.png",
         "move": "pull_out"},
    ]}))
    story = load_story(str(story_path))
    timeline, samples = build(story, tmp_path, tts=fake_tts)
    assert 15 < timeline.duration < 180
    assert samples.shape[1] == 2 and len(samples) >= timeline.duration * RATE
    assert any(w[3] for w in timeline.words)
    out = render(timeline, str(tmp_path / "frame.png"), scale=0.5, still=1.0)
    assert out.stat().st_size > 10_000


def test_plain_text_strips_emphasis():
    assert plain_text("In *1965*, a *corned beef* sandwich") == "In 1965, a corned beef sandwich"


def test_missing_scenes(tmp_path):
    path = tmp_path / "story.json"
    path.write_text(json.dumps({"scenes": []}))
    with pytest.raises(SystemExit, match="no scenes"):
        load_story(str(path))


def test_cli_help():
    result = subprocess.run([sys.executable, "make_story.py", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0 and "--story" in result.stdout


def test_clip_scene_plays_then_bounces_back(tmp_path):
    import imageio_ffmpeg
    import skia

    from shorts.story import ClipView

    clip = tmp_path / "s01.mp4"
    writer = imageio_ffmpeg.write_frames(str(clip), (96, 160), fps=24, macro_block_size=1)
    writer.send(None)
    for i in range(24):
        writer.send(np.full((160, 96, 3), i * 10, np.uint8).tobytes())
    writer.close()

    view = ClipView(clip, duration=3.0, move="push_in")
    view.setup(None)
    assert len(view.frames) == 24 and view.speed == ClipView.MIN_SPEED
    pixels = []
    for t in (0.0, 1.0, 2.9):
        surface = skia.Surface(108, 192)
        canvas = surface.getCanvas()
        canvas.scale(0.1, 0.1)
        view.draw(canvas, t)
        pixels.append(surface.makeImageSnapshot().toarray()[96, 54, 0])
    assert pixels[0] < pixels[2] < pixels[1]  # frame 0, frame 14, then back to frame 5


def test_story_uses_clip_when_present(tmp_path):
    from shorts.story import ClipView, ImageView

    story = {"scenes": [{"text": "One *two*.", "image": "s01.jpg"}, {"text": "Three.", "image": "s02.jpg"}],
             "music": False}
    make_images(tmp_path, "s01.jpg", "s02.jpg")
    (tmp_path / "s02.mp4").write_bytes(b"")
    timeline, _ = build(story, tmp_path, tts=fake_tts)
    assert type(timeline.views[0]) is ImageView and type(timeline.views[1]) is ClipView


def test_scene_shots_cut_on_their_words(tmp_path):
    make_images(tmp_path, "s01.jpg", "s02.jpg")
    story = {"scenes": [{"text": "One two three four.", "image": "s01.jpg",
                         "shots": [{"image": "s01.jpg"}, {"image": "s02.jpg", "at": "three"}]}],
             "music": False, "lead": 0.0}
    timeline, _ = build(story, tmp_path, tts=fake_tts)
    first, second = timeline.views
    words = fake_tts("One two three four.", "", "", "").words
    assert abs(first.duration - words[2][0]) < 1e-6
    assert second.hard_cut and not first.hard_cut
    assert abs(timeline.duration - (first.duration + second.duration)) < 1e-6

    assert [s for _, s in shot_starts([{}, {"at": "a"}, {"at": "a"}], [[0, 1, "a"], [1, 2, "b"], [2, 3, "a"]], 0.0)] == [0, 0, 2]

    story["scenes"][0]["shots"][1]["at"] = "five"
    with pytest.raises(ValueError):
        build(story, tmp_path, tts=fake_tts)
