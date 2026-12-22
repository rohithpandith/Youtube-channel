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
from shorts.story import build, plain_text  # noqa: E402

STORIES = sorted((ROOT / "stories").glob("*/story.json"))


def fake_tts(text, voice, rate, pitch):
    words = [[0.3 * i, 0.3 * i + 0.25, w.strip(",.")] for i, w in enumerate(text.split())]
    return Speech(np.zeros((int(0.3 * len(words) * RATE) + RATE // 2, 2)), words)


@pytest.mark.parametrize("story_path", STORIES, ids=lambda p: p.parent.name)
def test_story_builds(story_path, tmp_path):
    story = load_story(str(story_path))
    for scene in story["scenes"]:
        assert (story_path.parent / scene["image"]).exists()
    timeline, samples = build(story, story_path.parent, tts=fake_tts)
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
