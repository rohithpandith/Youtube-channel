import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import make_short  # noqa: E402
import pipeline  # noqa: E402
import upload_video  # noqa: E402


class FakeYouTube:
    def videos(self):
        return self

    def insert(self, body, **kwargs):
        self.snippet = body["snippet"]
        return self

    def next_chunk(self):
        return None, {"id": "fake-id"}


@pytest.fixture
def youtube(monkeypatch):
    fake = FakeYouTube()
    monkeypatch.setattr(upload_video, "get_youtube_service", lambda: fake)
    monkeypatch.setattr(pipeline, "get_youtube_service", lambda: fake)
    return fake


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "video.mp4"
    path.write_bytes(b"video")
    return path


def run_pipeline(monkeypatch, video, *args, client=None):
    monkeypatch.setattr(pipeline, "get_client", lambda: client)
    monkeypatch.setattr(pipeline, "generate_video", lambda **kwargs: video)
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "--prompt", "A comet", *args])
    pipeline.main()


@pytest.mark.parametrize(
    "args, expected",
    [
        (["--title", "My comet"], "A comet\n\n#Shorts"),
        (["--title", "My comet", "--description", "My words"], "My words\n\n#Shorts"),
        (["--title", "My comet", "--description", "My words #shorts"], "My words #shorts"),
        (["--title", "My comet #Shorts", "--description", "My words"], "My words"),
        (["--title", "My comet", "--description", "My #shortstory"], "My #shortstory\n\n#Shorts"),
        (
            ["--title", "My comet", "--description", "https://example.com/page#Shorts"],
            "https://example.com/page#Shorts\n\n#Shorts",
        ),
        (["--title", "My comet", "--description", "#Shorts first"], "#Shorts first"),
    ],
)
def test_vertical_upload_with_manual_metadata(monkeypatch, youtube, video, args, expected):
    run_pipeline(monkeypatch, video, "--aspect-ratio", "9:16", *args)
    assert youtube.snippet["description"] == expected


def test_vertical_upload_with_generated_description(monkeypatch, youtube, video):
    response = SimpleNamespace(text=json.dumps({"title": "Comet", "description": "Generated", "tags": []}))
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kwargs: response))
    run_pipeline(monkeypatch, video, "--aspect-ratio", "9:16", client=client)
    assert youtube.snippet["description"] == "Generated\n\n#Shorts"


def test_landscape_upload_is_unchanged(monkeypatch, youtube, video):
    run_pipeline(monkeypatch, video, "--title", "My comet", "--description", "My words")
    assert youtube.snippet["description"] == "My words"


@pytest.mark.parametrize("description", ["x" * 6000, "é" * 3000, "x" * 6000 + " #Shorts"])
def test_long_description_keeps_hashtag_within_limit(monkeypatch, youtube, video, description):
    run_pipeline(
        monkeypatch, video, "--aspect-ratio", "9:16", "--title", "My comet", "--description", description
    )
    result = youtube.snippet["description"]
    assert result.endswith("\n\n#Shorts")
    assert len(result.encode()) <= 5000


def test_hashtag_cut_off_title_does_not_count(monkeypatch, youtube, video):
    run_pipeline(monkeypatch, video, "--aspect-ratio", "9:16", "--title", "x" * 100 + " #Shorts")
    assert youtube.snippet["description"] == "A comet\n\n#Shorts"


@pytest.mark.parametrize(
    "title, description, expected",
    [
        (None, "x" * 6000, "x" * 4991 + "\n\n#Shorts"),
        ("Planets #Shorts", "From the spec", "From the spec"),
    ],
)
def test_make_short_upload(monkeypatch, youtube, video, tmp_path, title, description, expected):
    spec = tmp_path / "spec.json"
    youtube_meta = {"title": "Planets", "description": description}
    spec.write_text(json.dumps({"template": "star_tour", "youtube": youtube_meta}))
    monkeypatch.setattr(make_short, "make_short", lambda *args, **kwargs: video)
    argv = ["make_short.py", "--spec", str(spec), "--upload"]
    monkeypatch.setattr(sys, "argv", argv + (["--title", title] if title else []))
    make_short.main()
    assert youtube.snippet["description"] == expected
