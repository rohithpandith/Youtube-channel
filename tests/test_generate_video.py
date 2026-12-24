from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import generate_video as veo


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0, sleeps=[])

    def sleep(seconds):
        clock.sleeps.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(veo, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    return clock


@pytest.fixture
def client():
    client = Mock()
    client.models.generate_videos.return_value = Mock(done=False)
    client.models.generate_videos.return_value.name = "operations/demo"
    client.operations.get.return_value = Mock(done=True, error=None)
    client.operations.get.return_value.response.generated_videos = [Mock()]
    return client


def test_sleep_stops_at_deadline(clock, client, tmp_path):
    output = tmp_path / "video.mp4"

    with pytest.raises(SystemExit, match=r"Timed out after 1s waiting for operations/demo"):
        veo.generate_video("demo", output=str(output), timeout=1, client=client)

    assert clock.sleeps == [1]
    client.operations.get.assert_not_called()
    client.files.download.assert_not_called()
    assert not output.exists()


def test_zero_timeout_does_not_sleep_or_poll(clock, client):
    with pytest.raises(SystemExit, match=r"Timed out after 0s waiting for operations/demo"):
        veo.generate_video("demo", timeout=0, client=client)

    assert not clock.sleeps
    client.operations.get.assert_not_called()
    client.files.download.assert_not_called()


@pytest.mark.parametrize("poll_duration", [1, 2])
def test_poll_result_at_or_after_deadline_is_rejected(clock, client, tmp_path, poll_duration):
    video = client.operations.get.return_value.response.generated_videos[0].video

    def poll(_operation):
        clock.now += poll_duration
        return client.operations.get.return_value

    client.operations.get.side_effect = poll

    with pytest.raises(SystemExit, match=f"Timed out after {1 + poll_duration}s"):
        veo.generate_video("demo", output=str(tmp_path / "video.mp4"), poll_interval=1, timeout=2, client=client)

    client.operations.get.assert_called_once_with(client.models.generate_videos.return_value)
    client.files.download.assert_not_called()
    video.save.assert_not_called()


def test_poll_result_before_deadline_is_saved(clock, client, tmp_path):
    video = client.operations.get.return_value.response.generated_videos[0].video
    output = tmp_path / "video.mp4"

    assert veo.generate_video("demo", output=str(output), poll_interval=1, timeout=2, client=client) == output

    client.files.download.assert_called_once_with(file=video)
    video.save.assert_called_once_with(str(output))
