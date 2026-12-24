import sys
from unittest.mock import Mock

import pytest

import generate_video
import pipeline
import upload_video


@pytest.fixture
def pipeline_run(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["pipeline.py", "--prompt", "test prompt"])

    video = tmp_path / "video.mp4"
    video.write_bytes(b"test video")
    calls = Mock()
    calls.generate_metadata.return_value = {
        "title": "Test title",
        "description": "Test description",
        "tags": ["test"],
    }
    calls.generate_video.return_value = video
    monkeypatch.setattr(pipeline, "get_client", calls.get_client)
    monkeypatch.setattr(pipeline, "generate_metadata", calls.generate_metadata)
    monkeypatch.setattr(pipeline, "generate_video", calls.generate_video)
    return calls


def test_missing_youtube_credentials_exit_before_generation(pipeline_run):
    with pytest.raises(SystemExit, match=r"client_secrets\.json not found"):
        pipeline.main()

    pipeline_run.generate_video.assert_not_called()
    pipeline_run.generate_metadata.assert_not_called()


def test_missing_gemini_key_exits_before_youtube_authentication(pipeline_run, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setattr(pipeline, "get_client", generate_video.get_client)
    monkeypatch.setattr(pipeline, "get_youtube_service", pipeline_run.get_youtube_service)

    with pytest.raises(SystemExit, match="GEMINI_API_KEY is not set"):
        pipeline.main()

    pipeline_run.get_youtube_service.assert_not_called()


def test_skip_upload_generates_without_youtube_credentials(pipeline_run, monkeypatch):
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--skip-upload"])

    pipeline.main()

    pipeline_run.generate_video.assert_called_once()
    pipeline_run.generate_metadata.assert_not_called()


def test_upload_reuses_service_authenticated_before_generation(pipeline_run, monkeypatch):
    monkeypatch.setattr(upload_video, "get_credentials", pipeline_run.authenticate)
    monkeypatch.setattr(upload_video, "build", pipeline_run.build_service)
    youtube = pipeline_run.build_service.return_value
    insert = youtube.videos.return_value.insert
    insert.return_value.next_chunk.return_value = (None, {"id": "test-video"})

    pipeline.main()

    pipeline_run.authenticate.assert_called_once_with()
    pipeline_run.build_service.assert_called_once_with(
        "youtube", "v3", credentials=pipeline_run.authenticate.return_value
    )
    call_names = [call[0] for call in pipeline_run.mock_calls]
    assert call_names.index("authenticate") < call_names.index("generate_metadata")
    assert call_names.index("generate_metadata") < call_names.index("generate_video")
    assert call_names.index("generate_video") < call_names.index("build_service().videos")
    insert.assert_called_once()
    assert insert.call_args.kwargs["body"]["snippet"]["title"] == "Test title"
