import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from make_short import build_timeline, load_spec, make_short  # noqa: E402

SPECS = sorted((ROOT / "specs").glob("*.json"))


@pytest.mark.parametrize("spec_path", SPECS, ids=lambda p: p.stem)
def test_spec_builds_timeline(spec_path):
    timeline = build_timeline(load_spec(str(spec_path)))
    assert 15 < timeline.duration < 60


@pytest.mark.parametrize("spec_path", SPECS, ids=lambda p: p.stem)
def test_still_frame(spec_path, tmp_path):
    out = make_short(str(spec_path), str(tmp_path / "frame.png"), preview=True, still=5)
    assert Path(out).stat().st_size > 10_000


def test_unknown_template(tmp_path):
    spec = tmp_path / "bad.json"
    spec.write_text(json.dumps({"template": "nope"}))
    with pytest.raises(SystemExit, match="Unknown template"):
        load_spec(str(spec))


def test_cli_help():
    result = subprocess.run([sys.executable, "make_short.py", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0 and "--spec" in result.stdout
