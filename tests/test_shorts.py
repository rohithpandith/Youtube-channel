import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from make_short import build_timeline, load_spec, make_short  # noqa: E402

PLANETS = [
    {"name": "Inner", "speed_kms": 40, "period_years": 0.5, "orbit": 0.3, "size": 0.8, "color": "#a9a29b"},
    {"name": "Outer", "speed_kms": 20, "period_years": 3.0, "orbit": 0.6, "size": 1.5, "color": "#3d7bd9"},
]
SPECS = {
    "star_tour": {"systems": [{"name": "Star", "caption": "A star with one planet", "color": "#ffd27a", "distance_ly": 4,
                               "stars": [{"color": "#ffd27a", "size": 1.2}],
                               "planets": [{"orbit": 0.4, "size": 1.0, "color": "#3d7bd9"}]}]},
    "size_comparison": {"objects": [{"name": "Small", "diameter_km": 3000, "color": "#b9b7b2"},
                                    {"name": "Big", "diameter_km": 140000, "color": "#c9a27a"}]},
    "solar_motion": {"planets": PLANETS},
    "solar_vortex": {"planets": PLANETS,
                     "camera": [{"t": 0, "distance": 34, "azimuth": -35, "elevation": 14, "roll": 0, "fov": 50},
                                {"t": 30, "distance": 44, "azimuth": 0, "elevation": 48, "roll": 0, "fov": 48}]},
}


@pytest.fixture(params=sorted(SPECS))
def spec_path(request, tmp_path):
    path = tmp_path / f"{request.param}.json"
    path.write_text(json.dumps({"template": request.param, **SPECS[request.param]}))
    return path


def test_spec_builds_timeline(spec_path):
    timeline = build_timeline(load_spec(str(spec_path)))
    assert 5 < timeline.duration < 60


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
