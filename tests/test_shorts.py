import json
import subprocess
import sys
from pathlib import Path

import pytest
import skia

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from make_short import build_timeline, load_spec, make_short  # noqa: E402
from shorts.draw import HEIGHT, WIDTH, draw_background  # noqa: E402
from shorts.render import RenderContext, Timeline, View, render  # noqa: E402
from shorts.scenes import solar_motion  # noqa: E402

SPECS = sorted((ROOT / "specs").glob("*.json"))


@pytest.mark.parametrize("spec_path", SPECS, ids=lambda p: p.stem)
def test_spec_builds_timeline(spec_path):
    timeline = build_timeline(load_spec(str(spec_path)))
    assert 15 < timeline.duration < 60


@pytest.mark.parametrize("spec_path", SPECS, ids=lambda p: p.stem)
def test_still_frame(spec_path, tmp_path):
    out = make_short(str(spec_path), str(tmp_path / "frame.png"), preview=True, still=5)
    assert Path(out).stat().st_size > 10_000


@pytest.mark.parametrize("time", [1.5, 1.8, 2.0, 2.2, 2.5])
def test_crossfade_keeps_identical_opaque_scenes_white(time, tmp_path):
    class White(View):
        duration = 2.0

        def draw(self, canvas, t):
            canvas.clear(skia.ColorWHITE)

    timeline = Timeline([White(), White()])
    out = render(timeline, str(tmp_path / "frame.png"), scale=0.25, still=time)
    assert (skia.Image.open(str(out)).toarray() == 255).all()


def test_solar_motion_background_covers_frame(monkeypatch):
    spec = load_spec(str(ROOT / "specs" / "solar_motion.json"))
    (view,) = build_timeline(spec).views
    ctx = RenderContext(0.5, WIDTH // 2, HEIGHT // 2, 24)
    view.setup(ctx)

    # A solid image of the same size tests coverage independently of the sparse stars.
    background = skia.Surface(view.background.width(), view.background.height())
    background.getCanvas().clear(skia.ColorWHITE)
    view.background = background.makeImageSnapshot()
    frame = skia.Surface(ctx.phys_width, ctx.phys_height)
    canvas = frame.getCanvas()
    canvas.scale(ctx.scale, ctx.scale)

    def check_background(canvas, *args, **kwargs):
        draw_background(canvas, *args, **kwargs)
        alpha = frame.makeImageSnapshot().toarray()[:, :, 3]
        empty_rows = (~alpha.any(axis=1)).sum()
        assert alpha.all(), f"Background leaves {empty_rows} empty rows at {t}s"

    monkeypatch.setattr(solar_motion, "draw_background", check_background)
    for t in (0, 5, 30, 43, view.duration):
        canvas.clear(skia.ColorTRANSPARENT)
        view.draw(canvas, t)


def test_unknown_template(tmp_path):
    spec = tmp_path / "bad.json"
    spec.write_text(json.dumps({"template": "nope"}))
    with pytest.raises(SystemExit, match="Unknown template"):
        load_spec(str(spec))


def test_cli_help():
    result = subprocess.run([sys.executable, "make_short.py", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0 and "--spec" in result.stdout
