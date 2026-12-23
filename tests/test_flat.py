import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import skia

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shorts.audio import RATE  # noqa: E402
from shorts.flat import explainer, motion, script, style, ui  # noqa: E402
from shorts.narration import Speech  # noqa: E402
from shorts.render import render  # noqa: E402


def fake_tts(text, voice, rate, pitch):
    words = [[0.3 * i, 0.3 * i + 0.25, w] for i, w in enumerate(text.split())]
    t = np.arange(int(0.3 * len(words) * RATE) + RATE // 2) / RATE
    tone = 0.3 * np.sin(2 * np.pi * 220 * t)
    return Speech(np.stack([tone, tone], 1), words)


SPEC = {"scenes": [
    {"text": "Could we live on the Moon?", "captions": False, "shots": [
        {"background": "violet", "stars": True, "camera": "push", "elements": [
            {"type": "title", "lines": ["COULD WE LIVE", "ON THE MOON?"], "pos": [0.5, 0.16]},
            {"type": "ball", "pos": [0.5, 0.5], "size": 0.5, "color": "#c9c3e6", "glow": 0.4, "face": "happy"},
            {"type": "character", "pos": [0.5, 0.86], "size": 0.3, "color": "yellow", "at": "Moon?"}]}]},
    {"text": "Gravity there is one sixth of Earth's, so every step turns into a giant bounce.", "shots": [
        {"background": "night", "elements": [
            {"type": "pill", "text": "Gravity", "pos": [0.5, 0.2], "sub": "1/6 of Earth"},
            {"type": "tag", "text": "Moon", "pos": [0.7, 0.5], "at": "sixth"},
            {"type": "counter", "value": 384400, "pos": [0.5, 0.35]},
            {"type": "bar", "pos": [0.5, 0.42], "size": 0.6, "value": 0.5, "color": "teal"}]},
        {"at": "every", "background": "sky", "camera": "pan", "elements": [
            {"type": "character", "pos": [0.3, 0.8], "to": [0.7, 0.55], "move_at": "giant", "mood": "surprised"},
            {"type": "blob", "pos": [0.5, 0.3], "size": 0.2, "face": "worried", "until": "bounce."},
            {"type": "box", "pos": [0.5, 0.95], "size": 1.4, "height": 0.2, "color": "green"},
            {"type": "arrow", "pos": [0.25, 0.6], "to": [0.6, 0.4], "at": "bounce."}]}]},
]}


def test_explainer_builds_and_renders(tmp_path):
    timeline, samples = explainer.build(SPEC, tmp_path, tts=fake_tts)
    assert len(timeline.views) == 3 and all(v.hard_cut for v in timeline.views)
    assert samples.shape[1] == 2 and len(samples) >= timeline.duration * RATE
    assert timeline.hidden and timeline.hidden[0][0] == 0.0
    for t in (0.2, 3.0, timeline.duration - 1.0):
        out = render(timeline, str(tmp_path / f"f{t}.png"), scale=0.25, still=t)
        assert out.stat().st_size > 5_000


def test_cue_words_resolve_to_shot_local_time(tmp_path):
    timeline, _ = explainer.build(SPEC, tmp_path, tts=fake_tts)
    pan = timeline.views[2].shot["elements"]
    assert pan[0]["_move_start"] == pytest.approx(0.3 * 5)  # "giant" is 5 words after "every"
    with pytest.raises(ValueError, match="nowhere"):
        bad = {"scenes": [{"text": "Hello there.", "elements": [{"type": "ball", "at": "nowhere"}]}]}
        explainer.build(bad, tmp_path, tts=fake_tts)


def test_unknown_element_and_background(tmp_path):
    with pytest.raises(ValueError, match="element type"):
        explainer.build({"scenes": [{"text": "Hi.", "elements": [{"type": "laser"}]}]}, tmp_path, tts=fake_tts)
    with pytest.raises(ValueError, match="background"):
        explainer.build({"scenes": [{"text": "Hi.", "background": "plaid"}]}, tmp_path, tts=fake_tts)


def test_phrases_split_on_punctuation_pauses_and_length():
    words = [[0.0, 0.2, "Your"], [0.2, 0.4, "bones"], [0.4, 0.6, "produce"], [0.6, 0.8, "electricity."],
             [0.8, 1.0, "Really"], [2.0, 2.2, "now"]]
    assert [p[2] for p in ui.phrases(words)] == ["Your bones produce", "electricity.", "Really", "now"]


def test_motion_curves():
    assert motion.in_out(0) == 0 and motion.in_out(1) == 1 and motion.in_out(0.5) == pytest.approx(0.5)
    assert max(motion.out_back(x / 50) for x in range(51)) > 1.0  # overshoots, then settles
    assert motion.pop(0.0, 1.0) == 0 and motion.pop(5.0, 1.0) == pytest.approx(1.0)
    zoom, _, _ = motion.Camera2D("push", 4.0).transform(4.0, 1080, 1920)
    assert zoom == pytest.approx(1.24)
    with pytest.raises(ValueError):
        motion.Camera2D("spin")


def test_script_check_flags_long_hook_and_slow_pace():
    assert script.check(["Your bones make electricity.", "Every step you take squeezes the crystals in them "
                         "and makes a tiny voltage that tells cells where to build."], 8.5) == []
    warnings = script.check(["This is a very long opening sentence that rambles on and on without a clear hook at all."], 60)
    assert any("First sentence" in w for w in warnings) and any("pace" in w for w in warnings)


def test_style_lookups():
    assert style.color("cyan") == style.ACCENTS["cyan"] and style.color("#123456") == "#123456"
    assert style.background(["#000000", "#111111"]) == ("#000000", "#111111")
    assert style.reference("shorts")["videos"] >= 8


def test_make_explainer_help():
    out = subprocess.run([sys.executable, str(ROOT / "make_explainer.py"), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--spec" in out.stdout


def test_props_render_and_uncued_elements_start_full_size(tmp_path):
    props = [{"type": k, "pos": [0.5, 0.5], "size": 0.3} for k in explainer.PROPS]
    props.append({"type": "tardigrade", "pos": [0.5, 0.5], "size": 0.4, "curl": [0, 1], "curl_at": "dry"})
    spec = {"scenes": [{"text": "Water bears dry out fast.", "elements": props}]}
    timeline, _ = explainer.build(spec, tmp_path, tts=fake_tts)
    assert timeline.views[0].shot["elements"][-1]["_curl_start"] == pytest.approx(0.3 * 2)
    out = render(timeline, str(tmp_path / "props.png"), scale=0.25, still=1.0)
    assert out.stat().st_size > 5_000
    canvas = skia.Surface(64, 64).getCanvas()
    for e in props[:-1]:
        explainer.draw_element(canvas, e, 0.0)  # no cue word: drawn at full size on the first frame


def test_lighting_fields_render(tmp_path):
    spec = {"scenes": [{"text": "Light makes depth.", "shots": [{
        "background": "aqua", "spotlight": [0.5, 0.5], "rays": True, "particles": 12, "vignette": 0.3,
        "elements": [{"type": "leaf", "pos": [0.1, 1.0], "size": 0.5, "rotate": 20, "blur": 6},
                     {"type": "drop", "pos": [0.5, 0.2], "to": [0.5, 0.5], "move_duration": 0.2, "squash": True},
                     {"type": "pill", "text": "Lit", "pos": [0.5, 0.1]}]}]}]}
    timeline, _ = explainer.build(spec, tmp_path, tts=fake_tts)
    out = render(timeline, str(tmp_path / "light.png"), scale=0.25, still=0.5)
    assert out.stat().st_size > 5_000


def test_callout_and_microscope_elements_render(tmp_path):
    spec = {"scenes": [{"text": "Zoom in on the cell.", "shots": [{
        "background": "midnight", "elements": [
            {"type": "cells", "pos": [0.5, 0.5], "size": 1.0, "count": 6},
            {"type": "tardigrade", "pos": [0.3, 0.7], "size": 0.1, "rim": "neon"},
            {"type": "magnifier", "pos": [0.5, 0.35], "size": 0.5, "target": [0.3, 0.7]},
            {"type": "tardigrade", "pos": [0.5, 0.35], "size": 0.4, "curl": [1, 1], "rim": "gold", "clip": [0.5, 0.35, 0.5]},
            {"type": "zap", "pos": [0.9, 0.1], "to": [0.6, 0.4]},
            {"type": "sparkles", "pos": [0.5, 0.6], "size": 0.5},
            {"type": "heat", "pos": [0.5, 0.8], "size": 0.2},
            {"type": "lens", "pos": [0.5, 0.5], "size": 0.9, "fixed": True}]}]}]}
    timeline, _ = explainer.build(spec, tmp_path, tts=fake_tts)
    out = render(timeline, str(tmp_path / "zoom.png"), scale=0.25, still=0.8)
    assert out.stat().st_size > 5_000


@pytest.mark.parametrize("kind", [k for k in explainer.transitions.TYPES if k != "cut"])
def test_transitions_blend_two_shots(tmp_path, kind):
    tr = {"type": kind, "hold": True} if kind == "inset" else kind
    spec = {"scenes": [{"text": "One two three four five six seven eight nine ten.", "shots": [
        {"background": "midnight", "elements": [{"type": "ball", "pos": [0.5, 0.5], "size": 0.4, "color": "rose"}]},
        {"at": "four", "background": "sunny", "transition": tr, "elements": [
            {"type": "ball", "pos": [0.5, 0.5], "size": 0.3, "color": "neon"},
            {"type": "focus", "pos": [0.5, 0.5], "size": 0.4, "fixed": True}]}]}]}
    timeline, _ = explainer.build(spec, tmp_path, tts=fake_tts)
    d = explainer.transitions.DURATIONS[kind]
    frames = []
    for name, at in (("mid", 0.9 + d / 2), ("after", 0.9 + d + 0.3)):
        out = render(timeline, str(tmp_path / f"{name}.png"), scale=0.2, still=at)
        frames.append(np.asarray(skia.Image.open(str(out)).toarray(), dtype=float))
    assert np.abs(frames[0] - frames[1]).mean() > 1.0


def test_unknown_transition_is_rejected(tmp_path):
    spec = {"scenes": [{"text": "Hi there.", "transition": "spin"}]}
    with pytest.raises(ValueError, match="Unknown transition"):
        explainer.build(spec, tmp_path, tts=fake_tts)


def test_dissolve_after_held_inset_keeps_the_card(tmp_path):
    spec = {"scenes": [{"text": "One two three four five six seven eight nine ten eleven twelve.", "shots": [
        {"background": "midnight", "elements": [{"type": "ball", "pos": [0.5, 0.5], "size": 0.4, "color": "rose"}]},
        {"at": "four", "background": "sunny", "transition": {"type": "inset", "hold": True, "to": [0.5, 0.3]}},
        {"at": "eight", "background": "ocean", "transition": "dissolve"}]}]}
    timeline, _ = explainer.build(spec, tmp_path, tts=fake_tts)
    cut = float(timeline.starts[2])
    before, after = (np.asarray(skia.Image.open(str(render(timeline, str(tmp_path / f"{n}.png"), scale=0.2, still=at)))
                                .toarray(), dtype=float) for n, at in (("b", cut - 0.02), ("a", cut + 0.02)))
    assert np.abs(before - after).mean() < 3.0


def test_crowd_drift_and_sway_keep_several_things_moving(tmp_path):
    spec = {"scenes": [{"text": "Lots of tiny animals walk around here.", "shots": [{
        "background": "midnight", "elements": [
            {"type": "crowd", "count": 4, "area": [0.0, 0.3, 1.0, 0.8], "size": 0.15, "drift": [0.1, 0.0],
             "of": {"type": "tardigrade", "color": "rose", "stride": 2.0}},
            {"type": "leaf", "pos": [0.1, 1.0], "size": 0.5, "sway": 8},
            {"type": "ball", "pos": [0.5, 0.2], "size": 0.1, "drift": [-0.05, 0.02], "wrap": [0.0, 1.0]}]}]}]}
    timeline, _ = explainer.build(spec, tmp_path, tts=fake_tts)
    members = timeline.views[0].shot["elements"][0]["_members"]
    assert len(members) == 4 and len({m["size"] for m in members}) == 4
    curled = explainer.build({"scenes": [{"text": "They walk and then they dry out.", "shots": [{"elements": [
        {"type": "crowd", "count": 2, "at": "walk", "curl_at": "dry", "of": {"type": "tardigrade", "curl": [0, 1]}}]}]}]},
        tmp_path, tts=fake_tts)[0].views[0].shot["elements"][0]
    assert all(m["_curl_start"] > m["_start"] == curled["_start"] for m in curled["_members"])
    a, b = (np.asarray(skia.Image.open(str(render(timeline, str(tmp_path / f"{t}.png"), scale=0.2, still=t))).toarray(),
                       dtype=float) for t in (0.3, 1.3))
    assert np.abs(a - b).mean() > 1.0


def test_shading_shifts_hue_cool_in_shadow_and_warm_in_light():
    import colorsys
    from shorts.flat import shapes
    hue = lambda c: colorsys.rgb_to_hsv(*shapes.mix(c, c, 0))[0] * 360 if isinstance(c, str) else colorsys.rgb_to_hsv(*c)[0] * 360
    base = hue("#ff5c8a")
    assert (base - hue(shapes.darker("#ff5c8a", 0.4))) % 360 > 10      # pink turns toward violet
    assert (hue(shapes.lighter("#ff5c8a", 0.4)) - base) % 360 > 5     # and toward orange in the light
