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
from shorts.flat import explainer, mix, motion, script, shapes, style, ui  # noqa: E402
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


def test_beats_change_colour_mood_and_play_actions_on_words(tmp_path):
    spec = {"scenes": [{"text": "The heart works and then the heart fails.", "shots": [{
        "camera_beats": [{"at": "fails.", "zoom": 1.15, "focus": [0.5, 0.6], "sfx": "whoosh"}],
        "sfx": [{"at": "works", "sound": "heartbeat"}],
        "elements": [{"type": "character", "color": "#7a4cff", "mood": "happy", "sfx": "pop", "beats": [
            {"at": "heart", "color": "#ff3d6e", "fade": 0.3, "sfx": "pop"},
            {"at": "fails.", "mood": "sad", "do": "shake", "glow": "#ff2244"}]}]}]}]}
    timeline, samples = explainer.build(spec, tmp_path, tts=fake_tts, music=False)
    shot = timeline.views[0].shot
    e = shot["elements"][0]
    fails = 2.1  # fake_tts: word 7
    assert [round(b["_t"], 2) for b in e["_beats"]] == [0.3, fails]
    before, _ = explainer.beat_state(e, 0.1, 100)
    lit, _ = explainer.beat_state(e, 1.0, 100)
    blink, _ = explainer.beat_state(e, fails + 0.05, 100)
    sad, fx = explainer.beat_state(e, fails + 0.2, 100)
    assert before["color"] == "#7a4cff" and lit["color"] == "#ff3d6e"
    assert blink["mood"] == "sleep" and sad["mood"] == "sad" and before["mood"] == "happy"
    assert fx["dx"] != 0 and fx["glow"] == "#ff2244"
    assert [s[1] for s in timeline.sounds] == ["pop", "pop", "heartbeat", "whoosh"]
    zoom = lambda t: timeline.views[0].beats.transform(t, 100, 100)[0]
    assert zoom(fails - 0.1) == 1.0 and zoom(fails + 2) == pytest.approx(1.15)
    with_fx = explainer.build(spec, tmp_path, tts=fake_tts, music=False)[1]
    spec["scenes"][0]["shots"][0] = {"elements": [{"type": "character"}]}
    plain = explainer.build(spec, tmp_path, tts=fake_tts, music=False)[1]
    assert np.abs(with_fx - plain).max() > 0.01
    canvas = skia.Surface(200, 300).getCanvas()
    for t in (0.0, 0.4, fails + 0.1, fails + 1):
        timeline.views[0].draw(canvas, t)


def test_unknown_sound_and_beat_action_are_rejected(tmp_path):
    shot = lambda e: {"scenes": [{"text": "Hello there.", "shots": [{"elements": [e]}]}]}
    with pytest.raises(ValueError, match="Unknown sound"):
        explainer.build(shot({"type": "ball", "sfx": "kaboom"}), tmp_path, tts=fake_tts, music=False)
    with pytest.raises(ValueError, match="Unknown beat action"):
        explainer.build(shot({"type": "ball", "beats": [{"at": "there.", "do": "dance"}]}), tmp_path, tts=fake_tts, music=False)


def test_every_sound_effect_is_finite_and_audible():
    from shorts.flat import sfx
    for name in sfx.SOUNDS:
        x = sfx.sound(name)
        assert np.isfinite(x).all() and 0.1 < np.abs(x).max() < 3, name
    out = sfx.track([(0.1, "pop", 0, -1.0)], RATE)
    assert np.abs(out[:, 0]).max() > 10 * np.abs(out[:, 1]).max()


def test_beat_edge_cases_zero_fade_ball_face_glow_swap_and_crowd_sounds(tmp_path):
    e = {"type": "ball", "face": "happy", "_beats": [
        {"_t": 0.0, "mood": "sad", "fade": 0, "glow": "#ff0000", "strength": 0.8},
        {"_t": 1.0, "glow": "#0000ff", "strength": 0.8, "do": "spin", "amount": 90, "duration": 0}]}
    out, fx = explainer.beat_state(e, 0.5, 100)
    assert out["face"] == "sad" and fx["glow_k"] == pytest.approx(0.8)
    _, fx = explainer.beat_state(e, 1.05, 100)
    assert fx["glow_k"] == pytest.approx(0.8)
    assert motion.CameraBeats([{"_t": 0.0, "zoom": 1.2, "duration": 0}]).transform(0.1, 10, 10)[0] == pytest.approx(1.2)
    spec = {"scenes": [{"text": "Many bears dry out.", "shots": [{"elements": [
        {"type": "crowd", "count": 3, "of": {"type": "tardigrade", "sfx": "pop"},
         "beats": [{"at": "dry", "color": "#c98f72", "sfx": "shrink"}]}]}]}]}
    timeline, _ = explainer.build(spec, tmp_path, tts=fake_tts, music=False)
    assert sorted(s[1] for s in timeline.sounds) == ["pop"] * 3 + ["shrink"]


def test_effect_gain_is_absolute_for_a_single_sound():
    from shorts.flat import sfx
    voice = np.full((RATE, 2), 0.1)
    loud = mix.mix(voice, None, effects=sfx.track([(0.0, "pop", 0, 0)], RATE)) - voice
    quiet = mix.mix(voice, None, effects=sfx.track([(0.0, "pop", -12, 0)], RATE)) - voice
    assert np.abs(quiet).max() == pytest.approx(np.abs(loud).max() * 10 ** (-12 / 20), rel=1e-3)


def test_partial_spin_holds_and_new_glow_ignores_a_removed_one():
    e = {"type": "ball", "_beats": [{"_t": 0.0, "do": "spin", "amount": 90, "duration": 0.5},
                                    {"_t": 0.0, "glow": "#ff0000", "fade": 0.1},
                                    {"_t": 1.0, "glow": None, "fade": 0.1},
                                    {"_t": 2.0, "glow": "#0000ff", "fade": 1.0}]}
    _, fx = explainer.beat_state(e, 2.1, 100)
    assert fx["rotate"] == pytest.approx(90) and fx["glow"] == "#0000ff"


def test_jellyfish_and_polyp_render_through_their_states(tmp_path):
    spec = {"scenes": [{"text": "It shrinks and buds again.", "shots": [{"elements": [
        {"type": "jellyfish", "curl": [0, 1], "curl_at": "shrinks", "mood": "worried"},
        {"type": "polyp", "buds": [0, 1], "buds_at": "buds", "pos": [0.5, 0.9]}]}]}]}
    timeline, _ = explainer.build(spec, tmp_path, tts=fake_tts, music=False)
    canvas = skia.Surface(200, 300).getCanvas()
    for t in (0.0, 0.5, 1.0, 2.0):
        timeline.views[0].draw(canvas, t)


def test_storm_elements_light_hits_and_parallax_render(tmp_path):
    spec = {"scenes": [{"text": "Then the sky lights up and the bolt slams down.", "shots": [{
        "duck": [{"at": "Then", "db": -40, "hold": 0.5}], "swells": [{"at": "slams"}],
        "camera_beats": [{"offset": [0, 0.5], "zoom": 1.3, "until": "slams"}],
        "elements": [
            {"type": "storm_clouds", "pos": [0.5, 0.2], "size": 1.0, "glow": "#db1dbc", "depth": 0.5},
            {"type": "bolt", "pos": [0.3, 0.0], "to": [0.6, 0.9], "grow_until": "slams"},
            {"type": "astronaut", "pos": [0.5, 0.6], "lit": [{"at": "lights", "sfx": "thunder"}]},
            {"type": "astronaut", "back": True, "pos": [0.8, 0.9], "size": 0.2},
            {"type": "burst", "at": "slams"}, {"type": "glider"}, {"type": "shafts"},
            {"type": "flash", "at": "lights"}, {"type": "readout", "lines": ["DEPTH 180 KM"]}]}]}]}
    timeline, samples = explainer.build(spec, tmp_path, tts=fake_tts, music=True)
    shot = timeline.views[0].shot
    bolt = next(e for e in shot["elements"] if e["type"] == "bolt")
    assert bolt["grow"] == pytest.approx(0.3 * 8)
    assert shot["_camera_beats"][0]["duration"] == pytest.approx(0.3 * 8)
    assert any(name == "thunder" and at == pytest.approx(0.3 * 3) for at, name, *_ in timeline.sounds)
    assert np.isfinite(samples).all()
    canvas = skia.Surface(200, 300).getCanvas()
    for t in (0.0, 1.2, 1.3, 2.5):
        timeline.views[0].draw(canvas, t)


def test_light_hit_rises_then_decays_to_hold():
    e = {"lit": [{"_t": 1.0, "strength": 1.0, "rise": 0.2, "decay": 0.5, "hold": 0.4}]}
    assert explainer.light_level(e, 0.9) == 0
    assert explainer.light_level(e, 1.2) == pytest.approx(1.0)
    assert 0.4 < explainer.light_level(e, 2.0) < 1.0
    assert explainer.light_level(e, 30.0) == pytest.approx(0.4)


def test_duck_envelope_dips_and_recovers():
    g = mix.duck_envelope([{"_t": 1.0, "db": -40, "fade": 0.2, "hold": 0.5, "release": 0.2}], 3 * RATE)
    assert g[int(0.5 * RATE)] == 1.0 and g[int(1.5 * RATE)] == pytest.approx(0.01) and g[int(2.5 * RATE)] == 1.0


def test_camera_offset_and_depth_scale_the_move():
    beats = motion.CameraBeats([{"_t": 0.0, "offset": [0, 0.5], "duration": 1.0}])
    zoom, fx, fy, dx, dy = beats.transform(2.0, 100, 200)
    assert zoom == 1 and dy == pytest.approx(-100)


def test_long_form_craft_elements_render(tmp_path):
    spec = {"scenes": [{"text": "The plume rises and then the bolt lets go.", "shots": [{
        "grain": 0.06, "elements": [
            {"type": "glow_pool", "pos": [0.5, 0.9], "size": 0.5, "lit": [{"at": "bolt"}]},
            {"type": "puff_mass", "pos": [0.5, 0.4], "size": 0.8, "grow": 1.0, "lit": [{"at": "bolt"}]},
            {"type": "puff_mass", "shape": [[-0.5, 0.3], [0, -0.4], [0.5, 0.3]], "rim": False},
            {"type": "puff_band", "pos": [0.0, 0.2], "to": [0.4, 0.0], "size": 0.08, "dots": False},
            {"type": "vortex", "pos": [0.5, 0.7], "size": 0.5},
            {"type": "bolt", "style": "ribbon", "at": "bolt", "pos": [0.4, 0.0], "to": [0.6, 0.8], "grow": 0.5},
            {"type": "bolt", "style": "ribbon", "at": "lets", "path": [[0.1, 0.1], [0.2, 0.3], [0.1, 0.5]]}]}]}]}
    timeline, samples = explainer.build(spec, tmp_path, tts=fake_tts, music=False)
    canvas = skia.Surface(200, 300).getCanvas()
    for t in (0.0, 0.5, 1.6, 2.0, 2.6):
        timeline.views[0].draw(canvas, t)


def test_zigzag_and_partial_ribbon_reach_their_ends():
    from shorts.flat import shapes
    pts = shapes.zigzag(0, 0, 100, 0, seed=1, turns=6)
    assert pts[0] == (0, 0) and pts[-1] == (100, 0) and len(pts) == 7
    assert max(abs(y) for _, y in pts) > 2
    half = shapes._partial(pts, 0.5)
    assert 1 < len(half) <= len(pts)
    shapes.ribbon_bolt(skia.Surface(120, 40).getCanvas(), pts, 0.0)


def test_landscape_format_env_switches_frame_size():
    out = subprocess.run([sys.executable, "-c", "from shorts.draw import WIDTH, HEIGHT; print(WIDTH, HEIGHT)"],
                         cwd=ROOT, env={"SHORTS_FORMAT": "landscape", "PATH": ""}, capture_output=True, text=True)
    assert out.stdout.split() == ["1920", "1080"]


def test_dog_train_skyline_lamp_and_weather_render(tmp_path):
    spec = {"format": "landscape", "scenes": [{"text": "The train pulled in and the dog jumped up.", "shots": [{
        "weather": {"type": "snow", "count": 10}, "elements": [
            {"type": "skyline", "pos": [0.5, 0.7], "size": 1.2, "light": 0.8},
            {"type": "lamp", "pos": [0.3, 0.85], "size": 0.3, "lit": [{"at": "pulled", "strength": 0.5}]},
            {"type": "train", "pos": [1.5, 0.85], "to": [0.9, 0.85], "move_at": "pulled", "cars": 2},
            {"type": "dog", "pos": [0.5, 0.85], "pose": "walk", "beats": [{"at": "jumped", "mood": "happy"}]},
            {"type": "dog", "pos": [0.6, 0.85], "pose": "jump", "wag": 0},
            {"type": "character", "pos": [0.2, 0.85], "hat": "#2a2238"},
            {"type": "person", "pos": [0.4, 0.85], "hat": "#2a2238", "glasses": True, "mustache": True, "walk": 1.2},
            {"type": "person", "pos": [0.7, 0.85], "hair_style": "bob", "arm": "wave", "rim": "#ffd27a",
             "beats": [{"at": "dog", "mood": "surprised"}]}]}]}]}
    timeline, _ = explainer.build(spec, tmp_path, tts=fake_tts, music=False)
    canvas = skia.Surface(320, 180).getCanvas()
    for t in (0.0, 0.6, 1.5):
        timeline.views[0].draw(canvas, t)
    for kind in ("rain", "petals"):
        shapes.weather(canvas, 320, 180, 1.0, kind, 5)


def test_merged_tts_tokens_split_into_cueable_words():
    from shorts.narration import split_words
    words = split_words([[0.0, 0.2, "But"], [0.3, 0.9, "in 1932"], [1.1, 1.4, "a"]])
    assert [w[2] for w in words] == ["But", "in", "1932", "a"]
    assert explainer.cue_time(words, "in") == 0.3
    assert explainer.cue_time(words, "1932,") == pytest.approx(0.5)
    assert [s for _, s in __import__("shorts.story", fromlist=["x"]).shot_starts(
        [{}, {"at": "in"}, {"at": "1932"}], words, 0.0)] == pytest.approx([0.0, 0.3, 0.5])


def test_refkit_elements_draw_and_change_with_mood():
    import skia
    from shorts.flat import refkit

    def snap(fn):
        surf = skia.Surface(320, 320)
        c = surf.getCanvas()
        c.clear(skia.ColorWHITE)
        fn(c)
        return surf.makeImageSnapshot().toarray()

    calm = snap(lambda c: refkit.dog(c, 160, 300, 200, 0.0, "calm"))
    sad = snap(lambda c: refkit.dog(c, 160, 300, 200, 0.0, "sad"))
    assert (calm != sad).any()
    assert (snap(lambda c: refkit.dog_lie(c, 160, 300, 120)) != 255).any()
    a = snap(lambda c: refkit.bust(c, 160, 320, 300, "sad", hand=True))
    b = snap(lambda c: refkit.bust(c, 160, 320, 300, "happy", style="long"))
    assert (a != b).any()
    for fn in (lambda c: refkit.station(c, 20, 300, 280, night=1.0), lambda c: refkit.train_front(c, 160, 300, 200),
               lambda c: refkit.city_street(c, 320, 320, t=1.0, drift=3.0)):
        assert (snap(fn) != 255).any()


def test_refkit_elements_render_through_json_spec():
    from shorts.flat import explainer
    assert {"akita", "bust", "station", "train_front", "city_street"} <= set(explainer.PROPS)
