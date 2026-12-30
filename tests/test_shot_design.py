"""試験は同じ振り付けで各種のカメラ指示を比較し、動作が変化しないことを確認します。"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from astra_dance.camera import camera_track
from astra_dance.io import encode, fingerprint, read
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.shot_design import apply_shots, assess_shots, design_shots, reassess_shots


def _motion(rig, score, **kwargs):
    return generate_motion(plan_choreography(score, kwargs), rig)


def test_same_motion_deterministic_and_compatible(rig, score):
    m = _motion(rig, score, shots=[{"beat": 0, "mode": "full", "span": 0.27, "protect": False}])
    original = fingerprint(m)
    p = design_shots(m, 360, 640)
    assert fingerprint(m) == original
    assert encode(p) == encode(design_shots(m, 360, 640))
    assert p["before"]["clipped_frames"] > 0
    assert p["after"]["clipped_frames"] == 0
    assert assess_shots(m, p) == p["after"]
    result = apply_shots(m, p)
    assert result["plan_id"] == fingerprint(result["plan"]) != m["plan_id"]
    assert fingerprint({**result, "plan": m["plan"], "plan_id": m["plan_id"]}) == original
    assert result["plan"] == {**m["plan"], "shots": p["shots"]}
    assert result["plan"]["shots"] is not p["shots"]
    assert fingerprint(m) == original
    track = camera_track(result, 360, 640)
    assert [s["frames"] for s in track["shots"]] == [s["frames"] for s in p["decisions"]]
    assert sum(b - a + 1 for s in track["shots"] for a, b in s["near_face"]) == p["after"]["near_face_frames"]
    assert [s["near_face_parts"] for s in p["decisions"]] == [s["near_face_parts"] for s in track["shots"]]


def test_direction_for_forward_kicks_and_fixed_camera(rig):
    steps = [
        {"beat": b, "side": s, "x": x, "front": 0, "air": 0.84, "lift": 0.18, "swing": [0, 0.57], "pitch": 12}
        for b, s, x in [(2, "l", 0.14), (4, "r", -0.14), (6, "l", 0.14)]
    ]
    m = _motion(rig, make_score(120, 8), footprints=steps, shots=[{"beat": 0, "mode": "full", "angle": 0}])
    brief = {"focus": "feet", "pace": "flow"}
    p = design_shots(m, brief=brief)
    assert p["after"]["kick_projection"] > p["before"]["kick_projection"] + 0.2
    assert p["after"]["facing_share"] > 0.8 and p["after"]["full_share"] == 1.0
    locked = design_shots(m, brief={**brief, "angle": 0})
    assert all(c["angle"] == 0 for c in locked["shots"])
    assert locked["after"]["kick_projection"] == locked["before"]["kick_projection"]


def test_guide_boundaries_and_priority(rig, score):
    m = _motion(rig, score)
    rules = {
        "pace": "flow",
        "focus": "full",
        "guides": [
            {"start": 2.5, "end": 5, "focus": "face", "angle": -32},
            {"start": 5, "end": 8, "focus": "arms", "angle": 12},
        ],
    }
    p = design_shots(m, brief=rules)
    by_beat = {s["beat"]: s for s in p["shots"]}
    assert by_beat[2.5]["mode"] == "portrait" and by_beat[2.5]["angle"] == -32
    assert by_beat[5]["mode"] == "medium" and by_beat[5]["angle"] == 12
    assert by_beat[0]["mode"] == by_beat[8]["mode"] == "full"
    assert p["after"]["clipped_frames"] == 0
    assert p["after"]["full_share"] < 1.0
    assert len(design_shots(m, brief={"pace": "rapid"})["shots"]) > len(
        design_shots(m, brief={"pace": "flow"})["shots"]
    )


def test_manual_reassessment_discards_superseded_fields(rig, score):
    m = _motion(rig, score)
    p = design_shots(m)
    manual = {
        **p,
        "width": 540,
        "height": 960,
        "shots": [{"beat": 0, "mode": "full", "span": 0.3, "protect": False}],
        "before": {},
        "after": {},
        "warnings": ["obsolete"],
        "decisions": [],
    }
    refreshed = reassess_shots(m, manual)
    assert refreshed["before"] == design_shots(m, 540, 960)["before"]
    assert refreshed["after"] == assess_shots(m, manual)
    assert "obsolete" not in refreshed["warnings"]
    shot = refreshed["decisions"][0]
    assert shot["focus"] == "manual" and shot["clipped"]
    assert sum(b - a + 1 for a, b in shot["clipped"]) == refreshed["after"]["clipped_frames"]
    assert manual["decisions"] == [] and manual["warnings"] == ["obsolete"]
    assert manual["shots"] == refreshed["shots"] and manual["shots"] is not refreshed["shots"]
    low = reassess_shots(
        m, {**p, "shots": [{"beat": 0, "mode": "full", "center": 0.15, "span": 2, "tilt": -25}]}
    )
    assert any("床" in message for message in low["warnings"])
    with pytest.raises(ValueError):
        apply_shots(m, {**p, "motion_id": "other"})
    for shots in (
        [],
        [{"beat": 0.1, "mode": "full"}],
        [{"beat": 0, "mode": "full", "anlge": 10}],
        [{"beat": 0, "mode": "full"}, {"beat": 0.001, "mode": "medium"}, {"beat": 0.002, "mode": "full"}],
    ):
        with pytest.raises(ValueError):
            reassess_shots(m, {**p, "shots": shots})


def test_no_unrequested_cuts_during_choreographed_actions(rig):
    folder = Path(__file__).parents[1] / "examples" / "turn"
    m = _motion(rig, read(folder / "score.json"), **read(folder / "intent.json"))
    p = design_shots(m, brief={"pace": "rapid"})
    assert p["after"]["cuts_in_action"] == p["after"]["cuts_on_hold"] == 0
    onset = m["plan"]["spins"][0]["beat"]
    forced = design_shots(m, brief={"guides": [{"start": onset, "end": onset + 1, "focus": "full"}]})
    assert forced["after"]["cuts_in_action"] == 2
    assert any("旋回" in text for text in forced["warnings"])


def test_invalid_brief_and_old_motion(rig, score):
    m = _motion(rig, score)
    for brief in (
        "face",
        {"pace": "fast"},
        {"angle": True},
        {"angle": float("nan")},
        {"focus": "hands"},
        {"guides": [{"start": 0, "end": 4}, {"start": 2, "end": 3}]},
        {"guides": [{"start": 1, "end": 17}]},
        {"guides": [{"start": 0.1, "end": 0.101}]},
        {"guides": [{"start": 2, "end": 4, "angl": 10}]},
    ):
        with pytest.raises(ValueError):
            design_shots(m, brief=brief)
    with pytest.raises(ValueError):
        design_shots(m, 721, 1280)
    old = deepcopy(m)
    old["positions"].pop("look", None)
    assert any("推定" in warning for warning in design_shots(old)["warnings"])
    old["positions"].pop("face")
    with pytest.raises(ValueError):
        design_shots(old)


def test_front_and_back_of_torso_are_different(rig):
    # 試験は投影の計算を分離するため、関節位置だけを変更した人工の入力を用意します。
    m = _motion(rig, make_score(120, 4))
    pos = m["positions"]
    scale = rig["height"]
    center = np.mean([pos[s + "_" + j] for s in "lr" for j in ("upper_arm", "thigh")], axis=0)
    hand = center.copy()
    hand[:, 1] -= scale * 0.18
    hand[7:18, 1] += scale * 0.36
    for part in ("tip", "hand"):
        pos["l_" + part] = hand
        pos["r_" + part] = center + np.array([-0.2, -0.15, 0]) * scale
    original = design_shots(m, brief={"focus": "full", "angle": 0})
    p = reassess_shots(m, {**original, "shots": [{"beat": 0, "mode": "full", "angle": 0, "tilt": 0}]})
    assert p["after"]["behind_body_frames"] == 11
    assert p["decisions"][0]["behind_body"] == [[8, 18]]
    assert any("behind_body" in message for message in p["warnings"])
