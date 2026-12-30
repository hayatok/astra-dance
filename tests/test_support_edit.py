"""試験は腰の修正の影響範囲、事前の編集履歴と候補の再現性を確認します。"""

import json
from copy import deepcopy

import numpy as np
import pytest

from astra_dance.dynamic_support import inspect_support
from astra_dance.io import encode, fingerprint
from astra_dance.motion import generate_motion, retarget
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.refine import motion_id, refine
from astra_dance.support_edit import _preserved, _regression, apply_support, propose_support


def _turn(rig):
    score = make_score(168, 16)
    score["sections"][0]["energy"] = 0.56
    sequence = [
        (1.4, 0.69, 0.05, 0.88),
        (2.22, 0.44, 0.05, 0.62),
        (2.92, 0.92, 0.1, 0.54),
        (3.7, -0.06, 0.06, 0.54),
        (4.55, 0.17, -0.1, 0.62),
        (5.26, -0.44, -0.1, 0.62),
    ]
    steps = [
        {"beat": beat, "x": x, "front": front, "side": "lr"[i % 2], "air": air, "lift": 0.075}
        for i, (beat, x, front, air) in enumerate(sequence)
    ]
    intent = {
        "stance": {"l": [0.12, 0, 0], "r": [-0.12, 0, 0]},
        "footwork": "still",
        "stage_radius": 4,
        "footprints": steps,
    }
    return generate_motion(plan_choreography(score, intent), rig)


def test_history_and_exterior_are_preserved(rig):
    motion = refine(_turn(rig), fix="angle", frames=(1, 7), joint="head", degrees=[1.5, 0, -2])
    motion["annotation"] = {"saved": True}
    original = fingerprint(motion)
    result = propose_support(motion, start_beat=0, end_beat=8, height_m=1.7, limit=1)
    assert len(result["candidates"]) == 1
    first = result["candidates"][0]
    assert first["after"]["lower_peak_legs"] < result["before"]["lower_peak_legs"]
    assert all(0 <= op["beat"] <= 8 for op in first["edits"])
    revised = apply_support(motion, json.loads(encode(result)))
    assert revised["changes"] == motion["changes"]
    assert motion_id(retarget(revised, rig)) == motion_id(revised)
    assert revised["plan"]["hands"] == motion["plan"]["hands"]
    head = rig["roles"]["head"]
    np.testing.assert_array_equal(revised["rotations"][head], motion["rotations"][head])
    outside = motion["beat"] > 8
    assert outside.any()
    for field in ("positions", "rotations", "targets", "contact"):
        for key in motion[field]:
            np.testing.assert_array_equal(revised[field][key][outside], motion[field][key][outside])
    np.testing.assert_array_equal(revised["root"][outside], motion["root"][outside])
    for s in "lr":
        np.testing.assert_array_equal(revised["contact"][s], motion["contact"][s])
    assert inspect_support(revised, height_m=1.7)["motion_id"] == first["result_id"]
    revised["annotation"]["saved"] = False
    revised["plan"]["hands"][0]["beat"] = -1
    revised["changes"][0]["degrees"][0] = 10
    assert fingerprint(motion) == original


def test_unrecorded_edits_and_different_sources(rig):
    m = _turn(rig)
    result = propose_support(m, start_beat=0, end_beat=8, height_m=1.7, limit=1)
    assert result["candidates"]
    changed = deepcopy(result)
    changed["candidates"][0]["edits"][0]["key"] = "yaw"
    with pytest.raises(ValueError):
        apply_support(m, changed)
    for candidate in (False, 0, 2, -1):
        with pytest.raises(ValueError):
            apply_support(m, result, candidate)
    m["root"][10, 0] += 0.0005
    with pytest.raises(ValueError):
        apply_support(m, result)
    ignored = propose_support(m, start_beat=0, end_beat=8, height_m=1.7)
    assert ignored["trials"] == 0 and "再現" in ignored["warnings"][0]


def test_scope_and_no_issue(rig):
    m = generate_motion(plan_choreography(make_score(100, 16), {"footwork": "still"}), rig)
    for a, b in ((5, 4), (-0.1, 1), (0, 9), (0, 0), (10, 17), (True, 4), (0, float("nan"))):
        with pytest.raises(ValueError):
            propose_support(m, start_beat=a, end_beat=b)
    with pytest.raises(ValueError):
        propose_support(m, start_beat=0, end_beat=4, limit=5)
    result = propose_support(m, start_beat=2, end_beat=6)
    assert not result["candidates"] and result["trials"] == 0 and result["warnings"]
    with pytest.raises(ValueError):
        apply_support(m, result)


def test_declines_uniform_reductions_and_new_issues():
    original = {
        "width_legs": 0.48,
        "depth_legs": 0.32,
        "path_legs": 0.83,
        "speed_legs_s": 1.0,
        "acceleration_legs_s2": 3.5,
        "jerk_legs_s3": 42.0,
    }
    assert _preserved(original, {k: v * 0.95 for k, v in original.items()}) == "travel"
    assert _preserved(original, {**original, "jerk_legs_s3": 56.0}) == "abrupt"
    base = [
        {
            "code": "support",
            "part": "pelvis",
            "level": "review",
            "frames": [3, 5],
            "value": 0.37,
            "threshold": 0.29,
        }
    ]
    assert not _regression(base, [{**base[0], "frames": [4, 5], "value": 0.35}])
    for change in ({"frames": [4, 6]}, {"level": "error"}, {"value": 0.38}, {"part": "r_foot"}):
        assert _regression(base, [{**base[0], **change}])
