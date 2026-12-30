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
from astra_dance.quality import evaluate
from astra_dance.refine import motion_id, refine
from astra_dance.rig import Skeleton
from astra_dance.support_edit import (
    _interval,
    _nearby_short,
    _preserved,
    _regression,
    _verify,
    apply_support,
    propose_support,
)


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


def _two_accents(rig):
    score = make_score(96, 12)
    score["sections"][0]["energy"] = 0.56
    plan = plan_choreography(score, {"footwork": "still"})
    push = {10: 0.125, 11: 0.125, 17: -0.145}
    plan["body"] = [{"beat": i / 4, "push": push.get(i, 0.0)} for i in range(33)]
    return generate_motion(plan, rig)


def test_stronger_short_peak_does_not_mask_the_review(rig):
    m = _two_accents(rig)
    digest = fingerprint(m)
    result = propose_support(m, start_beat=0, end_beat=8, height_m=1.7, limit=2)
    assert 1 <= len(result["candidates"]) <= 2 and result["trials"] <= 9
    assert result["before"]["review_frames"] == [[80, 82]]
    assert result["before"]["short_frames"] == [[50, 51]]
    before = inspect_support(m, height_m=1.7, details=True)
    windows = [c["preservation"]["windows"][0] for c in result["candidates"]]
    assert any(all(w["after"][k] >= w["before"][k] for k in ("depth_legs", "speed_legs_s")) for w in windows)
    for candidate in result["candidates"]:
        q = apply_support(m, json.loads(encode(result)), candidate=candidate["id"])
        after = inspect_support(q, height_m=1.7, details=True)
        for i, j in ((79, 82), (49, 51)):
            old, new = (np.asarray(x["trace"]["floor"][i:j]) for x in (before, after))
            assert old.max() - new.max() >= 0.005
            assert np.clip(new - 0.1, 0, None).sum() <= 0.92 * np.clip(old - 0.1, 0, None).sum()
        assert len(candidate["preservation"]["windows"]) == 3
        assert candidate["preservation"]["planted_legs"] <= 0.0005
        assert candidate["preservation"]["upper_relative_legs"] <= 0.0002
        np.testing.assert_array_equal(q["root"][m["beat"] > 8], m["root"][m["beat"] > 8])
        for side in "lr":
            np.testing.assert_array_equal(q["contact"][side], m["contact"][side])
    assert fingerprint(m) == digest


def test_rejects_improvement_only_at_the_short_peak(rig):
    m = _two_accents(rig)
    plan = deepcopy(m["plan"])
    plan["body"][10]["push"] = 0.1196
    q = generate_motion(plan, rig)
    before = inspect_support(m, height_m=1.7, details=True)
    after = inspect_support(q, height_m=1.7, details=True)
    assert before["trace"]["floor"][79:82] == after["trace"]["floor"][79:82]
    assert before["summary"]["peak_lower_legs"] - after["summary"]["peak_lower_legs"] > 0.005
    reason, _ = _verify(m, q, _interval(m, 0, 8), before, evaluate(m)["issues"], Skeleton(rig).leg, 1.7)
    assert reason == "weak"


def test_short_peaks_need_a_local_sustained_target(rig):
    m = _two_accents(rig)
    before = inspect_support(m, height_m=1.7, details=True)
    assert _nearby_short(m, _interval(m, 0, 8), before)
    assert not _nearby_short(m, _interval(m, 0, 4), before)
    assert not _nearby_short(m, (50, 100), before)
    assert propose_support(m, start_beat=0, end_beat=4, height_m=1.7)["trials"] == 0
    distant = {**m, "beat": m["beat"] * 2}
    assert not _nearby_short(distant, (0, 100), before)
    before["trace"]["floor"][80] += 0.05
    assert not _nearby_short(m, (0, 100), before)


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
