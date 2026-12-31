"""開発者はカット別の余白、補正範囲、投影と保存後の再検査を比較します。"""

from copy import deepcopy

import numpy as np
import pytest

from astra_dance.camera import camera_track, check_camera
from astra_dance.framing import adjust_camera, validate_requirements
from astra_dance.io import encode
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.validation import validate


def gesture(rig, score, inline=False):
    shot = dict(beat=4, mode="medium")
    if inline:
        shot.update(required=["hands"], margin_px={"top": 25})
    plan = plan_choreography(score, {"shots": [dict(beat=0, mode="full"), shot, dict(beat=8, mode="medium")]})
    m = generate_motion(plan, rig)
    first = np.searchsorted(m["beat"], 5)
    m["positions"]["r_tip"][first:first + 5, 2] = rig["height"] * 1.35
    return m, int(first)


def test_camera_opt_in_preserves_practice_footage(rig, score):
    m, f = gesture(rig, score)
    a = check_camera(m)
    assert "hands" not in a["shots"][1]["clipped"] and a["shots"][1]["visible"]["hands"] < 1
    assert a["mesh"]["status"] == "untested"
    assert a["adjustments"] == []
    req = {"rules": [dict(shot=2, required=["hands"], margin_px={"top": 25})]}
    assert validate(req, "framing")
    r = check_camera(m, requirements=req)
    assert validate(r, "camera")
    issue = next(q for q in r["issues"] if q.get("edge") == "top" and q["frames"][0] <= f+1 <= q["frames"][1])
    assert issue["measured_px"] < 0 and issue["part"] == "hands"
    assert not [q for q in r["issues"] if q["code"] == "feet" and q["mode"] == "medium"]
    original = encode(m)
    out = adjust_camera(m, r)
    assert encode(m) == original
    for field in ("root", "rotations", "positions", "beat", "contact", "targets"):
        assert encode(m[field]) == encode(out[field])
    assert m["plan_id"] != out["plan_id"]
    assert out["plan"]["shots"][0] == m["plan"]["shots"][0]
    assert out["plan"]["shots"][2] == m["plan"]["shots"][2]
    result = check_camera(out, requirements=req)
    assert result["adjustments"] == []
    assert result["shots"][1]["required"][0]["minimum_px"]["top"] >= 25
    with pytest.raises(ValueError):
        adjust_camera(out, r)


def test_inline_or_absolute_beats(rig, score):
    m, f = gesture(rig, score, inline=True)
    a = check_camera(m)
    assert a["adjustments"][0]["shot"] == 2
    assert validate(m["plan"], "plan") == "plan"
    other = {"rules": [dict(beats=[4, 5], required=["l_tip"]), dict(beats=[5, 8.5], required=["r_tip"])]}
    r = check_camera(m, requirements=other)
    windows = r["shots"][1]["required"]
    assert windows[0]["frames"][1] == f and windows[1]["frames"][0] == f + 1
    assert r["shots"][2]["required"][0]["frames"][0] == r["shots"][1]["frames"][1] + 1


def test_opt_in_animated_shift_limits_lead_room_and_handles_second_request(rig, score):
    m, f = gesture(rig, score)
    req = dict(ease_seconds=.2, rules=[dict(shot=2, beats=[5, 5.25], required=["r_tip"], margin_px=20)])
    assert validate(req, "framing")
    report = check_camera(m, requirements=req)
    a, b = report["shots"][1]["frames"]
    assert any(lo <= f+1 <= hi for lo, hi in report["shots"][1]["required"][0]["clipped_frames"])
    result = adjust_camera(m, report)
    assert validate(result["plan"], "plan")
    shift = camera_track(result, 1280, 720)["optics"][:, 1]
    assert shift[f] > 0 and shift[a-1] == shift[b-1] == 0
    assert np.any((shift > 0) & (shift < shift[f] - 1.e-8))
    assert not check_camera(result, requirements=req)["adjustments"]
    req["rules"][0]["margin_px"] = 42
    other = adjust_camera(result, check_camera(result, requirements=req))
    assert not check_camera(other, requirements=req)["adjustments"]
    assert other["plan"]["shots"][1]["frame_adjust"][1] > shift[f]


@pytest.mark.parametrize("value", [-1, True, 31, "0.5", None])
def test_invalid_ease_seconds(value):
    with pytest.raises(ValueError):
        validate_requirements(dict(ease_seconds=value, rules=[dict(shot=1, required=["hands"])]))


@pytest.mark.parametrize("window", [[.3,.1,.4,.5], [-1,0,.5,.6], [0,.1,.6,.6], [0,True,1,1], [.4,.4,.6,.7]])
def test_invalid_shift_window(window):
    from astra_dance.camera import validate_shots
    with pytest.raises(ValueError):
        validate_shots([dict(beat=0, mode="medium", frame_adjust=[0., .1, 1.], shift_window=window)], 8)


@pytest.mark.parametrize("width,height", [(1920, 1080), (720, 1280), (720, 720)])
def test_correct_opposing_edges_in_one_take(rig, score, width, height):
    m, f = gesture(rig, score)
    m["positions"]["r_tip"][f, 0] = rig["height"] * .82
    m["positions"]["l_tip"][f, 0] = -rig["height"] * .88
    req = {"rules": [dict(shot=2, required=["hands"], margin_px=16)]}
    r = check_camera(m, width, height, requirements=req)
    assert r["adjustments"][0]["frame_adjust"][2] > 1
    out = adjust_camera(m, r)
    assert check_camera(out, width, height, requirements=req)["adjustments"] == []
    track = camera_track(out, width, height)
    a, b = r["shots"][1]["frames"]
    assert not np.ptp(track["optics"][a-1:b], axis=0).any()
    np.testing.assert_array_equal(track["optics"][a-2], [0., 0., 1.])
    np.testing.assert_array_equal(track["optics"][b], [0., 0., 1.])


def test_incomplete_mesh_is_not_a_pass(rig, score, monkeypatch):
    m, _ = gesture(rig, score)
    req = dict(rules=[dict(shot=2, required=["palm"])], regions={"palm": {"objects": ["skin"]}})
    with pytest.raises(ValueError, match="--model"):
        check_camera(m, requirements=req)

    def empty(*args, screen_regions, **kw):
        return {"screen_regions": {"palm": {f: dict(vertices=0, missing=["hand"]) for f in screen_regions["schedule"]}}}

    monkeypatch.setattr("astra_dance.production._apply", empty)
    r = check_camera(m, requirements=req, model="unused.blend")
    assert r["mesh"]["status"] == "untested"
    assert r["shots"][1]["required"][0]["minimum_px"] is None
    assert any(i["code"] == "unmeasured" for i in r["issues"])
    with pytest.raises(ValueError):
        adjust_camera(m, r)


@pytest.mark.parametrize("rule", [
    dict(shot=True), dict(shot=-1), dict(beats=[2, 2]), dict(beats=[1, 0]), dict(shot=1, required=[]),
    dict(shot=7, margin_px=-1), dict(shot=4, margin_px={"upper": 1}), dict(margin_px=1), dict(shot=2, bad=3),
])
def test_invalid_rules(rule):
    with pytest.raises(ValueError):
        validate_requirements({"rules": [dict({"required": ["hands"]}, **rule)]})


def test_invalid_shot_and_mesh(rig, score):
    m, _ = gesture(rig, score)
    for args in (dict(shot=4), dict(shot=1, required=["absent"]), dict(beats=[3, 24]),
                 dict(shot=1, beats=[7, 8]), dict(shot=1, margin_px=500)):
        with pytest.raises(ValueError):
            check_camera(m, requirements={"rules": [dict({"required": ["hands"]}, **args)]})
    q = deepcopy(m["plan"]["shots"])
    q[1]["frame_adjust"] = [0, 1, 0.1]
    with pytest.raises(ValueError, match="frame_adjust"):
        plan_choreography(score, {"shots": q})
