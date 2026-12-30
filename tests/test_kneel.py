"""試験は膝を固定する期間の高さと移動、時刻の競合と方向の反転を確認します。"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from astra_dance.io import read
from astra_dance.motion import generate_motion, validate_motion
from astra_dance.plan import plan_choreography, validate_plan
from astra_dance.quality import evaluate
from astra_dance.rig import Skeleton, map_rig
from conftest import mannequin
from test_schema import validator


def load_case():
    folder = Path(__file__).resolve().parents[1] / "examples" / "low"
    return read(folder / "score.json"), read(folder / "intent.json")


@pytest.mark.parametrize("fps,size,length", [(24, .83, 1.12), (30, 1., 1.), (60, 1.22, .89)])
@pytest.mark.parametrize("variation,side", [(0, "r"), (1, "l")])
def test_fixed_axis_and_mirror(fps, size, length, variation, side):
    score, intent = load_case()
    validator("intent").validate(intent)
    plan = plan_choreography(score, intent, variation=variation)
    validator("plan").validate(plan)
    original = deepcopy(plan)
    rig = map_rig(mannequin(size=size, leg=length, turn=.75))
    m = generate_motion(plan, rig, fps=fps)
    validate_motion(m)
    event = plan["kneels"][0]
    assert plan == original and event["side"] == side
    mask = (m["beat"] >= event["beat"]) & (m["beat"] < event["beat"] + event["hold"])
    axis = m["positions"][side + "_shin"][mask]
    np.testing.assert_allclose(axis[:, 2], Skeleton(rig).leg * event["height"], atol=.00001)
    assert np.ptp(axis, axis=0).max() < .00001
    q = evaluate(m)
    validator("report").validate(q)
    assert q["metrics"][side + "_knee_height_mm"] < .01
    assert q["metrics"][side + "_knee_slide_mm"] < .01


@pytest.mark.parametrize("value", [
    None, 0, [None], [{}], [dict(beat=1.5, side="l")],
    [dict(beat=3., side="r", lower=2.)], [dict(beat=3., side="r", opening=37)],
    [dict(beat=3., side="r", hold=2.9)], [dict(beat=3., side="r", tilt=True)],
    [dict(beat=3., side="r", other=True)], [dict(beat=3., side="r")] * 2
])
def test_illegal_time_or_parameter(value):
    plan = plan_choreography(*load_case())
    with pytest.raises(ValueError):
        validate_plan(dict(plan, kneels=value))


def test_other_foot_cannot_leave_or_pivot():
    plan = plan_choreography(*load_case())
    with pytest.raises(ValueError, match="踏み替え"):
        validate_plan(dict(plan, footprints=[dict(side="l", beat=3., x=.2, front=.2)]))
    with pytest.raises(ValueError, match="下げない側"):
        validate_plan(dict(plan, heel_lifts=plan["heel_lifts"] + [dict(beat=4., side="l")]))
    with pytest.raises(ValueError, match="heel_lifts"):
        validate_plan(dict(plan, heel_lifts=[]))


def test_unplanned_leg_edit(rig):
    plan = plan_choreography(*load_case())
    plan["edits"] = [dict(beat=4., joint="r_thigh", degrees=[17., 11., 0.], radius=.6)]
    q = evaluate(generate_motion(plan, rig))
    assert q["summary"]["counts"]["knee_slide"] >= 1
    assert q["summary"]["counts"]["knee_height"] >= 1
    assert q["metrics"]["r_knee_slide_mm"] > 10.
    assert all(i["part"] == "r_shin" for i in q["issues"] if i["code"].startswith("knee_"))


def test_top_level_and_no_implicit_steps(rig):
    from astra_dance.music import make_score
    intent = dict(footwork="sway", stance={"r": [-.17, -.65, -2], "l": [.21, .26, 12]},
                  heel_lifts=[dict(beat=2., side="r", angle=48., hold=3.)],
                  kneels=[dict(beat=3., side="r")])
    plan = plan_choreography(make_score(120, 8), intent)
    assert plan["kneels"] == intent["kneels"]
    validate_motion(generate_motion(plan, rig))
