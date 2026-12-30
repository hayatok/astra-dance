"""試験は骨盤からの前傾と胸の独立した回転、足の位置、左右反転の関係を調べます。"""

from pathlib import Path

import numpy as np
import pytest

from astra_dance.io import read
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.tracks import layers, lower_body, timeline, upper_body
from test_schema import validator


def test_planted_hinge(rig):
    from astra_dance.rig import Skeleton

    folder = Path(__file__).resolve().parents[1] / "examples" / "hinge"
    score, intent = read(folder / "score.json"), read(folder / "intent.json")
    validator("intent").validate(intent)
    phases = []
    for variation in (0, 1):
        plan = plan_choreography(score, intent, variation=variation)
        validator("plan").validate(plan)
        phases.append([x["hinge"] for x in plan["body"] if "hinge" in x])
        bent = generate_motion(plan, rig)
        for row in plan["body"]:
            row.pop("hinge", None)
        same = generate_motion(plan, rig)
        assert bent["plan"] != same["plan"]
        assert bent["rig"]["bones"] is not rig["bones"]
        assert min(bent["positions"]["head"][:, 2]) + .05 * Skeleton(rig).leg < min(same["positions"]["head"][:, 2])
        for s in "lr":
            assert np.array_equal(bent["contact"][s], same["contact"][s])
            np.testing.assert_allclose(bent["positions"][s + "_foot"], same["positions"][s + "_foot"], atol=1.e-5)
        assert evaluate(bent)["summary"]["errors"] == 0
    assert phases[0] == phases[1]


def test_chest_and_hip_turn_together_on_a_hold(rig):
    from astra_dance.rig import Skeleton

    results = []
    for angle in (0, 23):
        score = make_score(120, 8)
        intent = dict(footwork="sway", body=[dict(beat=0, hinge=0), dict(beat=3, hinge=angle), dict(beat=7, hinge=0)])
        p = plan_choreography(score, intent)
        _, beat, rate = timeline(p, 60)
        fields = layers(p, beat, 60)
        lo = lower_body(p, Skeleton(rig), beat, 60, fields)
        up = upper_body(p, beat, rate, 60, fields)
        results.append(up["pitch"] - lo["pitch"])
    np.testing.assert_allclose(*results, atol=1.e-8)


@pytest.mark.parametrize("angle", [None, False, 51, -21])
def test_bad_angle(angle):
    with pytest.raises(ValueError, match="hinge"):
        plan_choreography(make_score(120, 8), dict(body=[dict(beat=1, hinge=angle)]))
