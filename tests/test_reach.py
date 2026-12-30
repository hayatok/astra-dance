"""試験は腰を下げて脚を届かせるときの高さの急変と、接地誤差を測ります。"""

from pathlib import Path

import numpy as np
import pytest

from astra_dance.assessment import derivative
from astra_dance.io import read
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.rig import Skeleton
from studies.open_motion import variant


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_pelvis_decelerates_before_step_reaches_extension(rig, fps):
    directory = Path(__file__).resolve().parents[1] / "examples" / "accent"
    plan = plan_choreography(read(directory / "score.json"), variant(read(directory / "intent.json"), "steps"))
    m = generate_motion(plan, rig, fps=fps)
    sk = Skeleton(rig)
    p = m["positions"]
    # この作例では、5 拍目の終わりに飛び出す腰の躍度を現行の要確認値の半分以下に保ちます。
    assert max(derivative(m["root"] / sk.leg, fps, 3)) < 1100
    for s in ("l", "r"):
        ankle = p[s + "_foot"]
        edge = np.linalg.norm(ankle - p[s + "_thigh"], axis=1)
        assert edge.max() <= .988 * sum(sk.legs[s]) + 1.e-6
        np.testing.assert_allclose(ankle, m["targets"][s + "_foot"], atol=2.e-6)

def test_separate_pre_and_post_rock(rig):
    from astra_dance.music import make_score
    from astra_dance.rock import offsets
    from astra_dance.validation import validate

    step = dict(side="l", beat=3., x=.23, front=.21, air=.8, roll=[11, -8], rock=[.35, .17])
    score = make_score(120, 8)
    intent = {"footprints": [step]}
    validate(intent, "intent")
    p = plan_choreography(score, intent)
    validate(p, "plan")
    angles = offsets(p, np.array([1.85, 1.92, 2.2, 3., 3.1, 3.17, 3.19]))["l"]
    assert angles[1] > 0 > angles[4]
    np.testing.assert_allclose(np.degrees(angles[[0, 2, 3, 5, 6]]), [0., 11., -8., 0., 0.], atol=1.e-9)
    m = generate_motion(p, rig, fps=60)
    assert m["positions"]["l_foot"][78, 2] > m["positions"]["l_foot"][66, 2]
    assert not any(m["contact"]["l"][67:90])


@pytest.mark.parametrize("rock", [None, [], [.18], [.17, .27, .3], [.14, .09], [1.1, .11], [True, .21]])
def test_validate_rock_durations(rock):
    from astra_dance.music import make_score
    from astra_dance.validation import validate

    step = dict(side="l", beat=3., x=.23, front=.1, air=.8, roll=[15, -4], rock=rock)
    with pytest.raises(ValueError):
        plan_choreography(make_score(120, 8), {"footprints": [step]})
    with pytest.raises(ValueError):
        validate({"footprints": [step]}, "intent")


def test_conflict_before_lift_depends_on_rock_side():
    from astra_dance.music import make_score

    score = make_score(120, 8)
    step = dict(side="l", beat=3., x=.23, front=.1, air=.8, roll=[12, -6], rock=[.35, .18])
    intent = {"footprints": [step], "heel_lifts": [dict(side="l", beat=3.61, rise=.4)]}
    plan_choreography(score, intent)
    with pytest.raises(ValueError, match="かかと"):
        step["rock"] = [.18, .35]
        plan_choreography(score, intent)


def test_rock_symmetry_and_noop(rig):
    from astra_dance.music import make_score

    score = make_score(120, 8)
    step = dict(side="l", beat=3., x=.23, front=.1, air=.8)
    def move(**kw):
        plan = plan_choreography(score, dict(footprints=[dict(step, **kw)]))
        return generate_motion(plan, rig)["positions"]["l_foot"]
    np.testing.assert_array_equal(move(roll=[0., 0.]), move())
    np.testing.assert_array_equal(move(roll=[12., -5.], rock=.3), move(roll=[12., -5.], rock=[.3, .3]))
