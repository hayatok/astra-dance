"""試験は手動で与えた着地点と、次のフレーズに引き渡す接地状態を調べます。"""

import numpy as np
import pytest

from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.rig import Skeleton
from test_schema import validator


def entry(beat=1.5, **kw):
    return dict(beat=beat, side="l", x=.27, front=.16, **kw)


def test_syncopation_and_landing(rig):
    intent = {"footwork": "march", "footprints": [entry(air=.5), dict(beat=3.,side="r",x=-.14,front=0.,yaw=-12)]}
    score = make_score(120,16)
    score["sections"] = [dict(name="A",start=0,end=16,role="chorus",energy=.5)]
    plan = plan_choreography(score, intent)
    validator("intent").validate(intent)
    validator("plan").validate(plan)
    m = generate_motion(plan,rig,fps=40)
    assert list(np.where(np.asarray(m["contact"]["l"])[:160]==0)[0]) == list(range(21,30))
    assert np.all(m["contact"]["r"][60:160])
    assert not np.all(m["contact"]["r"][160:])
    foot = m["targets"]["l_foot"]
    assert np.allclose(foot[30:160,:2], Skeleton(rig).leg*np.array([.27,-.16]),atol=1e-6)


def test_syncopated_targets_are_not_rounded(rig):
    score=make_score(120,4)
    plan=plan_choreography(score,dict(footprints=[entry(1.5,air=.5)]))
    m=generate_motion(plan,rig,fps=40)
    landing=evaluate(m)["timing"]["landing"]
    assert landing["n"]==1
    assert landing["absolute_p90_beats"]<.1


@pytest.mark.parametrize("steps", [
  [entry(.3)], [entry(beat=16.)], [entry(1.),entry(1.2)], [entry(8.2)], [entry(lift=1.)],
  [dict(side='c',x=.2,front=.05,beat=.9)], [entry()|{"x":1.9}], 2,
])
def test_invalid_footprints(score,steps):
    with pytest.raises(ValueError):
        plan_choreography(score,dict(footprints=steps))


def test_step_distance_and_sampling(score,rig):
    plan=plan_choreography(score,dict(footprints=[entry()|{"x":1.1}]))
    with pytest.raises(ValueError,match="間隔"):
        generate_motion(plan,rig)
    fast=make_score(280,4)
    p=plan_choreography(fast,dict(footprints=[entry(.24,air=.24)]))
    with pytest.raises(ValueError,match="fps"):
        generate_motion(p,rig,fps=12)
