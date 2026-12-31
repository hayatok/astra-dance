"""試験は手足の合図、手作業で指定した歩幅と背骨の本数を変えて運動のつながりを調べます。"""

import numpy as np
import pytest

from conftest import mannequin
from astra_dance import torso_dynamics
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.rig import map_rig


def test_step_rolls_respect_cues():
    score = make_score(84, 32)
    score["sections"] = [dict(start=0, end=32, name="A", role="verse", energy=0.8)]
    first = plan_choreography(score)
    rolls = [q for q in first["footprints"] if q.get("roll")]
    assert rolls
    at = rolls[0]["beat"]
    plan = plan_choreography(score, {"phrasing": "staged", "cues": [{"beat": at, "r": "star"}]})
    assert "roll" not in next(q for q in plan["footprints"] if q["beat"] == at)
    assert next(h for h in plan["hands"] if h["beat"] == at)["r"] == "star"
    assert all(q["rock"][0] > 0 and q["roll"][0] > 0 for q in rolls)


@pytest.mark.parametrize("spines", [2, 3])
def test_chest_keeps_arrivals_and_root(spines, monkeypatch):
    data = mannequin()
    bones = data["bones"]
    parent = "Spine"
    for i in range(1, spines):
        bone = "Mid" + str(i)
        z = 1.16 + 0.23 * i / spines
        bones[bone] = dict(bones["Spine"], parent=parent, head=[0, 0, z], tail=[0, 0, z + 0.08])
        parent = bone
    for name in ("LeftCollar", "RightCollar", "Neck"):
        bones[name]["parent"] = parent
    rig = map_rig(data)
    score = make_score(84, 24)
    score["sections"] = [dict(start=0, end=24, name="test", role="chorus", energy=0.87)]
    plan = plan_choreography(score, {"sections": {"test": {"blocks": ["theme", "answer", "rise"]}}})
    new = generate_motion(plan, rig)
    monkeypatch.setattr(torso_dynamics, "follow", lambda *args: None)
    old = generate_motion(plan, rig)
    for k in ("l_foot", "r_foot", "pelvis"):
        np.testing.assert_array_equal(old["positions"][k], new["positions"][k])
    assert np.max(np.abs(old["positions"]["head"] - new["positions"]["head"])) > 0.001
    for side in "lr":
        weights = torso_dynamics._between(plan["hands"], new["beat"], side, new["fps"])
        for k in ("face", side + "_tip"):
            np.testing.assert_array_equal(
                old["positions"][k][weights == 0], new["positions"][k][weights == 0]
            )
