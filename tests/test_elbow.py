"""試験は保存した回転から腕を復元し、肘の移動と手首の誤差を別々に検査します。"""

import json
from copy import deepcopy

import numpy as np
import pytest
from conftest import mannequin
from scipy.spatial.transform import Rotation

from astra_dance.io import encode, fingerprint
from astra_dance.kinematics import T, dot, norm, project, reconstruct, unit
from astra_dance.motion import generate_motion, retarget
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.refine import refine, refine_protected
from astra_dance.rig import Skeleton, map_rig
from astra_dance.validation import validate


@pytest.fixture(scope="module")
def take():
    plan = plan_choreography(make_score(120, 8), {"style": "kpop", "phrasing": "full"})
    return generate_motion(plan, map_rig(mannequin()))


def edit(motion, side="l", **options):
    return refine(motion, fix="elbow", joint=side + "_forearm", frames=(25, 96), fade=8, **options)


@pytest.mark.parametrize("side,sign", [("l", 1), ("r", -1)])
def test_replayed_pose_and_interval(take, side, sign):
    original = fingerprint(take)
    changed = edit(take, side, degrees=[15])
    assert fingerprint(take) == original
    saved = json.loads(encode(changed))
    assert validate(saved, "motion") == "motion"
    sk = Skeleton(take["rig"])
    arm, fore, hand = (sk.roles[side + "_" + name] for name in ("upper_arm", "forearm", "hand"))
    before, after = (reconstruct(sk, m["root"], m["rotations"], m["fps"]) for m in (take, saved))
    assert norm(after.pos[hand] - before.pos[hand]).max() < 1e-7
    assert Rotation.from_matrix(T(before.delta[hand]) @ after.delta[hand]).magnitude().max() < 1e-7
    axis = unit(before.pos[hand] - before.pos[arm])
    a, b = (project(body.pos[fore] - body.pos[arm], axis) for body in (before, after))
    angle = sign * np.rad2deg(np.arctan2(dot(axis, np.cross(a, b)), dot(a, b)))
    np.testing.assert_allclose(angle[32:88], 15, atol=0.0001)
    assert 0 < angle[24] < angle[25] < 15
    assert 0 < angle[95] < angle[94] < 15
    assert np.array_equal(changed["root"], take["root"])
    outside = np.r_[0:24, 96 : take["frames"]]
    for key, allowed in (
        ("rotations", {arm, fore, hand}),
        ("positions", {side + "_forearm"}),
        ("targets", set()),
        ("contact", set()),
    ):
        for name, data in take[key].items():
            check = outside if name in allowed else slice(None)
            assert np.array_equal(data[check], changed[key][name][check])


def test_twist_split_and_retarget(take):
    variants = [edit(take, degrees=-18, forearm_share=s) for s in (0, 0.5, 1)]
    a, b, c = (v["changes"][0]["result"] for v in variants)
    assert a["max_forearm_twist_deg"] < 0.0001 and c["max_wrist_twist_deg"] < 0.0001
    assert a["max_wrist_twist_deg"] == pytest.approx(c["max_forearm_twist_deg"], abs=0.0001)
    assert b["max_wrist_twist_deg"] == pytest.approx(b["max_forearm_twist_deg"], abs=0.0001)
    assert b["max_wrist_twist_deg"] > 1
    other = map_rig(mannequin(named=False, a_pose=True, arm=0.8, size=1.2, turn=35))
    expected = edit(retarget(take, other), degrees=-18, forearm_share=0.5)
    assert fingerprint(retarget(variants[1], other)) == fingerprint(expected)


def test_limit_or_protection_keeps_original(take):
    locked = deepcopy(take)
    name = locked["rig"]["roles"]["l_hand"]
    locked["rig"]["bones"][name]["constraints"].append(
        {
            "type": "LIMIT_ROTATION",
            "space": "LOCAL",
            "order": "XYZ",
            "influence": 1.0,
            "mute": False,
            "degrees": {"y": [-0.01, 0.01]},
        }
    )
    original = fingerprint(locked)
    with pytest.raises(ValueError, match="フレーム目.*制約"):
        edit(locked, degrees=25, forearm_share=0.0)
    assert original == fingerprint(locked)
    result, decision = refine_protected(
        take,
        fix="elbow",
        joint="l_forearm",
        frames=(35, 42),
        degrees=12,
        forearm_share=0.2,
        protection={"rules": [{"beats": [2, 3], "side": "l"}]},
    )
    assert not decision["accepted"] and fingerprint(result) == fingerprint(take)


@pytest.mark.parametrize("angle,share", [(None, 0.5), (61, 0.5), ([1, 2, 3], 0.5), (12, -1), (12, np.nan)])
def test_bad_request(take, angle, share):
    with pytest.raises(ValueError):
        edit(take, degrees=angle, forearm_share=share)
