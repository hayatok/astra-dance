"""試験は影の投影位置と、足裏の変形や離地を反映する入力値を調べます。"""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from astra_dance import quicklook


def _motion():
    return {
        "rig": {"height": 2, "front": [0, -1, 0], "origin": [0.0, 0.0, 0.4]},
        "positions": {
            "r_heel": [[-0.2, 0, 0.1], [-0.2, 0, 0.0], [-0.2, 0, 0.1]],
            "r_ball": [[0.2, 0, 0.0], [0.2, 0, 0.1], [0.2, 0, 0.0]],
        },
        "contact": {"r": [1, 1, 0]},
        "pivot": {"r": [1, -1, 0]},
    }


def test_heel_and_ball_are_projected_on_floor_and_contact_flags_do_not_snap():
    m = _motion()
    transform = np.eye(4)
    transform[1, 2] = 0.5
    first, second, third = [quicklook._foot(m, "r", f, transform) for f in (1, 2, 3)]
    assert first[0] == second[0]
    assert first[0][:2] == pytest.approx((0.5, 0.6))
    assert first[1][:3] == pytest.approx((0.4, 0.6, 0.05))
    assert first[2][:3] == pytest.approx((0.6, 0.6, 0.0))
    assert second[1][:3] == pytest.approx((0.4, 0.6, 0.0))
    assert second[2][:3] == pytest.approx((0.6, 0.6, 0.05))
    assert third == first


def test_measured_points_use_world_coordinates_and_do_not_move_the_broad_shadow():
    m = _motion()
    original = deepcopy(m)
    surface = np.array([[0.06, -0.12, 0.399], [0.2, -0.08, 0.442]])
    saved = surface.copy()
    a = quicklook._foot(m, "r", 1, np.eye(4))
    b = quicklook._foot(m, "r", 1, np.eye(4), surface)
    assert a[0] == b[0]
    assert b[1][:3] == pytest.approx((0.53, 0.44, 0.0))
    assert b[2][:3] == pytest.approx((0.6, 0.46, 0.021))
    np.testing.assert_array_equal(surface, saved)
    assert m == original
    behind = np.eye(4)
    behind[3] = [-10, 0, 0, 1]
    assert not np.any(quicklook._foot(m, "r", 1, behind, surface))


def _model():
    world = np.diag([2.0, 2.0, 2.0, 1.0])
    world[:3, 3] = [0.0, 0.3, 0.4]
    bones, pose = {}, {}
    for name, offset in [("ankle", 0.05), ("leg", 0.6)]:
        base = np.eye(4)
        base[2, 3] = offset
        bones[name] = SimpleNamespace(matrix_local=base)
        pose[name] = SimpleNamespace(matrix=base.copy())
    armature = SimpleNamespace(
        matrix_world=world, data=SimpleNamespace(bones=bones), pose=SimpleNamespace(bones=pose)
    )
    profile = _motion()["rig"]
    samples = [[0.0, y, -0.1, 0.25] for y in (-0.15, 0.0, 0.15)]
    profile.update(
        roles={"r_foot": "ankle", "r_shin": "leg"},
        bones={"ankle": {"head": [0.0, 0.3, 0.5]}},
        sole_profile={"r": {"status": "weighted", "samples": samples}},
    )
    return armature, profile


def test_weighted_shoe_follows_deformation_under_non_unit_object_transform():
    rig, profile = _model()
    saved = deepcopy(profile)
    calibration = quicklook._calibration(rig, profile, "r")
    before = quicklook._surface_points(rig, profile, calibration)
    assert before[0, 1] > 0.44 and before[1, 1] < 0.16
    np.testing.assert_allclose(before[:, 2], 0.4)
    rig.pose.bones["leg"].matrix[2, 3] += 0.02
    rig.pose.bones["ankle"].matrix[0, 3] += 0.08
    after = quicklook._surface_points(rig, profile, calibration)
    # すねが高さの 25%、足が横位置の 75% を受け持ち、物体の変換が長さを 2 倍にします。
    np.testing.assert_allclose(after, before + [0.12, 0.0, 0.01], atol=1e-12)
    assert saved == profile


def test_rigid_pivot_moves_continuously_and_preserves_the_lowest_point():
    rig, p = _model()
    samples = [[0.0, y, -0.1, 0.0] for y in (-0.15, 0.0, 0.15)]
    p["sole_profile"]["r"] = {"status": "rigid", "pivot_samples": samples}
    info = quicklook._calibration(rig, p, "r")
    path = []
    for angle in np.linspace(-0.35, 0.35, 701):
        c, s = np.cos(angle), np.sin(angle)
        rig.pose.bones["ankle"].matrix[1:3, 1:3] = [[c, -s], [s, c]]
        predicted = quicklook._surface_points(rig, p, info)
        assert min(predicted[:, 2]) == pytest.approx(0.5 - c * 0.1 - abs(s * 0.15))
        path.append(predicted)
    assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=-1)) < 0.004
    assert np.all(path[0][:, 1] > 0.4) and np.all(path[-1][:, 1] < 0.2)


@pytest.mark.parametrize(
    "invalid", [None, [], [[0, 1, 2]], [[0, 1, 1, 2]] * 3, [[np.nan, 1, 1, 0]] * 3, [[0.0] * 4] * 2049]
)
def test_fallback_without_reliable_samples(invalid):
    rig, p = _model()
    p["sole_profile"]["r"]["samples"] = invalid
    assert quicklook._calibration(rig, p, "r") is None
    assert quicklook._calibration(rig, p, "l") is None
    assert quicklook._calibration(rig, _motion()["rig"], "r") is None


def test_controller_driven_rig_and_noninvertible_pose_use_foot_endpoints():
    rig, p = _model()
    p["controls"] = {"enabled": True}
    assert quicklook._calibration(rig, p, "r") is None
    del p["controls"]
    rig.matrix_world[0, 0] = 0.0
    assert quicklook._calibration(rig, p, "r") is None
