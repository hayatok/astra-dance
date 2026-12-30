"""試験では回転、曲げ方向、制御用ボーンの組み合わせを検査します。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from astra_dance.controllers import (
    _LIMBS,
    _continuous,
    _curves,
    _inv,
    _mul,
    _pole,
    _pole_offset,
    _rotate,
    _validate,
)


def quaternion(rot):
    return np.roll(rot.as_quat(), 1, axis=-1)


def test_quaternion_composition_and_continuity():
    a = Rotation.random(17, random_state=3)
    b = Rotation.from_euler("yx", [40.0, -26.0], degrees=True)
    q = _mul(quaternion(a), quaternion(b))
    v = np.array([0.7, -1.1, 0.2])
    np.testing.assert_allclose(_rotate(q, v), (a * b).apply(v), atol=1e-12)
    normalized = _continuous(q * 3.0)
    np.testing.assert_allclose(
        _rotate(_inv(normalized), (a * b).apply(v)),
        np.broadcast_to(v, (17, 3)),
        atol=1e-12,
    )
    assert np.all(np.sum(normalized[1:] * normalized[:-1], axis=1) >= 0)
    with pytest.raises(ValueError, match="無効な回転"):
        _continuous(np.zeros((2, 4)))


def test_pole_reference_frame_and_radius():
    axis = Rotation.from_euler("xyz", [35.0, -41.0, 27.0], degrees=True)
    p0, p1, p2 = axis.apply([[0.0, 0.0, 0.0], [1.0, 0.4, 0.0], [2.0, 0.0, 0.0]]) + [
        0.4,
        0.2,
        0.6,
    ]
    local = axis.as_matrix() @ np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    correction = _pole_offset(p0, p1, p2, local, 30.0)
    assert correction == pytest.approx(30.0)
    u, v, w = [p[None, :] for p in (p0, p1, p2)]
    ref = axis.apply([0.0, np.cos(np.pi / 6), 0.5])
    for radius in (0.1, 0.65, 8.0):
        target = (u + w) * 0.5 + radius * ref
        np.testing.assert_allclose(
            _pole(u, v, w, radius, correction), target, atol=1e-12
        )
        np.testing.assert_allclose(
            _pole(u, v, w, radius, reference=ref), target, atol=1e-12
        )


def test_straight_start_uses_first_valid_bend():
    a = np.zeros((4, 3))
    b = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.2], [1.0, 0.0, 0.0], [1.0, 0.0, 0.1]])
    c = np.tile([2.0, 0.0, 0.0], (4, 1))
    np.testing.assert_allclose(
        _pole(a, b, c, 0.6), np.tile([1.0, 0.0, 0.6], (4, 1)), atol=1e-12
    )
    with pytest.raises(ValueError, match="一直線"):
        _pole_offset([0, 0, 0], [1, 0, 0], [2, 0, 0], np.eye(3), 0)
    with pytest.raises(ValueError, match="両端"):
        _pole(a, b, a, 0.5)


def test_offset_scaled_parent_different_axes():
    ref_a = Rotation.from_euler("x", 50, degrees=True)
    ref_b = Rotation.from_euler("y", -34, degrees=True)
    torso = Rotation.from_euler("z", [[31.0], [60.0]], degrees=True)
    head = Rotation.from_euler("y", [[11.0], [14.0]], degrees=True)
    rest = {
        "hip": quaternion(ref_a),
        "neck": quaternion(ref_b),
        "handle": quaternion(ref_b),
        "gaze": quaternion(ref_a),
    }
    controls = {"head": "gaze", "pelvis": "handle"}
    profile = {
        "front": [1, 0, 0],
        "origin": [4.0, 5.0, 6.0],
        "scale": [2, 2, 2],
        "controls": controls,
        "roles": {"head": "neck", "pelvis": "hip"},
        "bones": {
            "hip": {"head": [4, 5, 7], "parent": None},
            "handle": {"head": [4.1, 5.1, 7], "parent": None},
            "neck": {"head": [4, 5, 7.8], "parent": "hip"},
            "gaze": {"head": [4, 5, 7.8], "parent": "handle"},
        },
    }
    m = {
        "rig": profile,
        "positions": {"pelvis": [[0.2, -0.1, 1.0], [0.2, 0.1, 1.0]]},
        "rotations": {"hip": quaternion(torso), "neck": quaternion(head)},
        "frames": 2,
    }
    curves = _curves(m, rest)
    world_torso = ref_a * torso * ref_a.inv()
    world_head = world_torso * ref_b * head * ref_b.inv()

    def delta(name, reference):
        q = curves[name, "rotation_quaternion"]
        return reference * Rotation.from_quat(np.roll(q, -1, axis=-1)) * reference.inv()

    actual = delta("handle", ref_b)
    np.testing.assert_allclose(actual.as_matrix(), world_torso.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(
        (actual * delta("gaze", ref_a)).as_matrix(), world_head.as_matrix(), atol=1e-12
    )
    world = ref_b.apply(curves["handle", "location"] * 2.0) + [4.1, 5.1, 7.0]
    expected = world_torso.apply([0.1, 0.1, 0.0]) + [[4.1, 5.2, 7.0], [3.9, 5.2, 7.0]]
    np.testing.assert_allclose(world, expected, atol=1e-12)


def profile():
    path = Path(__file__).resolve().parents[1] / "examples/ik-map.json"
    p = json.loads(path.read_text(encoding="utf8"))
    controls = p["controls"]
    p.update(
        roles={}, bones={name: {} for name in [*controls, *controls.values()]}, ik=[]
    )
    for pole, (a, b, c) in _LIMBS.items():
        p["bones"][controls[b]]["parent"] = controls[a]
        p["ik"].append(
            {
                "self_target": True,
                "owner": controls[b],
                "chain": 2,
                "influence": 1.0,
                "bone": controls[c],
                "pole": controls[pole],
            }
        )
    return p


def test_pair_or_manual_offset():
    p = profile()
    _validate(p)
    p["options"] = {"pole_angles_deg": {"l_elbow_pole": 0.0}}
    with pytest.raises(ValueError, match="初期姿勢"):
        _validate(p)
    del p["controls"]["l_upper_arm"]
    with pytest.raises(ValueError, match="対で"):
        _validate(p)
    del p["controls"]["l_forearm"]
    _validate(p)
    for invalid in (True, 181.0, -190.0, float("nan"), "90"):
        p["options"]["pole_angles_deg"]["l_elbow_pole"] = invalid
        with pytest.raises(ValueError, match="補正値"):
            _validate(p)


def test_mapping_and_ik_diagnostics():
    p = profile()
    del p["controls"]["l_foot"]
    with pytest.raises(ValueError, match="l_foot"):
        _validate(p)
    p = profile()
    p["controls"]["head"] = p["controls"]["neck"]
    with pytest.raises(ValueError, match="重複"):
        _validate(p)
    p = profile()
    p["ik"][0]["influence"] = 0.5
    with pytest.raises(ValueError, match="二節 IK"):
        _validate(p)
