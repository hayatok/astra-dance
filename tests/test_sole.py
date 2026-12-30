"""試験処理は頂点の選定、接地の時刻、左右別の計測と計測できない場合を確認します。"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from astra_dance import sole


def test_overlapping_feet_and_unweighted_points():
    # すねの影響が強い頂点、反対側の骨、腰だけに連動する衣装、影響が不明な頂点を区別します。
    inside = np.ones((6, 2), dtype=bool)
    distance = np.array([[0.4, 0.2], [0.1, 0.3], [0.1, 0.4], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]])
    weights = np.zeros((6, 2, 2))
    weights[0, 0] = [0.22, 0.78]
    weights[1, 1] = [0.97, 0.03]
    weights[5, 0] = [0, 1]
    hit = sole._classify(inside, distance, weights, np.array([1, 1, 1, 0, 0, 1]))
    np.testing.assert_array_equal(hit, [[1, 0], [0, 1], [0, 0], [0, 1], [0, 0], [0, 0]])


def test_foot_direction_and_scale():
    foot = (np.array([2.0, 0.0, 0.1]), np.array([1.0, 0.0]))
    points = np.array([[2.2, 0.03, 0.0], [2.8, 0.01, 0.0], [2.0, 0.0, 0.2], [2.0, 0.02, -0.4]])
    actual, _ = sole._near(points, foot, 2.0)
    scaled, _ = sole._near(points * 10.0, (foot[0] * 10.0, foot[1]), 20.0)
    np.testing.assert_array_equal(actual, [True, False, False, False])
    np.testing.assert_array_equal(actual, scaled)


def test_selection_uses_local_bottom_and_weight_confidence():
    foot = (np.zeros(3), np.array([0.0, -1.0]))
    points = [
        ("shoe", i, np.array(p), 0.2)
        for i, p in enumerate(
            [[0.01, 0.05, 0.03], [0.05, 0.05, 0.031], [0.03, -0.09, 0.035], [0.0, 0.0, 0.07]]
        )
    ]
    points.append(("other", 20, np.array([0.0, 0.0, -0.3]), None))
    ids, info = sole._select(points, foot, 2.0, 0.03)
    assert ids == [("shoe", 0), ("shoe", 1), ("shoe", 2)]
    assert info["confidence"] == "high"
    assert info["rest_height"] == pytest.approx(0.0)
    points.append(("sole", 5, np.array([0.05, 0.05, 0.03]), 0.56))
    ids, info = sole._select(points[::-1], foot, 2.0, 0.03)
    assert ids == sorted(ids)
    assert info["objects"] == ["shoe", "sole"]
    assert info["confidence"] == "medium"
    _, info = sole._select([points[-2]], foot, 2.0, 0.03)
    assert info["confidence"] == "low"
    assert sole._select([], foot, 2.0, 0.03) == ([], {})


def track(mask, frames, points, side="l"):
    schedule = sole._schedule(frames, mask)
    ids = [("mesh", 5), ("mesh", 7)]
    t = sole._Track(schedule, ids, {"vertices": 2, "objects": ["mesh"]}, floor=0.2)
    for f in sorted(set(frames) | t.anchors):
        t.add(f, np.asarray(points[f]))
    out = t.result(side)
    json.dumps(out, allow_nan=False)
    return out


def test_sparse_schedule_anchors_and_contact_switch():
    mask = [1, 1, 0, 1, 1, 1]
    frames = [2, 3, 6]
    assert sole._schedule(frames, mask) == {2: 1, 3: 0, 6: 4}
    coords = {
        1: [[0.0, 0.0, 0.2], [1.0, 0.0, 0.2]],
        2: [[0.0, 0.0, 0.2], [1.0, 0.0, 0.19]],
        3: [[2.0, 4.0, 0.13], [1.0, 0.0, 0.2]],
        4: [[1.0, 5.0, 0.2], [8.0, 0.0, 0.2]],
        6: [[1.0, 5.0, 0.25], [8.03, 0.04, 0.26]],
    }
    data = track(mask, frames, coords)
    assert data["status"] == "ok"
    assert data["contact_samples"] == 2
    assert data["extra_anchors"] == 2
    assert data["min_height"] == pytest.approx(-0.07)
    assert data["min_frame"] == 3
    assert data["max_abs_contact_height"] == pytest.approx(0.05)
    assert data["contact_height"] == pytest.approx(0.05)
    assert data["max_abs_contact_frame"] == 6
    assert data["max_horizontal_drift"] == pytest.approx(0.05)
    assert data["max_horizontal_frame"] == 6
    assert data["anchor_frame"] == 4
    assert data["drift_vertex"] == {"object": "mesh", "index": 7}


def test_raise_only_one_foot_and_keep_signed_height():
    ground = [[0.0, 0.0, 0.2], [0.1, 0.0, 0.2]]
    left = track([1, 1], [1, 2], {1: ground, 2: [[0.0, 0.0, 0.26], [0.1, 0.0, 0.28]]})
    right = track([1, 1], [1, 2], {1: ground, 2: [[0.0, 0.0, 0.20], [0.1, 0.0, 0.18]]}, "r")
    assert left["contact_height"] == pytest.approx(0.06)
    assert right["contact_height"] == pytest.approx(-0.02)
    assert right["max_abs_contact_height"] == pytest.approx(0.02)
    assert left["max_horizontal_drift"] == 0.0


def test_no_contact_and_single_onset_are_not_zero_drift():
    sample = {1: [[0.0, 0.0, 0.2], [1.0, 0.0, 0.21]]}
    airborne = track([0], [1], sample)
    assert airborne["status"] == "no_contact"
    assert airborne["max_abs_contact_height"] is None
    assert airborne["min_height"] == 0.0
    onset = track([1], [1], sample)
    assert onset["max_abs_contact_height"] == 0.0
    assert onset["max_horizontal_drift"] is None
    assert onset["anchor_frame"] is None
    assert "後続" in onset["message"]


def test_no_geometry_and_restore_after_error(monkeypatch):
    rig = SimpleNamespace(data=SimpleNamespace(pose_position="POSE"))
    scene = SimpleNamespace(frame_current=31, frame_subframe=0.75)

    def set_frame(frame, subframe=0.0):
        scene.frame_current = frame
        scene.frame_subframe = subframe

    scene.frame_set = set_frame
    context = SimpleNamespace(
        scene=scene, view_layer=SimpleNamespace(update=lambda: None), evaluated_depsgraph_get=lambda: None
    )
    monkeypatch.setitem(sys.modules, "bpy", SimpleNamespace(context=context))
    m = {"frames": 2, "rig": {"height": 1.0, "floor": 0.0}, "contact": {"l": [1, 1], "r": [1, 1]}}

    def empty(*args):
        return {"l": [], "r": []}, {}, {"l": None, "r": None}

    monkeypatch.setattr(sole, "_discover", empty)
    result = sole.measure_soles(rig, m, [1, 2])
    assert all(
        v["status"] == "unavailable" and v["message"] and v["min_height"] is None for v in result.values()
    )
    for frames in ([0], [3], [2, 1], [True], [1, 1], []):
        with pytest.raises(ValueError, match="昇順"):
            sole.measure_soles(rig, m, frames)

    def fail(*args):
        set_frame(1)
        raise RuntimeError("検査処理の試験で例外を発生させました。")

    monkeypatch.setattr(sole, "_discover", fail)
    with pytest.raises(RuntimeError):
        sole.measure_soles(rig, m, [1, 2])
    assert rig.data.pose_position == "POSE"
    assert (scene.frame_current, scene.frame_subframe) == (31, 0.75)


def test_missing_foot_role_excludes_only_that_side():
    profile = {
        "roles": {"l_foot": "shoe_l", "l_shin": "shin_l"},
        "height": 2.0,
        "front": [0.0, -1.0, 0.0],
        "bones": {
            "shoe_l": {"parent": "shin_l", "head": [0.15, 0.02, 0.1]},
            "tip": {"parent": "shoe_l", "head": [0.15, -0.12, 0.02]},
        },
    }
    feet = sole._feet(profile)
    assert feet["r"] is None
    assert feet["l"][2] == {"shoe_l", "tip"}
    inside, distance = sole._near(np.zeros((2, 3)), feet["r"], 2.0)
    assert not inside.any()
    assert np.isinf(distance).all()


def test_topology_change_discards_partial_result_for_affected_foot(monkeypatch):
    rig = SimpleNamespace(data=SimpleNamespace(pose_position="REST"))
    scene = SimpleNamespace(frame_current=6, frame_subframe=0.25, objects={})

    def set_frame(frame, subframe=0.0):
        scene.frame_current = frame
        scene.frame_subframe = subframe

    scene.frame_set = set_frame
    for key in "lr":
        scene.objects[key] = SimpleNamespace(evaluated_get=lambda graph, k=key: k)
    context = SimpleNamespace(
        scene=scene, view_layer=SimpleNamespace(update=lambda: None), evaluated_depsgraph_get=lambda: None
    )
    monkeypatch.setitem(sys.modules, "bpy", SimpleNamespace(context=context))
    m = {"frames": 3, "rig": {"height": 1.0, "floor": 0.0}, "contact": {"l": [1] * 3, "r": [1] * 3}}
    original = (3, 3, 1, None, False)

    def geometry(*args):
        rows = {s: [(s, 0, np.zeros(3), 0.0)] for s in "lr"}
        feet = {s: (np.zeros(3), np.array([0.0, -1.0])) for s in "lr"}
        return rows, dict.fromkeys("lr", original), feet

    def topology(name):
        return (4, 4, 1, None, False) if scene.frame_current == 3 and name == "l" else original

    monkeypatch.setattr(sole, "_discover", geometry)
    monkeypatch.setattr(sole, "_topology", topology)
    monkeypatch.setattr(sole, "_points", lambda obj, ids: np.array([[0.5 * scene.frame_current, 0.0, 0.005]]))
    out = sole.measure_soles(rig, m, [2, 3])
    assert out["l"]["status"] == "unavailable"
    assert out["l"]["min_height"] is None
    assert "3 フレーム" in out["l"]["message"]
    assert out["r"]["status"] == "ok"
    assert out["r"]["max_horizontal_drift"] == 1.0
    assert out["r"]["anchor_frame"] == 1
    assert out["r"]["extra_anchors"] == 1
    assert rig.data.pose_position == "REST"
    assert (scene.frame_current, scene.frame_subframe) == (6, 0.25)


def test_uniform_drift_is_distinct_from_bending():
    points = {1:[[0,0,.2],[.2,0,.2]], 2:[[.004,0,.2],[.204,0,.2]], 3:[[.01,0,.2],[.19,0,.2]]}
    records = track([1,1,1], [1,2,3], points)["trace"]
    assert records[1]["drift"] == pytest.approx(.004)
    assert records[1]["residual"] == pytest.approx(0)
    assert records[2]["drift"] == pytest.approx(0)
    assert records[2]["residual_p90"] == pytest.approx(.01)
