"""試験処理は左右の脚の位置、交差の種類、画面上の重なりと検査範囲を照合します。"""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import mannequin

from astra_dance import leg_space as module
from astra_dance.io import encode, fingerprint
from astra_dance.leg_space import _Foot, _measurements, _segments, audit_legs, leg_dimensions, leg_space
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.rig import Skeleton, map_rig


def _motion(rig, depth=False):
    steps = []
    for b, s, x in [(2, "l", -0.34), (4, "l", 0.18), (6, "r", 0.35), (7.8, "r", -0.18)]:
        go = b in (2, 6)
        sign = 1 if s == "l" else -1
        steps.append(
            {
                "beat": b,
                "side": s,
                "x": (-0.24 * sign if go and depth else x),
                "front": 0.61 if go and depth else 0.03,
                "air": 1.0,
                "lift": 0.15 if depth else (0.05 if s == "l" else 0.31),
                "yaw": (15 if go else 12) * sign if depth else 0,
                "swing": [0.0, 0.17 if depth else 0.0],
            }
        )
    angle = 12 if depth else 0
    plan = plan_choreography(
        make_score(120, 8),
        {"footprints": steps, "stance": {"l": [0.18, 0.0, angle], "r": [-0.18, 0.0, -angle]}},
    )
    return generate_motion(plan, rig)


def test_line_segments_interior_parallel_endpoint_and_point():
    p = np.zeros((5, 3))
    q = np.array([[2, 0, 0]] * 3 + [[0, 0, 0]] * 2)
    a = np.array([[1, -1, 0.25], [1, 2, 0], [5, 0, 0], [2, 0, 0], [0, 0, 0]])
    b = np.array([[1, 1, 0.25], [10, 2, 0], [4, 0, 0], [2, 0, 0], [1, 0, 0]])
    for first, last in ((p, q), (q, p)):
        np.testing.assert_allclose(_segments(first, last, a, b), [0.25, 2, 2, 2, 0])
        np.testing.assert_allclose(_segments(b, a, first, last), [0.25, 2, 2, 2, 0])


def _cases():
    # 試験処理は検出したい部位だけが近づく姿勢と、奥行きが異なる姿勢を同じ配列に置きます。
    n = 5
    p = {
        "l_foot": np.array([[0, 0.2, 0.1], [0, 0.2, 0.4], [0.35, 0, 0.1], [0.28, 0, 0.1], [0, 0.8, 0.1]]),
        "r_foot": np.array([[0, 0, 0.1], [0, 0, 0.1], [-0.35, 0, 0.1], [-0.28, 0, 0.1], [0, 0, 0.1]]),
        "l_shin": np.array([[0, 0.2, 0.6], [0, 0.2, 0.9], [0.02, 0, 0.6], [-0.28, 0, 0.6], [0, 0.8, 0.6]]),
        "r_shin": np.array([[0, 0, 0.6], [0, 0, 0.6], [-0.02, 0, 0.6], [0.28, 0, 0.6], [0, 0, 0.6]]),
    }
    body = SimpleNamespace(
        sk=SimpleNamespace(roles={k: k for k in p}, leg=1.0),
        n=n,
        pos=p,
        delta={k: np.tile(np.eye(3), (n, 1, 1)) for k in p},
    )
    shape = _Foot(
        "bone", np.array([[0, 0.02, -0.04], [0, -0.20, -0.04]]), np.zeros(2), 0.11, 0.05, 0.04, 0.06, 0.06
    )
    return body, {"l": shape, "r": shape}


def test_part_classification_and_false_projection():
    body, shapes = _cases()
    series = _measurements(body, shapes)
    assert series["shoe_shoe"][0] < 0
    assert series["l_shoe_shin"][1] < 0 and series["r_shoe_shin"][1] > 0
    assert series["knee_knee"][2] < 0 and series["shoe_shoe"][2] > 0
    assert series["shin_shin"][3] < 0 and series["knee_knee"][3] > 0
    assert min(row[4] for row in series.values()) > 0
    assert _measurements(body, shapes, front=True)["shoe_shoe"][4] < 0


@pytest.mark.parametrize(
    "options",
    [{}, {"size": 0.6, "turn": 58.0, "leg": 1.32}, {"named": False, "size": 1.3, "turn": -42.0, "leg": 0.8}],
)
def test_crossed_steps_and_safely_separated_steps(options):
    rig = map_rig(mannequin(**options))
    passing = _motion(rig, depth=True)
    assert np.any(passing["positions"]["l_foot"][:, 0] < passing["positions"]["r_foot"][:, 0])
    assert leg_space(passing)["summary"]["reviews"] == 0
    cross = _motion(rig)
    start = fingerprint(cross)
    report = leg_space(cross, limit=None)
    assert set(report["summary"]["counts"]) == {"shoe_shoe", "shoe_shin", "shin_shin", "knee_knee"}
    assert report["summary"]["omitted"] == 0
    assert all(
        row["level"] == "review" and row["value"] < 0 and row["threshold"] == 0 for row in report["issues"]
    )
    for row in report["issues"]:
        a, b = row["frames"]
        assert 1 <= a <= row["peak_frame"] <= b <= cross["frames"]
        assert row["beats"] == [round(float(cross["beat"][i]), 4) for i in (a - 1, b - 1)]
    assert fingerprint(cross) == start
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    brief = leg_space(json.loads(encode(cross)), limit=2)
    assert brief["issues"] == report["issues"][:2]
    assert brief["summary"]["omitted"] == len(report["issues"]) - 2
    assert leg_space(cross, limit=0)["issues"] == []


def test_cached_position_cannot_conceal_crossing(rig):
    motion = _motion(rig)
    before = leg_space(motion)
    motion["positions"]["l_foot"][:, 0] += 5
    motion["positions"]["l_shin"][:, 1] -= 3
    assert leg_space(motion) == before


def test_millimeters_and_calibrated_width(rig):
    motion = _motion(rig)
    normal = leg_space(motion)
    motion["rig"]["unit_scale"] = 0.01
    scaled = leg_space(motion)
    for key, row in normal["minima"].items():
        assert row["gap_mm"] * 0.01 == pytest.approx(scaled["minima"][key]["gap_mm"], abs=1e-5)
    motion["rig"]["sole_profile"] = {
        s: {"status": "rigid", "toe_lever": 0.183, "heel_lever": 0.047} for s in "lr"
    }
    assert leg_space(motion)["geometry"]["l"]["source"] == "lever"
    cloud = [[x, y, -0.08] for x in [-0.071, 0.071] for y in [-0.18, 0.047]]
    left = motion["rig"]["sole_profile"]["l"]
    left["pivot_samples"] = [[*p, 0.0] for p in cloud]
    left_info = leg_space(motion)["geometry"]["l"]
    assert left_info["source"] == "sole"
    assert left_info["width_mm"] == pytest.approx(1.42)
    left.pop("pivot_samples")
    left.update(status="weighted", samples=[[*p, 0.22] for p in cloud])
    assert leg_space(motion)["geometry"]["l"]["source"] == "sole"


def _dimensions(rig):
    sk = Skeleton(rig)
    groups = {}
    for s in "lr":
        ankle = sk.point(s + "_foot") / sk.leg
        knee = sk.point(s + "_shin") / sk.leg
        for i, point in enumerate(
            (ankle - [0, 0.17, 0.04], ankle, 0.7 * ankle + 0.3 * knee, 0.3 * ankle + 0.7 * knee, knee)
        ):
            box = point + np.array(np.meshgrid(*([[-0.063, 0.063]] * 3))).reshape(3, -1).T
            groups[s + str(i)] = [
                [*p.tolist(), *([0.0, 0.0, 1.0] if i < 2 else [0.0, 1.0, 0.0])] for p in box
            ]
    return {"schema": "astra.leg_dimensions/1", "rig_id": module._identity(rig), "groups": groups}


def test_surface_uses_separate_axes_and_limits_its_input(rig):
    dims = _dimensions(rig)
    original = deepcopy(dims)
    m = _motion(rig)
    near = leg_space(m, dimensions=dims)
    passing = _motion(rig, depth=True)
    far = leg_space(passing, dimensions=dims)
    assert near["summary"]["reviews"] > 0
    assert far["summary"]["reviews"] == 0
    # 支持する左足を正面へ戻すと、次の交差で右脚に近づきます。試験処理は両方の結果を確かめます。
    plan = deepcopy(passing["plan"])
    plan["footprints"][1]["yaw"] = 0
    straight = leg_space(generate_motion(plan, rig), dimensions=dims)
    assert straight["summary"]["reviews"] > 0
    assert dims == original
    assert near["geometry"]["l"] == {"source": "surface", "points": 40}
    altered = _motion(map_rig(mannequin(size=1.25)))
    with pytest.raises(ValueError, match="計測"):
        leg_space(altered, dimensions=dims)
    for invalid in (True, -1.0, 0.1, np.nan):
        source = deepcopy(dims)
        source["groups"]["r2"][0][3] = invalid
        with pytest.raises(ValueError, match="計測"):
            leg_space(m, dimensions=source)
    for invalid in ([], None, [[0.0] * 6] * 27):
        source = deepcopy(dims)
        source["groups"]["r2"] = invalid
        with pytest.raises(ValueError, match="計測"):
            leg_space(m, dimensions=source)


def test_audit_uses_requested_frames_and_keeps_source(rig, monkeypatch):
    m = _motion(rig)
    original = fingerprint(m)
    calls = []

    def run(path, data, blender):
        calls.append(data)
        return {"tested_frames": data["frames"]} if "motion" in data else _dimensions(rig)["groups"]

    monkeypatch.setattr(module, "_run", run)
    assert leg_dimensions("example.blend", rig) == _dimensions(rig)
    measured = audit_legs("example.blend", m, frames=np.array([1, 33, m["frames"]]))
    assert measured["tested_frames"] == [1, 33, m["frames"]]
    assert measured["schema"] == "astra.leg_audit/1"
    assert audit_legs("example.blend", m)["tested_frames"] == list(range(1, m["frames"] + 1))
    for invalid in ([], [4, 4], [2, 1], np.array([1.5]), True, [True], [0], [m["frames"] + 1], [[1]]):
        with pytest.raises(ValueError, match="frames"):
            audit_legs("example.blend", m, frames=invalid)
    assert len(calls) == 3
    for invalid in (True, -1, 1.5):
        with pytest.raises(ValueError, match="limit"):
            leg_space(m, limit=invalid)
    assert fingerprint(m) == original


def _make_scene():
    """Blender 側の試験処理は両脚を一つの物体にまとめ、四角形の表面に厚さを付けます。"""
    import json
    from pathlib import Path

    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    info = json.loads(Path("joints.json").read_text(encoding="utf8"))
    scene = bpy.context.scene
    rig = bpy.data.objects.new("Test", bpy.data.armatures.new("human"))
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, row in info.items():
        bone = rig.data.edit_bones.new(name)
        bone.head = row["head"]
        bone.tail = row["tail"]
        if row["parent"]:
            bone.parent = rig.data.edit_bones[row["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    points, quads, ids = [], [], {}
    for name in ("LeftFoot", "RightFoot", "LeftShin", "RightShin", "Head"):
        x, y, z = info[name]["head"]
        ids[name] = []
        for h in [0.0, -0.22] if name.endswith("Shin") else [0.0]:
            start = len(points)
            ids[name] += list(range(start, start + 4))
            quads.append(list(range(start, start + 4)))
            if name.endswith("Foot"):
                points.extend(
                    [
                        (x + dx, y + dy, z - 0.05)
                        for dx, dy in [(-0.05, -0.14), (0.05, -0.14), (0.05, 0.04), (-0.05, 0.04)]
                    ]
                )
            else:
                points.extend(
                    [
                        (x + dx, y, z + h + dz)
                        for dx, dz in [(-0.05, -0.07), (0.05, -0.07), (0.05, 0.07), (-0.05, 0.07)]
                    ]
                )
    mesh = bpy.data.meshes.new("both")
    mesh.from_pydata(points, [], quads)
    mesh.update()
    obj = bpy.data.objects.new("both", mesh)
    scene.collection.objects.link(obj)
    for name, group in ids.items():
        obj.vertex_groups.new(name=name).add(group, 1.0, "REPLACE")
    obj.modifiers.new("pose", "ARMATURE").object = rig
    obj.modifiers.new("fabric", "SOLIDIFY").thickness = 0.019
    bpy.ops.wm.save_as_mainfile(filepath=str(Path("original.blend").resolve()))


def test_one_frame_contact_with_solidify(tmp_path):
    import hashlib
    import inspect
    import os
    import subprocess

    from astra_dance.bridge import blender_path
    from astra_dance.kinematics import matrix, to_quat
    from astra_dance.rig import inspect_rig

    try:
        blender = blender_path()
    except ValueError as exc:
        pytest.skip(str(exc))
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    (tmp_path / "joints.json").write_text(encode(mannequin()["bones"]), encoding="utf8")
    script = tmp_path / "make_scene.py"
    script.write_text(inspect.getsource(_make_scene) + "\n_make_scene()\n", encoding="utf8")
    result = subprocess.run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--offline-mode",
            "--python-exit-code",
            "13",
            "--python",
            str(script),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, (result.stdout + result.stderr).decode("utf8", errors="replace")
    model = tmp_path / "original.blend"
    before = hashlib.sha256(model.read_bytes()).hexdigest()
    profile = inspect_rig(model)
    with pytest.raises(ValueError, match="線形"):
        leg_dimensions(model, profile)
    m = _motion(profile)
    sk = Skeleton(profile)
    for rotations in m["rotations"].values():
        rotations[:] = [1, 0, 0, 0]
    bone = sk.roles["l_thigh"]
    basis = sk.axes[bone]
    m["rotations"][bone][1] = to_quat(basis.T @ matrix(y=0.21) @ basis)
    report = audit_legs(model, m, frames=[1, 2, 3])
    assert report["parts"]["l_shoe"]["objects"] == report["parts"]["r_shoe"]["objects"] == ["both"]
    assert len(report["intersections"]) == 9
    assert report["intersections"][0]["frames"] == [2]
    assert report["summary"]["intersecting_frames"] == 1
    assert hashlib.sha256(model.read_bytes()).hexdigest() == before
