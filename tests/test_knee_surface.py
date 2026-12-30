"""試験処理は膝の中心と床との距離を、変形後の表面の高さと区別して検査します。"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_knees_config(monkeypatch):
    import jsonschema
    import pytest

    from astra_dance import meshcheck, production

    schema = Path(meshcheck.__file__).with_name("schemas") / "mesh_audit.schema.json"
    check = jsonschema.Draft202012Validator(json.loads(schema.read_text(encoding="utf8")))
    monkeypatch.setattr(production, "_motion", lambda _: {"frames": 4})
    monkeypatch.setattr(production, "_apply", lambda *a, **kw: {"mesh": {"args": kw["audit"]}})

    def run(**config):
        return production.audit_mesh(None, None, config)["mesh"]

    before = run(track_soles=True)
    assert "knees" not in before["args"]
    both = {"l": ["legs"], "r": ["legs", "pad"]}
    for options in (
        {"knees": {"l": ["legs"]}},
        {"knees": both, "isolate_parts": True},
        {"knees": both, "track_soles": True},
    ):
        check.validate(options)
        result = run(**options, frames=[4, 1, 1])
        assert result["args"]["frames"] == [1, 4]
        assert result["args"]["knees"] == options["knees"]
        assert result["config_id"] != before["config_id"]
        check.validate(result["args"])
    for bad in (
        [],
        {},
        True,
        None,
        {"r": []},
        {"left": ["mesh"]},
        {"l": [None]},
        {"l": [""]},
        {"r": "mesh"},
        {"r": ["m", "m"]},
    ):
        config = {"knees": bad, "track_soles": True}
        assert not check.is_valid(config)
        with pytest.raises(ValueError, match="knees"):
            run(**config)


def test_selection_excludes_other_leg_and_unrelated_bones():
    from astra_dance import meshcheck

    geo = object.__new__(meshcheck._Mesh)
    xyz = np.array([[0.0, 0.0, z] for z in (0.90, 0.91, 0.92, 0.93, 0.94, 0.95)])
    geo.xyz = xyz
    geo.lo, geo.hi = xyz.min(axis=0), xyz.max(axis=0)
    geo.surface = np.array([False, True, True, True, True, True])

    def vertex(**weights):
        return SimpleNamespace(groups=[SimpleNamespace(group=int(k), weight=v) for k, v in weights.items()])

    geo.mesh = SimpleNamespace(
        vertices=[
            vertex(**w)
            for w in ({"1": 1}, {"0": 1}, {"2": 1}, {"1": 0.5, "0": 0.5}, {"1": 0.51, "0": 0.49}, {})
        ]
    )
    chain = np.array([[0.0, 0.0, z] for z in (1.5, 1.0, 0.5)])
    chains = {"l": chain + [0.04, 0.0, 0.0], "r": chain}

    def measure(groups, parent=None, side="r", radius=0.12):
        return meshcheck._knee_vertex(
            {"leg": geo}, ["leg"], {"leg": (groups, parent)}, chains, side, radius, 0.95, 8, True
        )

    weighted = measure({0: "l", 1: "r", 2: "other"})
    assert weighted["method"] == "weight" and weighted["vertex"] == 4
    assert weighted["candidates"] == 5 and weighted["flags"] == ["other_leg", "other_weights"]
    np.testing.assert_allclose([weighted["height"], weighted["center_height"]], [-0.01, 0.05])
    assert measure({}, "r")["method"] == "bone"
    assert measure({}, "l")["height"] is None
    spatial = measure({})
    assert spatial["method"] == "geometry" and spatial["vertex"] == 1
    assert spatial["flags"] == ["geometry"]
    assert measure({}, side="l")["method"] == "none"
    assert measure({}, "l", side="l")["flags"] == ["overlap"]
    assert measure({}, radius=0.055)["flags"] == ["edge", "geometry", "sparse"]
    # 処理は最低の候補が反対の脚に近いとき、指定側に近い次の候補を残します。
    xyz[1, 0] = 0.04
    chosen = measure({})
    assert chosen["vertex"] == 2 and chosen["flags"] == ["geometry", "other_leg"]
    xyz[1, 0] = 0
    chains["l"] = chain
    assert measure({})["height"] is None


def test_surface_summary_counts_nulls_and_non_hold_transitions():
    from astra_dance.meshcheck import _knee_summary

    trace = [
        {"frame": i, "hold": i < 5, "height": h, "flags": [] if h is not None else ["missing"]}
        for i, h in enumerate((None, 0.04, 0.02, 0.05, -0.01), start=1)
    ]
    partial = _knee_summary(trace, 0.1)
    assert partial["status"] == "partial" and partial["samples"] == 4
    assert (partial["hold_samples"], partial["hold_tested"]) == (3, 4)
    assert partial["min_hold_frame"] == 3 and partial["max_hold_frame"] == 4
    assert partial["min_frame"] == 5 and partial["min_height"] == -0.01
    outside = _knee_summary(trace[-1:], 0.1)
    assert outside["status"] == "ok" and outside["max_hold_frame"] is None
    missing = _knee_summary(trace[:1], 0.1)
    assert missing["status"] == "unavailable" and missing["min_height"] is None
    assert missing["hold_tested"] == 1 and missing["min_frame"] is None
    assert "衣装" in "".join(missing["warnings"])


def _blender():
    import bpy

    source = Path(__file__).resolve().parents[1] / "src" / "astra_dance" / "worker.py"
    spec = importlib.util.spec_from_file_location("knee_test_worker", source)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    rig = bpy.data.objects.new("rig", bpy.data.armatures.new("bones"))
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    rig.location = (0.5, 0, 0.25)
    bpy.ops.object.mode_set(mode="EDIT")
    roles, bones = {}, {}
    for side, x in (("r", 0.0), ("l", 0.05)):
        last = None
        for k, z in zip(("thigh", "shin", "foot"), (1.5, 1, 0.5)):
            name = str(len(roles))
            roles[side + "_" + k] = name
            bones[name] = {"head": [x + 0.5, 0.0, z + 0.25]}
            bone = rig.data.edit_bones.new(name)
            bone.head = (x, 0, z)
            bone.tail = (x, 0, z - 0.5)
            bone.parent = last
            last = bone
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh = bpy.data.meshes.new("surface")
    # 最低の頂点は面に属しません。次に低い三角形は反対の膝に追従します。
    mesh.from_pydata(
        [
            (0.0, 0, 0.89),
            (0.05, 0, 0.91),
            (0.05, 0.01, 0.92),
            (0.06, 0, 0.93),
            (0, 0, 0.95),
            (0, 0.01, 0.96),
            (0.01, 0, 0.96),
        ],
        [],
        [(1, 2, 3), (4, 5, 6)],
    )
    mesh.update()
    obj = bpy.data.objects.new("pants", mesh)
    scene.collection.objects.link(obj)
    obj.parent = rig
    obj.modifiers.new(name="skin", type="ARMATURE").object = rig
    obj.vertex_groups.new(name=roles["l_shin"]).add([1, 2, 3], 1.0, "REPLACE")
    obj.vertex_groups.new(name=roles["r_shin"]).add([0, 4, 5, 6], 1.0, "REPLACE")
    obj.shape_key_add(name="rest")
    shift = obj.shape_key_add(name="bend")
    shift.data[4].co.z -= 0.02
    shift.value = 0.0
    shift.keyframe_insert(data_path="value", frame=1)
    shift.value = 1.0
    shift.keyframe_insert(data_path="value", frame=3)
    rig.keyframe_insert(data_path="location", frame=1)
    rig.location.z += 0.01
    rig.keyframe_insert(data_path="location", frame=3)
    motion = {
        "beat": [0, 0.5, 1],
        "plan": {"kneels": [{"side": "r", "beat": 0}]},
        "rig": {"roles": roles, "bones": bones, "floor": 1.195},
        "contact": {"r": [True] * 3},
    }
    opts = {"frames": [1, 3], "knees": {"l": ["pants"], "r": ["pants"]}}
    scene.frame_set(2, subframe=0.25)
    result = worker.mesh_audit(rig, motion, opts)
    joint = result["knees"]["r"]
    assert joint["status"] == "ok" and joint["hold_samples"] == 2
    assert [r["vertex"] for r in joint["trace"]] == [4, 4]
    np.testing.assert_allclose([r["center_height"] for r in joint["trace"]], [0.055, 0.065], atol=1e-6)
    np.testing.assert_allclose([r["height"] for r in joint["trace"]], [0.005, -0.005], atol=1e-6)
    assert joint["min_hold_frame"] == 3 and joint["trace"][0]["method"] == "weight"
    left = result["knees"]["l"]
    assert left["trace"][0]["vertex"] == 1 and left["min_hold_height"] is None
    mixed = worker.mesh_audit(rig, motion, dict(opts, isolate_parts=True, soles={"r": ["pants"]}))
    assert mixed["knees"] == result["knees"] and mixed["soles"]["r"]["min_height"] < joint["min_height"]
    assert scene.frame_current == 2 and scene.frame_subframe == 0.25
    # 第 3 フレームに衣装の頂点が消える場合、処理は測定できなかった時刻を残します。
    group = obj.vertex_groups.new(name="visible")
    group.add(list(range(len(mesh.vertices))), 0.5, "REPLACE")
    mask = obj.modifiers.new(name="visibility", type="MASK")
    mask.vertex_group = group.name
    for f, threshold in ((1, 0.1), (3, 0.9)):
        mask.threshold = threshold
        mask.keyframe_insert(data_path="threshold", frame=f)
    partial = worker.mesh_audit(rig, motion, opts)["knees"]["r"]
    assert partial["status"] == "partial" and partial["samples"] == 1
    assert partial["trace"][1]["height"] is None and partial["trace"][1]["flags"] == ["missing"]
    # 靴底もこの物体を使うとき、処理は空の形状に対する既存のエラーを維持します。
    try:
        worker.mesh_audit(rig, motion, dict(opts, soles={"r": ["pants"]}))
    except ValueError as exc:
        assert "pants" in str(exc)
    else:
        raise AssertionError("検査処理は空の物体から靴底の高さを取得できません。")
    assert scene.frame_current == 2 and scene.frame_subframe == 0.25
    print(json.dumps(result, allow_nan=False))


def test_blender_animated_knees(tmp_path):
    import pytest

    from astra_dance.bridge import blender_path

    try:
        command = blender_path()
    except ValueError as exc:
        pytest.skip(str(exc))
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    for name in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    args = [
        command,
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--offline-mode",
        "--python-exit-code",
        "13",
        "--python",
        str(Path(__file__).resolve()),
    ]
    completed = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, timeout=120, check=False)
    output = (completed.stdout + completed.stderr).decode("utf-8", "replace")
    assert completed.returncode == 0, output
    assert '"min_hold_frame"' in output


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    _blender()
