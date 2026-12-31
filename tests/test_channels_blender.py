"""試験は一時ファイルに動作を二度適用し、指と補助骨の回転を Blender で読み直します。"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np


def _make():
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    arm = bpy.data.armatures.new("Test")
    rig = bpy.data.objects.new("Test", arm)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    data = json.loads(Path("joints.json").read_text(encoding="utf8"))
    for name, row in data.items():
        bone = arm.edit_bones.new(name)
        bone.head, bone.tail = row["head"], row["tail"]
        if row["parent"]:
            bone.parent = arm.edit_bones[row["parent"]]
    for name, parent in (
        ("D01.L", "LeftHand"), ("Middle.02.R", "RightHand"), ("Ring.01.R", "RightHand"),
        ("Hair.A", "Head"), ("Hair.B", "Hair.A"), ("Drop", "Head"), ("Guided", "Head"),
    ):
        bone = arm.edit_bones.new(name)
        bone.parent = arm.edit_bones[parent]
        bone.head = bone.parent.tail
        bone.tail = [bone.head.x, bone.head.y + .04, bone.head.z]
    bpy.ops.object.mode_set(mode="OBJECT")
    limited = rig.pose.bones["Middle.02.R"].constraints.new("LIMIT_ROTATION")
    limited.owner_space = "LOCAL"
    limited.use_limit_x = True
    limited.min_x = math.radians(-20)
    limited.max_x = math.radians(60)
    rig.pose.bones["Guided"].driver_add("rotation_quaternion", 2).driver.type = "SUM"
    face = bpy.data.objects.new("Face", None)
    scene.collection.objects.link(face)
    for key in ("Blink", "Open"):
        face[key] = 0.
        face.id_properties_ui(key).update(min=0., max=1.)
    # 試験では同名の値を 2 か所に用意し、処理が指定した書き込み先だけを変更するか確認します。
    rig["Open"] = 0.
    rig.id_properties_ui("Open").update(min=0., max=1.)
    bpy.ops.wm.save_as_mainfile(filepath=str(Path("rig.blend").resolve()))


def _check():
    import bpy

    expected = json.loads(Path("expected.json").read_text(encoding="utf8"))
    bpy.ops.wm.open_mainfile(filepath=str(Path("second.blend").resolve()), load_ui=False, use_scripts=False)
    s = bpy.context.scene
    rig = s.objects["Test"]
    face = s.objects["Face"]
    assert (s.frame_start, s.frame_end) == (1, expected["frames"])
    rows = []
    for frame in range(1, s.frame_end + 1):
        s.frame_set(frame)
        for n, series in expected["tracks"].items():
            bone = rig.pose.bones[n]
            q = np.asarray(series[frame - 1])
            local = rig.convert_space(pose_bone=bone, matrix=bone.matrix, from_space="POSE", to_space="LOCAL")
            actual = np.asarray(local.to_quaternion())
            rows.append([n, frame, float(np.max(np.abs(np.asarray(bone.rotation_quaternion) - q))),
                         float(min(np.linalg.norm(actual - q), np.linalg.norm(actual + q)))])
        for row in expected["properties"]:
            obj = s.objects[row["object"]]
            key = row["key"]
            rows.append([key, frame, abs(obj[key] - row["values"][frame - 1]), 0.])
        assert face["Open"] == 0.
    result = {
        "samples": len(rows),
        "readback": max(rows, key=lambda x: x[2]),
        "evaluated": max(rows, key=lambda x: x[3]),
        "version": bpy.app.version_string,
    }
    Path("verification.json").write_text(json.dumps(result), encoding="utf8")


def _blender(command, path, action):
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUTF8="1")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    flags = ["--background", "--factory-startup", "--disable-autoexec", "--offline-mode",
             "--python-exit-code", "13", "--python", str(Path(__file__).resolve()), "--", action]
    result = subprocess.run([command, *flags], cwd=path, env=env, capture_output=True, timeout=120, check=False)
    assert result.returncode == 0, (result.stdout + result.stderr).decode("utf8", "replace")[-1800:]


def test_register_write_and_reopen(tmp_path):
    import pytest
    from conftest import mannequin
    from scipy.spatial.transform import Rotation

    from astra_dance.bridge import blender_path
    from astra_dance.channels import attach_channels, auxiliary_names
    from astra_dance.expression import expression_tracks
    from astra_dance.io import read, write
    from astra_dance.motion import generate_motion, retarget
    from astra_dance.music import make_score
    from astra_dance.plan import plan_choreography
    from astra_dance.production import apply_motion
    from astra_dance.rig import inspect_rig
    from astra_dance.validation import validate

    try:
        command = blender_path()
    except ValueError as exc:
        pytest.skip(str(exc))
    write(tmp_path / "joints.json", mannequin()["bones"])
    _blender(command, tmp_path, "make")
    path = tmp_path / "rig.blend"
    digest = sha256(path.read_bytes()).hexdigest()
    mapping = read(Path(__file__).resolve().parents[1] / "examples/channels-map.json")
    mapping["options"]["channels"]["vowel"]["object"] = "Test"
    rig = inspect_rig(path, mapping={**mapping, "floor": 0.})
    assert validate(rig) == "rig" and rig["ready"]
    info = rig["channel_info"]
    assert info["auxiliary"]["Guided"]["reason"] == "driven"
    assert info["expressions"]["vowel"]["reason"] == "armature_property"
    assert info["summary"]["expression_review"] == info["summary"]["expression_excluded"] == 0
    assert info["summary"]["finger_tracks"] == 1 and info["summary"]["finger_external"] == 1
    assert info["summary"]["auxiliary_external"] == 3
    plan = plan_choreography(make_score(120, 2), {
        "expression": {"curves": {"vowel": [[0, .1], [1, .8], [2, 0]]}, "blink_beats": [1]},
    })
    m = generate_motion(plan, rig, fps=24)
    x = np.linspace(0., .45, m["frames"])[:, None]
    tracks = {n: np.roll(Rotation.from_euler("x", x * i / 4.).as_quat(), 1, axis=1)
              for i, n in enumerate(sorted(auxiliary_names(rig)), 1)}
    first = attach_channels(m, tracks)
    applied = apply_motion(path, first, tmp_path / "first.blend", stride=1)
    assert applied["channels"] == 2
    repeated = retarget(first, rig)
    apply_motion(tmp_path / "first.blend", repeated, tmp_path / "second.blend", stride=1)
    write(tmp_path / "expected.json",
          {"frames": m["frames"], "tracks": {**tracks, "D01.L": m["rotations"]["D01.L"]},
           "properties": expression_tracks(first)})
    _blender(command, tmp_path, "check")
    result = read(tmp_path / "verification.json")
    assert result["samples"] == 7 * m["frames"]
    assert result["readback"][2] < 2.e-6, result
    assert result["evaluated"][3] < 2.e-6, result
    assert sha256(path.read_bytes()).hexdigest() == digest


if __name__ == "__main__":
    if sys.argv[-1] == "make":
        _make()
    elif sys.argv[-1] == "check":
        _check()
