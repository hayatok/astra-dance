"""試験は同時に動く瞬きと母音の重みを、GLB と再読込したシーンの両方で照合します。"""

import json
import os
import subprocess
from pathlib import Path
import sys

import numpy as np


def _build():
    import bpy

    sys.path.insert(0, str(Path(__file__).parent))
    from test_channels_blender import _make
    _make()
    scene = bpy.context.scene
    rig = scene.objects["Test"]
    rig["Blink"] = 0.
    mesh = bpy.data.meshes.new("Mask")
    mesh.from_pydata([[-.1, 0., 1.52], [.1, 0., 1.52], [0., 0., 1.75]], [], [[0, 1, 2]])
    mesh.update()
    obj = bpy.data.objects.new("Mask", mesh)
    scene.collection.objects.link(obj)
    obj.parent = rig
    group = obj.vertex_groups.new(name="Head")
    group.add([0, 1, 2], 1., 'REPLACE')
    mod = obj.modifiers.new("Rig", "ARMATURE")
    mod.object = rig
    obj.shape_key_add(name="Basis")
    for i, (shape, source, key) in enumerate([("Lid", "Face", "Blink"), ("Mouth", "Test", "Open")]):
        block = obj.shape_key_add(name=shape)
        block.data[i].co.z -= .08
        curve = block.driver_add("value")
        curve.driver.type = "AVERAGE"
        var = curve.driver.variables.new()
        var.type = "SINGLE_PROP"
        var.targets[0].id = scene.objects[source]
        var.targets[0].data_path = f'["{key}"]'
    bpy.ops.wm.save_as_mainfile(filepath=str(Path("expressions.blend").resolve()))


def _reopen():
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.render.fps_base = 1.
    bpy.ops.import_scene.gltf(filepath=str(Path("with.glb").resolve()))
    obj, = [o for o in scene.objects if o.type == "MESH" and o.data.shape_keys]
    rig, = [o for o in scene.objects if o.type == "ARMATURE"]
    frame_range = list(rig.animation_data.action.frame_range)
    rows = []
    for i in range(24):
        scene.frame_set(i)
        keys = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.shape_keys.key_blocks
        rows.append([keys[k].value for k in ("Lid", "Mouth")])
    Path("weights.json").write_text(json.dumps([frame_range, rows, len(obj.data.vertices), len(rig.data.bones)]))


def _blender(tmp_path, command, arg):
    flags = ["-b", "--factory-startup", "--offline-mode", "--disable-autoexec", "--python-exit-code", "13",
             "--python", str(Path(__file__).resolve()), "--", arg]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    result = subprocess.run([command, *flags], cwd=tmp_path, env=env, capture_output=True, timeout=120)
    assert result.returncode == 0, (result.stdout + result.stderr).decode("utf8", "replace")[-1800:]


def test_export_and_reopen_weights(tmp_path):
    import pytest
    from conftest import mannequin
    from astra_dance.bridge import blender_path
    from astra_dance.expression import expression_tracks
    from astra_dance.glb_morphs import read_weights
    from astra_dance.io import read, write
    from astra_dance.motion import generate_motion
    from astra_dance.music import make_score
    from astra_dance.plan import plan_choreography
    from astra_dance.production import apply_motion, verify_glb
    from astra_dance.rig import inspect_rig, map_rig
    try:
        binary = blender_path()
    except ValueError as exc:
        pytest.skip(str(exc))
    write(tmp_path / "joints.json", mannequin()["bones"])
    _blender(tmp_path, binary, "build")
    src = tmp_path / "expressions.blend"
    mapping = dict(floor=0., options={"channels":{
        "blink_l": {"object": "Face", "property": "Blink"},
        "vowel": {"object": "Test", "property": "Open"},
    }})
    rig = inspect_rig(src, mapping=mapping)
    assert rig["properties"]["Face"]["Blink"]["shape_targets"] == 1
    assert rig["properties"]["Test"]["Blink"]["shape_targets"] == 0
    wrong = map_rig(rig, dict(floor=0., options={"channels": {"blink_l": {"object": "Test", "property": "Blink"}}}))
    assert wrong["channel_info"]["expressions"]["blink_l"]["shape_candidates"] == ["Face"]
    assert wrong["channel_info"]["summary"]["expression_review"] == 1
    intent = {"expression": {"curves": {"vowel": [[0, 0], [1, .8], [2, 0]]}, "blink_beats": [1]}}
    m = generate_motion(plan_choreography(make_score(120, 2), intent), rig, fps=24)
    curves = np.array([v["values"] for v in expression_tracks(m)]).T
    assert curves[12].min() > .7
    with pytest.raises(ValueError, match="glb"):
        apply_motion(src, m, tmp_path / "bad.blend", morphs=True)
    old = apply_motion(src, m, tmp_path / "old.glb")
    assert not read_weights(tmp_path / "old.glb")
    assert old["morphs"]["status"] == "disabled" and old["morphs"]["omitted_or_unverified"] == 2
    new = apply_motion(src, m, tmp_path / "with.glb", morphs=True)
    from astra_dance.quality import evaluate
    from astra_dance.production import verify_model
    from copy import deepcopy
    misplaced = deepcopy(m)
    misplaced["rig"]["options"]["channels"]["blink_l"]["object"] = "Test"
    stale = verify_model(src, misplaced, stride=6)
    assert stale["shape_conflicts"] == {"blink_l": ["Face"]}
    assert evaluate(misplaced, verification=stale)["summary"]["counts"]["other_shape_input"] == 1
    with pytest.raises(ValueError, match="入力先"):
        evaluate(m, verification=stale)
    report = new["morphs"]
    assert report["status"] == "verified" and report["matched"] == 2, report
    assert report["negative_targets"] == 0 and not report["warnings"]
    assert all(len(v["targets"]) == 1 for v in report["sources"].values())
    with pytest.raises(ValueError, match="同じ GLB"):
        verify_glb(tmp_path/"old.glb", new)
    with pytest.raises(ValueError, match="制御元"):
        verify_glb(tmp_path/"with.glb", new, pair=["blink_l","not_found"], active_above=.5)
    playback = verify_glb(tmp_path/"with.glb", new, pair=["blink_l","vowel"], active_above=.5)
    assert playback["status"] == "tested" and playback["comparisons"] == 48
    assert playback["negative_targets"] == 0 and not playback["warnings"]
    assert playback["simultaneous"]["samples"] == int(np.all(curves > .5, axis=1).sum())
    assert playback["max_abs_error"] < 1.e-5 and playback["max_interpolated_error"] < 1.e-5
    disabled = verify_glb(tmp_path/"old.glb", old)
    assert disabled["status"] == "untested" and disabled["max_abs_error"] is None
    track, = read_weights(tmp_path / "with.glb").values()
    np.testing.assert_allclose(track["values"], curves, atol=.00011)
    np.testing.assert_allclose(track["seconds"], np.arange(24)/24, atol=1.e-6)
    _blender(tmp_path, binary, "reopen")
    extent, imported, n, bones = read(tmp_path / "weights.json")
    assert n == 3 and bones == len(rig["bones"]) and extent == [0., 23.]
    np.testing.assert_allclose(imported, curves, atol=.00011)


def test_omitted_drivers_and_weights(monkeypatch):
    from astra_dance import glb_morphs
    captured = dict(frames=2, fps=30, sources={"blink": dict(targets=[])}, targets={"eye":[
        dict(name="lid", sources=["blink"]), dict(name="off", reason="disabled_driver", sources=[]),
        dict(name="broken", reason="invalid_driver", sources=[]), dict(name="brow", sources=[])]},
        expected={"eye":np.zeros((2, 4))})
    monkeypatch.setattr(glb_morphs, "read_weights", lambda _: {
        "eye": dict(names=["lid"], seconds=np.array([0., 1./30]), values=np.array([[0.], [.9]]), node=0, animation=0)})
    r = glb_morphs.verify("test.glb",captured,True)
    assert r["status"] == "partial" and r["missing_sources"] == ["blink"]
    assert [v["reason"] for v in r["targets"]] == ["value_mismatch","disabled_driver","invalid_driver","shape_missing"]


def test_signed_weights_and_playback_warnings(monkeypatch):
    from astra_dance import glb_morphs

    weights = np.array([[0., 1.], [-.85, 0.], [-.4, 0.]])
    curves = {"Mask": {"node": 2, "animation": 0, "names": ["Mouth", "Lid"],
                       "seconds": np.arange(3) / 24, "values": weights}}
    monkeypatch.setattr(glb_morphs, "read_weights", lambda _: curves)
    fields = [{"name": name, "sources": []} for name in curves["Mask"]["names"]]
    captured = {"frames": 3, "fps": 24, "sources": {}, "targets": {"Mask": fields}, "expected": {"Mask": weights}}
    export = glb_morphs.verify("test.glb", captured, True)
    assert export["status"] == "verified" and export["max_abs_error"] == 0
    assert export["negative_targets"] == 1 and len(export["warnings"]) == 1
    assert "Mouth" in export["warnings"][0] and "-0.85" in export["warnings"][0]

    peak = {"frame": 2, "object": "Mask", "shape": "Mouth", "error": .85}
    replay = glb_morphs._warnings(curves, peak, .85)
    assert replay["negative_targets"] == 1 and len(replay["warnings"]) == 2
    assert "第 2 フレーム" in replay["warnings"][1]
    peak["error"] = .00011669
    assert glb_morphs._warnings(curves, peak, .00002918)["warnings"] == export["warnings"]


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    if sys.argv[-1] == "build":
        _build()
    elif sys.argv[-1] == "reopen":
        _reopen()
