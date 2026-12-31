"""試験処理は一つの物体に掌、胸と接合部の三角形を作ります。"""

import json
import sys
from pathlib import Path

import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[-1])
import worker  # noqa: E402

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
rig = bpy.data.objects.new("Arm", bpy.data.armatures.new("Arm"))
scene.collection.objects.link(rig)
scene.view_layers[0].objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for i, name in enumerate(["Wrist", "Thumb", "Chest"]):
    bone = rig.data.edit_bones.new(name)
    bone.head = (0, 0, i)
    bone.tail = (0, 0, i+1)
    if name == "Thumb":
        bone.parent = rig.data.edit_bones["Wrist"]
bpy.ops.object.mode_set(mode="OBJECT")
mesh = bpy.data.meshes.new("Data")
mesh.from_pydata(
    [(-1, -1, 0), (1, -1, 0), (0, 1, 0),
     (0, -.3, -1), (0, -.3, 1), (0, .7, .4),
     (4, -1, 0), (6, -1, 0), (5, 1, 0)],
    [], [(0, 1, 2), (3, 4, 5), (6, 7, 8)])
mesh.update()
obj = bpy.data.objects.new("skin", mesh)
scene.collection.objects.link(obj)
obj.parent = rig
for name, ids in [("Thumb", [3, 4, 5]), ("Chest", [0, 1, 2, 6, 7, 8]), ("Seam", [1])]:
    group = obj.vertex_groups.new(name=name)
    group.add(ids, 1., "REPLACE")
obj.shape_key_add(name="Basis")
key = obj.shape_key_add(name="Lift")
for i in [3, 4, 5]:
    key.data[i].co.z += 3.
key.value = 0.
key.keyframe_insert(data_path="value", frame=2)
key.value = 1.
key.keyframe_insert(data_path="value", frame=3)
obj.location = (7., 5., 1.)
cfg = dict(frames=[1, 2, 3], parts={
    "hand": dict(objects=["skin"], dominant_bones=["Wrist"], include_children=True),
    "with_seam": dict(objects=["skin"], vertex_groups=["Chest"], min_weight=.9),
    "chest": dict(objects=["skin"], vertex_groups=["Chest"], exclude_groups=["Seam"]),
    "empty": dict(objects=["skin"], vertex_groups=["NoGroup"]),
}, pairs=[["hand", n] for n in ["with_seam", "chest", "empty"]])
motion = dict(rig={"floor": 0.})
Path("result.json").write_text(json.dumps(worker.mesh_audit(rig, motion, cfg)), encoding="utf8")

# 処理が選択後の先頭を、元の物体の先頭にある別の材質と取り違えないことを確認します。
mesh.materials.append(bpy.data.materials.new("Skin"))
mesh.materials.append(bpy.data.materials.new("Outline"))
mesh.polygons[1].material_index = 1
mesh.update()
result = worker.mesh_audit(rig, motion, dict(cfg, outline_materials=["Outline"]))
contact, clear, missing = result["intersections"]
assert contact["by_material"]["outline"] == {"frames": [1, 2], "triangle_pairs": 2}
assert contact["by_material"]["surface"]["frames"] == []
assert clear["frames"] == [] and all(v["triangle_pairs"] == 0 for v in clear["by_material"].values())
assert missing["status"] == "untested" and missing["samples"] == 0

# 処理は材質の設定に関係なく、選択前の三角形番号と変形後のシーン座標を対応付けます。
camera = bpy.data.objects.new("View", bpy.data.cameras.new("Test"))
scene.collection.objects.link(camera)
camera.location = (7., 5., 4.)
for extra in ({}, {"outline_materials": ["Outline"]}):
    config = dict(cfg, contact_camera={"name": "View", "max_samples": 1}, **extra)
    contact, clear, missing = worker.mesh_audit(rig, motion, config)["intersections"]
    assert not clear["contact_view"] and not missing["contact_view"]
    assert [s["frame"] for s in contact["contact_view"]] == [1, 2]
    point = contact["contact_view"][0]["samples"][0]
    assert point["triangles"] == [1, 0] and point["projection"] == "inside"
    assert abs(point["point"][0] - 7.) < 1.e-5 and abs(point["point"][2] - 1.) < 1.e-5
    if extra:
        assert point["materials"] == ["Outline", "Skin"]
