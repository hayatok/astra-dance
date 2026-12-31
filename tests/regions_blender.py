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
