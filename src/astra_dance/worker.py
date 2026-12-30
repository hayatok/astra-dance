"""Blender の専用プロセスが外部の Python パッケージを参照せずにシーンを操作します。"""

import json
import math
from pathlib import Path
import shutil
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


def open_model(path):
    p=Path(path)
    kind=p.suffix.lower()
    if kind==".blend":
        bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False,use_scripts=False)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if kind==".fbx":
            bpy.ops.import_scene.fbx(filepath=str(p),use_anim=True)
        else:
            if kind==".vrm":
                alt=Path.cwd()/"input.glb"
                shutil.copyfile(p,alt)
                p=alt
            bpy.ops.import_scene.gltf(filepath=str(p))
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.view_layer.update()


def armature(name):
    rigs=[o for o in bpy.context.scene.objects if o.type=="ARMATURE"]
    if not rigs:
        raise ValueError("Blender はこのシーンに骨格を検出できません。担当者はリグを設定したモデルを指定してください。")
    chosen=next((o for o in rigs if o.name==name),None)
    if chosen is not None:
        return chosen
    if len(rigs)!=1 or name:
        raise ValueError(f"担当者は --armature で対象を選択してください。Blender が検出した骨格名は {[o.name for o in rigs]} です。")
    return rigs[0]


def bound(o,rig):
    if o==rig:
        return True
    if o.type=="MESH" and o.find_armature()==rig:
        return True
    parent=o.parent
    while parent:
        if parent==rig:
            return True
        parent=parent.parent
    return False


def constraint(c,rig):
    d=dict(type=c.type,name=c.name,influence=round(c.influence,6),mute=c.mute,space=c.owner_space)
    if c.type=="LIMIT_ROTATION":
        d["order"]=c.euler_order
        d["degrees"]={k:[math.degrees(getattr(c,"min_"+k)),math.degrees(getattr(c,"max_"+k))]
                      for k in "xyz" if getattr(c,"use_limit_"+k)}
    if hasattr(c,"target"):
        d.update(target=c.target.name if c.target else None,
                 self_target=(c.target==rig),bone=getattr(c,"subtarget",""))
    if c.type=="IK":
        d.update(chain=c.chain_count,pole=c.pole_subtarget,pole_angle=math.degrees(c.pole_angle),
                 stretch=c.use_stretch,rotation=c.use_rotation)
    return d


def measure(rig):
    s=bpy.context.scene
    world=rig.matrix_world.copy()
    bones={}
    for b in rig.data.bones:
        p=rig.pose.bones[b.name]
        bones[b.name]=dict(parent=b.parent.name if b.parent else None,
            head=list(world@b.head_local),tail=list(world@b.tail_local),
            axes=[list(row) for row in (world@b.matrix_local).to_quaternion().to_matrix()],
            roll=math.degrees(b.AxisRollFromMatrix(b.matrix_local.to_3x3())[1]),
            deform=b.use_deform,connected=b.use_connect,inherit_rotation=b.use_inherit_rotation,
            locks=list(p.lock_rotation),location_locks=list(p.lock_location),
            constraints=[constraint(c,rig) for c in p.constraints])
    count=verts=0
    lows=[]
    highs=[]
    floor_points=[]
    old=rig.data.pose_position
    rig.data.pose_position="REST"
    bpy.context.view_layer.update()
    for o in s.objects:
        if o.type!="MESH" or o.hide_render or not bound(o,rig) or not o.data.vertices:
            continue
        xyz=np.empty(len(o.data.vertices)*3,dtype=np.float32)
        o.data.vertices.foreach_get("co",xyz)
        mat=np.asarray(o.matrix_world,dtype=np.float32)
        xyz=xyz.reshape(-1,3)@mat[:3,:3].T+mat[:3,3]
        if not np.isfinite(xyz).all():
            raise ValueError(f"メッシュ {o.name} に無効な座標があります。担当者はモデルを確認してください。")
        lows.append(xyz.min(axis=0))
        highs.append(xyz.max(axis=0))
        floor_points.append(xyz[np.argmin(xyz[:,2])])
        count+=1
        verts+=len(xyz)
    rig.data.pose_position=old
    if count:
        lo=np.min(lows,axis=0).tolist()
        hi=np.max(highs,axis=0).tolist()
    else:
        all_heads=np.array([b["head"] for b in bones.values()])
        if not len(all_heads):
            raise ValueError("骨格にはボーンがありません。担当者は別の骨格を選んでください。")
        lo,hi=all_heads.min(axis=0).tolist(),all_heads.max(axis=0).tolist()
    return dict(blender=bpy.app.version_string,armature=rig.name,unit_scale=s.unit_settings.scale_length,
                matrix_world=[list(row) for row in world],scale=list(world.to_scale()),
                bones=bones,meshes=count,vertices=verts,bounds=[lo,hi],
                objects=len(s.objects),actions=[a.name for a in bpy.data.actions],
                has_pose=old=="POSE",scene_rate=s.render.fps/s.render.fps_base,
                attached_shapes=sum(1 for o in s.objects if o.type=="MESH" and bound(o,rig) and o.data.shape_keys),
                objects_with_drivers=sum(1 for o in s.objects if o.animation_data and o.animation_data.drivers))


def main(job):
    open_model(job["model"])
    rig=armature(job.get("armature"))
    if job["mode"]=="inspect":
        return measure(rig)
    return production(job,rig)


def entry():
    job=json.loads(Path(sys.argv[sys.argv.index("--")+1]).read_text(encoding="utf8"))
    try:
        result=main(job)
    except (ValueError,RuntimeError) as e:
        Path(job["result"]).write_text(json.dumps({"error":str(e)},ensure_ascii=False),encoding='utf8')
        raise
    Path(job["result"]).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf8')


if __name__=="__main__":
    entry()
