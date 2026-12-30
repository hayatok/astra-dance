"""Blender の専用プロセスが外部の Python パッケージを参照せずにシーンを操作します。"""

import json
import math
from pathlib import Path
import shutil
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector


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
    numeric={}
    for ob in s.objects:
        if ob.type not in ("EMPTY","ARMATURE"):
            continue
        for key in ob.keys():
            if type(ob[key])!=float or not math.isfinite(ob[key]):
                continue
            meta=ob.id_properties_ui(key).as_dict()
            path='["'+bpy.utils.escape_identifier(key)+'"]'
            driven=bool(ob.animation_data and ob.animation_data.drivers.find(path))
            numeric.setdefault(ob.name,{})[key]=dict(value=ob[key],lo=meta.get("min"),hi=meta.get("max"),driven=driven)
    return dict(blender=bpy.app.version_string,armature=rig.name,unit_scale=s.unit_settings.scale_length,properties=numeric,
                matrix_world=[list(row) for row in world],scale=list(world.to_scale()),
                bones=bones,meshes=count,vertices=verts,bounds=[lo,hi],
                objects=len(s.objects),actions=[a.name for a in bpy.data.actions],
                has_pose=old=="POSE",scene_rate=s.render.fps/s.render.fps_base,
                attached_shapes=sum(1 for o in s.objects if o.type=="MESH" and bound(o,rig) and o.data.shape_keys),
                objects_with_drivers=sum(1 for o in s.objects if o.animation_data and o.animation_data.drivers))


def channel_writer(rig,name):
    anim=rig.animation_data_create()
    previous=anim.action
    if previous is not None:
        previous.use_fake_user=True
    for track in anim.nla_tracks:
        track.mute=True
    anim.use_nla=False
    anim.action=None
    act=bpy.data.actions.new(name)
    slot=act.slots.new(id_type='OBJECT',name=rig.name)
    layer=act.layers.new("Dance")
    strip=layer.strips.new(type='KEYFRAME')
    bag=strip.channelbag(slot,ensure=True)
    anim.action=act
    anim.action_slot=slot
    if rig.type=="ARMATURE":
        rig.data.pose_position="POSE"
        for pb in rig.pose.bones:
            pb.matrix_basis=Matrix.Identity(4)
    linear=bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    def add(bone,key,curves):
        values=np.asarray(curves,dtype=np.float32)
        count=len(values)
        path=key if bone==rig else bone.path_from_id(key)
        for j,col in enumerate(values.T):
            fc=bag.fcurves.new(path,index=j,group_name=bone.name)
            pts=fc.keyframe_points
            pts.add(count=count)
            pairs=np.column_stack([np.arange(1,count+1,dtype=np.float32),col])
            pts.foreach_set("co",pairs.ravel())
            pts.foreach_set("interpolation",np.full(count,linear,dtype=np.int32))
            fc.update()
    return act,add


def layout(profile):
    front=np.asarray(profile["front"])
    origin=np.asarray(profile['origin'])
    basis=np.column_stack([np.cross([0.,0.,1.],front),-front,[0.,0.,1.]])
    return basis,origin


def check_rest(rig,profile):
    if len(rig.data.bones)!=len(profile["bones"]):
        raise ValueError("モデルと対応表の骨の数が異なります。担当者はこのモデル用の対応表で retarget を実行してください。")
    world=rig.matrix_world
    for name,b in profile["bones"].items():
        bone=rig.data.bones.get(name)
        if bone is None or (bone.parent and bone.parent.name)!=b['parent'] or (world@bone.head_local-Vector(b["head"])).length>2e-5 or np.max(np.abs(np.array((world@bone.matrix_local).to_quaternion().to_matrix())-b["axes"]))>1e-4:
            raise ValueError(f"骨 {name} の基準姿勢が対応表と一致しません。担当者は新しい対応表で retarget を実行してください。")


def set_controls(rig,m,add):
    import importlib.util
    spec=importlib.util.spec_from_file_location("astra_controls",Path(__file__).with_name("controllers.py"))
    driver=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.set_controls(rig,m,add)


def apply_animation(rig,m):
    s=bpy.context.scene
    profile=m["rig"]
    check_rest(rig,profile)
    basis,origin=layout(profile)
    action,add=channel_writer(rig,"Astra Dance  "+m["plan_id"][:10])
    s.frame_start=1
    s.frame_end=m["frames"]
    s.render.fps=m["fps"]
    s.render.fps_base=1.
    pos=origin+np.asarray(m["root"])@basis.T
    pb=rig.pose.bones
    root=profile["roles"]["pelvis"]
    b=profile["bones"][root]
    displacement=(pos-b["head"])@np.asarray(b["axes"])/np.mean(profile["scale"])
    if not pb[root].bone.use_local_location:
        raise ValueError("腰は親の座標系で移動を指定する設定です。担当者は対応する制御用の骨を選択してください。")
    if profile.get("controls"):
        set_controls(rig,m,add)
    else:
        add(pb[root],"location",displacement)
        for name,q in m["rotations"].items():
            pb[name].rotation_mode="QUATERNION"
            add(pb[name],"rotation_quaternion",q)
    for p in m["plan"]["phrases"]:
        frame=1+round(m["plan"]["score"]["times"][p["start"]]*m["fps"])
        s.timeline_markers.new(f"{p['name']}   {p['motif']}",frame=frame)
    rig["astra_plan"]=m["plan_id"]
    s.frame_set(1)
    return action


def verify_pose(rig,m,stride):
    s=bpy.context.scene
    profile=m["rig"]
    basis,origin=layout(profile)
    n=m["frames"]
    frames=sorted(set(range(0,n,max(1,stride)))|{n-1})
    errors={}
    feet={k:[] for k in ("l","r")}
    angles={k:[] for k in ("l","r")}
    for i in frames:
        s.frame_set(i+1)
        for role,name in profile["roles"].items():
            p=rig.pose.bones[name]
            actual=(np.array(rig.matrix_world@p.head)-origin)@basis
            err=float(np.linalg.norm(actual-m["positions"][role][i]))
            rec=errors.setdefault(role,dict(max=0.,frame=i+1))
            if err>rec["max"]:
                rec["max"]=err
                rec["frame"]=i+1
            if role in ("l_foot","r_foot"):
                rot=np.array((rig.matrix_world@p.matrix).to_quaternion().to_matrix())@np.asarray(profile["bones"][name]["axes"]).T
                angles[role[0]].append(basis.T@rot@basis)
                feet[role[0]].append(actual)
    soles={}
    for side in ("l","r"):
        xyz=np.array(feet[side])
        R=np.array(angles[side])
        mask=np.asarray(m["contact"][side])[frames].astype(bool)
        bone=profile["bones"][profile["roles"][side+"_foot"]]
        dz=origin[2]-bone["head"][2]
        points=xyz[:,None,:]+np.array([[0.,.04*profile["height"],dz],[0.,-.09*profile["height"],dz]])@R.transpose(0,2,1)
        slide=[]
        anchor=None
        prev=-1
        for j,fi in enumerate(frames):
            if not mask[j]:
                anchor=None
            else:
                if anchor is None or not all(m['contact'][side][prev:fi+1]):
                    anchor=points[j]
                slide.append(np.linalg.norm(points[j]-anchor,axis=1).max())
            prev=fi
        soles[side]=dict(max_contact_drift=float(max(slide,default=0.)),
                         max_floor_distance=float(np.max(abs(points[mask,:,2]))) if mask.any() else None)
    s.frame_set(1)
    return dict(samples=len(frames),stride=stride,by_role=errors,soles=soles,
                max_error=max(r["max"] for r in errors.values()))


def mesh_audit(rig,m,options):
    """処理はレンダリング前の評価済みメッシュを使い、別のオブジェクト間で面が交差するかを検査します。"""
    from mathutils.bvhtree import BVHTree
    s=bpy.context.scene
    groups=options.get("parts",{})
    pairs=options.get("pairs",[])
    soles=options.get("soles",{})
    frames=options["frames"]
    names={x for collection in [*groups.values(),*soles.values()] for x in collection}
    inputs={}
    for name in names:
        ob=s.objects.get(name)
        if not ob or ob.type!="MESH" or not bound(ob,rig):
            raise ValueError(f"担当者はメッシュ {name} の名前と骨格の関連付けを確認してください。")
        inputs[name]=ob
    hits=[dict(pair=pair,frames=[],max_intersecting_triangles=0) for pair in pairs]
    traces={side:[] for side in soles}
    for f in frames:
        s.frame_set(f)
        graph=bpy.context.evaluated_depsgraph_get()
        bounds={}
        trees={}
        coords={}
        def read_geo(name):
            if name in coords:
                return coords[name]
            obj=inputs[name].evaluated_get(graph)
            mesh=obj.data
            xyz=np.empty(len(mesh.vertices)*3,dtype=np.float32)
            mesh.vertices.foreach_get("co",xyz)
            mat=np.asarray(obj.matrix_world)
            xyz=xyz.reshape(-1,3)@mat[:3,:3].T+mat[:3,3]
            if not xyz.size:
                raise ValueError(f"メッシュ {name} が空です。担当者は検査するオブジェクトの表示設定を確認してください。")
            coords[name]=(xyz,mesh)
            bounds[name]=(xyz.min(axis=0),xyz.max(axis=0))
            return coords[name]
        def tree(name):
            if name not in trees:
                vertices,me=read_geo(name)
                tri=np.empty(len(me.loop_triangles)*3,dtype=np.int32)
                me.loop_triangles.foreach_get('vertices',tri)
                trees[name]=BVHTree.FromPolygons(vertices.tolist(),tri.reshape(-1,3).tolist(),all_triangles=True)
            return trees[name]
        for record in hits:
            first,second=record['pair']
            count=0
            for a in groups[first]:
                read_geo(a)
                for b in groups[second]:
                    read_geo(b)
                    if (bounds[a][0]>bounds[b][1]).any() or (bounds[b][0]>bounds[a][1]).any():
                        continue
                    count+=len(tree(a).overlap(tree(b)))
            if count:
                record['frames'].append(f)
                record['max_intersecting_triangles']=max(count,record['max_intersecting_triangles'])
        for side,objects in soles.items():
            z=min(float(read_geo(o)[0][:,2].min()) for o in objects)
            traces[side].append(z-m["rig"]["floor"])
    clearance={}
    for side,trace in traces.items():
        v=np.asarray(trace)
        mask=np.asarray(m["contact"][side],bool)[np.asarray(frames)-1]
        clearance[side]=dict(min_height=float(v.min()),min_frame=int(frames[int(v.argmin())]),
                   max_abs_contact_height=float(np.max(np.abs(v[mask]))) if np.any(mask) else None)
    s.frame_set(1)
    return dict(samples=len(frames),tested_frames=frames,intersections=hits,soles=clearance)


def export_selected(rig,dest,action):
    s=bpy.context.scene
    if dest.suffix.lower() not in (".glb",".fbx"):
        raise ValueError("担当者は出力の拡張子に .blend、.glb、.fbx を指定してください。")
    bpy.ops.object.select_all(action='DESELECT')
    for o in s.objects:
        if o.type in ("ARMATURE","EMPTY","MESH") and (o==rig or not o.hide_render) and bound(o,rig):
            if o.name in bpy.context.view_layer.objects:
                o.hide_select=False
                o.hide_viewport=False
                o.hide_set(False)
                o.select_set(True)
    bpy.context.view_layer.objects.active=rig
    if dest.suffix.lower()==".glb":
        meshes=[o for o in bpy.context.selected_objects if o.type=="MESH"]
        has_shapes=any(o.data.shape_keys for o in meshes)
        needs_mirror=any(mod.type=="MIRROR" and mod.show_render for o in meshes for mod in o.modifiers)
        if has_shapes and needs_mirror:
            raise ValueError("GLB の変形適用で表情の形状が消える可能性があります。担当者は .blend で保存し、作業用コピーで左右対称の処理と表情を確認してください。")
        response=bpy.ops.export_scene.gltf(filepath=str(dest),export_format="GLB",use_selection=True,
            export_skins=True,export_apply=not has_shapes,export_all_influences=True,export_animations=True,export_frame_range=True,
            export_animation_mode="SCENE",export_force_sampling=True,export_frame_step=1,
            export_anim_slide_to_zero=True,export_anim_scene_split_object=False,
            export_optimize_animation_size=False,export_morph_animation=False,
            export_cameras=False,export_lights=False,export_leaf_bone=False)
    else:
        response=bpy.ops.export_scene.fbx(filepath=str(dest),use_selection=True,add_leaf_bones=False,
            path_mode='COPY',embed_textures=True,bake_anim_use_all_actions=False,
            bake_anim_use_nla_strips=False,bake_anim=True,bake_anim_step=1.,
            bake_anim_simplify_factor=0.0,axis_forward='-Z',axis_up='Y')
    if "FINISHED" not in response or not dest.exists():
        raise ValueError("Blender はモデルを書き出せませんでした。担当者はログと出力形式を確認してください。")


def stage(profile):
    s=bpy.context.scene
    basis,O=layout(profile)
    H=profile["height"]
    world=bpy.data.worlds.new("Astra Studio")
    world.use_nodes=True
    s.world=world
    back=world.node_tree.nodes.get("Background")
    back.inputs[0].default_value=(.65,.75,1.,1.)
    back.inputs[1].default_value=.50
    s.view_settings.view_transform="AgX"
    try:
        s.view_settings.look="AgX - Medium High Contrast"
    except TypeError:
        pass
    s.view_settings.exposure=0.
    def area(name,xyz,color,power,radius):
        light=bpy.data.lights.new(name,'AREA')
        light.energy=power*H*H
        light.shape="DISK"
        light.size=radius*H
        light.color=color
        obj=bpy.data.objects.new(name,light)
        s.collection.objects.link(obj)
        v=basis@np.array(xyz)
        obj.location=O+H*v
        obj.rotation_euler=Vector([0,0,.54]-v).to_track_quat('-Z','Y').to_euler()
    area("Astra Key",(-1.45,-2.10,2.50),(1.,.9,.82),355,1.7)
    area("Astra Fill",(1.28,-1.6,1.3),(.60,.79,1.),155,1.25)
    area("Astra Rim",(.58,1.4,1.96),(.97,.87,1.),320,1.0)
    # 地面と奥の壁は連続した曲面です。処理は人物を横切る水平線を減らします。
    arc=np.linspace(0,np.pi*.5,27)
    yz=[(-40,0),*[(2.7+1.5*math.sin(a),1.5-1.5*math.cos(a)) for a in arc],(4.2,25.)]
    obj_mesh=bpy.data.meshes.new("Astra Floor")
    xyz=[O+basis@np.asarray([x,y,z-.00012])*H for y,z in yz for x in (-40.,40.)]
    obj_mesh.from_pydata(xyz,[],[(i,i+1,i+3,i+2) for i in range(0,len(xyz)-2,2)])
    obj_mesh.update()
    for poly in obj_mesh.polygons:
        poly.use_smooth=True
    obj=bpy.data.objects.new("Astra Floor",obj_mesh)
    s.collection.objects.link(obj)
    mat=bpy.data.materials.new("Astra Mist")
    mat.use_nodes=True
    mat.diffuse_color=(.37,.44,.56,1.)
    bsdf=mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value=mat.diffuse_color
    bsdf.inputs["Roughness"].default_value=.82
    obj_mesh.materials.append(mat)


def fitted(profile,view,motion,aspect):
    # 幅と奥行きの異なる各点から、透視投影しても手足が収まる最小の距離を求めます。
    H=profile["height"]
    theta=math.radians({"front":0,"side":90,"three":32,"back":180,"mv":-14}.get(view,0))
    along=np.array([math.sin(theta),-math.cos(theta),0.])
    right=np.array([math.cos(theta),math.sin(theta),0.])
    keys=dict(head=.175,l_hand=.117,r_hand=.117,l_forearm=.06,r_forearm=.06,
              l_heel=.042,r_heel=.042,l_ball=.055,r_ball=.055,l_shin=.035,r_shin=.035)
    sample=motion["positions"]
    projected=[]
    for name,width in keys.items():
        p=np.asarray(sample[name])/H
        projected.append(np.column_stack([p@right,p@along,p[:,2],np.full(len(p),width)]))
    x,d,z,pad=np.vstack(projected).T
    left,rightmost=np.min(x-pad),np.max(x+pad)
    cx=(left+rightmost)*.5
    cz=(max(1.0,np.max(z+pad))+min(0.,np.min(z+pad)))*.5
    center=right*cx+np.array([0.,0.,cz])
    distance=max(np.max(d+3.5*(abs(x-cx)+pad+.027)/aspect),
                 np.max(d+3.5*(abs(z-cz)+pad+.035)),2.08)
    return center*H,along*distance*H


def studio_camera(profile,view,motion,framing=None,track=None):
    s=bpy.context.scene
    basis,origin=layout(profile)
    H=profile["height"]
    if view=="source" and s.camera:
        return s.camera
    if view=="source":
        raise ValueError("入力モデルに撮影カメラがありません。担当者は front などの視点を指定してください。")
    offset,direction=fitted(profile,view,motion,s.render.resolution_x/s.render.resolution_y)
    if framing:
        offset=np.asarray(framing.get("center",[0.,0.,.5]))*H
        direction=direction/np.linalg.norm(direction)*framing["height"]*H*56/32
    center=origin+basis@offset
    camera=bpy.data.objects.new("Astra Camera "+view,bpy.data.cameras.new("Astra "+view))
    s.collection.objects.link(camera)
    camera.data.lens=56
    camera.data.sensor_fit="VERTICAL"
    camera.data.sensor_height=32
    camera.data.clip_start=max(.001,.01*H)
    camera.data.clip_end=H*90
    eye=center+basis@direction+np.array([0.,0.,(.063 if view!="mv" else -.04)*H])
    camera.location=eye
    camera.rotation_euler=Vector(center-eye).to_track_quat("-Z","Y").to_euler()
    s.camera=camera
    if view=="mv" and track:
        camera.data.lens=track["lens"]
        camera.data.sensor_height=track["sensor"]
        eyes=np.asarray(track["eye"])@basis.T+origin
        centers=np.asarray(track["center"])@basis.T+origin
        angles=np.array([list(Vector(d).to_track_quat("-Z","Y")) for d in centers-eyes])
        signs=np.where(np.sum(angles[1:]*angles[:-1],axis=1)<0,-1.,1.)
        angles[1:]*=np.cumprod(signs)[:,None]
        camera.rotation_mode="QUATERNION"
        action,add=channel_writer(camera,"Astra Shots")
        add(camera,"location",eyes)
        add(camera,"rotation_quaternion",angles)
        bag=action.layers[0].strips[0].channelbag(action.slots[0])
        for shot in track["shots"]:
            first=shot["frames"][0]
            s.timeline_markers.new("Astra   "+shot["mode"],frame=first)
            if first>1:
                for curve in bag.fcurves:
                    curve.keyframe_points[first-2].interpolation="CONSTANT"
        s.frame_set(1)
    return camera


def preview(job,motion):
    profile=motion["rig"]
    opts=job["preview"]
    s=bpy.context.scene
    render=s.render
    render.resolution_x=opts['width']
    render.resolution_y=opts['height']
    render.resolution_percentage=100
    render.pixel_aspect_x=render.pixel_aspect_y=1.
    engine=opts.get("engine","eevee")
    if engine!="source":
        render.engine={"eevee":"BLENDER_EEVEE","workbench":"BLENDER_WORKBENCH","cycles":"CYCLES"}[engine]
    if render.engine=="BLENDER_EEVEE":
        s.eevee.taa_render_samples=opts["samples"]
    if render.engine=="BLENDER_WORKBENCH":
        s.display.shading.light="STUDIO"
        s.display.shading.color_type="MATERIAL"
        s.display.shading.show_cavity=True
        s.display.shading.show_object_outline=False
        s.display.render_aa="5"
    if render.engine=="CYCLES":
        s.cycles.samples=opts["samples"]
        s.cycles.use_denoising=True
        s.cycles.max_bounces=3
        try:
            prefs=bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type="OPTIX"
            prefs.refresh_devices()
            if any(d.type=="OPTIX" for d in prefs.devices):
                for d in prefs.devices:
                    d.use=(d.type=="OPTIX")
                s.cycles.device="GPU"
        except Exception:
            s.cycles.device="CPU"
    render.use_file_extension=True
    render.image_settings.file_format="PNG"
    render.image_settings.color_mode="RGB"
    render.image_settings.color_depth='8'
    render.image_settings.compression=15
    render.use_compositing=False
    render.use_sequencer=False
    render.use_border=False
    render.use_persistent_data=True
    render.film_transparent=False
    if opts.get("studio"):
        stage(profile)
    original=s.camera
    cameras={key:studio_camera(profile,key,motion,opts.get("framing"),job.get("camera_track")) for key in opts["views"] if key!="source"}
    if "source" in opts["views"]:
        if not original:
            raise ValueError("入力モデルにカメラがありません。担当者は別の視点を選択してください。")
        cameras["source"]=original
    folder=Path(opts["folder"])
    for marker in s.timeline_markers:
        marker.camera=None
    render.use_stamp=False
    for view,camera in cameras.items():
        s.camera=camera
        todo=[f for f in opts["frames"] if not (folder/f"{view}-{f:06d}.png").is_file()]
        if len(todo)>2 and len(set(np.diff(todo)))==1 and 0<todo[1]-todo[0]<=100:
            s.frame_start=todo[0]
            s.frame_end=todo[-1]
            s.frame_step=todo[1]-todo[0]
            render.filepath=str(folder/f"{view}-######")
            bpy.ops.render.render(animation=True)
        else:
            for f in todo:
                s.frame_set(f)
                render.filepath=str(folder/f"{view}-{f:06d}.png")
                bpy.ops.render.render(write_still=True)
    return len(opts["frames"])*len(cameras)


def add_channels(rows,n):
    s=bpy.context.scene
    writers={}
    used=set()
    for track in rows:
        obj=s.objects.get(track["object"])
        key=track["key"]
        if obj is None or obj.type!="EMPTY" or type(obj.get(key))!=float:
            raise ValueError(f"担当者は channels の {key} を空の制御用オブジェクトの浮動小数点プロパティに対応付けてください。")
        path='["'+bpy.utils.escape_identifier(key)+'"]'
        if (obj.name,key) in used or (obj.animation_data and obj.animation_data.drivers.find(path)):
            raise ValueError(f"別のチャンネルかドライバーが {key} を制御しています。担当者は入力元を確認してください。")
        used.add((obj.name,key))
        if obj.name not in writers:
            _,writers[obj.name]=channel_writer(obj,"Astra Expression")
        meta=obj.id_properties_ui(key).as_dict()
        values=np.clip(np.asarray(track["values"]),meta.get("min",-1e30),meta.get("max",1e30))
        if values.shape!=(n,) or not np.isfinite(values).all():
            raise ValueError(f"担当者は表情 {key} の時系列を確認してください。")
        writers[obj.name](obj,path,values[:,None])
    s.frame_set(1)
    return len(used)


def production(job,rig):
    m=json.loads(Path(job["motion"]).read_text(encoding="utf8"))
    action=apply_animation(rig,m)
    result=dict(action=action.name,blender=bpy.app.version_string,frames=m["frames"])
    if job.get("channels"):
        result["channels"]=add_channels(job["channels"],m["frames"])
    if job.get("stride"):
        result["verification"]=verify_pose(rig,m,job["stride"])
    if job.get("audit"):
        result["mesh"]=mesh_audit(rig,m,job["audit"])
    if job.get("output"):
        dest=Path(job["output"])
        if dest.suffix.lower()==".blend":
            settings=job.get("scene",{})
            if settings.get("studio"):
                stage(m["rig"])
            if settings.get("camera"):
                scene=bpy.context.scene
                scene.render.resolution_x=settings["width"]
                scene.render.resolution_y=settings["height"]
                scene.render.resolution_percentage=100
                scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1.
                if settings["camera"]!="source":
                    for marker in scene.timeline_markers:
                        marker.camera=None
                    scene.render.use_border=False
                    scene.render.use_sequencer=False
                    scene.render.use_compositing=False
                studio_camera(m["rig"],settings["camera"],m,track=job.get("camera_track"))
            bpy.ops.file.make_paths_absolute()
            bpy.context.scene.render.filepath="//preview/"
            bpy.ops.wm.save_as_mainfile(filepath=str(dest),copy=True,relative_remap=False,compress=True)
        else:
            export_selected(rig,dest,action)
    if job.get("preview"):
        result["images"]=preview(job,m)
    return result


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
