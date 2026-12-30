"""生成器は身体の目標を対象リグの局所回転に変換します。"""

from __future__ import annotations

from copy import deepcopy
import re
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import minimum_filter1d

from .io import fingerprint
from . import clearance
from .kinematics import Body, T, aim, arms, from_quat, matrix, mv, norm, reconstruct, to_quat, two_link, unit
from .plan import validate_plan
from .rig import Skeleton, SIDES, branch, normalized_name
from .tracks import timeline, layers, lower_body, upper_body, lowpass, smooth


PACING={"raw":(.046,.996),"light":(.068,.99),"balanced":(.087,.988),"smooth":(.087,.993),"adaptive":(.087,.988)}


def _root(sk,lo,fps,reach,pace):
    seconds,ratio=PACING[pace]
    hip=matrix(lo["pitch"],lo["tilt"],lo["yaw"])
    ceiling=[]
    for s,sgn in SIDES:
        delta=mv(hip,sk.point(s+"_thigh")-sk.pelvis)
        xy=lo["hip_xy"]+delta[:,:2]
        foot=lo["ankle"][s]
        horizontal=norm(xy-foot[:,:2])
        max_z=np.sqrt(np.maximum((sum(sk.legs[s])*ratio)**2-horizontal**2,1.e-8))
        ceiling.append(foot[:,2]+max_z-delta[:,2])
    cap=np.minimum(*ceiling)
    z=sk.pelvis[2]-lo["hip_lower"]
    if reach:
        # 処理は限界に近づく区間の前後で腰を先に下げ、膝が急に伸びる現象を抑えます。
        band=max(1,round(seconds*fps))
        safe=minimum_filter1d(cap,size=2*band+1,mode="nearest")
        conservative=lowpass(safe,.057 if pace=="raw" else seconds*.84,fps)
        soft=(.009 if pace=="raw" else .014)*sk.leg
        z=np.minimum(cap,.5*(z+conservative-np.hypot(z-conservative,soft)))
        if pace!="raw":
            z=np.minimum(cap,lowpass(z,.032,fps))
    return np.column_stack([lo["hip_xy"],z]),hip


def _leg(body,lo,s,sign):
    sk=body.sk
    thigh,shin,foot=[sk.roles[s+"_"+name] for name in ("thigh","shin","foot")]
    start=body.location(thigh)
    ankle=lo["ankle"][s]
    yaw=lo['foot_yaw'][s]
    direction=matrix(z=yaw+.21*lo['yaw'])
    pole=mv(direction,[sign*.195,-1.,0.])
    knee,placed=two_link(start,ankle,pole,sk.legs[s])
    a=sk.head[shin]-sk.head[thigh]
    b=sk.head[foot]-sk.head[shin]
    hip_aim=aim(mv(direction,a),knee-start)@direction
    shin_aim=aim(mv(direction,b),placed-knee)@direction
    body.set(thigh,world=hip_aim)
    body.set(shin,world=shin_aim)
    body.set(foot,world=matrix(x=lo["foot_pitch"][s],z=yaw))


def _torso(body,lo,up,fields,beat,fps):
    sk=body.sk
    torso=[n for n in sk.spine if n!=sk.roles.get('neck')]
    chest_yaw=.30*lo["yaw"]+up["yaw"]
    for j,bone in enumerate(torso):
        w=(j+1)/len(torso)
        xyz=np.column_stack([lo["pitch"],lo["tilt"],lo["yaw"]])*(1-w)
        xyz+=np.column_stack([up["pitch"],up["tilt"],chest_yaw])*w
        xyz[:,0]+=.029*np.sin(np.pi*w)*np.sin(np.pi*beat+.37)*fields["live"]
        body.set(bone,world=Rotation.from_euler("xyz",xyz).as_matrix())
    face_yaw=up["gaze"]+.18*lo["yaw"]
    face_pitch=.048*fields["pitch"]*fields["energy"]*fields['live']+.14*up["pitch"]+.018*up["breath"]
    face_tilt=lowpass(up["tilt"]*.37+.029*fields["live"]*np.sin(np.pi*(beat-.17)),.056,fps)
    face_tilt+=np.deg2rad(fields["body"]["roll"])
    face_pitch+=np.deg2rad(fields["body"]["nod"])
    if "neck" in sk.roles:
        neck=sk.roles["neck"]
        body.set(neck,world=matrix(.47*(face_pitch+up["pitch"]),.55*(face_tilt+up["tilt"]),.56*(face_yaw+chest_yaw)))
    body.set(sk.roles["head"],world=matrix(face_pitch,face_tilt,face_yaw))
    for s,sign in SIDES:
        collar=sk.roles.get(s+"_collar")
        if collar:
            hand=up["hands"][s]
            length=np.maximum(hand[:,2]+.25,0.)
            elevation=lowpass(.265*length+.05*hand[:,3],.063,fps)
            protract=lowpass(.195*hand[:,1]+.052*up["accent"],.06,fps)
            parent=body.inherited(collar)
            body.set(collar,world=parent@matrix(y=-sign*elevation,z=-sign*protract))


def _fingers(body,s,sign,curl):
    sk=body.sk
    hand=sk.roles[s+"_hand"]
    for name in sk.order:
        if hand not in branch(sk.bones,name)[:-1]:
            continue
        _,key=normalized_name(name)
        match=re.search(r"(thumb|index|middle|ring|little|pinky)(?:0?)([123])$",key)
        if not match:
            continue
        digit,n=match.groups()
        weight={"thumb":.34,"index":.72,"middle":1.,"ring":1.06,"little":1.1,"pinky":1.1}[digit]
        angle=weight*np.deg2rad((3.+[53.,68.,38.][int(n)-1]*lowpass(curl,.024*int(n),body.fps)))
        b=sk.bones[name]
        if not any(c["type"]=="LIMIT_ROTATION" and c["space"]=="LOCAL" for c in b["constraints"]):
            continue
        body.set(name,local=matrix(x=angle))


def _cloth(body,lo,beat,fields):
    sk=body.sk
    # 処理は腰から放射状に配置した衣装の骨を検出し、脚に近い方向を優先して開きます。
    items=clearance.skirt(sk)
    pelvis=sk.roles["pelvis"]
    if not items:
        return
    hiprot=body.delta[pelvis]
    thighs=[]
    for s,sign in SIDES:
        hip=sk.roles[s+"_thigh"]
        knee=sk.roles[s+"_shin"]
        v=unit(mv(T(hiprot),body.pos[knee]-body.pos[hip]))
        thighs.append(v)
    for name in items:
        if name not in sk.bones:
            raise ValueError(f"担当者は衣装の対応表にある骨名 {name} を確認してください。")
        radial=sk.head[name]-sk.pelvis
        radial[2]=0
        radial=unit(radial)
        w=np.clip(.5+radial[0]*.82,0.,1.)
        d=thighs[0]*w+thighs[1]*(1-w)
        out=d@radial
        extra=np.maximum(out-.06,0.)*.67+.042
        amplitude=lowpass(extra,.053,body.fps)
        flutter=.018*np.sin(np.pi*beat*2+radial[0])*fields["live"]
        body.set(name,world=hiprot@matrix(x=radial[1]*amplitude,y=-radial[0]*amplitude,z=flutter))
    for name in sk.order:
        if re.search(r'ribbon|リボン',name,re.I) and any(k in items for k in branch(sk.bones,name)):
            wobble=lowpass(.036*np.sin(np.pi*beat-.82)*fields["live"]-.15*lo["tilt"],.076,body.fps)
            body.set(name,local=matrix(x=-.054+abs(wobble),z=wobble))


def _edit(body,edits,beats):
    if not edits:
        return body
    rotations=body.rotations()
    for edit in edits:
        name=body.sk.roles.get(edit["joint"],edit["joint"])
        if name not in body.sk.bones:
            raise ValueError(f"編集対象の骨 {name} が見つかりません。担当者は関節の役割または対象リグの骨名を確認してください。")
        v=smooth(1-np.abs(beats-edit['beat'])/edit.get("radius",.5))
        base=from_quat(rotations[name]) if name in rotations else body.identity
        rot=base@Rotation.from_euler("xyz",v[:,None]*edit["degrees"],degrees=True).as_matrix()
        rotations[name]=to_quat(rot)
    return reconstruct(body.sk,body.root,rotations,body.fps)


def _pack(body,beats,planted,targets,plan,options):
    sk=body.sk
    point=body.points()
    head=sk.roles["head"]
    tips={"face":point["head"]+mv(body.delta[head],[0.,-.049*sk.height,.053*sk.height])}
    for s,sign in SIDES:
        name=sk.roles[s+"_foot"]
        floor=sk.point(s+"_foot")[2]
        delta=body.delta[name]
        # 処理は靴底を近似する二点を足と同じ回転で動かします。
        toe=sk.point(s+"_toe")-sk.point(s+"_foot") if s+"_toe" in sk.roles else np.array([0.,-.145*sk.leg,0.])
        front=max(.135*sk.leg,min(.265*sk.leg,-toe[1]+.034*sk.leg))
        tips[s+"_ball"]=point[s+"_foot"]+mv(delta,[toe[0],-front,-floor])
        tips[s+"_heel"]=point[s+"_foot"]+mv(delta,[0.,.042*sk.leg,-floor])
        hand=sk.roles[s+"_hand"]
        fingers=[b for b in sk.order if hand in branch(sk.bones,b)[:-1]
                 and re.search(r'middle|中指',b,re.I)]
        end=fingers[-1] if fingers else hand
        tail=sk.world.T@(np.asarray(sk.bones[end]["tail"])-sk.origin)
        if fingers:
            tips[s+"_tip"]=body.pos[end]+mv(body.delta[end],tail-sk.head[end])
        else:
            extension=unit(tail-sk.head[hand])*sum(sk.arms[s])*.295
            tips[s+"_tip"]=point[s+"_hand"]+mv(body.delta[hand],extension)
    return dict(schema="astra.motion/1",fps=body.fps,frames=len(beats),rig=sk.rig,plan=plan,
                plan_id=fingerprint(plan),settings=options,
                beat=np.round(beats,7),root=np.round(body.root,8),
                contact={s:planted[s].astype(int) for s,_ in SIDES},
                positions={k:np.round(x,7) for k,x in {**point,**tips}.items()},
                rotations={k:np.round(x,8) for k,x in body.rotations().items()},
                targets={k:np.round(x,7) for k,x in targets.items()},
                constraints={k:{"max_correction_deg":round(float(np.max(v)),3),
                                "frame":int(np.argmax(v))+1} for k,v in body.limited.items()})


def generate_motion(plan,rig,*,fps=30,support="early",curve="phrase",bounded=True,reach=True,cloth=True,avoid=True,face_space=0.,extra_hem=0.,pace="adaptive"):
    validate_plan(plan)
    if support not in ("early","late","none") or curve not in ("phrase","linear","smooth"):
        raise ValueError("担当者は support と curve の選択肢を確認してください。")
    if not isinstance(pace,str) or pace not in PACING:
        raise ValueError(f"担当者は pace に {list(PACING)} から加減速の設定を指定してください。")
    if not (0<=face_space<=.9 and 0<=extra_hem<=.3):
        raise ValueError("担当者は face_space に 0 から 0.9、extra_hem に 0 から 0.3 の範囲の値を指定してください。")
    sk=Skeleton(rig)
    sec,beat,rate=timeline(plan,fps)
    fields=layers(plan,beat,fps)
    lo=lower_body(plan,sk,beat,fps,fields,support=support)
    up=upper_body(plan,beat,rate,fps,fields,curve=curve,pace=pace)
    root,hip=_root(sk,lo,fps,reach,pace)
    body=Body(sk,root,fps)
    body.set(sk.roles["pelvis"],world=hip)
    _torso(body,lo,up,fields,beat,fps)
    targets={}
    planned,goals=clearance.targets(body,up,avoid,face_space,extra_hem)
    for s,sign in SIDES:
        _leg(body,lo,s,sign)
        targets[s+"_foot"]=lo["ankle"][s]
        dest,tip,curl=arms(body,up,s,sign,goals[s],bounded=bounded)
        targets[s+"_request"]=planned[s]
        targets[s+"_hand"]=dest
        _fingers(body,s,sign,curl)
    if cloth:
        _cloth(body,lo,beat,fields)
    body=_edit(body.complete(),plan.get("edits",[]),beat)
    settings=dict(support=support,curve=curve,bounded=bounded,reach=reach,cloth=cloth,avoid=avoid,
                  face_space=face_space,extra_hem=extra_hem,pace=pace)
    return _pack(body,beat,lo["plant"],targets,plan,settings)


def validate_motion(motion):
    if not isinstance(motion,dict) or motion.get("schema")!="astra.motion/1":
        raise ValueError("処理には astra.motion/1 が必要です。担当者は generate-motion の出力を指定してください。")
    n=motion.get('frames')
    if type(n)!=int or n<2 or n>150000 or type(motion.get("fps"))!=int or not 12<=motion["fps"]<=120:
        raise ValueError("動作の長さか再生速度が不正です。担当者は動作を再生成してください。")
    validate_plan(motion.get("plan"))
    sk=Skeleton(motion["rig"])
    if motion.get("plan_id")!=fingerprint(motion["plan"]):
        raise ValueError("動作内の計画が変更されています。担当者は変更した計画から generate-motion を再実行してください。")
    if any(not isinstance(motion.get(k),dict) for k in ("positions","rotations","targets","contact","settings")):
        raise ValueError("処理に必要な関節か接地の情報がありません。担当者は動作を再生成してください。")
    for s in "lr":
        if not all(s+"_"+a in motion["positions"] for a in ("ball","heel")) or s not in motion["contact"] or not all(s+"_"+a in motion["targets"] for a in ("hand","foot")):
            raise ValueError("手足の動作目標か接地の記録が不足しています。担当者は動作を再生成してください。")
    expected=[sk.roles[r] for r in ("pelvis","head","l_shin","r_shin","l_thigh","r_thigh","l_foot","r_foot")]
    if set(sk.roles)-motion["positions"].keys() or not all(n in motion["rotations"] for n in expected):
        raise ValueError("担当者は対応表と関節位置、腰の回転がそろったファイルを指定してください。")
    def check(a,shape):
        x=np.asarray(a)
        return x.shape==shape and x.dtype.kind in "iuf" and np.isfinite(x).all()
    if not check(motion["beat"],(n,)) or not check(motion["root"],(n,3)) or np.any(np.diff(motion["beat"])<0):
        raise ValueError("拍か腰の軌跡に欠損があります。担当者は元の計画から動作を再生成してください。")
    for channel,size in (("positions",3),("rotations",4),("targets",3)):
        for k,v in motion[channel].items():
            if not check(v,(n,size)):
                raise ValueError(f"{channel} の {k} に不足か無効な座標があります。担当者は各フレームの値を確認してください。")
            if size==4 and (k not in sk.bones or np.max(np.abs(norm(v)-1))>.001):
                raise ValueError(f"骨 {k} の回転が不正です。担当者はボーン名と単位クォータニオンを確認してください。")
    for key in "lr":
        if not check(motion["contact"][key],(n,)) or not np.isin(motion["contact"][key],[0,1]).all():
            raise ValueError("担当者は接地を表す contact に各フレームの 0 または 1 を指定してください。")
    return motion


def retarget(motion,rig):
    validate_motion(motion)
    out=generate_motion(deepcopy(motion["plan"]),rig,fps=motion["fps"],**motion["settings"])
    if motion.get("changes"):
        from .refine import patch
        for op in motion["changes"]:
            out=patch(out,op)
    return out


def refresh(motion):
    sk=Skeleton(motion["rig"])
    body=reconstruct(sk,motion["root"],motion["rotations"],motion["fps"])
    return _pack(body,np.asarray(motion["beat"]),{s:np.asarray(a) for s,a in motion["contact"].items()},
                 motion["targets"],motion["plan"],motion["settings"])
