"""修正処理は選択した骨と時間帯だけに補正量を合成し、元の動作を保存します。"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from . import corrections
from .channels import auxiliary_names
from .io import fingerprint
from .kinematics import T, from_quat, to_quat, unit
from .motion import generate_motion, refresh, validate_motion
from .protection import Protection, same_pose
from .quality import evaluate
from .rig import Skeleton, branch
from .tracks import lowpass, smooth

FIXES=("auto","feet","support","clothes","face","hands","hand-path","smooth","angle","refresh")
REMEDY={"slide":"feet","underground":"feet","float":"feet","target":"feet","support":"support",
        "collision":"clothes","face":"face","overlap":"hands","cache":"refresh","limit":"refresh"}


def motion_id(m):
    return fingerprint([m["rig"]["signature"],m["fps"],m["plan_id"],m["root"],m["rotations"],m["contact"]])


def _blend(q,t,weight):
    a=from_quat(q)
    b=from_quat(t)
    step=Rotation.from_matrix(T(a)@b).as_rotvec()*weight[:,None]
    r=to_quat(a@Rotation.from_rotvec(step).as_matrix())
    r[(q*r).sum(axis=1)<0]*=-1
    return np.round(r,8)


def _windows(motion,fix,frames,report,fade):
    n=motion['frames']
    dates=frames or (1,n)
    a,b=dates
    if type(a)!=int or type(b)!=int or not 1<=a<=b<=n:
        raise ValueError(f"担当者は開始と終了のフレームを 1 から {n} までの昇順で指定してください。")
    if fix!="auto" and not (fix=="hand-path" and report is not None):
        return {fix:[[a,b]]}
    selected=report or evaluate(motion)
    if (selected.get("plan_id")!=motion["plan_id"] or selected.get("rig_id")!=motion["rig"]["signature"]
            or ("motion_id" in selected and selected["motion_id"]!=motion_id(motion))):
        raise ValueError("検査結果と対象の動作が異なります。担当者は評価をやり直してください。")
    result={}
    for warning in selected["issues"]:
        code=warning["code"]
        if code not in REMEDY:
            continue
        first,last=warning["frames"]
        if first>b or last<a:
            continue
        if fix=="hand-path":
            # 処理は一方の手とほかの部位との交差を採用します。両手同士の交差は移す側を担当者が決めます。
            sides=set(warning["part"].split("/")) & {"l_hand","r_hand"}
            if code=="collision" and len(sides)==1:
                result.setdefault(sides.pop(),[]).append([max(a,first-fade),min(b,last+fade)])
            continue
        if code=="collision" and not any(t in warning["part"].casefold() for t in ("hand","sleeve","arm","手","腕","袖")):
            continue
        result.setdefault(REMEDY[code],[]).append([max(a,first-fade),min(b,last+fade)])
    return result


def _editable(motion,name):
    if name in auxiliary_names(motion["rig"]):
        raise ValueError(f"外部処理が骨 {name} の回転を担当します。担当者は外部処理で指定した回転を編集してください。")


def _groups(names,u,guard):
    if guard is None:
        yield names,u
        return
    groups={}
    for name in names:
        groups.setdefault(guard.sides(name),[]).append(name)
    for sides,group in groups.items():
        yield group,guard.weight(u,sides)


def _offset_hand(out,sk,op,u):
    """処理は元の肘が曲がる面を使い、手の向きと指の回転を保ちながら肩と肘を解き直します。"""
    from .kinematics import Body, aim, mv, norm, project, reconstruct, two_link
    key=op.get("joint")
    offset=np.asarray(op.get("offset_cm"),float)
    if key not in ("l_hand","r_hand") or offset.shape!=(3,) or not np.isfinite(offset).all():
        raise ValueError("担当者は --joint に l_hand か r_hand を選び、--offset-cm に外、前、上への移動量を cm で指定してください。")
    side=key[0]
    arm,fore,hand=(sk.roles[side+"_"+s] for s in ("upper_arm","forearm","hand"))
    for name in (arm,fore,hand):
        _editable(out,name)
    base=reconstruct(sk,out["root"],out["rotations"],out["fps"])
    start,elbow,wrist=(base.pos[k] for k in (arm,fore,hand))
    direction=offset*np.array([1. if side=="l" else -1.,-1.,1.])/(100.*sk.rig.get("unit_scale",1.))
    target=wrist+mv(base.inherited(arm),direction)*u[:,None]
    pole=project(elbow-start,unit(wrist-start))
    # 肘を伸ばし切った場合に、処理は直前の肘の向きを利用します。
    valid=np.flatnonzero(norm(pole)>1.e-5*sk.height)
    if valid.size:
        prior=valid[np.maximum(0,np.searchsorted(valid,np.arange(len(u)),side="right")-1)]
        pole=pole[prior]
    else:
        pole=mv(base.inherited(arm),[.4 if side=="l" else -.4,.3,-.8])
    goal,tip=two_link(start,target,pole,sk.arms[side],margin=0.)
    desired={arm:aim(elbow-start,goal-start)@base.delta[arm],
             fore:aim(wrist-elbow,tip-goal)@base.delta[fore],hand:base.delta[hand]}
    body=Body(sk,base.root,base.fps)
    for name in sk.order:
        if name in desired:
            body.set(name,world=desired[name])
        else:
            body.set(name,local=base.local.get(name))
    for name in desired:
        original=out["rotations"].get(name,np.tile([1.,0.,0.,0.],(len(u),1)))
        q=to_quat(body.local[name])
        q[(q*original).sum(axis=1)<0]*=-1
        q[u==0]=original[u==0]
        out["rotations"][name]=q
    history={k:corrections.record(v) for k,v in body.limited.items() if k in desired}
    out["constraints"]=corrections.replace(out.get("constraints",{}),desired.keys(),u,history)
    out["targets"][key]=np.where((u>0)[:,None],target,out["targets"][key])


def patch(motion,op,*,guard=None):
    """この処理は保存した修正手順を対象のリグで計算し直します。"""
    sk=Skeleton(motion["rig"])
    fps=motion["fps"]
    n=motion["frames"]
    fix=op["fix"]
    fade=op["fade"]
    if guard is None and "protection" in op:
        guard=Protection(motion,op["protection"],fade)
    if guard:
        guard.active.fill(False)
    u=np.zeros(n)
    for a,b in op["windows"]:
        if not (1<=a<=b<=n):
            raise ValueError("担当者は範囲内のフレームを指定してください。")
        k=np.arange(a,b+1)
        ease=min(fade,(b-a)//2)
        w=np.ones(len(k))
        if ease:
            if a>1:
                w*=smooth((k-a+1)/(ease+1))
            if b<n:
                w*=smooth((b-k+1)/(ease+1))
        u[a-1:b]=np.maximum(u[a-1:b],w)
    # 処理は腰の位置と両脚を一緒に直すため、片手の保護中も下半身全体を元のまま保ちます。
    if guard and fix in ("feet","support","refresh"):
        u=guard.weight(u,"lr")
    changed=u>0.
    out=deepcopy(motion)
    out["root"]=np.asarray(motion["root"],float).copy()
    out["rotations"]={k:np.array(q,float) for k,q in motion["rotations"].items()}
    if fix=="hand-path":
        if guard and op.get("joint") in ("l_hand","r_hand"):
            u=guard.weight(u,op["joint"][0])
        _offset_hand(out,sk,op,u)
    elif fix=="angle":
        name=sk.roles.get(op['joint'],op['joint'])
        if name not in sk.bones:
            raise ValueError(f"担当者は対応する関節名を確認してください。骨 {name} はありません。")
        _editable(motion,name)
        if guard:
            u=guard.weight(u,guard.sides(name))
        xyz=np.asarray(op['degrees'],dtype=float)
        if xyz.shape!=(3,) or not np.isfinite(xyz).all() or np.max(abs(xyz))>150:
            raise ValueError("担当者は各軸の角度を ±150 度以内の 3 個の数値で指定してください。")
        start=out["rotations"].get(name,np.tile([1.,0.,0.,0.],(n,1)))
        adjust=Rotation.from_euler("xyz",xyz,degrees=True).as_matrix()
        out['rotations'][name]=_blend(start,to_quat(from_quat(start)@adjust),u)
        out["constraints"]=corrections.replace(motion.get("constraints",{}),[name],u)
    elif fix=="smooth":
        joint=op.get("joint")
        names=[sk.roles.get(joint,joint)] if joint else [sk.roles[s+"_"+k] for s in "lr" for k in ("upper_arm","forearm","hand")]
        for group,w in _groups(names,u,guard):
            for name in group:
                _editable(motion,name)
                if name not in out['rotations']:
                    raise ValueError(f"担当者は回転記録がある骨を指定してください。骨 {name} の記録がありません。")
                q=out["rotations"][name]
                out["rotations"][name]=_blend(q,unit(lowpass(q,.067,fps)),w)
            out["constraints"]=corrections.replace(out.get("constraints",{}),group,w)
    elif fix!="refresh":
        settings=dict(motion["settings"])
        lower=fix in ("feet","support")
        if lower:
            settings["reach"]=True
            if fix=="support":
                settings["support"]="early"
            roots={sk.roles[s+"_thigh"] for s in "lr"}
            selected={sk.roles["pelvis"]}
        else:
            settings["avoid"]=True
            if fix=="face":
                settings["face_space"]=max(settings.get("face_space",0.),.485)
            if fix=="clothes":
                settings["extra_hem"]=min(.30,settings.get("extra_hem",0.)+op.get("margin",.058))
            roots={sk.roles[s+"_upper_arm"] for s in "lr"}
            selected=set()
        selected.update(k for k in out["rotations"] if set(branch(sk.bones,k))&roots)
        selected.difference_update(auxiliary_names(motion["rig"]))
        fresh=generate_motion(motion["plan"],motion["rig"],fps=fps,**settings)
        if lower:
            out["root"][changed]+=(fresh["root"]-out["root"])[changed]*u[changed,None]
        for group,w in _groups(selected,u,None if lower else guard):
            out["constraints"]=corrections.replace(out.get("constraints",{}),group,w,fresh["constraints"])
            for name in set(group) & fresh["rotations"].keys():
                q=out["rotations"][name]
                out["rotations"][name]=_blend(q,fresh["rotations"][name],w)
        for s in "lr":
            key=s+("_foot" if lower else "_hand")
            arr=np.array(motion["targets"][key],float)
            w=guard.weight(u,s) if guard and not lower else u
            arr[changed]+=(fresh["targets"][key]-arr)[changed]*w[changed,None]
            out["targets"][key]=arr
    fixed=refresh(out)
    if fix=="hand-path":
        side=op["joint"][0]
        modified={sk.roles[side+"_"+name] for name in ("upper_arm","forearm","hand")}
        for k,values in motion["rotations"].items():
            if k not in modified:
                fixed["rotations"][k]=np.array(values,float)
        fixed["root"]=np.array(motion["root"],float)
    if guard:
        changed=guard.active
    # 処理は区間外の回転に再変換による丸めや符号の変更が起きないように元の値を戻します。
    for key in ("positions","rotations","targets"):
        for k,x in fixed[key].items():
            if k in motion[key]:
                x[~changed]=np.asarray(motion[key][k])[~changed]
    fixed["root"][~changed]=np.asarray(motion["root"])[~changed]
    if guard:
        guard.restore(motion,fixed)
    fixed["changes"]=[*deepcopy(motion.get("changes",[])),deepcopy(op)]
    return fixed


def _apply(motion,*,fix,frames,report,fade,joint,degrees,margin,protection=None,offset_cm=None):
    validate_motion(motion)
    if fix not in FIXES:
        raise ValueError(f"担当者は修正方法を {FIXES} から選択してください。")
    if fix=="angle" and (not joint or degrees is None):
        raise ValueError("角度を編集する担当者は joint に骨名、degrees に三軸の角度を指定してください。")
    if (fix=="hand-path")!=(offset_cm is not None):
        raise ValueError("担当者は --fix hand-path と --offset-cm を一緒に指定してください。")
    if fade is None:
        fade=round(motion["fps"]*.28)
    if type(fade)!=int or fade<0 or not 0<=margin<=.30:
        raise ValueError("担当者は移行時間を非負のフレーム数で、裾の余裕を脚長の 0 から 0.3 で指定してください。")
    groups=_windows(motion,fix,frames,report,fade)
    if fix=="hand-path" and report is not None:
        if joint:
            groups={k:v for k,v in groups.items() if k==joint}
        if not groups:
            raise ValueError("処理は指定した片手の交差を検出できません。担当者は l_hand または r_hand と別の部位の組を検査するか、--report を外して --joint と --frames を指定してください。")
    guard=Protection(motion,protection,fade) if protection is not None else None
    out=motion if groups else deepcopy(motion)
    for kind,ranges in groups.items():
        if kind in ("l_hand","r_hand"):
            joint,kind=kind,"hand-path"
        op={"fix":kind,"windows":ranges,"fade":fade}
        if kind=="clothes":
            op["margin"]=margin
        if kind=="hand-path":
            op.update(joint=joint,offset_cm=list(offset_cm))
        if joint and kind in ("angle","smooth"):
            op["joint"]=joint
        if kind=="angle":
            op["degrees"]=list(degrees)
        if guard:
            op["protection"]=guard.config
        out=patch(out,op,guard=guard)
    return out,guard


def refine(motion,*,fix="auto",frames=None,report=None,fade=None,joint=None,degrees=None,margin=.058,offset_cm=None):
    out,_=_apply(motion,fix=fix,frames=frames,report=report,fade=fade,joint=joint,degrees=degrees,margin=margin,offset_cm=offset_cm)
    return out


def refine_protected(motion,*,protection,fix="auto",frames=None,report=None,fade=None,joint=None,
                     degrees=None,margin=.058,measure=None,offset_cm=None):
    """処理は保護する手を指定した補正案を検査し、採用した動作または原案と、判断の記録を返します。"""
    from .review import decide
    if protection is None:
        raise ValueError("担当者は protection に保護する手と拍を指定してください。")
    if report is not None and fix not in ("auto","hand-path"):
        raise ValueError("担当者は report を修正方法 auto または hand-path と一緒に指定してください。")
    selection=report
    if report is None:
        report=evaluate(motion,audit=measure(motion) if measure else None)
    if not isinstance(report,dict) or not report.get("motion_id"):
        raise ValueError("検査結果と対象の動作が異なります。担当者は評価をやり直してください。")
    candidate,guard=_apply(motion,fix=fix,frames=frames,report=selection if fix=="hand-path" else report,fade=fade,joint=joint,
                           degrees=degrees,margin=margin,protection=protection,offset_cm=offset_cm)
    if fix=="hand-path" and measure is None and report.get("mesh_config"):
        report=evaluate(motion,thresholds=report["thresholds"],loop="loop_max_legs" in report["metrics"])
    after=evaluate(candidate,thresholds=report["thresholds"],loop="loop_max_legs" in report["metrics"],
                   audit=measure(candidate) if measure else None)
    diff=decide(report,after,require_improvement=fix=="auto")
    unchanged=report["summary"]==after["summary"] and same_pose(motion,candidate)
    decision=guard.decision(report,after,diff,unchanged=unchanged)
    return (candidate if decision["accepted"] else deepcopy(motion)),decision
