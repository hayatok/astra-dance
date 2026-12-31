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

FIXES=("auto","feet","support","clothes","face","hands","hand-path","elbow","smooth","angle","refresh")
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


def _targets(warning):
    if warning["code"]=="collision":
        if warning.get("outline_only"):
            return []
        if warning.get("review_frames"):
            return warning["review_frames"]
    return [warning["frames"]]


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
        kind=REMEDY[code]
        if fix=="hand-path":
            # 処理は一方の手とほかの部位との交差を採用します。両手同士の交差は移す側を担当者が決めます。
            sides=set(warning["part"].split("/")) & {"l_hand","r_hand"}
            if code!="collision" or len(sides)!=1:
                continue
            kind=sides.pop()
        elif code=="collision" and not any(t in warning["part"].casefold() for t in ("hand","sleeve","arm","手","腕","袖")):
            continue
        for first,last in _targets(warning):
            if first<=b and last>=a:
                result.setdefault(kind,[]).append([max(a,first-fade),min(b,last+fade)])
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
    if "offsets_cm" in op:
        shifts=np.asarray(op["offsets_cm"],float)
        if shifts.shape!=(len(op["windows"]),3) or "offset_cm" in op:
            raise ValueError("担当者は各補正区間に対応する移動量を offsets_cm に一つずつ指定してください。")
        offset=np.zeros((len(u),3))
        previous=0
        for (a,b),distance in zip(op["windows"],shifts):
            if a<=previous:
                raise ValueError("担当者は別々の移動量を指定する区間を重複のない昇順で並べてください。")
            offset[a-1:b]=distance
            previous=b
    else:
        offset=np.asarray(op.get("offset_cm"),float)
        if offset.shape!=(3,):
            raise ValueError("担当者は手を外、前、上へ動かす距離を --offset-cm に指定してください。")
    if key not in ("l_hand","r_hand") or not np.isfinite(offset).all():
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
    if fix=="elbow":
        from .elbow import adjust, parameters
        op={**op,**parameters(op.get("joint"),op.get("degrees"),op.get("forearm_share"))}
        if guard:
            u=guard.weight(u,op["joint"][0])
        if np.any(u):
            op["result"]=adjust(out,sk,op,u)
            out.setdefault("changes",[]).append(deepcopy(op))
        return out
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
        from .motion import playback_settings
        settings=playback_settings(motion)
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
        # 処理は動かした腕の子孫だけを再計算し、反対の手や足の位置には回転の丸めによる差を残しません。
        moved={k for k,name in sk.roles.items() if modified.intersection(branch(sk.bones,name)[:-1])}
        moved.add(side+"_tip")
        for k,values in motion["positions"].items():
            if k not in moved:
                fixed["positions"][k]=np.array(values,float)
        for k,values in motion["targets"].items():
            if k!=op["joint"]:
                fixed["targets"][k]=np.array(values,float)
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


def _surface_edits(groups,report):
    """処理は同じ手の移行区間が重なる場合に、補正を重ねずに共通の移動量を求めます。"""
    from .regions import path_estimate
    for side,ranges in groups.items():
        merged=[]
        for a,b in sorted(ranges):
            if not merged or a>merged[-1][1]+1:
                merged.append([a,b])
            else:
                merged[-1][1]=max(merged[-1][1],b)
        offsets=[]
        for a,b in merged:
            projections=[]
            for warning in report["issues"]:
                pair=set(warning["part"].split("/")) & {"l_hand","r_hand"}
                if warning["code"]!="collision" or pair!={side}:
                    continue
                if not any(first<=b and last>=a for first,last in _targets(warning)):
                    continue
                path=warning.get("hand_path")
                if not path or path["joint"]!=side:
                    raise ValueError("処理は選択した交差の方向別の距離を取得できません。担当者は手と torso を全フレームで再検査するか、--problem で対象を選ぶか、--offset-cm で距離を指定してください。")
                projections.append(path["distances_cm"])
            offsets.append(path_estimate(projections)["offset_cm"])
        # 処理は同じ側の補正量を全時刻に割り当て、区間数にかかわらず腕の姿勢を一度だけ解き直します。
        yield side,merged,offsets


def _apply(motion,*,fix,frames,report,fade,joint,degrees,margin,protection=None,offset_cm=None,
           problem=None,from_surface=False,forearm_share=None):
    validate_motion(motion)
    if fix not in FIXES:
        raise ValueError(f"担当者は修正方法を {FIXES} から選択してください。")
    if fix!="elbow" and forearm_share is not None:
        raise ValueError("担当者は --forearm-share と --fix elbow を一緒に指定してください。")
    if fix=="angle" and (not joint or degrees is None):
        raise ValueError("角度を編集する担当者は joint に骨名、degrees に三軸の角度を指定してください。")
    if from_surface and (report is None or offset_cm is not None or fix!="hand-path"):
        raise ValueError("担当者は --from-surface と --fix hand-path と --report を組み合わせ、--offset-cm を省いてください。")
    if not from_surface and (fix=="hand-path")!=(offset_cm is not None):
        raise ValueError("担当者は --fix hand-path と一緒に --offset-cm または --from-surface を指定してください。")
    if problem is not None:
        if (type(problem)!=int or report is None or fix not in ("auto","hand-path")
                or not 1<=problem<=len(report["issues"])):
            raise ValueError("担当者は --report と --fix auto または hand-path を指定し、--problem に diagnose の指摘番号を 1 から選んでください。")
        report=dict(report,issues=[report["issues"][problem-1]])
    if fade is None:
        fade=round(motion["fps"]*.28)
    if type(fade)!=int or fade<0 or not 0<=margin<=.30:
        raise ValueError("担当者は移行時間を非負のフレーム数で、裾の余裕を脚長の 0 から 0.3 で指定してください。")
    groups=_windows(motion,fix,frames,report,fade)
    if fix=="hand-path" and report is not None and joint:
        groups={k:v for k,v in groups.items() if k==joint}
    if not groups and report and (problem is not None or fix=="hand-path") and any(
            row.get("outline_only") for row in report["issues"]):
        raise ValueError("処理は補正対象を選べませんでした。処理は輪郭線だけが交差した指摘を補正から外します。担当者は diagnose で部位と review_frames を確認してください。")
    if problem is not None and not groups:
        raise ValueError("処理は指定した指摘をこの方法と区間で修正できません。担当者は指摘の部位と修正方法を確認してください。")
    if fix=="hand-path" and report is not None and not groups:
        raise ValueError("処理は指定した片手の交差を検出できません。担当者は l_hand または r_hand と別の部位の組を検査するか、--report を外して --joint と --frames を指定してください。")
    guard=Protection(motion,protection,fade) if protection is not None else None
    out=motion if groups else deepcopy(motion)
    edits=_surface_edits(groups,report) if from_surface else ((k,v,offset_cm) for k,v in groups.items())
    for kind,ranges,distance in edits:
        if kind in ("l_hand","r_hand"):
            joint,kind=kind,"hand-path"
        op={"fix":kind,"windows":ranges,"fade":fade}
        if kind=="clothes":
            op["margin"]=margin
        if kind=="hand-path":
            op["joint"]=joint
            if from_surface and len(ranges)>1:
                op["offsets_cm"]=distance
            else:
                op["offset_cm"]=list(distance[0] if from_surface else distance)
        if joint and kind in ("angle","smooth"):
            op["joint"]=joint
        if kind=="angle":
            op["degrees"]=list(degrees)
        if kind=="elbow":
            op.update(joint=joint,degrees=degrees,forearm_share=forearm_share)
        if guard:
            op["protection"]=guard.config
        out=patch(out,op,guard=guard)
    return out,guard


def refine(motion,*,fix="auto",frames=None,report=None,fade=None,joint=None,degrees=None,margin=.058,offset_cm=None,
           problem=None,from_surface=False,forearm_share=None):
    out,_=_apply(motion,fix=fix,frames=frames,report=report,fade=fade,joint=joint,degrees=degrees,margin=margin,
                 offset_cm=offset_cm,problem=problem,from_surface=from_surface,forearm_share=forearm_share)
    return out


def refine_protected(motion,*,protection,fix="auto",frames=None,report=None,fade=None,joint=None,
                     degrees=None,margin=.058,measure=None,offset_cm=None,problem=None,from_surface=False,
                     forearm_share=None):
    """処理は保護する手を指定した補正案を検査し、採用した動作または原案と、判断の記録を返します。"""
    from .review import decide
    if protection is None:
        raise ValueError("担当者は protection に保護する手と拍を指定してください。")
    if problem is not None and report is None:
        raise ValueError("担当者は --problem と一緒に、指摘番号を取得した --report を指定してください。")
    if report is not None and fix not in ("auto","hand-path"):
        raise ValueError("担当者は report を修正方法 auto または hand-path と一緒に指定してください。")
    selection=report
    if report is None:
        report=evaluate(motion,audit=measure(motion) if measure else None)
    if not isinstance(report,dict) or not report.get("motion_id"):
        raise ValueError("検査結果と対象の動作が異なります。担当者は評価をやり直してください。")
    candidate,guard=_apply(motion,fix=fix,frames=frames,report=selection if fix=="hand-path" else report,fade=fade,joint=joint,
                           degrees=degrees,margin=margin,protection=protection,offset_cm=offset_cm,
                           problem=problem,from_surface=from_surface,forearm_share=forearm_share)
    if fix=="hand-path" and measure is None and report.get("mesh_config"):
        report=evaluate(motion,thresholds=report["thresholds"],loop="loop_max_legs" in report["metrics"])
    after=evaluate(candidate,thresholds=report["thresholds"],loop="loop_max_legs" in report["metrics"],
                   audit=measure(candidate) if measure else None)
    # 手直しの採否と、直した箇所以外も含めて全曲を採用できるかの判断を分けます。
    diff=decide(report,after,require_improvement=fix=="auto",whole=False)
    unchanged=report["summary"]==after["summary"] and same_pose(motion,candidate)
    decision=guard.decision(report,after,diff,unchanged=unchanged)
    decision["selection"]=(after if decision["accepted"] else report).get("selection")
    return (candidate if decision["accepted"] else deepcopy(motion)),decision
