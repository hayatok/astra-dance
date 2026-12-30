"""補正処理は両手が近づく前と、衣装付近で腕を下げる前に、手首の経路を調整します。"""
from __future__ import annotations

import re
import numpy as np

from .kinematics import T, mv, norm
from .rig import SIDES
from .tracks import lowpass, smooth


def skirt(sk):
    opts=sk.rig.get('options',{})
    if "skirt_bones" in opts:
        for bone in opts["skirt_bones"]:
            if bone not in sk.bones:
                raise ValueError(f"担当者はスカートの骨名 {bone} を確認してください。")
        return list(opts["skirt_bones"])
    return [name for name,b in sk.bones.items()
            if b["parent"]==sk.roles["pelvis"] and name not in sk.roles.values()
            and norm((sk.head[name]-sk.pelvis)[:2])>.035*sk.leg
            and re.search(r'pleat|skirt|スカート',name,re.I)]


def skirt_radii(sk):
    opts=sk.rig.get('options',{})
    if "hem" in opts:
        hem=np.asarray(opts["hem"],dtype=float)
        if hem.shape!=(2,) or not np.isfinite(hem).all() or np.min(hem)<0 or np.max(hem)>1:
            raise ValueError("担当者は hem に裾の左右と前後の半径を脚長に対する 0 から 1 の比で指定してください。")
        return hem*sk.leg
    names=skirt(sk)
    if not names:
        return np.zeros(2)
    tips=np.array([sk.world.T@(np.asarray(sk.bones[n]["tail"])-sk.origin)-sk.pelvis for n in names])
    return np.abs(tips[:,:2]).max(axis=0)


def targets(body,upper,avoid=True,face_space=0.,extra_hem=0.):
    sk=body.sk
    original={}
    chest={}
    origin={}
    for s,sign in SIDES:
        name=sk.roles[s+"_upper_arm"]
        origin[s]=body.location(name)
        chest[s]=body.inherited(name)
        v=upper["hands"][s][:,:3]*np.array([sign,-1.,1.])
        original[s]=origin[s]+mv(chest[s],v*sum(sk.arms[s]))
    if not avoid:
        return original,original
    hip=body.delta[sk.roles["pelvis"]]
    hem=skirt_radii(sk)+extra_hem*sk.leg
    arm=np.mean([sum(d) for d in sk.arms.values()])
    local={s:mv(T(hip),p-body.root) for s,p in original.items()}
    # 両腕が内側から同じ高さで向かい合うと、指が手首より先に重なるため、処理は横幅を確保します。
    gap=local["l"]-local["r"]
    close=smooth((.50*arm-norm(gap[:,1:]))/(.40*arm))*smooth((gap[:,0]+.36*arm)/(.34*arm))
    expand=close*np.maximum(.0,.331*arm-.5*gap[:,0])
    goals={}
    for s,sign in SIDES:
        p=local[s].copy()
        p[:,0]+=sign*expand
        if np.any(hem):
            # 腰に追従する楕円で裾の厚さ、袖口と指先の余裕を近似します。
            near=smooth((.44*arm-p[:,2])/(.34*arm))
            forbidden=hem+arm*np.array([.33,.385])
            direction=p[:,:2]/forbidden
            direction[:,0]+=sign*.095
            direction[:,1]-=.081
            outward=direction/np.maximum(.01,norm(direction)[:,None])
            shift=np.maximum(0.,1.-np.sum(p[:,:2]/forbidden*outward,axis=1))
            p[:,:2]+=outward*(shift*near)[:,None]*forbidden
        correction=lowpass(mv(hip,p-local[s]),.061,body.fps)
        corrected=original[s]+correction
        if face_space:
            name=sk.roles["head"]
            face=body.pos[name]+mv(body.delta[name],[0.,-.049*sk.height,.053*sk.height])
            vec=corrected-face
            gate=smooth((.167*sk.height-np.abs(vec[:,2]))/(.093*sk.height))
            gate*=smooth((.096*sk.height-vec[:,1])/(.10*sk.height))
            gate*=smooth((sign*vec[:,0]+.28*arm)/(.21*arm))
            extend=np.maximum(0.,face_space*arm-sign*vec[:,0])
            corrected[:,0]+=sign*lowpass(extend*gate,.063,body.fps)
        offset=corrected-origin[s]
        length=np.maximum(1.e-5,norm(offset))
        cap=sum(sk.arms[s])*.988
        # 処理は補正が腕の長さを超える部分に限って着点を手前に戻します。
        limited=origin[s]+offset*np.minimum(1.,cap/length)[:,None]
        goals[s]=limited
    return original,goals
