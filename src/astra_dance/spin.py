"""回転処理は片足の前部を支点に一周し、上体と頭部が向きを変える時刻を分けます。"""

from __future__ import annotations

import numpy as np

from .kinematics import matrix, mv
from .rock import levers
from .tracks import smooth


def validate_spins(plan,n):
    from .plan import _number
    events=plan.get("spins",[])
    if not isinstance(events,list):
        raise ValueError("担当者は spins に一周する区間の配列を指定してください。")
    previous=0.
    for event in events:
        if not isinstance(event,dict) or event.get("side") not in ("l","r"):
            raise ValueError("担当者は回転を支える側の脚を side に l または r で指定してください。")
        unknown=event.keys()-{"beat","duration","prepare","recover","side","direction","spot","height","roll","pitch"}
        if unknown:
            raise ValueError(f"担当者は回転の未対応の指定 {sorted(unknown)} を確認してください。")
        a=_number(event.get("beat"),0,n,"spin.beat")
        b=a+_number(event.get("duration",2.5),.9,6.,"spin.duration")
        pre=_number(event.get("prepare",.8),.4,1.8,"spin.prepare")
        post=_number(event.get("recover",.85),.4,1.8,"spin.recover")
        _number(event.get("spot",.85),0.,1.,"spin.spot")
        _number(event.get("roll",18.),6.,28.,"spin.roll")
        _number(event.get("height",.28),.09,.48,"spin.height")
        _number(event.get("pitch",25.),0.,42.,"spin.pitch")
        if type(event.get("direction",1))!=int or event.get("direction",1) not in (-1,1):
            raise ValueError("担当者は一周する向きに 1 または −1 を指定してください。")
        if a-pre<previous-1.e-6 or b+post>n+1.e-6:
            raise ValueError(f"担当者は {a} 拍の回転に必要な準備と終了後の時間を前後の旋回や曲の境界と重ならないように設定してください。")
        for jump in plan.get("jumps",[]):
            if jump["beat"]+jump.get("recover",.72)>a-pre and jump["beat"]-jump.get("air",.34)-jump.get("prepare",.78)<b+post:
                raise ValueError("担当者は両足の跳躍と片足の回転を異なる時間に指定してください。")
        previous=b+post


def phase(u):
    # 回転処理は速度を三次曲線で上げ、中央では一定に保ち、出口で同じ曲線を逆にたどります。
    p=.245
    t=np.clip(u,0.,1.)
    head=np.minimum(t,1-t)
    w=np.minimum(head/p,1.)
    distance=p*w**3*(1.-.5*w)+np.maximum(0.,head-p)
    return np.where(t<.5,distance/(1.-p),1.-distance/(1.-p))


def prepare(plan,sk,beat,lo,up):
    turns=[]
    for event in plan.get("spins",[]):
        s=event["side"]
        free="r" if s=="l" else "l"
        a=event["beat"]
        b=a+event.get("duration",2.5)
        pre=event.get("prepare",.8)
        post=event.get("recover",.85)
        if any(start<b+post-1.e-6 and stop>a-pre+1.e-6 for _,start,stop,*_ in lo["events"]):
            raise ValueError(f"担当者は {a} 拍の旋回前に両足を下ろし、回転と次の足運びを分けてください。")
        t=np.interp([a,b],np.arange(len(plan["score"]["times"])),plan["score"]["times"])
        if t[1]-t[0]<.79:
            raise ValueError("担当者は一周に少なくとも 0.79 秒を確保し、肩と頭の速度を映像で確認してください。")
        i,j=np.searchsorted(beat,[a-pre,b+post])
        k=slice(i,j)
        time=beat[k]
        spin=phase((time-a)/(b-a))*2*np.pi*event.get("direction",1)
        if len(time)<4 or np.max(np.abs(np.diff(spin)))>np.pi*.34:
            raise ValueError("担当者は一周の時間か記録するフレーム数を増やしてください。")
        shift=smooth((time-a+pre)/pre)*smooth((b+post-time)/post)
        # 腰が軸へ向かい始めてから、反対の脚を引き上げます。
        tuck=smooth((time-a+pre*.54)/(pre*.94))*smooth((b+post*.81-time)/(post*.97))
        yaw=lo["foot_yaw"][s][k]
        pitch=lo["foot_pitch"][s][k]
        point=sk.point(s+"_foot")
        toe=sk.point(s+"_toe")[0]-point[0] if s+"_toe" in sk.roles else 0.
        radius=levers(sk,s)[0]
        ankle=lo["ankle"][s][k]
        axis=ankle+mv(matrix(x=pitch,z=yaw),[toe,-radius,-point[2]])
        if np.max(np.linalg.norm(axis-axis[0],axis=1))>.0001*sk.leg:
            raise ValueError("処理は固定した回転軸を確保できません。担当者は回転前後の足先の動きを離してください。")
        pivot=axis[0]
        other=lo["ankle"][free][k]
        if np.linalg.norm(other[0,:2]-ankle[0,:2])>.63*sk.leg:
            raise ValueError(f"担当者は {a} 拍の回転の前に足を寄せ、足首の間隔を脚長の 0.63 倍以内にしてください。")
        # 腰が軸に近づく間に、反対側の足を膝の近くへ引き上げます。
        target=pivot[:2]+sk.leg*mv(matrix(z=yaw),[.049 if s=="r" else -.049,.039,0.])[:,:2]
        xy=lo["hip_xy"][k]
        xy+=shift[:,None]*(target-xy)
        lo["hip_lower"][k]+=shift*(.008*sk.leg-lo["hip_lower"][k])
        sign=1 if free=="l" else -1
        rest=ankle+mv(matrix(z=yaw),np.array([.193*sign,.065,event.get("height",.28)])*sk.leg)
        other+=tuck[:,None]*(rest-other)
        lo["foot_pitch"][free][k]+=np.deg2rad(event.get("pitch",25.))*tuck
        lo["foot_yaw"][free][k]+=tuck*(yaw+sign*.235-lo["foot_yaw"][free][k])
        lo["plant"][free][k]&=tuck<1.e-6
        up["gaze"][k]-=np.deg2rad(55.)*event.get("spot",.85)*np.sin(spin)
        turns.append((k,spin,pivot))
    return turns


def rotate(body,targets,turns):
    if not turns:
        return
    root=body.sk.roles["pelvis"]
    orientation=body.delta[root].copy()
    for k,angle,axis in turns:
        R=matrix(z=angle)
        for x in {id(x):x for x in (body.root,*targets.values())}.values():
            x[k]=axis+mv(R,x[k]-axis)
        orientation[k]=R@orientation[k]
    body.set(root,world=orientation)
    for bone in body.sk.order:
        if bone!=root:
            body.set(bone,local=body.local.get(bone))
