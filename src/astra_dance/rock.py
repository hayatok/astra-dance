"""足首の軌道処理は、接地したつま先またはかかとを中心に靴を傾けます。"""

from __future__ import annotations

import numpy as np


def levers(sk,s):
    foot=sk.point(s+"_foot")
    toe=sk.point(s+"_toe")-foot if s+"_toe" in sk.roles else np.array([0.,-.145*sk.leg,0.])
    length=float(max(.135*sk.leg,min(.265*sk.leg,-toe[1]+.034*sk.leg)))
    heel=float(.042*sk.leg)
    profiles=sk.rig.get("sole_profile",{})
    if not isinstance(profiles,dict) or not isinstance(profiles.get(s,{}),dict):
        raise ValueError("担当者は足裏の対応表を確認し、足ごとに測定値を指定してください。")
    profile=profiles.get(s,{})
    if profile.get("status")=="rigid":
        length=profile.get("toe_lever",length)
        heel=profile.get("heel_lever",heel)
        for x in (length,heel):
            if type(x) not in (float,int) or not np.isfinite(x) or not .001*sk.leg<=x<=.7*sk.leg:
                raise ValueError("担当者は靴の端と足首の距離を確認し、必要に応じて足裏を再計測してください。")
    return float(length),float(heel)


def pivot_point(sk,s):
    """処理は足首から見た仮のつま先の横位置と、つま先と踵までの前後の距離を返します。"""
    from .sole_fit import _samples

    toe=sk.point(s+"_toe")[0]-sk.point(s+"_foot")[0] if s+"_toe" in sk.roles else 0.
    front,back=levers(sk,s)
    samples=_samples(sk,s)
    if samples is not None:
        # 処理は変形前の靴を基準角まで傾けたときに、床に近い頂点から最初の支点を求めます。
        # 脚の補正処理が後で実際の足首とすねの回転を使って、支点を再計算します。
        points=samples[0]+samples[1]
        angle=np.deg2rad(18.)
        for sign in (1,-1):
            z=points[:,2]*np.cos(angle)+sign*points[:,1]*np.sin(angle)
            x,y=points[z<=z.min()+.002*sk.leg,:2].mean(axis=0)
            if .001*sk.leg<=-sign*y<=.7*sk.leg and abs(x)<=.7*sk.leg:
                if sign>0:
                    toe,front=x,-y
                else:
                    back=y
    return toe,front,back


def _events(plan):
    for turn in plan.get("spins",[]):
        roll=turn.get("roll",18.)
        a=turn["beat"]
        yield turn["side"],a,a+turn.get("duration",2.5),turn.get("prepare",.8)*.8,turn.get("recover",.85)*.8,roll,roll
    for step in plan.get("footprints",[]):
        if "roll" not in step:
            continue
        first,last=step["roll"]
        b=step["beat"]
        a=b-step.get("air",.6)
        duration=step.get("rock",.26)
        yield step["side"],a,b,duration,duration,first,last
    for q in plan.get("jumps",[]):
        peak=q.get("roll",0.)
        if peak:
            b=q["beat"]
            for s in "lr":
                yield s,b-q.get("air",.34),b,.58*q.get("prepare",.78),.58*q.get("recover",.72),peak,peak


def offsets(plan,beat):
    from .tracks import smooth

    result={}
    for side,a,b,left,right,first,last in _events(plan):
        if not first and not last:
            continue
        values=result.setdefault(side,np.zeros(len(beat)))
        i,j=np.searchsorted(beat,[a-left,b+right])
        t=beat[i:j]
        rise=smooth((t-a+left)/left)
        lower=smooth((b+right-t)/right)
        u=smooth((t-a)/(b-a))
        values[i:j]+=rise*lower*np.deg2rad(first*(1.-u)+last*u)
    return result


def support(plan,beat,planted):
    result={}
    for s,values in offsets(plan,beat).items():
        result[s]=np.where(np.asarray(planted[s],bool)&(np.abs(values)>1e-7),np.sign(values),0).astype(int)
    return result


def apply_rolls(plan,sk,beat,lo):
    previous={}
    for s,a,b,left,right,first,last in sorted(_events(plan)):
        if not first and not last:
            continue
        if a-(left if first else 0.)<previous.get(s,-1.)-1.e-6:
            raise ValueError(f"担当者は {b} 拍の前後で {s} の足を傾ける時間を短くし、前の動作と分けてください。")
        previous[s]=b+(right if last else 0.)
        for side,ta,tb,*_ in lo["events"]:
            if side!=s or (abs(ta-a)<1e-6 and abs(tb-b)<1e-6):
                continue
            if (first and tb>a-left+1.e-6 and ta<a-1.e-6) or (last and ta<b+right-1.e-6 and tb>b+1.e-6):
                raise ValueError(f"担当者は {b} 拍の足の傾きが別の一歩に重ならないように rock を短くしてください。")
    for s,angle in offsets(plan,beat).items():
        _,front,back=pivot_point(sk,s)
        floor=sk.point(s+"_foot")[2]
        # 処理は回転の前後で同じ足裏の点を床に保つ並進を、足の向きに合わせて加えます。
        radius=np.where(angle>=0.,front,-back)
        forward=radius*(1-np.cos(angle))+floor*np.sin(angle)
        yaw=lo["foot_yaw"][s]
        lo["ankle"][s][:,:2]+=forward[:,None]*np.column_stack([np.sin(yaw),-np.cos(yaw)])
        lo["ankle"][s][:,2]+=radius*np.sin(angle)-floor*(1-np.cos(angle))
        lo["foot_pitch"][s]+=angle
