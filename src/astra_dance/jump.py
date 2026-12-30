"""動作生成器は両足踏み切りの小さな跳躍に、準備と着地時の屈曲を加えます。"""

from __future__ import annotations

import numpy as np


def validate_jumps(plan,n):
    from .plan import _number

    events=plan.get("jumps",[])
    if not isinstance(events,list):
        raise ValueError("担当者は jumps に着地拍、滞空時間、準備と着地後の時間を指定してください。")
    previous=0.
    for ev in events:
        if not isinstance(ev,dict) or ev.get("trail") not in (None,"l","r"):
            raise ValueError("担当者は後ろへ引く側の脚を trail に l または r で指定してください。両脚をそろえる場合は省略できます。")
        unknown=ev.keys()-{"beat","air","prepare","recover","trail","delay","pitch","tuck","roll"}
        if unknown:
            raise ValueError(f"担当者は跳躍の未対応の指定 {sorted(unknown)} を確認してください。")
        b=_number(ev.get("beat"),0,n,"jump.beat")
        a=b-_number(ev.get("air",.34),.16,.88,"jump.air")
        pre=_number(ev.get("prepare",.78),.25,1.6,"jump.prepare")
        post=_number(ev.get("recover",.72),.25,1.6,"jump.recover")
        _number(ev.get("tuck",.12),0,.32,"jump.tuck")
        _number(ev.get("pitch",17),0,38,"jump.pitch")
        _number(ev.get("roll",0.),0,26,"jump.roll")
        lag=_number(ev.get("delay",0.),0.,.75,"jump.delay")
        if lag and (ev.get("trail") is None or lag>post):
            raise ValueError(f"担当者は {b} 拍で遅れて着く脚の trail を指定し、delay を recover 以内にしてください。")
        if a-pre<previous-1e-7 or b+post>n+1e-7:
            raise ValueError(f"担当者は {b} 拍の跳躍で準備から着地後までの時間を確保し、前の跳躍の終了後に準備を始めてください。")
        previous=b+post


def prepare_landing(plan,sk,beat,lo):
    """処理は片脚で着地する前に、先に降りる靴の側へ腰を運びます。"""
    from .tracks import smooth
    for ev in plan.get("jumps",[]):
        lag=ev.get("delay",0.)
        if not lag:
            continue
        side="r" if ev["trail"]=="l" else "l"
        b=ev["beat"]
        a=b-ev.get("air",.34)
        x=a-ev.get("prepare",.78)
        y=b+ev.get("recover",.72)
        target=min(len(beat)-1,int(np.searchsorted(beat,b)))
        heading=lo["foot_yaw"][side][target]
        toe=np.array([np.sin(heading),-np.cos(heading)])
        leg=lo["ankle"][side][target,:2]+.055*sk.leg*toe
        shift=leg-lo["hip_xy"][target]
        amount=np.clip(np.linalg.norm(shift)/sk.leg,0.,1.)
        if amount>.62:
            raise ValueError(f"処理は {b} 拍の着地で体重を支える脚に腰を運べません。担当者は跳ぶ前に両足を近づけてください。")
        gain=smooth((beat-x)/(b-x))*smooth((y-beat)/(y-b-.38*lag))
        gain*=min(.86,.58+amount*.54)
        lo["hip_xy"]+=gain[:,None]*shift


def launch(plan,sk,sec,beat,lo,root):
    """処理は同じ位置へ戻る跳躍に自由落下の鉛直変位を加え、足を引く時間を調整します。"""
    if not plan.get("jumps"):
        return
    unit=sk.rig.get("unit_scale",1.)
    if not isinstance(unit,(int,float)) or not np.isfinite(unit) or unit<=0:
        raise ValueError("担当者は跳躍の計算に必要な単位倍率を正の数で指定してください。")
    g=9.80665/unit
    L=sk.leg
    times=plan["score"]["times"]
    grid=np.arange(len(times))
    for ev in plan["jumps"]:
        b=ev["beat"]
        a=b-ev.get("air",.34)
        prep,start,stop,exit_time=np.interp([a-ev.get("prepare",.78),a,b,b+ev.get("recover",.72)],grid,times)
        dt=stop-start
        lag=ev.get("delay",0.)
        trailing_stop=np.interp(b+lag,grid,times)
        h=g*dt**2/8
        inside=(sec>start+1e-8)&(sec<stop-1e-8)
        if inside.sum()<2 or h>.28*L or dt>.45:
            raise ValueError(f"担当者は {b} 拍の滞空を 2 フレーム以上、0.45 秒以内で、上昇量が脚長の 0.28 倍以内となるように調整してください。処理は楽曲の秒数とモデルの単位倍率を使います。")
        if any(x< b+(lag if s==ev.get("trail") else 0.)-1e-7 and y>a+1e-7 for s,x,y,*_ in lo["events"]):
            raise ValueError(f"担当者は {b} 拍に着地する跳躍中のステップをずらしてください。処理は両足で踏み切り、同じ位置に降りる動きを扱います。")
        speed=g*dt*.5
        # 両端で基準軌道に戻る三次曲線が、離地と着地の瞬間の上下速度を放物線に合わせます。
        for x,T in ((sec-prep,start-prep),(exit_time-sec,exit_time-stop)):
            u=np.clip(x/T,0.,1.)
            if speed*T*4/27>.24*L:
                raise ValueError(f"担当者は {b} 拍の prepare、recover、air を短くしてください。屈曲の追加量が脚長の 0.24 倍を超えます。")
            root[:,2]-=speed*T*u*u*(1.-u)
        u=np.clip((sec-start)/dt,0.,1.)
        elevation=4*h*u*(1.-u)
        root[:,2]+=elevation
        # 高さの追加は放物線、遊脚の引き寄せは端点で速度がゼロになる曲線で制御します。
        shape=16*u**2*(1.-u)**2
        for s in "lr":
            trail=ev.get("trail")==s
            if trail and lag:
                v=np.clip((sec-start)/(trailing_stop-start),0.,1.)
                knee=16*v**2*(1.-v)**2
            else:
                knee=shape
            tuck=ev.get("tuck",.12) if trail else .012
            pitch=np.deg2rad(ev.get("pitch",17)*(1.17 if trail else .84)-ev.get("roll",0.))
            lift=np.maximum(tuck,pitch*.275)
            xy=lo["ankle"][s][:,:2]
            if trail:
                facing=lo["foot_yaw"][s]
                xy+=(knee*tuck*1.32*L)[:,None]*np.column_stack([-np.sin(facing),np.cos(facing)])
            lo["ankle"][s][:,2]+=elevation+knee*L*lift
            lo["foot_pitch"][s]+=pitch*knee
            last=trailing_stop if trail else stop
            lo["plant"][s][(sec>start+1.e-8)&(sec<last-1.e-8)]=False
