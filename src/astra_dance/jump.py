"""動作生成器は跳躍の準備、空中での移動、脚を畳む時刻、着地時の屈曲を制御します。"""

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
        unknown=ev.keys()-{"beat","air","prepare","recover","trail","delay","pitch","tuck","roll","travel","release","tuck_peak","landing"}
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
        early=_number(ev.get("release",0.),0.,.36,"jump.release")
        _number(ev.get("tuck_peak",.58),.36,.68,"jump.tuck_peak")
        if ("release" in ev or "tuck_peak" in ev) and not ev.get("trail"):
            raise ValueError(f"担当者は {b} 拍で先に足を上げるか脚を引く側を trail に指定してください。")
        if early>.8*pre or (coordinated(ev) and lag>.92*post):
            raise ValueError(f"担当者は {b} 拍で release を prepare の 80% 以内、delay を recover の 92% 以内にしてください。")
        if "travel" in ev:
            step=ev["travel"]
            if not isinstance(step,list) or len(step)!=2:
                raise ValueError("担当者は跳躍の travel に横と前の移動量を配列で指定してください。")
            for v in step:
                _number(v,-.74,.74,"jump.travel")
            if np.linalg.norm(step)>.74:
                raise ValueError(f"担当者は {b} 拍の跳躍で移動距離を脚長の 0.74 倍以内にしてください。")
        if "landing" in ev:
            target=ev["landing"]
            if not isinstance(target,dict) or target.keys()-{"width","stagger","facing","turnout"}:
                raise ValueError(f"担当者は {b} 拍の landing に足の間隔 width、前後差 stagger、正面の向き facing、足先の開き turnout を指定できます。")
            width=_number(target.get("width"),.15,1.1,"landing.width")
            stagger=_number(target.get("stagger",0.),-.65,.65,"landing.stagger")
            _number(target.get("facing",0.),-2880.,2880.,"landing.facing")
            _number(target.get("turnout",0.),-15.,60.,"landing.turnout")
            if np.hypot(width,stagger)>1.12:
                raise ValueError(f"担当者は {b} 拍の着地時に両足の間隔が脚長の 1.12 倍以内となるように調整してください。")
        if lag and (ev.get("trail") is None or lag>post):
            raise ValueError(f"担当者は {b} 拍で遅れて着く脚の trail を指定し、delay を recover 以内にしてください。")
        if a-pre<previous-1e-7 or b+post>n+1e-7:
            raise ValueError(f"担当者は {b} 拍の跳躍で準備から着地後までの時間を確保し、前の跳躍の終了後に準備を始めてください。")
        previous=b+post


def coordinated(event):
    return any(k in event for k in ("travel","release","tuck_peak","landing"))


def foot_interval(event, side):
    first = event["beat"] - event.get("air", .34)
    last = event["beat"]
    if side == event.get("trail"):
        first -= event.get("release", 0.)
        last += event.get("delay", 0.)
    return first, last


def landing_targets(event, current, times):
    """処理は着地時の足首の間隔を舞台の座標に変換し、跳躍後もその位置を保持します。"""
    q = event["landing"]
    center = .5 * (current["l"][:2] + current["r"][:2])
    angle = np.deg2rad(q.get("facing", 0.))
    c, s = np.cos(angle), np.sin(angle)
    gap = np.array([[c, -s], [s, c]]) @ [q["width"], -q.get("stagger", 0.)]
    travel = np.array(event.get("travel", [0., 0.])) * [1., -1.]
    targets = {}
    for side, sign in (("l", 1), ("r", -1)):
        first, last = np.interp(foot_interval(event, side), np.arange(len(times)), times)
        dest = center + .5 * sign * gap
        yaw = angle + sign * np.deg2rad(q.get("turnout", 0.))
        if np.linalg.norm(dest + travel - current[side][:2]) > 3. * (last - first):
            raise ValueError(f"担当者は {event['beat']} 拍の跳躍の滞空を長くするか、着地点か足幅の変化を小さくしてください。")
        if abs(yaw - current[side][2]) > np.deg2rad(105.):
            raise ValueError(f"担当者は {event['beat']} 拍の跳躍で、足の向きの変化を片方ずつ 105 度以内にしてください。")
        targets[side] = np.r_[dest, yaw]
    return targets


def _cross_air(t):
    """処理は、足の移動と回転の両端で加速度をゼロにし、中央の時刻で半分まで進みます。"""
    u=np.clip(t,0.,1.)
    x=np.minimum(u,1.-u)
    a=.235
    y=(x**3-np.maximum(x-a,0.)**3/(1.-2*a))/(a*(1.-a))
    return np.where(u<=.5,y,1.-y)


def _fold_air(t):
    """処理は、足を持ち上げる曲線の両端で速度と加速度をゼロにします。"""
    x=2.*np.minimum(t,1.-t)
    a=.28
    return (x**3-np.maximum(x-a,0.)**3/(1.-a)**2)/a


def distribute_feet(event, current, targets, feet, beat, times):
    """処理は各足が浮いている時間にだけ足の横幅、前後差、足先の向きを変えます。"""
    from .tracks import smooth

    progress=smooth if event.get("trail") else _cross_air
    grid = np.arange(len(times))
    for side in "lr":
        first, last = foot_interval(event, side)
        a, b = np.interp([first, last], grid, times)
        start = np.searchsorted(beat, first, side="right")
        end = np.searchsorted(beat, last)
        seconds = np.interp(beat[start:end], grid, times)
        w = progress((seconds - a) / (b - a))
        source = current[side]
        feet[side][start:end] = source + w[:, None] * (targets[side] - source)
        feet[side][end:] = targets[side]


def _progress(t,start,end,rise,fall):
    """処理は離地前と着地後に余弦曲線で速度を変え、滞空中に水平速度を一定にします。"""
    def integral(v,span):
        u=np.clip(v/span,0.,1.)
        return .5*span*(u-np.sin(np.pi*u)/np.pi)
    distance=integral(t-start+rise,rise)+np.clip(t-start,0.,end-start)
    distance+=.5*fall-integral(end+fall-t,fall)
    return distance/(end-start+.5*(rise+fall))


def _horizontal(ev,sk,lo,t,grid,times):
    from .tracks import smooth
    b=ev["beat"]
    a=b-ev.get("air",.34)
    x,y=a-ev.get("prepare",.78),b+ev.get("recover",.72)
    pre,start,stop,post=np.interp([x,a,b,y],grid,times)
    dx,front=ev["travel"]
    delta=sk.leg*np.array([dx,-front])
    w=_progress(t,start,stop,.684*(start-pre),.684*(post-stop))
    lo["hip_xy"]+=w[:,None]*delta
    progress=_cross_air if "landing" in ev and not ev.get("trail") else smooth
    for side in "lr":
        first,last=start,stop
        if side==ev.get("trail"):
            first,last=np.interp([a-ev.get("release",0.),b+ev.get("delay",0.)],grid,times)
        offset=progress((t-first)/(last-first))[:,None]*delta
        lo["ankle"][side][:,:2]+=offset
        # 旋回処理は跳躍の後に移った位置で、靴底を傾ける前の足首を参照します。
        if side in lo.get("roll_base",{}):
            lo["roll_base"][side][:,:2]+=offset


def _bend(v,peak):
    # この多項式は離地と着地の進行度を保ち、指定した時刻で引き上げ量が最大になります。
    z=v+(.5-peak)*(v*(1-v)/(peak*(1.-peak)))**2
    return np.maximum(0.,4*z*(1.-z))**2.75


def _shoe_carry(sk,side,lo,beat,ev):
    """処理はつま先が遠い靴での片脚着地に合わせて、腰が向かう位置を前へ移します。"""
    from .rock import pivot_point
    from .tracks import smooth

    width,front,_=pivot_point(sk,side)
    extra=np.clip(front-.19*sk.leg,0.,.16*sk.leg)
    if extra==0.:
        return
    angle=lo["foot_yaw"][side]
    ahead=np.column_stack([np.sin(angle),-np.cos(angle)])
    across=np.column_stack([np.cos(angle),np.sin(angle)])
    offset=.83*extra*ahead+np.clip(width,-.25*extra,.25*extra)*across
    b=ev["beat"]
    a=b-ev.get("air",.34)
    pre,post=ev.get("prepare",.78),ev.get("recover",.72)
    loading=smooth((beat-a+pre)/(.7*pre))
    settle=smooth((b+post-beat)/(post-.62*ev.get("delay",0.)))
    lo["hip_xy"]+=(loading*settle)[:,None]*offset*min(ev.get("roll",0.)/14.,1.)


def prepare_landing(plan,sk,beat,lo):
    """処理は片脚で着地する前に、先に降りる靴の側へ腰を運びます。"""
    from .tracks import smooth
    for ev in plan.get("jumps",[]):
        lag=ev.get("delay",0.)
        if not lag and not ev.get("release",0.):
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
        if coordinated(ev):
            gain=.649*smooth((beat-x)/(a-x+.43*(b-a)))*smooth((y-beat)/(y-b-.48*lag))
            if ev.get("roll"):
                _shoe_carry(sk,side,lo,beat,ev)
        lo["hip_xy"]+=gain[:,None]*shift
    if any("travel" in ev for ev in plan.get("jumps",[])):
        times=plan["score"]["times"]
        grid=np.arange(len(times))
        t=np.interp(beat,grid,times)
        for ev in plan["jumps"]:
            if "travel" in ev:
                _horizontal(ev,sk,lo,t,grid,times)


def _flight_reach(sk,hip,lo,root,sec,prep,start,stop,exit_time,ratio):
    """処理は脚が伸び切る前に腰を寄せ、空中の移動距離と放物線の形を保ちます。"""
    from .kinematics import mv,norm
    from .tracks import smooth

    k=slice(*np.searchsorted(sec,[prep,exit_time]))
    t=sec[k]
    offset=np.array([root[k]+mv(hip[k],sk.point(s+"_thigh")-sk.pelvis)-lo["ankle"][s][k] for s in "lr"])
    limit=np.array([sum(sk.legs[s])*ratio for s in "lr"])[:,None]
    # 処理は股関節から足首までの差を時間方向に補間し、フレーム間で脚が最も伸びる場合も調べます。
    if t[1]-t[0]>1./120.+1.e-8:
        from scipy.interpolate import CubicSpline
        extra=np.linspace(start,stop,int(np.ceil((stop-start)*120))+1)
        grid=np.unique(np.r_[t,extra[(extra>t[0])&(extra<t[-1])]])
        offset=CubicSpline(t,offset,axis=1)(grid)
    else:
        grid=t
    inside=(grid>=start)&(grid<=stop)
    if np.all(norm(offset[:,inside])<=limit):
        return
    # 処理は準備中に補正を増やし、滞空中は一定に保ち、着地後に補正を解除します。
    w=smooth((t-prep)/(0.65*(start-prep)))*smooth((exit_time-t)/(0.65*(exit_time-stop)))
    blend=np.interp(grid,t,w)
    xy=offset[:,:,:2]
    z=offset[:,:,2]

    def depth(shift):
        cap=np.sqrt(np.maximum(limit**2-norm(xy+blend[:,None]*shift)**2,0.))
        return max(0.,float(np.max((z-cap)/np.maximum(blend,.001))))

    distance=norm(xy)
    short=distance-np.sqrt(np.maximum(limit**2-z**2,0.))
    idx=np.unravel_index(np.argmax(np.where(inside,short,-np.inf)),short.shape)
    target=-min(.05*sk.leg,short[idx])*xy[idx]/max(distance[idx],1.e-8)
    move=np.zeros(2)
    lower=depth(move)
    for gain in (1.,.75,.5,.25):
        needed=depth(gain*target)
        if needed<lower:
            move,lower=gain*target,needed
    root[k]+=w[:,None]*np.r_[move,-min(.05*sk.leg,lower)]


def launch(plan,sk,sec,beat,lo,root,hip=None,ratio=None):
    """処理は自由落下の鉛直変位を腰に加え、両足で異なる時刻に足を引きます。"""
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
        early=ev.get("release",0.)
        trailing_start=np.interp(a-early,grid,times)
        trailing_stop=np.interp(b+lag,grid,times)
        h=g*dt**2/8
        inside=(sec>start+1e-8)&(sec<stop-1e-8)
        if inside.sum()<2 or h>.28*L or dt>.45:
            raise ValueError(f"担当者は {b} 拍の滞空を 2 フレーム以上、0.45 秒以内で、上昇量が脚長の 0.28 倍以内となるように調整してください。処理は楽曲の秒数とモデルの単位倍率を使います。")
        if any(x<b+(lag if s==ev.get("trail") else 0.)-1e-7 and
               y>a-(early if s==ev.get("trail") else 0.)+1e-7 for s,x,y,*_ in lo["events"]):
            raise ValueError(f"担当者は {b} 拍に着地する跳躍と重なるステップをずらしてください。")
        if np.linalg.norm(ev.get("travel",[0.,0.]))>dt*3.:
            raise ValueError(f"担当者は {b} 拍の跳躍の移動距離を減らすか、滞空時間を長くしてください。")
        speed=g*dt*.5
        # 処理は三次曲線で離着地の上下速度を合わせた後に、端の速度を保って加速度を調整します。
        for x,T in ((sec-prep,start-prep),(exit_time-sec,exit_time-stop)):
            u=np.clip(x/T,0.,1.)
            if speed*T*4/27>.24*L:
                raise ValueError(f"担当者は {b} 拍の prepare、recover、air を短くしてください。屈曲の追加量が脚長の 0.24 倍を超えます。")
            root[:,2]-=speed*T*u*u*(1.-u)
            # 処理は基準軌道の加速度と、空中の放物線の加速度をそれぞれの端で合わせます。
            k=max(3.,25.0*T)
            match=2.*speed*T+.5*g*T**2
            # 処理は追加する屈曲が上限を超えないよう、端点での加速度の補正を制限します。
            bound=(k/(k+2.))**k*(2./(k+2.))**2
            match=min(match,(.24*L-speed*T*4/27)/bound)
            root[:,2]+=speed*T*u**2*(1.-u)**k-match*u**k*(1.-u)**2
        u=np.clip((sec-start)/dt,0.,1.)
        elevation=4*h*u*(1.-u)
        root[:,2]+=elevation
        # 高さの追加は放物線、遊脚の引き寄せは端点で速度がゼロになる曲線で制御します。
        shape=16*u**2*(1.-u)**2
        for s in "lr":
            trail=ev.get("trail")==s
            first=trailing_start if trail else start
            last=trailing_stop if trail else stop
            fly=elevation
            if coordinated(ev):
                v=np.clip((sec-first)/(last-first),0.,1.)
                if "landing" in ev and not ev.get("trail"):
                    knee=_fold_air(v)
                    fly=h*knee
                else:
                    knee=_bend(v,ev.get("tuck_peak",.58)) if trail else shape
                    # つま先で踏み切る脚は、離地直後から足首を上げて膝の急な伸びを抑えます。
                    lift_power=2 if lo.get("dynamics") and ev.get("roll") and not trail else 3
                    fly=h*(4*v*(1-v))**lift_power
            elif trail and lag:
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
            lo["ankle"][s][:,2]+=fly+knee*L*lift
            lo["foot_pitch"][s]+=pitch*knee
            lo["plant"][s][(sec>first+1.e-8)&(sec<last-1.e-8)]=False
        if ratio and hip is not None and "landing" in ev and not ev.get("trail"):
            _flight_reach(sk,hip,lo,root,sec,prep,start,stop,exit_time,ratio)
