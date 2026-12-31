"""軌道生成処理は拍の指示を腰、左右の接地点、手、視線の連続した目標に変換します。"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from .plan import finger_curl, gesture, section_index
from .rig import SIDES
from .phrasing import sample


def smooth(x):
    t=np.clip(x,0.,1.)
    return t*t*t*(10+t*(-15+6*t))


def step_progress(t,midpoint=.5):
    """補間処理は指定した時刻に足が基本経路の中点を通るように、水平移動と向きの進み方を変えます。"""
    if midpoint==.5:
        return smooth(t)
    x=np.clip(t,0.,1.)
    ratio=x*(1.-x)/(midpoint*(1.-midpoint))
    # 二次と四次の補正は両端で 0、中点の指定時刻で同じ値を取ります。係数は足を引く実験から選びました。
    return smooth(x+(.5-midpoint)*ratio*(.25+.75*ratio))


def lowpass(x,seconds,fps):
    if seconds*fps<.15:
        return x
    return gaussian_filter1d(x,seconds*fps,axis=0,mode="nearest")


def interp(samples,t):
    if len(samples)==1:
        return np.broadcast_to(samples[0][1],(len(t),)+np.shape(samples[0][1])).copy()
    x,y=zip(*samples)
    return PchipInterpolator(x,y,axis=0)(np.clip(t,x[0],x[-1]))


def window(t,a,b,fade):
    return smooth((t-a)/fade)*smooth((b-t)/fade)


def timeline(plan,fps):
    times=np.asarray(plan["score"]["times"],float)
    if not 12<=fps<=120 or not isinstance(fps,int):
        raise ValueError("担当者は fps に 12 から 120 の整数を指定してください。")
    if times[-1]*fps>150000:
        raise ValueError("フレーム数が多すぎます。担当者は曲を区間ごとに分けてください。")
    sec=np.arange(max(2,int(np.ceil(times[-1]*fps-1e-8))))/fps
    beat=np.interp(sec,times,np.arange(len(times)))
    rate=lowpass(1/np.diff(times)[np.minimum(beat.astype(int),len(times)-2)],.1,fps)
    return sec,beat,rate


def layers(plan,beats,fps):
    fields={}
    phrases=plan["phrases"]
    for key in ("energy","phase","sharpness","bounce","yaw","groove","lean_x","lean_y","depth","lateral"):
        knots=[]
        for p in phrases:
            if key=="groove":
                v=1 if p[key]=="down" else -1
            elif key in ("lean_x","lean_y"):
                v=p.get("lean",[0.,0.])[int(key=="lean_y")]
            elif key=="depth":
                v={"hiphop":1.23,"idol":.70,"jazz":.9,"lyrical":.71}.get(p["style"],1.)
            elif key=="lateral":
                # 補間処理は左右反転した区間の境界で、拍に応じた横揺れの方向を徐々に変えます。
                v=-1. if p.get("mirror",False) else 1.
            else:
                v=p[key]
            gap=min(.75 if key in ("yaw","energy") else .42,(p["end"]-p["start"])*.36)
            knots.extend([(p["start"]+gap,v),(p["end"]-gap,v)])
        fields[key]=interp(knots,beats)
    stop=plan["phrases"][-1]["end"]
    fields["live"]=smooth((stop-beats)/1.12)*smooth((beats+.08)/.8)
    fields["pitch"]=lowpass(np.sin(2*np.pi*(beats-fields["phase"])),.025,fps)
    fields["body"]=sample(plan,beats,fps)
    if plan.get("body_accents"):
        from .body_accents import play
        play(plan,beats,fields["body"])
    fields["oriented"]=any("heading" in q for q in plan.get("body",[]))
    fields["live"]*=fields["body"]["pulse"]
    fields["still"]=lowpass(np.asarray([p["footwork"]=="still" for p in phrases],float)[
        np.clip(np.searchsorted([p["start"] for p in phrases],beats,side="right")-1,0,len(phrases)-1)],.15,fps)
    return fields


def _landings(plan,sk,calibration=None,landed=None):
    from .jump import landing_targets
    from .spin import align_spans, travel_step
    L=sk.leg
    radius=plan.get('stage_radius',1.6)
    base=np.clip((sk.point("l_thigh")[0]-sk.point("r_thigh")[0])/(2*L)+.057,.142,.24)
    start={s:np.array([sgn*base,0.,0.]) for s,sgn in SIDES}
    if "stance" in plan:
        start={s:np.array([x,-front,np.deg2rad(yaw)]) for s,(x,front,yaw) in plan["stance"].items()}
    calibration=calibration or {}
    adjusted=align_spans(plan,sk,start,calibration)
    current={k:x.copy() for k,x in start.items()}
    # 処理は舞台上の足跡から、旋回や跳躍の段階で全身に加える移動量を先に引きます。
    changes=[q for q in plan.get("spins",[]) if q.get("mode")=="travel"]
    changes.extend(q for q in plan.get("jumps",[]) if "landing" in q or any(q.get("travel",[])))
    traveling=iter(sorted(changes,key=lambda q:q["beat"]))
    pending=next(traveling,None)
    offset=np.zeros(2)
    def advance(until):
        nonlocal pending
        while pending and pending["beat"]<=until:
            if "travel" in pending or "landing" in pending:
                if "landing" in pending:
                    targets=landing_targets(pending,current,plan["score"]["times"])
                    if landed is not None:
                        landed.setdefault(len(events),[]).append((pending,targets))
                    current.update(targets)
                offset[:]+=np.array(pending.get("travel",[0.,0.]))*[1.,-1.]
            else:
                offset[:]+=travel_step(sk,current,pending,calibration)
            if any(np.linalg.norm(v[:2]+offset)>radius+1.e-6 for v in current.values()):
                raise ValueError(f"旋回後か跳躍後に足が舞台の外へ出ます。担当者は {pending['beat']} 拍の移動量か開始位置を調整してください。")
            pending=next(traveling,None)
    center=.5*(start["l"]+start["r"])[:2]
    events=[]
    for p in plan["phrases"]:
        advance(p["start"])
        step=p["footwork"]
        energy=p['energy']
        lead=1 if p["lead"]=="l" else -1
        step_size=p["stride"]*(.15+.14*energy)
        manual=[q for q in plan.get("footprints",[]) if p["start"]<q["beat"]<=p["end"]]
        if manual:
            for q in manual:
                s=q["side"]
                other="r" if s=="l" else "l"
                b=q["beat"]
                advance(b)
                d=np.array([q["x"],-q["front"],np.deg2rad(q.get("yaw",0.))])
                if (s,b) in adjusted:
                    d=adjusted[s,b].copy()
                d[:2]-=offset
                gap=d[:2]-current[other][:2]
                if np.linalg.norm(gap)>1.12 or np.linalg.norm(gap)<.125:
                    raise ValueError(f"指定の {b} 拍で両足の間隔が想定範囲を外れます。担当者は足の間隔を脚長の 0.125 倍から 1.12 倍の範囲にしてください。")
                swing=np.asarray(q.get("swing",[0.,0.]))*[1.,-1.]
                events.append((s,b-q.get("air",.6),b,current[s].copy(),d.copy(),q.get('lift',.075),swing))
                current[s]=d
            center=(current["l"][:2]+current["r"][:2])*.5
            continue
        if step in ("still","sway"):
            continue
        if pending and pending["beat"]<p["end"]:
            raise ValueError("担当者は移動旋回か移動する跳躍を含むフレーズの足運びを明示するか、footwork を sway に設定してください。")
        move=np.array(p.get("travel",[0.,0.]),float)
        if step=="travel" and not np.any(move):
            move=[lead*.34,.10]
        goal=center+np.array(move)*[1.,-1.]
        rad=float(np.linalg.norm(goal+offset))
        if rad>radius-base:
            goal=(goal+offset)*(max(.0,radius-base)/rad)-offset
        n=p["end"]-p["start"]
        for i in range(n):
            if step=="wide" and i>=2:
                break
            beat=p["start"]+i+1
            j=i%4
            side=lead*(1 if i%2==0 else -1)
            swing=np.zeros(2)
            height=(.052+.043*energy)
            turn=p["yaw"]
            aimed=(i+1)/n
            pos=center+(goal-center)*aimed
            x=side*base
            y=0.
            air=.66
            if step=="wide":
                x=side*(base+.74*step_size)
                turn+=side*16.
                height*=.88
            elif step=="step_touch":
                side=lead*(1 if j in (0,3) else -1)
                x=lead*([base+step_size,step_size-base,-base,base][j])
                if j in (1,3):
                    height*=.75
                    air=.54
                turn+=lead*(8 if j<2 else -5)
            elif step=="open_close":
                x=side*(base+step_size*.64 if j<2 else base*.85)
                y=(.06 if j==1 else -.045 if j==0 else 0.)*p["stride"]
                turn+=side*(9. if j<2 else 1.)
            elif step=="groove":
                side=lead*(1 if j in (0,1) else -1)
                x=side*(base+(.58*step_size if j%2==0 else -.025))
                y=(-.14 if j%2==0 else .02)*step_size/.29
                height*=.72
                turn+=side*(12 if j%2==0 else 3)
            elif step in ("diagonal","march"):
                x=side*(base+(.27*step_size if step=="diagonal" and j in (0,3) else 0))
                y=step_size*([-1.,-.22,.65,.0][j] if step=="diagonal" else [-.43,-.43,0,0][j])
                turn+=lead*(10 if step=="diagonal" and j<2 else 0)
                height*=1.3
            elif step=="travel":
                x=side*(base+(.032 if j==0 else .0))
                y=(-.1 if j==0 else .03 if j==1 else .0)*p['stride']
            elif step=="pivot":
                turn+=lead*[29,29,0,0][j]
                height*=.86
            elif step in ("kick","tap"):
                side=lead*(1 if j in (0,1) else -1)
                if j%2==0:
                    swing=np.array([side*.075,-step_size*(1.24 if step=="kick" else .56)])
                    height*=2.15 if step=="kick" else .83
                    air=.84
                else:
                    x=side*(base+.06)
                    height*=.68
            theta=np.deg2rad(np.clip(turn,-70,70))
            rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            dest=np.r_[pos+rot@np.array([x,y]),theta]
            if np.linalg.norm(dest[:2]+offset)>radius:
                dest[:2]=(dest[:2]+offset)*(radius/np.linalg.norm(dest[:2]+offset))-offset
            s="l" if side==1 else "r"
            stance="r" if side==1 else "l"
            gap=(dest[:2]-current[stance][:2])*side
            if gap[0]<.14 and abs(gap[1])<.20:
                dest[0]=current[stance][0]+side*.14
            # 最後の着地は決め姿勢の直前に完了し、停止前に荷重を移す時間を確保します。
            if beat==plan['phrases'][-1]['end']:
                if p['role']=="outro":
                    continue
                beat-=.18
                air=min(air,.59)
            events.append((s,beat-air,beat,current[s].copy(),dest.copy(),height,swing))
            current[s]=dest
        center=goal
    advance(plan["phrases"][-1]["end"])
    return start,events


def lower_body(plan,sk,beat,fps,fields,*,support="early",calibration=None):
    from .jump import distribute_feet
    from .swing_timing import shape as shape_swing
    L=sk.leg
    landed={}
    start,events=_landings(plan,sk,calibration,landed)
    count=len(beat)
    feet={s:np.tile(start[s],(count,1)) for s,_ in SIDES}
    planted={s:np.ones(count,dtype=bool) for s,_ in SIDES}
    lift={s:np.zeros(count) for s,_ in SIDES}
    bend={s:np.zeros(count) for s,_ in SIDES}
    knots=[(0.,.5*(start["l"]+start["r"]))]
    current={s:start[s].copy() for s,_ in SIDES}
    specified={(q["side"],q["beat"]):q for q in plan.get("footprints",[])}
    last_time=0.
    for index in range(len(events)+1):
        for jump,targets in landed.get(index,()):
            first=jump["beat"]-jump.get("air",.34)-jump.get("release",0.)
            last=jump["beat"]+jump.get("delay",0.)
            if (first<last_time-1.e-7 or
                    (index<len(events) and events[index][1]<last-1.e-7)):
                raise ValueError(f"担当者は {jump['beat']} 拍で足幅を変える跳躍と、前後のステップの時間を分けてください。")
            distribute_feet(jump,current,targets,feet,beat,plan["score"]["times"])
            center=.5*(current["l"]+current["r"])
            knots.append((first,center))
            current.update(targets)
            knots.append((last,.5*(current["l"]+current["r"])))
            last_time=last
        if index==len(events):
            break
        s,a,b,v,d,h,extra=events[index]
        # 足は離地時刻と着地時刻に床にあります。丸め誤差を除いて、その間だけを遊脚とします。
        i=np.searchsorted(beat,a+1e-7,side="right")
        j=np.searchsorted(beat,b-1e-7,side="left")
        if i>=j:
            raise ValueError(f"生成器は {b} 拍で着地する前の足の動作を記録できません。担当者は fps か離地時間 air を増やしてください。")
        k=slice(i,j)
        t=(beat[k]-a)/(b-a)
        mark=specified.get((s,b),{})
        w=step_progress(t,mark.get("midpoint",.5))
        peak=mark.get("apex",.5)
        # 遊脚は apex で最高点を通ります。時刻の変換は頂点の前後で速度を連続に保ちます。
        u=t*(1-peak)/(peak+t*(1.-2.*peak))
        # 担当者が中点か頂点の時刻を指定した歩では、処理は手付けの曲線を保ちます。
        yaw_offset = None
        windows=plan.get("composition",{}).get("swing_windows",[])
        timing=next((v for left,right,v in reversed(windows) if left<=a and b<right),plan.get("swing"))
        if timing == "phrased" and "midpoint" not in mark and "apex" not in mark and j - i >= 6:
            w, u, yaw_offset = shape_swing(plan, events[index], mark, t, w)
        if any(mark.get("roll",())):
            # 二つの三次式が、床での速度と加速度をゼロに保ったまま、頂点で速度をゼロにします。
            x=2.*np.minimum(u,1.-u)
            point=0.18
            arch=(x**3-np.maximum(x-point,0.)**3/(1.-point)**2)/point
        else:
            arch=16*u*u*(1.-u)**2
        feet[s][k]=v+(d-v)*w[:,None]
        feet[s][k,:2]+=extra*arch[:,None]
        if yaw_offset is not None:
            feet[s][k, 2] += yaw_offset
        # 処理器は着地後の位置を次の離地まで保存します。
        feet[s][j:]=d
        lift[s][k]=h*arch
        bend[s][k]=arch*((1-t)*.21-t*.12) if "pitch" not in mark else arch*np.deg2rad(mark["pitch"])
        if "pitch" in mark:
            # 目標は足首の高さです。つま先を伸ばす途中では、床を横切らないために必要な余裕も取ります。
            toe=np.maximum(.0,np.sin(bend[s][k]))*.27
            heel=np.maximum(.0,-np.sin(bend[s][k]))*.093
            lift[s][k]=np.maximum(lift[s][k],np.maximum(toe,heel)+.008*arch)
        planted[s][k]=False
        other="r" if s=="l" else "l"
        q=current[other]
        lead=-1 if s=="l" else 1
        if a-last_time>1.2:
            middle=(current["l"]+current["r"])*.5
            knots.extend([(last_time+.49,middle),(a-.54,middle)])
        when=(a+mark.get("transfer",.44)*(b-a) if support=="early" else b-.02)
        strongest=q.copy()
        # この値は支持足の内側を正とします。狭い歩隔では、支持足の上まで腰を寄せると左右の移動が残ります。
        strongest[:2]-=lead*np.array([np.cos(q[2]),np.sin(q[2])])*mark.get("inset",.058)
        strongest[2]=(v[2]+2*q[2]+d[2])*.25
        knots.append((when,strongest))
        current[s]=d
        last_time=b
    end=plan["phrases"][-1]["end"]
    last=(current["l"]+current["r"])*.5
    if knots[-1][0]<end:
        knots.append((min(end,last_time+.62),last))
    if knots[-1][0]<end:
        knots.append((end,last))
    ctr=lowpass(interp(knots,beat),.085,fps)
    mid=(feet["l"]+feet["r"])*.5
    if support=="none":
        ctr=lowpass(mid,.09,fps)
    else:
        ctr[:,:2]=.86*ctr[:,:2]+.14*lowpass(mid[:,:2],.095,fps)
    contact2=planted["l"] & planted["r"]
    engage=lowpass(contact2.astype(float),.13,fps)
    e=fields["energy"]
    phase=beat-fields["phase"]
    live=fields["live"]
    pose=fields['body']
    flow=live*(1.-.85*fields["still"])
    wave=np.sin(np.pi*(phase+.21))*flow*fields["lateral"]
    ctr[:,0]+=(.022+.053*engage)*wave*(.27+e*.77)
    ctr[:,0]+=pose["shift"]*(.09+.91*engage**2)
    ctr[:,1]+=.019*flow*np.sin(np.pi*(phase-.16))*(.4+.55*e)
    ctr[:,1]-=pose["push"]*(.26+.74*engage**2)
    sign=fields["groove"]
    pulse=(.5+.5*sign*np.cos(2*np.pi*phase))
    compression=(.014+.060*e)*fields["bounce"]*fields["depth"]*pulse
    depression=.025+fields["depth"]*.019*e+flow*compression+pose['drop']
    yaw_pulse=(4.5+6*e)*live*np.sin(np.pi*(phase-.18))*fields["lateral"]
    yaw=ctr[:,2]+np.deg2rad(yaw_pulse)
    no_steps=lowpass(contact2.astype(float),.28,fps)
    yaw+=(np.deg2rad(fields['yaw'])-ctr[:,2])*no_steps**3
    if fields["oriented"]:
        yaw=np.deg2rad(pose["heading"]+yaw_pulse)
    yaw+=np.deg2rad(pose["pelvis"])
    tilt=np.deg2rad(wave*(2.8+2.9*e)-.27*pose["lean"]+pose["bank"])
    pitch=np.deg2rad(1.5+2.3*e*fields['pitch']*live+.21*pose['pitch']+pose['hinge'])
    ankle={}
    for s,sgn in SIDES:
        xy=feet[s][:,:2]*L
        z=sk.point(s+'_foot')[2]+lift[s]*L
        ankle[s]=np.column_stack([xy,z])
    return dict(ankle=ankle,plant=planted,calibration=calibration or {},foot_yaw={s:f[:,2] for s,f in feet.items()},foot_pitch=bend,
                hip_xy=L*ctr[:,:2],hip_lower=L*depression,yaw=yaw,pitch=pitch,tilt=tilt,events=events,
                heading=np.deg2rad(pose["heading"]),knee_plane=pose["knee_plane"])


def _interpolate_hand(times,states,holds,sharp,t,mode,keys=None,side=None):
    if len(times)==1:
        return np.tile(states[0],(len(t),1))
    i=np.clip(np.searchsorted(times,t,side="right")-1,0,len(times)-2)
    length=times[i+1]-times[i]
    hold=np.minimum(holds[i],.51*length)
    u=np.clip((t-times[i]-hold)/(length-hold),0.,1.)
    start=states[i]
    target=states[i+1]
    if mode=="linear":
        return start+(target-start)*u[:,None]
    if mode=="smooth":
        return start+(target-start)*smooth(u)[:,None]
    if keys is not None and any("attack" in k for k in keys):
        # 演者は同じ拍に届く動作でも、力を入れる時刻を変えます。時間の補正とその傾きは両端でゼロになります。
        amount=np.array([k.get("attack",0.) for k in keys])[i+1]
        u=u+amount*2.0*(u*(1.-u))**2
    # 補間処理は腕を畳むときと広げるときで速度の山をずらし、両端で速度をゼロにします。
    unfold=np.clip((np.linalg.norm(target[:,:3],axis=1)-np.linalg.norm(start[:,:3],axis=1))*3.,-1,1)
    f=u+(.27*unfold+.12*(1-sharp))*u*(1-u)
    v=(.3+.6*sharp)*smooth(f)+(1-(.3+.6*sharp))*f*f*(3-2*f)
    out=start+(target-start)*v[:,None]
    arc=16*u*u*(1-u)**2
    dist=np.linalg.norm(target[:,:3]-start[:,:3],axis=1)
    out[:,1]+=(.075+.075*(1-sharp))*dist*arc
    out[:,2]-=.071*dist*arc*(1-sharp*.6)
    out[:,0]+=.045*arc*dist
    # 指と手首は、主たる着点を変えずに、姿勢が落ち着くまで動きます。
    trailing=smooth(u-.32*u*(1-u))
    out[:,4:]=start[:,4:]+(target[:,4:]-start[:,4:])*trailing[:,None]
    out[:,5]+=8*arc*np.sign(target[:,2]-start[:,2])
    if keys is not None:
        # 腕が指定した点を通過するときは、隣接する区間の傾きから同じ接線を求めます。
        flow=np.array([k.get("flow",0.) for k in keys])
        if np.any(flow):
            tangent=np.zeros_like(states)
            tangent[1:-1]=(states[2:]-states[:-2])/(times[2:]-times[:-2])[:,None]
            tangent*=np.where(holds>0.,0.,flow)[:,None]
            delta=(u*(1-u)*length)[:,None]*((1-u)[:,None]*tangent[i]-u[:,None]*tangent[i+1])
            out[:,:4]+=delta[:,:4]
        path=np.array([k.get(side+"_arc",[0.,0.,0.]) for k in keys])
        out[:,:3]+=path[i]*arc[:,None]
    return out


# 生成器は手を見せる時間帯だけ胸と肩の回転を弱め、骨盤の移動と呼吸を残します。
def steady(keys, beat, values, fps):
    for key in keys:
        strength=key.get("settle",0)
        span=key.get('hold',0)
        gaze_strength=key.get("gaze_settle",.64*strength)
        if (not strength and not gaze_strength) or span<=0:
            continue
        start=key['beat']
        a,b=np.searchsorted(beat,[start-.65,start+span+.9])
        if a>=b:
            continue
        scale=smooth((beat[a:b]-start+ .59)/.65)*smooth((start+span+.85-beat[a:b])/1.02)
        for k in ("yaw","tilt","pitch","gaze","accent"):
            x=values[k]
            target=np.interp(start+.15*span,beat,x)
            weight=gaze_strength if k=="gaze" else strength*(.92 if k=="accent" else 1.)
            x[a:b]+=lowpass(weight*scale*(target-x[a:b]),.047,fps)
    return values


def upper_body(plan,beat,rate,fps,fields,*,curve="phrase",pace="adaptive"):
    keys=plan['hands']
    times=np.array([k["beat"] for k in keys],float)
    holds=np.array([k["hold"] if "hold" in k else .0 for k in keys])
    sharp=fields["sharpness"]
    wrists={}
    lines={}
    fingers={}
    for s,sgn in SIDES:
        states=[]
        name=s+"_fingers"
        articulate=any(name in h for h in keys)
        for h in keys:
            pose=np.array(gesture(h[s]),float)
            p=plan["phrases"][section_index(plan,h["beat"])]
            power=h.get("intensity",1.)
            gain=np.clip(.78+.26*p['energy']+.18*(power-1),.62,1.03)
            if isinstance(h[s],str) and h[s] not in ("rest","cheek","heart","waist","ear","guard","pocket","cross","center","back"):
                pose[:3]=pose[:3]*gain+np.array(gesture("rest")[:3])*(1-gain)
            if articulate:
                curls=finger_curl(h[name]) if name in h else [pose[6]]*5
                pose=np.r_[pose,curls]
            states.append(pose)
        arrivals=times+np.asarray([k.get(s+"_delay",0.) for k in keys])
        lines[s]=lowpass(interp([(t,k.get(s+"_line",0.)) for t,k in zip(arrivals,keys)],beat),.05,fps)
        release=s+"_hold"
        duration=holds
        if any(release in k for k in keys):
            duration=np.array([k.get(release,k.get("hold",0.)) for k in keys])
        z=_interpolate_hand(arrivals,np.asarray(states),duration,sharp,beat,curve,keys,s)
        if curve=="phrase":
            if pace=="adaptive":
                level=smooth((rate*60.-112.)/43.)
                z=lowpass(z,.044,fps)*(1-level[:,None])+lowpass(z,.059,fps)*level[:,None]
            else:
                z=lowpass(z,{"raw":.027,"light":.044,"balanced":.05,"smooth":.059}[pace],fps)
        wrists[s]=z[:,:7]
        if articulate:
            fingers[s]=dict(zip(("thumb","index","middle","ring","little"),z[:,7:].T,strict=True))
    live=fields["live"]
    strength=fields["energy"]
    phase=beat-fields["phase"]
    breath=np.sin(2*np.pi*beat/7.5)
    accent=np.zeros(len(beat))
    for t in [k["beat"] for k in keys if k.get("accent")]:
        a,b=np.searchsorted(beat,[t-.6,t+.56])
        x=beat[a:b]-t
        accent[a:b]+=np.exp(-((x+.16)/.19)**2)-.56*np.exp(-((x-.12)/.23)**2)
    imbalance=lowpass(wrists["l"][:,1]-wrists["r"][:,1],.08,fps)
    height=lowpass(wrists["l"][:,2]-wrists["r"][:,2],.105,fps)
    sideways=live*fields["lateral"]
    yaw=np.deg2rad(-sideways*(5.5+7*strength)*np.sin(np.pi*(phase-.09))-imbalance*13.2)
    tilt=np.deg2rad((2.5+4*strength)*np.sin(np.pi*.5*(phase-.27))*sideways-5.4*height+fields["lean_x"])
    pitch=np.deg2rad(2.5+strength*3.3*fields["depth"]+live*3.2*np.cos(2*np.pi*(phase-.072))*strength+
                     4.3*accent+fields["lean_y"]+breath*.62)
    gaze=np.deg2rad(4.5*sideways*np.sin(.5*np.pi*(phase+.19))-3.5*height)
    pose=fields["body"]
    yaw+=np.deg2rad(pose["turn"])
    tilt+=np.deg2rad(pose["lean"])
    pitch+=np.deg2rad(pose["pitch"])
    gaze+=np.deg2rad(pose["gaze"])
    accent+=pose["accent"]
    up=dict(hands=wrists,fingers=fingers,lines=lines,pitch=pitch,tilt=tilt,yaw=yaw,gaze=gaze,breath=breath,accent=accent)
    up["swivel"]={s:np.deg2rad(pose[s+"_swivel"]) for s in "lr"}
    steady(keys,beat,up,fps)
    # 処理は手の静止に合わせて胸だけを止めた後、股関節から倒す角度を骨盤と胸に同じ量だけ加えます。
    up["pitch"]+=np.deg2rad(pose["hinge"])
    return up
