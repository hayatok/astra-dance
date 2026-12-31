"""評価処理は拍の狙い、動きの緩急、反復と変化を別々に測定します。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .kinematics import norm
from .reference import qt, runs, summarize


# 開発者は正面の実演の採用区間を同じ重みで集計しました。各行は区間間の第 10、第 50、第 90 百分位です。
PRACTICE = {
    "shoulder_p75": [.396,.680,.881],
    "elbow_p75": [.835,1.343,2.414],
    "wrist_p75": [1.074,1.874,2.829],
    "ankle_p75": [.425,1.135,1.371],
    "hand_height_gap_p50": [.0421,.1612,.7167],
    "arm_radius_p90": [.8059,.9147,1.0047],
    "limb_contrast": [1.7947,2.2338,3.1553],
}


def project_practice(p,fps):
    n=len(p["pelvis"])
    image=np.zeros((n,26,2))
    def put(i,k):
        image[:,i]=p[k][:,[0,2]]*[1.,-1.]
    put(0,"face")
    for index,role in enumerate(("upper_arm","forearm","hand","thigh","shin","foot")):
        for j,s in enumerate('lr'):
            put(5+index*2+j,s+"_"+role)
    result=summarize(image,np.ones((n,26)),np.arange(n)/fps,[""]*n,fps)["motion"]
    if not result:
        return dict(projected=None,panel=None)
    measured={k+"_p75":v for k,v in result["speed_p75"].items()}
    for k in ("hand_height_gap_p50","arm_radius_p90"):
        measured[k]=result[k]
    avg=result['limb_speed_p50']
    measured['limb_contrast']=round(result['limb_speed_p90']/avg,4) if avg and avg>.01 else None
    panel={}
    for k,(a,mid,b) in PRACTICE.items():
        v=measured[k]
        zone=None if v is None else "below" if v<a else "above" if v>b else "inside"
        panel[k]=dict(value=v,band=[a,mid,b],zone=zone)
    return dict(projected=result,panel=panel,
                note="評価処理は正面の平行投影を実写 10 区間の分布と比較しました。作り手は画角や動作の違いを確認し、範囲外を不合格と解釈しないでください。")


def derivative(x,fps,order):
    if len(x)<=order:
        return np.zeros(len(x))
    y=norm(np.diff(x,n=order,axis=0))*fps**order
    return np.pad(y,((order+1)//2,order//2),mode="edge")


def shape_distance(a,b):
    return float(norm(a-b).mean())


def hand_speeds(m, hands):
    """処理は肩から手へのベクトルの変化を、舞台の向きと指定した旋回に対して別々に測ります。"""
    from .spin import phase
    fps=m["fps"]
    def speed(points):
        filtered=gaussian_filter1d(points,.043*fps,axis=0)
        return norm(np.gradient(filtered,axis=0)).mean(axis=1)*fps
    stage=speed(hands)
    if not m["plan"].get("spins"):
        return stage,stage
    rotating=hands.copy()
    beat=np.asarray(m["beat"])
    for turn in m["plan"]["spins"]:
        a=turn["beat"]
        duration=turn.get("duration",2.5)
        take=(beat>a)&(beat<a+duration)
        angle=phase((beat[take]-a)/duration)*(2*np.pi*turn.get("direction",1))
        c,s=np.cos(angle)[:,None],np.sin(angle)[:,None]
        x,y=hands[take,:,0],hands[take,:,1]
        rotating[take,:,0]=c*x+s*y
        rotating[take,:,1]=-s*x+c*y
    return stage,speed(rotating)


def speeds_and_recurrence(m,p,L):
    fps=m["fps"]
    n=m['frames']
    hands=np.stack([p[s+"_hand"]-p[s+"_upper_arm"] for s in 'lr'],axis=1)/L
    travel=np.mean([norm(np.diff(p[s+"_hand"],axis=0)) for s in "lr"],axis=0)/L
    speed=np.r_[travel[0],travel]*fps
    stage_speed,turn_speed=hand_speeds(m,hands)
    torso_speed=derivative(p["pelvis"]/L,fps,1)
    keys=m["plan"]["hands"]
    # 拍の列は前奏前の余白でも 0 を保ちます。処理は曲の初拍の実時刻を基準に区間の境界を求めます。
    times=np.asarray(m["plan"]["score"]["times"])
    tick=np.arange(len(times))
    def frame_at(b):
        return np.minimum(n,np.ceil(np.interp(b,tick,times)*fps-1e-8).astype(int))
    music_start=int(frame_at(0))
    marks=[]
    for i,k in enumerate(keys):
        hold=k.get("hold",0.)
        if hold<=0 or (not k.get("accent") and hold<.22):
            continue
        pos=k["beat"]
        stop=min(pos+hold,keys[i+1]["beat"] if i+1<len(keys) else len(times)-1)
        start,end=frame_at([pos,stop])
        if start>=end:
            continue
        rotating=k.get("hold_space")=="spin"
        hand_speed=turn_speed if rotating else stage_speed
        h=hand_speed[start:end]
        # 評価処理はその場面の通常速度と比較し、腕の相対速度が遅い最長の連続時間を記録します。
        l,r=frame_at([pos-1.,pos+1.])
        limit=max(.16,float(np.quantile(hand_speed[l:max(l+1,r)],.75))*.35)
        longest=max((b-a for a,b in runs(h<=limit)),default=0)
        marks.append(dict(beat=pos,frames=[int(start+1),int(end)],planned_s=round((end-start)/fps,4),
                          held_s=round(longest/fps,4),pelvis_speed_p50=qt(torso_speed[start:end]),
                          relative_wrist_speed_p50=qt(h),relative_speed_limit=round(limit,4)))
        if rotating:
            marks[-1].update(hold_space="spin",stage_relative_wrist_speed_p50=qt(stage_speed[start:end]))
    by_phrase=[]
    themes={}
    comparisons=[]
    for ph in m['plan']['phrases']:
        start,end=ph["start"],ph["end"]
        l,r=frame_at([start,end])
        if l>=r:
            continue
        section=speed[l:r]
        shape=hands[np.minimum(n-1,frame_at(np.linspace(start,end,33,endpoint=False)))]
        phase=(ph.get("theme",ph['role']),end-start)
        if phase not in themes:
            themes[phase]=(ph,shape)
        else:
            first,base=themes[phase]
            reflected=shape[:,::-1,:]*np.array([-1.,1.,1.])
            comparisons.append(dict(first=first["start"],later=start,theme=phase[0],same_motif=ph['motif']==first['motif'],
                direct_gap=round(shape_distance(base,shape),5),mirrored_gap=round(shape_distance(base,reflected),5)))
        by_phrase.append(dict(name=ph["name"],start=start,end=end,motif=ph["motif"],
                 frames=[int(l+1),int(r)],travel_legs=round(float(sum(section)/fps),4),
                 hand_speed_p25=qt(section,.25),hand_speed_p90=qt(section,.9),
                 hip_height_span=round(float(np.ptp(p["pelvis"][l:r,2])/L),5),
                 face_yaw=ph["yaw"],steps=sum(int(np.count_nonzero(np.diff(np.asarray(m['contact'][s],int)[l:r])>0)) for s in "lr")))
    return dict(phrases=by_phrase,holds=marks,recurrence=comparisons,
        hand_travel_legs=round(float(travel[music_start:].sum()),5),
        hand_speed_p50=qt(speed[music_start:]),hand_speed_p90=qt(speed[music_start:],.9),
        held_s=round(sum(z["held_s"] for z in marks),4),
        unique_motifs=len(set(ph["motif"] for ph in by_phrase)))


def timing(m,p,L):
    fps=m["fps"]
    beat=np.asarray(m["beat"])
    sections=m["plan"]["phrases"]
    departures=[]
    landings=[]
    for s in 'lr':
        manual=np.asarray(sorted([step["beat"] for step in m["plan"].get("footprints",[]) if step["side"]==s]
                                 +[jump["beat"]+(jump.get("delay",0.) if jump.get("trail")==s else 0.)
                                   for jump in m["plan"].get("jumps",[])]
                                 +[q["beat"]+q.get("duration",2.5)+.81*q.get("recover",.85)
                                   for q in m["plan"].get("spins",[]) if q["side"]!=s]))
        mask=np.asarray(m["contact"][s],bool)
        z=(p[s+"_foot"][:,2]-p[s+"_foot"][0,2])/L
        if s in m.get("pivot",{}):
            z=np.minimum(p[s+"_ball"][:,2],p[s+"_heel"][:,2])/L
        opposite="r" if s=="l" else "l"
        for a,b in runs(~mask):
            if b>=len(mask) or a==0:
                continue
            peak=a+int(np.argmax(z[a:b]))
            if z[peak]<.015:
                continue
            # 処理は支持予定が変わる前後で、実際に足が床に戻った時刻を探します。
            span=np.flatnonzero(z[peak:min(len(z),b+round(.25*fps))]<=.004)
            if not len(span):
                continue
            j=peak+int(span[0])
            anchor=round(beat[b])
            if anchor==sections[-1]["end"]:
                anchor-=.18
            # 離地後に接地へ戻った最初の標本に対応する手動の着地点を優先します。
            idx=np.searchsorted(manual,beat[b-1]+1.e-7,side="right")
            if idx<len(manual) and manual[idx]<=beat[b]+1.e-7:
                anchor=manual[idx]
            landings.append(beat[j]-anchor)
            if not m["contact"][opposite][peak]:
                continue
            l=max(0,a-round(.13*fps))
            q=p[opposite+"_foot"][a,:2]
            hip=p['pelvis'][[l,a],:2]
            departures.append(float(-np.diff(norm(hip-q))[0]/L))
    # 上下のアクセントは予定した向きに応じた腰の極値として別に測ります。
    level=gaussian_filter1d(p["pelvis"][:,2]/L,.045*fps)
    accent=[]
    for ph in sections:
        for i in range(max(1,ph["start"]),ph["end"]):
            t=i+ph["phase"]
            a,b=np.searchsorted(beat,[t-.42,t+.42],side="left")
            if b-a<3:
                continue
            v=level[a:b]*(1 if ph["groove"]=="down" else -1)
            j=np.argmin(v)
            if 0<j<len(v)-1 and np.ptp(v)>.006:
                accent.append(beat[a+j]-t)
    def stats(v):
        return dict(n=len(v),signed_p50_beats=qt(v),absolute_p90_beats=qt(np.abs(v),.90))
    return dict(landing=stats(landings),pelvis_extremum=stats(accent),
                prior_shift_toward_support_legs_p50=qt(departures),
                note="評価処理は足首が基準高さに戻る時刻と、指定した方向で腰の高さが極値になる時刻を拍単位で調べます。測定できた事象だけが集計に含まれます。")
