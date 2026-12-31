"""撮影処理は拍で指定した画角と視線の高さを、各フレームのカメラの位置と注視点に変換します。"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d


# 画角の高さ、画面中央の高さ、被写体への追従率を並べます。長さの単位は身長です。
MODES = {"full": (1.23, .525, .56), "medium": (.76, .705, .78), "portrait": (.425, .824, .92)}
AXES = {"angle": (-180., 180.), "tilt": (-25., 25.), "span": (.26, 5.),
        "center": (.15, 1.2), "offset": (-.6, .6)}
LENS = 56.
SENSOR = 32.


def _within(x, a, b):
    return type(x) in (float,int) and math.isfinite(x) and a <= x <= b


def validate_shots(shots, beats):
    if not isinstance(shots,list):
        raise ValueError("担当者は shots に撮影区間の配列を指定してください。")
    last=-1.
    for i,s in enumerate(shots):
        if (not isinstance(s,dict) or not _within(s.get("beat"),0,beats)
                or s["beat"]>=beats or s["beat"]<=last or (i==0 and s["beat"]!=0)):
            raise ValueError("担当者は shots の先頭を 0 拍とし、曲の終端より前に各カットの開始拍を昇順で指定してください。")
        if not isinstance(s.get("mode"),str) or s["mode"] not in MODES:
            raise ValueError("担当者は撮影範囲 mode に full、medium または portrait を指定してください。")
        if not _within(s.get("follow",.5),0.,1.) or type(s.get("protect",True))!=bool:
            raise ValueError("担当者は follow に 0 から 1 までの数値、protect に真偽値を設定してください。")
        last=s["beat"]
        if "required" in s or "margin_px" in s:
            from .framing import validate_rule
            validate_rule({k:s[k] for k in ("required","margin_px") if k in s},inline=True)
        if "frame_adjust" in s:
            q=s["frame_adjust"]
            if (not isinstance(q,list) or len(q)!=3 or not all(_within(v,-2.,2.) for v in q[:2])
                    or not _within(q[2],1.,5.)):
                raise ValueError("担当者は frame_adjust に左右と上下のシフトを -2 から 2、画角の倍率を 1 から 5 で順に指定してください。")
        if "shift_window" in s:
            w=s["shift_window"]
            if ("frame_adjust" not in s or not isinstance(w,list) or len(w)!=4
                    or not all(_within(x,0.,1.) for x in w) or w!=sorted(w)
                    or (w[0]==w[1]!=0.) or (w[2]==w[3]!=1.)):
                raise ValueError("担当者は shift_window にカット内の移動開始、到達、戻り開始、終了の比率を 0 から 1 の順で指定し、frame_adjust を併記してください。")
        for field,(a,b) in AXES.items():
            if field in s:
                values=s[field]
                if not isinstance(values,list):
                    values=[values,values]
                if len(values)!=2 or not all(_within(x,a,b) for x in values):
                    raise ValueError(f"担当者は {field} に {a} から {b} の数値を一つ、または開始値と終了値の組を指定してください。")
    return shots


def _interp(value,t):
    if isinstance(value,list):
        return (1-t)*value[0]+t*value[1]
    return np.full_like(t,float(value))


def _shift_weight(window, count):
    # 補正処理は開始時と到達時の速度と加速度が 0 になる五次式でカメラの移動量を補間します。
    a,b,c,d=window
    def ease(x):
        t=np.clip(x,0.,1.)
        return t**3*(10.+t*(-15.+6.*t))
    u=np.linspace(0.,1.,count)
    return (ease((u-a)/(b-a)) if b>a else np.ones(count))*(ease((d-u)/(d-c)) if d>c else 1.)


def default_shots(plan):
    shots=[]
    for i,p in enumerate(plan["phrases"]):
        mode={"intro":"medium","build":"medium","outro":"medium","break":"medium"}.get(p["role"],"full")
        direction=1 if i%2==0 else -1
        if len(shots)>0 and p["start"]-shots[-1]["beat"]<4:
            continue
        shots.append(dict(beat=p["start"],mode=mode,angle=[-13*direction,6*direction],
                          tilt=[2,0] if mode=="medium" else [0,-2]))
    return shots


def _dot(a,b):
    return np.einsum("ij,ij->i",a,b)


def _runs(mask,offset):
    changes=np.flatnonzero(np.diff(np.r_[0,np.asarray(mask,dtype=int),0]))
    return [[int(a+offset+1),int(b+offset)] for a,b in changes.reshape(-1,2)]


def camera_track(motion,width=1280,height=720):
    """処理はモデルの基準座標で撮影位置を計算し、透視投影した手、顔、足の画面内の割合を調べます。"""
    if any(type(v)!=int or not 128<=v<=8192 for v in (width,height)):
        raise ValueError("担当者は画面の幅と高さに 128 から 8192 の整数を指定してください。")
    n=motion["frames"]
    fps=motion["fps"]
    H=motion["rig"]["height"]
    plan=motion["plan"]
    beat=np.asarray(motion["beat"],float)
    end=len(plan["score"]["times"])-1
    shots=validate_shots(plan.get("shots") or default_shots(plan),end)
    aspect=width/height
    pos={k:np.asarray(v)/H for k,v in motion["positions"].items()}
    skull=pos['head']
    hip=pos['pelvis']
    ease=lambda x,s:gaussian_filter1d(x,s*fps,axis=0,mode="nearest")
    path=ease(hip,.4)
    upper=ease(skull,.255)
    eyes=np.empty((n,3))
    centers=np.empty_like(eyes)
    optics=np.tile([0.,0.,1.],(n,1))
    reports=[]
    for i,shot in enumerate(shots):
        a=shot["beat"]
        b=shots[i+1]["beat"] if i+1<len(shots) else end
        f=int(np.searchsorted(beat,a-1e-7))
        stop=int(np.searchsorted(beat,b-1e-7)) if b!=end else n
        if stop<=f:
            raise ValueError(f"撮影処理には {a} 拍からの区間の画像がありません。担当者はカット間隔かフレーム数を増やしてください。")
        sl=slice(f,stop)
        u=np.clip((beat[sl]-a)/(b-a),0.,1.)
        v=.65*u+.35*u*u*(3.-2.*u)
        mode=shot["mode"]
        span0,level,weight=MODES[mode]
        span=_interp(shot.get("span",span0),v)
        center_z=_interp(shot.get("center",level),v)
        lateral=_interp(shot.get("offset",0.),v)
        angle=np.deg2rad(_interp(shot.get("angle",0.),v))
        elevation=np.deg2rad(_interp(shot.get("tilt",0.),v))
        along=np.column_stack([np.sin(angle)*np.cos(elevation),
                               -np.cos(angle)*np.cos(elevation),np.sin(elevation)])
        right=np.column_stack([np.cos(angle),np.sin(angle),np.zeros_like(angle)])
        up=np.cross(along,right)
        anchor={"full":0.,"medium":.44,"portrait":.95}[mode]
        track=(1-anchor)*path[sl]+anchor*upper[sl]
        center=np.mean(track,axis=0)+(track-np.mean(track,axis=0))*shot.get("follow",weight)
        center[:,2]=center_z+anchor*(upper[sl,2]-np.median(skull[:,2]))
        center+=lateral[:,None]*right
        # 処理は一つのカット内で同じ倍率を適用し、腕を上げるたびに画角が変わる現象を防ぎます。
        ratio=LENS/SENSOR
        distance=span*ratio
        base=distance.copy()
        protect={"head":.158,"face":.082}
        if mode=="full":
            protect.update({s+"_"+region:pad for s in "lr" for region,pad in
                            (("heel",.027),("ball",.04),("shin",.035),("hand",.066),("tip",.038),("forearm",.058))})
        if shot.get("protect",True):
            factor=1.
            for key,pad in protect.items():
                diff=pos[key][sl]-center
                req=np.maximum((np.abs(_dot(diff,right))+pad)/aspect,np.abs(_dot(diff,up))+pad)
                factor=max(factor,float(np.max((_dot(diff,along)+req*2*ratio)/distance)))
            distance*=factor
        centers[sl]=center*H
        eyes[sl]=(center+along*distance[:,None])*H
        shift_x,shift_y,scale=shot.get("frame_adjust",[0.,0.,1.])
        optics[sl]=[shift_x,shift_y,scale]
        if "shift_window" in shot:
            optics[sl,:2]*=_shift_weight(shot["shift_window"],stop-f)[:,None]
        def screen(key):
            d=pos[key][sl]-center
            depth=distance-_dot(d,along)
            xy=np.column_stack([_dot(d,right),_dot(d,up)])
            return xy*(ratio/scale)/np.maximum(depth[:,None],1e-6)-optics[sl,:2],depth

        def visible(key):
            xy,depth=screen(key)
            return (depth>0)&np.all(np.abs(xy)<=np.array([.5*aspect,.5]),axis=1)

        face,depth=screen("face")
        facing=np.ones(stop-f,dtype=bool)
        if "look" in pos:
            direct=pos['look'][sl]-skull[sl]
            ray=eyes[sl]/H-skull[sl]
            facing=_dot(direct,ray)>0.
        near=np.zeros(stop-f,dtype=bool)
        parts={}
        for side in "lr":
            for start,endpart in (("forearm","hand"),("hand","tip")):
                x,d1=screen(side+"_"+start)
                y,d2=screen(side+"_"+endpart)
                diff=y-x
                t=np.clip(_dot(face-x,diff)/np.maximum(_dot(diff,diff),1e-10),0.,1.)
                dist=np.linalg.norm(x+t[:,None]*diff-face,axis=1)
                # 補間処理は投影後の線分で求めた比率を使うので、奥行きの逆数を補間します。
                z=d1*d2/np.maximum((1.-t)*d2+t*d1,1.e-8)
                overlap=(dist<.054*ratio/scale/np.maximum(.01,depth))&(z<depth+.03)&facing
                near|=overlap
                if np.any(overlap):
                    parts[side+"_"+start]=_runs(overlap,f)
        masks={
            "face":visible("face")&visible("head"),
            "hands":np.logical_and.reduce([visible(s+"_"+k) for s in "lr" for k in ("hand","tip")]),
            "feet":np.logical_and.reduce([visible(s+"_"+k) for s in "lr" for k in ("heel","ball")]),
        }
        reports.append(dict(mode=mode,frames=[f+1,stop],beats=[a,b],
            scale=round(float(np.max(distance/base)*scale),5),
            visible={key:round(float(v.mean()),5) for key,v in masks.items()},
            clipped={k:_runs(~v,f) for k,v in masks.items() if k=="face" or mode=="full"},
            facing=round(float(facing.mean()),5) if "look" in pos else None,
            near_face_parts=parts,near_face=_runs(near,f)))
    result=dict(eye=eyes,center=centers,shots=reports,lens=LENS,sensor=SENSOR)
    if any("frame_adjust" in q for q in shots):
        result["optics"]=optics
    return result


def check_camera(motion,width=1280,height=720,*,requirements=None,model=None,blender=None,log=None):
    from .motion import validate_motion
    from .refine import motion_id
    track=camera_track(validate_motion(motion),width,height)
    items=[]
    for shot in track["shots"]:
        for part,spans in {**shot["clipped"],"near_face":shot["near_face"]}.items():
            for a,b in spans:
                if part=="near_face" and b-a+1<max(2,round(motion["fps"]*.1)):
                    continue
                items.append(dict(code=part,frames=[a,b],mode=shot["mode"],
                     suggestion=("担当者は near_face_parts にある前腕か指が目元に重なるか映像を確認し、必要に応じて腕の通り道か撮影方向を変えてください。"
                                 if part=="near_face" else "担当者は span を大きくするか、protect を有効にしてください。")))
    items.sort(key=lambda q:q['frames'][0])
    result=dict(schema="astra.camera/1",motion_id=motion_id(motion),width=width,height=height,
                shots=track["shots"],issues=items,
                limits="処理は肘、手首、指先、足裏、顔の代表点を投影します。facing は頭部の正面が撮影側を向く割合です。担当者は視線、髪、衣装の端、実際の遮蔽を動画で確認してください。")
    from .framing import check_required
    return check_required(result,track,motion,requirements,model,blender,log)

def fit_camera(motions, width=720, height=900, *, view="front", margin=.04):
    """処理は複数モデルのポーズを身長比にそろえ、全時刻の手足を収める共通の固定カメラを求めます。"""
    from .motion import validate_motion
    if any(type(v)!=int or not 128<=v<=8192 or v%2 for v in (width,height)):
        raise ValueError("担当者は幅と高さに 128 から 8192 までの偶数を指定してください。")
    if not _within(margin,0,.5):
        raise ValueError("担当者は margin に身長の 0 から 0.5 倍の余白を指定してください。")
    angles={"front":0,"side":90,"back":180,"three":32}
    if view not in angles:
        raise ValueError("担当者は共通の固定カメラに front、three、side、back の一つを指定してください。")
    angle=math.radians(angles[view])
    axis=np.array([math.sin(angle),-math.cos(angle),0.])
    across=np.array([math.cos(angle),math.sin(angle),0.])
    rows=[]
    pads={"head":.142,"face":.079,"pelvis":.115}
    pads.update({side+"_"+part:value for side in "lr" for part,value in (
        ("hand",.075),("tip",.04),("forearm",.06),("heel",.04),("ball",.05),("shin",.035))})
    count=0
    for m in motions:
        validate_motion(m)
        count+=1
        for name,pad in pads.items():
            if name not in m["positions"]:
                continue
            pts=np.asarray(m["positions"][name])/m["rig"]["height"]
            rows.append(np.column_stack([pts@across,pts@axis,pts[:,2],np.full(len(pts),pad)]))
    if not rows:
        raise ValueError("担当者は画角の計算に一つ以上の動作を指定してください。")
    x,d,z,pad=np.vstack(rows).T
    cx=.5*((x+pad).max()+(x-pad).min())
    cz=.5*(max(1.,(z+pad).max())+min(0.,(z-pad).min()))
    center=cx*across
    center[2]=cz
    ratio=LENS/SENSOR
    aspect=width/height
    # 固定カメラは手前から少し見下ろすため、処理は上下の余白を傾きとともに計算し直します。
    distance=1.12*ratio
    for _ in range(8):
        length=math.hypot(distance,.063)
        cos=distance/length
        sin=.063/length
        forward=d*cos+(z-cz)*sin
        vertical=(z-cz)*cos-d*sin
        target=np.maximum((np.abs(x-cx)+pad+margin)/aspect,np.abs(vertical)+pad+margin)
        needed=float(np.max(forward+2*ratio*target))
        if length>=needed:
            break
        distance=needed+.001
    if distance>12*ratio:
        raise ValueError("所定の画角に全身が収まりません。担当者は横幅を広げるか移動の範囲を調整してください。")
    return {"height":float(distance/ratio),"center":center.tolist(),"view":view,
            "aspect":[width,height],"margin":margin,"motions":count}
