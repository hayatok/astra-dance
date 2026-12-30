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
        def screen(key):
            d=pos[key][sl]-center
            depth=distance-_dot(d,along)
            xy=np.column_stack([_dot(d,right),_dot(d,up)])
            return xy*ratio/np.maximum(depth[:,None],1e-6),depth

        def visible(key):
            xy,depth=screen(key)
            return (depth>0)&np.all(np.abs(xy)<=np.array([.5*aspect,.5]),axis=1)

        face,depth=screen("face")
        near=np.zeros(stop-f,dtype=bool)
        for side in "lr":
            wrist,d1=screen(side+"_hand")
            tip,d2=screen(side+"_tip")
            diff=tip-wrist
            t=np.clip(_dot(face-wrist,diff)/np.maximum(_dot(diff,diff),1e-10),0.,1.)
            dist=np.linalg.norm(wrist+t[:,None]*diff-face,axis=1)
            near|=(dist<.054*ratio/np.maximum(.01,depth))&(d1+(d2-d1)*t<depth+.03)
        masks={
            "face":visible("face")&visible("head"),
            "hands":np.logical_and.reduce([visible(s+"_"+k) for s in "lr" for k in ("hand","tip")]),
            "feet":np.logical_and.reduce([visible(s+"_"+k) for s in "lr" for k in ("heel","ball")]),
        }
        reports.append(dict(mode=mode,frames=[f+1,stop],beats=[a,b],
            scale=round(float(np.max(distance/base)),5),
            visible={key:round(float(v.mean()),5) for key,v in masks.items()},
            clipped={k:_runs(~v,f) for k,v in masks.items() if k=="face" or mode=="full"},
            near_face=_runs(near,f)))
    return dict(eye=eyes,center=centers,shots=reports,lens=LENS,sensor=SENSOR)


def check_camera(motion,width=1280,height=720):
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
                     suggestion=("担当者は指が目元に重なるか映像を確認し、必要に応じてカメラの方位角を変えてください。"
                                 if part=="near_face" else "担当者は span を大きくするか、protect を有効にしてください。")))
    items.sort(key=lambda q:q['frames'][0])
    return dict(schema="astra.camera/1",motion_id=motion_id(motion),width=width,height=height,
                shots=track["shots"],issues=items,
                limits="処理は手首、指先、足裏、顔の代表点を投影します。担当者は髪、衣装の端、実際の遮蔽と見せたい動作を動画で確認してください。")
