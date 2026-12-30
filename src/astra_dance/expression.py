"""表情の生成処理は対象リグで許可した数値のプロパティだけに動作を割り当てます。"""

from __future__ import annotations

import numpy as np

from .tracks import smooth,lowpass,interp


CHANNELS=("blink_l","blink_r","smile","mouth","brow","look_x","look_y",
          "hair_x","hair_y","bangs","tips","hem","hem_lift","ribbon","ribbon_alt","twist","twist_alt")


def _values(a):
    return type(a) in (int,float) and np.isfinite(a)


def validate_expression(spec,end):
    if not isinstance(spec,dict) or not isinstance(spec.get("curves",{}),dict):
        raise ValueError("担当者は expression と curves に項目名と値の組を指定してください。")
    times=spec.get('blink_beats',[])
    if not isinstance(times,list) or any(not _values(t) or not 0<=t<=end for t in times):
        raise ValueError("担当者は blink_beats に曲の範囲内の拍を指定してください。")
    for key,rows in spec.get("curves",{}).items():
        if not isinstance(key,str) or not key or not isinstance(rows,list) or not rows:
            raise ValueError("担当者は curves にチャンネルごとの拍と強さの配列を指定してください。")
        last=-1.
        for row in rows:
            if (not isinstance(row,(list,tuple)) or len(row)!=2 or not all(_values(x) for x in row)
                    or not 0<=row[0]<=end or row[0]<=last or not -1.<=row[1]<=1.):
                raise ValueError(f"担当者は表情 {key} の拍を曲の範囲内の昇順で、強度を -1 から 1 で指定してください。")
            last=row[0]


def _secondary_track(position,fps,scale,tau):
    # 処理は運動の遅れを、時間幅の違う二つの滑らかな軌道の差から近似します。
    x=lowpass(position,.055,fps)/scale
    t=np.arange(len(x),dtype=float)
    late=np.interp(t-tau*fps,t,x)
    settling=np.interp(t-2*tau*fps,t,x)
    response=(late-x)-.66*(settling-late)
    return np.tanh(4.1*lowpass(response,.042,fps))


def expression_tracks(motion):
    links=motion["rig"].get("options",{}).get("channels",{})
    if not links:
        return []
    if not isinstance(links,dict):
        raise ValueError("担当者は channels にチャンネル名とプロパティの対応表を指定してください。")
    plan=motion["plan"]
    spec=plan.get("expression",{})
    score=plan["score"]
    fps=motion["fps"]
    beat=np.asarray(motion["beat"],float)
    t=np.arange(len(beat))/fps
    blinks=spec.get("blink_beats")
    if blinks is None:
        blinks=[]
        last=-1.25
        for p in plan["phrases"]:
            cut=p["end"]-.51
            pos=np.interp(cut,np.arange(len(score["times"])),score["times"])
            if pos-last>2.4 and score["times"][-1]-pos>.45:
                blinks.append(cut)
                last=pos
    blink=np.zeros(len(t))
    for at in blinks:
        mid=round(np.interp(at,np.arange(len(score["times"])),score["times"])*fps)/fps
        blink=np.maximum(blink,smooth((t-mid+.074)/.069)*smooth((mid+.133-t)/.118))
    pos=motion['positions']
    head=np.asarray(pos['head'])
    hip=np.asarray(pos['pelvis'])
    H=motion['rig']['height']
    forward=np.asarray(pos.get("face",head))-head
    hair=_secondary_track(head[:,0],fps,H,.098)
    vertical=_secondary_track(head[:,2],fps,H,.078)
    hem=_secondary_track(hip[:,0],fps,H,.14)
    rise=_secondary_track(hip[:,2],fps,H,.092)
    ids=np.clip(np.searchsorted([p["start"] for p in plan["phrases"]],beat,side="right")-1,0,len(plan["phrases"])-1)
    energy=lowpass(np.asarray([p["energy"] for p in plan["phrases"]])[ids],.21,fps)
    lift=lowpass(np.asarray([p["role"]=="chorus" for p in plan["phrases"]],float)[ids],.24,fps)
    signals={"blink_l":blink,"blink_r":blink,"smile":.10+energy*.20+lift*.24,
             "mouth":.035+.046*energy+.036*np.sin(beat*np.pi*.45),
             "brow":.07+lift*.14+.047*np.sin(beat*.57),
             "look_x":np.clip(-forward[:,0]*12/H,-.48,.48),
             "look_y":np.clip((.053-forward[:,2]/H)*12,-.37,.37),
             "hair_x":hair,"hair_y":vertical,"bangs":hair*.45+vertical*.26,"tips":vertical*.72,
             "hem":hem,"hem_lift":rise,"ribbon":hem*1.16,"twist":.43*hem+.37*rise,
             "ribbon_alt":hair*.54+hem*.29,"twist_alt":.37*hair+.28*rise}
    for name,points in spec.get("curves",{}).items():
        signals[name]=interp(points,beat)
    tracks=[]
    for name,link in links.items():
        if not isinstance(link,dict) or not isinstance(link.get('object'),str) or not isinstance(link.get('property'),str):
            raise ValueError(f"担当者は channels.{name} に object と property を指定してください。")
        if (not _values(link.get('gain',1.)) or not _values(link.get('bias',0.)) or
            not abs(link.get("gain",1.))<=10 or not abs(link.get("bias",0.))<=10):
            raise ValueError(f"担当者は {name} の gain と bias に -10 から 10 の範囲で数値を指定してください。")
        if name not in signals:
            raise ValueError(f"担当者は表情 {name} の曲線を指定するか、{list(CHANNELS)} から選んでください。")
        values=np.clip(signals[name],-1.,1.)*link.get("gain",1.)+link.get("bias",0.)
        tracks.append(dict(object=link["object"],key=link["property"],values=np.round(values,6)))
    return tracks
