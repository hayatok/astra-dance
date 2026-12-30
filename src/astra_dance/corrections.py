"""処理は生成時の角度補正と、保存済みの回転に必要な角度補正を区別します。"""

from __future__ import annotations

import numpy as np


def record(values):
    values=np.round(np.asarray(values,dtype=float),3)
    ix=np.flatnonzero(values>0.)
    if not len(ix):
        return None
    return dict(max_correction_deg=float(values.max()),frame=int(values.argmax())+1,
                samples=[[int(i)+1,float(values[i])] for i in ix])


def track(info,count):
    data=np.zeros(count)
    if info is None:
        return data
    issue="処理は角度補正のフレームか大きさを読み取れません。担当者は計画から動作を生成し直してください。"
    if not isinstance(info,dict):
        raise ValueError(issue)
    peak=info.get("frame")
    gap=info.get("max_correction_deg")
    samples=info.get("samples",[[peak,gap]])
    if not isinstance(samples,list) or not 1<=len(samples)<=count:
        raise ValueError(issue)
    previous=0
    for row in samples:
        if not isinstance(row,list) or len(row)!=2:
            raise ValueError(issue)
        frame,angle=row
        if type(frame)!=int or not previous<frame<=count:
            raise ValueError(issue)
        if type(angle) not in (int,float) or not 0<=angle<=180:
            raise ValueError(issue)
        data[frame-1]=angle
        previous=frame
    if (type(peak)!=int or not 1<=peak<=count or type(gap) not in (float,int)
        or data[peak-1]!=gap or gap!=data.max()):
        raise ValueError(issue)
    return data


def combine(primary,extra,count):
    result=dict(primary)
    for name,info in extra.items():
        prev=track(primary.get(name),count)
        other=track(info,count)
        merged=record(np.maximum(prev,other))
        if merged is not None:
            result[name]=merged
    return result


def replace(history,joints,weight,other=None):
    """処理は編集した骨の時間帯に限って補正の記録を置き換えます。"""
    n=len(weight)
    other=other or {}
    output=dict(history)
    for name in set(joints)&(history.keys()|other.keys()):
        prior=track(history.get(name),n)
        after=track(other.get(name),n)
        # 境界で新旧の回転を混ぜたフレームは、保守的に両者の大きい方を残します。
        result=record(np.where(weight>=1.-1e-7,after,np.where(weight>0,np.maximum(after,prior),prior)))
        if result is None:
            output.pop(name,None)
        else:
            output[name]=result
    return output
