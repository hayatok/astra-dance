"""設計処理は、腕の動きと独立して胸郭、顔、骨盤のアクセントを組み立てます。"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


ISOLATIONS={"rib_side":(-19,19),"rib_front":(-21,21),"l_shrug":(-14,20),"r_shrug":(-14,20),
            "l_protract":(-23,21),"r_protract":(-23,21),"knee_plane":(0.,1.),
            "l_swivel":(-60.,60.),"r_swivel":(-60.,60.),"hinge":(-20.,50.)}
BOUNDS={"lean":(-29,29),"pitch":(-25,36),"turn":(-52,52),"gaze":(-55,55),"drop":(-.08,.55),
        "shift":(-.23,.23),"nod":(-20,26),"roll":(-28,28),"accent":(0.,1.),
        "heading":(-2880,2880),"push":(-.22,.22),"pulse":(0.,1.),
        "bank":(-18,18),"pelvis":(-38,38),**ISOLATIONS}

# 各行は拍、横への傾き、前屈、胸の向き、腰の沈み、腰の横移動、顔の向き、強調の度合いを表します。
SHAPES={
"quiet":[(0,2,1,1,0,0,1,.1),(1.8,-5,2,-9,.015,.045,-12,.25),(3.21,3,-2,5,0,-.02,6,.05)],
"flow":[(0,8,-3,11,0,-.05,8,.12),(1.15,-2,6,3,.04,.02,3,.22),
        (2,-10,-2,-13,.0,.06,-10,.28),(3.18,5,4,-4,.028,-.025,1,.12)],
"drive":[(0,-11,4,10,.015,.045,-10,.55),(.83,6,7,-8,.075,-.04,2,.7),
         (1.42,10,-5,-16,.023,-.08,12,.21),(2.10,-6,6,13,.078,.045,-5,.69),
         (3.1,-11,-1,18,0,.06,-12,.21),(3.6,4,8,-4,.043,-.035,1,.08)],
"break":[(0,9,7,11,.03,-.065,8,.94),(.45,7,4,9,.018,-.04,4,.18),
         (1.,-6,2,-10,.05,.05,-11,.61),(1.69,-14,11,-18,.155,.075,-10,.55),
         (2.35,2,-6,5,.066,.01,-3,.04),(2.99,12,3,15,.016,-.08,7,.93),
         (3.49,-3,5,2,.032,.03,3,.15)],
"lift":[(0,-9,-4,-11,-.007,.046,2,.38),(.76,-2,6,6,.04,0.,-9,.37),
        (1.86,11,1,11,0,-.067,5,.65),(2.55,5,-1,4,.01,-.032,-6,.23),
        (3.33,-8,8,-14,.072,.055,4,.32)],
"release":[(0,10,0,15,.01,-.057,13,.47),(1.4,13,2,-9,.062,-.06,3,.06),
           (2.48,-8,-5,-7,0,.06,-14,.26),(3.51,-4,3,8,.03,.02,6,.07)],
"rest":[(0,1,3,-3,.018,.02,-9,.12),(1.85,5,-3,8,0,-.025,5,.08),(3.2,-4,1,-3,.02,.03,3,.22)],
"close":[(0,9,1,10,.01,-.035,11,.36),(1.2,-7,5,-9,.052,.048,-4,.54),
         (2.27,6,-3,11,.0,-.015,1,.44),(3.56,6,-2,10,.0,-.012,0,.0)]}


def design(phrases):
    body=[]
    for pi,p in enumerate(phrases):
        for i,t in enumerate(range(p["start"],p["end"],4)):
            first=i%2==0
            style=p["style"]
            kind={"intro":"quiet","outro":"rest" if t+4<p["end"] else "close",
                  "bridge":"release","verse":"flow" if first else "lift",
                  "break":"break" if p["energy"]>.35 else "rest",
                  "build":"drive" if first else "lift","chorus":"lift" if first else "drive"}[p['role']]
            if style in ("hiphop","kpop") and p["role"] in ("verse","build","chorus"):
                kind=("drive" if first else "break") if p['role']!="build" else ("flow" if first else "drive")
            elif style in ("lyrical","jazz") and p["role"] in ("verse","bridge","chorus"):
                kind="flow" if first else "release"
            elif style=="idol" and p['role']=="verse":
                kind="flow" if first else "quiet"
            sign=(1 if p["lead"]=="l" else -1)*(1 if first else -1)
            gain=(.42+.66*p["energy"])*{"hiphop":1.12,"kpop":1.04,"idol":.93,"lyrical":.96}.get(style,1.)
            if p['role']=='break' and p['energy']<=.25:
                gain*=.36
            for b,lean,pitch,yaw,drop,x,gaze,accent in SHAPES[kind]:
                if t+b>=p["end"]:
                    continue
                body.append(dict(beat=round(t+b,4),lean=round(lean*gain*sign,3),pitch=round(pitch*gain,3),
                                 turn=round(yaw*gain*sign,3),drop=round(drop*gain,5),shift=round(x*sign*gain,5),
                                 gaze=round(gaze*sign*gain,3),roll=round(lean*sign*gain*.27,3),
                                 nod=round(gain*(pitch*.37-accent*3.2),3),accent=round(min(1,accent*gain),4)))
    return body


def sample(plan,beat,fps):
    points=plan.get("body",[])
    values={}
    for key in BOUNDS:
        data=[(item["beat"],item[key]) for item in points if key in item]
        if data and key in ISOLATIONS:
            # 処理は各部位の指示がないフレーズで、前のポーズが続かないように中立の姿勢を補います。
            requested=np.array([t for t,_ in data])
            for phrase in plan.get("phrases",[]):
                a,b=phrase["start"],phrase["end"]
                if np.searchsorted(requested,a)==np.searchsorted(requested,b):
                    data.extend(((a,0.),(b-.5,0.)))
            data.sort()
        if len(data)<=1:
            values[key]=np.full(len(beat),data[0][1] if data else float(key=="pulse"),dtype=float)
            continue
        x,y=map(np.asarray,zip(*data))
        # 開発者は強調動作の開始を着点の少し前に、頭の傾きの終了を少し後になるように設定しました。
        offset={"gaze":.108,"turn":.061,"shift":.095,"lean":.034,"roll":-.054,"nod":-.045}.get(key,0.)
        sample=PchipInterpolator(x,y)(np.clip(beat+offset,x[0],x[-1]))
        values[key]=gaussian_filter1d(sample,max(.49,.056*fps),mode="nearest")
    return values
