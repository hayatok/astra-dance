"""試験担当者は同じ拍、振り付け、骨格を使い、加減速の設定を比較します。"""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from astra_dance.io import read,write
from astra_dance.motion import generate_motion,PACING
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate


def case(rig,style,bpm,pace):
    sc=make_score(bpm,16)
    sc["sections"]=[dict(start=0,end=8,role="verse",name="V",energy=.58),
                    dict(start=8,end=16,role="chorus",name="C",energy=.85)]
    plan=plan_choreography(sc,style=style)
    start=perf_counter()
    m=generate_motion(plan,rig,pace=pace)
    solve=perf_counter()-start
    r=evaluate(m)
    met=r["metrics"]
    ref=r["reference"]["panel"]
    return dict(bpm=bpm,style=style,pace=pace,wall=round(solve,5),
        knee_max=met["max_knee_deg_s"],angular_max=met["max_angular_deg_s"],
        hip_jerk=met["pelvis_jerk_p95"],wrist_jerk=max(met[s+"_hand_jerk_p95"] for s in "lr"),
        jerk_alerts=r["summary"]["counts"].get("jerk",0),hold_alerts=r["summary"]["counts"].get("hold",0),
        hand_path=r['choreography']['hand_travel_legs'],wrist_p75=ref['wrist_p75']['value'],
        contrast=ref['limb_contrast']['value'],pulse_p90=r['timing']['pelvis_extremum']['absolute_p90_beats'],
        errors=r['summary']['errors'])


def main():
    ap=argparse.ArgumentParser(description="試験処理は各リグで 5 様式と 2 テンポを組み合わせます。")
    ap.add_argument("output",type=Path,help="担当者は新しい JSON ファイル名を指定してください。")
    ap.add_argument("rig",nargs='+',type=Path,help="担当者は inspect-rig の出力を順に指定してください。")
    args=ap.parse_args()
    records=[]
    for i,r in enumerate(args.rig):
        rig=read(r)
        for pace in PACING:
            for style in ('kpop','idol','jazz','hiphop','pop'):
                for bpm in (116,154):
                    records.append(dict(model=i,**case(rig,style,bpm,pace)))
    aggregate={}
    for pace in PACING:
        rows=[q for q in records if q["pace"]==pace]
        aggregate[pace]={k:round(float(np.mean([row[k] for row in rows])),5) for k in rows[0]
                           if k not in ("style","pace","model","bpm")}
        print(pace,aggregate[pace])
    write(args.output,dict(average=aggregate,results=records))


if __name__=="__main__":
    main()
