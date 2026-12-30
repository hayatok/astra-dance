"""比較処理は撮影と動作の演出を変え、肩に対する手の相対速度と移動量を調べます。"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from astra_dance.io import read,write
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.refine import refine
from astra_dance.review import decide


def hold_study(score,intent,rig):
    data=deepcopy(intent)
    data["cues"]=[c for c in data["cues"] if c['beat']!=16]
    data["cues"][0].pop('settle',None)
    first=plan_choreography(score,data)
    outcomes=[]
    for h,t in [(.33,17.17),(.49,17.17),(.56,17.28),(.60,17.35)]:
        for strength in (0.,.50,.75,.90,1.):
            d=deepcopy(first)
            for row in d['hands']:
                if row['beat']==16:
                    row.update(hold=h,settle=strength)
                if row['beat']==17.17:
                    row['beat']=t
            m=generate_motion(d,rig,face_space=.41,extra_hem=.04)
            e=evaluate(m)
            mark=next(x for x in e['choreography']['holds'] if x['beat']==16)
            w=np.asarray(m['positions']['r_hand'])
            q=np.linalg.norm(np.diff(w,n=3,axis=0),axis=-1)*30**3
            outcomes.append(dict(hold=h,next_beat=t,settle=strength,held_s=mark['held_s'],
                    speed=mark['relative_wrist_speed_p50'],hip_speed=mark['pelvis_speed_p50'],
                    travel=e['choreography']['hand_travel_legs'],max_jerk=round(float(max(q[245:280])),3),
                    counts=e['summary']['counts']))
    return outcomes


def automatic(sc,intent,rigs):
    cases=[plan_choreography(make_score(122,12),style=s) for s in ['pop','idol','jazz','hiphop','kpop','lyrical']]
    cases.extend([plan_choreography(sc,intent),plan_choreography(sc,style='idol')])
    records=[]
    for k,rig in enumerate(rigs):
        for i,p in enumerate(cases):
            m=generate_motion(p,rig)
            before=evaluate(m)
            if not before['issues']:
                records.append(dict(model=k,case=i,before={},attempted=False))
                continue
            after=evaluate(refine(m,report=before))
            diff=decide(before,after)
            records.append(dict(model=k,case=i,before=before['summary']['counts'],
                    attempted=True,after=after['summary']['counts'],accepted=diff['accepted'],
                    travel=round(after['choreography']['hand_travel_legs']/before['choreography']['hand_travel_legs'],5),
                    max_rate=round(after['metrics']['max_angular_deg_s']/before['metrics']['max_angular_deg_s'],5)))
    return records


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,help="担当者は集計結果の保存先を指定します。")
    parser.add_argument("rig",type=Path,nargs="+",help="担当者は最後に保持時間を検証するリグを指定します。")
    args=parser.parse_args()
    dest=Path(__file__).parents[1]/"examples"/"reply"
    score,intent=[read(dest/f"{k}.json") for k in ("score","intent")]
    rigs=[read(path) for path in args.rig]
    write(args.out,dict(hold=hold_study(score,intent,rigs[-1]),refine=automatic(score,intent,rigs)))
