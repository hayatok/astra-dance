"""検査処理は局所回転から位置を再計算し、修正対象と再確認の手順を返します。"""

from __future__ import annotations

from collections import Counter
import numpy as np

from .assessment import derivative, project_practice, speeds_and_recurrence, timing
from .diagram import support_geometry
from .kinematics import norm, dot
from .motion import refresh, validate_motion
from .reference import qt, runs
from .rig import Skeleton


# 開発者は数値誤差の検出と目視確認の優先順位付けで別のしきい値を使います。
DEFAULTS={"slide":.004,"underground":.004,"float":.006,"target":.012,
          "support":.29,"hand":.105,"angular":780.,"jerk":2200.,
          "face":.051,"overlap":.032,"limit":.15,"cache":.0001,
          "hold":.09,"loop":.08,"low_variation":.07,"collision":0.}
GUIDE={
  "slide":("接地予定の間に靴底の基準点が移動しました。","担当者は接地を優先して脚を再計算し、腰の移動量と足の角度を確認してください。","pelvis,shin,foot","担当者は同じ接地区間の最大変位と正面、側面の動画を比較してください。"),
  "underground":("靴底の基準点が床より低くなりました。","担当者は floor の値と足首の回転を確認し、脚を再計算してください。","foot,shin,pelvis","担当者は靴の実頂点の最低位置も調べてください。"),
  "float":("接地予定の靴底が床から離れました。","担当者は床の設定と脚の届く範囲を確認し、接地点を再計算してください。","thigh,shin,foot","担当者は側面から、かかとと前足部の位置を調べてください。"),
  "target":("足首が接地予定位置に届きませんでした。","担当者は足の間隔と腰の位置を調整し、脚を再計算してください。","pelvis,thigh,shin","担当者は足の目標誤差と支持側の膝が急に伸びないかを確認してください。"),
  "support":("骨盤の投影点が接地予定の足から離れました。","担当者は踏み出す前の体重移動を早めるか、移動距離を分割してください。","pelvis,spine,legs","担当者は正面と側面で踏み出す勢いと体幹の傾きを確認してください。"),
  "hand":("肩や肘の制限により手が着点から離れた可能性があります。","担当者は腕の届く範囲と肘の開きを確認し、手の軌道を修正してください。","collar,upper_arm,forearm,hand","担当者は手と顔の位置関係および元の演出意図を確認してください。"),
  "angular":("関節が短時間に大きく回転しました。","担当者は前後の着点の間隔を広げ、曲げ方向の反転と回転の上限を調べてください。","parent,children","担当者は半速の動画と最大角速度を比較してください。"),
  "jerk":("位置の加速度が急に変わりました。","担当者は動作を切り替える時刻と接続の速度を確認してください。","chain","担当者は前後の軌跡と同じ再生速度での動画を比べてください。"),
  "face":("正面投影で手が顔の中心に近づきました。","担当者は意図した演出かを判断し、必要に応じて左右の手の間隔かカメラの角度を変えてください。","hand,forearm,head","担当者は本番のカメラで目と口の見え方を確認してください。"),
  "overlap":("両手の中心が空間内で接近しました。","担当者は手を合わせる意図を確認し、必要に応じて着点の左右差か奥行きを広げてください。","hand,forearm","担当者は斜めから指先の重なりを確認してください。"),
  "limit":("局所回転がリグの角度制約にかかりました。","担当者は対象関節の制約を維持して目標位置を変更してください。","chain","担当者は補正角と手足の到達位置を比較してください。"),
  "cache":("記録した位置が局所回転から再計算した位置と異なります。","担当者は局所回転を確認してから位置を再計算してください。","chain","担当者は動作を再評価し、Blender の関節位置を比較してください。"),
  "hold":("指定した保持中に手が落ち着く時間が短くなりました。","担当者は次の着点を遅らせるか、保持の開始前に減速させてください。","hand,spine","担当者は等速で決め姿勢を認識できるかを確認してください。"),
  "loop":("終端と先頭の関節位置が離れています。","担当者は開始姿勢へ移る動作と支持脚の受け渡しを設計してください。","body","担当者は連続で複数回再生し、境界での位置と速度を確認してください。"),
  "low_variation":("このフレーズでは手の速さの変化が小さくなりました。","担当者は意図した静止かを判断し、必要に応じてアクセントの前後に間を設けてください。","hand,spine","担当者は同じ区間の速度分布と動画を比較してください。"),
  "collision":("指定した二組のメッシュの面が交差しました。","担当者は干渉する部位を確認し、手の経路や衣装との間隔を調整してください。","hand,cloth","担当者は同じメッシュと同じフレームで面の交差を再検査してください。")
}


def events(mask,minimum=1,join=0):
    united=[]
    for a,b in runs(mask):
        if united and a-united[-1][1]<=join:
            united[-1]=(united[-1][0],b)
        else:
            united.append((a,b))
    return [(int(a),int(b)) for a,b in united if b-a>=minimum]


def _slide(pts,mask):
    # 処理は各接地区間の最初の位置からの変位を測り、ゆっくりしたずれも含めます。
    slip=np.zeros(len(mask))
    for a,b in runs(mask):
        slip[a:b]=np.max(norm(pts[a:b]-pts[a]),axis=1)
    return slip


def _angular(q,fps):
    q=np.asarray(q,float)
    q=q/norm(q)[:,None]
    r=np.degrees(2*np.arccos(np.clip(abs(dot(q[1:],q[:-1])),0.,1.)))
    return np.r_[0.,r]*fps


def _to_segment(p,a,b):
    d=b-a
    w=np.clip(dot(p-a,d)/np.maximum(1e-10,dot(d,d)),0.,1.)
    return norm(p-(a+d*w[:,None]))


def evaluate(motion,*,thresholds=None,loop=False,audit=None):
    from .refine import motion_id
    validate_motion(motion)
    sk=Skeleton(motion["rig"])
    fps=motion["fps"]
    n=motion["frames"]
    m=refresh(motion)
    p=m["positions"]
    beats=np.asarray(m["beat"])
    meter=m["plan"]["score"]["meter"]
    planted={s:np.asarray(m["contact"][s],bool) for s in 'lr'}
    h=sk.height
    L=sk.leg
    us=sk.rig.get("unit_scale",1.)
    limits=DEFAULTS.copy()
    if thresholds:
        for k,v in thresholds.items():
            if k not in limits or not isinstance(v,(int,float)) or not np.isfinite(v) or v<0:
                raise ValueError(f"担当者は検査基準 {k} に既知の項目と 0 以上のしきい値を指定してください。")
            limits[k]=v
    issues=[]
    def emit(code,part,a,b,value,unit,*,level="review",peak=None,threshold=None):
        a=int(a)
        b=int(b)
        text,fix,affected,check=GUIDE[code]
        first=float(beats[a])
        last=float(beats[b-1])
        issues.append(dict(code=code,level=level,part=part,frames=[a+1,b],
              peak_frame=int(a if peak is None else peak)+1,
              beats=[round(first,4),round(last,4)],bars=[int(first//meter)+1,int(last//meter)+1],
              value=round(float(value),7),threshold=round(float(limits[code] if threshold is None else threshold),7),
              unit=unit,cause=text,suggestion=fix,affected=affected.split(','),verify=check))
    def scan(code,part,data,unit,*,minimum=1,join=0,level="review",less=False):
        mask=data<limits[code] if less else data>limits[code]
        for a,b in events(mask,minimum,join):
            idx=a+(np.argmin(data[a:b]) if less else np.argmax(data[a:b]))
            emit(code,part,a,b,data[idx],unit,peak=idx,level=level)
    metrics={}
    if "positions" in motion:
        discrepancies=np.max([norm(np.subtract(p[k],xyz)) for k,xyz in motion["positions"].items() if k in p],axis=0)
        scan("cache","body",discrepancies/L,"leg",level="error")
    for bone,record in m["constraints"].items():
        gap=record["max_correction_deg"]
        if gap>limits["limit"]:
            i=record["frame"]
            emit("limit",bone,i-1,i,gap,"deg",level="error")
    for s in "lr":
        mask=planted[s]
        shoe=np.stack([p[s+"_ball"],p[s+"_heel"]],axis=1)
        slip=_slide(shoe,mask)
        low=np.maximum(0.,-shoe[:,:,2].min(axis=1))
        high=mask*np.maximum(0.,shoe[:,:,2].max(axis=1))
        foot=mask*norm(p[s+"_foot"]-m["targets"][s+"_foot"])
        for code,series in [("slide",slip),("underground",low),("float",high),("target",foot)]:
            scan(code,s+"_foot",series/L,"leg",level="error")
            metrics[s+"_"+code+"_mm"]=float(series.max()*us*1000)
        err=norm(p[s+"_hand"]-m["targets"][s+"_hand"])
        scan("hand",s+"_hand",err/L,"leg",minimum=max(1,round(.065*fps)))
        metrics[s+"_hand_goal_mm"]=float(err.max()*us*1000)
        face=_to_segment(p["face"][:,[0,2]],p[s+"_hand"][:,[0,2]],p[s+"_tip"][:,[0,2]])
        behind=np.minimum(p[s+"_hand"][:,1],p[s+"_tip"][:,1])>p["face"][:,1]+.065*h
        face[behind]=h
        metrics[s+"_face_near_fraction"]=float(np.mean(face/h<limits["face"]))
        scan("face",s+"_hand",face/h,"height",minimum=max(2,round(fps*.11)),less=True)
    palmd=norm((p["l_hand"]+p["l_tip"]-p["r_hand"]-p["r_tip"])*.5)
    scan("overlap","hands",palmd/h,"height",minimum=max(1,round(.08*fps)),less=True)
    _,_,balance,measured_leg=support_geometry(p,planted)
    gap=balance/measured_leg
    scan("support","pelvis",gap,"leg",minimum=max(2,round(.083*fps)))
    metrics.update(support_gap_p50_legs=qt(gap),support_gap_p90_legs=qt(gap,.9),
                   support_gap_max_legs=qt(gap,1.),airborne_fraction=float(np.mean(~(planted["l"]|planted["r"]))))
    spike=[]
    for bone,q in m["rotations"].items():
        v=_angular(q,fps)
        spike.append((float(np.max(v)),bone))
        scan("angular",bone,v,"deg/s",join=max(1,round(.05*fps)))
    metrics["max_angular_deg_s"]=max(spike)[0]
    metrics["max_knee_deg_s"]=max([np.max(_angular(m["rotations"][sk.roles[s+"_shin"]],fps)) for s in 'lr'])
    for part in ("pelvis","l_hand","r_hand","l_foot","r_foot"):
        for order,metric in enumerate(("speed","acceleration","jerk"),start=1):
            v=derivative(p[part]/L,fps,order)
            metrics[part+"_"+metric+"_p95"]=qt(v,.95)
            if order==3:
                scan("jerk",part,v,"leg/s^3",join=max(1,round(.07*fps)))
    structure=speeds_and_recurrence(m,p,L)
    pulse=timing(m,p,L)
    for mark in structure["holds"]:
        if mark["planned_s"]>=.16 and mark["held_s"]<limits["hold"]:
            i,j=mark["frames"]
            emit("hold","hands",i-1,j,mark["held_s"],"s")
    for ph in structure["phrases"]:
        gap=ph["hand_speed_p90"]-ph["hand_speed_p25"]
        if gap<limits["low_variation"] and ph["end"]-ph["start"]>=4:
            i,j=ph["frames"]
            emit("low_variation","hands",i-1,j,gap,"leg/s")
    if loop:
        gaps={name:float(norm(x[0]-x[-1])/L) for name,x in p.items()}
        key=max(gaps,key=gaps.get)
        metrics["loop_max_legs"]=gaps[key]
        if gaps[key]>limits['loop']:
            emit("loop",key,n-1,n,gaps[key],"leg")
    if audit is not None:
        if audit.get("plan_id",motion["plan_id"])!=motion["plan_id"] or audit.get("motion_id",motion_id(motion))!=motion_id(motion):
            raise ValueError("検査結果の計画が異なります。担当者は対象動作に対して audit-mesh を実行してください。")
        data=audit.get("mesh",audit)
        for hit in data["intersections"]:
            flag=np.zeros(n,dtype=bool)
            for f in hit["frames"]:
                if type(f)!=int or not 1<=f<=n:
                    raise ValueError("メッシュ検査のフレームが対象外です。担当者は同じ動作を選択してください。")
                flag[f-1]=True
            for a,b in events(flag):
                emit("collision","/".join(hit["pair"]),a,b,b-a,"frames")
        metrics["mesh_tested_frames"]=int(data["samples"])
    issues.sort(key=lambda d:(d["level"]!="error",d["frames"][0],d["code"],d["part"]))
    counts=dict(Counter(i["code"] for i in issues))
    metrics={k:(round(float(v),7) if v is not None else None) for k,v in metrics.items()}
    return dict(schema="astra.report/1",plan_id=m['plan_id'],rig_id=sk.rig["signature"],motion_id=motion_id(motion),
       fps=fps,frames=n,summary=dict(errors=sum(e["level"]=="error" for e in issues),
         reviews=sum(e["level"]=="review" for e in issues),counts=counts),
       metrics=metrics,choreography=structure,timing=pulse,reference=project_practice(p,fps),
       thresholds=limits,issues=issues,units=dict(mm="評価処理はシーンの単位倍率をメートル換算の係数として使用します。",
       leg=L,height=h,unit_scale=us),
       limits="評価処理は接地の予定と靴底の二点を使います。骨盤の位置は質量中心ではありません。担当者はカメラとモデル本体で動作を確認してください。")


def diagnose(report,*,code=None,level=None,frames=None,limit=6):
    if report.get("schema")!="astra.report/1" or type(limit)!=int or limit<0:
        raise ValueError("担当者は evaluate の結果と 0 以上の表示件数を指定してください。")
    a,b=frames or (1,report["frames"])
    selected=[x for x in report["issues"] if (not code or code==x["code"])
            and (not level or level==x["level"]) and x['frames'][1]>=a and x['frames'][0]<=b]
    return dict(total=len(selected),remaining=max(0,len(selected)-limit),items=selected[:limit])


def compare(before,after):
    a=evaluate(before) if before.get("schema")=="astra.motion/1" else before
    b=evaluate(after) if after.get("schema")=="astra.motion/1" else after
    if a.get("schema")!="astra.report/1" or b.get("schema")!="astra.report/1":
        raise ValueError("担当者は比較する二つの動作または検査結果を指定してください。")
    change={}
    for k in a["metrics"].keys()&b["metrics"].keys():
        x,y=a["metrics"][k],b["metrics"][k]
        if x!=y:
            change[k]={"before":x,"after":y,"delta":None if x is None or y is None else round(y-x,7)}
    for k in ("hand_travel_legs","held_s","unique_motifs"):
        x,y=a["choreography"][k],b["choreography"][k]
        change[k]={"before":x,"after":y,"delta":round(y-x,7)}
    return dict(schema="astra.comparison/1",same_plan=a["plan_id"]==b["plan_id"],
                same_rig=a["rig_id"]==b["rig_id"],same_thresholds=a["thresholds"]==b["thresholds"],
                same_sampling=(a["fps"],a["frames"])==(b["fps"],b["frames"]),
                before=a["summary"],after=b["summary"],change=dict(sorted(change.items())))
