"""検査処理は局所回転から位置を再計算し、修正対象と再確認の手順を返します。"""

from __future__ import annotations

from collections import Counter
import numpy as np

from .assessment import derivative, project_practice, speeds_and_recurrence, timing
from .diagram import support_geometry
from . import corrections, screening
from .kinematics import norm, dot, reconstruct
from .sole_fit import predict_contacts
from .motion import refresh, validate_motion
from .reference import qt, runs
from .rig import Skeleton


# 開発者は数値誤差の検出と目視確認の優先順位付けで別のしきい値を使います。
DEFAULTS={"slide":.004,"underground":.004,"float":.006,"target":.012,
          "support":.29,"hand":.105,"angular":780.,"jerk":2200.,
          "face":.051,"overlap":.032,"limit":.15,"limited":.15,"cache":.0001,
          "hold":.09,"loop":.08,"low_variation":.07,"collision":0.,
          "knee_height":.004,"knee_slide":.004,**screening.LIMITS}
GUIDE={
  **screening.GUIDE,
  "other_shape_input":("別の物体にある同名の値が形状を制御しています。","担当者は shape_conflicts の候補と制御式を調べ、必要に応じて options.channels の object を直してください。","face","担当者は表情が強いフレームで、目と口が指示どおりに変形するかを確認してください。"),
  "knee_height":("膝の回転中心が目標の高さから外れました。","担当者は膝を下げる側のつま先の位置と足首の制約を確認し、歩幅と腰の向きを調整してください。","shin,thigh,pelvis","担当者は膝の回転中心と脚の表面を区別し、床に近い頂点と指定した高さを側面で比較してください。"),
  "knee_slide":("片膝を保つ間に膝の回転中心が水平方向へ動きました。","担当者はかかと上げの時間と腰の向きを調べ、膝を保つ間の脚の回転補正を減らしてください。","foot,shin,thigh,pelvis","担当者は膝の最初の位置からの最大変位と、脚の表面の動きを比べてください。"),
  "limited":("生成処理または編集処理が指定角度をリグの制限内に戻しました。","担当者は到達位置にずれがある場合、足先や掌の向きと目標への距離を調整してください。","chain","担当者は再生成後に補正量と着地点を比べ、出力に残る制約違反 limit を別に確認してください。"),
  "sole_floor":("足裏の候補頂点が指定した床より低くなりました。","担当者は靴の最低点と床の位置を確認し、すねが靴底に与える影響を調べてください。","foot,shin","担当者は同じ時刻で実際の最低点と足首の基準点の両方を比較してください。"),
  "sole_gap":("接地予定の足裏の候補頂点が床より高くなりました。","担当者は靴の選択範囲と膝の伸びを側面から確認してください。","foot,shin","担当者は靴の全体と床を同じ画角で拡大し、つま先まで確認してください。"),
  "sole_drift":("靴底の複数の頂点が接地開始時から水平方向へ移動しました。","担当者は足の回転と足首の位置を確認し、靴の伸縮によるずれと区別してください。","foot,shin,pelvis","担当者は靴底の移動の中央値と周囲の頂点の動きを比較してください。"),
  "sole_shape":("足裏の頂点が異なる方向や距離へ動きました。回転や靴の変形が考えられます。","担当者はすねと足首の骨が靴底に与える影響を確認してください。","foot,shin,toe","担当者は足裏の共通の移動分を除いた後の変位と、実際のつま先やかかとを比較してください。"),
  "sole_uncertain":("処理は足裏の頂点を十分な確度で選べませんでした。","担当者は audit-mesh の tracked_soles にある理由を確認し、独立した靴には soles で物体名を指定できます。","foot","担当者は基準姿勢と接地中の靴の底を拡大して確認してください。"),
  "slide":("接地予定の間に靴底の基準点が移動しました。","担当者は接地を優先して脚を再計算し、腰の移動量と足の角度を確認してください。","pelvis,shin,foot","担当者は同じ接地区間の最大変位と正面、側面の動画を比較してください。"),
  "underground":("靴底の基準点が床より低くなりました。","担当者は floor の値と足首の回転を確認し、脚を再計算してください。","foot,shin,pelvis","担当者は靴の実頂点の最低位置も調べてください。"),
  "float":("接地予定の靴底が床から離れました。","担当者は床の設定と脚の届く範囲を確認し、接地点を再計算してください。","thigh,shin,foot","担当者は側面から、かかとと前足部の位置を調べてください。"),
  "target":("足首が接地予定位置に届きませんでした。","担当者は足の間隔と腰の位置を調整し、脚を再計算してください。","pelvis,thigh,shin","担当者は足の目標誤差と支持側の膝が急に伸びないかを確認してください。"),
  "support":("骨盤の投影点が接地予定の足から離れました。","担当者は踏み出す前の体重移動を早めるか、移動距離を分割してください。","pelvis,spine,legs","担当者は正面と側面で踏み出す勢いと体幹の傾きを確認してください。"),
  "hand":("肩や肘の制限により手が着点から離れた可能性があります。","担当者は腕の届く範囲と肘の開きを確認し、手の軌道を修正してください。","collar,upper_arm,forearm,hand","担当者は手と顔の位置関係および元の演出意図を確認してください。"),
  "angular":("関節が短時間に大きく回転しました。","担当者は前後の着点の間隔を広げ、曲げ方向の反転と回転の上限を調べてください。","parent,children","担当者は半速の動画と最大角速度を比較してください。"),
  "jerk":("位置の加速度が急に変わりました。","担当者は動作を切り替える時刻と接続の速度を確認してください。","chain","担当者は前後の軌跡と同じ再生速度での動画を比べてください。"),
  "face":("正面投影で手か前腕が顔の中心に近づきました。","担当者は意図した演出かを判断し、必要に応じて腕を上げる経路か撮影方向を変えてください。","hand,forearm,head","担当者は本番のカメラで目と口の見え方を確認してください。"),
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


def _face_clearance(p,a,b,h):
    d=(b-a)[:,[0,2]]
    v=(p["face"]-a)[:,[0,2]]
    w=np.clip(dot(v,d)/np.maximum(1e-10,dot(d,d)),0.,1.)
    gap=norm(v-d*w[:,None])/h
    behind=a[:,1]+(b[:,1]-a[:,1])*w>p["face"][:,1]+.03*h
    back=p["look"][:,1]>=p["head"][:,1]
    return np.where(behind|back,1.,gap)


def _surface(data,planted,L,us,limits,metrics,emit):
    # 処理は直接指定した靴の最低点を優先し、自動追跡から水平変位を追加します。
    for s in "lr":
        direct=data.get("soles",{}).get(s,{})
        auto=data.get("tracked_soles",{}).get(s,{})
        n=len(planted[s])
        if auto and auto.get("confidence") in ("none","low"):
            emit("sole_uncertain",s+"_foot",0,n,0 if auto["confidence"]=="none" else 1,"confidence",threshold=2)
        if not auto and not direct:
            continue
        def examine(rows,field,code,measure,threshold,*,n=n,s=s):
            values=np.full(n,np.nan)
            for entry in rows:
                frame=entry["frame"]
                if type(frame)!=int or not 1<=frame<=n:
                    raise ValueError("担当者は足裏の測定値に対象動作のフレーム番号を指定してください。")
                if field in entry:
                    value=entry[field]
                    if type(value) not in (int,float) or not np.isfinite(value):
                        raise ValueError("検査処理は足裏の測定値を読めません。担当者は audit-mesh を再実行してください。")
                    values[frame-1]=measure(value,planted[s][frame-1])
            peak=np.nanmax(values) if np.isfinite(values).any() else None
            metrics[f"{s}_{code}_mm"]=None if peak is None else peak*us*1000
            for a,b in events(values>threshold*L):
                k=a+int(np.argmax(values[a:b]))
                emit(code,s+"_foot",a,b,values[k]*us*1000,"mm",threshold=threshold*L*us*1000,peak=k)
        rows=direct.get("trace") or auto.get("trace",[])
        examine(rows,"height","sole_floor",lambda v,contact:max(0.,-v),limits["underground"])
        examine(rows,"height","sole_gap",lambda v,contact:max(0.,v) if contact else np.nan,limits["float"])
        for field,code in [("drift","sole_drift"),("residual_p90","sole_shape")]:
            examine(auto.get("trace",[]),field,code,lambda v,contact:v if contact else np.nan,limits["slide"])
        diff=auto.get("max_horizontal_drift")
        metrics[s+"_sole_vertex_max_mm"]=None if diff is None else diff*us*1000


def reuse_audit(motion, original, audit, *, model_id=None):
    """処理はカットの編集だけで身体、衣装と表情の入力が変わらない場合に限り、面の検査を引き継ぎます。"""
    from .coverage import mesh_input_id
    from .refine import motion_id
    validate_motion(original)
    if (not isinstance(audit,dict) or not audit.get("model_id") or not audit.get("mesh")
            or audit.get("motion_id")!=motion_id(original) or audit.get("plan_id")!=original["plan_id"]
            or model_id and model_id!=audit["model_id"]):
        raise ValueError("担当者は検査に使った同じモデル、元の動作と audit-mesh の出力を指定してください。")

    digest=mesh_input_id(original)
    _check_appearance(original,audit)
    if digest!=mesh_input_id(motion):
        raise ValueError("カット以外にも変更があります。担当者は新しい動作で audit-mesh を実行してください。")
    source=dict(motion_id=audit["motion_id"],plan_id=audit["plan_id"],model_id=audit["model_id"],
                inputs=digest,method="same_body_except_shots")
    return dict(audit,plan_id=motion["plan_id"],motion_id=motion_id(motion),reused_from=source)


def _material_review(issue, groups):
    """処理は元の指摘を分割せず、表面、不明、未分類の交差を含む時刻を選びます。"""
    first,last=issue["frames"]
    frames=range(first,last+1)
    if groups is None:
        return frames
    counts={name:len(values.intersection(frames)) for name,values in groups.items()}
    review=[f for f in frames if f in groups["surface"] or f in groups["unknown"] or f in groups["unclassified"]]
    ranges=[]
    for f in review:
        if not ranges or f>ranges[-1][1]+1:
            ranges.append([f,f])
        else:
            ranges[-1][1]=f
    issue.update(frames_by_material=counts,outline_only=not review,review_frames=ranges)
    if review:
        issue["peak_frame"]=review[0]
    else:
        issue.update(cause="検査処理は輪郭線用の面を含む組だけで交差を検出しました。",
                     suggestion="担当者は撮影カメラから輪郭線の乱れを確認してください。",
                     affected=["outline"],
                     verify="担当者は輪郭線の材質指定と最終映像の交差箇所を照合してください。")
    return review


def _check_appearance(motion,*results):
    ids={r["appearance_id"] for r in results if r and "appearance_id" in r}
    if ids:
        from .expression import expression_tracks
        from .io import fingerprint
        if ids!={fingerprint(expression_tracks(motion))}:
            raise ValueError("表情や補助動作の入力先か値が検査時と異なります。担当者は同じ対応表と動作で検査をやり直してください。")


def check_sources(checked_id, camera, verification, audit, *, motion=None):
    """処理は書き出し後の検算を加える前に、動作と対象モデルの一致を確認します。"""
    if camera is not None and (camera.get("motion_id")!=checked_id or camera.get("schema")!="astra.camera/1"):
        raise ValueError("担当者は同じ動作に対する check-camera の結果を指定してください。")
    if verification is not None and (verification.get("motion_id")!=checked_id or not verification.get("verification")):
        raise ValueError("担当者は同じ動作で verify-model を実行し、関節の検算結果を指定してください。")
    ids={r["model_id"] for r in (camera,verification,audit) if r and r.get("model_id")}
    if len(ids)>1:
        raise ValueError("検査に使ったモデルが一致しません。担当者は同じ入力モデルの検査結果を指定してください。")
    if motion is not None:
        _check_appearance(motion,verification,audit)


def evaluate(motion,*,thresholds=None,loop=False,audit=None,camera=None,verification=None,audit_from=None):
    from .refine import motion_id
    from .coverage import coverage, material_frames
    validate_motion(motion)
    if audit_from is not None:
        audit=reuse_audit(motion,audit_from,audit)
    checked_id=motion_id(motion)
    check_sources(checked_id, camera, verification, audit, motion=motion)
    sk=Skeleton(motion["rig"])
    fps=motion["fps"]
    n=motion["frames"]
    m=refresh(motion,preserve_history=False)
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
            if k not in limits or type(v) not in (int,float) or not np.isfinite(v) or v<0:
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
    conflicts={name: row["shape_candidates"] for name,row in sk.channel_info["expressions"].items()
               if row["reason"]=="other_shape_input"}
    for measured in (audit,verification):
        if measured is not None and "shape_conflicts" in measured:
            conflicts=measured["shape_conflicts"]
    if conflicts:
        emit("other_shape_input","face",0,n,len(conflicts),"channels",threshold=0)
        issues[-1]["shape_conflicts"]=conflicts
    for row in m["plan"].get("kneels",[]):
        side=row["side"]
        beat=row["beat"]
        a,b=np.searchsorted(beats,[beat-1.e-7,beat+row.get("hold",1.)+1.e-7])
        if b-a<2:
            raise ValueError(f"担当者は {beat:g} 拍の膝の高さを検査できるように再生速度か保持時間を確認してください。")
        knee=p[side+"_shin"][a:b]
        height=np.abs(knee[:,2]-row.get("height",.06)*L)
        drift=norm(knee[:,:2]-knee[0,:2])
        for code,series in (("knee_height",height),("knee_slide",drift)):
            key=side+"_"+code+"_mm"
            metrics[key]=max(metrics.get(key,0.),series.max()*us*1000)
            for start,end in events(series>limits[code]*L):
                peak=start+np.argmax(series[start:end])
                emit(code,side+"_shin",a+start,a+end,series[peak]/L,"leg",peak=a+peak,level="error")
    if "positions" in motion:
        discrepancies=np.max([norm(np.subtract(p[k],xyz)) for k,xyz in motion["positions"].items() if k in p],axis=0)
        scan("cache","body",discrepancies/L,"leg",level="error")
    for bone,record in m["constraints"].items():
        scan("limit",bone,corrections.track(record,n),"deg",level="error")
    for bone,record in motion.get("constraints",{}).items():
        scan("limited",bone,corrections.track(record,n),"deg")
    body=reconstruct(sk,m["root"],m["rotations"],fps) if sk.rig.get("sole_profile") else None
    for s in "lr":
        mask=planted[s]
        shoe=np.stack([p[s+"_ball"],p[s+"_heel"]],axis=1)
        slip=_slide(shoe,mask)
        low=np.maximum(0.,-shoe[:,:,2].min(axis=1))
        high=mask*np.maximum(0.,shoe[:,:,2].max(axis=1))
        pivot=np.asarray(m.get("pivot",{}).get(s,np.zeros(n)))
        if np.any(pivot):
            slip=np.maximum(_slide(shoe[:,0:1],mask&(pivot>=0)),_slide(shoe[:,1:2],mask&(pivot<=0)))
            high=np.where(pivot>0,np.maximum(0.,shoe[:,0,2]),np.where(pivot<0,np.maximum(0.,shoe[:,1,2]),high))
            metrics[s+"_toe_frames"]=int(np.count_nonzero(pivot>0))
            metrics[s+"_heel_frames"]=int(np.count_nonzero(pivot<0))
        prediction=predict_contacts(body,s,mask,pivot=pivot) if body is not None else None
        if prediction is not None:
            for code,series in [("slide",slip),("underground",low),("float",high)]:
                metrics[s+"_rigid_proxy_"+code+"_mm"]=float(series.max()*us*1000)
            measured,height=prediction
            slip=measured
            low=np.maximum(0.,-height)
            high=mask*np.maximum(0.,height)
        foot=mask*norm(p[s+"_foot"]-m["targets"][s+"_foot"])
        for code,series in [("slide",slip),("underground",low),("float",high),("target",foot)]:
            scan(code,s+"_foot",series/L,"leg",level="error")
            metrics[s+"_"+code+"_mm"]=float(series.max()*us*1000)
        err=norm(p[s+"_hand"]-m["targets"][s+"_hand"])
        scan("hand",s+"_hand",err/L,"leg",minimum=max(1,round(.065*fps)))
        metrics[s+"_hand_goal_mm"]=float(err.max()*us*1000)
        face=_face_clearance(p,p[s+"_hand"],p[s+"_tip"],h)
        sleeve=_face_clearance(p,p[s+"_forearm"],p[s+"_hand"],h)
        metrics[s+"_face_near_fraction"]=float(np.mean(np.minimum(sleeve,face)<limits["face"]))
        for part,values in (("hand",face),("forearm",sleeve)):
            scan("face",s+"_"+part,values,"height",minimum=max(2,round(fps*.11)),less=True)
    palmd=norm((p["l_hand"]+p["l_tip"]-p["r_hand"]-p["r_tip"])*.5)
    scan("overlap","hands",palmd/h,"height",minimum=max(1,round(.08*fps)),less=True)
    _,_,balance,measured_leg=support_geometry(p,planted,m.get("pivot"))
    screening.inspect(m, sk, limits, metrics, emit)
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
    inspection=None
    if audit is not None:
        if audit.get("plan_id",motion["plan_id"])!=motion["plan_id"] or audit.get("motion_id",motion_id(motion))!=motion_id(motion):
            raise ValueError("検査結果の計画が異なります。担当者は対象動作に対して audit-mesh を実行してください。")
        data=audit.get("mesh",audit)
        _surface(data,planted,L,us,limits,metrics,emit)
        inspection=data.get("config_id")
        for hit in data["intersections"]:
            distances={}
            contact_view={row["frame"]:row for row in hit.get("contact_view",[])}
            if (hit.get("status")=="tested" and data["samples"]==n and "isolated_meshes" not in data
                    and "torso" in hit["pair"] and {"l_hand","r_hand"}.intersection(hit["pair"])):
                distances={entry[0]:entry[1:] for entry in hit.get("directions_cm",[])}
            flag=np.zeros(n,dtype=bool)
            for f in hit["frames"]:
                if type(f)!=int or not 1<=f<=n:
                    raise ValueError("メッシュ検査のフレームが対象外です。担当者は同じ動作を選択してください。")
                flag[f-1]=True
            groups=material_frames(hit)
            for a,b in events(flag):
                if b-a>limits["collision"]:
                    emit("collision","/".join(hit["pair"]),a,b,b-a,"frames")
                    review=_material_review(issues[-1],groups)
                    if review and distances and all(f in distances for f in review):
                        from .regions import path_estimate
                        samples=np.asarray([distances[f] for f in review])
                        estimate=path_estimate(samples)
                        estimate["joint"]=next(x for x in hit["pair"] if x!="torso")
                        issues[-1].update(hand_path=estimate, peak_frame=review[int(samples[:,estimate["axis"]].argmax())],
                            suggestion="担当者は手を胴から離す候補を hand_path.offset_cm で確認できます。担当者は refine --fix hand-path --from-surface で試し、同じ面を再検査してください。")
                    if contact_view and all(f in contact_view for f in range(a+1,b+1)):
                        from .contact_view import preview
                        detail=preview([contact_view[f] for f in range(a+1,b+1)],data["contact_camera"]["name"])
                        if "reused_from" in audit:
                            detail["from_previous"]=True
                        issues[-1]["contact_view"]=detail
                        if ("hand_path" not in issues[-1] and "reused_from" not in audit
                                and (not review or detail["preview_frame"] in review)):
                            issues[-1]["peak_frame"]=detail["preview_frame"]
        metrics["mesh_tested_frames"]=int(data["samples"])
    issues.sort(key=lambda d:(d["level"]!="error",d["frames"][0],d["code"],d["part"]))
    counts=dict(Counter(i["code"] for i in issues))
    metrics={k:(round(float(v),7) if v is not None else None) for k,v in metrics.items()}
    return dict(schema="astra.report/1",plan_id=m['plan_id'],rig_id=sk.rig["signature"],motion_id=checked_id,
       coverage=coverage(motion,audit=audit,camera=camera,verification=verification,evaluated=True),
       fps=fps,frames=n,summary=dict(errors=sum(e["level"]=="error" for e in issues),
         reviews=sum(e["level"]=="review" for e in issues),counts=counts),
       metrics=metrics,choreography=structure,timing=pulse,reference=project_practice(p,fps),selection=screening.selection(issues),
       shape_conflicts=conflicts,
         thresholds=limits,issues=issues,mesh_config=inspection,units=dict(mm="評価処理はシーンの単位倍率をメートル換算の係数として使用します。",
       leg=L,height=h,unit_scale=us),
         limits="評価処理は接地予定と靴底の二点または計測した形状を使います。sole_ の項目は実際の頂点の測定値です。処理は身体各部の質量を仮定して床から力を受ける位置を推定し、正面の固定視点で手と膝の輪郭を近似します。担当者は実際の衣装と撮影位置で映像を確認してください。")


def diagnose(report,*,code=None,level=None,frames=None,limit=6):
    if report.get("schema") not in ("astra.report/1","astra.camera/1") or type(limit)!=int or limit<0:
        raise ValueError("担当者は evaluate または check-camera の結果と 0 以上の表示件数を指定してください。")
    camera=report["schema"]=="astra.camera/1"
    a,b=frames or (1,report["shots"][-1]["frames"][1] if camera else report["frames"])
    selected=[]
    for index,x in enumerate(report["issues"],1):
        importance=x.get("level","error" if x["code"]=="unmeasured" else "review")
        if ((code and code!=x["code"]) or (level and level!=importance) or
                x["frames"][1]<a or x["frames"][0]>b):
            continue
        row=dict(x,problem=index)
        if "hand_path" in row:
            row["hand_path"]={k:v for k,v in row["hand_path"].items() if k!="distances_cm"}
        if camera:
            row.update(level=importance)
            row.setdefault("peak_frame",sum(x["frames"])//2)
        selected.append(row)
    # 表示処理は輪郭線だけの指摘を末尾に移し、元の報告書の指摘番号を保ちます。
    selected.sort(key=lambda row:row.get("outline_only",False))
    return dict(total=len(selected),remaining=max(0,len(selected)-limit),items=selected[:limit])


def brief_intersections(result):
    """処理は保存先を指定した場合、標準出力で交差が残る組と変化した組を先に示します。"""
    summary = dict(result)
    rows = result["pairs"]
    if len(rows) > 8:
        priority = sorted(rows, key=lambda row: (not row["after"], not row["delta"]))
        summary["pairs"] = [row for row in priority[:8] if row["before"] or row["after"]]
        summary["pairs_remaining"] = len(rows) - len(summary["pairs"])
        summary["pairs_with_hits_after"] = sum(row["after"] > 0 for row in rows)
    ranges = result.get("tested_ranges", [])
    if len(ranges) > 8:
        summary.update(tested_ranges=ranges[:8], ranges_remaining=len(ranges)-8)
    return summary


def brief_recheck(recheck):
    """処理は長い一覧を比較ファイルに残し、標準出力では変更した骨と制御元をそれぞれ六件まで示します。"""
    summary = {k: v for k, v in recheck.items() if k not in ("ranges", "tracks")}
    for key in ("bones", "channels"):
        names = recheck[key]
        if names and len(names) > 6:
            summary[key] = names[:6]
            summary[key + "_remaining"] = len(names) - 6
    return summary


def compare(before,after):
    from .protection import increased_counts
    from .coverage import compare_intersections, recheck_motion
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
    result=dict(schema="astra.comparison/1",same_plan=a["plan_id"]==b["plan_id"],
                same_rig=a["rig_id"]==b["rig_id"],same_thresholds=a["thresholds"]==b["thresholds"],
                same_sampling=(a["fps"],a["frames"])==(b["fps"],b["frames"]),
                same_mesh_config=a.get("mesh_config")==b.get("mesh_config"),
                intersections=compare_intersections(a,b),
                before=a["summary"],after=b["summary"],change=dict(sorted(change.items())),increased=increased_counts(a,b))
    if before.get("schema")==after.get("schema")=="astra.motion/1":
        result["recheck"]=recheck_motion(before,after)
    return result
