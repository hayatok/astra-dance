"""生成器は身体の目標を対象リグの局所回転に変換します。"""

from __future__ import annotations

from copy import deepcopy
import re
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import minimum_filter1d

from .io import fingerprint
from . import channels, clearance, corrections, kneel, spin
from .jump import launch, prepare_landing
from .rock import apply_rolls, levers, support as pivot_support
from .kinematics import Body, T, aim, arms, from_quat, matrix, mv, norm, reconstruct, to_quat, two_link, unit
from .plan import validate_plan
from .sole_fit import fit_leg
from .rig import Skeleton, SIDES, branch
from .tracks import timeline, layers, lower_body, upper_body, lowpass, smooth


PACING={"raw":(.046,.996),"light":(.068,.99),"balanced":(.087,.988),"smooth":(.087,.993),"adaptive":(.087,.988)}


def _root(sk,lo,fps,reach,pace):
    seconds,ratio=PACING[pace]
    hip=matrix(lo["pitch"],lo["tilt"],lo["yaw"])
    ceiling=[]
    for s,sgn in SIDES:
        delta=mv(hip,sk.point(s+"_thigh")-sk.pelvis)
        xy=lo["hip_xy"]+delta[:,:2]
        foot=lo["ankle"][s]
        horizontal=norm(xy-foot[:,:2])
        max_z=np.sqrt(np.maximum((sum(sk.legs[s])*ratio)**2-horizontal**2,1.e-8))
        ceiling.append(foot[:,2]+max_z-delta[:,2])
    cap=np.minimum(*ceiling)
    z=sk.pelvis[2]-lo["hip_lower"]
    if reach:
        # 処理は限界に近づく区間の前後で腰を先に下げ、膝が急に伸びる現象を抑えます。
        band=max(1,round(seconds*fps))
        safe=minimum_filter1d(cap,size=2*band+1,mode="nearest")
        conservative=lowpass(safe,.057 if pace=="raw" else seconds*.84,fps)
        soft=(.009 if pace=="raw" else .014)*sk.leg
        z=np.minimum(cap,.5*(z+conservative-np.hypot(z-conservative,soft)))
        if pace!="raw":
            z=lowpass(z,.032,fps)
            if np.any(z>cap):
                # 処理は脚が届かない高さの差を前後に配り、腰が限界で急に止まる現象を抑えます。
                width=2*max(1,round(.036*fps))+1
                for _ in range(4):
                    gap=minimum_filter1d(np.minimum(cap-z,0.),size=width,mode="nearest")
                    z+=lowpass(gap,max(.72/fps,.031),fps)
                z=np.minimum(cap,z)
    return np.column_stack([lo["hip_xy"],z]),hip


def _knee_plane(rest_a,rest_b,a,b,hip,shin,strength,fps):
    """脚の処理は膝の位置を変えず、深く曲げたときに腿とすねの横軸をそろえます。"""
    from .kinematics import dot,project,rotation_vector

    u,v=unit(a),unit(b)
    normal=unit(np.cross(u,v))
    bend=np.arccos(np.clip(dot(u,v),-1.,1.))
    weight=lowpass(smooth((bend-1.01)/.82),.037,fps)*strength
    # 膝が伸びて面の向きが決まらない場合、処理は元の回転を維持します。
    weight*=smooth((bend-.15)/.32)*smooth((3.05-bend)/.19)
    def rotate(rest,axis,base):
        lateral=project(np.array([1.,0.,0.]),unit(rest))
        if norm(lateral)<1.e-6:
            return base
        direction=mv(base,unit(lateral))
        angle=np.arctan2(dot(axis,np.cross(direction,normal)),dot(direction,normal))
        # 処理は逆向きの軸へ急に回らないように、角度が大きいときに補正を弱めます。
        gain=weight*smooth((np.pi-np.abs(angle))/(np.pi/3.))
        return rotation_vector((gain*angle)[:,None]*axis)@base
    return rotate(rest_a,u,hip),rotate(rest_b,v,shin)


def _leg(body,lo,s,sign):
    sk=body.sk
    thigh,shin,foot=[sk.roles[s+"_"+name] for name in ("thigh","shin","foot")]
    start=body.location(thigh)
    ankle=lo["ankle"][s]
    yaw=lo['foot_yaw'][s]
    direction=matrix(z=yaw+.21*(lo['yaw']-lo["heading"]))
    pole=mv(direction,[sign*.195,-1.,0.])
    if "align" in lo:
        # 支持側の膝は、股関節から足首までの横のずれに合わせて足先の方向へ戻します。
        # 処理は浮いた足を振る方向と、回転中や膝を床につけるときの指定を保ちます。
        basis=matrix(z=yaw)
        across=basis[:,:,0]
        offset=np.sum((start-ankle)*across,axis=1)/sk.leg
        forward=-basis[:,:,1]+across*(.025*sign-.85*offset)[:,None]
        pole+=(forward-pole)*lo["align"][s][:,None]
    pole=kneel.anchor_pole(lo,s,start,ankle,pole)
    knee,placed=two_link(start,ankle,pole,sk.legs[s])
    a=sk.head[shin]-sk.head[thigh]
    b=sk.head[foot]-sk.head[shin]
    hip_aim=aim(mv(direction,a),knee-start)@direction
    shin_aim=aim(mv(direction,b),placed-knee)@direction
    if np.any(lo.get("knee_plane",0.)):
        hip_aim,shin_aim=_knee_plane(a,b,knee-start,placed-knee,hip_aim,shin_aim,lo["knee_plane"],body.fps)
    body.set(thigh,world=hip_aim)
    body.set(shin,world=shin_aim)
    body.set(foot,world=matrix(x=lo["foot_pitch"][s],z=yaw))


def _torso(body,lo,up,fields,beat,fps):
    sk=body.sk
    torso=[n for n in sk.spine if n!=sk.roles.get('neck')]
    share=sk.rig.get("options",{}).get("waist_share",1.)
    if type(share) not in (float,int) or not 0.<=share<=1.:
        raise ValueError("担当者は腰に近い背骨が受け持つ回転の割合 waist_share を 0 から 1 で指定してください。")
    if share!=1. and len(torso)<2:
        raise ValueError("処理が腰と胸で回転を分けるには首を除く背骨が 2 本以上必要です。担当者は waist_share を外すか、背骨の対応を確認してください。")
    chest_yaw=.30*lo["yaw"]+up["yaw"]+.70*lo["heading"]
    offsets=fields["body"]
    for j,bone in enumerate(torso):
        w=(j+1)/len(torso)
        xyz=np.column_stack([lo["pitch"],lo["tilt"],lo["yaw"]])*(1-w)
        xyz+=np.column_stack([up["pitch"],up["tilt"],chest_yaw])*w
        xyz[:,0]+=.029*np.sin(np.pi*w)*np.sin(np.pi*beat+.37)*fields["live"]
        # 担当者が胸の平行移動を指示すると、生成処理は背骨の中間だけを傾け、胸の上端の向きを保ちます。
        if j+1<len(torso):
            amount=np.deg2rad(np.sin(np.pi*w))
            xyz[:,0]+=amount*offsets["rib_front"]
            xyz[:,1]+=amount*offsets["rib_side"]
        world=Rotation.from_euler("xyz",xyz).as_matrix()
        if j+1<len(torso) and share!=1.:
            # 処理は骨盤から見た回転を上の骨ほど多く配分し、胸の最終的な向きの指定を保ちます。
            from .kinematics import rotation_vector
            base=body.delta[sk.roles["pelvis"]]
            amount=1.-(1.-share)*(len(torso)-j-1)/(len(torso)-1)
            world=base@rotation_vector(Rotation.from_matrix(T(base)@world).as_rotvec()*amount)
        body.set(bone,world=world)
    face_yaw=up["gaze"]+.18*lo["yaw"]+.82*lo["heading"]
    face_pitch=.048*fields["pitch"]*fields["energy"]*fields['live']+.14*up["pitch"]+.018*up["breath"]
    face_tilt=lowpass(up["tilt"]*.37+.029*fields["live"]*fields["lateral"]*np.sin(np.pi*(beat-.17)),.056,fps)
    face_tilt+=np.deg2rad(fields["body"]["roll"])
    face_pitch+=np.deg2rad(fields["body"]["nod"]+.52*fields["body"]["hinge"])
    if "neck" in sk.roles:
        neck=sk.roles["neck"]
        body.set(neck,world=matrix(.47*(face_pitch+up["pitch"]),.55*(face_tilt+up["tilt"]),.56*(face_yaw+chest_yaw)))
    body.set(sk.roles["head"],world=matrix(face_pitch,face_tilt,face_yaw))
    for s,sign in SIDES:
        collar=sk.roles.get(s+"_collar")
        if collar:
            hand=up["hands"][s]
            length=np.maximum(hand[:,2]+.25,0.)
            elevation=lowpass(.265*length+.05*hand[:,3],.063,fps)
            protract=lowpass(.195*hand[:,1]+.052*up["accent"],.06,fps)
            elevation+=np.deg2rad(offsets[s+"_shrug"])
            protract+=np.deg2rad(offsets[s+"_protract"])
            parent=body.inherited(collar)
            body.set(collar,world=parent@matrix(y=-sign*elevation,z=-sign*protract))


def _fingers(body,s,curl,detail=None):
    sk=body.sk
    for name in sk.order:
        row=sk.channel_info["fingers"].get(name)
        if row is None:
            continue
        if row["owner"]!="astra" or row["side"]!=s:
            continue
        digit,n=row["digit"],row["segment"]
        if detail is not None:
            # 処理は手首を決めるときの仮の指の角度を、担当者が指定した指ごとの角度で置き換えます。
            curl=detail[digit]
            body.limited.pop(name,None)
        weight={"thumb":.34,"index":.72,"middle":1.,"ring":1.06,"little":1.1}[digit]
        angle=weight*np.deg2rad(3.+[53.,68.,38.][n-1]*lowpass(curl,.024*n,body.fps))
        body.set(name,local=matrix(**{row["axis"]:row["direction"]*angle}))


def _hand_line(body,s,curl,amount):
    """処理は開いた手の指先を前腕の延長に近づけます。指の曲げと腕の着点は保ちます。"""
    if not np.any(amount):
        return
    from .kinematics import clamp_rotation,limits
    sk=body.sk
    hand=sk.roles[s+"_hand"]
    elbow=sk.roles[s+"_forearm"]
    chain=[b for b in sk.order if hand in branch(sk.bones,b)[:-1]]
    end=channels.middle_tip(sk,s) or hand
    tail=sk.world.T@(np.asarray(sk.bones[end]["tail"])-sk.origin)
    body.ensure(end)
    tip=body.pos[end]+mv(body.delta[end],tail-sk.head[end])
    v=tip-body.pos[hand]
    axis=body.pos[hand]-body.pos[elbow]
    rotation=Rotation.from_matrix(aim(v,axis)).as_rotvec()
    angle=norm(rotation)
    # 握った手と、前腕に対し大きく逆向きになった補助骨は方向推定から外します。
    gain=amount*(1-smooth((curl-.185)/.415))*(1-smooth((angle-1.12)/.4))
    gain*=np.minimum(1.,np.deg2rad(38.)/np.maximum(angle,1.e-8))
    gain*=norm(v)>sk.leg*.014
    correction=Rotation.from_rotvec(lowpass(gain[:,None]*rotation,.033,body.fps)).as_matrix()
    basis=sk.axes[hand]
    local=basis.T@T(body.inherited(hand))@correction@body.delta[hand]@basis
    body.set(hand,local=clamp_rotation(local,limits(sk.bones[hand])))
    for name in chain:
        body.set(name,local=body.local.get(name))


def _cloth(body,lo,beat,fields):
    sk=body.sk
    # 処理は腰から放射状に配置した衣装の骨を検出し、脚に近い方向を優先して開きます。
    items=clearance.skirt(sk)
    pelvis=sk.roles["pelvis"]
    if not items:
        return
    follow=sk.rig.get("options",{}).get("skirt_follow",0.)
    knee_gain=sk.rig.get("options",{}).get("skirt_knee",0.)
    boost=sk.rig.get("options",{}).get("skirt_kneel",0.)
    fall=sk.rig.get("options",{}).get("ribbon_fall",0.)
    if type(boost) not in (float,int) or not 0.<=boost<=1.:
        raise ValueError("担当者は skirt_kneel に 0 から 1 の範囲で片膝を下げるときに裾をさらに持ち上げる強さを指定してください。")
    if type(fall) not in (float,int) or not 0.<=fall<=60.:
        raise ValueError("担当者は ribbon_fall に 0 から 60 度の範囲でリボンの先端を下へ向ける角度を指定してください。")
    depth=boost*lo.get("kneel_weight",0.)
    if type(follow) not in (float,int) or not 0.<=follow<=1.8:
        raise ValueError("担当者は skirt_follow に 0 から 1.8 の範囲で裾を開く強さを指定してください。")
    if type(knee_gain) not in (float,int) or not 0.<=knee_gain<=1.3:
        raise ValueError("担当者は skirt_knee に 0 から 1.3 の範囲で膝の上のひだを持ち上げる強さを指定してください。")
    hiprot=body.delta[pelvis]
    thighs=[]
    for s,sign in SIDES:
        hip=sk.roles[s+"_thigh"]
        knee=sk.roles[s+"_shin"]
        v=unit(mv(T(hiprot),body.pos[knee]-body.pos[hip]))
        thighs.append(v)
    for name in items:
        if name not in sk.bones:
            raise ValueError(f"担当者は衣装の対応表にある骨名 {name} を確認してください。")
        radial=sk.head[name]-sk.pelvis
        radial[2]=0
        radial=unit(radial)
        w=np.clip(.5+radial[0]*.82,0.,1.)
        d=thighs[0]*w+thighs[1]*(1-w)
        out=d@radial
        # 正面のひだは両脚の平均だけでは片膝を上げる動作に追い付かないため、手前の腿も参照します。
        near=np.maximum(thighs[0]@radial,thighs[1]@radial)
        out+=follow*.88*max(0.,1.-abs(radial[0])/.82)*(near-out)
        extra=np.maximum(out-.06,0.)*(.67+.195*follow)+.042+.024*follow
        amplitude=lowpass(extra,.053,body.fps)
        flutter=.018*np.sin(np.pi*beat*2+radial[0])*fields["live"]
        bend=matrix(x=radial[1]*amplitude,y=-radial[0]*amplitude,z=flutter)
        if knee_gain:
            # 腰から見た腿の中点の方向に近いひだを選び、腿が水平に近づくときだけ持ち上げます。
            strength=np.zeros(len(beat))
            for (s,_),leg in zip(SIDES,thighs):
                mid=leg*.255*sk.leg+(sk.point(s+"_thigh")-sk.pelvis)
                mid[:,2]=0.
                direct=unit(mid)@radial
                angle=np.arccos(np.clip(-leg[:,2],-1.,1.))
                strength=np.maximum(strength,np.maximum(0.,angle-.9)*smooth((direct-.24)/.5))
            lift=(knee_gain+.22*depth)*lowpass(strength,.046,body.fps)
            lift=np.minimum(lift,np.maximum(0.,1.48+.338*depth-amplitude))
            bend=matrix(x=radial[1]*lift,y=-radial[0]*lift)@bend
        body.set(name,world=hiprot@bend)
    ribbons=[]
    for name in sk.order:
        if re.search(r'ribbon|リボン',name,re.I) and any(k in items for k in branch(sk.bones,name)):
            wobble=lowpass(.036*np.sin(np.pi*beat-.82)*fields["live"]-.15*lo["tilt"],.076,body.fps)
            body.set(name,local=matrix(x=-.054+abs(wobble),z=wobble))
            ribbons.append(name)
    if fall and ribbons:
        from .kinematics import rotation_vector
        # 処理は揺れの向きを残し、水平に近づいたリボンの先端だけを下へ向けます。
        ancestors={k for name in ribbons for k in branch(sk.bones,name)[:-1]}
        for name in ribbons:
            if name in ancestors:
                continue
            given=body.delta[name]
            tip=sk.world.T@(np.array(sk.bones[name]["tail"])-sk.origin)
            direction=mv(given,unit(tip-sk.head[name]))
            axis=unit(np.cross(direction,np.array([0.,0.,-1.])))
            weight=smooth((direction[:,2]+.78)/.8)
            bend=lowpass(weight[:,None]*axis*np.deg2rad(fall),.076,body.fps)
            body.set(name,world=rotation_vector(bend)@given)


def _edit(body,edits,beats):
    if not edits:
        return body
    rotations=body.rotations()
    external=channels.auxiliary_names(body.sk.rig)
    for edit in edits:
        name=body.sk.roles.get(edit["joint"],edit["joint"])
        if name in external:
            raise ValueError(f"外部処理が骨 {name} の回転を担当します。担当者は元の補助回転を編集してください。")
        if name not in body.sk.bones:
            raise ValueError(f"編集対象の骨 {name} が見つかりません。担当者は関節の役割または対象リグの骨名を確認してください。")
        v=smooth(1-np.abs(beats-edit['beat'])/edit.get("radius",.5))
        base=from_quat(rotations[name]) if name in rotations else body.identity
        rot=base@Rotation.from_euler("xyz",v[:,None]*edit["degrees"],degrees=True).as_matrix()
        rotations[name]=to_quat(rot)
    after=reconstruct(body.sk,body.root,rotations,body.fps)
    for name,values in body.limited.items():
        after.limited[name]=np.maximum(after.limited.get(name,0.),values)
    return after


def _points(body):
    sk=body.sk
    point=body.points()
    head=sk.roles["head"]
    tips={"face":point["head"]+mv(body.delta[head],[0.,-.049*sk.height,.053*sk.height])}
    tips["look"]=point["head"]+mv(body.delta[head],[0.,-.1*sk.height,0.])
    for s,sign in SIDES:
        name=sk.roles[s+"_foot"]
        floor=sk.point(s+"_foot")[2]
        delta=body.delta[name]
        # 処理は靴底を近似する二点を足と同じ回転で動かします。
        toe=sk.point(s+"_toe")-sk.point(s+"_foot") if s+"_toe" in sk.roles else np.array([0.,-.145*sk.leg,0.])
        front,rear=levers(sk,s)
        tips[s+"_ball"]=point[s+"_foot"]+mv(delta,[toe[0],-front,-floor])
        tips[s+"_heel"]=point[s+"_foot"]+mv(delta,[0.,rear,-floor])
        hand=sk.roles[s+"_hand"]
        end=channels.middle_tip(sk,s) or hand
        tail=sk.world.T@(np.asarray(sk.bones[end]["tail"])-sk.origin)
        if end!=hand:
            tips[s+"_tip"]=body.pos[end]+mv(body.delta[end],tail-sk.head[end])
        else:
            extension=unit(tail-sk.head[hand])*sum(sk.arms[s])*.295
            tips[s+"_tip"]=point[s+"_hand"]+mv(body.delta[hand],extension)
    return {**point,**tips}


def _pack(body,beats,planted,targets,plan,options):
    sk = body.sk
    # 呼び出し側が同じ計画や対応表を次の案に使う場合も、以前の動作が作成時の条件を保ちます。
    result=dict(schema="astra.motion/1",fps=body.fps,frames=len(beats),rig=deepcopy(sk.rig),plan=deepcopy(plan),
                plan_id=fingerprint(plan),settings=options,
                beat=np.round(beats,7),root=np.round(body.root,8),
                contact={s:planted[s].astype(int) for s,_ in SIDES},
                positions={k:np.round(x,7) for k,x in _points(body).items()},
                rotations={k:np.round(x,8) for k,x in body.rotations().items()},
                targets={k:np.round(x,7) for k,x in targets.items()},
                constraints={k:corrections.record(v) for k,v in body.limited.items()})
    pivot=pivot_support(plan,np.round(beats,7),planted)
    if pivot:
        result["pivot"]=pivot
    result["rig"]["channel_info"]=deepcopy(sk.channel_info)
    external=channels.auxiliary_names(sk.rig)
    if external:
        result["external"]=channels.external_state(external,result["rotations"])
    return result


def _place_feet(body, lo, pivots, turns, targets):
    for side, sign in SIDES:
        _leg(body, lo, side, sign)
        supported = [event[side] for event in turns if side in event]
        adjustment = fit_leg(body, side, planted=lo["plant"][side], pivot=pivots.get(side), turns=supported)
        ankle = lo["ankle"][side]
        targets[side+"_foot"] = ankle if adjustment is None else ankle + adjustment


def _balance(body, lo, pivots, turns, targets, plan, beat):
    """生成器は全身を仮に組み立ててから、足をその場に残して腰と両脚を解き直します。"""
    from .inertia import support_offset

    shift = support_offset(body, lo, plan, beat, _points(body.complete()), pivots)
    if not np.any(shift):
        return body
    sk = body.sk
    corrected = Body(sk, body.root+shift, body.fps)
    pelvis = sk.roles["pelvis"]
    corrected.set(pelvis, local=body.local[pelvis])
    _place_feet(corrected, lo, pivots, turns, targets)
    # 処理は腰から見た腕、胸、手と顔の形を保ち、手の目標にも腰と同じ移動を反映します。
    for name in sk.order:
        if name not in corrected.pos:
            corrected.set(name, local=body.local.get(name))
            if name in body.limited:
                corrected.limited[name] = body.limited[name]
    for side in "lr":
        for part in ("hand", "request"):
            key = side+"_"+part
            targets[key] = targets[key] + shift
    return corrected


def generate_motion(plan,rig,*,fps=30,support="early",curve="phrase",bounded=True,reach=True,cloth=True,avoid=True,face_space=0.,extra_hem=0.,pace="adaptive",arm_filter="adaptive",preserve=None,dynamics="auto"):
    validate_plan(plan)
    if dynamics not in ("auto", "on", "off"):
        raise ValueError("担当者は dynamics に auto、on または off を指定してください。")
    if dynamics == "auto":
        dynamics = "on" if plan.get("phrasing") == "staged" and support == "early" and reach else "off"
    if support not in ("early","late","none") or curve not in ("phrase","linear","smooth"):
        raise ValueError("担当者は support と curve の選択肢を確認してください。")
    if not isinstance(pace,str) or pace not in PACING:
        raise ValueError(f"担当者は pace に {list(PACING)} から加減速の設定を指定してください。")
    if arm_filter not in ("adaptive","shoulder","paired"):
        raise ValueError("担当者は腕の回転補間 arm_filter に adaptive、shoulder、paired のいずれかを指定してください。")
    if not (0<=face_space<=.9 and 0<=extra_hem<=.3):
        raise ValueError("担当者は face_space に 0 から 0.9、extra_hem に 0 から 0.3 の範囲の値を指定してください。")
    sk=Skeleton(rig)
    sec,beat,rate=timeline(plan,fps)
    fields=layers(plan,beat,fps)
    routed=clearance.performance_targets(plan,sk,avoid)
    up=upper_body(routed,beat,rate,fps,fields,curve=curve,pace=pace)
    if plan.get("arm_waves"):
        from . import arm_wave
        arm_wave.prepare(plan,beat,fields,up)
    gaze=up["gaze"].copy()
    calibration={}
    # 足裏の補正が一周後の移動量を変えるときだけ、処理は補正した支点で直前の二歩と次の着地を解き直します。
    for _ in range(4):
        lo=lower_body(plan,sk,beat,fps,fields,support=support,calibration=calibration)
        lo["dynamics"]=dynamics=="on"
        apply_rolls(plan,sk,beat,lo)
        prepare_landing(plan,sk,beat,lo)
        up["gaze"]=gaze.copy()
        turns=spin.prepare(plan,sk,beat,lo,up)
        before=spin.travel_axes(plan,turns)
        root,hip=_root(sk,lo,fps,reach,pace)
        launch(plan,sk,sec,beat,lo,root,hip,PACING[pace][1] if reach else None)
        kneel.lower(sk,lo,root,hip,plan,beat)
        if lo["dynamics"]:
            from .inertia import knee_alignment
            lo["align"]=knee_alignment(plan, beat, lo["plant"], fps)
        body=Body(sk,root,fps)
        body.set(sk.roles["pelvis"],world=hip)
        pivots=pivot_support(plan,np.round(beat,7),lo["plant"])
        targets={}
        _place_feet(body, lo, pivots, turns, targets)
        calibration,error=spin.measure(before,spin.travel_axes(plan,turns),calibration,sk.leg)
        if error < .00005:
            break
    _torso(body,lo,up,fields,beat,fps)
    planned,goals=clearance.targets(body,up,avoid,face_space,extra_hem)
    for s,sign in SIDES:
        if dynamics=="on" and avoid and bounded:
            from .arm_dynamics import adjust
            goals[s]=adjust(body, s, goals[s], routed["hands"], beat)
        if plan.get("arm_waves"):
            goals[s]=arm_wave.target(body,up,s,sign,goals[s])
        dest,tip,curl=arms(body,up,s,sign,goals[s],bounded=bounded,arm_filter=arm_filter)
        targets[s+"_request"]=planned[s]
        targets[s+"_hand"]=dest
        _fingers(body,s,curl)
        _hand_line(body,s,curl,up["lines"][s])
        if plan.get("arm_waves"):
            arm_wave.fingers(body,up,s)
        if s in up["fingers"]:
            _fingers(body,s,curl,up["fingers"][s])
            for name in sk.order:
                if sk.roles[s+"_hand"] in branch(sk.bones,name)[:-1]:
                    body.set(name,local=body.local.get(name))
    if dynamics == "on":
        body = _balance(body, lo, pivots, turns, targets, plan, beat)
        if plan.get("phrasing") == "staged" and bounded and avoid:
            from .torso_dynamics import follow
            follow(body, targets, plan, beat)
    if cloth:
        _cloth(body,lo,beat,fields)
    spin.rotate(body.complete(),targets,turns)
    body=_edit(body.complete(),plan.get("edits",[]),beat)
    settings=dict(support=support,curve=curve,bounded=bounded,reach=reach,cloth=cloth,avoid=avoid,
                  face_space=face_space,extra_hem=extra_hem,pace=pace,arm_filter=arm_filter,dynamics=dynamics)
    result=_pack(body,beat,lo["plant"],targets,plan,settings)
    return channels.preserve_channels(result,preserve) if preserve is not None else result


def validate_motion(motion):
    if not isinstance(motion,dict) or motion.get("schema")!="astra.motion/1":
        raise ValueError("処理には astra.motion/1 が必要です。担当者は generate-motion の出力を指定してください。")
    n=motion.get('frames')
    if type(n)!=int or n<2 or n>150000 or type(motion.get("fps"))!=int or not 12<=motion["fps"]<=120:
        raise ValueError("動作の長さか再生速度が不正です。担当者は動作を再生成してください。")
    validate_plan(motion.get("plan"))
    sk=Skeleton(motion["rig"])
    if motion.get("plan_id")!=fingerprint(motion["plan"]):
        raise ValueError("動作内の計画が変更されています。担当者は変更した計画から generate-motion を再実行してください。")
    if any(not isinstance(motion.get(k),dict) for k in ("positions","rotations","targets","contact","settings")):
        raise ValueError("処理に必要な関節か接地の情報がありません。担当者は動作を再生成してください。")
    if motion["settings"].get("dynamics", "off") not in ("on", "off"):
        raise ValueError("担当者は settings.dynamics に生成時の on または off を記録してください。")
    for s in "lr":
        if not all(s+"_"+a in motion["positions"] for a in ("ball","heel")) or s not in motion["contact"] or not all(s+"_"+a in motion["targets"] for a in ("hand","foot")):
            raise ValueError("手足の動作目標か接地の記録が不足しています。担当者は動作を再生成してください。")
    expected=[sk.roles[r] for r in ("pelvis","head","l_shin","r_shin","l_thigh","r_thigh","l_foot","r_foot")]
    if set(sk.roles)-motion["positions"].keys() or not all(n in motion["rotations"] for n in expected):
        raise ValueError("担当者は対応表と関節位置、腰の回転がそろったファイルを指定してください。")
    def check(a,shape):
        x=np.asarray(a)
        return x.shape==shape and x.dtype.kind in "iuf" and np.isfinite(x).all()
    if not check(motion["beat"],(n,)) or not check(motion["root"],(n,3)) or np.any(np.diff(motion["beat"])<0):
        raise ValueError("拍か腰の軌跡に欠損があります。担当者は元の計画から動作を再生成してください。")
    for channel,size in (("positions",3),("rotations",4),("targets",3)):
        for k,v in motion[channel].items():
            if not check(v,(n,size)):
                raise ValueError(f"{channel} の {k} に不足か無効な座標があります。担当者は各フレームの値を確認してください。")
            if size==4 and (k not in sk.bones or np.max(np.abs(norm(v)-1))>.001):
                raise ValueError(f"骨 {k} の回転が不正です。担当者はボーン名と単位クォータニオンを確認してください。")
    for key in "lr":
        if not check(motion["contact"][key],(n,)) or not np.isin(motion["contact"][key],[0,1]).all():
            raise ValueError("担当者は接地を表す contact に各フレームの 0 または 1 を指定してください。")
    channels.validate_external(sk,motion)
    history=motion.get("constraints",{})
    if not isinstance(history,dict) or history.keys()-sk.bones.keys():
        raise ValueError("担当者は補正の対象となった骨の名前とリグを確認してください。")
    for info in history.values():
        if info is None:
            raise ValueError("担当者は角度補正の記録がある動作を再生成してください。")
        corrections.track(info,n)
    pivot=motion.get("pivot",{})
    expected=pivot_support(motion["plan"],np.asarray(motion["beat"]),motion["contact"])
    if not isinstance(pivot,dict) or set(pivot)!=set(expected) or any(
        not check(pivot[k],(n,)) or not np.array_equal(pivot[k],v) for k,v in expected.items()
    ):
        raise ValueError("接地点の指定と計画が一致しません。担当者は計画から動作を再生成してください。")
    return motion


def playback_settings(motion):
    """再生成処理は、荷重の補正を導入する前の動作の設定を維持します。"""
    return {"dynamics": "off", **motion["settings"]}


def retarget(motion,rig):
    validate_motion(motion)
    out=generate_motion(deepcopy(motion["plan"]),rig,fps=motion["fps"],**playback_settings(motion))
    if rig["signature"]==motion["rig"]["signature"] and channels.auxiliary_names(rig)&motion["rotations"].keys():
        out=channels.preserve_channels(out,motion)
    if motion.get("changes"):
        from .refine import patch
        for op in motion["changes"]:
            out=patch(out,op)
    return out


def refresh(motion,*,preserve_history=True):
    sk=Skeleton(motion["rig"])
    body=reconstruct(sk,motion["root"],motion["rotations"],motion["fps"])
    result=_pack(body,np.asarray(motion["beat"]),{s:np.asarray(a) for s,a in motion["contact"].items()},
                 motion["targets"],motion["plan"],motion["settings"])
    # 処理は外部で指定した回転の符号と小数桁を保持します。
    for name in channels.auxiliary_names(sk.rig)&motion["rotations"].keys():
        result["rotations"][name]=np.array(motion["rotations"][name],dtype=float)
    if preserve_history:
        result["constraints"]=corrections.combine(motion.get("constraints",{}),result["constraints"],motion["frames"])
    return result
