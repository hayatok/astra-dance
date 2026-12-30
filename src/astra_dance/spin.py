"""回転処理は足の前部を支点に一周し、上体と頭部が向きを変える時刻を分けます。"""

from __future__ import annotations

import numpy as np

from .kinematics import matrix, mv
from .rock import pivot_point
from .tracks import smooth


def validate_spins(plan,n):
    from .plan import _number
    events=plan.get("spins",[])
    if not isinstance(events,list):
        raise ValueError("担当者は spins に一周する区間の配列を指定してください。")
    previous=0.
    for event in events:
        if not isinstance(event,dict) or event.get("side") not in ("l","r"):
            raise ValueError("担当者は回転を支える側の脚を side に l または r で指定してください。")
        unknown=event.keys()-{"mode","beat","duration","prepare","recover","side","direction","spot","height","roll","pitch","pivot_span"}
        if unknown:
            raise ValueError(f"担当者は回転の未対応の指定 {sorted(unknown)} を確認してください。")
        a=_number(event.get("beat"),0,n,"spin.beat")
        b=a+_number(event.get("duration",2.5),.9,6.,"spin.duration")
        pre=_number(event.get("prepare",.8),.4,1.8,"spin.prepare")
        post=_number(event.get("recover",.85),.4,1.8,"spin.recover")
        _number(event.get("spot",.85),0.,1.,"spin.spot")
        _number(event.get("roll",18.),6.,28.,"spin.roll")
        if event.get("mode","single") not in ("single","travel"):
            raise ValueError("担当者は一周の mode を片足の single または踏み替える travel にしてください。")
        if event.get("mode")=="travel":
            _number(event.get("height",.083),.025,.24,"spin.height")
            if "pivot_span" in event:
                _number(event["pivot_span"],.14,.52,"spin.pivot_span")
            if "pitch" in event:
                raise ValueError("移動旋回では両足の傾きを roll で設定します。担当者は pitch を省いてください。")
        else:
            if "pivot_span" in event:
                raise ValueError("担当者は移動旋回の mode が travel の場合だけ pivot_span を指定してください。")
            _number(event.get("height",.28),.09,.48,"spin.height")
        _number(event.get("pitch",25.),0.,42.,"spin.pitch")
        if type(event.get("direction",1))!=int or event.get("direction",1) not in (-1,1):
            raise ValueError("担当者は一周する向きに 1 または −1 を指定してください。")
        if a-pre<previous-1.e-6 or b+post>n+1.e-6:
            raise ValueError(f"担当者は {a} 拍の回転に必要な準備と終了後の時間を前後の旋回や曲の境界と重ならないように設定してください。")
        for jump in plan.get("jumps",[]):
            if jump["beat"]+jump.get("recover",.72)>a-pre and jump["beat"]-jump.get("air",.34)-jump.get("prepare",.78)<b+post:
                raise ValueError("担当者は両足の跳躍と片足の回転を異なる時間に指定してください。")
        previous=b+post


def phase(u):
    # 回転処理は速度を三次曲線で上げ、中央では一定に保ち、出口で同じ曲線を逆にたどります。
    p=.245
    t=np.clip(u,0.,1.)
    head=np.minimum(t,1-t)
    w=np.minimum(head/p,1.)
    distance=p*w**3*(1.-.5*w)+np.maximum(0.,head-p)
    return np.where(t<.5,distance/(1.-p),1.-distance/(1.-p))


def _lever(sk, side, angle):
    toe, radius, _ = pivot_point(sk, side)
    return mv(matrix(z=angle), [toe, -radius, 0.])[:2] / sk.leg


def align_spans(plan, sk, start, calibration):
    """処理は旋回直前の二歩か初期姿勢だけを調整し、靴の形が変わっても支点間の指定距離を保ちます。"""
    turns = plan.get("spins", [])
    if not any("pivot_span" in event for event in turns):
        return {}
    radius = plan.get("stage_radius", 1.6)
    steps = plan.get("footprints", [])
    automatic = [p["end"] for p in plan["phrases"]
                 if p["footwork"] not in ("still", "sway")
                 and not any(p["start"] < q["beat"] <= p["end"] for q in steps)]
    automatic.extend(j["beat"] for j in plan.get("jumps", []) if "landing" in j)
    override = {}
    previous = 0.
    for event in turns:
        boundary = event["beat"]
        if "pivot_span" in event:
            last = max([previous, *(t for t in automatic if t <= boundary)])
            pair = [q for q in steps if last < q["beat"] < boundary][-2:]
            advances = {}
            if last == 0 and not pair:
                points = start
            elif len({q["side"] for q in pair}) == 2:
                points = {q["side"]: np.array([q["x"], -q["front"], np.deg2rad(q.get("yaw", 0.))])
                          for q in pair}
                # 各足は最後に踏んだ時刻が異なります。処理はその後の跳躍による変位を足別に加え、旋回直前の位置をそろえます。
                for q in pair:
                    d = np.zeros(2)
                    for jump in plan.get("jumps", []):
                        if q["beat"] < jump["beat"] < boundary and "travel" in jump:
                            d += np.array(jump["travel"]) * [1., -1.]
                    advances[q["side"]] = d
                    points[q["side"]][:2] += d
            else:
                raise ValueError(f"担当者は {boundary} 拍の pivot_span の直前に両足を一歩ずつ明示するか、pivot_span を省いてください。")
            delta = points["l"][:2] - points["r"][:2]
            if np.linalg.norm(delta) < .125:
                raise ValueError(f"担当者は {boundary} 拍で支点の方向を決める足首を脚長の 0.125 倍以上離してください。")
            target = delta * event["pivot_span"] / np.linalg.norm(delta)
            desired = target - _lever(sk, "l", points["l"][2]) + _lever(sk, "r", points["r"][2])
            if boundary in calibration:
                pair_delta = calibration[boundary]
                desired -= pair_delta["l"] - pair_delta["r"]
            if not .125 <= np.linalg.norm(desired) <= 1.12 or desired @ delta <= 0:
                raise ValueError(f"処理が {boundary} 拍で支点を合わせると足首が近づきすぎるか、交差するか、離れすぎます。担当者は pivot_span か靴の向きを調整してください。")
            points["l"][:2] += .5 * (desired - delta)
            points["r"][:2] -= .5 * (desired - delta)
            if any(np.linalg.norm(v[:2]) > radius + 1.e-6 for v in points.values()):
                raise ValueError(f"支点調整後の足が舞台の外へ出ます。担当者は {boundary} 拍の開始位置を中央へ寄せてください。")
            for q in pair:
                points[q["side"]][:2] -= advances[q["side"]]
                if np.linalg.norm(points[q["side"]][:2]) > radius + 1.e-6:
                    raise ValueError(f"担当者は旋回前の {q['beat']} 拍で、踏み込む位置が舞台に収まるように調整してください。")
                override[q["side"], q["beat"]] = points[q["side"]]
        previous = boundary + event.get("duration", 2.5)
    return override


def travel_step(sk, current, event, calibration):
    """処理は両足の前部の距離から半回転 2 回分の変位を脚長の比率で返します。"""
    def point(side):
        x, y, angle = current[side]
        return np.array([x, y]) + _lever(sk, side, angle) + calibration.get(event["beat"], {}).get(side, 0.)

    gap = point("l") - point("r")
    if not .14-1.e-8 <= np.linalg.norm(gap) <= .52+1.e-8:
        raise ValueError(f"担当者は {event['beat']} 拍の移動旋回の直前に足を寄せ、両足の前部の距離を脚長の 0.14〜0.52 倍にしてください。")
    return 2 * gap if event["side"] == "l" else -2 * gap


def _axis(sk, side, k, lo):
    toe, radius, _ = pivot_point(sk, side)
    base = lo.get("roll_base", {}).get(side)
    # 旋回処理は靴の位置が固定されているかを確認し、脚の計算後に回転中の接点で軸を更新します。
    pitch = lo["foot_pitch"][side][k] if base is None else 0.
    ankle = lo["ankle"][side] if base is None else base
    rot = matrix(x=pitch, z=lo["foot_yaw"][side][k])
    axis = ankle[k] + mv(rot, [toe, -radius, -sk.point(side+"_foot")[2]])
    if np.max(np.linalg.norm(axis-axis[0], axis=1)) > .0001 * sk.leg:
        raise ValueError("処理は固定した回転軸を確保できません。担当者は回転前後の足先の動きを離してください。")
    return axis[0].copy()


def _travel(sk, event, k, lo, up, time, shift):
    """一周の間に支持脚を一度交替します。処理は脚の計算中だけ腰の直進を局所座標へ戻します。"""
    side = event["side"]
    other = "r" if side == "l" else "l"
    u = (time - event["beat"]) / event.get("duration", 2.5)
    direction = event.get("direction", 1)
    angle = 2 * np.pi * direction * phase(u)
    first = np.clip(angle, -np.pi, np.pi)
    last = angle - first
    axes = {}
    for s, half in ((side, 1), (other, 0)):
        axes[s] = _axis(sk, s, k, lo)
        lift = np.sin(np.pi * np.clip(2*u-half, 0., 1.))**3
        lo["ankle"][s][k, 2] += sk.leg * event.get("height", .083) * lift
        lo["plant"][s][k] &= lift < 1.e-6
    a, b = axes[side], axes[other]
    expected = lo["calibration"].get(event["beat"], {})
    center_a, center_b = a.copy(), b.copy()
    for point, foot in ((center_a, side), (center_b, other)):
        point[:2] += sk.leg * expected.get(foot, 0.)
    # 処理は足の前部の相対角を進めてから減速します。支点交替時の相対移動の速度と加速度は 0 になります。
    def ease(x):
        return np.pi * direction * x**5 * (1-x) * (1+5*(1-x))
    for s, offset, span in ((other, ease(np.abs(first)/np.pi), b-a),
                            (side, -ease(1.-np.abs(last)/np.pi), a-b)):
        lo["ankle"][s][k,:2] += (mv(matrix(z=offset), span)-span)[:,:2]
    # 開発者は支点を替える瞬間に腰が逆方向へ跳ねるのを防ぐため、舞台上の移動量を先に定めました。
    center = (center_a + center_b)[:2] * .5 + 2*phase(u)[:,None]*(center_a - center_b)[:2]
    for pivot, turn in ((center_a, first), (center_b, last)):
        center = pivot[:2] + mv(matrix(z=-turn)[:,:2,:2], center-pivot[:2])
    hip = lo["hip_xy"][k]
    hip += shift[:,None] * (center-hip)
    lo["hip_lower"][k] += shift * (-.015*sk.leg-lo["hip_lower"][k])
    up["gaze"][k] -= np.deg2rad(55.) * event.get("spot", .85) * np.sin(angle)
    return {side:(k, first, a), other:(k, last, b)}


def travel_axes(plan, turns):
    """処理は左右の足を別々に補正する前後で、同じ時刻の支点を比較できるように保存します。"""
    return {event["beat"]: {s: axis[:2].copy() for s, (_, _, axis) in turn.items()}
            for event, turn in zip(plan.get("spins", []), turns, strict=True) if len(turn) == 2}


def measure(before, after, previous, leg):
    changes = {}
    residual = 0.
    for beat, axes in before.items():
        changes[beat] = {}
        for side, axis in axes.items():
            delta = (after[beat][side] - axis) / leg
            residual = max(residual, np.linalg.norm(delta - previous.get(beat, {}).get(side, 0.)))
            changes[beat][side] = delta
    return changes, residual


def prepare(plan,sk,beat,lo,up):
    turns=[]
    for event in plan.get("spins",[]):
        s=event["side"]
        free="r" if s=="l" else "l"
        a=event["beat"]
        b=a+event.get("duration",2.5)
        pre=event.get("prepare",.8)
        post=event.get("recover",.85)
        if any(start<b+post-1.e-6 and stop>a-pre+1.e-6 for _,start,stop,*_ in lo["events"]):
            raise ValueError(f"担当者は {a} 拍の旋回前に両足を下ろし、回転と次の足運びを分けてください。")
        t=np.interp([a,b],np.arange(len(plan["score"]["times"])),plan["score"]["times"])
        if t[1]-t[0]<.79:
            raise ValueError("担当者は一周に少なくとも 0.79 秒を確保し、肩と頭の速度を映像で確認してください。")
        i,j=np.searchsorted(beat,[a-pre,b+post])
        k=slice(i,j)
        time=beat[k]
        spin=phase((time-a)/(b-a))*2*np.pi*event.get("direction",1)
        if len(time)<4 or np.max(np.abs(np.diff(spin)))>np.pi*.34:
            raise ValueError("担当者は一周の時間か記録するフレーム数を増やしてください。")
        shift=smooth((time-a+pre)/pre)*smooth((b+post-time)/post)
        if event.get("mode")=="travel":
            turns.append(_travel(sk,event,k,lo,up,time,shift))
            continue
        # 腰が軸へ向かい始めてから、反対の脚を引き上げます。
        tuck=smooth((time-a+pre*.54)/(pre*.94))*smooth((b+post*.81-time)/(post*.97))
        yaw=lo["foot_yaw"][s][k]
        ankle=lo["ankle"][s][k]
        pivot=_axis(sk,s,k,lo)
        other=lo["ankle"][free][k]
        if np.linalg.norm(other[0,:2]-ankle[0,:2])>.63*sk.leg:
            raise ValueError(f"担当者は {a} 拍の回転の前に足を寄せ、足首の間隔を脚長の 0.63 倍以内にしてください。")
        # 腰が軸に近づく間に、反対側の足を膝の近くへ引き上げます。
        target=pivot[:2]+sk.leg*mv(matrix(z=yaw),[.049 if s=="r" else -.049,.039,0.])[:,:2]
        xy=lo["hip_xy"][k]
        xy+=shift[:,None]*(target-xy)
        lo["hip_lower"][k]+=shift*(.008*sk.leg-lo["hip_lower"][k])
        sign=1 if free=="l" else -1
        rest=ankle+mv(matrix(z=yaw),np.array([.193*sign,.065,event.get("height",.28)])*sk.leg)
        other+=tuck[:,None]*(rest-other)
        lo["foot_pitch"][free][k]+=np.deg2rad(event.get("pitch",25.))*tuck
        lo["foot_yaw"][free][k]+=tuck*(yaw+sign*.235-lo["foot_yaw"][free][k])
        lo["plant"][free][k]&=tuck<1.e-6
        up["gaze"][k]-=np.deg2rad(55.)*event.get("spot",.85)*np.sin(spin)
        turns.append({s:(k,spin,pivot)})
    return turns


def rotate(body,targets,turns):
    if not turns:
        return
    root=body.sk.roles["pelvis"]
    orientation=body.delta[root].copy()
    paths={id(x):x for x in (body.root,*targets.values())}.values()
    # 処理は後の動作を先に回し、手前の旋回で生じた変位をそれ以降の全身に加えます。
    for event in reversed(turns):
        steps=list(event.values())
        if len(steps)==2:
            (k,_,a),(_,_,b)=steps
            for x in paths:
                x[k.stop:,:2]+=2*(a-b)[:2]
        for k,angle,axis in reversed(steps):
            R=matrix(z=angle)
            for x in paths:
                x[k]=axis+mv(R,x[k]-axis)
            orientation[k]=R@orientation[k]
    body.set(root,world=orientation)
    for bone in body.sk.order:
        if bone!=root:
            body.set(bone,local=body.local.get(bone))
