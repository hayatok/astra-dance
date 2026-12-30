"""足首の軌道処理は、接地したつま先またはかかとを中心に靴を傾けます。"""

from __future__ import annotations

import numpy as np


def levers(sk,s):
    foot=sk.point(s+"_foot")
    toe=sk.point(s+"_toe")-foot if s+"_toe" in sk.roles else np.array([0.,-.145*sk.leg,0.])
    length=float(max(.135*sk.leg,min(.265*sk.leg,-toe[1]+.034*sk.leg)))
    heel=float(.042*sk.leg)
    profiles=sk.rig.get("sole_profile",{})
    if not isinstance(profiles,dict) or not isinstance(profiles.get(s,{}),dict):
        raise ValueError("担当者は足裏の対応表を確認し、足ごとに測定値を指定してください。")
    profile=profiles.get(s,{})
    if profile.get("status")=="rigid":
        length=profile.get("toe_lever",length)
        heel=profile.get("heel_lever",heel)
        for x in (length,heel):
            if type(x) not in (float,int) or not np.isfinite(x) or not .001*sk.leg<=x<=.7*sk.leg:
                raise ValueError("担当者は靴の端と足首の距離を確認し、必要に応じて足裏を再計測してください。")
    return float(length),float(heel)


def pivot_point(sk,s):
    """処理は足首から見た仮のつま先の横位置と、つま先と踵までの前後の距離を返します。"""
    from .sole_fit import _samples

    toe=sk.point(s+"_toe")[0]-sk.point(s+"_foot")[0] if s+"_toe" in sk.roles else 0.
    front,back=levers(sk,s)
    samples=_samples(sk,s)
    if samples is not None:
        # 処理は変形前の靴を基準角まで傾けたときに、床に近い頂点から最初の支点を求めます。
        # 脚の補正処理が後で実際の足首とすねの回転を使って、支点を再計算します。
        points=samples[0]+samples[1]
        angle=np.deg2rad(18.)
        for sign in (1,-1):
            z=points[:,2]*np.cos(angle)+sign*points[:,1]*np.sin(angle)
            x,y=points[z<=z.min()+.002*sk.leg,:2].mean(axis=0)
            if .001*sk.leg<=-sign*y<=.7*sk.leg and abs(x)<=.7*sk.leg:
                if sign>0:
                    toe,front=x,-y
                else:
                    back=y
    return toe,front,back


def _lifts(plan):
    for turn in plan.get("heel_lifts", []):
        peak = turn["beat"]
        angle = turn.get("angle", 20.)
        yield (turn["side"], peak, peak + turn.get("hold", .25),
               turn.get("rise", .5), turn.get("fall", .5), angle, angle)


def _check_planted(side, start, stop, steps):
    for other, a, b, *_ in steps:
        if other == side and start < b - 1.e-6 and a < stop - 1.e-6:
            raise ValueError(f"担当者は {start:g}〜{stop:g} 拍の {side} のかかと上げを、同じ足の離地、着地、足の傾きが重ならない時間に移してください。")


def rock_times(step):
    """処理は足を傾ける時間を離地前と着地後の拍数に分けます。"""
    span=step.get("rock",.26)
    if not isinstance(span,list):
        return span,span
    if len(span)!=2:
        raise ValueError("担当者は rock に共通の拍数を指定するか、離地前と着地後の拍数を順に指定してください。")
    return span


def changing_support(plan):
    """処理は足が床を離れる区間に準備と着地の時間を足します。"""
    busy = []
    for step in plan.get("footprints", []):
        end = step["beat"]
        first, final = step.get("roll", [0, 0])
        before, after = rock_times(step)
        busy.append((step["side"], end - step.get("air", .6) - (before if first else 0),
                     end + (after if final else 0)))
    for jump in plan.get("jumps", []):
        end = jump["beat"]
        busy.extend((s, end - jump.get("air", .34) - jump.get("prepare", .78),
                     end + jump.get("recover", .72)) for s in "lr")
    for spin in plan.get("spins", []):
        start = spin["beat"]
        busy.extend((s, start - spin.get("prepare", .8),
                     start + spin.get("duration", 2.5) + spin.get("recover", .85)) for s in "lr")
    return busy


def validate_heel_lifts(plan, n):
    """検証処理は、つま先が床に残る間のかかと上げと離着地の傾きを分離します。"""
    from .plan import _number

    lifts = plan.get("heel_lifts", [])
    if not isinstance(lifts, list):
        raise ValueError("担当者は heel_lifts にかかとを上げる動作の配列を指定してください。")
    if not lifts:
        return
    busy = changing_support(plan)
    previous = {"l": 0., "r": 0.}
    for lift in lifts:
        if not isinstance(lift, dict) or lift.get("side") not in ("l", "r"):
            raise ValueError("担当者はかかとを上げる足の side に l または r を指定してください。")
        unknown = lift.keys() - {"beat", "side", "rise", "hold", "fall", "angle"}
        if unknown:
            raise ValueError(f"担当者はかかと上げの未対応の項目 {sorted(unknown)} を確認してください。")
        s = lift["side"]
        beat = _number(lift.get("beat"), 0, n, "heel_lifts.beat")
        _number(lift.get("angle", 20.), 2., 50., "heel_lifts.angle")
        start = beat - _number(lift.get("rise", .5), .12, 2., "heel_lifts.rise")
        end = beat + _number(lift.get("hold", .25), .04, 8., "heel_lifts.hold")
        end += _number(lift.get("fall", .5), .12, 2., "heel_lifts.fall")
        if start < previous[s] - 1.e-6 or end > n + 1.e-6:
            raise ValueError(f"担当者は {beat} 拍のかかと上げを曲の範囲に収め、同じ側の前の動作と時間を分けてください。")
        _check_planted(s, start, end, busy)
        previous[s] = end


def _events(plan):
    yield from _lifts(plan)
    for turn in plan.get("spins",[]):
        roll=turn.get("roll",18.)
        a=turn["beat"]
        sides="lr" if turn.get("mode")=="travel" else turn["side"]
        for side in sides:
            yield side,a,a+turn.get("duration",2.5),turn.get("prepare",.8)*.8,turn.get("recover",.85)*.8,roll,roll
    for step in plan.get("footprints",[]):
        if "roll" not in step:
            continue
        first,last=step["roll"]
        b=step["beat"]
        a=b-step.get("air",.6)
        before,after=rock_times(step)
        yield step["side"],a,b,before,after,first,last
    for q in plan.get("jumps",[]):
        peak=q.get("roll",0.)
        if peak:
            from .jump import coordinated
            b=q["beat"]
            for s in "lr":
                pre,post=q.get("prepare",.78),q.get("recover",.72)
                a=b-q.get("air",.34)
                if coordinated(q) and s==q.get("trail"):
                    early=q.get("release",0.)
                    lag=q.get("delay",0.)
                    ramp=min(.58*post,.8*(post-lag))
                    # 後から着く足は、かかとを下ろす時間が短い場合に、着地前から足裏を床と平行に戻し始めます。
                    landing=peak*(ramp/(.58*post))**1.8
                    yield s,a-early,b+lag,min(.58*pre,.8*(pre-early)),ramp,peak,landing
                else:
                    yield s,a,b,.58*pre,.58*post,peak,peak


def offsets(plan,beat):
    from .tracks import smooth

    result={}
    for side,a,b,left,right,first,last in _events(plan):
        if not first and not last:
            continue
        values=result.setdefault(side,np.zeros(len(beat)))
        i,j=np.searchsorted(beat,[a-left,b+right])
        t=beat[i:j]
        rise=smooth((t-a+left)/left)
        lower=smooth((b+right-t)/right)
        u=smooth((t-a)/(b-a))
        values[i:j]+=rise*lower*np.deg2rad(first*(1.-u)+last*u)
    return result


def support(plan,beat,planted):
    result={}
    for s,values in offsets(plan,beat).items():
        result[s]=np.where(np.asarray(planted[s],bool)&(np.abs(values)>1e-7),np.sign(values),0).astype(int)
    return result


def _rigid_motion(sk, side, angle, floor, *, with_span=False):
    """処理は靴底の輪郭から足首の高さと、床を転がる距離を求めます。"""
    from .sole_fit import _samples

    entry = sk.rig.get("sole_profile", {}).get(side, {})
    if entry.get("status") != "rigid" or entry.get("roll_outline") is not True:
        return None
    samples = _samples(sk, side, extra=True)
    if samples is None:
        return None
    points = samples[0] + samples[1]
    angles = np.deg2rad(np.arange(-40., 60.01, .25))
    rotation = np.column_stack([np.sin(angles), np.cos(angles)])
    z = -(rotation @ points[:, 1:].T).min(axis=1)
    anchor = int(np.searchsorted(angles, 0.))
    # 処理は直立時の床と靴の小さな差を、足を傾けた瞬間に段差として加えないようにします。
    z -= (z[anchor] - floor) * np.cos(angles)
    # 接点の速度をゼロとすると、前方変位の角度微分はその時刻の足首の高さです。
    arc = np.r_[0., np.cumsum(np.diff(angles) * (z[:-1] + z[1:]) * .5)]
    # 処理は靴が水平なときの前後の勾配の差から、支点の切り替えで高さが折れる量を見積もります。
    slope=(z[anchor+1]+z[anchor-1]-2*z[anchor])/(angles[anchor+1]-angles[anchor])
    result = np.interp(angle, angles, arc - arc[anchor]), np.interp(angle, angles, z - floor)
    return (*result, slope) if with_span else result


def apply_rolls(plan,sk,beat,lo):
    previous={}
    for s,a,b,left,right,*_ in _lifts(plan):
        # 自動の足運びは曲と身長が決まった時点で生成処理が初めて確定します。
        _check_planted(s,a-left,b+right,lo["events"])
    for s,a,b,left,right,first,last in sorted(_events(plan)):
        if not first and not last:
            continue
        if a-(left if first else 0.)<previous.get(s,-1.)-1.e-6:
            raise ValueError(f"担当者は {b} 拍の前後で {s} の足を傾ける時間を短くし、前の動作と分けてください。")
        previous[s]=b+(right if last else 0.)
        for side,ta,tb,*_ in lo["events"]:
            if side!=s or (abs(ta-a)<1e-6 and abs(tb-b)<1e-6):
                continue
            if (first and tb>a-left+1.e-6 and ta<a-1.e-6) or (last and ta<b+right-1.e-6 and tb>b+1.e-6):
                raise ValueError(f"担当者は {b} 拍の足の傾きが別の一歩に重ならないように rock を短くしてください。")
    for s,angle in offsets(plan,beat).items():
        _,front,back=pivot_point(sk,s)
        floor=sk.point(s+"_foot")[2]
        # 処理は回転の前後で同じ足裏の点を床に保つ並進を、足の向きに合わせて加えます。
        radius=np.where(angle>=0.,front,-back)
        forward=radius*(1-np.cos(angle))+floor*np.sin(angle)
        height=radius*np.sin(angle)-floor*(1-np.cos(angle))
        contour=_rigid_motion(sk,s,angle,floor,with_span=True)
        width=front+back
        if contour is not None:
            forward,height,slope=contour
            width=np.clip(slope,0.,width)
            # 丸い靴底では接点が移るので、旋回処理は傾ける前の足首から最初の仮の支点を求めます。
            if plan.get("spins"):
                lo.setdefault("roll_base",{})[s]=lo["ankle"][s].copy()
        # 離地時と着地時で支点が反転する場合、処理は空中で足裏が水平になる付近の高さを補います。
        for step in plan.get("footprints",[]):
            start,end=step.get("roll",[0.,0.])
            if step["side"]!=s or start*end>=0.:
                continue
            limit=.7*np.sin(np.deg2rad(min(abs(start),abs(end))))
            if limit<=1.e-9:
                continue
            b=step["beat"]
            k=slice(*np.searchsorted(beat,[b-step.get("air",.6),b]))
            u=np.minimum(1.,np.abs(np.sin(angle[k]))/limit)
            lift=width*limit*(1.-u)**3*(3.+u)/16.
            lo["ankle"][s][k,2]+=lift
            forward[k]+=lift*np.tan(.5*angle[k])
        yaw=lo["foot_yaw"][s]
        lo["ankle"][s][:,:2]+=forward[:,None]*np.column_stack([np.sin(yaw),-np.cos(yaw)])
        lo["ankle"][s][:,2]+=height
        lo["foot_pitch"][s]+=angle
