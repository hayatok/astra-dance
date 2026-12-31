"""生成器は両足の位置を保ち、足元で支えにくい減速を前後に分けます。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import savgol_coeffs
from scipy.sparse import diags, eye, vstack
from scipy.sparse.linalg import splu, spsolve

from .diagram import support_geometry
from .kinematics import mv, norm, unit
from .reference import runs
from .tracks import lowpass, smooth


def _protected(plan, beat, ground, fps):
    guard = max(2, round(0.16 * fps)) + max(1, round(0.10 * fps))
    flight = max(guard, 5, round(0.32 * fps))
    blocked = maximum_filter1d(~ground, 2 * flight + 1)
    blocked[:guard] = blocked[-guard:] = True
    for row in plan.get("spins", ()):
        a = row["beat"]
        blocked |= (beat >= a - row.get("prepare", 0.8)) & (
            beat <= a + row.get("duration", 2.5) + row.get("recover", 0.85)
        )
    for row in plan.get("jumps", ()):
        b = row["beat"]
        blocked |= (beat >= b - row.get("air", 0.34) - row.get("prepare", 0.78)) & (
            beat <= b + row.get("recover", 0.72)
        )
    for row in plan.get("kneels", ()):
        a = row["beat"]
        blocked |= (beat >= a - row.get("lower", 1.0) - 0.45) & (
            beat <= a + row.get("hold", 1.0) + row.get("rise", 1.0) + 0.23
        )
    return blocked


def knee_alignment(plan, beat, on, fps):
    """生成器は接地の前後で膝の向きを徐々に変え、別の軸を使う動作の前に戻します。"""
    stable = ~_protected(plan, beat, on["l"] | on["r"], fps)
    allowed = lowpass(stable.astype(float), .105, fps)
    return {s: allowed * lowpass(on[s].astype(float), .108, fps) for s in "lr"}


def _operator(n, coeff):
    half = len(coeff) // 2
    return diags(coeff, np.arange(-half, half + 1), shape=(n, n), format="csr")


def _solve(p, on, pivots, blocked, height, legs, fps):
    from .dynamic_support import _G, _RADIUS, _limits, _physics, _segments

    n = len(blocked)
    result = np.zeros((n, 2))
    half, span = max(2, round(0.12 * fps)), max(1, round(0.07 * fps))
    if n <= 2 * (half + span) or np.all(blocked):
        return result
    leg = 0.5 * (legs["l"] + legs["r"])
    c, v, h = _segments(p, height, fps, 0.07, 0.0)
    edges = _limits(p, on, pivots) + _RADIUS * leg
    field = _physics(c, v, h, edges, on["l"] | on["r"], leg, fps, half, span, compare=True)
    valid = field["valid"] & ~blocked
    err = np.column_stack([field["excess_x"], field["excess_y"]]) * leg
    err[~valid] = 0.0
    gap = norm(err) / leg
    active = valid & maximum_filter1d(gap > 0.13, 2 * round(0.60 * fps) + 1)
    if not active.any():
        return result

    # 処理は位置の区間平均と、区間の前後での速度差に検査と同じ時間幅を使います。
    avg = np.ones(2 * half + 1) / (2 * half)
    avg[[0, -1]] *= 0.5
    d = np.zeros(len(avg))
    d[0], d[-1] = -fps / (2 * half), fps / (2 * half)
    speed = savgol_coeffs(2 * span + 1, 2, deriv=1, delta=1 / fps, use="dot")
    accel = _operator(n, np.convolve(d, speed))
    jerk = diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n - 3, n)) * fps**3

    # 両足を固定したときの全身重心と角運動量の変化を一次式で近似します。
    # 処理は大きい逸脱に重みを置き、腰の移動量と加速度が急に変わる場合に罰則を加えます。
    w = (0.68 + 0.32 * smooth(gap / 0.1)) * (1 + 1.7 * smooth((gap - 0.1) / 0.3))
    # 区間外の微小な荷重差を腰の補正に持ち込まないようにします。境界の三階差分は評価に残します。
    w[~active] = 0.0
    scale = np.divide(w, field["load"], where=valid, out=np.zeros(n))
    a = 0.815 * _operator(n, avg) - diags(0.90 * c[:, 2] / _G) @ accel
    jac = (diags(scale) @ a).tocsr()[:, active]
    j = jerk.tocsr()[:, active]
    normal = jac.T @ jac + 1.4e-6 * (j.T @ j)
    target = jac.T @ (-err * w[:, None])

    # 脚が伸び切る案では、該当時刻の腰の移動量に対する罰則を増やして解き直します。
    limits = []
    for s in "lr":
        ray = (p[s + "_thigh"] - p[s + "_foot"])[active]
        horizontal = np.sqrt(np.maximum(0.0, (legs[s] * 0.9895) ** 2 - ray[:, 2] ** 2))
        limits.append((ray[:, :2], np.maximum(norm(ray[:, :2]), horizontal)))
    # 処理は腰が支持線から離れすぎる場合にも同じ罰則を使います。
    from .quality import DEFAULTS

    _, nearest, distance, measured = support_geometry(p, on, pivots)
    toward = p["pelvis"][active, :2] - nearest[active]
    limit = measured * (DEFAULTS["support"] - 0.004)
    limits.append((toward, np.maximum(distance[active], limit)))
    penalty = np.full(active.sum(), 7.0)
    for _ in range(12):
        move = spsolve((normal + diags(penalty)).tocsc(), target)
        ratio = norm(move) / (leg * 0.073)
        for ray, distance in limits:
            excess = np.maximum(0.0, norm(ray + move) - distance)
            ratio = np.maximum(ratio, 1.0 + 2.0 * excess / (leg * 0.045))
        if ratio.max() < 1.01:
            break
        penalty *= np.minimum(8.0, np.maximum(1.0, ratio)) ** 3
    result[active] = move
    return result


def _reach(p, ankle, legs, fps, blocked, xy):
    """処理は両脚が届く範囲でのみ腰を移し、必要な区間に限り腰を少し下げます。"""
    leg = 0.5 * (legs["l"] + legs["r"])
    dz = np.zeros(len(xy))
    for s in "lr":
        ray = p[s + "_thigh"] - ankle[s]
        radius = np.maximum(norm(ray), 0.988 * legs[s])
        top = np.sqrt(np.maximum(0.0, radius**2 - norm(ray[:, :2] + xy) ** 2))
        dz = np.minimum(dz, top - ray[:, 2])
    width = 2 * max(1, round(0.06 * fps)) + 1
    lower = np.zeros_like(dz)
    for _ in range(4):
        gap = minimum_filter1d(np.minimum(dz - lower, 0.0), width)
        lower += lowpass(gap, 0.058, fps)
    move = np.column_stack((xy, np.minimum(dz, lower)))
    move[blocked] = 0.0
    # 処理は補正が過大になる区間だけを抑え、離れた位置の踊りへの影響を防ぎます。
    for a, b in runs(maximum_filter1d(norm(move) > leg * 1.0e-7, 7)):
        factor = max(1.0, np.max(norm(move[a:b])) / (0.08 * leg), -move[a:b, 2].min() / (0.018 * leg))
        move[a:b] /= factor
    return move


def _motion(x, fps):
    v = np.diff(x[:, :2], axis=0) * fps
    speed = norm(v)
    return np.array(
        [
            speed.sum() / fps,
            speed.max(),
            norm(np.diff(v, axis=0)).max() * fps,
            norm(np.diff(v, n=2, axis=0)).max() * fps**2,
        ]
    )


def _adjust(v, seed, use, fps, upper, limits):
    """処理は補正案に近い経路を求め、速度、加速度、躍度と足までの距離に上限を設けます。"""
    n = len(v)
    ops, initial, bounds, weights = [], [], [], []
    for order, (coeff, weight) in enumerate(
        (([-1.0, 1.0], 0.05), ([1.0, -2.0, 1.0], 0.4), ([-1.0, 3.0, -3.0, 1.0], 1.0)), 1
    ):
        d = diags(coeff, np.arange(order + 1), shape=(n - order, n), format="csr")
        ops.append(d[:, use])
        initial.append(d @ v)
        bounds.append(np.full(n - order, upper[order - 1] * 0.987 / fps**order))
        weights.append(np.full(n - order, np.sqrt(weight)))
    ident = eye(use.sum(), format="csr")
    for ray, limit in limits:
        ops.append(ident)
        initial.append(ray[use])
        bounds.append(limit[use])
        weights.append(np.full(use.sum(), 0.7))
    scale = np.concatenate(weights)
    a = diags(scale) @ vstack(ops, format="csr")
    c = np.vstack(initial) * scale[:, None]
    bound = np.concatenate(bounds) * scale

    def clamp(x):
        return x * np.minimum(1.0, bound / np.maximum(norm(x), 1.0e-12))[:, None]

    # 処理は位置を求める計算と、差分や支点までのベクトルを上限に収める計算を交互に行います。
    # 処理は同じ係数行列を分解した結果を使い、反復後に呼び出し側で各条件を再検査します。
    transpose = 60.0 * a.T
    solver = splu((ident + transpose @ a).tocsc())
    ref = seed[use, :2]
    value = a @ ref + c
    z = clamp(value)
    u = value - z
    for _ in range(30):
        xy = solver.solve(ref + transpose @ (z - c - u))
        value = a @ xy + c
        z = clamp(value + u)
        u += value - z
    result = seed.copy()
    result[use, :2] = xy
    return result


def _preserve_travel(p, on, pivot, legs, fps, blocked, offset):
    """処理は脚を解き直す前に、補正した腰の経路を元の経路と区間別に比較します。"""
    from .quality import DEFAULTS

    _, near, distance, leg = support_geometry(p, on, pivot)
    result = np.zeros_like(offset)
    # 処理は 3 階の差分が区間外に及ぶ場合に備え、前後 3 フレームまで含めて比べます。
    for i, j in runs(maximum_filter1d(norm(offset) > leg * 1.0e-7, 7)):
        if j - i < 4:
            continue
        k = slice(i, j)
        v = p["pelvis"][k, :2]
        seed = offset[k]
        old = _motion(v, fps)
        lower = old[:2] * [0.75, 0.72] - 0.025 * leg
        upper = old[1:] * [1.15, 1.24, 1.45] + leg * np.array([0.05, 0.2, 2.0])
        margin = DEFAULTS["support"]
        rays = {s: p[s + "_thigh"][k] - p[s + "_foot"][k] for s in "lr"}

        def valid(move, *, v=v, lower=lower, upper=upper, k=k, margin=margin, rays=rays):
            new = _motion(v + move[:, :2], fps)
            if not (np.all(new[:2] >= lower) and np.all(new[1:] <= upper)):
                return False
            if norm(move).max() > 0.08 * leg + 1.0e-8:
                return False
            if np.any(
                norm(v + move[:, :2] - near[k])
                > np.maximum(distance[k], leg * (margin - 0.001)) + 0.001 * leg
            ):
                return False
            return all(
                np.all(norm(ray + move) <= np.maximum(norm(ray), legs[s] * 0.995) + 1.0e-5 * leg)
                for s, ray in rays.items()
            )

        if valid(seed):
            result[k] = seed
            continue
        use = (norm(seed[:, :2]) > 1.0e-8 * leg) & ~blocked[k]
        candidates = [seed]
        if np.any(use):
            limits = [(v - near[k], np.maximum(distance[k], leg * (margin - 0.002)))]
            for s, ray in rays.items():
                reach = np.maximum(norm(ray), legs[s] * 0.991)
                horizontal = np.sqrt(np.maximum(reach**2 - (ray[:, 2] + seed[:, 2]) ** 2, 0.0))
                limits.append((ray[:, :2], horizontal))
            candidates.append(_adjust(v, seed, use, fps, upper, limits))
        # 処理は大きな補正から検査し、条件を満たす補正量がなければ元の姿勢を残します。
        for gain in (1.0, 0.95, 0.90, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
            selected = next((gain * test for test in candidates if valid(gain * test)), None)
            if selected is not None:
                result[k] = selected
                break
    return result


def _trajectory(center, first, last, fps):
    """処理は離着地の前後まで使い、空中で全身の重心が放物線を描く位置の差を求めます。"""
    n = len(center)
    identity = np.eye(n)
    accel = np.diff(identity, 2, axis=0) * fps**2
    jerk = np.diff(accel, axis=0) * fps
    # 三つの標本がすべて空中にある位置でのみ、加速度を重力加速度に合わせます。
    # 処理は両端の三枚を動かさず、移動量と加速度の変化の両方を抑えます。
    inside = accel[first : last - 2]
    weight = 0.049**6
    penalty = identity + 0.02**4 * (accel.T @ accel) + weight * (jerk.T @ jerk)
    linear = -0.64 * weight * jerk.T @ (jerk @ center)
    target = np.array([0.0, 0.0, -9.80665]) - inside @ center
    interior = slice(3, n - 3)
    constrained = inside[:, interior]
    block = np.block(
        [
            [penalty[interior, interior], constrained.T],
            [constrained, np.zeros((len(target), len(target)))],
        ]
    )
    delta = np.zeros_like(center)
    delta[interior] = np.linalg.solve(block, np.vstack((linear[interior], target)))[: -len(target)]
    return delta


def _airborne(p, sk, fps, on, scale, blocked):
    """処理は足首の軌道を保ち、脚を曲げた後の重心と目標との差を腰へ戻します。"""
    from .dynamic_support import _segments
    from .kinematics import project, two_link

    air = ~(on["l"] | on["r"])
    delta = np.zeros_like(p["pelvis"])
    limit = max(5, round(0.32 * fps))
    intervals = list(runs(air))
    for i, (a, b) in enumerate(intervals):
        if b - a < 3 or b - a > 0.46 * fps + 1:
            continue
        left = (intervals[i - 1][1] + a) // 2 if i else 0
        right = (intervals[i + 1][0] + b) // 2 if i + 1 < len(intervals) else len(air)
        start, end = max(a - limit, left), min(b + limit, right)
        if a - start < 4 or end - b < 4 or not blocked[start:end].all():
            continue
        k = slice(start, end)
        q = {name: v[k] * scale for name, v in p.items()}
        center = _segments(q, sk.height * scale, fps, 0.07, 0.0)[0]
        target = _trajectory(center, a - start, b - start, fps)
        offset = target / 0.835
        # 腰が動くと膝の曲がり方も変わるため、処理は脚の質量を含めて重心を計算し直します。
        for _ in range(4):
            trial = {name: v + offset for name, v in q.items()}
            for side in "lr":
                hip, knee, foot = (q[side + "_" + role] for role in ("thigh", "shin", "foot"))
                axis = project(knee - hip, unit(foot - hip))
                lengths = np.asarray(sk.legs[side]) * scale
                trial[side + "_shin"], _ = two_link(hip + offset, foot, axis, lengths)
                for role in ("foot", "heel", "ball"):
                    trial[side + "_" + role] = q[side + "_" + role]
            actual = _segments(trial, sk.height * scale, fps, 0.07, 0.0)[0]
            offset += (target - (actual - center)) / 0.835
        offset[:3] = offset[-3:] = 0.0
        if not np.isfinite(offset).all():
            continue
        # 処理は一方の脚だけが急に伸びないように、跳躍ごとに一つの補正量の倍率を選びます。
        for ratio in (1.0, 0.75, 0.5, 0.25):
            step = offset * ratio
            if norm(step).max() > 0.043 * sk.leg * scale:
                continue
            for side in "lr":
                ray = q[side + "_thigh"] - q[side + "_foot"]
                reach = max(0.0, sum(sk.legs[side]) * scale) * 0.990
                if np.any(norm(ray + step) > np.maximum(norm(ray), reach) + 1e-7):
                    break
            else:
                delta[k] = step / scale
                break
    return delta


def _load_points(body, p):
    """接地中の推定は手全体と首の付け根を使い、指や視線だけの編集が足に波及するのを防ぎます。"""
    sk = body.sk
    points = p.copy()
    for side in "lr":
        hand = sk.roles[side + "_hand"]
        tail = sk.world.T @ (np.asarray(sk.bones[hand]["tail"]) - sk.origin)
        reach = unit(tail - sk.head[hand]) * sum(sk.arms[side]) * .295
        points[side + "_tip"] = p[side + "_hand"] + mv(body.delta[hand], reach)
    neck = sk.roles.get("neck")
    if neck:
        rest = sk.point("head") - sk.head[neck]
        points["head"] = p["neck"] + mv(body.inherited(neck), rest)
    return points


def support_offset(body, lo, plan, beat, p, kinds):
    """処理は衣装と旋回の適用前に、リグの単位で各フレームの腰の移動量を返します。"""
    sk, fps = body.sk, body.fps
    scale = sk.rig.get("unit_scale", 1.0)
    if type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("担当者は床反力の推定に使うリグの unit_scale に正の値を指定してください。")
    on = {k: np.asarray(lo["plant"][k], bool) for k in "lr"}
    blocked = _protected(plan, beat, on["l"] | on["r"], fps)
    pivot = {s: kinds.get(s, np.zeros(len(beat), int)) for s in "lr"}
    legs = {s: sum(sk.legs[s]) for s in "lr"}
    length = {s: v * scale for s, v in legs.items()}
    xy = np.zeros((len(beat), 2))
    load = _load_points(body, p)
    # 長い曲では前後に余裕を取って計算し、各区間の中央だけを採用します。
    for i in range(0, len(beat), 8192):
        end = min(i + 8192, len(beat))
        a, b = max(0, i - fps * 3), min(len(beat), end + fps * 3)
        step = _solve(
            {k: v[a:b] * scale for k, v in load.items()},
            {k: v[a:b] for k, v in on.items()},
            {k: v[a:b] for k, v in pivot.items()},
            blocked[a:b],
            sk.height * scale,
            length,
            fps,
        )
        xy[i:end] = step[i - a : end - a] / scale
    offset = _reach(p, lo["ankle"], legs, fps, blocked, xy)
    if np.any(offset):
        offset = _preserve_travel(p, on, pivot, legs, fps, blocked, offset)
    if plan.get("jumps"):
        offset += _airborne(p, sk, fps, on, scale, blocked)
    return offset
