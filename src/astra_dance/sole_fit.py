"""脚の補正処理は、足首とすねの両方が動かす足裏の位置を予測します。"""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import T, aim, matrix, mv, norm, project, two_link, unit
from .reference import runs
from .tracks import lowpass


def _samples(sk, side, *, extra=False):
    if side not in ("l", "r"):
        raise ValueError("担当者は補正する足を l または r で指定してください。")
    profiles = sk.rig.get("sole_profile", {})
    row = profiles.get(side, {}) if isinstance(profiles, dict) else None
    error = (
        f"補正処理は {side} 側の足裏の座標とウェイトを読み取れません。"
        "担当者は inspect-rig --calibrate-soles で対応表を再作成してください。"
    )
    if row is None or not isinstance(row, dict):
        raise ValueError(error)
    weighted = row.get("status") == "weighted"
    if sk.rig.get("controls") or not (weighted or (extra and row.get("status") == "rigid")):
        return None
    if extra and "pivot_samples" not in row:
        return None
    data = row.get("pivot_samples" if extra else "samples")
    minimum = 1 if extra and weighted else 3
    # 解析器が保存する点数の上限を、数値配列を確保する前に確認します。
    if (
        not isinstance(data, (list, tuple, np.ndarray))
        or getattr(data, "ndim", 2) != 2
        or not minimum <= len(data) <= 2048
    ):
        raise ValueError(error)
    if not extra and row.get("vertices", len(data)) != len(data):
        raise ValueError(error)
    if any(
        not isinstance(v, (list, tuple, np.ndarray))
        or getattr(v, "ndim", 1) != 1
        or len(v) != 4
        or any(not isinstance(x, Real) or isinstance(x, bool) for x in v)
        for v in data
    ):
        raise ValueError(error)
    try:
        raw = np.asarray(data, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(error) from exc
    if (
        not np.isfinite(raw).all()
        or np.max(np.abs(raw[:, :3])) > sk.height
        or (minimum > 1 and not np.ptp(raw[:, :2], axis=0).any())
        or np.any((raw[:, 3] < 0) | (raw[:, 3] > 1))
        or (not weighted and np.any(raw[:, 3] >= 0.005))
    ):
        raise ValueError(error)
    # 対応表はワールド座標で足首からの差を保存し、生成処理は正面をそろえた座標を使います。
    points = raw[:, :3] @ sk.world
    shin = points * raw[:, 3:4]
    return points - shin, shin


def _surface(sk, s, samples):
    extra = _samples(sk, s, extra=True)
    if extra is None:
        return samples
    if samples is None:
        return extra
    if len(extra[0]) + len(samples[0]) > 2048:
        raise ValueError("担当者は足裏と支点の頂点の合計を片足 2048 個以内にしてください。")
    return tuple(np.vstack([a, b]) for a, b in zip(samples, extra))


def _blocks(n, count):
    # 計算処理は一時配列をフレーム数と頂点数の積で確保せず、一定量ずつ読み出します。
    step = max(1, 65536 // count)
    for start in range(0, n, step):
        yield slice(start, min(n, start + step))


def _bottom(p, foot, q=None, shin=None):
    z = np.empty(len(foot))
    for sl in _blocks(len(foot), len(p)):
        row = foot[sl, 2] @ p.T
        if q is not None:
            row += shin[sl, 2] @ q.T
        z[sl] = row.min(axis=1)
    return z


def _contact(n, planted, pivot):
    error = "担当者は各フレームの接地指定を 0 または 1 で入力してください。"
    try:
        mask = np.asarray(planted)
    except (ValueError, TypeError) as exc:
        raise ValueError(error) from exc
    if mask.shape != (n,) or mask.dtype.kind not in "buif" or not np.all((mask == 0) | (mask == 1)):
        raise ValueError(error)
    mask = mask.astype(bool, copy=False)
    if pivot is None:
        return mask, np.zeros(n, bool)
    error = "担当者は支点をつま先は 1、踵は −1、それ以外は 0 で指定し、離地中は 0 にしてください。"
    try:
        signs = np.asarray(pivot)
    except (ValueError, TypeError) as exc:
        raise ValueError(error) from exc
    if signs.shape != (n,) or signs.dtype.kind not in "iuf" or not np.isin(signs, [-1, 0, 1]).all():
        raise ValueError(error)
    active = signs != 0
    if np.any(active & ~mask):
        raise ValueError(error)
    return mask, active


def _pairs(mask, active):
    # 検査処理は傾き始める直前と、足が平らに戻った直後も同じ接地の中で比較します。
    return np.flatnonzero(mask[:-1] & mask[1:] & (active[:-1] | active[1:]))


def _displacements(idx, p, q, ankle, shoe, lower, depth, turns=()):
    """処理は各フレーム対で床に近い同一の頂点に重みを付け、水平移動を求めます。"""
    start, end = np.empty((2, len(idx), 2))
    for sl in _blocks(len(idx), len(p)):
        i = idx[sl]
        j = i + 1
        # 二時刻で同じ重みを使うと、最低点を占める頂点の交代だけでは滑りが発生しません。
        z = ((shoe[i, 2] + shoe[j, 2]) @ p.T + (lower[i, 2] + lower[j, 2]) @ q.T) * 0.5
        w = np.maximum(0.0, depth - (z - z.min(axis=1, keepdims=True)))
        w /= w.sum(axis=1, keepdims=True)
        a, b = w @ p, w @ q
        for out, frame in ((start, i), (end, j)):
            out[sl] = ankle[frame, :2] + mv(shoe[frame, :2], a) + mv(lower[frame, :2], b)

    # 姿勢生成時だけ、処理はこの後に全身へ適用する旋回を先に計算します。
    # 処理は角度が変わる間の接地点の平均で、全身の回転軸の横位置と奥行きを更新します。
    for k, angle, axis in turns:
        i, j = np.searchsorted(idx, [k.start, k.stop - 1])
        if i == j:
            continue
        local = idx[i:j] - k.start
        weights = np.abs(angle[local + 1] - angle[local])
        if not weights.any():
            continue
        axis[:2] = np.average((start[i:j] + end[i:j]) * 0.5, weights=weights, axis=0)
        r = matrix(z=angle)[:, :2, :2]
        start[i:j] = mv(r[local], start[i:j] - axis[:2])
        end[i:j] = mv(r[local + 1], end[i:j] - axis[:2])
    return end - start


def _bridge_air(shift, mask):
    # 処理は離陸と着地に加えた補正量の差を、両端の傾きがゼロの曲線で空中に分配します。
    for i, j in runs(~mask):
        if i == 0 or j == len(mask):
            continue
        t = np.arange(1, j - i + 1, dtype=float) / (j - i + 1)
        t = t * t * (3.0 - 2.0 * t)
        if shift.ndim == 2:
            t = t[:, None]
        shift[i:j] = (1.0 - t) * shift[i - 1] + t * shift[j]


def _align(goal, p, q, shoe, lower, depth, mask, active, turns, smooth, fps):
    idx = _pairs(mask, active)
    if not len(idx):
        return
    shift = np.zeros((len(goal), 2))
    shift[idx + 1] = _displacements(idx, p, q, goal, shoe, lower, depth, turns)
    # 一回の接地で処理は変位を積算し、平らな区間での追加補正の平均をゼロにします。
    for i, j in runs(mask):
        if not active[i:j].any():
            continue
        path = np.cumsum(shift[i:j], axis=0)
        flat = ~active[i:j]
        anchor = path[flat].mean(axis=0) if flat.any() else path[0]
        shift[i:j] = anchor - path
    for k, angle, _ in turns:
        shift[k] = mv(matrix(z=-angle)[:, :2, :2], shift[k])
    _bridge_air(shift, mask)
    goal[:, :2] += lowpass(shift, smooth, fps)


def _solve(
    body,
    side,
    p,
    q,
    *,
    stiffness=0.25,
    max_angle=10.0,
    smooth=0.025,
    rounds=4,
    planted=None,
    pivot=None,
    turns=(),
    surface=None,
):
    sk = body.sk
    thigh, shin, foot = (sk.roles[side + "_" + k] for k in ("thigh", "shin", "foot"))
    hip, knee, ankle = (body.pos[k] for k in (thigh, shin, foot))
    thigh0, shin0, foot0 = (body.delta[k] for k in (thigh, shin, foot))
    pole = project(knee - hip, unit(ankle - hip))
    points = p + q
    # 通常の目標は足を一体で回したときの高さです。処理は支点を使う接地で最低点を床に合わせます。
    rigid = ankle[:, 2] + _bottom(points, foot0)
    height = np.maximum(0.0, rigid)
    tolerance = 0.002 * sk.leg
    foot_surface, shin_surface = surface if surface is not None else (p, q)
    rolling = pivot is not None
    if rolling:
        mask, active = _contact(body.n, planted, pivot)
        rolling = active.any()
        # 処理は支点に続く離地と着地までを補正し、離れた遊脚の高さの目標は変えません。
        tilted = active.copy()
        for i, j in runs(~mask):
            if (i > 0 and active[i - 1]) or (j < len(mask) and active[j]):
                tilted[i:j] = True
        dz = np.where(active, -rigid, 0.0)
        _bridge_air(dz, mask)
        height = np.maximum(0.0, height + dz)
        height[active] = 0.0
    axis = p - p.mean(axis=0)
    variance = np.var(points, axis=0).sum()
    prior = points.T @ axis / len(p) + np.eye(3) * stiffness * variance
    cross = q.T @ axis / len(p)
    target_center = mv(foot0, points.mean(axis=0))
    p_mean, q_mean = p.mean(axis=0), q.mean(axis=0)
    lower, shoe = shin0, foot0
    previous = None
    for iteration in range(rounds):
        if max_angle:
            # 処理は各時刻の共分散を二つの定数行列から求め、鏡映を除いた回転を選びます。
            u, _, vh = np.linalg.svd(foot0 @ prior - lower @ cross)
            u[:, :, 2] *= np.sign(np.linalg.det(u @ vh))[:, None]
            vec = Rotation.from_matrix((u @ vh) @ T(foot0)).as_rotvec()
            vec *= np.minimum(1.0, np.deg2rad(max_angle) / np.maximum(norm(vec), 1.0e-12))[:, None]
            shoe = Rotation.from_rotvec(lowpass(vec, smooth, body.fps)).as_matrix() @ foot0
        delta = target_center - mv(shoe, p_mean) - mv(lower, q_mean)
        bottom = _bottom(p, shoe, q, lower)
        actual = bottom
        if rolling and len(foot_surface) > len(p):
            edge = _bottom(foot_surface[len(p) :], shoe, shin_surface[len(p) :], lower)
            actual = np.minimum(bottom, edge)
            bottom = np.where(tilted, actual, bottom)
        delta[:, 2] = np.maximum(height - bottom, -actual) - ankle[:, 2]
        goal = ankle + lowpass(delta, smooth, body.fps)
        # 補正処理は、平滑化で接地直前や離地直後の高さが変わり過ぎるのを防ぎます。
        goal[:, 2] = np.clip(
            goal[:, 2], np.maximum(0.0, height - tolerance) - bottom, height + tolerance - bottom
        )
        goal[:, 2] = np.maximum(goal[:, 2], -actual)
        if rolling:
            _align(
                goal,
                foot_surface,
                shin_surface,
                shoe,
                lower,
                tolerance,
                mask,
                active,
                turns,
                smooth,
                body.fps,
            )
        new_knee, new_ankle = two_link(hip, goal, pole, sk.legs[side])
        lower = aim(ankle - knee, new_ankle - new_knee) @ shin0
        # 傾きが小さいときは、すねの回転に伴って接地点が動くため、処理は必要な間だけ反復を続けます。
        if iteration >= 3 and np.max(norm(goal - previous)) < 0.0001 * sk.leg:
            break
        previous = goal
    upper = aim(knee - hip, new_knee - hip) @ thigh0
    return {thigh: upper, shin: lower, foot: shoe}, goal - ankle


def fit_leg(body, s, *, planted=None, pivot=None, turns=()):
    """補正処理は片脚の回転とその脚で支える旋回の軸を更新し、足首の目標に加える変位を返します。"""
    samples = _samples(body.sk, s)
    rolling = pivot is not None and np.any(pivot)
    surface = _surface(body.sk, s, samples) if rolling else samples
    if samples is None:
        # 靴が足首と一体で動く場合、処理は関節の角度を維持して旋回の中心だけを更新します。
        if turns and surface is not None:
            mask, active = _contact(body.n, planted, pivot)
            foot, shin = (body.sk.roles[s + "_" + role] for role in ("foot", "shin"))
            _displacements(
                _pairs(mask, active),
                *surface,
                body.pos[foot],
                body.delta[foot],
                body.delta[shin],
                0.002 * body.sk.leg,
                turns,
            )
        return None
    rotations, shift = _solve(
        body,
        s,
        *samples,
        planted=planted,
        pivot=pivot,
        turns=turns,
        surface=surface,
        rounds=8 if rolling else 4,
    )
    # 途中の骨や計算済みのつま先には、元の局所回転を保ったまま親の変化を伝えます。
    changed = set()
    for name in body.sk.order:
        if name in rotations:
            body.set(name, world=rotations[name])
        elif name in body.pos and body.parent(name) in changed:
            body.set(name, local=body.local.get(name))
        else:
            continue
        changed.add(name)
    return shift


def predict_contacts(body, s, planted, *, pivot=None):
    """検査処理は足裏の水平変位と最低点の高さを返します。処理は足を傾ける間も接地を追います。"""
    sk = body.sk
    samples = _samples(sk, s)
    surface = _surface(sk, s, samples) if pivot is not None and np.any(pivot) else samples
    if surface is None:
        return None
    p, q = samples if samples is not None else surface
    planted, active = _contact(body.n, planted, pivot)
    mask = planted & ~active
    foot, shin = (sk.roles[s + "_" + role] for role in ("foot", "shin"))
    ankle = body.pos[foot]
    shoe, lower = body.delta[foot], body.delta[shin]
    height = ankle[:, 2] + _bottom(surface[0], shoe, surface[1], lower)
    flat = np.zeros((body.n, 2))
    # Blender の実測に合わせ、検査処理はワールド座標で軸ごとに変位の中央値を取ります。
    anchors = np.maximum.accumulate(np.where(mask & ~np.r_[False, mask[:-1]], np.arange(body.n), 0))
    for sl in _blocks(body.n, len(p)):
        idx = np.flatnonzero(mask[sl]) + sl.start
        if not len(idx):
            continue
        ref = anchors[idx]
        xy = (ankle[idx] - ankle[ref]) @ sk.world[:2].T
        a = sk.world[:2] @ (shoe[idx] - shoe[ref])
        b = sk.world[:2] @ (lower[idx] - lower[ref])
        for j in range(2):
            diff = a[:, j] @ p.T + b[:, j] @ q.T
            xy[:, j] += np.median(diff, axis=1, overwrite_input=True)
        flat[idx] = xy
    drift = norm(flat)
    idx = _pairs(planted, active)
    if len(idx):
        # 処理は平らな区間の中央値の差と、支点を使う区間の変位をつなぎます。
        # 処理は境界をまたぐ滑りと、各区間内での逆向きの滑りの両方を検査します。
        diff = np.diff(flat, axis=0)
        diff[idx] = _displacements(idx, *surface, ankle, shoe, lower, 0.002 * sk.leg) @ sk.world[:2, :2].T
        for i, j in runs(planted):
            if active[i:j].any():
                drift[i + 1 : j] = np.maximum(drift[i + 1 : j], norm(np.cumsum(diff[i : j - 1], axis=0)))
        for i, j in runs(planted[:-1] & planted[1:] & (active[:-1] | active[1:])):
            drift[i + 1 : j + 1] = np.maximum(drift[i + 1 : j + 1], norm(np.cumsum(diff[i:j], axis=0)))
    return drift, height
