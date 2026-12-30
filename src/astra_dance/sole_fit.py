"""脚の補正処理は、足首とすねの両方が動かす足裏の位置を予測します。"""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import T, aim, mv, norm, project, two_link, unit
from .tracks import lowpass


def _samples(sk, side):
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
    if row.get("status") != "weighted" or sk.rig.get("controls"):
        return None
    data = row.get("samples")
    # 解析器が保存する点数の上限を、数値配列を確保する前に確認します。
    if (
        not isinstance(data, (list, tuple, np.ndarray))
        or getattr(data, "ndim", 2) != 2
        or not 3 <= len(data) <= 2048
    ):
        raise ValueError(error)
    if row.get("vertices", len(data)) != len(data):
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
        or not np.ptp(raw[:, :2], axis=0).any()
        or np.any((raw[:, 3] < 0) | (raw[:, 3] > 1))
    ):
        raise ValueError(error)
    # 対応表はワールド座標で足首からの差を保存し、生成処理は正面をそろえた座標を使います。
    points = raw[:, :3] @ sk.world
    shin = points * raw[:, 3:4]
    return points - shin, shin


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


def _solve(body, side, p, q, *, stiffness=0.25, max_angle=10.0, smooth=0.025, rounds=4):
    sk = body.sk
    thigh, shin, foot = (sk.roles[side + "_" + k] for k in ("thigh", "shin", "foot"))
    hip, knee, ankle = (body.pos[k] for k in (thigh, shin, foot))
    thigh0, shin0, foot0 = (body.delta[k] for k in (thigh, shin, foot))
    pole = project(knee - hip, unit(ankle - hip))
    points = p + q
    # 目標は、足を一体で回したときの床からの高さです。離地中は足裏を床に引き寄せません。
    height = np.maximum(0.0, ankle[:, 2] + _bottom(points, foot0))
    tolerance = 0.002 * sk.leg
    axis = p - p.mean(axis=0)
    variance = np.var(points, axis=0).sum()
    prior = points.T @ axis / len(p) + np.eye(3) * stiffness * variance
    cross = q.T @ axis / len(p)
    target_center = mv(foot0, points.mean(axis=0))
    p_mean, q_mean = p.mean(axis=0), q.mean(axis=0)
    lower, shoe = shin0, foot0
    for _ in range(rounds):
        if max_angle:
            # 処理は各時刻の共分散を二つの定数行列から求め、鏡映を除いた回転を選びます。
            u, _, vh = np.linalg.svd(foot0 @ prior - lower @ cross)
            u[:, :, 2] *= np.sign(np.linalg.det(u @ vh))[:, None]
            vec = Rotation.from_matrix((u @ vh) @ T(foot0)).as_rotvec()
            vec *= np.minimum(1.0, np.deg2rad(max_angle) / np.maximum(norm(vec), 1.0e-12))[:, None]
            shoe = Rotation.from_rotvec(lowpass(vec, smooth, body.fps)).as_matrix() @ foot0
        delta = target_center - mv(shoe, p_mean) - mv(lower, q_mean)
        bottom = _bottom(p, shoe, q, lower)
        delta[:, 2] = height - bottom - ankle[:, 2]
        goal = ankle + lowpass(delta, smooth, body.fps)
        # 補正処理は、平滑化で接地直前や離地直後の高さが変わり過ぎるのを防ぎます。
        goal[:, 2] = np.clip(
            goal[:, 2], np.maximum(0.0, height - tolerance) - bottom, height + tolerance - bottom
        )
        new_knee, new_ankle = two_link(hip, goal, pole, sk.legs[side])
        lower = aim(ankle - knee, new_ankle - new_knee) @ shin0
    upper = aim(knee - hip, new_knee - hip) @ thigh0
    return {thigh: upper, shin: lower, foot: shoe}, goal - ankle


def fit_leg(body, s):
    """補正処理は片脚の回転を更新し、足首の目標位置に加える変位を各時刻について返します。"""
    samples = _samples(body.sk, s)
    if samples is None:
        return None
    rotations, shift = _solve(body, s, *samples)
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


def predict_contacts(body, s, planted):
    """検査処理は接地開始からの水平変位の中央値の長さと、全時刻の足裏最低点の高さを返します。"""
    sk = body.sk
    samples = _samples(sk, s)
    if samples is None:
        return None
    p, q = samples
    error = "担当者は各フレームの接地指定を 0 または 1 で入力してください。"
    try:
        mask = np.asarray(planted)
    except (ValueError, TypeError) as exc:
        raise ValueError(error) from exc
    if mask.shape != (body.n,) or mask.dtype.kind not in "buif" or not np.all((mask == 0) | (mask == 1)):
        raise ValueError(error)
    mask = mask.astype(bool, copy=False)
    foot, shin = (sk.roles[s + "_" + role] for role in ("foot", "shin"))
    ankle = body.pos[foot]
    shoe, lower = body.delta[foot], body.delta[shin]
    height = ankle[:, 2] + _bottom(p, shoe, q, lower)
    drift = np.zeros(body.n)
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
        drift[idx] = norm(xy)
    return drift, height
