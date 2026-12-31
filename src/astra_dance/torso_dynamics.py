"""生成器は腕を下ろすときと大きく振り返るとき、腰、胸と頭の向きが変わる時間に差を付けます。"""

import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation

from .arm_dynamics import _between, _free_chain, _free_rotation
from .kinematics import Body, T, euler, norm


def _soften(angles, changed, fps, seconds=0.090):
    # 処理は列を腰寄りの背骨、胸、首、頭、成分を前傾・横傾・水平回転の順とします。
    # 呼び出し元は各骨の世界角度と、その角度に足す補正量を度で渡します。
    active = np.max(abs(changed), axis=(1, 2)) > 1.0e-7
    weight = (seconds * fps) ** 6
    for a, b in np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2):
        if a < 3 or b + 3 > len(angles) or b - a < 5:
            continue
        rows = b - a
        # 三階差分を二乗した罰則の正規方程式には、対角から三列先までに値が入ります。
        bands = np.zeros((4, rows))
        for j, value in enumerate((20.0, -15.0, 6.0, -1.0)):
            bands[j, : rows - j] = weight * value
        bands[0] += 1.0
        rhs = changed[a:b].copy()
        short = np.clip((0.625 - (rows + 1) / fps) / 0.16, 0.0, 1.0)
        rhs[:, :, 0] *= 1.0 + 1.6 * short**2 * (3.0 - 2.0 * short)
        rhs += weight * np.diff(angles[a - 3 : b + 3], n=6, axis=0)
        changed[a:b] = solveh_banded(bands, rhs.reshape(rows, -1), lower=True).reshape(rhs.shape)
    return changed


def _ease(x):
    u = np.clip(x, 0.0, 1.0)
    return u**3 * (10.0 + u * (6.0 * u - 15.0))


def _acceleration(rot, fps):
    velocity = Rotation.from_matrix(rot[1:] @ T(rot[:-1])).as_rotvec()
    return np.pad(np.rad2deg(norm(np.diff(velocity, axis=0))) * fps**2, (1, 1))


def _available(plan, beat, fps):
    keys = plan["hands"]
    free = (_between(keys, beat, "l", fps) > 0.0) & (_between(keys, beat, "r", fps) > 0.0)
    for turn in plan.get("spins", []):
        start = turn["beat"] - turn.get("prepare", 0.8) - 0.1
        end = turn["beat"] + turn.get("duration", 2.5) + turn.get("recover", 0.85) + 0.1
        free[(beat >= start) & (beat <= end)] = False
    for jump in plan.get("jumps", []):
        start = jump["beat"] - jump.get("air", 0.34) - jump.get("prepare", 0.78) - 0.1
        end = jump["beat"] + jump.get("recover", 0.72) + 0.1
        free[(beat >= start) & (beat <= end)] = False
    for i, key in enumerate(keys):
        if key.get("motif") in ("cue", "call", "end"):
            last = keys[i + 1]["beat"] if i + 1 < len(keys) else beat[-1]
            free[(beat >= key["beat"] - 0.1) & (beat <= last + 0.1)] = False
    gaze = np.zeros(len(beat), dtype=bool)
    for key in plan.get("body", []):
        if {"gaze", "roll", "nod"}.intersection(key):
            gaze[np.argmin(abs(beat - key["beat"]))] = True
    curves = plan.get("expression", {}).get("curves", {})
    for name, points in curves.items():
        if name.lower().startswith(("look", "gaze", "toward")):
            for when, value in points:
                if abs(value) > 0.02:
                    gaze[np.argmin(abs(beat - when))] = True
    edges = np.flatnonzero(np.diff(np.r_[False, free, False]))
    for first, last in edges.reshape(-1, 2):
        if first and last < len(beat) and (last + 1 - first) / fps >= 0.435 and not gaze[first:last].any():
            yield first - 1, last


def _directions(body, names, plan, beat, keep_gaze=False):
    sk, fps = body.sk, body.fps
    spine, chest, neck, head = names
    wrist = {s: body.pos[sk.roles[s + "_hand"]] for s in "lr"}
    rise = {s: (wrist[s] - body.pos[sk.roles[s + "_upper_arm"]])[:, 2] for s in "lr"}
    angles = np.stack([np.rad2deg(np.unwrap(euler(body.delta[k], "xyz"), axis=0)) for k in names], axis=1)
    changed = np.zeros_like(angles)
    a_chest = _acceleration(body.delta[chest], fps)
    a_neck = _acceleration(body.local[neck], fps)
    for a, b in _available(plan, beat, fps):
        # 腕を下ろす向きと横へ移る向きには、人物から見た左右を使います。
        dt, ix = (b - a) / fps, slice(a, b + 1)
        delta = angles[b] - angles[a]
        s = max("lr", key=lambda side: rise[side][a] - rise[side][b])
        drop = (rise[s][a] - rise[s][b]) / sk.height
        distance = max(norm(wrist[side][b] - wrist[side][a]) for side in "lr") / sk.height
        down = rise[s][a] > 0.055 * sk.height and drop > 0.20
        sweep = abs(delta[1, 2]) >= 23.0 and (
            (dt >= 0.52 and distance > 0.35) or (dt >= 0.64 and abs(delta[3, 2]) >= 24.0)
        )
        if not (down or sweep):
            continue
        # 補正の端は、変位、速度、加速度がすべてゼロになる曲線でつなぎます。
        speed = np.max(abs(np.diff(angles[ix, 1, 2]))) * fps
        strength = (1.0 - _ease((speed - 132.0) / 68.0)) * (1.0 - _ease((max(a_chest[ix]) - 850.0) / 370.0))
        strength *= 1.0 - _ease((max(a_neck[ix]) - 375.0) / 130.0)
        if strength < 0.01:
            continue
        front, turn = delta[:, 0], delta[:, 2]
        share = np.array([0.11, 0.57, 0.78, 1.0])
        pitch = -0.1875 * front * share / dt
        yaw = -0.16875 * turn * share / dt
        if down:
            pitch -= np.array([0.16, 0.65, 2.3, 3.9]) * min(1.0, drop / 0.31) * _ease((front[1] - 1.0) / 7.0)
            side = 1.0 if s == "l" else -1.0
        else:
            travel = body.root[b, 0] - body.root[a, 0]
            side = np.sign(travel) if abs(travel) > 0.047 * sk.height else np.sign(turn[1])
        margin = np.array([2.0, 6.0, 8.0, 10.0])[:, None]
        shift = margin * np.tanh(np.stack((pitch, np.zeros(4), yaw), axis=1) / margin)
        shift *= min(1.0, (dt / 0.61) ** 2)
        shift[:, 1] = side * min(1.0, (dt / 0.80) ** 2) * np.array([5.8, 7.6, 1.1, -6.9])
        t = np.linspace(0.0, 1.0, b - a + 1)
        changed[ix] = (strength * 64.0 * (t * (1.0 - t)) ** 3)[:, None, None] * shift
    changed[:, 2, :] = 0.50 * (changed[:, 1, :] + changed[:, 3, :])
    changed = _soften(angles, changed, fps)
    if keep_gaze:
        # 元の顔の前方を軸にした回転は、顔の向きから計算する視線の方向を変えません。
        q = body.delta[head] @ Rotation.from_euler("y", changed[:, 3, 1:2], degrees=True).as_matrix()
        changed[:, 3, :] = np.rad2deg(np.unwrap(euler(q, "xyz"), axis=0)) - angles[:, 3, :]
        changed[:, 2, :] = 0.50 * (changed[:, 1, :] + changed[:, 3, :])
    affected = norm(changed.reshape(len(beat), -1)) > 1.0e-7
    if not affected.any():
        return {}, affected
    wanted = {}
    for j, name in enumerate(names):
        wanted[name] = Rotation.from_euler(
            "xyz", angles[affected, j] + changed[affected, j], degrees=True
        ).as_matrix()
    # 背骨が腰から胸まで三本以上ある場合、処理は元の回転に加える量を補間します。
    torso = body.sk.spine[:-1]
    for j, name in enumerate(torso[1:-1], start=1):
        u = j / (len(torso) - 1)
        change = (1 - u) * changed[affected, 0] + u * changed[affected, 1]
        old = np.rad2deg(euler(body.delta[name][affected], "xyz"))
        wanted[name] = Rotation.from_euler("xyz", old + change, degrees=True).as_matrix()
    return wanted, affected


def follow(body, targets, plan, beat):
    """処理は鎖骨から両手を解いた後、変更した標本の上半身だけを解き直します。"""
    sk = body.sk
    if len(beat) < 6 or len(sk.spine) < 3 or sk.spine[-1] != sk.roles.get("neck"):
        return
    spine = [*sk.spine, sk.roles["head"]]
    pelvis = sk.roles["pelvis"]
    if any(body.parent(n) != p for n, p in zip(spine, [pelvis, *sk.spine])):
        return
    if not _free_rotation(sk, spine):
        return
    names = [spine[0], *spine[-3:]]
    if any(not _free_chain(body, s) or body.parent(sk.roles[s + "_collar"]) != names[1] for s in "lr"):
        return
    curves = plan.get("expression", {}).get("curves", {})
    keep_gaze = bool({"look_x", "look_y"}.intersection(curves))
    wanted, affected = _directions(body, names, plan, beat, keep_gaze)
    if not affected.any():
        return
    part = Body(sk, body.root[affected], body.fps)
    part.pos[pelvis] = body.pos[pelvis][affected]
    part.delta[pelvis] = body.delta[pelvis][affected]
    old = {}
    for s in "lr":
        arm = sk.roles[s + "_upper_arm"]
        wanted[arm] = body.delta[arm][affected]
        old[s] = body.pos[arm][affected]
    for name in sk.order:
        if name in wanted:
            part.set(name, world=wanted[name])
            full = body.local[name].copy()
            full[affected] = part.local[name]
            body.local[name] = full
        elif part.parent(name) in part.pos and part.parent(name) != pelvis:
            local = body.local.get(name)
            part.set(name, local=None if local is None else local[affected])
        else:
            continue
        for dst, src in ((body.pos, part.pos), (body.delta, part.delta)):
            value = dst[name].copy()
            value[affected] = src[name]
            dst[name] = value
    # 上腕の世界回転を保ち、肩が動いた距離を手の到達位置と補正前の目標にそれぞれ反映します。
    for s in "lr":
        delta = part.pos[sk.roles[s + "_upper_arm"]] - old[s]
        for key in (s + "_request", s + "_hand"):
            targets[key] = targets[key].copy()
            targets[key][affected] += delta
