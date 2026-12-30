"""制御処理は計画済みの関節位置と回転を、既存の IK リグの操作用チャンネルに変換します。"""

from __future__ import annotations

import itertools

import numpy as np

_LIMBS = {
    f"{side}_{joint}_pole": tuple(f"{side}_{part}" for part in chain)
    for side in "lr"
    for joint, chain in (
        ("elbow", ("upper_arm", "forearm", "hand")),
        ("knee", ("thigh", "shin", "foot")),
    )
}
_ENDPOINTS = {parts[-1] for parts in _LIMBS.values()}
_OWNERS = {parts[1] for parts in _LIMBS.values()}
_REQUIRED = set(_LIMBS) | _ENDPOINTS | {"pelvis"}
_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _norm(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def _inv(q):
    return q * (1.0, -1.0, -1.0, -1.0)


def _mul(a, b):
    """処理は実部を先頭に置く単位クォータニオンの積で、二つの回転を合成します。"""
    r, u = a[..., :1], a[..., 1:]
    s, v = b[..., :1], b[..., 1:]
    return np.concatenate(
        [r * s - np.sum(u * v, axis=-1, keepdims=True), r * v + s * u + np.cross(u, v)],
        axis=-1,
    )


def _rotate(q, v):
    t = 2.0 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def _continuous(q):
    magnitude = _norm(q)
    if not np.isfinite(magnitude).all() or (magnitude < 1.0e-9).any():
        raise ValueError(
            "モーションに無効な回転値があります。担当者は対象の回転を再生成してください。"
        )
    q = q / magnitude
    flip = np.sum(q[1:] * q[:-1], axis=-1) < 0
    q[1:] *= np.cumprod(np.where(flip, -1.0, 1.0))[:, None]
    return q


def _pole_offset(root, joint, tip, axes, pole_angle):
    """処理は IK が参照する方向と基準姿勢の関節の曲がり方との差を角度に換算します。"""
    axis = np.asarray(tip, dtype=float) - root
    length = float(np.linalg.norm(axis))
    if length < 1.0e-9:
        raise ValueError(
            "IK の基準姿勢で両端が重なります。担当者は IK の対象範囲を確認してください。"
        )
    axis /= length
    bend = np.asarray(joint, dtype=float) - root
    bend -= axis * np.dot(axis, bend)
    if np.linalg.norm(bend) < 1.0e-5 * length:
        raise ValueError(
            "IK の基準姿勢が一直線です。担当者は二節の制御用ボーンを対で指定するか、options.pole_angles_deg に補正角を指定してください。"
        )
    angle = np.deg2rad(pole_angle)
    ref = np.asarray(axes) @ [np.cos(angle), 0.0, np.sin(angle)]
    ref -= axis * np.dot(axis, ref)
    if np.linalg.norm(ref) < 1.0e-7:
        raise ValueError(
            "IK のポール角と基準軸が重なります。担当者は制約の角度を確認してください。"
        )
    return np.rad2deg(np.arctan2(np.dot(axis, np.cross(bend, ref)), np.dot(bend, ref)))


def _pole(start, middle, end, radius, offset_degrees=0.0, reference=None):
    """処理は上下肢の両端を結ぶ直線に対して、関節が曲がる側にポールを置きます。"""
    line = end - start
    distance = _norm(line)
    if radius <= 0 or np.min(distance) < radius * 1.0e-7:
        raise ValueError(
            "IK の両端が重なっています。担当者は手足の目標を付け根から離してください。"
        )
    line = line / distance
    center = start + np.sum((middle - start) * line, axis=-1, keepdims=True) * line
    direction = middle - center
    if reference is not None:
        # 処理は二節の初期回転を指定した場合、その姿勢における IK の参照軸を使います。
        direction = radius * (
            reference - np.sum(reference * line, axis=-1, keepdims=True) * line
        )
    singular = _norm(direction)[:, 0] < radius * 1.0e-5
    valid = np.flatnonzero(~singular)
    for i in np.flatnonzero(singular):
        # 関節がほぼ伸び切るとき、処理は前の曲げ方向を現在の平面へ投影します。
        prev = (
            direction[i - 1]
            if i
            else (direction[valid[0]] if valid.size else np.zeros(3))
        )
        v = prev - np.dot(prev, line[i]) * line[i]
        if np.linalg.norm(v) < radius * 1.0e-6:
            seed = np.eye(3)[np.argmin(abs(line[i]))]
            v = seed - np.dot(seed, line[i]) * line[i]
        direction[i] = v
    direction = direction / _norm(direction)
    angle = np.deg2rad(offset_degrees)
    direction = np.cos(angle) * direction + np.sin(angle) * np.cross(line, direction)
    return center + radius * direction


def _chain(profile, pole):
    controls = profile["controls"]
    a, b, c = _LIMBS[pole]
    matches = [
        ik
        for ik in profile.get("ik", [])
        if ik.get("self_target")
        and ik.get("bone") == controls[c]
        and ik.get("pole") == controls[pole]
        and ik.get("chain") == 2
        and not ik.get("mute", False)
        and ik.get("influence", 0) >= 1.0 - 1.0e-6
        and not ik.get("rotation", False)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"対応表で {pole} の位置を解く二節 IK を一つに特定できません。担当者は inspect-rig で制約と対応表を確認してください。"
        )
    ik = matches[0]
    joint = ik["owner"]
    root = profile["bones"][joint]["parent"]
    if not root:
        raise ValueError(
            f"二節 IK の {joint} に親がありません。担当者は制約の対象を確認してください。"
        )
    if (a in controls or b in controls) and (
        controls.get(a) != root or controls.get(b) != joint
    ):
        raise ValueError(
            f"担当者は {a} と {b} を {root} と {joint} に対で指定するか、両方を controls から外してください。"
        )
    return ik, root, joint


def _validate(profile):
    controls = profile["controls"]
    if not isinstance(controls, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in controls.items()
    ):
        raise ValueError(
            "担当者は controls の各項目に役割名と制御用ボーン名を文字列で指定してください。"
        )
    missing = _REQUIRED - set(controls)
    if missing:
        raise ValueError(f"担当者は controls に {sorted(missing)} を追加してください。")
    if len(set(controls.values())) != len(controls):
        raise ValueError(
            "複数の役割が同じ制御用ボーンを参照しています。担当者は controls の重複を解消してください。"
        )
    for key, ctrl in controls.items():
        if ctrl not in profile["bones"]:
            raise ValueError(
                f"制御用ボーン {ctrl} がありません。担当者は controls の {key} を確認してください。"
            )
        if key not in _LIMBS and profile["roles"].get(key, key) not in profile["bones"]:
            raise ValueError(
                f"制御元 {key} がありません。担当者は役割か変形用ボーン名を指定してください。"
            )
    options = profile.get("options", {})
    if not isinstance(options, dict):
        raise TypeError("担当者は options に設定名と値の組を指定してください。")
    offsets = options.get("pole_angles_deg", {})
    if not isinstance(offsets, dict) or any(
        key not in _LIMBS or type(val) not in (float, int) or not -180 <= val <= 180
        for key, val in offsets.items()
    ):
        raise ValueError(
            "担当者は options.pole_angles_deg にポールの役割と −180 度から 180 度までの補正値を指定してください。"
        )
    for pole, (a, _, _) in _LIMBS.items():
        _chain(profile, pole)
        if a in controls and pole in offsets:
            raise ValueError(
                f"処理は {pole} の向きを初期姿勢から算出します。担当者は options.pole_angles_deg から {pole} を外してください。"
            )


def _curves(m, rest):
    p = m["rig"]
    controls = p["controls"]
    bones, roles = p["bones"], p["roles"]
    front = np.asarray(p["front"])
    basis = np.column_stack([np.cross([0.0, 0.0, 1.0], front), -front, [0.0, 0.0, 1.0]])
    origin = np.asarray(p["origin"])
    scale = np.mean(p["scale"])
    local = m["rotations"]
    overrides = p.get("options", {}).get("pole_angles_deg", {})
    count = m["frames"]
    identity = np.broadcast_to(_IDENTITY, (count, 4))
    deltas = {None: identity}

    def head(name):
        return np.asarray(bones[name]["head"])

    def position(role):
        return np.asarray(m["positions"][role]) @ basis.T + origin

    def rotation(name):
        if name not in deltas:
            parent = None if name == roles["pelvis"] else bones[name]["parent"]
            delta = rotation(parent)
            if name in local:
                delta = _mul(
                    _mul(delta, rest[name]),
                    _mul(np.asarray(local[name]), _inv(rest[name])),
                )
            deltas[name] = delta
        return deltas[name]

    def ancestors(name):
        while (name := bones[name]["parent"]) is not None:
            yield name

    # 処理は制御用ボーンと変形用ボーンの基準軸が異なる場合にも、ワールド座標系で同じ回転を与えます。
    poses = {}
    curves = {}
    for key, name in sorted(
        controls.items(), key=lambda pair: len(list(ancestors(pair[1])))
    ):
        ancestor = next((a for a in ancestors(name) if a in poses), None)
        parent, rest_pos = identity, head(name)
        if ancestor:
            parent, base = poses[ancestor]
            rest_pos = base + _rotate(parent, head(name) - head(ancestor))
        if key in _LIMBS:
            chain = _LIMBS[key]
            length = sum(
                np.linalg.norm(head(roles[b]) - head(roles[a]))
                for a, b in itertools.pairwise(chain)
            )
            ik, upper, lower = _chain(p, key)
            root, joint = bones[upper], bones[lower]
            offset = overrides.get(key, 0.0)
            reference = None
            if chain[0] in controls:
                angle = np.deg2rad(ik["pole_angle"])
                axis = np.asarray(root["axes"]) @ [np.cos(angle), 0.0, np.sin(angle)]
                reference = _rotate(rotation(roles[chain[0]]), axis)
            elif key not in overrides:
                offset = _pole_offset(
                    root["head"],
                    joint["head"],
                    joint["tail"],
                    root["axes"],
                    ik["pole_angle"],
                )
            target = _pole(
                *(position(j) for j in chain), length * 0.65, offset, reference
            )
            delta = parent
        else:
            source = roles.get(key, key)
            delta = rotation(source)
            target = rest_pos
            if key in _ENDPOINTS or key == "pelvis":
                # 処理は基準姿勢にある制御点と関節のずれを、現在の回転に合わせて移します。
                target = position(key) + _rotate(delta, head(name) - head(source))
            relative = _mul(_inv(parent), delta)
            q = _mul(_mul(_inv(rest[name]), relative), rest[name])
            curves[name, "rotation_quaternion"] = _continuous(q)
        if key in _REQUIRED:
            q = _mul(parent, rest[name])
            curves[name, "location"] = _rotate(_inv(q), target - rest_pos) / scale
        poses[name] = (delta, target)
    return curves


def set_controls(rig, m, add):
    """処理は既存の制約を変更せず、検査した制御用ボーンにだけ曲線を記録します。"""
    from mathutils import Matrix

    profile = m["rig"]
    _validate(profile)
    controls = profile["controls"]
    pb = rig.pose.bones
    for key, name in controls.items():
        bone = pb[name]
        if key in _REQUIRED and (
            bone.bone.use_connect
            or not bone.bone.use_local_location
            or any(bone.lock_location)
        ):
            raise ValueError(
                f"制御用ボーン {name} は三軸の局所移動を許可しません。担当者は {key} の対応を確認してください。"
            )
        if key not in _LIMBS and (
            not bone.bone.use_inherit_rotation or any(bone.lock_rotation)
        ):
            raise ValueError(
                f"制御用ボーン {name} は回転の継承か編集を制限しています。担当者は {key} の対応を確認してください。"
            )
        if any(
            not c.mute and c.influence > 0.0 and not (key in _OWNERS and c.type == "IK")
            for c in bone.constraints
        ):
            raise ValueError(
                f"制御用ボーン {name} に制約が作用します。担当者は直接操作できるボーンを選んでください。"
            )
    for pole, (_, _, tip) in _LIMBS.items():
        ik, _, owner = _chain(profile, pole)
        active = [
            c
            for c in pb[owner].constraints
            if c.type == "IK" and not c.mute and c.influence > 0.0
        ]
        if len(active) != 1 or not all(
            c.chain_count == 2
            and c.target == rig
            and c.pole_target == rig
            and c.influence >= 1.0 - 1.0e-6
            and not c.use_rotation
            and c.use_tail
            and c.use_location
            and c.subtarget == controls[tip]
            and c.pole_subtarget == controls[pole]
            and abs(np.rad2deg(c.pole_angle) - ik["pole_angle"]) < 1.0e-5
            for c in active
        ):
            raise ValueError(
                f"リグの有効な二節 IK と {tip}、{pole} の組が一致しません。担当者は制約の参照先と影響度、ポール角を確認し、inspect-rig で対応表を更新してください。"
            )
    rest = {
        name: np.array(Matrix(data["axes"]).to_quaternion(), dtype=np.float64)
        for name, data in profile["bones"].items()
    }
    curves = _curves(m, rest)
    for (name, key), values in curves.items():
        if key == "rotation_quaternion":
            pb[name].rotation_mode = "QUATERNION"
        add(pb[name], key, values)
