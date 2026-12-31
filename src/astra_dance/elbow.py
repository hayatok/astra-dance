"""処理は保存済みの腕を肩と手首を結ぶ軸の周りで回し、手の向きを元に戻します。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import Body, T, dot, from_quat, limits, mv, norm, project, rotation_vector, to_quat, unit
from .rig import branch


def parameters(joint, degrees, forearm_share):
    if joint not in ("l_forearm", "r_forearm"):
        raise ValueError("担当者は --fix elbow の --joint に l_forearm または r_forearm を指定してください。")
    angle = np.asarray(degrees)
    if angle.shape not in ((), (1,)) or angle.dtype.kind not in "iuf" or not 0 < abs(angle.item()) <= 60:
        raise ValueError(
            "担当者は肘を回す角度を --degrees に ±60 度以内の 0 以外の数値で一つ指定してください。"
        )
    share = np.asarray(0.5 if forearm_share is None else forearm_share)
    if share.shape or share.dtype.kind not in "iuf" or not 0 <= share.item() <= 1:
        raise ValueError(
            "担当者は前腕が受け持つねじりの割合を --forearm-share に 0 から 1 で指定してください。"
        )
    return {"joint": joint, "degrees": float(angle.item()), "forearm_share": float(share.item())}


def _check_chain(sk, chain, edited):
    if sk.rig.get("controls"):
        raise ValueError(
            "肘の修正処理は制御用の骨を介した再生を検算できません。担当者は局所回転で動くリグを選んでください。"
        )
    for name in chain:
        bone = sk.bones[name]
        if bone.get("driven_rotation") or (name in edited and any(bone.get("locks", []))):
            raise ValueError(
                f"処理は骨 {name} の回転を直接変更できません。担当者はドライバーと回転のロックを確認してください。"
            )
        active = [
            c
            for c in bone["constraints"]
            if not c["mute"] and c["influence"] > 0 and c["type"] != "LIMIT_SCALE"
        ]
        if not bone["inherit_rotation"] or len(active) > 1 or (active and limits(bone) is None):
            raise ValueError(
                f"処理は骨 {name} の姿勢を検算できません。担当者は親の回転の継承と局所角度の制約を確認してください。"
            )


def _twist(rotation, axis):
    """処理は回転を表すクォータニオンのベクトル部分を指定軸に投影し、符号付きの角度を求めます。"""
    q = Rotation.from_matrix(rotation).as_quat(canonical=True)
    return 2 * np.arctan2(dot(q[:, :3], axis), q[:, 3])


def _difference(a, b):
    return np.rad2deg(Rotation.from_matrix(T(a) @ b).magnitude())


def adjust(out, sk, op, weight):
    """処理は編集対象のフレームだけで丸めた回転を再生し、検算を通った場合に出力用の複製を更新します。"""
    side = op["joint"][0]
    arm, fore, hand = (sk.roles[side + "_" + key] for key in ("upper_arm", "forearm", "hand"))
    path = branch(sk.bones, hand)
    _check_chain(sk, path, (arm, fore, hand) if op["forearm_share"] else (arm, hand))
    indices = np.flatnonzero(weight)
    before = Body(sk, out["root"][indices], out["fps"])
    after = Body(sk, before.root, before.fps)
    tracks = out["rotations"]
    length = sum(sk.arms[side])
    mm = 1000.0 * sk.rig.get("unit_scale", 1.0)

    def reject(mask, reason):
        if mask.any():
            frame = indices[np.flatnonzero(mask)[0]] + 1
            raise ValueError(f"処理は {frame} フレーム目で肘の修正を中止しました。{reason}")

    # 処理は骨の角度制限と、回転を小数点以下 8 桁に丸めた後の誤差を区別します。
    def replay(body, name, q):
        if q is None:
            body.set(name)
            return
        local = from_quat(q)
        body.set(name, local=local)
        if limits(sk.bones[name]):
            gap = _difference(local, body.local[name])
            reject(
                gap > 0.0002,
                f"骨 {name} が局所角度の制約にかかります。担当者は角度、配分か区間を変更してください。",
            )

    for name in path:
        replay(before, name, tracks[name][indices] if name in tracks else None)
    shoulder, elbow, wrist = (before.pos[name] for name in (arm, fore, hand))
    for role in (side + "_upper_arm", side + "_forearm", side + "_hand"):
        error = norm(np.asarray(out["positions"][role])[indices] - before.pos[sk.roles[role]])
        reject(
            error > 0.0001 * sk.leg,
            f"保存した {role} の位置が回転と一致しません。担当者は refine --fix refresh で位置を再計算してください。",
        )

    axis = unit(wrist - shoulder)
    radius = project(elbow - shoulder, axis)
    reject(
        np.minimum(norm(wrist - shoulder), norm(radius)) < 1.0e-5 * length,
        "肩と手首が重なるか、肘が回る円が小さすぎます。担当者は腕が曲がる区間を選んでください。",
    )
    angle = np.deg2rad(op["degrees"] * weight[indices]) * (1 if side == "l" else -1)
    orbit = rotation_vector(axis * angle[:, None])
    goal = shoulder + mv(orbit, elbow - shoulder)
    # 肘から手首に向かう軸の周りで前腕を回しても、手首の位置は変わりません。
    direction = unit(wrist - goal)
    total = _twist(T(orbit), direction)
    twist = total * op["forearm_share"]
    desired = {arm: orbit @ before.delta[arm], hand: before.delta[hand]}
    if op["forearm_share"]:
        desired[fore] = rotation_vector(twist[:, None] * direction) @ orbit @ before.delta[fore]

    changed = {}
    for name in path:
        q = tracks[name][indices] if name in tracks else None
        if name in desired:
            basis = sk.axes[name]
            local = basis.T @ T(after.inherited(name)) @ desired[name] @ basis
            updated = to_quat(local)
            updated[dot(updated, q if q is not None else np.array([1.0, 0.0, 0.0, 0.0])) < 0] *= -1
            q = changed[name] = np.round(updated, 8)
        replay(after, name, q)

    delta = norm(after.pos[hand] - wrist)
    orientation = _difference(after.delta[hand], before.delta[hand])
    actual = project(after.pos[fore] - shoulder, axis)
    measured = np.arctan2(dot(axis, np.cross(radius, actual)), dot(radius, actual))
    swivel_error = np.abs(np.rad2deg(measured - angle))
    reject(
        (delta > 1.0e-6 * length) | (orientation > 0.0002) | (swivel_error > 0.01),
        "処理は手首の位置と向き、肘の回転角を同時に保てません。担当者は角度、配分か区間を変更してください。",
    )

    carried = after.delta[fore] @ T(before.delta[fore])
    fore_twist = _twist(carried @ T(orbit), direction)
    wrist_twist = _twist(after.delta[hand] @ T(carried @ before.delta[hand]), direction)
    reject(
        np.rad2deg(np.maximum(abs(fore_twist - twist), abs(wrist_twist - (total - twist)))) > 0.0002,
        "処理は前腕と手首にねじりを指定どおりに配分できません。担当者は前腕の回転と制約を確認してください。",
    )

    for name, q in changed.items():
        if name not in tracks:
            tracks[name] = np.tile([1.0, 0.0, 0.0, 0.0], (len(weight), 1))
        tracks[name][indices] = q
    # 手と指の記録は元のまま残します。処理は腕の途中に役割を割り当てた骨も更新します。
    for key, name in sk.roles.items():
        lineage = branch(sk.bones, name)
        if arm in lineage[:-1] and hand not in lineage:
            for node in lineage:
                if node not in after.pos:
                    replay(after, node, tracks[node][indices] if node in tracks else None)
            values = out["positions"][key] = np.array(out["positions"][key], float)
            values[indices] = np.round(after.pos[name], 7)

    return {
        "frames": len(indices),
        "max_elbow_shift_mm": float(norm(after.pos[fore] - elbow).max() * mm),
        "max_wrist_shift_mm": float(delta.max() * mm),
        "max_hand_rotation_deg": float(orientation.max()),
        "max_swivel_error_deg": float(swivel_error.max()),
        "max_forearm_twist_deg": float(np.rad2deg(np.abs(fore_twist)).max()),
        "max_wrist_twist_deg": float(np.rad2deg(np.abs(wrist_twist)).max()),
    }
