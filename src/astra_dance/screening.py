"""評価器は荷重の推定と、正面から見た形で採用を保留する区間を区別します。"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.ndimage import minimum_filter1d

from .kinematics import norm, unit
from .reference import runs

LIMITS = {
    "load": 0.10,
    "downward_force": 0.001,
    "flight": 0.0075,
    "obscured_arm": 0.18,
    "dropped_wrists": 0.18,
    "knee_spread": 0.75,
    "neutral_return": 0.45,
}
GUIDE = {
    "dropped_wrists": (
        "片脚で支える間、反対側の肘が横に張り、前腕と両手の指先が下がったまま、支える側の手が腰の近くに重なります。",
        "担当者は低い手を腿の外側へ払い、逆の肘を下げながら手を胸へ引く案と比べてください。",
        "upper_arm,forearm,hand",
        "担当者は、両手の脱力を見せる意図があるかを確認し、手を振り上げるまでの輪郭と袖が裾を通る位置を調べてください。",
    ),
    "downward_force": (
        "両足で立つ間、質量の配分を変えても推定重心が重力加速度を超えて下がりました。値は体重に対する下向きの力の比です。",
        "担当者は実寸と接地を確認し、腕を保ったまま腰を沈め始める時刻を早めてください。",
        "pelvis,thigh,chest",
        "担当者は腰の最高点から最低点までの時間と高低差を比べ、腕の合図が短くなっていないかを試写してください。",
    ),
    "load": (
        "足裏の大きさや身体の質量配分を変えても、床から力を受けると推定した位置が支持範囲の外に残ります。",
        "担当者は inspect-support で前の着地と腰が折り返す時刻を調べ、踏み出す位置か減速の始点を変えてください。",
        "pelvis,thigh,foot,chest",
        "担当者は足元と腰の動きを横から比較し、身体の移動距離と制動が弱まっていないかを確認してください。",
    ),
    "flight": (
        "両足が離れている間の推定重心が、重力だけで動く放物線から離れています。",
        "担当者はモデルの実寸と離着地を調べ、--dynamics on で試すか、空中で脚を引く量と時刻を変えてください。",
        "pelvis,foot,shin,hand",
        "担当者は踏み切りと着地を側面から半速で再生し、膝の急な伸びと重心の折り返しを調べてください。",
    ),
    "obscured_arm": (
        "正面では片手が反対側の肩を越えて前腕と重なります。両者の間には奥行きがあります。",
        "担当者は相手側の前腕を斜め上に開き、横切る手の通過点を下げた案と比較してください。意図した接触や交差は残せます。",
        "hand,forearm,chest",
        "担当者は正面と本番の画角で、手が反対側の肘をつかんだように見えないかを確認してください。",
    ),
    "knee_spread": (
        "両足を寄せて立つ間、正面で両膝の間隔だけが足首の間隔より大きく広がります。",
        "担当者は足の位置を左右に少し離し、膝とつま先を同じ方向に曲げられる向きで踏み直してください。",
        "foot,shin,thigh,pelvis",
        "担当者は前後の一歩も含めて全身を試写し、足幅を直したときの腰の移動量、靴底と衣装を確認してください。",
    ),
    "neutral_return": (
        "曲の途中で、両足を止めて両腕を体側へ下ろす似た姿勢が繰り返し現れました。",
        "担当者は片手を胸に残したまま、視線と反対の手を次の動作へ運ぶ案を試してください。意図した静止は維持できます。",
        "hand,chest,head",
        "担当者は該当する複数の休止を続けて再生し、動作が毎回同じ立ち姿から始まっていないかを確認してください。",
    ),
}


def _distance(p, a, b):
    v = b - a
    t = np.sum((p - a) * v, axis=1) / np.maximum(1.0e-12, norm(v) ** 2)
    return norm((p - a) - np.clip(t, 0.0, 1.0)[:, None] * v)


def _front(p, height):
    # 処理は体格に応じた固定の正面視点を使います。撮影時の実カメラは別に確認します。
    x = p["pelvis"][:, 0]
    origin = [0.5 * (x.max() + x.min()), 0.54 * height]
    distance = 2.12 * height
    roles = ("upper_arm", "hand", "tip", "forearm", "shin", "foot")
    result = {"pelvis": (p["pelvis"][:, [0, 2]] - origin) * distance / np.maximum(
        0.1 * height, distance + p["pelvis"][:, 1:2]
    )}
    for side in "lr":
        for role in roles:
            key = side + "_" + role
            pos = p[key]
            divisor = np.maximum(0.1 * height, distance + pos[:, 1:2])
            result[key] = (pos[:, [0, 2]] - origin) * distance / divisor
    return result


def _wrists(p, uv, width, on, facing, side, other, seconds, fps, emit):
    # 処理は片手が腰の近くに重なる瞬間と、反対の腕まで垂れた形が続く場合を分けます。
    upper = unit(p[side + "_forearm"] - p[side + "_upper_arm"])
    forearm = unit(p[side + "_hand"] - p[side + "_forearm"])
    fingers = unit(p[side + "_tip"] - p[side + "_hand"])
    opposite = unit(p[other + "_tip"] - p[other + "_hand"])
    palm = (uv[other + "_hand"] + uv[other + "_tip"]) * 0.5 - uv["pelvis"]
    raised = (upper[:, 0] * (1 if side == "l" else -1) > 0.70) & (upper[:, 2] > -0.4)
    down = (forearm[:, 2] < -0.70) & (fingers[:, 2] < -0.80) & (opposite[:, 2] < -0.25)
    near = (abs(palm[:, 0]) < width) & (abs(palm[:, 1]) < width * 0.5)
    for a, b in runs(facing & on[other] & ~on[side] & raised & down & near):
        if b - a >= max(2, int(np.ceil(seconds * fps))):
            peak = a + np.argmin(fingers[a:b, 2])
            emit("dropped_wrists", side + "_forearm", a, b, (b - a) / fps, "s", peak=peak)


def _poses(m, sk, on, turns, limits, metrics, emit):
    p, fps = m["positions"], m["fps"]
    uv = _front(p, sk.height)
    width = np.median(norm(uv["l_upper_arm"] - uv["r_upper_arm"]))
    if width < sk.height * 0.03:
        return
    facing = (uv["l_upper_arm"][:, 0] - uv["r_upper_arm"][:, 0] > 0.55 * width) & ~turns
    support = on["l"] & on["r"] & facing
    for k in m["plan"].get("kneels", ()):
        start = k["beat"] - k.get("lower", 1.0)
        end = k["beat"] + k.get("hold", 1.0) + k.get("rise", 1.0)
        support &= (m["beat"] < start) | (m["beat"] > end)
    neutral = support.copy()
    for side, other, direction in (("r", "l", 1.0), ("l", "r", -1.0)):
        _wrists(p, uv, width, on, facing, side, other, limits["dropped_wrists"], fps, emit)
        palm = (uv[side + "_hand"] + uv[side + "_tip"]) * 0.5
        world_palm = (p[side + "_hand"] + p[side + "_tip"]) * 0.5
        distance = _distance(palm, uv[other + "_forearm"], uv[other + "_hand"]) / width
        gap = _distance(world_palm, p[other + "_forearm"], p[other + "_hand"])
        crossed = direction * (palm[:, 0] - uv[other + "_upper_arm"][:, 0]) > 0
        hidden = facing & crossed & (gap > 0.06 * sk.height) & (distance < limits["obscured_arm"])
        for a, b in runs(hidden):
            if b - a >= max(2, round(fps / 6)):
                peak = a + np.argmin(distance[a:b])
                emit("obscured_arm", side + "_hand", a, b, distance[peak], "shoulder_width", peak=peak)
        arm = (p[side + "_hand"] - p[side + "_upper_arm"]) / sum(sk.arms[side])
        neutral &= (-arm[:, 2] > 0.68) & (abs(arm[:, 0]) < 0.66) & (abs(arm[:, 1]) < 0.55)
    feet = (uv["l_foot"][:, 0] - uv["r_foot"][:, 0]) / width
    excess = (uv["l_shin"][:, 0] - uv["r_shin"][:, 0]) / width - feet
    narrow = support & (feet > 0.15) & (feet < 1.0)
    for a, b in runs(narrow & (excess > limits["knee_spread"])):
        if b - a >= max(2, round(0.20 * fps)):
            peak = a + np.argmax(excess[a:b])
            emit("knee_spread", "knees", a, b, excess[peak], "shoulder_width", peak=peak)
    metrics["front_knee_spread_max"] = max(0.0, np.max(excess[narrow])) if narrow.any() else None

    # 一度の休止、曲頭、終止、静かなブレイクは繰り返しの判定から外します。
    beats = m["beat"]
    t = np.arange(m["frames"]) / fps
    for phrase in m["plan"]["phrases"]:
        if phrase["role"] in ("intro", "outro") or phrase["energy"] <= 0.05:
            neutral &= (beats < phrase["start"]) | (beats >= phrase["end"])
    rests = [
        (a, b)
        for a, b in runs(neutral & (t > 0.6) & (t < t[-1] - 0.6))
        if b - a >= max(2, int(np.ceil(limits["neutral_return"] * fps)))
    ]
    metrics["neutral_return_count"] = len(rests)
    if len(rests) > 1:
        for a, b in rests:
            emit("neutral_return", "arms", a, b, (b - a) / fps, "s", peak=(a + b - 1) // 2)


def _flight(m, sk, on, limits, metrics, emit):
    from .dynamic_support import _segments

    air = ~(on["l"] | on["r"])
    if not air.any():
        return
    scale = sk.rig.get("unit_scale", 1.0)
    residual = []
    for a, b in runs(air):
        if b - a < 3:
            continue
        p = {k: v[a:b] * scale for k, v in m["positions"].items()}
        center = _segments(p, sk.height * scale, m["fps"], 0.07, 0.0)[0]
        t = np.arange(b - a) / m["fps"]
        center[:, 2] += 0.5 * 9.80665 * t**2
        basis = np.column_stack((np.ones(len(t)), t))
        error = norm(center - basis @ np.linalg.lstsq(basis, center, rcond=None)[0]) / (sk.leg * scale)
        peak = np.argmax(error)
        residual.append(error[peak])
        if error[peak] > limits["flight"]:
            emit("flight", "body", a, b, error[peak], "leg", peak=a + peak)
    metrics["flight_residual_max_legs"] = max(residual, default=None)


def inspect(m, sk, limits, metrics, emit):
    from .dynamic_support import _readings, turn_mask

    r, on, _, _ = _readings(m, sk.rig.get("unit_scale", 1.0))
    turns = turn_mask(m)
    floor = r["floor"]
    standing = ~turns
    # 片膝や両膝も床についている場合、足だけで支えられるかは判定しません。
    for k in m["plan"].get("kneels", ()):
        standing &= (m["beat"] < k["beat"] - k.get("lower", 1.0)) | (
            m["beat"] > k["beat"] + k.get("hold", 1.0) + k.get("rise", 1.0)
        )
    width = max(1, round(m["fps"] / 30))
    both = minimum_filter1d(standing & on["l"] & on["r"], 2 * width + 1, mode="constant")
    pull = np.maximum(0.0, -r["vertical_upper"])
    metrics["downward_force_checked_frames"] = int(both.sum())
    metrics["downward_force_max_bw"] = np.max(pull[both]) if both.any() else None
    for a, b in runs(both & (pull > limits["downward_force"])):
        peak = a + np.argmax(pull[a:b])
        emit("downward_force", "pelvis", a, b, pull[peak], "body_weight", peak=peak)
    valid = np.isfinite(floor) & standing
    metrics["load_checked_frames"] = int(valid.sum())
    metrics["load_gap_max_legs"] = np.max(floor[valid]) if valid.any() else None
    for a, b in runs(valid & (floor > limits["load"])):
        if b - a >= max(2, round(0.10 * m["fps"])):
            peak = a + np.argmax(floor[a:b])
            emit("load", "pelvis", a, b, floor[peak], "leg", peak=peak)
    _flight(m, sk, on, limits, metrics, emit)
    _poses(m, sk, on, turns, limits, metrics, emit)


def selection(issues):
    """処理は明確な破綻と試写前に残る疑問を区別し、映像を見る前の自動採用を避けます。"""
    stops = [
        q for q in issues
        if q["level"] == "error" or q["code"] in LIMITS
        or (q["code"] == "collision" and q.get("frames_by_material", {}).get("surface", 0) > 0)
    ]
    if stops:
        status = "revise"
        action = "処理は自動採用を見送りました。担当者は diagnose で該当箇所を調べ、直した案を同じ画角で試写してください。"
    elif issues:
        status = "review"
        action = "担当者は指摘した箇所が意図した動作かを等速と半速で確認してください。"
    else:
        status = "preview"
        action = "担当者は等速で見せ場と前後のつながりを確認し、同じ条件で別の案と比べてから選んでください。"
    chosen = stops or issues
    return dict(
        status=status,
        reasons=dict(Counter(q["code"] for q in chosen)),
        frames=[q["frames"] for q in chosen[:5]],
        next=action,
    )
