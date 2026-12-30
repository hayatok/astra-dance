"""生成器は片膝を下げたときのすねと腿の長さから、腰の位置と膝を曲げる方向を求めます。"""

from __future__ import annotations

import numpy as np

from .kinematics import matrix, mv, norm, project, unit
from .rock import _lifts, changing_support
from .tracks import smooth


_LIMITS = {
    "lower": (1., .35, 4.), "rise": (1., .35, 4.), "hold": (1., .16, 8.),
    "height": (.06, .01, .21), "opening": (0., -36., 36.),
    "advance": (0., -.24, .24), "lateral": (0., -.24, .24), "tilt": (0., -24., 24.),
}


def validate_kneels(plan, n):
    """検証処理はかかとを上げたまま両足を動かさずに膝を下げられる時間を確認します。"""
    from .plan import _number

    track = plan.get("kneels", [])
    if not isinstance(track, list):
        raise ValueError("担当者は kneels に片膝を下げる動作の配列を指定してください。")
    if not track:
        return
    previous = 0.
    busy = changing_support(plan)
    lifts = list(_lifts(plan))
    for row in track:
        if not isinstance(row, dict) or row.get("side") not in ("l", "r"):
            raise ValueError("担当者は片膝を下げる側の side に l または r を指定してください。")
        if row.keys() - _LIMITS.keys() - {"side", "beat"}:
            raise ValueError("担当者は kneels の項目名を計画の仕様と照合してください。")
        for key, (value, low, high) in _LIMITS.items():
            _number(row.get(key, value), low, high, "kneels." + key)
        a = _number(row.get("beat"), 0, n, "kneels.beat")
        b = a + row.get("hold", 1.)
        start, end = a - row.get("lower", 1.), b + row.get("rise", 1.)
        if start < previous - 1.e-6 or end > n + 1.e-6:
            raise ValueError(f"担当者は {a:g} 拍の膝を下げる動作を前の動作と分け、立ち上がりまで曲に収めてください。")
        if any(u < end - 1.e-6 and v > start + 1.e-6 for _, u, v in busy):
            raise ValueError(f"担当者は {start:g}〜{end:g} 拍の片膝を下げる動作と、足の踏み替え、跳躍、回転を別の時間に置いてください。")
        if not any(s == row["side"] and u <= a + 1.e-6 and v >= b - 1.e-6 for s, u, v, *_ in lifts):
            raise ValueError(f"担当者は {a:g}〜{b:g} 拍で膝を下げる側のかかとが上がるように heel_lifts を指定してください。")
        if any(s != row["side"] and u - t < end - 1.e-6 and v + r > start + 1.e-6
               for s, u, v, t, r, *_ in lifts):
            raise ValueError(f"担当者は {start:g}〜{end:g} 拍で膝を下げない側のかかとを床に着けてください。")
        previous = end


def lower(sk, lo, root, hip, plan, beat):
    """処理は膝を足首からすねの長さだけ離し、股関節までの距離を保ちながら体幹を下げます。"""
    if not plan.get("kneels"):
        return
    weight = lo["kneel_weight"] = np.zeros(len(beat))
    for row in plan["kneels"]:
        side = row["side"]
        sign = 1 if side == "l" else -1
        down, up = row.get("lower", 1.), row.get("rise", 1.)
        a = row["beat"]
        b = a + row.get("hold", 1.)
        start, end = a - down, b + up
        if any(x < end - 1.e-6 and y > start + 1.e-6 for _, x, y, *_ in lo["events"]):
            raise ValueError(f"担当者は自動の足運びを確認し、{start:g}〜{end:g} 拍の間に両足を置いたままにしてください。")
        if np.diff(np.searchsorted(beat, [a - 1.e-7, b + 1.e-7]))[0] < 2:
            raise ValueError(f"担当者は {a:g} 拍で片膝を保つ時間を延ばすか、出力のフレームレートを上げてください。")
        span = slice(*np.searchsorted(beat, [start - .45, end + .23]))
        t = beat[span]
        u = smooth((t - start) / down) * smooth((end - t) / up)
        # 裾は、脚が曲がりきるよりも前から腿の動きに追従します。
        v = smooth((t - start + .45) / .67) * smooth((end + .23 - t) / .69)
        weight[span] = np.maximum(weight[span], v)
        lo["pitch"][span] += np.deg2rad(row.get("tilt", 0.)) * u
        hip[span] = matrix(lo["pitch"][span], lo["tilt"][span], lo["yaw"][span])
        offset = mv(hip[span], sk.point(side + "_thigh") - sk.pelvis)
        ankle = lo["ankle"][side][span]
        z = sk.leg * row.get("height", .06)
        thigh, shin = sk.legs[side]
        square = shin ** 2 - (ankle[:, 2] - z) ** 2
        yaw = lo["foot_yaw"][side][span]
        angle = yaw + np.deg2rad(sign * row.get("opening", 0.))
        radius = np.sqrt(np.maximum(0., square))
        knee = np.column_stack([ankle[:, 0] + np.sin(angle) * radius,
                                ankle[:, 1] - np.cos(angle) * radius, np.full(len(t), z)])
        delta = sk.leg * np.array([sign * row.get("lateral", 0.), row.get("advance", 0.), 0.])
        if norm(delta) >= thigh or (square[u > 0] <= 0).any():
            raise ValueError(f"脚の長さが {a:g} 拍の指定に足りません。担当者は膝の高さと腰の前後左右のずれを調整してください。")
        delta[2] = np.sqrt(thigh ** 2 - norm(delta) ** 2)
        target = knee + mv(matrix(z=yaw), delta) - offset
        root[span] += u[:, None] * (target - root[span])
        lo.setdefault("knee_goal", {}).setdefault(side, []).append((span, u, knee))


def anchor_pole(lo, side, start, ankle, pole):
    """処理は股関節と足首を結ぶ軸に垂直な面で、膝が向かう方向を指定した位置へ寄せます。"""
    for span, strength, center in lo.get("knee_goal", {}).get(side, []):
        axis = unit(ankle[span] - start[span])
        old = unit(project(pole[span], axis))
        new = unit(project(center - start[span], axis))
        turns = old + strength[:, None] * (new - old)
        if np.any((strength > 0.) & (norm(turns) < .17)):
            raise ValueError("膝を曲げる向きが途中で反転します。担当者は kneels の opening と足先の方向をそろえてください。")
        pole[span] = np.where((strength > 0.)[:, None], turns, pole[span])
    return pole
