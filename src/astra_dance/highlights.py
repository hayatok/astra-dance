"""試写処理は振り付けの意図と生成後の動作を照合し、見直す時点を種類ごとに選びます。"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .assessment import hand_speeds
from .expression import CHANNELS, expression_tracks
from .motion import validate_motion
from .reference import norm, runs
from .rig import Skeleton


class _Point(NamedTuple):
    index: int
    target: str
    value: float
    unit: str
    reason: str
    rank: tuple


def _jumps(m, beat, sk):
    height = np.asarray(m["positions"]["pelvis"])[:, 2] * m["rig"].get("unit_scale", 1)
    air = ~(np.asarray(m["contact"]["l"], bool) | np.asarray(m["contact"]["r"], bool))
    for jump in m["plan"].get("jumps", []):
        end = jump["beat"]
        a, b = np.searchsorted(beat, [end - jump.get("air", 0.34), end])
        flying = np.flatnonzero(air[a:b]) + a
        if len(flying):
            i = flying[np.argmax(height[flying])]
            yield _Point(
                i,
                "pelvis",
                height[i],
                "m",
                "処理は跳躍で両足に接地予定がない間に骨盤が最も高くなる時点を選びました。",
                (height[i],),
            )


def _spins(m, beat, sk):
    p = m["positions"]
    axis = np.asarray(p["l_thigh"]) - np.asarray(p["r_thigh"])
    angle = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    speed = np.abs(np.rad2deg(np.gradient(angle)) * m["fps"])
    for spin in m["plan"].get("spins", []):
        start = spin["beat"]
        a = np.searchsorted(beat, start)
        b = np.searchsorted(beat, start + spin.get("duration", 2.5), side="right")
        if b - a < 2 or np.any(norm(axis[a:b, :2]) < 1e-8):
            continue
        i = a + np.argmax(speed[a:b])
        if speed[i] > 0:
            side = "左" if spin["side"] == "l" else "右"
            yield _Point(
                i,
                "pelvis",
                speed[i],
                "deg/s",
                f"処理は{side}足を最初の軸にする旋回で両股関節を結ぶ線の水平回転が最も速い時点を選びました。",
                (speed[i],),
            )


def _holds(m, beat, sk):
    # 処理は評価時と同じく肩から手までの位置を平滑化し、左右の速度を平均します。
    p, fps = m["positions"], m["fps"]
    hands = [np.asarray(p[s + "_hand"]) - p[s + "_upper_arm"] for s in "lr"]
    stage_speed, spin_speed = hand_speeds(m, np.stack(hands, axis=1) / sk.leg)
    times = m["plan"]["score"]["times"]
    grid = np.arange(len(times))
    min_hold = max(2, round(0.12 * fps))

    def frame(at):
        # 先頭に余白がある場合、処理は先頭フレームと最初の拍を区別します。
        return min(len(beat), int(np.ceil(np.interp(at, grid, times) * fps - 1e-8)))

    keys = m["plan"]["hands"]
    for j, key in enumerate(keys):
        rotating = key.get("hold_space") == "spin"
        speed = spin_speed if rotating else stage_speed
        hold = key.get("hold", 0)
        explicit = key.get("accent") or key.get("motif") == "cue"
        if not explicit and hold < 0.22:
            continue
        at = key["beat"]
        stop = min(at + hold, keys[j + 1]["beat"] if j + 1 < len(keys) else len(times) - 1)
        a, b = frame(at), frame(stop)
        if a >= len(beat):
            continue
        nearby = speed[frame(at - 1) : frame(at + 1)]
        threshold = max(0.16, 0.35 * np.quantile(nearby, 0.75))
        spans = runs(speed[a:b] <= threshold)
        if spans:
            left, right = max(spans, key=lambda pair: pair[1] - pair[0])
            i = a + (left + right - 1) // 2
            yield _Point(
                i,
                "hands",
                speed[i],
                "leg/s",
                ("処理は旋回を差し引き、肩に対する両手の平均速度が低い最長区間の中央を選びました。"
                 if rotating else "処理は保持の指定内で肩に対する両手の平均速度が低い最長区間の中央を選びました。"),
                (2 if right - left >= min_hold else 1, bool(explicit), right - left, -speed[i]),
            )
        elif explicit:
            yield _Point(
                a,
                "hands",
                speed[a],
                "leg/s",
                "処理は強調を指定した手の着点を選びました。処理は保持中の減速を確認できませんでした。",
                (0, hold, -speed[a]),
            )
    # 処理は保持の指定がない箇所でも、動いていた手が落ち着く期間を探します。
    first = frame(0)
    speed = stage_speed
    for a, b in runs(speed[first:] <= 0.16):
        if b - a < min_hold or a == 0:
            continue
        i = first + (a + b - 1) // 2
        yield _Point(
            i,
            "hands",
            speed[i],
            "leg/s",
            "処理は肩に対する両手の平均速度が下がってから低いまま続く区間の中央を選びました。",
            (2, False, b - a, -speed[i]),
        )


def _expressions(m, beat, sk):
    links = m["rig"].get("options", {}).get("channels", {})
    curves = m["plan"].get("expression", {}).get("curves", {})
    face = {"smile", "mouth", "brow", "look_x", "look_y", "blink_l", "blink_r"}
    for (name, link), track in zip(links.items(), expression_tracks(m), strict=True):
        if name in CHANNELS and name not in face:
            continue
        if sk.channel_info["expressions"][name]["owner"] != "astra" or not link.get("gain", 1):
            continue
        values = track["values"]
        # 処理は倍率と加算値を戻して強度を比較し、記録には実際の制御値を使います。
        strength = np.abs((values - link.get("bias", 0)) / link.get("gain", 1))
        if np.ptp(strength) < 1e-6:
            continue
        # 処理は強度の山の前後を合わせて 0.5 秒間平均し、瞬間的な変化への偏りを抑えます。
        broad = uniform_filter1d(strength, max(1, round(m["fps"] * 0.5)), mode="nearest")
        strongest = strength.max()
        peaks, _ = find_peaks(np.r_[-1, strength, -1])
        for i in peaks - 1:
            if strength[i] <= 0:
                continue
            yield _Point(
                i,
                name,
                values[i],
                link.get("unit", "property_value"),
                "処理は対応付けた表情の制御値が基準から大きく離れる時点を選びました。",
                (name in curves, strength[i] == strongest, broad[i], strength[i]),
            )


_KINDS = {"jump": _jumps, "spin": _spins, "hold": _holds, "expression": _expressions}


def _choose(groups, limit, fps):
    """処理は候補の少ない種類に先に枠を割り当て、次からは種類ごとに一つずつ選びます。"""
    order = list(groups)
    if limit >= len(order):
        order.sort(key=lambda kind: len({p.index for p in groups[kind]}))
    selected = {}
    gap = int(np.ceil(0.45 * fps))
    occupied = np.zeros(1 + max((p.index for points in groups.values() for p in points), default=0), bool)

    def save(kind, point):
        selected[point.index] = kind, point
        occupied[max(0, point.index - gap + 1) : point.index + gap] = True

    def reassign(kind, visited):
        # 初回の候補がすべて重なる場合、処理は先に選んだ種類の別の時点を探します。
        for point in groups[kind]:
            if point.index in visited:
                continue
            visited.add(point.index)
            if point.index not in selected or reassign(selected[point.index][0], visited):
                save(kind, point)
                return True
        return False

    for turn in range(limit):
        before = len(selected)
        for kind in order:
            if len(selected) == limit:
                return selected
            choices = [p for p in groups[kind] if p.index not in selected]
            if not choices:
                if not turn:
                    reassign(kind, set())
                continue
            spaced = [p for p in choices if not occupied[p.index]]
            if not spaced and turn:
                continue
            pool = spaced or choices
            if kind == "expression":
                seen = {p.target for k, p in selected.values() if k == kind}
                pool = [p for p in pool if p.target not in seen] or pool
            save(kind, pool[0])
        if len(selected) == before:
            break
    return selected


def select_highlights(motion, *, limit=8, kinds=None, frames=None):
    """処理は指定範囲の両端を含め、試写する時点と測定値をフレーム番号の昇順で返します。"""
    if type(limit) is not int or not 1 <= limit <= 96:
        raise ValueError("担当者は試写の選択数に 1 から 96 の整数を指定してください。")
    if kinds is None:
        kinds = list(_KINDS)
    if (
        not isinstance(kinds, (tuple, list))
        or not kinds
        or any(not isinstance(k, str) or k not in _KINDS for k in kinds)
    ):
        raise ValueError("担当者は jump、spin、hold、expression から試写の種類を一つ以上指定してください。")
    m = validate_motion(motion)
    if frames is None:
        frames = (1, m["frames"])
    if (
        not isinstance(frames, (tuple, list))
        or len(frames) != 2
        or not all(type(i) is int for i in frames)
        or not 1 <= frames[0] <= frames[1] <= m["frames"]
    ):
        raise ValueError(
            "担当者は動作に含まれる開始と終了のフレーム番号を 1 から数えて昇順で指定してください。"
        )
    beat = np.asarray(m["beat"])
    sk = Skeleton(m["rig"])
    groups = {}
    for kind in dict.fromkeys(kinds):
        candidates = [p for p in _KINDS[kind](m, beat, sk) if frames[0] <= p.index + 1 <= frames[1]]
        if candidates:
            groups[kind] = sorted(candidates, key=lambda p: p.rank, reverse=True)
    chosen = _choose(groups, limit, m["fps"])
    return [
        {
            "frame": int(i + 1),
            "beat": float(beat[i]),
            "kind": kind,
            "target": point.target,
            "value": round(float(point.value), 7),
            "unit": point.unit,
            "reason": point.reason,
        }
        for i, (kind, point) in sorted(chosen.items())
    ]
