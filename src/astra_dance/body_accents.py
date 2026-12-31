"""演者は手を一つの着点へ運ぶ間に、別の部位で短い音を強調できます。"""

from __future__ import annotations

import numpy as np

from .accents import _seconds
from .phrasing import BOUNDS

PARTS = ("shoulder", "chest", "knees", "nod")


def place(plan, scene, note, protected):
    """処理は曲の絶対拍を使い、前後の場面や保護した運動に強調を持ち越しません。"""
    times = plan["score"]["times"]
    a, b = scene["beats"]
    for mark in scene["rhythm"]:
        x = mark["beat"]
        if not a <= x < b:
            raise ValueError(
                f"担当者は rhythm の {x} 拍を含む場面に強調を移してください。対象の場面は {a} 拍から {b} 拍の直前までです。"
            )
        side = scene["side"]
        if mark.get("opposite"):
            side = "r" if side == "l" else "l"
        lo, hi = a, b
        for left, right in protected:
            if left <= x <= right:
                lo = hi = x
                break
            if right < x:
                lo = max(lo, right)
            if left > x:
                hi = min(hi, left)
        row = {"beat": x, "part": mark["part"], "side": side, "power": mark.get("power", 1)}
        t = _seconds(times, x)
        if t - _seconds(times, lo) < 0.11 or _seconds(times, hi) - t < 0.14:
            note.setdefault("rhythm", []).append(
                dict(
                    **row,
                    status="skipped",
                    reason="演者が構える時間か戻る時間が足りません。担当者は場面の端、合図、旋回や跳躍から音を離してください。",
                )
            )
            continue
        note.setdefault("rhythm", []).append(dict(**row, status="placed"))
        plan.setdefault("body_accents", []).append(dict(**row, span=[lo, hi]))


def validate_accents(plan, n):
    from .plan import _number

    marks = plan["body_accents"]
    if not isinstance(marks, list):
        raise TypeError("担当者は body_accents に演者が短い音を強調する動作を配列で指定してください。")
    for mark in marks:
        if not isinstance(mark, dict) or mark.get("part") not in PARTS or mark.get("side") not in ("l", "r"):
            raise ValueError(
                f"担当者は body_accents の part に {list(PARTS)} から部位を、side に l または r を指定してください。"
            )
        x = _number(mark.get("beat"), 0, n, "body_accents.beat")
        _number(mark.get("power", 1), 0.25, 1.35, "body_accents.power")
        span = mark.get("span", [0, n])
        if (
            not isinstance(span, list)
            or len(span) != 2
            or not _number(span[0], 0, n, "span.start") < x < _number(span[1], 0, n, "span.end")
        ):
            raise ValueError(
                f"担当者は {x} 拍の強調の前後に構えと戻りの時間を確保し、span に開始拍と終了拍を指定してください。"
            )


def _smooth(x):
    u = np.clip(x, 0.0, 1.0)
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


def _add_accent(additions, mark, times, seconds):
    t = _seconds(times, mark["beat"])
    a, b = (_seconds(times, x) for x in mark.get("span", [0, len(times) - 1]))
    side = mark["side"]
    other = "r" if side == "l" else "l"
    sign = 1 if side == "l" else -1
    part = mark["part"]
    lead, tail = {
        "knees": (0.234, 0.268),
        "shoulder": (0.158, 0.208),
        "chest": (0.184, 0.228),
        "nod": (0.139, 0.182),
    }[part]
    before, after = min(lead, t - a), min(tail, b - t)
    i, j = np.searchsorted(seconds, [t - before, t + after])
    if i >= j:
        return
    d = seconds[i:j] - t
    gain = mark.get("power", 1) * min(1.0, before / (0.8 * lead), after / (0.8 * tail))

    def pulse(delay=0.0):
        # 演者は短く逆向きに動いた後で音を強調し、行きより長い時間をかけて体を戻します。
        center = min(delay, 0.35 * after)
        u = (d - center) / np.where(d < center, before + center, after - center)
        attack = _smooth(1.0 + u / 0.76) * _smooth(1.0 - u)
        prepare = _smooth((u + 1.0) / 0.32) * _smooth((-0.28 - u) / 0.4)
        return gain * (attack - 0.155 * prepare)

    def add(field, value):
        if field not in additions:
            additions[field] = np.zeros(len(seconds))
        additions[field][i:j] += value

    hit = pulse()
    follow = pulse(0.039)
    if part == "shoulder":
        add(side + "_shrug", 13.0 * hit)
        add(side + "_protract", 6.5 * hit)
        add(other + "_shrug", -4.2 * follow)
        add("turn", -sign * 6.5 * hit)
        add("lean", -sign * 3.6 * follow)
        add("rib_side", -sign * 2.6 * follow)
    elif part == "knees":
        add("drop", 0.053 * hit)
        add("hinge", 2.6 * follow)
        add("pitch", 2.2 * follow)
    elif part == "chest":
        add("rib_front", -9.5 * hit)
        add("pitch", -6.3 * hit)
        for s in "lr":
            add(s + "_protract", -6.5 * follow)
        add("nod", 2.9 * follow)
    else:
        add("nod", 9.1 * hit)
        add("roll", -sign * 2.7 * follow)


def play(plan, beat, fields):
    """処理は秒単位で準備と戻りを配分し、部位ごとに元の姿勢との差を加えます。"""
    times = np.asarray(plan["score"]["times"])
    seconds = np.interp(beat, np.arange(len(times)), times)
    additions = {}
    for mark in plan["body_accents"]:
        _add_accent(additions, mark, times, seconds)
    for key, values in additions.items():
        fields[key] = np.clip(fields[key] + values, *BOUNDS[key])
