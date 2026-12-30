"""測定処理は正面から見た姿勢の大きさ、腕と脚の使い分け、動きの緩急を区間ごとに記録します。"""

import itertools
from collections import deque
from numbers import Real

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .motion import validate_motion
from .reference import norm, runs

# 各組の左、右はダンサーから見た側を表します。先頭の顔を合わせて13点を囲みます。
PAIRS = ("upper_arm", "forearm", "hand", "thigh", "shin", "foot")
WIDTHS = ("wrist", "elbow", "knee", "ankle")


def _select(motion, start, end):
    total = len(motion["plan"]["score"]["times"]) - 1
    if end is None:
        end = total
    if (
        not all(isinstance(x, Real) and not isinstance(x, bool) and 0 <= x <= total for x in (start, end))
        or start >= end
    ):
        raise ValueError(
            f"担当者は開始拍と終了拍を0から{total}の範囲で、開始拍が終了拍より小さくなるように指定してください。"
        )
    beat = np.asarray(motion["beat"], float)
    times = motion["plan"]["score"]["times"]
    seconds = np.interp([start, end], np.arange(total + 1), times)
    first, last = np.minimum(len(beat), np.ceil(seconds * motion["fps"] - 1e-8).astype(int))
    if end == total:
        last = len(beat)
    if first >= last:
        raise ValueError("指定した拍の区間にはフレームがありません。担当者は区間を広げてください。")
    return int(first), beat[first:last], [float(start), float(end)]


def _geometry(positions, indices):
    face = "face" if "face" in positions else "head"
    keys = [face] + [s + "_" + role for role in PAIRS for s in "lr"]
    pts = np.stack([np.asarray(positions[k], float)[indices] for k in keys], axis=1)
    # 処理は骨盤の平行移動を取り除き、画面上の肩中点と骨盤中点の距離で長さをそろえます。
    pts -= pts[:, 7:9].mean(axis=1, keepdims=True)
    torso = pts[:, 1:3].mean(axis=1)
    h = float(np.median(norm(torso[:, [0, 2]])))
    t = float(np.median(norm(torso)))
    if not np.isfinite(t) or not t > 0 or h <= 1.0e-6 * t:
        raise ValueError(
            "処理は正面で胴の長さを測れません。担当者は肩と股関節の位置と測定区間を確認してください。"
        )

    def lengths(i):
        a, b, c = [pts[:, k : k + 2] for k in (i, i + 2, i + 4)]
        return np.median(norm(b - a) + norm(c - b), axis=0) / t

    proportions = {"arm_lr": lengths(1), "leg_lr": lengths(7), "front_ratio": h / t, "face_point": face}
    return pts[:, :, [0, 2]] / h, proportions


def _chain(points):
    """処理は左回りの頂点を残して凸包の片側をたどり、各辺と原点が作る三角形の符号付き倍面積を合計します。"""
    rows = np.arange(len(points))
    vertices = np.zeros_like(points)
    vertices[:, :2] = points[:, :2]
    top = np.ones(len(points), dtype=int)
    for j in range(2, points.shape[1]):
        new = points[:, j]
        active = rows
        while len(active):
            idx = top[active]
            last = vertices[active, idx]
            dx, dy = (last - vertices[active, idx - 1]).T
            ax, ay = (new[active] - last).T
            remove = active[dx * ay <= dy * ax]
            top[remove] -= 1
            active = remove[top[remove] > 0]
        top += 1
        vertices[rows, top] = new
    a = vertices[:, :-1]
    b = vertices[:, 1:]
    term = a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]
    return np.sum(np.where(np.arange(term.shape[1]) < top[:, None], term, 0.0), axis=1)


def _areas(xy):
    # 処理はアンドリューの単調鎖法で13点を囲む面積を求め、一度に確保する作業領域を制限します。
    result = np.empty(len(xy))
    for start in range(0, len(xy), 4096):
        block = xy[start : start + 4096]
        order = np.lexsort((block[..., 1], block[..., 0]), axis=1)
        points = np.take_along_axis(block, order[..., None], axis=1)
        result[start : start + len(block)] = 0.5 * abs(_chain(points) + _chain(points[:, ::-1]))
    return result


def _paths(xy):
    shoulders = xy[:, 1:3].mean(axis=1)
    hands = xy[:, 5:7]
    reach = norm(hands - xy[:, 1:3])

    def span(i):
        return abs(xy[:, i, 0] - xy[:, i + 1, 0])

    def tilt(i, minimum):
        # 処理は右下がりを正とし、横を向いて線が短くなった場面では角度の算出を保留します。
        dx, dz = (xy[:, i] - xy[:, i + 1]).T
        angle = np.degrees(np.arctan2(-dz * np.sign(dx), abs(dx)))
        return np.where(abs(dx) >= minimum, angle, np.nan)

    return {
        "area_h2": _areas(xy),
        "height": np.ptp(xy[:, :, 1], axis=1),
        "lean_deg": np.degrees(np.arctan2(shoulders[:, 0], shoulders[:, 1])),
        "shoulder_deg": tilt(1, 0.20),
        "hip_deg": tilt(7, 0.15),
        "face_x": xy[:, 0, 0],
        "hip_height": -xy[:, 11:13, 1].min(axis=1),
        "ankle_gap_y": abs(xy[:, 11, 1] - xy[:, 12, 1]),
        "width": np.stack([span(i) for i in (5, 3, 9, 11)], axis=1),
        "reach_lr": reach,
        "reach_gap": abs(reach[:, 0] - reach[:, 1]),
        "hand_y_lr": hands[:, :, 1] - shoulders[:, 1, None],
    }


def _change(area, beat, sign, mark):
    # 処理は直前1拍の最小値または最大値の候補を順番に保持します。
    waiting = deque()
    best = 0.0
    out = None
    for i, v in enumerate(area):
        while waiting and beat[i] - beat[waiting[0]] > 1.0000001:
            waiting.popleft()
        if waiting:
            j = waiting[0]
            gap = sign * (v - area[j])
            if gap > best:
                best = gap
                out = {"start": mark(j), "end": mark(i), "area_h2": [area[j], v]}
        while waiting and sign * (v - area[waiting[-1]]) <= 0:
            waiting.pop()
        waiting.append(i)
    return out if best >= 0.20 else None


def _switches(widths, fps, mark):
    smooth = gaussian_filter1d(widths, 0.035 * fps, axis=0, mode="nearest")
    winner = np.argmax(smooth, axis=1)
    ordered = np.sort(smooth, axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    winner[gap < 0.08] = -1
    borders = np.r_[0, 1 + np.flatnonzero(np.diff(winner)), len(winner)]
    previous = None
    candidates = []
    for a, b in itertools.pairwise(borders):
        part = winner[a]
        if part < 0 or b - a < max(2, int(np.ceil(0.10 * fps))):
            continue
        margin = float(gap[a:b].max())
        if previous is not None:
            old, stop, old_margin = previous
            if old != part and a - stop <= 0.35 * fps:
                item = dict(before=WIDTHS[old], after=WIDTHS[part], **mark(a))
                candidates.append((min(old_margin, margin), int(a), item))
        previous = (part, b, margin)
    # 処理は幅の差が両側で大きい切替を三つまで選び、時刻順に並べます。
    selected = sorted(candidates, key=lambda x: -x[0])[:3]
    return {"count": len(candidates), "examples": [row for _, _, row in sorted(selected, key=lambda x: x[1])]}


def _quiet(speed, fps, interval):
    # 処理は前後に速い動きがある静止候補を選び、全編が静止している場合を除きます。
    cutoff = min(0.50, 0.30 * float(np.quantile(speed, 0.90)))
    radius = round(0.50 * fps)
    candidates = []
    for a, b in runs(speed <= cutoff):
        if b - a < max(2, int(np.ceil(0.18 * fps))):
            continue
        adjacent = speed[max(0, a - radius) : min(len(speed), b + radius)].max()
        if adjacent >= max(0.40, 2.5 * cutoff):
            candidates.append((b - a, float(adjacent), a, b))
    if not candidates:
        return None
    _, peak, a, b = max(candidates, key=lambda r: (r[0], r[1]))
    return {**interval(a, b), "speed_limit": cutoff, "nearby_peak": peak}


def _round(data):
    if isinstance(data, dict):
        return {k: _round(v) for k, v in data.items()}
    if isinstance(data, (list, tuple, np.ndarray)):
        return [_round(v) for v in data]
    if isinstance(data, (float, np.floating)):
        return round(float(data), 4)
    if isinstance(data, np.integer):
        return int(data)
    return data


def shape_study(motion, *, start=0.0, end=None):
    """処理は start 拍から end 拍の直前までの位置記録を測り、正面の比較用の値と候補時刻を返します。"""
    validate_motion(motion)
    first, beat, requested = _select(motion, start, end)
    fps = motion["fps"]
    xy, body = _geometry(motion["positions"], slice(first, first + len(beat)))
    paths = _paths(xy)
    area = paths["area_h2"]
    smooth = gaussian_filter1d(xy, 0.035 * fps, axis=0, mode="nearest")
    speed = norm(np.gradient(smooth, axis=0)).mean(axis=1) * fps if len(beat) > 1 else np.zeros(1)

    def mark(i):
        return {"frame": first + int(i) + 1, "beat": beat[i]}

    def interval(a, b):
        return {
            "frames": [first + a + 1, first + b],
            "beats": [beat[a], beat[b - 1]],
            "seconds": (b - a) / fps,
        }

    def example(i):
        def line(name):
            angle = paths[name][i]
            return angle if np.isfinite(angle) else None

        return {
            **mark(i),
            "area_h2": area[i],
            "lean_deg": paths["lean_deg"][i],
            "shoulder_deg": line("shoulder_deg"),
            "hip_deg": line("hip_deg"),
            "face_x": paths["face_x"][i],
            "width": dict(zip(WIDTHS, paths["width"][i])),
            "reach_lr": paths["reach_lr"][i],
            "hand_y_lr": paths["hand_y_lr"][i],
            "hip_height": paths["hip_height"][i],
        }

    def span(x):
        finite = x[np.isfinite(x)]
        return np.quantile(finite, [0.10, 0.90]) if len(finite) else None

    ranges = {
        k: span(paths[k])
        for k in (
            "area_h2",
            "height",
            "hip_height",
            "face_x",
            "lean_deg",
            "shoulder_deg",
            "hip_deg",
            "reach_gap",
            "ankle_gap_y",
        )
    }
    ranges.update({key: span(paths["width"][:, j]) for j, key in enumerate(WIDTHS)})
    ranges["speed_h_s"] = span(speed)
    elevated = runs(paths["hand_y_lr"].min(axis=1) >= 0.40)
    asym = int(np.argmax(paths["reach_gap"]))
    fast = int(np.argmax(speed))
    return _round(
        {
            "schema": "astra.shape/1",
            "beats": requested,
            "frames": [first + 1, first + len(beat)],
            "fps": fps,
            "body": body,
            "p10_p90": ranges,
            "compact": example(np.argmin(area)),
            "expanded": example(np.argmax(area)),
            "expansion": _change(area, beat, 1, mark),
            "contraction": _change(area, beat, -1, mark),
            "switches": _switches(paths["width"], fps, mark),
            "unequal_reach": {**mark(asym), "reach_lr": paths["reach_lr"][asym]}
            if paths["reach_gap"][asym] > 0.10
            else None,
            "fast": {**mark(fast), "speed_h_s": speed[fast]} if speed[fast] > 0.1 else None,
            "still": _quiet(speed, fps, interval),
            "both_high": interval(*max(elevated, key=lambda r: r[1] - r[0])) if elevated else None,
            "note": "処理は位置記録の13点を正面に投影し、距離と面積をそれぞれ投影胴長とその2乗で割りました。担当者は候補時刻の前後を動画で確認してください。",
        }
    )
