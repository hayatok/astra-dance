"""提案器は指定した拍で腰の指示を小幅に変え、動作を再生成して副作用を調べます。"""

from __future__ import annotations

import math
from collections import Counter
from copy import deepcopy
from itertools import product

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.optimize import lsq_linear

from .corrections import track as correction_track
from .diagram import support_geometry
from .dynamic_support import _RADIUS, _limits, _physics, _segments, inspect_support
from .io import fingerprint
from .motion import _root, generate_motion, validate_motion
from .phrasing import BOUNDS
from .quality import DEFAULTS, evaluate, events
from .refine import motion_id, patch
from .rig import Skeleton, branch
from .tracks import layers, lower_body, timeline

_SCHEMA = "astra.support-edits/1"
_PLANTED = 0.0005
_SWING = 0.003
_MIN_GAIN = 0.005
_MAX_REMAINING = 0.92
_RULES = {
    "inset": ("footprints", 0.058, -0.08, 0.16, 0.060),
    "transfer": ("footprints", 0.44, 0.25, 0.70, 0.135),
    "shift": ("body", None, *BOUNDS["shift"], 0.075),
    "push": ("body", None, *BOUNDS["push"], 0.060),
}
_REASONS = {
    "outside": "処理は指定範囲外の動作に変化を検出しました。",
    "upper": "処理は骨盤を基準にした上半身の変化を検出しました。",
    "other": "処理は手足、頭、胴体を制御する骨のほかに、大きく回転した骨を検出しました。",
    "feet": "処理は接地の予定か足先の位置に変化を検出しました。",
    "travel": "処理は腰の移動幅、移動距離、速さの変化が大きい案を除きました。",
    "abrupt": "処理は腰の加速度か躍度が大きく増えた案を除きました。",
    "quality": "通常の検査が新しい問題か既存の問題の拡大を検出しました。",
    "extra": "補足検査で測定できる時刻が変わるか、新しい逸脱、既存の区間の悪化、候補の増加が生じました。",
    "weak": "補足検査で推定した逸脱の改善が小さいか、基本条件で悪化しました。",
    "invalid": "生成処理はこの案を対象のリグに適用できませんでした。",
}


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _interval(m, start, end):
    last = m["plan"]["phrases"][-1]["end"]
    if not (_finite(start) and _finite(end) and 0 <= start < end <= last and end - start <= 8.0):
        raise ValueError(
            f"担当者は 0〜{last} 拍の間で開始と終了を昇順に指定し、範囲を 8 拍以内にしてください。"
        )
    beat = np.asarray(m["beat"])
    a = int(np.searchsorted(beat, start))
    b = int(np.searchsorted(beat, end, side="right"))
    if b - a < 3:
        raise ValueError("担当者は候補の前後を含む 3 フレーム以上の範囲を指定してください。")
    return a, b


def _rebuild(m, plan):
    # 処理はリグ変換時と同じ順で既存の部分編集を再現します。
    from .channels import auxiliary_names
    from .motion import playback_settings
    source = m if auxiliary_names(m["rig"]) & m["rotations"].keys() else None
    result = generate_motion(plan, m["rig"], fps=m["fps"], preserve=source, **playback_settings(m))
    for op in m.get("changes", ()):
        result = patch(result, op)
    for k in m.keys() - result.keys() - {"pivot"}:
        result[k] = deepcopy(m[k])
    return result


def _same(m, q, mask):
    if not np.array_equal(np.asarray(m["root"])[mask], q["root"][mask]):
        return False
    for key in ("positions", "rotations", "targets", "contact", "pivot"):
        old, new = m.get(key, {}), q.get(key, {})
        if old.keys() != new.keys() or any(
            not np.array_equal(np.asarray(old[k])[mask], np.asarray(new[k])[mask]) for k in old
        ):
            return False
    left, right = m.get("constraints", {}), q.get("constraints", {})
    for bone in left.keys() | right.keys():
        old = correction_track(left.get(bone), m["frames"])
        new = correction_track(right.get(bone), q["frames"])
        if not np.array_equal(old[mask], new[mask]):
            return False
    return True


def _fields(m, start, end, peaks):
    # 処理は時刻の近い足と腰の指示から選び、長い曲でも候補の次元を制限します。
    selected = []
    for key, (track, default, lo, hi, span) in _RULES.items():
        options = []
        for index, row in enumerate(m["plan"].get(track, [])):
            when = row["beat"]
            original = row.get(key, default)
            if original is None or not start <= when <= end:
                continue
            center = when
            if track == "footprints":
                center -= row.get("air", 0.6) * (1.0 - row.get("transfer", 0.44))
            distance = min(abs(center - p) for p in peaks)
            if distance <= 1.65:
                options.append((distance, index, when, original))
        count = 6 if track == "footprints" else 4
        for _, index, beat, value in sorted(options)[:count]:
            selected.append(
                (
                    {"track": track, "index": index, "beat": beat, "key": key, "before": value},
                    max(-1.0, (lo - value) / span),
                    min(1.0, (hi - value) / span),
                    span,
                )
            )
    return selected


def _nearby_short(m, bounds, report):
    """処理は範囲全体の最大値を十分に下げるために調整が必要な、近くの短い逸脱を返します。"""
    a, b = bounds
    short = [(i - 1, j) for i, j in report["short_peaks"] if a < i and j <= b]
    if not short:
        return []
    focus = [
        m["beat"][r["peak_frame"] - 1]
        for r in report["reviews"]
        if a < r["frames"][0] and r["frames"][1] <= b
    ]
    if not focus:
        return []
    floor, usable = (report["trace"][k] for k in ("floor", "usable"))
    peak = max(floor[i] for i in range(a, b) if usable[i])
    nearby = []
    for i, j in short:
        f = max(range(i, j), key=floor.__getitem__)
        if floor[f] > peak - _MIN_GAIN and min(abs(m["beat"][f] - beat) for beat in focus) <= 2.0:
            nearby.append((f, i, j))
    return nearby


def _paired_steps(priority, lower, upper):
    """処理は二つの時刻で支えの推定位置を足元に近づける指示を組み合わせます。"""
    capacity = np.where(priority < 0.0, -priority * upper, -priority * lower)
    choices = np.argsort(-capacity, axis=1)[:, :4]
    for pair in product(*choices):
        strongest = pair == tuple(choices[:, 0])
        for factor in (2, 3) if strongest else (3,):
            params = np.zeros(len(lower))
            for row, col in zip(priority, pair):
                # 二つ目の時刻では、処理は最初の変更で生じる移動を差し引きます。
                remaining = factor * _MIN_GAIN + row @ params
                if remaining > 0 and abs(row[col]) > 0.0005:
                    params[col] = np.clip(params[col] - remaining / row[col], lower[col], upper[col])
            if np.max(priority @ params) <= -_MIN_GAIN:
                yield strongest, params


def _edited(plan, edits):
    # 処理は変更する行だけを複製し、元の計画に変更を加えません。
    copy = plan.copy()
    for edit in edits:
        track, i = edit["track"], edit["index"]
        if copy[track] is plan[track]:
            copy[track] = plan[track].copy()
        copy[track][i] = {**copy[track][i], edit["key"]: edit["after"]}
    return copy


def _linear_model(m, bounds, variables, report):
    """処理は腰の小さな変更が必要な支えの位置に与える影響を局所的に近似します。"""
    a, b = bounds
    fps, n = m["fps"], m["frames"]
    window = slice(max(0, a - fps), min(n, b + fps))
    local = slice(a - window.start, b - window.start)
    scale = report["summary"]["height_m"] / m["rig"]["height"]
    leg = report["summary"]["leg_m"]
    sk = Skeleton(m["rig"])
    _, t, _ = timeline(m["plan"], fps)
    if len(t) != n or not np.array_equal(np.round(t, 7), m["beat"]):
        raise ValueError("担当者は拍の時系列を元の計画から再生成してください。")
    p = {k: np.asarray(v[window], float) * scale for k, v in m["positions"].items()}
    on = {s: np.asarray(m["contact"][s][window], bool) for s in "lr"}
    pivot = {s: np.asarray(m.get("pivot", {}).get(s, np.zeros(n))[window]) for s in "lr"}
    edges = _limits(p, on, pivot) + _RADIUS * leg
    fields = layers(m["plan"], t, fps)
    options = m["settings"]

    def roots(plan):
        inputs = fields if plan.get("body") is m["plan"].get("body") else layers(plan, t, fps)
        lo = lower_body(plan, sk, t, fps, inputs, support=options.get("support", "early"))
        return _root(sk, lo, fps, options.get("reach", True), options.get("pace", "adaptive"))[0]

    def needed(points):
        c, v, h = _segments(points, report["summary"]["height_m"], fps, 0.07, 0.0)
        r = _physics(
            c,
            v,
            h,
            edges,
            on["l"] | on["r"],
            leg,
            fps,
            max(2, round(0.12 * fps)),
            max(1, round(0.07 * fps)),
            compare=False,
        )
        return np.column_stack([r["required_x"], r["required_y"]])[local]

    reference = roots(m["plan"])
    required = needed(p)
    basis, response, accepted = [], [], []
    for row, lower, upper, step in variables:
        amount = 0.4 if upper >= 0.4 else -0.4
        edit = {**row, "after": row["before"] + amount * step}
        try:
            delta = (roots(_edited(m["plan"], [edit])) - reference) * scale
        except ValueError:
            continue
        if np.any(np.abs(delta[:a]) > 1.0e-9 * leg) or np.any(np.abs(delta[b:]) > 1.0e-9 * leg):
            continue
        # この近似では足を固定し、膝に腰の変化量の半分を与えます。採否の判定では両脚を解き直します。
        change = delta[window]
        altered = {
            k: v
            if k.endswith(("_foot", "_heel", "_ball", "_toe"))
            else v + change * (0.5 if k.endswith("_shin") else 1.0)
            for k, v in p.items()
        }
        d = np.nan_to_num(needed(altered) - required, nan=0.0) / amount
        if np.max(np.abs(d)) < 0.0005:
            continue
        accepted.append((row, lower, upper, step))
        basis.append(delta[a:b, :2] / (amount * leg))
        response.append(d)
    if not accepted:
        return None
    return accepted, np.stack(basis, axis=2), np.stack(response, axis=2)


def _trials(m, bounds, model, report):
    a, b = bounds
    variables, basis, response = model
    trace = report["trace"]
    valid = np.asarray(trace["usable"][a:b])
    floor = np.asarray(trace["floor"][a:b], float)
    pressure = np.asarray(trace["pressure"][a:b], float)
    excess = np.array([trace["excess_x"][a:b], trace["excess_y"][a:b]], float).T
    excess[~valid] = 0.0
    base = np.nan_to_num(pressure, nan=0.0)
    active = valid & (floor > report["settings"]["threshold_legs"])
    near = maximum_filter1d(active, 2 * max(1, round(0.07 * m["fps"])) + 1)
    weight = np.where(active, 1.0, np.where(near, 0.65, 0.18))[:, None] * valid[:, None]
    target = -excess * np.clip(1.0 - 0.045 / np.maximum(base, 0.045), 0.0, 1.0)[:, None] * near[:, None]
    speed = np.gradient(basis, axis=0) * m["fps"]
    acceleration = np.gradient(speed, axis=0) * m["fps"]
    cols = len(variables)
    # 処理は従来の指摘がある時刻で、腰が支持脚からさらに離れる案の優先順位を下げます。
    _, nearest, dist, length = support_geometry(m["positions"], m["contact"], m.get("pivot"))
    offset = (np.asarray(m["positions"]["pelvis"][a:b])[:, :2] - nearest[a:b]) / length
    ratio = dist[a:b] / length
    protect = ratio > DEFAULTS["support"] - 0.012
    normal = offset[protect] / ratio[protect, None]
    prior = np.einsum("ij,ijk->ik", normal, basis[protect]) * 13.0
    # 処理は足元の見込みの誤差と、腰の変位、速度、加速度の変更を同時に小さくします。
    design = np.vstack(
        [
            x.reshape(-1, cols)
            for x in (response * weight[:, :, None], basis * 0.85, speed * 0.075, acceleration * 0.005)
        ]
    )
    design = np.vstack([design, np.eye(cols) * 0.032, prior])
    rhs = np.zeros(len(design))
    rhs[: 2 * len(target)] = (target * weight).ravel()
    if len(prior):
        rhs[-len(prior) :] = -0.035
    lower = np.asarray([row[1] for row in variables])
    upper = np.asarray([row[2] for row in variables])
    tried = {}
    left = max(0, a - 3)
    source = np.asarray(m["positions"]["pelvis"][left : b + 3], float)[:, :2] / length
    scopes = [(i - left, j - left) for i, j in _windows(m, bounds, report)]
    reference = [_trajectory(source, w, m["fps"]) for w in scopes]
    minimum = max(2, round(0.083 * m["fps"]))
    old = events(ratio > DEFAULTS["support"], minimum=minimum)
    seen = set()
    peaks = np.array([v["peak_frame"] - 1 - a for v in report["reviews"] if a < v["peak_frame"] <= b])
    outward = excess[peaks] / np.maximum(base[peaks, None], 0.001)
    influence = np.einsum("ij,ijk->ik", outward, response[peaks])
    joint = _nearby_short(m, bounds, report)
    if joint:
        focus = [
            r["peak_frame"] - 1 - a for r in report["reviews"] if a < r["frames"][0] and r["frames"][1] <= b
        ]
        short = [f - a for f, _, _ in joint]
        pair = [max(indices, key=floor.__getitem__) for indices in (focus, short)]
        axes = excess[pair] / np.maximum(base[pair, None], 0.001)
        priority = np.einsum("ij,ijk->ik", axes, response[pair])

    def add(x):
        params = np.clip(x, lower, upper)
        changes = []
        for idx, (row, _, _, span) in enumerate(variables):
            after = round(float(row["before"] + params[idx] * span), 4)
            if abs(after - row["before"]) < 0.002:
                params[idx] = 0.0
                continue
            changes.append({**row, "after": after})
        if not changes or len(changes) > 6:
            return
        key = fingerprint(changes)
        if key in seen:
            return
        seen.add(key)
        # 処理は主な運動の広さと速さを維持できる見込みがある案から優先して全身を再計算します。
        predicted = source.copy()
        dx = basis @ params
        predicted[a - left : b - left] += dx
        gaps = np.linalg.norm(offset + dx, axis=1)
        if any(
            not any(u <= i and j <= v and gaps[i:j].max() <= ratio[u:v].max() + 0.0005 for u, v in old)
            for i, j in events(gaps > DEFAULTS["support"], minimum=minimum)
        ):
            return
        if any(_preserved(old, _trajectory(predicted, w, m["fps"])) for old, w in zip(reference, scopes)):
            return
        penalty = float(np.linalg.norm(design @ params - rhs)) + 0.002 * len(changes)
        # 処理は複数の区間に指摘があるときに、ある区間だけを悪化させる案の順位を下げます。
        penalty += 6.0 * float(np.maximum(influence @ params, 0.0).sum())
        if joint:
            penalty += 12.0 * float(np.maximum(priority @ params + _MIN_GAIN, 0.0).sum())
        tried[key] = (penalty, changes, params)
        return changes, predicted

    groups = [np.ones(cols, bool)]
    for track in ("footprints", "body"):
        groups.append(np.array([v[0]["track"] == track for v in variables]))
    groups.append(np.array([v[0]["key"] == "transfer" for v in variables]))
    for group in groups:
        if not group.any():
            continue
        # 処理は効果の大きい指示から順に選び、同時に変更する指示を最大 6 件に抑えます。
        chosen = np.zeros(cols)
        active_cols = np.zeros(cols, bool)
        for _ in range(min(6, int(group.sum()))):
            gain = np.abs((rhs - design @ chosen) @ design) / np.linalg.norm(design, axis=0)
            gain[~group | active_cols] = -1.0
            active_cols[np.argmax(gain)] = True
            chosen[active_cols] = lsq_linear(
                design[:, active_cols], rhs, bounds=(lower[active_cols], upper[active_cols])
            ).x
            for factor in (1.0, 0.76, 1.18, 0.60, 0.47, 0.35, 0.24, 0.16):
                add(chosen * factor)
        for i in np.flatnonzero(group):
            x = np.zeros(cols)
            col = design[:, i]
            x[i] = (col @ rhs) / (col @ col)
            for factor in (1.0, 0.75, 0.45, 0.25):
                add(np.clip(x, lower, upper) * factor)
    if len(peaks) > 1:
        # 処理は一つの指示で改善する箇所が異なる場合に、前後の指示を組み合わせて再評価します。
        chosen = []
        for _, rows, x in sorted(tried.values(), key=lambda pair: pair[0]):
            if len(rows) != 1 or any(np.any(y * x) for y in chosen):
                continue
            chosen.append(x)
            if len(chosen) >= 4:
                break
        for j, x in enumerate(chosen):
            for y in chosen[j + 1 :]:
                for factor in (0.5, 0.75, 1.0):
                    pair = factor * (x + y)
                    add(pair)
                    # 残るピークを調べ、別の時刻の指示で支えの位置を少しだけ逆側に移す案も作ります。
                    at = int(np.argmax(influence @ pair))
                    if influence[at] @ pair < -0.001:
                        continue
                    for idx in np.argsort(-np.abs(influence[at]))[:6]:
                        if pair[idx] or abs(influence[at, idx]) < 0.004:
                            continue
                        candidate = pair.copy()
                        candidate[idx] = -np.sign(influence[at, idx]) * max(0.04, 0.003 / variables[idx][-1])
                        add(candidate)
    # 処理は少数の指示で済む案と、移動幅や速さの変化を抑えた案を選びます。
    paired = []
    if joint:
        alternatives = []
        for strongest, params in _paired_steps(priority, lower, upper):
            proposal = add(params)
            if not proposal:
                continue
            changes, predicted = proposal
            if strongest:
                paired.append(changes)
                continue
            before, after = reference[0], _trajectory(predicted, scopes[0], m["fps"])
            cost = sum(
                abs(after[k] - before[k]) / max(0.12, before[k])
                for k in ("width_legs", "depth_legs", "path_legs", "speed_legs_s")
            )
            alternatives.append((cost, changes))
        if alternatives:
            paired.insert(0, min(alternatives, key=lambda item: item[0])[1])
    ordered = [edits for _, edits, _ in sorted(tried.values(), key=lambda pair: pair[0])]
    # 処理は複数の指示を変える上位案とともに、少数の指示で済む案も試します。
    result = []
    for low, high in ((1, 6), (1, 2), (3, 4), (1, 1), (5, 6)):
        first = next((x for x in ordered if low <= len(x) <= high and x not in result), None)
        if first:
            result.append(first)
    if paired:
        result = (
            result[:1]
            + [x for x in paired if x not in result[:1]]
            + [x for x in result[1:] if x not in paired]
        )
    return result + [x for x in ordered if x not in result]


def _windows(m, bounds, report):
    a, b = bounds
    windows = [bounds]
    margin = round(0.28 * m["fps"])
    for event in report["reviews"]:
        i, j = event["frames"]
        if a < event["peak_frame"] <= b:
            windows.append((max(a, i - 1 - margin), min(b, j + margin)))
    for _, i, j in _nearby_short(m, bounds, report):
        windows.append((max(a, i - margin), min(b, j + margin)))
    return windows


def _trajectory(x, bounds, fps):
    a, b = bounds
    path = x[a:b]
    values = {
        "width_legs": float(np.ptp(path[:, 0])),
        "depth_legs": float(np.ptp(path[:, 1])),
        "path_legs": float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
    }
    for label in ("speed_legs_s", "acceleration_legs_s2", "jerk_legs_s3"):
        x = np.gradient(x, axis=0) * fps
        values[label] = float(np.linalg.norm(x[a:b], axis=1).max())
    return values


def _dynamics(m, bounds, leg):
    a, b = bounds
    left = max(0, a - 3)
    x = np.asarray(m["positions"]["pelvis"][left : b + 3], float)[:, :2] / leg
    return _trajectory(x, (a - left, b - left), m["fps"])


def _round(row):
    return {k: round(float(v), 6) if isinstance(v, float) else v for k, v in row.items()}


def _measure(report, bounds):
    a, b = bounds
    trace = report["trace"]
    used = np.asarray(trace["usable"][a:b])
    threshold = report["settings"]["threshold_legs"]
    floor = np.asarray(trace["floor"][a:b], float)[used]
    pressure = np.asarray(trace["pressure"][a:b], float)[used]
    return {
        "review_frames": [r["frames"] for r in report["reviews"] if a < r["peak_frame"] <= b],
        "short_frames": [f for f in report["short_peaks"] if a < f[1] and f[0] <= b],
        "lower_peak_legs": float(floor.max()) if len(floor) else None,
        "nominal_peak_legs": float(pressure.max()) if len(pressure) else None,
        "excess_sum_legs": float(np.maximum(0.0, floor - threshold).sum()),
        "sensitive_frames": int(
            np.sum((floor <= threshold) & (np.asarray(trace["ceiling"][a:b], float)[used] > threshold))
        ),
    }


def _changed_positions(m, q, leg):
    root = np.subtract(q["positions"]["pelvis"], m["positions"]["pelvis"])
    maximums = {
        "pelvis_legs": float(np.linalg.norm(root, axis=1).max() / leg),
        "upper_relative_legs": 0.0,
        "planted_legs": 0.0,
        "swing_legs": 0.0,
    }
    for part, new in q["positions"].items():
        if part.endswith(("_thigh", "_shin")):
            continue
        delta = np.subtract(new, m["positions"][part])
        if part.endswith(("_foot", "_heel", "_ball", "_toe")):
            on = np.asarray(m["contact"][part[0]], bool)
            length = np.linalg.norm(delta, axis=1) / leg
            for mask, name in ((on, "planted_legs"), (~on, "swing_legs")):
                maximums[name] = max(maximums[name], float(length[mask].max(initial=0.0)))
        else:
            maximums["upper_relative_legs"] = max(
                maximums["upper_relative_legs"], float(np.linalg.norm(delta - root, axis=1).max() / leg)
            )
    # 手首や指の回転は、関節の位置だけを比較しても違いが表れない場合があります。
    lower = {m["rig"]["roles"][s + "_thigh"] for s in "lr"}
    ends = {m["rig"]["roles"][role] for role in ("head", "l_hand", "r_hand")}
    upper = {k for bone in ends for k in branch(m["rig"]["bones"], bone)}
    maximums.update(upper_rotation_deg=0.0, other_rotation_deg=0.0)
    for name, after in q["rotations"].items():
        chain = branch(m["rig"]["bones"], name)
        if lower.intersection(chain):
            continue
        key = "upper_rotation_deg" if name in upper or ends.intersection(chain) else "other_rotation_deg"
        before = np.asarray(m["rotations"][name])
        sign = np.where((before * after).sum(axis=1) < 0.0, -1.0, 1.0)
        peak = float(np.linalg.norm(after - sign[:, None] * before, axis=1).max())
        maximums[key] = max(maximums[key], math.degrees(4.0 * math.asin(min(1.0, 0.5 * peak))))
    return maximums


def _preserved(old, new):
    axis = "width_legs" if old["width_legs"] >= old["depth_legs"] else "depth_legs"
    if old[axis] > 0.12 and all(new[k] < 0.97 * old[k] for k in (axis, "path_legs", "speed_legs_s")):
        return "travel"
    for key in ("width_legs", "depth_legs", "path_legs", "speed_legs_s"):
        if new[key] < old[key] - max(0.015, 0.07 * old[key]) or new[key] > old[key] + max(
            0.025, 0.10 * old[key]
        ):
            return "travel"
    for key, margin in (("acceleration_legs_s2", 0.12), ("jerk_legs_s3", 1.0)):
        if new[key] > old[key] * 1.08 + margin:
            return "abrupt"
    return None


def _regression(previous, current):
    # 処理は問題の件数に加えて部位、フレーム、測定値を比較し、別の箇所への問題の移動を調べます。
    if len(current) > len(previous):
        return True
    for item in current:
        a, b = item["frames"]
        matches = [
            q
            for q in previous
            if (q["code"], q["part"], q["level"]) == (item["code"], item["part"], item["level"])
            and q["frames"][0] <= a
            and b <= q["frames"][1]
        ]
        if not matches:
            return True
        if all(
            abs(item["value"] - item["threshold"]) > abs(q["value"] - q["threshold"]) + 1.0e-6
            for q in matches
        ):
            return True
    return False


def _verify(m, q, bounds, report, baseline, leg, height):
    a, b = bounds
    outside = np.ones(m["frames"], bool)
    outside[a:b] = False
    if not _same(m, q, outside):
        return "outside", None
    if any(not np.array_equal(m["contact"][s], q["contact"][s]) for s in "lr"):
        return "feet", None
    preserve = _changed_positions(m, q, leg)
    if preserve["upper_relative_legs"] > 0.0002 or preserve["upper_rotation_deg"] > 0.05:
        return "upper", None
    if preserve["other_rotation_deg"] > 5.0:
        return "other", None
    if preserve["planted_legs"] > _PLANTED or preserve["swing_legs"] > _SWING:
        return "feet", preserve
    if preserve["pelvis_legs"] > 0.08:
        return "travel", None
    examples = []
    for scope in _windows(m, bounds, report):
        old, new = _dynamics(m, scope, leg), _dynamics(q, scope, leg)
        problem = _preserved(old, new)
        if problem:
            return problem, None
        examples.append({"frames": [scope[0] + 1, scope[1]], "before": _round(old), "after": _round(new)})
    checked = inspect_support(q, height_m=height, details=True)
    prev, now = report["trace"], checked["trace"]
    if not np.array_equal(prev["usable"], now["usable"]):
        return "extra", None
    usable = np.asarray(now["usable"])
    oldfloor, newfloor = (np.asarray(t["floor"], float) for t in (prev, now))
    threshold = report["settings"]["threshold_legs"]
    if np.any(usable & (newfloor > threshold) & (oldfloor <= threshold)):
        return "extra", None
    if np.any(usable & outside & (newfloor > threshold) & (newfloor > oldfloor + 1.0e-5)):
        return "extra", None
    if len(checked["reviews"]) > len(report["reviews"]):
        return "extra", None
    for event in report["reviews"]:
        i, j = event["frames"]
        if a < event["peak_frame"] <= b and newfloor[i - 1 : j].max() > oldfloor[i - 1 : j].max() + 1.0e-5:
            return "extra", None
    old, new = _measure(report, bounds), _measure(checked, bounds)
    if (
        new["lower_peak_legs"] > old["lower_peak_legs"] - _MIN_GAIN
        or new["excess_sum_legs"] > old["excess_sum_legs"] * _MAX_REMAINING
        or new["nominal_peak_legs"] > old["nominal_peak_legs"] + 0.0001
    ):
        return "weak", None
    joint = _nearby_short(m, bounds, report)
    if joint:
        # 処理は短い逸脱だけを減らす案を除くため、元の継続区間でも改善の幅を確認します。
        focus = np.zeros_like(usable)
        for event in report["reviews"]:
            i, j = event["frames"]
            if a < i and j <= b:
                focus[i - 1 : j] = True
        previous = np.maximum(oldfloor[focus] - threshold, 0.0).sum()
        current = np.maximum(newfloor[focus] - threshold, 0.0).sum()
        if newfloor[focus].max() > oldfloor[focus].max() - _MIN_GAIN or current > previous * _MAX_REMAINING:
            return "weak", None
        for i, j in report["short_peaks"]:
            if a < j and i <= b and np.any(newfloor[i - 1 : j] > oldfloor[i - 1 : j] + 1.0e-5):
                return "extra", None
    issues = evaluate(q)["issues"]
    if _regression(baseline, issues):
        return "quality", None
    preserve["windows"] = examples
    notes = ["処理は指定範囲外の骨の回転、位置、目標、接地の記録が変わらないことを確認しました。"]
    if joint:
        notes.append(
            f"処理は短い逸脱も考慮しました。元の継続区間で逸脱の下限の最大値は脚長の "
            f"{oldfloor[focus].max():.5f} 倍から {newfloor[focus].max():.5f} 倍に下がりました。"
            "担当者は preservation.windows の末尾に記録した短い逸脱の前後の動きも確認してください。"
        )
        before, after = examples[0]["before"], examples[0]["after"]
        axis = "width_legs" if before["width_legs"] >= before["depth_legs"] else "depth_legs"
        direction = "左右" if axis == "width_legs" else "前後"
        notes.append(
            f"指定範囲で腰の{direction}幅は調整前に脚長の {before[axis]:.5f} 倍、調整後に {after[axis]:.5f} 倍でした。"
            f"腰の水平速度の最大値は調整前に毎秒脚長の {before['speed_legs_s']:.5f} 倍、調整後に {after['speed_legs_s']:.5f} 倍でした。"
        )
    if issues:
        notes.append(
            "通常の検査では既存の問題が残りました。担当者は remaining_issues と適用後の evaluate の指摘を確認してください。"
        )
    if preserve["other_rotation_deg"] > 0.05:
        notes.append(
            "手足や上体の経路に含まれない骨の回転が変化しました。担当者は衣装や付属品と身体の接触を確認してください。"
        )
    if new["review_frames"]:
        notes.append("確認候補が残っています。担当者は調整後の指摘と前後の映像を確認してください。")
    if new["short_frames"]:
        notes.append("処理は短い逸脱を検出しました。担当者は該当フレームの前後を半速で再生してください。")
    if m.get("changes"):
        notes.append(
            "処理は保存された部分編集を元の順番で再適用しました。担当者は再利用時に編集履歴を含む動作ファイルを保存してください。"
        )
    if new["sensitive_frames"]:
        notes.append(
            "仮定によって判定が変わる時刻があります。担当者は靴底の接触と身長の指定を確認してください。"
        )
    return None, {
        "after": _round(new),
        "preservation": _round(preserve),
        "notes": notes,
        "remaining_issues": dict(Counter(item["code"] for item in issues)),
        "result_id": checked["motion_id"],
    }


def _smaller(edits, changes):
    # 足裏の補正によって足首が動く場合、処理は腰の変更量だけを減らして同じ条件で再検査します。
    ratio = 0.85 / max(changes["planted_legs"] / _PLANTED, changes["swing_legs"] / _SWING)
    reduced = []
    for edit in edits:
        value = round(edit["before"] + ratio * (edit["after"] - edit["before"]), 4)
        if abs(value - edit["before"]) >= 0.002:
            reduced.append({**edit, "after": value})
    return reduced


def _reproducible(m):
    try:
        previous = _rebuild(m, m["plan"])
        return (
            previous["frames"] == m["frames"]
            and np.array_equal(previous["beat"], m["beat"])
            and _same(m, previous, slice(None))
            and fingerprint(previous.get("constraints", {})) == fingerprint(m.get("constraints", {}))
        )
    except (TypeError, ValueError, KeyError, IndexError):
        return False


def propose_support(motion, *, start_beat, end_beat, height_m=None, limit=3):
    """提案器は指定範囲に含まれる補足候補を調べ、再生成と評価で確認できた編集案を返します。"""
    validate_motion(motion)
    if type(limit) is not int or not 1 <= limit <= 3:
        raise ValueError("担当者は候補の上限を 1〜3 の整数で指定してください。")
    bounds = _interval(motion, start_beat, end_beat)
    a, b = bounds
    report = inspect_support(motion, height_m=height_m, details=True)
    result = {
        "schema": _SCHEMA,
        "motion_id": report["motion_id"],
        "height_m": height_m,
        "range_beats": [start_beat, end_beat],
        "range_frames": [a + 1, b],
        "before": _round(_measure(report, bounds)),
        "candidates": [],
        "rejected": [],
        "warnings": [],
        "trials": 0,
    }

    def stop(text):
        result["warnings"].append(text)
        return result

    focus = [r for r in report["reviews"] if a < r["frames"][0] and r["frames"][1] <= b]
    if not focus:
        return stop(
            "指定範囲には全体が収まる継続した補足候補がありません。担当者は inspect-support で候補の前後の拍を確認してください。"
        )
    if not report["summary"]["height_m"] or not report["summary"]["leg_m"]:
        return stop("処理は脚長を比較できる単位で表せません。担当者は身長をメートル単位で確認してください。")
    if motion["settings"].get("support", "early") != "early":
        return stop(
            "処理は support が early の計画だけを扱います。担当者は支持脚へ寄る時刻を手動で確認してください。"
        )
    if not _reproducible(motion):
        return stop(
            "処理は元の計画と部分編集から同じ動作を再現できませんでした。担当者は未記録の編集と生成条件を確認してください。"
        )
    variables = _fields(motion, start_beat, end_beat, [motion["beat"][r["peak_frame"] - 1] for r in focus])
    if not variables:
        return stop(
            "処理は候補付近に変更できる足か腰の指示を見つけませんでした。担当者は着地点か腰の移動を計画に明記してください。"
        )
    joint = _nearby_short(motion, bounds, report)
    if joint:
        other = _fields(motion, start_beat, end_beat, [motion["beat"][f] for f, _, _ in joint])
        variables.extend(x for x in other if x not in variables)
    model = _linear_model(motion, bounds, variables, report)
    if model is None:
        return stop(
            "処理は指定範囲内で効果を見込める指示を見つけませんでした。担当者は前後の一歩を含む範囲を検討してください。"
        )
    proposals = _trials(motion, bounds, model, report)
    baseline = evaluate(motion)["issues"]
    leg = Skeleton(motion["rig"]).leg
    # 処理は曲が長いほど全体を再生成する回数を減らし、案を一つずつ検証します。
    budget = 9 if motion["frames"] <= 600 else 6 if motion["frames"] <= 3000 else 3
    rejected = {}
    queue = [(row, True) for row in proposals[:budget]]
    attempted = set()
    while queue and result["trials"] < budget:
        edits, retry = queue.pop(0)
        token = fingerprint(edits)
        if not edits or token in attempted:
            continue
        attempted.add(token)
        result["trials"] += 1
        plan = _edited(motion["plan"], edits)
        try:
            q = _rebuild(motion, plan)
        except ValueError:
            reason = "invalid"
        else:
            reason, accepted = _verify(motion, q, bounds, report, baseline, leg, height_m)
            del q
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            if reason == "feet" and retry and accepted:
                queue.insert(0, (_smaller(edits, accepted), False))
            continue
        result["candidates"].append({"edits": edits, **accepted})
        if len(result["candidates"]) >= limit:
            break
    result["rejected"] = [{"code": k, "count": v, "reason": _REASONS[k]} for k, v in rejected.items()]
    result["candidates"].sort(
        key=lambda q: (
            len(q["after"]["review_frames"]),
            q["after"]["excess_sum_legs"],
            q["after"]["nominal_peak_legs"],
            len(q["edits"]),
        )
    )
    for i, candidate in enumerate(result["candidates"], 1):
        candidate["id"] = i
    if not result["candidates"]:
        return stop(
            "処理は改善と元の動作の保持を両立する案を確認できませんでした。担当者は棄却理由と前後の踏み替えを調べてください。"
        )
    return stop(
        "処理は床から受ける力、靴底の変形、衣装の干渉を実測していません。担当者は選んだ案を別の動作として保存し、修正前後の映像と audit-mesh --track-soles の結果を比較してください。"
    )


def _valid_edits(plan, edits, start, end):
    if not isinstance(edits, list) or not 1 <= len(edits) <= 6:
        return False
    seen = set()
    for row in edits:
        if not isinstance(row, dict) or not isinstance(row.get("key"), str) or row["key"] not in _RULES:
            return False
        track, default, lo, hi, step = _RULES[row["key"]]
        index = row.get("index")
        if row.get("track") != track or type(index) is not int or not 0 <= index < len(plan.get(track, ())):
            return False
        key = (row["key"], index)
        if key in seen:
            return False
        seen.add(key)
        source = plan[track][index]
        old = source.get(row["key"], default)
        new = row.get("after")
        if not (_finite(old) and _finite(new) and lo <= new <= hi and abs(new - old) <= step + 0.00005):
            return False
        if (
            row.get("before") != old
            or row.get("beat") != source["beat"]
            or not start <= source["beat"] <= end
        ):
            return False
    return True


def apply_support(motion, proposal, candidate=1):
    """処理は指定した確認済みの案を同じ入力に適用し、独立して編集できる動作を返します。"""
    validate_motion(motion)
    if (
        not isinstance(proposal, dict)
        or proposal.get("schema") != _SCHEMA
        or proposal.get("motion_id") != motion_id(motion)
    ):
        raise ValueError("提案と元の動作が一致しません。担当者は同じ動作から提案を作り直してください。")
    scope = proposal.get("range_beats")
    choices = proposal.get("candidates")
    if not isinstance(scope, list) or len(scope) != 2 or not isinstance(choices, list):
        raise ValueError("提案に指定範囲か候補がありません。担当者は提案ファイルを確認してください。")
    bounds = _interval(motion, *scope)
    if proposal.get("range_frames") != [bounds[0] + 1, bounds[1]]:
        raise ValueError("提案の拍とフレームの範囲が一致しません。担当者は元の提案を指定してください。")
    if type(candidate) is not int or not 1 <= candidate <= len(choices):
        raise ValueError("担当者は提案に含まれる候補の id を 1 からの整数で指定してください。")
    row = choices[candidate - 1]
    if (
        not isinstance(row, dict)
        or row.get("id") != candidate
        or not _valid_edits(motion["plan"], row.get("edits"), *scope)
    ):
        raise ValueError(
            "処理は候補の編集内容を確認できません。担当者は元の動作から提案を再作成してください。"
        )
    if not _reproducible(motion):
        raise ValueError("処理は元の動作を再現できません。担当者は既存の編集と生成条件を確認してください。")
    height = proposal.get("height_m")
    report = inspect_support(motion, height_m=height, details=True)
    if not any(bounds[0] < q["frames"][0] and q["frames"][1] <= bounds[1] for q in report["reviews"]):
        raise ValueError("指定範囲に確認対象がありません。担当者は提案作成時の動作と設定を確認してください。")
    plan = deepcopy(_edited(motion["plan"], row["edits"]))
    q = _rebuild(motion, plan)
    reason, checked = _verify(
        motion, q, bounds, report, evaluate(motion)["issues"], Skeleton(motion["rig"]).leg, height
    )
    if reason or checked["result_id"] != row.get("result_id") or checked["after"] != row.get("after"):
        raise ValueError("処理は提案時の検証結果を再現できません。担当者は入力と候補を確認してください。")
    q["rig"] = deepcopy(q["rig"])
    if "changes" in q:
        q["changes"] = deepcopy(q["changes"])
    return q
