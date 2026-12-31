"""補足検査は足を置く時刻と全身の推定運動を比べ、従来の支持検査を併記します。"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import correlate1d, maximum_filter1d
from scipy.signal import savgol_filter

from .diagram import support_geometry
from .motion import refresh, validate_motion
from .quality import DEFAULTS, events
from .refine import motion_id

_G = 9.81
_ANGLES = np.arange(32) * (2.0 * np.pi / 32)
_AXES = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_CHECK = 0.10
_RADIUS = 0.055
_MARGIN = 0.020
_CHUNK = 4096


def _diff(x, fps, span):
    # 処理は区間内で二次曲線を当てはめ、傾きから速度を求めます。
    count = min(round(span * fps), (len(x) - 1) // 2)
    if count < 1:
        return np.gradient(x, axis=0) * fps
    return savgol_filter(x, count * 2 + 1, 2, deriv=1, delta=1.0 / fps, axis=0)


def _moment(q, v):
    # 処理は床上の原点に関する角運動量から、第一成分に Y 成分、第二成分に X 成分の負値を使います。
    return q[:, 2:] * v[:, :2] - v[:, 2:] * q[:, :2]


def _segments(p, height, fps, span, bias):
    """処理は胴、頭と左右の四肢の位置から推定重心と単位質量あたりの角運動量を求めます。"""
    hip = 0.5 * (p["l_thigh"] + p["r_thigh"])
    chest = 0.5 * (p["l_upper_arm"] + p["r_upper_arm"])
    crown = p["head"] + np.array([0.0, 0.0, 0.075 * height])
    center = np.zeros_like(hip)
    momentum = np.zeros_like(hip[:, :2])
    total = 0.0

    def add(a, b, mass, fraction, upper):
        nonlocal total
        mass *= 1.0 + (bias if upper else -bias)
        total += mass
        axis = b - a
        point = a + fraction * axis
        center[:] += mass * point
        # 処理は各部の並進に加え、各部を一様な細い棒とみなした場合の回転分を近似します。
        momentum[:] += mass * (
            _moment(point, _diff(point, fps, span)) + _moment(axis, _diff(axis, fps, span)) / 12.0
        )

    add(hip, chest, 0.43, 0.5, True)
    add(chest, crown, 0.068, 0.70, True)
    for side in ("l_", "r_"):
        add(p[side + "upper_arm"], p[side + "forearm"], 0.026, 0.576, True)
        add(p[side + "forearm"], p[side + "hand"], 0.015, 0.456, True)
        add(p[side + "hand"], p[side + "tip"], 0.006, 0.5, True)
        add(p[side + "thigh"], p[side + "shin"], 0.145, 0.385, False)
        add(p[side + "shin"], p[side + "foot"], 0.046, 0.444, False)
        add(p[side + "heel"], p[side + "ball"], 0.013, 0.48, False)
    center /= total
    return center, _diff(center, fps, span), momentum / total


def _limits(p, on, pivots):
    """処理は時刻ごとに、各方向へ最も張り出した接地予定の代表点を選びます。"""
    edges = np.full((len(p["pelvis"]), len(_AXES)), -np.inf)
    for key in "lr":
        for part, usable in (("heel", pivots[key] <= 0), ("ball", pivots[key] >= 0)):
            x = p[key + "_" + part][:, :2] @ _AXES.T
            np.maximum(edges, x, out=edges, where=(on[key] & usable)[:, None])
    edges[~(on["l"] | on["r"])] = 0.0
    return edges


def _gap(point, edges, leg):
    """処理は点が支持域からはみ出した量を脚長に対する比率で返します。"""
    return ((point[:, :2] @ _AXES.T) - edges).max(axis=1) / leg


def _sole_width(profile, leg):
    """処理は直立時の靴底に近い標本を水平方向に投影し、最も狭い方向の半幅を返します。"""
    if not isinstance(profile, dict) or profile.get("status") not in ("rigid", "weighted"):
        return None
    points = []
    for key in ("samples", "pivot_samples"):
        block = profile.get(key)
        if block is None:
            continue
        if not isinstance(block, (np.ndarray, list, tuple)):
            return None
        try:
            if not 1 <= len(block) <= 2048:
                return None
            data = np.asarray(block, float)
        except (ValueError, TypeError):
            return None
        if data.ndim != 2 or data.shape[1] != 4 or not np.isfinite(data).all():
            return None
        points.append(data[:, :3])
    if not points:
        return None
    samples = np.vstack(points) / leg
    bottom = samples[samples[:, 2] <= samples[:, 2].min() + 0.01, :2]
    if len(bottom) < 3 or np.linalg.matrix_rank(bottom - bottom[0]) < 2:
        return None
    direction = np.deg2rad(np.arange(180))
    widths = np.ptp(bottom @ np.array([np.cos(direction), np.sin(direction)]), axis=0)
    narrow = float(widths.min() * 0.5)
    return narrow if 0.0 < narrow < 0.5 else None


def _shoe_test(r, widths, a, b, fps, minimum):
    # 処理は左右のうち広い方を両足に仮定しても、一定時間の逸脱が残るかを別に調べます。
    if None in widths.values():
        return {"status": "unavailable"}
    half = max(2, round(0.16 * fps))
    if r["partial"][max(0, a - half) : b + half].any():
        return {"status": "partial"}
    delta = max(0.0, max(widths.values()) - (_RADIUS + _MARGIN))
    lower = r["floor"][a:b] - delta
    remaining = [[i + a + 1, j + a] for i, j in events(lower > _CHECK, minimum=minimum)]
    return {
        "status": "same" if remaining == [[a + 1, b]] else "changed" if remaining else "transient",
        "remaining_frames": remaining,
        "peak_lower_legs": _max(lower),
    }


def _interval(x, length):
    # 処理は両端のフレームの重みを半分にして区間平均を計算します。
    pairs = 0.5 * (x[1:] + x[:-1])
    c = np.concatenate([np.zeros_like(pairs[:1]), pairs.cumsum(axis=0)])
    return (c[length:] - c[:-length]) / length


def _physics(center, velocity, momentum, edges, grounded, leg, fps, half, guard, *, compare):
    """処理は区間の角運動量の変化から床を押す位置を推定し、足元の範囲と照合します。"""
    n = len(center)
    omega = math.sqrt(_G / leg)
    xcom = center[:, :2] + velocity[:, :2] / omega
    fields = ["pressure", "union", "load", "required_x", "required_y"]
    if compare:
        fields.extend(["point", "pendulum", "excess_x", "excess_y"])
    result = {k: np.full(n, np.nan) for k in fields}
    valid = np.zeros(n, bool)
    result.update(valid=valid)
    if compare:
        result["com"] = np.where(grounded, _gap(center, edges, leg), np.nan)
        result["xcom"] = np.where(grounded, _gap(xcom, edges, leg), np.nan)
    count = half * 2
    if n <= count:
        return result
    dt = count / fps
    mid = slice(half, n - half)
    mean_xy = _interval(center[:, :2], count)
    # 処理は鉛直速度の変化から区間の鉛直力積を求め、接地時刻に応じて各方向の範囲を重み付けします。
    lift = _G + np.diff(velocity[:, 2]) * fps
    load = _G + (velocity[count:, 2] - velocity[:-count, 2]) / dt
    result["load"][mid] = load / _G
    weights = np.maximum(lift, 0.0)
    force = np.cumsum(np.r_[0.0, weights])
    force = force[count:] - force[:-count]
    bounds = np.cumsum(
        np.vstack((np.zeros_like(edges[:1]), 0.5 * (edges[1:] + edges[:-1]) * weights[:, None])), axis=0
    )
    bounds = (bounds[count:] - bounds[:-count]) / np.maximum(force[:, None], 1.0e-8)
    envelope = maximum_filter1d(edges, count + 1, axis=0)[mid]
    # 処理は平均荷重が小さくなる区間や、床が下向きに強く引く計算になる区間を除きます。
    pulling = np.cumsum(np.r_[0, lift < -0.25 * _G])
    valid[mid] = (load > 0.35 * _G) & (pulling[count:] == pulling[:-count])
    valid[: half + guard] = False
    valid[max(0, n - half - guard) :] = False
    valid &= ~maximum_filter1d(~grounded, 2 * (half + guard) + 1)

    def required(h):
        return (_G * mean_xy - (h[count:] - h[:-count]) / dt) / np.maximum(load[:, None], 1.0e-8)

    needed = required(momentum)
    # 処理は区間全体で床を押せる領域と、荷重の時刻も考慮した狭い領域の両方を調べます。
    gaps = (needed @ _AXES.T - bounds) / leg
    result["pressure"][mid] = gaps.max(axis=1)
    result["union"][mid] = _gap(needed, envelope, leg)
    result["required_x"][mid] = needed[:, 0] / leg
    result["required_y"][mid] = needed[:, 1] / leg
    if compare:
        # 処理は推定した支持位置が範囲を最も超えた方向を記録します。処理は足の移動先を指定しません。
        excess = np.maximum(result["pressure"][mid, None], 0.0) * _AXES[gaps.argmax(axis=1)]
        result["excess_x"][mid], result["excess_y"][mid] = excess.T
        point = required(_moment(center, velocity))
        result["point"][mid] = _gap(point, bounds, leg)
        # 開発者は比較用に、高さ一定の倒立振り子で外挿重心の両端を結ぶ場合も計算します。
        decay = math.exp(-omega / fps)
        coeff = decay ** np.arange(count)
        coeff = np.convolve(coeff / coeff.sum(), [0.5, 0.5])
        allowed = correlate1d(edges, coeff, axis=0)[mid]
        pole = (xcom[:-count] - decay**count * xcom[count:]) / (1.0 - decay**count)
        result["pendulum"][mid] = _gap(pole, allowed, leg)
    for key in fields:
        if key != "load":
            result[key][~valid] = np.nan
    return result


def _vertical_force(center, fps):
    """処理は重心の上下動から、体重で割った床反力の鉛直成分を上向きが正となるように推定します。"""
    width = max(1, round(fps / 30))
    z = center[:, 2]
    values = np.full(len(z), np.nan)
    acceleration = (z[2 * width:] - 2 * z[width:-width] + z[:-2 * width]) * (fps / width) ** 2
    values[width:-width] = 1 + acceleration / _G
    return values


def _sample(points, on, pivots, fps, leg, height):
    edges = _limits(points, on, pivots)
    ground = on["l"] | on["r"]
    half = max(2, round(0.12 * fps))
    common = (ground, leg, fps)
    center, v, mom = _segments(points, height, fps, 0.07, 0.0)
    base = _physics(
        center, v, mom, edges + _RADIUS * leg, *common, half, max(1, round(0.07 * fps)), compare=True
    )
    base["x"], base["y"] = (center[:, :2] / leg).T
    base["vx"], base["vy"] = (v[:, :2] / leg).T
    base["offset"] = np.linalg.norm(center[:, :2] - points["pelvis"][:, :2], axis=1) / leg
    base["dx"] = base["required_x"] - base["x"]
    base["dy"] = base["required_y"] - base["y"]
    base["floor"] = base["pressure"].copy()
    base["ceiling"] = base["pressure"].copy()
    base["union_floor"] = base["union"].copy()
    base["vertical_upper"] = _vertical_force(center, fps)
    # 処理は質量配分と測定時間幅を変え、条件で判定が変わる箇所を強い候補から外します。
    for bias, span, width in ((-0.12, 0.07, 0.12), (0.12, 0.07, 0.12), (0.0, 0.10, 0.16)):
        c, speed, h = _segments(points, height, fps, span, bias)
        if bias:
            np.maximum(base["vertical_upper"], _vertical_force(c, fps), out=base["vertical_upper"])
        alternative = _physics(
            c,
            speed,
            h,
            edges + _RADIUS * leg,
            *common,
            max(2, round(width * fps)),
            max(1, round(span * fps)),
            compare=False,
        )
        for name in ("floor", "union_floor"):
            np.minimum(base[name], alternative["pressure" if name == "floor" else "union"], out=base[name])
        np.maximum(base["ceiling"], alternative["pressure"], out=base["ceiling"])
    # 処理は靴幅の不明な形状に対して、足元の半幅を脚長の 2% だけ増減した結果も含めます。
    base["floor"] -= _MARGIN
    base["union_floor"] -= _MARGIN
    base["ceiling"] += _MARGIN
    return base


def _readings(m, scale):
    points = m["positions"]
    n, fps = m["frames"], m["fps"]
    on = {s: np.asarray(m["contact"][s], bool) for s in "lr"}
    pivots = {s: np.asarray(m.get("pivot", {}).get(s, np.zeros(n))) for s in "lr"}
    foot, _, distance, length = support_geometry(points, on, pivots)
    leg = length * scale
    result = {}
    for i in range(0, n, _CHUNK):
        # 処理は短い重複を設けてデータを分割し、長い曲でも方向ごとの行列の大きさを抑えます。
        a, b = max(0, i - fps), min(n, i + _CHUNK + fps)
        stop = min(n, i + _CHUNK)
        block = _sample(
            {k: np.asarray(v[a:b], float) * scale for k, v in points.items()},
            {k: v[a:b] for k, v in on.items()},
            {k: v[a:b] for k, v in pivots.items()},
            fps,
            leg,
            m["rig"]["height"] * scale,
        )
        for k, v in block.items():
            if k not in result:
                result[k] = np.empty(n, dtype=v.dtype)
            result[k][i:stop] = v[i - a : stop - a]
    result["legacy"] = distance / length
    result["air"] = ~(on["l"] | on["r"])
    result["partial"] = (pivots["l"] != 0) | (pivots["r"] != 0)
    return result, on, {s: v / length for s, v in foot.items()}, leg


def _number(value):
    return round(float(value), 5) if np.isfinite(value) else None


def _ranges(mask):
    return [[i + 1, j] for i, j in events(mask)]


def _max(series):
    use = series[np.isfinite(series)]
    return _number(use.max()) if len(use) else None


def _paired(r, i, a, b):
    return np.array([r[a][i], r[b][i]])


def _transition(m, r, on, feet, i, landings):
    fps, n = m["fps"], m["frames"]
    begin = max(0, i - round(0.12 * fps))
    following = np.searchsorted(landings, i)
    if following == len(landings):
        return None
    j = int(landings[following])
    if j - i > round(0.50 * fps) or r["air"][i:j].any():
        return None
    sides = [s for s in "lr" if on[s][j] and not on[s][j - 1]]
    stop = min(n - 1, j + round(0.12 * fps))
    target = np.mean([feet[s][j] for s in sides], axis=0)
    vector = target - _paired(r, i, "x", "y")
    length = np.linalg.norm(vector)
    way = vector / max(length, 1.0e-9)
    along = float(_paired(r, i, "vx", "vy") @ way)
    return {
        "frame": j + 1,
        "sides": sides,
        "in_seconds": _number((j - i) / fps),
        "toward_leg_s": _number(along) if length > 0.02 else None,
        "check_frames": [begin + 1, stop + 1],
        "com_gap_after_legs": _number(r["com"][stop]),
        "xcom_gap_after_legs": _number(r["xcom"][stop]),
        "next_step_started": any(on[s][j] and not on[s][stop] for s in "lr"),
    }


def _emphasis(r, i, a, b):
    v1 = _paired(r, a, "vx", "vy")
    v2 = _paired(r, b, "vx", "vy")
    s1, s2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if r["union_floor"][i] <= _CHECK:
        return (
            "timing",
            "足を置ける範囲には余裕がある可能性がありますが、推定荷重の時刻が接地の切り替えと一致しません。",
            "担当者は着地点を維持し、着地の拍か離地から着地までの長さを変え、両足が支える時間を比較してください。",
        )
    if (s1 > 0.20 and s2 > 0.20 and v1 @ v2 < 0.0) or s1 - s2 > 0.30:
        return (
            "braking",
            "推定重心の速度が短い時間で低下するか、進行方向が反転しています。",
            "担当者は歩幅を維持し、前後のステップで腰が支持脚に近づく時刻 transfer を変えて減速を分散してください。",
        )
    if max(s1, s2) < 0.20:
        return (
            "hold",
            "推定重心の移動が小さい間も、身体を支えるために必要な位置が足元から離れています。",
            "担当者は支持脚の切り替えと上体の傾きを確認し、止まる位置と足の向きを別々に調整してください。",
        )
    return (
        "drive",
        "推定した速度変化に必要な支えの位置が、区間内の足元から離れています。",
        "担当者は踏み出す側の足の通過時刻 midpoint と腰の移動時刻 transfer を一つずつ変え、逆足を離す前後を確認してください。",
    )


def _summarize(m, r, on, feet, turns, widths):
    n, fps = m["frames"], m["fps"]
    beat = np.asarray(m["beat"])
    half = max(2, round(0.12 * fps))
    contacts = on["l"].astype(int) + on["r"].astype(int)
    landings = np.flatnonzero((~on["l"][:-1] & on["l"][1:]) | (~on["r"][:-1] & on["r"][1:])) + 1
    usable = np.isfinite(r["floor"]) & ~turns
    flagged = usable & (r["floor"] > _CHECK)
    threshold = DEFAULTS["support"]
    old = events(r["legacy"] > threshold, minimum=max(2, round(0.083 * fps)))
    minimum = max(2, round(0.1 * fps))
    unusual = events(flagged, minimum=minimum)
    overlap = np.zeros(n, bool)
    for a, b in unusual:
        overlap[a:b] = True
    short = [[a + 1, b] for a, b in events(flagged) if b - a < minimum]
    legacy = []
    reviews = []
    for prior, intervals in ((True, old), (False, unusual)):
        for a, b in intervals:
            series = r["legacy" if prior else "floor"]
            i = a + int(np.argmax(series[a:b]))
            j, k = max(0, i - half), min(n - 1, i + half)
            details = {
                "frames": [a + 1, b],
                "beats": [_number(beat[a]), _number(beat[b - 1])],
                "peak_frame": i + 1,
                "window_frames": [j + 1, k + 1],
                "stance": [s for s in "lr" if on[s][i]],
                "landing": _transition(m, r, on, feet, i, landings),
                "pelvis_gap_legs": _number(r["legacy"][i]),
                "com_gap_legs": _number(r["com"][i]),
                "xcom_gap_legs": _number(r["xcom"][i]),
                "pressure_gap_legs": _number(r["pressure"][i]),
                "range_legs": [_number(r[t][i]) for t in ("floor", "ceiling")],
                "partial": bool(np.any(r["partial"][j : k + 1])),
            }
            if prior:
                if not usable[i]:
                    status = "excluded"
                elif flagged[i]:
                    status = "review"
                elif r["ceiling"][i] > _CHECK:
                    status = "sensitive"
                else:
                    status = "no_extra_signal"
                legacy.append(
                    {
                        **details,
                        "code": "support",
                        "threshold_legs": threshold,
                        "context": status,
                        "review_overlap": bool(overlap[a:b].any()),
                    }
                )
            else:
                code, cause, action = _emphasis(r, i, j, k)
                reviews.append(
                    {
                        **details,
                        "code": code,
                        "level": "review",
                        "shoe_test": _shoe_test(r, widths, a, b, fps, minimum),
                        "union_lower_legs": _number(r["union_floor"][i]),
                        "support_from_com_xy_legs": [_number(r[t][i]) for t in ("dx", "dy")],
                        "excess_xy_legs": [_number(r[t][i]) for t in ("excess_x", "excess_y")],
                        "speed_before_xy_legs_s": [_number(r[t][j]) for t in ("vx", "vy")],
                        "speed_after_xy_legs_s": [_number(r[t][k]) for t in ("vx", "vy")],
                        "cause": cause,
                        "suggestion": action,
                    }
                )
    summary = {
        "legacy_count": len(legacy),
        "short_count": len(short),
        "review_count": len(reviews),
        "valid_frames": int(usable.sum()),
        "frames": n,
        "air_frames": int((contacts == 0).sum()),
        "turn_frames": int(turns.sum()),
        "partial_frames": int(r["partial"].sum()),
        "sensitive_frames": int((usable & ~flagged & (r["ceiling"] > _CHECK)).sum()),
        "peak_lower_legs": _max(r["floor"][usable]),
        "peak_pelvis_com_legs": _max(r["offset"]),
    }
    return summary, legacy, reviews, usable, short


def turn_mask(m):
    """処理は軸足の準備から回り終えた後の復帰までを通常の支持検査から除きます。"""
    beat = np.asarray(m["beat"])
    turns = np.zeros(m["frames"], bool)
    for spin in m["plan"].get("spins", []):
        start = spin["beat"]
        turns |= (beat >= start - spin.get("prepare", 0.8)) & (
            beat <= start + spin.get("duration", 2.5) + spin.get("recover", 0.85)
        )
    return turns


def inspect_support(motion, *, height_m=None, details=False):
    """補足検査は動作と任意の実寸から従来の支持候補と全身の運動を再確認する区間を返します。"""
    validate_motion(motion)
    if type(details) is not bool:
        raise ValueError("担当者は各時点の測定値を出力するかどうかを details に真偽値で指定してください。")
    rig = motion["rig"]
    original = height_m is None
    if original:
        scale = rig.get("unit_scale", 1.0)
        if type(scale) not in (int, float):
            raise ValueError(
                "担当者はモデルの長さの単位を確認し、身長を height_m にメートルで指定してください。"
            )
        height_m = scale * rig["height"]
    if type(height_m) not in (int, float) or not 0.0 < height_m < math.inf:
        raise ValueError("担当者は身長 height_m に正の有限なメートル値を指定してください。")
    m = refresh(motion, preserve_history=False)
    scale = height_m / rig["height"]
    r, on, feet, leg = _readings(m, scale)
    turns = turn_mask(m)
    profile = rig.get("sole_profile") or {}
    if not isinstance(profile, dict):
        profile = {}
    widths = {s: _sole_width(profile.get(s), leg / scale) for s in "lr"}
    summary, legacy, reviews, usable, short = _summarize(m, r, on, feet, turns, widths)
    summary.update(height_m=_number(height_m), leg_m=_number(leg))
    notices = [
        "補足検査は床から受ける力を測定していません。担当者は従来の support と補足候補を別々に確認してください。",
        "処理は人体を単純化し、質量、靴幅、床の高さを近似します。衣装、手で支える姿勢、外力は推定に含みません。",
        "担当者は修正前後で着地点と動作の広がりを比べ、足滑り、腰の急な反転、膝の伸びを正面と側面から確認してください。",
    ]
    if original:
        notices.append(
            "処理はモデルの寸法を使用しました。担当者は実寸に合わない場合に height_m で身長を指定してください。"
        )
    if not usable.any():
        notices.append(
            "処理は連続した接地データを十分に得られませんでした。担当者は前後を含む長い区間を指定してください。"
        )
    if short:
        notices.append("短い逸脱がありました。担当者は short_peaks の直前と直後を半速で比較してください。")
    if None in widths.values():
        notices.append(
            "処理は両足の靴底の幅を確認できません。担当者は靴の形状と接地部分を画像で確認してください。"
        )
    elif any(row["shoe_test"]["status"] in ("changed", "transient") for row in reviews):
        notices.append(
            "一部の候補は靴の幅で変わりました。担当者は shoe_test と実際の足裏の接触を比較してください。"
        )
    guard = max(2, round(0.16 * m["fps"])) + max(1, round(0.10 * m["fps"]))
    edge = np.arange(m["frames"])
    ends = (edge < guard) | (edge >= m["frames"] - guard)
    flight = maximum_filter1d(r["air"], 2 * guard + 1)
    report = {
        "schema": "astra.dynamic-support/1",
        "motion_id": motion_id(motion),
        "summary": summary,
        "legacy": legacy,
        "reviews": reviews,
        "short_peaks": short,
        "settings": {
            "height_source": "rig" if original else "specified",
            "threshold_legs": _CHECK,
            "half_window_frames": max(2, round(0.12 * m["fps"])),
            "minimum_frames": max(2, round(0.10 * m["fps"])),
            "sole_half_width_legs": {s: _number(w) if w is not None else None for s, w in widths.items()},
        },
        "excluded": _ranges(~usable),
        "excluded_by": {
            "edge": _ranges(ends),
            "flight_window": _ranges(flight),
            "turn": _ranges(turns),
            "load": _ranges(~(usable | ends | flight | turns)),
        },
        "limitations": notices,
    }
    if details:
        report["trace"] = {
            k: [_number(z) for z in v] for k, v in r.items() if k not in ("valid", "air", "partial")
        }
        report["trace"].update(usable=usable.tolist(), air=r["air"].tolist(), partial=r["partial"].tolist())
    return report
