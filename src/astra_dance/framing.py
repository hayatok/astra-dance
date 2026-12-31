"""検査処理はカットと拍で選んだ部位を検査し、身体の動作を変えずに画角の変更案を返します。"""

from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from . import projection
from .camera import _runs, default_shots
from .regions import validate_parts

EDGES = ("left", "right", "top", "bottom")
PARTS = {
    "hands": ("l_hand", "l_tip", "r_hand", "r_tip"),
    "tips": ("l_tip", "r_tip"),
    "l_hand": ("l_hand", "l_tip"),
    "r_hand": ("r_hand", "r_tip"),
    "feet": ("l_heel", "l_ball", "r_heel", "r_ball"),
    "face": ("face", "head"),
}


def _number(q):
    return type(q) in (float, int) and math.isfinite(q) and q >= 0


def _margins(value):
    if isinstance(value, dict):
        if not value or set(value) - set(EDGES):
            raise ValueError("担当者は margin_px の向きを left、right、top、bottom で指定してください。")
        values = [value.get(edge, 0) for edge in EDGES]
    else:
        values = [value] * 4
    if not all(_number(v) for v in values):
        raise ValueError("担当者は margin_px に 0 以上の有限の画素数を指定してください。")
    return np.asarray(values, float)


def validate_rule(rule, *, inline=False):
    if not isinstance(rule, dict) or rule.keys() - {"shot", "beats", "required", "margin_px"}:
        raise ValueError("担当者は一つの撮影条件に shot、beats、required、margin_px を使用してください。")
    parts = rule.get("required")
    if (not isinstance(parts, list) or not parts or not all(isinstance(k, str) and k for k in parts)
            or len(set(parts)) != len(parts)):
        raise ValueError("担当者は required に画面内に収める部位名を重複のない配列で指定してください。")
    _margins(rule.get("margin_px", 0.))
    if inline:
        return
    if not ("shot" in rule or "beats" in rule):
        raise ValueError("担当者は撮影条件の対象に shot または beats を指定してください。")
    if "shot" in rule and (type(rule["shot"]) != int or rule["shot"] < 1):
        raise ValueError("担当者は shot に 1 から数えたカット番号を指定してください。")
    if "beats" in rule:
        beats = rule["beats"]
        if not isinstance(beats, list) or len(beats) != 2 or not all(map(_number, beats)) or beats[0] >= beats[1]:
            raise ValueError("担当者は beats に 0 から数えた開始拍と、その後の終了拍を順に指定してください。")


def validate_requirements(req):
    if (not isinstance(req, dict) or req.keys() - {"schema", "rules", "regions", "ease_seconds"}
            or req.get("schema", "astra.framing/1") != "astra.framing/1"
            or not isinstance(req.get("rules", []), list) or not (req.get("rules") or req.get("regions"))):
        raise ValueError("担当者は撮影条件に rules または regions を含む astra.framing/1 の設定を指定してください。")
    validate_parts(req.get("regions", {}))
    if not _number(req.get("ease_seconds", 0)) or req.get("ease_seconds", 0) > 30:
        raise ValueError("担当者は ease_seconds に画面を片道移動する秒数を 0 から 30 で指定してください。")
    for rule in req.get("rules", []):
        validate_rule(rule)


def _schedule(report, motion, req):
    width, height = report["width"], report["height"]
    times = np.asarray(motion["beat"])
    end = len(motion["plan"]["score"]["times"]) - 1
    windows = [[] for _ in report["shots"]]
    valid = set(PARTS) | set(motion["positions"]) | set(req.get("regions", {}))
    rules = list(req.get("rules", []))
    for idx, shot in enumerate(motion["plan"].get("shots", []), 1):
        if "required" in shot:
            rules.append(dict(shot=idx, required=shot["required"], margin_px=shot.get("margin_px", 0)))
    for idx, rule in enumerate(rules, 1):
        parts = rule["required"]
        unknown = set(parts) - valid
        if unknown or rule.get("shot", 1) > len(windows):
            raise ValueError(f"担当者は撮影条件 {idx} のカット番号と部位を確認してください。未登録の部位は {sorted(unknown)} です。")
        pad = _margins(rule.get("margin_px", 0))
        if np.any(2 * pad >= [width, width, height, height]):
            raise ValueError("担当者は左右の余白を幅の半分未満、上下の余白を高さの半分未満で指定してください。")
        start, stop = rule.get("beats", (0, end))
        if stop > end:
            raise ValueError("担当者は撮影条件の終了拍を曲の終端までに収めてください。")
        a, b = np.searchsorted(times, [start - 1.e-7, stop - 1.e-7]).tolist()
        if stop == end:
            b = len(times)
        found = False
        for j, shot in enumerate(report["shots"], 1):
            first, last = shot["frames"]
            lo, hi = max(a, first - 1), min(b, last)
            if j == rule.get("shot", j) and lo < hi:
                windows[j - 1].extend((label, lo, hi, pad) for label in parts)
                found = True
        if not found:
            raise ValueError(f"撮影条件 {idx} には対象のフレームがありません。担当者は拍とカットの範囲を確認してください。")
    return windows


def _surfaces(m, req, track, windows, width, height, model, blender, log, report):
    from .production import _apply
    regions = req.get("regions", {})
    if not regions:
        return {}
    if model is None:
        raise ValueError("担当者は regions で実際の頂点を調べる場合、--model に元のモデルを指定してください。")
    schedule = {}
    for rows in windows:
        for label, start, end, _ in rows:
            if label in regions:
                for f in range(start + 1, end + 1):
                    schedule.setdefault(f, set()).add(label)
    unused = set(regions) - set().union(*schedule.values())
    if unused:
        raise ValueError(f"担当者は実際に測る領域 {sorted(unused)} を required にも指定してください。")
    options = dict(regions=regions, schedule={str(k): sorted(schedule[k]) for k in sorted(schedule)},
                   track=track, width=width, height=height)
    result = _apply(model, m, blender=blender, log=log, screen_regions=options)
    if "model_id" in result:
        report["model_id"] = result["model_id"]
    return result["screen_regions"]


def _points(m, track, width, height):
    eye, axis, optics = projection.axes(track)
    cache = {}
    ratio = track["lens"] / track["sensor"]
    limits = m["rig"]["height"] * np.array([.01, 90.])
    limits[0] = max(.001, limits[0])

    def measure(label):
        keys = PARTS.get(label, (label,))
        for key in keys:
            if key not in cache:
                xyz = np.einsum("ij,ijk->ik", np.asarray(m["positions"][key]) - eye, axis)
                margins = projection.margins(xyz, optics, ratio, width, height)
                valid = (xyz[:, 2] >= limits[0]) & (xyz[:, 2] <= limits[1])
                margins[~valid] = np.nan
                cache[key] = margins
        return np.minimum.reduce([cache[k] for k in keys])
    return measure


def _fit(bounds, width, height, prior):
    """処理は四辺を同時に満たす移動範囲を求め、移動だけでは収まらないときに画角を広げます。"""
    if not all(np.isfinite(gaps).all() for gaps, _ in bounds):
        return None
    half = np.array([width, height]) * .5
    # 補正処理は Blender に保存した単精度の丸めを考慮して、必要な余白に半画素を加えます。
    extremes = np.array([(gaps.min(axis=0), pad) for gaps, pad in bounds])
    gaps, pad = extremes[:, 0], extremes[:, 1] + .5

    def interval(factor):
        lo = ((half - gaps[:, [1, 2]]) / factor - half + pad[:, [1, 2]]).max(axis=0)
        hi = ((gaps[:, [0, 3]] - half) / factor + half - pad[:, [0, 3]]).min(axis=0)
        return lo, hi

    low, high = 1., 5. / prior[2]
    lo, hi = interval(low)
    if np.any(lo > hi):
        for _ in range(40):
            mid = (low + high) / 2.
            lo, hi = interval(mid)
            if np.any(lo > hi):
                low = mid
            else:
                high = mid
        low = high
        lo, hi = interval(low)
    if np.any(lo > hi):
        return None
    shift = np.asarray(prior[:2]) / low + np.clip([0., 0.], lo, hi) / height
    if np.any(np.abs(shift) > 2):
        return None
    return [*shift.tolist(), min(5., float(low * prior[2]))]


def _record(report, shot, number, label, source, start, gaps, pad, beats, *, rows=None):
    end = start + len(gaps)
    valid = np.isfinite(gaps).all(axis=1)
    selected = gaps[valid]
    failed = False
    details = dict(part=label, source=source, frames=[start + 1, end], samples=int(valid.sum()),
                   margin_px=dict(zip(EDGES, pad.tolist())), minimum_px=None)
    if len(selected):
        details["minimum_px"] = dict(zip(EDGES, np.round(selected.min(axis=0), 5).tolist()))
    details["clipped_frames"] = _runs(valid & (gaps < -1.e-7).any(axis=1), start)
    if rows is not None:
        details["min_vertices"] = min(v["vertices"] for v in rows)
        details["missing"] = sorted({k for v in rows for k in v["missing"]})
        details["depth_clipped_frames"] = sum(bool(v.get("depth_clipped")) for v in rows)
    shot.setdefault("required", []).append(details)
    invalid = ~valid
    if rows is not None:
        invalid |= np.array([bool(v["missing"] or v.get("depth_clipped")) for v in rows])
    details["status"] = "tested" if not invalid.any() else "partial" if valid.any() else "untested"
    base = dict(shot=number, mode=shot["mode"], part=label, source=source)
    for a, b in _runs(invalid, start):
        report["issues"].append(dict(**base, code="unmeasured", frames=[a, b],
            beats=[float(beats[a-1]), float(beats[b-1])], suggestion=(
                "処理は部位の全体を測定できません。担当者は頂点の選択条件と、カメラからの奥行きを確認してください。")))
        failed = True
    for j, edge in enumerate(EDGES):
        for a, b in _runs(valid & (gaps[:, j] < pad[j] - 1.e-7), start):
            first = a - 1 - start
            k = int(np.argmin(gaps[first:b-start, j])) + first
            report["issues"].append(dict(**base, code="required_margin", edge=edge, frames=[a, b],
                beats=[float(beats[a-1]), float(beats[b-1])], peak_frame=start + k + 1,
                measured_px=round(float(gaps[k, j]), 5), required_px=float(pad[j]),
                deficit_px=round(float(pad[j] - gaps[k, j]), 5),
                suggestion="担当者は指定した辺の余白を増やし、同じカットで顔と反対側の手が収まるか再検査してください。"))
    return failed


def _proposal(bounds, spec, track, first, last, width, height, ramp):
    # 処理は既存の時間変化を一度除いてから、同じカットの全条件に共通する補正量を求めます。
    prior = spec.get("frame_adjust", [0., 0., 1.])
    if "shift_window" in spec:
        prior = [0., 0., prior[2]]
    targets = []
    affected = np.zeros(last - first + 1, dtype=bool)
    for gaps, pad, start in bounds:
        if "shift_window" in spec:
            sx, sy = track["optics"][start:start + len(gaps), :2].T
            gaps = gaps + np.column_stack((sx, -sx, -sy, sy)) * height
        targets.append((gaps, pad))
        index = start - (first - 1)
        affected[index:index + len(gaps)] |= (gaps < pad + .5).any(axis=1)
    proposal = _fit(targets, width, height, prior)
    # 担当者の一定の移動指定を残します。倍率を変える場合も処理はカット全体で同じ補正を使います。
    if (proposal is None or ramp < 2 or any(prior[:2]) or proposal[2] != 1.
            or not affected.any() or first == last):
        return proposal, None
    low, high = map(int, np.flatnonzero(affected)[[0, -1]])
    length = last - first
    # 区間が短いときに処理が急な移動を作らないように、片側の余裕が足りなければ補正を維持します。
    start, enter = (low - ramp, low) if low >= ramp else (0, 0)
    leave, end = (high, high + ramp) if high + ramp <= length else (length, length)
    if enter == 0 and leave == length:
        return proposal, None
    return proposal, [v / length for v in (start, enter, leave, end)]


def check_required(report, track, m, requirements, model, blender, log):
    if requirements is not None:
        validate_requirements(requirements)
    req = requirements or {}
    width, height = report["width"], report["height"]
    windows = _schedule(report, m, req)
    data = _surfaces(m, req, track, windows, width, height, model, blender, log, report)
    measure = _points(m, track, width, height)
    shots = m["plan"].get("shots") or default_shots(m["plan"])
    report["adjustments"] = []
    report["mesh"] = dict(status="untested", regions=req.get("regions", {}), samples=0)
    if data:
        report["limits"] += " 処理は指定領域の変形後の頂点から画面の四辺までの最小距離も測定します。処理は画面上の遮蔽を判定しません。"
        samples = {f for series in data.values() for f, row in series.items() if row["vertices"]}
        report["mesh"].update(status="tested" if samples else "untested", samples=len(samples))
    for number, (window, shot, spec) in enumerate(zip(windows, report["shots"], shots, strict=True), 1):
        if not window:
            continue
        first, last = shot["frames"]
        initial = len(report["issues"])
        failed = False
        bounds = []
        for label, a, b, pad in window:
            if label in PARTS or label in m["positions"]:
                gaps = measure(label)[a:b]
                failed |= _record(report, shot, number, label, "points", a, gaps, pad, m["beat"])
                bounds.append((gaps, pad, a))
            if label in data:
                rows = [data[label][str(f)] for f in range(a + 1, b + 1)]
                gaps = np.array([v.get("gaps") or [np.nan] * 4 for v in rows], float)
                missing = _record(report, shot, number, label, "vertices", a, gaps, pad, m["beat"], rows=rows)
                if missing and report["mesh"]["samples"]:
                    report["mesh"]["status"] = "partial"
                failed |= missing
                bounds.append((gaps, pad, a))
        if len(report["issues"]) == initial:
            continue
        # 補正処理は演出上の必須部位に加えて、既存の顔と全身カットの手足の代表点も守ります。
        for label in ("face", "hands", "feet") if shot["mode"] == "full" else ("face",):
            bounds.append((measure(label)[first-1:last], np.zeros(4), first-1))
        ramp = round(req.get("ease_seconds", 0.) * m["fps"])
        proposal, envelope = (None, None) if failed else _proposal(
            bounds, spec, track, first, last, width, height, ramp)
        row = dict(shot=number, frames=shot["frames"], frame_adjust=proposal)
        if envelope is not None:
            row["shift_window"] = envelope
        if proposal is None:
            row["reason"] = ("処理はすべての部位を測定できませんでした。" if failed else
                             "計算した移動量または画角が範囲を超えます。担当者は構図を変更してください。")
        report["adjustments"].append(row)
    report["issues"].sort(key=lambda v: v["frames"][0])
    return report


def adjust_camera(motion, report):
    """処理は検査した動作の撮影条件だけを複製先で更新します。"""
    from .io import fingerprint
    from .motion import validate_motion
    from .refine import motion_id

    if report.get("motion_id") != motion_id(motion):
        raise ValueError("担当者は同じ動作を対象にした画角レポートを指定してください。")
    output = deepcopy(motion)
    plan = output["plan"]
    shots = plan.get("shots") or default_shots(plan)
    changes = report["adjustments"]
    if any(row.get("frame_adjust") is None for row in changes):
        raise ValueError("撮影条件の一部に補正案がありません。担当者は未検査の部位と画角の範囲を確認してください。")
    for row in changes:
        spec = shots[row["shot"] - 1]
        spec["frame_adjust"] = deepcopy(row["frame_adjust"])
        spec.pop("shift_window", None)
        if "shift_window" in row:
            spec["shift_window"] = deepcopy(row["shift_window"])
    if changes:
        plan["shots"] = shots
        output["plan_id"] = fingerprint(plan)
    return validate_motion(output)
