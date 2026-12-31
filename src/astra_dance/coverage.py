"""報告処理は検査した範囲、測定方法、単位と未検査の対象を組み合わせて提示します。"""

from __future__ import annotations

from collections import Counter

import numpy as np


def _span(count, total):
    if count == 0:
        return "untested"
    return "tested" if count == total else "partial"


def _runs(mask):
    pairs = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)
    return [(int(a+1), int(b)) for a, b in pairs]


def mesh_input_id(motion, tracks=None):
    """処理は撮影計画だけを除き、面の再検査の判断と実際の引き継ぎに同じ入力を使います。"""
    from .expression import expression_tracks
    from .io import fingerprint

    body = {k: v for k, v in motion.items() if k not in ("plan", "plan_id")}
    plan = {k: v for k, v in motion["plan"].items() if k != "shots"}
    return fingerprint([body, plan, expression_tracks(motion) if tracks is None else tracks])


def _frame_argument(ranges):
    """処理は長い空白を優先して残し、変更を含む範囲を最大八つの指定にまとめます。"""
    gaps = sorted(range(1, len(ranges)), key=lambda i: ranges[i][0] - ranges[i-1][1], reverse=True)
    cuts = [0, *sorted(gaps[:7]), len(ranges)]
    groups = [(ranges[i][0], ranges[j-1][1]) for i, j in zip(cuts, cuts[1:])]
    return ",".join(str(a) if a == b else f"{a}:{b}" for a, b in groups)


def _rotation_priority(left, right):
    """処理は同じ回転を表す正負の符号を区別せず、最大の回転差が大きい骨を先に並べます。"""
    if left is None or right is None:
        return -1.
    a, b = np.asarray(left, float), np.asarray(right, float)
    # 二つの単位四元数の内積の絶対値は、回転角の差が大きいほど小さくなります。
    scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return float(np.min(np.abs(np.einsum("ij,ij->i", a, b)) / scale))


def recheck_motion(before, after):
    """処理は試行時の検査候補と、前の検査を引き継ぐための条件を別々に返します。"""
    from .expression import expression_tracks
    from .io import fingerprint

    result = {
        "scope": "full", "mesh_reuse": "blocked", "frames": None, "changed_frames": None,
        "ranges": None, "bones": None, "channels": None, "tracks": None,
    }
    if ((before["frames"], before["fps"]) != (after["frames"], after["fps"])
            or before["plan"]["score"]["times"][-1] != after["plan"]["score"]["times"][-1]):
        result["note"] = "フレーム数、毎秒の枚数か拍時刻表の終端が異なります。担当者は新しい動作の全体を検査してください。"
        return result
    if (before.get("model_id") != after.get("model_id")
            or fingerprint(before["rig"]) != fingerprint(after["rig"])):
        result["note"] = "モデルの識別子か骨格の情報が異なります。担当者は対象モデルで全体を検査してください。"
        return result
    try:
        old, new = expression_tracks(before), expression_tracks(after)
    except ValueError:
        result["note"] = "処理は表情や補助動作を照合できません。担当者は制御元を確認し、全体を検査してください。"
        return result

    n = after["frames"]
    changed = np.zeros(n, bool)
    tracks, bones, channels = set(), {}, set()

    def mark(kind, left, right):
        if left is None or right is None:
            changed[:] = True
        else:
            delta = np.not_equal(left, right).reshape(n, -1).any(axis=1)
            if not delta.any():
                return False
            changed[delta] = True
        tracks.add(kind)
        return True

    moved = mark("root", before["root"], after["root"])
    mark("beat", before["beat"], after["beat"])
    for kind in ("rotations", "positions", "targets", "contact", "pivot"):
        a, b = before.get(kind, {}), after.get(kind, {})
        for name in a.keys() | b.keys():
            if mark(kind, a.get(name), b.get(name)) and kind == "rotations":
                bones[name] = _rotation_priority(a.get(name), b.get(name))
    if moved:
        bones[after["rig"]["roles"]["pelvis"]] = -2.

    # 表情と補助動作の計算は制御元の登録順で結果を返します。両案の登録順が異なる場合も名前で照合します。
    def by_name(motion, values):
        names = motion["rig"].get("options", {}).get("channels") or {}
        return {k: row["values"] for k, row in zip(names, values, strict=True)}

    current = by_name(after, new)
    for name, values in by_name(before, old).items():
        if mark("channels", values, current[name]):
            channels.add(name)

    ranges = [[a, b] for a, b in _runs(changed)]
    count = int(changed.sum())
    result.update(changed_frames=count, ranges=ranges, bones=sorted(bones, key=lambda name: (bones[name], name)),
                  channels=sorted(channels), tracks=sorted(tracks))
    if count == 0:
        if mesh_input_id(before, old) == mesh_input_id(after, new):
            result.update(scope="unchanged" if before["plan_id"] == after["plan_id"] else "camera_only",
                          mesh_reuse="check_model_and_audit",
                          note="担当者は同じモデル、元の動作、面の検査結果と検査条件を照合してから再利用してください。")
        else:
            result["note"] = "時系列以外の入力も異なります。担当者は設定や履歴を確認し、全体を検査してください。"
    elif count < n:
        result.update(scope="partial", frames=_frame_argument(ranges),
                      note="同じモデルで試す場合、担当者は audit-mesh --frames に候補を指定できます。最終確認では全体を検査してください。")
    else:
        result["note"] = "全フレームに変更があります。担当者は新しい動作の全体を検査してください。"
    return result


def _support(foot, contact, pivot, mm):
    samples = {p["frame"]: p for p in foot.get("trace", []) if p.get("support_xy") is not None}
    runs = []
    planned = contact & (pivot != 0)
    for sign, key in ((1, "toe"), (-1, "heel")):
        for start, end in _runs(planned & (pivot == sign)):
            series = [samples[f] for f in range(start, end + 1) if f in samples]
            item = dict(frames=[start, end], contact=key, samples=len(series),
                        status=_span(len(series), end - start + 1), radius_mm=None)
            if len(series) > 1:
                xy = np.array([v["support_xy"] for v in series])
                radius = np.linalg.norm(xy - xy.mean(axis=0), axis=1) * mm
                item.update(radius_mm=round(float(radius.max()), 7),
                            peak_frame=series[int(np.argmax(radius))]["frame"],
                            min_vertices=min(v["support_vertices"] for v in series))
            runs.append(item)
    count = sum(x["samples"] for x in runs)
    total = int(planned.sum())
    return dict(method="near_floor_centroid_xy", unit="mm", band_mm=1, samples=count, expected=total,
                status=_span(count, total) if total else "not_applicable",
                confidence=foot.get("confidence", "none"), segments=sorted(runs, key=lambda x:x["frames"]),
                note="処理は最低点との差が 1 mm 以内の頂点の中心を推定し、旋回区間の平均位置からの最大距離を返します。担当者はこの距離を個々の頂点の滑りと区別してください。")


def _flat(foot, contact, pivot, mm):
    flat = contact & (pivot == 0)
    count = int(foot.get("contact_samples", 0)) if foot.get("status") == "ok" else 0
    total = int(flat.sum())
    drift = foot.get("max_horizontal_drift")
    return dict(method="same_vertex_xy", unit="mm", samples=count, expected=total,
                status=_span(count, total) if total else "not_applicable",
                intervals=len(_runs(flat)), peak_frame=foot.get("max_horizontal_frame"),
                anchor_frame=foot.get("anchor_frame"), confidence=foot.get("confidence", "none"),
                max_mm=None if drift is None else round(float(drift) * mm, 8),
                note="処理は旋回を除いた各接地区間で、開始時刻から同じ頂点が水平に動いた距離を比較します。")


def material_frames(hit):
    """処理は交差した時刻を材質別に集計し、分類の記録がない時刻を残します。"""
    if "by_material" not in hit:
        return None
    rows = hit["by_material"]
    seen = set(hit["frames"])
    groups = {}
    complete = isinstance(rows, dict) and set(rows) == {"surface", "outline", "unknown"}
    for name in ("surface", "outline", "unknown"):
        row = rows.get(name) if isinstance(rows, dict) else None
        values = row.get("frames") if isinstance(row, dict) else None
        if not isinstance(values, list) or any(type(f) is not int or f not in seen for f in values):
            complete = False
            values = []
        groups[name] = set(values)
    # 分類の一部が欠けた場合、処理は輪郭線以外の交差を否定できません。
    groups["unclassified"] = seen.difference(*groups.values()) if complete else seen
    return groups


def _tested_ranges(mesh, n):
    """処理は指定した全組で面の検査が完了した場合だけ、実際に検査した時刻を記録します。"""
    frames = mesh.get("tested_frames")
    if (not isinstance(frames, list) or not 0 < len(frames) == mesh["samples"] < n
            or any(type(f) is not int or not 1 <= f <= n for f in frames)):
        return None
    selected = set(frames)
    if len(selected) != len(frames):
        return None
    for row in mesh["intersections"]:
        if (row.get("status") != "tested" or row.get("samples") != len(frames)
                or row.get("untested_frames") or not selected.issuperset(row["frames"])
                or len(set(row["frames"])) != len(row["frames"])):
            return None
    mask = np.zeros(n, dtype=bool)
    mask[np.asarray(frames) - 1] = True
    return [list(pair) for pair in _runs(mask)]


def _pairs(mesh, n):
    hits = mesh.get("intersections", [])
    if not hits:
        return dict(status="untested", samples=0, pairs=[], method="triangle_intersection")
    rows = []
    for row in hits:
        count = row.get("samples", mesh["samples"])
        status = row.get("status", "tested")
        if status == "tested":
            status = _span(count, n)
        rows.append(dict(pair=row["pair"], status=status, samples=count, hits=len(row["frames"])))
        groups = material_frames(row)
        if groups is not None:
            rows[-1]["frames_by_material"] = {key: len(frames) for key, frames in groups.items()}
        if "contact_view" in row:
            rows[-1]["camera_frames"] = dict(Counter(item["status"] for item in row["contact_view"]))
    status = "tested" if all(v["status"] == "tested" for v in rows) else "partial"
    if all(v["status"] == "untested" for v in rows):
        status = "untested"
    preliminary = "isolated_meshes" in mesh
    if preliminary and status != "untested":
        status = "preliminary"
    result = dict(status=status, samples=mesh["samples"], pairs=rows, method="triangle_intersection",
                  scope="処理は指定した組の面の交差だけを検査します。指定外の部位と内部に完全に入った形状は未検査です。")
    if status == "partial" and (ranges := _tested_ranges(mesh, n)):
        result["tested_ranges"] = ranges
    return result


def coverage(motion, *, audit=None, camera=None, verification=None, evaluated=False):
    """処理は検査していない対象と、問題を検出しなかった対象を区別します。"""
    n = motion["frames"]
    scale = float(motion["rig"].get("unit_scale", 1.))
    mesh = (audit or {}).get("mesh", audit or {})
    actual = (verification or {}).get("verification", verification or {})
    pairs = _pairs(mesh, n)
    if mesh.get("contact_camera"):
        pairs["contact_camera"] = mesh["contact_camera"]
    if audit and audit.get("model_id"):
        pairs["model_id"] = audit["model_id"]
    if audit and "reused_from" in audit:
        pairs["reused_from"] = audit["reused_from"]
    checked = {"motion": "tested" if evaluated else "untested", "frames": n, "meters_per_unit": scale,
               "intersections": pairs, "camera": {"status": "untested"}, "soles": {}}
    recommendations = []
    if not evaluated:
        recommendations.append("担当者は evaluate で動作と拍を調べてください。")
    if camera:
        checked["camera"] = dict(status="tested", method="projection", samples=n, unit="px",
                                 surface=camera.get("mesh", {}).get("status", "untested"),
                                 issues=len(camera["issues"]), occlusion="untested")
        if camera["issues"]:
            recommendations.append("担当者は画角の指摘区間を映像で確認し、必要な部位とカメラ位置を再検討してください。")
    else:
        recommendations.append("担当者は check-camera で合図をする手や顔が画面に収まるか確認してください。")
    if pairs["status"] != "tested":
        recommendations.append("担当者は audit-mesh で衣装と身体の検査対象を指定し、領域が空でないことを確認して全フレームを検査してください。")
    elif any(row["hits"] for row in pairs["pairs"]):
        recommendations.append("担当者は交差した時刻を調べ、接合部と動作による貫通を区別してください。")
    if not actual:
        recommendations.append("担当者は verify-model で適用後の関節の位置を確認してください。")
    checked["applied"] = dict(status=_span(actual.get("samples", 0), n), samples=actual.get("samples", 0),
                              method="joint_heads", unit="mm", max_mm=actual.get("max_error_mm"))
    incomplete = False
    for side in "lr":
        contact = np.asarray(motion["contact"][side], bool)
        pivot = np.asarray(motion.get("pivot", {}).get(side, np.zeros(n)), int)
        auto = mesh.get("tracked_soles", {}).get(side, {})
        two = actual.get("soles", {}).get(side, {})
        info = dict(method="bone_two_points_3d", unit="mm", status="untested")
        if two:
            count = two.get("contact_samples")
            info.update(status=_span(count, int(contact.sum())) if count is not None else "legacy",
                        samples=count, flat_samples=two.get("flat_samples"), pivot_samples=two.get("pivot_samples"),
                        peak_frame=two.get("peak_frame"), anchor_frame=two.get("anchor_frame"),
                        max_mm=two.get("max_contact_drift_mm"),
                        note="処理は旋回中の踵の移動を含めます。担当者はこの値だけで足滑りを判定しないでください。")
        flat = _flat(auto, contact, pivot, scale * 1000)
        support = _support(auto, contact, pivot, scale * 1000)
        turning = np.zeros(n, dtype=bool)
        for event in motion.get("plan", {}).get("spins", []):
            if event["side"] == side:
                start = event["beat"]
                beat = np.asarray(motion["beat"])
                turning |= (beat >= start) & (beat < start + event.get("duration", 2.5))
        active = _support(auto, contact & turning, pivot, scale * 1000)
        support["note"] += " この集計はつま先や踵へ体重を移す前後を含みます。"
        active["note"] += " この集計は計画の spins が指定する回転中だけを対象にします。"
        incomplete |= any(v["status"] in ("untested", "partial") for v in (flat, support))
        checked["soles"][side] = dict(two_points=info, flat=flat, pivot=support, turning=active)
    if incomplete:
        recommendations.append("担当者は audit-mesh --track-soles で平らな接地と旋回時の支持域を分けて調べてください。")
    checked["next"] = recommendations or ["担当者は通常速度と半速の動画で決め姿勢、手の重なり、接地を確認してください。"]
    return checked


def brief(checked):
    return dict(motion=checked["motion"], camera=checked["camera"]["status"],
                intersections=checked["intersections"]["status"], applied=checked["applied"]["status"],
                soles={s: {k: v["status"] for k, v in row.items()} for s, row in checked["soles"].items()},
                next=checked["next"][0])


def _complete_window(check, total):
    """処理は区間の両端を含めて数えた枚数を各組の実測枚数と照合します。"""
    ranges = check.get("tested_ranges")
    if not isinstance(ranges, list) or not ranges or not check.get("pairs"):
        return False
    count = end = 0
    for span in ranges:
        if (not isinstance(span, list) or len(span) != 2 or any(type(i) is not int for i in span)
                or not end < span[0] <= span[1] <= total):
            return False
        count += span[1] - span[0] + 1
        end = span[1]
    return (count == check.get("samples") < total
            and all(row.get("samples") == count and row.get("status") == "partial"
                    and 0 <= row["hits"] <= count for row in check["pairs"]))


def _difference(before, after):
    return dict(before=before, after=after, delta=after-before)


def compare_intersections(a, b):
    """処理は同じ条件の全編比較と、検査した全時刻が一致する区間だけの比較を区別します。"""
    left, right = (r.get("coverage", {}).get("intersections", {}) for r in (a, b))
    window = all(x.get("status") == "partial" for x in (left, right))
    if window:
        if not _complete_window(left, a["frames"]) or not _complete_window(right, b["frames"]):
            return dict(status="incomplete", pairs=[])
        if left["tested_ranges"] != right["tested_ranges"]:
            return dict(status="different_inputs", pairs=[])
    elif any(x.get("status") != "tested" for x in (left, right)):
        return dict(status="incomplete", pairs=[])
    if not left.get("model_id") or not right.get("model_id") or not a.get("mesh_config") or not b.get("mesh_config"):
        return dict(status="unknown_inputs", pairs=[])
    if (any(a.get(k) != b.get(k) for k in ("mesh_config", "rig_id", "frames", "fps"))
            or left["model_id"] != right["model_id"]
            or [v["pair"] for v in left["pairs"]] != [v["pair"] for v in right["pairs"]]):
        return dict(status="different_inputs", pairs=[])
    pairs = []
    for x, y in zip(left["pairs"], right["pairs"], strict=True):
        row = dict(pair=x["pair"], **_difference(x["hits"], y["hits"]))
        m, n = x.get("frames_by_material"), y.get("frames_by_material")
        if (x["hits"] or y["hits"]) and m and n and m.keys() == n.keys():
            row["frames_by_material"] = {key: _difference(m[key], n[key]) for key in m}
        pairs.append(row)
    if window:
        return dict(status="compared_window", unit="frames", pairs=pairs,
                    tested_ranges=left["tested_ranges"], samples=left["samples"])
    return dict(status="compared", unit="frames", pairs=pairs)
