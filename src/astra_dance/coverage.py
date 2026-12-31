"""報告処理は検査した範囲、測定方法、単位と未検査の対象を組み合わせて提示します。"""

from __future__ import annotations

import numpy as np


def _span(count, total):
    if count == 0:
        return "untested"
    return "tested" if count == total else "partial"


def _runs(mask):
    pairs = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)
    return [(int(a+1), int(b)) for a, b in pairs]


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
    status = "tested" if all(v["status"] == "tested" for v in rows) else "partial"
    if all(v["status"] == "untested" for v in rows):
        status = "untested"
    preliminary = "isolated_meshes" in mesh
    if preliminary and status != "untested":
        status = "preliminary"
    return dict(status=status, samples=mesh["samples"], pairs=rows, method="triangle_intersection",
                scope="処理は指定した組の面の交差だけを検査します。指定外の部位と内部に完全に入った形状は未検査です。")


def coverage(motion, *, audit=None, camera=None, verification=None, evaluated=False):
    """処理は検査していない対象と、問題を検出しなかった対象を区別します。"""
    n = motion["frames"]
    scale = float(motion["rig"].get("unit_scale", 1.))
    mesh = (audit or {}).get("mesh", audit or {})
    actual = (verification or {}).get("verification", verification or {})
    pairs = _pairs(mesh, n)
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


def compare_intersections(a, b):
    """処理は同じモデルと検査条件で両方とも全区間を測れた場合に、部位の組ごとの交差フレーム数を比較します。"""
    left, right = (r.get("coverage", {}).get("intersections", {}) for r in (a, b))
    if any(x.get("status") != "tested" for x in (left, right)):
        return dict(status="incomplete", pairs=[])
    if not left.get("model_id") or not right.get("model_id") or not a.get("mesh_config") or not b.get("mesh_config"):
        return dict(status="unknown_inputs", pairs=[])
    if (any(a.get(k) != b.get(k) for k in ("mesh_config", "rig_id", "frames", "fps"))
            or left["model_id"] != right["model_id"]
            or [v["pair"] for v in left["pairs"]] != [v["pair"] for v in right["pairs"]]):
        return dict(status="different_inputs", pairs=[])
    pairs = [dict(pair=x["pair"], before=x["hits"], after=y["hits"], delta=y["hits"]-x["hits"])
             for x, y in zip(left["pairs"], right["pairs"])]
    return dict(status="compared", unit="frames", pairs=pairs)
