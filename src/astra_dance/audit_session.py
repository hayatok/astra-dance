"""検査処理は確定した区間だけを別々に保存し、再開時に入力と各区間の内容を照合します。"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np


def _digest(data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def _store(path, data):
    # 処理は完全に書き終わったファイルだけに確定名を付けます。同時に作成された記録は置き換えません。
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".astra-", suffix=".tmp",
                                     encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if os.name == "nt":
            temp.rename(path)
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _load(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("担当者は再開用の通常のファイルを指定してください。")
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, ValueError, OSError) as exc:
        raise ValueError("処理は完了区間を読めません。担当者は別の空の保存先で再検査してください。") from exc
    if not isinstance(row, dict):
        raise ValueError("再開用のデータ形式が異なります。担当者は新しい保存先を指定してください。")
    return row


def _material_counts(hit):
    rows = hit.get("by_material")
    if not isinstance(rows, dict) or set(rows) != {"surface", "outline", "unknown"}:
        return False
    seen = set()
    total = 0
    for row in rows.values():
        if not isinstance(row, dict):
            return False
        frames = row.get("frames")
        count = row.get("triangle_pairs")
        if (not isinstance(frames, list) or any(type(f) is not int for f in frames)
                or frames != sorted(set(frames)) or type(count) is not int
                or count < len(frames) or bool(count) != bool(frames)):
            return False
        seen.update(frames)
        total += count
    peak = hit["max_intersecting_triangles"]
    return seen == set(hit["frames"]) and peak <= total <= peak * len(seen)


def _validate(record, frames):
    if record.get("tested_frames") != frames or record.get("samples") != len(frames):
        raise ValueError("検査記録のフレームに不足か重複があります。担当者は新しい保存先で再検査してください。")
    selected = set(frames)
    for key in ("soles", "knees", "tracked_soles"):
        for row in record.get(key, {}).values():
            if key == "tracked_soles" and row.get("status") == "unavailable":
                continue
            if [v["frame"] for v in row["trace"]] != frames:
                raise ValueError("検査記録の頂点の時系列と検査区間が一致しません。担当者は再検査してください。")
    for hit in record["intersections"]:
        a, b = hit["frames"], hit.get("untested_frames", [])
        if "outline_materials" in record and not _material_counts(hit):
            raise ValueError("材質別の集計と交差した時刻が一致しません。担当者は別の保存先で再検査してください。")
        if "contact_camera" in record:
            rows = hit.get("contact_view", [])
            limit = record["contact_camera"]["max_samples"]
            if ([row["frame"] for row in rows] != a
                    or any(not 1 <= len(row["samples"]) <= min(limit, row["triangle_pairs"]) for row in rows)):
                raise ValueError("処理はカメラの候補点と交差した時刻を照合できません。担当者は再検査してください。")
        suggestions=hit.get("directions_cm",[])
        if suggestions and (any(not isinstance(item,list) or len(item)!=10 or type(item[0])!=int for item in suggestions)
                            or [item[0] for item in suggestions]!=a):
            raise ValueError("処理は手の移動量と交差の時刻を照合できません。担当者は別の保存先で再検査してください。")
        if (a != sorted(set(a)) or b != sorted(set(b)) or set(a) & set(b)
                or (set(a) | set(b)) - selected or hit["samples"] != len(frames) - len(b)):
            raise ValueError("検査記録に区間外または重複した交差があります。担当者は再検査してください。")


def _tracked(rows, side, motion, frames, sole):
    flat = np.asarray(motion["contact"][side], bool) & (np.asarray(motion.get("pivot", {}).get(side, 0)) == 0)
    schedule = sole._schedule(frames, flat)
    for item in rows:
        if item["status"] == "unavailable":
            return sole._empty(schedule, item["message"])
    result = dict(rows[0])
    for key in ("objects", "confidence", "vertices", "height_vertices", "rest_height"):
        if any(v.get(key) != result.get(key) for v in rows):
            raise ValueError("左右の靴底の候補が区間で異なります。担当者は同じ表示設定で一括検査してください。")
    result.update(samples=len(frames), contact_samples=sum(bool(v) for v in schedule.values()),
                  extra_anchors=len(set(schedule.values()) - {0} - schedule.keys()),
                  trace=[v for row in rows for v in row["trace"]])
    if [q["anchor"] for q in result["trace"]] != [n or None for n in schedule.values()]:
        raise ValueError("処理が測定した接地開始時刻が動作と異なります。担当者は一括検査してください。")
    for key, op, fields in (
        ("min_height", min, ["min_frame", "min_vertex"]),
        ("max_abs_contact_height", max, ["max_abs_contact_frame", "contact_height", "contact_vertex"]),
        ("max_horizontal_drift", max, ["max_horizontal_frame", "anchor_frame", "drift_vertex"]),
    ):
        best = op((v for v in rows if v[key] is not None), key=lambda v: v[key], default=None)
        if best:
            result.update({k: best[k] for k in [key, *fields]})
    result.update(status="ok", message="")
    return sole.describe_contact(result, side)


def merge(chunks, frames, motion, helper, sole):
    combined = [f for part in chunks for f in part["tested_frames"]]
    if combined != frames or frames != sorted(set(frames)):
        raise ValueError("検査区間に重複、順序の誤りまたは欠落があります。担当者は別の保存先に検査を作り直してください。")
    result = deepcopy(chunks[0])
    result.update(samples=len(frames), tested_frames=frames)
    if any(c.get("contact_camera") != result.get("contact_camera") for c in chunks):
        raise ValueError("検査したカメラが区間ごとに異なります。担当者は新しい保存先を指定してください。")
    if any(c.get("outline_materials") != result.get("outline_materials") for c in chunks):
        raise ValueError("輪郭線の材質の指定が区間ごとに異なります。担当者は新しい保存先を指定してください。")
    if "outline_materials" in result:
        unmatched = set(result["outline_materials"])
        for part in chunks:
            unmatched.intersection_update(part["unmatched_outline_materials"])
        result["unmatched_outline_materials"] = sorted(unmatched)
    for label, summary in result.get("regions", {}).items():
        rows = [c["regions"][label] for c in chunks]
        summary["min_triangles"] = min(x["min_triangles"] for x in rows)
        summary["max_triangles"] = max(x["max_triangles"] for x in rows)
        summary["empty_frames"] = [f for x in rows for f in x["empty_frames"]]
        for row in rows:
            for obj, missing in row["missing"].items():
                summary["missing"][obj] = sorted(set(summary["missing"].get(obj, [])) | set(missing))
        summary["status"] = _status(len(frames) - len(summary["empty_frames"]), rows)
    for i, hit in enumerate(result["intersections"]):
        rows = [c["intersections"][i] for c in chunks]
        if any(v["pair"] != hit["pair"] for v in rows):
            raise ValueError("検査対象の組が変更されています。担当者は新しい保存先を指定してください。")
        hit["frames"] = [f for x in rows for f in x["frames"]]
        if "contact_camera" in result:
            hit["contact_view"] = [v for x in rows for v in x["contact_view"]]
        for category, summary in hit.get("by_material", {}).items():
            values = [x["by_material"][category] for x in rows]
            summary["frames"] = [f for v in values for f in v["frames"]]
            summary["triangle_pairs"] = sum(v["triangle_pairs"] for v in values)
        estimates = [r for x in rows for r in x.get("directions_cm", [])]
        if estimates:
            hit["directions_cm"] = estimates
        hit["max_intersecting_triangles"] = max(x["max_intersecting_triangles"] for x in rows)
        hit["samples"] = sum(x["samples"] for x in rows)
        hit["status"] = _status(hit["samples"], rows)
        missing = [f for x in rows for f in x.get("untested_frames", [])]
        if missing:
            hit["untested_frames"] = missing
    for side in result["soles"]:
        trace = [r["height"] for c in chunks for r in c["soles"][side]["trace"]]
        result["soles"][side] = helper._clearance(frames, trace, motion["contact"][side])
    for side in result.get("knees", {}):
        trace = [r for c in chunks for r in c["knees"][side]["trace"]]
        result["knees"][side] = helper._knee_summary(trace, result["knees"][side]["radius"])
    for side in result.get("tracked_soles", {}):
        rows = [c["tracked_soles"][side] for c in chunks]
        result["tracked_soles"][side] = _tracked(rows, side, motion, frames, sole)
    _validate(result, frames)
    return result


def _status(samples, rows):
    if not samples:
        return "untested"
    return "tested" if all(v["status"] == "tested" for v in rows) else "partial"


def _prepare(root, manifest, paths):
    root.mkdir(exist_ok=True, parents=True)
    meta = root / "manifest.json"
    contents = [p for p in root.iterdir() if not (p.name.startswith(".astra-") and p.suffix == ".tmp")]
    if contents:
        if not meta.is_file() or _load(meta) != manifest:
            raise ValueError("保存済みの検査とモデル、動作、設定、区間数または実行環境が異なります。担当者は別の再開先を指定してください。")
        if set(contents) - {meta, *paths}:
            raise ValueError("再開先に別のファイルがあります。担当者はこの検査専用の保存場所を指定してください。")
        gap = False
        for path in paths:
            if not path.exists():
                gap = True
            elif gap:
                raise ValueError("完了した区間の途中に欠落があります。担当者は新しい保存先で再検査してください。")
    else:
        _store(meta, manifest)


def run(rig, motion, options, session, *, helper, sole, regions, bound, emit=None, camera=None):
    frames = options["frames"]
    root = Path(session["folder"]) if session else None
    size = session["size"] if session else len(frames)
    batches = [frames[i:i+size] for i in range(0, len(frames), size)]
    if root:
        paths = [root / f"part-{i:06d}.json" for i in range(1, len(batches)+1)]
        manifest = {**session["identity"], "size": size, "count": len(frames)}
        _prepare(root, manifest, paths)
        identity = _digest(manifest)
    completed = 0
    chunks = []
    last = 0.

    def event(stage, index, frame):
        nonlocal last
        if not emit:
            return
        if stage in ("surface", "soles") and index not in (1, len(batch)) and time.monotonic() - last < 1.:
            return
        last = time.monotonic()
        emit(dict(stage=stage, frame=frame, batch=number, batches=len(batches), sample=index,
                  batch_samples=len(batch), completed=completed, total=len(frames)))

    for number, batch in enumerate(batches, 1):
        path = paths[number-1] if root else None
        if path and path.exists():
            row = _load(path)
            data = row.get("data")
            if (row.get("id") != identity or not isinstance(data, dict)
                    or row.get("sha256") != _digest(data) or row.get("batch") != number):
                raise ValueError("保存区間の内容または順序が一致しません。担当者は新しい保存先で再検査してください。")
            _validate(data, batch)
            action = "reused"
        else:
            event("begin", 0, batch[0])
            extra = {"camera": camera} if camera is not None else {}
            data = helper.audit(rig, motion, dict(options, frames=batch), bound, regions,
                                event if emit else None, **extra)
            if options.get("track_soles"):
                data["tracked_soles"] = sole.measure_soles(rig, motion, batch, event if emit else None)
            _validate(data, batch)
            if path:
                _store(path, dict(id=identity, batch=number, data=data, sha256=_digest(data)))
            action = "completed"
        chunks.append(data)
        completed += len(batch)
        event(action, len(batch), batch[-1])
    return chunks[0] if len(chunks) == 1 else merge(chunks, frames, motion, helper, sole)
