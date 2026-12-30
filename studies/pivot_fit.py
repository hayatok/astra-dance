"""試験処理は同じ旋回を公開モデルに適用し、Blender の頂点から接地中の移動を再計算します。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def measure(model, source, target):
    """Blender 側の処理は基準姿勢で選んだ同じ頂点を、補正後のメッシュから時刻順に読みます。"""
    import bpy

    spec = importlib.util.spec_from_file_location("worker", ROOT / "src/astra_dance/worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    sole = worker.sibling("sole")
    motion = json.loads(Path(source).read_text(encoding="utf8"))
    profile = motion["rig"]
    worker.open_model(model)
    rig = worker.armature(profile["armature"])
    worker.apply_animation(rig, motion)
    frames = list(range(1, motion["frames"] + 1))
    audit = worker.mesh_audit(rig, motion, {"frames": frames, "track_soles": True})
    Path("audit.json").write_text(json.dumps(audit, ensure_ascii=False), encoding="utf8")
    scene = bpy.context.scene
    scene.frame_set(1)
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    rows, topology, feet = sole._discover(scene, bpy.context.evaluated_depsgraph_get(), rig, profile)
    groups = {}
    streams = {}
    for s in "lr":
        ids, info = sole._select(rows[s], feet[s], profile["height"], profile["floor"])
        if not ids or info["vertices"] != profile["sole_profile"][s]["vertices"]:
            raise ValueError(
                f"試験処理は {s} の基準姿勢の頂点数に差を検出しました。担当者は入力を確認してください。"
            )
        # 処理は傾けたときに別の部分が床へ近づく可能性を調べるため、選択範囲を広げた場合も測定します。
        wide = sorted(
            (name, index)
            for name, index, _, weight in rows[s]
            if weight is not None and name in info["objects"]
        )
        for key, selected in ((s, ids), (s + "_wide", wide)):
            groups[key] = {
                name: np.array([i for obj, i in selected if obj == name])
                for name in sorted({obj for obj, _ in selected})
            }
            streams[key] = []
    rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    for f in frames:
        scene.frame_set(f)
        graph = bpy.context.evaluated_depsgraph_get()
        points = {}
        for name, expected in topology.items():
            obj = scene.objects[name].evaluated_get(graph)
            if sole._topology(obj) != expected or expected[-1]:
                raise ValueError(
                    "処理は頂点の対応を確認できません。担当者はモデルの形状の変化を調べてください。"
                )
            points[name] = sole._points(obj)
        for key, objects in groups.items():
            streams[key].append(np.vstack([points[name][indices] for name, indices in objects.items()]))
    np.savez(target, **streams)


def observe(src, motion_file, blender):
    from astra_dance.bridge import blender_path
    from astra_dance.io import read

    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="astra-pivot-") as temp:
        path = Path(temp) / "points.npz"
        cmd = [
            blender_path(blender),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--offline-mode",
            "--threads",
            "1",
            "--python-exit-code",
            "13",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            str(src),
            str(motion_file),
            str(path),
        ]
        result = subprocess.run(
            cmd, cwd=temp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
        )
        if result.returncode:
            message = result.stdout.decode("utf8", errors="replace")
            raise RuntimeError(
                f"Blender は試験を完了できませんでした。担当者は記録を確認してください。\n{message[-2000:]}"
            )
        with np.load(path) as points:
            return dict(points), read(Path(temp) / "audit.json")


def variant(rig, plan, method):
    from astra_dance import motion, rock, spin
    from astra_dance.sole_fit import fit_leg

    def old_axis(sk, s):
        toe = sk.point(s + "_toe")[0] - sk.point(s + "_foot")[0] if s + "_toe" in sk.roles else 0.0
        return toe, *rock.levers(sk, s)

    def old_fit(body, s, **kwargs):
        return None if method == "bone" else fit_leg(body, s)

    axis = old_axis if method in ("bone", "before") else rock.pivot_point
    fit = fit_leg if method in ("after", "narrow") else old_fit
    with (
        patch.object(rock, "pivot_point", axis),
        patch.object(spin, "pivot_point", axis),
        patch.object(motion, "fit_leg", fit),
    ):
        return motion.generate_motion(plan, rig, fps=30, face_space=0.43)


def direct(xyz, mask, pivot, depth, *, wide=None):
    """処理は世界座標の頂点を直接比較し、接地中の変位と、傾ける区間ごとの変位を返します。"""
    from astra_dance.reference import runs

    xy = np.zeros((len(mask), 2))
    for i, j in runs(mask & ~pivot):
        xy[i:j] = np.median(xyz[i:j, :, :2] - xyz[i, :, :2], axis=1)
    step = np.diff(xy, axis=0)
    pairs = mask[:-1] & mask[1:] & (pivot[:-1] | pivot[1:])
    for f in np.flatnonzero(pairs):
        p, q = (xyz if wide is None else wide)[f : f + 2]
        z = 0.5 * (p[:, 2] + q[:, 2])
        weight = np.maximum(0.0, depth - (z - z.min()))
        step[f] = np.average(q[:, :2] - p[:, :2], axis=0, weights=weight)
    drift = np.linalg.norm(xy, axis=1)
    peaks = []
    for partial, intervals in enumerate((runs(mask[:-1] & mask[1:]), runs(pairs))):
        for i, j in intervals:
            dist = np.linalg.norm(np.cumsum(step[i:j], axis=0), axis=1)
            drift[i + 1 : j + 1] = np.maximum(drift[i + 1 : j + 1], dist)
            if partial:
                peaks.append((int(i) + 1, int(j) + 1, float(dist.max())))
    return drift, peaks


def persistent_patch(xyz, m, side, depth, scale):
    # 別の検算では、処理は旋回中に重みを更新せず、旋回開始時の同じ頂点群を追跡します。
    event = next((t for t in m["plan"]["spins"] if t["side"] == side), None)
    if event is None:
        return None
    start = event["beat"]
    lo, hi = np.searchsorted(m["beat"], [start, start + event.get("duration", 2.5)])
    block = xyz[lo:hi]
    dz = block[:, :, 2] - block[:, :, 2].min(axis=1, keepdims=True)
    weight = np.maximum(0.0, depth - dz[0])
    center = np.average(block[:, :, :2], axis=1, weights=weight)
    return {
        "frames": [int(lo) + 1, int(hi)],
        "first_count": int(np.count_nonzero(weight)),
        "persistent_count": int(np.sum(dz.max(axis=0) < depth)),
        "excursion_mm": np.linalg.norm(center - center[0], axis=1).max() * scale,
    }


def foot(m, body, side, points, audit):
    from scipy.spatial.transform import Rotation

    from astra_dance.kinematics import T, norm
    from astra_dance.sole_fit import predict_contacts

    sk = body.sk
    scale = sk.rig.get("unit_scale", 1.0) * 1000
    contact = np.asarray(m["contact"][side], bool)
    signs = np.asarray(m["pivot"][side])
    pivot = signs != 0
    xyz = points[side]
    full = points[side + "_wide"]
    h = xyz[:, :, 2].min(axis=1) - sk.rig["floor"]
    wide = full[:, :, 2].min(axis=1) - sk.rig["floor"]
    trace = audit["tracked_soles"][side]["trace"]
    audited = wide if "height_vertices" in audit["tracked_soles"][side] else h
    np.testing.assert_allclose(audited, [row["height"] for row in trace], atol=1.0e-6)
    drift, peaks = direct(xyz, contact, pivot, 0.002 * sk.leg, wide=full)
    narrow = direct(xyz, contact, pivot, 0.002 * sk.leg)[0]
    ankle = sk.roles[side + "_foot"]
    local = body.local[ankle]
    angle = Rotation.from_matrix(local[1:] @ T(local[:-1])).magnitude()
    item = {
        "vertices": xyz.shape[1],
        "wide_vertices": full.shape[1],
        "max_drift_mm": drift.max() * scale,
        "drift_frame": int(drift.argmax()) + 1,
        "pivot_episodes_mm": [[a, b, value * scale] for a, b, value in peaks],
        "spin": persistent_patch(full, m, side, 0.002 * sk.leg, scale),
        "flat_max_mm": max(row.get("drift", 0.0) for row in trace) * scale,
        "shape_max_mm": max(row.get("residual_p90", 0.0) for row in trace) * scale,
        "gap_mm": max(0.0, wide[contact].max()) * scale,
        "floor_mm": max(0.0, -wide.min()) * scale,
        "narrow_drift_mm": narrow.max() * scale,
        "narrow_floor_mm": max(0.0, -h.min()) * scale,
        "wide_height_diff_mm": (h - wide).max() * scale,
        "jump_apex_mm": wide[174:180].max() * scale,
        "max_local_degrees_sec": np.rad2deg(angle.max()) * m["fps"],
        "third_difference_mm": norm(np.diff(body.pos[ankle], n=3, axis=0)).max() * scale,
        "depth_sensitivity_mm": {
            str(width): direct(xyz, contact, pivot, width * sk.leg, wide=full)[0].max() * scale
            for width in (0.001, 0.003)
        },
    }
    pred = predict_contacts(body, side, contact, pivot=signs)
    if pred is not None:
        item["max_drift_error_mm"] = np.abs(drift - pred[0]).max() * scale
        item["max_height_error_mm"] = np.abs(wide - pred[1]).max() * scale
    return item


def injected(m):
    from astra_dance.motion import refresh
    from astra_dance.quality import evaluate
    from astra_dance.reference import runs

    rows = []
    for s in "lr":
        for i, j in runs(np.asarray(m["pivot"][s]) != 0):
            k = int((i + j) // 2)
            edited = np.array(m["root"], copy=True)
            edited[k, 0] += 0.015 / m["rig"].get("unit_scale", 1.0)
            test = refresh({**m, "root": edited})
            report = evaluate(test)
            found = any(
                v["code"] == "slide"
                and v["part"] == s + "_foot"
                and v["frames"][0] <= k + 1 <= v["frames"][1]
                for v in report["issues"]
            )
            rows.append({"side": s, "frame": k + 1, "detected": found})
    return rows


def without_extra(rig):
    old = {
        s: {k: v for k, v in row.items() if k != "pivot_samples"} for s, row in rig["sole_profile"].items()
    }
    return {**rig, "sole_profile": old}


def stress(rig):
    from astra_dance.motion import generate_motion
    from astra_dance.music import make_score
    from astra_dance.plan import plan_choreography
    from astra_dance.quality import evaluate

    score = make_score(120, 16)
    score["sections"] = [{"role": "chorus", "start": 0, "end": 16, "name": "A", "energy": 0.8}]
    findings = []
    for side in "lr":
        for direction in (-1, 1):
            for roll in (6, 18, 28):
                intent = {
                    "style": "jazz",
                    "footwork": "sway",
                    "stance": {"l": [0.18, 0.05, 5], "r": [-0.16, 0.05, -6]},
                    "spins": [
                        {"beat": t, "side": side, "duration": 2.5, "direction": d, "roll": roll}
                        for t, d in ((2, direction), (7, -direction))
                    ],
                    "jumps": [{"beat": 12, "air": 0.4, "trail": "r", "delay": 0.3, "roll": 12}],
                }
                plan = plan_choreography(score, intent)
                for fps in (12, 30, 60):
                    m = generate_motion(plan, rig, fps=fps, face_space=0.43)
                    report = evaluate(m)
                    findings.append(
                        {
                            "side": side,
                            "direction": direction,
                            "angle": roll,
                            "fps": fps,
                            "drift_mm": max(report["metrics"][s + "_slide_mm"] for s in "lr"),
                            "gap_mm": max(report["metrics"][s + "_float_mm"] for s in "lr"),
                            "issues": report["summary"],
                        }
                    )
    return findings


def timing(plan, rig):
    from astra_dance.io import encode
    from astra_dance.quality import evaluate

    rows = {}
    for method in ("before", "narrow", "after"):
        selected = rig if method == "after" else without_extra(rig)
        generation, inspection = [], []
        for _ in range(6):
            a = time.perf_counter()
            m = variant(selected, plan, method)
            b = time.perf_counter()
            evaluate(m)
            c = time.perf_counter()
            generation.append((b - a) * 1000)
            inspection.append((c - b) * 1000)
        rows[method] = {
            "rig_bytes": len(encode(selected).encode("utf8")),
            "generate_ms": np.median(generation[1:]),
            "evaluate_ms": np.median(inspection[1:]),
        }
    return rows


def free_foot(plan, rig):
    """処理は遊脚のつま先を下げる角度だけを変え、旋回中の靴の形と床からの距離を比較します。"""
    from scipy.spatial.transform import Rotation

    from astra_dance.kinematics import reconstruct
    from astra_dance.rig import Skeleton
    from astra_dance.sole_fit import _samples, predict_contacts

    sk = Skeleton(rig)
    p, q = _samples(sk, "r")
    foot, shin = (sk.roles["r_" + k] for k in ("foot", "shin"))
    scale = rig.get("unit_scale", 1.0) * 1000
    rows = []
    for pitch in (25, 32, 38, 42):
        trial = deepcopy(plan)
        trial["spins"][0]["pitch"] = pitch
        m = variant(rig, trial, "after")
        body = reconstruct(sk, m["root"], m["rotations"], m["fps"])
        a, b = body.delta[foot][42], body.delta[shin][42]
        rest = p + q
        current = p @ a.T + q @ b.T
        rest -= rest.mean(axis=0)
        current -= current.mean(axis=0)
        u, _, vt = np.linalg.svd(current.T @ rest)
        u[:, 2] *= np.sign(np.linalg.det(u @ vt))
        residual = np.linalg.norm(current - rest @ (u @ vt).T, axis=1)
        _, height = predict_contacts(body, "r", m["contact"]["r"], pivot=m["pivot"]["r"])
        rows.append(
            {
                "pitch": pitch,
                "frame": 43,
                "local_deg": np.rad2deg(Rotation.from_matrix(b.T @ a).magnitude()),
                "residual_p90_mm": np.quantile(residual, 0.9) * scale,
                "height_mm": height[42] * scale,
            }
        )
    return rows


def render(model, motion, dest, blender):
    from astra_dance.production import render_preview

    render_preview(
        motion,
        dest,
        model=model,
        engine="workbench",
        views=("front", "side"),
        width=360,
        height=240,
        frames=[30, 39, 43, 47, 51, 57, 64, 144, 174, 177, 181, 186],
        framing={"height": 0.34, "center": [0.02, -0.03, 0.105]},
        sheet_cols=2,
        studio=True,
        blender=blender,
    )


def run(models, out, blender, images=False):
    sys.path.insert(0, str(ROOT / "src"))
    from transfer import INPUTS

    from astra_dance.camera import check_camera
    from astra_dance.io import read, write
    from astra_dance.kinematics import reconstruct
    from astra_dance.plan import plan_choreography
    from astra_dance.quality import evaluate
    from astra_dance.rig import Skeleton, inspect_rig

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    base = ROOT / "examples/turn"
    plan = plan_choreography(read(base / "score.json"), read(base / "intent.json"))
    result = {}
    for actor in ("athlete", "infinity", "skater"):
        name, expected = INPUTS[actor]
        src = (models / name).resolve(strict=True)
        if hashlib.sha256(src.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"試験処理は {name} の識別値の差を検出しました。担当者は公開モデルの版を確認してください。"
            )
        rig = inspect_rig(src, calibrate_soles=True, blender=blender)
        result[actor] = {
            "blender": rig["blender"],
            "signature": rig["signature"],
            "pivot_samples": {s: len(rig["sole_profile"][s].get("pivot_samples", [])) for s in "lr"},
        }
        methods = ("before", "after") if actor == "skater" else ("bone", "before", "axis", "narrow", "after")
        baseline = None
        for method in methods:
            m = variant(rig if method == "after" else without_extra(rig), plan, method)
            if method == "before":
                before = m
            if baseline is None:
                baseline = m
            if m["plan_id"] != baseline["plan_id"] or any(
                not np.array_equal(m[key][s], baseline[key][s]) for key in ("contact", "pivot") for s in "lr"
            ):
                raise ValueError(
                    "試験処理は計画または接地時刻の差を検出しました。担当者は実験条件を確認してください。"
                )
            label = out / f"{actor}-{method}"
            source = label.with_suffix(".motion.json")
            write(source, m, False)
            points, audit = observe(src, source, blender)
            write(label.with_suffix(".audit.json"), audit, False)
            report = evaluate(m, audit=audit)
            write(label.with_suffix(".report.json"), report)
            body = reconstruct(Skeleton(m["rig"]), m["root"], m["rotations"], m["fps"])
            row = {s: foot(m, body, s, points, audit) for s in "lr"}
            row["summary"] = report["summary"]
            if method == "after":
                row["injected"] = injected(m)
                a, b = (check_camera(t, 832, 468) for t in (before, m))
                row["same_camera_diagnostics"] = a["shots"] == b["shots"] and a["issues"] == b["issues"]
                scale = rig.get("unit_scale", 1.0) * 1000
                row["root_max_mm"] = np.linalg.norm(before["root"] - m["root"], axis=1).max() * scale
                row["final_steps_max_mm"] = max(
                    np.linalg.norm(
                        before["positions"][s + "_foot"][195:] - m["positions"][s + "_foot"][195:], axis=1
                    ).max()
                    * scale
                    for s in "lr"
                )
            result[actor][method] = row
            if images and method in ("before", "after"):
                render(src, source, label.with_suffix(".png"), blender)
            print(actor, method, *(round(row[s]["max_drift_mm"], 3) for s in "lr"), flush=True)
        result[actor]["timing"] = timing(plan, rig)
        if actor != "skater":
            result[actor]["stress"] = stress(rig)
            result[actor]["free_foot"] = free_foot(plan, rig)
        write(out / f"{actor}.json", result[actor])
    write(out / "pivot-fit.json", result)


if __name__ == "__main__":
    if "--factory-startup" in sys.argv and "--" in sys.argv:
        measure(*sys.argv[sys.argv.index("--") + 1 :])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "models", type=Path, help="担当者は公開モデル 3 体を含むフォルダーを指定してください。"
        )
        parser.add_argument("out", type=Path, help="担当者は出力先に新しいフォルダーを指定してください。")
        parser.add_argument("--blender", help="担当者は使用する Blender の実行ファイルを指定できます。")
        parser.add_argument(
            "--images", action="store_true", help="処理は足元の比較用に正面と側面の画像を追加します。"
        )
        args = parser.parse_args()
        run(args.models, args.out, args.blender, args.images)
