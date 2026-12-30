"""試験処理は、左右の脚の近似形状による予測と Blender での面の交差を比べます。"""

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
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _groups(worker, rig, profile, leg):
    """試験処理は、基準姿勢で左右の脚から受ける影響と面の高さを調べて三角形を分けます。"""
    import bpy

    sole = worker.sibling("sole")
    roles, bones = profile["roles"], profile["bones"]
    regions = {}
    for side in "lr":
        subtree = {roles[side + "_thigh"]}
        while children := {k for k, b in bones.items() if b["parent"] in subtree} - subtree:
            subtree.update(children)
        regions[side] = (None, None, subtree, None)
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    result = {}
    for obj in bpy.context.scene.objects:
        if not sole._affects(obj, rig):
            continue
        ev = obj.evaluated_get(graph)
        xyz = sole._points(ev)
        faces = ev.data.loop_triangles
        tri = np.empty((len(faces), 3), dtype=np.int32)
        faces.foreach_get("vertices", tri.ravel())
        weight, total = sole._weights(ev, np.arange(len(xyz)), rig, regions)
        strength = weight[:, :, 0] / np.maximum(total[:, None], 1.0e-8)
        center = xyz[tri].mean(axis=1)
        groups = {}
        for j, side in enumerate("lr"):
            own = strength[:, j][tri].mean(axis=1) > 0.5
            ankle, knee = (bones[roles[side + "_" + k]]["head"][2] for k in ("foot", "shin"))
            low = center[:, 2] <= ankle + 0.02 * leg
            high = center[:, 2] >= knee - 0.09 * leg
            for part, region in (
                ("shoe", low),
                ("shin", ~low & ~high),
                ("knee", high & (center[:, 2] <= knee + 0.09 * leg)),
            ):
                selected = tri[own & region]
                if len(selected):
                    ids, compact = np.unique(selected.ravel(), return_inverse=True)
                    groups[side + "_" + part] = (ids, compact.reshape(-1, 3))
        if groups:
            result[obj.name] = (sole._topology(ev), groups)
    rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    return result


def _parts(groups, sole):
    import bpy

    graph = bpy.context.evaluated_depsgraph_get()
    positions, triangles, counts = {}, {}, {}
    for name, (expected, regions) in groups.items():
        ev = bpy.context.scene.objects[name].evaluated_get(graph)
        if sole._topology(ev) != expected or expected[-1]:
            raise ValueError("三角形の対応が不明です。担当者は頂点数を変える処理を確認してください。")
        xyz = sole._points(ev)
        for key, (ids, tri) in regions.items():
            positions.setdefault(key, []).append(xyz[ids])
            triangles.setdefault(key, []).append(tri + counts.get(key, 0))
            counts[key] = counts.get(key, 0) + len(ids)
    return {k: (np.vstack(positions[k]), np.vstack(triangles[k])) for k in counts}


def _overlaps(a, b):
    from mathutils.bvhtree import BVHTree

    low = np.maximum(a[0].min(axis=0), b[0].min(axis=0))
    high = np.minimum(a[0].max(axis=0), b[0].max(axis=0))
    if np.any(low > high):
        return 0

    def tree(points, triangles):
        # 処理は両方の部位を囲む直方体が重なる範囲に達しない三角形だけを除きます。
        outside = np.concatenate([points < low, points > high], axis=1)
        ok = ~np.all(outside[triangles], axis=1).any(axis=1)
        if not np.any(ok):
            return None
        indices, remap = np.unique(triangles[ok].ravel(), return_inverse=True)
        return BVHTree.FromPolygons(
            points[indices].tolist(), remap.reshape(-1, 3).tolist(), all_triangles=True
        )

    first, second = tree(*a), tree(*b)
    return 0 if first is None or second is None else len(first.overlap(second))


def _dimensions(rig, profile, groups, sole, leg):
    """処理は検査用の太さを検討するため、基準姿勢の脚を床と平行な平面で切ります。"""
    import bpy

    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    data = _parts(groups, sole)
    rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    result = {}
    front = np.asarray(profile["front"])
    axes = np.column_stack((np.cross([0, 0, 1], front), front))
    for s in "lr":
        ankle, knee = (
            np.asarray(profile["bones"][profile["roles"][s + "_" + k]]["head"]) for k in ("foot", "shin")
        )
        table = []
        for t in (0.0, 0.2, 0.5, 0.75, 1.0):
            center = ankle + (knee - ankle) * t
            outline = []
            for name in ("shoe", "shin", "knee"):
                vertices, tri = data[s + "_" + name]
                xyz = (vertices[tri] - center) / leg
                other = np.roll(xyz, 1, axis=1)
                mask = (xyz[:, :, 2] >= 0) != (other[:, :, 2] >= 0)
                if mask.any():
                    a, b = xyz[mask], other[mask]
                    outline.append((a + (b - a) * (a[:, 2] / (a[:, 2] - b[:, 2]))[:, None]) @ axes)
            if not outline:
                continue
            v = np.vstack(outline)
            table.append([t, *np.round(v.min(axis=0), 4).tolist(), *np.round(v.max(axis=0), 4).tolist()])
        result[s] = table
    return result


def _measure(model, source, target, leg):
    import bpy

    spec = importlib.util.spec_from_file_location("worker", ROOT / "src/astra_dance/worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    m = json.loads(Path(source).read_text(encoding="utf8"))
    worker.open_model(model)
    rig = worker.armature(m["rig"]["armature"])
    worker.apply_animation(rig, m)
    groups = _groups(worker, rig, m["rig"], float(leg))
    sole = worker.sibling("sole")
    dimensions = _dimensions(rig, m["rig"], groups, sole, float(leg))
    parts = ("shoe", "shin", "knee")
    records = {f"{a}_{b}": [] for a in parts for b in parts}
    for f in range(1, m["frames"] + 1):
        bpy.context.scene.frame_set(f)
        data = _parts(groups, sole)
        for a in parts:
            for b in parts:
                records[f"{a}_{b}"].append(_overlaps(data["l_" + a], data["r_" + b]))
    counts = {k: len(v[1]) for k, v in data.items()}
    Path(target).write_text(
        json.dumps({"triangles": counts, "pairs": records, "dimensions": dimensions}), encoding="utf8"
    )


def measure(model, source, leg, blender=None):
    from astra_dance.bridge import blender_path
    from astra_dance.io import read

    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(dir=source.parent, prefix="legs-") as temp:
        dest = Path(temp) / "pairs.json"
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
            str(model),
            str(source),
            str(dest),
            str(leg),
        ]
        p = subprocess.run(
            cmd, cwd=temp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
        )
        if p.returncode:
            error = p.stdout.decode("utf8", errors="replace")
            raise RuntimeError(
                "Blender は脚の検査を完了できませんでした。担当者は記録を確認してください。\n" + error[-2000:]
            )
        return read(dest)


def trial(name):
    from astra_dance.io import read
    from astra_dance.music import make_score
    from astra_dance.plan import plan_choreography

    if name == "turn":
        base = ROOT / "examples/turn"
        return plan_choreography(read(base / "score.json"), read(base / "intent.json"))
    stance = {"l": [0.18, 0.0, 0], "r": [-0.18, 0.0, 0]}
    steps = []

    def step(beat, side, x, front, yaw=0, lift=0.08, swing=0.0, pitch=0):
        steps.append(
            {
                "beat": beat,
                "side": side,
                "x": x,
                "front": front,
                "yaw": yaw,
                "air": 1.0,
                "lift": lift,
                "pitch": pitch,
                "swing": [0.0, swing],
            }
        )

    if name in ("depth", "toe_out", "support"):
        # 処理は前後の間隔を広く取り、正面から見た足首の左右の順序だけを逆転させます。
        angle = 41 if name == "toe_out" else 15
        support = 12 if name == "support" else 0
        stance["l"][2], stance["r"][2] = support, -support
        step(2, "l", -0.24, 0.61, angle, 0.15, 0.17)
        step(4, "l", 0.18, 0.0, support, 0.15, 0.17)
        step(6, "r", 0.24, 0.61, -angle, 0.15, 0.17)
        step(7.8, "r", -0.18, 0.0, -support, 0.15, 0.17)
        n = 8
    elif name == "cross":
        # 処理は内向きのつま先、床付近の交差、高く上げた靴、内側へ曲げた膝を順に作ります。
        step(2, "l", -0.016, 0.025, -64)
        step(4, "l", 0.18, 0.0)
        step(6, "l", -0.37, 0.03, 2, 0.052)
        step(7.8, "l", 0.18, 0.0, 0, 0.045)
        step(10, "r", 0.39, 0.03, -10, 0.34, 0.06, 22)
        step(12, "r", -0.18, 0.0, 0, 0.26, -0.08, -10)
        step(14, "l", 0.094, 0.0, -65)
        step(15.6, "r", -0.094, 0.0, 65)
        n = 16
    else:
        raise ValueError("担当者は試験の種類を turn、depth、toe_out、support、cross から指定してください。")
    return plan_choreography(make_score(120, n), {"style": "jazz", "stance": stance, "footprints": steps})


def _reference(record):
    p = {k: np.asarray(values) > 0 for k, values in record["pairs"].items()}
    return {
        "shoe_shoe": p["shoe_shoe"],
        "l_shoe_shin": p["shoe_shin"] | p["shoe_knee"],
        "r_shoe_shin": p["shin_shoe"] | p["knee_shoe"],
        "shin_shin": p["shin_shin"] | p["shin_knee"] | p["knee_shin"],
        "knee_knee": p["knee_knee"],
    }


def _compare(traces, reference):
    from astra_dance.reference import runs

    metrics = {}
    for k in (*traces, "any"):
        pred = traces[k] < 0 if k in traces else np.any([v < 0 for v in traces.values()], axis=0)
        actual = reference[k] if k in traces else np.any(list(reference.values()), axis=0)
        metrics[k] = {
            "tp": int(np.count_nonzero(pred & actual)),
            "fp": np.flatnonzero(pred & ~actual).tolist(),
            "fn": np.flatnonzero(~pred & actual).tolist(),
            "events": len(runs(actual)),
            "events_missed": sum(not np.any(pred[a:b]) for a, b in runs(actual)),
        }
        for label in ("fp", "fn"):
            metrics[k][label] = [i + 1 for i in metrics[k][label]]
    return metrics


def _comparison(m, dimensions, record):
    from astra_dance.kinematics import norm, reconstruct
    from astra_dance.leg_space import _checked_dimensions, _foot, _hulls, _traces, leg_space
    from astra_dance.rig import Skeleton

    sk = Skeleton(m["rig"])
    shapes = {s: _foot(sk, s) for s in "lr"}
    simpler = {s: _foot(sk, s, calibrated=False) for s in "lr"}
    samples = _checked_dimensions(m["rig"], dimensions)
    body = reconstruct(sk, m["root"], m["rotations"], m["fps"])
    ankle_gap = norm(body.pos[sk.roles["l_foot"]] - body.pos[sk.roles["r_foot"]]) / sk.leg
    ankle_gap -= shapes["l"].shoe + shapes["r"].shoe
    truth = _reference(record)
    variants = {
        "front": _traces(m, sk, shapes, front=True),
        "no_width": _traces(m, sk, simpler),
        "capsule": _traces(m, sk, shapes),
        "surface": _traces(m, sk, {}, samples=samples),
    }
    for k, count in [(1, 13), (2, 49), (3, 145)]:
        variants[f"axes_{count}"] = _hulls(body, samples, order=k)
    result = {k: _compare(traces, truth) for k, traces in variants.items()}
    result["ankle"] = _compare({"shoe_shoe": ankle_gap}, {"shoe_shoe": truth["shoe_shoe"]})
    elapsed = {}
    reports = {}
    for label, calibration in (("capsule", None), ("surface", dimensions)):
        times = []
        for _ in range(4):
            start = time.perf_counter()
            report = leg_space(m, dimensions=calibration, limit=None)
            times.append((time.perf_counter() - start) * 1000)
        elapsed[label] = round(float(np.median(times[1:])), 3)
        mask = np.zeros(m["frames"], bool)
        for issue in report["issues"]:
            a, b = issue["frames"]
            mask[a - 1 : b] = True
        if not np.array_equal(mask, np.any([v < 0 for v in variants[label].values()], axis=0)):
            raise ValueError(
                "検査の区間と毎フレームの判定が一致しません。担当者は区間の変換処理を確認してください。"
            )
        reports[label] = report
    return {"frames": m["frames"], "comparisons": result, "median_ms": elapsed, "reports": reports}


def _total(data):
    totals = {}
    for record in data.values():
        for trial_result in record["trials"].values():
            for variant, groups in trial_result["comparisons"].items():
                for key, result in groups.items():
                    stats = totals.setdefault(variant, {}).setdefault(key, dict.fromkeys(result, 0))
                    for metric, v in result.items():
                        stats[metric] += len(v) if isinstance(v, list) else v
    return totals


def verify(model, motion, reference, blender=None):
    """担当者は公開モデルの同じ動作で、変形後の面を使う検査処理と比較用の実測を照合できます。"""
    from astra_dance.leg_space import audit_legs

    start = time.perf_counter()
    report = audit_legs(model, motion, blender=blender)
    seconds = time.perf_counter() - start
    for row in report["intersections"]:
        key = "_".join(v[2:] for v in row["pair"])
        counts = reference["pairs"][key]
        frames = (np.flatnonzero(counts) + 1).tolist()
        if row["frames"] != frames or row["max_intersecting_triangles"] != max(counts):
            raise ValueError(
                f"検査処理は {key} で実測値の差を検出しました。担当者は面の分割を確認してください。"
            )
    return {"seconds": round(seconds, 3), "audit": report}


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from transfer import INPUTS

    from astra_dance.io import encode, read, write
    from astra_dance.leg_space import leg_dimensions
    from astra_dance.motion import generate_motion
    from astra_dance.rig import Skeleton, inspect_rig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", type=Path, help="担当者は検証用の公開モデルを置いたフォルダーを指定してください。"
    )
    parser.add_argument("out", type=Path, help="担当者は新しい出力フォルダーを指定してください。")
    parser.add_argument("--blender", help="担当者は必要に応じて Blender の実行ファイルを指定してください。")
    parser.add_argument(
        "--verify", action="store_true", help="処理は比較実験の後、全フレームを audit_legs でも検査します。"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    for actor in ("athlete", "skater", "infinity"):
        name, expected = INPUTS[actor]
        model = (args.models / name).resolve(strict=True)
        if hashlib.sha256(model.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"試験処理は {name} の識別値の差を検出しました。担当者は配布ファイルを確認してください。"
            )
        rig = inspect_rig(model, calibrate_soles=True, blender=args.blender)
        start = time.perf_counter()
        dims = leg_dimensions(model, rig, blender=args.blender)
        duration = time.perf_counter() - start
        profile = out / f"{actor}.dimensions.json"
        write(profile, dims, False)
        result[actor] = {
            "blender": rig["blender"],
            "dimensions_seconds": round(duration, 3),
            "dimensions_bytes": len(encode(dims).encode("utf8")),
            "trials": {},
        }
        for name in ("turn", "cross", "depth", "toe_out", "support"):
            prefix = out / f"{actor}-{name}"
            motion_path = prefix.with_suffix(".motion.json")
            m = generate_motion(trial(name), rig, fps=30, face_space=0.43)
            write(motion_path, m, False)
            audit = measure(model, motion_path, Skeleton(rig).leg, args.blender)
            write(prefix.with_suffix(".pairs.json"), audit, False)
            record = _comparison(read(motion_path), read(profile), audit)
            write(prefix.with_suffix(".checks.json"), record)
            if args.verify:
                direct = verify(model, read(motion_path), audit, args.blender)
                write(prefix.with_suffix(".audit.json"), direct)
            result[actor]["trials"][name] = {k: v for k, v in record.items() if k != "reports"}
            print(f"試験処理は {actor} の {name} について {m['frames']} フレームを照合しました。", flush=True)
    write(out / "comparison.json", {"models": result, "total": _total(result)})


if __name__ == "__main__":
    if "--" in sys.argv:
        _measure(*sys.argv[sys.argv.index("--") + 1 :])
    else:
        main()
