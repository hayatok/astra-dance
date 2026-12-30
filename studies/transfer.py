"""試験処理は同じ計画を三つの骨格で再生し、回転の移し替えと再計算の結果を比較します。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "athlete": (
        "female-athlete-rigged.glb",
        "c40e86e7e3566990b46472e231b21eb5e10581a1491fc453b49f062c45c332f6",
    ),
    "skater": (
        "character-feminine.glb",
        "fe60ec103e17295503ed9848876ea96fe297d7104e4266702f36816ec18a73e1",
    ),
    "infinity": (
        "Infinity.glb",
        "e1ff6b56b43c2d66135b464a2229cafbf71759e42e602807d9de5de08bf8faa8",
    ),
}
METHODS = ("local", "axes", "directions", "retarget")
STILLS = (30, 165, 285)


def choreograph():
    from astra_dance.music import make_score
    from astra_dance.plan import plan_choreography

    score = make_score(120, 24)
    score["sections"] = [
        {"name": "A", "role": "verse", "start": 0, "end": 8, "energy": 0.48},
        {"name": "B", "role": "chorus", "start": 8, "end": 16, "energy": 0.87},
        {"name": "C", "role": "bridge", "start": 16, "end": 24, "energy": 0.61},
    ]
    directions = {
        "sections": {
            "A": {"footwork": "step_touch"},
            "B": {"footwork": "travel", "travel": [0.24, -0.04]},
            "C": {"footwork": "still"},
        }
    }
    return plan_choreography(score, directions, style="kpop")


def correspondence(source, target):
    if set(source.roles) != set(target.roles) or len(source.spine) != len(target.spine):
        raise ValueError(
            "三つの骨格で役割か背骨の数が一致しません。担当者は検証用の GLB と変換表を確認してください。"
        )
    pairs = {target.roles[role]: bone for role, bone in source.roles.items()}
    for a, b in zip(source.spine, target.spine, strict=True):
        if pairs.setdefault(b, a) != a:
            raise ValueError(
                "背骨の順番と役割が一致しません。担当者はボーン階層を確認してください。"
            )
    return pairs


def transfer(src, target_motion, method):
    from astra_dance.kinematics import Body, aim, from_quat, reconstruct
    from astra_dance.motion import refresh, retarget
    from astra_dance.rig import Skeleton

    target = target_motion["rig"]
    if method == "retarget":
        return retarget(src, target)
    a, b = Skeleton(src["rig"]), Skeleton(target)
    mapping = correspondence(a, b)
    offsets = {}
    if method == "directions":
        for side in ("l_", "r_"):
            for first, second in (
                ("thigh", "shin"),
                ("shin", "foot"),
                ("upper_arm", "forearm"),
                ("forearm", "hand"),
            ):
                u, v = side + first, side + second
                offsets[b.roles[u]] = aim(
                    b.point(v) - b.point(u), a.point(v) - a.point(u)
                )
    root = b.pelvis + (np.asarray(src["root"]) - a.pelvis) * b.leg / a.leg
    old = reconstruct(a, src["root"], src["rotations"], src["fps"])
    body = Body(b, root, src["fps"])
    for name in b.order:
        key = mapping.get(name)
        if key is None:
            body.set(name)
        elif method == "local":
            q = src["rotations"].get(key)
            body.set(name, local=from_quat(q) if q is not None else None)
        elif method in ("axes", "directions"):
            delta = old.delta[key]
            body.set(name, world=delta @ offsets[name] if name in offsets else delta)
        else:
            raise ValueError(
                "試験処理は未知の変換方法を受け取りました。担当者は試験条件を確認してください。"
            )
    # 試験処理は対照条件で回転と腰の位置から関節位置を再計算します。保存用の目標には変換先の座標を使います。
    return refresh(
        {
            **src,
            "rig": target,
            "root": root,
            "rotations": body.rotations(),
            "targets": target_motion["targets"],
        }
    )


def norm(x):
    return np.linalg.norm(x, axis=-1)


def bend(points, side, chain):
    a, b, c = (np.asarray(points[side + "_" + part]) for part in chain)
    u, v = b - a, c - b
    return np.rad2deg(np.arctan2(norm(np.cross(u, v)), np.sum(u * v, axis=-1)))


def relative(src, dst):
    from astra_dance.rig import Skeleton

    a, b = Skeleton(src["rig"]), Skeleton(dst["rig"])
    p, q = src["positions"], dst["positions"]
    report = {}
    for ref in ("head", "pelvis", "upper_arm"):
        error = []
        for s in "lr":
            key = s + "_" + ref if ref == "upper_arm" else ref
            old = (np.asarray(p[s + "_hand"]) - p[key]) / a.arms[s].sum()
            new = (np.asarray(q[s + "_hand"]) - q[key]) / b.arms[s].sum()
            error.append(norm(old - new))
        report["hand_" + ref + "_pct_arm"] = 100 * float(np.mean(error))
    for joint, chain in (
        ("knee", ("thigh", "shin", "foot")),
        ("elbow", ("upper_arm", "forearm", "hand")),
    ):
        angle = np.array([abs(bend(p, s, chain) - bend(q, s, chain)) for s in "lr"])
        report[joint + "_mae_deg"] = float(np.mean(angle))
        report[joint + "_max_deg"] = float(np.max(angle))
    return report


def contact(src, dst):
    from astra_dance.rig import Skeleton

    sk = Skeleton(dst["rig"])
    drift = np.zeros(src["frames"])
    floor = np.zeros(src["frames"])
    mismatch = 0
    for s in "lr":
        mask = np.asarray(src["contact"][s], dtype=bool)
        mismatch += int((mask != np.asarray(dst["contact"][s], dtype=bool)).sum())
        foot = np.stack(
            [dst["positions"][s + "_" + k] for k in ("heel", "ball")], axis=1
        )
        change = np.diff(np.r_[0, mask.astype(int), 0])
        for i, j in zip(
            np.flatnonzero(change == 1), np.flatnonzero(change == -1), strict=True
        ):
            d = norm(foot[i:j, :, :2] - foot[i, :, :2]).max(axis=1)
            drift[i:j] = np.maximum(drift[i:j], d)
            floor[i:j] = np.maximum(floor[i:j], np.abs(foot[i:j, :, 2]).max(axis=1))
    return {
        "max_drift_pct_leg": float(drift.max() * 100 / sk.leg),
        "drift_frame": int(drift.argmax()) + 1,
        "max_floor_pct_leg": float(floor.max() * 100 / sk.leg),
        "floor_frame": int(floor.argmax()) + 1,
        "different_foot_frames": mismatch,
    }


def describe(sk):
    return {
        "height": sk.height,
        "leg": sk.leg,
        "arm": float(np.mean([sk.arms[s].sum() for s in "lr"])),
        "bones": len(sk.bones),
        "roles": len(sk.roles),
        "spine_with_neck": sk.spine,
        "scale": sk.scale,
        "unit_scale": sk.rig["unit_scale"],
    }


def prepare(models, out, exe):
    import scipy

    from astra_dance.io import write
    from astra_dance.motion import generate_motion, validate_motion
    from astra_dance.rig import Skeleton, inspect_rig

    plan = choreograph()
    write(out / "plan.json", plan)
    result = {
        "schema": "astra.transfer-study/1",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "models": {},
        "source": {},
        "identity_max_role_delta": {},
        "pairs": {},
    }
    sources = {}
    for key, (file, sha) in INPUTS.items():
        path = models / file
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(
                f"入力ファイル {file} が検証版と異なります。担当者は docs/research/models.md を参照してください。"
            )
        profile = inspect_rig(path, blender=exe)
        sk = Skeleton(profile)
        m = generate_motion(plan, profile, fps=30)
        validate_motion(m)
        result["models"][key] = {"file": file, "sha256": sha, **describe(sk)}
        result["source"][key] = contact(m, m)
        result["blender"] = profile["blender"]
        result["plan_id"] = m["plan_id"]
        result["frames"] = m["frames"]
        result["fps"] = m["fps"]
        sources[key] = m
        write(out / f"{key}.motion.json", m, pretty=False)
        identity = {}
        for method in METHODS:
            copy = transfer(m, m, method)
            identity[method] = max(
                float(norm(np.asarray(copy["positions"][k]) - m["positions"][k]).max())
                for k in sk.roles
            )
        result["identity_max_role_delta"][key] = identity
    for a, b in itertools.permutations(INPUTS, 2):
        row = {}
        src = sources[a]
        for method in METHODS:
            dst = transfer(src, sources[b], method)
            validate_motion(dst)
            if dst["plan_id"] != result["plan_id"] or not np.array_equal(
                dst["beat"], src["beat"]
            ):
                raise ValueError(
                    "試験条件の計画か拍位置が一致しません。担当者は動作の生成条件を確認してください。"
                )
            row[method] = {**contact(src, dst), **relative(src, dst)}
            write(out / f"{a}-{b}-{method}.motion.json", dst, pretty=False)
        result["pairs"][f"{a}-{b}"] = row
    write(out / "metrics.json", result)


def coordinates(worker, rig):
    import bpy

    graph = bpy.context.evaluated_depsgraph_get()
    for item in bpy.context.scene.objects:
        if item.type != "MESH" or item.hide_render or not worker.bound(item, rig):
            continue
        mesh = item.evaluated_get(graph)
        if not mesh.data.vertices:
            continue
        xyz = np.empty(len(mesh.data.vertices) * 3, dtype=np.float32)
        mesh.data.vertices.foreach_get("co", xyz)
        mat = np.asarray(mesh.matrix_world, dtype=np.float32)
        yield item.name, xyz.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]


def sole_indices(worker, rig, profile):
    import bpy

    basis, origin = worker.layout(profile)
    old = rig.data.pose_position
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    selection = {s: {} for s in "lr"}
    for name, p in coordinates(worker, rig):
        at_floor = np.flatnonzero(p[:, 2] - origin[2] <= 0.005 * profile["height"])
        x = (p[at_floor] - origin) @ basis[:, 0]
        for s, sign in (("l", 1), ("r", -1)):
            indices = at_floor[x * sign > 0]
            if len(indices):
                selection[s][name] = indices
    rig.data.pose_position = old
    bpy.context.view_layer.update()
    if not all(selection.values()):
        raise ValueError(
            "試験処理が足裏の候補を抽出できません。担当者は基準姿勢と床を確認してください。"
        )
    return selection


def check(worker, rig, m, selection, leg):
    import bpy

    worker.apply_animation(rig, m)
    basis, origin = worker.layout(m["rig"])
    sampled = {round(7.5 * i) for i in range(48)}
    errors = []
    samples = []
    drift = []
    anchor = {}
    contact = m["contact"]
    first = {s: set(np.flatnonzero(np.diff(np.r_[0, contact[s]]) == 1)) for s in "lr"}
    for i in range(m["frames"]):
        bpy.context.scene.frame_set(i + 1)
        errors.append(
            max(
                float(
                    norm(
                        (
                            np.asarray(rig.matrix_world @ rig.pose.bones[name].head)
                            - origin
                        )
                        @ basis
                        - m["positions"][role][i]
                    )
                )
                for role, name in m["rig"]["roles"].items()
            )
        )
        if i not in sampled and not any(i in onsets for onsets in first.values()):
            continue
        positions = dict(coordinates(worker, rig))
        if i in sampled:
            for name, xyz in positions.items():
                idx = int(np.argmin(xyz[:, 2]))
                samples.append((float(xyz[idx, 2] - origin[2]), i + 1, name, idx))
        for s in "lr":
            if not contact[s][i]:
                continue
            current = np.concatenate(
                [positions[k][ids, :2] for k, ids in selection[s].items()]
            )
            if i in first[s]:
                anchor[s] = current
            if i in sampled:
                drift.append((float(norm(current - anchor[s]).max()), i + 1, s))
    low, frame, object_name, index = min(samples)
    high = max(min(z for z, f, _, _ in samples if f == j + 1) for j in sampled)
    d, j, side = max(drift)
    ob = bpy.context.scene.objects[object_name]
    weights = {
        ob.vertex_groups[g.group].name: float(g.weight)
        for g in ob.data.vertices[index].groups
        if g.weight > 0
    }
    return {
        "max_role_delta": max(errors),
        "max_role_frame": int(np.argmax(errors)) + 1,
        "mesh_min_pct_height": 100 * low / m["rig"]["height"],
        "mesh_max_pct_height": 100 * high / m["rig"]["height"],
        "mesh_lowest": {
            "frame": frame,
            "name": object_name,
            "vertex": index,
            "weights": weights,
        },
        "mesh_drift_pct_leg": 100 * d / leg,
        "mesh_drift_frame": j,
        "mesh_drift_side": side,
    }


def blender(models, out, render):
    import bpy

    spec = importlib.util.spec_from_file_location(
        "worker", ROOT / "src/astra_dance/worker.py"
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    report = json.loads((out / "metrics.json").read_text(encoding="utf8"))
    for target, (file, _) in INPUTS.items():
        worker.open_model(models / file)
        if render:
            world = bpy.data.worlds.new("Comparison")
            world.color = (0.22, 0.25, 0.3)
            bpy.context.scene.world = world
        selection = None
        names = [(target, report["source"][target])]
        names.extend(
            (f"{pair}-{method}", data)
            for pair, rows in report["pairs"].items()
            if pair.endswith("-" + target)
            for method, data in rows.items()
        )
        for name, row in names:
            print("CHECK", name, flush=True)
            m = json.loads((out / f"{name}.motion.json").read_text(encoding="utf8"))
            rig = worker.armature(m["rig"]["armature"])
            if selection is None:
                selection = sole_indices(worker, rig, m["rig"])
                report["models"][target]["sole_vertices"] = {
                    s: {name: len(idx) for name, idx in items.items()}
                    for s, items in selection.items()
                }
            row.update(
                check(worker, rig, m, selection, report["models"][target]["leg"])
            )
            if render:
                folder = out / name
                folder.mkdir()
                preview = {
                    "folder": str(folder),
                    "engine": "workbench",
                    "views": ["front"],
                    "width": 432,
                    "height": 480,
                    "frames": list(STILLS),
                    "samples": 1,
                    "framing": {"center": [0.0, 0.0, 0.46], "height": 1.52},
                }
                worker.preview({"preview": preview}, m)
    (out / "transfer.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )


def sheets(out):
    from PIL import Image, ImageDraw, ImageFont

    for a, b in itertools.permutations(INPUTS, 2):
        img = Image.new(
            "RGB", (432 * (len(METHODS) + 1), 480 * len(STILLS) + 48), "#18212c"
        )
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=21)
        for i, key in enumerate(("source", *METHODS)):
            case = a if not i else f"{a}-{b}-{key}"
            title = f"{a if not i else b}   /   {key}"
            draw.text(
                (432 * i + 216, 24), title, font=font, fill="#f8fafb", anchor="mm"
            )
            for j, frame in enumerate(STILLS):
                with Image.open(out / case / f"front-{frame:06d}.png") as sample:
                    img.paste(sample, (432 * i, 48 + 480 * j))
                draw.text(
                    (432 * i + 16, 60 + 480 * j), str(frame), font=font, fill="#f2f5f8"
                )
        img.save(out / f"{a}-{b}.png")


def summarize(out):
    path = out / "transfer.json"
    report = json.loads(path.read_text(encoding="utf8"))
    report["trial"] = {
        "bpm": 120,
        "beats": 24,
        "style": "kpop",
        "footwork": ["step_touch", "travel", "still"],
        "mesh_frames": [1 + round(7.5 * i) for i in range(48)],
        "selection_height_ratio": 0.005,
        "comparison_frames": list(STILLS),
    }
    for key, model in report["models"].items():
        m = json.loads((out / f"{key}.motion.json").read_text(encoding="utf8"))
        rig = m["rig"]
        upper, elbow = (
            np.asarray(rig["bones"][rig["roles"][name]]["head"])
            for name in ("l_upper_arm", "l_forearm")
        )
        direction = elbow - upper
        model["rest_left_upper_arm_from_down_deg"] = float(
            np.degrees(np.arccos(-direction[2] / norm(direction)))
        )
        model["contact_frames"] = {s: int(sum(m["contact"][s])) for s in "lr"}
        model["constraints"] = sum(len(v["constraints"]) for v in rig["bones"].values())
    report["median_by_method"] = {}
    fields = (
        "max_drift_pct_leg",
        "max_floor_pct_leg",
        "hand_head_pct_arm",
        "hand_pelvis_pct_arm",
        "hand_upper_arm_pct_arm",
        "elbow_mae_deg",
        "knee_mae_deg",
        "mesh_drift_pct_leg",
    )
    for key in METHODS:
        report["median_by_method"][key] = {
            field: float(np.median([p[key][field] for p in report["pairs"].values()]))
            for field in fields
        }
    for pair, rows in report["pairs"].items():
        model = pair.split("-")[1]
        if (out / f"{pair}-retarget.motion.json").read_bytes() != (
            out / f"{model}.motion.json"
        ).read_bytes():
            raise ValueError(
                "再計算の結果が変換先の新規生成と異なります。担当者は計画と試験条件を確認してください。"
            )
        if any(v["different_foot_frames"] for v in rows.values()):
            raise ValueError(
                "条件間で接地時刻が異なります。担当者は同じ接地時刻で試験をやり直してください。"
            )
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def host():
    sys.path.insert(0, str(ROOT / "src"))
    from astra_dance.bridge import blender_path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "models",
        type=Path,
        help="担当者は公開 GLB 3 件を置いたディレクトリを指定してください。",
    )
    cli.add_argument(
        "output",
        type=Path,
        help="試験処理は新しいディレクトリに動作と測定結果を保存します。",
    )
    cli.add_argument(
        "--blender", help="担当者は Blender の実行ファイルを指定できます。"
    )
    cli.add_argument(
        "--render",
        action="store_true",
        help="試験処理は三つの時点で正面の比較画像を作成します。",
    )
    args = cli.parse_args()
    models = args.models.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    exe = blender_path(args.blender)
    prepare(models, out, exe)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    for k in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    with (out / "blender.log").open("wb") as log:
        proc = subprocess.run(
            [
                exe,
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "13",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                str(models),
                str(out),
                str(int(args.render)),
            ],
            cwd=out,
            env=env,
            check=False,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise RuntimeError(
            f"Blender が試験を中断しました。担当者は {out / 'blender.log'} を確認してください。"
        )
    summarize(out)
    if args.render:
        sheets(out)
    print(out / "transfer.json")


if __name__ == "__main__":
    if "--" in sys.argv and "bpy" in sys.modules:
        models, out, render = sys.argv[sys.argv.index("--") + 1 :]
        blender(Path(models), Path(out), bool(int(render)))
    else:
        host()
