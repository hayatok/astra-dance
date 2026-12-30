"""検証処理は同じ人形で制御方法を切り替え、Blender が評価した関節と足裏の頂点を比較します。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA = "552ec5561b938e289bb7b234a3767984a2e5ba72745b9373699c7965961d9163"
VIDEOS = ("fixed", "uncalibrated", "calibrated", "seeded")


def prepare(out, rig, name, style, bpm, steps):
    from astra_dance.io import write
    from astra_dance.kinematics import reconstruct
    from astra_dance.motion import generate_motion
    from astra_dance.music import make_score
    from astra_dance.plan import plan_choreography
    from astra_dance.rig import Skeleton

    score = make_score(bpm, 16)
    score["sections"] = [
        {"name": "A", "start": 0, "end": 8, "role": "verse", "energy": 0.48},
        {"name": "B", "start": 8, "end": 16, "role": "chorus", "energy": 0.85},
    ]
    intent = {"sections": {s: {"footwork": step} for s, step in zip("AB", steps)}}
    plan = plan_choreography(score, intent, style=style)
    m = generate_motion(plan, rig, fps=30)
    write(out / f"{name}.plan.json", plan)
    write(out / f"{name}.motion.json", m, pretty=False)
    body = reconstruct(Skeleton(rig), m["root"], m["rotations"], m["fps"])
    np.savez_compressed(
        out / f"{name}.npz",
        **{
            b: np.column_stack([body.pos[b], body.delta[b].reshape(-1, 9)])
            for b in m["rotations"]
        },
    )


def host():
    sys.path.insert(0, str(ROOT / "src"))
    from astra_dance.bridge import blender_path
    from astra_dance.io import read
    from astra_dance.rig import inspect_rig

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "model", type=Path, help="担当者は検証用の rig-human.blend を指定してください。"
    )
    cli.add_argument(
        "output", type=Path, help="処理は新しいディレクトリに試験結果を書き出します。"
    )
    cli.add_argument(
        "--render", action="store_true", help="処理は四つの条件で比較動画を作成します。"
    )
    cli.add_argument(
        "--blender", help="担当者は Blender の実行ファイルを指定できます。"
    )
    args = cli.parse_args()
    model = args.model.resolve(strict=True)
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError(
            "試験用のモデルが異なります。担当者は docs/research/models.md で配布元を確認してください。"
        )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    exe = blender_path(args.blender)
    rig = inspect_rig(model, mapping=read(ROOT / "examples/ik-map.json"), blender=exe)
    prepare(out, rig, "kpop", "kpop", 120, ("step_touch", "diagonal"))
    prepare(out, rig, "idol", "idol", 150, ("travel", "pivot"))
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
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
                str(model),
                str(out),
                str(int(args.render)),
            ],
            cwd=out,
            check=False,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode:
        raise RuntimeError(
            f"Blender が試験を中断しました。担当者は {out / 'blender.log'} を確認してください。"
        )
    if args.render:
        import imageio_ffmpeg
        from PIL import Image, ImageDraw, ImageFont

        header = Image.new("RGB", (320 * len(VIDEOS), 48), "#17202c")
        labels = ImageDraw.Draw(header)
        for index, label in enumerate(VIDEOS):
            labels.text(
                (320 * index + 160, 23),
                label,
                font=ImageFont.load_default(size=22),
                anchor="mm",
                fill="#92edd3" if label == "seeded" else "#f2f6fa",
            )
        header.save(out / "labels.png")
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-n"]
        for case in VIDEOS:
            cmd.extend(
                [
                    "-framerate",
                    "30",
                    "-start_number",
                    "1",
                    "-i",
                    str(out / case / "front-%06d.png"),
                ]
            )
        cmd.extend(
            [
                "-framerate",
                "30",
                "-loop",
                "1",
                "-i",
                str(out / "labels.png"),
                "-filter_complex",
                "[0:v][1:v][2:v][3:v]hstack=inputs=4[rigs];[4:v][rigs]vstack=inputs=2:shortest=1",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "ik.mp4"),
            ]
        )
        subprocess.run(cmd, check=True)
    print(out / "report.json")


def skin():
    import bpy

    mesh = bpy.data.objects["Mannequin"].evaluated_get(
        bpy.context.evaluated_depsgraph_get()
    )
    xyz = np.empty(len(mesh.data.vertices) * 3, dtype=np.float32)
    mesh.data.vertices.foreach_get("co", xyz)
    world = np.asarray(mesh.matrix_world)
    return xyz.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]


def maximum(values):
    idx = int(np.argmax(values))
    return {"max": float(values[idx]), "frame": idx + 1}


def evaluate(worker, rig, m, expected):
    import bpy

    p = m["rig"]
    basis, origin = worker.layout(p)
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    rest = skin()
    mask = rest[:, 2] <= rest[:, 2].min() + 0.005 * p["height"]
    selection = {
        side: np.flatnonzero(mask & ((rest[:, 0] - origin[0]) * sign > 0))
        for side, sign in (("l", 1), ("r", -1))
    }
    rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    xyz = {k: [] for k in expected.files}
    rotations = {k: [] for k in expected.files}
    sole = {"l": [], "r": []}
    for i in range(m["frames"]):
        bpy.context.scene.frame_set(i + 1)
        verts = skin()
        for s, indices in selection.items():
            sole[s].append(verts[indices] - origin)
        for name, track in xyz.items():
            b = rig.pose.bones[name]
            track.append((np.asarray(rig.matrix_world @ b.head) - origin) @ basis)
            current = np.asarray(
                (rig.matrix_world @ b.matrix).to_quaternion().to_matrix()
            )
            rotations[name].append(
                basis.T @ current @ np.asarray(p["bones"][name]["axes"]).T @ basis
            )
    result = {
        "mesh_vertices": len(rest),
        "drivers": len(rig.animation_data.drivers),
        "constraints": sum(len(b.constraints) for b in rig.pose.bones),
        "by_bone": {},
        "sole_vertices": {},
    }
    for name, track in xyz.items():
        goal = expected[name]
        diff = np.asarray(rotations[name]) @ goal[:, 3:].reshape(-1, 3, 3).transpose(
            0, 2, 1
        )
        skew = diff - diff.transpose(0, 2, 1)
        angles = np.degrees(
            np.arctan2(
                np.linalg.norm(skew, axis=(1, 2)) / np.sqrt(2),
                np.trace(diff, axis1=1, axis2=2) - 1,
            )
        )
        result["by_bone"][name] = {
            "position": maximum(np.linalg.norm(track - goal[:, :3], axis=1)),
            "rotation_deg": maximum(angles),
        }
    for s, points in sole.items():
        drift = np.zeros(m["frames"])
        lowest = int(np.argmin(rest[selection[s], 2]))
        lowest_drift = np.zeros(m["frames"])
        near_drift = np.zeros(m["frames"])
        vertex = np.zeros(m["frames"], dtype=int)
        first = np.zeros(m["frames"], dtype=int)
        anchor = None
        contact = np.asarray(m["contact"][s], dtype=bool)
        for i, sample in enumerate(points):
            if not contact[i]:
                anchor = None
                continue
            if anchor is None:
                anchor = sample
                start = i + 1
            first[i] = start
            distance = np.linalg.norm((sample - anchor)[:, :2], axis=1)
            drift[i] = distance.max()
            lowest_drift[i] = distance[lowest]
            near = (
                np.maximum(np.abs(sample[:, 2]), np.abs(anchor[:, 2]))
                <= 0.001 * p["height"]
            )
            near_drift[i] = distance[near].max(initial=0.0)
            vertex[i] = selection[s][np.argmax(distance)]
        low = np.asarray(points)[contact, :, 2].min(axis=1)
        worst = int(np.argmax(np.where(contact, drift, -1.0)))
        index = int(vertex[worst])
        ob = bpy.data.objects["Mannequin"].evaluated_get(
            bpy.context.evaluated_depsgraph_get()
        )
        groups = {
            ob.vertex_groups[g.group].name: float(g.weight)
            for g in ob.data.vertices[index].groups
            if g.weight > 0
        }
        result["sole_vertices"][s] = {
            "count": len(selection[s]),
            "contact_frames": int(contact.sum()),
            "lowest_at_rest_drift_xy": maximum(lowest_drift),
            "near_floor_drift_xy": maximum(near_drift),
            "drift_xy": {
                "max": float(drift[worst]),
                "frame": worst + 1,
                "anchor": int(first[worst]),
                "index": index,
                "rest_z": float(rest[index, 2] - origin[2]),
                "weights": groups,
            },
            "min_floor": float(low.min()),
            "max_floor": float(low.max()),
        }
    return result


def apply(worker, rig, m, case):
    if case in ("fixed", "uncalibrated", "calibrated"):
        for s in "lr":
            for part in ("upper_arm", "forearm", "thigh", "shin"):
                del m["rig"]["controls"][f"{s}_{part}"]
    if case == "direct":
        # 比較処理はこの条件だけで、制約の影響を確認するために変形用ボーンへ直接書き込みます。
        m["rig"]["controls"] = {}
    elif case == "uncalibrated":
        m["rig"]["options"]["pole_angles_deg"] = {
            key: 0.0 for key in m["rig"]["controls"] if key.endswith("_pole")
        }
    if case != "fixed":
        return worker.apply_animation(rig, m)
    original = worker.set_controls
    names = {v for k, v in m["rig"]["controls"].items() if k.endswith("_pole")}

    def fixed(rig, motion, add):
        def skip(bone, key, values):
            if bone.name not in names:
                add(bone, key, values)

        original(rig, motion, skip)

    worker.set_controls = fixed
    try:
        return worker.apply_animation(rig, m)
    finally:
        worker.set_controls = original


def blender(model, out, render):
    import bpy

    spec = importlib.util.spec_from_file_location(
        "worker", ROOT / "src/astra_dance/worker.py"
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    report = {"model_sha256": MODEL_SHA, "blender": bpy.app.version_string, "cases": {}}
    for case in ("direct", *VIDEOS, "fast"):
        worker.open_model(model)
        name = "idol" if case == "fast" else "kpop"
        m = json.loads((out / f"{name}.motion.json").read_text(encoding="utf8"))
        rig = worker.armature(m["rig"]["armature"])
        apply(worker, rig, m, case)
        with np.load(out / f"{name}.npz") as expected:
            trial = evaluate(worker, rig, m, expected)
        trial.update(worker.verify_pose(rig, m, 1))
        trial.update(plan_id=m["plan_id"], fps=m["fps"])
        report["cases"][case] = trial
        if case == "seeded":
            copy = out / "seeded.blend"
            bpy.ops.wm.save_as_mainfile(filepath=str(copy), copy=True, compress=True)
            worker.open_model(copy)
            trial["after_reload"] = worker.verify_pose(
                worker.armature(m["rig"]["armature"]), m, 1
            )
        (out / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
        )
        if render and case in VIDEOS:
            folder = out / case
            folder.mkdir()
            worker.preview(
                {
                    "preview": {
                        "folder": str(folder),
                        "engine": "workbench",
                        "views": ["front"],
                        "width": 320,
                        "height": 448,
                        "frames": list(range(1, m["frames"] + 1)),
                        "samples": 1,
                    }
                },
                m,
            )


if __name__ == "__main__":
    if "--" in sys.argv and "bpy" in sys.modules:
        model, out, render = sys.argv[sys.argv.index("--") + 1 :]
        blender(Path(model), Path(out), bool(int(render)))
    else:
        host()
