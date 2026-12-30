"""試験処理は IK を評価した後の関節位置と頂点の形状を再読込後のモデルと比較します。"""

import importlib.util
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ik_trial import MODEL_SHA, ROOT, skin


def vertices(rig, start):
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    snapshots = {"rest": skin()}
    rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()
    for f in (1, 29, 160, 171, 240):
        bpy.context.scene.frame_set(start + f - 1)
        snapshots[str(f)] = skin()
    return snapshots


def nearest(a, b):
    tree = KDTree(len(b))
    for i, v in enumerate(b):
        tree.insert(v, i)
    tree.balance()
    return max(tree.find(v)[2] for v in a)


def compare(worker, rig, m, reference):
    first, last = rig.animation_data.action.frame_range
    start = round(first)
    if abs((last - first) - (m["frames"] - 1)) > 0.001:
        raise ValueError(
            "再読込した動作の長さが一致しません。担当者は入出力時のフレームレートを確認してください。"
        )
    actual = vertices(rig, start)
    basis, origin = worker.layout(m["rig"])
    errors = {}
    for i in range(m["frames"]):
        bpy.context.scene.frame_set(start + i)
        for role, name in m["rig"]["roles"].items():
            pos = (
                np.asarray(rig.matrix_world @ rig.pose.bones[name].head) - origin
            ) @ basis
            value = float(np.linalg.norm(pos - m["positions"][role][i]))
            if role not in errors or value > errors[role]["max"]:
                errors[role] = {"frame": i + 1, "max": value}
    return {
        "frames": [first, last],
        "rest_width": float(np.ptp(actual["rest"][:, 0])),
        "height": float(np.ptp(actual["rest"][:, 2])),
        "by_role": errors,
        "max_joint_error": max(item["max"] for item in errors.values()),
        "symmetric_max_nearest": {
            k: max(nearest(reference[k], v), nearest(v, reference[k]))
            for k, v in actual.items()
        },
    }


def variant(rig, path, apply, all_weights):
    # 比較処理はマネキンと骨格だけを選び、二つの設定以外を固定します。
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.data.objects["Mannequin"].select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.gltf(
        filepath=str(path),
        export_format="GLB",
        use_selection=True,
        export_skins=True,
        export_animations=True,
        export_frame_range=True,
        export_animation_mode="SCENE",
        export_force_sampling=True,
        export_frame_step=1,
        export_anim_slide_to_zero=True,
        export_anim_scene_split_object=False,
        export_optimize_animation_size=False,
        export_morph_animation=False,
        export_cameras=False,
        export_lights=False,
        export_leaf_bone=False,
        export_apply=apply,
        export_all_influences=all_weights,
    )


def main(folder):
    if (
        json.loads((folder / "report.json").read_text(encoding="utf8"))["model_sha256"]
        != MODEL_SHA
    ):
        raise ValueError(
            "担当者は ik_trial.py が出力した検証用のディレクトリを指定してください。"
        )
    spec = importlib.util.spec_from_file_location(
        "worker", ROOT / "src/astra_dance/worker.py"
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    m = json.loads((folder / "kpop.motion.json").read_text(encoding="utf8"))
    out = folder / "export-study"
    out.mkdir(exist_ok=False)
    source = folder / "seeded.blend"
    worker.open_model(source)
    reference = vertices(worker.armature(None), 1)
    report = {
        "blender": bpy.app.version_string,
        "source_width": float(np.ptp(reference["rest"][:, 0])),
        "missing_images": [
            im.name for im in bpy.data.images if im.source == "FILE" and not im.size[0]
        ],
        "cases": {},
    }
    for name in (
        "raw.glb",
        "all.glb",
        "apply.glb",
        "both.glb",
        "worker.glb",
        "worker.fbx",
    ):
        worker.open_model(source)
        rig = worker.armature(None)
        path = out / name
        if name.startswith("worker"):
            worker.export_selected(rig, path, rig.animation_data.action)
        else:
            variant(
                rig,
                path,
                name in ("apply.glb", "both.glb"),
                name in ("all.glb", "both.glb"),
            )
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.fps = m["fps"]
        scene.render.fps_base = 1.0
        if path.suffix == ".glb":
            bpy.ops.import_scene.gltf(filepath=str(path))
        else:
            bpy.ops.import_scene.fbx(filepath=str(path), use_anim=True)
        report["cases"][name] = compare(worker, worker.armature(None), m, reference)
        (out / "measurements.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
        )
    print(out / "measurements.json")


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]).resolve(strict=True))
