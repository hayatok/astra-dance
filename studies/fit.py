"""試験処理は公開モデルの靴底を Blender で毎フレーム調べ、補正の有無と予測誤差を比較します。"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation
from transfer import INPUTS, ROOT, choreograph

sys.path.insert(0, str(ROOT / "src"))

from astra_dance.io import write
from astra_dance.kinematics import T, norm, reconstruct
from astra_dance.motion import generate_motion, refresh
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.production import audit_mesh
from astra_dance.quality import evaluate
from astra_dance.rig import Skeleton, inspect_rig
from astra_dance.sole_fit import _bottom, _samples, _solve, predict_contacts


def pose(m):
    return reconstruct(Skeleton(m["rig"]), m["root"], m["rotations"], m["fps"])


def variant(original, method):
    """試験処理は生成器の出力と、補正前の動きに比較用の条件を適用した出力を返します。"""
    if method == "base":
        return original
    if method == "fit":
        return generate_motion(original["plan"], original["rig"], fps=original["fps"])
    body = pose(original)
    targets = original["targets"].copy()
    for side in "lr":
        key = side + "_foot"
        samples = _samples(body.sk, side)
        if samples is None:
            continue
        options = {"max_angle": 0.0} if method == "translation" else {"stiffness": 0.20, "smooth": 0.030}
        rotations, delta = _solve(body, side, *samples, **options)
        for bone, mat in rotations.items():
            body.set(bone, world=mat)
        targets[key] = targets[key] + delta
    return refresh({**original, "targets": targets, "rotations": body.rotations()})


def foot_metrics(rest, body, mask, side, measured):
    if len(measured["trace"]) != len(mask):
        raise ValueError(
            "試験処理は全フレームで靴底を追跡できませんでした。担当者はモデルを確認してください。"
        )
    scale = body.sk.rig.get("unit_scale", 1.0) * 1000
    height = np.array([e["height"] for e in measured["trace"]])
    drift = np.array([e.get("drift", 0.0) for e in measured["trace"]])
    residual = np.array([e.get("residual_p90", 0.0) for e in measured["trace"]])
    foot = body.sk.roles[side + "_foot"]
    local = body.local[foot]
    rate = np.rad2deg(Rotation.from_matrix(local[1:] @ T(local[:-1])).magnitude()) * body.fps
    rotation = Rotation.from_matrix(body.delta[foot] @ T(rest.delta[foot])).magnitude()
    values = {
        "vertices": measured["vertices"],
        "contact_frames": int(mask.sum()),
        "max_drift_mm": drift.max() * scale,
        "drift_frame": int(np.argmax(drift)) + 1,
        "max_vertex_mm": measured["max_horizontal_drift"] * scale,
        "max_residual_p90_mm": residual.max() * scale,
        "max_depth_mm": max(0.0, -height.min()) * scale,
        "max_gap_mm": max(0.0, height[mask].max()) * scale,
        "ankle_offset_mm": norm(body.pos[foot] - rest.pos[foot]).max() * scale,
        "foot_rotation_deg": np.rad2deg(rotation.max()),
        "peak_local_deg_per_s": rate.max(),
    }
    pred = predict_contacts(body, side, mask)
    if pred is not None:
        p, q = _samples(body.sk, side)
        rigid = np.maximum(0.0, rest.pos[foot][:, 2] + _bottom(p + q, rest.delta[foot]))
        values.update(
            height_error_mm=np.max(np.abs(height - pred[1])) * scale,
            drift_error_mm=np.max(np.abs(drift - pred[0])) * scale,
            swing_height_error_mm=np.max(np.abs(height[~mask] - rigid[~mask])) * scale,
        )
    return {k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k, v in values.items()}


def challenge(label):
    score = make_score(158, 8)
    score["sections"] = [{"name": "C", "role": "chorus", "start": 0, "end": 8, "energy": 1.0}]
    manual = label in ("manual", "longer")
    plan = plan_choreography(score, {"footwork": "march" if manual else label}, style="kpop")
    for phrase in plan["phrases"]:
        phrase.update(yaw=60, stride=1.35, bounce=1.8)
        if label == "travel":
            phrase["travel"] = [1.35, -1.1]
    if manual:
        landings = [
            ("l", 0.75, 0.45, 68, 0.25, 0.70),
            ("r", 0.15, 0.32, -62, 0.29, 0.73),
            ("l", 0.32, -0.66, 65, 0.32, 0.67),
            ("r", -0.53, -0.51, -55, 0.24, 0.60),
        ]
        plan["footprints"] = [
            {
                "beat": i,
                "side": side,
                "x": x,
                "front": front,
                "yaw": yaw,
                "lift": lift,
                "air": 0.90 if label == "longer" else air,
            }
            for i, (side, x, front, yaw, lift, air) in enumerate(landings, 1)
        ]
    return plan


def peak(body):
    records = []
    for side in "lr":
        for joint in ("thigh", "shin", "foot"):
            role = side + "_" + joint
            m = body.local[body.sk.roles[role]]
            speed = np.rad2deg(Rotation.from_matrix(m[1:] @ T(m[:-1])).magnitude()) * body.fps
            records.append((round(float(speed.max()), 4), role, int(np.argmax(speed)) + 2))
    v, role, end = max(records)
    return {"deg_per_s": v, "role": role, "end_frame": end}


def stress(src, rig, out, name, blender):
    values = {}
    for label in ("wide", "kick", "pivot", "travel", "manual", "longer"):
        plan = challenge(label)
        base = generate_motion(plan, {**rig, "sole_profile": {}}, fps=30)
        m = generate_motion(plan, rig, fps=30)
        initial = pose(base)
        current = pose(m)
        metrics = evaluate(m)["metrics"]
        entry = {
            "plan_id": m["plan_id"],
            "frames": m["frames"],
            "base_leg_peak": peak(initial),
            "fit_leg_peak": peak(current),
            "predicted_drift_mm": round(max(metrics[s + "_slide_mm"] for s in "lr"), 6),
        }
        if label in ("kick", "manual", "longer"):
            audit = audit_mesh(src, m, {"track_soles": True}, blender=blender)
            write(out / f"{name}-{label}.audit.json", audit, False)
            for side in "lr":
                entry[side] = foot_metrics(
                    initial,
                    current,
                    np.asarray(m["contact"][side], bool),
                    side,
                    audit["mesh"]["tracked_soles"][side],
                )
        values[label] = entry
    return values


def run(models, out, blender):
    plan = choreograph()
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", plan)
    results = {
        "schema": "astra.fit-study/1",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "fps": 30,
        "models": {},
    }
    for name, (filename, sha) in INPUTS.items():
        src = models / filename
        if hashlib.sha256(src.read_bytes()).hexdigest() != sha:
            raise ValueError(
                f"試験用の {filename} が異なります。担当者は出典とファイルの識別値を確認してください。"
            )
        rig = inspect_rig(src, calibrate_soles=True, blender=blender)
        write(out / f"{name}.rig.json", rig)
        uncalibrated = {k: v for k, v in rig.items() if k != "sole_profile"}
        baseline = generate_motion(plan, uncalibrated, fps=results["fps"])
        baseline["rig"] = rig
        baseline = refresh(baseline)
        initial = pose(baseline)
        info = {
            "signature": rig["signature"],
            "statuses": {s: rig["sole_profile"][s]["status"] for s in "lr"},
        }
        results["models"][name] = info
        results.update(plan_id=baseline["plan_id"], frames=baseline["frames"])
        for method in ("base", "translation", "trial", "fit"):
            m = variant(baseline, method)
            actual = pose(m)
            unchanged = np.array_equal(m["root"], baseline["root"]) and all(
                np.array_equal(m["contact"][s], baseline["contact"][s]) for s in "lr"
            )
            if not unchanged or m["plan_id"] != results["plan_id"]:
                raise ValueError(
                    "試験処理は計画、腰の移動または接地に差を検出しました。担当者は比較条件を確認してください。"
                )
            write(out / f"{name}-{method}.motion.json", m, False)
            audit = audit_mesh(src, m, {"track_soles": True}, blender=blender)
            write(out / f"{name}-{method}.audit.json", audit, False)
            results["blender"] = audit["blender"]
            trace = audit["mesh"]["tracked_soles"]
            sides = {
                s: foot_metrics(initial, actual, np.asarray(m["contact"][s], bool), s, trace[s]) for s in "lr"
            }
            sides["unchanged_root_contact_plan"] = unchanged
            sides["upper_max_mm"] = round(
                max(
                    norm(actual.pos[bone] - initial.pos[bone]).max()
                    for role, bone in actual.sk.roles.items()
                    if not role.endswith(("_foot", "_shin", "_toe"))
                )
                * 1000
                * rig.get("unit_scale", 1.0),
                6,
            )
            info[method] = sides
            print(name, method, sides["l"]["max_drift_mm"], sides["r"]["max_drift_mm"], flush=True)
        info["stress"] = stress(src, rig, out, name, blender)
    write(out / "fit.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", type=Path, help="担当者は公開モデル 3 体を含むフォルダーを指定してください。"
    )
    parser.add_argument("out", type=Path, help="担当者は出力先に新しいフォルダーを指定してください。")
    parser.add_argument("--blender", help="担当者は使用する Blender の実行ファイルを選べます。")
    args = parser.parse_args()
    run(args.models, args.out, args.blender)
