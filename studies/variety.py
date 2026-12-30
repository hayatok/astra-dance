"""比較処理は保存した演出と拍時刻表から各モデル向けの動作と検証記録を作ります。"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
from copy import deepcopy
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import PIL
import scipy
from PIL import Image, ImageDraw

import astra_dance
from astra_dance.camera import check_camera
from astra_dance.diagram import iter_diagrams
from astra_dance.io import fingerprint, fresh, read, write
from astra_dance.kinematics import norm
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.rig import Skeleton
from astra_dance.validation import validate
from astra_dance.video import _font

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "variety"
MODELS = ("Athlete", "Skater", "Infinity")
FPS = 30
FOCUS = {
    "01_pulse": 2,
    "02_steps": 1.74,
    "03_isolation": 2.05,
    "04_chain": 2.36,
    "05_idol": 3.4,
    "06_cuts": 8,
    "07_linger": 4.7,
    "08_fast": 4,
    "09_turn": 5.8,
    "10_hold": 4.21,
    "11_fixed": 6.2,
    "12_story": 23.74,
    "13_tempo": 15.95,
    "14_upper_swap": 6.22,
    "15_half_tempo": 4,
}


EXTRA = {
    "05_idol_open": FOCUS["05_idol"],
    "10_hold_raw": FOCUS["10_hold"],
    "12_story_retimed": FOCUS["12_story"],
}


def source_ids():
    path = Path(astra_dance.__file__).parent
    modules = (
        "assessment",
        "camera",
        "clearance",
        "diagram",
        "kinematics",
        "motion",
        "music",
        "phrasing",
        "plan",
        "quality",
        "reference",
        "refine",
        "rig",
        "tracks",
    )
    return {
        k: hashlib.sha256((path / (k + ".py")).read_text(encoding="utf-8-sig").encode()).hexdigest()
        for k in modules
    }


def timed(func, *args, **kwargs):
    start = perf_counter()
    cpu = process_time()
    value = func(*args, **kwargs)
    return value, {"wall_s": round(perf_counter() - start, 6), "cpu_s": round(process_time() - cpu, 6)}


def produce(folder, model, rig, plan):
    motion, t1 = timed(generate_motion, plan, rig, fps=FPS)
    path = folder / (model + ".motion.json")
    write(path, motion, pretty=False)
    restored = read(path)
    validate(restored, "motion", deep=False)
    report, t2 = timed(evaluate, restored)
    camera, t3 = timed(check_camera, restored, width=1280, height=720)
    validate(report, "report")
    validate(camera, "camera")
    write(folder / (model + ".report.json"), report)
    write(folder / (model + ".camera.json"), camera)
    rebuilt = plan_choreography(read(folder / "score.json"), read(folder / "intent.json"))
    again, t4 = timed(generate_motion, rebuilt, rig, fps=FPS)
    identical = fingerprint(again) == fingerprint(restored)
    return {
        "timing": {"generate": t1, "evaluate": t2, "camera": t3, "repeat": t4},
        "same_plan": fingerprint(plan) == fingerprint(rebuilt),
        "same_motion": identical,
        "frames": motion["frames"],
        "motion_id": report["motion_id"],
        "bytes": path.stat().st_size,
        "diagnoses": report["summary"],
        "camera_issues": len(camera["issues"]),
    }


def generate(root, rigs, cases=FOCUS, log="generation.json"):
    for rig in rigs.values():
        validate(rig, "rig")
    manifest = {
        "schema": "astra.variety/1",
        "version": astra_dance.__version__,
        "sources": source_ids(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pillow": PIL.__version__,
            "threads": {
                k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
        },
        "fps": FPS,
        "rigs": {
            name: {
                "signature": r["signature"],
                "height": r["height"],
                "bones": len(r["bones"]),
                "leg": Skeleton(r).leg,
                "unit_scale": r["unit_scale"],
            }
            for name, r in rigs.items()
        },
        "cases": {},
    }
    if any((root / k).exists() for k in [*cases, log, "variety.json"]):
        raise FileExistsError("担当者は作例の出力が存在しない新規の作業先を指定してください。")
    for key in cases:
        source = EXAMPLES / key
        folder = root / key
        score = read(source / "score.json")
        intent = read(source / "intent.json")
        validate(score, "score")
        validate(intent, "intent")
        plan, planning = timed(plan_choreography, score, intent)
        validate(plan, "plan")
        for title, value in (("score", score), ("intent", intent), ("plan", plan)):
            write(folder / (title + ".json"), value)
        print(f"処理は {key} を各モデルに適用します。", flush=True)
        results = {name: produce(folder, name, rig, plan) for name, rig in rigs.items()}
        manifest["cases"][key] = {
            "id": fingerprint(plan),
            "plan_time": planning,
            "beats": len(score["times"]) - 1,
            "seconds": score["times"][-1],
            "phrases": len(plan["phrases"]),
            "keys": len(plan["hands"]),
            "shots": len(plan["shots"]),
            "models": results,
        }
    write(root / log, manifest)
    return manifest


def views(root, case, focus, models):
    footer = Image.new("RGB", (1800, 56), (18, 29, 43))
    header_font = _font(23)
    row_font = _font(19)
    m = models["Athlete"]
    count = m["frames"]
    index = min(count - 3, max(2, int(np.searchsorted(m["beat"], focus))))
    for mode, frames, view in [
        ("sequence", list(range(index - 1, index + 4)), "front"),
        (
            "overview",
            [1 + int(np.searchsorted(m["beat"], b)) for b in np.linspace(0, m["beat"][-1], 5)],
            "three",
        ),
    ]:
        frames = [min(count, n) for n in frames]
        canvas = Image.new("RGB", (1800, 56 + 3 * 488), (12, 22, 34))
        canvas.paste(footer)
        pen = ImageDraw.Draw(canvas)
        pen.text((20, 27), case.replace("_", "  ").upper(), font=header_font, fill="#F0F6FD", anchor="lm")
        pen.text(
            (1778, 27),
            f"{view.upper()}    /    {FPS} FPS    /    F " + ",  ".join(map(str, frames)),
            font=header_font,
            fill="#ABBDCD",
            anchor="rm",
        )
        for j, model in enumerate(MODELS):
            top = 56 + j * 488
            pen.text((20, top + 18), model, font=row_font, fill="#87EAD9", anchor="lm")
            for col, img in enumerate(iter_diagrams(models[model], frames, width=360, height=450, view=view)):
                canvas.paste(img, (360 * col, top + 38))
                if col:
                    pen.line((360 * col, top + 38, 360 * col, top + 487), fill="#687C8E", width=1)
        with fresh(root / case / (mode + ".png")) as path:
            canvas.save(path)
        yield mode, frames


def pictures(root, manifest, variants):
    rows = {}
    for group, focus in [(manifest, FOCUS), (variants, EXTRA)]:
        if group["cases"].keys() != focus.keys():
            raise ValueError("担当者は生成時と同じ作例を指定してください。")
        for case, value in focus.items():
            print(f"描画処理は {case} の三つのモデルを同じフレームで比較します。", flush=True)
            models = {name: read(root / case / (name + ".motion.json")) for name in MODELS}
            rows[case] = dict(views(root, case, value, models))
    pairs = [("05_idol", "05_idol_open"), ("12_story", "12_story_retimed")]
    panel = Image.new("RGB", (1800, 4 * 508), (16, 28, 42))
    pen = ImageDraw.Draw(panel)
    for i, (original, revision) in enumerate(pairs):
        frames = rows[original]["sequence"]
        if frames != rows[revision]["sequence"]:
            raise ValueError("担当者は比較する二つの作例で同じフレームを指定してください。")
        for j, case in enumerate((original, revision)):
            top = (2 * i + j) * 508
            label = "ORIGINAL" if not j else "REVISION"
            pen.text((18, top + 28), f"{label}    /    {case}", font=_font(24), fill="#87EAD9", anchor="lm")
            pen.text(
                (1782, top + 28),
                f"Athlete    /    FRONT    /    {FPS} FPS    /    F {frames[0]} - {frames[-1]}",
                font=_font(23),
                fill="#DBE9F4",
                anchor="rm",
            )
            with Image.open(root / case / "sequence.png") as sheet:
                panel.paste(sheet.crop((0, 94, 1800, 544)), (0, top + 58))
    with fresh(root / "comparison.png") as path:
        panel.save(path)
    write(root / "frames.json", rows)
    return rows


def rotations_speed(q):
    """処理は四つの成分で回転を示す値の符号を揃え、隣のフレームとの回転差を度毎秒に換算します。"""
    q = np.asarray(q, float)
    q = q / norm(q)[:, None]
    change = np.minimum(norm(np.diff(q, axis=0)), norm(q[1:] + q[:-1]))
    return np.r_[0.0, np.rad2deg(4 * np.arcsin(change * 0.5)) * FPS]


def tempo_sections(m, sk):
    score = m["plan"]["score"]
    times = np.asarray(score["times"])
    beats = np.asarray(m["beat"])
    ends = np.searchsorted(beats, np.arange(len(times) - 1))
    delays = ends / FPS - times[:-1]
    joints = np.max([rotations_speed(q) for q in m["rotations"].values()], axis=0)
    landings = []
    for s in "lr":
        plant = np.asarray(m["contact"][s], bool)
        z = np.array(m["positions"][s + "_foot"])[:, 2]
        spans = np.flatnonzero(np.diff(np.r_[0, ~plant, 0])).reshape(-1, 2)
        for a, b in spans:
            if b >= len(beats):
                continue
            peak = a + np.argmax(z[a:b])
            # 処理は既存の着地検査と同じ高さの許容幅を使い、予定と観測の差を別々に扱います。
            low = np.flatnonzero(z[peak : min(len(z), b + round(0.25 * FPS))] - z[0] <= 0.004 * sk.leg)
            if not len(low):
                continue
            beat = round(beats[b])
            frame = int(peak + low[0])
            landings.append(
                {"beat": beat, "side": s, "frame": frame + 1, "delta_ms": (frame / FPS - times[beat]) * 1000}
            )
    result = []
    for section in score["sections"]:
        a, b = section["start"], section["end"]
        i, j = np.searchsorted(beats, [a, b])
        delta = [abs(x["delta_ms"]) for x in landings if a < x["beat"] <= b]
        result.append(
            {
                "name": section["name"],
                "beats": [a, b],
                "frames": [int(i + 1), int(j)],
                "max_angular_deg_s": float(joints[i:j].max()),
                "landings": len(delta),
                "max_landing_abs_ms": max(delta, default=None),
                "max_sample_delay_ms": float(1000 * delays[a:b].max()),
            }
        )
    return {"sections": result, "timing": sorted(landings, key=lambda x: x["beat"])}


def metrics(m, report, camera):
    p = {k: np.asarray(v) for k, v in m["positions"].items()}
    r = report["metrics"]
    body = report["choreography"]
    leg = report["units"]["leg"]
    axis = p["l_upper_arm"] - p["r_upper_arm"]
    yaw = np.rad2deg(np.unwrap(np.arctan2(axis[:, 1], axis[:, 0])))
    travel = (p["pelvis"][-1] - p["pelvis"][0]) / leg
    near = sum(b - a + 1 for shot in camera["shots"] for a, b in shot["near_face"])
    issues = [
        {
            "code": x["code"],
            "part": x["part"],
            "frames": x["frames"],
            "peak": x["peak_frame"],
            "value": x["value"],
        }
        for x in report["issues"]
    ]
    marks = [x for x in camera["issues"] if x["code"] == "near_face"]
    steps = sum(int((np.diff(np.asarray(c, dtype=int)) == 1).sum()) for c in m["contact"].values())

    def maximum(k):
        return max(r[s + "_" + k] for s in "lr")

    return {
        "ankle_contacts": steps,
        "hip_range_z_legs": np.ptp(p["pelvis"][:, 2]) / leg,
        "hip_end_xy_legs": [travel[0], -travel[1]],
        "shoulder_angle_span_deg": np.ptp(yaw),
        "wrist_path_legs": body["hand_travel_legs"],
        "wrist_speed_p90_legs_s": body["hand_speed_p90"],
        "wrist_jerk_p95_legs_s3": maximum("hand_jerk_p95"),
        "support_p90_legs": r["support_gap_p90_legs"],
        "max_slide_mm": maximum("slide_mm"),
        "max_float_mm": maximum("float_mm"),
        "max_knee_deg_s": r["max_knee_deg_s"],
        "max_angular_deg_s": r["max_angular_deg_s"],
        "holds": {"planned_s": sum(x["planned_s"] for x in body["holds"]), "measured_s": body["held_s"]},
        "identified_landings": report["timing"]["landing"],
        "camera_near_frames": near,
        "camera_near_spans": [x["frames"] for x in marks],
        "camera_full_visible_min": min(
            (min(shot["visible"].values()) for shot in camera["shots"] if shot["mode"] == "full"),
            default=None,
        ),
        "issues": issues,
    }


def compare_pair(before, after, leg):
    q = before["rig"]["roles"]
    legs = [q[s + "_" + j] for s in "lr" for j in ("thigh", "shin", "foot")]

    def shift(key):
        return float(
            max(
                norm(np.subtract(before["positions"][s + "_" + key], after["positions"][s + "_" + key])).max()
                for s in "lr"
            )
            / leg
        )

    return {
        "root_equal": before["root"] == after["root"],
        "contact_equal": before["contact"] == after["contact"],
        "lower_rotations_equal": all(before["rotations"][k] == after["rotations"][k] for k in legs),
        "shoulder_shift_legs": shift("upper_arm"),
        "wrist_shift_legs": shift("hand"),
    }


def retiming(m):
    beats = np.asarray(m["beat"])
    out = []
    for t, side in [(22.04, "r"), (34.04, "l")]:
        bone = m["rig"]["roles"][side + "_upper_arm"]
        speed = rotations_speed(m["rotations"][bone])
        a, b, c = np.searchsorted(beats, [t, t + 1.34, t + 1.96])
        out.append(
            {
                "part": bone,
                "first_range": [int(a + 1), int(b)],
                "second_range": [int(b + 1), int(c)],
                "first_peak_deg_s": speed[a:b].max(),
                "second_peak_deg_s": speed[b:c].max(),
            }
        )
    return out


def compact(x):
    if isinstance(x, (float, np.floating)):
        return round(float(x), 7)
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    if isinstance(x, list):
        return [compact(v) for v in x]
    return x


def summarize(root, manifest, variants, images):
    if manifest["sources"] != variants["sources"] or manifest["sources"] != source_ids():
        raise ValueError("初回と追加案で実装が異なります。担当者は同じ版を使って測定し直してください。")
    cases = deepcopy(manifest["cases"] | variants["cases"])
    timing = []
    for key, case in cases.items():
        folder = root / key
        models = {name: read(folder / (name + ".motion.json")) for name in MODELS}
        first = models["Athlete"]
        score = first["plan"]["score"]
        case["bpm_per_beat"] = list(np.round(60 / np.diff(score["times"]), 3))
        case["frames_used"] = images[key]
        case["common"] = all(
            m["beat"] == first["beat"] and m["contact"] == first["contact"] and m["plan_id"] == case["id"]
            for m in models.values()
        )
        for name, m in models.items():
            record = case["models"][name]
            report = read(folder / (name + ".report.json"))
            camera = read(folder / (name + ".camera.json"))
            if record["motion_id"] != report["motion_id"] or record["motion_id"] != camera["motion_id"]:
                raise ValueError(f"担当者は {key} の {name} の動作と検査結果を揃えてください。")
            record["metrics"] = metrics(m, report, camera)
            if key in FOCUS:
                timing.append(record["timing"])
            if key == "13_tempo":
                record["timing_by_section"] = tempo_sections(m, Skeleton(m["rig"]))
            if key in ("12_story", "12_story_retimed"):
                record["upper_arm_speed"] = retiming(m)
            if key in (*EXTRA, "14_upper_swap"):
                other = {
                    "05_idol_open": "05_idol",
                    "12_story_retimed": "12_story",
                    "10_hold_raw": "10_hold",
                    "14_upper_swap": "02_steps",
                }[key]
                record["change_from_" + other] = compare_pair(
                    read(root / other / (name + ".motion.json")), m, report["units"]["leg"]
                )
    summary = {k: v for k, v in manifest.items() if k != "cases"}
    summary["originals"] = list(FOCUS)
    summary["variants"] = list(EXTRA)
    summary["time_originals"] = {}
    for op in ("generate", "repeat", "evaluate", "camera"):
        wall = [x[op]["wall_s"] for x in timing]
        summary["time_originals"][op] = {
            "min_s": min(wall),
            "median_s": np.median(wall),
            "p90_s": np.quantile(wall, 0.9),
            "max_s": max(wall),
            "sum_s": sum(wall),
        }
    summary["cases"] = cases
    write(root / "variety.json", compact(summary))


def run(root, paths):
    rigs = {k: read(path) for k, path in zip(MODELS, paths, strict=True)}
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("担当者は新規か空のディレクトリを指定してください。")
    manifest = generate(root, rigs)
    variants = generate(root, rigs, EXTRA, "variants.json")
    images = pictures(root, manifest, variants)
    summarize(root, manifest, variants, images)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="処理は 15 作例と比較用の 3 案を指定された公開リグに適用し、評価結果と連続画像を作ります。"
    )
    cli.add_argument("out", type=Path, help="担当者は新規か空の作業ディレクトリを指定してください。")
    for model in MODELS:
        cli.add_argument(model.lower(), type=Path, help=f"担当者は {model} のリグ対応表を指定してください。")
    args = cli.parse_args()
    run(args.out, (args.athlete, args.skater, args.infinity))
