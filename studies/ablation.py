"""開発者は二体の公開リグを使い、動作生成の各設定と主題の展開を比較します。"""

from __future__ import annotations

import argparse
import hashlib
import platform
from copy import deepcopy
from pathlib import Path

import numpy as np
import PIL
import scipy
from PIL import Image

import astra_dance
from astra_dance import diagram
from astra_dance.io import read, write
from astra_dance.kinematics import norm
from astra_dance.motion import generate_motion, refresh
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography, validate_plan
from astra_dance.quality import evaluate
from astra_dance.refine import refine
from astra_dance.rig import Skeleton
from astra_dance.video import encode_video

FPS = 30
TEMPOS = (116, 148)
BASE = {
    "support": "early",
    "reach": True,
    "curve": "phrase",
    "pace": "adaptive",
    "avoid": True,
    "bounded": True,
    "cloth": True,
}
OPTIONS = {
    "base": {},
    "none": {"support": "none"},
    "late": {"support": "late"},
    "off": {"reach": False},
    "linear": {"curve": "linear"},
    "smooth": {"curve": "smooth"},
}
ORDERS = {
    "reorder": ("ABCD", "BCAD", "CABD", "ACDB"),
    "repeat": ("ABCD",) * 4,
    "develop": ("ABCD",) * 4,
}
PAIRS = {
    "A": ("high", "waist"),
    "B": ("center", "guard"),
    "C": ("wing", "pocket"),
    "D": ("offer", "heart"),
}
GROUPS = {
    "support": ("none", "late", "base"),
    "reach": ("off", "patch", "base"),
    "curve": ("linear", "smooth", "base"),
    "motif": ("reorder", "repeat", "develop"),
}


def performance(bpm):
    score = make_score(bpm, 16)
    score["sections"] = [
        {"name": "Verse", "start": 0, "end": 8, "role": "verse", "energy": 0.58},
        {"name": "Chorus", "start": 8, "end": 16, "role": "chorus", "energy": 0.85},
    ]
    parts = (
        {role: {"stride": 1.3} for role in ("verse", "chorus")} if bpm == 148 else {}
    )
    return plan_choreography(
        score, {"sections": parts}, style="idol" if bpm == 116 else "kpop"
    )


def motif_plans(bpm):
    score = make_score(bpm, 16)
    score["sections"] = [
        {"name": "Hook", "role": "chorus", "start": 0, "end": 16, "energy": 0.78}
    ]
    source = plan_choreography(
        score,
        {
            "sections": {
                "Hook": {
                    "phrase_beats": 4,
                    "lead": "r",
                    "yaw": 0,
                    "footwork": "step_touch",
                }
            }
        },
        style="pop",
    )
    plans = {}
    for condition, units in ORDERS.items():
        plan = deepcopy(source)
        plan["hands"] = []
        for k, order in enumerate(units):
            for j, key in enumerate(order):
                a, b = PAIRS[key]
                if condition == "develop":
                    if k == 2 and key == "A":
                        a = "star"
                    if k == 3 and key == "C":
                        a = "open"
                    if k in (1, 3):
                        a, b = b, a
                plan["hands"].append(
                    {
                        "beat": 4 * k + j,
                        "l": a,
                        "r": b,
                        "hold": 0.10 if j else 0.36,
                        "accent": j == 0,
                        "intensity": 1.0,
                        "motif": order,
                    }
                )
            plan["phrases"][k]["motif"] = order
        plans[condition] = validate_plan(plan)
    return plans


def produce(rig, bpm):
    plan = performance(bpm)
    result = {
        k: generate_motion(plan, rig, fps=FPS, **(BASE | opt))
        for k, opt in OPTIONS.items()
    }
    first, stop = map(int, np.searchsorted(result["off"]["beat"], [4, 12]))
    result["patch"] = refine(
        result["off"], fix="feet", frames=(first + 1, stop), fade=6
    )
    for name, candidate in motif_plans(bpm).items():
        result[name] = generate_motion(candidate, rig, fps=FPS, **BASE)
    return result, (first, stop)


def max_angle(a, b):
    """処理は同じ姿勢を表す正負の符号を揃え、回転の差を度で返します。"""
    a = a / norm(a)[:, None]
    b = b / norm(b)[:, None]
    difference = np.minimum(norm(a - b), norm(a + b))
    return float(np.rad2deg(4 * np.arcsin(0.5 * difference)).max(initial=0))


def unchanged(before, after, mask):
    for field in ("root", "beat"):
        if not np.array_equal(before[field][mask], after[field][mask]):
            return False
    for field in ("positions", "rotations", "contact", "targets"):
        if set(before[field]) != set(after[field]):
            return False
        if not all(
            np.array_equal(before[field][k][mask], after[field][k][mask])
            for k in before[field]
        ):
            return False
    return True


def compare_channels(origin, m, sk):
    def common(field, names):
        return all(np.array_equal(origin[field][k], m[field][k]) for k in names)

    def angle(names):
        keys = [sk.roles[s + "_" + k] for s in "lr" for k in names]
        return max(max_angle(origin["rotations"][k], m["rotations"][k]) for k in keys)

    return {
        "beat_equal": np.array_equal(origin["beat"], m["beat"]),
        "contact_equal": common("contact", "lr"),
        "foot_targets_equal": common("targets", ("l_foot", "r_foot")),
        "root_equal": np.array_equal(origin["root"], m["root"]),
        "max_leg_local_delta_deg": angle(("thigh", "shin", "foot")),
        "max_arm_local_delta_deg": angle(("upper_arm", "forearm", "hand")),
        "max_wrist_delta_legs": max(
            norm(origin["positions"][s + "_hand"] - m["positions"][s + "_hand"]).max()
            for s in "lr"
        )
        / sk.leg,
    }


def length_error(pos, sk):
    differences = []
    for s in "lr":
        for chain, rest in [
            (("upper_arm", "forearm", "hand"), sk.arms[s]),
            (("thigh", "shin", "foot"), sk.legs[s]),
        ]:
            a, b, c = [pos[s + "_" + k] for k in chain]
            differences.extend(
                [abs(norm(a - b) - rest[0]).max(), abs(norm(b - c) - rest[1]).max()]
            )
    return max(differences) / sk.leg


def series(m, sk):
    """処理は回転から再計算した骨格を使い、各図で比較する尺度を返します。"""
    pos = m["positions"]
    planned = m["contact"]
    _, _, gap, leg = diagram.support_geometry(pos, planned)
    ankle = np.maximum.reduce(
        [norm(pos[s + "_foot"] - m["targets"][s + "_foot"]) * planned[s] for s in "lr"]
    )
    speed = (
        np.mean([norm(np.diff(pos[s + "_hand"], axis=0)) for s in "lr"], axis=0) * FPS
    )
    width = norm(pos["l_hand"] - pos["r_hand"])
    return {
        "support": 100 * gap / leg,
        "reach": 100 * ankle / sk.leg,
        "curve": np.r_[speed[0], speed] / sk.leg,
        "motif": width / sk.leg,
    }


def patch_check(source, patch, window, sk):
    lo, hi = window
    inside = (np.arange(source["frames"]) >= lo) & (np.arange(source["frames"]) < hi)
    edge = np.zeros(len(inside) - 1, dtype=bool)
    for k in (lo, hi):
        edge[max(0, k - 7) : k + 6] = True

    def changes(m):
        actual = refresh(m)
        gap = series(actual, sk)["reach"]
        knees = []
        for s in "lr":
            q = actual["rotations"][sk.roles[s + "_shin"]]
            knees.append(max_angle(q[:-1][edge], q[1:][edge]) * FPS)
        return {
            "ankle_peak_percent_leg": float(gap[inside].max()),
            "ankle_mean_percent_leg": float(gap[inside].mean()),
            "edge_knee_peak_deg_s": max(knees),
        }

    p = [
        patch["positions"][s + "_hand"] - source["positions"][s + "_hand"] for s in "lr"
    ]
    return {
        "frames": [lo + 1, hi],
        "fade": 6,
        "unchanged_outside": unchanged(source, patch, ~inside),
        "max_wrist_change_legs": max(norm(a[inside]).max() for a in p) / sk.leg,
        "before": changes(source),
        "after": changes(patch),
    }


def measure(m, sk):
    report = evaluate(m)
    actual = refresh(m)
    data = series(actual, sk)
    raw = report["metrics"]
    parts = report["choreography"]
    pos = actual["positions"]
    sole = np.array(m["contact"]["l"], bool) ^ np.array(m["contact"]["r"], bool)
    onsets = np.flatnonzero(sole & np.r_[False, ~sole[:-1]])
    eye = report["reference"]["panel"]
    if len(onsets) == 0:
        raise ValueError(
            "この比較には片足支持の開始が必要です。担当者は計画の足運びを確認してください。"
        )
    side = lambda key: max(raw[s + "_" + key] for s in "lr")

    def pool_arms(order):
        values = np.concatenate(
            [norm(np.diff(pos[s + "_hand"], n=order, axis=0)) for s in "lr"]
        )
        return float(np.quantile(values, 0.95) * FPS**order / sk.leg)

    rec = parts["recurrence"]
    return {
        "plan_id": m["plan_id"],
        "motion_id": report["motion_id"],
        "frames": m["frames"],
        "diagnosis": report["summary"]["counts"],
        "max_length_delta_legs": length_error(pos, sk),
        "support": {
            "single_frames": int(sole.sum()),
            "departures": len(onsets),
            "onset_p50_percent_leg": np.median(data["support"][onsets]),
            "single_p90_percent_leg": np.quantile(data["support"][sole], 0.9),
            "approach_p50_percent_leg": 100
            * report["timing"]["prior_shift_toward_support_legs_p50"]
            if report["timing"]["prior_shift_toward_support_legs_p50"] is not None
            else None,
            "horizontal_travel_legs": norm(np.diff(pos["pelvis"][:, :2], axis=0)).sum()
            / sk.leg,
            "hip_height_p50_legs": np.median(pos["pelvis"][:, 2]) / sk.leg,
            "hip_height_span_legs": np.ptp(pos["pelvis"][:, 2]) / sk.leg,
        },
        "feet": {
            "slide_mm": side("slide_mm"),
            "floating_mm": side("float_mm"),
            "target_mm": side("target_mm"),
            "ankle_peak_percent_leg": data["reach"].max(),
            "knee_peak_deg_s": raw["max_knee_deg_s"],
            "landing": report["timing"]["landing"],
        },
        "hands": {
            "travel_legs": parts["hand_travel_legs"],
            "speed_p95_legs_s": pool_arms(1),
            "jerk_p95_legs_s3": pool_arms(3),
            "face_near_fraction": side("face_near_fraction"),
            "planned_s": sum(mark["planned_s"] for mark in parts["holds"]),
            "held_s": parts["held_s"],
            "width_range_legs": np.ptp(data["motif"]),
            "projected_speed_p75": eye["wrist_p75"]["value"] if eye else None,
        },
        "recurrence": {
            "direct": [r["direct_gap"] for r in rec],
            "mirrored": [r["mirrored_gap"] for r in rec],
            "mean_best_legs": np.mean(
                [min(r["direct_gap"], r["mirrored_gap"]) for r in rec]
            )
            if rec
            else None,
        },
    }


# 比較図は全条件の位置をまとめてから、同じモデルと拍数の三列に共通の画角と縦軸を使います。
DISPLAY = {
    "support": ("Support timing", ("None", "Late", "Early"), "Pelvis gap", "% leg"),
    "reach": ("Leg reach", ("Off", "Local repair", "On"), "Ankle error", "% leg"),
    "curve": ("Arm path", ("Linear", "Smooth", "Phrase"), "Wrist speed", "leg/s"),
    "motif": (
        "Four-beat motif",
        ("Reordered", "Repeated", "Developed"),
        "Wrist span",
        "leg",
    ),
}
WIDTH, HEIGHT = 1440, 810
COL, TOP, STAGE = 480, 104, 518
PALETTE = ("#BDD1E9", "#D0B8FF", "#A4E2AE")


def segment(group, label, bpm, sk, motions, window):
    order = GROUPS[group]
    title, names, metric, units = DISPLAY[group]
    selected = [motions[k] for k in order]
    m = selected[0]
    n = m["frames"]
    view = "three" if group == "reach" else "front"
    scale = 2 * COL / 720
    fields = [diagram._channels(motion)[0] for motion in selected]
    common = {k: np.concatenate([p[k] for p in fields]) for k in fields[0]}
    camera = diagram._Camera(
        common,
        view,
        720,
        STAGE * 720 / COL + diagram._HEADER + diagram._FOOTER,
        sk.height,
    )
    camera.center[1] -= diagram._HEADER
    floor = Image.new("RGB", (2 * COL, 2 * STAGE), diagram._STAGE)
    camera.floor(diagram._Ink(floor, scale), 720)
    poses = []
    for k, p in enumerate(fields):
        screen = {key: camera(v) for key, v in p.items()}
        centers, nearest, _, _ = diagram.support_geometry(p, selected[k]["contact"])
        poses.append((screen, centers, nearest, diagram._hand_labels(screen, view)))

    numbers = [series(x, sk)[group] for x in selected]
    maximum = float(np.nanmax(numbers))
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError(
            "比較図の縦軸を決められません。担当者は足運びと動作量を確認してください。"
        )
    bg = Image.new("RGB", (WIDTH * 2, HEIGHT * 2), diagram._PANEL)
    pen = diagram._Ink(bg, 2)
    pen.label(24, 27, title, 25)
    pen.label(
        315,
        27,
        f"{label}    /    {bpm} BPM    /    {view.upper() if view == 'front' else '32 DEG'}",
        19,
        diagram._HINT,
    )
    pen.line((0, 54), (WIDTH, 54), 1, diagram._RULE)
    pen.box((0, TOP), (WIDTH, TOP + STAGE), diagram._STAGE)
    pen.line((0, 765), (WIDTH, 765), 1, diagram._RULE)
    pen.label(24, 786, "L  /  LEFT", 15, diagram._COLOR["l"])
    pen.label(130, 786, "R  /  RIGHT", 15, diagram._COLOR["r"])
    pen.label(
        255, 786, "Filled foot markers indicate planned contact.", 15, diagram._HINT
    )
    pen.label(
        WIDTH - 24,
        786,
        f"30 fps     /     Tip trail   0.35 s     /     Chart range   0 - {maximum:.3f} {units}",
        15,
        diagram._HINT,
        "rm",
    )
    xx = np.linspace(24, COL - 24, n)
    low, high = 747, 673
    for k, values in enumerate(numbers):
        x = k * COL
        color = PALETTE[k]
        pen.box((x + 23, 69), (x + 27, 90), color)
        caption = names[k]
        if group == "reach" and k == 1:
            caption += f"   /   F {window[0] + 1}-{window[1]}"
        pen.label(x + 40, 79, caption, 20, color)
        pen.label(x + 329, 79, "FEET", 14, diagram._HINT)
        pen.label(x + 24, 647, metric, 18, diagram._HINT)
        pen.box((x + 24, high), (x + COL - 24, low), "#0E1A27")
        if group == "reach" and k == 1:
            pen.box((x + xx[window[0]], high), (x + xx[window[1] - 1], low), "#332C48")
        for beat in range(17):
            t = x + 24 + beat * (COL - 48) / 16
            pen.line(
                (t, high),
                (t, low),
                1.5 if beat % 4 == 0 else 1,
                diagram._RULE if beat % 4 == 0 else "#213042",
            )
        y = low - values * (low - high) / maximum
        for j in range(1, n):
            pen.line((x + xx[j - 1], y[j - 1]), (x + xx[j], y[j]), 1.65, color)
    for i in range(n):
        frame = bg.copy()
        pen = diagram._Ink(frame, 2)
        beat = int(m["beat"][i])
        pen.label(
            800, 27, f"BAR   {beat // 4 + 1:02}         BEAT   {beat % 4 + 1} / 4", 17
        )
        pen.label(
            WIDTH - 24,
            27,
            f"FRAME   {i + 1:03} / {n:03}           {i / FPS:.3f} s",
            17,
            diagram._TEXT,
            "rm",
        )
        for k, (screen, centers, nearest, labels) in enumerate(poses):
            x = k * COL
            on = {s: bool(selected[k]["contact"][s][i]) for s in "lr"}
            stage = floor.copy()
            diagram._body(
                diagram._Ink(stage, scale),
                camera,
                screen,
                i,
                on,
                centers,
                nearest,
                0.35 * FPS,
                labels,
            )
            frame.paste(stage, (x * 2, TOP * 2))
            for j, s in enumerate("lr"):
                xy = (x + 396 + j * 42, 79)
                radius = 16 if j else 13
                fill = diagram._COLOR[s]
                pen.dot(xy, radius, fill, j)
                if not on[s]:
                    pen.dot(xy, radius - 2, diagram._PANEL, j)
                pen.label(*xy, s.upper(), 14, diagram._STAGE if on[s] else fill, "mm")
            value = numbers[k][i]
            pen.label(x + COL - 24, 647, f"{value:.3f}  {units}", 20, PALETTE[k], "rm")
            px = x + xx[i]
            py = low - value * (low - high) / maximum
            pen.line((px, high - 4), (px, low + 4), 1.5, diagram._TEXT)
            pen.dot((px, py), 6, diagram._STAGE)
            pen.dot((px, py), 4, diagram._TEXT)
            if k:
                pen.line((x, 54), (x, 765), 1, diagram._RULE)
        yield frame.reduce(2)


def movies(group, batches):
    for case in batches:
        yield from segment(group, *case)


def integer_or_float(value):
    if isinstance(value, (float, np.floating)):
        return round(float(value), 8)
    if isinstance(value, dict):
        return {k: integer_or_float(v) for k, v in value.items()}
    if isinstance(value, list):
        return [integer_or_float(v) for v in value]
    return value


def sources():
    package = Path(astra_dance.__file__).parent
    names = (
        "assessment",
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
        "video",
    )
    return {
        k: hashlib.sha256(
            (package / (k + ".py")).read_text(encoding="utf-8-sig").encode()
        ).hexdigest()
        for k in names
    }


def run(athlete, skater, out, video):
    if out.exists():
        raise FileExistsError(
            "出力先が既に存在します。担当者は新しいディレクトリを指定してください。"
        )
    out.mkdir(parents=True)
    initial = sources()
    result = {
        "schema": "astra.study.ablation/1",
        "version": astra_dance.__version__,
        "files_sha256": initial,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pillow": PIL.__version__,
        },
        "fps": FPS,
        "settings": BASE,
        "options": OPTIONS,
        "groups": GROUPS,
        "orders": ORDERS,
        "pairs": PAIRS,
        "runs": [],
        "videos": {},
    }
    batches = []
    for label, path in (("Athlete", athlete), ("Skater", skater)):
        rig = read(path)
        sk = Skeleton(rig)
        for bpm in TEMPOS:
            print(f"比較処理は {label} の毎分 {bpm} 拍の動作を生成します。", flush=True)
            motions, window = produce(rig, bpm)
            cases = {name: measure(m, sk) for name, m in motions.items()}
            for name, m in motions.items():
                key = (
                    "off" if name == "patch" else "repeat" if name in ORDERS else "base"
                )
                cases[name]["relative_to"] = key
                cases[name]["change"] = compare_channels(motions[key], m, sk)
            partial = patch_check(motions["off"], motions["patch"], window, sk)
            if not partial["unchanged_outside"]:
                raise RuntimeError(
                    "修正範囲外に差が生じました。担当者は refine の結果を確認してください。"
                )
            result["runs"].append(
                {
                    "model": label,
                    "rig": rig["signature"],
                    "bpm": bpm,
                    "leg": sk.leg,
                    "unit_scale": rig.get("unit_scale", 1.0),
                    "cases": cases,
                    "patch": partial,
                }
            )
            if video:
                batches.append(
                    (
                        label,
                        bpm,
                        sk,
                        {k: refresh(m) for k, m in motions.items()},
                        window,
                    )
                )
    if sources() != initial:
        raise RuntimeError(
            "計測中に比較対象のコードが変わりました。担当者は同じ版で再計測してください。"
        )
    if video:
        for group in GROUPS:
            print(f"描画処理は {group} の比較動画を保存します。", flush=True)
            stream = movies(group, batches)
            info = encode_video(out / (group + ".mp4"), stream, fps=FPS, crf=17)
            info.pop("path")
            result["videos"][group] = info
    write(out / "ablation.json", integer_or_float(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="比較処理は公開リグごとに各条件の動作を生成し、測定値を別のディレクトリに保存します。"
    )
    parser.add_argument(
        "athlete",
        type=Path,
        help="担当者は Female Athlete のリグ対応表を指定してください。",
    )
    parser.add_argument(
        "skater", type=Path, help="担当者は Skater のリグ対応表を指定してください。"
    )
    parser.add_argument(
        "out", type=Path, help="担当者は新規の出力ディレクトリを指定してください。"
    )
    parser.add_argument(
        "--video", action="store_true", help="処理は四つの比較動画も保存します。"
    )
    args = parser.parse_args()
    run(args.athlete, args.skater, args.out, args.video)
