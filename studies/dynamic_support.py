"""実験処理は運動方程式から作った対照例と公開モデルの動作で支持の検査方法を比較します。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from astra_dance.camera import fit_camera
from astra_dance.diagram import support_geometry
from astra_dance.dynamic_support import (
    _AXES,
    _CHECK,
    _G,
    _diff,
    _moment,
    _physics,
    _segments,
    inspect_support,
)
from astra_dance.io import fingerprint, read, write
from astra_dance.motion import generate_motion, refresh
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.production import render_preview, verify_model
from astra_dance.quality import DEFAULTS, evaluate, events
from astra_dance.rig import inspect_rig

MODELS = {"athlete": "female-athlete-rigged.glb", "skater": "Skater.blend", "infinity": "Infinity.glb"}
BASE = Path(__file__).resolve().parents[1]
VALID = ("still", "step", "side", "backward", "diagonal", "counter")
INVALID = ("late", "short", "offset", "arrest", "missing_counter")
METHODS = ("legacy", "com", "xcom", "pendulum", "point", "pressure", "floor")


def reference(case, fps):
    # 処理は足の切替時刻を隣り合うフレームの中間に置き、等高で動く質点の厳密解を標本化します。
    n = fps * 3
    leg = 0.85
    omega = np.sqrt(_G / leg)
    t = (np.arange(n) - n // 2 + 0.5) / fps
    center = np.zeros((n, 3))
    center[:, 2] = leg
    velocity = np.zeros_like(center)
    contact = np.zeros((n, 2))
    if case in ("step", "late", "side", "short", "backward", "diagonal"):
        move = {"side": [0.86, 0], "backward": [0, 0.86], "diagonal": [0.60, -0.60]}.get(case, [0, -0.86])
        step = np.array(move) * leg
        a = 0.5 * np.exp(-np.abs(t) * omega)
        center[:, :2] = np.where(t < 0, a, 1.0 - a)[:, None] * step
        velocity[:, :2] = (omega * a)[:, None] * step
        contact[t >= (0.18 if case == "late" else 0.0)] = step * (0.72 if case == "short" else 1.0)
    elif case == "offset":
        contact[:, 0] = 0.24 * leg
    elif case in ("counter", "missing_counter"):
        center[:, 0] = leg * 0.075 * np.cos(t * 6)
        velocity[:, 0] = -leg * 0.075 * 6 * np.sin(t * 6)
    elif case == "arrest":
        center[:, 0] = leg * 0.055 * np.tanh(t * 11.0)
        velocity[:, 0] = leg * 0.055 * 11.0 / np.cosh(t * 11.0) ** 2
    elif case != "still":
        raise ValueError("担当者は対照例の名称を確認してください。")
    momentum = _moment(center, velocity)
    if case == "counter":
        # 処理は原点での支持だけで運動方程式を満たすよう、全身の角運動量を指定します。
        momentum[:, 0] = _G * leg * 0.075 * np.sin(t * 6) / 6.0
    return center, velocity, momentum, contact, leg


def analytic(case, fps):
    c, v, h, contact, leg = reference(case, fps)
    edges = contact @ _AXES.T + 0.055 * leg

    def window(half, guard):
        return _physics(
            c,
            v,
            h,
            edges,
            np.ones(len(c), bool),
            leg,
            fps,
            max(2, round(half * fps)),
            max(1, round(guard * fps)),
            compare=True,
        )

    primary = window(0.12, 0.07)
    other = window(0.16, 0.10)
    primary["floor"] = np.minimum(primary["pressure"], other["pressure"]) - 0.02
    primary["legacy"] = np.linalg.norm(contact - c[:, :2], axis=1) / leg
    checks = {}
    for name in METHODS:
        legacy = name == "legacy"
        minimum = max(2, round((0.083 if legacy else 0.10) * fps))
        threshold = DEFAULTS["support"] if legacy else _CHECK
        checks[name] = bool(events(primary[name] > threshold, minimum=minimum))
    checks["short_or_sustained"] = bool(np.any(primary["floor"] > _CHECK))
    return checks


def controls():
    result = {}
    for fps in (12, 15, 24, 30, 48, 60, 120):
        cases = {case: analytic(case, fps) for case in VALID + INVALID}
        result[str(fps)] = {
            key: {
                "false_alarm": [c for c in VALID if cases[c][key]],
                "miss": [c for c in INVALID if not cases[c][key]],
            }
            for key in cases["still"]
        }
    return result


def choreograph(kind, bpm):
    score = make_score(bpm, 8)
    score["sections"][0]["energy"] = 0.56 if kind in ("reversal", "brake") else 0.22
    intent = {"stance": {"l": [0.12, 0, 0], "r": [-0.12, 0, 0]}, "stage_radius": 4, "footwork": "still"}
    rows = []
    if kind in ("easy", "large", "stop"):
        for j, s in enumerate("lrlr"):
            front = (0.13 if kind == "easy" else 0.51) * (j + 1)
            if kind == "stop" and j == 3:
                front = 1.54
            rows.append(
                {
                    "beat": (1.76 if kind != "stop" else 1.35) * (j + 1),
                    "side": s,
                    "x": 0.12 if s == "l" else -0.12,
                    "front": front,
                    "air": 1.25 if kind != "stop" else 1.0,
                    "lift": 0.055,
                }
            )
    elif kind in ("side", "mirror"):
        for j, (s, x) in enumerate([("l", 0.73), ("r", 0.46), ("r", -0.11), ("l", 0.14)]):
            side = s if kind == "side" else ("r" if s == "l" else "l")
            rows.append(
                {
                    "beat": 1.76 * (j + 1),
                    "side": side,
                    "x": x if kind == "side" else -x,
                    "front": 0,
                    "air": 1.25,
                    "lift": 0.078,
                }
            )
    elif kind in ("reversal", "brake"):
        path = (
            [
                (1.4, 0.69, 0.05, 0.88),
                (2.22, 0.44, 0.05, 0.62),
                (2.92, 0.92, 0.1, 0.54),
                (3.7, -0.06, 0.06, 0.54),
                (4.55, 0.17, -0.1, 0.62),
                (5.26, -0.44, -0.1, 0.62),
            ]
            if kind == "reversal"
            else [
                (1.4, 0.12, 0.58, 0.88),
                (2.22, -0.12, 1.21, 0.64),
                (2.92, 0.12, 1.85, 0.52),
                (3.7, -0.12, 1.88, 0.63),
            ]
        )
        rows = [
            {"beat": b, "side": "lr"[i % 2], "x": x, "front": y, "air": air, "lift": 0.075}
            for i, (b, x, y, air) in enumerate(path)
        ]
    if rows:
        intent["footprints"] = rows
    return plan_choreography(score, intent)


def moving(motion, options):
    plan = deepcopy(motion["plan"])
    a, b, c, mid = options
    for i, value in enumerate((a, b, c), 2):
        plan["footprints"][i].update(transfer=value, midpoint=mid if i == 3 else 0.5)
    return generate_motion(plan, motion["rig"], fps=motion["fps"], **motion["settings"])


def compare(motion):
    report = inspect_support(motion, height_m=1.70, details=True)
    leg = report["summary"]["leg_m"] * (motion["rig"]["height"] / 1.70)
    x = np.array(motion["positions"]["pelvis"]) / leg
    v = np.gradient(x, axis=0) * 30.0
    a = np.gradient(v, axis=0) * 30.0
    jerk = np.gradient(a, axis=0) * 30.0
    # 開発者は反転の前後を含む同一の区間で、左右の広がり、速さ、加速度、躍度を比較します。
    w = slice(37, 75)
    return np.array(
        [
            np.ptp(x[w, 0]),
            np.max(np.abs(v[w, 0])),
            np.max(np.abs(a[w, 0])),
            np.max(np.abs(jerk[w, 0])),
            np.max(report["trace"]["floor"][w]),
            np.max(report["trace"]["pressure"][w]),
        ]
    )


def alternatives(motion):
    base = compare(motion)
    rows = []
    for settings in product((0.30, 0.44, 0.58), (0.35, 0.50, 0.65), (0.44, 0.58, 0.68), (0.35, 0.5)):
        choice = moving(motion, settings)
        v = compare(choice)
        # 開発者は、軌道を縮めたり全体を遅くしたりする候補に順位を与えにくくします。
        cost = (
            v[4]
            + 0.55 * v[5]
            + 0.25 * v[2] / base[2]
            + 0.22 * v[3] / base[3]
            + 5 * max(0.0, 0.97 - v[0] / base[0])
            + 5 * max(0.0, 0.94 - v[1] / base[1])
        )
        rows.append((float(cost), settings, v))
    results = []
    for _, settings, values in sorted(rows)[:6]:
        problems = evaluate(moving(motion, settings))["issues"]
        results.append(
            {
                "settings": settings,
                "metrics": np.round(values, 5),
                "issues": [[item["code"], item["frames"]] for item in problems],
            }
        )
    return {"before": np.round(base, 5), "shortlist": results}


def summarize(motion):
    source = fingerprint(motion)
    start = perf_counter()
    report = inspect_support(motion, height_m=1.70, details=True)
    seconds = perf_counter() - start
    comparison = inspect_support(motion)
    assert fingerprint(motion) == source
    baseline = evaluate(motion)
    expected = [(q["frames"], q["peak_frame"]) for q in baseline["issues"] if q["code"] == "support"]
    assert expected == [(q["frames"], q["peak_frame"]) for q in report["legacy"]]
    trace = report["trace"]
    valid = np.asarray(trace["usable"])
    threshold = max(2, round(0.10 * motion["fps"]))
    rates = {}
    for key in METHODS:
        v = np.asarray(trace[key], float)
        check = DEFAULTS["support"] if key == "legacy" else _CHECK
        rates[key] = int(((v > check) & valid).sum())
    flags = np.asarray(trace["floor"], float) > _CHECK
    assert len(events(valid & flags, minimum=threshold)) == report["summary"]["review_count"]
    return {
        "summary": report["summary"],
        "native": comparison["summary"],
        "flagged_frames": rates,
        "legacy": [q["frames"] for q in report["legacy"]],
        "reviews": [[q["frames"], q["peak_frame"], q["code"]] for q in report["reviews"]],
        "shoes": report["settings"]["sole_half_width_legs"],
        "width_sensitivity": [q["shoe_test"] for q in report["reviews"]],
        "short": report["short_peaks"],
        "seconds": round(seconds, 4),
        "other_checks": sorted({q["code"] for q in baseline["issues"] if q["code"] != "support"}),
    }


def freeze(motion):
    result = deepcopy(motion)
    n = motion["frames"]
    result["root"] = np.repeat(motion["root"][:1], n, axis=0)
    result["rotations"] = {k: np.repeat(v[:1], n, axis=0) for k, v in motion["rotations"].items()}
    return refresh(result)


def contributions(motion):
    # 開発者は重心計算の入力だけを変えます。開発者は関節を重ねた姿勢を実演可能な修正案として扱いません。
    m = refresh(motion, preserve_history=False)
    p = {name: np.asarray(x) * (1.70 / m["rig"]["height"]) for name, x in m["positions"].items()}
    leg = support_geometry(p, m["contact"], m.get("pivot"))[-1]
    hip = 0.5 * (p["l_thigh"] + p["r_thigh"])
    shoulder = 0.5 * (p["l_upper_arm"] + p["r_upper_arm"])
    lean = shoulder - hip
    lean[:, 2] = 0
    arms, legs, upright = p.copy(), p.copy(), p.copy()
    for s in ("l_", "r_"):
        for name in ("forearm", "hand", "tip"):
            arms[s + name] = p[s + "upper_arm"]
        for name in ("shin", "foot", "heel", "ball"):
            legs[s + name] = p[s + "thigh"]
        for name in ("upper_arm", "forearm", "hand", "tip"):
            upright[s + name] = p[s + name] - lean
    upright["head"] = p["head"] - lean

    def estimate(points):
        return _segments(points, 1.70, m["fps"], 0.07, 0.0)[:2]

    def error(source, alternative):
        return round(float(np.linalg.norm((source - alternative)[:, :2], axis=1).max() / leg), 5)

    original, speed = estimate(p)
    pelvis = p["pelvis"]
    variants = {
        "pelvis": (pelvis, _diff(pelvis, m["fps"], 0.07)),
        "arms_to_shoulders": estimate(arms),
        "legs_to_hips": estimate(legs),
        "upright": estimate(upright),
    }
    return {
        name: {"position_legs": error(original, q), "velocity_legs_s": error(speed, v)}
        for name, (q, v) in variants.items()
    }


def cycle(name, rig, out):
    tests = {}
    for kind, bpm in product(
        ("idle", "easy", "large", "stop", "side", "mirror", "brake", "reversal"), (84, 120, 168)
    ):
        motion = generate_motion(choreograph(kind, bpm), rig)
        key = f"{name}-{kind}-{bpm}"
        tests[key] = summarize(motion)
        if kind == "idle" and bpm == 120:
            tests[name + "-static"] = summarize(freeze(motion))
        if key in ("athlete-side-120", "athlete-reversal-120", "skater-large-120", "infinity-brake-168"):
            write(out / (key + ".json"), motion, False)
        if key == "athlete-reversal-120":
            adjusted = moving(motion, (0.30, 0.50, 0.58, 0.50))
            write(out / "adjust.json", adjusted, False)
            tests["adjust"] = summarize(adjusted)
    turn = BASE / "examples" / "turn"
    plan = plan_choreography(read(turn / "score.json"), read(turn / "intent.json"))
    tests[name + "-turn"] = summarize(generate_motion(plan, rig))
    return tests


def draw(models, out, blender):
    shots = [
        (
            "athlete-side-120",
            "athlete",
            [21, 23, 25, 26, 27, 28, 29, 31, 34, 42, 74, 77, 79, 80, 81, 82, 84, 90],
        ),
        ("athlete-reversal-120", "athlete", None),
        ("adjust", "athlete", None),
        (
            "skater-large-120",
            "skater",
            [20, 24, 27, 31, 34, 35, 36, 37, 38, 40, 42, 44, 46, 49, 54, 60, 62, 63, 64, 66, 69],
        ),
        (
            "infinity-brake-168",
            "infinity",
            [12, 14, 19, 24, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 46, 48],
        ),
    ]
    frame = fit_camera(
        [read(out / "athlete-reversal-120.json"), read(out / "adjust.json")],
        width=400,
        height=400,
        view="front",
    )
    for key, name, frames in shots:
        model = models / MODELS[name]
        data = read(out / (key + ".json"))
        movie = frames is None
        if movie:
            write(out / (key + ".measured.json"), verify_model(model, data, blender=blender))
        render_preview(
            data,
            out / (key + (".mp4" if movie else ".png")),
            model=model,
            frames=frames,
            views=("front",) if movie else ("front", "side"),
            width=400,
            height=400,
            engine="quick",
            framing=frame if movie else None,
            cache=out / (key + ".cache"),
            blender=blender,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="担当者は公開モデルを置いたフォルダーを指定してください。")
    parser.add_argument("out", type=Path, help="担当者は結果を記録する新しいフォルダーを指定してください。")
    parser.add_argument("--blender", help="担当者は必要に応じて Blender の実行ファイルを指定してください。")
    parser.add_argument("--render", action="store_true", help="実験処理は比較用の画像と動画も保存します。")
    parser.add_argument(
        "--rigs", type=Path, help="担当者は同じモデルの足裏を測定済みの解析結果を再利用できます。"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    cases = {}
    for name, filename in MODELS.items():
        print(name, flush=True)
        rig = (
            read(args.rigs / (name + ".rig.json"))
            if args.rigs
            else inspect_rig(args.models / filename, calibrate_soles=True, blender=args.blender)
        )
        write(args.out / (name + ".rig.json"), rig)
        cases.update(cycle(name, rig, args.out))
    write(args.out / "cases.json", cases)
    write(args.out / "controls.json", controls())
    write(args.out / "timing.json", alternatives(read(args.out / "athlete-reversal-120.json")))
    samples = ("athlete-side-120", "athlete-reversal-120", "skater-large-120", "infinity-brake-168")
    write(
        args.out / "contributions.json", {k: contributions(read(args.out / (k + ".json"))) for k in samples}
    )
    if args.render:
        draw(args.models, args.out, args.blender)


if __name__ == "__main__":
    main()
