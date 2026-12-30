"""実験担当者は同じ着地点で、腰が横へ進み始める時刻と、片足を先に上げる効果を調べます。"""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from astra_dance import jump
from astra_dance.assessment import derivative
from astra_dance.dynamic_support import _segments, inspect_support
from astra_dance.io import read, write
from astra_dance.leg_space import leg_space
from astra_dance.motion import generate_motion, validate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.rig import Skeleton
from astra_dance.tracks import smooth


def airborne(t, start, stop, rise, fall):
    return smooth((t - start) / (stop - start))


def measure(motion):
    rig = motion["rig"]
    sk = Skeleton(rig)
    fps = motion["fps"]
    times = motion["plan"]["score"]["times"]
    seconds = np.arange(motion["frames"]) / fps
    pos = motion["positions"]
    center = _segments(pos, sk.height, fps, .067, 0.)[0] * rig.get("unit_scale", 1.)
    hip = pos["pelvis"] / sk.leg
    lower = np.diff(center, n=2, axis=0) * fps**2
    residual = np.linalg.norm(lower + [0., 0., 9.80665], axis=1)
    rows = []
    for q in motion["plan"]["jumps"]:
        start, stop = np.interp([q["beat"] - q["air"], q["beat"]], np.arange(len(times)), times)
        near = (seconds > start - .15) & (seconds < stop + .15)
        mid = (seconds > start + 1 / fps) & (seconds < stop - 1 / fps)
        rows.append({
            "landing_beat": q["beat"],
            "hip_xy_accel_legs_s2": round(float(derivative(hip[:, :2], fps, 2)[near].max()), 4),
            "hip_jerk_legs_s3": round(float(derivative(hip, fps, 3)[near].max()), 4),
            "residual_m_s2": round(float(residual[mid[1:-1]].mean()), 4),
            "samples": int(mid.sum()),
            "ankle_jerk_legs_s3": round(max(float(derivative(
                pos[s + "_foot"] / sk.leg, fps, 3)[near].max()) for s in "lr"), 4),
        })
    return {
        "jumps": rows,
        "basic": evaluate(motion)["summary"]["counts"],
        "support": len(inspect_support(motion)["reviews"]),
        "legs": leg_space(motion)["summary"]["reviews"],
    }


def compare(rig, extra_hem=0.):
    directory = Path(__file__).resolve().parents[1] / "examples" / "suspended"
    plan = plan_choreography(read(directory / "score.json"), read(directory / "intent.json"))
    result = {}
    for fps in (30, 60):
        for mode in ("air_only", "together", "same_spot", "travel"):
            p = deepcopy(plan)
            if mode == "together":
                for event in p["jumps"]:
                    event["release"] = 0.
            if mode == "same_spot":
                p["jumps"][1].pop("travel")
            progress = airborne if mode == "air_only" else jump._progress
            with patch.object(jump, "_progress", progress):
                m = generate_motion(p, rig, face_space=.37, extra_hem=extra_hem, fps=fps)
            validate_motion(m)
            result[f"{mode}_{fps}"] = measure(m)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", help="実験担当者は取得済みのリグ対応表を指定してください。")
    parser.add_argument("output", help="実験担当者は新しい集計ファイルの名前を指定してください。")
    parser.add_argument("--extra-hem", type=float, default=0.,
                        help="実験担当者は衣装に合わせて裾の余裕を調整できます。")
    args = parser.parse_args()
    write(args.output, compare(read(args.rig), args.extra_hem))
