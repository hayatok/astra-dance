"""実験担当者は足幅を切り替える動きで、跳躍、手の時刻、肘の位置を順番に比較します。"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from astra_dance.dynamic_support import inspect_support
from astra_dance.io import read, write
from astra_dance.leg_space import leg_space
from astra_dance.motion import generate_motion, validate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate

if __package__:
    from .open_jump import observed
else:
    from open_jump import observed


STEPS = [
    [0.829, "l", 0.2292, 0.0117, 21, 0.487, 0.079, [-0.017, 0.023], 11, 0.5],
    [1.409, "r", -0.0372, 0.0513, 7, 0.463, 0.077, [-0.022, 0.016], 12, 0.5],
    [2.672, "r", -0.5792, 0.0075, -40, 0.607, 0.104, [-0.063, 0.049], 13, 0.5],
    [3.276, "l", 0.3412, 0.1416, 18, 0.523, 0.091, [0.017, 0.072], 13, 0.5],
    [5.951, "r", -0.1134, 0.1754, 2, 0.621, 0.128, [-0.043, 0.088], 17, 0.5],
    [6.575, "l", 0.2014, 0.2036, 22, 0.513, 0.099, [0.064, 0.041], 11, 0.5],
]
NEAR = [0.314, 1.21, 1.644, 2.129, 2.506, 3.046, 3.645, 4.038, 4.586, 5.304, 6.276, 6.983]


def variant(intent, mode):
    copy = deepcopy(intent)
    sequence = copy["sequences"]["crack"]
    if mode == "steps":
        sequence.pop("jumps")
        sequence["steps"] = STEPS + sequence["steps"]
    if mode in ("near", "wrist"):
        body = sequence["body"]
        for row in body:
            for side in "lr":
                row.pop(side + "_swivel", None)
        sequence["body"] = [row for row in body if len(row) > 1]
    if mode == "near":
        hands = sequence["hands"]
        for t, row in zip(NEAR, hands):
            row["beat"] = t
        for i, duration in [(1, 0.065), (5, 0.155), (10, 0.072)]:
            hands[i]["hold"] = duration
    return copy


def measure(m):
    p = m["positions"]
    times = np.arange(m["frames"]) / m["fps"]
    height = m["rig"]["height"]
    scale = 650 / height

    def up(key):
        return (p["l_" + key][:, 2] + p["r_" + key][:, 2]) * 0.5 * scale

    hips = p["pelvis"][:, 2] * scale
    elbow, wrist = up("forearm") - up("upper_arm"), up("hand") - up("upper_arm")
    spread = np.abs(p["l_foot"][:, 0] - p["r_foot"][:, 0]) * scale
    intervals = [(0.0, 0.624), (0.98, 1.67), (2.521, 3.148)]
    details = [observed(times, spread, elbow, wrist, hips, a, b) for a, b in intervals]
    for (a, b), detail in zip(intervals, details):
        x = spread[(times >= a) & (times <= b)]
        detail["range_heights"] = round(float(np.ptp(x)) / 650, 4)
        detail["peak_heights_s"] = round(float(np.abs(np.diff(x)).max()) * m["fps"] / 650, 4)
    return {
        "events": details,
        "basic": evaluate(m)["summary"]["counts"],
        "support": len(inspect_support(m)["reviews"]),
        "legs": leg_space(m)["summary"]["reviews"],
    }


def compare(rig, extra_hem=0.0, fps=30):
    directory = Path(__file__).resolve().parents[1] / "examples" / "accent"
    score = read(directory / "score.json")
    original = read(directory / "intent.json")
    trials, stats = {}, {}
    for mode in ("steps", "near", "wrist", "lead"):
        plan = plan_choreography(score, variant(original, mode))
        m = generate_motion(plan, rig, face_space=0.37, extra_hem=extra_hem, fps=fps)
        validate_motion(m)
        trials[mode] = m["positions"]
        stats[mode] = measure(m)
    stats["wrist_to_lead_max_heights"] = {
        key: round(
            float(np.linalg.norm(trials["lead"][key] - trials["wrist"][key], axis=1).max() / rig["height"]), 7
        )
        for key in ("pelvis", "l_hand", "r_hand", "l_forearm", "r_forearm", "l_foot", "r_foot")
    }
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", help="担当者は対象モデルのリグ対応表を指定してください。")
    parser.add_argument("output", help="担当者は比較用の出力先を指定してください。")
    parser.add_argument(
        "--extra-hem",
        type=float,
        default=0.0,
        help="担当者は衣装に応じて腕と裾の間に確保する余裕を指定できます。",
    )
    parser.add_argument("--fps", type=int, default=30, help="担当者は毎秒の生成枚数を指定できます。")
    args = parser.parse_args()
    write(args.output, compare(read(args.rig), args.extra_hem, args.fps))
