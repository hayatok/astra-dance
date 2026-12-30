"""開発者は同じ計画とリグで、回転中の頭の向きと肘から先の補間を別々に比較します。"""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np

from astra_dance.assessment import derivative
from astra_dance.io import read, write
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate, _angular
from astra_dance.rig import Skeleton


def measure(plan, rig, method, fps):
    sk = Skeleton(rig)
    m = generate_motion(plan, rig, fps=fps, face_space=0.43, arm_filter=method)
    ev = evaluate(m)
    p = m["positions"]
    metrics = {
        "filter": method,
        "issues": ev["summary"]["counts"],
        "path_legs": ev["choreography"]["hand_travel_legs"],
        "held_seconds": ev["choreography"]["held_s"],
        "forearm_deg_s": max(np.max(_angular(m["rotations"][sk.roles[s + "_forearm"]], fps)) for s in "lr"),
    }
    for name in ("hand", "tip"):
        metrics[name + "_jerk"] = max(
            np.max(derivative(p[s + "_" + name] / sk.leg, fps, 3)) for s in "lr"
        )
    if plan.get("spins"):
        spin = plan["spins"][0]
        beat = np.asarray(m["beat"])
        a = spin["beat"]
        use = (beat >= a) & (beat < a + spin.get("duration", 2.5))
        look = p["look"] - p["head"]
        angle = np.degrees(np.arctan2(look[use, 0], -look[use, 1]))
        metrics["spot"] = spin.get("spot", 0.85)
        metrics["turn_frames"] = len(angle)
        metrics["front_frames"] = int(np.sum(np.abs(angle) <= 45))
        metrics["front_hemisphere"] = int(np.sum(np.abs(angle) <= 90))
    return metrics


def experiment(path, plan, fps):
    rig = read(path)
    settings = [measure(plan, rig, key, fps) for key in ("shoulder", "paired", "adaptive")]
    if plan.get("spins"):
        baseline = deepcopy(plan)
        baseline["spins"][0]["spot"] = 0.0
        settings.append(measure(baseline, rig, "adaptive", fps))
    return {"rig": path.name, "conditions": settings}


def main():
    parser = ArgumentParser(description="開発者は同じ拍と足運びで腕と顔を比較します。")
    parser.add_argument("rig", nargs="+", type=Path, help="担当者は解析済みのリグを指定してください。")
    parser.add_argument("--example", type=Path, default=Path("examples/turn"),
                        help="担当者は score.json と intent.json のある場所を指定してください。")
    parser.add_argument("--fps", type=int, default=30, help="担当者は毎秒のフレーム数を指定してください。")
    parser.add_argument("-o", type=Path, required=True, help="担当者は比較結果の新しい保存先を指定してください。")
    args = parser.parse_args()
    plan = plan_choreography(read(args.example / "score.json"), read(args.example / "intent.json"))
    data = {"fps": args.fps, "results": [experiment(r, plan, args.fps) for r in args.rig]}
    write(args.o, data)


if __name__ == "__main__":
    main()
