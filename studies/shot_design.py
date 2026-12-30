"""この実験は公開モデルと同じ振り付けを使い、撮影方向とカットの候補を比較します。"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from astra_dance.io import fingerprint, read, write
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.production import render_preview
from astra_dance.rig import inspect_rig
from astra_dance.shot_design import _choose, _Dance, _Projection, _track, apply_shots, design_shots

MODELS = {"athlete": "female-athlete-rigged.glb", "skater": "Skater.blend", "infinity": "Infinity.glb"}
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def example(name):
    return plan_choreography(read(EXAMPLES / name / "score.json"), read(EXAMPLES / name / "intent.json"))


def kicks():
    steps = [
        {"beat": b, "side": s, "x": x, "front": 0, "air": 0.84, "lift": 0.18, "swing": [0, 0.57], "pitch": 12}
        for b, s, x in [(2, "l", 0.14), (4, "r", -0.14), (6, "l", 0.14)]
    ]
    return plan_choreography(
        make_score(120, 8), {"footprints": steps, "shots": [{"beat": 0, "mode": "full", "angle": 0}]}
    )


def observe(dance, shots, size):
    track = _track(dance, shots, *size)
    view = _Projection(dance, track, *size)
    stats = view.summary()
    cuts = [s["frames"][0] - 1 for s in track["shots"][1:]]
    flips = 0
    for frame in cuts:
        v = dance.travel[frame]
        flips += int((v @ view.right[frame]) * (v @ view.right[frame - 1]) < -0.025)
    stats["flips"] = flips
    stats["cut_beats"] = [s["beats"][0] for s in track["shots"][1:]]
    stats["arm_fraction"] = round(float(view.arm.sum() / max(0.001, dance.arm.sum())), 4)
    stats["leg_fraction"] = round(float(view.leg.sum() / max(0.001, dance.leg.sum())), 4)
    stats["near"] = [r for s in track["shots"] for r in s["near_face"]]
    return stats


def measure(motion, folder, size, brief):
    folder.mkdir()
    identity = fingerprint(motion)
    start = perf_counter()
    p = design_shots(motion, *size, brief=brief)
    seconds = perf_counter() - start
    assert design_shots(motion, *size, brief=brief) == p
    out = apply_shots(motion, p)
    assert fingerprint(motion) == identity
    assert fingerprint({**out, "plan": motion["plan"], "plan_id": motion["plan_id"]}) == identity
    assert out["plan"] == {**motion["plan"], "shots": p["shots"]}
    write(folder / "proposal.json", p)
    write(folder / "before.json", motion, False)
    write(folder / "after.json", out, False)
    dance = _Dance(motion)
    rows = dance.windows(brief)
    choices = {
        "before": None,
        "uniform": _choose(dance, rows, *size, dynamic=False),
        "coarse": _choose(dance, rows, *size, adjust_tilt=False),
        "after": p["shots"],
    }
    result = {name: observe(dance, shots, size) for name, shots in choices.items()}
    result.update(
        seconds=round(seconds, 4), frames=dance.n, plan_id=motion["plan_id"], size=size, brief=brief
    )
    write(folder / "measurement.json", result)
    return result


def render(folder, model, blender, scene):
    vertical = scene == "vertical"
    if vertical:
        frames = [29, 42, 60, 104, 107, 120, 121, 175, 180, 184, 199, 201, 218, 222]
    elif scene == "reply":
        frames = [
            54,
            56,
            59,
            61,
            242,
            244,
            246,
            282,
            285,
            288,
            291,
            319,
            323,
            327,
            356,
            405,
            408,
            457,
            460,
            464,
            504,
            529,
            530,
            532,
        ]
    elif scene == "turn":
        frames = [
            29,
            39,
            44,
            52,
            60,
            74,
            102,
            107,
            116,
            119,
            120,
            121,
            126,
            140,
            156,
            170,
            174,
            177,
            181,
            193,
            199,
            200,
            201,
            202,
            212,
            215,
            218,
            221,
            230,
        ]
    else:
        frames = [19, 22, 25, 28, 29, 30, 31, 45, 50, 53, 56, 61, 80, 83, 86, 91]
    for version in ("after",) if vertical else ("before", "after"):
        movie = scene == "turn" and model.name == MODELS["athlete"]
        ext = ".mp4" if movie else ".png"
        render_preview(
            folder / (version + ".json"),
            folder / (version + ext),
            model=model,
            views=("mv",),
            frames=None if movie else frames,
            width=324 if vertical else 576,
            height=576 if vertical else 324,
            sheet_cols=7 if vertical else 4,
            engine="quick",
            cache=folder / (version + ".cache"),
            blender=blender,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", type=Path, help="担当者は公開モデル 3 体を置いたフォルダーを指定してください。"
    )
    parser.add_argument("out", type=Path, help="担当者は結果を保存する新規フォルダーを指定してください。")
    parser.add_argument("--blender", help="担当者は必要に応じて Blender の実行ファイルを指定できます。")
    parser.add_argument(
        "--render", action="store_true", help="処理は turn と前方キックの比較映像や画像も生成します。"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    results = {}
    jobs = []
    for name, filename in MODELS.items():
        model = args.models / filename
        rig = inspect_rig(model, calibrate_soles=True, blender=args.blender)
        write(args.out / (name + ".rig.json"), rig)
        turn = generate_motion(example("turn"), rig)
        tests = [
            ("turn", turn, (1280, 720), {}),
            ("vertical", turn, (720, 1280), {}),
            ("forward", generate_motion(kicks(), rig), (1280, 720), {"focus": "feet", "pace": "flow"}),
        ]
        if name == "athlete":
            tests.append(("reply", generate_motion(example("reply"), rig), (1280, 720), {}))
        for key, motion, size, brief in tests:
            job = f"{name}-{key}"
            print(job, flush=True)
            folder = args.out / job
            results[job] = measure(motion, folder, size, brief)
            if key != "vertical" or name != "infinity":
                jobs.append((folder, model, args.blender, key))
    write(args.out / "results.json", results)
    if args.render:
        for job in jobs:
            print(job[0].name, flush=True)
            render(*job)


if __name__ == "__main__":
    main()
