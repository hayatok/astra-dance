"""実験処理は公開モデルで腰の修正案と影響範囲を確かめ、指定時に比較用の映像を作ります。"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from astra_dance.camera import fit_camera
from astra_dance.io import fingerprint, read, write
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.production import audit_mesh, render_preview, verify_model
from astra_dance.quality import evaluate
from astra_dance.support_edit import apply_support, propose_support

if __package__:
    from .dynamic_support import MODELS, choreograph
else:
    from dynamic_support import MODELS, choreograph


def sequence(rig, kind, bpm, count, offset):
    base = choreograph(kind, bpm)
    score = make_score(bpm, count)
    score["sections"][0]["energy"] = 0.56
    intent = {
        "stance": base["stance"],
        "footwork": "still",
        "stage_radius": 4,
        "footprints": [{**row, "beat": row["beat"] + offset} for row in base["footprints"]],
    }
    return generate_motion(plan_choreography(score, intent), rig)


def preview(model, before, after, out, blender):
    camera = fit_camera([before, after], width=400, height=400, view="front")
    for tag, m in [("before", before), ("after", after)]:
        write(out / (tag + ".measured.json"), verify_model(model, m, blender=blender))
        soles = audit_mesh(
            model, m, {"track_soles": True}, frames=list(range(1, m["frames"] + 1)), blender=blender
        )
        write(out / (tag + ".soles.json"), soles)
        write(out / (tag + ".quality.json"), evaluate(m, audit=soles))
        render_preview(
            m,
            out / (tag + ".mp4"),
            model=model,
            width=400,
            height=400,
            views=("front",),
            engine="quick",
            cache=out / (tag + ".cache"),
            framing=camera,
            blender=blender,
        )


def check(m, offset, out, draw=None, limit=2):
    out.mkdir()
    original = fingerprint(m)
    begin = perf_counter()
    proposal = propose_support(m, start_beat=offset, end_beat=offset + 8, height_m=1.70, limit=limit)
    seconds = perf_counter() - begin
    write(out / "proposal.json", proposal)
    row = {
        "before": proposal["before"],
        "count": len(proposal["candidates"]),
        "trials": proposal["trials"],
        "seconds": round(seconds, 4),
        "rejected": {q["code"]: q["count"] for q in proposal["rejected"]},
    }
    if proposal["candidates"]:
        stored = read(out / "proposal.json")
        start = perf_counter()
        result = apply_support(m, stored, candidate=1)
        row["apply_seconds"] = round(perf_counter() - start, 4)
        row["selected"] = proposal["candidates"][0]
        outside = (m["beat"] < offset) | (m["beat"] > offset + 8)
        row["outside_frames"] = int(outside.sum())
        assert np.array_equal(m["root"][outside], result["root"][outside])
        for field in ("positions", "rotations", "targets", "contact"):
            for key in m[field]:
                assert np.array_equal(m[field][key][outside], result[field][key][outside])
        if draw:
            write(out / "before.json", m, False)
            write(out / "after.json", result, False)
            preview(draw[0], m, result, out, draw[1])
    assert original == fingerprint(m)
    return row


def spans_and_push(rig, out):
    # 処理は同じ前進と停止で余白の必要量を調べ、別の条件で明示した前後移動の調整を試します。
    m = sequence(rig, "brake", 120, 8, 0)
    spans = []
    for start, end in ((3.2, 3.5), (2.5, 4.5), (2, 5), (1, 5.1), (0, 6), (0, 8)):
        spans.append(propose_support(m, start_beat=start, end_beat=end, height_m=1.7, limit=2))
    write(out / "ranges.json", spans)
    results = []
    for bpm, distance in product((120, 144, 108), (0.045, -0.045)):
        plan = choreograph("brake", bpm)
        for mark in plan["body"]:
            mark["push"] = distance if 2 < mark["beat"] < 4.5 else 0.0
        m = generate_motion(plan, rig)
        options = propose_support(m, start_beat=0, end_beat=8, height_m=1.7, limit=2)
        results.append({"bpm": bpm, "push": distance, "proposal": options})
    write(out / "push.json", results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rigs", type=Path, help="担当者は dynamic_support.py の出力先を指定してください。")
    p.add_argument("out", type=Path, help="担当者は新しい出力先を指定してください。")
    p.add_argument(
        "--render", type=Path, help="担当者は映像を作る場合に公開モデルのフォルダーを指定してください。"
    )
    p.add_argument("--blender", help="担当者は必要に応じて Blender のパスを指定してください。")
    p.add_argument(
        "--more-tempos",
        action="store_true",
        help="処理は追加の 7 種類のテンポだけを使い、各条件で 1 件まで提案を求めます。",
    )
    args = p.parse_args()
    args.out.mkdir(parents=True)
    if not args.more_tempos:
        spans_and_push(read(args.rigs / "athlete.rig.json"), args.out)
    stats = {}
    settings = (("reversal", 120), ("brake", 168), ("reversal", 168), ("brake", 120))
    if args.more_tempos:
        settings = tuple(product(("reversal", "brake"), (84, 96, 108, 132, 144, 156, 180)))
    for name, filename in MODELS.items():
        rig = read(args.rigs / (name + ".rig.json"))
        for kind, bpm in settings:
            label = f"{name}-{kind}-{bpm}"
            print(label, flush=True)
            draw = None
            if args.render and label in (
                "skater-reversal-120",
                "athlete-reversal-168",
                "infinity-reversal-108",
            ):
                draw = (args.render / filename, args.blender)
            stats[label] = check(
                sequence(rig, kind, bpm, 8, 0), 0, args.out / label, draw, limit=1 if args.more_tempos else 2
            )
        if name == "skater" and not args.more_tempos:
            print("skater-360", flush=True)
            stats["skater-360"] = check(
                sequence(rig, "reversal", 120, 360, 176), 176, args.out / "skater-360"
            )
    write(args.out / "cases.json", stats)


if __name__ == "__main__":
    main()
