"""試写処理は同じ拍時刻表の複数案を全曲で生成し、同じ区間の動画と採用理由の記入欄を保存します。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .camera import fit_camera
from .io import available, fingerprint, write
from .motion import generate_motion
from .plan import validate_plan
from .production import _dimensions, _views, render_preview
from .review_page import write_review
from .video import combine_videos


def scene_windows(design, end):
    """試写処理は各場面の入りと抜けを含め、連続する動作を途中で切らずに見せます。"""
    rows = []
    for item in design["scenes"]:
        a, b = item["beats"]
        if not 0 <= a < b <= end:
            raise ValueError(f"担当者は試写する場面を 0 拍から {end} 拍の範囲に指定してください。")
        lo, hi = max(0, a - 0.5), min(end, b + 0.5)
        if rows and lo <= rows[-1][1]:
            rows[-1][1] = max(rows[-1][1], hi)
        else:
            rows.append([lo, hi])
    return rows


def _window(plans, beats, fps):
    if not isinstance(plans, dict) or not 2 <= len(plans) <= 3:
        raise ValueError("担当者は同じ曲の計画を、案の名前をキーにして 2 案または 3 案指定してください。")
    score = None
    for name, plan in plans.items():
        if not isinstance(name, str) or not name.strip() or any(ord(c) < 32 for c in name):
            raise ValueError("担当者は各案に、空白以外の文字を含む一行の名前を付けてください。")
        validate_plan(plan)
        current = plan["score"]
        if score is None:
            score = current
        elif current["times"] != score["times"] or current["meter"] != score["meter"]:
            raise ValueError(
                f"案 {name} の拍時刻か拍子が異なります。担当者は全案で同じ拍時刻表を使ってください。"
            )

    if type(fps) is not int or not 12 <= fps <= 120:
        raise ValueError("担当者は fps に 12 から 120 の整数を指定してください。")
    times = score["times"]
    if (
        not isinstance(beats, (list, tuple))
        or len(beats) != 2
        or any(type(b) not in (int, float) or not math.isfinite(b) for b in beats)
        or not 0 <= beats[0] < beats[1] <= len(times) - 1
    ):
        raise ValueError(
            f"担当者は 0 拍から {len(times) - 1} 拍までの範囲で開始拍と終了拍を昇順で指定してください。"
        )

    # 開始拍が音源の先頭と異なる場合にも、処理は音源上の時刻を使って最初の画像と音をそろえます。
    clock = np.arange(len(times))
    requested = np.interp(beats, clock, times)
    start, stop = (math.ceil(t * fps - 1e-8) for t in requested)
    if start == stop:
        raise ValueError("指定した区間には画像がありません。担当者は試写の拍の範囲を広げてください。")
    return {
        "beats": list(beats),
        "requested_seconds": requested.tolist(),
        "seconds": [start / fps, stop / fps],
        "frames": [start + 1, stop],
        "fps": fps,
        "sampled_beats": np.interp([start / fps, (stop - 1) / fps], times, clock).tolist(),
    }


def _watch_points(plan, windows, rate, slow):
    """処理は指定した動作の拍を、連結後の等速と半速の試写で見直せる時刻に対応させます。"""
    return [
        point for i, window in enumerate(windows, 1) for point in _window_points(plan, i, window, rate, slow)
    ]


def _window_points(plan, i, window, rate, slow):
    from .accents import _seconds

    points = []
    times = plan["score"]["times"]
    left, right = window["beats"]
    first, last = window["frames"]
    offset = window["preview_start_s"]

    def mark(beat, kind, **details):
        if left <= beat < right:
            frame = min(last, max(first, round(rate * _seconds(times, beat)) + 1))
            t = offset + (frame - first) / rate
            row = dict(window=i, beat=beat, frame=frame, preview_s=round(t, 5), kind=kind, **details)
            if slow:
                row["slow_s"] = round(t * 2, 5)
            points.append(row)

    for event in plan["hands"]:
        if event.get("motif") in ("cue", "hit"):
            mark(event["beat"], event["motif"])
    for jump in plan.get("jumps", []):
        mark(jump["beat"], "jump")
    for spin in plan.get("spins", []):
        mark(spin["beat"], "spin")
    for wave in plan.get("arm_waves", []):
        mark(wave["start"], "wave", side=wave["side"], end=wave["end"])
    for accent in plan.get("body_accents", []):
        mark(accent["beat"], accent["part"], side=accent["side"])
    for scene in plan.get("composition", {}).get("scenes", []):
        theme = scene.get("theme")
        if theme and theme["source"] != "blocked":
            mark(theme["beat"], "theme", source=theme["source"], take=scene["take"], purpose=scene["purpose"])
        for item in scene.get("lifts", []):
            if item["status"] == "placed":
                mark(item["peak"], item["kind"], side=item["side"], landing=item["landing"])
    return sorted(points, key=lambda v: v["beat"])


def _performance_notes(root, take, motion, windows):
    """試写処理は採否を決めずに、画面で見える振り付けの意図と再生位置を記録します。"""
    from .quality import evaluate

    work = motion["plan"].get("composition", {})
    scenes = [
        {k: scene[k] for k in ("beats", "purpose", "take", "layers", "hit") if k in scene}
        for scene in work.get("scenes", [])
        if any(a < scene["beats"][1] and scene["beats"][0] < b for a, b in (w["beats"] for w in windows))
    ]
    report = evaluate(motion)
    output = str(Path(take["motion"]).with_name("report.json").as_posix())
    write(root / output, report)
    markers = []
    for i, window in enumerate(windows, 1):
        first, last = window["frames"]
        for issue in report["issues"]:
            a, b = issue["frames"]
            if first > b or a > last:
                continue
            # 指摘の最大値が画面外にあるときは、区間内でそこに最も近いフレームを示します。
            target = min(last, max(first, issue.get("peak_frame") or a))
            markers.append(
                {
                    "window": i,
                    "frame": target,
                    "code": issue["code"],
                    "part": issue["part"],
                    "level": issue["level"],
                    "preview_s": round(window["preview_start_s"] + (target - first) / window["fps"], 5),
                    "frames": [a, b],
                    "suggestion": issue["suggestion"],
                }
            )
    take.update(
        report=output,
        selection=report["selection"]["status"],
        checks=markers,
        idea=work.get("idea", ""),
        aim=work.get("aim", ""),
        scenes=scenes,
    )


def rehearse(
    plans,
    rig,
    directory,
    *,
    beats,
    model=None,
    audio=None,
    width=512,
    height=640,
    blender=None,
    settings=None,
    view="front",
    engine="quick",
    slow=False,
    preserved=None,
):
    """担当者は終了拍を含まない絶対拍の区間を指定します。処理は案を入力順に並べ、採否を担当者に委ねます。"""
    from .composition import pending_changes

    options = {} if settings is None else dict(settings)
    ranges = (
        beats
        if isinstance(beats, (tuple, list)) and beats and isinstance(beats[0], (list, tuple))
        else [beats]
    )
    windows = [_window(plans, pair, options.get("fps", 30)) for pair in ranges]
    offset = 0
    last = 0
    for info in windows:
        a, b = info["frames"]
        if a <= last:
            raise ValueError(
                "担当者は試写の拍区間を互いに重ならないように、曲の先頭に近い順で指定してください。"
            )
        last = b
        info["preview_start_s"] = round(offset / info["fps"], 6)
        offset += b - a + 1
    timing = (
        windows[0].copy()
        if len(windows) == 1
        else {"beats": ranges, "frames": [row["frames"] for row in windows], "fps": windows[0]["fps"]}
    )
    timing["windows"] = windows
    _dimensions(width, height)
    _views([view], model is None)
    for source in (model, audio):
        if source is not None and not Path(source).is_file():
            raise ValueError(
                f"試写処理は {source} を読めません。担当者はモデルと音源のファイル名を確認してください。"
            )
    root = available(directory)
    root.mkdir()
    takes = [
        {
            "name": name,
            "plan_id": fingerprint(plan),
            "plan": f"{i:02}/plan.json",
            "motion": f"{i:02}/motion.json",
            "preview": f"{i:02}/preview.mp4",
            "notes": "",
            "watch": _watch_points(plan, windows, timing["fps"], slow),
            "skipped": pending_changes(plan),
            "preserved": (preserved or {}).get(name, []),
        }
        for i, (name, plan) in enumerate(plans.items(), 1)
    ]

    def motions():
        # 生成器は試写の前後にある踏み替えを反映するため、計画を途中で切らずに全曲を処理します。
        for take in takes:
            plan = plans[take["name"]]
            motion = generate_motion(plan, rig, **options)
            _performance_notes(root, take, motion, windows)
            write(root / take["plan"], plan)
            write(root / take["motion"], motion, pretty=False)
            # 処理は試写区間内で骨格が同一の案に気づけるようにし、表示名だけが異なる案の見比べを避けます。
            for i, window in enumerate(windows, 1):
                a, b = window["frames"]
                key = i, fingerprint({joint: rows[a - 1 : b] for joint, rows in motion["positions"].items()})
                if key in poses:
                    warnings.append(
                        f"第 {i} 区間で案 {poses[key]} と {take['name']} の関節位置が一致します。"
                        "担当者は比較する区間と、場面ごとの take、hands、body、feet を確認してください。"
                    )
                else:
                    poses[key] = take["name"]
            yield motion

    framing = None
    warnings = []
    poses = {}
    if model is None or view in ("source", "mv"):
        sources = motions()
    else:
        # 処理は全案を同時にメモリーに残さず、各案の関節位置から共通の画角を決めます。
        framing = fit_camera(motions(), width, height, view=view)
        sources = (root / take["motion"] for take in takes)

    for take, source in zip(takes, sources, strict=True):
        result = render_preview(
            source,
            root / take["preview"],
            model=model,
            segments=[row["frames"] for row in windows],
            views=[view],
            width=width,
            height=height,
            audio=audio,
            engine=engine,
            blender=blender,
            framing=framing,
        )
        warnings.extend(result.get("warnings", []))

    videos = [root / take["preview"] for take in takes]
    # 合成処理は元の曲から同じ区間を切り出した最初の試写を音源に使い、他の案の音を重ねません。
    labels = list(plans)
    files = {"comparison": "comparison.mp4"}
    if slow:
        files["slow"] = "slow.mp4"
    for kind, filename in files.items():
        combine_videos(
            videos,
            root / filename,
            labels=labels,
            speed=0.5 if kind == "slow" else 1.0,
            audio=videos[0] if audio is not None else None,
        )

    manifest = dict(
        schema="astra.rehearsal/1",
        **timing,
        **files,
        takes=takes,
        settings=options,
        rig_id=fingerprint(rig),
        decision={"chosen": None, "keep": "", "change": "", "reason": ""},
        view=view,
        framing=framing,
        width=width,
        height=height,
        engine=engine if model is not None else "diagram",
        audio=audio is not None,
        warnings=list(dict.fromkeys(warnings)),
    )
    page = write_review(root, manifest, score=next(iter(plans.values()))["score"])
    path = write(root / "manifest.json", manifest)
    return dict(
        directory=str(root),
        manifest=str(path),
        review=str(page),
        takes=labels,
        skipped={t["name"]: len(t["skipped"]) for t in takes},
        selection={t["name"]: t["selection"] for t in takes},
        warnings=manifest["warnings"],
        beats=timing["beats"],
        frames=timing["frames"],
        **{k: str(root / name) for k, name in files.items()},
    )
