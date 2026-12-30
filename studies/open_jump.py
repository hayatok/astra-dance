"""実験担当者は靴の間隔が変わるときの膝、腰、肘の時刻を比較します。"""

import argparse
import json
from pathlib import Path

import numpy as np

WINDOW = {"range": [13.12, 22.1], "track": [[13.12, 0.5], [22.1, 0.5]], "window": [0.224, 0.224, 0.0, 1.0]}


def extract(cache, source, models):
    if __package__:
        from .pose.extract import infer, video_rows
    else:
        from pose.extract import infer, video_rows

    cache.mkdir(exist_ok=False, parents=True)
    frames = list(video_rows(source, WINDOW))
    for name in ["lite", "full"]:
        for reverse in (False, True):
            suffix = "_reverse" if reverse else ""
            infer(
                frames[::-1] if reverse else frames,
                models / f"{name}.task",
                cache / (name + suffix + ".npz"),
                reverse=reverse,
            )


# 調査者は元の映像で再登場する区間を見つけ、足が開くか閉じる前後の時刻を秒で指定しました。
INTERVALS = ((54.04, 54.57), (54.77, 55.23), (55.31, 55.78), (59.04, 59.57), (59.77, 60.23), (60.31, 60.78))


def midpoint(t, x, lo, hi):
    left, right = np.median(x[t <= lo + 0.075]), np.median(x[t >= hi - 0.075])
    if abs(right - left) < 12:
        return None
    trip = (x - left) / (right - left)
    k = np.flatnonzero((trip[1:] >= 0.5) & (trip[:-1] < 0.5))
    if not len(k):
        return None
    i = k[0]
    return float(t[i] + (0.5 - trip[i]) * (t[i + 1] - t[i]) / (trip[i + 1] - trip[i]))


def observed(t, fold, elbows, wrists, hip, lo, hi):
    mask = (t >= lo) & (t <= hi)
    times = t[mask]

    def half(x):
        return midpoint(times, x[mask], lo, hi)

    foot = half(fold)
    if foot is None:
        raise ValueError("調査者は両足首の間隔が変わる区間を確認してください。")
    result = {"window_s": [lo, hi], "feet_half_s": round(foot, 4)}
    for key, x in (("elbow", elbows), ("wrist", wrists), ("hip", hip)):
        stamp = half(x)
        result[key + "_minus_feet_ms"] = round((stamp - foot) * 1000, 2) if stamp else None
    return result


def measure(file):
    data = np.load(file)
    t = data["seconds"] + 39.0
    p = data["xyvp"]
    anchors = p[:, [11, 12, 13, 14, 15, 16, 23, 24, 27, 28]]
    shoulders = p[:, 11:13, 1].mean(axis=1)
    arm = shoulders - p[:, 13:15, 1].mean(axis=1)
    wrists = shoulders - p[:, 15:17, 1].mean(axis=1)
    high = -p[:, 23:25, 1].mean(axis=1)
    spread = abs(p[:, 27, 0] - p[:, 28, 0])
    result = []
    for lo, hi in INTERVALS:
        sample = anchors[(t >= lo) & (t <= hi)]
        if not np.isfinite(sample).all() or np.min(sample[:, :, 3]) < 0.5:
            result.append({"window_s": [lo, hi], "valid": False})
            continue
        row = observed(t, spread, arm, wrists, high, lo, hi)
        row["visibility_p05"] = round(float(np.percentile(sample[:, :, 2], 5)), 4)
        row["min_visibility"] = round(float(np.min(sample[:, :, 2])), 4)
        row["samples"] = len(sample)
        result.append(row)
    return result


def report(cache):
    return {k: measure(cache / (k + ".npz")) for k in ("lite", "lite_reverse", "full", "full_reverse")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="担当者は作業用の座標ファイルの格納先を指定してください。")
    parser.add_argument(
        "--source", type=Path, help="担当者は原映像の 39 秒から始まる切り抜きを用意してください。"
    )
    parser.add_argument(
        "--models", type=Path, help="担当者は lite.task と full.task がある場所を指定してください。"
    )
    args = parser.parse_args()
    if args.source:
        if not args.models:
            parser.error("担当者は --models にモデルの格納場所を指定してください。")
        extract(args.cache, args.source, args.models)
    print(json.dumps(report(args.cache), indent=2))
