"""調査者は二つの定点映像で、靴の見え方と旋回後の体軸の変化を比較します。"""

import argparse
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from . import silhouette as shape
    from .propulsion import bounds, clip, first, interval, tidy
else:
    import silhouette as shape
    from propulsion import bounds, clip, first, interval, tidy

# 調査者は各窓の両端と、輪郭を比較する代表時刻を抜粋内の秒で指定します。
WINDOWS = {"M1": (22.72, 25.43), "AK": (14.82, 16.32), "AS": (7.30, 9.62), "A": (12.75, 15.45)}
PHASES = {
    "front": ("M1", [(23.18, 23.25, 23.21), (23.357, 23.425, 23.390), (23.56, 23.64, 23.61)]),
    "side": ("M1", [(24.64, 24.71, 24.675), (24.85, 24.93, 24.892), (25.105, 25.20, 25.142)]),
    "low": (
        "AK",
        [(15.20, 15.30, 15.25), (15.40, 15.49, 15.45), (15.58, 15.69, 15.616), (15.81, 15.91, 15.88)],
    ),
    "turn1": ("AS", [(8.0, 8.11, 8.075), (8.33, 8.42, 8.375), (8.80, 8.89, 8.842), (9.0, 9.14, 9.075)]),
    "turn2": (
        "A",
        [(13.98, 14.08, 14.014), (14.38, 14.45, 14.414), (14.68, 14.79, 14.748), (14.91, 15.05, 14.981)],
    ),
}


def segment(key):
    block = dict(shape.description("M1" if key == "M1" else "A"), range=WINDOWS[key])
    if key == "AS":
        block.update(track=[[t, 0.5] for t in WINDOWS[key]], window=[0.5, 0.5, 0.0, 1.0])
    return block


def check_inputs(args):
    known = json.loads((shape.DOCS / "steps.json").read_text(encoding="utf-8"))["sources"]
    prior = json.loads((args.normal / "inputs.json").read_text(encoding="utf-8"))
    src = segment("M1")["source"]
    if prior["video"].get(src) != known["video"][src]:
        raise ValueError("調査者は先行調査と同じ M1 の映像から求めた結果を指定してください。")
    shape.checked(args.videos / src, known["video"][src]["sha256"])
    shape.checked(args.videos / segment("A")["source"], shape.EXTRA["A"][-1])
    for k in shape.MODELS:
        if prior["models"].get(k) != known["models"][k]:
            raise ValueError("調査者は先行調査と同じ姿勢推定器の出力を指定してください。")
        shape.checked(args.models / (k + ".task"), known["models"][k])


def pose(args, key, work):
    block = segment(key)
    rows = list(shape.video_rows(args.videos / block["source"], block))
    records = []
    for mode in ("forward", "reverse"):
        for model in shape.MODELS:
            if key == "M1" and mode == "forward":
                name = args.normal / f"M1.{model}.npz"
            else:
                name = work / f"{key}_{mode}.{model}.npz"
                reverse = mode == "reverse"
                shape.infer(
                    rows[::-1] if reverse else rows, args.models / (model + ".task"), name, reverse=reverse
                )
            with np.load(name, allow_pickle=False) as data:
                t = data["seconds"]
                a, b = WINDOWS[key]
                ix = (t >= a) & (t < b)
                records.append((t[ix], data["xyvp"][ix]))
    t = np.asarray([row[0] for row in rows])
    if not all(np.array_equal(t, times) for times, _ in records):
        raise ValueError("調査者は正順と逆順で同じ表示時刻のフレームを使ってください。")
    p = np.stack([v for _, v in records])
    return t, p, shape.torso_length(p[:2])


def reliable(q, indices, h):
    xy = q[:, :, indices, :2]
    delta = max(np.median(shape.norm(xy[r] - xy[s]), axis=0).max() for r, s in combinations(range(4), 2))
    score = np.median(q[:, :, indices, 2:].min(axis=(2, 3)), axis=1).min()
    return score > 0.6 and delta <= 0.20 * h and np.isfinite(xy).all()


def summary(t, p, h, start, stop, key):
    ix = interval(t, start, stop)
    q = p[:, ix]
    turn = key in ("A", "AS")
    xy = q[..., :2] / h
    shoulder = xy[:, :, 11:13].mean(axis=2)
    hip = xy[:, :, 23:25].mean(axis=2)
    axis = shoulder - hip
    result = {"local_s": [start, stop], "n": len(ix)}

    def spread(values):
        return bounds(np.median(values, axis=1))

    if reliable(q, [11, 12, 23, 24], h):
        result["tilt_deg"] = spread(np.degrees(np.arctan2(axis[..., 0], -axis[..., 1])))
        result["shoulders_h"] = spread(abs(xy[:, :, 11, 0] - xy[:, :, 12, 0]))
    if not turn and reliable(q, [27, 28], h):
        d = xy[:, :, 27] - xy[:, :, 28]
        result["ankles_h"] = spread(abs(d[..., 0]))
        result["ankle_gap_y_h"] = spread(abs(d[..., 1]))
    if not turn and reliable(q, [25, 26], h):
        result["knees_h"] = spread(abs(xy[:, :, 25, 0] - xy[:, :, 26, 0]))
    # 調査者は靴が高くなる側を目視で選びました。処理は準備から戻りまで同じ脚を調べます。
    side = 0 if key == "M1" else 1
    indices = [23 + side, 25 + side, 27 + side]
    if not turn and reliable(q, indices, h):
        hip_point, knee, ankle = (xy[:, :, j] for j in indices)
        thigh = hip_point - knee
        shin = ankle - knee
        lengths = shape.norm(thigh) * shape.norm(shin)
        if np.all(lengths > 0):
            cosine = np.sum(thigh * shin, axis=2) / lengths
            result["projected_leg"] = {
                "thigh_h": spread(shape.norm(thigh)),
                "shin_h": spread(shape.norm(shin)),
                "knee_interior_deg": spread(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
            }
    return result


def measure(args, data, key, refs, tracker):
    t, p, h = data
    ixs = [int(np.argmin(abs(t - target))) for _, _, target in refs]
    stack = {i + j for i in ixs for j in (-1, 0, 1)}
    block = segment(key)
    # 処理は姿勢推定時の切り抜きが腕を欠落させる可能性を考慮し、画像全体から輪郭を求めます。
    block.update(track=[[s, 0.5] for s in WINDOWS[key]], window=[0.5, 0.5, 0.0, 1.0])
    masks = shape.silhouettes(args.videos / block["source"], block, t, stack, h, tracker)
    results = []
    for i, (start, stop, _) in zip(ixs, refs, strict=True):
        row = summary(t, p, h, start, stop, key)
        row["frame_s"] = float(t[i])
        outline = shape.image_summary(masks, i, 1, None)
        if outline["usable"] and not any(v["border"] for j in (i - 1, i, i + 1) for v in masks[j]):
            row["outline"] = {k: outline["ranges"][k] for k in ("width", "height", "empty_fraction")}
        else:
            row["outline"] = None
        results.append(row)
    return results


def face(data, times, profile, eyes):
    t, p, h = data

    # 調査者が画像から読んだ範囲を、処理は姿勢推定器のしきい値通過時刻と別々に記録します。
    def nearest(observed):
        return [float(t[np.argmin(abs(t - s))]) for s in observed]

    def crossing(i, j, levels):
        series = (p[:, :, i, 0] - p[:, :, j, 0]) / h
        return bounds(np.stack([first(t, series, *times, level) for level in levels]))

    return {
        "visual_profile_s": nearest(profile),
        "visual_both_eyes_s": nearest(eyes),
        "shoulders_030_to_040_s": crossing(11, 12, [0.30, 0.35, 0.40]),
        "shoulders_050_to_055_s": crossing(11, 12, [0.50, 0.55]),
        "eyes_009_s": crossing(2, 5, [0.09]),
    }


def component(mask):
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    return stats[1 + np.argmax(stats[1:, 4])] if count > 1 else np.zeros(5, dtype=int)


def front_shoe(videos):
    rows = []
    for t, frame in clip(videos, "M1", 23.304, 23.515):
        b, g, r = cv2.split(frame[1429:1648, 552:710].astype(np.int16))
        values = []
        for level in (35, 37, 40):
            mask = (r - b > level) & (r - g > 9) & (r < 226) & (r > 118)
            clean = cv2.morphologyEx(
                mask.astype("uint8"), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            values.append(component(clean)[4])
        rows.append((t, *values))
    t, *areas = np.asarray(rows).T
    areas = np.asarray(areas)
    spans = []
    for y in areas:
        keep = np.flatnonzero(y >= 0.5 * y.max())
        if not len(keep) or keep[0] == 0 or keep[-1] == len(t) - 1 or np.ptp(keep) + 1 != len(keep):
            raise ValueError("調査者は靴底の色が連続して見える区間を再確認してください。")
        spans.append([t[keep[0] - 1], t[keep[0]], t[keep[-1]], t[keep[-1] + 1]])
    a, b, c, d = np.asarray(spans).T
    return {
        "peak_area_px2": bounds(areas.max(axis=1)),
        "peak_local_s": bounds(t[areas.argmax(axis=1)]),
        "half_peak_entry_s": [float(a.min()), float(b.max())],
        "half_peak_exit_s": [float(c.min()), float(d.max())],
        "duration_s": [float((c - b).min()), float((d - a).max())],
    }


def low_shoe(videos, h):
    rows = []
    for t, frame in clip(videos, "A", 15.474, 15.912):
        gray = cv2.cvtColor(frame[624:708, 394:598], cv2.COLOR_BGR2GRAY)
        records = [component(gray < level) for level in (130, 145, 160)]
        rows.append((t, *[r[1] + r[3] for r in records]))
    t, *bottoms = np.asarray(rows).T
    y = np.asarray(bottoms)
    peaks = np.where(y == y.min(axis=1, keepdims=True))[1]
    rest = np.median(y[:, -3:], axis=1)
    distance = rest - y.min(axis=1)
    return {
        "highest_local_s": bounds(t[peaks]),
        "return_window_s": bounds(t[-3:]),
        "down_px": bounds(distance),
        "down_h": bounds(distance / h),
        "duration_to_window_s": bounds(t[-3] - t[peaks]),
    }


def analyze(args, data):
    with shape.detector(args.models / "full.task") as tracker:
        phases = {name: measure(args, data[key], key, refs, tracker) for name, (key, refs) in PHASES.items()}
    return tidy(
        {
            "sources": {
                k: {
                    "video": segment(k)["source"],
                    "offset": segment(k)["offset"],
                    "local_s": list(WINDOWS[k]),
                    "frames": len(t),
                    "torso_px": h,
                }
                for k, (t, _, h) in data.items()
            },
            "pose": phases,
            "front_shoe": front_shoe(args.videos),
            "low_shoe": low_shoe(args.videos, data["AK"][2]),
            "turn1": face(data["AS"], (8.69, 9.14), (8.709, 8.742), (8.809, 8.876)),
            "turn2": face(data["A"], (14.56, 14.99), (14.581, 14.615), (14.648, 14.715)),
        }
    )


def main():
    parser = argparse.ArgumentParser(
        description="調査者は既存の定点映像で靴の見え方と旋回時の姿勢を比較します。"
    )
    parser.add_argument(
        "videos", type=Path, help="調査者は映像だけを含む既存のファイルがあるフォルダーを指定します。"
    )
    parser.add_argument(
        "models", type=Path, help="調査者は先行調査で使用した姿勢推定器のフォルダーを指定します。"
    )
    parser.add_argument(
        "normal", type=Path, help="調査者は M1 の正順の推定結果を保存したフォルダーを指定します。"
    )
    parser.add_argument("output", type=Path, help="調査者は集計結果の新しいファイル名を指定します。")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("調査者は既存のフォルダーに新しい出力名を指定してください。")
    cv2.setNumThreads(1)
    check_inputs(args)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        data = {k: pose(args, k, Path(folder)) for k in WINDOWS}
    result = analyze(args, data)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
