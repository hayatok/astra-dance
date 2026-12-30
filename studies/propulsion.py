"""調査者は定点の実演映像で、足、骨盤、肩、顔が動く時刻の範囲を比較します。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

if __package__:
    from .silhouette import DOCS, EXTRA, MODELS, checked, description, infer, video_rows
else:
    from silhouette import DOCS, EXTRA, MODELS, checked, description, infer, video_rows

# 調査者は正順の推定を先行調査から再利用し、時間のずれを調べるために逆順の推定も使います。
WINDOWS = {
    "I2": (60.12, 62.70),
    "I3": (115.80, 118.40),
    "I4": (157.10, 158.10),
    "A": (12.75, 15.45),
    "M1": (20.30, 22.20),
}


def interval(t, a, b):
    return np.flatnonzero((t >= a - 1.0e-6) & (t <= b + 1.0e-6))


def bounds(v):
    return [float(np.min(v)), float(np.max(v))]


def clip(videos, key, a, b):
    source = videos / description(key)["source"]
    with av.open(str(source)) as container:
        if container.streams.audio or len(container.streams.video) != 1:
            raise ValueError("調査者は映像だけを含む既存のファイルを指定してください。")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        container.seek(int(a / stream.time_base), stream=stream)
        for frame in container.decode(video=0):
            if frame.time > b + 1.0e-6:
                break
            if frame.time >= a - 1.0e-6:
                yield frame.time, frame.to_ndarray(format="bgr24")


def verify(args):
    known = json.loads((DOCS / "steps.json").read_text(encoding="utf-8"))["sources"]
    for model in MODELS:
        checked(args.models / f"{model}.task", known["models"][model])
    for name in {description(k)["source"] for k in WINDOWS if k != "A"}:
        checked(args.videos / name, known["video"][name]["sha256"])
    checked(args.videos / EXTRA["A"][0], EXTRA["A"][-1])
    for folder in [args.normal, *args.controls]:
        record = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
        for name in MODELS:
            if record["models"].get(name) != known["models"][name]:
                raise ValueError("調査者は先行調査と同じ推定器を使った結果を指定してください。")
        keys = ("I2", "I3", "I4", "M1") if folder == args.normal else ("I3",)
        for key in keys:
            name = description(key)["source"]
            if record["video"].get(name) != known["video"][name]:
                raise ValueError("調査者は先行調査と同じ映像から求めた結果を指定してください。")


def pose(args, key, work):
    segment = dict(description(key), range=WINDOWS[key])
    rows = None
    records = []
    for reverse in (False,) if key == "M1" else (False, True):
        prefix = key + ("_reverse" if reverse else "")
        folders = args.controls if reverse else [args.normal]
        for model in MODELS:
            name = f"{prefix}.{model}.npz"
            path = next((d / name for d in folders if (d / name).is_file()), None)
            if key == "A" or (key == "I2" and reverse):
                path = work / name
                if rows is None:
                    rows = list(video_rows(args.videos / segment["source"], segment))
                infer(rows[::-1] if reverse else rows, args.models / f"{model}.task", path, reverse=reverse)
            if path is None:
                raise ValueError(f"調査者は先行調査の {name} を含むフォルダーを指定してください。")
            with np.load(path, allow_pickle=False) as data:
                t = data["seconds"]
                ix = np.flatnonzero((t >= segment["range"][0]) & (t < segment["range"][1]))
                records.append((t[ix], data["xyvp"][ix]))
    t = records[0][0]
    if not all(np.array_equal(t, times) for times, _ in records):
        raise ValueError("調査者は正順と逆順で同じフレームを使ってください。")
    p = np.stack([v for _, v in records])
    valid = p[:2, :, [11, 12, 23, 24], 2:].min(axis=(2, 3)) > 0.60
    torso = p[:2, :, 11:13, :2].mean(axis=2) - p[:2, :, 23:25, :2].mean(axis=2)
    h = float(np.median(np.linalg.norm(torso, axis=-1)[valid]))
    return t, p, h


def first(t, y, a, b, threshold, up=True):
    ix = interval(t, a, b)
    hit = (y[:, ix] >= threshold) if up else (y[:, ix] <= threshold)
    if not hit.any(axis=1).all():
        raise ValueError("調査者はしきい値を通過しなかった時刻と入力条件を確認してください。")
    return t[ix[hit.argmax(axis=1)]]


def line(p, i, j):
    x, y = np.moveaxis(p[:, :, i, :2] - p[:, :, j, :2], -1, 0)
    return np.degrees(np.arctan2(y * np.sign(x), abs(x)))


def fragments(data, periods):
    t, p, h = data
    ref = interval(t, *periods[0])
    result = []
    for window in periods:
        ix = interval(t, *window)
        part = {"local_s": list(window)}
        for name, i, j in [("hip", 23, 24), ("shoulder", 11, 12), ("eye", 2, 5)]:
            z = p[:, :, [i, j], 1].mean(axis=2)
            dz = np.median(z[:, ix], axis=1) - np.median(z[:, ref], axis=1)
            width = np.median(abs(p[:, ix, i, 0] - p[:, ix, j, 0]), axis=1) / h
            score = np.median(p[:, ix][:, :, [i, j], 2:].min(axis=(2, 3)), axis=1)
            angle = np.median(line(p, i, j)[:, ix], axis=1)
            usable = score.min() > 0.60 and width.min() >= {"shoulder": 0.20, "hip": 0.15, "eye": 0.09}[name]
            part[name] = {
                "tilt_deg": bounds(angle) if usable and np.ptp(angle) <= 12 else None,
                "down_h": bounds(dz / h) if score.min() > 0.60 else None,
                "min_score": float(score.min()),
            }
        result.append(part)
    return result


def extrema(t, series, window, minimum):
    ix = interval(t, *window)
    j = np.argmin(series[:, ix] if minimum else -series[:, ix], axis=1)
    index = ix[j]
    return t[index], series[np.arange(len(series)), index]


def landing(t, series, start, h):
    # 処理はつま先と影が重なる前後の3枚を基準とし、それぞれ0.15秒後との差を調べます。
    ix = interval(t, start - 1 / 60, start + 1 / 60)
    end = np.array([np.argmin(abs(t - (t[i] + 0.15))) for i in ix])
    return bounds((series[:, end] - series[:, ix]) / h)


def hop_pose(data, low, high, lift, touch):
    t, p, h = data
    hips = p[:, :, 23:25, 1].mean(axis=2)
    shoulders = p[:, :, 11:13, 1].mean(axis=2)
    ankles = p[:, :, 27:29, 1].min(axis=2)
    out = {}
    for sigma in [0, 1, 2]:

        def smooth(y, sigma=sigma):
            return gaussian_filter1d(y, sigma, axis=1) if sigma else y

        bottom, a = extrema(t, smooth(hips), low, False)
        top, b = extrema(t, smooth(hips), high, True)
        upper, _ = extrema(t, smooth(shoulders), high, True)
        swing, _ = extrema(t, smooth(ankles), lift, True)
        ix = interval(t, *lift)
        ankle_error = float(np.ptp(ankles[:, ix], axis=0).max() / h)
        ankle_score = float(p[:, ix, 27:29, 2:].min())
        out[str(sigma)] = {
            "low_s": bounds(bottom),
            "hip_top_s": bounds(top),
            "hip_rise_h": bounds((a - b) / h),
            "shoulder_top_s": bounds(upper),
            "shoulder_after_hip_s": bounds(upper - top),
            "ankle_top_s": bounds(swing) if ankle_error <= 0.20 and ankle_score > 0.60 else None,
        }
    ix = interval(t, low[0], high[1])
    return {
        "windows_s": [list(v) for v in (low, high, lift)],
        "touch_ref_s": touch,
        "hip_down_150ms_h": landing(t, hips, touch, h),
        "shoulder_down_150ms_h": landing(t, shoulders, touch, h),
        "upper_min_score": float(p[:, ix][:, :, [11, 12, 23, 24], 2:].min()),
        "hip_y_spread_h": float(np.ptp(hips[:, ix], axis=0).max() / h),
        "ankle_y_spread_h": ankle_error,
        "ankle_min_score": ankle_score,
        "sigma_frames": out,
    }


def gap(gray, region, contrast):
    # 処理は靴底と影の暗い部分の間に明るい帯が続く行数を数えます。
    x, x1, y, split, y1 = region
    v = gray[y:y1, x:x1].min(axis=1).astype(float)
    i = int(v[: split - y].argmin())
    j = int(v[split - y :].argmin()) + split - y
    selected = v[i:j] >= max(v[i], v[j]) + contrast
    edges = np.flatnonzero(np.diff(np.r_[False, selected, False])).reshape((-1, 2))
    return max((int(b - a) for a, b in edges), default=0)


def hop_image(videos, h):
    times, red, levels = [], [], []
    for tm, img in clip(videos, "I2", 60.3, 62.15):
        times.append(tm)
        b, g, r = cv2.split(img[425:695, 1318:1577].astype(np.int16))
        red.append(
            [
                np.quantile(np.where((r - g > delta) & (r - b > 30) & (r > 72))[0], q)
                for delta in (35, 45, 55)
                for q in (0.95, 0.98, 0.99)
            ]
        )
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        region = (1428, 1475, 836, 855, 866) if tm < 61 else (1450, 1490, 842, 860, 870)
        levels.append([gap(gray, region, contrast) for contrast in (10, 15, 20)])
    t = np.array(times)
    hem = np.array(red).T
    out = []
    for low, high, show, after, touch in [
        ((60.39, 60.65), (60.65, 60.95), (60.81, 60.84), (60.89, 60.96), 60 + 52 / 60),
        ((61.34, 61.57), (61.57, 61.90), (61.71, 61.84), (61.87, 61.97), 61 + 52 / 60),
    ]:
        lower, a = extrema(t, hem, low, False)
        upper, b = extrema(t, hem, high, True)
        ix = interval(t, *show)
        out.append(
            {
                "hem_low_s": bounds(lower),
                "hem_top_s": bounds(upper),
                "hem_rise_h": bounds((a - b) / h),
                "hem_down_150ms_h": landing(t, hem, touch, h),
                "gap_seen_s": bounds(t[ix]),
                "frames": len(ix),
                "gap_rows": bounds(np.array(levels)[ix]),
                "later_s": bounds(t[interval(t, *after)]),
                "later_rows": bounds(np.array(levels)[interval(t, *after)]),
            }
        )
    return out


def eye_patch(videos):
    # 調査者は先頭と末尾の画像で両目の近くにある暗い模様を選びました。
    rows = [
        (t, cv2.cvtColor(im[335:540, 434:662], cv2.COLOR_BGR2GRAY))
        for t, im in clip(videos, "I3", 117.833, 118.067)
    ]
    times = np.array([t for t, _ in rows])
    trials = []
    peak = 0.0
    for width in [9, 13, 17]:

        def step(i, j, pos, width=width):
            xy, ok, _ = cv2.calcOpticalFlowPyrLK(
                rows[i][1], rows[j][1], pos, None, winSize=(width, width), maxLevel=2
            )
            if not ok.all():
                raise ValueError("調査者は目の周囲を追跡できない画像を確認してください。")
            return xy

        for d in [-1, 0, 1]:
            for reverse in [False, True]:
                path = np.zeros((len(rows), 2, 2), np.float32)
                if reverse:
                    path[-1] = [[90, 114 - d], [105, 105 + d]]
                else:
                    path[0] = [[104, 102 - d], [118, 112 + d]]
                for i in range(len(rows) - 2, -1, -1) if reverse else range(1, len(rows)):
                    j = i + 1 if reverse else i - 1
                    path[i] = step(j, i, path[j])
                    error = np.linalg.norm(step(i, j, path[i]) - path[j], axis=1)
                    peak = max(peak, float(error.max()))
                diff = path[:, 1, 1] - path[:, 0, 1]
                trials.append(first(times, diff[None, :], times[0], times[-1], 0, False)[0])
    return {
        "local_s": bounds(times),
        "tests": len(trials),
        "horizontal_s": bounds(trials),
        "max_back_px": peak,
    }


def face_turn(data):
    t, p, h = data
    width = (p[:, :, 11, 0] - p[:, :, 12, 0]) / h
    sh = first(t, width, 117.76, 118.18, 0.35)
    eye = first(t, line(p, 2, 5), 117.86, 118.18, 0, False)
    nose = (p[:, :, 0, 0] - p[:, :, 7:9, 0].mean(axis=2)) / h
    center = first(t, nose, 117.86, 118.18, 0)
    ix = interval(t, 117.90, 118.04)
    return {
        "shoulder_s": {str(q): bounds(first(t, width, 117.76, 118.18, q)) for q in (0.30, 0.35, 0.40)},
        "eye_line_s": bounds(eye),
        "eye_after_shoulder_s": bounds(eye - sh),
        "nose_s": bounds(center),
        "nose_after_shoulder_s": bounds(center - sh),
        "min_eye_width_h": float(abs(p[:, ix, 2, 0] - p[:, ix, 5, 0]).min() / h),
        "min_score": float(p[:, ix][:, :, [0, 2, 5, 7, 8, 11, 12], 2:].min()),
    }


def turn(videos, data):
    t, p, h = data
    width = (p[:, :, 11, 0] - p[:, :, 12, 0]) / h
    leave = first(t, width, 14.04, 14.20, 0, False)
    return_time = first(t, width, 14.50, 14.78, 0)
    ix = interval(t, 14.248, 14.514)
    history = []
    for tm, img in clip(videos, "A", 13.91, 14.715):
        gray = cv2.cvtColor(img[668:710, 688:813], cv2.COLOR_BGR2GRAY)
        shapes = []
        for threshold in (40, 55, 70):
            y, x = np.where(gray < threshold)
            for depth in (6, 8, 10):
                left, right = np.quantile(x[y >= y.max() - depth], [0.05, 0.95])
                shapes.append(right - left)
        history.append((tm, shapes))
    times = np.array([tm for tm, _ in history])
    shoe = np.array([row for _, row in history]).T
    narrow, width_px = extrema(times, shoe, (14.28, 14.58), True)
    return {
        "shoulder_side_out_s": bounds(leave),
        "shoulder_side_in_s": bounds(return_time),
        "side_to_side_s": bounds(return_time - leave),
        "back_frames": len(ix),
        "wrong_order_frames": int((width[:, ix] > 0).any(axis=0).sum()),
        "back_eyes_min_score": float(p[:, ix][:, :, [2, 5], 2:].min()),
        "shoe_before_px": bounds(np.median(shoe[:, interval(times, 14.01, 14.15)], axis=1)),
        "shoe_narrow_px": bounds(width_px),
        "shoe_narrow_s": bounds(narrow),
        "shoe_after_px": bounds(np.median(shoe[:, interval(times, 14.64, 14.71)], axis=1)),
    }


def advance(videos, data):
    t, p, h = data
    times, wall, sole, other = [], [], [], []
    for tm, img in clip(videos, "M1", 20.35, 22.12):
        times.append(tm)
        blue = img[1200:1620, :100, 0].astype(float) - img[1200:1620, :100, 2]
        wall.append(int(np.flatnonzero(blue.mean(axis=1) > 42)[-1]))
        x, x1 = (648, 708) if tm < 20.72 else (586, 632)
        gray = cv2.cvtColor(img[1580:1720], cv2.COLOR_BGR2GRAY)
        for out, strip in ((sole, gray[:, x:x1]), (other, gray[:, 512:576])):
            out.append(
                [int(np.flatnonzero((strip < th).sum(axis=1) >= 12).max(initial=-1)) for th in [85, 105, 125]]
            )
    levels = np.array(sole)
    times = np.array(times)
    origin = interval(times, 20.35, 20.56)
    gathered = interval(times, 21.53, 21.66)
    step = interval(times, 22.02, 22.10)
    other = np.array(other)
    if levels[np.r_[origin, gathered]].min() < 0 or other[np.r_[gathered, step]].min() < 0:
        raise ValueError("調査者は靴底を識別できる画像で測定してください。")
    # 画面右の靴は次の一歩で浮くため、処理は同じ時刻に画面左で残る靴も調べます。
    dz = np.median(levels[gathered], axis=0) - np.median(levels[origin], axis=0)
    other_dz = np.median(other[step], axis=0) - np.median(other[gathered], axis=0)
    hip = p[:, :, 23:25, 1].mean(axis=2)
    shoulder = p[:, :, 11:13, 1].mean(axis=2)

    def dh(series):
        a = np.median(series[:, interval(t, 21.53, 21.66)], axis=1)
        b = np.median(series[:, interval(t, 22.02, 22.10)], axis=1)
        return bounds((a - b) / h)

    return {
        "base_s": [20.35, 20.56],
        "wall_range_px": int(np.ptp(wall)),
        "gather_s": [21.53, 21.66],
        "next_step_s": [22.02, 22.10],
        "screen_right_lower_px": bounds(dz),
        "screen_right_missing_next": int((levels[step].min(axis=1) < 0).sum()),
        "next_step_frames": len(step),
        "screen_left_next_change_px": bounds(other_dz),
        "hip_rise_h": dh(hip),
        "shoulder_rise_h": dh(shoulder),
        "min_score": float(p[:, interval(t, 21.53, 22.10)][:, :, [11, 12, 23, 24], 2:].min()),
    }


def tidy(v):
    if isinstance(v, dict):
        return {k: tidy(item) for k, item in v.items()}
    if isinstance(v, list):
        return [tidy(item) for item in v]
    if isinstance(v, float):
        return round(v, 4)
    return v


def main():
    parser = argparse.ArgumentParser(description="調査者は靴底と影の間隔、肩や顔の変化時刻を比較します。")
    parser.add_argument("videos", type=Path, help="調査者は既存の映像だけを保管したフォルダーを指定します。")
    parser.add_argument(
        "models", type=Path, help="調査者は先行調査で使用した二つの推定器を含むフォルダーを指定します。"
    )
    parser.add_argument("normal", type=Path, help="調査者は先行調査で正順に推定した結果を指定します。")
    parser.add_argument("output", type=Path, help="調査者は集計結果を保存する新しいファイル名を指定します。")
    parser.add_argument(
        "--controls",
        type=Path,
        nargs="+",
        required=True,
        help="調査者は区間 I3 と I4 について逆順に推定した結果があるフォルダーを指定します。",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("調査者は既存の結果を保護するため新しいファイル名を指定してください。")
    cv2.setNumThreads(1)
    verify(args)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        inputs = {key: pose(args, key, Path(folder)) for key in WINDOWS}
    results = {
        "sources": {
            key: {
                "video": description(key)["source"],
                "offset": description(key)["offset"],
                "local_s": list(WINDOWS[key]),
                "samples": len(t),
                "torso_px": h,
            }
            for key, (t, p, h) in inputs.items()
        },
        "hop_pose": [
            hop_pose(inputs["I2"], (60.39, 60.65), (60.65, 60.95), (60.85, 61.14), 60 + 52 / 60),
            hop_pose(inputs["I2"], (61.34, 61.57), (61.57, 61.90), (61.80, 62.04), 61 + 52 / 60),
        ],
        "hop_image": hop_image(args.videos, inputs["I2"][2]),
        "bend": fragments(inputs["I3"], [(116.02, 116.12), (116.37, 116.46), (116.73, 116.82)]),
        "diagonal": fragments(
            inputs["I4"], [(157.20, 157.27), (157.44, 157.56), (157.72, 157.80), (157.95, 158.06)]
        ),
        "face_turn": face_turn(inputs["I3"]),
        "eye_patch": eye_patch(args.videos),
        "pivot": turn(args.videos, inputs["A"]),
        "advance": advance(args.videos, inputs["M1"]),
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(tidy(results), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
