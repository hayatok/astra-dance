"""調査者は踊り手の終止と途中の静止で、顔、腕、足、腰が動く時刻を見比べます。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

if __package__:
    from . import silhouette as shape
    from .propulsion import bounds, tidy
    from .refrain import indices, quality, stream_of
else:
    import silhouette as shape
    from propulsion import bounds, tidy
    from refrain import indices, quality, stream_of


SOURCES = {
    "I": ("G_Lhkhxl8BU.mp4", 0, "25e7fba51daad09275edc66697d173b168f7cf6a67e3ff9a46ff3455968a2150"),
    "F": ("jVtD6Hg844w_40.mp4", 40, "778906a67187b07c87bd28ca60fd7f1046e845ceb75727f9dd54163e7a34bba3"),
    "Q": ("xbvjjhyaoSA_36.mp4", 36, "e9deda6f7719480c8525dbe0f0a948037f648dd923ee77b9cdce65cea7e59dbf"),
    "L": ("JipcAMJcOB8_40.mp4", 40, "7d605f9331c3694468e33df13e580f1b8abe983357886d9661cf6fe883f1d962"),
}
# 調査者は抜粋内の開始秒と終了秒、画像の左上と右下の画素位置を指定します。
PARTS = {
    "I1": (189.38, 190.64, 863, 352, 1069, 935),
    "I2": (189.38, 190.64, 886, 402, 1042, 921),
    "F1": (11.87, 16.27, 1092, 372, 1460, 969),
    "F3": (11.87, 16.27, 1182, 362, 1415, 976),
    "F4": (11.87, 16.27, 1160, 362, 1435, 976),
    "Q1": (5.98, 8.2, 442, 260, 774, 939),
    "Q2": (5.92, 8, 440, 205, 795, 965),
    "L1": (18.24, 20.66, 416, 223, 801, 908),
}


def verify(videos, models):
    expected = json.loads((shape.DOCS / "steps.json").read_text(encoding="utf-8"))["sources"]["models"]
    for model in shape.MODELS:
        shape.checked(models / f"{model}.task", expected[model])
    for name, _, digest in SOURCES.values():
        shape.checked(videos / name, digest)


def pose(key, videos, models, folder):
    start, end, x, y, right, bottom = PARTS[key]
    spec = {
        "range": [start, end],
        "track": [[start, x / 1920], [end, x / 1920]],
        "window": [0, (right - x) / 1920, y / 1080, bottom / 1080],
    }
    rows = list(shape.video_rows(videos / SOURCES[key[0]][0], spec))
    t = np.asarray([row[0] for row in rows])
    if len(t) < 2 or np.min(np.diff(t)) <= 0 or np.ptp(np.diff(t)) > 0.0001:
        raise ValueError("調査者は表示時刻が等間隔の連続映像を指定してください。")
    tracks = []
    for reverse in (False, True):
        for model in shape.MODELS:
            target = folder / f"{key}_{int(reverse)}.{model}.npz"
            shape.infer(rows[::-1] if reverse else rows, models / (model + ".task"), target, reverse=reverse)
            with np.load(target, allow_pickle=False) as data:
                if not np.array_equal(data["seconds"], t):
                    raise ValueError("調査者は映像の正順と逆順で同じ画像を指定してください。")
                tracks.append(data["xyvp"])
    p = np.stack(tracks)
    return t, p, shape.torso_length(p[:2])


def shoe(path):
    # 処理は床の見える範囲で白い靴の前部の画素を数え、明るさの条件を変えて結果を比較します。
    levels = (145, 155, 165)
    values = {k: [] for k in levels}
    start, end = 189.83, 190.61
    with av.open(str(path)) as clip:
        stream = stream_of(clip)
        clip.seek(int(start / stream.time_base), stream=stream)
        for frame in clip.decode(video=0):
            if frame.time < start:
                continue
            if frame.time >= end:
                break
            region = frame.to_ndarray(format="bgr24")[878:920, 905:965]
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            for k in levels:
                y, x = np.nonzero(gray >= k)
                if not x.size:
                    raise ValueError("調査者は靴の前部と床を見分けられる画面を指定してください。")
                values[k].append([np.median(x), np.quantile(y, 0.98), len(x)])
    trials = []
    for k, rows in values.items():
        x, y, pixels = np.asarray(rows).T
        trials.append(
            {
                "level": k,
                "pixels": bounds(pixels),
                "x_median_range_px": float(np.ptp(x)),
                "y_p98_range_px": float(np.ptp(y)),
            }
        )
    return {"local_s": [start, end], "images": len(rows), "trials": trials}


def check(data, window, ids):
    result = quality(*data, window, ids)
    if not result["images"] or result["images"] != result["valid"]:
        raise ValueError("調査者は姿勢推定の結果と対象者を囲む範囲を見直してください。")
    return result


def median(t, v, w):
    index = indices(t, w)
    if len(index) == 0 or not np.all(np.isfinite(v[:, index])):
        raise ValueError("調査者は対象部位が連続して見える区間を指定してください。")
    return np.median(v[:, index], axis=1)


def movement(t, v, start, end, fractions):
    low, high = median(t, v, start), median(t, v, end)
    if np.any(low == high):
        raise ValueError("調査者は比較する形に違いがある区間を指定してください。")
    ix = indices(t, (start[0], end[1]))
    progress = (v[:, ix] - low[:, None]) / (high - low)[:, None]
    times = {}
    for f in fractions:
        above = progress >= f
        if not np.all(above.any(axis=1)):
            raise ValueError("調査者は変化を最後まで追える区間を指定してください。")
        times[f] = t[ix[above.argmax(axis=1)]]
    result = {
        "windows_local_s": [list(start), list(end)],
        "median_h": [bounds(low), bounds(high)],
        "change_h": bounds(high - low),
        "first_local_s": {str(f): bounds(u) for f, u in times.items()},
    }
    return result, times


def spread(t, v, window):
    area = v[:, indices(t, window)]
    return bounds(np.quantile(area, 0.95, axis=1) - np.quantile(area, 0.05, axis=1))


def central(data):
    t, p, h = data
    win = (189.4, 190.61)
    torso = check(data, win, [0, 11, 12, 23, 24])
    y = p[..., 1] / h
    hip = y[:, :, 23:25].mean(axis=2)
    shoulders = y[:, :, 11:13].mean(axis=2)
    face = y[:, :, 0] - shoulders
    start, base, low, high = (189.4, 189.48), (189.83, 189.93), (190.1, 190.18), (190.49, 190.61)
    down, d = movement(t, hip, start, base, (0.8, 0.9, 0.95))
    nod, n = movement(t, face, base, low, (0.4, 0.5, 0.6))
    rise, r = movement(t, face, low, high, (0.4, 0.5, 0.6, 0.9))
    hold = (base[0], high[1])
    return {
        "quality": torso,
        "excluded_ankles": quality(*data, win, [27, 28]),
        "hip_y": down,
        "nose_minus_shoulders_y_down": nod,
        "nose_minus_shoulders_y_up": rise,
        "nod50_after_hip90_s": bounds(n[0.5] - d[0.9]),
        "rise50_after_hip90_s": bounds(r[0.5] - d[0.9]),
        "nod40_60_after_hip80_95_s": bounds([a - b for a in n.values() for b in d.values()]),
        "hold_local_s": list(hold),
        "hold_p95_p05_h": {"hip_y": spread(t, hip, hold), "shoulder_y": spread(t, shoulders, hold)},
        "nose_minus_shoulders_y_p95_p05_h": [
            {"local_s": list(w), "images": len(indices(t, w)), "spread_h": spread(t, face, w)}
            for w in [(190.2, 190.4), (190.4, 190.6)]
        ],
    }


def face_offset(p, h):
    return (p[:, :, 0, 0] - p[:, :, 7:9, 0].mean(axis=2)) / h


def closing(key, data):
    t, p, h = data
    face = face_offset(p, h)
    ankles = np.abs(p[:, :, 27, 0] - p[:, :, 28, 0]) / h
    elbow = (p[:, :, 14, 1] - p[:, :, 12, 1]) / h
    hold = (12.72, 15.72)
    main = check(data, (11.90, 12.75), [0, 7, 8, 27, 28])
    later = check(data, hold, [0, 7, 8, 12, 14, 27, 28])
    arm = quality(*data, (12.06, 12.61), [12, 14])
    turn, f = movement(t, face, (11.9, 12), (12.18, 12.28), (0.4, 0.5, 0.6))
    close, a = movement(t, ankles, (12, 12.11), (12.5, 12.6), (0.4, 0.5, 0.6))
    result = {
        "quality": main,
        "arm_quality": arm,
        "hold_quality": later,
        "nose_minus_ears_x": turn,
        "ankle_width": close,
        "ankles50_after_face50_s": bounds(a[0.5] - f[0.5]),
        "ankles40_60_after_face40_60_s": bounds([u - v for u in a.values() for v in f.values()]),
        "hold_p95_p05_h": {
            "nose_x": spread(t, p[:, :, 0, 0] / h, hold),
            "nose_minus_ears_x": spread(t, face, hold),
            "elbow_below_shoulder": spread(t, elbow, hold),
            "ankle_width": spread(t, ankles, hold),
        },
    }
    if key == "F3":
        check(data, (12.06, 12.61), [12, 14])
        drop, e = movement(t, elbow, (12.06, 12.16), (12.51, 12.61), (0.4, 0.5, 0.6))
        result["elbow_below_shoulder"] = drop
        result["elbow50_after_face50_s"] = bounds(e[0.5] - f[0.5])
        result["ankles50_after_elbow50_s"] = bounds(a[0.5] - e[0.5])
    return result


def side(data):
    t, p, h = data
    face = face_offset(p, h)
    windows = [(6.17, 6.31), (6.59, 6.73), (6.73, 7.45)]
    medians = [median(t, face, w) for w in windows]
    return {
        "quality": [check(data, w, [0, 7, 8]) for w in windows],
        "missing_images_between": int(
            np.count_nonzero(~np.isfinite(face[:, indices(t, (6.31, 6.59))]).all(axis=0))
        ),
        "nose_minus_ears_x_median_h": [bounds(v) for v in medians],
        "change_1_to_2_h": bounds(medians[1] - medians[0]),
        "hold_nose_minus_ears_x_p95_p05_h": spread(t, face, windows[-1]),
    }


def drift(data):
    t, p, h = data
    windows = [(18.75, 18.9), (20.15, 20.3)]
    w = (windows[0][0], windows[1][1])
    nose = p[:, :, 0, 0] / h
    hip = p[:, :, 23:25, 0].mean(axis=2) / h
    values = {"nose_x": nose, "hip_x": hip, "nose_minus_hip_x": nose - hip}
    return {
        "quality": check(data, w, [0, 11, 12, 23, 24]),
        "excluded_ankles": quality(*data, w, [27, 28]),
        "windows_local_s": [list(segment) for segment in windows],
        "change_h": {
            k: bounds(median(t, v, windows[1]) - median(t, v, windows[0])) for k, v in values.items()
        },
    }


def report(videos, poses):
    results = {}
    for key, data in poses.items():
        if key.startswith("I"):
            value = central(data)
        elif key == "F1":
            value = {"rejected_nose": quality(*data, (12, 15.8), [0])}
        elif key.startswith("F"):
            value = closing(key, data)
        elif key.startswith("Q"):
            value = side(data)
        else:
            value = drift(data)
        results[key] = {
            "track_local_s": list(PARTS[key][:2]),
            "box_px": list(PARTS[key][2:]),
            "images": len(data[0]),
            "torso_px": data[-1],
            **value,
        }
    inputs = {
        k: {"file": n, "offset_s": offset, "sha256": digest} for k, (n, offset, digest) in SOURCES.items()
    }
    return tidy({"sources": inputs, "poses": results, "front_shoe_I": shoe(videos / SOURCES["I"][0])})


def main():
    parser = argparse.ArgumentParser(description="調査者は4作品で動きを止める順序と残る動きを再計測します。")
    parser.add_argument("videos", type=Path, help="調査者は4本の無音映像を含むフォルダーを指定します。")
    parser.add_argument("models", type=Path, help="調査者は先行調査と同じ推定器のフォルダーを指定します。")
    parser.add_argument("output", type=Path, help="調査者はリポジトリ外の新しい集計ファイル名を指定します。")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("調査者は既存のフォルダー内に新しい出力名を指定してください。")
    verify(args.videos, args.models)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        poses = {key: pose(key, args.videos, args.models, Path(folder)) for key in PARTS}
        result = report(args.videos, poses)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
