"""調査者は前進中の靴の開閉と、腰、頭、肘の動きを画面上で比較します。"""

import argparse
import json
from itertools import combinations, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

if __package__:
    from . import silhouette as shape
    from .propulsion import bounds, interval, tidy
else:
    import silhouette as shape
    from propulsion import bounds, interval, tidy

SOURCES = {
    "D": (
        "CN4fffh7gmk_48.mp4",
        48,
        (19.32, 22.1),
        (742, 155, 1180, 1080),
        "c3bc08eb3454acb7622dba4672fb306a83a3d1916d7711b8653c82768d83c1ec",
    ),
    "L": (
        "JipcAMJcOB8_40.mp4",
        40,
        (10.58, 12.59),
        (354, 224, 731, 1003),
        "7d605f9331c3694468e33df13e580f1b8abe983357886d9661cf6fe883f1d962",
    ),
}
# 調査者は映像で靴が開く、寄る、腰が向きを変える各時間帯と、両靴を分けて追える範囲を選びました。
CYCLES = [
    ((20.02, 20.30), (20.32, 20.49), (20.16, 20.53), 1, (20.115, 20.434), (913, 913)),
    ((20.52, 20.86), (20.87, 21.06), (20.69, 21.09), -1, (20.65, 20.965), (890, 890)),
    ((21.09, 21.36), (21.38, 21.55), (21.28, 21.621), 1, (21.185, 21.50), (922, 936)),
]


def verify(args):
    known = json.loads((shape.DOCS / "steps.json").read_text(encoding="utf-8"))["sources"]["models"]
    for model in shape.MODELS:
        shape.checked(args.models / f"{model}.task", known[model])
    for name, _, _, _, digest in SOURCES.values():
        shape.checked(args.videos / name, digest)


def pose(args, key, work):
    name, _, span, (x, y, x1, y1), _ = SOURCES[key]
    spec = {
        "range": span,
        "track": [[s, x / 1920] for s in span],
        "window": [0, (x1 - x) / 1920, y / 1080, y1 / 1080],
    }
    frames = list(shape.video_rows(args.videos / name, spec))
    t = np.array([row[0] for row in frames])
    records = []
    for mode in ("forward", "reverse"):
        reverse = mode == "reverse"
        for model in shape.MODELS:
            target = work / f"{key}_{mode}.{model}.npz"
            shape.infer(
                frames[::-1] if reverse else frames, args.models / f"{model}.task", target, reverse=reverse
            )
            with np.load(target, allow_pickle=False) as entry:
                if not np.array_equal(t, entry["seconds"]):
                    raise ValueError("調査者は各推定器に同じ表示時刻の画像を入力してください。")
                records.append(entry["xyvp"])
    p = np.stack(records)
    return t, p, shape.torso_length(p[:2])


def read(videos, key, lo, hi):
    with av.open(str(videos / SOURCES[key][0])) as c:
        if c.streams.audio or len(c.streams.video) != 1:
            raise ValueError("調査者は音声のない映像だけを含むファイルを指定してください。")
        stream = c.streams.video[0]
        stream.codec_context.thread_count = 2
        c.seek(int(lo / stream.time_base), stream=stream)
        for frame in c.decode(video=0):
            if frame.time > hi + 1e-6:
                break
            if frame.time >= lo - 1e-6:
                yield frame.time, frame.to_ndarray(format="bgr24")


def quality(t, p, h, scope):
    sample = p[:, interval(t, *scope)]
    groups = {
        "head": [7, 8],
        "shoulders": [11, 12],
        "hip": [23, 24],
        "ankles": [27, 28],
        "knees": [25, 26],
        "elbows": [13, 14],
    }
    report = {"local_s": list(scope), "samples": sample.shape[1]}
    for name, points in groups.items():
        q = sample[:, :, points]
        xy = q[..., :2] / h
        if name in ("head", "shoulders", "hip"):
            xy = xy.mean(axis=2, keepdims=True)
        gaps = [shape.norm(xy[r] - xy[s]).max(axis=-1) for r, s in combinations(range(len(p)), 2)]
        gap = np.stack(gaps).max(axis=0)
        score = q[..., 2:].min(axis=(0, 2, 3))
        report[name] = {
            "min_score": float(score.min()),
            "max_gap_h": float(gap.max()),
            "uncertain": int(np.count_nonzero((gap > 0.20) | (score <= 0.60))),
        }
    return report


def metrics(p, h):
    xy = p[..., :2] / h
    head = xy[:, :, 7:9].mean(axis=2)
    hip = xy[:, :, 23:25].mean(axis=2)
    shoulder = xy[:, :, 11:13].mean(axis=2)
    return {
        "head_x": head[..., 0],
        "hip_x": hip[..., 0],
        "hip_y": hip[..., 1],
        "shoulder_x": shoulder[..., 0],
        "shoulder_from_hip_x": shoulder[..., 0] - hip[..., 0],
        "torso": shape.norm(shoulder - hip),
        "ankles": xy[:, :, 27, 0] - xy[:, :, 28, 0],
        "knees": xy[:, :, 25, 0] - xy[:, :, 26, 0],
        "elbows": xy[:, :, 13, 0] - xy[:, :, 14, 0],
    }


def trials(y):
    return np.vstack([y, gaussian_filter1d(y, 1, axis=1), gaussian_filter1d(y, 2, axis=1)])


def median(t, y, window):
    return np.median(y[:, interval(t, *window)], axis=1)


def extreme(t, y, window, direction):
    values = trials(y)
    ix = interval(t, *window)
    hit = ix[np.argmax(direction * values[:, ix], axis=1)]
    return t[hit], values[np.arange(len(values)), hit]


def crossing(t, y, start, end):
    # 処理は前後の代表値の間で、変化の40%、50%、60%を最初に通過した画像を調べます。
    values = trials(y)
    a, b = median(t, values, start), median(t, values, end)
    ix = interval(t, start[0], end[1])
    if np.any(np.isclose(a, b)):
        raise ValueError("調査者は画面上の変化を判別できる区間を選んでください。")
    pos = (values[:, ix] - a[:, None]) / (b - a)[:, None]
    times = []
    for fraction in (0.40, 0.50, 0.60):
        valid = pos >= fraction
        if not np.all(valid.any(axis=1)):
            raise ValueError("調査者は全ての測定条件で比較区間を確認してください。")
        times.append(t[ix[valid.argmax(axis=1)]])
    return bounds(times[1]), bounds(times)


def foot_box(gray, levels, heights):
    # 処理は左右の靴が重なっても測れるように、暗い領域の下端と全体の幅を調べます。
    records = []
    for threshold in levels:
        _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < threshold).astype("uint8"))
        keep = (stats[:, 4] > 145) & (stats[:, 3] > 10)
        keep[0] = False
        mask = keep[labels]
        y = np.flatnonzero(mask.sum(axis=1) > 5)[-1]
        for height in heights:
            x = np.nonzero(mask[max(y - height + 1, 0) : y + 1])[1]
            a, b = np.quantile(x, [0.01, 0.99])
            records.append([b - a, y])
    return np.asarray(records)


def single_shoe(gray):
    # 処理は靴の向きで一部の画素が欠けるため、下端付近の横位置の中央値を比較します。
    positions = []
    for level in (58, 80, 102):
        mask = gray < level
        y = np.flatnonzero(mask.sum(axis=1) >= 6)[-1]
        for rows in (12, 16, 20):
            x = np.nonzero(mask[y - rows + 1 : y + 1])[1]
            if x.min() == 0 or x.max() == mask.shape[1] - 1:
                raise ValueError("調査者は左右の靴の境界と画像端を再確認してください。")
            positions.append([np.median(x), y])
    return np.asarray(positions)


def edge_ranges(frames, key):
    if key == "D":
        return np.stack(
            [foot_box(g[870:1080, 702:1179], (58, 80, 102), (45, 61, 77)) for g in frames]
        ).transpose(2, 1, 0)
    return np.stack([foot_box(g[710:991, 406:663], (73, 90, 107), (31, 46, 62)) for g in frames]).transpose(
        2, 1, 0
    )


def inward(images, split, direction):
    # 処理は3回目の境界位置を動かし、もう一方の靴の画素を除外します。
    splits = np.rint(np.linspace(*split, len(images))).astype(int)
    left = np.stack([single_shoe(g[860:1080, 737:x]) + [737, 0] for g, x in zip(images, splits, strict=True)])
    right = np.stack([single_shoe(g[860:1080, x:1139]) + [x, 0] for g, x in zip(images, splits, strict=True)])
    shoe, other = (left, right) if direction > 0 else (right, left)
    change = shoe - shoe[0]
    dx, dy = change[-1].T
    if len(change) != 10 or not np.all(direction * dx > 0):
        raise ValueError("調査者は靴の移動方向と調査区間の画像数を確認してください。")
    progress = change[..., 0] / dx
    cross = abs(change[..., 0] * dy - change[..., 1] * dx)
    offset = cross / shape.norm(change[-1])
    # 処理は初期と末尾の画像をそれぞれ1枚省いても、前半の動きが小さいかを再検査します。
    sensitivity = []
    for i, j in [(0, 9), (0, 8), (1, 9), (1, 8)]:
        q = shoe[i : j + 1, :, 0]
        relative = (q - q[0]) / (q[-1] - q[0])
        sensitivity.extend(np.interp(1 / 3, np.linspace(0, 1, len(q)), v) for v in relative.T)
    return {
        "moving_screen_side": "left" if direction > 0 else "right",
        "inward_px": bounds(dx * direction),
        "lower_edge_drop_px": bounds(dy),
        "other_x_change_px": bounds(other[-1, :, 0] - other[0, :, 0]),
        "other_y_range_px": bounds(np.ptp(other[..., 1], axis=0)),
        "first_third": bounds(progress[3]),
        "second_third": bounds(progress[6]),
        "shorter_windows_first_third": bounds(sensitivity),
        "max_line_distance_px": bounds(offset.max(axis=0)),
    }


def image_data(videos, key, window):
    rows = [(tm, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) for tm, img in read(videos, key, *window)]
    return np.asarray([tm for tm, _ in rows]), [img for _, img in rows]


def approach(videos, data):
    t, p, h = data
    f = metrics(p, h)
    tm, images = image_data(videos, "D", (19.80, 21.65))
    w, _ = edge_ranges(images, "D")
    cycles = []
    for opening, closing, sway, direction, pair, split in CYCLES:
        to, wo = extreme(tm, w / h, opening, 1)
        tc, wc = extreme(tm, w / h, closing, -1)
        op, wa = extreme(t, f["ankles"], opening, 1)
        cl, wb = extreme(t, f["ankles"], closing, -1)
        ht, _ = extreme(t, f["hip_x"], sway, direction)
        _, local1 = extreme(t, f["ankles"] / f["torso"], opening, 1)
        _, local2 = extreme(t, f["ankles"] / f["torso"], closing, -1)
        ix = interval(tm, *pair)
        a, b = tm[ix[0]], tm[ix[-1]]
        i, j = [int(np.argmin(abs(t - q))) for q in (a, b)]
        if not np.allclose(t[[i, j]], [a, b]):
            raise ValueError("調査者は画像と推定結果の表示時刻を確認してください。")
        shifts = {
            n: bounds(f[n][:, j] - f[n][:, i])
            for n in ("hip_x", "hip_y", "head_x", "shoulder_x", "shoulder_from_hip_x", "knees", "ankles")
        }
        cycles.append(
            {
                "open_outline_s": bounds(to),
                "close_outline_s": bounds(tc),
                "outline_widths_h": [bounds(wo), bounds(wc)],
                "open_ankles_s": bounds(op),
                "close_ankles_s": bounds(cl),
                "ankle_widths_h": [bounds(wa), bounds(wb)],
                "ankle_widths_local_h": [bounds(local1), bounds(local2)],
                "hip_reverse_s": bounds(ht),
                "hip_after_open_s": bounds(ht - op),
                "pair_s": [float(a), float(b)],
                "close_change_h": shifts,
                "shoes": inward([images[k] for k in ix], split, direction),
            }
        )
    ix = interval(t, 19.83, 21.63)
    body = {n: bounds(np.ptp(f[n][:, ix], axis=1)) for n in ("hip_x", "shoulder_x", "head_x")}
    return {
        "quality": quality(t, p, h, (19.83, 21.63)),
        "cycle_quality": quality(t, p, h, (20.02, 21.63)),
        "horizontal_range_h": body,
        "cycles": cycles,
    }


def breadth(gray, level):
    # 処理は黒い上着を含む最大の連続領域を選び、肘の推定と衣服の輪郭を比較します。
    patch = gray[440:624, 368:725]
    _, labels, stats, _ = cv2.connectedComponentsWithStats((patch < level).astype("uint8"))
    mask = labels == 1 + np.argmax(stats[1:, 4])
    xs = np.flatnonzero(mask.sum(axis=0) >= 3)
    return xs[-1] - xs[0] + 1


def cloth_center(gray, level):
    x0, y0 = 452, 612
    patch = gray[y0:762, x0:647]
    _, _, stats, centers = cv2.connectedComponentsWithStats((patch > level).astype("uint8"))
    valid = []
    for i, (x, y, w, h, size) in enumerate(stats):
        if size >= 240 and x > 0 and y > 0 and x + w < patch.shape[1] and y + h < patch.shape[0]:
            valid.append(tuple(centers[i] + (x0, y0)))
    if not valid:
        raise ValueError("調査者は布の模様と抽出条件を確認してください。")
    return max(valid)


def cloth_path(tm, images, t, f, h):
    # 処理は白い布の重心を画像上で追います。衣服の位置は膝関節の正確な位置を示しません。
    ix = interval(tm, 11.54, 12.22)
    ti = tm[ix]
    x, y = np.array(
        [[cloth_center(images[k], level) for level in (160, 165, 170, 175)] for k in ix]
    ).transpose(2, 1, 0)
    high, _ = extreme(ti, y, (11.63, 11.92), -1)
    windows = ((11.54, 11.62), (11.71, 11.79), (12.11, 12.22))
    measures = []
    shifts = ((0, 1), (-1, 0, 1), (-1, 0))
    for index, (start, end) in enumerate(pairwise(windows)):
        record = {}
        for name, a in (("x", x), ("y", y)):
            shift = median(ti, a, end) - median(ti, a, start)
            hip = median(t, f["hip_" + name], end) - median(t, f["hip_" + name], start)
            record[name + "_px"] = bounds(shift)
            record["hip_" + name + "_px"] = bounds(hip * h)
            record["relative_" + name + "_px"] = bounds(shift[:, None] - hip[None, :] * h)
            # 処理は追跡可能な範囲で集計区間の位置を前後1枚ずつずらし、変化の方向を検査します。
            varied = []
            for i in shifts[index]:
                for j in shifts[index + 1]:
                    u = np.array(start) + i * 1001 / 30000
                    v = np.array(end) + j * 1001 / 30000
                    delta = median(ti, a, v) - median(ti, a, u)
                    pelvis = median(t, f["hip_" + name], v) - median(t, f["hip_" + name], u)
                    varied.append(delta[:, None] - pelvis[None, :] * h)
            record["shifted_relative_" + name + "_px"] = bounds(varied)
        measures.append(record)
    return {
        "peak_local_s": bounds(high),
        "window_s": [list(w) for w in windows],
        "max_spread_px": [float(np.ptp(a, axis=0).max()) for a in (x, y)],
        "changes": measures,
    }


def pass_legs(videos, data):
    t, p, h = data
    f = metrics(p, h)
    tm, images = image_data(videos, "L", (10.89, 12.52))
    w, y = edge_ranges(images, "L")
    upper = np.array([[breadth(g, q) for q in (73, 90, 107)] for g in images]).T
    lower_pair = ((11.25, 11.46), (11.95, 12.09))
    upper_pair = ((12.16, 12.33), (12.445, 12.52))
    timings = {}
    for name, clock, v, pair in [
        ("lower_outline", tm, y, lower_pair),
        ("elbows", t, f["elbows"], upper_pair),
        ("upper_outline", tm, upper, upper_pair),
    ]:
        half, wide = crossing(clock, v, *pair)
        timings[name] = {"half_s": half, "fraction_40_60_s": wide}
    ix = interval(t, 11.0, 12.33)
    elbow_span = f["elbows"][:, ix]
    y0 = median(tm, y, lower_pair[0])
    windows = []
    for window in ((10.90, 10.99), lower_pair[0], (11.68, 11.78), lower_pair[1], *upper_pair):
        windows.append(
            {
                "local_s": list(window),
                "elbows_h": bounds(median(t, f["elbows"], window)),
                "upper_width_px": bounds(median(tm, upper, window)),
                "lower_width_h": bounds(median(tm, w / h, window)),
                "lower_edge_drop_px": bounds(median(tm, y, window) - y0),
            }
        )
    return {
        "quality": quality(t, p, h, (10.90, 12.52)),
        "trouser_patch": cloth_path(tm, images, t, f, h),
        "hold_s": [11.0, 12.33],
        "elbows_h": bounds(elbow_span),
        "elbows_local_h": bounds(elbow_span / f["torso"][:, ix]),
        "windows": windows,
        "timings": timings,
    }


def analyze(videos, data):
    sources = {}
    for key, (name, offset, window, _, digest) in SOURCES.items():
        t, _, h = data[key]
        sources[key] = {
            "file": name,
            "sha256": digest,
            "offset_s": offset,
            "tracking_s": list(window),
            "images": len(t),
            "torso_px": h,
        }
    return tidy({"sources": sources, "D": approach(videos, data["D"]), "L": pass_legs(videos, data["L"])})


def main():
    parser = argparse.ArgumentParser(
        description="調査者は定点映像で靴の開閉と上体の動きの時間差を比較します。"
    )
    parser.add_argument("videos", type=Path, help="調査者は無音の抜粋映像を保管したフォルダーを指定します。")
    parser.add_argument(
        "models", type=Path, help="調査者は先行調査と同じ推定器を保管したフォルダーを指定します。"
    )
    parser.add_argument(
        "output", type=Path, help="調査者はリポジトリ外に集計結果の新しい保存先を指定します。"
    )
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("調査者は既存のフォルダーに新しい出力名を指定してください。")
    verify(args)
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=args.output.parent) as name:
        data = {key: pose(args, key, Path(name)) for key in SOURCES}
        result = analyze(args.videos, data)
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
