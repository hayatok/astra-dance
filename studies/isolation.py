"""調査者は定点映像で頭、両肩、腰、膝の変位とその時刻を比較します。"""

import argparse
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

if __package__:
    from . import silhouette as shape
    from .propulsion import bounds, clip, interval, tidy
else:
    import silhouette as shape
    from propulsion import bounds, clip, interval, tidy

# 調査者は抜粋内の時刻で追跡と集計の範囲を指定します。
TRACKS = {"IC": (19.08, 21.35), "M1": (12.08, 15.20), "I4": (155.52, 157.35), "N1": (9.19, 11.71)}
WINDOWS = {
    "M1": [(13.58, 13.67), (13.90, 13.98), (14.17, 14.25), (14.36, 14.45), (14.69, 14.77)],
    "I4": [(155.865, 155.923), (156.25, 156.34), (156.94, 157.05)],
    "IC": [(19.19, 19.27), (19.43, 19.50), (19.67, 19.75), (20.18, 20.26), (20.43, 20.50), (20.67, 20.75)],
    "N1": [(10.55, 10.68), (11.21, 11.32)],
}


def segment(key):
    spec = dict(shape.description("I1" if key == "IC" else key), range=TRACKS[key])
    if key == "IC":
        spec.update(track=[[s, 0.497] for s in TRACKS[key]], window=[0.083, 0.083, 0.23, 0.84])
    return spec


def verify(args):
    known = json.loads((shape.DOCS / "steps.json").read_text(encoding="utf-8"))["sources"]
    prior = json.loads((args.normal / "inputs.json").read_text(encoding="utf-8"))
    for model in shape.MODELS:
        if prior["models"].get(model) != known["models"][model]:
            raise ValueError("調査者は先行調査と同じ姿勢推定器を使った結果を指定してください。")
        shape.checked(args.models / (model + ".task"), known["models"][model])
    for src in {segment(key)["source"] for key in TRACKS}:
        if prior["video"].get(src) != known["video"][src]:
            raise ValueError("調査者は先行調査と同じ映像を使った結果を指定してください。")
        shape.checked(args.videos / src, known["video"][src]["sha256"])


def pose(args, key, work):
    spec = segment(key)
    frames = list(shape.video_rows(args.videos / spec["source"], spec))
    times = np.asarray([sample[0] for sample in frames])
    arrays = []
    for reverse in (False, True):
        for model in shape.MODELS:
            if reverse or key == "IC":
                suffix = "_reverse" if reverse else ""
                target = work / f"{key}{suffix}.{model}.npz"
                shape.infer(
                    frames[::-1] if reverse else frames,
                    args.models / (model + ".task"),
                    target,
                    reverse=reverse,
                )
            else:
                target = args.normal / f"{key}.{model}.npz"
            with np.load(target, allow_pickle=False) as record:
                t = record["seconds"]
                a, b = TRACKS[key]
                include = (t >= a) & (t < b)
                if not np.array_equal(times, t[include]):
                    raise ValueError("調査者は映像と全ての推定結果で同じ表示時刻を使ってください。")
                arrays.append(record["xyvp"][include])
    p = np.stack(arrays)
    return times, p, shape.torso_length(p[:2])


def signals(p, h):
    xy = p[..., :2] / h
    head = xy[:, :, 7:9].mean(axis=2)
    shoulder = xy[:, :, 11:13].mean(axis=2)
    hip = xy[:, :, 23:25].mean(axis=2)
    ankle = xy[:, :, 27:29].mean(axis=2)
    axis = shoulder - hip
    line = xy[:, :, 11] - xy[:, :, 12]
    # 処理は上向きの体軸と、画面左から右へ向かう肩の線を基準に、時計回りを正とします。
    lean = np.degrees(np.arctan2(axis[..., 0], -axis[..., 1]))
    slope = np.degrees(np.arctan2(line[..., 1], line[..., 0]))
    return {
        "head_x": head[..., 0],
        "head_y": head[..., 1],
        "nose_y": xy[:, :, 0, 1],
        "shoulder_x": shoulder[..., 0],
        "shoulder_y": shoulder[..., 1],
        "hip_x": hip[..., 0],
        "hip_y": hip[..., 1],
        "knee_y": xy[:, :, 25, 1],
        "ankle_x": ankle[..., 0],
        "left_y": xy[:, :, 12, 1],
        "right_y": xy[:, :, 11, 1],
        "head_from_shoulder_x": head[..., 0] - shoulder[..., 0],
        "shoulder_from_hip_x": axis[..., 0],
        "lean_deg": lean,
        "slope_deg": slope,
        "slope_minus_lean_deg": slope - lean,
        "shoulder_width_h": line[..., 0],
        "shoulder_drop_h": line[..., 1],
    }


def reliability(key, t, p, h):
    points = {"head": [7, 8], "shoulders": [11, 12], "hips": [23, 24]}
    if key == "M1":
        points.update(knee=[25], nose=[0])
    else:
        points.update(ankles=[27, 28], left=[12], right=[11])
    scope = interval(t, WINDOWS[key][0][0], WINDOWS[key][-1][1])
    out = {}
    for name, indices in points.items():
        sample = p[:, scope][:, :, indices, :]
        xy = sample[..., :2].mean(axis=2) / h
        score = sample[..., 2:].min(axis=(0, 2, 3))
        dist = np.stack([shape.norm(xy[r] - xy[s]) for r, s in combinations(range(4), 2)]).max(axis=0)
        out[name] = {
            "min_score": float(score.min()),
            "max_gap_h": float(dist.max()),
            "uncertain_frames": int(np.count_nonzero((score <= 0.60) | (dist > 0.20))),
        }
    return out


def median(t, series, window):
    return np.median(series[..., interval(t, *window)], axis=-1)


def snapshots(key, t, fields):
    rows = []
    for window in WINDOWS[key]:
        metrics = ["lean_deg", "head_from_shoulder_x", "shoulder_from_hip_x"]
        if key != "M1":
            metrics += ["slope_deg", "slope_minus_lean_deg", "shoulder_width_h", "shoulder_drop_h"]
        rows.append(
            {
                "local_s": list(window),
                "count": len(interval(t, *window)),
                **{k: bounds(median(t, fields[k], window)) for k in metrics},
            }
        )
    return rows


def displacements(key, t, fields):
    names = ["head_x", "shoulder_x", "hip_x"]
    names += ["head_y", "shoulder_y", "hip_y", "knee_y"] if key == "M1" else ["ankle_x", "left_y", "right_y"]
    rows = []
    for a, b in zip(WINDOWS[key], WINDOWS[key][1:]):
        rows.append({n: bounds(median(t, fields[n], b) - median(t, fields[n], a)) for n in names})
    return rows


def fractions(t, series, start, stop):
    # 処理は各推定条件で、前後の代表値の差のうち指定した割合を最初に移動した時刻を求めます。
    lo = median(t, series, start)
    hi = median(t, series, stop)
    if not np.isfinite(series).all() or np.any(np.isclose(hi, lo)):
        raise ValueError("調査者は全ての条件で対象の位置が変わる時間帯を指定してください。")
    ix = interval(t, start[0], stop[1])
    factor = (series[..., ix] - lo[..., None]) / (hi - lo)[..., None]
    out = []
    for level in (0.40, 0.50, 0.60):
        hit = factor >= level
        if not np.all(hit.any(axis=-1)):
            raise ValueError("調査者は前後の画像と変位の小さい区間を確認してください。")
        out.append(t[ix[hit.argmax(axis=-1)]])
    return np.stack(out)


def timing(t, fields, start, stop, keys):
    times = {}
    varied = {}
    result = {}
    step = np.median(np.diff(t))

    def windows(w):
        return [[x + offset * step for x in w] for offset in (-1, 0, 1)]

    for key in keys:
        y = fields[key]
        trials = np.stack([y, gaussian_filter1d(y, 1, axis=1), gaussian_filter1d(y, 2, axis=1)])
        values = fractions(t, trials, start, stop)
        times[key] = values
        # 処理は始点と終点の集計窓を各1枚前後にずらし、同じ条件内で身体各部の時刻を比較します。
        varied[key] = np.stack([fractions(t, trials, a, b) for a in windows(start) for b in windows(stop)])
        result[key] = {
            "half_s": bounds(values[1]),
            "all_s": bounds(values),
            "shift_h": bounds(median(t, y, stop) - median(t, y, start)),
        }
    return {
        "from_s": list(start),
        "to_s": list(stop),
        "motion": result,
        "second_minus_first_s": {
            f"{a}_to_{b}": bounds(times[b] - times[a]) for a, b in combinations(keys, 2)
        },
        "shifted_windows_second_minus_first_s": {
            f"{a}_to_{b}": bounds(varied[b] - varied[a]) for a, b in combinations(keys, 2)
        },
    }


def side_timing(t, fields):
    start, high, mid, bottom, _ = WINDOWS["M1"]
    out = {
        "descent": timing(t, fields, high, bottom, ["knee_y", "hip_y", "shoulder_y", "head_y", "nose_y"]),
        "fold": timing(t, fields, high, mid, ["hip_x", "shoulder_x", "head_x"]),
    }
    ix = interval(t, start[0], mid[1])
    turning = {}
    for key, sign in (("head_x", 1), ("shoulder_x", 1), ("hip_x", -1)):
        y = fields[key]
        trials = np.stack([y, gaussian_filter1d(y, 1, axis=1), gaussian_filter1d(y, 2, axis=1)])
        turning[key] = t[ix[(trials[..., ix] * sign).argmax(axis=-1)]]
    out["reversal"] = {
        "local_s": [start[0], mid[1]],
        **{k: bounds(v) for k, v in turning.items()},
        "head_after_shoulders_s": bounds(turning["head_x"] - turning["shoulder_x"]),
    }
    return out


def waistband(frame, level):
    gray = cv2.cvtColor(frame[982:1430, 605:775], cv2.COLOR_BGR2GRAY)
    mask = cv2.morphologyEx(
        (gray < level).astype("uint8"), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    # 処理は測定枠の下まで続く黒い領域を選び、髪や袖の小さな影を除きます。
    valid = [(r[4], i) for i, r in enumerate(stats) if i and r[1] + r[3] >= 440]
    target = max(valid)[1]
    return np.flatnonzero((labels == target).sum(axis=1) >= 19)[0]


def band_test(videos, h):
    rows = []
    for s, img in clip(videos, "M1", 13.89, 14.45):
        rows.append((s, *[waistband(img, threshold) for threshold in (49, 64, 79)]))
    t, *ys = np.array(rows).T
    y = np.stack(ys)
    high, bottom = WINDOWS["M1"][1], WINDOWS["M1"][3]
    ts = fractions(t, y, high, bottom)
    change = median(t, y, bottom) - median(t, y, high)
    spread = np.ptp(y, axis=0)
    return {
        "half_s": bounds(ts[1]),
        "all_s": bounds(ts),
        "down_px": bounds(change),
        "down_h": bounds(change / h),
        "max_condition_gap_px": float(spread.max()),
        "max_gap_local_s": float(t[spread.argmax()]),
        "median_condition_gap_px": float(np.median(spread)),
    }


def chest_test(videos, h):
    rows = [
        (s, cv2.cvtColor(img[531:622, 518:639], cv2.COLOR_BGR2GRAY))
        for s, img in clip(videos, "I4", 155.85, 157.051)
    ]
    ref = min(rows, key=lambda row: abs(row[0] - 156.283))[1]
    # 処理は胸元の同じ模様をサイズの違う長方形で照合します。
    times = np.array([s for s, _ in rows])
    positions = []
    scores = []
    for w, r in ((10, 7), (12, 9), (15, 12)):
        template = ref[51 - r : 52 + r, 61 - w : 62 + w]
        matches = [cv2.minMaxLoc(cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)) for _, img in rows]
        positions.append([v[3][0] + w for v in matches])
        scores.extend(v[1] for v in matches)
    x = np.array(positions)
    a, b, c = WINDOWS["I4"]
    first = median(times, x, b) - median(times, x, a)
    second = median(times, x, c) - median(times, x, b)
    return {
        "min_correlation": float(min(scores)),
        "right_first_px": bounds(first),
        "right_first_h": bounds(first / h),
        "right_second_px": bounds(second),
        "right_second_h": bounds(second / h),
    }


def sleeve_test(videos, t, p, h):
    rows = []
    a, b = WINDOWS["N1"]
    for s, img in clip(videos, "N1", a[0], b[1]):
        i = np.argmin(abs(t - s))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        both = []
        for j in (12, 11):
            cx, cy = np.median(p[:, i, j, :2], axis=0).round().astype(int)
            strip = gray[cy - 66 : cy + 14, cx - 7 : cx + 8]
            levels = []
            for level in (100, 135, 165):
                high = (strip > level).sum(axis=1) >= 8
                hits = np.flatnonzero(high[:-2] & high[1:-1] & high[2:])
                levels.append(cy - 66 + hits[0] if len(hits) else np.nan)
            both.append(np.array(levels))
        rows.append((s, *(both[1] - both[0])))
    t, *y = np.array(rows).T
    delta = np.array(y) / h
    return {"right_minus_left_h": [bounds(median(t, delta, window)) for window in (a, b)]}


def analyze(args, inputs):
    out = {}
    for key, (t, p, h) in inputs.items():
        fields = signals(p, h)
        out[key] = {
            "source": segment(key)["source"],
            "offset": segment(key)["offset"],
            "local_s": list(TRACKS[key]),
            "samples": len(t),
            "torso_px": h,
            "checks": reliability(key, t, p, h),
            "observations": snapshots(key, t, fields),
            "change_from_previous_h": displacements(key, t, fields),
        }
        if key == "M1":
            out[key]["timing"] = side_timing(t, fields)
            out[key]["waistband"] = band_test(args.videos, h)
        if key == "I4":
            out[key]["chest_mark"] = chest_test(args.videos, h)
        if key == "N1":
            out[key]["sleeves"] = sleeve_test(args.videos, t, p, h)
    return tidy(out)


def main():
    parser = argparse.ArgumentParser(description="調査者は定点映像から上体の各部と膝の移動を比較します。")
    parser.add_argument(
        "videos", type=Path, help="調査者は音声のない既存の映像があるフォルダーを指定します。"
    )
    parser.add_argument("models", type=Path, help="調査者は先行調査の姿勢推定器のフォルダーを指定します。")
    parser.add_argument(
        "normal", type=Path, help="調査者は I4、M1、N1 の正順の推定結果を含むフォルダーを指定します。"
    )
    parser.add_argument("output", type=Path, help="調査者は集計結果を残す新しいファイル名を指定します。")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("調査者は既存のフォルダーに新しい出力名を指定してください。")
    cv2.setNumThreads(1)
    verify(args)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        data = {k: pose(args, k, Path(folder)) for k in TRACKS}
    result = analyze(args, data)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
