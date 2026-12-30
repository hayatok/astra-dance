"""調査者は画面内の位置の変化と測定条件の差を集計します。"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
WINDOWS = json.loads((HERE / "windows.json").read_text(encoding="utf-8"))
MODELS = ("lite", "full", "heavy")
BODY = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
CORE = (11, 12, 23, 24)
SIDES = {"L": (11, 13, 15), "R": (12, 14, 16)}
TARGETS = {
    "shoulder": (11, 12),
    "elbow": (13, 14),
    "wrist": (15, 16),
    "hip": (23, 24),
    "knee": (25, 26),
    "ankle": (27, 28),
}


def norm(x):
    return np.linalg.norm(x, axis=-1)


def quantiles(x, q=(0.10, 0.5, 0.90)):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return np.quantile(x, q).round(4).tolist()


def bounds(segment, time, width, height):
    samples = np.asarray(segment["track"])
    center = np.interp(time, samples[:, 0], samples[:, 1])
    left, right, top, bottom = segment["window"]
    return [
        np.rint((center - left) * width),
        np.rint((center + right) * width),
        round(top * height),
        round(bottom * height),
    ]


class Track:
    def __init__(self, cache, segment, width, height):
        files = [cache / f"{segment['key']}.{m}.npz" for m in MODELS]
        with np.load(files[0]) as data:
            self.t = data["seconds"]
        values = []
        costs = []
        for p in files:
            with np.load(p) as data:
                if not np.array_equal(self.t, data["seconds"]):
                    raise ValueError(
                        "時刻表が一致しないため、調査者は同じ映像で全モデルを再測定してください。"
                    )
                values.append(data["xyvp"])
                costs.append(data["ms"])
        self.cost = np.stack(costs, axis=1)
        values = np.stack(values, axis=1)
        self.xy = values[..., :2]
        self.conf = np.minimum(values[..., 2], values[..., 3])
        if len(self.t) < 5:
            raise ValueError("調査者は 5 フレーム以上を含む区間を指定してください。")
        self.dt = np.median(np.diff(self.t))
        if self.dt <= 0 or np.max(np.abs(np.diff(self.t) - self.dt)) > 1e-4:
            raise ValueError("調査者は一定の間隔で映像を用意してください。")
        self.radius = max(2, round(0.080 / self.dt))
        self.size = self.radius * 2 + 1
        l, r, top, bottom = bounds(segment, self.t, width, height)
        x, y = self.xy[..., 0], self.xy[..., 1]
        self.inside = (
            (x >= l[:, None, None]) & (x < r[:, None, None]) & (y >= top) & (y < bottom)
        )
        self.hip = self.xy[:, :, 23:25].mean(axis=2)
        self.chest = self.xy[:, :, 11:13].mean(axis=2)
        clean = (self.conf[:, :, CORE] > 0.6).all(axis=2)
        if not clean.any():
            raise ValueError("調査者は左右の肩と腰を確認できる区間を選んでください。")
        self.length = float(np.nanmedian(norm(self.chest - self.hip)[clean]))
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError("調査者は切り出した画像で体幹の位置を確認してください。")
        self.disagreement = (
            np.max(norm(self.xy - self.xy[:, [1, 2, 0]]), axis=1) / self.length
        )
        self.speed = norm(self.derivative(self.xy - self.hip[:, :, None, :]))
        self.chest_speed = norm(self.derivative(self.chest - self.hip))
        self.hip_speed = norm(self.derivative(self.hip))
        self.qual = self.quality()

    def derivative(self, xy):
        out = savgol_filter(xy, self.size, 2, deriv=1, delta=self.dt, axis=0)
        out[: self.radius] = np.nan
        out[-self.radius :] = np.nan
        return out / self.length

    def quality(self, minimum=0.6, tolerance=0.20):
        ok = self.inside & (self.conf > minimum)
        same = ok.all(axis=1) & (self.disagreement <= tolerance)
        stable = minimum_filter1d(
            same.astype(np.uint8), self.size, axis=0, mode="constant"
        )
        return stable.astype(bool) & np.isfinite(self.speed).all(axis=1)

    def valid(self, joints=(), qual=None):
        q = self.qual if qual is None else qual
        return q[:, list(CORE) + list(joints)].all(axis=1)


def limits(time, speed, peak, fraction=0.30):
    threshold = speed[peak] * fraction
    lo = hi = peak
    while lo > 0 and speed[lo] > threshold:
        lo -= 1
    while hi + 1 < len(time) and speed[hi] > threshold:
        hi += 1
    return (
        time[lo + 1] if speed[lo] <= threshold else np.nan,
        time[peak],
        time[hi - 1] if speed[hi] <= threshold else np.nan,
    )


def share(mask):
    return round(float(np.mean(mask)), 4)


def scalar(x):
    return round(float(x), 4) if np.isfinite(x) else None


def camera_offset(path, segment):
    import av
    import cv2

    cv2.setNumThreads(1)
    lo, hi = segment["range"]
    with av.open(path) as c:
        s = c.streams.video[0]
        s.cctx.thread_type = "AUTO"
        s.cctx.thread_count = 2
        if lo:
            c.seek(int(lo / s.time_base), stream=s)
        initial = keypoints = None
        shifts = []
        counts = []
        next_t = lo
        for frame in c.decode(video=0):
            if frame.time >= hi:
                break
            if frame.time + 1e-7 < next_t:
                continue
            next_t += 0.25
            band = frame.to_ndarray(format="gray")[: int(0.19 * frame.height)]
            if initial is None:
                initial = band
                keypoints = cv2.goodFeaturesToTrack(initial, 150, 0.01, 8)
                if keypoints is None:
                    return None
                continue
            new, ok, _ = cv2.calcOpticalFlowPyrLK(initial, band, keypoints, None)
            if new is None:
                continue
            original, ok2, _ = cv2.calcOpticalFlowPyrLK(band, initial, new, None)
            if original is None:
                continue
            valid = (ok & ok2).ravel().astype(bool) & (
                norm(original - keypoints).ravel() < 1
            )
            counts.append(int(valid.sum()))
            if valid.sum() >= 5:
                shifts.append(float(np.median(norm(new[valid] - keypoints[valid]))))
    return {
        "samples": len(counts),
        "valid": len(shifts),
        "tracked_points_p50": scalar(np.median(counts)),
        "original_points": len(keypoints),
        "max_median_motion_px": scalar(max(shifts)) if shifts else None,
    }


def stats(track):
    r = track
    xy = r.xy
    confidence = r.conf
    models = {}
    for m, label in enumerate(MODELS):
        visible = (confidence[:, m, BODY] > 0.6) & r.inside[:, m, BODY]
        models[label] = {
            "inference_ms_p50": scalar(np.median(r.cost[:, m])),
            "detected_share": share(np.isfinite(r.xy[:, m, 23, 0])),
            "all_12_visible_share": share(visible.all(axis=1)),
            "confidence_p50": {
                name: scalar(np.nanmedian(confidence[:, m, joints]))
                for name, joints in TARGETS.items()
            },
            "wrist_visible_share_LR": [share(visible[:, i]) for i in (4, 5)],
        }
    chest = r.chest - r.hip
    tilt = np.rad2deg(np.arctan2(chest[:, :, 0], -chest[:, :, 1]))
    core = r.valid()
    agreement = {}
    for name, joints in TARGETS.items():
        confident = (confidence[:, :, joints] > 0.6).all(axis=1) & r.inside[
            :, :, joints
        ].all(axis=1)
        discrepancy = r.disagreement[:, joints][confident]
        agreement[name] = {
            "observations": len(discrepancy),
            "distance_over_torso_p50_p90": quantiles(discrepancy, (0.5, 0.9)),
            "fraction_over_0.2_despite_confidence": share(discrepancy > 0.2)
            if len(discrepancy)
            else None,
        }
    masks = {}
    for minimum, tolerance in (
        (0.6, 0.2),
        (0.4, 0.2),
        (0.8, 0.2),
        (0.6, 0.1),
        (0.6, 0.3),
    ):
        qual = r.quality(minimum, tolerance)
        masks[f"{minimum:.1f}_{tolerance:.1f}"] = [
            share(r.valid((), qual)),
            share(r.valid(SIDES["L"], qual)),
            share(r.valid(SIDES["R"], qual)),
            share(r.valid(BODY, qual)),
        ]
    knees = []
    for side in (0, 1):
        a, b, c = 23 + side, 25 + side, 27 + side
        keep = r.valid((a, b, c))
        thigh = xy[:, :, a] - xy[:, :, b]
        shin = xy[:, :, c] - xy[:, :, b]
        cos = np.sum(thigh * shin, axis=2) / np.maximum(norm(thigh) * norm(shin), 1e-6)
        flex = 180 - np.rad2deg(np.arccos(np.clip(cos, -1, 1)))
        knees.append(quantiles(np.median(flex[keep], axis=1)))
    wrist = np.median(r.speed[:, :, [15, 16]], axis=1)
    both = r.valid(SIDES["L"] + SIDES["R"])
    paired = wrist[both]
    asymmetry = np.sum(np.abs(paired[:, 0] - paired[:, 1])) / max(np.sum(paired), 1e-6)
    return {
        "n": len(r.t),
        "pts_first_last": [scalar(r.t[0]), scalar(r.t[-1])],
        "derivative_frames": r.size,
        "frame_step_s": scalar(r.dt),
        "torso_px": scalar(r.length),
        "models": models,
        "model_agreement": agreement,
        "usable_share_core_L_R_body": masks,
        "relative_speed_p10_p50_p90": {
            "torso": quantiles(np.median(r.chest_speed[core], axis=1)),
            "wrist_L": quantiles(wrist[r.valid(SIDES["L"]), 0]),
            "wrist_R": quantiles(wrist[r.valid(SIDES["R"]), 1]),
        },
        "paired_wrist_frames": len(paired),
        "paired_wrist_speed_asymmetry": scalar(asymmetry) if len(paired) else None,
        "hip_image_speed_p10_p50_p90": quantiles(np.median(r.hip_speed[core], axis=1)),
        "torso_tilt_deg_p10_p50_p90": quantiles(np.median(tilt[core], axis=1)),
        "knee_flex_deg_LR_p10_p50_p90": knees,
    }


def path_time(t, speed):
    distance = np.cumsum(np.r_[0, 0.5 * (speed[:-1] + speed[1:]) * np.diff(t)])
    if distance[-1] < 1e-9:
        return np.full(3, np.nan)
    return np.interp((0.1, 0.5, 0.9), distance / distance[-1], t)


def timing(r, side, interval, offset):
    a, b = interval
    mask = (r.t >= a) & (r.t < b)
    t = r.t[mask] + offset
    joints = SIDES[side]
    ok = r.valid(joints)[mask]
    results = {
        "side": side,
        "source_s": [round(a + offset, 4), round(b + offset, 4)],
        "frames": len(t),
        "usable_frames": int(ok.sum()),
        "complete": bool(ok.all()),
    }
    speed = np.stack((r.chest_speed, *[r.speed[:, :, j] for j in joints]), axis=2)[mask]
    if not ok.all() or not len(t) or not np.isfinite(speed).all():
        results["complete"] = False
        return results
    peaks = {}
    for m, label in enumerate(MODELS):
        peak = np.argmax(speed[:, m], axis=0)
        peaks[label] = (speed[:, m], peak)
    path = []
    for s, _ in peaks.values():
        differences = path_time(t, s[:, 3]) - path_time(t, s[:, 2])
        path.append([scalar(v) for v in differences * 1000])
    results["wrist_minus_elbow_path_ms_p10_p50_p90"] = path
    lags = {}
    for fraction in (0.2, 0.3, 0.4):
        differences = []
        for label, (s, peak) in peaks.items():
            times = np.asarray([limits(t, v, p, fraction) for v, p in zip(s.T, peak)])
            if fraction == 0.3:
                results[label] = {
                    "torso_shoulder_elbow_wrist_s": [
                        [scalar(v) for v in row] for row in times
                    ],
                    "max_speed_per_s": [scalar(x) for x in np.max(s, axis=0)],
                }
            differences.append([scalar(v) for v in (times[3] - times[2]) * 1000])
        lags[f"{fraction:.1f}"] = differences
    results["wrist_minus_elbow_ms"] = lags
    results["elbow_wrist_bounds_complete"] = all(
        value is not None for model in lags["0.3"] for value in model
    )
    return results


def missing_intervals(track, which, offset):
    ok = track.valid(which)
    indices = np.flatnonzero(~ok)
    cuts = np.flatnonzero(np.diff(indices) > 1) + 1
    return [
        [
            round(float(track.t[part[0]] + offset), 4),
            round(float(track.t[part[-1]] + offset), 4),
        ]
        for part in np.split(indices, cuts)
        if len(part)
    ]


def contrast(track, row):
    a, b = row["interval"]
    wrist = SIDES[row["side"]][-1]
    selected = (track.t >= a) & (track.t < b)
    ok = selected & track.valid(SIDES[row["side"]])
    if not np.array_equal(ok, selected) or not ok.any():
        return {**row, "valid": False}
    return {
        **row,
        "valid": True,
        "frames": int(ok.sum()),
        "median_wrist_relative_speed": np.median(track.speed[ok, :, wrist], axis=0)
        .round(4)
        .tolist(),
        "median_hip_image_speed": np.median(track.hip_speed[ok], axis=0)
        .round(4)
        .tolist(),
    }


def check(row, tracks, offsets):
    k, seconds, index, note = row
    track = tracks[k]
    i = int(np.argmin(np.abs(track.t + offsets[k] - seconds)))
    return {
        "key": k,
        "source_s": scalar(track.t[i] + offsets[k]),
        "landmark": index,
        "confidence": track.conf[i, :, index].round(4).tolist(),
        "distance_over_torso": scalar(track.disagreement[i, index]),
        "observation": note,
    }


def shifted_boundaries(track, sample):
    a, b = sample["source_s"]
    peak, midpoint = [], []
    for da in (-0.05, 0.0, 0.05):
        for db in (-0.05, 0.0, 0.05):
            trial = timing(track, sample["side"], (a + da, b + db), 0)
            if not trial["complete"]:
                continue
            peak.extend(row[1] for row in trial["wrist_minus_elbow_ms"]["0.3"])
            midpoint.extend(
                row[1] for row in trial["wrist_minus_elbow_path_ms_p10_p50_p90"]
            )
    if not peak or None in midpoint:
        return None
    return {
        "n": len(peak),
        "peak_lag_ms_min_max_range": [min(peak), max(peak), scalar(np.ptp(peak))],
        "path_lag_ms_min_max_range": [
            min(midpoint),
            max(midpoint),
            scalar(np.ptp(midpoint)),
        ],
    }


def controls(directory, inputs, segment, original, cases):
    meta = json.loads((directory / "inputs.json").read_text(encoding="utf-8"))
    source = segment["source"]
    if (
        meta["models"] != inputs["models"]
        or meta["video"][source] != inputs["video"][source]
    ):
        raise ValueError("調査者は対照実験に同じ推定器と映像を使ってください。")
    w, h = meta["video"][source]["width"], meta["video"][source]["height"]
    result = {}
    for name, expected in (
        ("forward", original.t),
        ("reverse", original.t),
        ("even", original.t[::2]),
        ("odd", original.t[1::2]),
    ):
        k = segment["key"]
        cfg = dict(segment, key=f"{k}_{name}")
        track = original if name == "forward" else Track(directory, cfg, w, h)
        if not np.array_equal(track.t, expected):
            raise ValueError("調査者は対照実験の時刻列を確認してください。")
        samples = []
        for event in cases["timing"]:
            pair = [event["interval"][0], event["side"]]
            if event["key"] != k or pair not in cases["control_span"][k]:
                continue
            data = timing(track, event["side"], event["interval"], 0)
            item = {
                "source_s": data["source_s"],
                "side": data["side"],
                "complete": data["complete"],
                "frames": data["frames"],
                "usable_frames": data["usable_frames"],
                "wrist_minus_elbow_ms": data.get("wrist_minus_elbow_ms", {}).get("0.3"),
            }
            if data["complete"]:
                item["wrist_peak_s"] = [
                    data[m]["torso_shoulder_elbow_wrist_s"][3][1] for m in MODELS
                ]
                item["path_lag_ms"] = data["wrist_minus_elbow_path_ms_p10_p50_p90"]
                item["bounds_complete"] = data["elbow_wrist_bounds_complete"]
            samples.append(item)
        result[name] = {"derivative_frames": track.size, "measurements": samples}
    spread = []
    for i, event in enumerate(result["forward"]["measurements"]):
        items = [
            v["measurements"][i]
            for v in result.values()
            if v["measurements"][i]["complete"]
        ]
        lag = [row[1] for item in items for row in item["wrist_minus_elbow_ms"]]
        path = [row[1] for item in items for row in item["path_lag_ms"]]
        if lag and None not in lag and None not in path:
            spread.append(
                {
                    "source_s": event["source_s"],
                    "side": event["side"],
                    "n": len(lag),
                    "shifted_boundaries_50ms": shifted_boundaries(original, event),
                    "peak_lag_ms_min_max_range": [
                        min(lag),
                        max(lag),
                        scalar(np.ptp(lag)),
                    ],
                    "path_lag_ms_min_max_range": [
                        min(path),
                        max(path),
                        scalar(np.ptp(path)),
                    ],
                }
            )
    result["spread"] = spread
    return result


def summarize(videos, cache, control, output):
    inputs = json.loads((cache / "inputs.json").read_text(encoding="utf-8"))
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    sources = {}
    for name, src in cases["sources"].items():
        if (
            sha256((videos / name).read_bytes()).hexdigest()
            != inputs["video"][name]["sha256"]
        ):
            raise ValueError(
                "調査者は座標計算に使ったファイルの内容と対象映像が一致するかを確認してください。"
            )
        sources[name] = {**src, **inputs["video"][name]}
    tracks, offsets, clips = {}, {}, {}
    for seg in WINDOWS:
        source = sources[seg["source"]]
        k = seg["key"]
        offset = seg["offset"]
        r = Track(cache, seg, source["width"], source["height"])
        tracks[k], offsets[k] = r, offset
        clips[k] = {
            "source": seg["source"],
            "source_s": [round(t + offset, 4) for t in seg["range"]],
            "target": seg["target"],
            "purpose": seg["purpose"],
            "camera": camera_offset(videos / seg["source"], seg),
            "manual_cautions": cases["manual_cautions"][k],
            "rejected_runs_first_last_s": {
                side: missing_intervals(r, joints, offset)
                for side, joints in (("core", ()), *SIDES.items())
            },
            **stats(r),
        }
    timed = []
    for event in cases["timing"]:
        k = event["key"]
        v = timing(tracks[k], event["side"], event["interval"], offsets[k])
        timed.append({"key": k, "motion": event["motion"], **v})
    content = {
        "models_in_array_order": list(MODELS),
        "model_sha256": inputs["models"],
        "summary": {
            "all_12_visible_frames_by_model": [
                sum(
                    int(
                        ((r.conf[:, i, BODY] > 0.6) & r.inside[:, i, BODY])
                        .all(axis=1)
                        .sum()
                    )
                    for r in tracks.values()
                )
                for i in range(len(MODELS))
            ],
            "usable_frames_core_L_R_body": {
                f"{m:.1f}_{d:.1f}": [
                    sum(int(r.valid(j, r.quality(m, d)).sum()) for r in tracks.values())
                    for j in ((), SIDES["L"], SIDES["R"], BODY)
                ]
                for m, d in ((0.6, 0.2), (0.4, 0.2), (0.8, 0.2), (0.6, 0.1), (0.6, 0.3))
            },
            "timing_candidates": len(timed),
            "timing_complete": sum(int(v["complete"]) for v in timed),
            "timing_bounds_complete": sum(
                int(v.get("elbow_wrist_bounds_complete", False)) for v in timed
            ),
        },
        "sources": sources,
        "source_offset_s": offsets,
        "observed_frames_per_model": sum(len(r.t) for r in tracks.values()),
        "windows": clips,
        "timing": timed,
        "contrasts": [contrast(tracks[x["key"]], x) for x in cases["contrasts"]],
        "spot_checks": [check(x, tracks, offsets) for x in cases["spot_checks"]],
        "controls": {
            s["key"]: controls(control, inputs, s, tracks[s["key"]], cases)
            for s in WINDOWS
            if s["key"] in cases["control_span"]
        },
    }
    with output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(content, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def main():
    p = argparse.ArgumentParser(
        description="調査者は三種類の推定結果と対照実験の要約を保存します。"
    )
    p.add_argument(
        "videos", type=Path, help="調査者は映像のフォルダーを指定してください。"
    )
    p.add_argument(
        "cache",
        type=Path,
        help="調査者は通常の測定結果のフォルダーを指定してください。",
    )
    p.add_argument(
        "control", type=Path, help="調査者は対照実験のフォルダーを指定してください。"
    )
    p.add_argument(
        "output",
        type=Path,
        help="調査者は新しい JSON ファイルの出力先を指定してください。",
    )
    args = p.parse_args()
    summarize(args.videos, args.cache, args.control, args.output)


if __name__ == "__main__":
    main()
