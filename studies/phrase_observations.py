"""調査者は実演の推定値と、生成した動作の各区間から左右の手の動く方向を集計します。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from astra_dance import __version__
from astra_dance.reference import norm, summarize


def spread(values):
    lower, upper = np.percentile(values, [10, 90])
    return round(float(upper - lower), 4)


def measure(xy, t, reliable, angle):
    """処理は既存の解析器が認めた連続区間を使い、腰に対する両手首の方向を比較します。"""
    if len(t) < 5 or t.ndim != 1 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("担当者は時刻が増加する 5 標本以上の記録を指定してください。")
    fps = 1.0 / np.median(np.diff(t))
    reasons = ["" if ok else "confidence" for ok in reliable]
    summary = summarize(xy, np.ones(xy.shape[:2]), t, reasons, fps)
    report = {"usable_fraction": summary["usable_fraction"], "values": None}
    if not summary["motion"]:
        return report

    # 解析器は連続区間の端をミリ秒に丸めて返すため、処理は元の最も近い標本を使います。
    def nearest(second):
        i = int(np.searchsorted(t, second))
        return min((max(0, i - 1), min(len(t) - 1, i)), key=lambda k: abs(t[k] - second))

    spans = [(nearest(a), nearest(b) + 1) for a, b in summary["accepted_s"]]
    keep = np.zeros(len(t), dtype=bool)
    for a, b in spans:
        keep[a:b] = True
    shoulders = xy[keep, 5:7].mean(axis=1)
    scale = np.median(norm(shoulders - xy[keep, 11:13].mean(axis=1)))
    centers, velocities = [], []
    for a, b in spans:
        area = gaussian_filter1d(xy[a:b] / scale, max(0.55, 0.055 * fps), axis=0, mode="nearest")
        hip = area[:, 11:13].mean(axis=1)
        wrists = area[:, 9:11] - hip[:, None]
        centers.append(wrists.mean(axis=1))
        velocities.append(np.gradient(wrists, t[a:b], axis=0)[1:-1])
    center = np.concatenate(centers)
    v = np.concatenate(velocities)
    # 処理は静止中の丸め誤差を除くため、既存の解析器と同じ桁数で左右の速さを順位付けします。
    lengths = norm(v)
    speeds = np.round(lengths, 4)
    mean_speed = speeds.mean(axis=1)
    median = np.median(mean_speed)
    fast = mean_speed > median
    together = fast & (speeds.min(axis=1) >= 0.5 * speeds.max(axis=1))
    cosine = (v[:, 0] * v[:, 1]).sum(axis=1) / np.maximum(lengths.prod(axis=1), 1e-10)
    bound = np.cos(np.deg2rad(angle))
    same = int((together & (cosine > bound)).sum())
    opposite = int((together & (cosine < -bound)).sum())
    total = int(fast.sum())
    high = np.percentile(mean_speed, 90)
    motion = summary["motion"]
    report["values"] = {
        "velocity_samples": len(speeds),
        "fast_samples": total,
        "similar_speed_samples": int(together.sum()),
        "same_direction_samples": same,
        "opposite_direction_samples": opposite,
        "same_direction_fraction": round(same / total, 5) if total else None,
        "opposite_direction_fraction": round(opposite / total, 5) if total else None,
        "wrist_mid_x_spread": spread(center[:, 0]),
        "wrist_mid_y_spread": spread(center[:, 1]),
        "hand_height_gap_p50": motion["hand_height_gap_p50"],
        "hip_y_spread": motion["hip_y_spread"],
        "shoulder_speed_p75": motion["speed_p75"]["shoulder"],
        "torso_tilt_p90_deg": motion["torso_tilt_p90_deg"],
        "wrist_speed_p50": round(float(median), 4),
        "wrist_speed_p90": round(float(high), 4),
        "wrist_speed_ratio": round(float(high / median), 4) if median > 0.01 else None,
    }
    return report


def from_pose(path, confidence, angle):
    with np.load(path, allow_pickle=False) as archive:
        t = np.asarray(archive["seconds"], dtype=float)
        poses = np.asarray(archive["xyvp"], dtype=float)
    if poses.shape != (len(t), 33, 4):
        raise ValueError("担当者は、各時刻で 33 点の座標と二つの信頼指標を持つ記録を指定してください。")
    p = np.full((len(t), 26, 4), np.nan)
    p[:, [0, *range(5, 17)]] = poses[:, [0, *range(11, 17), *range(23, 29)]]
    core = p[:, [5, 6, 9, 10, 11, 12, 13, 14, 15, 16]]
    ok = np.isfinite(core).all(axis=(1, 2)) & (core[:, :, 2:] > confidence).all(axis=(1, 2))
    ok &= norm(p[:, 5:7, :2].mean(axis=1) - p[:, 11:13, :2].mean(axis=1)) > 0
    return {"source": path.name, **measure(p[..., :2], t, ok, angle)}


def from_motion(path, angle):
    motion = json.loads(path.read_text(encoding="utf-8-sig"))
    score = motion["plan"]["score"]
    times = np.arange(motion["frames"]) / motion["fps"]
    pos = motion["positions"]
    # 処理は評価器と同様に、左右と上下の位置を正面へ投影し、足首と手首の代表点を使います。
    p = np.zeros((len(times), 26, 2))
    p[:, 0] = np.asarray(pos["face"])[:, [0, 2]] * [1, -1]
    for i, role in enumerate(("upper_arm", "forearm", "hand", "thigh", "shin", "foot")):
        for j, side in enumerate("lr"):
            p[:, 5 + 2 * i + j] = np.asarray(pos[side + "_" + role])[:, [0, 2]] * [1, -1]
    rows = []
    for section in score["sections"]:
        start, end = section["start"], section["end"]
        if end - start != 8:
            continue
        t0, t1 = score["times"][start], score["times"][end]
        use = (times >= t0) & (times < t1)
        values = measure(p[use], times[use], np.ones(use.sum(), dtype=bool), angle)
        rows.append({"start": start, "role": section["role"], **values})
    return {"source": path.name, "sections": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", nargs="+", type=Path, default=[], help="担当者は姿勢推定の NPZ を選びます。")
    parser.add_argument("--motion", nargs="+", type=Path, default=[], help="担当者は動作の JSON を選びます。")
    parser.add_argument("--confidence", type=float, default=0.6, help="担当者は信頼指標の下限を選びます。")
    parser.add_argument("--angle", type=float, default=60, help="担当者は同方向とみなす角度の上限を度で選びます。")
    parser.add_argument("-o", "--out", required=True, type=Path, help="担当者は新しい JSON の保存先を指定します。")
    args = parser.parse_args()
    if not args.pose and not args.motion:
        parser.error("担当者は --pose または --motion に一つ以上の入力を指定してください。")
    if not 0 <= args.confidence < 1 or not 0 < args.angle <= 90:
        parser.error("担当者は信頼指標に 0 以上 1 未満、角度に 0 より大きく 90 以下の値を指定してください。")
    try:
        data = {
            "astra_version": __version__,
            "confidence": args.confidence,
            "angle": args.angle,
            "poses": [from_pose(p, args.confidence, args.angle) for p in args.pose],
            "motions": [from_motion(p, args.angle) for p in args.motion],
        }
        raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(raw + "\n")
    except (OSError, KeyError, ValueError, IndexError, TypeError) as error:
        parser.error(f"集計処理が停止しました。担当者は記録の形式と出力先を確認してください。{error}")


if __name__ == "__main__":
    main()
