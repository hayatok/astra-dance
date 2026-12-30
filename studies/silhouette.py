"""調査者は定点映像の見せ場とその前後で、身体各部の広がりと人物の輪郭を比較します。"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import mediapipe as mp
import numpy as np

if __package__:
    from .pose.extract import WINDOWS, crop_bounds, infer, video_rows
else:
    from pose.extract import WINDOWS, crop_bounds, infer, video_rows

DOCS = Path(__file__).resolve().parents[1] / "docs/research"
EXTRA = {
    "A": (
        "jr1NX4Jo8GE_40.mp4",
        9.2,
        14.75,
        (0.255, 0.775, 0, 1),
        "c7e8819f236a0cba158f0fa8e41acba3dbc9073987adde2fd7b2d3c09321ad9b",
    ),
    "B": (
        "aWJqUqC0s6w_48.mp4",
        11.6,
        16.2,
        (0.224, 0.35, 0.308, 0.73),
        "5e8503ab92ff56b61cdff5f78de90f19a66a73287bbe5cc18048aca0a7b81a9f",
    ),
    "E": (
        "jVtD6Hg844w_40.mp4",
        10.95,
        16.6,
        (0.066, 0.315, 0.23, 1.0),
        "778906a67187b07c87bd28ca60fd7f1046e845ceb75727f9dd54163e7a34bba3",
    ),
}
# 調査者は見せ場の前後を目視で選び、各抜粋内での再生秒を記録しました。
SCENES = {
    "I3": {
        "diagonal": {"prepare": 113.183, "side": 114.02, "high": 114.533, "close": 114.867},
        "lower": {"prepare": 116.033, "low": 116.450, "recover": 116.900},
    },
    "M1": {
        "bend": {"prepare": 7.15, "lean": 8.080, "recover": 9.19},
        "rise": {"low": 24.015, "high": 24.61, "open_leg": 24.893, "release": 25.54},
    },
    "A": {
        "head": {"prepare": 10.92, "accent": 11.33, "release": 11.88},
        "elbows": {"cross": 13.083, "wide": 13.5, "high": 13.85, "turn": 14.17},
    },
    "B": {
        "point": {"prepare": 12.933, "open": 13.28, "hold": 13.613, "fold": 15.020},
    },
    "E": {
        "hold": {"prepare": 11.95, "start": 12.80, "end": 15.36, "close": 15.94},
    },
}
# 調査者は映像の上端と重なる指先や、後列の人物と重なるマスクを面積の比較から外します。
CAUTIONS = {
    ("A", "elbows", "high"): "image_edge",
    ("A", "elbows", "turn"): "profile",
    ("M1", "bend", "lean"): "profile",
    ("M1", "bend", "recover"): "profile",
    ("B", "point", "hold"): "back_row",
    ("B", "point", "fold"): "back_row",
    ("E", "hold", "start"): "back_row",
    ("E", "hold", "close"): "back_row",
}
MODELS = ("full", "heavy")
LANDMARKS = (0, 2, 5, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
OUTLINE = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


def description(key):
    if key not in EXTRA:
        return next(c for c in WINDOWS if c["key"] == key)
    source, begin, end, (x, x1, y, y1), _ = EXTRA[key]
    return {
        "key": key,
        "source": source,
        "range": [begin, end],
        "offset": int(source[12:-4]),
        "track": [[begin, x], [end, x]],
        "window": [0, x1 - x, y, y1],
    }


def checked(path, sha):
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"調査者は記録と同一の入力 {path.name} を用意してください。")


def read_pose(segment, videos, models, normal, temp):
    times = None
    positions = []
    key = segment["key"]
    for kind in MODELS:
        filename = f"{key}.{kind}.npz"
        if key in EXTRA:
            target = temp / filename
            infer(video_rows(videos / segment["source"], segment), models / (kind + ".task"), target)
        else:
            target = normal / filename
        with np.load(target, allow_pickle=False) as data:
            t = data["seconds"]
            if times is not None and not np.array_equal(times, t):
                raise ValueError("調査者は同じ表示時刻のフレームを使って姿勢を再推定してください。")
            times = t
            positions.append(data["xyvp"])
    if np.ptp(np.diff(times)) > 0.0001 or not np.all(np.diff(times) > 0):
        raise ValueError("調査者は等間隔で欠落のない区間を指定してください。")
    return times, np.stack(positions)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def torso_length(p):
    a = (p[:, :, 11, :2] + p[:, :, 12, :2]) / 2
    b = (p[:, :, 23, :2] + p[:, :, 24, :2]) / 2
    good = p[:, :, [11, 12, 23, 24], 2:].min(axis=(2, 3)) > 0.6
    if not good.any():
        raise ValueError("調査者は両肩と左右の股関節が見える区間を指定してください。")
    return float(np.median(norm(a - b)[good]))


def proportions(p, h):
    """処理は測定に必要な点の見えやすさと、二つの推定器の位置の差を検査します。"""
    xy = p[:, :, :, :2] / h
    scores = np.median(p[:, :, :, 2:].min(axis=-1), axis=1).min(axis=0)
    error = np.median(norm(xy[0] - xy[1]), axis=0)
    valid = (scores > 0.6) & (error <= 0.20)
    points = {k: xy[:, :, k] for k in LANDMARKS}
    shoulders = (points[11] + points[12]) / 2
    pelvis = (points[23] + points[24]) / 2

    def value(keys, array):
        if not all(valid[k] for k in keys) or not np.all(np.isfinite(array)):
            return None
        return float(np.median(array))

    def span(a, b):
        return value((a, b), abs(points[a][..., 0] - points[b][..., 0]))

    def angle(a, b, minimum):
        # 処理は画面右側が低い線を正とし、投影した線が短い場合は角度を保留します。
        dx, dy = np.moveaxis(points[a] - points[b], -1, 0)
        theta = np.degrees(np.arctan2(dy * np.sign(dx), abs(dx)))
        if np.median(abs(dx), axis=1).min() < minimum or abs(np.diff(np.median(theta, axis=1))[0]) > 12:
            return None
        return value((a, b), theta)

    lean = shoulders - pelvis
    wrists = xy[:, :, 15:17, :]
    reach = norm(wrists - xy[:, :, 11:13, :])
    hands = (11, 12, 15, 16)
    heights = shoulders[:, :, None, 1] - wrists[..., 1]
    ankles = xy[:, :, 27:29, :]
    area = None
    if valid[list(OUTLINE)].all():
        points_xy = xy[:, :, OUTLINE, :].reshape(-1, len(OUTLINE), 2)
        area = float(np.median([cv2.contourArea(cv2.convexHull(v.astype("float32"))) for v in points_xy]))
    return {
        "rejected": [k for k in LANDMARKS if not valid[k]],
        "min_detection": float(scores[list(LANDMARKS)].min()),
        "max_difference_h": float(error[list(LANDMARKS)].max()),
        "lean_deg": value((11, 12, 23, 24), np.degrees(np.arctan2(lean[..., 0], -lean[..., 1]))),
        "shoulder_deg": angle(11, 12, 0.20),
        "hip_deg": angle(23, 24, 0.15),
        "eye_deg": angle(2, 5, 0.09),
        "nose_from_shoulders_x": value((0, 11, 12), points[0][..., 0] - shoulders[..., 0]),
        "nose_from_hips_x": value((0, 23, 24), points[0][..., 0] - pelvis[..., 0]),
        "shoulders_above_hips": value((11, 12, 23, 24), -lean[..., 1]),
        "hips_above_lower_ankle": value((23, 24, 27, 28), ankles[..., 1].max(axis=-1) - pelvis[..., 1]),
        "elbow_width": span(13, 14),
        "hand_width": span(15, 16),
        "hand_high": value(hands, heights.max(axis=-1)),
        "hand_low": value(hands, heights.min(axis=-1)),
        "hand_center_from_hips_x": value((23, 24, 15, 16), wrists[..., 0].mean(axis=-1) - pelvis[..., 0]),
        "reach_short": value(hands, reach.min(axis=-1)),
        "reach_long": value(hands, reach.max(axis=-1)),
        "knee_width": span(25, 26),
        "ankle_width": span(27, 28),
        "ankle_gap_y": value((27, 28), abs(points[27][..., 1] - points[28][..., 1])),
        "joint_hull_h2": area,
    }


def raised(t, p, h, lo, hi):
    """処理は両手首が肩中点より高い状態の最長継続時間を、三つの高さで比較します。"""
    q = p[:, lo : hi + 1, [11, 12, 15, 16], :]
    valid = (q[..., 2:].min(axis=(0, 2, 3)) > 0.6) & (
        norm(q[0, ..., :2] - q[1, ..., :2]).max(axis=1) <= 0.20 * h
    )
    height = (q[:, :, :2, 1].mean(axis=2) - q[:, :, 2:, 1].max(axis=2)).min(axis=0) / h
    lengths = []
    for goal in (0.30, 0.40, 0.50):
        hits = valid & (height >= goal)
        endpoints = np.flatnonzero(np.diff(np.r_[False, hits, False]))
        longest = max((b - a for a, b in endpoints.reshape(-1, 2)), default=0)
        lengths.append(float(longest * np.median(np.diff(t))))
    return {"n": len(valid), "valid": int(valid.sum()), "longest_s": lengths}


def frames(path, segment, times, indices):
    with av.open(str(path)) as container:
        if container.streams.audio or len(container.streams.video) != 1:
            raise ValueError("調査者は音声トラックのない単独の映像を指定してください。")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        container.seek(int(times[min(indices)] / stream.time_base), stream=stream)
        for frame in container.decode(video=0):
            t = frame.time
            if t > times[max(indices)] + 1.0e-6:
                break
            i = int(np.argmin(abs(times - t)))
            if i not in indices or abs(times[i] - t) > 1.0e-6:
                continue
            x, x1, y, y1 = crop_bounds(segment, t, frame.width, frame.height)
            yield i, np.ascontiguousarray(frame.to_ndarray(format="rgb24")[y:y1, x:x1])


def mask_shape(mask, threshold, h):
    # 処理は最大の連結領域を取り、輪郭全体を囲む凸多角形と人物領域との差を求めます。
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > threshold).astype("uint8"), connectivity=8
    )
    if count < 2:
        return None
    selected = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    body = (labels == selected).astype("uint8")
    y, x = np.where(body)
    hull = cv2.convexHull(cv2.findNonZero(body))
    polygon = np.zeros_like(body)
    cv2.fillConvexPoly(polygon, hull, 1)
    area = int(polygon.sum())

    def width(a):
        lo, hi = np.quantile(a, [0.005, 0.995])
        return float((hi - lo) / h)

    border = x.min() == 0 or y.min() == 0 or x.max() == body.shape[1] - 1 or y.max() == body.shape[0] - 1
    return {
        "width": width(x),
        "height": width(y),
        "hull_h2": float(area / h**2),
        "empty_fraction": 1 - len(x) / area,
        "border": bool(border),
    }


def detector(weights):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=weights.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        num_poses=1,
        output_segmentation_masks=True,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def silhouettes(path, segment, t, indices, h, tracker):
    results = {}
    for i, rgb in frames(path, segment, t, indices):
        result = tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.segmentation_masks:
            results[i] = [None] * 3
            continue
        mask = result.segmentation_masks[0].numpy_view()
        results[i] = [mask_shape(mask, q, h) for q in (0.35, 0.5, 0.65)]
    if set(results) != set(indices):
        raise ValueError("調査者は推定結果と同じ表示時刻を持つ映像ファイルを指定してください。")
    return results


def image_summary(images, i, step, caution):
    trials = [v for j in (i - step, i, i + step) for v in images[j] if v]
    base = images[i][1]
    if base is None:
        return {"usable": False, "trials": len(trials)}
    ranges = {
        k: [min(v[k] for v in trials), max(v[k] for v in trials)]
        for k in ("height", "width", "hull_h2", "empty_fraction")
    }
    return {
        **base,
        "trials": len(trials),
        "ranges": ranges,
        "usable": not base["border"] and caution not in {"image_edge", "back_row"} and len(trials) == 9,
    }


def collect(segment, paths, tracker):
    videos, models, normal, temp = paths
    key = segment["key"]
    source = videos / segment["source"]
    t, p = read_pose(segment, videos, models, normal, temp)
    h = torso_length(p)
    step = max(1, round(1 / 30 / np.median(np.diff(t))))
    chosen = {
        (scene, name): int(np.argmin(abs(t - time)))
        for scene, refs in SCENES[key].items()
        for name, time in refs.items()
    }
    indices = {idx + delta for idx in chosen.values() for delta in (-step, 0, step)}
    images = silhouettes(source, segment, t, indices, h, tracker)
    scenes = {}
    for (scene, name), idx in chosen.items():
        caution = CAUTIONS.get((key, scene, name))
        select = abs(t - t[idx]) <= 0.051
        record = {
            "local_s": float(t[idx]),
            "source_s": float(t[idx] + segment["offset"]),
            "caution": caution,
            "samples": int(select.sum()),
            "pose": proportions(p[:, select], h),
            "image": image_summary(images, idx, step, caution),
        }
        scenes.setdefault(scene, {})[name] = record
    return {
        "source": source.name,
        "offset": segment["offset"],
        "measurement_frames": len(t),
        "silhouette_frames": len(images),
        "h_px": h,
        "scenes": scenes,
        "hands_up": {
            scene: raised(t, p, h, chosen[scene, next(iter(refs))], chosen[scene, next(reversed(refs))])
            for scene, refs in SCENES[key].items()
        },
    }


def verify(videos, models, normal):
    known = json.loads((DOCS / "steps.json").read_text(encoding="utf-8"))["sources"]
    inputs = json.loads((normal / "inputs.json").read_text(encoding="utf-8"))
    for name in MODELS:
        expected = known["models"][name]
        if inputs["models"].get(name) != expected:
            raise ValueError("調査者は既存の研究と同じ姿勢推定器の出力を指定してください。")
        checked(models / (name + ".task"), expected)
    for key in SCENES:
        name = description(key)["source"]
        if key in EXTRA:
            expected = EXTRA[key][-1]
        else:
            if inputs["video"].get(name) != known["video"][name]:
                raise ValueError(f"調査者は区間 {key} の推定に用いた入力を確認してください。")
            expected = known["video"][name]["sha256"]
        checked(videos / name, expected)


def tidy(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: tidy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [tidy(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(
        description="調査者は見せ場の前後で全身の輪郭と関節の配置を再集計します。"
    )
    parser.add_argument(
        "videos", type=Path, help="調査者は調査用の映像を保管したフォルダーを指定してください。"
    )
    parser.add_argument(
        "models", type=Path, help="調査者は full.task と heavy.task を含むフォルダーを指定してください。"
    )
    parser.add_argument(
        "normal", type=Path, help="調査者は I3 と M1 の正順の姿勢推定結果を含むフォルダーを指定してください。"
    )
    parser.add_argument(
        "output", type=Path, help="調査者は集計結果を書き込む新しいファイル名を指定してください。"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("調査者は既存の集計を保護するため新しい出力名を指定してください。")
    cv2.setNumThreads(1)
    verify(args.videos, args.models, args.normal)
    with TemporaryDirectory(dir=args.output.parent) as folder, detector(args.models / "full.task") as tracker:
        paths = (args.videos, args.models, args.normal, Path(folder))
        result = {k: collect(description(k), paths, tracker) for k in SCENES}
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(tidy(result), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
