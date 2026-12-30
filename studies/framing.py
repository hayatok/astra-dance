"""調査担当者は許諾を確認したローカルの映像専用ファイルから画角と関節の見え方を集計します。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import av
import cv2 as cv
import numpy as np
from scipy.signal import find_peaks

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from astra_dance.reference import load_estimator  # noqa: E402

# 担当者は同じ曲の練習・実演版と MV 版の順に ID を指定しました。
PAIRS = (
    ("BLACKPINK", "32si5cfrCNc", "ioNng23DkIM"),
    ("ITZY", "G_Lhkhxl8BU", "fE2h3lGlOsk"),
    ("BE:FIRST", "MIGCjK-9TDA", "mL7g54hXfhI"),
    ("FRUITS ZIPPER", "jVtD6Hg844w", "NQUo3vITjgY"),
)
START, STOP, RATE = 48, 64, 8
WIDTH, HEIGHT = 960, 540


def sources(root):
    rows = json.loads((PROJECT / "docs/research/videos.json").read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in rows}
    for artist, dance, mv in PAIRS:
        for kind, code in (("dance", dance), ("mv", mv)):
            edit = by_id[code]["editing"]
            offset = int(edit["offset"])
            stem = f"{code}_{offset}" if offset else code
            video = root / "videos" / f"{stem}.mp4"
            if not video.is_file():
                raise ValueError(f"計測処理は {video.name} を検出できません。担当者は入力先を確認してください。")
            yield artist, kind, code, offset, video


def frames(path, offset, stats):
    """処理は元映像のフレームを順に調べ、計測時刻に達した最初の画像を呼び出し側へ渡します。"""
    times, differences, areas = [], [], []
    previous = None
    index = 0
    with av.open(str(path)) as source:
        if len(source.streams.video) != 1 or source.streams.audio:
            raise ValueError("担当者は単一の映像トラックを持つ音声なしの入力を用意してください。")
        stream = source.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = 3
        fps = float(stream.average_rate)
        base = float((stream.start_time or 0) * stream.time_base)
        source.seek(int((base + START - offset) * av.time_base), backward=True)
        for frame in source.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - base + offset
            if t < START - 1e-6:
                continue
            if t >= STOP - 1e-6:
                break
            if (frame.width, frame.height) != (1920, 1080):
                raise ValueError("担当者は比較条件に合う 1920 × 1080 画素の抜粋を指定してください。")
            small = frame.reformat(width=160, height=90, format="bgr24").to_ndarray()
            if previous is not None:
                diff = cv.absdiff(small, previous).mean(axis=2)
                differences.append(float(diff.mean()))
                areas.append(float((diff > 30).mean()))
                times.append(t)
            previous = small
            if t >= START + index / RATE - 1e-6:
                if t >= START + (index + 1) / RATE - 1e-6:
                    raise ValueError("映像に欠測があります。担当者は抜粋区間と時刻を確認してください。")
                image = frame.reformat(width=WIDTH, height=HEIGHT, format="bgr24").to_ndarray()
                yield index, t, image
                index += 1
    if index != RATE * (STOP - START):
        raise ValueError("入力が短すぎます。担当者は 64 秒までの映像があることを確認してください。")
    # 処理は editing.py と同じ規則を全作品に共通の区間で使い直します。
    peaks = find_peaks(differences, height=20, prominence=12, distance=max(1, round(fps * 0.18)))[0]
    stats.update(
        fps=round(fps, 5), source_frames=len(times) + 1, samples=index,
        cut_candidates=[times[i] for i in peaks if areas[i] > 0.26],
    )


# 担当者は姿勢推定の前に、48.25 秒から 0.5 秒ごとの画像を目視で分類しました。
# F は全身、M は腰か膝まで、U は上体か顔、X は分類を保留した標本を表します。
MANUAL = {
    "32si5cfrCNc": "FFMM MFFF FFFF FFFF FFFM MMMM MMMF FFFF",
    "ioNng23DkIM": "UMMM UXMM UMFM UMMF FUUM MUUU UUUU UUUU",
    "G_Lhkhxl8BU": "FFFF FFFF FFFF FFFF FFFF FFFF FFFF FFFF",
    "fE2h3lGlOsk": "MMMF FFFM MMMF FFFM MMUM XXXF FFFM MMUU",
    "MIGCjK-9TDA": "FFFF FFFF FFFF FFFF FFFF FFFF FFFF FFFF",
    "mL7g54hXfhI": "MMMM FFMM FMMM MMMM MMXX XXXX XXXX MMMU",
    "jVtD6Hg844w": "FFFF FFFF FFFF FFFF FFFF FFFF FFFF FFFF",
    "NQUo3vITjgY": "UUUU MMMX XXUU FFFF XXXU UUMM XXMM XXXX",
}
CORE = [5, 6, 9, 10, 11, 12, 13, 14, 15, 16]
KEYS = [0, *range(5, 17)]


def percentile(x, p=0.5):
    return round(float(np.quantile(x, p)), 5) if len(x) else None


def detect(image, estimator):
    """推定器は各画像で独立に人物を選び、選択条件を変えた場合も同じ姿勢推定器を使います。"""
    boxes = np.asarray(estimator.det_model(image), dtype=float).reshape(-1, 4)
    boxes = np.clip(boxes, 0, [WIDTH, HEIGHT, WIDTH, HEIGHT])
    boxes = boxes[(boxes[:, 2:] > boxes[:, :2]).all(axis=1)]
    if not len(boxes):
        empty = np.zeros((26, 3))
        return boxes, None, empty, empty
    size = np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1))
    gap = abs((boxes[:, 2] + boxes[:, 0]) / (2 * WIDTH) - 0.5)
    primary = int(np.argmax(size / (1 + 2 * gap)))
    center = int(np.argmin(gap))

    def pose(i):
        points, scores = estimator.pose_model(image, bboxes=boxes[i:i + 1].astype(np.float32))
        a = np.column_stack((points[0], scores[0])).astype(float)
        valid = np.isfinite(a).all(axis=1) & ((a[:, :2] >= 0) & (a[:, :2] < [WIDTH, HEIGHT])).all(axis=1)
        a[~valid] = 0
        return a

    chosen = pose(primary)
    return boxes, primary == center, chosen, chosen if primary == center else pose(center)


def evidence(points, threshold=0.34):
    score = points[:, :, 2]
    visible = score >= threshold
    whole = visible[:, [0, *CORE]].all(axis=1) & (score[:, CORE].mean(axis=1) >= 0.53)
    eyes = visible[:, [0, 1, 2]].all(axis=1)
    eye_span = np.linalg.norm(points[:, 1, :2] - points[:, 2, :2], axis=1) / WIDTH
    arms = visible[:, [0, 5, 6, 9, 10]].all(axis=1)
    return whole, {
        "nose": int(visible[:, 0].sum()),
        "both_wrists": int(visible[:, 9:11].all(axis=1).sum()),
        "both_ankles": int(visible[:, 15:17].all(axis=1).sum()),
        "nose_shoulders_wrists": int(arms.sum()),
        "nose_core": int(whole.sum()),
        "face_samples": int(eyes.sum()),
        "eye_distance_p50_width": percentile(eye_span[eyes]),
    }


def outside(points, boxes):
    mask = np.ones(len(points), dtype=bool)
    for x0, y0, x1, y1 in boxes * (2 / 3):
        mask &= ((points[:, 0] < x0 - 5) | (points[:, 0] > x1 + 5)
                 | (points[:, 1] < y0 - 5) | (points[:, 1] > y1 + 5))
    return mask


def transform(a, b):
    if len(a) < 12:
        return None
    m, keep = cv.estimateAffinePartial2D(a, b, method=cv.RANSAC, ransacReprojThreshold=2.5)
    if m is None or not np.isfinite(m).all():
        return None
    valid = a[keep.ravel() != 0]
    if len(valid) < max(12, 0.60 * len(a)):
        return None
    region = (valid[:, 0] > 320).astype(int) + 2 * (valid[:, 1] > 180).astype(int)
    if len(np.unique(region)) < 3 or cv.contourArea(cv.convexHull(valid)) < 0.1 * 640 * 360:
        return None
    return m if np.linalg.norm(m[0, :2]) > 1e-5 else None


def track(prev, gray, former, boxes, allowed=None):
    first = cv.goodFeaturesToTrack(prev, 650, 0.01, 7, mask=allowed)
    if first is None or len(first) < 12:
        return None, None
    opts = dict(winSize=(21, 21), maxLevel=3)
    second, good, err = cv.calcOpticalFlowPyrLK(prev, gray, first, None, **opts)
    back, reverse, _ = cv.calcOpticalFlowPyrLK(gray, prev, second, None, **opts)
    mask = (good[:, 0] > 0) & (reverse[:, 0] > 0) & (err[:, 0] <= 18)
    mask &= np.linalg.norm((first - back)[:, 0], axis=1) <= 1.5
    mask &= ((second[:, 0] >= 0) & (second[:, 0] < [640, 360])).all(axis=1)
    a, b = first[mask, 0], second[mask, 0]
    clear = outside(a, former) & outside(b, boxes)
    return transform(a[clear], b[clear]), transform(a, b) if allowed is None else None


def background(prev, gray, former, boxes):
    """計測処理は人物領域を除く時点を変え、同じ画像から三通りの相似変換を求めます。"""
    allowed = np.full_like(prev, 255)
    for x0, y0, x1, y1 in former * (2 / 3):
        cv.rectangle(allowed, (int(x0) - 5, int(y0) - 5), (int(x1) + 5, int(y1) + 5), 0, -1)
    masked, _ = track(prev, gray, former, boxes, allowed)
    after, raw = track(prev, gray, former, boxes)
    return masked, after, raw


def bg_metrics(matrices, dt, use):
    values = []
    center = np.array([320.0, 180.0])
    for m, duration, ok in zip(matrices, dt, use, strict=True):
        if m is None or not ok:
            continue
        shift = np.linalg.norm(m[:, :2] @ center + m[:, 2] - center) / 640
        zoom = abs(np.log(np.linalg.norm(m[0, :2])))
        roll = abs(np.rad2deg(np.arctan2(m[1, 0], m[0, 0])))
        values.append(np.array([shift, zoom, roll]) / duration)
    cols = np.asarray(values).reshape(-1, 3)
    return {
        "samples": len(cols), "eligible": int(use.sum()),
        "coverage": round(len(cols) / int(use.sum()), 4) if use.any() else None,
        "center_p50_width_s": percentile(cols[:, 0]),
        "center_p90_width_s": percentile(cols[:, 0], 0.9),
        "abs_log_scale_p90_s": percentile(cols[:, 1], 0.9),
        "abs_roll_p90_deg_s": percentile(cols[:, 2], 0.9),
    }


def control():
    """処理は既知の背景変換に、別の方向へ動く矩形を重ねて推定の誤りを測ります。"""
    m = cv.getRotationMatrix2D((320, 180), 1.5, 1.015)
    m[:, 2] += [3.0, -1.0]
    use = np.ones(12, dtype=bool)
    dt = np.ones(12)
    result = {"truth": bg_metrics([m] * len(use), dt, use)}
    for width, height in ((260, 170), (448, 280)):
        rows = []
        for seed in range(len(use)):
            rng = np.random.default_rng(seed)
            gray = np.zeros((360, 640), np.uint8)
            for x, y in rng.integers([5, 5], [634, 354], (330, 2)):
                cv.circle(gray, (int(x), int(y)), 3, 170, -1)
            moved = cv.warpAffine(gray, m, (640, 360))
            left, top = 320 - width // 2, 180 - height // 2
            box = np.array([[left, top, left + width, top + height]], float) * 1.5
            obj = rng.integers(0, 256, (height, width), np.uint8)
            gray[top:top + height, left:left + width] = obj
            moved[top:top + height, left + 8:left + 8 + width] = obj
            rows.append(background(gray, moved, box, box + [12, 0, 12, 0]))
        result[f"{width}x{height}"] = {
            name: bg_metrics(items, dt, use)
            for name, items in zip(("background", "after", "including_people"), zip(*rows), strict=True)
        }
    return result


def crop_input(points):
    """処理は鼻から足首までの長さを基準にした仮想の画面で、関節が枠を越える条件を調べます。"""
    valid = evidence(points)[0] & (points[:, [7, 8], 2] >= 0.34).all(axis=1)
    bottom = points[:, 15:17, 1].max(axis=1)
    span = bottom - points[:, 0, 1]
    valid &= span >= 0.18 * HEIGHT
    mid_y = (bottom + points[:, 0, 1]) / 2
    hip_x = points[:, 11:13, 0].mean(axis=1)
    x = points[:, KEYS, 0]
    mid_x = (x.min(axis=1) + x.max(axis=1)) / 2
    y = points[:, :, 1] - mid_y[:, None]
    return np.stack([points[:, :, 0] - hip_x[:, None], points[:, :, 0] - mid_x[:, None], y],
                    axis=1)[valid] / span[valid, None, None]


def crops(data):
    results = {}
    if not len(data):
        return results
    raised = data[:, 2, 9:11].min(axis=1) < data[:, 2, 0]
    shift = abs(data[:, 0, 0] - data[:, 1, 0])
    for aspect, ratio in (("16:9", 16 / 9), ("4:5", 4 / 5), ("9:16", 9 / 16)):
        case = {
            "raised": int(raised.sum()),
            "center_shift_p90_width_068": percentile(shift * 0.68 / ratio, 0.90),
        }
        for a, name in enumerate(("hip", "extent")):
            x = abs(data[:, a, :]) / ratio
            y = abs(data[:, 2, :])
            dist = np.maximum(x, y)
            all_max = dist[:, KEYS].max(axis=1)
            wrist_max = dist[:, [9, 10]].max(axis=1)
            case[name] = {
                "joints_out": [int((all_max * r > 0.5).sum()) for r in (0.58, 0.68, 0.78)],
                "wrists_out": [int((wrist_max * r > 0.5).sum()) for r in (0.58, 0.68, 0.78)],
                "wrists_x_out_068": int((x[:, 9:11].max(axis=1) * 0.68 > 0.5).sum()),
                "raised_wrists_out_068": int(((wrist_max * 0.68 > 0.5) & raised).sum()),
                "fit_ratio_p10": percentile(0.5 / all_max, 0.10),
            }
        results[aspect] = case
    return results


def lower_edge(active_rows, poses, visible, manual, agreement):
    """処理は上下の暗い帯を推定し、両足首に必要な余白を変えて目視分類との対応を数えます。"""
    rows = np.flatnonzero(np.mean(active_rows, axis=0) >= 0.10)
    if not len(rows):
        return None
    height = int(rows[-1] + 1 - rows[0])
    ankles = poses[2::4, 15:17, 1].max(axis=1)
    margin = (rows[-1] + 1 - ankles) / height
    valid = visible[2::4]
    groups = np.asarray(list(manual))
    switched = np.asarray([a is False for a in agreement[2::4]])
    return {
        "active_height_fraction": round(height / HEIGHT, 5),
        "both_ankles_above_margin": {
            k: [int(np.count_nonzero((groups == k) & valid & (margin >= r))) for r in (0.02, 0.04, 0.06)]
            for k in "FMUX"
        },
        "primary_differs_from_central_when_valid": {
            k: int(np.count_nonzero((groups == k) & valid & switched)) for k in "FMUX"
        },
    }


def analyze(artist, kind, code, offset, path, estimator):
    metadata = {}
    poses, centers, people, agreement, times, active_rows = [], [], [], [], [], []
    masked, after, raw = [], [], []
    previous = former = None
    for _, t, image in frames(path, offset, metadata):
        boxes, same, main, center = detect(image, estimator)
        people.append(len(boxes))
        agreement.append(same)
        poses.append(main)
        centers.append(center)
        times.append(t)
        active_rows.append((cv.cvtColor(image, cv.COLOR_BGR2GRAY) > 12).mean(axis=1) >= 0.01)
        gray = cv.cvtColor(cv.resize(image, (640, 360), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
        if previous is not None:
            a, b, c = background(previous, gray, former, boxes)
            masked.append(a)
            after.append(b)
            raw.append(c)
        previous, former = gray, boxes
    times = np.asarray(times)
    poses = np.asarray(poses)
    cuts = np.asarray(metadata.pop("cut_candidates"))
    useful = np.diff(np.searchsorted(cuts, times, side="right")) == 0
    dt = np.diff(times)
    visible, pose = evidence(poses)
    manual = MANUAL[code].replace(" ", "")
    sample = visible[2::4]
    if len(manual) != len(sample) or set(manual) - set("FMUX"):
        raise ValueError("担当者は目視分類の件数と記号を確認してください。")
    counts = Counter(manual)
    match = Counter(k for k, ok in zip(manual, sample, strict=True) if ok)
    rec = {
        "artist": artist, "kind": kind, "id": code, "offset": offset, "input_sha256": digest(path),
        **metadata,
        "manual": {k: counts[k] for k in "FMUX"},
        "nose_core_at_manual_ticks": {k: match[k] for k in "FMUX"},
        "edge_test": lower_edge(active_rows, poses, visible, manual, agreement),
        "detected": int(np.count_nonzero(people)),
        "people_p50": percentile(people),
        "primary_is_center": agreement.count(True),
        "pose": pose,
        "strict": evidence(poses, 0.50)[1],
        "central": evidence(np.asarray(centers))[1],
        "change_candidates": len(cuts),
        "background": bg_metrics(masked, dt, useful),
        "after": bg_metrics(after, dt, useful),
        "including_people": bg_metrics(raw, dt, useful),
    }
    virtual = crop_input(poses) if kind == "dance" else None
    if virtual is not None:
        rec.update(crop_samples=len(virtual), crop=crops(virtual))
    return rec, virtual


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(root):
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    weights = [root / "det.onnx", root / "pose.onnx"]
    estimator = load_estimator(*weights)
    results, windows = [], []
    for record in sources(root):
        row, virtual = analyze(*record, estimator)
        results.append(row)
        if virtual is not None:
            windows.append(virtual)
        print(f"計測処理は {row['id']} の {row['samples']} 標本を調べました。", flush=True)
    all_crops = np.concatenate(windows)
    return {
        "interval_seconds": [START, STOP],
        "sample_fps": RATE, "manual_fps": 2, "crop_ratios": [0.58, 0.68, 0.78],
        "lower_edge_margins": [0.02, 0.04, 0.06],
        "versions": {pkg: version(pkg) for pkg in ("av", "numpy", "scipy", "rtmlib", "onnxruntime")},
        "opencv": cv.__version__,
        "weights_sha256": {path.name: digest(path) for path in weights},
        "synthetic_control": control(),
        "videos": results, "crop_samples": len(all_crops), "crop": crops(all_crops),
    }


def main():
    parser = argparse.ArgumentParser(description="処理は公式映像のローカル抜粋から画角と関節の見え方を計測します。")
    parser.add_argument("root", type=Path, help="担当者は videos と二つの推定モデルがある作業先を指定します。")
    parser.add_argument("output", type=Path, help="担当者は未使用の集計用 JSON のパスを指定します。")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("出力先にはファイルがあります。担当者は未使用のパスを指定してください。")
    result = run(args.root)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
