"""調査者は練習映像で動きの反復と、繰り返した後に形が変わる場面を比較します。"""

import argparse
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

if __package__:
    from . import silhouette as shape
    from .propulsion import bounds, tidy
else:
    import silhouette as shape
    from propulsion import bounds, tidy

# 調査者は既存の無音抜粋から4作品だけを再計測します。目視の範囲は報告書に記録しました。
SOURCES = {
    "I": ("G_Lhkhxl8BU.mp4", 0, "25e7fba51daad09275edc66697d173b168f7cf6a67e3ff9a46ff3455968a2150"),
    "S": ("aJ55DJE4Os4_48.mp4", 48, "be9d851abb511148565429990efa1767a4765c950f08fd91050fd69f50120cf5"),
    "A": ("jr1NX4Jo8GE_40.mp4", 40, "c7e8819f236a0cba158f0fa8e41acba3dbc9073987adde2fd7b2d3c09321ad9b"),
    "M": ("VbytAZQogH0_39.mp4", 39, "ede7a57864ef003a7fc2bf10fa7ef444a03bde62f16ec5bedb4e9aa0cb36ed18"),
}
PARTS = {
    "A1": ((6.75, 9.85), (7.91, 8.08), (8.40, 8.75)),
    "A2": ((12.72, 15.98), (13.68, 13.87), (14.25, 14.58)),
    "M1": ((0, 2.7), (0.65, 0.85), None),
    "M2": ((22.72, 26.0), (24.85, 25.05), None),
}


def verify(videos, models):
    expected = json.loads((shape.DOCS / "steps.json").read_text(encoding="utf-8"))["sources"]["models"]
    for model in shape.MODELS:
        shape.checked(models / f"{model}.task", expected[model])
    for name, _, digest in SOURCES.values():
        shape.checked(videos / name, digest)


def stream_of(clip):
    if clip.streams.audio or len(clip.streams.video) != 1:
        raise ValueError("調査者は音声を含まない1本の映像を指定してください。")
    stream = clip.streams.video[0]
    stream.codec_context.thread_count = 2
    return stream


def thumbnails(path):
    with av.open(str(path)) as clip:
        stream_of(clip)
        frames = []
        for i, frame in enumerate(clip.decode(video=0)):
            if i % 6:
                continue
            if not np.isclose(frame.time, i / 60):
                raise ValueError("調査者は毎秒60枚の映像を指定してください。")
            frames.append(
                cv2.resize(frame.to_ndarray(format="bgr24"), (192, 108), interpolation=cv2.INTER_AREA)
            )
    return np.stack(frames)


def profiles(frames):
    # 処理は冒頭と末尾の文字を避け、1秒に1枚の画像から背景色の中央値を画素ごとに求めます。
    background = np.median(frames[50:1890:10], axis=0).astype(np.uint8)
    return np.stack([np.max(cv2.absdiff(frame, background), axis=2) for frame in frames])


def features(difference, level):
    mask = difference > level
    mask[:, :22] = False
    mask[:, 100:] = False
    occupancy = mask.sum(axis=2)
    ratio = occupancy.cumsum(axis=1) / np.maximum(occupancy.sum(axis=1)[:, None], 1)
    top = np.argmax(ratio >= 0.012, axis=1)
    return occupancy, top


def similarity(v, start, end, lag):
    # 処理は各高さで時系列の平均値を引いた後、全行を並べた2区間の相関を計算します。
    ix = np.arange(round(10 * start), round(10 * end))
    a = v[ix]
    b = v[lag[:, None] + ix[None, :]]
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    dot = (a * b).sum(axis=tuple(range(1, b.ndim)))
    norm = np.linalg.norm(a) * np.linalg.norm(b.reshape(len(lag), -1), axis=1)
    if np.any(norm <= 0):
        raise ValueError("調査者は時系列に変化がある2区間を選んでください。")
    return dot / norm


def lowering(top, offset):
    # 調査者は片脚が曲がって見える2場面のそれぞれで、0.5秒後までの輪郭上端の下降幅を比較します。
    drops = []
    paired = []
    for mark in (610, 620):
        ix = mark + offset + np.arange(-1, 2)
        drops.append(float(np.median(top[ix + 5]) - np.median(top[ix])))
        paired.append(top[ix + 5] - top[ix])
    return {
        "offset_s": offset / 10,
        "drop_px": drops,
        "second_minus_first_shifted_px": bounds(paired[1] - paired[0]),
    }


def recurrence(frames):
    difference = profiles(frames)
    lag = np.arange(300, 1220)
    result = []
    for level in (24, 36, 48):
        occupancy, top = features(difference, level)
        # 処理は行ごとの画素数から選んだ時間差を固定し、高さの指標や短い区間での一致度を比べます。
        measure = similarity(occupancy, 50, 68, lag)
        best = int(lag[measure.argmax()])
        record = {"level": level, "offset_s": best / 10, "lowering": [lowering(top, i) for i in (0, best)]}
        for name, v in [("rows", occupancy), ("top", top)]:
            score = measure if name == "rows" else similarity(v, 50, 68, lag)
            tail = score[lag >= 1000]
            parts = []
            for a, b in [(51.5, 64), (60.3, 64), (64.3, 68)]:
                trials = similarity(v, a, b, best + np.arange(-1, 2))
                parts.append(
                    {"source_s": [a, b], "correlation": float(trials[1]), "shifted_range": bounds(trials)}
                )
            record[name] = {
                "correlation": float(score[lag == best][0]),
                "best_offset_s": float(lag[score.argmax()] / 10),
                "best_100s_or_later": float(tail.max()),
                "parts": parts,
            }
        result.append(record)
    return {"images": len(frames), "search_s": [30.0, 122.0], "source_s": [50.0, 68.0], "trials": result}


def floor_metrics(path):
    times = []
    values = []
    heights = []
    with av.open(str(path)) as clip:
        stream = stream_of(clip)
        clip.seek(int(17.79 / stream.time_base), stream=stream)
        for frame in clip.decode(video=0):
            if frame.time < 17.79:
                continue
            if frame.time >= 21.66:
                break
            gray = cv2.cvtColor(frame.to_ndarray(format="bgr24")[:750, 180:1740], cv2.COLOR_BGR2GRAY)
            widths = []
            tops = []
            for level in (65, 85, 105):
                mask = gray < level
                for y0 in (630, 650, 670):
                    widths.append((mask[y0:740].sum(axis=0) >= 4).mean())
                rows = mask[395:740].sum(axis=1)
                tops.append(np.searchsorted(rows.cumsum(), rows.sum() * 0.02) + 395)
            times.append(frame.time)
            values.append(widths)
            heights.append(tops)
    return np.asarray(times), np.asarray(values).T, np.asarray(heights).T


def indices(t, window):
    return np.flatnonzero((t >= window[0]) & (t < window[1]))


def floor_study(data):
    t, width, top = data
    trials = []
    widths = []
    tops = []
    for interval in ((17.8, 18.15), (18.65, 19.4), (20, 20.7), (20.92, 21.53)):
        ix = indices(t, interval)
        w = np.median(width[:, ix], axis=1)
        y = np.median(top[:, ix], axis=1)
        trials.append(
            {
                "local_s": list(interval),
                "images": len(ix),
                "fraction": bounds(w),
                "central_band": bounds(w[1::3]),
            }
        )
        widths.append(w)
        tops.append(y)
    changes = []
    for a, b in [(0, 1), (1, 2), (2, 3)]:
        changes.append(
            {
                "from": a,
                "to": b,
                "fraction_change": bounds(widths[b] - widths[a]),
                "top_change_px": bounds(tops[b] - tops[a]),
            }
        )
    return {"trials": trials, "paired_changes": changes}


def pose(k, videos, models, temp):
    start, end = PARTS[k][0]
    x0, x1 = (0.2, 0.8) if k.startswith("A") else (0, 1)
    spec = {"range": [start, end], "track": [[start, x0], [end, x0]], "window": [0, x1 - x0, 0, 1]}
    rows = list(shape.video_rows(videos / SOURCES[k[0]][0], spec))
    if k.startswith("M"):
        rows = rows[::2]
    records = []
    t = np.asarray([row[0] for row in rows])
    for direction, rev in [("forward", False), ("reverse", True)]:
        for model in shape.MODELS:
            target = temp / f"{k}_{direction}.{model}.npz"
            shape.infer(rows[::-1] if rev else rows, models / (model + ".task"), target, reverse=rev)
            with np.load(target, allow_pickle=False) as data:
                if not np.array_equal(t, data["seconds"]):
                    raise ValueError("調査者は正順と逆順の測定対象を同じ画像に揃えてください。")
                records.append(data["xyvp"])
    p = np.stack(records)
    return t, p, shape.torso_length(p[:2])


def quality(t, p, h, window, points):
    q = p[:, indices(t, window)][:, :, points]
    score = q[..., 2:].min(axis=(0, 2, 3))
    spread = (
        np.max(
            [shape.norm(q[a, :, :, :2] - q[b, :, :, :2]) for a, b in combinations(range(len(p)), 2)],
            axis=(0, 2),
        )
        / h
    )
    valid = (score > 0.6) & (spread <= 0.20)
    return {
        "local_s": list(window),
        "images": len(score),
        "valid": int(valid.sum()),
        "min_score": float(score.min()),
        "max_gap_h": float(spread.max()),
    }


def solo(k, data):
    t, p, h = data
    track, window, turn = PARTS[k]
    ids = [11, 12, 13, 14]
    if turn is None:
        ids.extend([23, 24, 27, 28])
    check = quality(t, p, h, window, ids)
    result = {"tracking_local_s": list(track), "torso_px": h, "quality": check}
    if turn is not None:
        result["turn_quality"] = quality(t, p, h, turn, ids)
        return result
    if check["images"] != check["valid"]:
        raise ValueError("調査者は両肘と足首を判別できる画像を見直してください。")
    xy = p[..., :2] / h
    elbows = xy[:, :, 11:13, 1] - xy[:, :, 13:15, 1]
    ankles = xy[:, :, 27:29]
    hip = xy[:, :, 23:25].mean(axis=2)
    # 処理は正面を向いた人物の画面右側の足首から、画面左側の足首の横位置を引きます。
    if np.any(ankles[:, indices(t, window), 0, 0] <= ankles[:, indices(t, window), 1, 0]):
        raise ValueError("調査者は足首の重なりと踊り手の向きを確認してください。")
    metrics = {
        "lower_elbow_over_shoulder": np.min(elbows, axis=-1),
        "higher_elbow_over_shoulder": np.max(elbows, axis=-1),
        "elbow_width": np.abs(xy[:, :, 13, 0] - xy[:, :, 14, 0]),
        "ankle_width": ankles[:, :, 0, 0] - ankles[:, :, 1, 0],
        "right_ankle_up": ankles[:, :, 1, 1] - ankles[:, :, 0, 1],
        "hip_from_ankles": hip[..., 0] - ankles[..., 0].mean(axis=-1),
    }
    result["median_h"] = {
        name: bounds(np.median(v[:, indices(t, window)], axis=1)) for name, v in metrics.items()
    }
    return result


def report(frames, floor, poses):
    sources = {
        k: {"file": file, "offset_s": offset, "sha256": digest}
        for k, (file, offset, digest) in SOURCES.items()
    }
    return tidy(
        {
            "sources": sources,
            "I": recurrence(frames),
            "S": floor_study(floor),
            "solo": {k: solo(k, poses[k]) for k in PARTS},
        }
    )


def main():
    parser = argparse.ArgumentParser(description="調査者は4作品で反復する場面の形と変化を再計測します。")
    parser.add_argument("videos", type=Path, help="調査者は既存の無音映像のフォルダーを指定します。")
    parser.add_argument(
        "models", type=Path, help="調査者は先行調査と同じ推定器を含むフォルダーを指定します。"
    )
    parser.add_argument("output", type=Path, help="調査者はリポジトリ外の新しい集計ファイル名を指定します。")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("調査者は既存のフォルダーに新しい出力名を指定してください。")
    verify(args.videos, args.models)
    cv2.setNumThreads(1)
    frames = thumbnails(args.videos / SOURCES["I"][0])
    floor = floor_metrics(args.videos / SOURCES["S"][0])
    with TemporaryDirectory(dir=args.output.parent) as folder:
        poses = {k: pose(k, args.videos, args.models, Path(folder)) for k in PARTS}
        result = report(frames, floor, poses)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
