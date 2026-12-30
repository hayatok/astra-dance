"""調査処理は手元の映像と推定モデルから、手の向きと指の形の比較結果だけを保存します。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import av
import mediapipe as mp
import numpy as np

SOURCES = {
    "M": {
        "id": "VbytAZQogH0",
        "title": 'TWICE(트와이스) MOMO "FANCY" Dance Video',
        "publisher": "TWICE",
        "genre": "K-POP",
        "view": "調査者は縦長の固定カメラに正面を向いて踊る一人を対象にしました。",
        "file": "VbytAZQogH0_39.mp4",
        "offset": 39,
        "size": [1080, 1920],
        "rate": [60000, 1001],
        "ranges": [(0, 80), (120, 210), (360, 451), (576, 632), (1110, 1185), (1198, 1246), (1314, 1415)],
    },
    "J": {
        "id": "jr1NX4Jo8GE",
        "title": "【まなこ】金曜日のおはよう 踊ってみた",
        "publisher": "まなこ",
        "genre": "J-POP",
        "view": "調査者は屋外の固定カメラに正面を向いて踊る一人を対象にしました。",
        "file": "jr1NX4Jo8GE_40.mp4",
        "offset": 40,
        "size": [1280, 720],
        "rate": [30000, 1001],
        "ranges": [(222, 283), (313, 378), (393, 430)],
    },
}
SIDES = ("l", "r")


def as_image(rgb):
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def norm(x):
    return float(np.linalg.norm(x))


def angle(a, b):
    return float(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)))


def positions(keys, w, h):
    return np.array([(p.x * w, p.y * h) for p in keys])


def box(shape, center, size):
    x, y = np.round(center - size / 2).astype(int)
    x = int(np.clip(x, 0, shape[1] - size))
    y = int(np.clip(y, 0, shape[0] - size))
    return x, y


def candidate(rgb, hand, joints, vis, index, scale):
    e, w = joints[[index - 2, index]]
    center = 0.5 * (w + joints[[index + 2, index + 4]].mean(axis=0))
    size = int(min(min(rgb.shape[:2]), max(96, round(scale * 1.22))))
    x, y = box(rgb.shape, center, size)
    result = hand.detect(as_image(rgb[y : y + size, x : x + size]))
    rec = {
        "elbow": e.tolist(),
        "wrist": w.tolist(),
        "center": center.tolist(),
        "visibility": min(vis[index], vis[index - 2]),
        "pose_angle": angle(w - e, joints[[index + 2, index + 4]].mean(axis=0) - w),
    }
    if not result.hand_landmarks:
        rec["reason"] = "missing"
        return rec
    points = [positions(p, size, size) + (x, y) for p in result.hand_landmarks]
    k = min(range(len(points)), key=lambda i: norm(points[i][0] - w))
    p = points[k]
    fore = p[0] - e
    palm = p[9] - p[0]
    finger = []
    for j in (5, 9, 13, 17):
        chain = p[j : j + 4]
        length = float(np.linalg.norm(np.diff(chain, axis=0), axis=1).sum())
        finger.append(norm(chain[3] - chain[0]) / max(1e-8, length))
    rec.update(
        palm_angle=angle(fore, palm),
        wrist_error=norm(p[0] - w) / scale,
        forearm=norm(fore) / scale,
        palm=norm(palm) / scale,
        ratio=finger,
        hand=p.tolist(),
        side=result.handedness[k][0].category_name,
        side_score=result.handedness[k][0].score,
    )
    return rec


def measure(rgb, pose, hand, frame):
    h, w = rgb.shape[:2]
    result = pose.detect(as_image(rgb))
    if not result.pose_landmarks:
        return {"i": frame, "hands": {s: {"reason": "body"} for s in SIDES}}
    keys = result.pose_landmarks[0]
    joints = positions(keys, w, h)
    scale = norm(joints[[11, 12]].mean(axis=0) - joints[[23, 24]].mean(axis=0))
    if scale < 64:
        raise ValueError("調査者は肩から腰までの距離が画像上で十分に長い映像を指定してください。")
    vis = [p.visibility for p in keys]
    hands = {s: candidate(rgb, hand, joints, vis, i, scale) for s, i in zip(SIDES, (15, 16), strict=True)}
    return {"i": frame, "hands": hands, "scale": scale}


def stream(path, spec):
    with av.open(str(path)) as src:
        if len(src.streams.video) != 1 or len(src.streams.audio) != 0:
            raise ValueError("調査者は音声を含まない映像専用のファイルを指定してください。")
        track = src.streams.video[0]
        track.cctx.thread_count = 1
        fps = track.average_rate
        if [fps.numerator, fps.denominator] != spec["rate"] or [track.cctx.width, track.cctx.height] != spec[
            "size"
        ]:
            raise ValueError("調査者は記録した解像度とフレームレートを確認してください。")
        spans = spec["ranges"]
        for i, f in enumerate(src.decode(track)):
            if i >= spans[-1][1]:
                break
            if any(start <= i < stop for start, stop in spans):
                yield i, f.to_ndarray(format="rgb24")


def inference(source, spec, pose_path, hand_path):
    task = mp.tasks.vision
    options = mp.tasks.BaseOptions
    body_options = task.PoseLandmarkerOptions(base_options=options(model_asset_path=str(pose_path)))
    hand_options = task.HandLandmarkerOptions(
        base_options=options(model_asset_path=str(hand_path)), num_hands=2
    )
    with (
        task.PoseLandmarker.create_from_options(body_options) as body,
        task.HandLandmarker.create_from_options(hand_options) as hands,
    ):
        result = [measure(rgb, body, hands, i) for i, rgb in stream(source, spec)]
    if len(result) != sum(b - a for a, b in spec["ranges"]):
        raise ValueError("指定された抜粋の長さが不足しています。調査者は入力区間を確認してください。")
    return result


# 調査者は画面で手の位置を確認した区間を比較に使います。終了位置は区間に含めません。
WINDOWS = {
    "M": {
        "overhead_a": (35, 56),
        "chest": (149, 164),
        "face": (378, 389),
        "overhead_b": (402, 426),
        "lower": (1130, 1153),
        "one_high": (1216, 1235),
        "one_eye": (1375, 1383),
    },
    "J": {
        "spread": (223, 242),
        "down_closed": (347, 352),
        "up_closed": (356, 366),
        "cross_low": (395, 407),
        "high": (409, 416),
    },
}

# 調査者は方眼を重ねた画像で肘、手首、中指の付け根を読み、方向差を約 5 度刻みに丸めました。
MANUAL = {
    "M": {45: [-55, 85], 155: [-60, 75], 420: [-60, 70], 1233: [-75, None], 1379: [10, 5]},
    "J": {240: [-10, 15], 360: [-10, 25], 410: [-5, 15]},
}
VISUAL = {
    "M": {
        "fingers": [
            (367, 372, "調査者には、両手の指が内側へまとまった形に見えました。"),
            (
                373,
                378,
                "調査者は移動中の指の輪郭のぶれを確認しました。調査者は開いた瞬間を決めませんでした。",
            ),
            (
                378,
                389,
                "両手の爪がカメラの側に見えました。踊り手は指を揃えて伸ばしたまま、肘を内側へ寄せました。",
            ),
            (
                402,
                426,
                "踊り手は両手の指を分け、両方の指先を外側へ向けました。調査者は奥側の指の本数や個々の曲げを確定できませんでした。",
            ),
            (1216, 1235, "踊り手は右手を頭上に置き、左前腕を体の前で横切らせました。"),
            (1357, 1380, "調査者は額の前の右の掌と、親指側の開きからのぞく目を確認しました。"),
        ],
        "omitted": "調査者は左手が後頭部や体の後ろに隠れる区間、腕が交差して左右を区別しにくい区間、動きのぶれが大きい区間を集計対象から外しました。",
    },
    "J": {
        "fingers": [
            (
                225,
                242,
                "踊り手は腕を開き、手の先を前腕と近い向きに伸ばしました。背景が明るく、調査者は指先の輪郭を一部しか判別できませんでした。",
            ),
            (347, 352, "調査者には、踊り手の両手が腰の脇で指を握った形に見えました。"),
            (352, 356, "両手が肩の近くへ移動しました。推定器はその途中の手を見失いました。"),
            (
                356,
                366,
                "調査者には、踊り手が両手を顔の横に上げても指を曲げた形を保っているように見えました。",
            ),
            (409, 416, "踊り手は頭の上へ向けて両腕を伸ばし、親指を開きました。"),
        ],
        "omitted": "調査者は踊り手がカメラへ背を向ける時間帯、腕を顔や胴の前に重ねる時間帯、背景と指先が重なって読めない時間帯を集計対象から外しました。",
    },
}


def accept_hand(h, err_limit=0.14):
    if "reason" in h:
        return h["reason"]
    if h["visibility"] < 0.65:
        return "body_confidence"
    if h["wrist_error"] > err_limit:
        return "wrist_disagreement"
    if h["forearm"] < 0.30:
        return "foreshortened_arm"
    if h["palm"] < 0.09:
        return "foreshortened_hand"
    return ""


def reason(r, err_limit=0.14):
    hs = r["hands"]
    for side in SIDES:
        issue = accept_hand(hs[side], err_limit)
        if issue:
            return issue
    if norm(np.subtract(hs["l"]["hand"][0], hs["r"]["hand"][0])) < 0.16 * r["scale"]:
        return "overlap"
    return ""


def interval(spec, a, b):
    rate = spec["rate"][1] / spec["rate"][0]
    return {"samples": [a, b], "source_seconds": [spec["offset"] + i * rate for i in (a, b)]}


def quartile(v):
    return np.quantile(v, [0.25, 0.5, 0.75]).tolist() if len(v) else None


def loss(rows):
    from collections import Counter

    return dict(Counter(reason(r) or "ok" for r in rows))


def counts(rows, limit):
    data = [[h["palm_angle"] for h in r["hands"].values()] for r in rows]
    n = len(data)
    both = sum(min(abs(x), abs(y)) >= limit for x, y in data)
    neither = sum(max(abs(x), abs(y)) < limit for x, y in data)
    mirror = sum(min(abs(x), abs(y)) >= limit and x * y < 0 for x, y in data)
    return {
        "both": both,
        "one": n - both - neither,
        "neither": neither,
        "both_fraction": both / n if n else None,
        "both_opposite_signs": mirror,
    }


def apparent_width(h):
    """集計処理は、画面上の手の長さに対する直交方向の指の付け根間隔を求めます。"""
    p = np.asarray(h["hand"])
    axis = p[9] - p[0]
    edge = p[17] - p[5]
    return abs(axis[0] * edge[1] - axis[1] * edge[0]) / max(axis @ axis, 1e-8)


def summary(rows):
    ok = [r for r in rows if not reason(r)]
    hs = [h for r in ok for h in r["hands"].values()]
    mismatch = sum(h["side"][:1].lower() != s for r in ok for s, h in r["hands"].items())
    by_side = {}
    for s in SIDES:
        v = [r["hands"][s] for r in ok]
        by_side[s] = {
            "angle_abs_deg": quartile([abs(h["palm_angle"]) for h in v]),
            "fingers_chord_ratio": quartile([median(h["ratio"]) for h in v]),
            "apparent_width": quartile([apparent_width(h) for h in v]),
            "visibility_min": min((h["visibility"] for h in v), default=None),
        }
    return {
        "input": len(rows),
        "paired": len(ok),
        "excluded_or_used": loss(rows),
        "body_visibility": quartile([h["visibility"] for h in hs]),
        "wrist_offset": quartile([h["wrist_error"] for h in hs]),
        "side_label_disagreements": mismatch,
        "side": by_side,
        "angle_thresholds": {str(k): counts(ok, k) for k in [20, 30, 40]},
    }


def manual_check(label, frames):
    data = []
    for i, pair in MANUAL[label].items():
        for m, s in zip(pair, ("r", "l"), strict=True):
            if m is None:
                continue
            h = frames[i]["hands"][s]
            row = {"sample": i, "side": s, "manual_deg": m, "reason": accept_hand(h) or "ok"}
            if "palm_angle" in h:
                row.update(palm_deg=h["palm_angle"], pose_only_deg=h["pose_angle"])
            data.append(row)
    return data


def timing(frames, fps):
    # 調査者は両手を続けて読めた最初の区間内で、高さと画面上の角度の極値を調べました。
    start, end = 402, 418
    rows = [frames[i] for i in range(start, end)]
    if any(reason(r) for r in rows):
        return {"samples": [start, end], "status": "incomplete"}

    def peaks(v, width):
        z = np.median(np.lib.stride_tricks.sliding_window_view(v, width), axis=-1)
        return [int(k + start + width // 2) for k in np.flatnonzero(z == z.max())]

    result = {"samples": [start, end], "status": "ok"}
    for s in SIDES:
        hs = [r["hands"][s] for r in rows]
        height = [-h["hand"][0][1] for h in hs]
        bend = [abs(h["palm_angle"]) for h in hs]
        output = {}
        for w in [1, 3, 5]:
            a = peaks(height, w)
            b = peaks(bend, w)
            output[str(w)] = {
                "top": a,
                "direction": b,
                "gap_ms": [(min(b) - max(a)) * 1000 / fps, (max(b) - min(a)) * 1000 / fps],
            }
        result[s] = output
    return result


def face_turn(frames):
    selected = [frames[i] for i in (379, 386)]
    if any(reason(r) for r in selected):
        return None
    result = {}
    for s in SIDES:
        a, b = [r["hands"][s] for r in selected]
        scale = median(r["scale"] for r in selected)
        result[s] = {
            "projected_deg": [a["palm_angle"], b["palm_angle"]],
            "elbow_displacement": norm(np.subtract(a["elbow"], b["elbow"])) / scale,
            "wrist_displacement": norm(np.subtract(a["hand"][0], b["hand"][0])) / scale,
        }
    return result


def aggregate(label, spec, records):
    frames = {r["i"]: r for r in records}
    windows = {}
    chosen = []
    for name, (a, b) in WINDOWS[label].items():
        subset = [frames[i] for i in range(a, b)]
        chosen.extend(subset)
        wins = summary(subset)
        windows[name] = {
            **interval(spec, a, b),
            **wins,
            "accepted_samples": [r["i"] for r in subset if not reason(r)],
        }
    sensitivity = {}
    for limit in (0.10, 0.14, 0.18):
        ok = [r for r in chosen if not reason(r, limit)]
        sensitivity[str(limit)] = {"paired": len(ok), **counts(ok, 30)}
    samples = []
    for idx in [370, 379, 383, 386, 420, 1233, 1359, 1379] if label == "M" else [240, 347, 352, 360, 410]:
        r = frames[idx]
        data = {"sample": idx, "status": reason(r) or "ok"}
        for s, h in r["hands"].items():
            if "hand" in h:
                data[s] = {
                    "reason": accept_hand(h) or "ok",
                    "side": h["side"],
                    "side_score": h["side_score"],
                    "finger_chord_ratios": h["ratio"],
                    "angle_deg": h["palm_angle"],
                }
        samples.append(data)
    result = {
        "id": spec["id"],
        "title": spec["title"],
        "publisher": spec["publisher"],
        "genre": spec["genre"],
        "view": spec["view"],
        "url": "https://www.youtube.com/watch?v=" + spec["id"],
        "size": spec["size"],
        "rate": spec["rate"],
        "offset": spec["offset"],
        "scanned": [interval(spec, a, b) for a, b in spec["ranges"]],
        "screening": {
            "input": len(records),
            "before_visual_review": loss(records),
            "outside_windows": len(records) - len(chosen),
        },
        "observations": VISUAL[label],
        "windows": windows,
        "selected": summary(chosen),
        "wrist_sensitivity": sensitivity,
        "manual": manual_check(label, frames),
        "examples": samples,
    }
    if label == "M":
        result["face_alignment_379_386"] = face_turn(frames)
        result["peak_timing"] = timing(frames, spec["rate"][0] / spec["rate"][1])
    return result


def compact(val):
    if isinstance(val, dict):
        return {k: compact(v) for k, v in val.items()}
    if isinstance(val, (tuple, list)):
        return [compact(x) for x in val]
    if isinstance(val, float):
        return round(val, 5)
    return val


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect(inputs, pose, hand, data):
    import platform
    from importlib.metadata import version

    clips = {}
    for label, spec in SOURCES.items():
        clips[label] = aggregate(label, spec, data[label])
        clips[label]["sha256"] = digest(inputs / spec["file"])
    manual = [e for clip in clips.values() for e in clip["manual"] if e["reason"] == "ok"]
    comparison = {}
    for field in ["palm_deg", "pose_only_deg"]:
        errors = [abs(e[field] - e["manual_deg"]) for e in manual]
        comparison[field] = {
            "n": len(errors),
            "absolute_difference_deg": quartile(errors),
            "disagree_at_30": sum((abs(e[field]) >= 30) != (abs(e["manual_deg"]) >= 30) for e in manual),
        }
    return compact(
        {
            "schema": "astra.hands/1",
            "runtime": {
                "python": platform.python_version(),
                **{k: version(k) for k in ("mediapipe", "numpy", "av")},
            },
            "models": {"pose_full": digest(pose), "hand_full": digest(hand)},
            "manual_comparison": comparison,
            "clips": clips,
        }
    )


def run():
    parser = argparse.ArgumentParser(
        description="集計処理は許諾済みの映像専用の抜粋と二つのローカルモデルから手の向きを集計します。"
    )
    parser.add_argument(
        "inputs", type=Path, help="担当者は記録と同じ二つの抜粋が入ったディレクトリを指定してください。"
    )
    parser.add_argument("pose", type=Path, help="担当者は Pose Landmarker Full のモデルを指定してください。")
    parser.add_argument("hand", type=Path, help="担当者は Hand Landmarker Full のモデルを指定してください。")
    parser.add_argument("out", type=Path, help="担当者は集計結果の新規ファイル名を指定してください。")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("担当者は作成済みの集計結果と異なる出力先を指定してください。")
    expected = {
        "M": "ede7a57864ef003a7fc2bf10fa7ef444a03bde62f16ec5bedb4e9aa0cb36ed18",
        "J": "c7e8819f236a0cba158f0fa8e41acba3dbc9073987adde2fd7b2d3c09321ad9b",
    }
    data = {}
    for label, spec in SOURCES.items():
        path = args.inputs / spec["file"]
        if digest(path) != expected[label]:
            raise ValueError(
                "映像の識別値が目視記録と異なります。担当者は同じ抜粋を指定するか、別の映像で対象区間と目視記録を作り直してください。"
            )
        data[label] = inference(path, spec, args.pose, args.hand)
    report = collect(args.inputs, args.pose, args.hand, data)
    with args.out.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    run()
