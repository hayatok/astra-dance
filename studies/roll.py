"""調査者は既存の映像から靴の前後の離地順と、画面上の靴底の傾きを再集計します。"""

import argparse
import json
from collections import Counter
from pathlib import Path

import av
import cv2
import numpy as np

if __package__:
    from .step_study import LABELS, MODELS, WINDOWS, compact, load, verify
else:
    from step_study import LABELS, MODELS, WINDOWS, compact, load, verify


# 調査者は各区間の先頭を 0 として、靴のかかと、つま先の順に離地の候補範囲を指定しました。
# None は判読不能を示します。片端の開始だけが None の場合、調査者は既に浮いた状態を確認しました。
LATERAL = {
    "I2L297": ((None, 287), (300, 303)),
    "I3L106": ((108, 111), (112, 117)),
    "I3L143": ((138, 141), (142, 146)),
    "I4L286": ((284, 287), (286, 294)),
}
UNKNOWN = {
    "I3R243": "frontal",
    "I3R367": "overlap",
    "I3L427": "overlap",
    "I4R17": "frontal",
    "I4L286": "timing",
    "N1R20": "trouser",
    "N1R65": "no_gap",
    "M1L20": "overlap",
    "M1L379": "frontal",
    "M1L1190": "edge",
    "M1L1330": "frontal",
    "M1cross": "overlap",
}
# 調査者は左右へ踏み出す例と、靴が横から見える補助例を別々に扱います。
SIDE = {
    "I2fore": ((None, 20), (34, 37)),
    "I2jump": ((None, 80), (90, 93)),
    "M1in": ((760, 765), (751, 754)),
    "M1cross": ((786, 790), (790, 794)),
    "M1lift": ((806, 808), (813, 817)),
}
SUPPLEMENT = {
    "I2fore": (15, 39),
    "I2jump": (66, 101),
    "I2bend": (132, 172),
    "M1in": (737, 773),
    "M1cross": (784, 803),
    "M1lift": (796, 836),
}

# 各行は固定した切り出し範囲、探索する列と開始行と明るさ、靴先の向き、比較区間を指定します。
# 調査者は角度を測る基準区間を各行の先頭に記録しました。
REGIONS = {
    "I2jump": ((1428, 790, 130, 114), (20, 91, 44, 127), 1, {"base": (75, 77), "rise": (87, 89)}),
    "I2bend": ((1468, 793, 123, 112), (9, 85, 41, 125), 1, {"base": (135, 145), "rise": (157, 161)}),
    "I3L106": ((490, 811, 157, 112), (56, 117, 41, 116), -1, {"base": (97, 107), "lift": (113, 115)}),
    "I3L143": ((427, 811, 150, 112), (62, 125, 41, 116), -1, {"base": (129, 137), "lift": (143, 145)}),
    "M1in": ((200, 1467, 340, 205), (76, 181, 103, 185), -1, {"base": (741, 750), "rise": (757, 760)}),
    "M1lift": (
        (504, 1443, 285, 211),
        (45, 211, 82, 185),
        -1,
        {
            "base": (800, 805),
            "cycle": (806, 821),
            "rise": (811, 813),
            "lift": (813, 817),
            "clear": (818, 818),
            "lower": (823, 826),
            "settled": (829, 834),
        },
    ),
}


def source_time(t, interval):
    return [float(t[i]) if i is not None else None for i in interval] if interval else None


def order(t, heel, toe, pad=0):
    if heel is None or toe is None:
        return {"class": "unknown"}
    for first, last, label in ((heel, toe, "heel_first"), (toe, heel, "toe_first")):
        if last[0] is None or first[1] + pad >= last[0] - pad:
            continue
        lower = t[last[0] - pad] - t[first[1] + pad]
        upper = None if first[0] is None else float((t[last[1] + pad] - t[first[0] - pad]) * 1000)
        return {"class": label, "lead_ms": [float(lower * 1000), upper]}
    # 調査者は両端が明瞭で同じ連続2フレーム内に離れた場合だけ足裏全体の離地候補を認めます。
    together = pad == 0 and heel == toe and heel[0] is not None and heel[1] == heel[0] + 1
    return {"class": "whole" if together else "unknown"}


def annotate(name, t):
    heel, toe = LATERAL.get(name, SIDE.get(name, (None, None)))
    if name in LABELS:
        _, lo, hi, _, _, _ = LABELS[name]
        scope = (lo, hi)
    else:
        scope = SUPPLEMENT[name]
    note = {
        "scope_s": source_time(t, scope),
        "heel_s": source_time(t, heel),
        "toe_s": source_time(t, toe),
        **order(t, heel, toe),
        "padded": order(t, heel, toe, 1),
    }
    if name in UNKNOWN:
        note["reason"] = UNKNOWN[name]
    if name == "M1lift":
        note["landing"] = {
            "heel_s": source_time(t, (826, 829)),
            "toe_s": source_time(t, (819, 821)),
            **order(t, (826, 829), (819, 821)),
            "padded": order(t, (826, 829), (819, 821), 1),
        }
    return note


def crop_frames(path, t, offset, windows):
    selected = {
        i: (name, bounds)
        for name, (bounds, _, _, slots) in windows.items()
        for lo, hi in slots.values()
        for i in range(lo, hi + 1)
    }
    images = {name: {} for name in windows}
    if not selected:
        return images
    with av.open(str(path)) as video:
        if video.streams.audio or len(video.streams.video) != 1:
            raise ValueError("調査者は音声がない単独の映像トラックを指定してください。")
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        video.seek(int((t[min(selected)] - offset) / stream.time_base), stream=stream)
        for frame in video.decode(video=0):
            stamp = frame.time + offset
            if stamp > t[max(selected)] + 1e-6:
                break
            i = int(np.argmin(abs(t - stamp)))
            if i in selected and abs(t[i] - stamp) < 1e-6:
                name, (x, y, w, h) = selected[i]
                crop = frame.to_ndarray(format="bgr24")[y : y + h, x : x + w]
                if crop.shape[:2] != (h, w):
                    raise ValueError("調査者は切り出し範囲と映像の解像度を照合してください。")
                images[name][i] = crop.copy()
    if sum(map(len, images.values())) != len(selected):
        raise ValueError("調査者は映像の表示時刻と保存した推定結果を照合してください。")
    return images


def fit_edge(gray, band, sign, adjust=0, sep=3):
    """処理は靴底に対応する明るさの変化を各列で探し、離れた列を結ぶ直線の傾きの中央値を使います。"""
    x0, x1, y0, minimum = band
    above = gray[y0 - sep : -2 * sep, x0:x1]
    below = gray[y0 + sep :, x0:x1]
    gradient = above - below
    mask = (above > minimum + adjust) & (gradient >= 9)
    keep = mask.any(axis=0)
    x = np.arange(x0, x1)[keep]
    y = np.argmax(np.where(mask, gradient, 0), axis=0)[keep] + y0
    distance = x[None, :] - x[:, None]
    far = distance > (x1 - x0) * 0.25
    if len(x) < 8 or far.sum() < 10:
        raise ValueError("調査者は靴底の両端が見えるか確認し、探索範囲を見直してください。")
    m = np.median((y[None, :] - y[:, None])[far] / distance[far])
    residual = y - m * x
    return (
        float(-sign * np.degrees(np.arctan(m))),
        float(np.median(abs(residual - np.median(residual)))),
        len(x),
    )


def triplet(v):
    return [float(np.min(v)), float(np.median(v)), float(np.max(v))]


def pose_angle(pair):
    width = abs(pair[:, :, 0, 0] - pair[:, :, 1, 0])
    return width, np.degrees(np.arctan2(pair[:, :, 0, 1] - pair[:, :, 1, 1], width))


def pose(p, lo, hi, bounds):
    x, y, w, h = bounds
    # 処理は本人の右のかかとと足先の推定点を使い、見えている靴から外れた推定も別に数えます。
    pair = p[:, lo : hi + 1, [30, 32], :]
    center = pair[:, :, :, :2].mean(axis=2)
    inside = (
        (center[:, :, 0] >= x)
        & (center[:, :, 0] < x + w)
        & (center[:, :, 1] >= y)
        & (center[:, :, 1] < y + h)
    )
    width, angle = pose_angle(pair)
    return {
        "n": int(inside.size),
        "outside": int((~inside).sum()),
        "min_confidence": float(pair[:, :, :, 2:].min()),
        "width_px_p50": np.median(width, axis=1).tolist(),
        "tilt_deg_p50": np.median(angle, axis=1).tolist(),
        "tilt_deg_span": np.ptp(angle, axis=1).tolist(),
    }


def analyze(name, t, p, images):
    bounds, band, sign, phases = REGIONS[name]
    estimates = {}
    for i, crop in images.items():
        gray = cv2.GaussianBlur(crop.astype("float32").mean(axis=-1), (5, 5), 1)
        estimates[i] = [fit_edge(gray, band, sign, adj, sep) for adj in (-5, 0, 5) for sep in (2, 3, 4)]
    result = {}
    base = None
    for phase, (lo, hi) in phases.items():
        rows = np.array([estimates[i] for i in range(lo, hi + 1)])
        angles = rows[:, :, 0]
        medians = np.median(angles, axis=0)
        if base is None:
            base = medians
        result[phase] = {
            "source_s": source_time(t, (lo, hi)),
            "tilt_deg": triplet(angles[:, 4]),
            "tilt_span_deg": float(np.ptp(angles[:, 4])),
            "change_deg": float(medians[4] - base[4]),
            "change_sensitivity_deg": triplet(medians - base),
            "fit_mad_px": float(np.median(rows[:, 4, 1])),
            "columns_min": int(np.min(rows[:, 4, 2])),
            "pose": pose(p, lo, hi, bounds),
        }
    if name == "M1lift":
        # 処理はかかとの離地候補からつま先の再接地候補までの間に靴底の傾きが最小となる時刻を探します。
        lo, hi = phases["cycle"]
        angles = np.array([estimates[i] for i in range(lo, hi + 1)])[:, :, 0]
        peak = np.argmin(angles, axis=0)
        _, pose_angles = pose_angle(p[:, lo : hi + 1, [30, 32], :])
        result["cycle"]["most_down"] = {
            "source_s": float(t[lo + peak[4]]),
            "tilt_deg": float(angles[peak[4], 4]),
            "sensitivity_s": triplet(t[lo + peak]),
            "pose_s": t[lo + np.argmin(pose_angles, axis=1)].tolist(),
        }
    return result


def measure(videos, normal):
    cv2.setNumThreads(1)
    earlier = Path(__file__).resolve().parents[1] / "docs/research/steps.json"
    source = json.loads(earlier.read_text(encoding="utf-8"))["sources"]
    if source != json.loads((normal / "inputs.json").read_text(encoding="utf-8")):
        raise ValueError("調査者は横への踏み出しの調査に使った映像と推定結果を指定してください。")
    checked = set()
    steps, side, angles = {}, {}, {}
    frontal = control = None
    for clip in WINDOWS:
        key, path = clip["key"], videos / clip["source"]
        if path not in checked:
            verify(path, source["video"][clip["source"]])
            checked.add(path)
        if key not in {"I2", "I3", "I4", "N1", "M1"}:
            continue
        t, p = load(normal, clip)
        steps.update({name: annotate(name, t) for name in LABELS if name[:2] == key})
        side.update({name: annotate(name, t) for name in SIDE if name[:2] == key})
        regions = {name: config for name, config in REGIONS.items() if name[:2] == key}
        frames = crop_frames(path, t, clip["offset"], regions)
        for name, images in frames.items():
            angles[name] = analyze(name, t, p, images)
        if key == "M1":
            frontal = {
                "source_s": source_time(t, (1178, 1187)),
                "pose": pose(p, 1178, 1187, (443, 1429, 246, 210)),
            }
        if key == "I2":
            control = {
                "source_s": source_time(t, SUPPLEMENT["I2bend"]),
                "heel_s": source_time(t, (146, 150)),
                "toe_s": None,
            }

    def counts(data):
        return {
            "original": dict(Counter(row["class"] for row in data.values())),
            "padded": dict(Counter(row["padded"]["class"] for row in data.values())),
        }

    return {
        "model_order": list(MODELS),
        "lateral_counts": counts(steps),
        "side_counts": counts(side),
        "lateral": steps,
        "side": side,
        "toe_stays_visible": control,
        "angles": angles,
        "frontal": frontal,
    }


def main():
    parser = argparse.ArgumentParser(description="調査者は靴の両端が浮く順序と画面上の傾きを再集計します。")
    parser.add_argument("videos", type=Path, help="調査者は映像専用ファイルのフォルダーを指定してください。")
    parser.add_argument(
        "normal", type=Path, help="調査者は正順で計算した姿勢推定結果のフォルダーを指定してください。"
    )
    parser.add_argument(
        "output", type=Path, help="調査者は集計結果を保存する新しいファイル名を指定してください。"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("調査者は既存の結果を保護するために新しいファイル名を指定してください。")
    data = compact(measure(args.videos, args.normal))
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
