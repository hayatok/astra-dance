"""調査者は既存の姿勢推定と離地候補の目視記録から、横に踏み出す前の腰の移動量を比較します。"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import av
import cv2
import numpy as np

WINDOWS = json.loads((Path(__file__).parent / "pose/windows.json").read_text(encoding="utf-8"))
MODELS = ("lite", "full", "heavy")

# 調査者は各区間の先頭を 0 として、靴の変化、離地候補の両端、再接地候補の両端を記録しました。
# 最後の値は、調査者が反対の靴の静止を確認した範囲の始点です。調査者は注釈の根拠を steps.md に示します。
LABELS = {
    "I2L297": (299, 300, 303, 308, 311, 287),
    "I3L106": (110, 112, 117, 119, 122, 106),
    "I3L143": (141, 142, 146, 149, 153, 135),
    "I3R243": (244, 247, 250, 255, 258, 241),
    "I3R367": (365, 366, 370, 381, 385, 362),
    "I3L427": (425, 428, 431, 441, 444, 398),
    "I4R17": (16, 16, 25, 28, 31, 6),
    "I4L286": (284, 286, 294, 298, 302, 275),
    "N1R20": (18, 18, 20, 24, 27, 10),
    "N1R65": (63, 64, 68, 68, 71, 60),
    "M1L20": (20, 21, 26, 31, 34, 15),
    "M1L379": (378, 379, 383, 391, 395, 371),
    "M1L1190": (1188, 1192, 1197, 1200, 1205, 1157),
    "M1L1330": (1329, 1331, 1336, 1343, 1347, 1329),
}
EXCLUDED = {
    "overlap": "I2R237 I3R193 I4R250 N1R41 N1R83 N2L55",
    "pivot": "I2L258 I3R451 I3R481 I3R511",
    "boundary": "I4L2 N1L0 N2R0",
    "both": "I3R60 M1R1398 M1L1414",
    "sagittal": "M1R752 M1R791 M1L808",
    "kneeling": "M1L864 M1L931 M1L955",
    "kick": "M1R1475",
}


def load(cache, clip, reverse=False):
    tag = clip["key"] + ("_reverse" if reverse else "")
    values, times = [], None
    for model in MODELS:
        with np.load(cache / f"{tag}.{model}.npz", allow_pickle=False) as data:
            current = data["seconds"]
            if times is not None and not np.array_equal(current, times):
                raise ValueError("調査者は全推定器に同一のフレーム時刻を使ってください。")
            times = current
            values.append(data["xyvp"])
    if np.ptp(np.diff(times)) > 0.0001 or not np.all(np.diff(times) > 0):
        raise ValueError("調査者は抜けのない等間隔のフレームで再計算してください。")
    return times + clip["offset"], np.stack(values)


def torso_length(p):
    ok = p[:, :, [11, 12, 23, 24], 2:].min(axis=(2, 3)) > 0.60
    shoulder = p[:, :, 11:13, :2].mean(axis=2)
    hip = p[:, :, 23:25, :2].mean(axis=2)
    return float(np.median(np.linalg.norm(shoulder - hip, axis=2)[ok]))


def candidates(key, t, p, length):
    ankles = np.nanmedian(p[:, :, 27:29, 0], axis=0) / length
    size = round(0.25 / np.median(np.diff(t)))
    for j, sign in enumerate((1, -1)):
        shift = sign * (ankles[size:, j] - ankles[:-size, j])
        other = abs(ankles[size:, 1 - j] - ankles[:-size, 1 - j])
        width = sign * (ankles[size:, j] - ankles[size:, 1 - j])
        hits = np.flatnonzero((shift >= 0.24) & (other <= 0.15) & (width >= 0.25))
        for group in np.split(hits, np.flatnonzero(np.diff(hits) > round(0.75 * size)) + 1):
            if len(group):
                i = group[np.argmax(shift[group] - other[group])]
                name = key + "RL"[j] + str(i)
                yield name, [float(t[group[0]]), float(t[group[-1] + size])]


def verify(path, record):
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != record["sha256"]:
        raise ValueError("映像が記録と異なります。調査者は推定に使ったファイルを指定してください。")


def frames(path, t, offset, indices):
    out = {}
    if not indices:
        return out
    with av.open(str(path)) as video:
        if video.streams.audio or len(video.streams.video) != 1:
            raise ValueError("調査者は映像トラックだけを含むファイルを指定してください。")
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        video.seek(int((t[min(indices)] - offset) / stream.time_base), stream=stream)
        for frame in video.decode(video=0):
            stamp = frame.time + offset
            i = np.argmin(abs(t - stamp))
            if i in indices and abs(t[i] - stamp) < 0.000001:
                out[i] = cv2.cvtColor(frame.to_ndarray(format="bgr24"), cv2.COLOR_BGR2GRAY)
            elif stamp > t[max(indices)]:
                break
    if set(out) != indices:
        raise ValueError("調査者は映像と姿勢推定の表示時刻が一致するか確認してください。")
    return out


def flow(x, y, w, h, start, end):
    left, right = round(x - 2 * w), round(x + 2 * w)
    top, bottom = round(y - 3 * h), round(y + 3 * h)
    a, b = [frame[top:bottom, left:right] for frame in (start, end)]
    mask = np.zeros(a.shape, dtype=np.uint8)
    mask[round(h * 2) : round(h * 4), round(w) : round(w * 3)] = 255
    points = cv2.goodFeaturesToTrack(a, 48, 0.01, minDistance=3, mask=mask)
    if points is None:
        return {"n": 0, "dx_px": None}
    options = {"winSize": (17, 17), "maxLevel": 3}
    moved, st1, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, **options)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, **options)
    keep = ((st1 & st2).astype(bool) & (np.linalg.norm(points - back, axis=2) < 1))[:, 0]
    dx = (moved - points)[keep, 0, 0]
    return {"n": len(dx), "dx_px": float(np.median(dx)) if len(dx) >= 4 else None}


def check_features(p, length, a, b, foot, images):
    xa, ya = np.median(p[:, a, 23:25, :2].mean(axis=1), axis=0)
    xs, ys = np.median(p[:, a, foot, :2], axis=0)
    pair = images[a], images[b]
    return {
        "belt": flow(xa, ya - 0.235 * length, 0.26 * length, 0.12 * length, *pair),
        "hip": flow(xa, ya - 0.06 * length, 0.23 * length, 0.13 * length, *pair),
        "shoe": flow(xs, ys + 0.15 * length, 0.14 * length, 0.10 * length, *pair),
    }


def reliability(clip, meta, p, t, length, a, b):
    # 処理は足首と腰の位置そのものを使います。処理は時間微分に必要な前後の標本を要求しません。
    x = p[:, a : b + 1][:, :, [23, 24, 27, 28], :]
    samples = np.asarray(clip["track"])
    center = np.interp(t[a : b + 1] - clip["offset"], samples[:, 0], samples[:, 1])
    left, right, top, bottom = clip["window"]
    lo = np.rint((center - left) * meta["width"])
    hi = np.rint((center + right) * meta["width"])
    inside = (
        (x[..., 0] >= lo[None, :, None])
        & (x[..., 0] < hi[None, :, None])
        & (x[..., 1] >= round(top * meta["height"]))
        & (x[..., 1] < round(bottom * meta["height"]))
    )
    conf = x[..., 2:].min()
    gap = np.linalg.norm(x[..., :2] - x[[1, 2, 0], ..., :2], axis=-1).max() / length
    return {
        "min_confidence": float(conf),
        "max_gap_torso": float(gap),
        "inside": bool(inside.all()),
        "pass": bool(inside.all() and conf > 0.60 and gap <= 0.20),
    }


def stats(v):
    return [float(np.min(v)), float(np.median(v)), float(np.max(v))]


def check_start(x, foot, t, lo, hi, length, ratio, still=None):
    span = round(0.24 / np.median(np.diff(t)))
    leads = []
    tested = 0
    for end in range(lo, hi + 1):
        start = end - span
        stop = end + 1
        if still is not None:
            start = max(start, still[0])
            stop = still[1]
        if start + 1 >= stop or t[stop - 1] - t[start + 1] < 0.05 - 1e-8:
            continue
        tested += len(x)
        d = np.abs(x[:, start:stop] - foot[:, end, None])
        for hits in d[:, :1] - d >= ratio * length:
            changes = np.diff(np.r_[0, hits, 0])
            for i, j in zip(np.where(changes == 1)[0], np.where(changes == -1)[0]):
                if t[start + j - 1] - t[start + i] >= 0.05 - 1e-8:
                    leads.append(1000 * (t[end] - t[start + i]))
                    break
    return {
        "n": len(leads),
        "cases": tested,
        "lead_ms": stats(leads) if leads else None,
    }


def comparisons(p, t, length, start, lo, hi, foot, stable, images=None):
    # 処理は各離地候補時刻に測った足首位置をそれ以前の腰にも適用し、足首自身の移動の影響を分けます。
    dt = np.median(np.diff(t))
    x = p[:, :, 23:25, 0].mean(axis=2)
    z = p[:, :, foot, 0]
    center = (lo + hi) // 2
    b = np.arange(lo, hi + 1)
    n = round(0.13 / dt)
    a = b - n
    scale = 100 / length

    def fixed(first, last, ref):
        return (abs(x[:, first] - z[:, ref]) - abs(x[:, last] - z[:, ref])) * scale

    out = {
        "before_change_130": stats(fixed([start - 1 - n], [start - 1], b)),
        "fixed_130": stats(fixed(a, b, b)),
        "moving_130": stats((abs(x[:, a] - z[:, a]) - abs(x[:, b] - z[:, b])) * scale),
        "early_130": stats(fixed(a - n, a, b)),
    }
    if images is None:
        return out

    wider = np.arange(lo - 1, hi + 2)
    out.update(
        fixed_80=stats(fixed(b - round(0.08 / dt), b, b)),
        fixed_200=stats(fixed(b - round(0.20 / dt), b, b)),
        fixed_130_padded=stats(fixed(wider - n, wider, wider)),
        dx_before_change_px={
            name: stats(v[:, start - 1] - v[:, start - 1 - n])
            for name, v in (("hip", x), ("screen_L", p[:, :, 28, 0]), ("screen_R", p[:, :, 27, 0]))
        },
        start={str(i): check_start(x, z, t, lo, hi, length, i * 0.01) for i in (1, 2, 4)},
        start_while_still={
            str(i): check_start(x, z, t, lo, hi, length, i * 0.01, (stable, start)) for i in (1, 2, 4)
        },
        dx_px={
            name: stats(v[:, b] - v[:, a])
            for name, v in (("hip", x), ("screen_L", p[:, :, 28, 0]), ("screen_R", p[:, :, 27, 0]))
        },
        mid_hip_dx_px=float(np.median(x[:, center] - x[:, center - n])),
        features_before_change=check_features(p, length, start - 1 - n, start - 1, foot, images),
        features=check_features(p, length, center - n, center, foot, images),
    )
    return out


def measure(normal, controls, videos):
    cv2.setNumThreads(1)
    spec = json.loads((normal / "inputs.json").read_text(encoding="utf-8"))
    control = json.loads((controls / "inputs.json").read_text(encoding="utf-8"))
    checked = set()
    labels = {name: reason for reason, names in EXCLUDED.items() for name in names.split()}
    excluded, rows, windows = {}, {}, {}
    for clip in WINDOWS:
        key, source = clip["key"], clip["source"]
        path, meta = videos / source, spec["video"][source]
        if source not in checked:
            verify(path, meta)
            checked.add(source)
        t, p = load(normal, clip)
        length = torso_length(p)
        dt = np.median(np.diff(t))
        n = round(0.13 / dt)
        found = dict(candidates(key, t, p, length))
        selected = [name for name in found if name in LABELS]
        mids = [(LABELS[name][1] + LABELS[name][2]) // 2 for name in selected]
        mids.extend(LABELS[name][0] - 1 for name in selected)
        review = frames(path, t, clip["offset"], {j for i in mids for j in (i - n, i)})
        windows[key] = {
            "source": source,
            "source_s": [v + clip["offset"] for v in clip["range"]],
            "frames": len(t),
            "body_px": length,
            "period_ms": float(dt * 1000),
            "windows_ms": [float(dt * 1000 * round(v / dt)) for v in (0.08, 0.13, 0.20, 0.24)],
            "candidates": len(found),
        }
        if key in ("I3", "I4"):
            tr, reverse = load(controls, clip, reverse=True)
            if (
                not np.array_equal(tr, t)
                or meta != control["video"][source]
                or control["models"] != spec["models"]
            ):
                raise ValueError("調査者は正順と逆順に同じ映像、推定器、表示時刻を使ってください。")
        for name, scope in found.items():
            if name in labels:
                excluded[name] = {"source_s": scope, "reason": labels[name]}
                continue
            if name not in LABELS:
                raise ValueError(f"調査者は新しい候補 {name} の靴を原映像で確認してください。")
            start, lo, hi, landing, stop, stable = LABELS[name]
            if not (2 * n <= lo <= hi <= landing < stop < len(t)):
                raise ValueError(f"調査者は {name} に対応する時刻表と目視記録を確認してください。")
            foot = 27 if name[2] == "L" else 28
            row = {
                "scope_s": scope,
                "shoe_change_s": float(t[start]),
                "lift_s": t[[lo, hi]].tolist(),
                "land_s": t[[landing, stop]].tolist(),
                "lift_width_ms": float(1000 * (t[hi] - t[lo])),
                "anchor_since_s": float(t[stable]),
                "anchor_still_130": stable <= lo - n,
                "anchor_still_before_change": stable <= start - 1 - n,
                "before_change_quality": reliability(clip, meta, p, t, length, start - 1 - n, hi),
                "quality": reliability(clip, meta, p, t, length, lo - n, hi),
                "long_quality": reliability(clip, meta, p, t, length, lo - 2 * n, hi),
                "normal": comparisons(p, t, length, start, lo, hi, foot, stable, review),
            }
            if key in ("I3", "I4"):
                row["reverse"] = comparisons(reverse, t, length, start, lo, hi, foot, stable)
                row["reverse_quality"] = reliability(clip, meta, reverse, t, length, start - 1 - n, hi)
            row["use_130"] = row["anchor_still_130"] and row["quality"]["pass"] and hi < landing
            rows[name] = row

    if set(rows) != set(LABELS) or set(excluded) != set(labels):
        raise ValueError("候補が記録と異なります。調査者はフレーム範囲と推定条件を確認してください。")
    return {
        "sources": spec,
        "windows": windows,
        "excluded": excluded,
        "steps": rows,
        "main": [name for name, row in rows.items() if row["use_130"]],
    }


def compact(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser(description="調査者は横に踏み出す前の腰と両足首の水平移動を集計します。")
    parser.add_argument("videos", type=Path, help="調査者は映像だけを収めたフォルダーを指定してください。")
    parser.add_argument("normal", type=Path, help="調査者は正順の推定結果のフォルダーを指定してください。")
    parser.add_argument(
        "controls", type=Path, help="調査者は I3 と I4 の逆順の推定結果のフォルダーを指定してください。"
    )
    parser.add_argument("output", type=Path, help="調査者は新しい集計ファイルのパスを指定してください。")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("調査者は既存の集計を保護するため、新しいファイル名を指定してください。")
    result = measure(args.normal, args.controls, args.videos)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(compact(result), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
