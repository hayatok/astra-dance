"""調査者は正面の映像の既存の推定値を使って、両手首と両足首が速く動く時間の重なりを調べます。"""

import argparse
import json
from pathlib import Path

import numpy as np

from astra_dance import __version__, reference


def from_estimates(path, confidence):
    """処理は studies/pose/extract.py の 33 点から Astra の集計に必要な点を選びます。"""
    with np.load(path, allow_pickle=False) as data:
        t = np.asarray(data["seconds"], dtype=float)
        points = np.asarray(data["xyvp"], dtype=float)
    if t.ndim != 1 or len(t) < 5 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("調査者は時刻が増加する 5 標本以上の記録を指定してください。")
    if points.shape != (len(t), 33, 4):
        raise ValueError("調査者は各時刻に 33 点の座標と二つの信頼指標を持つ記録を指定してください。")
    fps = 1 / np.median(np.diff(t))
    # 処理は鼻、左右の肩、肘、手首、股関節、膝、足首の順序を合わせます。
    p = np.full((len(t), 26, 4), np.nan)
    p[:, [0, *range(5, 17)]] = points[:, [0, *range(11, 17), *range(23, 29)]]
    required = p[:, [5, 6, 9, 10, 11, 12, 13, 14, 15, 16]]
    ok = np.isfinite(required).all(axis=(1, 2)) & (required[..., 2:] > confidence).all(axis=(1, 2))
    xy = p[..., :2]
    ok &= reference.norm(xy[:, 5:7].mean(axis=1) - xy[:, 11:13].mean(axis=1)) > 0
    errors = ["" if valid else "confidence" for valid in ok]
    result = reference.summarize(xy, p[..., 2:].min(axis=2), t, errors, fps)
    row = {
        "source": path.name,
        "tracking_fps": round(float(fps), 5),
        "samples": len(t),
        "usable_fraction": result["usable_fraction"],
        "accepted_s": result["accepted_s"],
        "motion": None,
    }
    if result["motion"]:
        # 処理は判定に使わなかった肘と鼻の位置に依存する数値を出力から外します。
        row["motion"] = {
            key: result["motion"][key]
            for key in ("contrast", "hip_y_spread", "arm_radius_p90", "torso_tilt_p90_deg")
        }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="調査者は集計する NPZ ファイルを指定します。")
    parser.add_argument(
        "-o", "--out", required=True, type=Path, help="調査者は新しい JSON の保存先を指定します。"
    )
    parser.add_argument(
        "--confidence", type=float, default=0.6, help="調査者は両方の信頼指標の下限を指定します。"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("調査者は既存のファイルと異なる保存先を指定してください。")
    if not 0 <= args.confidence < 1:
        parser.error("調査者は信頼指標の下限に 0 以上 1 未満の数を指定してください。")
    try:
        report = {
            "astra_version": __version__,
            "confidence": args.confidence,
            "clips": [from_estimates(p, args.confidence) for p in args.files],
        }
        raw = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        with args.out.open("x", encoding="utf-8") as output:
            output.write(raw + "\n")
    except (ValueError, OSError, KeyError) as error:
        parser.error(
            f"処理は入力と出力先を扱えませんでした。調査者はファイルと設定を確認してください。{error}"
        )


if __name__ == "__main__":
    main()
