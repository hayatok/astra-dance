"""調査者は別の環境で同じ推定結果を得られるかを確認します。"""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(original, repeat):
    base = json.loads((original / "inputs.json").read_text(encoding="utf-8"))
    other = json.loads((repeat / "inputs.json").read_text(encoding="utf-8"))
    if other["models"] != base["models"] or any(
        base["video"].get(k) != v for k, v in other["video"].items()
    ):
        raise ValueError("調査者は同じ映像と推定モデルを指定してください。")
    sizes = {}
    failed = []
    for k in ("I3", "N1"):
        for m in ("lite", "full", "heavy"):
            name = f"{k}.{m}.npz"
            with np.load(original / name) as a, np.load(repeat / name) as b:
                sizes[k] = len(a["seconds"])
                for field in ("seconds", "xyvp"):
                    if not np.array_equal(a[field], b[field], equal_nan=True):
                        failed.append({"file": name, "field": field})
    print(json.dumps({"frames": sizes, "differences": failed}))
    return int(bool(failed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="調査者は I3 と N1 の時刻、位置、信頼指標を再測定後の値と比較します。"
    )
    p.add_argument(
        "original",
        type=Path,
        help="調査者は最初の測定結果のフォルダーを指定してください。",
    )
    p.add_argument(
        "repeat",
        type=Path,
        help="調査者は再測定した結果のフォルダーを指定してください。",
    )
    args = p.parse_args()
    raise SystemExit(compare(args.original, args.repeat))
