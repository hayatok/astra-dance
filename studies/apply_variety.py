"""検証処理は variety.py の出力を各モデルへ適用し、Blender で全フレームの関節位置を測ります。"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from astra_dance.io import read, write
from astra_dance.production import verify_model


def measure(source, models, dest):
    dest.mkdir(parents=True, exist_ok=True)
    cases = {}
    for path in sorted(source.glob("*/*.motion.json")):
        style = path.parent.name
        name = path.name.split(".")[0]
        key = f"{style}-{name}"
        output = dest / f"{key}.json"
        if not output.is_file():
            start = perf_counter()
            data = verify_model(models[name], path, stride=1)
            write(output, {"verification": data["verification"], "seconds": perf_counter()-start})
        result = read(output)
        values = result["verification"]
        print(key, values["max_error"], round(result["seconds"], 3), flush=True)
        cases[key] = result
    if not cases:
        raise ValueError("担当者は variety.py が作成したディレクトリを指定してください。")
    write(dest/"verification.json", cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="担当者は作例のフォルダーを指定します。")
    cli.add_argument("dest", type=Path, help="担当者は新しい出力先か、同じ入力の検査を中断した出力先を指定します。")
    names = ("Athlete","Skater","Infinity")
    for name in names:
        cli.add_argument(name, type=Path, help=f"担当者は {name} のモデルを指定します。")
    args = cli.parse_args()
    measure(args.source, {name:getattr(args,name) for name in names}, args.dest)
