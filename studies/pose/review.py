"""調査者はモデル間の位置の差と、追跡対象の同一性を画面で確認します。"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from extract import MODELS, WINDOWS, video_rows
from PIL import Image, ImageDraw


def sheet(segment, videos, cache, output, interval):
    files = [cache / f"{segment['key']}.{m}.npz" for m in MODELS]
    points = []
    for path in files:
        with np.load(path) as saved:
            points.append(saved["xyvp"])
    inputs = json.loads((cache / "inputs.json").read_text(encoding="utf-8"))
    stored = inputs["video"][segment["source"]]
    if (
        sha256((videos / segment["source"]).read_bytes()).hexdigest()
        != stored["sha256"]
    ):
        raise ValueError("調査者は測定時と同じ映像を使ってください。")
    colors = ("#efd337", "#ff4999", "#1ee6e6")
    cols, rows = 6, 4
    width, height = 214, 322
    count = page = 0
    number = 0
    next_time = segment["range"][0]
    image = Image.new("RGB", (cols * width, rows * height))
    draw = ImageDraw.Draw(image)
    for idx, (t, x, y, rgb) in enumerate(
        video_rows(videos / segment["source"], segment)
    ):
        if t < next_time - 1e-7:
            continue
        next_time += interval
        thumb = Image.fromarray(rgb)
        thumb.thumbnail((width, height - 18), Image.Resampling.LANCZOS)
        x0, y0 = count % cols * width, count // cols * height
        image.paste(thumb, (x0, y0))
        for model, color in zip(points, colors):
            for j in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                xp, yp, vis, presence = model[idx, j]
                if not (x <= xp < x + rgb.shape[1] and y <= yp < y + rgb.shape[0]):
                    continue
                u = x0 + (xp - x) * thumb.width / rgb.shape[1]
                v = y0 + (yp - y) * thumb.height / rgb.shape[0]
                ratio = min(vis, presence)
                if ratio > 0.6:
                    draw.ellipse((u - 2, v - 2, u + 2, v + 2), fill=color)
                else:
                    draw.ellipse((u - 3, v - 3, u + 3, v + 3), outline=color)
        draw.text((x0 + 6, y0 + height - 17), f"{segment['key']} / {t:.3f} s")
        count += 1
        number += 1
        if count == cols * rows:
            image.save(output / f"{segment['key']}_{page:02d}.jpg", quality=94)
            image = Image.new("RGB", (cols * width, rows * height))
            draw = ImageDraw.Draw(image)
            count = 0
            page += 1
    if count:
        image.save(output / f"{segment['key']}_{page:02d}.jpg", quality=94)
    return number


def main():
    p = argparse.ArgumentParser(
        description="調査者は指定した時刻間隔で追跡対象と推定位置を検査します。"
    )
    p.add_argument(
        "videos", type=Path, help="調査者は映像のフォルダーを指定してください。"
    )
    p.add_argument(
        "cache",
        type=Path,
        help="調査者は測定済みの座標のフォルダーを指定してください。",
    )
    p.add_argument(
        "output",
        type=Path,
        help="調査者は配布しない検査用の新規フォルダーを指定してください。",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=0.25,
        help="調査者は表示する時間間隔を秒で指定してください。",
    )
    p.add_argument(
        "--select",
        nargs="+",
        default=[r["key"] for r in WINDOWS],
        help="調査者は対象区間の識別子を指定してください。",
    )
    args = p.parse_args()
    if not set(args.select) <= {r["key"] for r in WINDOWS}:
        p.error("調査者は windows.json にある区間を指定してください。")
    if not np.isfinite(args.interval) or args.interval <= 0:
        p.error("調査者は時間間隔に正の秒数を指定してください。")
    if args.output.exists():
        p.error("調査者は出力先として新しいフォルダー名を指定してください。")
    args.output.mkdir(parents=True, exist_ok=False)
    for segment in WINDOWS:
        if segment["key"] in args.select:
            n = sheet(segment, args.videos, args.cache, args.output, args.interval)
            print(segment["key"], n)


if __name__ == "__main__":
    main()
