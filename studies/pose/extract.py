"""調査者は同じ映像区間を三種類の姿勢推定器で処理します。"""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import av
import mediapipe as mp
import numpy as np

HERE = Path(__file__).resolve().parent
WINDOWS = json.loads((HERE / "windows.json").read_text(encoding="utf-8"))
MODELS = ("lite", "full", "heavy")


def crop_bounds(segment, t, w, h):
    samples = np.asarray(segment["track"])
    center = np.interp(t, samples[:, 0], samples[:, 1])
    left, right, top, bottom = segment["window"]
    return tuple(
        round(x)
        for x in ((center - left) * w, (center + right) * w, top * h, bottom * h)
    )


def video_rows(path, segment):
    start, end = segment["range"]
    with av.open(path) as container:
        if len(container.streams.audio) or len(container.streams.video) != 1:
            raise ValueError("調査者は音声がない単独の映像トラックを指定してください。")
        stream = container.streams.video[0]
        stream.cctx.thread_type = "AUTO"
        stream.cctx.thread_count = 3
        if start > 0:
            container.seek(int(start / stream.time_base), stream=stream)
        for frame in container.decode(video=0):
            if frame.time < start:
                continue
            if frame.time >= end:
                break
            l, r, top, bottom = crop_bounds(
                segment, frame.time, frame.width, frame.height
            )
            rgb = np.ascontiguousarray(
                frame.to_ndarray(format="rgb24")[top:bottom, l:r]
            )
            yield frame.time, l, top, rgb


def infer(rows, path, target, reverse=False):
    cfg = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=path.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    joints = []
    times = []
    costs = []
    with mp.tasks.vision.PoseLandmarker.create_from_options(cfg) as tracker:
        for i, (t, l, top, rgb) in enumerate(rows):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            times.append(t)
            joints.append(np.full((33, 4), np.nan))
            stamp = round(abs(t - times[0]) * 1000)
            tick = time.perf_counter()
            result = tracker.detect_for_video(image, stamp)
            costs.append(1000 * (time.perf_counter() - tick))
            if result.pose_landmarks:
                joints[i] = [
                    [
                        l + p.x * rgb.shape[1],
                        top + p.y * rgb.shape[0],
                        p.visibility,
                        p.presence,
                    ]
                    for p in result.pose_landmarks[0]
                ]
    if reverse:
        times.reverse()
        joints.reverse()
        costs.reverse()
    np.savez_compressed(target, xyvp=joints, seconds=times, ms=costs)
    print(target.name, len(times), round(np.nanmedian(costs), 2), flush=True)


def main():
    p = argparse.ArgumentParser(
        description="調査者は許諾済みのローカル映像から比較用の座標を計算します。"
    )
    p.add_argument(
        "videos", type=Path, help="調査者は映像を保管したフォルダーを指定してください。"
    )
    p.add_argument(
        "models",
        type=Path,
        help="調査者は推定モデルを保管したフォルダーを指定してください。",
    )
    p.add_argument(
        "cache",
        type=Path,
        help="調査者は未公開の研究用作業フォルダーを指定してください。",
    )
    p.add_argument(
        "--select",
        nargs="+",
        default=[r["key"] for r in WINDOWS],
        help="調査者は測定する区間の識別子を指定してください。",
    )
    p.add_argument(
        "--controls",
        action="store_true",
        help="調査者は I3 と I4 の逆順と、一つおきのフレームを対照実験として測ります。",
    )
    args = p.parse_args()
    spec = {}
    if not set(args.select) <= {r["key"] for r in WINDOWS}:
        p.error("調査者は windows.json にある区間を指定してください。")
    if args.controls:
        args.select = [key for key in args.select if key in ("I3", "I4")]
        if not args.select:
            p.error("調査者は対照実験の対象に I3 または I4 を指定してください。")
    if args.cache.exists():
        p.error("調査者は出力先として新しいフォルダー名を指定してください。")
    for model in MODELS:
        if not (args.models / f"{model}.task").is_file():
            p.error(
                f"調査者は推定モデル {model}.task をモデル用フォルダーに置いてください。"
            )
    for segment in WINDOWS:
        if (
            segment["key"] in args.select
            and not (args.videos / segment["source"]).is_file()
        ):
            p.error(f"調査者は許諾済みの映像 {segment['source']} を用意してください。")
    args.cache.mkdir(exist_ok=False, parents=True)
    for segment in WINDOWS:
        if segment["key"] not in args.select:
            continue
        source = args.videos / segment["source"]
        metadata = spec.get(segment["source"])
        if not metadata:
            with av.open(source) as c:
                s = c.streams.video[0]
                metadata = {
                    "sha256": sha256(source.read_bytes()).hexdigest(),
                    "width": s.cctx.width,
                    "height": s.cctx.height,
                    "fps": str(s.average_rate),
                    "duration": c.duration / 1e6,
                    "audio_streams": len(c.streams.audio),
                }
                spec[segment["source"]] = metadata
        if args.controls:
            rows = list(video_rows(source, segment))
            for label, selected in (
                ("reverse", rows[::-1]),
                ("even", rows[::2]),
                ("odd", rows[1::2]),
            ):
                for model in MODELS:
                    target = args.cache / f"{segment['key']}_{label}.{model}.npz"
                    if target.exists():
                        raise FileExistsError(
                            "調査者は対照実験の新しい作業先を使ってください。"
                        )
                    infer(
                        selected,
                        args.models / f"{model}.task",
                        target,
                        reverse=(label == "reverse"),
                    )
            continue
        targets = {m: args.cache / f"{segment['key']}.{m}.npz" for m in MODELS}
        if any(path.exists() for path in targets.values()):
            raise FileExistsError(
                "調査者は既存の座標を保護するために新しい作業先を使ってください。"
            )
        for model, target in targets.items():
            infer(video_rows(source, segment), args.models / f"{model}.task", target)
    out = {
        "video": spec,
        "models": {
            m: sha256((args.models / f"{m}.task").read_bytes()).hexdigest()
            for m in MODELS
        },
    }
    (args.cache / "inputs.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
