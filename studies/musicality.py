"""試験処理は利用許諾のある骨格に 16 拍の動作を適用し、試験打音と身体の時間差を比較します。"""

from __future__ import annotations

import json
import tempfile
import wave
from pathlib import Path

import numpy as np

from astra_dance.cli import Parser
from astra_dance.io import read
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.musicality import musicality
from astra_dance.plan import plan_choreography


def _sample_motion(rig, fps):
    score = make_score(120, 16, offset=0.2)
    score["sections"] = [{"name": "A", "role": "chorus", "energy": 0.8, "start": 0, "end": 16}]
    intent = {
        "style": "jazz",
        "footwork": "sway",
        "stance": {"l": [0.18, 0.05, 5], "r": [-0.16, 0.05, -6]},
        "jumps": [{"beat": 3, "air": 0.40}, {"beat": 11, "air": 0.45, "trail": "r", "delay": 0.3}],
    }
    return generate_motion(plan_choreography(score, intent), rig, fps=fps)


def _test_signal(path, shift):
    # 試験処理は各 8 拍のうち、両足または最初の足が戻る拍の打音だけを移動します。
    data = np.zeros(round(8.2 * 16000))
    for beat in range(16):
        when = 0.2 + beat / 2 + (shift if beat in (3, 11) else 0)
        i = round(16000 * when)
        data[i : i + 100] = np.exp(-np.arange(100) / 25)
    with wave.open(str(path), "wb") as track:
        track.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        track.writeframes((data * 24000).astype("<i2").tobytes())


def _experiment(rig, fps, folder):
    motion = _sample_motion(rig, fps)
    manual = musicality(motion, limit=64)
    holds = [h for h in manual["observations"] if h["kind"] == "hold"]
    measured = [h for h in holds if h["frame"] is not None]
    delays = [1000 * ((h["frame"] - 1) / fps - 0.2 - h["target_beat"] / 2) for h in measured]
    variants = []
    for offset in (-0.04, 0.0, 0.04):
        path = folder / "pulse.wav"
        _test_signal(path, offset)
        result = musicality(motion, path, limit=64)
        contacts = [r for r in result["observations"] if r["kind"] == "landing"]
        variants.append(
            {
                "shift_ms": round(offset * 1000),
                "landing_delta_ms": {r["part"]: r.get("delta_ms") for r in contacts},
                "from_target_ms": {r["part"]: r.get("from_target_ms") for r in contacts},
                "basis": [r["basis"] for r in contacts],
                "repeats": result["repeats"],
            }
        )
    return {
        "fps": fps,
        "holds": len(holds),
        "found": len(measured),
        "hold_onset_ms": [round(value, 1) for value in delays],
        "held_ms": [h["held_ms"] for h in holds],
        "comparisons": variants,
    }


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("rig", nargs="+", type=Path, help="担当者は inspect-rig が出力した骨格を指定します。")
    try:
        args = parser.parse_args()
        with tempfile.TemporaryDirectory() as directory:
            result = [
                [_experiment(read(path), fps, Path(directory)) for fps in (30, 60)] for path in args.rig
            ]
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
