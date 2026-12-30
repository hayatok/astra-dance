"""試験は時刻と強さを設定した打音、休止、両足と片足の着地を使います。"""

from __future__ import annotations

import json
import wave
from copy import deepcopy

import numpy as np
import pytest

from astra_dance import music
from astra_dance.io import encode
from astra_dance.motion import generate_motion
from astra_dance.musicality import musicality
from astra_dance.plan import plan_choreography


def _dance(rig, score, *, fps=60, **intent):
    options = {
        "style": "jazz",
        "footwork": "sway",
        "stance": {"l": [0.18, 0.05, 5], "r": [-0.16, 0.05, -6]},
        "jumps": [{"beat": 3, "air": 0.4}],
    }
    return generate_motion(plan_choreography(score, options | intent), rig, fps=fps)


def _wave(tmp_path, x):
    path = tmp_path / "試験の打音.wav"
    with wave.open(str(path), "wb") as pcm:
        pcm.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        pcm.writeframes((x * 24000).astype("<i2").tobytes())
    return path


def _pulse(seconds, duration=5.0):
    x = np.zeros(round(duration * 16000))
    for t in seconds:
        i = round(t * 16000)
        x[i : i + 100] = np.exp(-np.arange(100) / 25)
    return x


def _events(report, kind):
    return [row for row in report["observations"] if row["kind"] == kind]


@pytest.fixture
def jump(rig):
    score = music.make_score(120, 8, offset=0.20)
    score["times"][4:] = [1.70 + i * 0.4 for i in range(1, 6)]
    return _dance(rig, score, cues=[{"beat": 0, "l": "wing", "r": "waist", "hold": 0.5, "settle": 0.8}])


def test_score_default_recomputes_positions_and_excludes_preroll(jump, monkeypatch):
    monkeypatch.setattr(music, "_decode", lambda *_: pytest.fail("比較処理は音源を要求しました。"))
    original = encode(jump)
    report = musicality(jump, limit=100)
    assert original == encode(jump)
    assert report["source"] == "score"
    assert report["frames"][0] == 13
    assert report["beats"] == [0.0, 8]
    assert sum(report["counts"].values()) == len(report["observations"])
    assert {row["kind"] for row in report["observations"]} >= {
        "landing",
        "hold",
        "pelvis_low",
        "pelvis_high",
        "hand_speed",
    }
    first = _events(report, "hold")[0]
    assert first["frame"] >= 13
    assert first["through_frame"] >= first["slowest_frame"] >= first["frame"]
    assert first["held_ms"] == pytest.approx(
        (first["through_frame"] + 1 - first["frame"]) * 1000 / 60, abs=0.1
    )
    (contact,) = _events(report, "landing")
    assert contact["part"] == "both" and contact["spread_frames"] == 0
    assert contact["frame"] == contact["contact_frame"] == 103
    assert contact["timing"] == "near" and contact["basis"] == "grid"
    assert contact["delta_ms"] == 0 and contact["delta_beats"] == 0
    assert all("onset_s" not in row for row in report["observations"])
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    edited = deepcopy(jump)
    edited["positions"]["l_hand"] = np.zeros((jump["frames"], 3))
    assert musicality(edited, limit=100) == report


@pytest.mark.parametrize(
    ("shift", "expected", "timing"),
    [(0.040, -0.10, "early"), (-0.040, 0.08, "late"), (0.010, -0.025, "near")],
)
def test_sound_timing_uses_local_tempo(tmp_path, jump, shift, expected, timing):
    path = _wave(tmp_path, _pulse([1.70 + shift]))
    saved = path.read_bytes()
    report = musicality(jump, path, start=2.75, end=3.25)
    assert saved == path.read_bytes()
    assert str(path) not in json.dumps(report)
    assert report["source"] == "audio"
    (landing,) = _events(report, "landing")
    assert landing["basis"] == "onset" and landing["timing"] == timing
    assert landing["onset_s"] == pytest.approx(1.70 + shift, abs=0.005)
    assert landing["delta_beats"] == pytest.approx(expected, abs=0.013)
    assert landing["delta_ms"] == pytest.approx(-1000 * shift, abs=5.1)
    assert sum(landing["band_share"]) == pytest.approx(1, abs=0.002)
    assert report["one_frame_ms"] == pytest.approx(1000 / 60, abs=0.001)


@pytest.mark.parametrize("hz, band", [(100, 0), (800, 1), (3400, 2)])
def test_band_share_of_isolated_test_burst(tmp_path, jump, hz, band):
    samples = np.zeros(5 * 16000)
    start = round(1.7 * 16000)
    t = np.arange(1600) / 16000
    samples[start : start + len(t)] = np.sin(2 * np.pi * hz * t)
    report = musicality(jump, _wave(tmp_path, samples), start=2.5, end=3.5)
    (landing,) = _events(report, "landing")
    assert landing["band_share"][band] > 0.75


def test_missing_onset_and_short_audio(tmp_path, jump):
    report = musicality(jump, _wave(tmp_path, _pulse([1.785])), start=2.5, end=3.5)
    (landing,) = _events(report, "landing")
    assert landing["basis"] == "grid" and "onset_s" not in landing
    assert any("発音" in line for line in report["checks"])
    silent = _wave(tmp_path, np.zeros(16000))
    report = musicality(jump, silent)
    assert any("音源が" in line for line in report["checks"])
    assert not report["repeats"]
    with pytest.raises(ValueError, match="担当者"):
        musicality(jump, silent, start=3)
    with pytest.raises(ValueError, match="ローカル"):
        musicality(jump, "https://example.invalid/sample.wav")


def test_staggered_and_simultaneous_landings(rig):
    score = music.make_score(120, 16)
    jumps = [{"beat": 3, "air": 0.40}, {"beat": 11, "air": 0.45, "trail": "r", "delay": 0.30}]
    motion = _dance(rig, score, jumps=jumps)
    result = musicality(motion)
    assert len(result["observations"]) == 8
    assert result["counts"]["landing"] == 3
    rows = _events(result, "landing")
    assert [r["part"] for r in rows] == ["both", "l", "r"]
    assert rows[1]["frame"] < rows[2]["frame"]
    assert rows[2]["frame"] == pytest.approx(rows[2]["contact_frame"], abs=2)
    assert rows[2]["target_beat"] == 11.30
    assert abs(rows[2]["from_target_ms"]) <= 1000 / 60 + 0.01
    assert rows[2]["delta_ms"] > 100
    assert musicality(motion, start=3, end=11)["counts"]["landing"] == 1
    assert musicality(motion, start=11, end=12)["counts"]["landing"] == 2
    focused = musicality(motion, start=11.1, end=11.5)
    assert _events(focused, "landing") == rows[2:]


def test_offbeat_hold_and_repetition(rig):
    score = music.make_score(120, 16)
    score["accents"] = [{"kind": "pulse", "beat": t, "strength": 0.9} for t in (2.5, 10.5)]
    score["analysis"]["reentries"] = [{"start": 6.25, "end": 7.0, "strength": 0.5}]
    cue = {"beat": 2.5, "l": "wing", "r": "waist", "hold": 0.45, "settle": 0.8}
    motion = _dance(rig, score, cues=[cue])
    result = musicality(motion, limit=50)
    assert result["pauses"][0]["basis"] == "score"
    assert result["pauses"][0]["start"] == 6.25
    assert result["repeats"][0]["strength_r"] == 1
    assert result["repeats"][0]["basis"] == "accents"
    assert result["repeats"][0]["later"] == 8
    row = next(h for h in _events(result, "hold") if h["target_beat"] == 2.5)
    assert row["mark"] == "accent" and row["mark_beat"] == 2.5
    assert row["basis"] == "grid"
    assert row["held_ms"] > 0


def test_silence_uniform_level_and_audio_repeat(rig, tmp_path):
    score = music.make_score(120, 16)
    score["energy"] = [0.5] * 16
    motion = _dance(rig, score)
    assert musicality(motion)["repeats"] == []
    silent = musicality(motion, _wave(tmp_path, np.zeros(8 * 16000)))
    assert not silent["repeats"]
    assert silent["pauses"][0]["end"] == 16
    half = _pulse(np.arange(8) / 2, duration=4)
    repeated = musicality(motion, _wave(tmp_path, np.tile(half, 2)))
    assert repeated["repeats"][0]["basis"] == "audio"
    assert repeated["repeats"][0]["strength_r"] == 1
    assert repeated["repeats"][0]["hand_speed_r"] is not None
    assert not repeated["pauses"]


def test_repeated_offbeat_is_available_even_without_accent_cues(rig, tmp_path):
    score = music.make_score(120, 8)
    cue = {"beat": 2.5, "l": "wing", "r": "waist", "hold": 0.45, "settle": 0.8}
    motion = _dance(rig, score, cues=[cue])
    path = _wave(tmp_path, _pulse(np.arange(16) / 4 + 0.01, duration=4))
    result = musicality(motion, path, start=2.1, end=3)
    row = next(h for h in _events(result, "hold") if h["target_beat"] == 2.5)
    assert row["mark"] == "subbeat" and row["mark_beat"] == 2.5
    assert row["basis"] == "onset" and row["onset_s"] == pytest.approx(1.26, abs=0.005)


def test_energy_and_real_pause_are_separate_evidence(rig, tmp_path):
    score = music.make_score(120, 16)
    score["energy"] = [0.8, 0.6, 0.6, 0.5, 0.0, 0.0, 0.8, 0.6] * 2
    motion = _dance(rig, score)
    result = musicality(motion)
    assert result["repeats"][0]["basis"] == "energy"
    assert [row["end"] for row in result["pauses"]] == [6, 14]
    assert all(row["basis"] == "energy" for row in result["pauses"])
    noise = np.random.default_rng(14).uniform(-0.5, 0.5, 8 * 16000)
    noise[2 * 16000 : 3 * 16000] = 0
    measured = musicality(motion, _wave(tmp_path, noise), start=1, end=8)
    assert len(measured["pauses"]) == 1
    assert measured["pauses"][0]["basis"] == "audio"
    assert measured["pauses"][0]["end"] == 6
    assert measured["pauses"][0]["start"] == 4


def test_unobserved_contact_never_produces_timing_claim(rig):
    motion = _dance(rig, music.make_score(120, 8), jumps=[])
    motion["contact"]["l"][44:48] = 0
    result = musicality(motion)
    (event,) = _events(result, "landing")
    assert event["contact_frame"] == 49
    assert event["timing"] == "unobserved"
    assert event["frame"] is None and "delta_ms" not in event


def test_range_limit_and_validation(jump):
    result = musicality(jump, start=0.25, end=2.5, limit=1)
    assert len(result["observations"]) == 1
    assert all(0.25 <= row["beat"] < 2.5 for row in result["observations"] if row["beat"] is not None)
    for args in (
        {"start": -1},
        {"start": 0.101, "end": 0.101001},
        {"start": 3, "end": 3},
        {"start": True},
        {"end": 9},
        {"limit": 0},
        {"limit": True},
        {"limit": 1.5},
    ):
        with pytest.raises(ValueError, match="担当者"):
            musicality(jump, **args)
    with pytest.raises(ValueError, match="担当者"):
        musicality({})
