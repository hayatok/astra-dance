"""これらの試験は機械的なパルスと無音だけで拍時刻表の精度と修正方法を検査します。"""

from __future__ import annotations

import json
import subprocess
import wave
from copy import deepcopy

import imageio_ffmpeg
import numpy as np
import pytest

from astra_dance.music import analyze_music, make_score, validate_score
from astra_dance.validation import validate


def _pulses(tmp_path, times, amplitudes=None, *, middle=0.0, sample_rate=16_000):
    times = np.asarray(times)
    n = len(times) - 1
    levels = np.ones(n) if amplitudes is None else amplitudes
    x = np.zeros(round(times[-1] * sample_rate))
    pulse = np.exp(-np.arange(100) / 25)
    for i, value in enumerate(levels):
        for fraction, scale in [(0, 1), (0.5, middle)]:
            pos = times[i] + fraction * (times[i + 1] - times[i])
            start = round(pos * sample_rate)
            x[start : start + len(pulse)] += value * scale * pulse
    path = tmp_path / "計測用 パルス.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes((x * 24576).astype("<i2").tobytes())
    return path


def test_phrase_returns_require_a_recurring_sequence_not_just_a_steady_pulse():
    from astra_dance.returns import phrase_returns

    times = np.arange(49) * 0.5
    x = np.zeros((48, 2, 4000))
    pulse = np.exp(-np.arange(100) / 25)
    x[:, :, :100] = pulse
    assert phrase_returns(x.ravel(), times, 4) == []
    x *= np.random.default_rng(71).uniform(0.02, 1.0, (48, 2, 1))
    x[28:44] = x[4:20]
    first = times.copy()
    result, = phrase_returns(x.ravel(), times, 4)
    assert result["starts"] == [4, 28] and result["seconds"] == [2, 14]
    assert result["beats"] == 16 and result["matched_bars"] == 4
    np.testing.assert_array_equal(times, first)


def test_make_score_and_edit_without_mutation():
    score = make_score(120, 6, meter=3, offset=0.25)
    assert score["times"] == [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25]
    assert score["meter"] == 3
    assert score["analysis"]["confidence"] is None
    score["times"][-1] = 3.5
    score["sections"] = [
        {"name": "起点", "role": "intro", "start": 0, "end": 2, "energy": 0},
        {"name": "間奏", "role": "bridge", "start": 2, "end": 6, "energy": 1, "focus": "hand"},
    ]
    score["accents"] = [{"beat": 3.5, "strength": 0.7, "kind": "vocal"}]
    score["notes"] = ["test"]
    score.pop("analysis")
    before = deepcopy(score)
    assert validate_score(score) is score
    assert score == before
    score.pop("accents")
    assert validate_score(score) is score


@pytest.mark.parametrize(
    "kwargs",
    [{"bpm": x} for x in [None, True, 0, -1, float("nan"), float("inf"), "120", 10**400]]
    + [{"meter": 2.5}, {"beats": False}, {"beats": 0}, {"offset": -1}, {"offset": None}],
)
def test_bad_timing(kwargs):
    with pytest.raises(ValueError, match="担当者"):
        make_score(**({"bpm": 100, "beats": 4} | kwargs))


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("schema", "wrong"),
        ("meter", 0),
        ("times", [-1, 1, 2]),
        ("times", [0, 1, 1]),
        ("times", [0, True, 2]),
        ("times", [0, float("nan"), 2]),
        ("times", [0, 1.5, 0.5]),
        ("times", [0, 1]),
        ("sections", []),
        ("energy", [1]),
        ("energy", [0, 1.02]),
        ("energy", None),
        ("analysis", []),
        ("accents", [{"kind": "pulse", "beat": 2, "strength": 1}]),
        ("accents", [{"kind": 3, "beat": 1, "strength": 1}]),
        ("accents", [{"kind": "bass", "beat": 1, "strength": -0.1}]),
    ],
)
def test_invalid_fields(field, invalid):
    score = make_score(120, 2)
    score[field] = invalid
    with pytest.raises(ValueError, match="担当者"):
        validate_score(score)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("role", 1),
        ("role", "unknown"),
        ("name", " "),
        ("start", 1),
        ("start", False),
        ("end", 1),
        ("end", 1.0),
        ("end", 0),
        ("end", 3),
        ("energy", -0.01),
        ("energy", True),
    ],
)
def test_invalid_section(field, invalid):
    score = make_score(120, 2)
    score["sections"][0][field] = invalid
    with pytest.raises(ValueError, match="担当者"):
        validate_score(score)


@pytest.mark.parametrize(
    ("bpm", "n", "start", "middle", "sr"),
    [
        (72, 16, 1.25, 0, 44_100),
        (120, 24, 0, 0, 16_000),
        (123, 96, 0.317, 0.38, 16_000),
        (147, 512, 0.317, 0, 16_000),
        (188, 16, 0.1, 0, 48_000),
    ],
)
def test_constant_tempo_and_subdivisions(tmp_path, bpm, n, start, middle, sr):
    times = start + np.arange(n + 1) * 60 / bpm
    path = _pulses(tmp_path, times, middle=middle, sample_rate=sr)
    original = path.read_bytes()
    score = analyze_music(path)
    assert path.read_bytes() == original
    assert score["times"] == pytest.approx(times, abs=0.010)
    assert score["analysis"]["bpm"] == pytest.approx(bpm, abs=0.1)
    assert score["analysis"]["confidence"] > 0.8
    assert score["analysis"]["review_required"]
    assert not score["accents"]
    assert json.loads(json.dumps(score, allow_nan=False)) == score


@pytest.mark.parametrize(
    "tempo",
    [
        [120] * 16 + [150] * 16,
        [100] * 16 + [150] * 16,
        [128] * 16 + [136] * 16,
        [90] * 16 + [180] * 16,
        np.linspace(95, 135, 96),
    ],
)
def test_variable_intervals(tmp_path, tempo):
    times = 0.317 + np.cumsum(np.r_[0, 60 / np.asarray(tempo)])
    path = _pulses(tmp_path, times)
    result = analyze_music(path)
    assert result["analysis"]["mode"] == "variable"
    assert result["times"] == pytest.approx(times, abs=0.010)
    anchored = analyze_music(path, offset=0.317)
    assert anchored["times"][0] == 0.317
    assert anchored["times"] == pytest.approx(times, abs=0.010)


@pytest.mark.parametrize("middle", [0.35, 0.52])
def test_variable_tempo_with_subdivision(tmp_path, middle):
    times = 0.317 + np.cumsum(np.r_[0, np.full(16, 60 / 72), np.full(16, 60 / 90)])
    score = analyze_music(_pulses(tmp_path, times, middle=middle))
    assert score["times"] == pytest.approx(times, abs=0.010)
    assert score["analysis"]["bpm_range"] == pytest.approx([72, 90], abs=0.5)
    assert not score["accents"]


def test_ambiguity_is_reported_and_user_can_choose(tmp_path):
    times = 0.317 + np.arange(33) * 60 / 72
    path = _pulses(tmp_path, times, middle=0.75)
    analysis = analyze_music(path)["analysis"]
    assert analysis["tempo_ambiguous"]
    assert sorted(x["bpm"] for x in analysis["candidates"]) == pytest.approx([72, 144], abs=0.1)
    assert analyze_music(path, bpm=72, offset=0.317)["times"] == pytest.approx(times)


def test_one_partial_beat_and_known_tempo(tmp_path):
    path = _pulses(tmp_path, [0.0, 0.25])
    score = analyze_music(path, bpm=120)
    assert score["times"] == [0.0, 0.5]
    assert score["analysis"]["end_margin_seconds"] == 0.25
    assert score["analysis"]["confidence"] == 0


def test_energy_and_pause_crossing_a_bar(tmp_path):
    times = np.arange(33) / 2
    levels = np.r_[np.full(15, 0.28), 0, 0, np.full(15, 0.90)]
    score = analyze_music(_pulses(tmp_path, times, levels))
    assert len(score["energy"]) == 32
    assert score["energy"][3] / score["energy"][30] == pytest.approx(0.28 / 0.9, abs=0.01)
    assert score["analysis"]["pauses"] == [{"start": 15, "end": 17}]
    assert [(s["start"], s["end"], s["role"]) for s in score["sections"]] == [
        (0, 15, "verse"),
        (15, 17, "break"),
        (17, 32, "chorus"),
    ]


@pytest.mark.parametrize("extension", ["wav", "flac", "mp3", "ogg", "m4a"])
def test_file_decoding_and_accents(tmp_path, extension):
    times = 0.125 + np.arange(33) / 2
    levels = np.where(np.arange(32) % 4 == 0, 1, 0.45)
    levels[8:12] = 0
    wav = _pulses(tmp_path, times, levels)
    target = wav.with_suffix("." + extension)
    if target != wav:
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(wav), str(target)],
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=30,
        )
    score = analyze_music(target)
    assert score["analysis"]["bpm"] == pytest.approx(120, abs=0.1)
    assert score["times"] == pytest.approx(times, abs=0.010)
    assert score["analysis"]["pauses"] == [{"start": 8, "end": 12}]
    assert [a["beat"] for a in score["accents"]] == [0, 4, 12, 16, 20, 24, 28]
    assert all(a["kind"] == "pulse" for a in score["accents"])


def test_silence_and_manual_override(tmp_path):
    times = 0.25 + np.arange(9) / 2
    path = _pulses(tmp_path, times, np.zeros(8))
    with pytest.raises(ValueError, match="BPM"):
        analyze_music(path)
    silent = analyze_music(path, bpm=120, offset=0.25)
    assert silent["times"] == times.tolist()
    assert silent["analysis"]["confidence"] == 0
    assert silent["sections"][0]["role"] == "break"
    assert silent["energy"] == [0] * 8
    assert not silent["accents"]
    path = _pulses(tmp_path, times)
    fixed = analyze_music(path, bpm=60, offset=0.125, meter=3)
    assert fixed["times"] == [0.125 + i for i in range(6)]
    assert fixed["analysis"]["confidence"] < 0.6
    assert fixed["analysis"]["bpm_source"] == fixed["analysis"]["offset_source"] == "manual"
    assert fixed["meter"] == 3
    with pytest.raises(ValueError, match="offset"):
        analyze_music(path, bpm=120, offset=times[-1])


def test_unreliable_intervals(tmp_path):
    times = 0.317 + np.cumsum(np.r_[0, np.random.default_rng(7).uniform(0.25, 0.82, 96)])
    result = analyze_music(_pulses(tmp_path, times))
    assert result["analysis"]["confidence"] < 0.3
    assert len(result["analysis"]["warnings"]) >= 2


def test_missing_or_invalid_input(tmp_path):
    bad = tmp_path / "empty.wav"
    for item in [None, tmp_path, bad, "https://example.invalid/sample.wav"]:
        with pytest.raises(ValueError, match="ローカル"):
            analyze_music(item)
    bad.write_bytes(b"")
    with pytest.raises(ValueError, match="担当者"):
        analyze_music(bad)


@pytest.mark.parametrize("bpm", [100, 105, 113, 120, 127, 135, 150, 157, 176, 188])
def test_alternating_onsets_keep_both_pulses(tmp_path, bpm):
    # 試験は 2 拍の反復が主拍の反復より強くなるように、中間の打音の位置を変えます。
    times = 0.317 + np.arange(64 * 4 + 1) * 60 / (4 * bpm)
    levels = np.tile([1.0, 0.12, 0.12, 0.45, 0.80, 0.45, 0.12, 0.12], 32)
    score = analyze_music(_pulses(tmp_path, times, levels))
    validate(score, "score")
    assert score["times"] == pytest.approx(times[::4], abs=0.010)
    first, second = score["analysis"]["candidates"][:2]
    assert first["bpm"] == pytest.approx(bpm, abs=0.1)
    assert second["bpm"] == pytest.approx(bpm / 2, abs=0.1)
    assert first["offset"] == pytest.approx(0.317, abs=0.010)
    assert first["correlation"] < second["correlation"]
    assert first["onset_share"] > second["onset_share"]
    assert first["rank"] > second["rank"]
    assert first["near_coverage"] == first["coverage"] == 1.0
    assert score["analysis"]["tempo_ambiguous"]
    assert not score["analysis"]["reentries"]


@pytest.mark.parametrize("bpm", [60, 72, 88, 97])
def test_soft_middle_does_not_double_tempo(tmp_path, bpm):
    times = 0.317 + np.arange(65) * 60 / bpm
    path = _pulses(tmp_path, times, middle=0.60)
    score = analyze_music(path)
    assert score["times"] == pytest.approx(times, abs=0.010)
    candidate = score["analysis"]["candidates"][1]
    assert candidate["bpm"] == pytest.approx(2 * bpm, abs=0.1)
    chosen = analyze_music(path, bpm=candidate["bpm"], offset=candidate["offset"])
    assert chosen["times"][::2] == pytest.approx(times, abs=0.010)
    assert chosen["analysis"]["bpm_source"] == chosen["analysis"]["offset_source"] == "manual"


@pytest.mark.parametrize("bpm", [102, 141, 181])
def test_dense_subdivisions_change_candidate_weight(tmp_path, bpm):
    times = 0.135 + np.arange(48 * 4 + 1) * 60 / (4 * bpm)
    levels = np.tile([1.0, 0.12, 0.12, 0.55, 0.86, 0.55, 0.12, 0.12], 24)
    score = analyze_music(_pulses(tmp_path, times, levels))
    assert score["times"] == pytest.approx(times[::4], abs=0.010)
    candidates = score["analysis"]["candidates"]
    assert max(c["onset_share"] for c in candidates) < 1
    assert [c["rank"] for c in candidates] == sorted((c["rank"] for c in candidates), reverse=True)


def test_choice_of_alternative_preserves_timing_overrides(tmp_path):
    times = 0.135 + np.arange(48 * 4 + 1) * 60 / (4 * 117)
    levels = np.tile([1.0, 0.12, 0.12, 0.55, 0.86, 0.55, 0.12, 0.12], 24)
    path = _pulses(tmp_path, times, levels)
    info = analyze_music(path)["analysis"]
    assert info["tempo_ambiguous"]
    candidate = min(info["candidates"], key=lambda c: abs(c["bpm"] - 117))
    revised = analyze_music(path, bpm=candidate["bpm"], offset=candidate["offset"])
    assert revised["times"] == pytest.approx(times[::4], abs=0.010)
    assert revised["analysis"]["candidates"] == info["candidates"]


@pytest.mark.parametrize("bpm", [100, 120, 150])
@pytest.mark.parametrize("shift", [-0.04, 0.04])
def test_displaced_accents_do_not_accumulate_drift(tmp_path, bpm, shift):
    # 試験は 4 拍ごとに強い打音を少しずつずらし、他の打音を一定の間隔に保ちます。
    expected = np.arange(97) * 60 / bpm
    times = np.arange(193) * 30 / bpm
    levels = np.tile([0.80, 0.22], 96)
    times[2::8] += np.linspace(0, shift, 24)
    levels[2::8] = 1.0
    score = analyze_music(_pulses(tmp_path, times, levels))
    assert score["times"] == pytest.approx(expected, abs=0.010)
    assert score["analysis"]["candidates"][0]["near_coverage"] > 0.8


@pytest.mark.parametrize("delta", [-0.01, 0.0, 0.01])
def test_short_reentry_with_sustained_context(monkeypatch, delta):
    # 試験はランダム雑音の中に休止を置きます。最後の 1/4 拍の間隔は対象外です。
    noise = np.random.default_rng(42).uniform(-0.5, 0.5, 16 * 16_000).astype(np.float32)
    for start, end in [(3, 3.25), (5.125, 5.5), (8.25, 9.75), (12, 12.125)]:
        noise[round((start + delta) * 16_000) : round((end + delta) * 16_000)] = 0
    monkeypatch.setattr("astra_dance.music._decode", lambda path: noise)
    score = analyze_music(None, bpm=120, offset=0)
    validate(score, "score")
    pauses = score["analysis"]["reentries"]
    assert [(p["start"], p["end"]) for p in pauses] == [(6, 6.5), (10.25, 11), (16.5, 19.5)]
    assert all(p["strength"] > 0.8 for p in pauses)
    assert not any(p["start"] == 6 for p in score["analysis"]["pauses"])


def test_subbeat_suggestions_do_not_insert_new_accents(tmp_path):
    times = np.arange(65) / 8
    levels = np.tile([1.0, 0.25, 0.90, 0.25], 16)
    levels[[5, 11, 23, 37]] = [0.85, 0.97, 0.94, 0.92]
    times[23] += 0.010
    times[37] -= 0.045
    score = analyze_music(_pulses(tmp_path, times, levels), bpm=120, offset=0)
    validate(score, "score")
    cues = score["analysis"]["subbeat_accents"]
    assert [cue["beat"] for cue in cues] == [2.75, 5.75]
    assert cues[1]["offset_ms"] == pytest.approx(10.0, abs=5.0)
    assert not any(cue["in_accents"] for cue in cues)
    assert not score["accents"]
    assert not score["analysis"]["reentries"]


def test_repeated_subdivision_and_duplicate_accent(tmp_path):
    times = np.arange(65) / 8
    levels = np.tile([0.60, 0.40, 0.60, 0.47], 16)
    levels[29] = 1
    score = analyze_music(_pulses(tmp_path, times, levels), bpm=120, offset=0)
    assert [a["beat"] for a in score["accents"]] == [7.25]
    suggestions = score["analysis"]["subbeat_accents"]
    assert len(suggestions) == 1
    assert suggestions[0]["beat"] == 7.25
    assert suggestions[0]["in_accents"]
    assert json.loads(json.dumps(score, allow_nan=False)) == score
