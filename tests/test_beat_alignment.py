"""試験は機械的な打音の時刻、外部の境界秒と担当者が固定した拍を照合します。"""

import json
import wave
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from astra_dance import cli
from astra_dance.beat_alignment import align_beats, alignment_summary, validate_beats
from astra_dance.io import encode, read, write
from astra_dance.motion import generate_motion
from astra_dance.music import analyze_music
from astra_dance.plan import plan_choreography
from astra_dance.validation import schema, validate

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "beat-input.json"


def _input(times, **options):
    return {"schema": "astra.beats/1", "times": times, **options}


def _anchors(*values):
    return [{"beat": i, "time": t} for i, t in values]


def _signal(tmp_path, seconds, step=None, middle=0):
    rate = 16_000
    samples = np.zeros(round(seconds * rate))
    if step is not None:
        pulse = np.exp(-np.arange(100) / 25)
        for index, position in enumerate(range(0, len(samples), round(step * rate / 2))):
            samples[position : position + len(pulse)] = pulse * (middle if index % 2 else 1)
    path = tmp_path / "照合用 パルス.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes((samples * 24576).astype("<i2").tobytes())
    return path


def test_external_clock_and_missing_end_against_audio(tmp_path):
    audio = _signal(tmp_path, 186, 0.75, middle=0.75)
    original_audio = audio.read_bytes()
    expected = np.arange(249) * 0.75
    source = 0.04 + np.arange(481) * 0.37525
    data = _input(source.tolist(), every=2, anchors=_anchors((0, 0.0), (120, 90.0), (240, 180.0)))
    original = deepcopy(data)
    automatic = analyze_music(audio)
    assert len(automatic["times"]) == 497
    stretched = (source[::2] - source[0]) * 186 / (source[-1] - source[0])
    assert np.max(np.abs(stretched - expected[:241])) == pytest.approx(6.0)
    score = align_beats(data, audio=audio)
    assert audio.read_bytes() == original_audio
    assert data == original
    assert validate(score) == "score"
    assert validate(plan_choreography(score)) == "plan"
    assert score["times"] == pytest.approx(expected.tolist(), abs=1e-10)
    assert score["times"][-1] == 186
    assert np.all(np.diff(score["times"]) > 0)
    assert len(score["energy"]) == len(expected) - 1
    analysis = score["analysis"]
    assert analysis["tempo_ambiguous"]
    assert analysis["confidence"] is None
    assert analysis["review_required"]
    detail = analysis["alignment"]
    assert detail["anchors"] == original["anchors"]
    for point in data["anchors"]:
        assert score["times"][point["beat"]] == point["time"]
    assert detail["uncovered"] == [
        {"edge": "start", "start_seconds": 0.0, "end_seconds": 0.04},
        {"edge": "end", "start_seconds": pytest.approx(180.16), "end_seconds": 186.0},
    ]
    assert detail["before"]["matched_beats"] == 41
    assert detail["before"]["first_bar_delta_ms"] == pytest.approx(-40.75)
    assert detail["before"]["last_bar_delta_ms"] == pytest.approx(-158.75)
    assert detail["after"]["matched_beats"] == 248
    assert {r["after"] for r in detail["tempo_relations"]} >= {1.0, 2.0}
    assert detail["interpolation"][-1] == {
        "start": 240,
        "end": 248,
        "start_seconds": 180.0,
        "end_seconds": 186.0,
        "method": "extend",
    }
    assert [c["onsets"]["matched_beats"] for c in detail["counts"]] == [21, 41, 40, 0]
    assert json.loads(encode(score)) == score


def test_reproduce_example_and_generate_motion(rig):
    data = read(_EXAMPLE)
    Draft202012Validator.check_schema(schema("beats"))
    assert validate(data) == "beats"
    score = align_beats(data, duration=8)
    assert validate(score) == "score"
    assert score["times"] == pytest.approx(np.arange(17) / 2)
    assert "energy" not in score
    summary = alignment_summary(score)
    assert summary["before"] is summary["after"] is summary["tempo_ambiguous"] is None
    assert summary["duration_source"] == "manual"
    assert summary["anchors"] == 3
    motion = generate_motion(plan_choreography(score), rig, fps=12)
    assert motion["frames"] == 96
    assert motion["beat"][48] == 8
    assert motion["plan"]["score"] == score


def test_shift_between_sections_has_an_identifiable_range(tmp_path):
    source = np.arange(33) * 0.5
    source[8:16] += 0.125
    anchors = _anchors((7, 3.5), (8, 4.0), (15, 7.5), (16, 8.0))
    score = align_beats(_input(source.tolist(), anchors=anchors), audio=_signal(tmp_path, 16, 0.5))
    brief = alignment_summary(score)
    assert brief["before"]["first_bar_delta_ms"] == 0.0
    assert brief["before"]["last_bar_delta_ms"] == 0.0
    assert brief["before"]["longest_unmatched"] == {
        "start": 8,
        "end": 16,
        "start_seconds": 4.125,
        "end_seconds": 8.0,
        "delta_ms": -125.0,
    }
    assert brief["after"]["unmatched_runs"] == 0
    assert brief["after"]["longest_unmatched"] is None


def test_variable_intervals_survive_pins_and_fills():
    data = _input(
        [0.0, 0.5, 0.8, 1.2, 1.7],
        anchors=_anchors((0, 0.1), (2, 1.1), (6, 3.3), (8, 4.0)),
        meter=3,
    )
    result = align_beats(data, duration=4.0)
    assert result["times"] == pytest.approx([0.1, 0.725, 1.1, 1.5, 2, 2.65, 3.3, 3.65, 4])
    detail = result["analysis"]["alignment"]
    assert [r["method"] for r in detail["interpolation"]] == ["scale", "shift", "fill", "fill"]
    assert detail["anchors"] == data["anchors"]
    assert result["meter"] == 3


def test_short_tail_preserves_a_pin_even_when_near_the_end():
    data = _input((np.arange(9) / 2).tolist())
    loose = align_beats(data, duration=4.003)
    assert loose["times"] == [*data["times"][:-1], 4.003]
    assert loose["analysis"]["alignment"]["trimmed_boundaries"] == 1
    pinned = align_beats({**data, "anchors": _anchors((8, 4))}, duration=4.003)
    assert pinned["times"] == [*data["times"], 4.003]
    assert alignment_summary(pinned)["short_tail"]
    assert any("半分未満" in w for w in pinned["analysis"]["warnings"])


def test_count_phase_subdivide_and_clip():
    data = _input([0, 0.2, 0.5, 0.75, 1, 1.3, 1.5], every=2, phase=1)
    score = align_beats(data, duration=1.3)
    assert score["times"] == [0.2, 0.75, 1.3]
    assert score["analysis"]["offset_source"] == "external"
    assert len(score["analysis"]["alignment"]["counts"]) == 4
    doubled = align_beats(_input([0, 0.6, 1.4], subdivide=2), duration=1.4)
    assert doubled["times"] == pytest.approx([0, 0.3, 0.6, 1, 1.4])
    over = align_beats([0.2, 0.7, 1.2, 1.7], duration=1.0)
    assert over["times"] == [0.2, 0.7, 1.0]
    assert alignment_summary(over)["overrun_seconds"] == pytest.approx(0.7)
    assert alignment_summary(over)["trimmed_boundaries"] == 2
    assert align_beats([0.25, 1], duration=0.3)["times"] == [0.25, 0.3]


def test_silent_audio_and_half_tempo_are_separate(tmp_path):
    data = _input([0, 0.25, 0.5, 0.75, 1], every=2)
    silence = align_beats(data, audio=_signal(tmp_path, 2))
    brief = alignment_summary(silence)
    assert brief["after"]["first_bar_delta_ms"] is None
    assert brief["after"]["matched_beats"] == 0
    assert silence["analysis"]["peak_count"] == 0
    assert silence["sections"][0]["role"] == "break"
    known = align_beats(data, audio=_signal(tmp_path, 16, 0.5))
    relation = known["analysis"]["alignment"]["tempo_relations"][0]
    assert relation["source"] == 0.5
    assert relation["selected"] == relation["after"] == 1.0


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {"times": [0, 1]},
        _input([], extra=2),
        _input(1),
        _input([0]),
        _input([-1, 0]),
        _input([0, True]),
        _input([1, 0]),
        _input([0, 0]),
        _input([0, "1"]),
        _input([0, float("nan")]),
        _input([0, 1], every=True),
        _input([0, 1], phase=1),
        _input([0, 1], meter=0),
        _input([0, 1], subdivide=3),
        _input([0, 1], every=2),
        _input([0, 1, 2], every=2, phase=1),
        _input([0, 1, 2], every=2, subdivide=2),
        _input([0, 1], anchors=None),
        _input([0, 1], anchors=[{}]),
        _input([0, 1], anchors=_anchors((False, 0))),
        _input([0, 1], anchors=_anchors((0, 1), (1, 1))),
        _input([0, 1], anchors=_anchors((0, 0), (0, 1))),
        _input([0, 1], anchors=_anchors((2_000_001, 1))),
        _input([0, 1], anchors=_anchors((0, -1))),
    ],
)
def test_invalid_marks_are_rejected(data):
    with pytest.raises(ValueError, match="担当者"):
        validate_beats(data)


@pytest.mark.parametrize(
    "data",
    [
        _input([0, 1], anchors=_anchors((2, 0.75))),
        _input([0.5, 0.9], anchors=_anchors((1, 0.4))),
        _input([0, 0.5], anchors=_anchors((1, 1.1))),
        _input([1, 2]),
        _input([0, 1e-10]),
        _input([0, 5e-324]),
    ],
)
def test_conflicting_pins_or_sizes_are_rejected(data):
    original = deepcopy(data)
    with pytest.raises(ValueError, match="担当者"):
        align_beats(data, duration=1)
    assert data == original


@pytest.mark.parametrize(
    "opts",
    [
        {},
        {"duration": 0},
        {"duration": True},
        {"duration": float("inf")},
        {"duration": 8, "audio": "file.wav"},
        {"audio": "https://example.invalid/test.wav"},
    ],
)
def test_requires_one_local_reference(opts):
    with pytest.raises(ValueError, match="担当者"):
        align_beats([0, 1], **opts)


def test_cli_audio_and_secondary_commands(tmp_path, capsys):
    src, out = tmp_path / "beats.json", tmp_path / "score.json"
    write(src, [0, 0.5, 1.0])
    args = ["align-beats", "--beats", str(src), "--audio", str(_signal(tmp_path, 8, 0.5)), "-o", str(out)]
    assert cli.main(args) == 0
    brief = json.loads(capsys.readouterr().out)
    assert brief["ok"] and brief["beats"] == 16
    assert brief["after"]["coverage"] == 1.0
    assert "times" not in brief and brief["review_required"]
    assert cli.main(["validate", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    assert cli.main(["plan-choreography", str(out), "-o", str(tmp_path / "plan.json")]) == 0
    assert json.loads(capsys.readouterr().out)["phrases"] == 2
    before = out.read_bytes()
    assert cli.main(args) == 2
    assert not json.loads(capsys.readouterr().err)["ok"]
    assert out.read_bytes() == before
    assert read(src) == [0, 0.5, 1.0]
