"""試験は生成後の位置、表情の制御値、試写対象の選択範囲を照合します。"""

import json

import numpy as np
import pytest
from conftest import mannequin

from astra_dance.expression import expression_tracks
from astra_dance.highlights import _choose, _Point, select_highlights
from astra_dance.io import encode, fingerprint
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.rig import map_rig


@pytest.fixture(scope="module")
def dance():
    raw = mannequin()
    prop = {"object_type": "EMPTY", "driven": False, "value": 0, "lo": -1, "hi": 1}
    raw["properties"] = {"Face": {"Mood": prop, "Hair": prop}}
    links = {
        "mood": {"object": "Face", "property": "Mood", "gain": -0.5, "bias": 0.05},
        "hair_x": {"object": "Face", "property": "Hair"},
    }
    rig = map_rig(raw, {"options": {"channels": links}})
    plan = plan_choreography(
        make_score(120, 16, offset=0.4),
        {
            "footwork": "sway",
            "jumps": [{"beat": 3, "air": 0.48, "trail": "r", "delay": 0.2}],
            "spins": [{"side": "l", "direction": -1, "beat": 6, "duration": 2.5}],
            "cues": [{"beat": 11, "hold": 0.5}],
            "expression": {
                "curves": {
                    "mood": [[0, 0], [13, 0.8], [16, 0]],
                    "hair_x": [[0, 0], [2, 1], [16, 1]],
                    "unmapped": [[0, 0], [1, 1], [16, 1]],
                }
            },
        },
    )
    return generate_motion(plan, rig, fps=30)


def test_four_kinds_use_generated_positions_and_mapped_expression(dance):
    before = fingerprint(dance)
    rows = select_highlights(dance, limit=4)
    assert rows == select_highlights(json.loads(encode(dance)), limit=4)
    assert fingerprint(dance) == before
    assert len(rows) == len({row["frame"] for row in rows}) == 4
    assert rows == sorted(rows, key=lambda r: r["frame"])
    events = {row["kind"]: row for row in rows}
    assert set(events) == {"jump", "spin", "hold", "expression"}
    beat, p = dance["beat"], dance["positions"]
    for row in rows:
        assert row["beat"] == beat[row["frame"] - 1]
        assert row["reason"]
    airborne = ~(dance["contact"]["l"] | dance["contact"]["r"]).astype(bool)
    apex = np.argmax(np.where(airborne, p["pelvis"][:, 2], -np.inf))
    assert events["jump"]["frame"] == apex + 1
    assert events["jump"]["value"] == pytest.approx(p["pelvis"][apex, 2])
    axis = p["l_thigh"] - p["r_thigh"]
    angle = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
    speed = np.abs(np.rad2deg(np.gradient(angle)) * 30)
    assert events["spin"]["value"] == pytest.approx(speed[(beat >= 6) & (beat <= 8.5)].max())
    assert events["expression"]["target"] == "mood"
    # 制御値の丸めによって同じ最小値が続く場合、処理はその中央を選びます。
    values = expression_tracks(dance)[0]["values"]
    plateau = np.flatnonzero(values == values.min())
    assert events["expression"]["frame"] == 1 + (plateau[0] + plateau[-1]) // 2
    assert events["expression"]["value"] == -0.35
    assert events["hold"]["target"] == "hands"
    assert events["hold"]["value"] >= 0
    json.dumps(rows, allow_nan=False)


def test_kind_and_inclusive_filter_do_not_move_a_peak(dance):
    jumps = select_highlights(dance, kinds=["jump", "jump"])
    assert len(jumps) == 1
    frame = jumps[0]["frame"]
    assert select_highlights(dance, kinds=["jump"], frames=(frame, frame)) == jumps
    assert select_highlights(dance, kinds=["jump"], frames=(1, frame - 1)) == []
    assert select_highlights(dance, kinds=["jump"], frames=(frame + 1, dance["frames"])) == []
    assert select_highlights(dance, kinds=["expression"], limit=1)[0]["kind"] == "expression"


def test_first_pass_uses_other_peaks_to_preserve_all_four_kinds():
    def pair(first, second):
        return [_Point(i, "test", 1, "m", "", ()) for i in (first, second)]

    groups = {
        "jump": pair(10, 50),
        "spin": pair(90, 130),
        "hold": pair(10, 90),
        "expression": pair(10, 90),
    }
    selected = _choose(groups, 4, 30)
    assert set(selected) == {10, 50, 90, 130}
    assert {kind for kind, _ in selected.values()} == set(groups)


def test_hold_does_not_treat_leading_silence_as_the_first_beat(rig):
    plan = plan_choreography(make_score(120, 8, offset=0.8), {"cues": [{"beat": 0, "hold": 0.5}]})
    m = generate_motion(plan, rig, fps=30)
    assert select_highlights(m, kinds=["expression", "jump", "spin"]) == []
    assert select_highlights(m, kinds=["hold"], frames=[1, 24]) == []
    holds = select_highlights(m, kinds=["hold"], frames=[25, 32])
    assert len(holds) == 1
    assert 0 <= holds[0]["beat"] < 0.5


@pytest.mark.parametrize(
    "options",
    [
        {"limit": True},
        {"limit": 0},
        {"limit": 97},
        {"kinds": "jump"},
        {"kinds": []},
        {"kinds": ["unknown"]},
        {"frames": [1, 2, 3]},
        {"frames": (0, 1)},
        {"frames": (2, 1)},
        {"frames": [1, 9999]},
    ],
)
def test_invalid_selection(dance, options):
    with pytest.raises(ValueError):
        select_highlights(dance, **options)
