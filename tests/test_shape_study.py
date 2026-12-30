"""試験は生成例と既知の位置列で姿勢の比較方法を確認します。"""

import json

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from astra_dance.io import encode, fingerprint
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.shape_study import _areas, _change, shape_study


@pytest.fixture()
def take(rig):
    return generate_motion(plan_choreography(make_score(120, 8), style="idol"), rig, fps=30)


@pytest.fixture()
def still(take):
    # 試験は投影の検算だけに人工的な位置を使い、関節角の実現可能性を判定しません。
    p = take["positions"]
    p["face"][:] = [0, 0, 1.5]
    for side, d in (("l", 1), ("r", -1)):
        for name, x, z in (
            ("upper_arm", 0.25, 1),
            ("forearm", 0.4, 0.6),
            ("hand", 0.2, 0.4),
            ("thigh", 0.125, 0),
            ("shin", 0.15, -0.75),
            ("foot", 0.2, -1.5),
        ):
            p[f"{side}_{name}"][:] = [d * x, 0, z]
    return take


def test_can_read_json_without_changing_list_or_numpy_inputs(take):
    before = fingerprint(take)
    result = shape_study(take)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result == shape_study(json.loads(encode(take)))
    assert fingerprint(take) == before
    assert result["frames"] == [1, take["frames"]]
    assert result["beats"] == [0.0, 8.0]
    assert result["compact"]["area_h2"] < result["expanded"]["area_h2"]
    assert result["body"]["leg_lr"][0] > result["body"]["arm_lr"][0]
    assert "score" not in result
    assert len(result["switches"]["examples"]) <= 3


def test_stationary_or_travelling_pose_is_not_an_accent(still):
    a = shape_study(still)
    for field in ("still", "fast", "unequal_reach", "expansion", "contraction", "both_high"):
        assert a[field] is None
    assert a["switches"] == {"count": 0, "examples": []}
    assert a["p10_p90"]["hip_height"] == [1.5, 1.5]
    for track in still["positions"].values():
        track[:] = track * 4 + np.arange(still["frames"])[:, None] * [1.0, 2.0, 3.0]
    b = shape_study(still)
    assert b["fast"] is None and b["still"] is None
    assert b["p10_p90"] == a["p10_p90"]
    assert b["body"] == a["body"]


def test_width_changes_and_recovery(still):
    p = still["positions"]
    for side, d in (("l", 1), ("r", -1)):
        p[side + "_hand"][:30, 0] = 1.5 * d
        p[side + "_foot"][60:90, 0] = 1.0 * d
        p[side + "_shin"][90:, 0] = 0.95 * d
    result = shape_study(still)
    transitions = result["switches"]
    assert transitions["count"] == 3
    assert [(x["before"], x["after"]) for x in transitions["examples"]] == [
        ("wrist", "elbow"),
        ("elbow", "ankle"),
        ("ankle", "knee"),
    ]
    assert result["expansion"]["area_h2"][1] > result["expansion"]["area_h2"][0]
    assert result["contraction"]["area_h2"][1] < result["contraction"]["area_h2"][0]
    assert result["still"]["seconds"] > 0.18
    assert result["fast"]["speed_h_s"] > 0.8


def test_arm_difference_heights_and_projection(still):
    p = still["positions"]
    p["l_hand"][15:30] = [0.25, 1.0, 1.5]
    p["r_hand"][15:30] = [-0.25, 0.0, 2.25]
    result = shape_study(still, start=0.5, end=2.5)
    assert result["both_high"] == {"frames": [16, 30], "beats": [1.0, 1.9333], "seconds": 0.5}
    assert result["unequal_reach"] == {"frame": 16, "beat": 1.0, "reach_lr": [0.5, 1.25]}
    p["l_upper_arm"][:, 2] = 0.75
    p["r_upper_arm"][:, 2] = 1.25
    result = shape_study(still)
    assert result["p10_p90"]["shoulder_deg"] == [45.0, 45.0]
    assert result["p10_p90"]["hip_deg"] == [0.0, 0.0]


def test_one_frame_and_range_limits(still):
    result = shape_study(still, start=1, end=1.01)
    assert result["frames"] == [16, 16]
    assert result["still"] is None and result["fast"] is None
    assert result["expansion"] is None and result["contraction"] is None
    assert shape_study(still, start=7, end=8)["frames"] == [106, 120]
    assert shape_study(still, start=1, end=2)["frames"] == [16, 30]
    with pytest.raises(ValueError, match="区間"):
        shape_study(still, start=1.01, end=1.02)


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 1), (1, 9), (1, 1), (4, 2), (True, 2), (0, False), (np.nan, None), (0.2, np.inf), ("0", 3)],
)
def test_bad_ranges(take, start, end):
    with pytest.raises(ValueError, match="拍"):
        shape_study(take, start=start, end=end)


def test_windows_do_not_depend_on_neighbouring_positions(take):
    interval = {"start": 1.5, "end": 5.25}
    expected = shape_study(take, **interval)
    a, b = expected["frames"]
    for track in take["positions"].values():
        track[: a - 1] *= 2.0
        track[b:] *= 3.0
    assert shape_study(take, **interval) == expected


def test_offset_and_variable_tempo(rig):
    score = make_score(120, 4)
    score["times"] = [0.1, 0.55, 0.9, 1.25, 2.0]
    take = generate_motion(plan_choreography(score), rig, fps=20)
    assert shape_study(take, start=1, end=3)["frames"] == [12, 25]
    # 第 1・第 2 フレームは初拍より前の余白です。
    assert shape_study(take, start=0, end=1)["frames"] == [3, 11]


def test_short_projected_lines_and_missing_face(still):
    del still["positions"]["face"]
    for key in ("l_upper_arm", "r_upper_arm", "l_thigh", "r_thigh"):
        still["positions"][key][:, 0] = 0
    result = shape_study(still)
    assert result["body"]["face_point"] == "head"
    assert result["p10_p90"]["hip_deg"] is None
    assert result["expanded"]["shoulder_deg"] is None
    json.dumps(result, allow_nan=False)
    for key in ("l_upper_arm", "r_upper_arm"):
        still["positions"][key][:] = [0.0, 2.0, 0.0]
    with pytest.raises(ValueError, match="胴の長さ"):
        shape_study(still)


def test_hulls_match_reference_with_duplicates_and_across_blocks():
    rng = np.random.default_rng(4)
    v = rng.normal(size=(25, 13, 2))
    v[::3, :4] = v[::3, :1]
    v[::5] = np.round(v[::5])
    expected = np.array([ConvexHull(row).volume for row in v])
    assert np.allclose(_areas(v), expected)
    assert np.allclose(_areas(np.tile(v, (165, 1, 1))), np.tile(expected, 165))
    v[:, :, 1] = 3.0
    assert np.count_nonzero(_areas(v)) == 0


def test_one_beat_change_matches_explicit_search():
    rng = np.random.default_rng(24)
    area = rng.random(120)
    beat = np.cumsum(rng.random(120) / 8)
    for sign in (-1, 1):
        brute = max(
            sign * (area[j] - area[i])
            for j in range(1, len(area))
            for i in range(j)
            if beat[j] - beat[i] <= 1
        )
        found = _change(area, beat, sign, int)
        assert sign * np.diff(found["area_h2"])[0] == pytest.approx(brute)
        assert beat[found["end"]] - beat[found["start"]] <= 1


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_reach_height_and_area_describe_different_choices(rig, fps):
    # 試験は同じ下半身の動作で両手の目標だけを変え、見せ場を区別できるか調べます。
    rest = ("guard", "guard")
    baseline = None
    records = []
    for target in (rest, ("up", "guard"), ("up", "up"), ("open", "open")):
        plan = plan_choreography(make_score(120, 8), {"footwork": "still", "phrasing": "minimal"})
        plan["hands"] = [
            {"beat": beat, "l": left, "r": right}
            for beat, (left, right) in ((0, rest), (2, target), (4, target), (6, rest), (8, rest))
        ]
        m = generate_motion(plan, rig, fps=fps)
        if baseline is None:
            baseline = m
        for role in ("pelvis", "l_foot", "r_foot"):
            assert np.allclose(m["positions"][role], baseline["positions"][role])
        records.append(shape_study(m))
    closed, one, high, wide = records
    assert closed["still"] is None
    assert one["p10_p90"]["reach_gap"][1] > high["p10_p90"]["reach_gap"][1]
    assert high["both_high"]["seconds"] > 1
    assert high["still"]["frames"][0] > high["both_high"]["frames"][0]
    assert high["still"]["frames"][1] < high["both_high"]["frames"][1]
    assert wide["both_high"] is None
    assert wide["p10_p90"]["area_h2"][1] > high["p10_p90"]["area_h2"][1]
    assert wide["still"]["seconds"] > 0.18
