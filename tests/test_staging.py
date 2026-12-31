"""試験は演出の指定、見せ場の時刻、主題の反復と従来の入力の扱いを確認します。"""

from copy import deepcopy

import numpy as np
import pytest
from conftest import mannequin

from astra_dance.highlights import select_highlights
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.rig import map_rig
from astra_dance.staging import reference_direction
from astra_dance.validation import validate


def song(bpm=116):
    score = make_score(bpm, 32)
    score["sections"] = [
        {"name": str(t), "start": t, "end": t + 8, "role": role, "energy": energy}
        for t, role, energy in (
            (0, "verse", 0.45),
            (8, "chorus", 0.94),
            (16, "break", 0.0),
            (24, "chorus", 1.0),
        )
    ]
    return score


def test_theme_returns_over_different_steps_and_quiet_break():
    intent = {"style": "pop", "direction": {"hook": ["high", "elbow"], "hook_fingers": "point"}}
    original = deepcopy(intent)
    plan = plan_choreography(song(), intent)
    assert intent == original
    assert validate(intent, "intent") and validate(plan)
    assert plan["phrasing"] == "staged"
    for t in (8, 24):
        row = next(h for h in plan["hands"] if h["beat"] == t)
        assert (row["r"], row["l"], row["r_fingers"]) == ("high", "elbow", "point")
        assert row["accent"] and row["hold"] > 0.3
    assert not any(16 < f["beat"] <= 24 for f in plan["footprints"])
    assert plan["phrases"][1]["motif"] != plan["phrases"][-1]["motif"]
    assert plan == plan_choreography(song(), intent)


def test_action_marks_arrival_instead_of_departure_across_tempo_change():
    score = song()
    score["times"] = [round(0.31 + min(t, 12) * 0.56 + max(0, t - 12) * 0.38, 5) for t in range(33)]
    plan = plan_choreography(
        score,
        {
            "cues": [
                {"beat": 4, "action": "lunge", "side": "l", "l": "open"},
                {"beat": 12, "action": "jump"},
                {"beat": 29, "action": "spin", "side": "r"},
            ]
        },
    )
    assert validate(plan)
    spin = plan["spins"][0]
    assert spin["beat"] + spin["duration"] == pytest.approx(29)
    assert any(h.get("hold_space") == "spin" for h in plan["hands"])
    motion = generate_motion(plan, map_rig(mannequin()))
    jump = select_highlights(motion, kinds=["jump"], limit=1)[0]
    assert abs(jump["beat"] - 12) < 0.2
    assert any(h["beat"] == 4 and h["l"] == "open" for h in plan["hands"])


def test_fast_tempo_keeps_the_theme_and_gives_the_legs_time():
    plans = [plan_choreography(song(bpm), style="kpop") for bpm in (84, 168)]
    assert len(plans[1]["footprints"]) < len(plans[0]["footprints"])
    for plan in plans:
        assert max(s["lift"] for s in plan["footprints"]) > 0.15
        assert next(h for h in plan["hands"] if h["beat"] == 8)["r"] == "open"


def test_vocal_and_bass_set_different_body_actions():
    score = song()

    def at(kind):
        score["accents"] = [{"beat": 2.37, "strength": 0.97, "kind": kind}]
        return plan_choreography(score)

    a, b = at("vocal"), at("bass")
    assert a["body"] != b["body"]
    assert any(h["beat"] == 2.37 and h["accent"] for h in a["hands"])
    assert a["footprints"] == b["footprints"]


def test_reject_ambiguous_requests_and_preserve_legacy_choices():
    score = song()
    assert "direction" not in plan_choreography(score, {"body": []})
    assert "direction" not in plan_choreography(score, {"footwork": "still"})
    assert "direction" not in plan_choreography(score, {"phrasing": "full"})
    for bad in (
        {"phrasing": "staged", "body": []},
        {"direction": {"hook_fingers": [-1] * 5}},
        {"cues": [{"action": "spin", "beat": 0.5}]},
        {"cues": [{"action": "jump", "beat": 8}, {"action": "hit", "beat": 9}]},
    ):
        with pytest.raises(ValueError):
            plan_choreography(score, bad)


def test_reference_uses_only_two_aggregates_and_requires_steady_camera():
    data = {
        "score_median": 0.9,
        "usable_fraction": 0.81,
        "tracking_fps": 24,
        "median_people": 1,
        "center_match": 1,
        "discarded": {},
        "camera": {
            "cut_candidates_s": [],
            "coverage": 0.8,
            "pan_p90_width_per_s": 0.03,
            "zoom_p90_per_s": 0.0,
        },
        "motion": {
            "contrast": {
                "limb_speed_p90_over_p50": 2.4,
                "foot_led_fraction": 0.11,
                "both_fast_fraction": 0.05,
                "velocity_samples": 90,
            }
        },
    }
    direction = reference_direction(data)
    assert set(direction) == {"contrast", "foot_focus"}
    assert direction["foot_focus"] > 0.5
    data["camera"]["cut_candidates_s"].append(0.8)
    with pytest.raises(ValueError):
        reference_direction(data)


def test_finger_detail_keeps_hand_and_shoulder_orientation():
    raw = mannequin()
    for digit in ("Index", "Middle"):
        xyz = np.array(raw["bones"]["RightHand"]["tail"])
        raw["bones"][digit + ".01.R"] = {
            "parent": "RightHand",
            "head": xyz.tolist(),
            "tail": (xyz + [0, 0.03, 0]).tolist(),
            "axes": np.eye(3).tolist(),
            "inherit_rotation": True,
            "deform": True,
            "locks": [False] * 3,
            "constraints": [
                {
                    "type": "LIMIT_ROTATION",
                    "space": "LOCAL",
                    "mute": False,
                    "order": "AUTO",
                    "influence": 1.0,
                    "degrees": {"x": [-10.0, 80.0]},
                }
            ],
        }
    rig = map_rig(raw)

    def move(fingers):
        return generate_motion(plan_choreography(make_score(100, 4), {"direction": fingers}), rig)

    a, b = move({}), move({"hook_fingers": "point"})
    assert not np.allclose(a["rotations"]["Middle.01.R"], b["rotations"]["Middle.01.R"])
    for role in ("r_upper_arm", "r_hand", "l_hand", "r_foot"):
        name = rig["roles"][role]
        np.testing.assert_array_equal(a["rotations"][name], b["rotations"][name])


def test_two_short_cues_and_fingers_do_not_replace_planned_timing():
    s = song()
    original = plan_choreography(s)
    changed = plan_choreography(s, {"cues": [{"beat": 8, "l_fingers": "two"}]})
    hands = changed["hands"]
    assert next(h for h in hands if h["beat"] == 8).pop("l_fingers") == "two"
    assert hands == original["hands"]
    plan = plan_choreography(
        s, {"phrasing": "staged", "cues": [{"beat": 5, "r": "open"}, {"beat": 5.3, "r": "fold"}]}
    )
    assert [h["beat"] for h in plan["hands"] if h["motif"] == "cue"] == [5, 5.3]


def test_head_can_turn_during_settle_without_retiming_either_arm():
    score = song()
    original = plan_choreography(score)
    intent = {"cues": [{"beat": 8, "gaze_settle": 0}]}
    revised = plan_choreography(score, intent)
    assert validate(intent, "intent") and validate(revised)
    rig = map_rig(mannequin())
    a, b = [generate_motion(p, rig) for p in (original, revised)]
    np.testing.assert_array_equal(a["positions"]["l_hand"], b["positions"]["l_hand"])
    np.testing.assert_array_equal(a["positions"]["r_hand"], b["positions"]["r_hand"])
    assert not np.allclose(a["positions"]["look"], b["positions"]["look"])
    assert next(h for h in revised["hands"] if h["beat"] == 8).pop("gaze_settle") == 0
    assert revised["hands"] == original["hands"]


def test_section_blocks_and_short_ending():
    s = make_score(134, 14)
    s["sections"] = [
        {"name": "first", "role": "verse", "start": 0, "end": 8, "energy": 0.8},
        {"name": "last", "role": "outro", "start": 8, "end": 14, "energy": 0.4},
    ]
    p = plan_choreography(s, {"sections": {"first": {"blocks": ["signal", "drive"]}}, "stage_radius": 0.35})
    assert p["phrases"][0]["motif"] == "signal/drive"
    assert p["hands"][-1]["beat"] + p["hands"][-1]["hold"] == pytest.approx(14)
    assert all(np.hypot(f["x"], f["front"]) <= 0.35 for f in p["footprints"])


@pytest.mark.parametrize("side", ["l", "r"])
def test_call_follows_the_song_then_returns_the_same_foot(side):
    score = make_score(116, 24)
    score["sections"] = [
        {"name": str(i), "role": role, "start": i * 8, "end": i * 8 + 8, "energy": energy}
        for i, (role, energy) in enumerate((("verse", 0.53), ("bridge", 0.34), ("verse", 0.53)))
    ]
    score["accents"] = [{"beat": t, "kind": "vocal", "strength": 1.0} for t in (10.72, 14.29)]
    intent = {"sections": {"bridge": {"lead": side, "blocks": ["call"]}}}
    p = plan_choreography(score, intent)
    assert validate(intent, "intent") and validate(p)
    assert p["phrases"][1]["motif"] == "call/call"
    a, b = [h for h in p["hands"] if h["beat"] in (10.72, 14.29)]
    assert a[side + "_fingers"] == "open" and b[side + "_fingers"] == "soft"
    assert a["hold"] > b["hold"] > 0
    origin, step, back = [s for s in p["footprints"] if s["side"] == side and s["beat"] < 16][-3:]
    assert origin["beat"] < 8 < step["beat"] < a["beat"] < b["beat"] < back["beat"]
    assert step["front"] > origin["front"]
    assert all(back[key] == origin[key] for key in ("x", "front", "yaw"))


def test_actions_follow_marks_across_named_sections_and_replay_as_explicit_cues():
    s = make_score(100, 20)
    s["sections"] = [
        {"name": "rise", "role": "build", "start": 0, "end": 4, "energy": 0.68},
        {"name": "a", "role": "chorus", "start": 4, "end": 12, "energy": 0.95},
        {"name": "b", "role": "chorus", "start": 12, "end": 20, "energy": 0.85},
    ]
    s["accents"] = [
        {"beat": t, "kind": part, "strength": 1.0}
        for t, part in [(6.8, "bass"), (11.25, "vocal"), (17, "melody")]
    ]
    intent = {"sections": {"chorus": {"actions": ["lunge", "jump", "spin"]}}}
    p = plan_choreography(s, intent)
    assert validate(intent, "intent") and validate(p)
    cues = p.pop("auto_cues")
    assert [c["beat"] for c in cues] == [6.8, 11.25, 17]
    assert p == plan_choreography(s, {"cues": cues})
    with pytest.raises(ValueError, match="準備と回復"):
        plan_choreography(s, {"sections": {"rise": {"actions": ["spin", "spin"]}}})


def test_switch_retains_one_arm_and_varies_the_repeated_step():
    score = song(150)
    intent = {"sections": {"chorus": {"blocks": ["switch", "answer"], "lead": "r"}}}
    p = plan_choreography(score, intent)
    assert validate(intent, "intent") and validate(p)
    lifts = []
    for t in (8, 24):
        rows = [h for h in p["hands"] if t <= h["beat"] < t + 3]
        assert len(rows) == 3
        a, b, c = rows
        assert a["l"] == b["l"] == c["l"]
        assert a["r"] == c["r"] and b["r"][2] < 0 < c["r"][2]
        assert a["gaze_settle"] == 0 and a["r_arc"][1] > 0
        assert any(row.get("r_swivel", 0) > 0 for row in p["body"] if t < row["beat"] < t + 2)
        lifts.append(next(f["lift"] for f in p["footprints"] if t < f["beat"] < t + 2))
    assert lifts[1] > lifts[0]


@pytest.mark.parametrize("side,sign", [("l", 1), ("r", -1)])
def test_prepare_release_with_steps_before_jump(side, sign):
    s = make_score(84, 16)
    s["sections"] = [{"start": 0, "end": 16, "name": "C", "role": "chorus", "energy": 0.9}]
    p = plan_choreography(
        s,
        {
            "style": "kpop",
            "direction": {"foot_focus": 0.73},
            "sections": {"chorus": {"blocks": ["theme", "drive", "sweep", "echo"], "lead": side}},
            "cues": [{"beat": 7.25, "action": "jump", "side": side}],
        },
    )
    look = next(b for b in p["body"] if 4.5 < b["beat"] < 5 and "gaze" in b)
    chest = next(b for b in p["body"] if 5 < b["beat"] < 5.4 and "turn" in b)
    prepare = next(h for h in p["hands"] if 5 < h["beat"] < 6)
    assert look["gaze"] * sign > 25 and chest["turn"] * sign > 15
    assert look["beat"] < chest["beat"] < prepare["beat"]
    assert prepare[side + "_fingers"] == "soft" and prepare[side + "_arc"][0] > 0


@pytest.mark.parametrize(("side", "direction"), [("l", 1), ("r", -1)])
def test_automatic_spin_releases_shoulders_after_hips(rig, side, direction):
    score = make_score(158, 8)
    score["sections"] = [dict(start=0, end=8, name="A", role="chorus", energy=0.96)]
    cue = {"beat": 5.5, "action": "spin", "side": side, side + "_fingers": "point"}
    plan = plan_choreography(score, {"style": "hiphop", "cues": [cue]})
    start = plan["spins"][0]["beat"]
    assert start + plan["spins"][0]["duration"] == pytest.approx(5.5)
    assert next(h for h in plan["hands"] if h["beat"] == 5.5)[side + "_fingers"] == "point"
    motion = generate_motion(plan, rig)
    p = motion["positions"]

    def angle(v):
        return direction * np.rad2deg(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))

    hips = angle(p["l_thigh"] - p["r_thigh"])
    shoulders = angle(p["l_upper_arm"] - p["r_upper_arm"])
    face = p["look"] - p["head"]
    head = angle(np.column_stack((-face[:, 1], face[:, 0])))
    before, after = np.interp([start, 5.5], motion["beat"], shoulders - hips)
    assert before < -5 and after > 5
    assert np.flatnonzero(head >= 360)[0] < np.flatnonzero(shoulders >= 360)[0] < np.searchsorted(motion["beat"], 5.5)
    assert evaluate(motion)["selection"]["status"] == "preview"
