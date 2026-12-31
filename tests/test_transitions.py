"""試験は主題の間で変える手と、担当者が指定した手や足跡を区別します。"""

from astra_dance.music import make_score
from astra_dance.plan import plan_choreography


def verse(beats):
    score = make_score(84, beats)
    score["sections"] = [dict(name="A", start=0, end=beats, role="verse", energy=0.79)]
    return score


def test_alternating_marks_protect_gestures_and_keep_finger_edits_local():
    score = verse(8)
    spec = {
        "sections": {"A": {"blocks": ["sweep", "echo"], "lead": "r"}},
        "direction": {"reply": ["high", "wing"]},
        "cues": [
            {"beat": 1, "r": "high", "l": "wing"},
            {"beat": 2, "r": "offer", "l": "heart"},
            {"beat": 4, "r": "elbow", "l": "star"},
        ],
    }
    automatic = plan_choreography(score, spec)
    by_beat = {h["beat"]: h for h in automatic["hands"]}
    assert by_beat[1]["r"] == "high" and by_beat[4]["l"] == "star"
    assert not by_beat[3]["accent"] and by_beat[3]["r"][2] < 0
    spec["cues"].append({"beat": 3, "r_fingers": "two"})
    fingers = plan_choreography(score, spec)
    by_beat[3]["r_fingers"] = "two"
    assert automatic == fingers
    spec["cues"][-1] = {"beat": 3, "r": "high"}
    authored = plan_choreography(score, spec)
    mark = next(h for h in authored["hands"] if h["beat"] == 3)
    assert mark["r"] == "high" and mark["accent"]


def test_travel_respects_cues_and_stage_radius():
    score = verse(24)
    spec = {"sections": {"A": {"blocks": ["drive", "answer"], "lead": "r"}}}

    def path(**changes):
        return {s["beat"]: s["x"] for s in plan_choreography(score, {**spec, **changes})["footprints"]}

    repeated = path()
    narrow = path(stage_radius=1.1)
    cues = [{"beat": 13, "r": "offer"}]
    reserved = path(cues=cues)
    assert narrow == path(stage_radius=1.1, cues=cues)
    assert all(8 < t <= 18.4 for t in repeated if repeated[t] != reserved[t])
    assert max(abs(repeated[t] - reserved[t]) for t in repeated) > 0.1
