"""試験は着点から保持終了までの動作と、その前後の補正範囲を別々に調べます。"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from conftest import mannequin
from jsonschema import Draft202012Validator

from astra_dance import cli
from astra_dance.io import encode, fingerprint, read, write
from astra_dance.motion import generate_motion, retarget
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.protection import Protection, increased_counts, same_pose
from astra_dance.quality import compare, evaluate
from astra_dance.refine import refine, refine_protected
from astra_dance.review import decide
from astra_dance.rig import map_rig
from astra_dance.validation import schema, validate

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
HOLD = slice(150, 158)
LEFT = {"rules": [{"beat": 10, "side": "l"}]}
BOTH = read(EXAMPLES / "protect-hold.json")


@pytest.fixture(scope="module")
def take():
    plan = plan_choreography(make_score(120, 16), read(EXAMPLES / "protect-hold-intent.json"))
    return generate_motion(plan, map_rig(mannequin()), avoid=False)


def test_saved_rules_use_the_same_schema():
    saved = schema("motion")["$defs"]["change"]["properties"]["protection"]
    for key in ("required", "type", "properties"):
        assert saved[key] == schema("protection")[key]
    validator = Draft202012Validator(saved)
    assert validator.is_valid(BOTH)
    assert not validator.is_valid({"rules": [{"side": "right", "beat": 0}]})


def test_rounding_and_quaternion_sign_are_not_a_correction(take):
    repeated = deepcopy(take)
    repeated["rotations"]["Head"][22] *= -1
    repeated["rotations"]["Head"][24, 1] += 1e-8
    assert same_pose(take, repeated)
    repeated["rotations"]["Head"][24, 1] += 1e-8
    assert not same_pose(take, repeated)
    result, summary = refine_protected(
        take, protection=LEFT, fix="angle", joint="head", frames=[130, 165], degrees=[0, 0, 0]
    )
    assert not summary["accepted"] and fingerprint(result) == fingerprint(take)


def test_visible_cue_and_rest_of_motion(take):
    original = fingerprint(take)
    before = evaluate(take)
    trial = refine(take, report=before)
    after = evaluate(trial)
    assert before["summary"]["counts"]["face"] > 0
    assert after["choreography"]["held_s"] < before["choreography"]["held_s"]
    assert not decide(before, after)["accepted"]
    chosen, summary = refine_protected(take, protection=BOTH, report=before)
    assert summary["accepted"] and not summary["increased"]
    assert summary["protected"]["frames"] == {"l": 8, "r": 8}
    assert summary["protected"]["overlapping_spans"] == 2
    assert not summary["conflicts"]
    assert summary["holds"][0]["before_s"] == summary["holds"][0]["after_s"] > 0
    assert "face" not in evaluate(chosen)["summary"]["counts"]
    assert chosen["changes"][-1]["protection"] == BOTH
    assert fingerprint(take) == original
    assert chosen["plan"] == take["plan"]
    for k in ("positions", "rotations", "targets"):
        for name, values in take[k].items():
            assert np.array_equal(values[HOLD], chosen[k][name][HOLD])
    assert np.array_equal(take["root"], chosen["root"])
    assert validate(json.loads(encode(chosen))) == "motion"


@pytest.mark.parametrize("joint", ["l_hand", "l_forearm", "l_upper_arm", "pelvis", "Spine"])
def test_required_ancestor_cannot_change(take, joint):
    result, summary = refine_protected(
        take, protection=LEFT, fix="angle", joint=joint, frames=[151, 158], degrees=[0, 3, 0]
    )
    assert not summary["accepted"] and summary["reasons"]
    info = summary["conflicts"][0]
    assert info["code"] == "protected" and info["side"] == "l"
    assert info["frames"] == [151, 158] and info["beat"] == 10
    assert result is not take and fingerprint(result) == fingerprint(take)


def test_finger_without_conventional_name_is_held():
    raw = mannequin()
    base = raw["bones"]["LeftHand"]
    raw["bones"]["tiny"] = dict(base, head=base["tail"], tail=[0.75, -0.01, 1.52], parent="LeftHand")
    rig = map_rig(raw)
    p = plan_choreography(make_score(120, 16), read(EXAMPLES / "protect-hold-intent.json"))
    m = generate_motion(p, rig)
    fixed, summary = refine_protected(
        m, protection=LEFT, fix="angle", joint="tiny", frames=[151, 158], degrees=[3, 0, 0]
    )
    assert not summary["accepted"] and summary["conflicts"][0]["side"] == "l"
    assert fingerprint(m) == fingerprint(fixed)


def test_edit_other_hand_and_preserve_outside_frames(take):
    edited, summary = refine_protected(
        take, protection=LEFT, fix="angle", joint="r_hand", frames=[151, 158], degrees=[0, 3, 0]
    )
    assert summary["accepted"] and summary["conflicts"] == []
    assert not np.array_equal(take["rotations"]["RightHand"], edited["rotations"]["RightHand"])
    for key in ("l_forearm", "l_hand", "l_tip"):
        assert np.array_equal(edited["positions"][key], take["positions"][key])
    for k in ("positions", "rotations", "targets"):
        for name, values in take[k].items():
            assert np.array_equal(values[:150], edited[k][name][:150])
            assert np.array_equal(values[158:], edited[k][name][158:])


def test_measured_hold_changes_when_other_arm_is_edited(take):
    out, summary = refine_protected(take, protection=LEFT)
    assert not summary["accepted"]
    diff = summary["conflicts"][0]
    assert diff["code"] == "held_s" and diff["beat"] == 10 and diff["before_s"] > diff["after_s"]
    assert fingerprint(out) == fingerprint(take)


def test_partial_edit_and_retarget_to_other_skeleton(take):
    spec = deepcopy(LEFT)
    edited, summary = refine_protected(
        take, protection=spec, fix="angle", joint="l_hand", frames=[130, 175], degrees=[0, 12, 0]
    )
    assert summary["accepted"]
    spec["rules"].clear()
    assert edited["changes"][-1]["protection"] == LEFT
    for rig in (take["rig"], map_rig(mannequin(named=False, arm=0.83, a_pose=True, turn=45))):
        base = retarget(take, rig)
        changed = retarget(json.loads(encode(edited)), rig)
        name = rig["roles"]["l_hand"]
        a, b = base["rotations"][name], changed["rotations"][name]
        assert np.array_equal(a[HOLD], b[HOLD])
        assert np.array_equal(base["positions"]["l_tip"][HOLD], changed["positions"]["l_tip"][HOLD])
        assert not np.array_equal(a[130:150], b[130:150])
        assert not np.array_equal(a[158:175], b[158:175])
        if rig is take["rig"]:
            assert np.array_equal(b, edited["rotations"][name])


def test_foreground_lock_on_feet(take):
    broken = deepcopy(take)
    broken["root"][151:157, 2] += 0.075
    selected, summary = refine_protected(broken, protection=LEFT, fix="feet", frames=[151, 158])
    assert not summary["accepted"]
    assert fingerprint(broken) == fingerprint(selected)


def test_no_silent_repair_of_unmeasured_mesh(take):
    audit = {"config_id": "test", "samples": 3, "intersections": []}
    before = evaluate(take, audit=audit)
    result, summary = refine_protected(take, protection=BOTH, report=before)
    assert not summary["accepted"] and any("メッシュ" in x for x in summary["reasons"])
    assert fingerprint(result) == fingerprint(take)
    seen = []

    def measure(motion):
        seen.append(motion["plan_id"])
        return deepcopy(audit)

    _, decision = refine_protected(take, protection=BOTH, measure=measure)
    assert decision["accepted"] and seen == [take["plan_id"]] * 2


def test_variable_tempo_offset_and_delays(rig):
    score = make_score(120, 8, offset=0.2)
    score["times"] = [0.2, 0.7, 1.2, 1.7, 2.2, 3.0, 3.8, 4.6, 5.4]
    plan = plan_choreography(score, {"cues": [{"beat": 4, "l": "high", "r": "ear", "hold": 0.5}]})
    row = next(h for h in plan["hands"] if h["beat"] == 4)
    row.update(l_delay=-0.2, r_delay=0.25)
    m = generate_motion(plan, rig, fps=30)
    guard = Protection(m, {"rules": [{"beat": 4}, {"beats": [0, 1], "side": "l"}]}, 3)
    assert [q["frames"] for q in guard.spans] == [[64, 78], [67, 84], [7, 21]]
    assert [q["side"] for q in guard.spans] == ["l", "r", "l"]
    assert not np.any(guard.locked["lr"][:6])


def test_agent_example_repetition_and_filters(rig):
    src = EXAMPLES / "agent"
    plan = plan_choreography(read(src / "score.json"), read(src / "intent.json"))
    m = generate_motion(plan, rig)
    config = read(EXAMPLES / "protect-agent.json")
    assert validate(config) == "protection"
    guard = Protection(m, config, 8)
    assert [(q["side"], q["frames"]) for q in guard.spans] == [
        ("r", [23, 31]),
        ("l", [83, 91]),
        ("l", [106, 120]),
        ("r", [106, 120]),
    ]
    sliced = Protection(m, {"rules": [{"motif": "cue", "beats": [1.5, 5.5], "side": "l"}]}, 4)
    assert [item["beat"] for item in sliced.spans] == [1.5, 4]
    repeated = Protection(m, {"rules": [{"motif": "cue", "side": "r"}]}, 4)
    assert [item["beat"] for item in repeated.spans] == [0, 1.5, 4, 5.5, 7]


def test_changed_counts_detail_and_rejection(take):
    before = evaluate(take)
    after = deepcopy(before)
    after["summary"] = {"reviews": 4, "errors": 0, "counts": {"hold": 3, "jerk": 1}}
    increases = {"hold": {"before": 0, "after": 3, "delta": 3}, "jerk": {"before": 0, "after": 1, "delta": 1}}
    assert compare(before, after)["increased"] == increased_counts(before, after) == increases
    assert not decide(before, after)["accepted"]
    assert not decide(before, after, require_improvement=False)["accepted"]
    _, decision = refine_protected(
        take, protection=BOTH, fix="angle", frames=[3, 4], degrees=[100, 0, 0], joint="head", fade=0
    )
    assert not decision["accepted"]
    assert decision["increased"]["angular"]["delta"] > 0
    assert any(row["code"] == "angular" for row in decision["increased_samples"])


@pytest.mark.parametrize(
    "rule",
    [
        {},
        {"beat": 10, "beats": [2, 3]},
        {"beat": 10, "side": "left"},
        {"beat": True},
        {"beat": 10, "unknown": 0},
        {"beats": [3, 2]},
        {"beats": [2, 2]},
        {"beats": [1, 17]},
        {"beats": [0.1, 0.101]},
        {"motif": "not-found"},
        {"motif": "circle", "beat": 10},
        {"beat": 0.7},
        {"beat": float("nan")},
        {"beat": float("inf")},
    ],
)
def test_unmatched_or_invalid_guard_is_an_error(take, rule):
    with pytest.raises(ValueError):
        Protection(take, {"rules": [rule]}, 0)


def test_timeline_and_report_identity(take):
    corrupted = deepcopy(take)
    corrupted["beat"][2] += 0.01
    with pytest.raises(ValueError, match="拍時刻"):
        refine_protected(corrupted, protection=BOTH)
    report = evaluate(take)
    report["motion_id"] = "0" * 64
    with pytest.raises(ValueError, match="検査結果"):
        refine_protected(take, protection=BOTH, report=report)
    with pytest.raises(ValueError, match="report"):
        refine_protected(take, protection=BOTH, report=report, fix="face")


def test_cli_keeps_input_and_rejects_conflict(take, tmp_path, capsys):
    Draft202012Validator.check_schema(schema("protection"))
    original = write(tmp_path / "original.json", take, False)
    output = tmp_path / "safe.json"
    args = [
        "refine",
        str(original),
        "--protect",
        str(EXAMPLES / "protect-hold.json"),
        "--fix",
        "angle",
        "--joint",
        "r_hand",
        "--degrees",
        "3",
        "0",
        "0",
        "--frames",
        "151:158",
        "-o",
        str(output),
    ]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ok"] and not result["decision"]["accepted"] and result["new_changes"] == 0
    assert read(original) == read(output)
