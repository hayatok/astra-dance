"""試験は輪郭線だけの交差が指摘番号と手の補正に与える影響を調べます。"""

import pytest

from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import compare, diagnose, evaluate
from astra_dance.refine import motion_id, refine
from astra_dance.review import decide


def test_material_review_preserves_ids_and_excludes_outline_only(rig, score):
    take = generate_motion(plan_choreography(score), rig)
    frames = [20, 21, 23, 24, 25, 26, 27]
    hit = dict(pair=["r_hand", "torso"], status="tested", frames=frames,
               directions_cm=[[f, 1.8 if f == 24 else 7.0, *([8.0] * 8)] for f in frames])
    audit = dict(samples=take["frames"], intersections=[hit])
    raw = evaluate(take, audit=audit)
    hit["by_material"] = dict(surface={"frames": [24]}, outline={"frames": frames}, unknown={"frames": []})
    report = evaluate(take, audit=audit)
    assert report["summary"] == raw["summary"]
    assert report["selection"]["status"] == "revise"
    prior = diagnose(raw, code="collision")["items"]
    body, line = diagnose(report, code="collision")["items"]
    assert [x["problem"] for x in (line, body)] == [x["problem"] for x in prior]
    assert line["outline_only"] and "hand_path" not in line and line["review_frames"] == []
    assert body["frames"] == [23, 27] and body["review_frames"] == [[24, 24]]
    assert body["peak_frame"] == 24 and body["hand_path"]["offset_cm"] == [0.0, 2.0, 0.0]
    assert report["coverage"]["intersections"]["pairs"][0]["frames_by_material"]["outline"] == 7
    assert motion_id(refine(take, report=report, frames=(20, 21))) == motion_id(take)
    with pytest.raises(ValueError, match="輪郭線"):
        refine(take, report=report, problem=line["problem"], fix="hand-path", from_surface=True)
    fixed = refine(take, report=report, fix="hand-path", from_surface=True, fade=4)
    assert fixed["changes"][-1]["windows"] == [[20, 28]]
    assert fixed["changes"][-1]["offset_cm"] == [0.0, 2.0, 0.0]


def test_unknown_and_missing_frames_stay_in_review(rig, score):
    take = generate_motion(plan_choreography(score), rig)
    hit = dict(pair=["arm", "shirt"], frames=[21, 22, 23, 24],
               by_material=dict(surface={"frames": []}, outline={"frames": [21, 22, 23]},
                                unknown={"frames": [22]}))
    report = evaluate(take, audit=dict(samples=take["frames"], intersections=[hit]))
    (issue,) = diagnose(report, code="collision")["items"]
    assert issue["frames_by_material"] == dict(surface=0, outline=3, unknown=1, unclassified=1)
    assert not issue["outline_only"] and issue["review_frames"] == [[22, 22], [24, 24]]
    fixed = refine(take, report=report, problem=issue["problem"], fade=0)
    assert fixed["changes"][-1]["windows"] == [[22, 22], [24, 24]]


def test_compare_windows_requires_every_selected_frame(rig, score):
    take = generate_motion(plan_choreography(score), rig)

    def report(frames, surface, status="tested", **settings):
        hit = dict(pair=["arm", "shirt"], frames=[21, 22], samples=len(frames), status=status,
                   by_material=dict(surface={"frames": surface}, outline={"frames": [21, 22]},
                                    unknown={"frames": []}))
        mesh = dict(samples=len(frames), tested_frames=frames, config_id="arms",
                    intersections=[hit], **settings)
        return evaluate(take, audit=dict(mesh=mesh, model_id="dancer"))

    frames = [21, 22, 26, 27]
    before = report(frames, [22])
    lines = report(frames, [])
    assert lines["selection"]["status"] != "revise"
    assert not decide(lines, before, require_improvement=False, whole=False)["accepted"]
    shifted = report([21, 22, 28, 29], [])
    assert not decide(before, shifted, require_improvement=False)["accepted"]
    assert decide(before, lines)["accepted"]
    result = compare(before, report(frames, []))["intersections"]
    assert result["status"] == "compared_window"
    assert result["tested_ranges"] == [[21, 22], [26, 27]]
    assert result["pairs"][0]["delta"] == 0
    assert result["pairs"][0]["frames_by_material"]["surface"]["delta"] == -1
    assert compare(before, report([21, 22, 27, 28], []))["intersections"]["status"] == "different_inputs"
    for other in (report(frames, [], "partial"), report(frames, [], isolated_meshes=["arm"]),
                  report([21, 22, 26, 26], []), report([21, 23, 26, 27], [])):
        assert compare(before, other)["intersections"] == {"status": "incomplete", "pairs": []}
