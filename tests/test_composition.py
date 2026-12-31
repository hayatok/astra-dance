"""試験は担当者が音を選び、別案を見てから採用と再編集を行う流れを確認します。"""

from copy import deepcopy

import numpy as np
import pytest

from astra_dance import io
from astra_dance.composition import choose, compile_design, load_session, new_design, song_map, start_session
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.rehearsal import rehearse, scene_windows
from astra_dance.validation import validate


def test_make_rehearse_choose_and_change(tmp_path, rig):
    plan = plan_choreography(make_score(110, 16, offset=0.303))
    source = tmp_path / "work"
    start_session(source, plan, focus=[0, 8], action="send", hit=2.5)
    base, sheet = load_session(source)
    assert sheet["decision"]["chosen"] is None
    assert io.read(source / "vocabulary.json")["body"]["drop"]["unit"] == "leg"
    takes = {name: compile_design(base, sheet, take=name) for name in ("base", "look")}
    session = rehearse(
        takes,
        rig,
        tmp_path / "review",
        beats=[[0.75, 3.5], [5, 7.5]],
        width=256,
        height=320,
        settings={"fps": 24},
        slow=True,
    )
    manifest = io.read(session["manifest"])
    assert (tmp_path / "review" / "review.html").is_file()
    for row in manifest["takes"]:
        report = io.read(tmp_path / "review" / row["report"])
        assert validate(report, "report") == "report"
        assert report["selection"]["status"] == row["selection"]
        for marker in row["checks"]:
            a, b = manifest["windows"][marker["window"] - 1]["frames"]
            assert a <= marker["frame"] <= b
    assert manifest["windows"][1]["preview_start_s"] > 0
    event = next(k for k in manifest["takes"][1]["watch"] if k["kind"] == "theme")
    assert event["beat"] == 2.5 and event["slow_s"] == pytest.approx(2 * event["preview_s"], abs=0.00002)
    manifest["decision"].update(chosen="look", reason="演者は相手の方を見てから手を差し出します。")
    path = io.write(tmp_path / "decision.json", manifest)
    chosen = choose(source, manifest=path)
    assert chosen["composition"]["decision"]["reason"] == manifest["decision"]["reason"]
    assert chosen["hands"] == takes["look"]["hands"]
    assert choose(source, take="base") == plan == base
    sheet["scenes"][0]["power"] = 0.5
    io.write(tmp_path / "design.json", sheet)
    io.write(tmp_path / "base.json", plan)
    with pytest.raises(ValueError, match="試写後に計画"):
        choose(tmp_path, manifest=path)


def test_edit_hands_body_and_footwork_independently(rig):
    plan = plan_choreography(make_score(102, 16))
    design = new_design(plan, focus=[0, 8], hit=2.75)
    scene = design["scenes"][0]
    scene.update(
        pins=[[1.5, 1.4], [4, 4.15]],
        feet="keep",
        borrow=[
            {"from": "base", "part": [4, 6], "layers": ["body"]},
            {"from": "look", "part": [4, 6], "layers": ["hands"]},
        ],
    )
    p = compile_design(plan, design, take="step")
    assert p["footprints"] == plan["footprints"]
    assert any(x["beat"] == 4.15 for x in p["hands"])
    assert [x for x in p["body"] if 4.15 <= x["beat"] < 5.97] == [
        x for x in plan["body"] if 4.15 <= x["beat"] < 5.97
    ]
    scene["rhythm"] = [{"beat": 3.5, "part": "knees"}, {"beat": 3.97, "part": "shoulder", "opposite": True}]
    accented = compile_design(plan, design, take="step")
    assert validate(accented) == "plan"
    assert p["hands"] == accented["hands"]
    a, b = [generate_motion(v, rig, fps=24) for v in (p, accented)]
    assert io.fingerprint(a["contact"]) == io.fingerprint(b["contact"])
    i = np.argmin(abs(np.array(a["beat"]) - 3.5))
    assert a["positions"]["pelvis"][i][2] > b["positions"]["pelvis"][i][2]
    scene["waves"] = [{"part": [4.3, 7.8]}]
    scene.pop("borrow")
    w = compile_design(plan, design, take="step")
    assert validate(w) == "plan"
    assert io.fingerprint(generate_motion(w, rig, fps=24)["contact"]) == io.fingerprint(a["contact"])


def test_study_and_stance(tmp_path):
    plan = plan_choreography(make_score(98, 16))
    study = {
        "expansion": {
            "status": "review",
            "arm_reach": [0.55, 0.71],
            "hip_low_lead_s": 0.18,
            "ankle_wide_lead_s": 0.1,
        }
    }
    active = tmp_path / "study"
    start_session(active, plan, focus=[0, 8], study=study)
    orig, sheet = load_session(active)
    assert "study" in sheet["takes"]
    assert (
        compile_design(orig, sheet, take="study")["body"] != compile_design(orig, sheet, take="step")["body"]
    )
    sheet["scenes"][0]["take"] = "study"
    assert song_map(plan, sheet)["listening"]["take"] == "study"
    copy = deepcopy(plan)
    isolated = tmp_path / "rejected"
    start_session(isolated, copy, focus=[0, 8], study={"expansion": {"status": "rejected"}})
    assert "study" not in load_session(isolated)[1]["takes"]
    assert plan == copy


def test_act_after_reprise_preserves_the_first_phrase_and_short_body_cues():
    base = plan_choreography(make_score(136, 16), style="pop")
    draft = new_design(base, focus=[0, 8], hit=2.5, side="r", action="invite", reprises=[(8, "insist")])
    assert scene_windows(draft, 16) == [[0, 16]]
    move = next(m for m in draft["takes"]["look"]["moves"] if m["at"] == 5.36)
    move["body"] = {"drop": 0.115, "hinge": 8}
    first = compile_design(base, draft, take="look")
    assert any(p["beat"] == 5.36 and p["drop"] == 0.115 for p in first["body"])
    assert first["composition"]["scenes"][0]["body_changes"][0]["status"] == "explicit"
    draft["scenes"][1]["reply"] = "withdraw"
    second = compile_design(base, draft, take="look")
    assert first["footprints"] == second["footprints"]
    assert first["hands"] != second["hands"]
    assert [p for p in first["hands"] if p["beat"] < 8] == [p for p in second["hands"] if p["beat"] < 8]
    move["at"] = 5.19
    close = compile_design(base, draft, take="look")
    assert close["composition"]["scenes"][0]["body_changes"][0]["status"] == "skipped"
    with pytest.raises(ValueError, match="開始"):
        new_design(base, focus=[0, 8], reprises=[(7, "mirror")])
