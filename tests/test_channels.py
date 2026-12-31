"""試験は指の担当、外部の局所回転、表情の対応先をモデルへの適用前に調べます。"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from conftest import mannequin
from scipy.spatial.transform import Rotation

from astra_dance.channels import attach_channels, auxiliary_names, preserve_channels
from astra_dance.io import encode, fingerprint, read, write
from astra_dance.kinematics import from_quat
from astra_dance.motion import generate_motion, refresh, retarget, validate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.refine import refine
from astra_dance.rig import Skeleton, map_rig
from astra_dance.validation import validate


def constraint(**kwargs):
    base = dict(type="LIMIT_ROTATION", space="LOCAL", mute=False, order="AUTO", influence=1.,
                degrees={"x": [-10., 80.]})
    return {**base, **kwargs}


def add_bone(raw, name, parent, controls=()):
    xyz = np.asarray(raw["bones"][parent]["tail"])
    raw["bones"][name] = dict(
        parent=parent, head=xyz.tolist(), tail=(xyz + [0., .03, .001]).tolist(),
        axes=np.eye(3).tolist(), constraints=list(controls), inherit_rotation=True, deform=True,
        locks=[False] * 3,
    )
    return raw["bones"][name]


@pytest.fixture
def raw():
    data = mannequin()
    add_bone(data, "D01.L", "LeftHand")
    add_bone(data, "Middle.01.R", "RightHand", [constraint()])
    add_bone(data, "Middle.02.R", "Middle.01.R", [constraint()])
    add_bone(data, "Ring.01.R", "RightHand", [constraint()])
    add_bone(data, "Hair.A", "Head")
    add_bone(data, "Hair.B", "Hair.A")
    add_bone(data, "Drop", "Head")
    target = dict(object_type="EMPTY", driven=False, value=0., lo=0., hi=1.)
    data["properties"] = {"Face": {"Blink": target, "Open": deepcopy(target)}}
    return data


@pytest.fixture
def channels():
    path = Path(__file__).resolve().parents[1] / "examples/channels-map.json"
    return read(path)


@pytest.fixture
def plan():
    return plan_choreography(make_score(110, 4), {
        "expression": {"curves": {"vowel": [[0, .2], [2, .9]]}},
        "cues": [{"beat": 1, "l": [.15, .6, -.3, .42, 0, 0, 1]}],
    })


@pytest.fixture
def editable(raw, channels, plan):
    return generate_motion(plan, map_rig(raw, channels), fps=24)


def samples(motion):
    n = motion["frames"]
    return {name: np.roll(Rotation.from_euler("x", np.linspace(0, .54, n)[:, None]).as_quat(), 1, axis=1)
            for name in sorted(auxiliary_names(motion["rig"]))}


def as_input(m):
    return json.loads(encode(m))


def test_inspect_channels(raw, channels):
    before = fingerprint([raw, channels])
    rig = map_rig(raw, channels)
    assert validate(rig) == "rig"
    assert validate(channels, "override") == "override"
    assert fingerprint([raw, channels]) == before
    result = rig["channel_info"]
    assert result["rotation_space"] == "local"
    assert result["rotation_order"] == "wxyz"
    assert result["summary"] == {
        "finger_tracks": 2, "finger_external": 1, "finger_excluded": 1,
        "auxiliary_external": 3, "auxiliary_available": 0,
        "expression_links": 2, "expression_review": 0, "expression_excluded": 0,
    }
    assert result["fingers"]["D01.L"] == dict(
        owner="astra", side="l", digit="index", segment=1, axis="z", direction=-1,
        limits_deg=[-24, 0], source="map", unit="deg", reason="manual_limit",
    )
    assert result["fingers"]["Middle.01.R"]["reason"] == "local_limit"
    assert result["fingers"]["Middle.02.R"]["owner"] == "external"
    assert result["fingers"]["Ring.01.R"]["reason"] == "disabled"
    assert result["auxiliary"]["Hair.B"]["parent"] == "Hair.A"
    assert result["auxiliary"]["Hair.B"]["group"] == "hair"
    assert result["expressions"]["vowel"]["unit"] == "weight"
    assert result["expressions"]["vowel"]["source"] == "curve"
    assert result["expressions"]["blink_l"]["limits"] == [0., 1.]
    assert all(row["reason"] in result["reasons"]
               for key in ("fingers", "auxiliary", "expressions") for row in result[key].values())


@pytest.mark.parametrize("entry,reason", [
    ({}, "no_local_limit"),
    ({"constraints": [constraint(space="WORLD")]}, "other_space"),
    ({"constraints": [constraint(mute=True)]}, "inactive_limit"),
    ({"constraints": [constraint(influence=0.)]}, "inactive_limit"),
    ({"constraints": [constraint(influence=.5)]}, "partial_limit"),
    ({"constraints": [constraint(degrees={"z": [0., 45.]})]}, "no_axis_limit"),
    ({"constraints": [constraint(degrees={"x": [0., 0.]})]}, "blocked_direction"),
    ({"constraints": [constraint(degrees={"x": [3., 2.]})]}, "invalid_range"),
    ({"constraints": [constraint(), constraint()]}, "multiple_limits"),
    ({"constraints": [constraint(type="COPY_ROTATION")]}, "controlled"),
    ({"locks": [True, False, False]}, "locked"),
    ({"driven_rotation": True}, "driven"),
    ({"inherit_rotation": False}, "no_inherit"),
])
def test_exclusion_is_actionable(raw, plan, entry, reason):
    changed = add_bone(raw, "LeftIndex1", "LeftHand")
    changed.update(entry)
    profile = map_rig(raw)
    info = profile["channel_info"]
    assert info["fingers"]["LeftIndex1"]["owner"] == "excluded"
    assert info["fingers"]["LeftIndex1"]["reason"] == reason
    assert info["fingers"]["D01.L"]["reason"] == "unrecognized"
    assert info["reasons"][reason]
    assert "LeftIndex1" not in generate_motion(plan, profile, fps=12)["rotations"]


def test_user_axis_is_effective_for_refresh_and_limited_manual_edits(editable):
    m = editable
    assert m["rig"]["bones"]["D01.L"]["constraints"] == []
    angles = Rotation.from_matrix(from_quat(m["rotations"]["D01.L"])).as_euler("xyz", degrees=True)
    assert np.max(np.abs(angles[:, :2])) < 1.e-5
    assert np.min(angles[:, 2]) == pytest.approx(-24, abs=.0001)
    assert np.max(angles[:, 2]) <= 0
    assert m["constraints"]["D01.L"]["max_correction_deg"] > 0
    fixed = refine(m, fix="angle", frames=[1, m["frames"]], joint="D01.L", degrees=[0, 0, -45])
    reset = Rotation.from_matrix(from_quat(fixed["rotations"]["D01.L"])).as_euler("xyz", degrees=True)
    assert np.allclose(reset[:, 2], -24, atol=.0001)
    assert "Middle.02.R" not in m["rotations"]
    assert "Ring.01.R" not in m["rotations"]


def test_intersection_never_widens_original_limit(raw, plan):
    spec = {"axis": "x", "limits_deg": [-5, 120]}
    rig = map_rig(raw, {"options": {"fingers": {"Middle.01.R": spec}}})
    assert rig["channel_info"]["fingers"]["Middle.01.R"]["model_limits_deg"] == {"x": [-10., 80.]}
    assert rig["channel_info"]["fingers"]["Middle.01.R"]["limits_deg"] == [-5, 80.]
    sk = Skeleton(rig)
    assert sk.bones["Middle.01.R"]["constraints"][0]["degrees"]["x"] == [-5, 80.]
    assert rig["bones"]["Middle.01.R"]["constraints"][0]["degrees"]["x"] == [-10., 80.]
    validate_motion(generate_motion(plan, rig))


def test_select_another_active_axis_after_inspection(raw, plan):
    b = raw["bones"]["Middle.01.R"]
    b["constraints"] = [constraint(order="ZXY", degrees={"z": [-36, 0]})]
    profile = map_rig(raw)
    row = profile["channel_info"]["fingers"]["Middle.01.R"]
    assert row["reason"] == "no_axis_limit" and row["model_limits_deg"] == {"z": [-36, 0]}
    options = {"fingers": {"Middle.01.R": {"axis": "z", "direction": -1}}}
    mapped = map_rig(raw, {"options": options})
    changed = generate_motion(plan, mapped)
    xyz = Rotation.from_matrix(from_quat(changed["rotations"]["Middle.01.R"])).as_euler("xyz", degrees=True)
    assert np.max(np.abs(xyz[:, :2])) <= 1.e-5
    assert np.min(xyz[:, 2]) >= -36.0001 and np.max(xyz[:, 2]) < 0.


def test_manual_middle_updates_tip(raw, plan):
    a = generate_motion(plan, map_rig(raw))
    opt = {"fingers": {"D01.L": {"digit": "middle", "segment": 3, "axis": "y",
                                   "limits_deg": [0, 55]}}}
    b = generate_motion(plan, map_rig(raw, {"options": opt}))
    assert "D01.L" in b["rotations"]
    assert not np.array_equal(a["positions"]["l_tip"], b["positions"]["l_tip"])
    assert np.array_equal(a["positions"]["r_tip"], b["positions"]["r_tip"])
    assert np.allclose(refresh(b)["positions"]["l_tip"], b["positions"]["l_tip"], atol=2.e-7)


def test_omitted_euler_order_from_an_external_map(raw, plan):
    previous = map_rig(raw)
    original = generate_motion(plan, previous)
    del raw["bones"]["Middle.02.R"]["constraints"][0]["order"]
    adjusted = map_rig(raw)
    assert "order" not in adjusted["bones"]["Middle.02.R"]["constraints"][0]
    updated = generate_motion(plan, adjusted)
    assert np.array_equal(original["rotations"]["Middle.02.R"], updated["rotations"]["Middle.02.R"])


def test_direction_and_duplicates(raw, plan):
    add_bone(raw, "RightIndex1", "LeftHand", [constraint()])
    add_bone(raw, "LeftThumb1", "LeftHand", [constraint()])
    add_bone(raw, "thumb.01.L", "LeftHand", [constraint()])
    profile = map_rig(raw)
    rows = profile["channel_info"]["fingers"]
    assert rows["LeftThumb1"]["reason"] == rows["thumb.01.L"]["reason"] == "duplicate_segment"
    assert rows["RightIndex1"]["reason"] == "wrong_side"
    updated = map_rig(raw, {"options": {"fingers": {
        "LeftThumb1": {"owner": "astra"}, "RightIndex1": {"side": "l"},
    }}})
    selected = generate_motion(plan, updated)["rotations"]
    assert "LeftThumb1" in selected and "RightIndex1" in selected and "thumb.01.L" not in selected
    with pytest.raises(ValueError, match="同じ指"):
        map_rig(raw, {"options": {"fingers": {"LeftThumb1": {"axis": "x"}, "thumb.01.L": {"axis": "x"}}}})


@pytest.mark.parametrize("options", [
    {"auxiliary": {"a": ["Unknown"]}},
    {"auxiliary": {"a": ["Spine"]}},
    {"auxiliary": {"a": ["LeftHand"]}},
    {"auxiliary": {"a": ["Middle.01.R"]}},
    {"auxiliary": {"a": ["Hair.A"], "b": ["Hair.A"]}},
    {"auxiliary": {"a": ["Hair.A", "Hair.A"]}},
    {"auxiliary": {"a": []}},
    {"fingers": {"Hair.A": {"digit": "ring", "segment": 1}}},
    {"fingers": {"Middle.01.R": {"side": "l"}}},
    {"fingers": {"D01.L": {"axis": "z"}}},
    {"fingers": {"D01.L": {"owner": "external"}}, "auxiliary": {"a": ["D01.L"]}},
    {"fingers": {"Middle.01.R": {"axis": "u"}}},
    {"fingers": {"Middle.01.R": {"axis": "x", "limits_deg": [-2, 185]}}},
    {"fingers": {"Middle.01.R": {"axis": "x", "limits_deg": [1, 42]}}},
    {"fingers": {"Middle.01.R": {"limits_deg": [-1, 30]}}},
    {"fingers": {"Middle.01.R": {"segment": 4}}},
    {"fingers": {"Middle.01.R": {"control": "Head"}}},
    {"fingers": {"Middle.01.R": {"direction": True}}},
])
def test_map_rejects_ambiguous_or_unsafe_targets(raw, options):
    with pytest.raises(ValueError):
        map_rig(raw, {"options": options})


@pytest.mark.parametrize("entry", [{"driven_rotation": True}, {"locks": [True, False, False]},
                                    {"constraints": [constraint(type="IK")]}])
def test_external_cannot_override_constraints(raw, channels, entry):
    raw["bones"]["Hair.A"].update(entry)
    with pytest.raises(ValueError, match="Hair.A"):
        map_rig(raw, channels)


def test_mapped_cloth_reserved(raw):
    add_bone(raw, "Cloth", "Pelvis")
    add_bone(raw, "Ribbon", "Cloth")
    with pytest.raises(ValueError, match="Ribbon"):
        map_rig(raw, {"options": {"skirt_bones": ["Cloth"], "auxiliary": {"cloth": ["Ribbon"]}}})


def test_property_summary_reports_unknown_driven_and_duplicate(raw, channels):
    labels = channels["options"]["channels"]
    labels["second"] = deepcopy(labels["vowel"])
    labels["absent"] = {"object": "Face", "property": "Lost"}
    labels["wrong"] = {"object": "Face", "property": "Other"}
    labels["old"] = {"object": "Face", "property": "Old"}
    values = raw["properties"]["Face"]
    values["Blink"]["driven"] = True
    values["Other"] = dict(values["Open"], object_type="ARMATURE")
    values["Old"] = {k: v for k, v in values["Open"].items() if k != "object_type"}
    info = map_rig(raw, channels)["channel_info"]
    assert info["summary"]["expression_review"] == 1 and info["summary"]["expression_excluded"] == 5
    assert {n: row["reason"] for n, row in info["expressions"].items()} == {
        "blink_l": "driven_property", "vowel": "duplicate_property", "second": "duplicate_property",
        "absent": "missing_property", "wrong": "wrong_object", "old": "check_object",
    }


def test_only_explicit_empty_and_the_selected_armature_receive_properties(raw, channels):
    arm = raw["armature"]
    assert arm != "OtherRig"
    scalar = dict(value=.3, lo=0., hi=1., driven=False, object_type="ARMATURE")
    raw["properties"][arm] = {"Open": scalar, "Controlled": dict(scalar, driven=True)}
    raw["properties"]["OtherRig"] = {"Open": scalar}
    initial = map_rig(raw, channels)["channel_info"]["expressions"]
    assert initial["vowel"]["object"] == "Face"
    links = channels["options"]["channels"]
    links["vowel"]["object"] = arm
    links["alternative"] = {"object": "OtherRig", "property": "Open"}
    links["guarded"] = {"object": arm, "property": "Controlled"}
    info = map_rig(raw, channels)["channel_info"]["expressions"]
    assert info["vowel"]["reason"] == "armature_property"
    assert info["blink_l"]["reason"] == "property"
    assert info["alternative"]["reason"] == "wrong_object"
    assert info["guarded"]["reason"] == "driven_property"


def test_attach_refresh_retarget_and_reapply(editable):
    m = editable
    registered = samples(m)
    assert m["external"] == {"status": "pending", "retained": 0, "missing": sorted(registered)}
    digest = fingerprint(m)
    out = attach_channels(m, registered)
    assert fingerprint(m) == digest
    assert out["external"] == {"status": "complete", "retained": 4, "missing": []}
    assert not np.array_equal(out["positions"]["r_tip"], m["positions"]["r_tip"])
    assert np.allclose(refresh(out)["positions"]["r_tip"], out["positions"]["r_tip"], atol=2.e-7)
    assert validate(as_input(out)) == "motion"
    legacy = as_input(out)
    legacy["rig"].pop("channel_info")
    legacy["rig"]["options"].pop("auxiliary")
    legacy["rig"]["options"].pop("fingers")
    legacy.pop("external")
    assert validate(legacy) == "motion"
    for result in (
        generate_motion(m["plan"], m["rig"], fps=m["fps"], preserve=legacy),
        preserve_channels(m, legacy),
        retarget(legacy, m["rig"]),
        retarget(out, m["rig"]),
        refresh(out),
        refine(out, fix="face", frames=[2, 32]),
    ):
        validate_motion(result)
        assert result["external"] == out["external"]
        assert all(np.array_equal(q, result["rotations"][name]) for name, q in registered.items())
    assert all(np.array_equal(out["rotations"][name], q) for name, q in m["rotations"].items())
    for key in ("plan", "root", "beat", "contact", "targets", "constraints"):
        assert fingerprint(m[key]) == fingerprint(out[key])
    registered["Drop"][0] = 0
    assert np.linalg.norm(out["rotations"]["Drop"][0]) == pytest.approx(1.)


@pytest.mark.parametrize("fault", ["extra", "missing", "frames", "norm", "flip", "nan", "limits"])
def test_attach_rejects_invalid_samples(editable, fault):
    data = samples(editable)
    if fault == "extra":
        data["Head"] = data["Hair.A"]
    if fault == "missing":
        del data["Hair.A"]
    if fault == "frames":
        data["Drop"] = data["Drop"][1:]
    if fault == "norm":
        data["Drop"][0, :] = 0.
    if fault == "flip":
        data["Drop"][1] *= -1.
    if fault == "nan":
        data["Drop"][2, 0] = np.nan
    if fault == "limits":
        data["Middle.02.R"][4] = np.roll(Rotation.from_euler("x", 95, degrees=True).as_quat(), 1)
    with pytest.raises(ValueError):
        attach_channels(editable, data)


def test_preserve_refuses_wrong_skeleton_or_timebase(editable, plan, raw, channels):
    source = attach_channels(editable, samples(editable))
    other = map_rig(mannequin(size=1.3))
    with pytest.raises(ValueError, match="基準姿勢"):
        generate_motion(plan, other, fps=24, preserve=source)
    with pytest.raises(ValueError, match="拍時刻"):
        generate_motion(plan, map_rig(raw, channels), fps=23, preserve=source)
    adjusted = deepcopy(plan)
    adjusted["score"]["times"][1] += .01
    with pytest.raises(ValueError, match="拍時刻"):
        generate_motion(adjusted, editable["rig"], fps=24, preserve=source)
    with pytest.raises(ValueError, match="外部回転の登録"):
        generate_motion(plan, map_rig(raw), fps=24, preserve=source)
    raw["bones"]["Drop"]["head"][1] += .02
    target = retarget(source, map_rig(raw, channels))
    assert target["external"]["status"] == "pending" and "Drop" not in target["rotations"]
    source["rotations"].pop("Drop")
    with pytest.raises(ValueError, match="外部回転"):
        validate_motion(source)


def test_external_conflict_with_plan_edit(plan, raw, channels):
    plan["edits"] = [{"joint": "Drop", "beat": 2, "degrees": [5, 0, 0]}]
    with pytest.raises(ValueError, match="外部処理"):
        generate_motion(plan, map_rig(raw, channels))


def test_recompute_finger_decisions_when_profile_is_edited(raw, plan):
    prior = map_rig(raw)
    adjusted = deepcopy(prior)
    adjusted["bones"]["Middle.02.R"]["constraints"] = []
    result = generate_motion(plan, adjusted)
    assert prior["channel_info"]["fingers"]["Middle.02.R"]["owner"] == "astra"
    assert result["rig"]["channel_info"]["fingers"]["Middle.02.R"]["reason"] == "no_local_limit"
    assert "Middle.02.R" not in result["rotations"]
    prior.pop("channel_info")
    assert "Middle.02.R" in generate_motion(plan, prior)["rotations"]


def test_external_parent_controls_middle_tip(raw, plan):
    add_bone(raw, "Bridge", "RightHand")
    raw["bones"]["Middle.01.R"]["parent"] = "Bridge"
    rig = map_rig(raw, {"options": {"auxiliary": {"metacarpal": ["Bridge"]}}})
    m = generate_motion(plan, rig)
    updated = attach_channels(m, samples(m))
    assert not np.array_equal(updated["positions"]["r_tip"], m["positions"]["r_tip"])
    assert np.allclose(refresh(updated)["positions"]["r_tip"], updated["positions"]["r_tip"], atol=2.e-7)
    assert np.array_equal(updated["positions"]["l_tip"], m["positions"]["l_tip"])


def test_external_finger_not_modified_by_refine(raw, plan):
    rig = map_rig(raw, {"options": {"fingers": {"Middle.02.R": {"owner": "external"}}}})
    m = generate_motion(plan, rig)
    out = attach_channels(m, samples(m))
    for fix in ("angle", "smooth"):
        with pytest.raises(ValueError, match="外部処理"):
            refine(out, fix=fix, joint="Middle.02.R", frames=[5, 26], degrees=[5, 0, 0])


def test_cli_preserve_from_reports_pending_and_complete(raw, plan, channels, monkeypatch, tmp_path, capsys):
    from astra_dance import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("astra_dance.rig.run_blender", lambda *args, **kwargs: raw)
    write("mapping.json", channels)
    write("plan.json", plan)
    assert cli.main(["inspect-rig", "example.glb", "--map", "mapping.json", "-o", "rig.json"]) == 0
    brief = json.loads(capsys.readouterr().out)
    assert brief["channels"]["finger_tracks"] == 2 and brief["channels"]["auxiliary_external"] == 3
    args = ["generate-motion", "plan.json", "rig.json", "--fps", "24"]
    assert cli.main([*args, "-o", "base.json"]) == 0
    brief = json.loads(capsys.readouterr().out)
    assert brief["external"] == {"status": "pending", "retained": 0, "missing": 4}
    base = read("base.json")
    saved = attach_channels(base, samples(base))
    write("source.json", saved, pretty=False)
    assert cli.main([*args, "--preserve-from", "source.json", "-o", "saved.json"]) == 0
    brief = json.loads(capsys.readouterr().out)
    assert brief["external"] == {"status": "complete", "retained": 4, "missing": 0}
    assert fingerprint(read("saved.json")["rotations"]) == fingerprint(saved["rotations"])
    assert cli.main([*args, "--preserve-from", "base.json", "-o", "invalid.json"]) == 2
    assert "不足" in json.loads(capsys.readouterr().err)["message"]
    assert not Path("invalid.json").exists()


@pytest.mark.parametrize("update", [
    {"axis": "y", "limits_deg": [0, 0]},
    {"limits_deg": [0, 30]},
    {"axis": "x", "limits_deg": [1, 55]},
    {"side": "left"},
    {"owner": "outside"},
    {"direction": 0},
    {"segment": 5},
    {"digit": "wrist"},
    {"sidee": "l"},
])
def test_invalid_finger_schemas(raw, update):
    options = {"fingers": {"Middle.01.R": update}}
    with pytest.raises(ValueError):
        validate({"options": options}, "override")
    rig = map_rig(raw)
    rig["options"] = options
    with pytest.raises(ValueError):
        validate(rig, "rig")
