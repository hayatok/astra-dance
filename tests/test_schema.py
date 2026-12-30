"""試験は配布用スキーマと、各処理が実際に読み書きする JSON を照合します。"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from functools import cache
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from conftest import mannequin
from astra_dance import production
from astra_dance.expression import expression_tracks
from astra_dance.io import encode, read
from astra_dance.motion import generate_motion, validate_motion
from astra_dance.music import make_score, validate_score
from astra_dance.phrasing import BOUNDS
from astra_dance.plan import GESTURES, STEPS, STYLES, plan_choreography, validate_plan
from astra_dance.quality import compare, evaluate
from astra_dance.refine import refine
from astra_dance.rig import map_rig

FORMATS = ("score", "intent", "plan", "override", "rig", "motion", "mesh_audit", "report", "comparison")


@cache
def validator(kind):
    path = files("astra_dance").joinpath("schemas").joinpath(f"{kind}.schema.json")
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


@pytest.fixture(scope="module")
def samples():
    score = make_score(120, 4)
    score["energy"] = [0.3, 0.5, 0.8, 0.6]
    score["accents"] = [{"beat": 1.5, "kind": "vocal", "strength": 0.88}]
    intent = {
        "style": "jazz",
        "sections": {"verse": {"motifs": ["custom"], "footwork": "step_touch", "phrase_beats": 2}},
        "motifs": {"custom": [[0, "reach", [0.2, 0.1, -0.8], 0.3], [1, "heart", "open"]]},
        "cues": [{"beat": 2.5, "l": [0.2, 0.3, -0.2, 0.5, 10, -8, 0.1]}],
        "body": [{"beat": 1, "lean": 5, "shift": 0.02, "accent": 0.6}],
        "expression": {"blink_beats": [1.25], "curves": {"smile": [[0, -0.2], [2, 0.5]]}},
        "edits": [{"beat": 2, "joint": "head", "degrees": [0, 0, 5]}],
    }
    override = {
        "roles": {"pelvis": "Pelvis"},
        "front": [0, -1, 0],
        "options": {
            "hem": [0.2, 0.15], "skirt_bones": [],
            "channels": {"smile": {"object": "Face", "property": "Smile", "gain": 0.5, "bias": 0.1}},
        },
    }
    mesh = {
        "parts": {"sleeve": ["Sleeve"], "skirt": ["Hem", "Ribbon"]},
        "pairs": [["sleeve", "skirt"]],
        "soles": {"r": ["Shoe.R"]},
        "frames": [7, 1, 7],
    }
    rig = map_rig(mannequin(a_pose=True), override)
    plan = plan_choreography(score, intent)
    before = generate_motion(plan, rig, fps=12)
    after = refine(before, fix="angle", frames=[2, 7], joint="r_hand", degrees=[1, 0, 0])
    report = evaluate(after, thresholds={"angular": 0.0})
    assert report["issues"] and report["choreography"]["recurrence"]
    values = dict(
        score=score, intent=intent, plan=plan, override=override, rig=rig,
        motion=after, mesh_audit=mesh, report=report, comparison=compare(before, report),
    )
    return json.loads(encode(values))


@pytest.mark.parametrize("kind", FORMATS)
def test_standalone_schemas(kind, samples):
    checker = validator(kind)
    schema = checker.schema
    nodes = [schema]
    while nodes:
        node = nodes.pop()
        if isinstance(node, list):
            nodes.extend(node)
        if isinstance(node, dict):
            if "$ref" in node:
                ref = node["$ref"]
                assert ref.startswith("#/$defs/") and ref[8:] in schema["$defs"]
            nodes.extend(node.values())
    checker.validate(samples[kind])
    checker.validate({**samples[kind], "agent_notes": {"source": "test"}})
    if "schema" in samples[kind]:
        assert not checker.is_valid({**samples[kind], "schema": "astra.other/1"})


def test_dictionary_values():
    intent = validator("intent").schema
    assert set(intent["properties"]["style"]["enum"]) == set(STYLES)
    assert set(intent["properties"]["footwork"]["enum"]) == set(STEPS)
    for kind in ("plan", "intent"):
        defs = validator(kind).schema["$defs"]
        assert set(defs["gesture"]["oneOf"][0]["enum"]) == set(GESTURES)
        for name in ("gesture", "edit", "body", "expression"):
            assert defs[name] == intent["$defs"][name]
        body = defs["body"]["properties"]
        assert body.keys() == BOUNDS.keys() | {"beat"}
        for key, limits in BOUNDS.items():
            assert (body[key]["minimum"], body[key]["maximum"]) == limits
    phrases = validator("plan").schema["$defs"]["phrase"]["properties"]
    sections = intent["$defs"]["section"]["properties"]
    assert set(phrases["footwork"]["enum"]) == set(sections["footwork"]["enum"]) == set(STEPS)


def test_documented_json():
    manual = Path(__file__).resolve().parents[1] / "docs/formats.md"
    blocks = re.findall(r"^```json\n(.*?)\n```$", manual.read_text(encoding="utf8"), re.M | re.S)
    data = dict(zip(("score", "intent", "override", "mesh_audit", "camera_intent"), map(json.loads, blocks), strict=True))
    shots = data.pop("camera_intent")
    validator("intent").validate(shots)
    data["intent"].update(shots)
    for kind, value in data.items():
        validator(kind).validate(value)
    rig = map_rig(mannequin(), data["override"])
    plan = plan_choreography(data["score"], data["intent"])
    assert plan["phrases"][-1]["footwork"] == "step_touch"
    assert plan["phrases"][-1]["yaw"] == -10
    validator("plan").validate(plan)
    validate_motion(generate_motion(plan, rig))


@pytest.mark.parametrize("style", STYLES)
def test_default_body_and_minimal(style, score):
    for choice in ("full", "minimal"):
        intent = {"style": style, "phrasing": choice}
        validator("intent").validate(intent)
        plan = plan_choreography(score, intent)
        assert bool(plan["body"]) == (choice == "full")
        validator("plan").validate(plan)


def test_rig_review_and_mapping():
    ik = read(Path(__file__).resolve().parents[1] / "examples/ik-map.json")
    validator("override").validate(ik)
    partial = {"controls": {"pelvis": "Pelvis"}}
    assert not validator("override").is_valid(partial)
    profile = map_rig(mannequin(), partial)
    assert not profile["ready"]
    validator("rig").validate(profile)
    assert not validator("rig").is_valid({**profile, "ready": True})


def test_expression_links(samples):
    rig = deepcopy(samples["rig"])
    rig["properties"] = {"Face": {"Smile": {"value": 0, "lo": 0, "hi": 1, "driven": False}}}
    validator("rig").validate(rig)
    assert validator("override").schema["properties"]["options"] == validator("rig").schema["then"]["properties"]["options"]
    track, = expression_tracks(samples["motion"])
    assert (track["object"], track["key"]) == ("Face", "Smile")
    assert track["values"][0] == 0
    assert track["values"][-1] == pytest.approx(0.35)


def test_mesh_options(samples, monkeypatch):
    # 試験は Blender を起動する直前に、API が組み立てた検査条件を受け取ります。
    monkeypatch.setattr(production, "_apply", lambda *args, **kw: {"mesh":kw["audit"]})
    motion = samples["motion"]
    check = validator("mesh_audit")
    explicit = production.audit_mesh(None, motion, samples["mesh_audit"])["mesh"]
    check.validate(explicit)
    assert explicit["frames"] == [1, 7]
    implicit = {"soles": {"l": ["Shoe.L"]}}
    check.validate(implicit)
    assert production.audit_mesh(None, motion, implicit)["mesh"]["frames"] == list(range(1, motion["frames"] + 1))
    config={"track_soles":True}
    check.validate(config)
    auto=production.audit_mesh(None,motion,config)["mesh"]
    assert auto["config_id"]!=explicit["config_id"] and auto["track_soles"]
    duplicate = {"parts": {"a": ["Hem"], "b": ["Hem"]}, "pairs": [["a", "b"]]}
    check.validate(duplicate)
    with pytest.raises(ValueError):
        production.audit_mesh(None, motion, duplicate)


@pytest.mark.parametrize(
    ("kind", "path", "replacement"),
    [
        ("score", ("times",), [0]),
        ("score", ("sections", 0, "name"), " "),
        ("score", ("sections", 0, "role"), "other"),
        ("score", ("accents", 0, "strength"), 1.1),
        ("intent", ("sections", "verse", "energy"), "high"),
        ("intent", ("motifs", "custom", 0), [4, "wave", "punch"]),
        ("intent", ("cues", 0), 1),
        ("intent", ("body", 0, "accent"), 3),
        ("intent", ("body", 0, "lean"), -30),
        ("intent", ("body", 0, "unknown_axis"), 0),
        ("intent", ("phrasing",), "auto"),
        ("intent", ("expression", "curves", "smile", 0), [0, 0, 1]),
        ("intent", ("expression", "curves", "smile"), []),
        ("intent", ("expression", "curves", "smile", 0), [0, -1.1]),
        ("plan", ("phrases", 0, "phase"), -0.4),
        ("plan", ("hands", 0, "l"), [0, 0, 0, 0]),
        ("plan", ("hands", 0, "r"), [0, 0, 0, 0, 175, 0, 0]),
        ("plan", ("edits", 0, "joint"), []),
        ("override", ("front",), [0, 0, 1]),
        ("override", ("options", "pole_angles_deg"), {"r_elbow_pole": 181}),
        ("override", ("options", "channels", "smile", "bias"), 11),
        ("rig", ("bones", "Pelvis", "axes", 0), [0, 1]),
        ("rig", ("roles",), {"head": "Head"}),
        ("motion", ("rig", "ready"), False),
        ("motion", ("root", 0), [1, 2]),
        ("motion", ("rotations", "Pelvis", 0), [1, 0, 0]),
        ("motion", ("contact", "l", 0), 2),
        ("motion", ("changes", 0, "windows", 0), [0, 2]),
        ("mesh_audit", ("pairs",), [["skirt", "skirt"]]),
        ("mesh_audit", ("frames",), [0]),
        ("mesh_audit", ("soles",), {"left": ["Shoe.L"]}),
        ("report", ("issues", 0, "frames"), [0, 7]),
        ("report", ("issues", 0, "suggestion"), None),
        ("comparison", ("change", "held_s", "delta"), "small"),
    ],
)
def test_invalid_structure(samples, kind, path, replacement):
    data = deepcopy(samples[kind])
    dest = data
    for field in path[:-1]:
        dest = dest[field]
    dest[path[-1]] = replacement
    assert not validator(kind).is_valid(data)


def test_cross_field_checks(samples):
    score = deepcopy(samples["score"])
    score["times"][2] = score["times"][1]
    plan = deepcopy(samples["plan"])
    plan["phrases"][0]["end"] += 1
    motion = deepcopy(samples["motion"])
    motion["root"].pop()
    for kind, data, check in (
        ("score", score, validate_score),
        ("plan", plan, validate_plan),
        ("motion", motion, validate_motion),
    ):
        validator(kind).validate(data)
        with pytest.raises(ValueError):
            check(data)
