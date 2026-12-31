"""試験処理は交差の原判定を保ったまま、カメラから確認する時刻を選べるか調べます。"""

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from astra_dance import contact_view, production
from astra_dance.io import encode
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import diagnose, evaluate
from astra_dance.refine import motion_id


def _validate(data, schema):
    path = Path(production.__file__).with_name("schemas") / f"{schema}.schema.json"
    jsonschema.validate(json.loads(encode(data)), json.loads(path.read_text("utf-8")))


def test_segment_midpoint_clips_both_triangles():
    # 水平な三角形は x=-1 から 1、斜めの三角形は x=0 から 2 で相手の平面と交わります。
    a = np.array([[-2.0, -1.0, 0.0], [2.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    b = np.array([[-1.0, -0.4, -1.0], [3.0, -0.4, -1.0], [1.0, 0.4, 1.0]])
    np.testing.assert_allclose(contact_view.midpoint(a, b), [0.5, 0.0, 0.0], atol=1.0e-9)
    for scale in (0.0001, 10.0):
        offset = np.array([20.0, -40.0, 13.0])
        actual = contact_view.midpoint(b * scale + offset, a[::-1] * scale + offset)
        np.testing.assert_allclose(actual - offset, [0.5 * scale, 0.0, 0.0], atol=1.0e-9)
    assert contact_view.midpoint(a, b + [3.0, 0.0, 0.0]) is None
    assert contact_view.midpoint(a, a) is None
    assert contact_view.midpoint(a, a + [0.0, 0.0, 1.0]) is None
    assert contact_view.midpoint(a, np.zeros_like(a)) is None


def test_camera_settings_and_identity(monkeypatch):
    monkeypatch.setattr(production, "_motion", lambda _: {"frames": 2})
    monkeypatch.setattr(production, "_apply", lambda *args, **kw: {"mesh": kw["audit"]})
    config = {"parts": {"a": ["arm"], "b": ["skirt"]}, "pairs": [["a", "b"]]}
    camera = {"name": "Camera"}
    on = dict(config, contact_camera=camera)
    invalid = [None, "Camera", {}, {"name": " "}, dict(camera, unexpected=True)]
    invalid.extend(dict(camera, max_samples=v) for v in (True, 0, 9, 1.25))
    for bad in [dict(config, contact_camera=v) for v in invalid] + [
        dict(on, isolate_parts=True),
        {"contact_camera": camera, "track_soles": True},
    ]:
        with pytest.raises(jsonschema.ValidationError):
            _validate(bad, "mesh_audit")
        with pytest.raises(ValueError, match="contact_camera"):
            production.audit_mesh(None, None, bad)

    def audit(settings):
        _validate(settings, "mesh_audit")
        return production.audit_mesh(None, None, settings)["mesh"]

    default = audit(on)
    assert default["contact_camera"] == {"name": "Camera", "max_samples": 3}
    assert default == audit(dict(config, contact_camera=dict(camera, max_samples=3)))
    ids = [
        audit(settings)["config_id"]
        for settings in (
            config,
            on,
            dict(config, contact_camera={"name": "Side"}),
            dict(config, contact_camera=dict(camera, max_samples=8)),
        )
    ]
    assert len(set(ids)) == 4


def test_camera_diagnostics_keep_hand_adjustment_and_raw_hits(rig, score):
    take = generate_motion(plan_choreography(score), rig)
    frames = [20, 21, 22]
    rows = [
        {
            "frame": f,
            "active": True,
            "status": status,
            "samples": [
                {
                    "projection": "outside" if status == "outside" else "inside",
                    "occlusion": "not_tested" if status == "outside" else status,
                }
            ],
        }
        for f, status in zip(frames, ("nearer_face", "no_nearer_face", "outside"))
    ]
    hit = {"pair": ["arm", "skirt"], "frames": frames, "samples": take["frames"], "status": "tested"}
    mesh = {"samples": take["frames"], "intersections": [hit]}
    audit = {"mesh": mesh, "plan_id": take["plan_id"], "motion_id": motion_id(take), "model_id": "skin"}
    raw = evaluate(take, audit=audit)
    hit["contact_view"] = rows
    mesh["contact_camera"] = {"name": "View"}
    report = evaluate(take, audit=audit)
    _validate(report, "report")
    assert raw["summary"] == report["summary"]
    (issue,) = diagnose(report, code="collision")["items"]
    assert issue["frames"] == [20, 22]
    assert issue["peak_frame"] == issue["contact_view"]["preview_frame"] == 21
    assert production.focus_frames(take, dict(report, issues=[issue])) == [21]
    group = report["coverage"]["intersections"]
    assert group["contact_camera"]["name"] == "View"
    assert group["pairs"][0]["camera_frames"] == {"nearer_face": 1, "no_nearer_face": 1, "outside": 1}
    assert report["coverage"]["camera"]["status"] == "untested"

    reused = evaluate(take, audit=audit, audit_from=take)
    (previous,) = diagnose(reused, code="collision")["items"]
    assert previous["contact_view"]["from_previous"] and previous["peak_frame"] == 20
    hit.update(pair=["r_hand", "torso"], directions_cm=[[f, f / 10.0, *([8.0] * 8)] for f in frames])
    (hand,) = diagnose(evaluate(take, audit=audit), code="collision")["items"]
    assert hand["hand_path"] and hand["peak_frame"] == 22 and hand["contact_view"]["preview_frame"] == 21
