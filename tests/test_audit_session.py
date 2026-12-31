"""試験は中断、再開、検査の識別と支持脚を切り替える区間を比較します。"""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from astra_dance import audit_session, meshcheck, sole
from astra_dance.camera import check_camera
from astra_dance.coverage import coverage
from astra_dance.io import fingerprint
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.refine import motion_id


def setup():
    motion = {"frames": 10, "rig": {"unit_scale": 1.},
              "contact": {"l": [0,1,1,1,1,1,1,1,1,1], "r": [0]*10},
              "pivot": {"l": [0,0,0,0,1,1,1,0,0,0]}}
    return motion, dict(frames=list(range(1, 11)), track_soles=True)


def _audit(_, m, config, bound, regions, progress):
    f = config["frames"]
    if progress:
        progress("surface", 1, f[0])
    trace = [(10 - i) * .001 for i in f]
    rows = [i for i in f if i in (2, 3, 4, 7, 10)]
    checks = [{"pair": ["a", "b"], "frames": rows, "samples": len(f), "status": "tested",
               "max_intersecting_triangles": max(rows, default=0)}]
    return dict(samples=len(f), tested_frames=f, intersections=checks,
                soles={"l": meshcheck._clearance(f, trace, m["contact"]["l"])})


def _sole(_, m, frames, progress):
    pivot = m["pivot"]["l"]
    schedule = sole._schedule(frames, np.asarray(m["contact"]["l"], bool) & (np.array(pivot)==0))
    track = sole._Track(schedule, [("Shoe", 0), ("Shoe", 1)], {"objects": ["Shoe"], "confidence": "medium"}, 0.)
    for f in sorted(set(frames) | track.anchors):
        track.add(f, np.array([[.001*f, .0, .0], [.003*f, .1, .005]]), pivot[f-1])
    return {"l": track.result("l")}


def _session(path, events, **kwargs):
    motion, cfg = setup()
    cfg["frames"] = kwargs.get("frames", cfg["frames"])
    session = (dict(folder=path, size=kwargs.get("size",3),
                    identity=dict(model=kwargs.get("model","a"), config=kwargs.get("config","c"),
                                  motion=kwargs.get("motion","m"))) if path else None)
    helper = SimpleNamespace(audit=_audit, _clearance=meshcheck._clearance)
    feet = SimpleNamespace(measure_soles=_sole, _schedule=sole._schedule, describe_contact=sole.describe_contact)
    return audit_session.run(None, motion, cfg, session, helper=helper, sole=feet,
                             bound=None, regions=None, emit=events)


@pytest.mark.parametrize("frames", [list(range(1,11)),[1,3,4,6,7,9,10]])
@pytest.mark.parametrize("size", [1,2,3,4,6])
def test_resume_in_contact_is_identical(tmp_path, frames, size):
    events = []

    def interrupt(e):
        if e["batch"] == 2 and e["stage"] == "surface":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _session(tmp_path, interrupt, size=size, frames=frames)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json", "part-000001.json"]
    after = _session(tmp_path, events.append, size=size, frames=frames)
    baseline = _session(None, None, frames=frames)
    assert after == baseline
    assert fingerprint(after) == fingerprint(_session(tmp_path, events.append, size=size, frames=frames))
    assert events[0]["stage"] == "reused" and events[-1]["completed"] == len(frames)
    subset = coverage(setup()[0], audit=after)
    assert subset["intersections"]["status"] == ("tested" if len(frames)==10 else "partial")
    assert subset["soles"]["l"]["flat"]["intervals"] == 2
    assert subset["soles"]["l"]["pivot"]["segments"][0]["radius_mm"] == (1 if len(frames)==10 else .5)


@pytest.mark.parametrize("change", ["config","model","motion","size"])
def test_reject_changed_inspection(tmp_path, change):
    _session(tmp_path, None)
    with pytest.raises(ValueError):
        _session(tmp_path, None, **{change: 4})


@pytest.mark.parametrize("damage", ["missing","wrong","extra","duplicate","truncated"])
def test_reject_damaged_batches(tmp_path, damage):
    _session(tmp_path, None)
    path = tmp_path / "part-000002.json"
    data = json.loads(path.read_text("utf8"))
    if damage=="missing":
        path.unlink()
    elif damage=="extra":
        (tmp_path/"part-888888.json").write_text("{}",encoding="utf8")
    elif damage=="truncated":
        path.write_text("{",encoding="utf8")
    else:
        data["data"]["tested_frames"] = [4,5,5]
        if damage=="duplicate":
            data["sha256"] = audit_session._digest(data["data"])
        path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError):
        _session(tmp_path, None)


def test_assessment_does_not_claim_other_tests(rig, score):
    m = generate_motion(plan_choreography(score), rig)
    report = evaluate(m)
    assert report["coverage"]["motion"] == "tested"
    assert report["coverage"]["applied"]["status"] == "untested"
    assert report["coverage"]["intersections"]["status"] == "untested"
    camera = check_camera(m)
    applied = {"verification":{"samples": m["frames"]}, "model_id":"source", "motion_id": motion_id(m)}
    row = evaluate(m, camera=camera, verification=applied)["coverage"]
    assert row["applied"]["status"] == "tested" and row["camera"]["surface"] == "untested"
    assert row["camera"]["occlusion"] == "untested"
    stale = deepcopy(camera)
    stale["motion_id"] = "other"
    with pytest.raises(ValueError):
        evaluate(m, camera=stale)
    with pytest.raises(ValueError):
        evaluate(m, verification=applied, camera=dict(camera, model_id="different"))
    with pytest.raises(ValueError):
        evaluate(m, verification={})


def test_buffer_contents_are_part_of_the_model_id(tmp_path):
    from astra_dance.production import _model_id
    path = tmp_path / "demo.gltf"
    data = tmp_path / "skin 1.bin"
    path.write_text(json.dumps({"buffers":[{"uri":"skin%201.bin"},{"uri":"data:application/octet-stream;base64,AA=="}]}))
    data.write_bytes(b"shape")
    before = _model_id(path)
    data.write_bytes(b"other")
    assert _model_id(path) != before
    path.write_text(json.dumps({"buffers":[{"uri":"https://example.invalid/sample.bin"}]}))
    with pytest.raises(ValueError, match="相対パス"):
        _model_id(path)
