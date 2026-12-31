"""試験は動作の変更箇所と過去の面の検査を引き継ぐ条件を分けて確認します。"""

import json
from copy import deepcopy

import numpy as np
import pytest

from astra_dance import cli, quality
from astra_dance.expression import expression_tracks
from astra_dance.io import encode, fingerprint, read, write
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.refine import motion_id, refine
from astra_dance.validation import validate


@pytest.fixture()
def take(rig):
    return generate_motion(plan_choreography(make_score(120, 4)), rig)


def _audit(motion):
    return {"model_id": "one", "motion_id": motion_id(motion), "plan_id": motion["plan_id"],
            "mesh": {"samples": 1, "intersections": []}}


def _check(before, after):
    output = quality.compare(before, after)
    assert validate(json.loads(encode(output))) == "comparison"
    return output["recheck"]


def test_only_shots_preserve_the_original_check(take):
    original = fingerprint(take)
    assert _check(take, take)["scope"] == "unchanged"
    camera = deepcopy(take)
    camera["plan"]["shots"] = [{"beat": 0, "mode": "full", "angle": 33}]
    camera["plan_id"] = fingerprint(camera["plan"])
    result = _check(take, camera)
    assert result["scope"] == "camera_only" and result["mesh_reuse"] == "check_model_and_audit"
    assert result["frames"] is None and result["changed_frames"] == 0
    previous = _audit(take)
    carried = quality.reuse_audit(camera, take, previous, model_id="one")
    digest = fingerprint([{k: v for k, v in take.items() if k not in ("plan", "plan_id")},
                          {k: v for k, v in take["plan"].items() if k != "shots"}, expression_tracks(take)])
    assert carried["reused_from"]["inputs"] == digest
    assert carried["mesh"] == previous["mesh"]
    with pytest.raises(ValueError):
        quality.reuse_audit(camera, take, previous, model_id="two")
    with pytest.raises(ValueError):
        quality.reuse_audit(camera, take, dict(previous, motion_id="wrong"))
    assert fingerprint(take) == original
    report = quality.evaluate(take)
    assert "recheck" not in quality.compare(report, report)
    assert "recheck" not in quality.compare(report, camera)


def test_local_rotation_and_manual_edit_need_a_new_audit(take):
    after = refine(take, fix="angle", frames=[14, 21], joint="head", degrees=[0, 3, 0])
    after["root"][2:5, 0] += .01
    result = _check(take, after)
    assert result["scope"] == "partial" and result["mesh_reuse"] == "blocked"
    expected = {name for name, values in take["rotations"].items()
                if not np.array_equal(values, after["rotations"][name])}
    assert set(result["bones"]) == expected | {"Pelvis"}
    assert result["bones"][:2] == ["Pelvis", "Head"]
    assert "root" in result["tracks"] and "rotations" in result["tracks"]
    assert result["ranges"][0] == [3, 5] and len(result["ranges"]) == 2
    assert cli._range(result["frames"], take["frames"]) == [
        f for start, end in result["ranges"] for f in range(start, end+1)
    ]
    with pytest.raises(ValueError):
        quality.reuse_audit(after, take, _audit(take))


def test_expression_alone_changes_visible_frames(take):
    take["rig"]["options"]["channels"] = {"smile": {"object": "Face", "property": "Smile"}}
    take["plan"]["expression"] = {"curves": {"smile": [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]}}
    take["plan_id"] = fingerprint(take["plan"])
    after = deepcopy(take)
    after["plan"]["expression"]["curves"]["smile"][2][1] = .5
    after["plan_id"] = fingerprint(after["plan"])
    result = _check(take, after)
    assert result["channels"] == ["smile"] and result["bones"] == []
    assert result["tracks"] == ["channels"] and result["mesh_reuse"] == "blocked"
    actual = np.flatnonzero(expression_tracks(after)[0]["values"]) + 1
    assert result["changed_frames"] == len(actual)
    assert cli._range(result["frames"], take["frames"]) == actual.tolist()
    with pytest.raises(ValueError):
        quality.reuse_audit(after, take, _audit(take))


@pytest.mark.parametrize("difference", ["fps", "frames", "end", "rig", "model", "settings", "every_frame"])
def test_full_review_is_conservative(take, difference):
    after = deepcopy(take)
    if difference == "fps":
        after["fps"] += 1
    elif difference == "frames":
        after = generate_motion(plan_choreography(make_score(120, 6)), take["rig"])
    elif difference == "end":
        after["plan"]["score"]["times"][-1] -= .0001
        after["plan_id"] = fingerprint(after["plan"])
    elif difference == "rig":
        after["rig"]["meshes"] += 1
    elif difference == "model":
        after["model_id"] = "other"
    elif difference == "settings":
        after["settings"]["support"] = "late"
    else:
        after["root"][:, 0] += .01
    result = _check(take, after)
    assert result["scope"] == "full" and result["mesh_reuse"] == "blocked"
    assert result["frames"] is None
    assert result["changed_frames"] == {"settings": 0, "every_frame": after["frames"]}.get(difference)
    with pytest.raises(ValueError):
        quality.reuse_audit(after, take, _audit(take))


def test_unresolved_channel_cannot_be_reused(take):
    take["rig"]["options"]["channels"] = {"missing": {"object": "Face", "property": "Unknown"}}
    result = _check(take, take)
    assert result["scope"] == "full" and result["mesh_reuse"] == "blocked"
    assert result["changed_frames"] is None and result["channels"] is None


def test_cli_keeps_every_interval_in_the_file(take, tmp_path, capsys):
    after = deepcopy(take)
    indices = np.arange(0, 20, 2)
    for rotations in after["rotations"].values():
        rotations[indices] *= -1
    before_file, after_file, out = [tmp_path / name for name in ("before.json", "after.json", "diff.json")]
    write(before_file, take)
    write(after_file, after)
    assert cli.main(["compare", str(before_file), str(after_file), "-o", str(out)]) == 0
    brief = json.loads(capsys.readouterr().out)
    full = read(out)
    assert validate(full) == "comparison"
    assert brief["recheck"] == quality.brief_recheck(full["recheck"])
    assert len(brief["recheck"]["bones"]) == 6
    assert brief["recheck"]["bones_remaining"] == len(take["rotations"]) - 6
    assert "ranges" not in brief["recheck"] and "tracks" not in brief["recheck"]
    assert full["recheck"]["ranges"] == [[int(i+1), int(i+1)] for i in indices]
    frames = brief["recheck"]["frames"]
    assert len(frames.split(",")) <= 8
    assert set(indices + 1) <= set(cli._range(frames, take["frames"]))
