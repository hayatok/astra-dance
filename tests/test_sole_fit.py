"""試験処理は足裏の直接計算、接地の切り替え、補正後の姿勢と不正な入力を確認します。"""

import numpy as np
import pytest
from conftest import mannequin
from scipy.spatial.transform import Rotation

from astra_dance.kinematics import T, norm, reconstruct
from astra_dance.motion import generate_motion
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.rig import Skeleton, map_rig
from astra_dance.sole_fit import _blocks, fit_leg, predict_contacts


@pytest.fixture(scope="module")
def motion():
    plan = plan_choreography(make_score(116, 16), {"footwork": "step_touch"})
    return generate_motion(plan, map_rig(mannequin(turn=37.0)))


@pytest.fixture()
def case(motion):
    sk = Skeleton(motion["rig"].copy())
    body = reconstruct(sk, motion["root"], motion["rotations"], motion["fps"])
    samples = np.array(
        [
            [-0.035, -0.125, -0.08, 0.11],
            [0.045, -0.125, -0.08, 0.16],
            [0.035, 0.051, -0.08, 0.47],
            [-0.026, 0.047, -0.08, 0.52],
            [0.03, -0.074, -0.078, 0.33],
        ]
    )
    samples[:, :3] = samples[:, :3] @ sk.world.T
    sk.rig["sole_profile"] = {"l": {"status": "weighted", "samples": samples.tolist()}}
    return body, np.asarray(motion["contact"]["l"], bool), samples


def direct(body, mask, samples):
    sk = body.sk
    ankle = sk.roles["l_foot"]
    shin = sk.roles["l_shin"]
    x, w = samples[:, :3] @ sk.world, samples[:, 3:]
    shoe = (x @ T(body.delta[ankle])) * (1.0 - w)
    leg = (x @ T(body.delta[shin])) * w
    vertices = (body.pos[ankle][:, None, :] + shoe + leg) @ sk.world.T
    trace = np.zeros(body.n)
    for i in np.flatnonzero(mask):
        if i == 0 or not mask[i - 1]:
            anchor = vertices[i, :, :2]
        trace[i] = norm(np.median(vertices[i, :, :2] - anchor, axis=0))
    return trace, vertices[:, :, 2].min(axis=1)


def test_world_axis_median_and_chunk_edges(case):
    body, mask, samples = case
    points = np.resize(samples, (2048, 4))
    body.sk.rig["sole_profile"]["l"]["samples"] = points
    mask = mask.copy()
    mask[:70] = True
    mask[70:73] = False
    mask[73:97] = True
    mask[97:] = False
    assert len(list(_blocks(body.n, len(points)))) > 1
    assert all((s.stop - s.start) * len(points) <= 65536 for s in _blocks(body.n, len(points)))
    drift, height = predict_contacts(body, "l", mask)
    expected = direct(body, mask, points)
    np.testing.assert_allclose(drift, expected[0], atol=1.0e-12)
    np.testing.assert_allclose(height, expected[1], atol=1.0e-12)
    assert not np.any(drift[~mask])
    assert drift[0] == drift[73] == 0.0


def test_fit_respects_root_other_leg_ankle_and_swing(case):
    body, mask, samples = case
    sk = body.sk
    thigh, shin, foot, toe = [sk.roles["l_" + name] for name in ("thigh", "shin", "foot", "toe")]
    saved = {name: v.copy() for name, v in body.pos.items()}
    initial = body.delta[foot].copy()
    before = direct(body, mask, samples)
    rigid = samples.copy()
    rigid[:, 3] = 0.0
    goal = np.maximum(0.0, direct(body, mask, rigid)[1])
    shift = fit_leg(body, "l")
    assert shift.shape == (body.n, 3)
    np.testing.assert_allclose(body.pos[foot], saved[foot] + shift, atol=1.0e-10)
    for name, point in saved.items():
        if name not in (shin, foot, toe):
            np.testing.assert_array_equal(body.pos[name], point)
    for a, b, length in zip((thigh, shin), (shin, foot), sk.legs["l"], strict=True):
        np.testing.assert_allclose(norm(body.pos[a] - body.pos[b]), length, atol=1.0e-10)
    restored = reconstruct(sk, body.root, body.rotations(), body.fps)
    np.testing.assert_allclose(restored.pos[toe], body.pos[toe], atol=1.0e-10)
    drift, height = predict_contacts(body, "l", mask)
    np.testing.assert_allclose((drift, height), direct(body, mask, samples), atol=1.0e-12)
    assert drift.max() < before[0].max() * 0.25
    assert np.max(np.abs(height[mask])) < 0.001
    assert np.max(np.abs(height[~mask] - goal[~mask])) < 0.002
    assert np.rad2deg(Rotation.from_matrix(body.delta[foot] @ T(initial)).magnitude()).max() <= 10.00001


@pytest.mark.parametrize("status", ["rigid", "unsupported", None])
def test_no_adjustment_for_unsupported_profile(case, status):
    body, mask, _ = case
    before = body.rotations()
    body.sk.rig["sole_profile"] = {"l": {"status": status}} if status else {}
    for side in "lr":
        assert fit_leg(body, side) is None
        assert predict_contacts(body, side, mask) is None
    for name, q in body.rotations().items():
        np.testing.assert_array_equal(q, before[name])


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        np.array(1.0),
        [[0] * 4] * 2049,
        [[0.1] * 3] * 4,
        [[0.0, 0.0, 0.0, -1.0]] * 4,
        [[0.0, 0.0, 0.0, 1.1]] * 4,
        [[0.0, np.nan, 0.0, 0.2]] * 4,
        [["0", 0.0, 0.0, 0.2]] * 4,
        [[0.0, [0.0], 0.0, 0.1]] * 4,
        [[0.0, float("inf"), 0.0, 0.1]] * 4,
        [[0.0, 0.0, -0.08, 0.1]] * 4,
        [[0.01 * i, 0.0, -0.08, True] for i in range(4)],
    ],
)
def test_malformed_samples_do_not_modify_pose(case, bad):
    body, mask, _ = case
    body.sk.rig["sole_profile"]["l"]["samples"] = bad
    before = body.pos[body.sk.roles["l_foot"]].copy()
    with pytest.raises(ValueError, match="calibrate-soles"):
        fit_leg(body, "l")
    with pytest.raises(ValueError, match="calibrate-soles"):
        predict_contacts(body, "l", mask)
    np.testing.assert_array_equal(body.pos[body.sk.roles["l_foot"]], before)


def test_invalid_contact_mask_and_no_contacts(case):
    body, mask, samples = case
    for bad in (mask[:-1], mask[:, None], np.full(body.n, 2), np.full(body.n, np.nan), [[0], [1, 2]]):
        with pytest.raises(ValueError, match="接地"):
            predict_contacts(body, "l", bad)
    empty = np.zeros(body.n, bool)
    drift, height = predict_contacts(body, "l", empty)
    assert not drift.any()
    np.testing.assert_allclose(height, direct(body, empty, samples)[1], atol=1.0e-12)


def test_rotating_a_raised_foot_keeps_clearance(case):
    body, _, samples = case
    sk = body.sk
    foot = sk.roles["l_foot"]
    angle = np.linspace(-21.0, 28.0, body.n)
    body.set(foot, world=Rotation.from_euler("x", angle[:, None], degrees=True).as_matrix())
    mask = np.zeros(body.n, bool)
    rigid = samples.copy()
    rigid[:, 3] = 0.0
    goal = np.maximum(0.0, direct(body, mask, rigid)[1])
    assert goal.max() > 0.025 and goal.min() == 0.0
    fit_leg(body, "l")
    drift, height = predict_contacts(body, "l", mask)
    assert not np.any(drift)
    assert np.abs(height - goal).max() < 0.003


def test_generation_and_quality_use_profile_only_on_selected_side(case, motion):
    body, mask, samples = case
    result = generate_motion(motion["plan"], body.sk.rig, fps=motion["fps"])
    for side in "lr":
        np.testing.assert_array_equal(motion["contact"][side], result["contact"][side])
    np.testing.assert_array_equal(motion["root"], result["root"])
    np.testing.assert_array_equal(motion["targets"]["r_foot"], result["targets"]["r_foot"])
    assert not np.array_equal(motion["targets"]["l_foot"], result["targets"]["l_foot"])
    actual = reconstruct(body.sk, result["root"], result["rotations"], result["fps"])
    drift, height = direct(actual, mask, samples)
    metrics = evaluate(result)["metrics"]
    assert "l_rigid_proxy_slide_mm" in metrics
    assert "r_rigid_proxy_slide_mm" not in metrics
    assert metrics["l_slide_mm"] == pytest.approx(1000 * drift.max(), abs=0.001)
    assert metrics["l_underground_mm"] == pytest.approx(1000 * max(0.0, -height.min()), abs=0.001)
    assert metrics["l_float_mm"] == pytest.approx(1000 * max(0.0, height[mask].max()), abs=0.001)
    assert metrics["l_target_mm"] < 0.005


def test_no_fit_with_external_controls(case):
    body, mask, _ = case
    body.sk.rig["controls"] = {"l_foot": "external"}
    assert fit_leg(body, "l") is None
    assert predict_contacts(body, "l", mask) is None
