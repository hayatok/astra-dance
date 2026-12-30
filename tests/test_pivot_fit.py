"""試験処理は足裏の一部を支点にする区間で、靴の回転と意図的な平行移動を区別します。"""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import mannequin
from test_schema import validator

from astra_dance import sole
from astra_dance.io import fingerprint
from astra_dance.kinematics import matrix, mv
from astra_dance.motion import generate_motion, refresh
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.quality import DEFAULTS, evaluate
from astra_dance.rig import Skeleton, map_rig
from astra_dance.sole_fit import _samples, _surface, predict_contacts


def rigged(turn=37.0):
    rig = map_rig(mannequin(turn=turn))
    sk = Skeleton(rig)
    rig["sole_profile"] = {}
    for s, sign in (("l", 1), ("r", -1)):
        points = np.array(
            [
                [-0.048, -0.153, -0.077, 0.01],
                [0.018, -0.148, -0.078, 0.05],
                [-0.040, -0.108, -0.080, 0.07],
                [0.041, -0.111, -0.080, 0.13],
                [-0.032, 0.050, -0.080, 0.39],
                [0.029, 0.052, -0.080, 0.49],
            ]
        )
        points[:, 0] *= sign
        points[:, :3] = points[:, :3] @ sk.world.T
        rig["sole_profile"][s] = {"status": "weighted", "samples": points.tolist()}
    return rig


def choreography(side, direction):
    score = make_score(120, 16)
    score["sections"] = [{"role": "chorus", "start": 0, "end": 16, "name": "A", "energy": 0.8}]
    step = {
        "beat": 9,
        "side": side,
        "x": 0.18 if side == "l" else -0.18,
        "front": 0.12,
        "yaw": 12,
        "air": 0.8,
        "lift": 0.12,
        "roll": [14, -8],
        "rock": 0.36,
    }
    intent = {
        "style": "jazz",
        "footwork": "sway",
        "stance": {"l": [0.18, 0.05, 5], "r": [-0.16, 0.05, -6]},
        "spins": [{"beat": 2, "duration": 2.5, "side": side, "direction": direction}],
        "jumps": [{"beat": 12, "air": 0.4, "trail": "r", "delay": 0.3, "roll": 12}],
        "footprints": [step],
    }
    return plan_choreography(score, intent)


@pytest.mark.parametrize("s,direction,fps", [("l", 1, 30), ("r", -1, 24), ("l", -1, 60), ("r", 1, 12)])
def test_compensated_turn_step_and_landing(s, direction, fps):
    rig, plan = rigged(), choreography(s, direction)
    inputs = fingerprint([rig, plan])
    motion = generate_motion(plan, rig, fps=fps)
    assert inputs == fingerprint([rig, plan])
    report = evaluate(motion)
    assert not {"slide", "float", "underground", "cache", "target"} & report["summary"]["counts"].keys()
    assert set(motion["pivot"][s]) == {-1, 0, 1}
    assert np.any((motion["contact"]["l"] + motion["contact"]["r"]) == 0)
    # 試験処理は補正された靴底の移動と、足首の骨に固定した従来の点の移動を区別します。
    tolerance = DEFAULTS["slide"] * Skeleton(rig).leg * 1000
    assert report["metrics"][s + "_slide_mm"] < tolerance
    assert report["metrics"][s + "_rigid_proxy_slide_mm"] > tolerance


def fixture_rocker(front, *, copies=1):
    sk = Skeleton(rigged(turn=-31.0))
    sign = 1 if front else -1
    sole = np.array(
        [
            [-0.06, -0.14, -0.08, 0.01],
            [0.02, -0.14, -0.08, 0.05],
            [-0.03, 0.04, -0.08, 0.58],
            [0.03, 0.04, -0.08, 0.49],
        ]
    )
    center = (sole[:2] if front else sole[2:])[:, :3].mean(axis=0)
    sole[:, :3] = sole[:, :3] @ sk.world.T
    sk.rig["sole_profile"]["l"]["samples"] = np.tile(sole, (copies, 1))
    n = 80
    pivot = np.zeros(n, dtype=int)
    pivot[10:68] = sign
    yaw = np.interp(np.arange(n), [12, 65], [0, 2 * np.pi])
    rotation = matrix(x=pivot * np.deg2rad(18.0), z=yaw)
    foot, shin = sk.roles["l_foot"], sk.roles["l_shin"]
    # 試験処理はすねと足首に同じ回転を与え、既知の中心の周りで靴全体を回転させます。
    body = SimpleNamespace(
        sk=sk, n=n, pos={foot: -mv(rotation, center)}, delta={foot: rotation, shin: rotation}
    )
    return body, np.ones(n, bool), pivot, body.pos[foot]


@pytest.mark.parametrize("front", [True, False])
def test_pure_rotation_and_continuous_drift_through_switches(front):
    body, mask, pivot, ankle = fixture_rocker(front, copies=512)
    drift, height = predict_contacts(body, "l", mask, pivot=pivot)
    np.testing.assert_allclose(drift, 0.0, atol=1e-12)
    np.testing.assert_allclose(height, 0.0, atol=1e-12)
    # 各区間の変位量は基準より小さくても、接地全体では基準を超えます。
    offset = body.sk.leg * np.interp(np.arange(body.n), [0, 9, 68, 79], [0, 0.002, 0.004, 0.006])
    ankle[:, :2] += offset[:, None] * [0.6, -0.8]
    drift, _ = predict_contacts(body, "l", mask, pivot=pivot)
    np.testing.assert_allclose(drift, offset, atol=1e-12)
    assert drift[-1] > body.sk.leg * DEFAULTS["slide"]


@pytest.mark.parametrize("at", [10, 39, 68])
def test_abrupt_motion_at_both_ends_of_rocker(at):
    body, mask, pivot, ankle = fixture_rocker(True)
    ankle[at:, 1] += 0.019
    drift, _ = predict_contacts(body, "l", mask, pivot=pivot)
    np.testing.assert_allclose(drift[:at], 0.0, atol=1e-12)
    np.testing.assert_allclose(drift[at:], 0.019, atol=1e-12)
    mask[at] = False
    pivot[at] = 0
    drift, _ = predict_contacts(body, "l", mask, pivot=pivot)
    np.testing.assert_allclose(drift, 0.0, atol=1e-12)


def test_only_active_pairs_are_compared():
    body, mask, pivot, _ = fixture_rocker(True)
    mask[:] = False
    mask[21] = True
    pivot[~mask] = 0
    drift, _ = predict_contacts(body, "l", mask, pivot=pivot)
    np.testing.assert_array_equal(drift, 0)
    for bad in (pivot[:-1], pivot * 2, np.full_like(pivot, 1), np.full(body.n, np.nan), ["x"] * body.n):
        with pytest.raises(ValueError, match="支点"):
            predict_contacts(body, "l", mask, pivot=bad)


def test_faults_detected_on_completed_motion():
    m = generate_motion(choreography("l", 1), rigged())
    original = m["root"].copy()
    for beat in (2.8, 8.12, 9.0, 11.5, 12.1):
        i = int(np.searchsorted(m["beat"], beat))
        assert m["pivot"]["l"][i] != 0
        moved = original.copy()
        moved[i, 0] += 0.015
        report = evaluate(refresh({**m, "root": moved}))
        # 着地の最初のフレームがずれた場合、検査処理は次のフレームで初めて移動を観測できます。
        detected = i + (1 if m["contact"]["l"][i - 1] else 2)
        assert any(
            v["code"] == "slide" and v["part"] == "l_foot" and v["frames"][0] == detected
            for v in report["issues"]
        )
    np.testing.assert_array_equal(m["root"], original)


def test_sidewall_candidates_and_unchanged_flat_motion():
    rig = rigged(turn=-30.0)
    sk = Skeleton(rig)
    foot = (
        np.array(
            [
                [-0.03, -0.14, -0.08],
                [0.03, -0.14, -0.08],
                [0.01, 0.04, -0.08],
                [0.00, -0.18, -0.07],
                [0.00, -0.03, -0.004],
            ]
        )
        @ sk.world.T
    )
    # 直立したときは 1 cm 高いつま先の縁が、靴を傾けたときには接地点になります。
    chosen = sole._tilted(rig, foot, np.zeros(len(foot)))
    assert chosen[3] and not chosen[4]
    extended = deepcopy(rig)
    row = extended["sole_profile"]["l"]
    row["vertices"] = len(row["samples"])
    row["pivot_samples"] = [[*foot[3].tolist(), 0.1]]
    validator("rig").validate(extended)
    sk2 = Skeleton(extended)
    flat = _samples(sk2, "l")
    assert len(flat[0]) == len(row["samples"])
    assert len(_surface(sk2, "l", flat)[0]) == len(row["samples"]) + 1
    plan = plan_choreography(make_score(115, 8), {"footwork": "step_touch"})
    a, b = (generate_motion(plan, profile) for profile in (rig, extended))
    for field in ("root", "rotations", "positions", "targets"):
        assert fingerprint(a[field]) == fingerprint(b[field])
    assert evaluate(a)["metrics"] == evaluate(b)["metrics"]


def test_flat_median_uses_original_ids_even_when_a_lower_sidewall_is_tracked():
    ids = [("shoe", 3), ("shoe", 7)]
    extra = [("shoe", 1), ("shoe", 3), ("shoe", 7)]
    track = sole._Track({1: 1, 2: 1}, ids, {"vertices": 2}, floor=0.0, height_ids=extra)
    track.add(1, np.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    track.add(2, np.array([[0.2, 0.0, -0.01], [0.0, 0.0, 0.0], [1.004, 0.0, 0.0]]))
    report = track.result("l")
    assert report["vertices"] == 2 and report["height_vertices"] == 3
    assert report["trace"][1]["drift"] == pytest.approx(0.002)
    assert report["drift_vertex"]["index"] == 7
    assert report["min_height"] == pytest.approx(-0.01)
    assert report["min_vertex"]["index"] == 1


def test_rigid_selection_excludes_rounded_boundary():
    rig = rigged()
    feet = {"l": [np.zeros(3)]}
    rows = [
        ("shoe", i, np.array(point[:3]), 0.0049999999)
        for i, point in enumerate(rig["sole_profile"]["l"]["samples"])
    ]
    result = {"status": "rigid", "objects": ["shoe"]}
    # 丸める前は剛体の条件を満たす頂点も、保存時にウェイトが 0.005 に達します。
    sole._pivot_samples(None, None, None, rig, feet, rows, [], 0, result)
    assert "pivot_samples" not in result


def test_rigid_center_and_prior_format():
    rig = rigged()
    for s in "lr":
        points = rig["sole_profile"][s]["samples"]
        rig["sole_profile"][s] = {"status": "rigid", "pivot_samples": [[*p[:3], 0.0] for p in points]}
    validator("rig").validate(rig)
    old = deepcopy(rig)
    for s in "lr":
        old["sole_profile"][s].pop("pivot_samples")
    plan = choreography("r", -1)
    before, after = (generate_motion(plan, profile) for profile in (old, rig))
    assert "r_rigid_proxy_slide_mm" not in evaluate(before)["metrics"]
    report = evaluate(after)
    assert report["metrics"]["r_slide_mm"] < report["metrics"]["r_rigid_proxy_slide_mm"]
    assert report["metrics"]["r_slide_mm"] < 1000 * DEFAULTS["slide"] * Skeleton(rig).leg
    # 処理は剛体の靴に全身旋回の中心の変更だけを適用し、各関節の局所角度を保ちます。
    assert fingerprint(before["rotations"]) == fingerprint(after["rotations"])


@pytest.mark.parametrize(
    "extra",
    [
        [],
        [[0, 0, -0.08, 2]],
        [[0, 0, -0.08, False]],
        [[0, 0, float("nan"), 0.1]],
        [[0, 0, -0.08, 0.1]] * 2043,
    ],
)
def test_invalid_pivot_samples(extra):
    sk = Skeleton(rigged())
    sk.rig["sole_profile"]["l"]["pivot_samples"] = extra
    with pytest.raises(ValueError, match="足裏"):
        _surface(sk, "l", _samples(sk, "l"))

def test_rigid_outline_tracks_sidewall_and_keeps_standing_height():
    from astra_dance.rock import _rigid_motion

    rig = rigged()
    sk = Skeleton(rig)
    floor = sk.point("l_foot")[2]
    points = np.array([[-.032, -.107, -floor], [.032, -.107, -floor],
                       [.031, .049, -floor], [-.032, .049, -floor],
                       [.006, -.146, -floor+.019], [.021, -.163, -floor+.032]])
    world = points @ sk.world.T
    far = np.tile((world[0] + [0, 0, .05])[None, :], (6555, 1))
    pick = sole._rigid_mask(rig, np.concatenate((far, world)))
    assert not pick[:len(far)].any()
    assert pick[-1]
    rig["sole_profile"]["l"] = dict(status="rigid", roll_outline=True,
                                       pivot_samples=[[*row, 0.] for row in world[pick[-len(world):]]])
    angle = np.deg2rad(np.linspace(-20, 50, 281))
    forward, height = _rigid_motion(sk, "l", angle, floor)
    z = points[:, 2] * np.cos(angle[:, None]) + points[:, 1] * np.sin(angle[:, None])
    np.testing.assert_allclose(height + floor + z.min(axis=1), 0., atol=1.e-7)
    assert height[80] == pytest.approx(0., abs=1.e-8)
    assert forward[80] == pytest.approx(0., abs=1.e-8)
    np.testing.assert_allclose(np.diff(forward)/np.diff(angle), .5*(height[1:]+height[:-1])+floor)
    assert _rigid_motion(sk, "r", angle, floor) is None
    _, _, span = _rigid_motion(sk, "l", angle, floor, with_span=True)
    assert span == pytest.approx(.156, abs=.001)
    # 試験は同じ骨格に丸い靴底を指定し、接点の切り替えに伴う高さの折れがない場合を調べます。
    arc = np.deg2rad(np.arange(-.75, .8, .25))
    points = np.column_stack([np.zeros(len(arc)), -floor*np.sin(arc), -floor*np.cos(arc)])
    rig["sole_profile"]["l"]["pivot_samples"] = [[*row, 0.] for row in points @ sk.world.T]
    _, _, round_span = _rigid_motion(sk, "l", angle, floor, with_span=True)
    assert abs(round_span) < 1.e-6


def test_rigid_outline_avoids_dipping_at_high_heel_angle(rig):
    sk = Skeleton(rig)
    floor = sk.point("r_foot")[2]
    points = [[-.02, -.11, -floor, 0.], [.02, -.11, -floor, 0.],
              [-.02, .05, -floor, 0.], [.02, .05, -floor, 0.], [0., -.16, -floor+.021, 0.]]
    rig["sole_profile"] = {"r": dict(status="rigid", toe_lever=.11, heel_lever=.05, pivot_samples=points)}
    plan = plan_choreography(make_score(120, 8), dict(footwork="sway", heel_lifts=[
        dict(beat=2, side="r", rise=1.2, hold=1.4, fall=1.3, angle=49.5)]))
    first = evaluate(generate_motion(plan, rig))["metrics"]
    rig["sole_profile"]["r"]["roll_outline"] = True
    second = evaluate(generate_motion(plan, rig))["metrics"]
    assert first["r_underground_mm"] > 10.
    assert second["r_underground_mm"] < .1
    assert second["r_slide_mm"] < 1.

@pytest.mark.parametrize("mode,side", [("single", "l"), ("travel", "r")])
def test_outline_keeps_turn_axis(mode, side):
    rig = rigged()
    sk = Skeleton(rig)
    for s in "lr":
        floor = sk.point(s + "_foot")[2]
        points = np.array([[0., -.109, -floor], [0., .053, -floor], [.027, -.153, .026 - floor],
                           [.005, -.146, .011 - floor], [-.023, -.171, .055 - floor]])
        rig["sole_profile"][s] = dict(status="rigid", roll_outline=True,
                                      pivot_samples=[[*p, 0.] for p in points @ sk.world.T])
    plan = choreography(side, 1)
    plan.pop("footprints")
    plan.pop("jumps")
    plan["spins"][0].update(mode=mode, roll=23.)
    if mode == "travel":
        plan["spins"][0]["pivot_span"] = .3
    m = generate_motion(plan, rig)
    q = evaluate(m)
    for s in "lr":
        assert q["metrics"][s + "_slide_mm"] < DEFAULTS["slide"] * sk.leg * 1000.
        assert q["metrics"][s + "_underground_mm"] < .1

    # 試験処理は跳躍で移動した後の旋回と、移動しなかった場合の旋回を重ねて比較します。
    plan["spins"][0]["beat"] = 8.
    plan["jumps"] = [dict(beat=3., air=.48)]
    anchor = generate_motion(plan, rig)
    plan["jumps"][0]["travel"] = [.31, .18]
    moved = generate_motion(plan, rig)
    delta = np.array([.31, -.18, 0.]) * sk.leg
    np.testing.assert_allclose(np.array(moved["root"])[210:350],
                               np.array(anchor["root"])[210:350] + delta, atol=2.e-5)


def test_cannot_turn_on_a_step_with_rocking_shoe(rig):
    plan = choreography("r", 1)
    plan["footprints"][0]["beat"] = 3.
    with pytest.raises(ValueError, match="(下ろし|回転|旋回|足を傾ける)"):
        generate_motion(plan, rig)
