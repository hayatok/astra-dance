"""試験は接地と制動を個別に変え、従来の指摘をそのまま残すことを確認します。"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from astra_dance import dynamic_support
from astra_dance.dynamic_support import _AXES, _G, _limits, _moment, _physics, inspect_support
from astra_dance.io import encode, fingerprint, read
from astra_dance.motion import generate_motion, refresh
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate


def _forward(delay, shift=0.0, fps=30):
    t = (np.arange(fps * 3) - fps * 3 // 2 + 0.5) / fps
    k = np.sqrt(_G)
    f = 0.5 * np.exp(-k * np.abs(t))
    c = np.column_stack((0.8 * np.where(t < 0, f, 1 - f) + shift, np.zeros_like(t), np.ones_like(t)))
    v = np.column_stack((0.8 * f * k, np.zeros_like(t), np.zeros_like(t)))
    support = np.where(t >= delay, 0.8, 0.0) + shift
    edges = support[:, None] * _AXES[None, :, 0] + 0.055
    return _physics(
        c, v, _moment(c, v), edges, np.ones_like(t, bool), 1.0, fps, round(fps * 0.12), 2, compare=True
    )


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_step_timing_and_origin(fps):
    original = _forward(0.0, fps=fps)
    late = _forward(0.2, fps=fps)
    translated = _forward(0.2, shift=12.5, fps=fps)
    assert np.nanmax(original["xcom"]) > 0.50
    assert np.nanmax(original["pressure"]) < 0
    assert np.nanmax(original["pendulum"]) < 0
    assert np.nanmax(late["pressure"]) > 0.30
    np.testing.assert_allclose(late["pressure"], translated["pressure"], atol=1e-10, equal_nan=True)
    assert np.all(np.isnan(late["pressure"][~late["valid"]]))


def test_angular_momentum_and_air():
    n = 180
    t = np.arange(n) / 60.0
    c = np.column_stack((0.08 * np.cos(6 * t), np.zeros(n), np.ones(n)))
    v = np.column_stack((-0.48 * np.sin(6 * t), np.zeros(n), np.zeros(n)))
    h = np.column_stack((_G * 0.08 * np.sin(6 * t) / 6.0, np.zeros(n)))
    ground = np.ones(n, bool)
    ground[49:54] = False
    edges = np.full((n, len(_AXES)), 0.055)
    r = _physics(c, v, h, edges, ground, 1.0, 60, 7, 4, compare=True)
    assert np.nanmax(r["point"]) > 0.1
    assert np.nanmax(r["pressure"]) < 0
    assert not r["valid"][38:65].any()
    assert np.isnan(r["pressure"][38:65]).all()
    assert np.isnan(r["xcom"][49:54]).all()


def test_moving_support_bounds_and_vertical_load():
    n, fps = 240, 60
    t = np.arange(n) / fps
    c = np.column_stack((0.4 * t, -0.3 * t, 1.0 + 0.02 * np.cos(5.0 * t)))
    v = np.column_stack((0.4 + 0.0 * t, -0.3 + 0.0 * t, -0.10 * np.sin(5.0 * t)))
    edges = c[:, :2] @ _AXES.T + 0.055

    def sample(q, w, bounds):
        return _physics(q, w, _moment(q, w), bounds, np.ones(n, bool), 1.0, fps, 7, 4, compare=True)

    match = sample(c, v, edges)
    assert np.nanmax(match["pressure"]) < 0.0
    moved = c + [25.0, 37.0, 0.0]
    translated = sample(moved, v, moved[:, :2] @ _AXES.T + 0.055)
    np.testing.assert_allclose(match["pressure"], translated["pressure"], atol=1e-10)
    missed = sample(c, v, edges - 0.30 * _AXES[:, 0])
    assert np.nanmin(missed["excess_x"]) > 0.23
    assert np.nanmax(np.abs(missed["excess_y"])) < 1.0e-10
    v[120:, 2] -= 0.3
    drop = sample(c, v, edges)
    assert not drop["valid"][120]
    assert np.isnan(drop["pressure"][120])


def test_pivot_changes_available_contact():
    p = {"pelvis": np.zeros((3, 3))}
    for side in "lr":
        p[side + "_heel"] = np.tile([-0.1, 0.0, 0.0], (3, 1))
        p[side + "_ball"] = np.tile([0.2, 0.0, 0.0], (3, 1))
    on = {"l": np.ones(3, bool), "r": np.zeros(3, bool)}
    limits = _limits(p, on, {"l": np.array([-1, 0, 1]), "r": np.zeros(3)})
    np.testing.assert_allclose(limits[:, 0], [-0.1, 0.2, 0.2])
    np.testing.assert_allclose(limits[:, len(_AXES) // 2], [0.1, 0.1, -0.2])


def test_width_check_preserves_previously_reported_samples():
    points = [[x, y, 0.0, 0.0] for x in (-0.18, 0.18) for y in (-0.30, 0.30)]
    points.append([0.60, 0.0, 0.04, 0.0])
    width = dynamic_support._sole_width
    measure = width({"status": "weighted", "samples": points}, 2.0)
    assert measure == pytest.approx(0.09)
    for wrong in (None, [], [[1, 2], [3]], [[1, 2, 3, 4]], np.zeros((4, 4))):
        assert width({"status": "rigid", "pivot_samples": wrong}, 1.0) is None
    values = np.array([0.12, 0.11, 0.20, 0.18, 0.21, 0.11, 0.11, 0.13])
    readings = {"partial": np.zeros(8, bool), "floor": values.copy()}
    compare = dynamic_support._shoe_test
    widths = {"l": measure, "r": 0.065}
    result = compare(readings, widths, 1, 7, 30, 3)
    assert result == {"status": "changed", "remaining_frames": [[3, 5]], "peak_lower_legs": 0.195}
    assert compare(readings, widths, 3, 7, 30, 3)["status"] == "transient"
    assert compare(readings, widths, 2, 5, 30, 3)["status"] == "same"
    assert compare(readings, {"l": None, "r": measure}, 1, 7, 30, 3)["status"] == "unavailable"
    readings["partial"][0] = True
    assert compare(readings, widths, 1, 7, 30, 3)["status"] == "partial"
    np.testing.assert_array_equal(readings["floor"], values)


def _travel(rig):
    steps = [
        {"beat": b, "side": "lr"[i % 2], "x": x, "front": 0.0, "air": 1.25, "lift": 0.075}
        for i, (b, x) in enumerate([(1.76, 0.73), (3.52, 0.46), (5.28, 0.76), (7.04, 0.5)])
    ]
    plan = plan_choreography(make_score(120, 8), {"footprints": steps})
    return generate_motion(plan, rig)


def test_legacy_is_unchanged_and_cache_is_ignored(rig):
    m = _travel(rig)
    original = fingerprint(m)
    baseline = [issue for issue in evaluate(m)["issues"] if issue["code"] == "support"]
    assert baseline
    output = inspect_support(m)
    assert fingerprint(m) == original and "trace" not in output
    assert [(p["frames"], p["peak_frame"]) for p in baseline] == [
        (p["frames"], p["peak_frame"]) for p in output["legacy"]
    ]
    assert all("context" in row for row in output["legacy"])
    wrong = deepcopy(m)
    wrong["positions"]["pelvis"][12, 0] += 5.0
    assert inspect_support(wrong) == output
    assert encode(output)


def test_scale_and_chunk_boundaries(rig, monkeypatch):
    m = _travel(rig)
    expected = inspect_support(m, height_m=1.7, details=True)
    monkeypatch.setattr(dynamic_support, "_CHUNK", 37)
    actual = inspect_support(m, height_m=1.7, details=True)
    assert all(len(row) == m["frames"] for row in actual["trace"].values())
    assert actual["summary"] == expected["summary"]
    for key in actual["trace"]:
        np.testing.assert_allclose(
            np.asarray(actual["trace"][key], float),
            np.asarray(expected["trace"][key], float),
            atol=1.01e-5,
            equal_nan=True,
        )
    high = inspect_support(m, height_m=3.0, details=True)
    assert high["summary"]["height_m"] == 3.0
    assert high["trace"]["legacy"] == actual["trace"]["legacy"]
    assert high["trace"]["pressure"] != actual["trace"]["pressure"]
    assert [row["frames"] for row in high["legacy"]] == [row["frames"] for row in actual["legacy"]]
    for value in (0.0, -1.0, float("nan"), float("inf"), True, "1.60"):
        with pytest.raises(ValueError):
            inspect_support(m, height_m=value)
    with pytest.raises(ValueError):
        inspect_support(m, details=1)


def test_idle_and_static(rig):
    m = generate_motion(plan_choreography(make_score(90, 8), {"footwork": "still"}), rig)
    for k in m["rotations"]:
        m["rotations"][k][:] = m["rotations"][k][0]
    m["root"][:] = m["root"][0]
    frozen = refresh(m)
    report = inspect_support(frozen, details=True)
    assert report["reviews"] == []
    assert report["summary"]["valid_frames"] > 0
    assert max(abs(x) for x in report["trace"]["vx"]) < 1.0e-4


def test_spin_and_jump_suppress_extra_diagnoses(rig):
    example = Path(__file__).parents[1] / "examples" / "turn"
    m = generate_motion(plan_choreography(read(example / "score.json"), read(example / "intent.json")), rig)
    r = inspect_support(m, details=True)
    assert r["summary"]["air_frames"] > 0 and r["summary"]["turn_frames"] > 0
    spin = m["plan"]["spins"][0]
    active = np.abs(np.asarray(m["beat"]) - spin["beat"]) < 0.1
    assert not np.asarray(r["trace"]["usable"])[active].any()
    assert not (np.asarray(r["trace"]["usable"]) & np.asarray(r["trace"]["air"])).any()
    covered = np.zeros(m["frames"], bool)
    for ranges in r["excluded_by"].values():
        for a, b in ranges:
            covered[a - 1 : b] = True
    np.testing.assert_array_equal(covered, ~np.asarray(r["trace"]["usable"]))
    assert r["excluded_by"]["edge"] and r["excluded_by"]["flight_window"] and r["excluded_by"]["turn"]
    for row in r["reviews"]:
        assert row["code"] in ("hold", "drive", "timing", "braking")
        assert row["range_legs"][0] >= r["settings"]["threshold_legs"]
        assert row["cause"] and row["suggestion"]
        assert np.linalg.norm(row["excess_xy_legs"]) == pytest.approx(row["pressure_gap_legs"], abs=2e-5)
    assert encode(r)
