"""試験は条件を一つずつ変えたことと保存済みの集計値の整合性を確認します。"""

from __future__ import annotations

import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

spec = spec_from_file_location(
    "astra_ablation", Path(__file__).resolve().parents[1] / "studies" / "ablation.py"
)
ablation = module_from_spec(spec)
spec.loader.exec_module(ablation)


@pytest.mark.parametrize("bpm", ablation.TEMPOS)
def test_motif_changes_keep_the_same_schedule(bpm):
    alternatives = ablation.motif_plans(bpm)
    source = alternatives["repeat"]
    for plan in alternatives.values():
        assert plan["body"] == source["body"]
        assert plan["score"] == source["score"]
        for candidate, original in zip(plan["phrases"], source["phrases"], strict=True):
            assert {**candidate, "motif": original["motif"]} == original
        for candidate, original in zip(plan["hands"], source["hands"], strict=True):
            assert {
                **candidate,
                **{k: original[k] for k in ("motif", "l", "r")},
            } == original
        assert plan["hands"][:4] == source["hands"][:4]

    def pair(key):
        return key["l"], key["r"]

    expected = sorted(ablation.PAIRS.values())
    for i in range(0, 16, 4):
        assert (
            sorted(map(pair, alternatives["reorder"]["hands"][i : i + 4])) == expected
        )
    changed = alternatives["develop"]["hands"]
    assert pair(changed[4]) == pair(source["hands"][0])[::-1]
    assert changed[8]["l"] == "star"
    assert changed[14]["r"] == "open"


def test_each_control_variant_changes_one_setting():
    for key, options in ablation.OPTIONS.items():
        reference = ablation.BASE
        compared = reference | options
        assert compared.keys() == reference.keys()
        assert sum(reference[k] != v for k, v in compared.items()) == (
            0 if key == "base" else 1
        )


def test_angle_ignores_quaternion_sign():
    q = np.array([[1.0, 0.0, 0.0, 0.0]])
    assert ablation.max_angle(q, -q) == pytest.approx(0)
    assert ablation.max_angle(q, np.array([[1.0, 0.0, 1.0, 0.0]])) == pytest.approx(90)


def test_saved_results_use_matched_inputs_and_isolated_repair():
    path = Path(__file__).resolve().parents[1] / "docs/research/ablation.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert {(r["model"], r["bpm"]) for r in report["runs"]} == {
        (name, bpm) for name in ("Athlete", "Skater") for bpm in ablation.TEMPOS
    }
    for result in report["runs"]:
        cases = result["cases"]
        assert set(cases) == set(ablation.OPTIONS) | set(ablation.ORDERS) | {"patch"}
        assert len({cases[k]["plan_id"] for k in (*ablation.OPTIONS, "patch")}) == 1
        assert len({cases[k]["plan_id"] for k in ablation.ORDERS}) == 3
        assert result["patch"]["unchanged_outside"]
        for key, case in cases.items():
            change = case["change"]
            assert (
                change["beat_equal"]
                and change["contact_equal"]
                and change["foot_targets_equal"]
            )
            if key in (*ablation.ORDERS, "linear", "smooth"):
                assert change["root_equal"] and change["max_leg_local_delta_deg"] < 1e-4
    total = sum(r["cases"]["base"]["frames"] for r in report["runs"])
    assert set(report["videos"]) == set(ablation.GROUPS)
    for movie in report["videos"].values():
        assert movie["frames"] == total
        assert movie["fps"] == report["fps"]
