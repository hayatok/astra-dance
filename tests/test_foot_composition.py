"""試験は二歩の指示から元の立ち位置に戻る動作を確認します。"""

from astra_dance.composition import compile_design, new_design
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography


def test_collect_then_return_before_next_phrase():
    plan = plan_choreography(make_score(104, 16))
    design = new_design(plan, focus=[0, 8], side="r")
    design["takes"]["step"]["feet"] = {
        "steps": [{"at": 1.25, "move": "open"}, {"at": 2, "move": "collect", "opposite": True}]
    }
    result = compile_design(plan, design, take="step")
    steps = result["composition"]["scenes"][0]["steps"]
    assert [(s["side"], s["auto"]) for s in steps] == [("r", False), ("l", False), ("l", True), ("r", True)]

    def exit_positions(rows):
        return {r["side"]: (r["x"], r["front"], r["yaw"]) for r in rows if r["beat"] <= 8}

    before, after = plan["footprints"], result["footprints"]
    assert exit_positions(after) == exit_positions(before)
    assert [s for s in after if s["beat"] > 8] == [s for s in before if s["beat"] > 8]


def test_prepare_the_leg_without_changing_the_landings():
    from astra_dance.composition import pending_changes

    plan = plan_choreography(make_score(140, 16), style="kpop")
    design = new_design(plan, focus=[0, 8], side="r")
    feet = design["takes"]["travel"]["feet"]
    result = compile_design(plan, design, take="travel")
    steps = result["composition"]["scenes"][0]["lifts"]
    assert any(s["kind"] == "sweep" and s["leave"] < s["previous_leave"] for s in steps)
    assert all(s["status"] == "placed" for s in steps)
    for original, actual in zip(plan["footprints"], result["footprints"], strict=True):
        assert all(original[k] == actual[k] for k in ("side", "beat", "x", "front"))
        if original["beat"] > 8:
            assert original == actual
    feet.pop("prepare")
    issues = pending_changes(compile_design(plan, design, take="travel"))
    assert any(s["kind"] == "lifts" and s["move"] == "sweep" for s in issues)
