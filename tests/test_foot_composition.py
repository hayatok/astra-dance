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
