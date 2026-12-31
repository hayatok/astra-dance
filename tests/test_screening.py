"""検査では同じ動作の奥行きと静止時間だけを変え、意図した接触や一度の休止を区別します。"""

from copy import deepcopy

import numpy as np

from astra_dance import screening
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.quality import evaluate
from astra_dance.review import decide
from astra_dance.rig import Skeleton


def test_fixed_view(rig, score):
    m = generate_motion(plan_choreography(score), rig)
    sk = Skeleton(rig)
    p = m["positions"]
    n = m["frames"]
    for s, sign in (("r", -1), ("l", 1)):
        p[s + "_upper_arm"][:] = (0.17 * sign, 0, 1.43)
        p[s + "_forearm"][:] = (0.21 * sign, 0, 1.22)
        p[s + "_hand"][:] = p[s + "_tip"][:] = (0.25 * sign, 0, 1.04)
        p[s + "_foot"][:] = (0.11 * sign, 0, 0.08)
        p[s + "_shin"][:] = (0.11 * sign, 0, 0.45)
        p[s + "_shin"][42:54, 0] = 0.29 * sign
    p["r_tip"][30:40] = p["r_hand"][30:40] = (0.22, -0.20, 1.12)
    p["r_tip"][63:73] = p["r_hand"][63:73] = (0.22, 0.0, 1.12)
    on = {s: np.ones(n, bool) for s in "lr"}
    turns = np.zeros(n, bool)

    def detect():
        found = []

        def emit(code, role, start, end, *_args, **_kwargs):
            found.append((code, start, end))

        screening._poses(m, sk, on, turns, screening.LIMITS, {}, emit)
        return found

    assert detect() == [("obscured_arm", 30, 40), ("knee_spread", 42, 54)]
    turns[30:54] = True
    for s in "lr":
        p[s + "_hand"][86:106, 2] = 0.88
    assert detect() == []
    for s in "lr":
        p[s + "_hand"][134:154, 2] = 0.88
    assert detect() == [("neutral_return", 86, 106), ("neutral_return", 134, 154)]


def test_unresolved_shape_stops_automatic_selection(rig, score):
    report = evaluate(generate_motion(plan_choreography(score), rig))
    issue = {"code": "obscured_arm", "level": "review", "frames": [23, 42]}
    after = deepcopy(report)
    after["selection"] = screening.selection([issue])
    assert after["selection"]["status"] == "revise"
    assert not decide(report, after, require_improvement=False)["accepted"]
    assert decide(report, after, require_improvement=False, whole=False)["accepted"]
    del after["selection"]
    after["issues"].append(issue)
    assert not decide(report, after, require_improvement=False)["accepted"]
    assert screening.selection([{**issue, "code": "hold"}])["status"] == "review"
    assert screening.selection([])["status"] == "preview"


def test_floor_cannot_pull_both_planted_feet_down(rig, score):
    m = generate_motion(plan_choreography(score), rig)
    sk = Skeleton(rig)
    for side in "lr":
        m["contact"][side][:] = True
    for key, xyz in m["positions"].items():
        if key not in ("l_foot", "r_foot", "l_ball", "r_ball"):
            xyz[42, 2] += 0.04

    def drops():
        found = []
        screening.inspect(m, sk, screening.LIMITS, {}, lambda *args, **kwargs: found.append(args))
        return [row[2:4] for row in found if row[0] == "downward_force"]

    assert (42, 43) in drops()
    m["contact"]["r"][42] = False
    assert (42, 43) not in drops()


def test_low_hand_only_matters_during_sustained_single_support(rig, score):
    m = generate_motion(plan_choreography(score), rig)
    sk = Skeleton(rig)
    p = m["positions"]
    on = {s: np.ones(m["frames"], bool) for s in "lr"}
    for s, sign in (("l", 1), ("r", -1)):
        p[s + "_upper_arm"][:] = (sign * 0.16, 0, 1.42)
    p["l_forearm"][:] = (0.41, 0, 1.38)
    p["l_hand"][:] = (0.38, 0, 1.10)
    p["l_tip"][:] = (0.38, 0, 1.01)
    p["r_hand"][:] = p["pelvis"] + [-0.14, -0.12, 0.08]
    p["r_tip"][:] = p["r_hand"] + [0, 0, -0.1]
    on["l"][21:23] = on["l"][80:95] = on["l"][98:115] = False
    p["r_hand"][98:115, 0] -= 0.52
    p["r_tip"][98:115, 0] -= 0.52
    events = []
    screening._poses(m, sk, on, np.zeros(m["frames"], bool), screening.LIMITS, {},
                     lambda *args, **kwargs: events.append(args))
    assert [e[2:4] for e in events if e[0] == "dropped_wrists"] == [(80, 95)]
