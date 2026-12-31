"""試験は踏み替え、空中の重心、旧版から再生成するときの条件を比較します。"""

import numpy as np

from astra_dance import dynamic_support
from astra_dance.kinematics import norm
from astra_dance.motion import generate_motion, retarget
from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.rig import Skeleton


def test_preserve_feet_and_fit_free_flight(rig):
    plan = plan_choreography(make_score(112, 16), {"cues": [{"beat": 7, "action": "jump"}]})
    m = generate_motion(plan, rig)
    old = generate_motion(plan, rig, dynamics="off")
    assert m["settings"]["dynamics"] == "on"
    for side in "lr":
        np.testing.assert_array_equal(m["contact"][side], old["contact"][side])
        on = np.asarray(m["contact"][side], bool)
        for name in ("foot", "heel", "ball"):
            key = side + "_" + name
            np.testing.assert_allclose(m["positions"][key][on], old["positions"][key][on], atol=1e-6)

    def residual(motion):
        scale = rig.get("unit_scale", 1.)
        p = {k: v * scale for k, v in motion["positions"].items()}
        center = dynamic_support._segments(p, Skeleton(rig).height * scale, motion["fps"], .07, 0.)[0]
        air = ~(motion["contact"]["l"] | motion["contact"]["r"]).astype(bool)
        acceleration = np.diff(center[air], 2, axis=0) * motion["fps"]**2
        return norm(acceleration + [0., 0., 9.80665]).max()

    assert residual(m) < residual(old)
    old["settings"].pop("dynamics")
    rebuilt = retarget(old, rig)
    assert rebuilt["settings"]["dynamics"] == "off"
    np.testing.assert_array_equal(rebuilt["root"], old["root"])


def test_manual_plan_only_changes_on_request(rig):
    plan = plan_choreography(make_score(114, 8), {"footwork": "step_touch"})
    m = generate_motion(plan, rig)
    assert m["settings"]["dynamics"] == "off"
    assert generate_motion(plan, rig, dynamics="on")["settings"]["dynamics"] == "on"
