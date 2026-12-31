"""試験は足を寄せる途中と、開始、着地、手付けの指定を分けて確認します。"""

import numpy as np

from astra_dance.music import make_score
from astra_dance.plan import plan_choreography
from astra_dance.rig import Skeleton
from astra_dance.tracks import layers, lower_body, timeline


def test_collect_changes_only_the_free_foot_path_and_respects_manual_timing(rig):
    plan = plan_choreography(make_score(88, 8))
    plan["stance"] = {"l": [0.42, 0, 14], "r": [-0.18, 0, -6]}
    step = {"side": "l", "beat": 2, "air": 0.7, "x": 0.13, "front": 0.04, "yaw": 7}
    plan["footprints"] = [step]
    _, beat, _ = timeline(plan, 60)
    fields = layers(plan, beat, 60)

    def path(mode):
        return lower_body(dict(plan, swing=mode), Skeleton(rig), beat, 60, fields)

    fixed, moving = path("fixed"), path("phrased")
    on = fixed["plant"]["l"]
    np.testing.assert_array_equal(moving["plant"]["l"], on)
    np.testing.assert_array_equal(moving["ankle"]["l"][on], fixed["ankle"]["l"][on])
    np.testing.assert_array_equal(moving["foot_yaw"]["l"][on], fixed["foot_yaw"]["l"][on])
    middle = np.argmin(abs(beat - 1.65))
    assert moving["ankle"]["l"][middle, 0] > fixed["ankle"]["l"][middle, 0]
    for key in ("apex", "midpoint"):
        step[key] = 0.52
        a, b = path("fixed"), path("phrased")
        np.testing.assert_array_equal(a["ankle"]["l"], b["ankle"]["l"])
        np.testing.assert_array_equal(a["foot_yaw"]["l"], b["foot_yaw"]["l"])
        del step[key]
