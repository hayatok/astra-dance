"""試験は腰を下げて脚を届かせるときの高さの急変と、接地誤差を測ります。"""

from pathlib import Path

import numpy as np
import pytest

from astra_dance.assessment import derivative
from astra_dance.io import read
from astra_dance.motion import generate_motion
from astra_dance.plan import plan_choreography
from astra_dance.rig import Skeleton
from studies.open_motion import variant


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_pelvis_decelerates_before_step_reaches_extension(rig, fps):
    directory = Path(__file__).resolve().parents[1] / "examples" / "accent"
    plan = plan_choreography(read(directory / "score.json"), variant(read(directory / "intent.json"), "steps"))
    m = generate_motion(plan, rig, fps=fps)
    sk = Skeleton(rig)
    p = m["positions"]
    # この作例では、5 拍目の終わりに飛び出す腰の躍度を現行の要確認値の半分以下に保ちます。
    assert max(derivative(m["root"] / sk.leg, fps, 3)) < 1100
    for s in ("l", "r"):
        ankle = p[s + "_foot"]
        edge = np.linalg.norm(ankle - p[s + "_thigh"], axis=1)
        assert edge.max() <= .988 * sum(sk.legs[s]) + 1.e-6
        np.testing.assert_allclose(ankle, m["targets"][s + "_foot"], atol=2.e-6)
