"""試験は既知の骨盤位置、拍の境界、描画の順番と左右の識別を検査します。"""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image, ImageColor, ImageFont

from astra_dance import diagram


@pytest.fixture
def motion():
    n = 30
    times = [0.25, 0.75, 1.0, 1.25, 1.75, 2.0, 2.5]
    pos = {"head": [0, 0, 1.77], "pelvis": [0, 0, 1.1]}
    for side, sign in (("l", 1), ("r", -1)):
        for name, x, y, z in [
            ("upper_arm", 0.21, 0, 1.6),
            ("forearm", 0.34, 0, 1.4),
            ("hand", 0.51, -0.15, 1.3),
            ("thigh", 0.16, 0, 1.1),
            ("shin", 0.16, 0, 0.6),
            ("foot", 0.16, 0, 0.1),
            ("heel", 0.16, 0.1, 0),
            ("ball", 0.16, -0.1, 0),
        ]:
            pos[side + "_" + name] = [x * sign, y, z]
    points = {k: np.tile(v, (n, 1)).astype(float) for k, v in pos.items()}
    points["l_hand"][:, 2] += 0.37 * np.sin(np.arange(n) * 0.4)
    return {
        "schema": "astra.motion/1",
        "frames": n,
        "fps": 12,
        "rig": {"height": 2.0},
        "positions": points,
        "beat": np.interp(np.arange(n) / 12, times, np.arange(len(times))),
        "contact": {
            "l": np.repeat([1, 1, 0, 0, 1], 6),
            "r": np.repeat([1, 0, 1, 0, 1], 6),
        },
        "plan": {
            "score": {
                "meter": 3,
                "times": times,
                "sections": [
                    {"start": 0, "end": 3, "name": "導入", "role": "intro"},
                    {"start": 3, "end": 6, "name": "サビ", "role": "chorus"},
                ],
            }
        },
    }


def test_support_projection_on_line_segment(motion):
    pos = motion["positions"]
    pos["pelvis"][0, :2] = (0.04, 0.12)
    pos["pelvis"][1, 0] = 0.26
    pos["r_heel"][2] = pos["l_heel"][2]
    pos["r_ball"][2] = pos["l_ball"][2]
    centers, nearest, gap, leg = diagram.support_geometry(pos, motion["contact"])
    assert leg == pytest.approx(1)
    assert centers["l"][0] == pytest.approx((0.16, 0))
    assert nearest[0] == pytest.approx((0.04, 0))
    assert gap[:3] == pytest.approx((0.12, 0.1, 0.16))
    assert nearest[6] == pytest.approx((0.16, 0))
    assert nearest[12] == pytest.approx((-0.16, 0))
    assert np.isnan(gap[18])
    assert np.isnan(nearest[18]).all()


def test_json_and_numpy_order_and_no_mutation(motion):
    raw = json.loads(json.dumps(motion, default=lambda a: a.tolist()))
    before = deepcopy(raw)
    indices = np.array([14, 4, 14, 30])
    images = list(diagram.iter_diagrams(raw, iter(indices), width=361, height=455))
    assert raw == before
    for img in images:
        assert isinstance(img, Image.Image)
        assert img.size == (361, 455) and img.mode == "RGB"
    assert images[0].tobytes() == images[2].tobytes() != images[1].tobytes()
    for f, img in zip(indices, images):
        expected = next(diagram.iter_diagrams(motion, [f], width=361, height=455))
        assert img.tobytes() == expected.tobytes()
    assert list(diagram.iter_diagrams(motion, [])) == []


def test_view_direction_and_identification(motion):
    def side_centers(view):
        frame = next(diagram.iter_diagrams(motion, [1], view=view))
        stage = np.asarray(frame)[90:710, :, :]
        centers = {}
        for s in "lr":
            y, x = np.where(
                np.all(stage == ImageColor.getrgb(diagram._COLOR[s]), axis=2)
            )
            assert len(y) > 50
            centers[s] = x.mean()
        return centers["l"] - centers["r"]

    assert side_centers("front") > 0
    assert side_centers("three") > 0
    assert side_centers("back") < 0
    assert abs(side_centers("side")) < 50


def test_trail_uses_source_history_and_fixed_camera(motion):
    def stage(frame, trail):
        return np.asarray(next(diagram.iter_diagrams(motion, [frame], trail=trail)))[
            90:710
        ]

    assert np.array_equal(stage(1, 0.35), stage(1, 0))
    history = stage(9, 0.35)
    current = stage(9, 0)
    assert not np.array_equal(history, current)
    assert np.array_equal(history[-110:], stage(10, 0.35)[-110:])
    # 試験は表示対象より後のフレームだけを変え、手首の履歴が変わらないことを確認します。
    motion["positions"]["l_hand"][9, 2] = 1.25
    assert np.array_equal(history, stage(9, 0.35))


def test_trail_uses_tip_positions_when_available(motion):
    pos = motion["positions"]
    pos["l_tip"] = pos["l_hand"].copy()
    pos["r_tip"] = pos["r_hand"].copy()
    pos["l_hand"][:, 2] = 1.35
    with_tip = next(diagram.iter_diagrams(motion, [9]))
    no_history = next(diagram.iter_diagrams(motion, [9], trail=0))
    assert not np.array_equal(
        np.asarray(with_tip)[90:710], np.asarray(no_history)[90:710]
    )
    del pos["l_tip"]
    wrist = next(diagram.iter_diagrams(motion, [9]))
    wrist_still = next(diagram.iter_diagrams(motion, [9], trail=0))
    assert np.array_equal(np.asarray(wrist)[90:710], np.asarray(wrist_still)[90:710])


def test_offset_meter_and_section_boundary(motion, monkeypatch):
    labels = []
    original = diagram._Ink.label

    def record(self, x, y, text, *args, **kwargs):
        labels.append(text)
        original(self, x, y, text, *args, **kwargs)

    monkeypatch.setattr(diagram._Ink, "label", record)
    iterator = diagram.iter_diagrams(motion, [1, 4, 15, 16, 19])
    for main, part in [
        ("LEAD-IN", "SECTION 01  /  INTRO"),
        ("BEAT  1 / 3", "BAR  01"),
        ("BEAT  3 / 3", "BAR  01"),
        ("BAR  02", "SECTION 02  /  CHORUS"),
        ("--", "SWING"),
    ]:
        labels.clear()
        next(iterator)
        assert main in labels and part in labels


def test_no_installed_fonts_and_crossed_hands(motion, monkeypatch):
    motion["positions"]["r_hand"][:] = motion["positions"]["l_hand"]
    motion["plan"]["score"]["sections"][0]["name"] = "日本語の長い区間名" * 10
    monkeypatch.setattr(
        diagram,
        "_font",
        lambda size, japanese=False: (
            None if japanese else ImageFont.load_default(size=size)
        ),
    )
    image = next(diagram.iter_diagrams(motion, [1], view="side", width=960, height=540))
    assert image.size == (960, 540)


def test_hand_labels_cross_without_instantaneous_swap():
    x = np.linspace(-28, 28, 15)
    left = np.column_stack((x, np.zeros((len(x), 2))))
    screen = {"l_hand": left, "r_hand": -left}
    labels = diagram._hand_labels(screen, "side")
    gap = np.linalg.norm(labels["l"] - labels["r"], axis=1)
    assert np.min(gap) >= 38
    assert np.max(np.linalg.norm(np.diff(labels["l"], axis=0), axis=1)) < 15
    assert np.array_equal(labels["l"][[0, -1]], left[[0, -1], :2])


def test_floor_and_support_rotate_together(motion):
    pos = motion["positions"]
    _, nearest, gap, leg = diagram.support_geometry(pos, motion["contact"])
    rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    transformed = {k: (a @ rotation) * 2.5 + [0.72, 0.68, 0] for k, a in pos.items()}
    _, other, dist, length = diagram.support_geometry(transformed, motion["contact"])
    assert np.allclose(dist / length, gap / leg, equal_nan=True)
    assert np.allclose(
        other, (nearest @ rotation[:2, :2]) * 2.5 + [0.72, 0.68], equal_nan=True
    )


@pytest.mark.parametrize("frame", [True, 1.5, 0, -2, 31, "5"])
def test_invalid_frame(motion, frame):
    with pytest.raises(ValueError, match="frames"):
        next(diagram.iter_diagrams(motion, [frame]))


@pytest.mark.parametrize(
    "kwargs",
    [{"view": "mv"}, {"trail": -1}, {"trail": np.nan}, {"width": 0}, {"height": False}],
)
def test_invalid_options(motion, kwargs):
    with pytest.raises(ValueError, match="担当者"):
        next(diagram.iter_diagrams(motion, [1], **kwargs))


@pytest.mark.parametrize("key", ["beat", "positions", "contact", "plan"])
def test_missing_data(motion, key):
    del motion[key]
    with pytest.raises(ValueError, match="担当者"):
        next(diagram.iter_diagrams(motion, [1]))
