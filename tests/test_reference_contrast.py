"""試験は手足が別々に動く場合、同時に動く場合、速度を比較できない場合を区別します。"""

import json

import numpy as np

from astra_dance.assessment import project_practice
from astra_dance.reference import summarize


def _points():
    p = np.zeros((120, 26, 2))
    p[:, 5:7, 1] = -100
    p[:, 9, 0], p[:, 10, 0] = -60, 60
    p[:, 13:15, 1], p[:, 15:17, 1] = 90, 180
    return p


def _summary(p, invalid=None):
    result = summarize(p, np.ones(p.shape[:2]), np.arange(len(p)) / 30, invalid or [""] * len(p), 30)
    json.dumps(result, allow_nan=False)
    return result


def test_separate_motion_and_one_sided_pulse():
    p = _points()
    phase = np.linspace(0, 2 * np.pi, 36)
    p[12:48, 9, 0] += 40 * np.sin(phase)
    p[72:108, 16, 0] += 40 * np.sin(phase)
    contrast = _summary(p)["motion"]["contrast"]
    assert contrast["velocity_samples"] == 118
    assert contrast["hand_led_fraction"] == contrast["foot_led_fraction"] > 0.2
    assert contrast["both_fast_fraction"] == 0
    assert contrast["one_sided_fraction"] == 1
    assert contrast["wrist_distance_p10"] < 1.2 < contrast["wrist_distance_p90"]


def test_together_and_unchanged_under_translation_scale_and_reflection():
    p = _points()
    p[:, [9, 10, 15, 16], 0] += 25 * np.sin(np.arange(len(p))[:, None] / 7)
    motion = _summary(p)["motion"]
    c = motion["contrast"]
    assert c["hand_led_fraction"] == c["foot_led_fraction"] == c["one_sided_fraction"] == 0
    assert c["both_fast_fraction"] == round(c["fast_wrist_samples"] / 118, 4) > 0
    assert c["fast_wrist_samples"] == c["fast_ankle_samples"]
    assert c["limb_speed_p90_over_p50"] == round(motion["limb_speed_p90"] / motion["limb_speed_p50"], 4)
    assert c["wrist_distance_p10"] == c["wrist_distance_p90"] == 1.2
    mirrored = p * [-3, 3] + np.arange(len(p))[:, None, None] * [2, 1]
    assert _summary(mirrored)["motion"]["contrast"] == c


def test_no_velocity_across_a_missing_frame_and_no_rank_for_static_points():
    p = _points()
    errors = [""] * len(p)
    errors[59] = "confidence"
    p[60:, 9, 0] -= 200
    c = _summary(p, errors)["motion"]["contrast"]
    assert c["velocity_samples"] == (59 - 2) + (60 - 2)
    assert c["fast_wrist_samples"] == c["fast_ankle_samples"] == 0
    assert c["hand_led_fraction"] is c["foot_led_fraction"] is c["both_fast_fraction"] is None
    assert c["limb_speed_p90_over_p50"] is c["one_sided_fraction"] is None
    assert _summary(p, ["confidence"] * len(p))["motion"] is None


def test_expansion_uses_relative_distances_but_never_connects_across_a_time_gap():
    p = _points()
    t = np.arange(len(p)) / 30
    gap = np.interp(t, [0, 1, 1.5, 4], [1.5, 0.4, 2, 0.25])
    p[:, 9, 0], p[:, 10, 0] = -50 * gap, 50 * gap
    event = _summary(p)["expansion"]
    assert event["status"] == "review"
    assert event["wrist_gap"][0] < event["wrist_gap"][1]
    assert event["hip_low_lead_s"] is event["ankle_wide_lead_s"] is None
    assert _summary(p * (0.86 + 0.08 * t)[:, None, None])["expansion"] == event
    skipped = summarize(p, np.ones(p.shape[:2]), t + (t >= 1.2), [""] * len(p), 30)
    assert skipped["expansion"]["reason"] == "no_turning_points"
    assert skipped["discarded"] == {"jump": 1}


def test_generated_projection_matches_panel_with_only_foot_motion():
    p = _points()
    p[:, 16, 0] += 20 * np.sin(np.arange(len(p)) / 6)
    roles = ["upper_arm", "forearm", "hand", "thigh", "shin", "foot"]
    joints = {"pelvis": np.zeros((len(p), 3)), "face": np.zeros((len(p), 3))}
    for index, role in enumerate(roles):
        for offset, side in enumerate("lr"):
            x, y = p[:, 5 + 2 * index + offset].T
            joints[f"{side}_{role}"] = np.column_stack([x, np.zeros_like(y), -y])
    report = project_practice(joints, 30)
    c = report["projected"]["contrast"]
    assert c == _summary(p)["motion"]["contrast"]
    assert c["limb_speed_p90_over_p50"] == report["panel"]["limb_contrast"]["value"]
    assert c["foot_led_fraction"] > 0
    assert c["hand_led_fraction"] == 0
    assert c["one_sided_fraction"] is None
