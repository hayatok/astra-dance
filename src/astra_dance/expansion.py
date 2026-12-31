"""解析器は両手首の間隔が狭い状態から広がる一区間を、再生時刻とともに返します。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks


def _measure(points, torso, fps):
    """処理は撮影倍率の変化を緩和するため、各標本の画面上の胴長で距離を割ります。"""
    hip = points[:, 11:13].mean(axis=1)
    ankles = points[:, 15:17].mean(axis=1)
    raw = np.column_stack([
        np.linalg.norm(points[:, 9] - points[:, 10], axis=1),
        np.linalg.norm(points[:, 15] - points[:, 16], axis=1),
        ankles[:, 1] - hip[:, 1],
        np.linalg.norm(points[:, 9:11] - points[:, 5:7], axis=2).mean(axis=1),
    ]) / torso[:, None]
    # 処理は一枚だけの飛びを中央値で抑え、従来の計測と同じ時間幅で距離の変化をならします。
    stable = median_filter(raw, size=(3, 1), mode="nearest")
    smooth = gaussian_filter1d(stable, max(0.55, 0.055 * fps), axis=0, mode="nearest")
    error = np.maximum(0.0001, 2 * np.quantile(np.abs(raw - smooth), 0.90, axis=0))
    return raw, smooth, error


def _event(t, values, error, start, end):
    duration = t[end] - t[start]
    pad = duration / 2

    def seconds(x):
        return round(float(x), 4)

    def pair(i):
        return [round(float(values[k, i]), 4) for k in (start, end)]

    def lead(i, choose):
        trace = values[start:end + 1, i]
        index = choose(trace)
        if index in (0, end - start) or np.ptp(trace) <= error[i]:
            return None
        return seconds(t[end] - t[start + index])

    reach = values[end, 3] - values[start, 3]
    if reach > error[3]:
        review = "担当者は同じ人物の肘を追い、腕を畳んでから伸ばしているかを確認してください。"
    elif reach < -error[3]:
        review = "担当者は同じ人物の肘を追い、伸ばした腕の向きが変わって両手が離れて見えるかを確認してください。"
    else:
        review = "担当者は同じ人物の肘と手首を追い、腕を畳む動きと両手が重なる見え方を区別してください。"
    return {
        "status": "review",
        "replay_s": [seconds(max(t[0], t[start] - pad)), seconds(min(t[-1], t[end] + pad))],
        "compact_s": seconds(t[start]),
        "open_s": seconds(t[end]),
        "duration_s": seconds(duration),
        "wrist_gap": pair(0),
        "ankle_gap": pair(1),
        "hip_height": pair(2),
        "arm_reach": pair(3),
        "ankle_wide_lead_s": lead(1, np.argmax),
        "hip_low_lead_s": lead(2, np.argmin),
        "review": review + "担当者は足の開きと腰の高さが、手が広がる間にどう変わるかを見てください。",
    }


def expansion(points, torso, times, spans, fps):
    """処理は連続する有効区間で、直前の谷から次の山までの手首間隔の増加が最大の箇所を選びます。"""
    best = None
    gain = 0.0
    reason = "no_continuous_track" if not spans else "no_turning_points"
    for i, j in spans:
        raw, values, error = _measure(points[i:j], torso[i:j], fps)
        gap = values[:, 0]
        lows = find_peaks(-gap)[0]
        for end in find_peaks(gap)[0]:
            idx = np.searchsorted(lows, end)
            if not idx:
                continue
            start = lows[idx - 1]
            change = gap[end] - gap[start]
            if change <= gain:
                continue
            # 処理は一つの時刻のずれや検出の飛びだけで決まる変化を候補にしません。
            if end - start < 3 or change <= error[0]:
                reason = "insufficient_change"
                continue
            if np.max(np.abs(np.diff(raw[start:end + 1, 0]))) > change * 0.75:
                reason = "abrupt_wrist_change"
                continue
            gain = change
            best = _event(times[i:j], values, error, start, end)
    if best:
        return best
    return {
        "status": "rejected",
        "reason": reason,
        "review": {
            "no_continuous_track": "解析器は連続した標本を確保できません。担当者は discarded と対象人物を確認してください。",
            "no_turning_points": "解析器は同じ有効区間で手を寄せて広げる過程を確認できません。担当者は前後の動作も含めてください。",
            "insufficient_change": "手首間隔の変化が短いか揺れに近いため、担当者は動きが見える長い区間を選んでください。",
            "abrupt_wrist_change": "手首間隔が一度に大きく変化しました。担当者は遮蔽や人物の入れ替わりを確認してください。",
        }[reason],
    }
