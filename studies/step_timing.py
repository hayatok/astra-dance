"""開発者は遊脚の移動距離を一定にしたまま、中間地点への到着時刻だけを変えて比較します。"""
import numpy as np

from astra_dance.tracks import smooth, step_progress


def path(t, mid, mode):
    x = np.clip(t, 0, 1)
    a = (0.5 - mid) / (mid * (1 - mid))
    b = x * (1 - x)
    if mode == "rational":
        x = x * (1 - mid) / (mid + x * (1 - 2 * mid))
    if mode == "quadratic":
        x = x + a * b
    if mode == "quartic":
        x = x + a * b**2 / (mid * (1 - mid))
    if mode == 'adopted':
        return step_progress(t, mid)
    if isinstance(mode, float):
        x = x + a * b * (1-mode + mode * b / (mid * (1 - mid)))
    return smooth(x)


def compare(mid):
    step = 1.0 / 900
    t = np.arange(-3, 905) * step
    results = {}
    for mode in ("symmetric", "rational", "quadratic", "quartic", 0.45,0.55,0.65,0.7,"adopted",0.85):
        x = path(t, mid, mode)
        assert np.all(np.diff(x) >= -1.e-12)
        deriv = [np.diff(x, n) / step ** n for n in (1, 2, 3)]
        results[mode] = dict(
            thirds=list(x[[303, 603]]),
            peak_velocity=np.max(deriv[0]),
            peak_acceleration=np.max(np.abs(deriv[1])),
            peak_jerk=np.max(np.abs(deriv[2])),
            end_jerk=np.max(np.abs(deriv[2][-34:])),
        )
    return results


if __name__ == "__main__":
    for mid in (0.60, 0.62, 0.64, 0.65):
        for mode, entry in compare(mid).items():
            print(mid, mode, np.round([*entry["thirds"], *list(entry.values())[1:]], 3))
