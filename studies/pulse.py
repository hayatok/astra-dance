"""担当者は候補の比較条件を同じ入力で再検査します。処理は波形や時刻列を書き出しません。"""

from __future__ import annotations

import json

import numpy as np

from astra_dance import music as m
from astra_dance.cli import Parser


def _baseline(size, indices, strengths):
    """実験処理は、補間を加える前の反復の強さを再計算します。"""
    x = np.zeros(size)
    x[indices] = strengths
    values = np.convolve(x, np.exp(-0.5 * (np.arange(-8, 9) / 2) ** 2), "same")
    n = 1 << (2 * len(values) - 1).bit_length()
    ac = np.fft.irfft(abs(np.fft.rfft(values, n)) ** 2)[:size]
    ac /= ac[0]
    lag = np.arange(57, min(241, size - 1))
    keep = (ac[lag] > ac[lag - 1]) & (ac[lag] >= ac[lag + 1]) & (ac[lag] > 0.03)
    maxima = lag[keep]
    order = np.argsort(-ac[maxima] * (maxima / 100) ** -0.10)
    return [(float(k / m._RATE), float(ac[k])) for k in maxima[order[:5]]]


def _compare(samples):
    """処理は変速追跡を無効にし、一定のテンポ候補を同じ立ち上がりから計算します。"""
    duration = len(samples) / m._SR
    power, idx, weights = m._peaks(samples)
    events = idx / m._RATE
    if len(events) < 3:
        raise ValueError(
            "比較処理は立ち上がりを 3 件以上検出できませんでした。担当者は音源を確認してください。"
        )
    periods = _baseline(len(power), idx, weights)
    if not periods:
        raise ValueError("比較処理は一定の周期を検出できませんでした。担当者は入力区間を確認してください。")
    raw = m._compare_periods(events, weights, duration, periods)
    current = m._compare_periods(events, weights, duration, m._periods(len(power), idx, weights))
    first = max(current, key=lambda c: c.correlation * c.alignment)
    unadjusted = max(raw, key=lambda c: c.correlation**2 * c.alignment)
    fixed = max(current, key=lambda c: c.correlation**2 * c.alignment)

    def regression(step):
        fitted = m._refine_period(events, weights, step)
        t, s = m._phase(events, weights, fitted, True)
        return np.asarray(m._tail(t, s, duration))

    def grid(candidate):
        return np.asarray(m._tail(candidate.start, candidate.step, duration))

    return {
        "initial": regression(periods[0][0]),
        "less_weight": grid(first),
        "no_interpolation": grid(unadjusted),
        "fixed_weight": grid(fixed),
        "current": grid(current[0]),
    }, events


def _pulses(times, levels):
    x = np.zeros(round(times[-1] * m._SR))
    pulse = np.exp(-np.arange(100) / 25)
    for t, amplitude in zip(times[:-1], levels, strict=True):
        i = round(t * m._SR)
        x[i : i + len(pulse)] += amplitude * pulse
    return (x * 24576).astype("<i2").astype(np.float32) / 32768


def _alternating(tempos, length, start, alternate, fill):
    for bpm in tempos:
        t = start + np.arange(length * 4 + 1) * 60 / (4 * bpm)
        levels = np.tile([1, 0.12, 0.12, fill, alternate, fill, 0.12, 0.12], length // 2)
        yield bpm, t[::4], _pulses(t, levels)


def _slow(fraction):
    for bpm in (60, 72, 88, 97):
        t = 0.317 + np.arange(129) * 30 / bpm
        yield bpm, t[::2], _pulses(t, np.tile([1, fraction], 64))


def _varied(fast):
    tempos = (101, 108, 124, 138, 144, 161, 174, 184) if fast else (55, 64, 76, 84, 91, 99)
    pattern = [1, 0.12, 0.12, 0.55, 0.86, 0.55, 0.12, 0.12] if fast else [1, 0.60]
    division = 4 if fast else 2
    for bpm in tempos:
        rng = np.random.default_rng(bpm)
        times = 0.205 + np.arange(40 * division + 1) * 60 / (division * bpm)
        expected = times[::division].copy()
        times[:-1] += rng.uniform(-0.002, 0.002, len(times) - 1)
        levels = np.tile(pattern, (len(times) - 1) // len(pattern))
        levels *= rng.uniform(0.96, 1.04, len(levels))
        yield bpm, expected, _pulses(times, levels)


def _drift(shift):
    for bpm in (100, 120, 150):
        t = np.arange(193) * 30 / bpm
        target = t[::2].copy()
        t[2::8] += np.linspace(0, shift, 24)
        levels = np.tile([0.80, 0.22], 96)
        levels[2::8] = 1.0
        yield bpm, target, _pulses(t, levels)


def _batch(cases):
    result = {}
    for bpm, target, data in cases:
        grids, _ = _compare(data)
        for name, grid in grids.items():
            stats = result.setdefault(name, {"tested": 0, "passed": 0, "missed_bpm": []})
            stats["tested"] += 1
            if len(grid) == len(target) and max(abs(grid - target)) <= 0.010:
                stats["passed"] += 1
            else:
                stats["missed_bpm"].append(bpm)
    return result


def _band_offsets(samples, boundaries):
    """処理は連続した 32 拍のまとまりで、周波数帯別の増加が最大になる時点を比べます。"""
    step = round((boundaries[1] - boundaries[0]) * m._RATE)
    first = round(boundaries[0] * m._RATE)
    if step < 1 or not np.allclose(np.diff(boundaries) * m._RATE, step):
        return None
    win = 4 * m._HOP
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, win // 2), win)[:: m._HOP]
    bands = np.searchsorted(np.fft.rfftfreq(win, 1 / m._SR), [0, 200, 650, 2600])
    parts = []
    for i in range(0, len(windows) - 1, 1024):
        spectrum = abs(np.fft.rfft(windows[i : i + 1025] * np.hanning(win)))
        change = np.maximum(0, np.diff(np.log1p(spectrum), axis=0))
        parts.append(np.add.reduceat(change, bands, axis=1))
    values = np.concatenate(parts)[first:]
    groups = len(values) // (step * 32)
    if not groups:
        return None
    means = values[: groups * 32 * step].reshape(groups, 32, step, -1).mean(axis=1)
    lag = (means.argmax(axis=1) + step // 2) % step - step // 2
    return {
        "groups": groups,
        "min_ms": (lag.min(axis=0) * 1000 / m._RATE).tolist(),
        "max_ms": (lag.max(axis=0) * 1000 / m._RATE).tolist(),
    }


def _track(path):
    samples = m._decode(path)
    grid, events = _compare(samples)
    score = m.analyze_music(path)
    info = score["analysis"]
    extra = info["subbeat_accents"]
    summary = {}
    for key in ("initial", "current"):
        t = grid[key]
        error = 1000 * abs(events[m._nearest(events, t[:-1])] - t[:-1])
        summary[key] = {
            "bpm": round(float(60 / (t[1] - t[0])), 5),
            "beats": len(t) - 1,
            "offset": round(float(t[0]), 6),
            "end_margin_s": round(float(t[-1]) - len(samples) / m._SR, 6),
            "median_abs_ms": [round(float(np.median(a)), 3) for a in np.array_split(error, 2) if len(a)],
        }
    summary["candidates"] = info["candidates"][:2]
    summary["mode"] = info["mode"]
    summary["band_peaks"] = _band_offsets(samples, grid["current"])
    summary["counts"] = {
        "peaks": info["peak_count"],
        "accents": len(score["accents"]),
        "pauses": len(info["pauses"]),
        "reentries": len(info["reentries"]),
        "subbeat": len(extra),
        "sixteenths": sum(c["beat"] % 0.5 == 0.25 for c in extra),
        "duplicates": sum(c["in_accents"] for c in extra),
    }
    return summary


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("--audio", help="担当者は解析の許諾を確認したローカル音源を指定できます。")
    calibration = (100, 105, 113, 120, 127, 135, 150, 157, 176, 188)
    reserved = (102, 109, 117, 131, 141, 153, 163, 181)
    try:
        path = parser.parse_args().audio
        if path is not None:
            result = _track(path)
        else:
            result = {
                "alternating": _batch(_alternating(calibration, 64, 0.317, 0.8, 0.45)),
                "slow_60": _batch(_slow(0.60)),
                "slow_75": _batch(_slow(0.75)),
                "early": _batch(_drift(-0.04)),
                "late": _batch(_drift(0.04)),
                "late_50": _batch(_drift(0.05)),
                "reserved": _batch(_alternating(reserved, 48, 0.135, 0.86, 0.42)),
                "louder": _batch(_alternating(reserved, 48, 0.135, 0.86, 0.55)),
                "varied_fast": _batch(_varied(True)),
                "varied_slow": _batch(_varied(False)),
            }
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
