"""解析器はローカル音源または手動指定から編集可能な拍時刻表を作ります。"""

from __future__ import annotations

import itertools
import math
import os
import subprocess
from pathlib import Path

import numpy as np

_SR = 16_000
_HOP = 80
_RATE = _SR // _HOP
_ROLES = ("intro", "verse", "build", "chorus", "break", "bridge", "outro")
_STRUCTURE_NOTE = (
    "解析器は音の強弱だけでは曲の構成、拍子、小節の先頭を特定できません。"
    "担当者は meter、times、sections の境界と役割を確認してください。"
)


def _number(x, name):
    try:
        if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x):
            return float(x)
    except OverflowError:
        pass
    raise ValueError(f"解析器は {name} を数値として読めません。担当者は有限の数値を指定してください。")


def _unit(x, name):
    if not 0 <= _number(x, name) <= 1:
        raise ValueError(
            f"解析器は {name} を強さとして扱えません。担当者は 0 以上 1 以下の値を指定してください。"
        )


def _positive_int(x, name):
    if type(x) is not int or x < 1:
        raise ValueError(f"解析器は {name} を読み取れません。担当者は正の整数を指定してください。")


def _timing(bpm, meter, offset):
    _positive_int(meter, "meter")
    if bpm is not None and (_number(bpm, "bpm") <= 0 or not math.isfinite(60 / bpm)):
        raise ValueError("解析器は拍間隔を計算できません。担当者は正の有限な BPM を指定してください。")
    if offset is not None and _number(offset, "offset") < 0:
        raise ValueError("開始時刻が負です。担当者は offset に 0 秒以上の値を指定してください。")


def validate_score(score: dict) -> dict:
    """検査処理は時刻、区間の連続性、強さを調べ、変更せずに元の辞書を返します。"""
    if not isinstance(score, dict) or score.get("schema") != "astra.score/1":
        raise ValueError(
            "解析器は拍時刻表を識別できません。担当者は schema に astra.score/1 を指定してください。"
        )
    _positive_int(score.get("meter"), "meter")
    times = score.get("times")
    if not isinstance(times, list) or len(times) < 2:
        raise ValueError(
            "拍の開始か終端がありません。担当者は times に拍数より 1 個多い境界秒を入れてください。"
        )
    previous = -1.0
    for i, t in enumerate(times):
        t = _number(t, f"times[{i}]")
        if t < 0 or t <= previous:
            raise ValueError(
                f"times[{i}] が時刻の条件に合いません。担当者は 0 秒以上の値を重複なく昇順に並べてください。"
            )
        previous = t
    n = len(times) - 1
    sections = score.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError(
            "拍時刻表に区間がありません。担当者は sections に全拍を覆う区間を順番に指定してください。"
        )
    cursor = 0
    for i, sec in enumerate(sections):
        if not isinstance(sec, dict) or not isinstance(sec.get("name"), str) or not sec["name"].strip():
            raise ValueError(
                f"解析器は sections[{i}] を識別できません。担当者は区間に空でない文字列の name を付けてください。"
            )
        if sec.get("role") not in _ROLES:
            raise ValueError(
                f"sections[{i}].role が未対応です。担当者は {', '.join(_ROLES)} から役割を選んでください。"
            )
        start, end = sec.get("start"), sec.get("end")
        if type(start) is not int or type(end) is not int or start != cursor or not start < end <= n:
            raise ValueError(
                f"sections[{i}] の境界が不正です。担当者は start を {cursor} とし、"
                f"end に start より大きく {n} 以下の整数を指定してください。"
            )
        _unit(sec.get("energy"), f"sections[{i}].energy")
        cursor = end
    if cursor != n:
        raise ValueError(f"末尾の拍が未割り当てです。担当者は最後の区間の end を {n} に合わせてください。")
    if "energy" in score:
        if not isinstance(score["energy"], list) or len(score["energy"]) != n:
            raise ValueError(
                f"拍ごとの強さの数が合いません。担当者は energy に {n} 個の値を指定するか、項目を省略してください。"
            )
        for i, value in enumerate(score["energy"]):
            _unit(value, f"energy[{i}]")
    # 公開 API は JSON の型の誤りも、入力値の検証エラーとして ValueError にまとめます。
    accents = score.get("accents", [])
    if not isinstance(accents, list):
        raise ValueError("解析器は強調箇所を読めません。担当者は accents を配列で指定してください。")  # noqa: TRY004
    for i, cue in enumerate(accents):
        if not isinstance(cue, dict) or not isinstance(cue.get("kind"), str):
            raise ValueError(f"accents[{i}] に種類がありません。担当者は kind を文字列で指定してください。")  # noqa: TRY004
        if not 0 <= _number(cue.get("beat"), f"accents[{i}].beat") < n:
            raise ValueError(
                f"accents[{i}] が拍の範囲外です。担当者は beat に 0 以上 {n} 未満の数値を指定してください。"
            )
        _unit(cue.get("strength"), f"accents[{i}].strength")
    if not isinstance(score.get("analysis", {}), dict):
        raise ValueError(  # noqa: TRY004
            "解析器は補足情報を読めません。担当者は analysis をオブジェクトで指定するか省略してください。"
        )
    return score


def _grid(start, step, beats):
    if beats > 2_000_000:
        raise ValueError(
            "拍時刻表が大きすぎます。担当者は BPM を確認し、入力を 200 万拍以下に分割してください。"
        )
    return [start + i * step for i in range(beats + 1)]


def make_score(bpm, beats, *, meter=4, offset=0.0) -> dict:
    """生成処理は指定された一定の BPM と拍数から、終端を含む時刻表を作ります。"""
    _positive_int(beats, "beats")
    _timing(bpm, meter, offset)
    if bpm is None or offset is None:
        raise ValueError("解析器は時刻表を計算できません。担当者は bpm と offset を数値で指定してください。")
    return validate_score(
        {
            "schema": "astra.score/1",
            "times": _grid(float(offset), 60.0 / bpm, beats),
            "meter": meter,
            "sections": [{"name": "verse_1", "role": "verse", "start": 0, "end": beats, "energy": 0.58}],
            "accents": [],
            "analysis": {
                "mode": "manual",
                "bpm": float(bpm),
                "offset": float(offset),
                "confidence": None,
                "review_required": True,
                "warnings": [
                    "生成処理は全体を一つの仮区間にしました。担当者は曲に合わせて sections と energy を編集してください。"
                ],
            },
        }
    )


def _decode(path):
    """解析器は FFmpeg の入力をローカルファイルに限定し、先頭の音声を読みます。"""
    try:
        path = Path(path)
        if str(path).startswith(("//", "\\\\")) or not path.is_file():
            raise ValueError
        path = path.resolve(strict=True)
        if str(path).startswith(("//", "\\\\")):
            raise ValueError
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        raise ValueError(
            "解析器は音源を開けません。担当者は利用許諾を確認したローカル音声ファイルを指定してください。"
        ) from exc
    try:
        import imageio_ffmpeg

        task = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-xerror",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                "wav,w64,flac,ogg,mp3,aiff,aac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,asf,ape,caf,au,wv",
                "-i",
                os.fspath(path),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                str(_SR),
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=True,
            timeout=180,
        )
    except (ImportError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        raise ValueError(
            "FFmpeg は音声を展開できません。担当者は imageio-ffmpeg の導入状況と音声トラックを確認し、"
            "必要ならローカルの PCM WAV に変換してください。"
        ) from exc
    samples = np.frombuffer(task.stdout, dtype="<f4")
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError(
            "解析器は有効な音声標本を取得できません。担当者は空でない正常な音源を指定してください。"
        )
    return samples


def _peaks(samples):
    """解析器は音量の上昇と周波数ごとの強さの増加から、立ち上がりを探します。"""
    x = np.pad(samples, (0, -len(samples) % _HOP))
    scale = float(np.max(np.abs(x)))
    if not scale:
        return np.zeros(len(x) // _HOP), np.array([], dtype=int), np.array([])
    x /= scale
    power = np.mean(np.square(x.reshape(-1, _HOP)), axis=1)
    level = np.sqrt(power)
    rise = np.maximum(np.diff(level, prepend=0.0), 0)
    # 処理は長い音源で周波数の配列が大きくなるのを防ぐため、時間窓をまとめて分割します。
    padded = np.pad(x, (2 * _HOP, 2 * _HOP))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 4 * _HOP)[::_HOP]
    window = np.hanning(4 * _HOP).astype(np.float32)
    flux = np.zeros(len(power))
    for i in range(0, len(power), 2048):
        spectrum = np.abs(np.fft.rfft(frames[i : i + 2049] * window))
        change = np.maximum(np.diff(np.log1p(spectrum), axis=0), 0)
        flux[i : i + len(change)] = change.sum(axis=1)
    for data in (rise, flux):
        data /= max(float(np.percentile(data, 99.5)), float(data.max()) * 0.25, 1e-12)
    strength = rise + 0.5 * flux
    median = float(np.median(strength))
    floor = max(0.075, median + 3.0 * np.median(np.abs(strength - median)))
    local = np.lib.stride_tricks.sliding_window_view(np.pad(strength, 10), 21).max(axis=1)
    idx = np.flatnonzero((strength >= local) & (strength > floor) & (np.diff(strength, prepend=0) > 0))
    return power, idx, strength[idx]


def _periods(n, peaks, weights):
    """解析器は相関の高い拍間隔を比較して、半分や倍のテンポも候補に残します。"""
    if len(peaks) < 3:
        return []
    values = np.zeros(n)
    values[peaks] = weights
    smooth = np.convolve(values, np.exp(-0.5 * (np.arange(-8, 9) / 2.0) ** 2), "same")
    size = 1 << (2 * len(smooth) - 1).bit_length()
    ac = np.fft.irfft(np.abs(np.fft.rfft(smooth, size)) ** 2)[:n]
    ac /= ac[0]
    lags = np.arange(57, min(241, n - 1))
    maxima = lags[(ac[lags] > ac[lags - 1]) & (ac[lags] >= ac[lags + 1]) & (ac[lags] > 0.03)]
    ranks = ac[maxima] * (maxima / 100.0) ** -0.10
    return [(float(maxima[k]) / _RATE, float(ac[maxima[k]])) for k in np.argsort(-ranks)[:5]]


def _nearest(array, targets):
    if len(array) == 1:
        return np.zeros(len(targets), dtype=int)
    idx = np.clip(np.searchsorted(array, targets), 1, len(array) - 1)
    return idx - (np.abs(array[idx - 1] - targets) < np.abs(array[idx] - targets))


def _refine_period(events, weights, step):
    # 処理は離れた立ち上がりも照合し、時間窓を整数個だけずらしたときの丸め誤差を減らします。
    for k in (1, 4, 16):
        target = events + k * step
        j = _nearest(events, target)
        good = np.abs(events[j] - target) < step * 0.07
        if good.sum() >= 4:
            delta = (events[j] - events)[good]
            step = float(np.average(delta, weights=(weights * weights[j])[good])) / k
    return step


def _phase(events, weights, step, fit_period):
    """解析器は周期内で強い立ち上がりが集まる位置を探し、時刻のずれを補正します。"""
    if not len(events):
        return 0.0, step
    bins = 100
    phase = np.rint((events % step) / step * bins).astype(int) % bins
    counts = np.bincount(phase, weights=weights**2, minlength=bins)
    window = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    hist = np.convolve(np.pad(counts, 12, mode="wrap"), window, mode="valid")
    start = float(np.argmax(hist)) * step / bins
    for _ in range(2):
        n = np.rint((events - start) / step)
        aligned = np.abs(events - (start + n * step)) < step * 0.12
        if not aligned.any():
            break
        t, b, w = events[aligned], n[aligned], weights[aligned] ** 2
        if fit_period and len(t) >= 4:
            offset = b - np.average(b, weights=w)
            denom = np.sum(w * offset**2)
            if denom > 0:
                estimate = np.sum(w * offset * (t - np.average(t, weights=w))) / denom
                if abs(estimate / step - 1) < 0.03:
                    step = float(estimate)
        start = float(np.average(t - b * step, weights=w)) + b[0] * step
    return max(float(start), 0.0), step


def _local_boundaries(events, weights):
    """解析器は連続した立ち上がりの間隔が局所的に安定する場合に限り変速を追います。"""
    if len(events) < 9:
        return None
    # 処理は両隣より弱い中間の立ち上がりを除き、変速時に拍数を倍に数える誤りを抑えます。
    near = np.pad(weights, 1, mode="reflect")
    weak = weights < 0.65 * np.minimum(near[:-2], near[2:])
    strong = events[~weak]
    if len(strong) < 9:
        return None
    gaps = np.diff(strong)
    expected = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(gaps, 2, mode="edge"), 5), axis=1)
    # 全体の自己相関は異なる周期の公倍数で最大になるため、処理は局所の間隔も独立に調べます。
    low, high = np.percentile(expected, [5, 95])
    if expected.min() < 0.28 or expected.max() > 1.21 or high - low < 0.0125:
        return None
    multiples = np.maximum(1, np.rint(gaps / expected))
    if np.any(np.abs(gaps / expected - multiples) > 0.12):
        return None
    beats = np.r_[0, np.cumsum(multiples)]
    return np.interp(np.arange(beats[-1] + 1), beats, strong)


def _timeline(events, weights, duration, candidates, bpm, offset):
    path = _local_boundaries(events, weights) if bpm is None else None
    if not candidates and bpm is None and path is None:
        raise ValueError(
            "解析器は規則的な拍を検出できません。担当者は BPM と最初の拍の秒数を指定するか、"
            "拍時刻表の times を手動で作成してください。"
        )
    if offset is not None and offset >= duration:
        raise ValueError("最初の拍が音源の終端以降です。担当者は offset を音源の長さより小さくしてください。")
    if path is not None:
        initial = float(np.median(np.diff(path[:5])))
        if offset is not None:
            first = int(np.argmin(np.abs(path - offset)))
            lead = max(0, round((path[0] - offset) / initial))
            path = np.r_[
                _grid(offset, initial, lead)[:-1], (path[first:] - path[first]) + offset + lead * initial
            ]
            path = path[path < duration]
            if len(path) <= 1:
                return [float(offset), float(offset) + initial], "fixed"
        start = float(path[-1])
        step = float(np.median(np.diff(path[-5:])))
    else:
        step = 60.0 / bpm if bpm is not None else _refine_period(events, weights, candidates[0][0])
        if offset is None or bpm is None:
            start, step = _phase(events, weights, step, bpm is None)
        if offset is not None:
            start = float(offset)
    count = (duration - start - 2 / _RATE) / step
    if not math.isfinite(count):
        raise ValueError("解析器は拍数を計算できません。担当者は BPM と offset を見直してください。")
    tail = _grid(start, step, max(1, math.ceil(count)))
    if path is not None:
        return path[:-1].tolist() + tail, "variable"
    return tail, "fixed"


def _measure_energy(power, boundaries):
    # 処理は拍付近の立ち上がりを同じ区間に収めるため、測定窓を 10 ミリ秒だけ先行させます。
    indices = np.rint((boundaries - 0.010) * _RATE).clip(0, len(power)).astype(int)
    indices[-1] = len(power)
    sums = np.r_[0.0, np.cumsum(power, dtype=float)]
    rms = np.sqrt(np.diff(sums[indices]) / np.maximum(1, np.diff(indices)))
    ref = max(float(np.percentile(rms, 95)), float(rms.max()) * 0.25, 1e-12)
    return np.round(np.minimum(1.0, rms / ref), 4)


def _sections(energy, meter):
    """解析器は弱い拍の連続を区別し、小節ごとの強さの差から仮の区間を作ります。"""
    n = len(energy)
    quiet = energy <= 0.05
    edges = np.flatnonzero(np.diff(np.r_[0, quiet, 0])).reshape(-1, 2)
    pauses = [{"start": int(a), "end": int(b)} for a, b in edges if b - a >= 2 or b - a == n]
    cuts = {0, n}
    for pause in pauses:
        cuts.update(pause.values())
    active = energy[~quiet]
    low, high = np.percentile(active, [20, 80]) if len(active) else (0, 0)
    prev = None
    for i in range(0, n, meter):
        block = energy[i : i + meter]
        voiced = block[block > 0.05]
        current = float(np.mean(voiced)) if len(voiced) else None
        if (
            prev is not None
            and current is not None
            and abs(prev - current) >= 0.20
            and not (quiet[i - 1] and quiet[i])
        ):
            cuts.add(i)
        prev = current
    ordered = sorted(cuts)
    sections = []
    counters = {}
    for start, end in itertools.pairwise(ordered):
        value = float(energy[start:end].mean())
        role = "verse"
        if quiet[start:end].all() and (end - start >= 2 or end - start == n):
            role = "break"
        elif high - low >= 0.25 and value >= (low + high) / 2:
            role = "chorus"
        counters[role] = counters.get(role, 0) + 1
        sections.append(
            {
                "name": f"{role}_{counters[role]}",
                "role": role,
                "start": start,
                "end": end,
                "energy": round(value, 4),
            }
        )
    return sections, pauses


def _accents(events, weights, boundaries):
    if len(events) < 3:
        return []
    beats = np.interp(events, boundaries, np.arange(len(boundaries)))
    snap = np.rint(beats).astype(int)
    beats = np.where(np.abs(events - boundaries[snap]) <= 1.5 / _RATE, snap, beats)
    valid = (events >= boundaries[0] - 1 / _RATE) & (beats < len(boundaries) - 1)
    beats, weights = beats[valid], weights[valid]
    slots = beats.astype(int)
    maxima = np.zeros(len(boundaries) - 1)
    np.maximum.at(maxima, slots, weights)
    near = np.lib.stride_tricks.sliding_window_view(np.pad(maxima, 3, mode="reflect"), 7)
    # 処理は弱い裏拍の有無で主拍が一律に強調されないように、各拍の最大値同士を比べます。
    reference = np.median(near, axis=1)[slots]
    scale = max(float(np.percentile(maxima, 95)), float(maxima.max()) * 0.25, 1e-12)
    selected = (weights >= maxima[slots]) & (weights > np.maximum(1.20 * reference, 0.30 * scale))
    cues = []
    for i in np.flatnonzero(selected):
        b = round(float(beats[i]), 4)
        if b < len(boundaries) - 1 and (not cues or int(cues[-1]["beat"]) < int(b)):
            cues.append(
                {"beat": b, "strength": round(min(1.0, float(weights[i] / scale)), 4), "kind": "pulse"}
            )
    return cues


def _confidence(events, weights, boundaries, candidates):
    if not candidates:
        return 0.0, 0.0
    target = boundaries[:-1]
    margin = np.minimum(0.06, 0.12 * np.diff(boundaries))
    matched = np.abs(events[_nearest(events, target)] - target) <= margin
    coverage = float(matched.mean())
    nearest = _nearest(target, events)
    aligned = np.abs(events - target[nearest]) <= margin[nearest]
    relevant = events >= target[0] - margin[0]
    if not relevant.any():
        return 0.0, 0.0
    support = float(np.average(aligned[relevant], weights=weights[relevant] ** 2))
    sufficient = min(1.0, int(relevant.sum()) / 8.0)
    score = math.sqrt(coverage * support * candidates[0][1]) * sufficient
    return round(min(1.0, score), 4), round(coverage, 4)


def analyze_music(path, *, bpm=None, offset=None, meter=4) -> dict:
    """解析器はローカル音声から拍、相対的な強さ、強調箇所、仮の区間を返します。"""
    _timing(bpm, meter, offset)
    samples = _decode(path)
    duration = len(samples) / _SR
    power, peaks, weights = _peaks(samples)
    events = peaks / _RATE
    candidates = _periods(len(power), peaks, weights)
    times, mode = _timeline(events, weights, duration, candidates, bpm, offset)
    boundaries = np.asarray(times)
    energy = _measure_energy(power, boundaries)
    sections, pauses = _sections(energy, meter)
    confidence, coverage = _confidence(events, weights, boundaries, candidates)
    warnings = [_STRUCTURE_NOTE]
    if confidence < 0.6:
        warnings.append(
            "解析器は拍と立ち上がりの対応を十分に確認できません。"
            "担当者は BPM と offset を指定するか、times を拍ごとに確認してください。"
        )
    if mode == "variable":
        warnings.append(
            "解析器は拍間隔の変化を検出しました。analysis.bpm は拍間隔の中央値から換算した代表値です。"
            "担当者は変速前後で times と休止区間を確認してください。"
        )
    ambiguous = any(
        min(abs(step / candidates[0][0] - 0.5), abs(step / candidates[0][0] - 2)) < 0.04
        and strength > 0.8 * candidates[0][1]
        for step, strength in candidates[1:]
    )
    if ambiguous:
        warnings.append(
            "解析器は半分または倍の周期にも強い反復を検出しました。担当者は候補を小節の長さと照合してください。"
        )
    analysis = {
        "mode": mode,
        "duration_seconds": duration,
        "offset": times[0],
        "bpm": float(bpm) if bpm is not None else round(float(60.0 / np.median(np.diff(boundaries))), 5),
        "bpm_source": "manual" if bpm is not None else "estimated",
        "offset_source": "manual" if offset is not None else "estimated" if len(events) else "default",
        "confidence": confidence,
        "coverage": coverage,
        "peak_count": len(peaks),
        "tempo_ambiguous": ambiguous,
        "end_margin_seconds": round(times[-1] - duration, 6),
        "candidates": [
            {"bpm": round(60 / _refine_period(events, weights, step), 4), "correlation": round(corr, 4)}
            for step, corr in candidates
        ],
        "pauses": pauses,
        "review_required": True,
        "warnings": warnings,
    }
    if mode == "variable":
        local = np.lib.stride_tricks.sliding_window_view(np.pad(np.diff(boundaries), 2, mode="edge"), 5)
        periods = np.median(local, axis=1)
        analysis["bpm_range"] = [round(60.0 / float(x), 3) for x in (periods.max(), periods.min())]
    return validate_score(
        {
            "schema": "astra.score/1",
            "times": times,
            "meter": meter,
            "sections": sections,
            "energy": energy.tolist(),
            "accents": _accents(events, weights, boundaries),
            "analysis": analysis,
        }
    )
