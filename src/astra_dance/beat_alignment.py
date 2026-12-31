"""照合処理は外部の拍列と本番の音源を比べ、担当者が固定した時刻を保つ拍時刻表を作ります。"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from . import music

_MAX_BEATS = 2_000_000
_COUNTS = ((1, 0, 1), (2, 0, 1), (2, 1, 1), (1, 0, 2))


def _capacity(n):
    if n > _MAX_BEATS or not math.isfinite(n):
        raise ValueError(
            "処理は拍数の上限を超えます。担当者は拍間隔と音源の長さを確認し、200 万拍以下に分けてください。"
        )


def _time(value, name):
    t = music._number(value, name)
    if t < 0:
        raise ValueError(f"{name} は負の時刻です。担当者は 0 秒以上の時刻を指定してください。")
    return t


def _options(data):
    return data.get("every", 1), data.get("phase", 0), data.get("subdivide", 1)


def validate_beats(data):
    """検査処理は入力の順序、間引きと分割の組み合わせ、固定点の指定を確認します。"""
    if not isinstance(data, dict) or data.get("schema") != "astra.beats/1":
        raise ValueError("担当者は schema が astra.beats/1 の拍情報か、秒数の配列を指定してください。")
    extra = sorted(
        str(key)
        for key in data
        if key not in {"schema", "times", "meter", "every", "phase", "subdivide", "anchors"}
    )
    if extra:
        raise ValueError(
            f"処理は {extra[0]} に対応していません。担当者は astra-dance schema beats を確認してください。"
        )
    music._positive_int(data.get("meter", 4), "meter")
    times = data.get("times")
    if not isinstance(times, list) or len(times) < 2:
        raise ValueError("担当者は times に開始と終端を含む 2 個以上の境界時刻を秒単位で指定してください。")
    _capacity(len(times) - 1)
    previous = -1.0
    for i, time in enumerate(times):
        t = _time(time, f"times[{i}]")
        if t <= previous:
            raise ValueError(f"times[{i}] が前の値以下です。担当者は拍の時刻を重複のない昇順にしてください。")
        previous = t
    every, phase, subdivide = _options(data)
    if any(type(x) is not int for x in (every, phase, subdivide)) or (every, phase, subdivide) not in _COUNTS:
        raise ValueError(
            "担当者は間引く場合に every を 2、phase を 0 または 1 にします。"
            "担当者は中間に拍を加える場合に subdivide だけを 2 にしてください。"
        )
    n = (len(times) - 1 - phase) // every * subdivide
    _capacity(n)
    if n < 1:
        raise ValueError("間引いた後の時刻が足りません。担当者は選択後に 2 個以上の境界を残してください。")
    anchors = data.get("anchors", [])
    if not isinstance(anchors, list):
        raise ValueError("担当者は固定点 anchors を配列で指定してください。")  # noqa: TRY004
    previous_beat, previous_time = -1, -1.0
    for i, point in enumerate(anchors):
        if not isinstance(point, dict) or set(point) != {"beat", "time"}:
            raise ValueError(
                f"担当者は anchors[{i}] に変更後の拍番号 beat と固定する秒数 time を指定してください。"
            )
        beat = point["beat"]
        t = _time(point["time"], f"anchors[{i}].time")
        if type(beat) is not int or not previous_beat < beat <= _MAX_BEATS or t <= previous_time:
            raise ValueError(
                f"anchors[{i}] が固定点の条件を満たしません。担当者は拍番号を 0 から 200 万までの整数とし、"
                "拍番号と秒数の両方を重複のない昇順で指定してください。"
            )
        previous_beat, previous_time = beat, t
    return data


def _select(times, every, phase, subdivide):
    selected = times[phase::every]
    if subdivide == 1:
        return selected
    result = np.empty(2 * len(times) - 1)
    result[::2] = times
    result[1::2] = times[:-1] + np.diff(times) * 0.5
    return result


def _check_intervals(times):
    intervals = np.diff(times)
    if (
        not np.all(np.isfinite(times))
        or intervals.min() <= 0
        or not math.isfinite(60.0 / float(intervals.min()))
    ):
        raise ValueError(
            "処理は拍間隔を表現できません。担当者は極端に短い間隔や固定点の時刻と秒数の桁を確認してください。"
        )


def _fit(selected, anchors, duration, meter):
    """処理は固定点間で外部時刻の比率を保ち、不足部分だけを等間隔に分けます。"""
    _check_intervals(selected)
    pins = {p["beat"]: float(p["time"]) for p in anchors}
    last = len(selected) - 1
    if pins and max(pins.values()) > duration:
        raise ValueError(
            "固定点が音源の終端を超えます。担当者は anchors の時刻と音源の長さを確認してください。"
        )
    known = {0: float(selected[0]), **{i: t for i, t in pins.items() if i <= last}}
    if known[0] >= duration or any(a >= b for a, b in pairwise(known.values())):
        raise ValueError(
            "開始時刻が後の固定点または終端に達しています。担当者は anchors に 0 拍の開始秒も指定してください。"
        )
    bounds = list(known)
    blocks = [(a, b, "scale") for a, b in pairwise(bounds)]
    shifted = selected.copy()
    end = bounds[-1]
    if end:
        shifted[: end + 1] = np.interp(selected[: end + 1], selected[bounds], list(known.values()))
    if end < last and known[end] != selected[end]:
        shifted[end + 1 :] = (selected[end + 1 :] - selected[end]) + known[end]
        blocks.append((end, last, "shift"))
    shifted[bounds] = list(known.values())
    future = {i: t for i, t in pins.items() if i > last}
    if future:
        if next(iter(future.values())) <= shifted[-1]:
            raise ValueError(
                "追加した固定点が元の拍列の終端以前です。担当者は元の最終拍の時刻も anchors で指定してください。"
            )
        bounds = [last, *future]
        extra = np.interp(np.arange(last + 1, bounds[-1] + 1), bounds, [shifted[-1], *future.values()])
        shifted = np.r_[shifted, extra]
        shifted[list(future)] = list(future.values())
        blocks.extend((a, b, "fill") for a, b in pairwise(bounds))

    return _finish(shifted, pins, blocks, duration, meter)


def _finish(shifted, pins, blocks, duration, meter):
    """処理は終端に最も近い拍数を使い、数ミリ秒の余りだけで新しい動作が入るのを避けます。"""
    _check_intervals(shifted)
    last_kept = int(np.searchsorted(shifted, duration, side="right")) - 1
    retained = shifted[: last_kept + 1]
    step = (
        float(np.median(np.diff(retained[-(meter + 1) :]))) if last_kept else float(shifted[1] - shifted[0])
    )
    gap = duration - float(retained[-1])
    trimmed = len(shifted) - len(retained)
    while 0 < gap < step / 2 and last_kept and last_kept not in pins:
        retained = retained[:-1]
        last_kept -= 1
        trimmed += 1
        gap = duration - float(retained[-1])
    result = retained
    ranges = [(a, min(b, last_kept), method) for a, b, method in blocks if a < last_kept]
    if gap > 0:
        if trimmed:
            count = 1
        else:
            ratio = gap / step
            if not math.isfinite(ratio):
                raise ValueError(
                    "処理は拍数を求められません。担当者は duration と終盤の拍間隔を確認してください。"
                )
            count = max(1, math.floor(ratio + 0.5))
        _capacity(last_kept + count)
        result = np.r_[retained, np.linspace(retained[-1], duration, count + 1)[1:]]
        ranges.append((last_kept, len(result) - 1, "trim" if trimmed else "extend"))
    _check_intervals(result)
    return result, {
        "anchors": [{"beat": i, "time": t} for i, t in pins.items()],
        "interpolation": [
            {
                "start": a,
                "end": b,
                "start_seconds": float(result[a]),
                "end_seconds": float(result[b]),
                "method": method,
            }
            for a, b, method in ranges
        ],
        "tail_step_seconds": step,
        "trimmed_boundaries": trimmed,
        "short_tail": bool(result[-1] - result[-2] < step / 2),
    }


def _span(times):
    step = float(np.median(np.diff(times)))
    return {
        "beats": len(times) - 1,
        "start_seconds": float(times[0]),
        "end_seconds": float(times[-1]),
        "bpm": float(60.0 / step),
    }


def _compare_onsets(times, events, duration, meter):
    """処理は拍に近い立ち上がりの割合と、前後半拍以内で最寄りの音との時間差を測ります。"""
    n = min(len(times) - 1, int(np.searchsorted(times, duration)))
    targets = times[:n]
    steps = np.diff(times[: n + 1])
    if len(events):
        offsets = events[music._nearest(events, targets)] - targets
    else:
        offsets = np.full(n, np.inf)
    matched = np.abs(offsets) <= np.minimum(0.060, 0.12 * steps) + 1e-10
    nearby = np.abs(offsets) < 0.5 * steps

    def delay(segment):
        values = offsets[segment][nearby[segment]]
        return (round(float(np.median(values)) * 1000, 3) or 0.0) if len(values) else None

    spans = np.flatnonzero(np.diff(np.r_[False, ~matched, False])).reshape(-1, 2)
    longest = None
    if len(spans):
        a, b = map(int, spans[(spans[:, 1] - spans[:, 0]).argmax()])
        longest = {
            "start": a,
            "end": b,
            "start_seconds": float(times[a]),
            "end_seconds": min(duration, float(times[b])),
            "delta_ms": delay(slice(a, b)),
        }
    return {
        "checked_beats": n,
        "matched_beats": int(matched.sum()),
        "coverage": round(float(matched.mean()), 4) if n else None,
        "first_bar_delta_ms": delay(slice(None, meter)),
        "last_bar_delta_ms": delay(slice(-meter, None)),
        "unmatched_runs": len(spans),
        "longest_unmatched": longest,
    }


def _counts(source, events, duration, meter):
    counts = []
    for every, phase, subdivide in _COUNTS:
        n = (len(source) - 1 - phase) // every * subdivide
        if not 0 < n <= _MAX_BEATS:
            continue
        grid = _select(source, every, phase, subdivide)
        smallest = float(np.diff(grid).min())
        if smallest <= 0 or not math.isfinite(60.0 / smallest):
            continue
        entry = dict(every=every, phase=phase, subdivide=subdivide, **_span(grid))
        if events is not None:
            entry["onsets"] = _compare_onsets(grid, events, duration, meter)
        counts.append(entry)
    return counts


def _audio_score(power, events, weights, candidates, result, meter, analysis):
    energy = music._measure_energy(power, result)
    sections, pauses = music._sections(energy, meter)
    accents = music._accents(events, weights, result)
    measurements = analysis["alignment"]

    def relative(candidate, bpm):
        ratio = 60.0 / candidate.step / bpm
        return next((k for k in (0.5, 1.0, 2.0) if abs(ratio / k - 1) < 0.04), None)

    measurements["tempo_relations"] = [
        {
            "bpm": candidate.describe()["bpm"],
            "source": relative(candidate, measurements["source"]["bpm"]),
            "selected": relative(candidate, measurements["selected"]["bpm"]),
            "after": relative(candidate, analysis["bpm"]),
        }
        for candidate in candidates
        if candidate.correlation > 0.8 * candidates[0].correlation
    ]
    ambiguous = any(entry["after"] in (0.5, 2.0) for entry in measurements["tempo_relations"])
    analysis.update(
        candidates=[c.describe() for c in candidates],
        tempo_ambiguous=ambiguous,
        peak_count=len(events),
        coverage=measurements["after"]["coverage"],
        pauses=pauses,
        reentries=music._reentries(power, result, meter),
        subbeat_accents=music._subbeat_accents(events, weights, result, meter, accents),
    )
    warnings = analysis["warnings"]
    if ambiguous:
        warnings.append(
            "照合処理は補正後の半分か倍のテンポに強い反復を検出しました。"
            "担当者は counts と candidates を確認し、拍の数え方を小節と照合してください。"
        )
    if not len(events):
        warnings.append(
            "照合処理は音の立ち上がりを検出できません。担当者は固定点と音源の内容を確認してください。"
        )
    elif measurements["after"]["matched_beats"] < len(result) - 1:
        warnings.append(
            "一部の拍に近い音の立ち上がりがありません。担当者は音の休止や裏拍と、固定点のずれを区別してください。"
        )
    return {"energy": energy.tolist(), "sections": sections, "accents": accents}


def align_beats(beats, *, audio=None, duration=None):
    """処理は外部の境界秒と音源または本番の秒数を受け取り、終端を合わせた拍時刻表を返します。"""
    if (audio is None) == (duration is None):
        raise ValueError(
            "担当者は本番のローカル音源 audio か、長さを秒で表す duration の片方を指定してください。"
        )
    data = validate_beats({"schema": "astra.beats/1", "times": beats} if isinstance(beats, list) else beats)
    source = np.asarray(data["times"], dtype=float)
    _check_intervals(source)
    meter = data.get("meter", 4)
    every, phase, subdivide = _options(data)
    selected = _select(source, every, phase, subdivide)
    if audio is not None:
        samples = music._decode(audio)
        duration = len(samples) / music._SR
    else:
        duration = _time(duration, "duration")
        if not duration:
            raise ValueError("担当者は duration に 0 より大きい秒数を指定してください。")
    result, detail = _fit(selected, data.get("anchors", []), duration, meter)
    gaps = []
    if selected[0] > 0:
        gaps.append({"edge": "start", "start_seconds": 0.0, "end_seconds": min(float(selected[0]), duration)})
    if selected[-1] < duration:
        gaps.append({"edge": "end", "start_seconds": float(selected[-1]), "end_seconds": duration})
    events = None
    if audio is not None:
        power, peaks, weights = music._peaks(samples)
        periods = music._periods(len(power), peaks, weights)
        events = peaks / music._RATE
        candidates = music._compare_periods(events, weights, duration, periods)
        detail["before"] = _compare_onsets(selected, events, duration, meter)
        detail["after"] = _compare_onsets(result, events, duration, meter)
    detail.update(
        source=_span(source),
        selected=dict(every=every, phase=phase, subdivide=subdivide, **_span(selected)),
        uncovered=gaps,
        overrun_seconds=max(0.0, float(selected[-1]) - duration),
        duration_source="audio" if audio is not None else "manual",
        counts=_counts(source, events, duration, meter),
    )
    warnings = [music._STRUCTURE_NOTE]
    if gaps:
        warnings.append(
            "選択した外部の拍列が音源の一部を覆っていません。担当者は uncovered の区間と開始秒、補間結果を確認してください。"
        )
    if detail["trimmed_boundaries"]:
        warnings.append(
            "照合処理は終端に合わせて固定していない時刻を省きました。担当者は最後の拍数を確認してください。"
        )
    if detail["short_tail"]:
        warnings.append(
            "最後の区間は基準とした拍間隔の半分未満です。担当者は終端近くの固定点と動作の長さを確認してください。"
        )
    analysis = {
        "mode": "aligned",
        "duration_seconds": duration,
        "offset": float(result[0]),
        "bpm": _span(result)["bpm"],
        "bpm_source": "aligned",
        "offset_source": "manual" if detail["anchors"] and detail["anchors"][0]["beat"] == 0 else "external",
        "confidence": None,
        "end_margin_seconds": 0.0,
        "alignment": detail,
        "warnings": warnings,
        "review_required": True,
    }
    if audio is not None:
        fields = _audio_score(power, events, weights, candidates, result, meter, analysis)
        analysis["phrase_returns"] = music.phrase_returns(samples, result, meter)
    else:
        warnings.append(
            "担当者が音源を省略したため、処理は立ち上がり、強さと区間を測っていません。"
            "担当者は仮の区間と強さを曲に合わせて修正してください。"
        )
        fields = {
            "sections": [
                {"name": "verse_1", "role": "verse", "start": 0, "end": len(result) - 1, "energy": 0.58}
            ],
            "accents": [],
        }
    return music.validate_score(
        dict(schema="astra.score/1", times=result.tolist(), meter=meter, analysis=analysis, **fields)
    )


def alignment_summary(score):
    """処理は固定点や補間範囲を列挙せず、次に確認する区間と測定結果を返します。"""
    a = score["analysis"]
    d = a["alignment"]
    return {
        "beats": len(score["times"]) - 1,
        "sections": len(score["sections"]),
        "offset": a["offset"],
        "bpm": a["bpm"],
        "duration_seconds": a["duration_seconds"],
        "duration_source": d["duration_source"],
        "uncovered": d["uncovered"],
        "overrun_seconds": d["overrun_seconds"],
        "trimmed_boundaries": d["trimmed_boundaries"],
        "short_tail": d["short_tail"],
        "anchors": len(d["anchors"]),
        "interpolations": len(d["interpolation"]),
        "tempo_ambiguous": a.get("tempo_ambiguous"),
        "candidate_bpms": [c["bpm"] for c in a.get("candidates", [])],
        "phrase_returns": a.get("phrase_returns", []),
        "before": d.get("before"),
        "after": d.get("after"),
        "review_required": a["review_required"],
        "warnings": a["warnings"],
    }
