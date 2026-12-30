"""比較処理は拍の目印、発音と身体の変化の対応を調べ、再生して確認する候補を返します。"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import music
from .kinematics import norm
from .motion import refresh, validate_motion
from .rig import Skeleton


@dataclass
class _Clock:
    times: np.ndarray
    fps: int
    meter: int
    start: float
    end: float
    frames: int

    def __post_init__(self):
        self.ticks = np.arange(len(self.times))
        self.seconds = np.arange(self.frames) / self.fps
        self.beats = np.interp(self.seconds, self.times, self.ticks)
        self.first, self.stop = self.bounds(self.start, self.end)
        if self.first == self.stop:
            raise ValueError("指定範囲にフレームがありません。担当者は拍の範囲を広げてください。")

    def bounds(self, a, b):
        seconds = np.interp([a, b], self.ticks, self.times)
        return np.searchsorted(self.seconds, seconds - 1e-10).tolist()

    def interval(self, beat):
        i = min(int(beat), len(self.times) - 2)
        return self.times[i + 1] - self.times[i]


def _clock(motion, score, start, end, limit):
    times = np.asarray(score["times"], float)
    start = music._number(start, "start")
    end = len(times) - 1 if end is None else music._number(end, "end")
    if not 0 <= start < end <= len(times) - 1:
        raise ValueError(
            f"担当者は開始拍と終了拍を 0 以上 {len(times) - 1} 以下で、開始拍が先になるように指定してください。"
        )
    music._positive_int(limit, "limit")
    return _Clock(times, motion["fps"], score["meter"], start, end, motion["frames"])


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    return edges.reshape(-1, 2).tolist()


def _landings(m, clock, leg):
    """比較処理は予定上の接地の組を保ち、足裏が床へ戻る時刻を左右別に測ります。"""
    points = m["positions"]
    plan = m["plan"]
    contacts = {}
    targets = {}
    for side in "lr":
        times = [f["beat"] for f in plan.get("footprints", []) if f["side"] == side]
        times.extend(
            j["beat"] + (j.get("delay", 0.0) if j.get("trail") == side else 0.0)
            for j in plan.get("jumps", [])
        )
        scheduled = np.sort(times)
        z = np.minimum(points[side + "_ball"][:, 2], points[side + "_heel"][:, 2]) / leg
        for a, b in _runs(~np.asarray(m["contact"][side], bool)):
            if b < clock.first or b >= clock.stop:
                continue
            top = a + int(np.argmax(z[a:b]))
            actual = None
            if z[top] >= 0.015:
                span = z[top : b + round(0.25 * clock.fps) + 1]
                reached = np.flatnonzero(span <= 0.004)
                if len(reached):
                    actual = top + int(reached[0])
            contacts.setdefault(b, {})[side] = actual
            k = np.searchsorted(scheduled, clock.beats[b - 1] + 1e-7, side="right")
            if k < len(scheduled) and scheduled[k] <= clock.beats[b] + 1e-7:
                targets.setdefault(b, []).append(float(scheduled[k]))

    for idx, feet in sorted(contacts.items()):
        measured = [i for i in feet.values() if i is not None and clock.first <= i < clock.stop]
        point = max(measured) if len(measured) == len(feet) else None
        pair = len(feet) == 2
        row = {"kind": "landing", "part": "both" if pair else next(iter(feet)), "contact_frame": idx + 1}
        if pair:
            row["spread_frames"] = max(measured) - min(measured) if point is not None else None
        if idx in targets:
            row["target_beat"] = max(targets[idx])
        yield point, row.get("target_beat", float(clock.beats[idx])), row


def _holds(keys, speed, clock):
    """比較処理は肩に対する両手の速度が下がった最長区間の先頭と長さを返します。"""
    for i, key in enumerate(keys):
        beat, hold = key["beat"], key.get("hold", 0.0)
        if not clock.start <= beat < clock.end or hold <= 0 or (hold < 0.22 and not key.get("accent")):
            continue
        following = keys[i + 1]["beat"] if i + 1 < len(keys) else clock.end
        end = min(beat + hold, following, clock.end)
        first, stop = clock.bounds(beat, end)
        a, b = clock.bounds(beat - 1, beat + 1)
        a = min(a, len(speed) - 1)
        threshold = max(0.16, 0.35 * float(np.quantile(speed[a : max(b, a + 1)], 0.75)))
        runs = _runs(speed[first:stop] <= threshold)
        left, right = max(runs, key=lambda pair: pair[1] - pair[0], default=(0, 0))
        point = first + left if right > left else None
        row = {
            "kind": "hold",
            "target_beat": round(float(beat), 5),
            "held_ms": round(1000 * (right - left) / clock.fps, 1),
            "speed_limit": round(threshold, 4),
        }
        if point is not None:
            row["through_frame"] = first + right
            row["slowest_frame"] = point + int(np.argmin(speed[point : first + right])) + 1
        yield point, float(beat), row


def _movements(m, clock, leg):
    p = m["positions"]
    hands = np.stack([p[s + "_hand"] - p[s + "_upper_arm"] for s in "lr"], axis=1) / leg
    smooth = gaussian_filter1d(hands, 0.043 * clock.fps, axis=0)
    speed = norm(np.gradient(smooth, axis=0)).mean(axis=1) * clock.fps
    height = gaussian_filter1d(p["pelvis"][:, 2] / leg, 0.045 * clock.fps)
    rows = list(_landings(m, clock, leg))
    rows.extend(_holds(m["plan"]["hands"], speed, clock))
    for kind, series, sign, threshold in (
        ("pelvis_low", height, -1, 0.004),
        ("pelvis_high", height, 1, 0.004),
        ("hand_speed", speed, 1, 0.16),
    ):
        indices, _ = find_peaks(series * sign, prominence=threshold, distance=max(1, 0.1 * clock.fps))
        for j in indices[(indices >= clock.first) & (indices < clock.stop)]:
            value = "legs_per_s" if kind == "hand_speed" else "height_legs"
            rows.append((int(j), float(clock.beats[j]), {"kind": kind, value: round(float(series[j]), 4)}))
    return rows, speed


def _bands(samples, index):
    """比較処理は立ち上がりの 10 ミリ秒前から始まる窓で音域別の強さの割合を測ります。"""
    first = index * music._HOP - 2 * music._HOP
    n = 8 * music._HOP
    segment = samples[max(0, first) : first + n]
    left = max(0, -first)
    y = np.pad(segment, (left, n - len(segment) - left))
    power = abs(np.fft.rfft(np.hanning(n) * y)) ** 2
    cuts = np.searchsorted(np.fft.rfftfreq(n, 1 / music._SR), [0, 175, 2000])
    summed = np.add.reduceat(power, cuts)
    return np.round(summed / max(float(summed.sum()), 1e-15), 3).tolist()


def _metadata(score, name):
    rows = score.get("analysis", {}).get(name, [])
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(
            f"担当者は score.analysis.{name} に項目の配列を指定するか、その項目を省いてください。"
        )
    return rows


def _breaks(score, power, clock):
    found = {}

    def include(a, b, basis):
        a, b = music._number(a, "start"), music._number(b, "end")
        if not 0 <= a < b <= len(clock.ticks) - 1:
            raise ValueError("休止の拍が範囲外です。担当者は拍時刻表の休止の開始と終了を確認してください。")
        found[b] = (a, basis)

    for sec in score["sections"]:
        if sec["role"] == "break":
            include(sec["start"], sec["end"], "section")
    if "energy" in score:
        for a, b in _runs(np.asarray(score["energy"]) <= 0.05):
            if b - a >= 2 or b - a == len(clock.ticks) - 1:
                include(a, b, "energy")
    for key in ("pauses", "reentries"):
        for row in _metadata(score, key):
            include(row.get("start"), row.get("end"), "score")
    if power is not None:
        # 解析器は音源の末尾より後の無音を、実在する休止として数えないようにします。
        stop = np.searchsorted(clock.times, len(power) / music._RATE, side="right")
        if stop >= 2:
            ticks = clock.times[:stop]
            indices = np.rint(ticks * music._RATE).astype(int)
            levels = music._relative_level(power, indices[:-1], indices[1:])
            for a, b in _runs(levels <= 0.05):
                if b - a >= 2 or b - a == len(levels):
                    include(a, b, "audio")
            for entry in music._reentries(power, ticks, clock.meter):
                include(entry["start"], entry["end"], "audio")
    return [(a, b, basis) for b, (a, basis) in sorted(found.items())]


class _Music:
    def __init__(self, score, clock, audio):
        self.clock = clock
        self.samples = self.power = None
        self.peaks = self.weights = np.array([])
        subbeats = _metadata(score, "subbeat_accents")
        self.energy = score.get("energy")
        if audio is not None:
            self.samples = music._decode(audio)
            if len(self.samples) / music._SR <= np.interp(clock.start, clock.ticks, clock.times):
                raise ValueError(
                    "音源が指定区間の前に終わります。担当者は開始拍と音源の長さを確認してください。"
                )
            self.power, self.peaks, weights = music._peaks(self.samples)
            if len(weights):
                scale = max(float(np.percentile(weights, 95)), float(weights.max()) * 0.25)
                self.weights = weights / scale
            # 観察では、同じ裏拍が毎回強い場合も比較できるように、小節ごとの件数を制限しません。
            events = self.peaks / music._RATE
            slots = np.rint(4 * np.interp(events, clock.times, clock.ticks)) / 4
            error = np.abs(events - np.interp(slots, clock.ticks, clock.times))
            length = np.diff(clock.times)[np.minimum(slots.astype(int), len(clock.times) - 2)]
            near = error <= np.minimum(0.025, length / 16) + 1e-10
            subbeats = [
                {"beat": float(slots[j]), "strength": min(1.0, float(self.weights[j]))}
                for j in np.flatnonzero(near & (slots % 1 != 0) & (self.weights > 0.75))
            ]
        self.breaks = _breaks(score, self.power, clock)
        # 同じ拍に複数の目印があるとき、処理は担当者が編集できる accents を優先します。
        self.marks = {}
        # 処理は区間を切り出した場合も、境界付近の動作に対して同じ目印を使います。
        for i in range(len(clock.ticks) - 1):
            self.marks[i] = ("beat", None if self.energy is None else self.energy[i])
        self.marks[len(clock.ticks) - 1] = ("boundary", None)
        for b in (b for _, b, _ in self.breaks if b < len(clock.ticks) - 1):
            self.marks[b] = ("return", None)
        for kind, cues in (("subbeat", subbeats), ("accent", score.get("accents", []))):
            for cue in cues:
                pos = music._number(cue.get("beat"), "beat")
                strength = music._number(cue.get("strength"), "strength")
                if not 0 <= strength <= 1 or not 0 <= pos < len(clock.ticks) - 1:
                    raise ValueError("担当者は強調の拍と 0 以上 1 以下の強さを確認してください。")
                self.marks[pos] = (kind, strength)
        self.keys = np.array(sorted(self.marks))

    def _nearest(self, beat):
        i = np.searchsorted(self.keys, beat)
        return min(
            self.keys[max(0, i - 1) : i + 1],
            key=lambda k: (abs(k - beat), self.marks[k][0] != "accent"),
        )

    def _match(self, key):
        center = float(np.interp(key, self.clock.ticks, self.clock.times))
        if not len(self.peaks):
            return center, None
        # 解析器は動作の時刻から音を探さず、音楽側の目印だけを基準にします。
        margin = min(0.06, self.clock.interval(key) * 0.12)
        if self.marks[key][0] == "subbeat":
            margin = min(0.025, self.clock.interval(key) / 16)
        a, b = np.searchsorted(
            self.peaks, np.array([center - margin, center + margin]) * music._RATE + [-1e-8, 1e-8]
        )
        if a == b:
            return center, None
        idx = a + int(np.argmax(self.weights[a:b]))
        return float(self.peaks[idx] / music._RATE), int(idx)

    def observe(self, frame, anchor, row):
        clock = self.clock
        beat = None if frame is None else float(clock.beats[frame])
        row = dict(
            row, frame=None if frame is None else frame + 1, beat=None if beat is None else round(beat, 5)
        )
        key = self._nearest(anchor)
        kind, strength = self.marks[key]
        row.update(mark=kind, mark_beat=float(key), bar=int(anchor // clock.meter) + 1)
        if strength is not None:
            row["mark_strength"] = round(float(strength), 3)
        reference, idx = self._match(key)
        if idx is not None:
            row.update(
                onset_s=round(reference, 5),
                onset_strength=round(min(1.0, float(self.weights[idx])), 3),
                band_share=_bands(self.samples, int(self.peaks[idx])),
            )
        row["basis"] = "onset" if idx is not None else "grid"
        if frame is None:
            row["timing"] = "unobserved"
        else:
            dt = clock.seconds[frame] - reference
            if "target_beat" in row:
                expected = np.interp(row["target_beat"], clock.ticks, clock.times)
                row["from_target_ms"] = round(float(clock.seconds[frame] - expected) * 1000, 2)
            at = key if idx is None else np.interp(reference, clock.times, clock.ticks)
            if reference < clock.times[0]:
                at = (reference - clock.times[0]) / clock.interval(0)
            row.update(
                delta_beats=round(float(beat - at), 5),
                delta_ms=round(float(1000 * dt), 2),
                timing="near" if abs(dt) <= 1 / clock.fps + 1e-10 else "early" if dt < 0 else "late",
            )
        return row

    def profile(self, beats):
        clock = self.clock
        n = len(beats) - 1
        if self.power is not None:
            boundaries = np.interp(beats, clock.ticks, clock.times)
            indices = np.rint(boundaries * music._RATE).astype(int)
            if indices[-1] > len(self.power):
                return None, None
            return music._relative_level(self.power, indices[:-1], indices[1:]), "audio"
        if self.energy is not None:
            values = np.asarray(self.energy)[beats[:-1].astype(int)]
            if np.ptp(values) > 1e-8:
                return values, "energy"
        profile = np.zeros(n)
        for key, (kind, strength) in self.marks.items():
            if beats[0] <= key < beats[-1] and kind in ("subbeat", "accent"):
                i = min(n - 1, round((key - beats[0]) * 4))
                profile[i] = max(profile[i], strength)
        return profile, "accents"


def _correlation(a, b):
    left = a - a.mean()
    right = b - b.mean()
    scale = float(np.linalg.norm(left) * np.linalg.norm(right))
    if scale <= 1e-10:
        return None
    return round(float(np.clip(np.dot(left, right) / scale, -1, 1)), 4)


def _repeats(tracks, speed, limit):
    clock = tracks.clock
    width = clock.meter * 2
    start = math.ceil(clock.start / clock.meter) * clock.meter
    last = clock.end
    if tracks.power is not None:
        last = min(last, float(np.interp(len(tracks.power) / music._RATE, clock.times, clock.ticks)))
    count = int((last - start) // width)
    if count < 2:
        return []
    quarter = start + np.arange(count * width * 4 + 1) / 4
    values, basis = tracks.profile(quarter)
    if values is None:
        return []
    music_rows = values.reshape(count, -1)
    centers = np.interp(quarter[:-1] + 0.125, clock.ticks, clock.times)
    moves = np.interp(centers, clock.seconds, speed).reshape(count, -1)
    results = []
    for j in range(1, count):
        for distance in (1, 2, 4, 8, 16):
            i = j - distance
            if i < 0:
                break
            similarity = _correlation(music_rows[i], music_rows[j])
            if similarity is None or similarity <= 0:
                continue
            results.append(
                {
                    "first": start + i * width,
                    "later": start + j * width,
                    "beats": width,
                    "basis": basis,
                    "strength_r": similarity,
                    "hand_speed_r": _correlation(moves[i], moves[j]),
                }
            )
    return sorted(results, key=lambda row: -row["strength_r"])[:limit]


def _select(rows, tracks, limit):
    # 比較処理は時間差の小ささで候補を選ばず、観察する部位と動作の種類を分散します。
    groups = {}
    for candidate in rows:
        _, beat, info = candidate
        key = tracks._nearest(beat)
        kind, level = tracks.marks[key]
        _, idx = tracks._match(key)
        observed = tracks.weights[idx] if idx is not None else 0.0
        priority = (kind in ("accent", "return", "subbeat"), observed, level or 0.0)
        groups.setdefault((info["kind"], info.get("part")), []).append((priority, candidate))
    for group in groups.values():
        group.sort(key=lambda pair: pair[0], reverse=True)
    selected = []
    rank = 0
    while len(selected) < min(len(rows), limit):
        for group in groups.values():
            if len(group) > rank:
                selected.append(group[rank][1])
                if len(selected) == limit:
                    break
        rank += 1
    selected.sort(key=lambda x: x[1])
    return [tracks.observe(*row) for row in selected]


def _pauses(tracks, rows, limit):
    clock = tracks.clock
    beats = np.sort([clock.beats[i] for i, _, _ in rows if i is not None])
    result = []
    overlap = [r for r in tracks.breaks if r[1] > clock.start and r[0] < clock.end]
    for a, b, basis in sorted(overlap, key=lambda row: (row[2] != "audio", row[0] - row[1]))[:limit]:
        entry = {"start": max(a, clock.start), "end": min(b, clock.end), "basis": basis}
        idx = np.searchsorted(beats, b)
        if idx < len(beats) and beats[idx] - b < 1:
            entry["next_change_beat"] = round(float(beats[idx]), 5)
        result.append(entry)
    return sorted(result, key=lambda item: item["start"])


def _checks(observations, rests, repeats, tracks):
    checks = []
    if (
        tracks.samples is not None
        and len(tracks.samples) / music._SR
        < np.interp(tracks.clock.end, tracks.clock.ticks, tracks.clock.times) - 0.01
    ):
        checks.append(
            "音源が区間の途中で終わります。担当者は拍時刻表と音源の開始位置や長さを照合してください。"
        )
    if tracks.samples is not None and any(row.get("basis") == "grid" for row in observations):
        checks.append(
            "処理は一部の目印の近くで発音を検出できませんでした。担当者は拍と実際に聞こえる音を区別してください。"
        )
    missing = next((row for row in observations if row["timing"] == "unobserved"), None)
    if missing:
        if missing["kind"] == "hold":
            checks.append(
                "担当者は保持を指定した区間で、腕が姿勢を作る前に次の動きが始まっていないかを確認してください。"
            )
        else:
            checks.append(
                "担当者は着地を指定した前後の足裏を側面から確認してください。処理は床へ戻る時刻を特定できませんでした。"
            )
    offsets = [row for row in observations if row["timing"] in ("early", "late")]
    if offsets:
        mark = max(
            offsets,
            key=lambda row: (
                row["kind"] in ("landing", "hold"),
                row["basis"] == "onset",
                row["mark"] in ("accent", "return", "subbeat"),
                abs(row["delta_beats"]),
            ),
        )
        subject = {
            "landing": "足裏が床に戻る動作",
            "hold": "手の静止",
            "pelvis_low": "腰の沈み",
            "pelvis_high": "腰の上昇",
            "hand_speed": "腕を振る速さの最大点",
        }[mark["kind"]]
        if "target_beat" in mark and abs(mark["from_target_ms"]) <= 1000 / tracks.clock.fps + 0.005:
            checks.append(
                f"第 {mark['frame']} フレームの{subject}は振り付けの指定から 1 フレーム以内です。"
                f"担当者は {mark['mark_beat']:g} 拍の目印との時間差が演出上の意図に合うか確認してください。"
            )
        else:
            checks.append(
                f"担当者は第 {mark['frame']} フレームの{subject}と {mark['mark_beat']:g} 拍の目印を通常速度で確認し、"
                "先行や余韻を残す案と、この部位だけを 1 フレーム動かす案を比較してください。"
            )
    if rests:
        checks.append(
            "担当者は休止の終わりで足と手のどちらを先に動かすか、前後の姿勢を含めて確認してください。"
        )
    if repeats:
        checks.append(
            "担当者は繰り返す 2 小節で、足の拍を保ち、戻るときの腕の向きだけを変えた案を比較してください。"
        )
    if not checks:
        checks.append(
            "担当者は前後の 1 拍を含めて再生し、着地や手の静止が見せたい形を支えるか確認してください。"
        )
    return checks[:3]


def musicality(motion, audio=None, *, start=0.0, end=None, limit=8):
    """比較処理は開始拍から終了拍の直前までの観測値と、再生して確認する候補を返します。

    担当者は audio を省くか、解析の許諾があるローカル音源を指定してください。
    処理は楽曲の先頭を 0 秒とし、拍時刻表の時刻に映像と音源を合わせます。
    """
    validate_motion(motion)
    score = motion["plan"]["score"]
    clock = _clock(motion, score, start, end, limit)
    tracks = _Music(score, clock, audio)
    m = refresh(motion, preserve_history=False)
    rows, speed = _movements(m, clock, Skeleton(m["rig"]).leg)
    counts = Counter(row["kind"] for _, _, row in rows)
    observations = _select(rows, tracks, limit)
    pauses = _pauses(tracks, rows, min(2, limit))
    repeats = _repeats(tracks, speed, min(2, limit))
    report = {
        "schema": "astra.musicality/1",
        "source": "score" if audio is None else "audio",
        "beats": [clock.start, clock.end],
        "frames": [clock.first + 1, clock.stop],
        "one_frame_ms": round(1000 / clock.fps, 3),
        "counts": dict(counts),
        "observations": observations,
        "pauses": pauses,
        "repeats": repeats,
        "checks": _checks(observations, pauses, repeats, tracks),
        "note": (
            "処理は身体の時刻から発音または拍の目印の時刻を引きます。負の差は身体の先行を表します。"
            "処理は前後 1 フレーム以内を near と記録します。担当者は表現の意図を映像と照合してください。"
        ),
    }
    if audio is not None:
        report["band_edges_hz"] = [175, 2000]
    return report
