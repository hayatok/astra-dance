"""振付担当者は、試作する動きの着点と、曲を聴き直す位置を区別して比較します。"""

from __future__ import annotations

from .accents import _seconds


def _entries(analysis, key):
    rows = analysis.get(key)
    return (x for x in rows if isinstance(x, dict)) if isinstance(rows, list) else ()


def _number(x):
    return type(x) in (int, float) and -float("inf") < x < float("inf")


def _marks(score, start, end):
    analysis = score.get("analysis", {})
    choices = {}

    def add(beat, priority, kind, source, strength, **details):
        if not (_number(beat) and start <= beat < end and _number(strength) and 0 <= strength <= 1):
            return
        rank = (priority, strength)
        if beat not in choices or rank > choices[beat][0]:
            choices[beat] = (rank, {"kind": kind, "source": source, "strength": strength, **details})

    for row in score.get("accents", []):
        add(row["beat"], 3 if row["kind"] != "pulse" else 0, row["kind"], "accents", row["strength"])
    for row in _entries(analysis, "reentries"):
        a, b = row.get("start"), row.get("end")
        if _number(a) and _number(b) and 0 <= a < b:
            add(b, 2, "return", "reentries", row.get("strength"), quiet_from=a)
    for row in _entries(analysis, "subbeat_accents"):
        delay = row.get("offset_ms")
        if not row.get("in_accents") and _number(delay):
            add(row.get("beat"), 1, "pulse", "subbeat_accents", row.get("strength"), offset_ms=delay)

    # 処理は曲の前後を聴き比べられるように、試作範囲を四等分して各区間から先に一つ選びます。
    ranked = sorted(choices, key=lambda b: choices[b][0], reverse=True)
    selected = {}
    for b in ranked:
        selected.setdefault(int(4 * (b - start) / (end - start)), b)
    beats = list(dict.fromkeys([*selected.values(), *ranked]))[:4]
    return [(b, choices[b][1]) for b in sorted(beats)]


def _labels(score, start, end):
    """処理は歌などの注記が、同じ拍数だけ離れた二つ以上の位置で対応するかを調べます。"""
    length = end - start
    named = {(round(x["beat"], 6), x["kind"]) for x in score.get("accents", []) if x["kind"] != "pulse"}
    # 処理は試作区間をまたいで歌が続く場合を考慮し、前後も参照します。
    nearby = sorted((b, k) for b, k in named if start - length <= b < end + length)
    offsets = {
        round(t - b, 6)
        for b, k in nearby
        if start <= b < end
        for t, kind in named
        if kind == k and abs(t - b) >= length
    }
    best = None
    for d in sorted(offsets):
        if not 0 <= start + d < end + d <= len(score["times"]) - 1:
            continue
        pairs = [(b, k) for b, k in nearby if (round(b + d, 6), k) in named]
        inside = [(b, k) for b, k in pairs if start <= b < end]
        if not inside or len({b for b, _ in pairs}) < 2:
            continue
        rank = (len(inside), len(pairs), -abs(d))
        if best is None or rank > best[0]:
            b, k = inside[0]
            other = min((x for x in pairs if x[0] != b), key=lambda x: abs(x[0] - b))
            best = rank, d, sorted([(b, k), other])
    return best


def _returns(score, focus, hit):
    times = score["times"]
    start, end = focus
    result = []

    def pair(a, b):
        return {"beats": [a, b], "seconds": [round(_seconds(times, t), 6) for t in (a, b)]}

    for entry in _entries(score.get("analysis", {}), "phrase_returns"):
        starts, n, r = entry.get("starts"), entry.get("beats"), entry.get("correlation")
        if not (isinstance(starts, list) and len(starts) == 2 and all(_number(x) for x in starts)):
            continue
        a, b = starts
        if not (_number(n) and 0 < n <= b - a and 0 <= a and b + n <= len(times) - 1):
            continue
        if not (_number(r) and -1 <= r <= 1):
            continue
        row = {"source": "phrase_returns", "starts": pair(a, b), "length": n, "correlation": r}
        if hit is not None and (a <= hit < a + n or b <= hit < b + n):
            offset = hit - (a if hit < b else b)
            row["hit"] = pair(round(a + offset, 6), round(b + offset, 6))
        bars = entry.get("bar_correlations")
        meter = score["meter"]
        if (
            isinstance(bars, list)
            and len(bars) * meter == n
            and all(_number(x) and -1 <= x <= 1 for x in bars)
            and min(bars) < max(bars)
        ):
            for key, r_bar in (("most_similar", max(bars)), ("least_similar", min(bars))):
                offset = bars.index(r_bar) * meter
                row[key] = {**pair(a + offset, b + offset), "correlation": r_bar}
        row["note"] = "解析器は音域ごとの強弱を比較しました。担当者は両区間で歌と伴奏の違いを聴いてください。"
        result.append(row)
        break

    labels = _labels(score, start, end)
    if labels:
        _, d, pairs = labels
        row = {
            "source": "accents",
            "starts": pair(start, round(start + d, 6)),
            "length": end - start,
            "matches": [{"kind": k, **pair(t, round(t + d, 6))} for t, k in pairs],
            "note": "処理は注記の種類と間隔を照合しました。担当者は同じ音が聞こえるかを確認してください。",
        }
        if hit is not None:
            row["hit"] = pair(hit, round(hit + d, 6))
        result.append(row)
    return result


def listening_map(plan, design):
    """処理は元の拍時刻表と試作案から、担当者が音を選び直すための目印を返します。"""
    from .composition import PROTECTED
    from .foot_composition import swing_choices
    from .interpretation import _clock

    score = plan["score"]
    focus = design["focus"]
    scene = next((s for s in design["scenes"] if s["beats"] == focus), None)
    name = design.get("decision", {}).get("chosen")
    if name not in design["takes"]:
        name = next(iter(design["takes"]))
    if scene:
        name = scene.get("hands", scene.get("take", name))
        if name == "keep":
            name = scene.get("take", next(iter(design["takes"])))
        if name not in design["takes"]:
            raise ValueError(f"担当者は主題の案 {name} を takes に登録するか、既存の案を指定してください。")
    clock = _clock(design["takes"][name], scene) if scene else None
    hit = clock.hit if clock and clock.left <= clock.count < clock.right else None
    hands = {h["beat"]: h["motif"] for h in plan["hands"] if h.get("motif") in PROTECTED}

    def point(beat):
        row = {"beat": beat, "seconds": round(_seconds(score["times"], beat), 6)}
        if clock:
            # 処理は展開時と同じ通過点から、指定した音に対応する設計上のカウントを逆算します。
            row["at"] = clock.count_at(beat)
        if beat in hands:
            row["planned"] = hands[beat]
        return row

    marks = [{**point(b), **details} for b, details in _marks(score, *focus)]
    return {
        "listening": {
            "take": name,
            "hit": point(hit) if hit is not None else None,
            "marks": marks,
            "returns": _returns(score, focus, hit),
            "swings": swing_choices(plan, clock) if clock else [],
            "note": (
                "担当者は設計上の着点 hit と曲の目印 marks を聴き比べ、手を伸ばす音と引く音を選んでください。"
                if marks
                else "試作区間に音の目印がありません。担当者は曲を聴いて設計上の着点 hit を確認してください。"
            ),
        }
    }
