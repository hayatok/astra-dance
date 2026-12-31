"""計画器は見せ場の順番を保ち、音の強調と準備時間に合う到達拍をまとめて選びます。"""

from __future__ import annotations

from bisect import bisect_right
from itertools import groupby

from .accents import _seconds, _timing
from .plan import _number, section_index

_ACTIONS = ("lunge", "jump", "spin", "hit")


def _window(plan, action, beat):
    # 計画器は実際の動作生成と同じ準備時間を使い、候補の旋回や跳躍を元の計画に加えません。
    start, stop, _ = _timing({"score": plan["score"]}, beat, action, "r")
    if action == "lunge":
        landing = round(beat - 0.23, 5)
        phrase = plan["phrases"][section_index(plan, landing - 1e-7)]
        if landing - phrase["start"] < 0.29:
            return None
    return start, stop


def _emphasis(action, mark):
    if mark is None:
        return 0.0
    kind = mark["kind"]
    lower = kind in ("kick", "drum", "bass")
    upper = kind in ("melody", "vocal")
    fit = (action == "lunge" and lower) or (action in ("jump", "spin", "hit") and upper)
    return (1.0 if fit else 0.7) * mark["strength"]


def _select(plan, start, end, actions, occupied, lead):
    score = plan["score"]
    times = score["times"]
    ticks = {t / 2: [] for t in range(2 * start + 1, 2 * end)}
    for mark in score.get("accents", ()):
        if start < mark["beat"] < end:
            ticks.setdefault(mark["beat"], []).append(mark)
    beats = sorted(ticks)
    spacing = (times[end] - times[start]) / len(actions)
    # 処理は各候補の回復が終わる時刻までに得られた最良の組合せを記憶します。
    # 次の段では、その動作を準備し始める前に終わる組合せを二分探索します。
    ends, best = [start], [(0.0, None)]
    for i, action in enumerate(actions):
        target = times[start] + (i + 0.5) * spacing
        choices = []
        for beat in beats:
            interval = _window(plan, action, beat)
            if interval is None:
                continue
            a, b = interval
            if a < start or b > end or any(a < y and x < b for x, y in occupied):
                continue
            j = bisect_right(ends, a) - 1
            if j < 0:
                continue
            mark = max((_emphasis(action, m) for m in ticks[beat]), default=0.0)
            penalty = abs(_seconds(times, beat) - target) / spacing
            value = best[j][0] + mark + (0.075 if beat % 1 == 0 else 0.0) - 1.52 * penalty
            side = lead if (i + int(actions[0] == "lunge")) % 2 == 0 else ("r" if lead == "l" else "l")
            item = {"action": action, "beat": beat, "side": side}
            choices.append((b, value, (item, best[j][1])))
        if not choices:
            raise ValueError(
                f"計画器は {start}〜{end} 拍で {i + 1} 番目の {action} の準備と回復の時間を確保できません。"
                "担当者は actions の数を減らすか、区間を延ばすか、cues で時刻を指定してください。"
            )
        ends, best = [], []
        for b, value, chain in sorted(choices, key=lambda x: x[0]):
            if not best or value > best[-1][0]:
                ends.append(b)
                best.append((value, chain))
    result = []
    chain = best[-1][1]
    while chain:
        cue, chain = chain
        result.append(cue)
    return result[::-1]


def _sung_reprise(plan, intent):
    """計画器は二つのサビで同じ位置に付いた歌の合図を見つけ、二度目の返答だけを変えます。"""
    score = plan["score"]
    if (
        score["meter"] != 4
        or plan["stage_radius"] < 1.25
        or any(set(h) - {"beat", "l_fingers", "r_fingers", "gaze_settle"} for h in intent.get("cues", ()))
        or intent.get("sections")
        or "footwork" in intent
        or intent.get("direction", {}).get("space", 0.82) < 0.6
    ):
        return []
    times = score["times"]
    marks = sorted(
        (c["beat"], c["kind"])
        for c in score.get("accents", ())
        if c["kind"] in ("vocal", "melody") and c["strength"] >= 0.8
    )
    if len(marks) < 4:
        return []
    previous = []
    for role, rows in groupby(plan["phrases"], key=lambda p: p["role"]):
        if role != "chorus":
            continue
        section = list(rows)
        first, last = section[0], section[-1]
        start, end = first["start"], last["end"]
        if end - start < 16 or first["energy"] < 0.75 or first["style"] == "lyrical":
            continue
        # 担当者が歌の強調箇所を密に付けた場合、二つだけを選ぶ根拠がないので手動の指定に任せます。
        pair = [(beat, k) for beat, k in marks if start <= beat < start + 16]
        if len(pair) != 2:
            continue
        (a, left), (b, right) = pair
        if a - start < 4 or b - a < 3 or b > start + 15:
            continue
        try:
            up, down = _window(plan, "jump", a)
            turn, settle = _window(plan, "spin", b)
        except ValueError:
            # 拍に対して速すぎる跳躍や遅すぎる旋回は元のステップに任せます。
            continue
        if (
            up < start + 2
            or settle > end
            or _seconds(times, turn) - _seconds(times, down) < 0.68
            or not 0.40 <= times[int(a) + 1] - times[int(a)] <= 0.86
        ):
            continue
        lead = first["lead"]
        for origin, t, u, kinds, side in previous:
            if (left, right) != kinds or max(abs(a - start - t + origin), abs(b - start - u + origin)) > 0.125:
                continue
            return [
                dict(beat=t, action="jump", side=side),
                dict(beat=u, action="hit", side="l" if side == "r" else "r"),
                dict(beat=a, action="jump", side=side),
                dict(beat=b, action="spin", side=side),
            ]
        previous.append((start, a, b, (left, right), lead))
    return []


def schedule(plan, intent, manual):
    """担当者は区間の名前または役割ごとに、実行したい動作を順番に渡します。"""
    settings = intent.get("sections", {})
    groups = {k: v["actions"] for k, v in settings.items() if "actions" in v}
    if not groups:
        return _sung_reprise(plan, intent)
    for key, items in groups.items():
        if not isinstance(items, list) or any(a not in _ACTIONS for a in items):
            raise ValueError(
                f"担当者は {key} の actions に {list(_ACTIONS)} から選んだ動作を並べてください。"
            )
    phrases = plan["phrases"]
    n = len(plan["score"]["times"]) - 1
    occupied = []
    for cue in manual:
        beat = _number(cue.get("beat"), 0.0, n, "cue.beat")
        if cue["action"] in _ACTIONS:
            window = _window(plan, cue["action"], beat)
            if window is not None:
                occupied.append(window)

    def key(p):
        return p["name"] if p["name"] in groups else p["role"] if p["role"] in groups else None

    cues = []
    seen = set()
    for name, run in groupby(phrases, key):
        if name is None:
            continue
        section = list(run)
        actions = groups[name]
        seen.add(name)
        if actions:
            cues.extend(
                _select(plan, section[0]["start"], section[-1]["end"], actions, occupied, section[0]["lead"])
            )
    if not seen and any(groups.values()):
        raise ValueError(
            "計画器は actions を置く区間を見つけられません。担当者は score の name と role を確認してください。"
        )
    return cues
