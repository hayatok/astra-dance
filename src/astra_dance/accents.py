"""処理は見せ場の到達拍から逆算し、準備、主動作と着地後の回復に時間を割り当てます。"""

from __future__ import annotations

from bisect import bisect_right
from math import hypot

from .plan import _number, section_index


def _seconds(times, beat):
    i = max(0, min(int(beat), len(times) - 2))
    return times[i] + (beat - i) * (times[i + 1] - times[i])


def _offset(times, beat, seconds):
    """処理はテンポの変化をまたいでも、実時間で指定した距離だけ時刻をずらします。"""
    target = _seconds(times, beat) + seconds
    k = min(max(0, bisect_right(times, target) - 1), len(times) - 2)
    return round(k + (target - times[k]) / (times[k + 1] - times[k]), 5)


def _timing(plan, beat, action, side):
    """処理は踏み替えを空ける期間と、手と体幹が通る順序を返します。"""
    times = plan["score"]["times"]
    if action == "spin":
        start = _offset(times, beat, -1.24)
        duration = beat - start
        prep = min(1.5, max(0.56, start - _offset(times, start, -0.45)))
        recover = min(1.5, max(0.55, _offset(times, beat, 0.43) - beat))
        if not 0.9 <= duration <= 6.0:
            raise ValueError(
                f"担当者は {beat} 拍の旋回に 1.24 秒が 0.9 拍から 6 拍に収まる区間を指定してください。"
            )
        plan.setdefault("spins", []).append(
            {
                "beat": start,
                "side": side,
                "duration": duration,
                "prepare": prep,
                "recover": recover,
                "direction": 1 if side == "l" else -1,
                "height": 0.188,
                "pitch": 19,
                "roll": 12,
                "spot": 0.82,
            }
        )
        # 踊り手は旋回側の肘を引き、反対の手で胸の前に斜めの線を作ります。
        folded = ([-0.31, 0.47, -0.14, 0.64, -25, -6, 0.12], [-0.231, 0.362, 0.065, 0.41, -38, -10, 0.13])
        return (
            start - prep,
            beat + recover,
            [
                (start - 0.86 * prep, "load", ("wing", "center"), 0.0),
                (start + 0.22 * duration, "gather", folded, 0.86),
                (beat - 0.33 * duration, "gather", folded, 0.0),
                (beat, "line", None, 0.96),
            ],
        )
    if action == "jump":
        # 跳躍の頂点は実時間で離地から着地までの中央です。身体が沈む時刻も一緒に空けます。
        start = _offset(times, beat, -0.148)
        land = _offset(times, beat, 0.148)
        air = round(land - start, 5)
        prep = min(1.55, max(0.28, start - _offset(times, start, -0.38)))
        recover = min(1.55, max(0.28, _offset(times, land, 0.43) - land))
        if not 0.16 <= air <= 0.88:
            raise ValueError(
                f"担当者は {beat} 拍の跳躍に 0.296 秒が 0.16 拍から 0.88 拍に収まる区間を指定してください。"
            )
        plan.setdefault("jumps", []).append(
            {
                "beat": land,
                "air": air,
                "prepare": prep,
                "recover": recover,
                "trail": "r" if side == "l" else "l",
                "pitch": 17,
                "roll": 15,
                "tuck": 0.135,
                "release": 0.11,
                "delay": 0.10,
                "tuck_peak": 0.55,
            }
        )
        return (
            start - prep,
            land + recover,
            [
                (start - 0.79 * prep, "crouch", ("low", "back"), 0.0),
                (beat, "flight", ("high", "star"), 0.85),
                (land + 0.96 * recover, "groove", ("wing", "waist"), 0.0),
            ],
        )
    if action == "lunge":
        start = beat - 1.2
        return (
            start,
            beat + 0.76,
            [
                (start + 0.18, "close", ("guard", "center"), 0.0),
                (beat, "sink", ("wing", "guard"), 0.85),
                (beat + 0.71, "carry", ("low", "heart"), 0.0),
            ],
        )
    return (
        beat - 0.79,
        beat + 0.39,
        [(beat - 0.62, "load", ("fold", "pocket"), 0.0), (beat, "line", None, 1.0)],
    )


def _feet(plan, start, stop, beat, action, side, previous):
    steps = plan.setdefault("footprints", [])
    steps[:] = [s for s in steps if s["beat"] <= start or s["beat"] - s["air"] >= stop]
    # 準備のために書き換えるのは自動計画の足跡だけです。後続の足跡は元の位置に残ります。
    times = plan["score"]["times"]
    if action == "spin":
        # 演者が回り終えた直後に軸足を上げる場合、反対の足へ体重を移す時間を確保します。
        first = next((q for q in steps if q["beat"] > stop), None)
        if first and first["side"] == side and _seconds(times, first["beat"] - first["air"]) - _seconds(times, stop) < 0.10:
            first["transfer"] = 0.70
    cursor = max((s["beat"] for s in steps if s["beat"] <= start), default=previous)
    cursor = max(cursor, previous)
    for foot, sign in () if action == "lunge" else (("l", 1), ("r", -1)):
        last = next((s for s in reversed(steps) if s["side"] == foot and s["beat"] <= start), None)
        if last is None:
            continue
        if last["beat"] <= previous or start - last["beat"] > 3.5:
            # 長く足を置いたままのときは、離れた小節の足跡を変えずに手前で一歩だけ寄せます。
            at = min(round(start - 0.04, 5), _offset(times, cursor, 0.64))
            if _seconds(times, at) - _seconds(times, cursor) < 0.41 or at >= len(times) - 1:
                continue
            earliest = plan["phrases"][section_index(plan, at - 1.0e-7)]["start"]
            air = round(min(2.2, at - earliest, at - _offset(times, at, -0.30)), 5)
            if air < 0.24:
                continue
            last = {"beat": at, "side": foot, "air": air, "lift": 0.074, "transfer": 0.5, "pitch": 5.0}
            steps.append(last)
            cursor = at
        last.update(x=sign * 0.159, front=-0.034 if side != foot else 0.035, yaw=sign * 8.0)
    if action == "lunge":
        sign = 1 if side == "l" else -1
        land = round(beat - 0.23, 5)
        boundary = plan["phrases"][section_index(plan, land - 1e-7)]["start"]
        air = min(0.64, land - boundary)
        if air < 0.29:
            raise ValueError(f"担当者は {beat} 拍の踏み込みをフレーズの冒頭から 0.6 拍以上離してください。")
        width = min(0.55, plan["stage_radius"] - 0.05)
        steps.append(
            {
                "beat": land,
                "side": side,
                "air": round(air, 5),
                "x": sign * width,
                "front": 0.13,
                "lift": 0.093,
                "pitch": 7.0,
                "yaw": sign * 22.0,
                "transfer": 0.43,
            }
        )
    steps.sort(key=lambda x: x["beat"])


def place(plan, intent, blocks, designs):
    from .arrivals import schedule

    total = len(plan["score"]["times"]) - 1
    requested = [cue for cue in intent.get("cues", []) if "action" in cue]
    reserved = []
    hand_beats = {row[0] for row in blocks}
    for cue in intent.get("cues", []):
        if "action" not in cue:
            t = _number(cue.get("beat"), 0.0, total, "cue.beat")
            # 既にある着点の指や視線だけを指定した場合、計画器は足の運びや胸の順序を保ちます。
            if t in hand_beats and set(cue) <= {"beat", "l_fingers", "r_fingers", "gaze_settle"}:
                continue
            reserved.append((t, t + _number(cue.get("hold", 0.4), 0.0, total, "cue.hold")))
    automatic = schedule(plan, intent, requested)
    if automatic:
        plan["auto_cues"] = automatic
        requested.extend(automatic)
    if not requested:
        return blocks, reserved
    for cue in requested:
        _number(cue.get("beat"), 0.0, total, "cue.beat")
    previous = 0.0
    movement = False
    placed = []
    for cue in sorted(requested, key=lambda c: c["beat"]):
        beat, action = cue["beat"], cue["action"]
        phrase = plan["phrases"][section_index(plan, beat)]
        side = cue.get("side", phrase["lead"])
        if action not in ("jump", "spin", "lunge", "hit") or side not in ("l", "r"):
            raise ValueError(
                "担当者は action に jump、spin、lunge、hit の一つを、side に l または r を指定してください。"
            )
        d = designs[phrase["start"]]
        start, stop, rows = _timing(plan, beat, action, side)
        reserved.append((start, stop))
        if start < previous - 1.0e-6 or stop > total + 1.0e-6:
            raise ValueError(
                f"{beat} 拍の {action} には {start:.2f} 拍から {stop:.2f} 拍までが必要です。"
                "担当者は曲の境界と前後の見せ場から離してください。"
            )
        if action != "hit":
            if "footwork" in intent or any(
                {"footwork", "travel", "yaw"}.intersection(s) for s in intent.get("sections", {}).values()
            ):
                raise ValueError(
                    "担当者は跳躍、旋回、踏み込みの自動準備を使うときに、足運び、移動と足先の向きの指定を外してください。"
                )
            _feet(plan, start, stop, beat, action, side, previous)
            movement = True
        previous = stop
        first, last = rows[0][0], rows[-1][0]
        if placed and first - placed[-1][0] < 0.36:
            raise ValueError(f"担当者は {beat} 拍の見せ場の前に、手を戻すための時間を確保してください。")
        blocks = [q for q in blocks if q[0] < first - 0.41 or q[0] > last + 0.52]
        # 軽い止めを残すと次の動作を準備する時間が足りない場合、処理は手を引く動作へ直接つなぎます。
        # 担当者が別途指定した合図は、この自動計画の整理後に適用します。
        previous_key = next((q for q in reversed(blocks) if q[0] < first), None)
        if previous_key and 0 < previous_key[5] < 0.68:
            at, _, _, _, _, strength, design, _ = previous_key
            times = plan["score"]["times"]
            span = (0.21 + 0.49 * design.contrast) * strength * design.hold
            held_until = at + min(span, 0.48 * (first - at))
            if _seconds(times, first) - _seconds(times, held_until) < 0.28:
                blocks.remove(previous_key)
        for at, state, pair, hold in rows:
            placed.append(
                (round(at, 5) if at != beat else beat, phrase, state, pair or d.hook, side, hold, d, action)
            )
    if movement:
        for p in plan["phrases"]:
            if p["footwork"] == "diagonal" and not any(
                p["start"] < s["beat"] <= p["end"] for s in plan.get("footprints", [])
            ):
                p["footwork"] = "sway"
    return sorted(blocks + placed, key=lambda q: q[0]), reserved


def articulate_steps(plan, original_steps, reserved):
    """計画器は一歩の距離、着地までの時間と前後の合図から靴を傾ける方向と時刻を決めます。"""
    steps = plan["footprints"]
    automatic = {id(step) for step in original_steps}
    times = plan["score"]["times"]
    cuts = [(_offset(times, a, -0.22), _offset(times, b, 0.22)) for a, b in reserved]
    for hand in plan["hands"]:
        if hand.get("motif") in {"theme", "end", "call", "cue"}:
            a = hand["beat"]
            cuts.append((_offset(times, a, -0.16), _offset(times, a + hand.get("hold", 0.0), 0.14)))
    cuts.sort()
    starts = [p["start"] for p in plan["phrases"]]
    first = 0
    current = {}
    free = 0.0
    for i, step in enumerate(steps):
        side = step["side"]
        x, y = step["x"], step["front"]
        prior = current.get(side)
        current[side] = x, y
        if prior is None or id(step) not in automatic or "roll" in step or "rock" in step:
            continue
        b = step["beat"]
        a = b - step["air"]
        phrase = plan["phrases"][max(0, bisect_right(starts, b - 1.0e-6) - 1)]
        energy = phrase["energy"]
        if phrase["role"] == "outro" or energy < 0.25 or _seconds(times, b) - _seconds(times, a) < 0.345:
            continue
        dx, dy = x - prior[0], y - prior[1]
        distance = hypot(dx, dy)
        high = step.get("pitch", 0.0) >= 12.0
        if distance < 0.17 and not high and step.get("swing", (0.0, 0.0))[1] < 0.08:
            continue
        # 踊り手は踵を持ち上げる前と靴底を戻した後に、短く両足を床に置きます。
        weight = min(1.0, distance / 0.5)
        before = round(a - _offset(times, a, -0.182 - 0.040 * weight), 5)
        after = round(_offset(times, b, 0.158) - b, 5)
        if not (0.12 <= before <= 1.0 and 0.12 <= after <= 1.0):
            continue
        previous = steps[i - 1]["beat"]
        nxt = steps[i + 1]["beat"] - steps[i + 1]["air"] if i + 1 < len(steps) else len(times) - 1
        if a - before < max(free, _offset(times, previous, 0.043), phrase["start"]):
            continue
        if b + after > min(_offset(times, nxt, -0.045), phrase["end"]):
            continue
        while first < len(cuts) and cuts[first][1] <= a - before:
            first += 1
        if first < len(cuts) and b + after > cuts[first][0]:
            continue
        # 見せ場で前へ置いた脚をそのまま引くとき、踵を上げながら膝も持ち上げると袖や裾に近づきます。
        # 踊り手は着地点と着地時刻を変えず、足を早めに後ろへ引きます。
        last = steps[i - 1]
        if (
            id(last) not in automatic
            and last["side"] == side
            and dy < -0.18
            and abs(dx) < abs(dy)
            and not high
            and not any(step.get("swing", ()))
        ):
            step.update(lift=min(step["lift"], 0.064), pitch=min(step.get("pitch", 0.0), 3.0), swing=[0.0, -0.04])
            continue
        # 足先を伸ばす遊脚には既に角度が付くため、処理は離地角を小さく抑えます。
        depart = min(16.0 if high else 20.0, 10.0 + 6.0 * weight + 4.0 * energy)
        heel_first = dy > 0.14 and dy > 0.55 * abs(dx) and not high
        arrive = -5.0 - 3.0 * weight if heel_first else 6.0 + 4.0 * energy
        step.update(roll=[round(depart, 2), round(arrive, 2)], rock=[before, after])
        free = _offset(times, b + after, 0.04)
