"""計画器は隣り合う腕の形と曲の速さから、手、胸と視線を動かす順序を選びます。"""

import math
from bisect import bisect_left, bisect_right
from .accents import _offset, _seconds
from .plan import gesture


def open_sweep(hands):
    """演者は沈み込みから戻るときに片腕を前へ伸ばし、反対の手を胸に寄せます。"""
    for low, rise in zip(hands, hands[1:]):
        if low.get("motif") != "sweep" or rise.get("motif") != "sweep":
            continue
        for reach, fold in (("r", "l"), ("l", "r")):
            if (low[reach], low[fold], rise[reach], rise[fold]) != ("scoop", "back", "waist", "elbow"):
                continue
            low[reach] = [0.058, 0.895, -0.235, 0.57, -44, -7, 0.105]
            low[reach + "_arc"] = [0.246, 0.015, -0.092]
            low[fold] = [0.633, 0.065, -0.67, 0.218, -7, -4, 0.16]
            low[fold + "_arc"] = [0.09, 0.22, 0.21]
            rise[fold] = "heart"
            rise[reach] = [0.723, 0.37, -0.21, 0.32, -26, -5, 0.075]
            rise[reach + "_line"], rise[fold + "_line"] = 0.84, 0.62
            rise[reach + "_fingers"], rise[fold + "_fingers"] = "soft", "open"


def prepare_drop(plan, reserved):
    """演者は手を高く見せたまま腰を先に動かして、次に深く沈む時間を取ります。"""
    times = plan["score"]["times"]
    pre_turn = {
        h["beat"] for h, following in zip(plan["hands"], plan["hands"][1:])
        if h.get("accent") and h["motif"] == "theme" and following["motif"] == "spin"
    }
    hands = [h["beat"] for h in plan["hands"] if h["beat"] in pre_turn or (h["motif"] == "signal" and h.get("accent"))]
    if not hands:
        return
    rows = plan["body"]
    earlier = []
    for index, (now, after) in enumerate(zip(rows, rows[1:])):
        if now.get("drop", 1) >= 0 or "turn" not in now or after.get("drop", 0) < 0.12:
            continue
        t, target = now["beat"], after["beat"]
        i = bisect_right(hands, t) - 1
        if i < 0 or (hands[i] not in pre_turn and t - hands[i] > 0.36):
            continue
        at = _offset(times, target, -0.31)
        if hands[i] in pre_turn:
            at = max(at, _offset(times, hands[i], 0.025))
        if at >= t or at <= hands[i] + 0.05 or any(hands[i] <= b and target >= a for a, b in reserved):
            continue
        if not index or rows[index - 1]["beat"] >= at:
            continue
        fields = ("drop", "shift", "pelvis", "bank", "push", "pulse")
        earlier.append({"beat": at, **{k: now.pop(k) for k in fields if k in now}})
    if earlier:
        plan["body"] = sorted(rows + earlier, key=lambda row: row["beat"])


def receive_jump(points, times, apex, energy):
    """計画器は自動跳躍の頂点から逆算し、踏み切りと着地の前後で腰と胸の動きに時間差をつけます。"""
    def put(seconds, **values):
        t = _offset(times, apex, seconds)
        points.setdefault(t, {"beat": t}).update({key: round(v, 5) for key, v in values.items()})

    # 生成器が別に計算する鉛直方向の弾道と膝の屈曲に、上体を折る動作を重ねます。
    effort = 0.72 + 0.28 * energy
    put(-0.311, drop=0.144 * effort, push=-0.042 * effort, pulse=0.04)
    put(-0.272, hinge=24.0 * effort, pitch=3.0, rib_front=3.0)
    put(0.296, drop=0.063 * effort, push=-0.035 * effort, pulse=0.13)
    put(0.322, hinge=17.0 * effort, pitch=2.4, rib_front=1.6)


def vary_knees(plan, raised, reserved):
    """踊り手は高い膝を三度繰り返す間で、腕をつなぐ一歩だけを軸足に引き寄せます。"""
    if plan["score"]["meter"] != 4 or len(raised) < 3:
        return
    keys = sorted(h["beat"] for h in plan["hands"] if h.get("accent"))
    auto = {id(s) for s in raised}
    high = []
    last = {}
    for s in plan.get("footprints", ()):
        side = s["side"]
        if id(s) in auto:
            t = s["beat"] - 0.5 * s["air"]
            idx = bisect_left(keys, t - 0.30)
            accent = idx < len(keys) and keys[idx] < t + 0.30
            other = "r" if side == "l" else "l"
            closing = 0
            if side in last and other in last:
                closing = abs(last[side] - last[other]) - abs(s["x"] - last[other])
            high.append((s, accent, closing))
        last[side] = s["x"]

    for first, middle, end in zip(high, high[1:], high[2:]):
        if not (first[1] and not middle[1] and end[1]) or middle[2] < 0.30:
            continue
        a, b, c = first[0], middle[0], end[0]
        if not a["side"] == b["side"] == c["side"]:
            continue
        if max(abs(y["beat"] - x["beat"] - 4) for x, y in ((a, b), (b, c))) > 0.16:
            continue
        if any(b["beat"] - b["air"] <= stop and b["beat"] >= start for start, stop in reserved):
            continue
        b.update(lift=0.108, swing=[-0.025 if b["side"] == "l" else 0.025, 0.018], pitch=7.0)


def return_travel(plan, designs, reserved):
    """踊り手は足で主題を示して腕で応える再演で、一度反対側に体重を預けてから舞台を横切ります。"""
    times = plan["score"]["times"]
    if plan["stage_radius"] < 1.25 or plan["score"]["meter"] != 4:
        return {}
    steps = [s["beat"] for s in plan.get("footprints", ())]
    repeated = {}
    offsets = {}

    def ease(t):
        t = min(1.0, max(0.0, t))
        return t * t * (3 - 2 * t)

    for p in plan["phrases"]:
        start, end = p["start"], p["end"]
        if p["motif"] != "drive/answer" or end - start != 8:
            continue
        lead = p["lead"]
        repeated[lead] = repeated.get(lead, 0) + 1
        release = end + 2.4
        if repeated[lead] % 2 or release > len(times) - 1 or times[end] - times[start] < 4.4:
            continue
        if any(a <= release and b >= start for a, b in reserved):
            continue
        size = designs[start].space * (1 if lead == "l" else -1)
        # 処理は足跡に対する変位だけを提案します。脚の長さと舞台の境界による制限はその後で適用します。
        for beat in steps[bisect_right(steps, start) : bisect_right(steps, release)]:
            u = (beat - start) / 8
            prepare = ease((u - 0.175) / 0.08) * (1 - ease((u - 0.26) / 0.33))
            travel = ease((u - 0.54) / 0.225) * (1 - ease((u - 0.945) / 0.35))
            offsets[beat] = size * (0.088 * prepare - 0.228 * travel)
    return offsets


def carry_into_steps(blocks, times, reserved):
    """踊り手は大きく上げた腕を一度耳の外へ引き、反対の腕と入れ替えてから次の形を見せます。"""

    for i in range(1, len(blocks) - 3):
        at, phrase, state, pair, side, strength, d, kind = blocks[i]
        if kind != "drive" or state != "groove" or strength < 0.68 or d.space < 0.42:
            continue
        prev = blocks[i - 1]
        if prev[7] not in ("signal", "sweep", "echo", "answer") or not prev[5]:
            continue
        if max(gesture(v)[2] for v in prev[3]) < 0.38:
            continue
        following, arrival, finish = blocks[i + 1 : i + 4]
        if (
            following[2:5] != (state, pair, side)
            or following[5]
            or arrival[2] != "push"
            or finish[7] != "drive"
        ):
            continue
        end = arrival[0]
        if (
            _seconds(times, at) - _seconds(times, prev[0]) < 0.52
            or _seconds(times, end) - _seconds(times, at) < 1.14
        ):
            continue
        if any(prev[0] <= stop and end >= start for start, stop in reserved):
            continue
        middle = round(at + 0.565 * (end - at), 5)
        near = [0.354, 0.344, 0.195, 0.573, -17, -9, 0.14]
        wide = [round(0.69 + 0.18 * d.space, 4), 0.226, -0.215, 0.24, -25, -13, 0.08]
        lower = [0.411, 0.48, -0.219, 0.475, -39, -9, 0.1]
        blocks[i] = (at, phrase, "draw", (near, wide), side, strength, d, kind)
        blocks[i + 1] = (middle, phrase, "exchange", (lower, "heart"), side, 0, d, kind)


def exchange(points, hand, state, side, design, gap, advance, seconds):
    sign = 1 if side == "r" else -1
    other = "l" if side == "r" else "r"
    t = hand["beat"]
    power = sign * (0.58 + 0.42 * design.space)

    def pose(at, **values):
        key = round(at, 5)
        points.setdefault(key, {"beat": key}).update({k: round(v, 5) for k, v in values.items()})

    # 演者は視線を先に向け、胸を開いてから、左右の肘を別々の時刻に引きます。
    if state == "draw":
        hand.update(hold=round(min(gap * 0.38, 0.21 / seconds), 5), settle=0.45)
        hand.update(
            {
                side + "_line": 0.52,
                other + "_line": 0.94,
                side + "_arc": [0.086, 0.038, -0.045],
                other + "_arc": [0.105, 0.055, 0.075],
                other + "_delay": round(min(gap * 0.12, 0.042 / seconds), 5),
                side + "_fingers": "soft",
                other + "_fingers": "open",
            }
        )
        pose(t - advance, pelvis=1.5 * power, bank=-power)
        pose(
            t - 0.49 * advance,
            turn=5 * power,
            lean=7 * power,
            rib_side=3 * power,
            hinge=3.75,
            **{side + "_shrug": 2.0, other + "_shrug": -3.0},
        )
        pose(t - 0.68 * advance, gaze=24 * power, nod=-2.0, roll=-1.5 * power)
        pose(
            t + min(0.39 * gap, 0.31 / seconds),
            turn=11 * power,
            lean=9 * power,
            rib_side=5 * power,
            hinge=5.0,
            pelvis=4 * power,
            bank=-2 * power,
            gaze=25 * power,
            roll=-0.7 * power,
            nod=-1.8,
            **{side + "_shrug": 0.0, other + "_shrug": -2.0},
        )
    else:
        hand.update(
            {
                side + "_line": 0.69,
                other + "_line": 0.53,
                side + "_arc": [0.098, 0.026, 0.035],
                other + "_arc": [0.0, 0.022, 0.035],
                other + "_delay": round(min(gap * 0.2, 0.105 / seconds), 5),
                side + "_fingers": "open",
                other + "_fingers": "soft",
                "flow": 0.86,
            }
        )
        pose(t - 0.47 * advance, pelvis=-2 * power, bank=-0.3 * power)
        pose(
            t + 0.21 * advance,
            turn=-7 * power,
            lean=0.0,
            rib_side=0.4 * power,
            hinge=8.0,
            pitch=2.0,
            **{side + "_shrug": -3.0, other + "_shrug": -1.0},
        )
        pose(t - 0.63 * advance, gaze=-13 * power, nod=5.0, roll=-power)


def reply_time(previous, times, t, state, pair, side, strength, phrase, kind, gap):
    """演者は両腕をそろえて止め、片側の肩が動きを受け渡すときには反対の手を遅らせます。"""

    if not previous:
        return 0.0
    other = "r" if side == "l" else "l"
    prev = previous["beat"]
    start = prev + previous.get(other + "_delay", 0.0) + previous.get("hold", 0.0)
    movement = _seconds(times, t) - _seconds(times, start)
    following = _seconds(times, t + gap) - _seconds(times, t)

    def distance(key, target):
        return math.dist(gesture(previous[key])[:3], gesture(target)[:3])

    main, reply = distance(side, pair[0]), distance(other, pair[1])
    if (
        (state == "groove" and strength >= 0.68)
        or kind in ("spin", "jump", "hit", "lunge", "switch", "call", "signal", "rise")
        or state in ("finish", "draw", "exchange")
    ):
        offset = 0.054
    elif state in ("snap", "line") and strength >= 0.68:
        offset = 0.0
    elif state in ("close", "load", "sink", "groove") and movement > 0.42 and reply + 0.13 < main:
        offset = -min(0.087, (movement - 0.32) * 0.36, 0.045 + 0.075 * (main - reply))
    elif state in ("carry", "float", "push", "present") and movement > 0.34:
        offset = min(0.138, (0.060 + 0.074 * min(reply, 1.0)) * (1.24 - 0.42 * phrase["sharpness"]))
        offset = min(offset, movement * 0.24, following * 0.17)
    else:
        offset = min(0.065, 0.012 + 0.057 * min(reply, 1.0))
    return max(-min(0.3, 0.16 * (t - prev)), min(0.4, 0.18 * gap, _offset(times, t, offset) - t))


def chest_returns(blocks, times, reserved):
    """演者は同じすくい上げを返すとき、二度に一度は腰を先に沈め、胸を少し残します。"""
    result = {}
    repeated = 0
    for first, current, last in zip(blocks, blocks[1:], blocks[2:]):
        if (first[7], current[7], last[7]) != ("answer", "answer", "answer"):
            continue
        if (
            (first[2], current[2], last[2]) != ("carry", "sink", "snap")
            or current[5] >= 0.68
            or last[5] < 0.68
        ):
            continue
        start, at, end = first[0], current[0], last[0]
        before = _seconds(times, at) - _seconds(times, start)
        after = _seconds(times, end) - _seconds(times, at)
        if before < 0.40 or after < 0.50 or any(start <= b and end >= a for a, b in reserved):
            continue
        repeated += 1
        if repeated % 2 == 0:
            result[at] = min(0.135, before * 0.24, after * 0.22)
    return result


def connect_accents(plan, hands, protected):
    """処理は連続する合図の間で自動の決め姿勢が重複したとき、次の手を準備する形に変えます。"""
    times = plan["score"]["times"]
    body = plan["body"]
    indices = {row["beat"]: i for i, row in enumerate(body)}
    for a, b, c, d in zip(hands, hands[1:], hands[2:], hands[3:]):
        t = c["beat"]
        if (
            t in protected
            or c["motif"] not in ("answer", "sweep")
            or d["motif"] not in ("theme", "echo", "hit", "cue")
        ):
            continue
        if not all(k.get("accent") for k in (a, b, c, d)) or not (a["motif"] == "cue" or b["motif"] == "cue"):
            continue
        gaps = [_seconds(times, y["beat"]) - _seconds(times, x["beat"]) for x, y in ((a, b), (b, c), (c, d))]
        if min(gaps) < 0.45 or max(gaps) > 0.95:
            continue
        side = max("lr", key=lambda s: gesture(c[s])[2])
        other = "r" if side == "l" else "l"
        if (
            gesture(c[side])[2] < 0.4
            or gesture(b[side])[2] > 0.23
            or gesture(d[other])[2] < 0.37
            or math.dist(gesture(a[side])[:3], gesture(c[side])[:3]) > 0.20
        ):
            continue
        j = indices.get(t)
        if j is None or j < 2 or j + 1 >= len(body):
            continue
        hips, chest, head, release = body[j - 2 : j + 2]
        if not (
            "drop" in hips
            and "turn" in chest
            and "gaze" in head
            and "turn" in release
            and "drop" in release
            and b["beat"] < hips["beat"]
            and release["beat"] < d["beat"]
        ):
            continue
        # 前後の合図に使う手と着点は変えません。反対の手を顔の横まで先に準備します。
        sign = 1 if side == "r" else -1
        gap = d["beat"] - t
        c.update(
            {
                side: [0.873, 0.286, -0.265, 0.275, -43, -8, 0.07],
                other: [0.55, 0.31, 0.025, 0.50, -19, -15, 0.15],
                side + "_line": 0.91,
                other + "_line": 0.48,
                side + "_fingers": "open",
                other + "_fingers": "soft",
                side + "_arc": [0.026, 0.046, -0.083],
                other + "_arc": [0.133, 0.018, 0.01],
                other + "_delay": round(min(0.15 * gap, 0.32, _offset(times, t, 0.099) - t), 5),
                "hold": round(min(0.25 * gap, _offset(times, t, 0.129) - t), 5),
                "settle": 0.37,
                "accent": False,
            }
        )
        hips.update(pelvis=-2 * sign, bank=1.1 * sign, drop=0.008, shift=-0.04 * sign, push=0.009)
        chest.update(
            turn=-6 * sign,
            rib_side=-2 * sign,
            rib_front=0.8,
            hinge=2.0,
            pitch=1.0,
            lean=-5 * sign,
            accent=0.52,
            **{side + "_shrug": -2.0, other + "_shrug": 1.0},
        )
        head.update(beat=round(t - 0.93 * (t - hips["beat"]), 5), gaze=13 * sign, roll=-sign, nod=1.0)
        release.update(
            pelvis=0.8 * sign,
            bank=sign,
            drop=0.002,
            shift=-0.038 * sign,
            push=0.005,
            turn=3 * sign,
            rib_side=-3 * sign,
            rib_front=0.1,
            hinge=0.6,
            pitch=0.8,
            lean=-5.5 * sign,
            gaze=23 * sign,
            roll=-2 * sign,
            nod=-1.7,
            accent=0.5,
            **{side + "_shrug": -2.1, other + "_shrug": 1.6},
        )
    body.sort(key=lambda row: row["beat"])
