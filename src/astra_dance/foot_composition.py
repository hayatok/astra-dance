"""展開処理は短い足運びを舞台上の着地点に変換し、次の動作に必要な両足の位置を復元します。"""

from __future__ import annotations

from itertools import pairwise
from math import ceil, dist, hypot

from .accents import _offset, _seconds
from .plan import section_index
from .rock import changing_support


def _other(side):
    return "r" if side == "l" else "l"


def _window(plan, clock, first, last, locked, note):
    """処理は指定した着地列の前後にある、踏み替えを変更できない区間を残します。"""
    left, right = clock.start, clock.end
    steps = plan.get("footprints", [])
    busy = changing_support(plan)
    barriers = [(a, b) for _, a, b in busy[len(steps) :]]
    # 旋回処理は直前の二歩または初期位置から両足の支点間隔を決めます。
    for turn in plan.get("spins", []):
        if "pivot_span" in turn:
            pair = [a for _, a, b in busy[: len(steps)] if b < turn["beat"]][-2:]
            barriers.append((pair[0] if len(pair) == 2 else 0.0, turn["beat"]))
    for row in plan.get("heel_lifts", []):
        b = row["beat"]
        barriers.append((b - row.get("rise", 0.5), b + row.get("hold", 0.25) + row.get("fall", 0.5)))
    for row in plan.get("kneels", []):
        b = row["beat"]
        barriers.append((b - row.get("lower", 1), b + row.get("hold", 1) + row.get("rise", 1)))
    barriers.extend((b - 0.4, b + 0.4) for b in note.get("protected", []))
    # 支持の指定は手の再配置後にも有効です。処理は最短で 0.4 拍の踏み込みを 0.1 拍刻みで探します。
    for i in range(ceil((right - left) * 10) + 1):
        b = min(right, left + i * 0.1)
        if locked(b):
            barriers.append((b - 0.1, b + 0.1))
    for row, (_, a, b) in zip(steps, busy):
        if (
            "midpoint" in row
            or "apex" in row
            or any(row.get("roll", []))
            or row.get("lift", 0) > 0.27
            or abs(row.get("yaw", 0)) > 35
            or max(map(abs, row.get("swing", [0, 0]))) > 0.21
        ):
            barriers.append((a, b))

    def narrow(a, b):
        nonlocal left, right
        if b < first:
            left = max(left, b)
        elif a > last:
            right = min(right, a)
        else:
            raise ValueError(
                f"担当者は {a:g}～{b:g} 拍の合図、手付けの一歩、または支持脚を決めた動作を残し、"
                "steps を前後の別の場面に分けるか、場面の feet に keep を指定してください。"
            )

    for a, b in barriers:
        narrow(a, b)
    # 処理は編集境界をまたぐ一歩を、離地から着地まで元の位置と時刻で残します。
    for _, a, b in busy[: len(steps)]:
        if a < left < b or a < right <= b:
            narrow(a, b)
    return left, right


def _stance(plan, left, right, steps):
    """処理は足ごとに開始時と終了時の位置、つま先の向きを求めます。"""
    reset = [j["beat"] for j in plan.get("jumps", []) if any(j.get("travel", [])) or "landing" in j]
    reset += [s["beat"] for s in plan.get("spins", []) if s.get("mode") == "travel" or "pivot_span" in s]
    for phrase in plan["phrases"]:
        a, b = phrase["start"], phrase["end"]
        if a >= right:
            break
        if phrase["footwork"] in ("still", "sway") or any(a < r["beat"] <= b for r in steps):
            continue
        if b > left:
            raise ValueError(
                f"生成器は {a}～{b} 拍の着地をリグの寸法から決めます。担当者は元の計画で footprints を"
                "明示するか、phrasing に staged を指定して計画から作り直してください。"
            )
        reset.append(b)
    since = max((t for t in reset if t <= left), default=0)
    current = {} if since else {s: tuple(v) for s, v in plan.get("stance", {}).items()}
    for step in steps:
        if since < step["beat"] <= left:
            current[step["side"]] = (step["x"], step["front"], step.get("yaw", 0))
    if since and len(current) < 2:
        raise ValueError(
            f"担当者は {since:g} 拍の後で左右の足が一度ずつ着地してから steps を始めてください。"
        )
    home = current.copy()
    for step in steps:
        if left < step["beat"] < right:
            home[step["side"]] = (step["x"], step["front"], step.get("yaw", 0))
    # 初回の足幅は生成時にリグから決まります。処理は最初の目標だけを標準幅から求めます。
    for s, x in (("l", 0.17), ("r", -0.17)):
        current.setdefault(s, (x, 0.0, 0.0))
    return current, home


def _target(side, move, size, feet, home):
    sign = 1 if side == "l" else -1
    x, y, _ = feet[side]
    other_x, other_y, _ = feet[_other(side)]
    if move == "home":
        return home[side]
    if move == "open":
        return round(x + sign * 0.31 * size, 6), y, sign * 16
    if move == "collect":
        # 演者は支持脚のすぐ横へ遊脚を引き、前後差を少し残して両膝の重なりを避けます。
        width = min(sign * (x - other_x), 0.22 + 0.12 * (1 - size))
        return round(other_x + sign * width, 6), round(0.75 * other_y + 0.25 * y, 6), sign * 7
    delta = 0.28 if move == "forward" else -0.25
    return x, round(y + delta * size, 6), sign * 9


def _room(side, old, point, other):
    # 処理は離地から着地までの線分で支持脚に最も近づく点を調べます。
    x, y = old[0] - other[0], old[1] - other[1]
    dx, dy = point[0] - old[0], point[1] - old[1]
    u = min(1.0, max(0.0, -(x * dx + y * dy) / max(1e-12, dx * dx + dy * dy)))
    return (
        (point[0] - other[0]) * (1 if side == "l" else -1) > 0
        and hypot(x + u * dx, y + u * dy) >= 0.125
        and dist(point[:2], other[:2]) <= 1.12
    )


def _landing(plan, at, previous, side, move, old, target, spring):
    times = plan["score"]["times"]
    start = plan["phrases"][section_index(plan, at - 1e-7)]["start"]
    distance = dist(target[:2], old[:2])
    # 演者は短く引き寄せる歩より、外へ開く歩に長い時間を使います。
    opening = move == "open" or (move == "home" and (target[0] - old[0]) * (1 if side == "l" else -1) > 0)
    duration = min(0.49, (0.27 if opening else 0.22) + 0.30 * distance)
    earliest = max(start, _offset(times, previous, 0.065))
    air = round(min(at - earliest, 2.2, max(0.26, at - _offset(times, at, -duration))), 5)
    if air < 0.24 or _seconds(times, at) - _seconds(times, at - air) < max(0.18, distance / 2.1):
        raise ValueError(
            f"担当者は {at:g} 拍の着地までの時間を延ばすか、size を小さくしてください。"
            "担当者は戻りの一歩にも時間が残るように、最後の指示を早めるか、steps の歩数を減らしてください。"
        )
    lift = (0.063 if opening else 0.041) + 0.085 * distance
    return {
        "beat": at,
        "side": side,
        "x": target[0],
        "front": target[1],
        "yaw": target[2],
        "air": air,
        "lift": round(min(0.17, lift * spring), 5),
        "pitch": 7 if opening else 5,
        "transfer": 0.45,
    }


def place_steps(plan, scene, clock, pattern, locked, note):
    """処理は各カウントを着地拍に移し、必要な戻りを補ってから一度に計画へ反映します。"""
    rows = pattern["steps"]
    if any(y["at"] <= x["at"] for x, y in pairwise(rows)):
        raise ValueError("担当者は steps の at を重複のない昇順にしてください。")
    chosen = [(clock.time(r["at"]), r) for r in rows if clock.left < r["at"] < clock.right]
    if not chosen:
        return
    left, right = _window(plan, clock, chosen[0][0], chosen[-1][0], locked, note)
    old = plan.get("footprints", [])
    feet, home = _stance(plan, left, right, old)
    created, actions = [], []

    def land(at, side, move, size=1.0, auto=False):
        if side not in home:
            foot = "右足" if side == "r" else "左足"
            raise ValueError(
                f"処理は {right:g} 拍までに{foot}を戻す位置を確定できません。"
                "担当者は元の計画の stance で両足の初期位置を指定するか、左右が着地した後で steps を始めてください。"
            )
        point = _target(side, move, size, feet, home)
        if abs(point[2] - feet[side][2]) > 70:
            raise ValueError(
                f"担当者は {at:g} 拍の前後で足の向きを大きく変える一歩を元の計画の footprints で指定してください。"
            )
        if not _room(side, feet[side], point, feet[_other(side)]) or hypot(*point[:2]) > plan.get(
            "stage_radius", 1.6
        ):
            raise ValueError(
                f"担当者は {at:g} 拍で足の間隔を脚長の 0.125～1.12 倍に保ち、足が交差せず舞台に収まるように、"
                "size、opposite か home の順を調整してください。"
            )
        previous = created[-1]["beat"] if created else left
        step = _landing(plan, at, previous, side, move, feet[side], point, pattern.get("spring", 1.0))
        created.append(step)
        actions.append({"beat": at, "side": side, "move": move, "auto": auto})
        feet[side] = point

    lead = scene["side"]
    for at, row in chosen:
        land(at, _other(lead) if row.get("opposite") else lead, row["move"], row.get("size", 1.0))
    # 処理は動かした両足を一歩ずつ戻します。二歩の順は脚が交差しない順を優先します。
    start = created[-1]["beat"]
    restore = [s for s in home if feet[s] != home[s]]
    if len(restore) == 2:

        def unsafe(s):
            other = _other(s)
            return not (
                _room(s, feet[s], home[s], feet[other]) and _room(other, feet[other], home[other], home[s])
            )

        restore.sort(key=lambda s: (unsafe(s), s == created[-1]["side"]))
    for i, side in enumerate(restore, 1):
        land(round(start + (right - start) * i / (len(restore) + 1), 6), side, "home", auto=True)

    result = [s for s in old if s["beat"] <= left or s["beat"] >= right] + created
    for phrase in plan["phrases"]:
        a, b = phrase["start"], phrase["end"]
        if (
            left < b
            and a < right
            and phrase["footwork"] not in ("still", "sway")
            and not any(a < s["beat"] <= b for s in result)
        ):
            raise ValueError(
                f"担当者は元の自動ステップが入らないように {a}～{b} 拍にも着地を一つ指定してください。"
            )
    plan["footprints"] = sorted(result, key=lambda s: s["beat"])
    note["landings"] = [s["beat"] for s in created]
    note["steps"] = actions
    note["replaced_landings"] = [s["beat"] for s in old if left < s["beat"] < right]


def _earlier(plan, clock, step, start, previous, obstacles):
    """調整器は両足で支える時間に余裕がある一歩だけ、着地時刻を保って先に離地します。"""
    end = step["beat"]
    times = plan["score"]["times"]
    if any(step.get("roll", [])) or _seconds(times, end) - _seconds(times, start) >= 0.35:
        return start
    phrase = plan["phrases"][section_index(plan, end - 1e-7)]
    earliest = max(clock.start, phrase["start"], end - 2.2, _offset(times, end, -0.375))
    if previous is not None:
        earliest = max(earliest, _offset(times, previous, 0.092))
    # 処理は境界の切り上げで前の着地や支持の保護範囲を越えないようにします。
    candidate = end - int((end - earliest) * 1e6) / 1e6
    if any(candidate < b and a < end for a, b in obstacles):
        return start
    return min(start, candidate)


def _swing_choices(plan, clock, locked, protected, prepare=False):
    """計画器は設計時と手直しの両方で、同じ条件から変更できる一歩を探します。"""
    times = plan["score"]["times"]
    rows = []
    feet = {k: v[:2] for k, v in plan.get("stance", {}).items()}
    steps = plan.get("footprints", [])
    busy = changing_support(plan)
    obstacles = [(a, b) for _, a, b in busy[len(steps) :]]
    for rule in plan.get("heel_lifts", []):
        t = rule["beat"]
        obstacles.append((t - rule.get("rise", 0.5), t + rule.get("hold", 0.25) + rule.get("fall", 0.5)))
    for i, step in enumerate(steps):
        end = step["beat"]
        if end >= clock.end:
            break
        side = step["side"]
        start = end - step.get("air", 0.6)
        old = feet.get(side)
        anchor = feet.get(_other(side))
        target = step["x"], step["front"]
        feet[side] = target
        if (
            start < clock.start
            or "apex" in step
            or "midpoint" in step
            or step.get("lift", 0) > 0.27
            or abs(step.get("yaw", 0)) > 40
            or max(map(abs, step.get("swing", [0, 0]))) > 0.21
        ):
            continue
        if prepare:
            previous = busy[i - 1][2] if i else None
            earlier = _earlier(plan, clock, step, start, previous, obstacles)
            if not any(locked(earlier + k * (start - earlier) / 4) for k in range(5)):
                start = earlier
        sec = _seconds(times, end) - _seconds(times, start)
        if sec < 0.29 or any(locked(t) for t in (start, (start + end) / 2, end)):
            continue
        if any(start - 0.16 < b < end + 0.16 for b in protected):
            continue
        rows.append((step, start, end, sec, old, target, anchor))

    return rows


def _sweep_space(side, old, target, anchor):
    if anchor is None or old is None:
        return 0.0
    sign = 1 if side == "l" else -1
    mid = [(x + y) * 0.5 for x, y in zip(old, target, strict=True)]
    reach = max(0.0, 0.83**2 - (mid[1] - anchor[1] + 0.04) ** 2) ** 0.5
    return reach - sign * (mid[0] - anchor[0])


def _offer(row, clock):
    step, a, b, _, old, target, anchor = row
    beat = (a + b) * 0.5
    return {
        "side": step["side"],
        "land": b,
        "leave": round(a, 6),
        "prepare": b - a > step.get("air", 0.6) + 1e-6,
        "beat": round(beat, 5),
        "at": clock.count_at(beat),
        "sweep": _sweep_space(step["side"], old, target, anchor) >= 0.07,
    }


def swing_choices(plan, clock):
    from .composition import PROTECTED
    from .interpretation import _boundaries

    windows, grounded = _boundaries(plan)
    protected = [h["beat"] for h in plan["hands"] if h.get("motif") in PROTECTED]

    def locked(t):
        return any(a - 1e-6 <= t <= b + 1e-6 for a, b in windows + grounded)

    return [_offer(row, clock) for row in _swing_choices(plan, clock, locked, protected, prepare=True)]


def lift_steps(plan, scene, clock, pattern, locked, note):
    """処理は指定した音に近い遊脚だけを持ち上げ、接地の順序と着地点を保存します。"""
    times = plan["score"]["times"]
    rows = _swing_choices(plan, clock, locked, note["protected"], pattern.get("prepare", False))
    refused = []
    for mark in pattern["lifts"]:
        if not clock.left < mark["at"] < clock.right:
            continue
        beat = clock.time(mark["at"])
        kind = mark["kind"]
        leg = mark.get("leg", "either")
        want = scene["side"] if leg == "lead" else _other(scene["side"])
        choices = []
        for i, (step, a, b, _, old, _, anchor) in enumerate(rows):
            if leg != "either" and step["side"] != want:
                continue
            if kind == "sweep" and (anchor is None or old is None):
                continue
            apex = min(0.63, max(0.37, (beat - a) / (b - a)))
            actual = a + (b - a) * apex
            gap = abs(_seconds(times, beat) - _seconds(times, actual))
            if gap <= 0.125:
                choices.append((gap, i, apex, actual))
        choice = {"requested": beat, "kind": kind}
        note.setdefault("lifts", []).append(choice)
        if not choices:
            refused.append((choice, want if leg != "either" else None))
            choice["status"] = "skipped"
            choice["reason"] = (
                "計画器が近くに変更できる一歩を見つけられません。担当者は着地より少し前に at を移すか、steps を指定してください。"
            )
            continue
        _, i, apex, actual = min(choices)
        step, start, end, sec, old, target, anchor = rows.pop(i)
        sign = 1 if step["side"] == "l" else -1
        # 演者が短い時間で脚を返せるように、処理は空中にある時間と音までの余裕で振幅を調整します。
        power = mark.get("power", 1.0) * min(1.0, sec / 0.44) * (1 - 0.9 * abs(apex - 0.5))
        if kind == "sweep":
            # 腰が軸足の近くにあっても足首が届くように、前後差を考慮して横幅を制限します。
            outward = min(0.39 * power, _sweep_space(step["side"], old, target, anchor))
            if outward < 0.07:
                refused.append((choice, want if leg != "either" else None))
                choice.update(
                    status="skipped",
                    reason="演者は既に両足を開いています。担当者は脚を寄せる一歩で横への振り出しを試してください。",
                )
                continue
            dx, front, height, pitch = sign * outward, 0.04, 0.37, 13
        elif kind == "knee":
            dx, front, height, pitch = sign * 0.025 * power, 0.145 * power, 0.385, 25
        else:
            dx, front, height, pitch = sign * 0.063 * power, -0.245 * power, 0.295, 31
        if end - start > step.get("air", 0.6) + 1e-6:
            choice["previous_leave"] = round(end - step.get("air", 0.6), 6)
            step["air"] = round(end - start, 6)
            choice["leave"] = round(start, 6)
        step.update(
            apex=round(apex, 5),
            swing=[round(dx, 5), round(front, 5)],
            lift=round(min(0.48, max(step.get("lift", 0.075), height * power)), 5),
            pitch=round(pitch * min(power, 1.0), 3),
        )
        choice.update(status="placed", peak=round(actual, 5), landing=end, side=step["side"])
    # 処理は他の合図に使った脚を再提案しないように、最後に空いている一歩を選びます。
    free = [_offer(row, clock) for row in rows]
    for item, side in refused:
        possible = [
            v for v in free if (not side or v["side"] == side) and (item["kind"] != "sweep" or v["sweep"])
        ]
        if possible:
            alternative = min(possible, key=lambda v: abs(v["beat"] - item["requested"]))
            item["alternative"] = alternative
            free.remove(alternative)
