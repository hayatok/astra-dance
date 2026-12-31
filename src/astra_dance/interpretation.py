"""展開処理は短い動きの拍を曲上の時刻に移し、足、胴、両手の指示を重ねます。"""

from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass
from itertools import pairwise
from math import hypot

from .accents import _offset, _seconds
from .composition import PROTECTED
from .plan import gesture, section_index
from .staging import _body, _design, route_hands

# 左右は演者を基準にします。処理は胸や顔の初動を決めてから、手をいつ見せるかを決めます。
STATES = {
    "notice": "look",
    "groove": "groove",
    "coil": "load",
    "pull": "withdraw",
    "reach": "extend",
    "rebound": "snap",
    "sweep": "present",
    "low": "sink",
    "rise": "float",
    "open": "line",
    "return": "carry",
    "pause": "wait",
    "close": "close",
}
# 各行は演者が手を残す拍数、胸を安定させる割合、着点を通過する速度の割合、強調の有無です。
EFFORTS = {
    "flow": (0.0, 0.0, 0.92, False),
    "tap": (0.09, 0.24, 0.0, False),
    "snap": (0.22, 0.49, 0.0, True),
    "suspend": (0.29, 0.34, 0.0, False),
    "hold": (0.46, 0.63, 0.0, True),
}
ARCS = {
    "outside": [0.19, 0.025, 0.015],
    "under": [0.09, 0.045, -0.115],
    "over": [0.105, 0.02, 0.14],
    "forward": [0.05, 0.14, 0.015],
}


def _other(side):
    return "l" if side == "r" else "r"


def _interval(pair, length, name):
    a, b = pair
    if not 0 <= a < b <= length:
        raise ValueError(f"担当者は {name} の開始と終わりを 0～{length} の範囲内で昇順に指定してください。")
    return a, b


def _protected(plan):
    # 処理は踏み切りと着地、回転軸の前後、既存の合図を置き換えません。
    windows = []
    for jump in plan.get("jumps", []):
        b = jump["beat"]
        windows.append((b - jump.get("air", 0.34) - jump.get("prepare", 0.5), b + jump.get("recover", 0.6)))
    for spin in plan.get("spins", []):
        b = spin["beat"]
        windows.append((b - spin.get("prepare", 0.6), b + spin["duration"] + spin.get("recover", 0.6)))
    for knee in plan.get("kneels", []):
        b = knee["beat"]
        windows.append((b - knee.get("lower", 1), b + knee.get("hold", 1) + knee.get("rise", 1)))
    for wave in plan.get("arm_waves", []):
        windows.append((wave["start"], wave["end"]))
    return windows


def validate_waves(plan, n):
    from .plan import _number

    waves = plan["arm_waves"]
    if not isinstance(waves, list):
        raise TypeError("担当者は arm_waves に腕のウェーブの区間を配列で指定してください。")
    times = plan["score"]["times"]
    blocked = _protected({**plan, "arm_waves": []})
    last = 0
    for wave in waves:
        if not isinstance(wave, dict) or wave.get("side") not in ("l", "r"):
            raise ValueError(
                "担当者は arm_waves の side に演者が動き始める側の l または r を指定してください。"
            )
        a = _number(wave.get("start"), last, n, "arm_waves.start")
        b = _number(wave.get("end"), a, n, "arm_waves.end")
        _number(wave.get("power"), 0.4, 1.15, "arm_waves.power")
        if not 1.5 - 1e-6 <= _seconds(times, b) - _seconds(times, a) <= 4 + 1e-6:
            raise ValueError(
                f"担当者は {a}～{b} 拍の腕のウェーブに、前後を含めて 1.5～4 秒の時間を確保してください。"
            )
        if any(a < end and start < b for start, end in blocked) or any(
            h.get("motif") in PROTECTED
            and h["beat"] < b
            and h["beat"] + max(h.get(k, 0) for k in ("hold", "l_hold", "r_hold")) >= a
            for h in plan.get("hands", [])
        ):
            raise ValueError(
                f"担当者は {a}～{b} 拍の腕のウェーブを、演者の合図、旋回、膝立ち、跳躍のない区間に移してください。"
            )
        last = b


@dataclass
class _Timing:
    start: float
    end: float
    left: float
    right: float
    count: float
    hit: float
    pins: list

    def count_at(self, beat):
        i = min(len(self.pins) - 1, max(1, bisect_right(self.pins, beat, key=lambda p: p[1])))
        (u, a), (v, b) = self.pins[i - 1], self.pins[i]
        return round(u + (beat - a) * (v - u) / (b - a), 6)

    def time(self, at):
        # 担当者が指定した複数の音と動作の一致を保ち、その間だけ動作時間を伸縮します。
        i = min(len(self.pins) - 1, max(1, bisect_right(self.pins, at, key=lambda p: p[0])))
        (u, a), (v, b) = self.pins[i - 1], self.pins[i]
        time = a + (at - u) * (b - a) / (v - u)
        return round(time, 6)


def _clock(take, scene):
    left, right = _interval(scene.get("part", [0, 8]), 8, "part")
    a, b = scene["beats"]
    times = [m["at"] for m in take["moves"]]
    if any(y <= x for x, y in pairwise(times)):
        raise ValueError(
            "担当者は各案の moves を同じ拍が重ならないように 0 以上 8 未満の昇順にしてください。"
        )
    hooks = [m["at"] for m in take["moves"] if m.get("hands") == "theme"]
    if len(hooks) != 1:
        raise ValueError(
            "担当者は各案で一つの動作の hands に theme を指定し、観客に覚えてほしい姿勢を決めてください。"
        )
    count = hooks[0]
    contains = left < count < right
    hit = scene.get("hit", a + (count - left) * (b - a) / (right - left))
    if contains and not a < hit < b or not contains and "hit" in scene and (count != left or hit != a):
        raise ValueError(
            f"担当者は {a}～{b} 拍に見せる音 hit を指定し、主題の着点を含まない part では hit を省いてください。"
        )
    pins = [(left, a), (right, b)]
    if contains:
        pins.append((count, hit))
    for x, y in scene.get("pins", []):
        if not left < x < right or not a < y < b:
            raise ValueError(
                f"担当者は pins の各点を part の {left}～{right} と、曲の {a}～{b} 拍の内側に置いてください。"
            )
        pins.append((x, y))
    pins.sort()
    if any(x >= u or y >= v for (x, y), (u, v) in pairwise(pins)):
        raise ValueError(
            f"担当者は {a}～{b} 拍の pins と主題の対応を見直し、動作と音が同じ順で進むように指定してください。"
        )
    return _Timing(a, b, left, right, count, hit, pins)


def _layer(design, scene, name, layer):
    takes = design["takes"]
    source = scene.get(layer, name)
    if source == "keep":
        return None, []
    if source not in takes:
        raise ValueError(f"担当者は {layer} に残したい案名 {list(takes)} または keep を指定してください。")
    take = takes[source]
    clock = _clock(take, scene)
    if layer == "feet":
        return clock, take.get("feet", {})
    events = [
        (_oriented(m, take, scene), take["lead"])
        for m in take["moves"]
        if clock.left <= m["at"] < clock.right
    ]
    if scene.get("reply") and clock.left <= clock.count < clock.right:
        if scene["reply"] == "answer":
            events = _answer(events, clock, scene["side"])
        else:
            theme = scene.get("theme", take.get("theme", design["theme"]))
            events = _respond(events, clock, scene, theme)
    for substitution in scene.get("borrow", []):
        if layer not in substitution.get("layers", ["hands", "body"]):
            continue
        f, t = _interval(substitution["part"], 8, "borrow.part")
        if substitution["from"] == "base":
            continue
        donor = takes.get(substitution["from"])
        if not donor:
            raise ValueError(f"担当者は borrow.from に既存の案名 {list(takes)} を指定してください。")
        events = [(m, k) for m, k in events if not f <= m["at"] < t]
        other = _clock(donor, scene)
        if (
            f <= clock.count < t
            and other.count != clock.count
            or f <= other.count < t
            and other.count != clock.count
        ):
            raise ValueError(
                "担当者は交換する区間の主題の拍を両案でそろえるか、主題の前後だけを交換してください。"
            )
        events.extend(
            (_oriented(m, donor, scene), donor["lead"])
            for m in donor["moves"]
            if max(f, clock.left) <= m["at"] < min(t, clock.right)
        )
    return clock, sorted(events, key=lambda pair: pair[0]["at"])


def _oriented(move, take, scene):
    if "body" not in move or take.get("written_for", scene["side"]) == scene["side"]:
        return move
    # 処理は左右を入れ替える場合にも、前屈と沈み込みの向きを維持します。
    body = {}
    for field, value in move["body"].items():
        if field[:2] in ("l_", "r_"):
            field = _other(field[0]) + field[1:]
        elif field in ("lean", "turn", "shift", "gaze", "roll", "bank", "pelvis", "rib_side", "heading"):
            value *= -1
        body[field] = value
    return {**move, "body": body}


def _respond(events, clock, scene, theme):
    """演者は最初と同じ合図を使い、引き寄せる勢いとその後の手の残し方を変えます。"""
    a = clock.count
    length = min(3.2, clock.right - a)
    if length < 2.2:
        raise ValueError(
            f"担当者は {clock.hit:g} 拍の主題の後に 2.2 カウント以上の余白を確保するか、reply を外してください。"
        )
    main = next(m for m, _ in events if m.get("hands") == "theme")
    mirror = main.get("opposite", False)
    side = _side(scene, main)
    sign = 1 if side == "l" else -1
    # 処理は合図の前と次の動作へのつなぎを保ち、指定した動作の直後だけを変えます。
    tail = [e for e in events if not a < e[0]["at"] < a + length]
    hand = gesture(theme["hands"][0])
    # 演者は遠くへ出した手を胸に近づけるときにも、最初の手の向きを一部残します。
    folded = [round(x * 0.20 + y * 0.80, 5) for x, y in zip(hand, gesture("heart"), strict=True)]

    def add(t, pose, hands, lead, **kw):
        if hands is not None:
            kw["hands"] = hands
        tail.append(({"at": round(a + t * length, 6), "pose": pose, "opposite": mirror, **kw}, lead))

    if scene["reply"] == "insist":
        # 演者は正面へ出した手を引き、同じ距離を保って斜めの相手にも呼びかけます。
        if hand[1] > 0.60 and -0.21 <= hand[0] < 0.33:
            hand[0], hand[1] = (
                round(0.81915 * hand[0] + 0.57358 * hand[1], 6),
                round(0.81915 * hand[1] - 0.57358 * hand[0], 6),
            )
        add(
            0.28,
            "pull",
            [folded, "elbow"],
            "hips",
            look="front",
            effort="snap",
            attack=0.65,
            elbows=[0.94, 0.55],
            fingers="fist",
            lag=0.14,
            hold=[0.13, 0],
            body={"drop": 0.10, "turn": -18 * sign, "hinge": 7, "rib_front": 4, "nod": 4},
        )
        add(
            0.61,
            "reach",
            [hand, "waist"],
            "chest",
            look="side",
            effort="hold",
            attack=0.4,
            lines=[0.98, 0.47],
            fingers=theme["fingers"],
            path="outside",
            lag=0.09,
            hold=[0.32, 0.08],
            body={"drop": 0.005, "turn": 17 * sign, "lean": 12 * sign, "rib_front": -7, "nod": -3},
        )
        add(0.86, "rebound", None, "hips", look="front", body={"drop": 0.057, "lean": -6 * sign})
    else:
        add(0.28, "pause", None, "eyes", look="side", body={"drop": 0.024, "gaze": 22 * sign, "nod": 3})
        add(
            0.49,
            "pull",
            [folded, "drift"],
            "chest",
            look="front",
            effort="suspend",
            attack=-0.58,
            elbows=[0.62, 0.33],
            lag=-0.18,
            hold=[0.45, 0.09],
            fingers="soft",
            path="under",
            body={"drop": 0.067, "hinge": 6, "turn": -14 * sign, "nod": 6},
        )
        add(
            0.83,
            "return",
            ["heart", "low"],
            "eyes",
            look="front",
            effort="flow",
            lag=0.12,
            body={"drop": 0.025, "rib_front": -4, "nod": -2},
        )
    return sorted(tail, key=lambda item: item[0]["at"])


def _answer(events, clock, side):
    # 演者は再演で片側に合図を送り、反対の手を顔の横へ返してから胸元へ引きます。
    a = clock.count
    if clock.right - a < 3.65:
        raise ValueError(
            f"担当者は {clock.hit:g} 拍の主題の後に聞き返すための 3.65 カウント以上の余白を確保するか、reply を外してください。"
        )
    items = [(m, k) for m, k in events if not a + 0.44 <= m["at"] < a + 3.65]
    low = [0.155, 0.686, -0.565, 0.364, -34, -8, 0.16]
    chest = [-0.035, 0.449, -0.052, 0.632, -25, 0, 0.215]
    pair = [[0.905, 0.156, 0.069, 0.374, 74, 15, 0.12], [0.31, 0.366, 0.32, 0.807, -42, -9, 0.27]]
    sign = 1 if side == "l" else -1
    back = _other(side)
    torso = {
        "drop": 0.068,
        "pulse": 0.98,
        "shift": -0.023 * sign,
        "pelvis": -4 * sign,
        "lean": 10 * sign,
        "turn": -15 * sign,
        "hinge": 8,
        side + "_shrug": -2,
        back + "_shrug": 4.5,
        "gaze": 0,
        "nod": -1,
    }
    items += [
        ({"at": a + 0.71, "pose": "low", "hands": [low, low], "path": "outside", "lag": 0.048}, "hips"),
        (
            {
                "at": a + 1.5,
                "pose": "sweep",
                "hands": pair,
                "path": "outside",
                "lag": 0.122,
                "effort": "snap",
                "hold": [0.36, 0.15],
                "fingers": "point",
                "other_fingers": "soft",
                "lines": [0.963, 0.443],
                "body": torso,
            },
            "hips",
        ),
        ({"at": a + 1.94, "pose": "sweep", "body": torso}, "together"),
        ({"at": a + 2.49, "pose": "groove", "body": {"turn": -29 * sign, "gaze": -33 * sign}}, "eyes"),
        (
            {
                "at": a + 2.96,
                "pose": "pull",
                "hands": [chest, chest],
                "lag": 0.045,
                "effort": "tap",
                "body": {"turn": -27 * sign, "lean": -2 * sign, "gaze": -14 * sign},
            },
            "hips",
        ),
    ]
    return items


def _side(scene, move):
    k = scene["side"]
    return _other(k) if move.get("opposite") else k


def _hand(theme, scene, move, clock):
    side = _side(scene, move)
    hook = move["hands"] == "theme"
    pair = theme["hands"] if hook else move["hands"]
    beat = clock.time(move["at"])
    effect = move.get("effort", "hold" if hook else "flow")
    hold, settle, flow, accent = EFFORTS[effect]
    duration = move.get("hold", theme["hold"] if hook else hold)
    durations = duration if isinstance(duration, list) else [duration, duration]
    lengths = [round(clock.time(move["at"] + d) - beat, 5) for d in durations]
    amount = scene.get("power", 1.0) * move.get("power", 1.0)
    h = {
        "beat": beat,
        "motif": "theme" if hook else "phrase",
        "accent": accent,
        "intensity": round(min(1.35, amount * (1.13 if accent else 0.98)), 4),
        "settle": settle,
        "flow": 0 if min(lengths) else flow,
        "hold": min(lengths),
    }
    if "attack" in move:
        h["attack"] = move["attack"]
    if effect == "suspend":
        h["gaze_settle"] = 0.12
    for i, (k, raw) in enumerate(zip((side, _other(side)), pair)):
        if lengths[i] > h["hold"]:
            h[k + "_hold"] = lengths[i]
        pose = gesture(raw)
        if "elbows" in move:
            pose[3] = move["elbows"][i]
            raw = pose
        if amount < 1 and hypot(*pose[:3]) > 0.69:
            # 処理は短い予告でも肘を閉じ切らないようにします。
            fraction = 0.4 * (1 - amount)
            pose[:3] = [
                round(x * (1 - fraction) + y * fraction, 5) for x, y in zip(pose[:3], (0.17, 0.29, -0.58))
            ]
            raw = pose
        h[k] = deepcopy(raw)
        line = 0.91 if hypot(*pose[:3]) > 0.78 else 0.43
        h[k + "_line"] = move["lines"][i] if "lines" in move else line
        if move.get("path"):
            h[k + "_arc"] = list(ARCS[move["path"]])
        if i == 0 and (hook or "fingers" in move):
            h[k + "_fingers"] = move.get("fingers", theme["fingers"])
        if i == 1 and "other_fingers" in move:
            h[k + "_fingers"] = move["other_fingers"]
    if move.get("lag"):
        h[_other(side) + "_delay"] = move["lag"]
    return h


def _near(times, rows, beat, seconds):
    t = _seconds(times, beat)
    return any(abs(_seconds(times, r["beat"]) - t) < seconds - 1.0e-7 for r in rows)


def _preserve(scene, clock, layer, locked):
    # 担当者は一つの踏み込みに必要な腰の軌道など、元の計画の一部分だけを残せます。
    spans = [
        (clock.time(item["part"][0]), clock.time(item["part"][1]))
        for item in scene.get("borrow", [])
        if item["from"] == "base" and layer in item.get("layers", ["hands", "body"])
    ]
    if not spans:
        return locked

    def keep(beat):
        return locked(beat) or any(a <= beat < b for a, b in spans)

    return keep


def _hands(plan, design, scene, name, locked, note):
    clock, events = _layer(design, scene, name, "hands")
    if not clock:
        return
    times = plan["score"]["times"]
    locked = _preserve(scene, clock, "hands", locked)
    keep = [
        k
        for k in plan["hands"]
        if not clock.start <= k["beat"] < clock.end or locked(k["beat"]) or k.get("motif") in PROTECTED
    ]
    keys = []

    # 処理は印象に残す着点を先に確保し、続いて短い強調、通過点の順で残します。
    def rank(event):
        move = event[0]
        return (
            0
            if move.get("hands") == "theme"
            else 1
            if move.get("effort") in ("hold", "snap", "suspend")
            else 2
        )

    for move, _ in sorted(events, key=rank):
        if "hands" not in move:
            continue
        theme = scene.get("theme", design["takes"][scene.get("hands", name)].get("theme", design["theme"]))
        h = _hand(theme, scene, move, clock)
        b = h["beat"]
        if h["motif"] == "theme":
            note["theme"] = {"beat": b, "source": "design"}
        if locked(b) or _near(times, keep, b, 0.245):
            note["retained"].append(b)
            if h["motif"] == "theme":
                active = next((k for k in keep if abs(k["beat"] - b) < 1.0e-6), None)
                note["theme"]["source"] = "base" if active else "blocked"
                if active:
                    note["theme"]["motif"] = active.get("motif")
            continue
        if _near(times, keys, b, 0.26):
            note["omitted"].append(b)
            continue
        keys.append(h)
    if not keys:
        return
    combined = sorted(keep + keys, key=lambda x: x["beat"])
    changed = {k["beat"] for k in keys}
    for i, h in enumerate(combined):
        if h["beat"] not in changed:
            continue
        for side in "lr":
            delay = side + "_delay"
            b = h["beat"]
            lo = combined[i - 1] if i else None
            hi = combined[i + 1] if i + 1 < len(combined) else None
            a = lo["beat"] + lo.get(delay, 0.0) + 0.035 if lo else 0
            c = hi["beat"] + hi.get(delay, 0.0) - 0.035 if hi else len(times) - 1
            if c < a or a - b > 0.5 or b - c > 0.5:
                raise ValueError(f"担当者は {b} 拍の手の前後を広げ、既存の合図を置く時間を残してください。")
            offset = round(min(max(h.get(delay, 0.0), a - b), c - b), 6)
            if offset or delay in h:
                h[delay] = offset
            if hi:
                remaining = hi["beat"] + hi.get(delay, 0) - (b + offset)
                h["hold"] = min(h["hold"], round(0.49 * remaining, 5))
                if side + "_hold" in h:
                    h[side + "_hold"] = min(h[side + "_hold"], round(0.49 * remaining, 5))
        h["hold"] = min(h["hold"], len(times) - 1)
        for part in ("l_hold", "r_hold"):
            if part in h:
                h[part] = min(h[part], len(times) - 1)
        if i + 1 < len(combined):
            dest = combined[i + 1]
            route_hands([h, {"motif": "", "accent": False, **dest}])
    plan["hands"] = combined
    note["hands"] = sorted(changed)


def _trunk(plan, design, scene, name, locked, note, preserved):
    clock, events = _layer(design, scene, name, "body")
    if not clock:
        return
    times = plan["score"]["times"]
    locked = _preserve(scene, clock, "body", locked)
    original = plan.get("body", [])
    composed = {}
    previous = None
    for move, style in events:
        at = clock.time(move["at"])
        fields = move.get("body", {})
        if locked(at):
            if fields and preserved is not None:
                preserved.append(
                    {
                        "scene": scene["beats"],
                        "beat": at,
                        "fields": list(fields),
                        "kind": "body",
                        "reason": "計画器は元の姿勢を残しました。担当者は踏み込みや旋回を避け、前後の着点に胴の指示を移してください。",
                    }
                )
            continue
        t = _seconds(times, at)
        gap = t - (previous if previous is not None else _seconds(times, clock.start))
        if previous is not None and gap < 0.205:
            # 短い中間姿勢では指定した部位だけを動かし、肩や視線の自動の準備を重ねません。
            record = {"beat": at, "fields": list(fields), "gap_s": round(gap, 6)}
            if fields and gap >= 0.165:
                composed.setdefault(round(at, 5), {"beat": round(at, 5)}).update(fields)
                note.setdefault("body_changes", []).append(dict(record, status="explicit"))
                previous = t
            elif fields:
                note.setdefault("body_changes", []).append(
                    dict(
                        record,
                        status="skipped",
                        reason="前の胴の指示に近すぎます。担当者は at を移して 0.165 秒以上の間隔を取るか、前の動作に指定をまとめてください。",
                    )
                )
            continue
        previous = t
        part = plan["phrases"][section_index(plan, at)]
        posture = move["pose"]
        model = _design(part["style"], plan.get("direction", {}))
        level = min(1.0, scene.get("power", 1.0) * move.get("power", 1.0) * (0.26 + part["energy"] * 0.78))
        side = _side(scene, move)
        lead = move.get("lead", style)
        sign = 1 if side == "l" else -1
        strong = move.get("hands") == "theme" or move.get("effort") in ("snap", "hold")

        def clock_time(delta, at=at, gap=gap):
            return round(
                max(clock.start, min(clock.end - 0.001, _offset(times, at, max(-0.58 * gap, delta)))), 5
            )

        # 生成器は通常の腰と胸を少し早く補間します。ここでは方向を読み取れる順序を残します。
        hip, chest, head = {
            "eyes": (-0.016, -0.074, -0.14),
            "hips": (-0.115, -0.04, 0.065),
            "chest": (0.025, -0.12, 0.055),
            "together": (0.035, 0.022, 0.044),
        }[lead]
        if posture in ("rise", "rebound"):
            chest += 0.045
        seat, shoulder, gaze = clock_time(hip), clock_time(chest), clock_time(head)
        points = {}
        _body(
            points,
            at,
            STATES[posture],
            side,
            model,
            level,
            strong,
            at - seat,
            chest_at=shoulder,
            gaze_at=gaze,
        )
        ribs = points[shoulder]
        eye = points[gaze]
        waist = points[seat]
        if move.get("look") == "front":
            eye.update(gaze=0.0, roll=sign * -2.5)
        if move.get("look") == "side":
            eye.update(gaze=round(sign * (14 + 20 * level), 4))
        if posture in ("groove", "rebound", "pull"):
            ribs[side + "_shrug"] = round((8.5 if posture != "pull" else -5.5) * level, 5)
            ribs[_other(side) + "_shrug"] = round(-ribs[side + "_shrug"] * 0.5, 5)
        if posture == "low":
            waist["drop"] = round(min(0.172, waist["drop"]), 5)
        if posture == "reach":
            eye["nod"] = -3
            ribs[side + "_protract"] = round(5.3 * level, 5)
        if posture in ("open", "rise"):
            waist["pulse"] = min(waist["pulse"], 0.23)
            ribs["rib_front"] = round(-6.5 * level, 5)
        for key, value in fields.items():
            target = next((p for p in points.values() if key in p), ribs)
            if preserved is not None and locked(target["beat"]):
                preserved.append(
                    {
                        "scene": scene["beats"],
                        "beat": at,
                        "target_beat": target["beat"],
                        "fields": [key],
                        "kind": "body",
                        "reason": f"計画器は {target['beat']:g} 拍の元の姿勢を残しました。担当者は胴が動く時刻をずらすために lead か at を変えてください。",
                    }
                )
            target[key] = value
        for when, row in points.items():
            if not locked(when):
                composed.setdefault(when, {}).update(row)
    if not composed:
        return
    affected = {key for row in composed.values() for key in row if key != "beat"}
    for row in original:
        t = row["beat"]
        if not clock.start <= t < clock.end or locked(t):
            composed[t] = row
        else:
            preserve = {k: v for k, v in row.items() if k not in affected and k != "beat"}
            if preserve:
                composed.setdefault(t, {"beat": t}).update(preserve)
    plan["body"] = [composed[t] for t in sorted(composed)]


def _feet(plan, design, scene, name, locked, note):
    clock, pattern = _layer(design, scene, name, "feet")
    if not clock or not pattern:
        return
    from .foot_composition import lift_steps, place_steps

    if "steps" in pattern:
        place_steps(plan, scene, clock, pattern, locked, note)
    elif pattern.get("pulses"):
        _retime(plan, clock, pattern, locked, note)
    if "lifts" in pattern:
        lift_steps(plan, scene, clock, pattern, locked, note)


def _retime(plan, clock, pattern, locked, note):
    times = plan["score"]["times"]
    strikes = [clock.time(u) for u in pattern["pulses"] if clock.left < u < clock.right]
    steps = plan.get("footprints", [])
    if not strikes or not steps:
        return
    # 処理は両足の着地位置と支持の順を変えず、近い音を一歩だけに割り当てます。
    candidates = []
    for i, step in enumerate(steps):
        b = step["beat"]
        a = b - step.get("air", 0.6)
        if a < clock.start or b >= clock.end or any(step.get("roll", [])):
            continue
        if "apex" in step or "midpoint" in step or any(locked(k) for k in (a, b)):
            continue
        if any(abs(b - t) < 0.4 for t in note["protected"]):
            continue
        for strike in strikes:
            delta = _seconds(times, strike) - _seconds(times, b)
            if abs(delta) <= 0.33:
                candidates.append((abs(delta), i, strike))
    used = set()
    for _, i, strike in sorted(candidates):
        if i in used or strike not in strikes:
            continue
        step = steps[i]
        b = step["beat"]
        air = step.get("air", 0.6)
        start = plan["phrases"][section_index(plan, b - 1e-7)]["start"]
        end = plan["phrases"][section_index(plan, b - 1e-7)]["end"]
        earliest = max(start, clock.start) + air
        latest = min(end, clock.end)
        if i:
            prev = steps[i - 1]
            after = prev["beat"] + (prev.get("rock", [0.24, 0.24])[1] if any(prev.get("roll", [])) else 0)
            earliest = max(earliest, min(b, _offset(times, after + air, 0.065)))
        if i < len(steps) - 1:
            nxt = steps[i + 1]
            before = (
                nxt["beat"]
                - nxt.get("air", 0.6)
                - (nxt.get("rock", [0.24])[0] if any(nxt.get("roll", [])) else 0)
            )
            latest = min(latest, max(b, _offset(times, before, -0.065)))
        target = round(max(earliest, min(latest, strike)), 5)
        if (
            target >= len(times) - 1
            or target >= clock.end
            or abs(target - b) > 0.46
            or any(locked(k) for k in (target - air, target))
        ):
            continue
        step["beat"] = target
        if step.get("lift", 0.075) < 0.15:
            step["lift"] = round(min(0.16, max(0.035, step.get("lift", 0.075) * pattern.get("spring", 1))), 5)
        used.add(i)
        strikes.remove(strike)
        note["landings"].append(target)
    note["landings"].sort()


def _boundaries(plan):
    windows = _protected(plan)
    # 演者が踏み込む前後の腰と胸を元の計画に残し、手を替えても着点の深さを保ちます。
    anchors = [h["beat"] for h in plan["hands"] if h.get("motif") == "lunge"]
    grounded = [(b - 0.26, b + 0.14) for b in anchors]
    for h in plan["hands"]:
        if h.get("motif") == "cue" and any(abs(b - h["beat"]) <= 1.15 for b in anchors):
            grounded.append((h["beat"] - 0.39, h["beat"] + 0.46))

    return windows, grounded


def arrange(plan, design, name, *, preserved=None):
    times = plan["score"]["times"]
    windows, grounded = _boundaries(plan)

    def locked(t):
        return any(u - 1e-6 <= t <= v + 1e-6 for u, v in windows)

    def support(t):
        return locked(t) or any(u <= t <= v for u, v in grounded)

    notes = []
    last = 0
    for scene in design["scenes"]:
        a, b = _interval(scene["beats"], len(times) - 1, "scenes.beats")
        if a < last:
            raise ValueError(f"担当者は {a} 拍からの区間を前の区間が終わる {last} 拍以降に置いてください。")
        last = b
        selected = scene.get("take", name)
        if selected not in design["takes"]:
            raise ValueError(f"担当者は {a} 拍の take に {list(design['takes'])} から案を指定してください。")
        note = {
            "beats": [a, b],
            "purpose": scene["purpose"],
            "take": selected,
            "hands": [],
            "retained": [],
            "omitted": [],
            "landings": [],
            "protected": [
                h["beat"]
                for h in plan["hands"]
                if a <= h["beat"] < b and (locked(h["beat"]) or h.get("motif") in PROTECTED)
            ],
        }
        _hands(plan, design, scene, selected, locked, note)
        _trunk(plan, design, scene, selected, support, note, preserved)
        _feet(plan, design, scene, selected, support, note)
        if scene.get("waves"):
            if scene.get("hands") == "keep" or scene.get("body") == "keep":
                raise ValueError(
                    "担当者は胸と腕を使う waves を指定する場合、hands と body で変更を許可してください。"
                )
            clock = _clock(design["takes"][scene.get("hands", selected)], scene)
            for wave in scene["waves"]:
                x, y = _interval(wave["part"], clock.right, "waves.part")
                if x < clock.left:
                    raise ValueError(
                        "担当者は waves.part を、その場面で使用するカウントの内側に置いてください。"
                    )
                start, end = clock.time(x), clock.time(y)
                marker = note.get("theme", {}).get("beat")
                if marker is not None and start < marker < end:
                    raise ValueError(
                        "担当者は腕のウェーブが主題と重ならないように、主題の前か後で waves.part を指定してください。"
                    )
                row = {"start": start, "end": end, "side": _side(scene, wave), "power": wave.get("power", 1)}
                note.setdefault("waves", []).append(row)
                plan.setdefault("arm_waves", []).append(row)
            plan["arm_waves"].sort(key=lambda item: item["start"])
        if scene.get("rhythm"):
            from .body_accents import place

            protected = _protected(plan) + grounded
            protected.extend(
                (h["beat"] - 0.1, h["beat"] + max(h.get(k, 0) for k in ("hold", "l_hold", "r_hold")))
                for h in plan["hands"]
                if h.get("motif") in PROTECTED
            )
            place(plan, scene, note, protected)
        for layer in ("hands", "body", "feet"):
            note.setdefault("layers", {})[layer] = scene.get(layer, selected)
        if note["layers"]["feet"] != "keep" and "feet" in design["takes"][note["layers"]["feet"]]:
            note["swing"] = scene.get("swing", design.get("swing", "phrased"))
        if "borrow" in scene:
            note["borrow"] = deepcopy(scene["borrow"])
        if "pins" in scene:
            note["pins"] = deepcopy(scene["pins"])
        if "hit" in scene:
            note["hit"] = scene["hit"]
        notes.append(note)
    return notes
