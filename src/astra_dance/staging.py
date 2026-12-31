"""計画器は客席へ見せる形を決め、前後の踏み替えと体幹の運動を同じ拍列から作ります。"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

from .plan import _number, finger_curl, gesture

# 各行は主題、返答、胸を回す角度の倍率、沈む深さの倍率、腕を止める長さの倍率です。
_STYLES = {
    "pop": (("star", "heart"), ("wave", "wing"), 0.96, 0.87, 1.0),
    "idol": (("wave", [0.052, 0.33, -0.055, 0.56, -12, 6, 0.18]), ("high", "low"), 0.79, 0.68, 1.15),
    "kpop": (("open", "guard"), ("up", "wing"), 1.12, 1.06, 1.1),
    "hiphop": (("punch", "elbow"), ("angle", "low"), 1.05, 1.24, 0.86),
    "jazz": (("high", "wing"), ("arc", "low"), 1.15, 0.97, 0.91),
    "lyrical": (("signal", "offer"), ("star", "heart"), 0.88, 0.87, 0.81),
}
_MANUAL = {
    "arrangement",
    "sequences",
    "gestures",
    "motifs",
    "body",
    "spins",
    "kneels",
    "jumps",
    "heel_lifts",
    "stance",
    "footprints",
}


def enabled(score, intent):
    """既存の手付けや明示した全身動作の入力を自動計画で置き換えないようにします。"""
    mode = intent.get("phrasing")
    if mode is not None and mode not in ("staged", "full", "minimal"):
        raise ValueError("担当者は phrasing に staged、full または minimal を指定してください。")
    explicit = (
        mode == "staged"
        or "direction" in intent
        or any("action" in c for c in intent.get("cues", []))
        or any(
            {"blocks", "direction", "actions"}.intersection(s) for s in intent.get("sections", {}).values()
        )
    )
    manual = _MANUAL.intersection(intent)
    if any("motifs" in section for section in intent.get("sections", {}).values()):
        manual.add("sections.motifs")
    if explicit and (manual or mode in ("minimal", "full")):
        raise ValueError(
            "担当者は全身を自動設計するとき、手付けの項目を外し、phrasing に staged を指定してください。"
            f"別の指定を優先する場合は direction と staged を外してください。重複する指定は {sorted(manual)} です。"
        )
    fixed = (
        any(
            set(c).difference(("beat", "l_fingers", "r_fingers", "gaze_settle"))
            for c in intent.get("cues", [])
        )
        or "footwork" in intent
        or any({"footwork", "travel", "yaw"}.intersection(s) for s in intent.get("sections", {}).values())
    )
    return explicit or (mode is None and not manual and not fixed and score["meter"] == 4)


def reference_direction(data):
    """処理は単独の演者を追えた区間から、形や軌跡を含まない強弱と活動の配分を求めます。"""
    error = (
        "計画器はこの映像の計測を採用できません。担当者はカットやズームがなく、全身が見える単独の"
        "演者を選び、analyze-reference で十分な長さを測定してください。"
    )
    if not isinstance(data, dict):
        raise ValueError(error)  # noqa: TRY004
    camera = data.get("camera")
    motion = data.get("motion")
    stats = motion.get("contrast") if isinstance(motion, dict) else None
    if not isinstance(stats, dict) or not isinstance(camera, dict):
        raise ValueError(error)  # noqa: TRY004

    def valid(x, lo, hi):
        return type(x) in (int, float) and lo <= x <= hi

    if (
        not valid(data.get("usable_fraction"), 0.60, 1)
        or not valid(data.get("score_median"), 0.5, 1)
        or data.get("median_people") != 1
        or data.get("center_match") != 1
        or not valid(stats.get("velocity_samples"), 30, 10**9)
        or not valid(data.get("tracking_fps"), 12, 240)
        or camera.get("cut_candidates_s") != []
        or not valid(camera.get("coverage"), 0.25, 1)
        or not valid(camera.get("pan_p90_width_per_s"), 0, 0.10)
        or not valid(camera.get("zoom_p90_per_s"), 0, 0.10)
        or not isinstance(data.get("discarded"), dict)
        or any(data["discarded"].get(k) for k in ("identity", "jump", "cut"))
    ):
        raise ValueError(error)
    ratio = stats.get("limb_speed_p90_over_p50")
    foot = stats.get("foot_led_fraction")
    both = stats.get("both_fast_fraction")
    if not valid(ratio, 1.0, 20.0) or not all(valid(v, 0, 1) for v in (foot, both)):
        raise ValueError(error)
    # 操作者は差の大きな二つの実演からでも、保持と足の担当時間だけを小幅に変えられます。
    return {
        "contrast": round(max(0.30, min(0.95, 0.65 + (ratio - 2.23) * 0.34)), 4),
        "foot_focus": round(max(0.2, min(0.8, 0.5 + 2.2 * (foot - both))), 4),
    }


@dataclass(frozen=True)
class _Design:
    hook: tuple | list
    reply: tuple | list
    turn: float
    depth: float
    hold: float
    contrast: float
    space: float
    foot_focus: float
    hook_fingers: str | list | None


def _design(style, options):
    fields = ("hook", "reply", "contrast", "space", "foot_focus", "hook_fingers")
    if not isinstance(options, dict) or set(options).difference(fields):
        raise ValueError(f"担当者は direction に {list(fields)} から選んだ項目を指定してください。")
    hook, reply, turn, depth, hold = _STYLES[style]
    for name in ("hook", "reply"):
        if name in options:
            pair = options[name]
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError(
                    f"担当者は direction.{name} に主な手と反対の手の着点を順番に指定してください。"
                )
            for value in pair:
                gesture(value)
    values = [
        _number(options.get(k, default), 0.0, 1.0, f"direction.{k}")
        for k, default in (("contrast", 0.7), ("space", 0.82), ("foot_focus", 0.5))
    ]
    if "hook_fingers" in options:
        finger_curl(options["hook_fingers"])
    return _Design(
        options.get("hook", hook),
        options.get("reply", reply),
        turn,
        depth,
        hold,
        *values,
        options.get("hook_fingers"),
    )


def _section(intent, p):
    sections = intent.get("sections", {})
    role, name = sections.get(p["role"], {}), sections.get(p["name"], {})
    settings = {**role, **name}
    settings["direction"] = {}
    for source in (intent, role, name):
        options = source.get("direction", {})
        if not isinstance(options, dict):
            raise ValueError("担当者は direction に主題の形や強弱を項目名と値の組で指定してください。")  # noqa: TRY004
        settings["direction"].update(options)
    return settings


def _part(phrase, number, last, variation):
    role = phrase["role"]
    index = number + variation // 2
    if role == "break" and phrase["energy"] <= 0.05:
        return "suspend"
    if role == "outro":
        return "end" if last else "suspend"
    if role == "intro":
        return "invite" if number == 0 else "rise"
    if role == "bridge" and 0.05 < phrase["energy"] <= 0.45 and number % 2 == 0:
        return "call"
    if role == "bridge" or (role == "break" and phrase["energy"] < 0.25):
        return ("suspend", "sweep")[index % 2]
    if role == "build":
        return "rise" if last else ("drive", "sweep")[index % 2]
    if role == "chorus":
        return "theme" if number == 0 else ("drive", "echo", "theme", "sweep")[(index - 1) % 4]
    if role == "break":
        return ("drive", "sweep", "answer")[index % 3]
    order = {
        "hiphop": ("drive", "invite", "answer", "sweep"),
        "kpop": ("invite", "drive", "sweep", "answer"),
        "lyrical": ("suspend", "sweep", "invite", "rise"),
        "jazz": ("sweep", "invite", "answer", "rise"),
    }.get(phrase["style"], ("invite", "answer", "sweep", "drive"))
    return order[index % len(order)]


_PURPOSE = {
    "invite": "踊り手は片手を胸へ寄せ、客席に向けて手を開きます。",
    "suspend": "踊り手は片腕を残し、空いている側へ顔と胸の向きをゆっくり返します。",
    "rise": "踊り手は低い位置から上がり、次の着点の前に両腕を引きます。",
    "theme": "踊り手は主題の形を先に見せ、腕を引いてから踏み替えます。",
    "echo": "踊り手は主題の形を反対側で返し、斜め上から横へ腕を開きます。",
    "answer": "踊り手は反対側から応え、胸を斜めに開きます。",
    "drive": "踊り手は腕を狭く保って足で拍を取り、着地後に腕を開きます。",
    "sweep": "踊り手は腰を沈め、低い位置を横切る手を斜め上に運びます。",
    "end": "踊り手は最後の姿勢へ移り、足と手を落ち着かせてから顔を戻します。",
    "signal": "踊り手は前腕で短い合図を繰り返し、手の向きを変えて片腕を伸ばします。",
    "call": "踊り手は相手に顔を向け、一歩出てから片手を伸ばします。続く呼びかけでは同じ手を胸に戻し、短く伸ばします。",
    "switch": "踊り手は片腕を横へ伸ばしたまま、反対の肘を肩の高さに保ち、前腕を下に返してから立て直します。",
}

# 各行は演者の主な側から見た胸のひねり、横傾斜、股関節からの前傾、腰の沈みと移動、
# 客席に対する視線、拍ごとの反動です。腕を移動する前に下半身を働かせます。
_BODY = {
    "wait": (-14, -6, 4, 0.026, -0.045, -18, 0.4),
    "close": (-21, -8, 8, 0.068, -0.07, 6, 0.46),
    "load": (-26, -12, 12, 0.126, -0.091, 11, 0.57),
    "sink": (26, 18, 17, 0.162, 0.115, 18, 0.55),
    "carry": (16, 8, 3, 0.052, 0.084, 29, 0.72),
    "line": (20, 13, -5, 0.008, 0.061, 14, 0.12),
    "snap": (-12, 6, -3, 0.016, 0.08, -5, 0.23),
    "push": (-24, 12, 7, 0.067, 0.08, 2, 0.56),
    "present": (-10.56, 12, 7, 0.067, 0.08, 2, 0.56),
    "across": (-18.72, 12, 7, 0.067, 0.08, 2, 0.56),
    "groove": (12, -9, 7, 0.066, 0.02, -4, 0.98),
    "float": (17, -12, -4, 0.002, 0.075, 23, 0.38),
    "finish": (14, -7, -3, 0.016, 0.061, 0, 0.04),
    "gather": (3, -2, 3, 0.015, 0.018, 0, 0.14),
    "crouch": (-5, -3, 8, 0.088, 0.02, 4, 0.09),
    "flight": (6, -5, -3, 0.005, 0.0, 0, 0.02),
    "look": (9, 2, 3, 0.078, -0.045, 36, 0.28),
    "extend": (23, 11, 1, 0.033, 0.085, 36, 0.09),
    "withdraw": (-18, -11, 8, 0.094, -0.079, 3, 0.13),
    "recall": (14, 5, 4, 0.038, -0.018, 32, 0.24),
}


def _body(points, t, kind, side, design, power, accent, lead_time, *, chest_at=None, gaze_at=None):
    turn, lean, hinge, drop, shift, gaze, pulse = _BODY[kind]
    sign = 1 if side == "l" else -1
    other = "r" if sign == 1 else "l"
    width = 0.52 + 0.67 * design.space
    if kind in ("look", "extend", "withdraw", "recall"):
        # 安静な区間でも、顔の向きと前後の重心移動から呼びかけた側を読めるようにします。
        width = 1.02 + 0.38 * design.space
        power = max(0.62, power)
    strength = (0.47 + 0.61 * power) * width
    strength *= (0.8 + 0.28 * design.contrast) if kind not in ("wait", "groove") else 0.91
    direction = sign * strength

    def put(beat, **values):
        key = round(beat, 5)
        points.setdefault(key, {"beat": key}).update({k: round(v, 5) for k, v in values.items()})

    # 生成器は腰、胸、腕に別の時刻を使います。近い二つの合図では間隔に応じて先行量を短くします。
    # 低く沈む姿勢から踊り手が立ち上がるとき、基本の膝の曲がりを一部戻します。
    # 脚が届く高さは生成器が各足の位置とモデルの脚長から求めます。
    extend = {
        "line": 1.0,
        "snap": 0.78,
        "finish": 0.82,
        "extend": 0.92,
        "float": 1.0,
        "recall": 0.51,
        "carry": 0.30,
        "wait": 0.45,
        "gather": 0.30,
        "groove": 0.16,
    }.get(kind, 0.0)
    put(
        t - lead_time,
        drop=drop * strength * design.depth - 0.071 * extend,
        shift=shift * direction,
        pelvis=turn * direction * 0.32,
        bank=lean * direction * -0.28,
        push=hinge * strength * 0.002,
        pulse=pulse,
    )
    put(
        t - lead_time * 0.49 if chest_at is None else chest_at,
        turn=turn * direction * design.turn,
        rib_side=lean * direction * 0.52,
        rib_front=hinge * strength * 0.3,
        hinge=hinge * strength,
        pitch=(3.0 if hinge > 0 else -2.8) * strength,
        lean=lean * direction,
        accent=min(1.0, strength * (0.65 if accent else 0.12)),
        **{
            side + "_shrug": (4 if accent else -3.5) * strength,
            other + "_shrug": -1.7 * strength,
            side + "_protract": (4.0 if kind in ("push", "present", "across") else -2.6) * strength,
            other + "_protract": 1.5 * strength,
        },
    )
    put(
        t if gaze_at is None else gaze_at,
        gaze=gaze * direction,
        nod=(-3.5 if accent else hinge * 0.26) * strength,
        roll=sign * (-3.5 if accent else 2.0) * strength,
    )


def _prepare_release(body, hand, side, design, start, advance):
    """踏み替え中に胸元の手を再び出すとき、顔を先に向け、胸を追わせて肘を開きます。"""
    end = hand["beat"]
    sign = 1 if side == "l" else -1

    def pose(t, **values):
        key = round(t, 5)
        body.setdefault(key, {"beat": key}).update({k: round(v, 5) for k, v in values.items()})

    # 直前の保持を終えてから振り向きます。腰と支持脚は元の踏み替えを続けます。
    scale = 0.64 + 0.36 * design.space
    pose(start + 0.54 * (end - start), gaze=43 * sign * scale, nod=-6, roll=-2 * sign)
    pose(
        start + 0.79 * (end - start),
        gaze=29 * sign * scale,
        nod=-1,
        turn=30 * sign * scale,
        lean=0,
        **{side + "_shrug": 1.8, side + "_protract": -4},
    )
    pose(
        end - 0.49 * advance,
        turn=28 * sign * scale,
        lean=2.2 * sign,
        rib_side=sign,
        hinge=6.3,
        **{side + "_shrug": 5.1, side + "_protract": -3.2, ("r" if side == "l" else "l") + "_protract": 3.2},
    )
    pose(end, gaze=15 * sign * scale, nod=1)
    hand[side] = [-0.035, 0.429, 0.117, round(0.83 * scale, 4), -18, -5, 0.48]
    hand[side + "_line"] = 0.48
    hand[side + "_fingers"] = "soft"
    hand[side + "_arc"] = [0.096, 0.015, -0.054]


def _carry_into_steps(blocks, times, reserved):
    """踊り手は大きく上げた腕を一度耳の外へ引き、反対の腕と入れ替えてから次の形を見せます。"""
    from .accents import _seconds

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


def _exchange(points, hand, state, side, design, gap, advance, seconds):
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


def _switch_pose(points, hand, state, side, gap, design):
    """踊り手は一方の腕を横に残します。処理は反対の肘と顔の向きをそれぞれ異なる時刻で制御します。"""
    t = hand["beat"]
    sign = 1 if side == "r" else -1
    size = 0.8 + 0.26 * design.space
    # 各行は姿勢の保持、胸の安定、横の傾き、前傾、胸の向き、腰の沈みと移動、顔の向きです。
    hold, settle, lean, pitch, turn, drop, shift, gaze = {
        "upright": (0.36, 0.56, -3, -4, 5, 0.012, 0.05, -32),
        "reprise": (0.36, 0.56, -6, -4, 6, 0.126, -0.095, -32),
        "flip": (0.10, 0.38, 4, 1, -6, 0.053, -0.01, 32),
        "recover": (0.51, 0.66, -4, -4, 4, 0.016, 0.02, 23),
    }[state]
    hand.update(
        hold=round(min(hold * (0.7 + 0.42 * design.contrast), 0.43 * gap), 5),
        settle=settle,
        gaze_settle=0.0,
        l_line=0.82,
        r_line=0.82,
    )
    if state != "recover":
        hand[side + "_arc"] = [0.0, 0.14 if state == "upright" else 0.21, 0.0]

    def put(at, **values):
        beat = round(at, 5)
        points.setdefault(beat, {"beat": beat}).update(values)

    put(
        t,
        lean=sign * lean,
        pitch=pitch,
        turn=sign * turn,
        drop=round(drop * size, 5),
        shift=round(sign * shift * size, 5),
        gaze=round(sign * gaze * size, 4),
        nod=1 if state == "flip" else -4,
        pulse=0.05 if state == "upright" else 0.13,
        roll=sign * (-5 if state == "upright" else 0),
        **{side + "_swivel": 32 if state == "flip" else 0},
    )
    # 顔の着点を増やすとき、肘を回す角度を途中で初期値へ戻さないようにします。
    if state in ("upright", "reprise"):
        put(t + 0.28 * gap, gaze=round(sign * gaze * size, 4))
        put(t + 0.83 * gap, gaze=round(sign * 26 * size, 4), lean=sign * lean, pitch=pitch, turn=sign * turn)
        if state == "reprise":
            put(t + 0.83 * gap, drop=0.018, shift=0.02 * sign)
    elif state == "recover":
        put(t + 0.36 * gap, gaze=0, lean=sign * lean, pitch=pitch, turn=sign * turn, nod=-6)


def _rhythm(kind, d, alternate, repeat, occurrence=0, energy=0.6):
    # 設計者は主題の着点だけを固定し、間を移動する手とアクセントの置き場所を変えます。
    # 行は 4 拍内の時刻、全身の動作、主な手と反対の手、担当する側、保持の強さです。
    second = ("wave", "low") if alternate else ("offer", "drift")
    if kind == "switch":
        still = [0.970, 0.110, -0.102, 0.64, 17, -2, 0.075]
        high = [0.56, 0.195, 0.408, 0.82, 22, -2, 0.07]
        low = [0.444, 0.29, -0.43, 0.98, 14, -3, 0.13]
        return [
            (0, "reprise" if repeat else "upright", (high, still), 1, 0.91),
            (1.23, "flip", (low, still), 1, 0.38),
            (2.18, "recover", (high, still), 1, 0.92),
            (3.50, "load", ("center", "waist"), 1, 0),
        ]
    if kind == "call":
        # 同じ側へ二度呼びかけるとき、演者は二度目の肘を体に近付け、短い間で手を戻します。
        ready = [0.28, 0.22, -0.87, 0.20, 6, 1, 0.21]
        if repeat:
            short = [0.51 + 0.133 * d.space, 0.45, 0.105, 0.42, -24, -11, 0.15]
            return [
                (0, "extend", ([0.66, 0.55, 0.035, 0.32, -18, -11, 0.105], ready), 1, 0),
                (1.25, "withdraw", ("heart", ready), 1, 0.32),
                (2.25, "recall", (short, "drift"), 1, 0.28),
                (3.25, "wait", ("low", "offer"), -1, 0),
            ]
        far = [0.69 + 0.13 * d.space, 0.524, 0.12 + 0.06 * d.contrast, 0.30, -24, -17, 0.09]
        return [
            (0, "wait", ("drift", "heart"), 1, 0),
            (1, "load", ("center", "pocket"), 1, 0),
            (1.65, "look", ([0.025, 0.43, -0.14, 0.44, -6, 10, 0.36], "waist"), 1, 0),
            (2.56, "extend", (far, ready), 1, 0.98),
        ]
    if kind == "theme":
        # 反対側の肘をつかんだように見えない位置へ、主な手を斜めに下ろします。
        across = [-0.54, 0.61, -0.31, 0.37, 12, -4, 0.25]
        diagonal = [0.72, 0.50, 0.17, 0.59, 44, 25, 0.20]
        return [
            (0, "line", d.hook, 1, 1),
            (1.52 if alternate else 1.4, "push", (across, diagonal), 1, 0.4),
            (2.8, "carry", ("low", "waist") if not repeat else ("wing", "guard"), -1, 0),
            (3.5, "load", ("scoop", "fold"), -1, 0),
        ]
    if kind == "signal":
        near = [0.24, 0.38, 0.075, 0.65, -23, -8, 0.15]
        far = [0.49, 0.42, 0.28, 0.51, -36, -18, 0.1]
        # 踊り手は一度目の指の合図を共有します。二度目は息を置くか、引いてから横へ開きます。
        if occurrence and energy < 0.52:
            return [
                (0, "wait", (near, "pocket"), 1, 0),
                (0.48, "snap", (far, "pocket"), 1, 0.55),
                (1.63, "close", ("heart", "drift"), 1, 0.18),
                (2.26, "look", ("center", "pocket"), 1, 0),
                (3.0, "line", d.hook, 1, 1),
            ]
        if occurrence % 3 == 1:
            answer = [0.73, 0.48, 0.05 + 0.13 * energy, 0.30, -33, -11, 0.11]
            return [
                (0, "wait", (near, "waist"), 1, 0),
                (0.48, "snap", (far, "waist"), 1, 0),
                (0.97, "close", ("heart", "waist"), 1, 0),
                (1.62, "extend", (answer, "drift"), 1, 0.78),
                (2.35, "load", ("center", "elbow"), 1, 0),
                (3.0, "line", d.hook, 1, 1),
            ]
        if occurrence and (energy >= 0.8 or occurrence % 3 == 2):
            high = [0.66, 0.31, 0.44 + 0.14 * d.space, 0.34, -28, -16, 0.10]
            return [
                (0, "wait", (near, "waist"), 1, 0),
                (0.48, "snap", (far, "waist"), 1, 0),
                (1.04, "groove", ("guard", "pocket"), 1, 0),
                (1.56, "snap", (high, "wing"), 1, 0.73),
                (2.31, "load", ("elbow", "waist"), 1, 0),
                (3.0, "line", d.hook, 1, 1),
            ]
        return [
            (0, "wait", (near, "waist"), 1, 0),
            (0.48, "snap", (far, "waist"), 1, 0),
            (0.93, "wait", (near, "waist"), 1, 0),
            (1.43, "snap", (far, "waist"), 1, 0),
            (2.21, "load", ("center", "elbow"), 1, 0),
            (3.0, "line", d.hook, 1, 1),
        ]
    if kind == "echo":
        return [
            (0, "float", d.hook, -1, 0.94),
            (1.14, "carry", ("open", "center"), -1, 0),
            (2.15, "sink", ("low", "back"), -1, 0.4),
            (2.99, "snap", ("snap", "elbow"), 1, 0.59),
        ]
    if kind == "answer":
        return [
            (0, "float", d.reply, -1, 0.86),
            (1.25, "carry", ("open", "center"), -1, 0),
            (2, "sink", ("scoop", "back"), 1, 0.3),
            (3 if not alternate else 3.25, "snap", ("snap", "waist"), 1, 0.72),
        ]
    if kind == "invite":
        return [
            (0, "wait", ("drift", "pocket"), 1, 0),
            (1.25, "close", ("heart", "low"), 1, 0.47),
            (2.5, "carry", second, 1, 0.75),
            (3.5, "groove", ("center", "rest"), 1, 0),
        ]
    if kind == "suspend":
        if occurrence % 2:
            return [
                (0, "wait", ("offer", "heart"), -1, 0.53),
                (1.57, "close", ("heart", "drift"), 1, 0.24),
                (3.1, "float", ("wave", "pocket"), 1, 0),
            ]
        return [
            (0, "wait", ("heart", "drift"), -1, 0.62),
            (1.75, "close", ("heart", "center"), 1, 0),
            (3.25, "float", ("offer", "low"), 1, 0),
        ]
    if kind == "rise":
        return [
            (0, "groove", ("elbow", "waist"), 1, 0),
            (0.85, "sink", ("low", "scoop"), 1, 0),
            (2.25, "float", ("high", "reach"), 1, 0.52),
            (3.32, "load", ("fold", "guard"), 1, 0),
        ]
    if kind == "drive":
        return [
            (0, "groove", ("guard", "waist"), 1, 0.75),
            (1.05 + d.foot_focus * 0.56, "groove", ("guard", "waist"), 1, 0),
            (2, "push", ("punch", "elbow"), 1, 0.7),
            (2.95, "close", ("center", "angle"), -1, 0),
        ]
    if kind == "sweep":
        if occurrence % 2:
            return [
                (0, "carry", ("reach", "heart"), 1, 0.23),
                (1.04, "sink", ("scoop", "back"), -1, 0.30),
                (2.17, "load", ("elbow", "waist"), 1, 0),
                (3.0, "line", d.reply, 1, 0.9),
            ]
        return [
            (0, "carry", ("wing", "angle"), 1, 0),
            (1.3, "sink", ("low", "scoop"), -1, 0),
            (2, "load", ("scoop", "pocket"), 1, 0),
            (3.0, "line", d.reply, 1, 0.9),
        ]
    return [
        (0, "carry", ("wing", "heart"), -1, 0),
        (1.15, "close", ("heart", "center"), 1, 0),
        (2.35, "finish", d.hook, 1, 1),
    ]


def _landing_path(kind, side, second, energy, design, repeat):
    # 踊り手は両足を広げる区間と、手の形を残して片脚を引く区間で、異なる足跡をたどります。
    reach = (0.14 + 0.19 * energy) * design.space
    front = (0.13 + 0.16 * energy) * design.space
    a, b = side, second
    width = 0.16
    far = width + reach
    if kind == "switch":
        first = (1.45, a, 0.086, -0.07, 0.082, 0.0)
        if repeat:
            first = (1.57, a, 0.086, 0.06, 0.16 + 0.11 * design.foot_focus, 0.29)
        return [first, (3.32, a, 0.44, 0.14, 0.108, 0.04)]
    if kind == "call":
        return (
            [(3.06, a, width, 0.0, 0.061, 0.03)]
            if repeat
            else [(2.20, a, width + 0.06 + 0.08 * design.space, 0.27, 0.079, 0.016)]
        )
    if kind == "signal":
        return [(1.56, b, width + 0.07, -0.04, 0.065, 0.0), (2.92, a, far, front * 0.68, 0.094, 0.06)]
    if kind in ("invite", "suspend"):
        return (
            []
            if kind == "suspend"
            else [
                (1.0, a, far, 0.12, 0.068, 0.0),
                (2.0, a, width, 0.03, 0.074, 0.05),
                (3.5, b, width + 0.07, -0.10, 0.063, 0.0),
            ]
        )
    if kind == "end":
        return [(1, b, width, -0.075, 0.066, 0.0), (2.15, a, width + 0.035, 0.06, 0.063, 0.0)]
    if kind == "theme" and not repeat:
        return [
            (0.87, a, far, front * 0.78, 0.09, 0.0),
            (1.68, b, -0.012, 0.03, 0.051, 0.0),
            (2.56, b, far * 0.74, -0.12, 0.12, 0.115),
            (3.45, a, width, 0.02, 0.078, 0.0),
        ]
    if kind == "drive":
        lift = (0.158 + design.foot_focus * 0.09) * (0.68 + 0.39 * energy)
        return [
            (0.82, a, width + 0.05, front, 0.12, 0.0),
            (1.42, b, width, 0.03, 0.074, 0.0),
            (2.04, a, far * 0.92, -0.05, 0.078, 0.0),
            (3.46, b, width, 0.09, lift, 0.19),
        ]
    if kind == "answer":
        return [
            (1.0, b, far * 0.86, front, 0.082, 0.0),
            (1.88, a, far, 0.06, 0.077, 0.0),
            (3.0, b, width, -0.02, 0.097, 0.07),
            (3.78, a, width, 0.015, 0.063, 0.0),
        ]
    if kind == "rise":
        return [
            (0.79, a, far, -0.12, 0.075, 0.0),
            (1.75, b, width, front, 0.091, 0.03),
            (2.59, a, width, front * 0.75, 0.115, 0.0),
            (3.38, b, width + 0.095, -0.04, 0.08, 0.0),
        ]
    return [
        (1.15, b, far, front * 0.59, 0.083, 0.04),
        (2.0, a, far * 0.76, -0.12, 0.077, 0.0),
        (3.48, b, width, -0.03, 0.115, 0.10),
    ]


def _steps(plan, p, t, kind, side, other, design, repeat, scale, reach=None, after_switch=False):
    from .accents import _offset, _seconds

    end = p["end"]
    times = plan["score"]["times"]
    total = len(times) - 1
    steps = plan.setdefault("footprints", [])
    previous = max(t, steps[-1]["beat"] if steps else 0.0)
    radius = plan["stage_radius"]
    path = _landing_path(kind, side, other, p["energy"], design, repeat)
    if kind == "rise" and t + 3.8 * scale <= end:
        # 処理は腕が上がる瞬間に空いた足を戻し、両足の間で重心を移す時間を残します。
        duration = _seconds(times, t + 3.8 * scale) - _seconds(times, t)
        if duration < 1.94:
            ticks = (0.8, 1.89, 2.83, 3.8)
            if duration < 1.76:
                ticks = (0.84, 2.12, 3.45) if duration >= 1.53 else (1.0, 2.5, 3.75)
            path = [(tick, *row[1:]) for tick, row in zip(ticks, path)]
    if kind == "echo" and t + 3.75 * scale <= end:
        gap = _seconds(times, t + 2 * scale) - _seconds(times, t + 1.15 * scale)
        if 0.328 <= gap < 0.435:
            # 処理は手を返す拍を残して、体を支える脚が入れ替わる二歩目を遅らせます。
            path = [(tick, *row[1:]) for tick, row in zip((1.0, 2.25, 3.75), path)]
    if (
        kind == "answer"
        and not after_switch
        and t + 3.5 * scale <= end
        and _seconds(times, t + 1.88 * scale) - _seconds(times, t + scale) < 0.45
    ):
        # 腰を左右に往復させる時間が短いとき、演者は足を三度踏み、最後の半拍を肩で取ります。
        path = [(tick, *row[1:]) for tick, row in zip((1.0, 2.25, 3.5), path)]
    for at, foot, width, front, lift, swing in path:
        if after_switch and kind == "answer" and at == 1.0:
            # 腕を返した後の足幅が大きいので、最初の一歩を早めて両足で体を支える時間を残します。
            at = 0.83
        beat = round(t + at * scale, 5)
        if kind == "call" and reach is not None and not repeat:
            # 歌に合わせて手の到達が動いた場合も、顔を向けた後で足が着き、最後に手が来る順序を保ちます。
            beat = max(t + 1.86 * scale, _offset(times, reach, -0.26), reach - 0.53 * scale)
            beat = round(min(beat, reach - 0.23 * scale), 5)
        if beat >= min(end, total) or beat - previous < 0.37:
            continue
        # 踊り手は細かい拍を膝や肩で取り、速い曲では腰を移す時間を残して次の一歩を選びます。
        gap = _seconds(times, beat) - _seconds(times, previous)
        if gap < 0.328 or (kind == "theme" and gap < 0.36):
            continue
        sign = 1 if foot == "l" else -1
        width = 0.16 + (width - 0.16) * p["stride"]
        x = sign * max(0.082, min(0.47, width))
        front *= design.space
        # 左右の足をそれぞれの側に保ち、異なるフレーズが接するときも両脚の届く範囲を守ります。
        fit = min(1.0, (radius - 0.000002) / max(0.01, math.hypot(x, front)))
        air = min((0.96 if lift > 0.155 else 0.63) * min(1.26, scale), beat - previous - 0.06)
        floor = beat - _offset(times, beat, -0.318 if lift > 0.155 else -0.258)
        air = min(2.2, beat - previous - 0.04, max(0.26, air * 0.82, floor))
        steps.append(
            {
                "side": foot,
                "beat": beat,
                "air": round(air, 5),
                "x": round(x * fit, 6),
                "front": round(front * fit, 6),
                "yaw": round(sign * (6.0 + 27 * abs(x)) + p["yaw"] * 0.58, 3),
                "lift": round(lift * (0.78 + 0.27 * design.space), 5),
                "swing": [0.0, swing],
                "pitch": 14.0 if lift > 0.15 else 5.0,
                "transfer": 0.6 if kind == "call" else 0.5,
            }
        )
        if kind == "call":
            steps[-1]["inset"] = 0.0
        if kind == "switch" and repeat and lift > 0.155:
            steps[-1].update(
                air=round(min(1.12 * scale, beat - previous - 0.06), 5),
                transfer=0.37,
                pitch=17.0,
                swing=[-0.12 * sign, swing],
                apex=0.54,
            )
        previous = beat


def _opening(plan, previous, t, lead):
    """踊り手はサビの着点より少し前に反対側の足を横へ出し、両足で姿勢を支えます。"""
    from .accents import _offset

    times = plan["score"]["times"]
    at = _offset(times, t, -0.067)
    start = _offset(times, at, -0.385)
    if start < previous["start"] or not 0.25 <= at - start <= 2.2:
        return
    side = "r" if lead == "l" else "l"
    sign = 1 if side == "l" else -1
    steps = plan["footprints"]
    while steps and steps[-1]["beat"] > start - 0.07 and steps[-1]["beat"] > previous["start"]:
        steps.pop()
    steps.append(
        {
            "side": side,
            "beat": at,
            "air": round(at - start, 5),
            "x": sign * min(0.48, plan["stage_radius"] - 0.03),
            "front": -0.06,
            "lift": 0.087,
            "pitch": 5.0,
            "transfer": 0.50,
            "yaw": sign * 17.0,
        }
    )
    previous["footwork"] = "diagonal"


def _travel(plan, waypoints, return_to=None):
    """計画器は舞台上の通過点を各足の着地点へ加え、支持側の足を置いたまま踏める幅に収めます。"""
    from bisect import bisect_right

    path = plan.get("footprints", [])
    radius = plan["stage_radius"]
    if not path:
        return
    size = max(0.0, min(1.0, (radius - 0.64) / 0.62))
    ready = {}
    for event in [*plan.get("jumps", []), *plan.get("spins", [])]:
        at = event["beat"] - event["prepare"] - event.get("air", 0.0)
        for side in "lr":
            mark = next((f for f in reversed(path) if f["side"] == side and f["beat"] <= at), None)
            if mark:
                ready[mark["beat"]] = at
    times = [p[0] for p in waypoints]
    current = {"l": (0.17, 0.0), "r": (-0.17, 0.0)}
    previous = {}
    carry = 0.0
    for j, step in enumerate(path):
        side = step["side"]
        sign = 1 if side == "l" else -1
        if not j or path[j - 1]["side"] != side or step["beat"] in ready:
            carry = 0.0
        opposite = "r" if side == "l" else "l"
        previous[side] = step
        if return_to and step["beat"] in return_to:
            start = return_to[step["beat"]]
            step.update({name: start[name] for name in ("x", "front", "yaw")})
            current[side] = step["x"], step["front"]
            carry = 0.0
            continue
        # 大きく開いた脚を踏み替えるとき、両足で支える時間を長くします。
        # 速いテンポで既に短い一歩には、これ以上の短縮を加えません。
        if (
            j
            and path[j - 1]["side"] != side
            and math.dist(current["l"], current["r"]) > 0.76
            and step["beat"] - path[j - 1]["beat"] < 0.76
        ):
            from .accents import _offset

            start = _offset(plan["score"]["times"], step["beat"], -0.26)
            air = max(0.24, step["air"] * 0.86, step["beat"] - start)
            step["air"] = min(step["air"], round(air, 5))
        at = ready.get(step["beat"], step["beat"])
        i = min(len(times) - 2, max(0, bisect_right(times, at) - 1))
        f = min(1.0, max(0.0, (at - times[i]) / (times[i + 1] - times[i])))
        f = f * f * (3 - 2 * f)
        _, x0, y0 = waypoints[i]
        _, x1, y1 = waypoints[i + 1]
        x = step["x"] + size * (x0 + (x1 - x0) * f) + carry
        front = step["front"] + size * (y0 + (y1 - y0) * f)
        fixed, depth = current[opposite]
        dx = max(0.16, sign * (x - fixed))
        dy = max(-0.48, min(0.48, front - depth))
        # 同じ脚で踏み直すときは、歩幅が詰まったまま両足先だけが外を向く姿勢を避けます。
        # 旋回と跳躍の準備、指定位置へ戻る足跡はそれぞれ専用の配置を優先します。
        if (
            step["beat"] not in ready
            and dx < 0.26
            and opposite in previous
            and any(0 <= k < len(path) and path[k]["side"] == side for k in (j - 1, j + 1))
        ):
            facing = -sign * previous[opposite]["yaw"]
            current_angle = sign * step["yaw"]
            if 0 <= facing <= 30 and 0 <= current_angle <= 30 and facing + current_angle > 24:
                u = max(0.0, min(1.0, (abs(dy) - 0.155) / 0.155))
                width = 0.31 * (1.0 + 0.15 * u * u * (3.0 - 2.0 * u))
                if math.hypot(fixed + sign * width, depth + dy) <= radius:
                    dx = width
                    step["yaw"] = sign * min(facing, current_angle)
        # 歩幅の上限で一歩目が短くなったとき、同じ脚を引き戻す二歩目の距離を残します。
        shortened = min(dx, math.sqrt(0.84**2 - dy**2))
        carry += sign * (shortened - dx)
        dx = shortened
        x, front = fixed + sign * dx, depth + dy
        if math.hypot(x, front) > radius:
            carry = 0.0
            # 舞台の縁では支持脚の近くへ戻す候補を優先します。
            front = max(-0.32, min(0.32, depth))
            x = sign * min(math.sqrt(radius**2 - front**2) - 0.00001, fixed * sign + 0.24)
        step["x"], step["front"] = current[side] = (round(x, 6), round(front, 6))


def _music(events, start, end, factor, accents):
    """計画器は小節の主な強拍に近い動作を一つ選び、手の到着か腰の沈みを合わせます。"""
    result = [
        (round(start + tick * factor, 5), *entry) for tick, *entry in events if start + tick * factor < end
    ]
    candidates = []
    for cue in accents:
        beat, strength = cue["beat"], cue["strength"]
        if not start < beat < end - 0.25 or strength < 0.55:
            continue
        lower = cue["kind"] in ("kick", "bass", "drum")
        for index, (at, kind, *_) in enumerate(result):
            if not index:
                continue
            distance = abs(beat - at)
            left = result[index - 1][0]
            right = result[index + 1][0] if index + 1 < len(result) else end
            if distance > 0.48 * factor or min(beat - left, right - beat) < 0.4 * factor:
                continue
            if kind in ("flip", "recover") and (lower or distance > 0.14 * factor):
                continue
            upper = kind in ("push", "line", "snap", "float", "carry", "extend", "recall", "flip", "recover")
            if kind in ("look", "extend", "withdraw", "recall") and lower:
                continue
            if not lower and not upper and cue["kind"] not in ("vocal", "melody"):
                continue
            score = strength - 0.54 * distance + (0.23 if lower != upper else 0)
            candidates.append((score, index, beat, lower, strength))
    if candidates:
        _, i, at, lower, strength = max(candidates)
        _, state, pair, side, weight = result[i]
        if lower:
            state = "groove" if state in ("close", "wait") else "sink"
        else:
            weight = max(weight, 0.66 + 0.23 * strength)
        result[i] = (round(at, 5), state, pair, side, weight)
    return result


def _hand(t, kind, pair, side, strength, d, available, delay, phrase, motif, seconds):
    primary, back = pair
    other = "r" if side == "l" else "l"
    key = {
        "beat": t,
        side: list(primary) if isinstance(primary, list) else primary,
        other: list(back) if isinstance(back, list) else back,
        "motif": motif,
        "accent": strength >= 0.68,
        "intensity": round(0.94 + 0.22 * strength, 4),
    }
    # 手が着いた後の長さは次の着点から逆算します。連続する通過点では手を止めません。
    if strength:
        length = (0.21 + 0.49 * d.contrast) * strength * d.hold
        settle = strength * (0.48 + 0.42 * d.contrast)
        # 演者は腕を上げた位置と返した位置で手の形を示し、通過点では腕を運び続けます。
        if strength < 0.68 and motif in ("rise", "echo") and 0.125 <= length * seconds < 0.25:
            length = max(length, 0.20 / seconds)
            settle = max(settle, 0.54)
        if motif in ("theme", "echo") and pair == d.hook:
            length += 0.18
        if kind == "extend":
            length = max(length, 0.65 + 0.19 * d.contrast)
        if strength >= 0.68:
            length = max(length, (0.19 + 0.047 * d.contrast) / seconds)
        if kind == "recall":
            length = min(length, 0.16)
        key.update(
            hold=round(min(length, 0.48 * available), 5),
            settle=round(settle, 4),
        )
    else:
        key.update(flow=0.86 if phrase["style"] in ("jazz", "lyrical") else 0.65, hold=0.0)
    if delay:
        key[other + "_delay"] = round(delay, 5)
    if motif == "spin" and kind == "gather":
        key["hold_space"] = "spin"
        key["flow"] = 0.0
    if d.hook_fingers is not None and pair == d.hook:
        key[side + "_fingers"] = d.hook_fingers
    if motif == "signal" and kind in ("wait", "snap", "extend"):
        key[side + "_fingers"] = d.hook_fingers or "point"
        if kind == "snap" and gesture(primary)[2] > 0.45:
            key[side + "_arc"] = [0.31, 0.04, -0.04]
    if motif == "theme" and kind == "push" and delay:
        key[other + "_delay"] = round(min(0.18 * available, 0.072 / seconds), 5)
    if motif == "call":
        key[side + "_fingers"] = "open" if kind == "extend" and strength else "soft"
        if kind in ("extend", "recall"):
            key[other + "_fingers"] = "soft"
        if kind in ("look", "withdraw"):
            key[side + "_arc"] = [0.095, 0.045, 0.026]
    if kind in ("present", "across"):
        key[side + "_fingers"] = "open"
        key[other + "_fingers"] = "soft"
    for s in (side, other):
        v = gesture(key[s])
        key[s + "_line"] = 0.86 if math.hypot(*v[:3]) > 0.77 else 0.28
        if motif == "spin" and kind == "gather":
            key[s + "_line"] = 0.93
        if kind in ("present", "across"):
            key[s + "_line"] = 0.96 if s == side else 0.7
    if kind in ("sink", "load", "carry"):
        key[side + "_arc"] = [0.14, 0.054, -0.066 if kind == "carry" else 0.06]
    return key


def route_hands(hands):
    """処理は頭上から胸へ向かう手を顔の外に回します。演出担当者が指定した弧を優先します。"""
    for prev, dest in itertools.pairwise(hands):
        for side in "lr":
            if prev["motif"] == "cue" and side + "_arc" in prev:
                continue
            if (prev["motif"], dest["motif"], prev[side], dest[side]) == ("answer", "echo", "snap", "guard"):
                prev[side + "_arc"] = [0.15, 0.02, -0.09]
                continue
            if (
                prev["motif"] == dest["motif"] == "theme"
                and prev["accent"]
                and gesture(dest[side])[0] < -0.45
                and not dest["accent"]
            ):
                prev[side + "_arc"] = [0.14, 0.05, -0.13]
                continue
            # 次の半拍で頭上へ向かう手は、体側まで下ろさずに肩の横を通します。
            if (
                (prev["motif"], prev[side]) in (("invite", "rest"), ("switch", "waist"))
                and dest["beat"] - prev["beat"] <= 0.75
                and gesture(dest[side])[2] > 0.5
            ):
                prev[side] = "open"
            a, b = sorted((gesture(prev[side]), gesture(dest[side])), key=lambda p: p[2])
            if b[2] < 0.38 or a[2] > 0.18:
                continue
            x = a[0] + (b[0] - a[0]) * (0.24 - a[2]) / (b[2] - a[2])
            if x < 0.29:
                arc = prev.setdefault(side + "_arc", [0.0, 0.025, 0.0])
                # 腕が高い位置から胸へ戻る途中に弧を広げすぎると、前腕が急に回ります。
                limit = 0.15 if b[0] > 0.45 and a[2] > -0.2 else 0.33 if a[2] > -0.15 else 0.48
                arc[0] = round(max(arc[0], min(limit, 0.37 - x)), 4)


def compose(plan, intent):
    """計画器は主題の着点を残して、次の応答、足運び、準備姿勢と保持を決めます。"""
    from .accents import _offset, _seconds, place

    options = intent.get("direction", {})
    phrases = plan["phrases"]
    score = plan["score"]
    variation = plan["variation"]
    times = score["times"]
    blocks = []
    path = [(0, 0.0, 0.0)]
    manual = False
    has_chorus = any(q["role"] == "chorus" for q in phrases)
    role_index = {}
    returns = {}
    bar_index = {}
    occurrences = {}
    designs = {}
    steps_back = {}
    for idx, p in enumerate(phrases):
        part = _section(intent, p)
        d = designs[p["start"]] = _design(p["style"], part["direction"])
        custom = part.get("blocks")
        if "blocks" in part and (
            not isinstance(custom, list)
            or not custom
            or any(not isinstance(x, str) or x not in _PURPOSE for x in custom)
        ):
            raise ValueError(
                f"担当者は sections の blocks に {list(_PURPOSE)} の中から小節ごとの動作を並べてください。"
            )
        # 同じ役割の区間が連続する場合も、区間の名前が変わるたびに同じ導入へ戻りません。
        role = p["role"]
        if idx == 0 or phrases[idx - 1]["role"] != role:
            role_index[role] = 0
            returns[role] = returns.get(role, -1) + 1
        last = idx + 1 == len(phrases) or phrases[idx + 1]["role"] != role
        choose_steps = not ({"footwork", "travel", "yaw"} & set(part) or "footwork" in intent)
        manual |= not choose_steps
        start, end = p["start"], p["end"]
        number = role_index[role]
        main = _part(p, number, last, variation)
        if number == 0 and role == "verse" and not has_chorus:
            main = "theme"
        if custom:
            main = custom[bar_index.get(p["name"], 0) % len(custom)]
        if "lead" not in part and role == "chorus":
            p["lead"] = "rl"[(variation + int(main not in ("theme", "sweep", "echo"))) % 2]
        if "bounce" not in part:
            p["bounce"] = 0.68 if main in ("suspend", "end", "call") else 0.83
        p["purpose"] = _PURPOSE[main]
        kinds = []
        length = score["meter"] if 2 <= score["meter"] <= 6 else 4
        starts = list(range(start, end, length))
        # 最後の小節が短い場合、処理は前の小節のうちに踏み替えを済ませて終止の形を保ちます。
        if (
            main == "end"
            and len(starts) > 1
            and end - starts[-1] < length
            and times[end] - times[starts[-1]] < 1.65
        ):
            starts.pop()
        calls = 0
        for i, t in enumerate(starts):
            bar_end = starts[i + 1] if i + 1 < len(starts) else end
            repeat = bool(returns[role] % 2)
            alt = (number + i + returns[role] + variation // 2) % 2 == 1
            bar = bar_index.get(p["name"], 0)
            bar_index[p["name"]] = bar + 1
            if custom:
                kind = custom[bar % len(custom)]
            elif main == "end":
                kind = "end" if bar_end == end else "invite"
            elif main == "call" and i == 1:
                kind = "call"
            elif role == "break" and p["energy"] <= 0.05:
                kind = "suspend"
            elif i == 0:
                kind = main
            elif main == "theme":
                kind = "drive" if repeat and i % 2 else "answer"
                if i > 1:
                    kind = ("echo", "drive", "answer", "sweep")[(i - 2) % 4]
            elif main == "drive":
                kind = "sweep" if alt else "answer"
            elif main == "rise":
                kind = "answer"
            else:
                kind = ("answer", "sweep", "invite", "drive", "rise")[(number + i + variation // 2) % 5]
                if kind == kinds[-1]:
                    kind = "drive" if main == "sweep" else "sweep"
            kinds.append(kind)
            calls = calls + 1 if kind == "call" else 0
            if calls:
                repeat = calls % 2 == 0
            lead = p["lead"]
            if i % 2 and kind not in ("answer", "drive", "call"):
                lead = "r" if lead == "l" else "l"
            other = "l" if lead == "r" else "r"
            factor = (bar_end - t) / 4.0 if kind == "end" else length / 4.0
            count = occurrences.get(kind, 0)
            events = _rhythm(kind, d, alt, repeat, count, p["energy"])
            occurrences[kind] = count + 1
            # サビの直前に手を下ろし、サビ冒頭で顔の前を横切らずに両肘を外へ開けるようにします。
            before_theme = (
                last and t + length >= end and idx + 1 < len(phrases) and phrases[idx + 1]["role"] == "chorus"
            )
            if before_theme and kind == "sweep" and not custom:
                events = [
                    *events[:2],
                    (2.0, "carry", d.reply, -1, 0.42),
                    (3.0, "load", ("elbow", "scoop"), 1, 0),
                ]
            if not custom and role == "break" and p["energy"] <= 0.05:
                events = [(0, "wait", ("drift", "rest"), 1, 1.0)]
            if kind == "end" and times[bar_end] - times[t] < 1.25:
                events = [(1.3, "finish", d.hook, 1, 1)]
            if kind == "theme" and not custom and times[bar_end] - times[t] < 1.54:
                # 手を大きく横切らせるには、頭上の姿勢を見せた後にも腕を運ぶ時間が必要です。
                events = [(1.75 if state == "push" else tick, state, *row) for tick, state, *row in events]
            rows = _music(events, t, bar_end, factor, score.get("accents", []))
            if choose_steps:
                if (
                    i == 0
                    and kind == "theme"
                    and role == "chorus"
                    and idx
                    and not manual
                    and d.space > 0.3
                    and phrases[idx - 1]["energy"] > 0.05
                    and phrases[idx - 1]["motif"].split("/")[-1] != "suspend"
                ):
                    _opening(plan, phrases[idx - 1], t, lead)
                foot_kind = "drive" if kind == "answer" and d.foot_focus > 0.56 else kind
                reach = next((row[0] for row in rows if row[1] == "extend"), None)
                steps = plan.setdefault("footprints", [])
                size = len(steps)
                _steps(
                    plan,
                    p,
                    t,
                    foot_kind,
                    lead,
                    other,
                    d,
                    repeat,
                    factor,
                    reach,
                    after_switch=len(kinds) > 1 and kinds[-2] == "switch",
                )
                if calls and repeat and size and len(steps) > size and steps[-2]["side"] == lead:
                    steps_back[steps[-1]["beat"]] = steps[-2]
            # 各通過点は左右の向きと手前への奥行きを脚長に対する比で指定します。
            x, front = {
                "theme": (0.42, 0.24),
                "drive": (0.31, -0.11),
                "sweep": (-0.37, 0.12),
                "rise": (0.35, -0.16),
                "invite": (0.17, 0.14),
                "suspend": (0.0, 0.0),
                "answer": (-0.36, 0.17),
                "echo": (-0.4, 0.21),
                "signal": (0.24, 0.23),
                "call": (0.0, 0.0) if repeat else (0.11, 0.065),
                "switch": (0.07, 0.0),
                "end": (0.0, 0.0),
            }[kind]
            path.append((bar_end, (1 if lead == "l" else -1) * x * d.space, front * d.space))
            for j, (at, state, pair, sign, strength) in enumerate(rows):
                if kind == "end" and bar_end < end and state == "finish":
                    state, pair = "carry", ("offer", "drift")
                if blocks:
                    gap = at - blocks[-1][0]
                    sec = _seconds(times, at) - _seconds(times, blocks[-1][0])
                    if (
                        kind == "call"
                        and state == "wait"
                        and not repeat
                        and sec < 0.61
                        and blocks[-1][5] >= 0.68
                    ):
                        # 演者が直前の形を見せている場合は、腕を途中で下げずに引き寄せます。
                        continue
                    strong = blocks[-1][5] >= 0.68 and not (kind == blocks[-1][7] == "switch")
                    if gap < 0.32 or sec < (0.453 if strong else 0.30):
                        if j and strength < 0.68:
                            continue
                        if len(blocks) > 1 and (not blocks[-1][5] or (j == 0 and blocks[-1][5] < 0.92)):
                            blocks.pop()
                        elif gap <= 0.015:
                            continue
                blocks.append((round(at, 5), p, state, pair, lead if sign > 0 else other, strength, d, kind))
        p["motif"] = "/".join(kinds)
        role_index[role] += 1
        if choose_steps:
            p["footwork"] = (
                "sway" if not any(start < f["beat"] <= end for f in plan["footprints"]) else "diagonal"
            )
            p["travel"] = [0, 0]
    # 処理は演者のために作った足跡と、見せ場の準備用に追加した足跡を区別します。
    original_steps = tuple(plan.get("footprints", ()))
    blocks, reserved = place(plan, intent, blocks, designs)
    # 別に指定された跳躍や旋回が途中の足跡を上書きした場合、処理は古い位置を復元しません。
    return_to = {}
    prior = {}
    steps = plan.get("footprints", [])
    for j, step in enumerate(steps):
        if j >= 2:
            prior[steps[j - 2]["side"]] = steps[j - 2]
        if j and steps_back.get(step["beat"]) is steps[j - 1] and step["side"] in prior:
            origin = prior[step["side"]]
            return_to[step["beat"]] = origin
            if manual:
                step.update({name: origin[name] for name in ("x", "front", "yaw")})
    if not manual:
        _travel(plan, path, return_to)
    _carry_into_steps(blocks, times, reserved)
    body = {}
    hands = []
    for i, (at, phrase, state, pair, side, strength, design, kind) in enumerate(blocks):
        prev = blocks[i - 1][0] if i else 0
        after = blocks[i + 1][0] if i + 1 < len(blocks) else len(times) - 1
        gap = after - at
        seconds = times[int(at) + 1] - times[int(at)]
        # 旋回前は胸の前を大きく横切り、その後は反対側へ開きます。
        # 片手を高く運ぶ間、反対の手を胸に置くと正面で二つの前腕が重なりにくくなります。
        if kind == "drive" and state == "push":
            if i + 1 < len(blocks) and blocks[i + 1][7] == "spin":
                state, pair = (
                    "across",
                    (
                        [-0.327, 0.801, 0.343, 0.28, -44, -12, 0.06],
                        [-0.061, 0.409, -0.189, 0.61, 12, 7, 0.18],
                    ),
                )
            elif phrase["style"] == "hiphop":
                # 指を握れない骨格でも、前の腕と引いた側の肘が正面で重ならない向きにします。
                pair = ([0.665, 0.68, 0.23, 0.30, 24, -5, 0.81], "guard")
            else:
                state, pair = "present", ([0.75, 0.409, 0.41, 0.42, -55, -8, 0.09], "heart")
        delay = min(0.054 / seconds, 0.18 * gap) if i else 0
        hand = _hand(at, state, pair, side, strength, design, gap, delay, phrase, kind, seconds)
        if state == "finish":
            hand.update(hold=round(gap, 5), settle=0.92)
        hands.append(hand)
        if state in ("upright", "reprise", "flip", "recover"):
            _switch_pose(body, hand, state, side, gap, design)
            continue
        power = phrase["energy"] * (0.56 if kind == "suspend" else 1.0)
        advance = min(0.30 * (at - prev), 0.115 / seconds)
        if state in ("draw", "exchange"):
            # 顔が向きを変える時刻だけを早め、腰の沈みと移動は従来の踏み替えを保ちます。
            gaze_at = at - (0.68 if state == "draw" else 0.63) * advance
            _body(body, at, "groove", side, design, power, strength >= 0.68, advance, gaze_at=gaze_at)
            _exchange(body, hand, state, side, design, gap, advance, seconds)
            continue
        _body(body, at, state, side, design, power, strength >= 0.68, advance)
        if i and blocks[i - 1][2] == "exchange":
            body[at]["gaze"] = -12.0 if side == "r" else 12.0
        # 跳ぶ前に同じ構えが二度続く場合だけに絞り、短い助走に首振りを詰め込みません。
        if (
            kind == "drive"
            and state == "groove"
            and 0 < i < len(blocks) - 2
            and blocks[i - 1][2:5] == (state, pair, side)
            and blocks[i + 1][2] == "push"
            and blocks[i + 2][7] in ("jump", "hit")
            and _seconds(times, at) - _seconds(times, prev) >= 0.72
            and _seconds(times, after) - _seconds(times, at) >= 0.30
        ):
            _prepare_release(body, hand, side, design, prev, advance)
        if state == "extend" and strength and i and blocks[i - 1][2] != "look":
            # 高速の区間では途中の手の着点を省いても、顔が足より先に向きを変えるようにします。
            look = max(prev + 0.15 * (at - prev), _offset(times, at, -0.45))
            body.setdefault(round(look, 5), {"beat": round(look, 5)})["gaze"] = (1 if side == "l" else -1) * (
                25 + 10 * design.space
            )
        if (kind, state) in (("echo", "sink"), ("rise", "float")) and 0 < strength < 0.68:
            # 開いた腕を引き始める前に、腰と胸が同じ側に残る時間を確保します。
            stop = at + min(hand["hold"] * 0.54, 0.106 / seconds, gap * 0.21)
            _body(body, stop, state, side, design, power, False, 0.0)
        if strength >= 0.68:
            stop = at + min(hand["hold"] * 0.84, 0.45 * gap)
            _body(body, stop, state, side, design, power, True, 0.0)
            if state != "extend":
                body[round(stop, 5)].update(gaze=0.0, nod=0.0)
            if kind == "lunge" and state == "sink":
                # 視線の向きは頭の向きで近似します。踏み込む側を見てから指を残して正面に戻ります。
                look = round(at - advance, 5)
                body[look]["gaze"] = (1 if side == "l" else -1) * (17.0 + 16.0 * design.space)
                body[round(at, 5)]["gaze"] *= 0.64
                # 深い踏み込みでは胸の傾きに頭が追従します。顔を返すときの追加の首の傾きを抑えます。
                for key in (at, stop):
                    body[round(key, 5)]["roll"] *= 0.1
            if kind == "jump" and state == "flight":
                # 膝が着地を受けるとき、手が高い位置にあるうちに肩を下ろし始めます。
                body[round(stop, 5)].update(l_shrug=-5.0, r_shrug=-5.0)
    plan["hands"] = hands
    plan["body"] = [body[t] for t in sorted(body)]
    plan["phrasing"] = "staged"
    plan["direction"] = options
    if not manual and original_steps:
        from .accents import articulate_steps

        articulate_steps(plan, original_steps, reserved)
