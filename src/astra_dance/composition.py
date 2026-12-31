"""振付担当者はサビの短い動きから案を作り、初回と再演で残す部分を選びます。"""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from pathlib import Path

from . import io
from .accents import _seconds
from .plan import gesture, section_index, validate_plan
from .validation import validate

# 各組は演者が相手に伝える動作、予備動作、着点、手を引くときの形、指の順です。
ACTIONS = {
    "send": ("相手へ合図を送る", ["snap", "heart"], ["star", "center"], ["reach", "heart"], "point"),
    "invite": ("相手を手前へ招く", ["heart", "low"], ["offer", "wing"], ["wave", "heart"], "open"),
    "open": ("両腕を開いて相手を迎える", ["heart", "heart"], ["high", "open"], ["open", "wing"], "open"),
    "cut": ("ためらいを振り切る", ["guard", "elbow"], ["open", "guard"], ["angle", "snap"], "fist"),
}
DEFAULT_ACTION = {
    "kpop": "cut",
    "hiphop": "cut",
    "lyrical": "open",
    "jazz": "open",
    "idol": "invite",
    "pop": "send",
}
PROTECTED = {"jump", "spin", "cue", "hit"}


def _move(at, pose, hands=None, **modifiers):
    row = {"at": at, "pose": pose}
    if hands is not None:
        row["hands"] = hands
    return {**row, **modifiers}


def _drafts(action):
    _, start, _, reply, _ = ACTIONS[action]
    # 2.5 拍の共通の着点へ、片方は歩いて、もう片方は顔から近づきます。
    steps = [
        _move(0, "open", ["star", "elbow"], opposite=True, look="front", effort="hold", hold=[0.38, 0.06]),
        _move(0.86, "groove", start, opposite=True, look="front", effort="tap", attack=-0.56),
        _move(1.5, "coil", ["guard", "center"], look="side", path="outside", attack=0.54, hold=[0.15, 0]),
        _move(2.5, "reach", "theme", look="side", effort="hold"),
        _move(3.32, "rebound", look="front"),
        _move(
            4,
            "sweep",
            reply,
            look="front",
            effort="tap",
            path="under",
            lag=0.12,
            attack=0.61,
            hold=[0.22, 0.02],
        ),
        _move(4.75, "low", ["low", "offer"], opposite=True, attack=-0.47),
        _move(5.55, "rise", ["open", "snap"], effort="tap", path="outside", attack=0.53, hold=[0.28, 0.03]),
        _move(6.5, "open", ["open", "high"], look="front", effort="hold"),
        _move(7.55, "return", ["elbow", "heart"], opposite=True),
    ]
    eyes = [
        _move(0, "notice", ["heart", "wing"], look="side", effort="suspend"),
        _move(0.76, "coil", opposite=True, look="front"),
        _move(
            1.48,
            "pull",
            ["guard", "heart"] if action == "send" else start,
            look="side",
            effort="tap",
            path="outside",
        ),
        _move(2.5, "reach", "theme", look="front", effort="hold"),
        _move(3.34, "low", ["scoop", "offer"], path="outside"),
        _move(4, "rise", ["open", "star"], effort="suspend", hold=[0.09, 0.34], lag=0.08, path="outside"),
        _move(4.9, "rebound", opposite=True, look="front"),
        _move(5.36, "pull", ["elbow", "guard"], opposite=True, effort="tap"),
        _move(6.15, "sweep", reply, opposite=True, path="under"),
        _move(7.25, "return", ["heart", "wing"], look="front", effort="suspend"),
    ]
    if action == "cut":
        steps[5].update(hands=["angle", "punch"], effort="snap")
        eyes[5].update(hands=["high", "star"], fingers="fist")
    elif action == "invite":
        eyes[5].update(hands=["wave", "wave"], fingers="open")
        steps[2].update(hands=["wave", "center"], look="front")
    elif action == "open":
        steps[2].update(hands=["scoop", "scoop"])
        steps[8].update(hands=["high", "wing"], effort="suspend")
    return {
        "step": {
            "idea": "演者は足で短い音を刻み、胸に引いた手を一度で伸ばしてから視線を客席に戻します。",
            "lead": "hips",
            "moves": steps,
            "feet": {"pulses": [0.7, 1.46, 2.32, 4.45, 5.23, 6.35, 7.38], "spring": 1.12},
        },
        "look": {
            "idea": "演者は先に相手を見て、胸を開き、片手を出した後で両腕をそろえ、反対へ返します。",
            "lead": "eyes",
            "moves": eyes,
            "feet": {"pulses": [1.08, 2.04, 3.47, 4.8, 5.45, 6.08, 7.68], "spring": 0.86},
        },
        "travel": _travel(start, reply),
    }


def _travel(start, reply):
    # 演者は足を上げ、肘を残して胸を引いてから主題を見せます。胴の角度は右手が主役のときの値です。
    return {
        "idea": "演者は踏み替えながら脇を開き、片手を胸に残して逆の手を送り、肩を返します。",
        "written_for": "r",
        "lead": "hips",
        "moves": [
            _move(
                0,
                "groove",
                ["heart", "low"],
                look="front",
                elbows=[0.58, 0.21],
                effort="tap",
                body={"lean": -6, "rib_side": -4, "turn": -13, "hinge": 5},
            ),
            _move(
                0.58,
                "rebound",
                ["angle", "waist"],
                opposite=True,
                effort="snap",
                attack=0.55,
                body={"lean": 14, "rib_side": 10, "turn": 18, "drop": 0.012},
            ),
            _move(
                1.24,
                "sweep",
                ["open", "heart"],
                lead="chest",
                lag=0.1,
                hold=[0.13, 0],
                body={"lean": -13, "rib_side": -8, "turn": -16, "drop": 0.045},
            ),
            _move(
                1.88,
                "coil",
                start,
                lead="eyes",
                effort="tap",
                elbows=[0.92, 0.53],
                path="outside",
                body={"drop": 0.116, "hinge": 5, "lean": 9, "rib_side": 7, "turn": -20, "nod": 4},
            ),
            _move(
                2.5,
                "reach",
                "theme",
                look="front",
                effort="hold",
                attack=-0.28,
                lag=-0.07,
                body={"lean": -13, "rib_side": -8, "roll": 2, "drop": -0.015, "hinge": 0, "nod": -3},
            ),
            _move(
                3.32,
                "rebound",
                ["wing", "guard"],
                opposite=True,
                lag=0.07,
                path="under",
                body={"turn": 8, "drop": 0.061, "lean": 12, "rib_side": 8},
            ),
            _move(
                4.06,
                "low",
                ["low", "offer"],
                opposite=True,
                look="side",
                lead="chest",
                body={"turn": -27, "lean": -10, "rib_side": -7, "drop": 0.14, "hinge": 7},
            ),
            _move(
                4.86,
                "rise",
                ["star", "angle"],
                opposite=True,
                look="front",
                effort="snap",
                hold=[0.19, 0.025],
                body={"lean": -14, "rib_side": -10, "turn": 17, "drop": 0.012},
            ),
            _move(5.61, "pull", ["guard", "center"], elbows=[0.88, 0.36], lead="chest", attack=0.58),
            _move(6.42, "sweep", reply, look="front", effort="suspend", lag=0.095, hold=[0.23, 0.05]),
            _move(7.36, "return", ["elbow", "wing"], opposite=True, path="under"),
        ],
    }


def _score_travel(plan, guide):
    """計画器は元の歩幅と着地の順から膝を上げる音と、手足を対角に伸ばせる音を選びます。"""
    from .foot_composition import swing_choices
    from .interpretation import _clock

    take = guide["takes"]["travel"]
    scene = next(row for row in guide["scenes"] if row["beats"] == guide["focus"])
    clock = _clock(take, scene)
    offers = swing_choices(plan, clock)
    moves = take["moves"]
    times = plan["score"]["times"]
    selected = []
    lifts = []

    def pick(left, right, count, kind, power, *, other=False):
        options = [
            r
            for r in offers
            if left <= r["at"] <= right
            and (kind != "sweep" or r["sweep"])
            and (not other or r["side"] != scene["side"])
            and all(abs(_seconds(times, r["beat"]) - _seconds(times, s["beat"])) >= 0.6 for s in selected)
        ]
        if not options:
            return
        row = min(options, key=lambda r: abs(r["at"] - count))
        leg = "lead" if row["side"] == scene["side"] else "other"
        lifts.append({"at": row["at"], "kind": kind, "power": power, "leg": leg})
        selected.append(row)
        return row

    # 主題の手は変えません。主題の音に遊脚が合わないときは、次に立ち上がる動作で脚を見せます。
    beat = _seconds(times, clock.hit)
    near = [r["at"] for r in offers if abs(_seconds(times, r["beat"]) - beat) <= 0.09]
    leg = pick(min(near), max(near), clock.count, "sweep", 0.88, other=True) if near else None
    line = next(m for m in moves if m.get("hands") == "theme")
    if leg is None:
        line = next(m for m in moves if m["pose"] == "rise")
        leg = pick(4.48, 5.12, line["at"], "sweep", 0.88)
        if leg:
            # 演者は振り出す前に一度腰を沈め、離地後の短い時間に腕が重ならないようにします。
            low = next(m for m in moves if m["pose"] == "low")
            low["at"] = min(low["at"], max(3.83, round(leg["at"] - 0.72, 6)))
            line.update(
                at=round(leg["at"] + 0.045, 6),
                opposite=leg["side"] == scene["side"],
                hands=[[0.8, 0.12, 0.56, 0.28, 19, -7, 0.11], "pocket"],
                lines=[1.0, 0.41],
                attack=0.46,
                lag=0.085,
                fingers="open",
                hold=[0.28, 0.06],
            )
    if leg:
        # 演者は上げる脚と反対に胸を傾けます。処理は右手が主役の案を基準に左右を変換します。
        sign = 1 if leg["side"] == scene["side"] else -1
        line["body"].update(lean=16 * sign, bank=6 * sign, rib_side=11 * sign, roll=4 * sign)
        take["idea"] = "演者は片脚を横へ振り出し、支える脚の上で胸を傾け、反対の手で合図します。"
    pick(0.36, 1.45, 0.58, "knee", 0.76)
    pick(5.71, 7.24, 6.42, "heel" if leg else "knee", 0.81)
    if lifts:
        take["feet"] = {"prepare": True, "lifts": sorted(lifts, key=lambda r: r["at"])}
    else:
        take["idea"] = "演者は足運びを保ち、胸の傾きと肩の返しで強い音を見せます。"


def _study(report, guide):
    """計画器は映像で見えた伸縮と部位の順を試写用の仮説に変換します。"""
    change = report.get("expansion") if isinstance(report, dict) else None
    if not isinstance(change, dict) or change.get("status") not in ("review", "rejected"):
        raise ValueError("担当者は --study に expansion を含む analyze-reference の出力を指定してください。")
    if change["status"] == "rejected":
        return {"status": "rejected", "reason": change.get("reason"), "review": change.get("review")}

    def number(value):
        return type(value) in (int, float) and isfinite(value)

    reach = change.get("arm_reach")
    hip = change.get("hip_low_lead_s")
    feet = change.get("ankle_wide_lead_s")
    if (
        not isinstance(reach, list)
        or len(reach) != 2
        or not all(number(t) and t >= 0 for t in reach)
        or any(v is not None and (not number(v) or v <= 0) for v in (hip, feet))
    ):
        raise ValueError(
            "担当者は比較用の元の計測値を確認し、必要なら analyze-reference を再実行してください。"
        )
    # 計画器は足から動く案を基にして、手を寄せる方法と腰が動く順序を変えます。
    proposal = deepcopy(guide["takes"]["step"])
    extend = reach[1] > reach[0]
    lead = "hips" if hip is not None or feet is not None else "chest"
    proposal["lead"] = lead
    proposal["idea"] = (
        "演者は肘を外に残したまま手を胸へ寄せ、主題で片腕を伸ばします。"
        if extend
        else "演者は腕を下の空間へ長く出し、肩を返して左右の手を離します。"
    )
    if lead == "hips":
        proposal["idea"] += "演者は手が届く前に膝で体重を受け、胸を起こします。"
    moves = proposal["moves"]
    for index in (2, 6):
        crouch, open_up = moves[index], moves[index + 1]
        crouch.update(
            hands=["heart", "center"] if extend else ["low", "offer"],
            elbows=[0.91, 0.47] if extend else [0.31, 0.24],
            look="side",
            lead=lead,
            effort="tap",
            attack=0.44,
            hold=[0.12, 0.03],
            path="outside",
        )
        if hip is not None:
            crouch.update(pose="low", body={"drop": 0.117, "hinge": 5, "nod": 6})
        open_up.update(lead="chest", attack=-0.38, lag=-0.085 if extend else 0.116)
    if feet is not None:
        proposal["feet"]["pulses"] = [0.7, 1.34, 2.15, 4.45, 5.2, 6.35, 7.38]
    guide["takes"]["study"] = proposal
    return {
        "status": "review",
        "take": "study",
        "observation": deepcopy(change),
        "median_people": report.get("median_people"),
        "usable_fraction": report.get("usable_fraction"),
        "camera": deepcopy(report.get("camera")),
        "hypothesis": proposal["idea"],
        "review": "担当者は映像で同じ人物とカメラ移動を確かめ、同じ音で step と study を見比べてから採否を決めてください。",
    }


def _runs(plan):
    groups = []
    for sec in plan["score"]["sections"]:
        if groups and groups[-1]["role"] == sec["role"]:
            groups[-1]["end"] = sec["end"]
        else:
            groups.append({k: sec[k] for k in ("name", "role", "start", "end")})
    return groups


def _focus(plan, focus):
    n = len(plan["score"]["times"]) - 1
    if n < 4:
        raise ValueError("担当者は振り付けを試すために、4 拍以上の拍時刻表を指定してください。")
    if focus is not None:
        a, b = focus
        if not (0 <= a < b <= n and 4 <= b - a <= 16):
            raise ValueError(f"担当者は曲の 0～{n} 拍の中で、4～16 拍の試作区間を指定してください。")
        return a, b
    runs = [g for g in _runs(plan) if g["role"] == "chorus" and g["end"] - g["start"] >= 4]
    if runs:
        return runs[0]["start"], min(runs[0]["end"], runs[0]["start"] + 8)
    best = max(plan["phrases"], key=lambda p: (p["end"] - p["start"] >= 4, p["energy"]))
    a = min(n - min(n, 8), best["start"])
    return a, min(a + 8, n)


def _arrival(plan, start, end):
    wanted = start + (end - start) * 0.3125

    def middle(t):
        return start + (end - start) * 0.15 <= t <= start + (end - start) * 0.61

    cues = [h["beat"] for h in plan["hands"] if h.get("motif") == "cue" and middle(h["beat"])]
    if cues:
        return min(cues, key=lambda t: abs(t - wanted))
    accents = [x for x in plan["score"].get("accents", []) if middle(x["beat"])]
    if accents:
        return max(
            accents,
            key=lambda x: (
                x.get("kind") in ("vocal", "melody"),
                x.get("strength", 1.0),
                -abs(x["beat"] - wanted),
            ),
        )["beat"]
    return round(2 * wanted) / 2


def _layout(plan, start, end, hit, side):
    groups = _runs(plan)
    section = next(g for g in groups if g["start"] <= start < g["end"])
    result = []
    # 演者は主題の前に構えを短く見せ、全体が戻るときも同じ音で手を止めます。
    verse = next(
        (g for g in groups if g["role"] == "verse" and g["end"] <= start and g["end"] - g["start"] >= 8), None
    )
    if verse:
        a = verse["start"] + 4
        result.append(
            {
                "beats": [a, a + 4],
                "part": [0, 4],
                "purpose": "予告",
                "hit": a + 2.5,
                "side": side,
                "power": 0.58,
                "feet": "keep",
            }
        )
    result.append({"beats": [start, end], "purpose": "主題", "hit": hit, "side": side})
    if section["role"] == "chorus":
        offset = start - section["start"]
        for run in groups:
            a = run["start"] + offset
            b = a + end - start
            if run["role"] != section["role"] or run["start"] < end or b > run["end"]:
                continue
            at = a + (hit - start)
            cue = _arrival(plan, a, b)
            if any(h["beat"] == cue and h.get("motif") == "cue" for h in plan["hands"]):
                at = cue
            result.append(
                {
                    "beats": [a, b],
                    "purpose": "再演",
                    "hit": round(at, 6),
                    "side": side,
                    "power": 1.08,
                    "reply": "answer",
                }
            )
        # 長い最後のサビでは主題を繰り返し過ぎないよう、前半の動作だけを引用します。
        if (
            len(result) > 2
            and result[-1]["purpose"] == "再演"
            and result[-1]["beats"][1] - result[-1]["beats"][0] >= 7
        ):
            row = result[-1]
            if sum(r["purpose"] == "再演" for r in result) > 1:
                row.update(
                    part=[0, 4], beats=[row["beats"][0], row["beats"][0] + 4], purpose="短い再演", feet="keep"
                )
                if row["hit"] >= row["beats"][1]:
                    row["hit"] = row["beats"][0] + 2.5
                row.pop("reply")
    return result


REPLIES = {
    "answer": "演者は合図を残し、顔を向けて返事を聞きます。",
    "insist": "演者は同じ合図を見せ、肘を強く引き、胸を起こしてもう一度相手に手を出します。",
    "withdraw": "演者は伸ばした手に少し遅れて顔を戻し、引きかけた手を胸元に残します。",
    "mirror": "演者は合図を反対の手で返します。",
}


def _reprises(plan, guide, repeats):
    """計画器は担当者が指定した再演を初回と同じ長さで、曲順に配置します。"""
    start, end = guide["focus"]
    original = next(row for row in guide["scenes"] if row["beats"] == guide["focus"])
    result = [row for row in guide["scenes"] if row["beats"][0] <= start]
    limit = len(plan["score"]["times"]) - 1
    for location, action in repeats:
        try:
            a = float(location)
        except (TypeError, ValueError) as error:
            raise ValueError("担当者は再演が始まる位置を曲の先頭から数えた拍で指定してください。") from error
        b = round(a + (end - start), 6)
        if not result[-1]["beats"][1] <= a < b <= limit:
            raise ValueError(
                f"担当者は --reprise の開始を {result[-1]['beats'][1]:g} 拍以降とし、"
                f"初回と同じ {end - start:g} 拍分が曲の {limit:g} 拍目までに収まるようにしてください。"
            )
        if action not in REPLIES:
            raise ValueError(f"担当者は再演方法に {list(REPLIES)} から一つを指定してください。")
        side = original["side"]
        row = {
            "beats": [a, b],
            "purpose": REPLIES[action],
            "side": side,
            "hit": round(a + original["hit"] - start, 6),
        }
        if action == "mirror":
            row["side"] = "l" if side == "r" else "r"
        else:
            row["reply"] = action
        result.append(row)
    guide["scenes"] = result


def new_design(
    plan, *, focus=None, hit=None, action=None, side=None, concept=None, character=None, reprises=None
):
    """処理は手元の計画を保存し、担当者が二つの案と再演を別々に編集できるようにします。"""
    validate_plan(plan)
    start, end = _focus(plan, focus)
    part = plan["phrases"][section_index(plan, start)]
    explicit = action is not None
    action = action or DEFAULT_ACTION[part["style"]]
    if action not in ACTIONS:
        raise ValueError(f"担当者は演者の行動に {list(ACTIONS)} から一つを指定してください。")
    if hit is None:
        hit = _arrival(plan, start, end)
    if not start < hit < end:
        raise ValueError("担当者は見せる拍を、試作の開始拍より後、終了拍より前に指定してください。")
    held = next((h for h in plan["hands"] if h["beat"] == hit and h.get("motif") in PROTECTED), None)
    verb, _, hands, _, fingers = ACTIONS[action]
    if not explicit:
        direction = plan.get("direction", {})
        hands = direction.get("hook", hands)
        fingers = direction.get("hook_fingers", fingers)
    if held:
        side = side or max("lr", key=lambda k: max(gesture(held[k])[0], gesture(held[k])[2]))
        hands = [held[side], held["r" if side == "l" else "l"]]
        fingers = held.get(side + "_fingers", fingers)
    side = side or part["lead"]
    guide = {
        "schema": "astra.design/1",
        "base_id": io.fingerprint(plan),
        "character": plan.get("character", "") if character is None else character,
        "concept": plan.get("concept", "") if concept is None else concept,
        "aim": f"演者は {hit} 拍で{verb}動作を見せます。",
        "focus": [start, end],
        "theme": {"hands": deepcopy(hands), "fingers": fingers, "hold": 0.43},
        "takes": _drafts(action),
        "scenes": _layout(plan, start, end, hit, side),
        "decision": {"chosen": None, "keep": "", "change": "", "reason": ""},
    }
    if reprises:
        _reprises(plan, guide, reprises)
    _score_travel(plan, guide)
    validate(guide, "design")
    return guide


def song_map(plan, design):
    """処理は拍と時刻を対応させ、既存の合図と試作する箇所を隣に表示します。"""
    from .listening import listening_map

    score = plan["score"]
    times = score["times"]
    rows = []
    for g in _runs(plan):
        a, b = g["start"], g["end"]
        spans = [[p["start"], p["end"], p["name"]] for p in plan["phrases"] if a <= p["start"] < b]
        locked = [h["beat"] for h in plan["hands"] if a <= h["beat"] < b and h.get("motif") in PROTECTED]
        music = [
            [x["beat"], x.get("kind", "beat"), x.get("strength", 1)]
            for x in score.get("accents", [])
            if a <= x["beat"] < b
        ]
        scenes = [r["purpose"] for r in design["scenes"] if a <= r["beats"][0] < b]
        rows.append(
            {
                "role": g["role"],
                "beats": [a, b],
                "seconds": [times[a], times[b]],
                "sections": spans,
                "accents": music,
                "protected": locked,
                "scenes": scenes,
            }
        )
    start, end = design["focus"]
    return dict(
        focus_seconds=[round(_seconds(times, k), 4) for k in (start, end)],
        sections=rows,
        **listening_map(plan, design),
    )


def start_session(root, plan, *, study=None, **choices):
    from .vocabulary import vocabulary

    design = new_design(plan, **choices)
    observation = _study(study, design) if study is not None else None
    validate(design, "design")
    mapping = song_map(plan, design)
    if observation is not None:
        mapping["study"] = observation
    dest = io.available(root)
    dest.mkdir()
    io.write(dest / "base.json", plan)
    io.write(dest / "design.json", design)
    io.write(dest / "song.json", mapping)
    io.write(dest / "vocabulary.json", vocabulary())
    return {
        "directory": str(root),
        "design": "design.json",
        "map": "song.json",
        "vocabulary": "vocabulary.json",
        "focus": design["focus"],
        "seconds": mapping["focus_seconds"],
        "takes": list(design["takes"]),
        "scenes": design["scenes"],
        "study": observation["status"] if observation is not None else None,
        "next": "担当者は design.json で狙いと動作を編集し、rehearse で同じ音に二つの案を合わせてください。",
    }


def load_session(directory):
    root = Path(directory)
    plan = io.read(root / "base.json")
    design = io.read(root / "design.json")
    validate(design, "design")
    if io.fingerprint(plan) != design["base_id"]:
        raise ValueError(
            "設計時の計画と base.json が異なります。担当者は同じ作業フォルダーの元の計画に戻すか、変更後の計画から design を実行してください。"
        )
    return validate_plan(plan), design


def compile_design(plan, design, *, take=None, decision=None, preserved=None):
    """担当者は試写した案か、作業中の案名を選び、同じ計画から完成候補を作ります。"""
    from .interpretation import arrange

    validate(design, "design")
    if design["base_id"] != io.fingerprint(plan):
        raise ValueError("担当者は設計表を作ったときの計画を指定してください。")
    chosen = design["decision"] if decision is None else decision
    name = take if take is not None else chosen.get("chosen")
    if name == "base":
        return deepcopy(plan)
    if not isinstance(name, str) or name not in design["takes"]:
        raise ValueError(
            f"担当者は試写を見て {list(design['takes'])} または元の計画 base を選び、--take か decision.chosen に記入してください。"
        )
    result = deepcopy(plan)
    result.update(concept=design["concept"], character=design["character"])
    notes = arrange(result, design, name, preserved=preserved)
    windows = result.get("composition", {}).get("swing_windows", [])
    for row in notes:
        if "swing" in row:
            windows.append([*row["beats"], row["swing"]])
    result["composition"] = {
        "base_id": design["base_id"],
        "aim": design["aim"],
        "take": name,
        "idea": design["takes"][name]["idea"],
        "scenes": notes,
        "swing_windows": windows,
    }
    return validate_plan(result)


def pending_changes(plan):
    """処理は計画器が適用できなかった指示を返します。担当者は試写で各変更の要否を判断します。"""
    issues = []
    for row in plan.get("composition", {}).get("scenes", []):
        scene = row["beats"]
        theme = row.get("theme", {})
        if theme.get("source") == "blocked":
            issues.append(
                {
                    "scene": scene,
                    "beat": theme["beat"],
                    "kind": "theme",
                    "reason": "計画器は既存の合図か支えを残しました。担当者は主題の hit をその前後に移してください。",
                }
            )
        for beat in row["omitted"]:
            issues.append(
                {
                    "scene": scene,
                    "beat": beat,
                    "kind": "hands",
                    "reason": "手の着点が近すぎます。担当者は狙いに残す方の at を決め、もう一方を動かすか省いてください。",
                }
            )
        for field in ("lifts", "rhythm", "body_changes"):
            for entry in row.get(field, []):
                if entry["status"] == "skipped":
                    details = entry.copy()
                    if "kind" in details:
                        details["move"] = details.pop("kind")
                    issues.append(dict(scene=scene, kind=field, **details))
    return issues


def choose(directory, *, take=None, manifest=None, preserved=None):
    plan, design = load_session(directory)
    expected = None
    decision = design["decision"]
    if manifest is not None:
        if take is not None:
            raise ValueError("担当者は採用する案を --take と --decision のどちらか一方で指定してください。")
        record = io.read(manifest)
        if not isinstance(record, dict) or record.get("schema") != "astra.rehearsal/1":
            raise ValueError(
                "担当者は試写ページが保存した decision.json または記入した manifest.json を --decision に指定してください。"
            )
        decision = record.get("decision")
        if not isinstance(decision, dict) or not decision.get("chosen"):
            raise ValueError(
                "担当者は試写後に manifest.json の decision.chosen に採用する案名を記入してください。"
            )
        tried = record.get("takes")
        matches = (
            [
                row.get("plan_id")
                for row in tried
                if isinstance(row, dict) and row.get("name") == decision["chosen"]
            ]
            if isinstance(tried, list)
            else []
        )
        if len(matches) != 1 or not matches[0]:
            raise ValueError("担当者は試写した案名を decision.chosen に記入してください。")
        expected = matches[0]
    result = compile_design(plan, design, take=take, decision=decision, preserved=preserved)
    if expected is not None and io.fingerprint(result) != expected:
        raise ValueError(
            "試写後に計画が変わりました。担当者は同じ設計表で rehearse をやり直すか、未試写の変更を含む場合は --take を使ってください。"
        )
    if (take or decision.get("chosen")) == "base":
        return result
    if decision.get("chosen") == result["composition"]["take"]:
        note = {k: decision[k] for k in ("keep", "change", "reason") if decision.get(k)}
        if not all(isinstance(value, str) for value in note.values()):
            raise ValueError(
                "担当者は decision の keep、change、reason に試写の所見を文章で記入してください。"
            )
        if note:
            result["composition"]["decision"] = note
    if expected:
        result["composition"]["rehearsed_plan_id"] = expected
    return result
