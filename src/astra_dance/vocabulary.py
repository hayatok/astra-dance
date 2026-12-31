"""設計表を編集する担当者は、手の形と身体の指示の単位、符号、入力範囲を項目別に調べられます。"""

from .phrasing import BOUNDS
from .plan import GESTURE_LIMITS, GESTURES

# 処理は正面を向く演者を基準とします。説明は正の値を与えたときの効果です。
POSITIVE = {
    "lean": "演者は上体を自分の左に傾けます。骨盤には逆向きの回転も加わります。",
    "pitch": "演者は上体を前へ倒します。",
    "turn": "演者は胸を自分の左へ向けます。",
    "gaze": "演者は顔を自分の左へ向けます。処理は瞳を直接制御しません。",
    "drop": "演者は腰を下げます。処理は通常の弾みと合わせて脚が届く高さに調整します。",
    "shift": "演者は腰を舞台の正面から見て画面右へ移します。片脚で支える時には効果が弱まります。",
    "push": "演者は腰を舞台の正面へ移します。片脚で支える時には効果が弱まります。",
    "nod": "演者はあごを引いて下を向きます。",
    "roll": "演者は頭を自分の左肩に近づけます。",
    "accent": "演者は肩を前に出す強調を加えます。",
    "heading": "演者は自分の左へ向きを変えます。担当者は足の向きも合わせて計画してください。",
    "pulse": "演者は拍に応じた弾みを増やします。1 が通常の強さです。",
    "bank": "演者は骨盤の左側を下げます。",
    "pelvis": "演者は骨盤を自分の左へ回します。",
    "rib_side": "演者は胸の上端の向きを保ち、途中の背骨を自分の左に傾けます。処理には複数の背骨が必要です。",
    "rib_front": "演者は胸の上端の向きを保ち、途中の背骨を前に傾けます。処理には複数の背骨が必要です。",
    "hinge": "演者は骨盤から上体を前に倒します。",
    "knee_plane": "処理は深く曲げた膝の位置を保ったまま、太ももとすねの横軸をそろえる効果を強めます。",
}
for side, label in [("l", "左"), ("r", "右")]:
    POSITIVE[side + "_shrug"] = f"演者は{label}肩を上げます。処理には鎖骨の骨が必要です。"
    POSITIVE[side + "_protract"] = f"演者は{label}肩を前に出します。処理には鎖骨の骨が必要です。"
    POSITIVE[side + "_swivel"] = (
        f"処理は{label}肩から手首へ向かう軸の周りに、"
        + ("右ねじ" if side == "l" else "左ねじ")
        + "の向きに肘を回します。"
    )


def vocabulary():
    """処理は計画器の検証で使っている上限と下限を設計者に渡します。"""
    units = dict.fromkeys(("drop", "push", "shift"), "leg")
    units.update(dict.fromkeys(("accent", "pulse", "knee_plane"), "ratio"))
    order = ("out", "front", "up", "elbow", "twist", "flex", "curl")
    hand_units = ("arm", "arm", "arm", "ratio", "deg", "deg", "ratio")
    return {
        "schema": "astra.vocabulary/1",
        "coordinates": (
            "演者は舞台正面の固定カメラを向いています。演者の左手は画面右に映ります。"
            "演者が向きを変えた場合、画面の左右と身体の左右は異なります。"
        ),
        "units": {"arm": "腕長比", "leg": "脚長比", "ratio": "割合", "deg": "度"},
        "scope": (
            "表は計画器が受け付ける入力範囲です。担当者は対象の骨格の可動域と映像を確認してください。"
            "処理は written_for と場面の side が異なる場合に、胴の左右の指定を反転します。"
        ),
        "body": {
            k: {"unit": units.get(k, "deg"), "range": bounds, "positive": POSITIVE[k]}
            for k, bounds in BOUNDS.items()
        },
        "hand_order": order,
        "hand": {
            k: {"unit": u, "range": lim} for k, u, lim in zip(order, hand_units, GESTURE_LIMITS, strict=True)
        },
        "gestures": GESTURES,
    }
