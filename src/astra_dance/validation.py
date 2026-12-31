"""検査処理は JSON の構造に加え、拍や骨格の対応も確認します。"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files

KINDS=("score","intent","plan","override","rig","motion","mesh_audit","report","comparison","camera","beats","protection","framing","design")


@lru_cache(maxsize=32)
def schema(kind):
    if kind not in KINDS:
        raise ValueError(f"担当者は形式を {list(KINDS)} から選択してください。")
    data=files("astra_dance").joinpath("schemas").joinpath(kind+".schema.json")
    return json.loads(data.read_text(encoding="utf8"))


def validate(data,kind=None,*,deep=True):
    from jsonschema import Draft202012Validator
    if not isinstance(data,dict):
        raise ValueError("担当者は JSON オブジェクトを指定してください。")
    if kind is None:
        tag=data.get("schema")
        kind=next((k for k in KINDS if tag==f"astra.{k}/1"),None)
    if not kind:
        raise ValueError("処理は形式を判別できません。担当者は --kind に intent、override などの形式を指定してください。")
    # 動作の全要素を列挙する検査は時間がかかるため、通常の制作時には配列をまとめて検査します。
    if deep or kind!="motion":
        error=next(Draft202012Validator(schema(kind)).iter_errors(data),None)
        if error:
            path="/".join(str(x) for x in error.absolute_path) or "(root)"
            why={"type":"型","required":"必須の項目","enum":"選択肢","const":"形式の識別子",
                 "minItems":"要素の最小数","maxItems":"要素の最大数","minimum":"下限",
                 "maximum":"上限","additionalProperties":"項目名","uniqueItems":"重複"}.get(error.validator,"構造")
            hint=str(error.validator_value)
            if isinstance(error.validator_value,dict) or len(hint)>180:
                hint=f"astra-dance schema {kind}"
            raise ValueError(f"検査処理は {kind} の {path} で {why} が仕様に合わない値を検出しました。担当者は {hint} を確認してください。")
    if kind=="motion":
        from .motion import validate_motion
        validate_motion(data)
        if deep:
            validate(data["plan"],"plan")
            validate(data["rig"],"rig")
    elif kind=="plan":
        from .plan import validate_plan
        validate_plan(data)
    elif kind=="score":
        from .music import validate_score
        validate_score(data)
    elif kind=="beats":
        from .beat_alignment import validate_beats
        validate_beats(data)
    elif kind=="mesh_audit":
        from .regions import validate_parts
        validate_parts(data.get("parts", {}))
    elif kind=="framing":
        from .framing import validate_requirements
        validate_requirements(data)
    elif kind=="rig" and data.get("ready"):
        from .rig import Skeleton
        Skeleton(data)
    return kind
