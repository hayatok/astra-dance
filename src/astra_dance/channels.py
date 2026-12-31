"""解析器は指の曲げ方と、生成器が外部処理に任せる回転を骨ごとに判定します。"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from copy import deepcopy

import numpy as np

from .expression import CHANNELS
from .kinematics import euler, from_quat, limits

_DIGITS = ("thumb", "index", "middle", "ring", "little")
_FIELDS = {"side", "digit", "segment", "axis", "direction", "limits_deg", "owner"}

# 処理は繰り返す説明文を理由ごとに一度だけ出力します。
_REASONS = {
    "local_limit": "生成器は指定した局所軸の回転制限を使って指を曲げます。",
    "manual_limit": "生成器は対応表の角度範囲を使います。モデルにも制限がある場合、処理は両方に収まる範囲を採用します。",
    "unrecognized": "解析器は指名と節番号を判別できません。担当者は必要に応じて options.fingers に両方を指定してください。",
    "duplicate_segment": "複数の骨が同じ指の節に対応します。担当者は options.fingers で操作する骨を指定してください。",
    "wrong_side": "骨名の左右と親の手の左右が異なります。担当者は親子関係と対応表を調べてください。",
    "no_local_limit": "局所軸の回転制限がありません。担当者は曲がる方向を確認して axis と limits_deg を指定してください。",
    "inactive_limit": "モデルは回転制限を無効にしています。担当者は対象の制約と影響度を確認してください。",
    "partial_limit": "回転制限は一部だけ作用します。担当者は影響度を確認してください。",
    "no_axis_limit": "モデルは対象軸に制限を設定していません。担当者は曲げ軸と有効な角度範囲を確認してください。",
    "other_space": "制約は骨の局所座標以外で回転を制限します。担当者は制約の座標系を確認してください。",
    "multiple_limits": "複数の回転制限が同時に作用します。担当者は制約の適用順と範囲を確認してください。",
    "invalid_range": "制限に基準姿勢を含む回転範囲がありません。担当者は各軸の上下限を確認してください。",
    "blocked_direction": "制限が指定した方向の曲げを許可しません。担当者は direction と limits_deg を確認してください。",
    "locked": "モデルが対象軸の回転をロックしています。担当者は編集可能な骨を確認してください。",
    "driven": "モデルのドライバーが回転を制御しています。担当者はドライバーが参照する入力先を確認してください。",
    "controlled": "ほかの制約が姿勢を制御しています。担当者は制約の参照先を確認してください。",
    "no_inherit": "骨が親の回転を継承しません。担当者はモデルで親子間の動作を確認してください。",
    "ik": "この制御骨の適用経路は指や補助骨に直接回転を書き込みません。担当者は制御骨の対応を確認してください。",
    "disabled": "担当者が対応表で自動生成を無効にしました。",
    "external": "外部処理が骨の局所回転を担当します。担当者は生成時に引き継ぎ元の動作を指定してください。",
    "unassigned": "生成器はこの骨を操作しません。担当者は外部処理で動かす骨を options.auxiliary に登録できます。",
    "property": "適用処理は空オブジェクトの浮動小数点プロパティに値を書き込みます。",
    "armature_property": "適用処理は対象の骨格オブジェクト自身の浮動小数点プロパティに値を書き込みます。",
    "other_shape_input": "形状の変形は別の物体にある同名の値を参照します。担当者は shape_candidates と制御式を確認し、必要な場合は options.channels の object を直してください。",
    "check_object": "解析結果に対象オブジェクトの種類がありません。担当者は空オブジェクトか対象の骨格自身であることを確認してください。",
    "no_properties": "解析結果にプロパティの一覧がありません。担当者は inspect-rig を再実行してください。",
    "missing_property": "解析器は対象の数値プロパティを検出できません。担当者は object と property を確認してください。",
    "wrong_object": "適用処理はこのオブジェクトに表情を書き込めません。担当者は空オブジェクトか対象の骨格自身を指定してください。",
    "driven_property": "ドライバーが指定の値を制御しています。担当者はドライバーが参照する入力先を確認してください。",
    "duplicate_property": "複数のチャンネルが同じ値に書き込みます。担当者は書き込み先を分けてください。",
}


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _range(pair):
    return (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(_number(x) for x in pair)
            and pair[0] <= 0 <= pair[1])


def _check_manual(name, spec):
    if not isinstance(spec, dict) or not spec or spec.keys() - _FIELDS:
        raise ValueError(f"担当者は options.fingers の骨 {name} に曲げ軸や担当など有効な設定を指定してください。")
    for key, allowed in (("owner", ("astra", "external", "disabled")), ("digit", _DIGITS),
                         ("side", ("l", "r")), ("axis", ("x", "y", "z"))):
        if key in spec and spec[key] not in allowed:
            raise ValueError(f"担当者は骨 {name} の {key} を {allowed} から選んでください。")
    for key, allowed in (("segment", (1, 2, 3)), ("direction", (-1, 1))):
        if key in spec and (type(spec[key]) is not int or spec[key] not in allowed):
            raise ValueError(f"担当者は骨 {name} の {key} を {allowed} から選んでください。")
    if "limits_deg" in spec:
        bounds = spec["limits_deg"]
        if not _range(bounds) or not -180 <= bounds[0] < bounds[1] <= 180 or "axis" not in spec:
            raise ValueError(
                f"担当者は骨 {name} に axis と、0 度を含む −180 度から 180 度の範囲を "
                "limits_deg の下限、上限に指定してください。"
            )


def auxiliary_names(rig):
    """処理は外部処理に割り当てた指と補助骨の名前を返します。"""
    options = rig.get("options", {})
    names = {bone for group in options.get("auxiliary", {}).values() for bone in group}
    names.update(n for n, spec in options.get("fingers", {}).items() if spec.get("owner") == "external")
    return names


def _groups(options, bones):
    groups = options.get("auxiliary", {})
    if not isinstance(groups, dict):
        raise ValueError("担当者は options.auxiliary にグループ名と骨名の配列を指定してください。")
    assigned = {}
    for group, labels in groups.items():
        if not _name(group) or not isinstance(labels, list) or not labels or not all(map(_name, labels)):
            raise ValueError("担当者は options.auxiliary の各グループに 1 本以上の骨名を指定してください。")
        for n in labels:
            if n not in bones or n in assigned:
                raise ValueError(f"補助骨 {n} が存在しないか重複しています。担当者は options.auxiliary を確認してください。")
            assigned[n] = group
    return assigned


def _control(bone, ik, axis=None):
    """処理は直接回転を設定できない理由と、有効な局所回転制限を返します。"""
    if ik:
        return "ik", None
    if bone.get("driven_rotation"):
        return "driven", None
    locks = bone.get("locks", [False] * 3)
    if (any(locks) if axis is None else locks["xyz".index(axis)]):
        return "locked", None
    if not bone["inherit_rotation"]:
        return "no_inherit", None
    active = [c for c in bone["constraints"] if not c["mute"] and c["influence"] > 0]
    if any(c["type"] not in ("LIMIT_ROTATION", "LIMIT_SCALE", "LIMIT_LOCATION") for c in active):
        return "controlled", None
    current = [c for c in active if c["type"] == "LIMIT_ROTATION"]
    if not current:
        return None, None
    if len(current) > 1:
        return "multiple_limits", None
    constraint = current[0]
    if constraint.get("space") != "LOCAL":
        return "other_space", None
    if constraint["influence"] <= .999:
        return "partial_limit", None
    if not all(_range(v) for v in constraint.get("degrees", {}).values()):
        return "invalid_range", None
    return None, constraint


def _finger(sk, name, side, manual):
    from .rig import normalized_name

    bone = sk.bones[name]
    label, token = normalized_name(name)
    match = re.search(r"(thumb|index|middle|ring|little|pinky)0?([123])$", token)
    digit, segment = (match[1], int(match[2])) if match else (None, None)
    digit = manual.get("digit", "little" if digit == "pinky" else digit)
    segment = manual.get("segment", segment)
    axis = manual.get("axis", "x")
    direction = manual.get("direction", 1)
    owner = manual.get("owner", "astra")
    if manual.get("side", side) != side:
        raise ValueError(f"指定した左右と骨 {name} の親の手が一致しません。担当者は side を確認してください。")
    if manual and owner != "disabled" and (not digit or not segment):
        raise ValueError(f"担当者は骨 {name} の指と節を digit と segment に指定してください。")
    row = dict(side=side, digit=digit, segment=segment, source="map" if manual else "name",
               axis=axis, direction=direction, unit="deg", limits_deg=None, owner="excluded")
    if owner == "disabled":
        return dict(row, reason="disabled")
    if not digit or not segment:
        return dict(row, reason="unrecognized", axis=None, direction=None)
    if label and side != label and "side" not in manual:
        return dict(row, reason="wrong_side")
    error, constraint = _control(bone, bool(sk.rig["controls"]), None if owner == "external" else axis)
    if error:
        return dict(row, reason=error)
    active_limits = constraint.get("degrees", {}) if constraint else {}
    if active_limits:
        # 処理は設定した軸以外の制限も残し、担当者が曲げ方向を選び直せるようにします。
        row["model_limits_deg"] = {k: list(v) for k, v in active_limits.items()}
    existing = active_limits.get(axis)
    bounds = manual.get("limits_deg", existing)
    if existing and bounds:
        bounds = [max(existing[0], bounds[0]), min(existing[1], bounds[1])]
    row["limits_deg"] = list(bounds) if bounds else None
    if owner == "external":
        return dict(row, owner="external", reason="external")
    if not bounds:
        inactive = any(c["type"] == "LIMIT_ROTATION" for c in bone["constraints"])
        reason = "no_axis_limit" if constraint else ("inactive_limit" if inactive else "no_local_limit")
        return dict(row, reason=reason)
    if direction * bounds[int(direction > 0)] <= 0:
        return dict(row, reason="blocked_direction")
    return dict(row, owner="astra", reason="manual_limit" if "limits_deg" in manual else "local_limit")


def _resolve_duplicates(fingers):
    groups = defaultdict(list)
    for name, row in fingers.items():
        if row["digit"] and row["reason"] not in ("disabled", "wrong_side"):
            groups[row["side"], row["digit"], row["segment"]].append(name)
    for names in groups.values():
        if len(names) == 1:
            continue
        manual = [n for n in names if fingers[n]["source"] == "map"]
        if len(manual) > 1:
            raise ValueError(f"複数の骨 {manual} が同じ指の節に対応します。担当者は対応表を修正してください。")
        for n in names:
            if n not in manual:
                fingers[n].update(owner="excluded", reason="duplicate_segment")


def _expressions(rig, links):
    if not isinstance(links, dict):
        raise ValueError("担当者は options.channels に表情名と制御先を指定してください。")
    properties = rig.get("properties", {})
    entries = {}
    seen = {}
    for name, link in links.items():
        if (not _name(name) or not isinstance(link, dict) or not _name(link.get("object"))
                or not _name(link.get("property")) or not _name(link.get("unit", "property_value"))):
            raise ValueError(f"担当者は表情 {name} の object、property、unit に空でない文字列を指定してください。")
        obj, prop = link["object"], link["property"]
        gain, bias = link.get("gain", 1.), link.get("bias", 0.)
        if not all(_number(x) and abs(x) <= 10 for x in (gain, bias)):
            raise ValueError(f"担当者は表情 {name} の gain、bias を −10 から 10 の範囲で指定してください。")
        target = properties.get(obj, {}).get(prop)
        row = dict(object=obj, property=prop, gain=gain, bias=bias, unit=link.get("unit", "property_value"),
                   source="builtin_or_curve" if name in CHANNELS else "curve", limits=None)
        if target is not None:
            row["limits"] = [target["lo"], target["hi"]]
        if (obj, prop) in seen:
            entries[seen[obj, prop]].update(owner="excluded", reason="duplicate_property")
            owner, reason = "excluded", "duplicate_property"
        elif "properties" not in rig:
            owner, reason = "review", "no_properties"
        elif target is None:
            owner, reason = "excluded", "missing_property"
        elif target["driven"]:
            owner, reason = "excluded", "driven_property"
        elif obj == rig["armature"] and target.get("object_type", "ARMATURE") == "ARMATURE":
            owner, reason = "astra", "armature_property"
        elif not target.get("object_type"):
            owner, reason = "review", "check_object"
        elif target["object_type"] == "EMPTY" and obj != rig["armature"]:
            owner, reason = "astra", "property"
        else:
            owner, reason = "excluded", "wrong_object"
        if target is not None and "shape_targets" in target:
            row["shape_targets"] = target["shape_targets"]
            if owner == "astra" and not row["shape_targets"]:
                others = sorted(o for o, props in properties.items()
                                if o != obj and props.get(prop, {}).get("shape_targets"))
                if others:
                    row["shape_candidates"] = others
                    owner, reason = "review", "other_shape_input"
        entries[name] = dict(row, owner=owner, reason=reason)
        seen[obj, prop] = name
    return entries


def shape_conflicts(rig, properties):
    """処理は旧版の対応表を使う場合にも、今回読み込んだ物体が参照する入力を優先します。"""
    rows = _expressions(dict(rig, properties=properties), rig.get("options", {}).get("channels", {}))
    return {name: row["shape_candidates"] for name, row in rows.items()
            if row["reason"] == "other_shape_input"}


def inspect_channels(sk):
    """解析器はリグと対応表から指、補助骨、表情の担当と判定理由を求めます。"""
    from .clearance import skirt
    from .rig import branch

    options = sk.rig.get("options", {})
    maps = options.get("fingers", {})
    if not isinstance(maps, dict):
        raise ValueError("担当者は options.fingers に骨名と指の設定を指定してください。")
    groups = _groups(options, sk.bones)
    paths = {n: branch(sk.bones, n) for n in sk.order}
    reserved = {ancestor for n in (*sk.roles.values(), *sk.rig["controls"].values()) for ancestor in paths[n]}
    cloth = set(skirt(sk))
    for n in cloth:
        reserved.update(paths[n])
    for n, path in paths.items():
        if cloth.intersection(path) and re.search(r"ribbon|リボン", n, re.I):
            reserved.update(path)
    hands = {sk.roles[s + "_hand"]: s for s in "lr"}
    fingers = {}
    auxiliary = {}
    for name in maps:
        if not _name(name) or name not in sk.bones or name in reserved or name in groups:
            raise ValueError(f"骨 {name} を指に割り当てられません。担当者は骨名と制御先の重複を確認してください。")
        _check_manual(name, maps[name])
    for name, path in paths.items():
        if name in reserved:
            if name in groups:
                raise ValueError(f"生成器が骨 {name} を操作します。担当者はこの骨を options.auxiliary から外してください。")
            continue
        bone = sk.bones[name]
        side = next((hands[parent] for parent in path[:-1] if parent in hands), None)
        if not side and name in maps:
            raise ValueError(f"骨 {name} は手の子孫ではありません。担当者は指の骨の親子関係を確認してください。")
        if side:
            row = _finger(sk, name, side, maps.get(name, {}))
            if name not in groups:
                fingers[name] = row
                if maps.get(name, {}).get("owner") == "external" and row["owner"] != "external":
                    raise ValueError(f"外部処理が指の骨 {name} を操作できません。{_REASONS[row['reason']]}")
                continue
            if row["digit"]:
                raise ValueError(f"担当者は指の骨 {name} を options.fingers で外部処理に割り当ててください。")
        error, _ = _control(bone, bool(sk.rig["controls"]))
        if name in groups and error:
            raise ValueError(f"外部処理が補助骨 {name} を操作できません。{_REASONS[error]}")
        auxiliary[name] = dict(parent=bone["parent"], group=groups.get(name),
                               owner="external" if name in groups else ("excluded" if error else "unassigned"),
                               reason="external" if name in groups else error or "unassigned")
    _resolve_duplicates(fingers)
    expressions = _expressions(sk.rig, options.get("channels", {}))
    rows = [*fingers.values(), *auxiliary.values(), *expressions.values()]
    codes = sorted({row["reason"] for row in rows})
    summary = dict(finger_tracks=sum(r["owner"] == "astra" for r in fingers.values()),
                   finger_external=sum(r["owner"] == "external" for r in fingers.values()),
                   finger_excluded=sum(r["owner"] == "excluded" for r in fingers.values()),
                   auxiliary_external=len(groups),
                   auxiliary_available=sum(r["owner"] == "unassigned" for r in auxiliary.values()),
                   expression_links=len(expressions),
                   expression_review=sum(r["owner"] == "review" for r in expressions.values()),
                   expression_excluded=sum(r["owner"] == "excluded" for r in expressions.values()))
    return dict(summary=summary, fingers=fingers, auxiliary=auxiliary, expressions=expressions,
                rotation_space="local", rotation_order="wxyz", reasons={key: _REASONS[key] for key in codes})


def local_limits(sk):
    """処理は対応表の曲げ制限を計算用の骨だけに加え、元の制約を維持します。"""
    mapped = sk.rig.get("options", {}).get("fingers", {})
    bones = sk.bones.copy()
    # 旧版や外部の対応表で軸順の記載がないときも、処理は Blender の既定の順序を使います。
    for n in sk.channel_info["fingers"].keys() | auxiliary_names(sk.rig):
        if any(c["type"] == "LIMIT_ROTATION" and ("order" not in c or "degrees" not in c)
               for c in bones[n]["constraints"]):
            bones[n] = deepcopy(bones[n])
            for c in bones[n]["constraints"]:
                if c["type"] == "LIMIT_ROTATION":
                    c.setdefault("order", "AUTO")
                    c.setdefault("degrees", {})
    for n, spec in mapped.items():
        row = sk.channel_info["fingers"][n]
        if "limits_deg" not in spec or row["owner"] == "excluded":
            continue
        bone = deepcopy(bones[n])
        constraint = _control(bone, False, row["axis"])[1]
        if not constraint:
            constraint = dict(type="LIMIT_ROTATION", space="LOCAL", order="XYZ", influence=1., mute=False)
            bone["constraints"].append(constraint)
        constraint.setdefault("degrees", {})[row["axis"]] = row["limits_deg"]
        bones[n] = bone
    return bones


def middle_tip(sk, side):
    """処理は中指の末節を優先し、旧版で使った名前検索も補足に使います。"""
    rows = sk.channel_info["fingers"]
    names = [n for n in sk.order if n in rows and rows[n]["side"] == side]
    assigned = [n for n in names if rows[n]["digit"] == "middle" and rows[n]["segment"] is not None
                and rows[n]["reason"] not in ("duplicate_segment", "wrong_side")]
    if assigned:
        return max(assigned, key=lambda n: rows[n]["segment"])
    return next((n for n in reversed(names) if not rows[n]["digit"] and re.search("middle|中指", n, re.I)), None)


def _check_track(sk, n, values, frames):
    q = np.asarray(values)
    if (q.shape != (frames, 4) or q.dtype.kind not in "iuf" or not np.isfinite(q).all()
            or np.max(np.abs(np.linalg.norm(q, axis=1) - 1.)) > .001):
        raise ValueError(f"担当者は補助骨 {n} に全フレームの単位クォータニオンを w, x, y, z の順で指定してください。")
    if np.any((q[1:] * q[:-1]).sum(axis=1) < 0.):
        raise ValueError(f"骨 {n} の回転の符号が連続しません。担当者は隣り合う回転の内積を 0 以上にそろえてください。")
    constraint = limits(sk.bones[n])
    if constraint:
        order, lo, hi = constraint
        angle = euler(from_quat(q), order)
        # 処理は保存時の小数 8 桁への丸めを考慮して許容差をラジアンで設定します。
        bad = np.flatnonzero(np.any((angle < lo - 1.e-6) | (angle > hi + 1.e-6), axis=1))
        if len(bad):
            raise ValueError(
                f"骨 {n} の外部回転が {bad[0] + 1} フレームで制限を超えます。担当者は引き継ぎ元の回転を確認してください。"
            )


def external_state(names, rotations):
    missing = sorted(names - rotations.keys())
    return dict(status="pending" if missing else "complete", retained=len(names) - len(missing), missing=missing)


def validate_external(sk, motion):
    names = auxiliary_names(sk.rig)
    if "external" in motion and (not names or motion["external"] != external_state(names, motion["rotations"])):
        raise ValueError("外部回転の記録と対象骨が一致しません。担当者は引き継ぎ元の動作を確認してください。")
    for name in sorted(names & motion["rotations"].keys()):
        _check_track(sk, name, motion["rotations"][name], motion["frames"])


def preserve_channels(target, source):
    """処理は同じ局所座標と拍時刻を使う旧動作から登録済みの回転だけを引き継ぎます。"""
    from .motion import validate_motion

    validate_motion(source)
    if target["rig"]["signature"] != source["rig"]["signature"]:
        raise ValueError("骨格の基準姿勢が異なります。担当者は同じ骨格で作った外部回転を指定してください。")
    if (target["frames"] != source["frames"] or target["fps"] != source["fps"]
            or not np.array_equal(target["beat"], source["beat"])
            or not np.array_equal(target["plan"]["score"]["times"], source["plan"]["score"]["times"])):
        raise ValueError("動作のフレーム数、再生速度か拍時刻が異なります。担当者は外部回転を作り直してください。")
    names = auxiliary_names(target["rig"])
    return attach_channels(target, {n: source["rotations"][n] for n in names if n in source["rotations"]})


def attach_channels(motion, rotations):
    """処理は外部処理が返した回転を複製に追加し、指の変更時には代表点も更新します。"""
    from .motion import refresh, validate_motion
    from .rig import Skeleton, branch

    validate_motion(motion)
    sk = Skeleton(motion["rig"])
    names = auxiliary_names(sk.rig)
    if not names:
        raise ValueError("外部回転の登録がありません。担当者は options.auxiliary または options.fingers を指定してください。")
    if not isinstance(rotations, dict) or set(rotations) != names:
        keys = rotations.keys() if isinstance(rotations, dict) else set()
        raise ValueError(
            f"外部回転の対象が一致しません。担当者は不足した骨 {sorted(names - keys)[:5]} と"
            f"未登録の骨 {sorted(keys - names, key=str)[:5]} を確認してください。"
        )
    for n in sorted(names):
        _check_track(sk, n, rotations[n], motion["frames"])
    out = deepcopy(motion)
    for n in sorted(names):
        out["rotations"][n] = np.array(rotations[n], dtype=float)
        out.get("constraints", {}).pop(n, None)
    out["external"] = external_state(names, out["rotations"])
    tips = {s: middle_tip(sk, s) for s in "lr"}
    changed = [s for s, tip in tips.items() if tip and names.intersection(branch(sk.bones, tip))]
    if changed:
        updated = refresh(out)["positions"]
        for side in changed:
            key = side + "_tip"
            out["positions"][key] = updated[key]
    return out
