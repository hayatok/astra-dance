"""比較処理は動作全体を縮小せず、修正した候補を採用できるか測定値から判断します。"""

from __future__ import annotations

from .quality import compare, evaluate
from .refine import REMEDY, refine
from .screening import selection


def _mesh_reason(before, after, diff):
    """比較処理は本体の面が交差する時間を、連続した区間の件数とは別に調べます。"""
    result = diff["intersections"]
    has_pairs = any(r.get("coverage", {}).get("intersections", {}).get("pairs") for r in (before, after))
    if (not diff["same_mesh_config"]
            or before["metrics"].get("mesh_tested_frames") != after["metrics"].get("mesh_tested_frames")
            or (has_pairs and result["status"] not in ("compared", "compared_window"))):
        return "比較処理はメッシュを構成する面の検査条件の一致を確認できません。担当者は同じモデル、部位の組と時刻で再検査してください。"
    for row in result["pairs"]:
        groups = row.get("frames_by_material")
        if groups and all(k in groups for k in ("surface", "unknown", "unclassified")):
            deltas = [(k, groups[k]) for k in ("surface", "unknown", "unclassified")]
        else:
            # 旧形式では本体と輪郭線を分けられないため、処理は交差した全フレームを比べます。
            deltas = [("all", row)]
        for kind, count in deltas:
            if count["delta"] > 0:
                pair = "/".join(row["pair"])
                return (f"修正後に {pair} の交差（{kind}）が {count['before']} 枚から {count['after']} 枚に増えました。"
                        "担当者は交差した時刻を両案で調べ、身体と衣装が離れる向きに直してください。")
    return None


def decide(before,after,*,require_improvement=True,whole=True):
    """処理は同じ条件の評価を比較し、候補を差し戻す理由を列挙します。"""
    diff=compare(before,after)
    flags=[]
    if not all(diff[k] for k in ("same_plan","same_rig","same_thresholds","same_sampling")):
        flags.append("比較処理は条件の違いを検出しました。担当者は計画、リグ、しきい値、標本をそろえてください。")
    mesh_reason = _mesh_reason(before, after, diff)
    if mesh_reason:
        flags.append(mesh_reason)
    a,b=before["summary"],after["summary"]
    if whole and (after.get("selection",{}).get("status")=="revise" or selection(after["issues"])["status"]=="revise"):
        flags.append("修正後も動作、姿勢または本体の面の交差に指摘が残ります。担当者は該当区間を直して再検査してください。")
    if b["errors"]>a["errors"] or diff["increased"]:
        flags.append("修正処理は一部の種類の指摘を増やしました。担当者は変更区間を確認してください。")
    fewer_surface_frames = any(
        row.get("frames_by_material", {}).get("surface", {}).get("delta", 0) < 0
        for row in diff["intersections"]["pairs"]
    )
    fewer_issues = any(b["counts"].get(k, 0) < n for k, n in a["counts"].items() if k in REMEDY)
    if require_improvement and not (fewer_issues or fewer_surface_frames):
        flags.append("処理は指摘件数も本体の交差フレーム数も減らせませんでした。担当者は修正対象の種類と範囲を再検討してください。")
    if after["choreography"]["hand_travel_legs"]<.9*before["choreography"]["hand_travel_legs"]:
        flags.append("修正処理は手の総移動量を 1 割より多く減らしました。担当者は元の演出意図を確認してください。")
    if after["choreography"]["held_s"]+1/before["fps"]<before["choreography"]["held_s"]:
        flags.append("修正処理は決め姿勢の保持時間を短くしました。担当者は手と胸を止める時刻を確認してください。")
    if after["metrics"]["max_angular_deg_s"]>max(1.15*before["metrics"]["max_angular_deg_s"],360.):
        flags.append("修正処理は最大角速度を増やしました。担当者は補正の入り方と抜け方を確認してください。")
    diff.update(accepted=not flags,reasons=flags)
    return diff


def candidate(motion,report,measure=None):
    if not any(k in REMEDY for k in report["summary"]["counts"]):
        return None
    proposed=refine(motion,report=report)
    if len(proposed.get("changes",[]))==len(motion.get("changes",[])):
        return None
    audit=measure(proposed) if measure else None
    after=evaluate(proposed,thresholds=report["thresholds"],audit=audit)
    return proposed,after,audit,decide(report,after)
