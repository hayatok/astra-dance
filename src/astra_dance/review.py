"""比較処理は動作全体を縮小せず、修正した候補を採用できるか測定値から判断します。"""

from __future__ import annotations

from .quality import compare, evaluate
from .refine import REMEDY, refine


def decide(before,after,*,require_improvement=True,whole=True):
    """処理は同じ条件の評価を比較し、候補を差し戻す理由を列挙します。"""
    diff=compare(before,after)
    flags=[]
    if not all(diff[k] for k in ("same_plan","same_rig","same_thresholds","same_sampling")):
        flags.append("比較処理は条件の違いを検出しました。担当者は計画、リグ、しきい値、標本をそろえてください。")
    if not diff["same_mesh_config"] or before["metrics"].get("mesh_tested_frames")!=after["metrics"].get("mesh_tested_frames"):
        flags.append("比較処理はメッシュの検査条件の違いを検出しました。担当者は同じ対象と時刻で再検査してください。")
    a,b=before["summary"],after["summary"]
    if whole and after.get("selection",{}).get("status")=="revise":
        flags.append("修正後も動作の破綻か正面の輪郭の指摘が残ります。担当者は selection の対象を直して再検査してください。")
    if b["errors"]>a["errors"] or diff["increased"]:
        flags.append("修正処理は一部の種類の指摘を増やしました。担当者は変更区間を確認してください。")
    if require_improvement and not any(b["counts"].get(k,0)<n for k,n in a["counts"].items() if k in REMEDY):
        flags.append("処理は修正対象の指摘件数を減らせませんでした。担当者は問題の種類と範囲を再検討してください。")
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
