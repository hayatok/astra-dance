"""制作処理はカットの選択から部位の抽出、撮影、検査と出力までを同じ動作に対して実行します。"""

from __future__ import annotations

from pathlib import Path

from .bridge import run_blender
from .camera import check_camera
from .coverage import brief, coverage
from .framing import adjust_camera, validate_requirements
from .io import available, write
from .production import (_dimensions, _model_id, _motion, apply_motion, audit_mesh, render_preview, verify_glb)
from .quality import check_sources, evaluate, reuse_audit


def suggest_regions(model, rig, *, blender=None):
    return run_blender("suggest_regions", model, blender=blender, armature=rig["armature"], profile=rig)


def _rules(shots, beats, keep, margin, ease):
    if not shots and not beats:
        if keep or ease or margin:
            raise ValueError("担当者は余白を確保するカットを --shot、または拍の範囲を --beats で指定してください。")
        return None
    rules = []
    for shot in shots or [None]:
        rule = dict(required=list(keep or ["hands", "face"]), margin_px=margin)
        if shot is not None:
            rule["shot"] = shot
        if beats:
            rule["beats"] = list(beats)
        rules.append(rule)
    return dict(schema="astra.framing/1", rules=rules, ease_seconds=ease)


def _clip(before, count, fps):
    # 処理は長い曲をすべて描画する前に、一つ目の合図の前後を最大 8 秒の試写にします。
    shots = [q for q in before["shots"] if q.get("required")]
    marks = [q for q in before["issues"] if q["code"] == "required_margin"]
    if marks:
        center = marks[0]["peak_frame"]
        a, b = before["shots"][marks[0]["shot"] - 1]["frames"]
    elif shots:
        a, b = shots[0]["required"][0]["frames"]
        center = (a+b)//2
    else:
        a, b, center = 1, count, 1
    return list(range(max(1, a-fps//3, center-4*fps), min(count, b+fps//3, center+4*fps-1)+1))


def finish(motion, model, output, *, shots=None, beats=None, keep=None, margin_px=0, ease_seconds=0.,
           requirements=None, audit=None, points_only=False, prepare_only=False,
           width=1280, height=720, preview="quick", frames=None, stride=1,
           glb=False, morphs=False, playback=False, resume_dir=None, progress=None, blender=None, prior_audit=None):
    """処理は入力を保ち、選択条件、補正前後の画角、編集用シーンと検査範囲を新規フォルダーに出力します。"""
    root = available(output)
    _dimensions(width, height)
    if type(stride) != int or stride < 1:
        raise ValueError("担当者は関節の検査間隔に正の整数を指定してください。")
    if preview not in ("quick", "eevee", "none"):
        raise ValueError("担当者は試写に quick、eevee または none を指定してください。")
    if resume_dir and not audit:
        raise ValueError("担当者は --resume-dir と一緒に --audit を指定してください。")
    if prior_audit is not None and (audit or prepare_only):
        raise ValueError("担当者は既存の面の検査を利用するとき、--audit と --prepare-only を省いてください。")
    if requirements is not None and (shots or beats or keep or margin_px or ease_seconds or points_only):
        raise ValueError("担当者は --requirements にすべての撮影条件をまとめるか、--shot などで条件を指定してください。")
    direct = requirements is None
    req = _rules(shots, beats, keep, margin_px, ease_seconds) if direct else requirements
    if req:
        validate_requirements(req)
    m = _motion(motion)
    if frames is not None and (len(frames) != 2 or not 1 <= frames[0] <= frames[1] <= m["frames"]):
        raise ValueError("担当者は試写区間に動作内の開始フレームと終了フレームを指定してください。")
    if not (audit is None or audit == "auto" or isinstance(audit, dict) and audit):
        raise ValueError("担当者は --audit に auto または検査設定を指定してください。")
    root.mkdir()
    files = {}
    info = dict(files=files, corrected_shots=[], warnings=[])

    def save(key, data):
        name = key + ".json"
        write(root/name, data, pretty=key not in ("motion", "audit"))
        files[key] = name

    def signal(stage):
        if progress:
            progress(dict(stage=stage))

    def end(status, next_action):
        info.update(status=status, next=next_action)
        write(root/"delivery.json", dict(schema="astra.delivery/1", **info))
        return dict(out=str(root), **info)

    wanted = {k for rule in (req or {}).get("rules", []) for k in rule["required"]}
    wanted |= {k for shot in m["plan"].get("shots", []) for k in shot.get("required", [])}
    hands = (wanted & {"hands", "l_hand", "r_hand"}) if direct and not points_only else set()
    if prepare_only or hands or audit == "auto":
        signal("regions")
        guess = suggest_regions(model, m["rig"], blender=blender)
        save("regions", guess)
        parts = guess["parts"]
        used = {k for row in guess["pairs"] for k in row}
        candidate = dict(track_soles=True)
        if used:
            candidate.update(parts={k: parts[k] for k in sorted(used)}, pairs=guess["pairs"])
        save("mesh-settings", candidate)
        if audit == "auto":
            audit = candidate
            if guess["missing"]:
                info["missing_regions"]=guess["missing"]
                info["warnings"].append(f"処理は {guess['missing']} の領域を取得できません。担当者は検査対象を確認してください。")
        if hands:
            if req is None:
                req = dict(schema="astra.framing/1")
            if hands - parts.keys():
                info["missing"] = sorted(hands - parts.keys())
                return end("needs_regions", "担当者は regions.json の候補を確認し、--requirements に手の領域を指定してください。代表点だけを調べる場合は --points-only を選べます。")
            req["regions"] = {k: parts[k] for k in sorted(hands)}
    if req:
        save("requirements", req)
    if prepare_only:
        return end("prepared", "担当者は regions.json の候補を確認し、撮影条件と mesh-settings.json を編集できます。")
    signal("camera")
    def framing(data):
        return check_camera(data, width, height, requirements=req, model=model, blender=blender)
    before = framing(m)
    save("before-camera", before)
    after = before
    if before["adjustments"]:
        if any(row["frame_adjust"] is None for row in before["adjustments"]):
            return end("needs_framing", "担当者は before-camera.json の adjustments を読み、測れなかった部位か撮影条件を直してください。")
        m = adjust_camera(m, before)
        info["corrected_shots"] = [row["shot"] for row in before["adjustments"]]
        signal("recheck_camera")
        after = framing(m)
    surface = None
    if prior_audit is not None:
        previous, measurement = prior_audit
        surface = reuse_audit(m, previous, measurement, model_id=_model_id(model))
        info["reused_from"] = surface["reused_from"]["motion_id"]
        save("audit", surface)
    save("motion", m)
    save("camera", after)
    info.update(motion_id=after["motion_id"], camera_reviews=len(after["issues"]))
    if any(q["code"] in ("unmeasured", "required_margin") for q in after["issues"]):
        return end("needs_framing", "補正後の画角に必須部位の指摘が残りました。担当者は camera.json を確認してください。")
    if preview != "none":
        signal("preview")
        chosen = list(range(frames[0], frames[1]+1)) if frames else _clip(before, m["frames"], m["fps"])
        info["preview_frames"] = [chosen[0], chosen[-1]]
        render_preview(root/"motion.json", root/"preview.mp4", model=model, width=width, height=height,
                       frames=chosen, views=["mv"], engine=preview, blender=blender)
        files["preview"] = "preview.mp4"
    if audit:
        signal("audit")
        save("audit-config", audit)
        surface = audit_mesh(model, root/"motion.json", audit, resume_dir=resume_dir, progress=progress, blender=blender)
        save("audit", surface)
    report = evaluate(m, camera=after, audit=surface)
    stem = "draft" if report["selection"]["status"] == "revise" else "dance"
    signal("blend")
    files["blend"] = stem + ".blend"
    applied = apply_motion(model, root/"motion.json", root/files["blend"], camera="mv", width=width, height=height,
                           studio=Path(model).suffix.lower() != ".blend", stride=stride, blender=blender)
    check_sources(report["motion_id"], after, applied, surface, motion=m)
    save("verification", applied)
    if applied.get("shape_conflicts"):
        info["shape_conflicts"]=applied["shape_conflicts"]
        info["warnings"].append("形状の変形が別の物体にある同名の値を参照します。担当者は shape_conflicts の候補と制御式を確認してください。")
    if "shape_conflicts" in applied and report["shape_conflicts"] != applied["shape_conflicts"]:
        report = evaluate(m, camera=after, audit=surface, verification=applied)
    report["coverage"] = coverage(m, audit=surface, camera=after, verification=applied, evaluated=True)
    save("report", report)
    info.update(summary=report["summary"], selection=report["selection"], coverage=brief(report["coverage"]))
    if glb or morphs or playback:
        signal("glb")
        files["glb"] = stem + ".glb"
        exported = apply_motion(model, root/"motion.json", root/files["glb"], morphs=morphs, stride=0, blender=blender)
        save("export", exported)
        info["morphs"] = exported["morphs"]["status"]
        info["warnings"].extend(exported["morphs"].get("warnings", []))
        if playback:
            signal("playback")
            checked = verify_glb(root/files["glb"], exported, blender=blender)
            save("playback", checked)
            info["playback"] = checked["status"]
            info["warnings"] = list(dict.fromkeys([*info["warnings"], *checked.get("warnings", [])]))
    if report["selection"]["status"] == "revise":
        return end("review", report["selection"]["next"])
    if info.get("shape_conflicts"):
        return end("review", "担当者は verification.json の shape_conflicts と表情の対応表を確認してください。")
    if info.get("missing_regions"):
        return end("review", "担当者は regions.json で未検査の部位を確認し、必要な組を mesh-settings.json に追加して --audit に指定してください。")
    if after["issues"]:
        return end("review", "担当者は camera.json の指摘区間で顔と腕の重なりや画面の端を確認してください。")
    if report["summary"]["errors"] or report["summary"]["reviews"]:
        return end("review", "担当者は diagnose で report.json の指摘区間を調べ、元の動作を残して該当箇所を直してください。")
    if (morphs and info["morphs"] != "verified") or (playback and info["playback"] != "tested"):
        return end("review", "担当者は export.json の表情と、再読込で確認できた範囲を調べてください。")
    if playback and checked.get("warnings"):
        return end("review", "担当者は playback.json で負の重みや保存値と再生値の差を確認してください。")
    return end("created", report["coverage"]["next"][0])
