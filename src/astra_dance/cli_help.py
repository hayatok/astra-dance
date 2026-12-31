"""一覧では担当者が選ぶ工程を示し、各操作の説明では個々の引数を示します。"""

SCENE_COMMANDS = ("apply-motion", "export")

_GROUPS = (
    ("担当者は振り付けを設計し、試写を見て案を選びます", (
        ("design", "計画器は拍時刻表か既存の計画から主題と再演の設計表を作ります。"),
        ("rehearse", "試写処理は同じ曲の 2～3 案を並べ、個別の動画と採否の記入欄も残します。"),
        ("plan-choreography", "計画器は試写で選んだ案、または拍と演出から足運びや手の着点を決めます。"),
        ("generate-motion", "生成器は計画と骨格から全身の動作を作ります。"),
    )),
    ("担当者は初稿をまとめて作るか、音源とモデルを調べます", (
        ("run", "処理はモデルと拍情報から初稿と評価を作ります。"),
        ("analyze-music", "解析器は音源かテンポと拍数から拍時刻表を作ります。"),
        ("inspect-rig", "解析器はモデルの骨格と各部の対応を調べます。"),
    )),
    ("試写して必要な区間を直す", (
        ("render-preview", "処理は全身や見せ場を画像や動画にして保存します。"),
        ("evaluate", "処理は接地、姿勢、拍と手の保持を評価します。"),
        ("diagnose", "処理は報告から問題の区間と修正案を絞ります。"),
        ("refine", "処理は指定した区間を補正し、別の動作を保存します。"),
        ("compare", "処理は変更前後の動作か評価の差を調べます。"),
        ("fit-camera", "処理は比較する動作に共通の固定画角を求めます。"),
        ("compare-preview", "処理は長さと速度をそろえた動画を横に並べます。"),
    )),
    ("撮影して書き出す", (
        ("finish", "処理は画角を調整し、試写と編集用シーンを作ります。"),
        ("design-shots", "処理は視線や動きに合う撮影方向と切り替えを提案します。"),
        ("check-camera", "処理は手足の見切れや顔への重なりを調べます。"),
        (SCENE_COMMANDS[0], "処理は動作を適用し、指定した形式で保存します。"),
        ("verify-glb", "処理は新しいシーンで GLB の表情を再生して照合します。"),
    )),
    ("入力やモデルに合わせて使う", (
        ("align-beats", "処理は外部の拍列を本番の音源の長さと照合します。"),
        ("retarget", "処理は別の骨格に合わせて動作と補正を計算し直します。"),
        ("schema", "処理は指定した JSON の仕様を表示します。"),
        ("validate", "処理は JSON の形式と入力条件を検査します。"),
        ("verify-model", "処理は Blender で適用後の関節と目標を照合します。"),
        ("audit-mesh", "処理は指定した面の交差や靴底の動きを調べます。"),
    )),
    ("脚と体重移動を詳しく調べる", (
        ("measure-legs", "処理は脚と靴の表面の代表点を測ります。"),
        ("inspect-legs", "処理は左右の脚や靴が重なる区間を推定します。"),
        ("audit-legs", "処理は Blender で左右の脚や靴の面の交差を調べます。"),
        ("inspect-support", "処理は踏み替えの前後で支持が変わる区間を調べます。"),
        ("propose-support", "処理は腰を支持脚へ寄せる時刻や位置を提案します。"),
        ("apply-support", "処理は選んだ支持の修正案を動作に反映します。"),
    )),
    ("振り付けと実演を分析する", (
        ("study-shape", "処理は正面の全身の広がりや静止の時刻を測ります。"),
        ("study-music", "処理は動作と音や拍との時間差を測ります。"),
        ("analyze-reference", "処理は手元の実演映像から関節の速度を集計します。"),
    )),
)


def operation_guide(commands):
    """同じ引数を使う別名をまとめ、未分類の操作も一覧に残します。"""
    names = {}
    for name, parser in commands.items():
        names.setdefault(parser, []).append(name)
    lines = []
    for title, entries in _GROUPS:
        lines.append(title)
        for name, description in entries:
            label = ", ".join(names.pop(commands[name]))
            lines.append(f"  {label:<21} {description}")
        lines.append("")
    if names:
        lines.append("その他の操作を確認する")
        for parser, aliases in names.items():
            lines.append(f"  {', '.join(aliases):<21} {parser.description}")
    return "\n".join(lines).rstrip()
