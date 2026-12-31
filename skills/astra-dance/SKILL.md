---
name: astra-dance
description: エージェントは、楽曲や拍に合わせて人型モデルに独自の振り付けを付けるとき、実演の緩急を測るとき、別の体格へ動作を移すとき、または Blender で接地、手の動きや衣装を調べて部分修正するときに Astra Dance を使います。
---

# エージェントが楽曲からダンスを制作する手順

担当者はモデルを動かす骨格と制約をまとめてリグと呼びます。担当者はリグ付きのモデルの作業用コピー、使用できる音源か拍時刻表、演出意図を確認し、毎回新しい出力先を使います。動作が既にある場合、担当者は [撮影と書き出し](references/delivery.md) または [修正](references/review.md) から始めます。

## 担当者は曲のどこを観客に覚えてもらうかを決めます

1. 担当者は歌や楽器の音を聴き、強い言葉、短い繰り返し、休止、同じ歌が戻る時刻を拾います。担当者は役柄と歌の関係を、例えば「返事を待つ人物が、サビで初めて自分から呼びかける」と一文にします。計画器は自由記述から歌詞や性格を推定しません。
2. 担当者は、観客が再び見たときに気付く短い一連の動作を選びます。振付師はこのまとまりをモチーフと呼びます。担当者は主な手、反対の手、体重を受ける脚、顔を戻す時刻を決めます。担当者は A メロで合図を予告し、B メロの終わりで腰を沈め、サビで手を伸ばすなど、前後の形も設計します。[ジャンルと構成](references/design.md) は様式選びに、[実演から考える動作の順序](references/direction.md) は場面の設計に使えます。
3. 担当者は [設計表で動きを作る方法](references/composition.md) を読み、誰が誰に何をする場面かを決めてから、同じ時刻に別の動作を置いた案を比べます。担当者は [見せ場の設計と動画解析](references/performance.md) で、手元の実演映像を測る方法と、歌詞に合わせて動作を指定する方法も確認できます。

## 担当者は初稿を作り、編集の起点を残します

担当者は `astra-dance --version` で本体の版を確認します。以下の操作には 0.8.0 以降を使います。スキル単体には実行ファイルが入っていません。未導入の場合、担当者は本体 ZIP の展開先で PowerShell 7 から `./install.ps1 -Pinned` を実行します。担当者は実際の入力に合わせてパスを置き換えます。

```powershell
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
$env:ASTRA_BLENDER = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
$model = './character.blend'
& $ad inspect-rig $model -o rig.json
& $ad analyze-music --audio song.wav -o score.json
```

処理が骨格を確定できずに終了値 3 を返した場合、担当者は `rig.json` の `issues` と [骨格と衣装](references/rig.md) を確認します。担当者は拍時刻 `times` と区間 `sections` を音源と照合します。拍は 0、フレームは 1 から始まります。担当者はテンポしか分からないとき、例えば毎分 116 拍なら `analyze-music --bpm 116 --beats 16 -o score.json` で仮の 16 拍を作れます。担当者は音源がない場合に試写の `--audio song.wav` を省きます。

```powershell
& $ad design score.json --style pop --action send -o phrases
```

担当者は `phrases/song.json` の `listening` で見せ場の拍、近くの音と再演の候補を確認します。担当者は `phrases/design.json` の `aim` に狙いを記し、主題の両手 `theme.hands` と、試す案 `takes` の前後の動作を自分で作ります。`step` は足、`look` は視線、`travel` は脚と上体の関係を変える出発点です。担当者は同じ歌の再演で、合図を残してその後の行動を変えます。担当者は `phrases/vocabulary.json` で身体の指示の向きと単位を調べます。既存の計画から始める場合、担当者は `& $ad design plan.json --action send -o phrases` を使います。

```powershell
& $ad rehearse phrases rig.json --takes step look travel --model $model --audio song.wav --slow -o rehearsal
```

担当者は初回と再演を続けて見るときに `rehearse` に `--scenes` を加えます。担当者は `rehearsal/review.html` または `comparison.mp4` を等速で見て、効果のある動作と見分けにくい動作を特定します。担当者は `manifest.json` の `takes[].watch` で動作、`checks` で気になる姿勢、`skipped` で省かれた指示、`preserved` で元の姿勢を優先した箇所を探せます。担当者は採用できる案がなければ、設計表の複製を直して別のフォルダーへ試写します。担当者は必要に応じて別案の足だけを使えます。

担当者は試写ページで採用する案、残す動き、変える動き、理由を記録し、`decision.json` を保存します。画面を使わない場合、担当者は `rehearsal/manifest.json` の複製の `decision` に `chosen`、`keep`、`change`、`reason` を記入します。担当者は保存されたファイルのパスと、試写時の生成条件を次のコマンドに合わせます。

```powershell
& $ad plan-choreography phrases --decision decision.json -o plan.json
& $ad generate-motion plan.json rig.json -o motion.json
& $ad render-preview motion.json --model $model --views front --engine quick --audio song.wav -o front.mp4
& $ad evaluate motion.json -o report.json
& $ad diagnose report.json --limit 3
```

## 担当者は採用案を全曲で見直します

担当者は `report.json` の `selection.status` を読みます。`revise` なら担当者は該当区間を直し、通常の出力名に戻るまで自動採用を保留します。`run` と `finish` はこの状態で `draft.blend` などを出力します。`review` なら担当者は意図した動作かを映像で確認します。`preview` でも担当者は等速の試写を見てから採否を決めます。担当者は足取り、手が重なる時間、直前のためと止めを聴感と照らし、腕の形を追えない案や機械的に同じ立ち姿を繰り返す案を退けます。

- 担当者は通常速度の全身映像で、主題の再登場、歌と手の到着、脚が主に動く時間、終わりの余韻を確認します。担当者は必要に応じて利用できる動画理解機能で時刻を指定し、映像と音を照合します。外部への送信を伴う場合、担当者は素材ごとの利用条件と依頼者の許可を確認します。
- 担当者は `render-preview motion.json --model $model --highlights --views front,three --speed 0.5 --engine quick -o moments.mp4` で見せ場の前後を確認します。担当者は、胸の前で両手が重なる瞬間、踏み込みと顔の向き、旋回前の支持脚、着地後に肩が落ちる順序を調べます。簡易描画は衣装の厚みや材質を省略します。担当者は本番の画角と材質でも確認してください。
- 担当者は `summary.errors` と `summary.reviews` を読み、[部分修正と比較](references/review.md) に進みます。指摘がない案でも、動きに変化が乏しいと感じた場合、担当者は着点、前後の姿勢、時刻を変更します。担当者は足跡を変えずに計画の複製で `hands` を直せます。全身の荷重が変わるため、担当者は腕を変えた後も腰と接地を確認します。
- 担当者は採用案を `& $ad apply-motion motion.json $model --camera front --stride 1 --result measured.json -o dance.blend` で保存し、ファイルを開き直します。担当者は音源をシーンに格納する場合だけ `--audio song.wav` を加えます。担当者は時間軸の印とテキストエディターの「振り付けの記録」で設計時の意図を確認します。担当者は [納品時の確認](references/delivery.md) に沿って、確認した範囲と未確認の衣装、表情、制約を区別して依頼者に伝えます。
