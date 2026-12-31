# Astra Dance 0.8.0 の操作マニュアル

担当者は [インストール手順](install.md) を済ませ、配布物を展開したフォルダーで PowerShell 7 を開いてください。担当者は `$model` を手元のリグ付きモデルに置き換え、出力先に新しい名前を指定してください。

新たに振り付けを作る場合、担当者は [振り付けを設計して試写する手順](composition.md) を開き、`design` で見せ場の動作と目的を定め、`rehearse` で複数案を比べます。担当者は第 1 節の一括処理でモデルと曲を先に試してから、その `plan.json` を使って設計を始めることもできます。

既に動作がある場合、担当者は [カットと手の調整から始める手順](delivery.md) を使えます。初めて制作する場合、担当者は [外部の拍と本番音源の照合](beat-alignment.md)、[指、髪と表情の対応表](channels.md)、[着点と保持時間の保護](protection.md) も参照してください。

担当者は [工程別の操作一覧](capabilities.md) で、手元のファイルに合わせて再開位置を選べます。担当者は [見せ場の設計](staging.md) に沿って主題や再演を作り、[音声付きの比較](highlights.md) で同じ時刻の動きを見比べます。制作中の修正では、担当者は [手を動かさずに肘を回す方法](elbow.md) と [輪郭の面だけが交差した区間を区別する方法](outline-materials.md) を参照できます。

## 1. 担当者は短い振り付けを一括で作成します

`BPM` は 1 分間の拍数を表します。次の例では、処理が 116 BPM の 16 拍を計画し、骨格に合わせて姿勢を生成します。`-o` は新しい出力先です。担当者は `take01` を事前に作成しないでください。

```powershell
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
$model = './character.blend'
& $ad run $model --bpm 116 --beats 16 --style pop --no-auto-refine --preview video --engine quick --width 540 --height 640 -o take01
$LASTEXITCODE
```

処理は標準出力に JSON 形式の概要を返します。JSON は項目名と値、配列を使うテキスト形式です。担当者は実行直後に終了値を確認してください。上の例では `--no-auto-refine` が初稿の自動修正を止めます。担当者が指定を省いた場合、`run` は従来どおり自動修正と採否判定を実行します。

| 終了値 | 担当者が次に確認する内容 |
|---|---|
| `0` | 処理が完了しました。担当者は `summary.errors` と `summary.reviews` を読み、動作の問題と目視が必要な箇所を確認します。 |
| `3` | 解析器が対象の骨格を確定できません。担当者は `take01/rig.json` の `issues` を読み、後述の対応表を修正します。 |
| `2` | 担当者は標準エラーの内容を読み、入力の形式、保存先、Blender の場所などを確認します。担当者は `& $ad run --help` で指定方法を確認できます。 |

担当者は `take01/preview.mp4` で全身の動きを確認し、`take01/report.json` の `selection.status` が `revise` のときは `take01/draft.blend`、それ以外は `take01/dance.blend` を Blender で開きます。担当者は [姿勢と荷重の確認](movement.md) に従って該当箇所を直し、試写で採否を決めます。`verification.json` は Blender への適用時の確認結果です。担当者は次の工程で動きの速さと姿勢のつながりも確認してください。

## 2. 担当者は全身の動きと問題区間を見比べます

```powershell
& $ad diagnose take01/report.json --limit 4
& $ad render-preview take01/motion.json --model $model --engine eevee --studio --views front --width 540 --height 640 --samples 6 --cache take01/front-cache -o take01/front.mp4
& $ad render-preview take01/motion.json --views 'front,side' --frames '12:36' --speed 0.5 -o take01/slow.mp4
```

- 担当者は初稿の `quick` の等速動画で、踏み替えの時刻や主題の繰り返しを確認します。この簡易描画は Blender と画像処理装置（GPU）を使います。処理は骨格に関連する形状を固定背景に描き、足元に目安の影を置きます。処理は細分化、厚み付け、複雑な材質や半透明の見え方を省略します。
- 担当者は Blender の通常の描画方式 `eevee` と `--studio` を使い、輪郭、床と足の関係、顔や衣装の見え方を確認します。`--studio` は撮影用の照明や背景を追加する設定です。`run` とモデル付きの `render-preview` は既定で `.blend` の照明と背景を保ち、他の形式に撮影環境を追加します。担当者は既存のカメラも使う場合に、カメラを含む `.blend` と `--views source --no-studio` を指定します。
- 担当者は照明と舞台を変える場合、`--studio` の代わりに明るい `--stage daylight` または暗い `--stage runway` を指定します。担当者はこれらの舞台を編集用の `.blend`、または `eevee` か `cycles` での描画に使い、`quick` での試写には指定しないでください。
- 担当者が `--model` を省くと、処理は [関節、接地、軌跡の確認図](diagram.md) を描きます。最後の例では、処理が 12 から 36 フレームまでを両端を含めて半速で表示します。担当者は診断した区間の少し前から少し後までを指定してください。担当者はモデルの半速動画が必要な場合に `--model $model` を追加します。
- 処理は `run` または `render-preview` に `--audio` を指定したときに、該当区間の音声を動画に加えます。担当者は曲頭からの音源を指定してください。担当者は一連の動きを等速で見てから、遅れや急な変化に気付いた箇所を半速で確認します。

## 3. 担当者は曲や振り付けを変更して途中から再開します

担当者は変更した入力の直後の処理から再実行します。担当者は `run` の出力フォルダーを再利用するときに、各工程で新しいファイル名を指定してください。

| 保存したファイル | 内容と再利用の条件 |
|---|---|
| `rig.json` | 解析器が骨の役割、体格、制約を記録します。担当者は同じモデルで骨格や対応表を変えていない場合に再利用します。 |
| `score.json` | 拍時刻表が各拍の秒数、区間、強弱を記録します。担当者はテンポや区間を直した場合に `plan-choreography` からやり直します。 |
| `plan.json` | 計画器が足運びと身体各部の動作を拍に対応付けます。担当者は手の位置だけを変える場合に、複製した計画の `hands` を編集して `generate-motion` から再実行します。 |
| `motion.json` | 生成処理がモデル別の位置や回転を記録します。担当者は撮影だけを変える場合に同じ動作を再利用します。 |
| `report.json` | 評価処理が動作の指摘、計測値、判定基準を記録します。担当者は動作を変更するたびに評価を更新します。 |

担当者は `take01/score.json` の複製を `score.json` として編集します。担当者は [ジャンルと構成](../skills/astra-dance/references/design.md) を参考に演出指示を `intent.json` に保存します。次のコマンドは最初に解析した骨格に新しい振り付けを適用します。

```powershell
& $ad validate ./score.json --kind score
& $ad validate ./intent.json --kind intent
& $ad plan-choreography ./score.json --intent ./intent.json -o take01/reply.plan.json
& $ad generate-motion take01/reply.plan.json take01/rig.json -o take01/reply.motion.json
& $ad evaluate take01/reply.motion.json -o take01/reply.report.json
& $ad diagnose take01/reply.report.json --limit 4
```

担当者は自分の曲を使う場合に `& $ad analyze-music --audio './song.wav' -o score.json` で利用許諾のあるローカル音源を解析します。担当者は音源と `times` の時刻を照合し、`sections` の区間と役割を確認します。拍番号は 0、フレーム番号は 1 から始まります。`times` の最後の要素は曲の終端を示します。担当者は新しい区間に合う演出指示を用意し、上記の入力ファイル 2 個を置き換えます。担当者は `& $ad schema intent` と `& $ad schema score` で入力の仕様を確認できます。

担当者が `run --score` で既存の拍時刻表を使う場合、担当者は `--bpm`、`--beats`、`--offset` を省きます。担当者は初めに拍を手動で作る場合に `--bpm` と `--beats` を組み合わせます。

担当者は曲の繰り返しを探すとき、`analysis.phrase_returns` に候補があれば、`seconds` の二つの位置を聴き比べます。担当者は小節ごとの変化が似る部分で主題をもう一度見せ、歌や伴奏の違う部分では姿勢の解き方を変えます。解析器は検出した位置で区間を自動的に分割しません。[見せ場の設計](staging.md) は担当者が役割を指定する手順を説明します。

担当者は確定した拍を使ったまま音源を聴いて試写する場合、次のように実行します。処理は `--preview video` または `--preview diagram` の場合に音声を動画に入れます。処理は `--score` がある場合に音源の拍を再解析しません。担当者は静止画や動作だけを出力するときに、既存の時刻表と一緒に `--audio` を指定しないでください。

```powershell
& $ad run $model --score score.json --audio song.wav --intent intent.json --preview video --engine quick --no-auto-refine -o musical
```

## 4. 担当者は問題を修正し、採用案を決めます

`run` は既定で自動修正を試みます。処理が修正候補を作成したとき、担当者は `comparison.json` の `accepted` と `reasons` で採否と理由を確認します。処理は採用した動作を `motion.json` に保存し、修正を採用した場合は修正前のデータを `before.*`、見送った場合は候補を `rejected.*` に保存します。担当者は演出上の意図を保つために自動修正を止める場合、`run` に `--no-auto-refine` を追加します。

次の例では、担当者が診断結果から修正候補を別途作成し、評価の差を調べます。

```powershell
& $ad refine take01/reply.motion.json --report take01/reply.report.json --frames 12:36 -o take01/revised.json
& $ad evaluate take01/revised.json -o take01/after.json
& $ad compare take01/reply.report.json take01/after.json -o take01/difference.json
```

`refine` の出力の `new_changes` が 0 の場合、処理は修正を追加していません。担当者は `12:36` を診断した範囲に置き換えます。担当者は顔と手の間隔を広げる補正を試す場合、`--report take01/reply.report.json` を `--fix face` に置き換えます。担当者は `--report` を自動選択の `--fix auto` や [手の経路の修正](delivery.md) で使えます。担当者は同じ画角と速度で修正前後を描画し、区間外の動作と境界の滑らかさ、見せたい姿勢が保たれるかを確認します。

## 5. 担当者は撮影と最終出力を確認します

以下の例では、担当者が修正案を採用したと仮定します。担当者は元の案を採用する場合、`$chosen` を `'take01/reply.motion.json'` に変更します。

```powershell
$chosen = 'take01/revised.json'
& $ad check-camera $chosen --width 1280 --height 720 -o take01/framing.json
& $ad render-preview $chosen --model $model --studio --views mv --width 1280 --height 720 -o take01/rehearsal.mp4
& $ad apply-motion $chosen $model --studio --camera mv --width 1280 --height 720 --stride 1 --result take01/measured.json -o take01/final.blend
& $ad export $chosen $model -o take01/final.glb
```

`mv` は拍に応じて画角を変えるカメラです。担当者は `framing.json` の指摘と映像を照合し、顔、足、決め姿勢が画面に収まるか確認します。`--stride 1` は Blender での動作の照合を毎フレーム行う指定です。担当者は編集用の `.blend` と受け渡し用の `.glb` または `.fbx` を開き直し、動作、衣装、材質の差を調べてください。

## 担当者が問題に対処する方法

- 骨格の解析が止まった場合、担当者は `& $ad inspect-rig $model -o rig.json` で骨の情報を確認します。担当者は骨格が複数ある場合に `--armature` で名前を指定し、役割が違う場合に [骨格と衣装の手順](../skills/astra-dance/references/rig.md) に沿って `--map` に対応表を渡します。
- 別の体格で同じ振り付けを試す場合、担当者は新しいモデルの解析結果を `other.rig.json` に保存し、`& $ad retarget $chosen other.rig.json -o other.motion.json` を実行します。処理は保存した計画と設定から動作を再生成して修正履歴を適用します。担当者は新しいモデルで接地、手と顔、衣装の関係を再評価します。
- 靴底や衣装の交差が気になる場合、担当者は `audit-mesh --help` で対象と区間の指定方法を確認します。担当者は足のすねの影響で靴底が変形する場合に `run --calibrate-soles` か `inspect-rig --calibrate-soles` で靴底の形状と重みを先に測れます。担当者は `audit-mesh --track-soles` で靴底を追跡し、衣装と身体の交差には `--config` で検査対象の組を指定します。担当者は同じ動作の検査結果を `evaluate --audit` に渡します。担当者は修正後にも同じ対象で検査をやり直します。
- 描画が途中で止まった場合、担当者は完成済みの `motion.json` から `render-preview` を再開します。担当者は同じ条件で `--cache` に前回の画像保存先を指定すると、描画済みの画像を再利用できます。担当者は条件を変えた場合に新しい保存先を指定します。GPU が簡易描画に対応しない場合、担当者は `--engine eevee` またはモデルを省いた確認図を試してください。

## 担当者が頭の向きを区間ごとに直す方法

合図を出す手と反対の方向へ顔が向く場合、担当者は頭の向きを短い区間で変えられます。次のコマンドは 59〜79 フレームを操作対象とします。担当者は [局所軸の確認方法](../skills/astra-dance/references/review.md) に従い、モデルに合う回転軸と角度、修正対象の区間を選んでください。

```powershell
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
$model = './character.blend'
& $ad run $model --bpm 120 --beats 16 --style pop --no-auto-refine --camera front --fps 24 --preview sheet --studio -o signal
& $ad refine signal/motion.json --frames 59:79 --fix angle --joint head --degrees 0 3 0 --fade 7 -o signal/revised.json
& $ad evaluate signal/revised.json -o signal/after.json
& $ad compare signal/report.json signal/after.json -o signal/difference.json
& $ad render-preview signal/motion.json --model $model --engine quick --width 360 --height 432 --frames 54:84 --speed 0.5 -o signal/before.mp4
& $ad render-preview signal/revised.json --model $model --engine quick --width 360 --height 432 --frames 54:84 --speed 0.5 -o signal/after.mp4
& $ad compare-preview signal/before.mp4 signal/after.mp4 --label Before --label After -o signal/pair.mp4
& $ad apply-motion signal/revised.json $model --studio --camera front --width 720 --height 864 --stride 1 --result signal/measured.json -o signal/final.blend
```

処理は頭の骨を回転します。担当者は眼球の向きも修正する場合にモデル側の制御を確認してください。
