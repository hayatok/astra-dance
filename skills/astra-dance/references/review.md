# 担当者は問題の種類と時間を絞って修正します

## 担当者は全体、該当区間、実際の画角を順に見ます

担当者は同じモデルで動作を実際の速度で再生し、拍に対して膝が沈む時刻、手が届く時刻、反復が始まる合図を確かめます。担当者は気になる区間で動作の前後も含めた半速映像を再生し、別の方向からも形を確認します。次のコマンドは 60 フレーム以上の試行を想定します。範囲の両端は対象に含まれます。

```powershell
& $ad diagnose report.json --limit 4
& $ad render-preview motion.json --problems report.json --views front,side -o traces.png
& $ad render-preview motion.json --model $model --frames 8:60 --speed 0.5 --views front,three --width 480 --height 560 -o slow.mp4
& $ad check-camera motion.json --width 1280 --height 720 -o camera.json
```

確認図は軌跡と接地を、モデルの動画は実際の衣装と輪郭を示します。`check-camera` は `mv` 用の撮影計画で骨格を画面に投影します。担当者は手と目の近接や画面端の警告を実際の映像で確認してください。本人の側面で離れている手がカメラ上で重なる場合、担当者は撮影方向を先に調整できます。

## 担当者は原因に合わせて一部だけを変更します

| 現象 | 担当者が試す修正と確認 |
| --- | --- |
| 足が滑る、床から浮く | 担当者は床の位置と接地時刻を確認し、`--fix feet` を試します。担当者は足首が合っていても靴の底を調べ、膝が伸び切る場合には脚の届く位置へ着地を寄せます。 |
| 片脚で体が離れすぎる | 担当者は前の着地から次の一歩までを側面から見ます。担当者は `--fix support` を試し、横移動の勢いが必要な動作では元の勢いも確認します。 |
| 手が顔や衣装を隠す | 担当者は `--fix face` または `--fix clothes` を試し、袖や手首の経路を前後の区間と合わせて再検査します。 |
| 腕が急に返る | 担当者は手の着点の間隔を広げるか、中間の肘を開く位置を変えます。担当者は `--fix smooth` で動きを丸めるとき、アクセントが残るかを等速で比較します。 |
| 決め姿勢が短い | 担当者は `hold` と `settle` を別々に変え、次の動作へ急に加速していないかを調べます。 |
| 動作が単調に見える | 担当者は主題の繰り返しの場所を残し、静かな区間で足の数や腕を動かす側を変えます。担当者は主題を再認識できるかを全体の再生で判断します。 |

次の例で担当者はフレーム 12 から 36 だけに評価に基づく補正を加えます。別の例では担当者が頭の局所軸に小さな回転を足します。担当者は必要な例だけを使い、`--report` に指定する評価が対象動作と一致することを確認します。

```powershell
& $ad refine motion.json --report report.json --frames 12:36 -o local.json
& $ad refine motion.json --frames 12:36 --fix angle --joint head --degrees 0 0 3 -o look.json
& $ad evaluate local.json -o after.json
& $ad compare report.json after.json -o diff.json
& $ad render-preview motion.json --model $model --frames 1:60 --width 480 --height 560 -o before.mp4
& $ad render-preview local.json --model $model --frames 1:60 --width 480 --height 560 -o after.mp4
& $ad compare-preview before.mp4 after.mp4 --label Before --label After -o pair.mp4
```

担当者は比較条件の一致を確認します。衣装を調べた場合、担当者は修正後にも同じ設定とフレームで `audit-mesh` を行ってから `evaluate --audit` を実行します。担当者は指摘の数に加えて、手の移動量、保持時間、最大角速度、意図した姿勢の残り方を見ます。処理が補正を提案しなかった場合や指摘が増えた場合、担当者は元の動作に戻って着地点、手の時刻、画角のいずれかを選び直します。

## 担当者が顔を横へ向ける軸を決める手順

骨の局所軸とは、その骨の基準姿勢を原点と方向の基準にした座標軸です。担当者は回転の向きを調べる前に、`rig.json` の `roles.head` から実際の骨名を取得します。`bones` の対応する骨が持つ `axes` は、各列に基準姿勢の局所 X、Y、Z 軸をワールド座標で記録しています。次の例で担当者は、鉛直方向に最も近い軸とその符号を探します。

```powershell
$r = Get-Content -LiteralPath take01/rig.json -Raw | ConvertFrom-Json -AsHashtable
$r.bones[$r.roles.head].axes[2]
```

担当者は出力した 3 個の値の絶対値を左から比較します。練習用の Athlete では 2 番目が最も大きく、正の局所 Y 軸がほぼ上を向きました。担当者はこの場合に `--degrees 0 3 0` で小さく試し、目標と逆方向に動いたら符号を反転します。実際の姿勢では親の向きも加わるため、担当者は該当区間の正面と斜めからの動画を確認してください。担当者は頭部の骨の軸が異なるモデルへ同じ数値をそのまま移さないでください。
