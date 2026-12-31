# 担当者は問題の種類と時間を絞って修正します

## 担当者は重さと形のどちらに問題があるかを判断します

担当者は `& $ad diagnose report.json --limit 5` で区間と修正方法を読みます。`selection.status` が `revise` のとき、担当者はそのまま完成品にしません。担当者は元の範囲の前後も含めて確認します。

- `load` が出たら、担当者は `& $ad inspect-support motion.json --details -o balance.json` を実行し、`reviews` で前の着地と腰が戻る時刻を調べます。`short_peaks` だけなら、担当者は短い通過と踏み外しを半速で区別します。
- `downward_force` が出たら、担当者は両足を着いて腰が急に落ちる前に、上げた手を保ちながら腰の保持を早めに解きます。`flight` が出たら、担当者は身長の単位、踏み切りと着地の予定、足を引く量を確かめます。処理は重心や力を近似します。
- `dropped_wrists` が出た場合、担当者は映像で両手の脱力が演出の意図と合うかを確かめます。意図と合わない場合、担当者は片腕を前に伸ばし、反対の手を胸に引く案を比べます。
- `obscured_arm` なら、担当者は反対の肘を少し高く開いて、横切る手を下げます。`knee_spread` なら、担当者は寄せる足の間隔と向きを変えます。`neutral_return` なら、担当者は直前の手を片方残し、肩や視線から次へつなぎます。担当者は意図的な静止や接触を消す前に本番の画角で見ます。
- `collision` で本体が交差していたら、担当者は下記の面の検査を使って手、袖と胴のどれを直すべきか決めます。比較処理は区間数が減っても、同じ組の本体が交差した枚数が増えた補正を採用しません。

標準の `staged` 計画では、生成器は全身の動きに合わせて腰と膝を調整します。担当者は同じ計画とリグで `generate-motion` に `--dynamics off` と `--dynamics on` を個別に指定し、左右移動と着地後の反動を比べられます。担当者は腰の移動が減りすぎたり、腕を伸ばす前に顔が止まったりした案を見直します。

## 担当者は演出の問題を技術上の指摘と分けて考えます

| 試写で気付いたこと | 担当者が比較する変更 |
| --- | --- |
| 合図が残らない | 担当者は手を止める拍を変える前に、直前にどこまで腕を引いたかを見ます。担当者は片腕を低く通す案と両腕を胸に寄せる案を比べます。 |
| どの拍でも両腕が急いで見える | 担当者は一小節を `drive` にして、足を上げている間に手の位置を保ちます。担当者は着地した後の腕の開きを残し、前後の差を確認します。 |
| 旋回に入る前に両手が重なる | 担当者は片手を胸に添え、反対の手を肩の高さより上へ通します。担当者は胸の向きと両前腕の重なりを正面と斜めの両方で確認します。 |
| 跳躍と音がずれる | 担当者は跳躍の頂点を声が伸びる時刻に置く案と、着地を強い打音に合わせる案を比べます。`cues[].action` が `jump` の場合、指定する拍は頂点の時刻です。 |
| 数値上の指摘が消えても動きが小さく見える | 担当者は元の案と同じカメラで比較し、手や肩が届く高さを取り戻します。担当者は必要なら足を置く時刻と向きから直します。 |

## 担当者は手を残して肘を修正できます

次の例では、処理は踊り手の左肩と左手首を結ぶ軸の周りで、左肘を最大 15 度回します。担当者は `--frames` を問題区間に合わせます。`--forearm-share` は手の向きを保つために追加するひねりのうち、前腕に受け持たせる割合です。処理は関節の制限によって指定を実現できない場合があります。担当者は `changes` の結果と修正後の指先、袖と顔を確認します。

```powershell
& $ad refine motion.json --fix elbow --joint l_forearm --frames 25:96 --degrees 15 --forearm-share 0.5 --fade 8 -o bent.json
& $ad compare motion.json bent.json -o difference.json
& $ad render-preview bent.json --model $model --frames 17:104 --engine quick --views front,three --speed 0.5 -o bent.mp4
```

担当者は二つの動作を `compare` に渡すと、`recheck` で差のある骨、補助動作、区間を確認できます。`scope` が `partial` の場合、担当者は `frames` を `audit-mesh --frames` に渡して先にその区間を再検査できます。担当者は修正前後で同じ `--frames` と設定を使い、各 `evaluate --audit` の結果を `compare` に渡します。`intersections.status` が `compared_window` なら、処理は `tested_ranges` 内だけの差を返します。担当者は全編の比較 `compared` と区別します。担当者は `pairs[].frames_by_material` がある場合に `surface` と `outline` を別々に確認します。両分類には同じ時刻が含まれることがあります。カメラだけの変更でも担当者は画角を再検査し、最終的には同じモデルと指定した部位の組を全編で確認します。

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

担当者は出力した 3 個の値の絶対値を左から比較します。2 番目が正で、絶対値が 1 に近ければ、正の局所 Y 軸がほぼ上を向きます。担当者はこの場合に `--degrees 0 3 0` で小さく試し、目標と逆方向に動いたら符号を反転します。実際の姿勢では親の向きも加わるため、担当者は該当区間の正面と斜めからの動画を確認してください。担当者は頭部の骨の軸が異なるモデルへ同じ数値をそのまま移さないでください。
