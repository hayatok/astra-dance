# 担当者が見せ場を撮影し、必要な区間だけを直す手順

担当者は、制作した動作とその動作に対応するモデルを `finish` に渡します。この処理は身体の運動を変更しません。担当者がカットを指定すると、処理は必要な部位が収まるように撮影条件を調整します。処理は補正後の画角を再検査してから、試写、編集用シーン、検査範囲と次の操作を新規フォルダーにまとめます。

## 1. 担当者は最初の合図を撮影します

担当者は [導入手順](install.md) に従って本体 ZIP を展開してインストールし、配布フォルダーで PowerShell 7 を開きます。担当者は `$model` を手元のリグ付きモデルに置き換えます。次のコマンドは 16 拍の初稿を作り、中央の 8 拍で顔と手に余白を確保します。各コマンドは未使用の保存先を必要とします。

```powershell
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
$model = './character.blend'
& $ad run $model --bpm 120 --beats 16 --style pop --no-auto-refine --preview none --export none -o first
& $ad finish first/motion.json $model --beats 4 12 --margin-px 26 --ease-seconds 0.6 --width 960 --height 540 --frames 1:240 --audit auto --glb --progress -o cut
& $ad diagnose cut/before-camera.json --code required_margin --limit 2
& $ad diagnose cut/report.json --code collision --limit 4
```

担当者が動作を持っている場合、担当者は `run` を省き、`first/motion.json` を既存の動作に置き換えます。`--shot` は 1 から数えます。担当者は複数のカットに `--shot 2 --shot 5` を指定できます。担当者が `--beats 4 12` を使うと、処理は全曲の 0 拍を起点として 4 拍目から 12 拍目の直前までを調べます。両方を指定したとき、処理は指定カットと拍区間が重なる部分を調べます。

担当者は `--keep hands,face` で必要な部位を選べます。カットか拍を指定して `--keep` を省くと処理はこの組を使用します。`hands`、`l_hand`、`r_hand` では、処理は手首と指先の代表点に加え、選択した手の変形後の面を構成する頂点を調べます。`face` は顔と頭の代表点を使います。処理は腰上カットで意図して画面外に置いた足を必須扱いしません。担当者は `feet`、`tips` や動作の `positions` にある役割名も指定できます。`--points-only` は手の代表点だけで構図を検討するための指定です。

処理は `--frames` を試写だけに使います。担当者が省くと、処理は最初の問題または指定部位の前後を最大 8 秒間試写します。処理は編集用シーンの動作を全曲分保存します。担当者は `--preview none` で試写を省くか、`--preview eevee` で Blender の描画機能を選べます。`--stride` は適用後の関節を何フレームおきに検算するかを指定します。`finish` の初期値は 1 です。

| 出力 | 担当者が確認する内容 |
| --- | --- |
| `delivery.json` | 担当者は `files`、`corrected_shots`、`status` と `next` を読みます。`prepared` は設定のみ、`created` は出力済み、`review` は出力済みで確認事項がある状態です。`needs_regions`、`needs_framing` の場合、処理は理由を保存し、終了値 3 を返します。 |
| `regions.json`、`mesh-settings.json`、`requirements.json` | 処理は必要に応じて選択した物体と面の数、交差の組、撮影条件を保存します。担当者はこれらの設定を別の名前で編集できます。 |
| `before-camera.json`、`camera.json` | 担当者は元の画角と出力時の画角を比較します。`shots[].required[]` は指定した部位の実測値、`issues` は余白不足や顔の前を手が通った区間を示します。 |
| `motion.json`、`preview.mp4`、`dance.blend` | 担当者は撮影条件を含む動作、試写した区間、編集できる全曲のシーンを確認します。 |
| `report.json`、`verification.json`、`audit.json` | 担当者は動作の評価、関節の検算、依頼した場合の面と靴底の検査を読みます。`ok` は操作の実行結果です。担当者は `coverage` と各検査の指摘を別々に確認します。 |
| `dance.glb`、`export.json`、`playback.json` | 処理は `--glb` または `--morphs` で GLB と書き出し記録を保存し、`--playback` を加えた場合は再生結果も保存します。 |

担当者は `delivery.json` の `files.blend` と `files.glb` から実際の名前を取得してください。処理は出力前に動作と依頼された面の検査を行います。`selection.status` が `revise` なら処理は `draft.blend` と、指定があれば `draft.glb` を書き出し、`status` に `review` を返します。担当者は [試写に進める案と修正する案](movement.md) を区別してください。

## 2. 担当者はモデル固有の部位を選び直せます

```powershell
& $ad finish first/motion.json $model --beats 4 12 --margin-px 26 --ease-seconds 0.6 --prepare-only -o selection
& $ad check-camera first/motion.json --model $model --requirements selection/requirements.json --width 960 --height 540 --motion-out reframed.json -o camera-original.json
& $ad check-camera reframed.json --model $model --requirements selection/requirements.json --width 960 --height 540 -o camera-recheck.json
```

`--prepare-only` で処理が返す候補は、初期姿勢の三角形と頂点の重みから得た推定です。重みは、骨が頂点の変形に与える影響の大きさです。処理は左右の手から指に至る骨、左右の前腕の骨、骨盤から首までの親子関係にある胴の骨を調べます。候補には、別の物体で作られた爪や手袋も入る場合があります。処理は布の種類を判定しません。担当者は `inventory` と Blender の物体名を確認し、袖や飾りをどこまで含めるか決めます。

`finish --audit auto` は部位を検出できた場合、左右の手と胴、手同士、左右の前腕と胴、前腕同士、片手と反対の前腕の計 8 組を調べます。手を動かす骨と前腕を動かす骨は別に分類します。ひねり専用の骨が主に袖を動かす場合、担当者は `mesh-settings.json` の `parts` にその骨も追加してください。手と反対の前腕の交差が混在する場合、担当者は `diagnose` で手と胴の指摘番号を確認し、`refine --fix hand-path --from-surface` に `--problem` で一件ずつ指定します。手首の位置を保って袖を避ける方法は [肘の編集](elbow.md) にあります。

処理が `--audit auto` で領域を見つけられなかった場合、`delivery.json` は `missing_regions` にその部位を記録します。書き出しまで進んだ処理は `status=review` を返します。`coverage.intersections` が `tested` でも、その判定が示す対象は今回検査できた組だけです。担当者は `regions.json` の `inventory` で各物体の面の数を確認し、未検査の組を `mesh-settings.json` に加えて再実行してください。処理は胴の候補を選ぶとき、最大の重みを持つ骨が複数あっても、すべてが胴にあればその頂点を含めます。肩や腰との境界は未検査の場合があります。

担当者は詳細な条件を一つの JSON に保存して `--requirements` に渡せます。次の例の `Body` と `Gloves` は例示用の名前です。担当者は対象モデルの名前に置き換えてください。

```json
{
  "schema": "astra.framing/1",
  "rules": [
    {"shot": 2, "required": ["hands", "face"], "margin_px": {"top": 32, "left": 16, "right": 16}},
    {"beats": [10, 11], "required": ["r_hand"], "margin_px": 20}
  ],
  "regions": {
    "hands": {"objects": ["Body", "Gloves"], "dominant_roles": ["l_hand", "r_hand"], "include_children": true}
  },
  "ease_seconds": 0.6
}
```

`check-camera` は `regions` に指定した名前だけを実際の形状でも調べます。上の例では `r_hand` 単独の条件には代表点を使います。担当者は同じ形式の `required` と `margin_px` を計画の各 `shots` にも書けます。`margin_px` は画面端からの距離を画素で指定します。方向別に指定すると、処理は省略した辺の余白を 0 とします。`minimum_px` の負の値は画面外へのはみ出しです。`clipped_frames` は実際にはみ出した区間です。`required_margin` には、部位が映っていても余白が足りない区間も含まれます。

処理は最初に画面を上下左右にずらし、移動だけで不足するときに画角を広げます。`frame_adjust` は横の移動、縦の移動、画角の倍率を順に記録します。移動の単位は画面の高さです。`ease_seconds` は元の構図から補正した構図までの片道の秒数です。初期値の 0 では処理は同じカット全体に一定の補正を加えます。担当者が秒数を指定すると、処理は等倍で移動だけを追加できる場合に、余白が不足する前に移動し、合図が終わった後に構図を戻します。`shift_window` は開始、到達、戻り開始、終了の時刻をカット内の比率で示します。時間が足りない側では、処理は移動速度を上げずに補正を保ちます。担当者は解像度や縦横比が変わるたびに再検査してください。

## 3. 担当者は交差した箇所だけを直します

担当者は `diagnose` で `hand_path` が付いた指摘を探します。`hand_path.offset_cm` は手を外、前、上へ動かす推定量です。次のコマンドは、手と胴の交差があった場合に、推定した方向と距離で補正案を作ります。担当者が一件だけを選ぶ場合は、`refine` に `--problem 1` のように `items[].problem` の番号を追加します。処理は該当する区間の前後に指定した移行時間を加えます。担当者は `--frames` で移行時間を含む補正範囲をさらに限定できます。

```powershell
& $ad diagnose cut/report.json --code collision --limit 4
& $ad refine cut/motion.json --report cut/report.json --fix hand-path --from-surface --fade 10 -o adjusted.json
& $ad finish adjusted.json $model --requirements cut/requirements.json --audit cut/audit-config.json --width 960 --height 540 -o checked
& $ad compare cut/report.json checked/report.json -o change.json
```

処理は `--audit auto` が選んだ `l_hand`、`r_hand` と `torso` の組について、手と高さが重なる胴の面を使います。検査処理は肩に対する前方から外側を通り後方へ至る 9 方向で、手と胴が離れる距離を見積もります。補正処理は区間全体で必要な移動量が最も小さい方向を使います。同じ側で移行時間が重なる場合は、処理が区間をまとめ、両方に対応する距離を使います。担当者は `--joint r_hand` または `--joint l_hand` で対象を片手に絞れます。

担当者は検査対象の三角形、関節の制限や動きの意味を確認してください。手が服に触れる演技や、手が身体の前後を移る動作では、補正量が過大になる場合があります。処理は指先が望ましい位置に届くことを保証しません。検査が全フレームを対象としていない場合、対象の領域が不完全な場合、または予備検査で指定外の物体を隠した場合、処理は移動量を提案しません。担当者は以前の検査結果に移動量の推定に必要な面の記録がない場合、この版で再検査してください。

比較処理はモデル、骨格、検査設定、フレーム数と毎秒の枚数を照合します。`intersections.status` が `compared` なら、`pairs` 内の `before`、`after`、`delta` は組ごとの交差フレーム数と差です。`compared_window` なら、担当者は [部分検査の手順](capabilities.md) に沿って `tested_ranges` の範囲に限定して差を読みます。処理は未検査や条件の違いを交差ゼロとして扱いません。担当者は `increased`、`change.held_s` と実際の動画も見て、合図と動きの大きさが維持できたかを判断します。

### 担当者は移動量を直接指定することもできます

次の例では、担当者が手を少し身体から離します。担当者は実測した交差と演技の意図に合わせて移動量を決めます。各行の移動量とフレーム範囲は指定方法を示す値です。手と胴の交差がある場合に担当者は 1 行目を使います。両手が重なる場合は担当者が 2 行目の片手と区間を選びます。担当者は不要な処理を省き、次の入力名を直前の出力名に変更します。

```powershell
& $ad refine cut/motion.json --fix hand-path --report cut/report.json --offset-cm 2 9 0 --fade 10 -o path.json
& $ad refine path.json --fix hand-path --joint r_hand --frames 98:124 --offset-cm 10 0 0 --fade 9 -o separate.json
& $ad refine separate.json --fix smooth --frames 133:158 --fade 6 -o softened.json
& $ad inspect-rig $model --calibrate-soles -o calibrated.json
& $ad retarget softened.json calibrated.json -o fitted.json
& $ad finish fitted.json $model --requirements cut/requirements.json --audit cut/audit-config.json --glb --width 960 --height 540 --frames 1:240 -o revised
```

`--offset-cm` は踊り手から見て外、前、上の順に移動量を指定します。正の「外」は左右の手で反対方向です。負の値も指定できます。処理は元の肘の曲がる向きと手の向きを参照し、肩と肘の位置関係を解き直します。指の局所回転、反対側の腕、足運びを維持します。腕の長さと角度制限によって、手が指定した位置に届かない場合があります。処理は移動量を cm で修正履歴に残します。体格が異なる場合は担当者が移動量を再考してください。

`--report` と `--offset-cm` を使う場合、処理は `l_hand` または `r_hand` の片方を含む交差の区間を選び、`--fade` で指定したフレーム数だけ前後に移行区間を加えます。`--frames` で外側の範囲を限定できます。両手同士の交差では、担当者はどちらを動かすか決めて `--joint` と `--frames` を直接指定してください。`--protect` は [守る手と保持時間](protection.md) を指定します。補正処理だけでは新しい面の交差は分かりません。担当者は `finish` か `audit-mesh` で再度測定してください。

担当者は `diagnose` の `items[].problem` にある番号を使って、問題の前後だけを再生できます。番号は元の `issues` の先頭を 1 と数えます。`--padding` は前後に加える秒数です。次の例では、補正前の画角に指摘がある場合に、処理がその撮影条件で動画を作ります。

```powershell
& $ad render-preview first/motion.json --model $model --problems cut/before-camera.json --problem 1 --padding 0.5 --speed 0.5 --engine quick -o focus.mp4
```

## 4. 担当者は長い検査を再開できます

```powershell
& $ad audit-mesh cut/motion.json $model --config cut/audit-config.json --progress --resume-dir parts --batch-size 60 -o surface.json
& $ad evaluate cut/motion.json --audit surface.json --verification cut/verification.json --camera-report cut/camera.json -o all.json
```

処理は進捗を標準エラー出力に 1 行ずつ JSON で書きます。標準出力は最終結果です。担当者は中断後に同じ入力、同じ区間幅、同じ `--resume-dir` と未使用の出力名で再実行します。処理は書き終わった区間の内容と順序を確認し、中断した区間を最初からやり直します。`--batch-size` の単位は選択したフレームの数です。担当者は検査記録専用に空のフォルダーか未使用の名前を指定します。`finish` の再開時は新しい `-o` と同じ `--resume-dir` を使えます。処理が再利用するのは面と靴底の検査です。

カメラだけを変更した場合、担当者は `finish` に `--reuse-audit cut/motion.json surface.json` を渡すか、`evaluate` に `--audit surface.json --audit-from cut/motion.json` を渡せます。処理は元の動作と検査結果の識別子を照合し、撮影計画を除く入力と表情が同一の場合に、`coverage.intersections.reused_from` に出所を残します。担当者は外部参照のモデルやシーン内の仕組みが変わった場合に検査をやり直してください。

## 5. 担当者は表情付きの GLB を納品前に再生します

担当者は [表情の制御元を設定](channels.md) したモデルを使います。次の例では、`blink_l`、`voiceA`、`voiceI` は例示用の制御元の名前です。担当者は `export.json` の `morphs.sources` にある実際の名前に置き換えます。表情の対応がないモデルの場合、担当者はこの工程を省きます。

```powershell
& $ad export motion.json character.blend --morphs --result export.json -o dance.glb
& $ad verify-glb dance.glb --result export.json --pair blink_l 'voiceA,voiceI' --active-above 0.2 -o playback.json
```

処理は `--morphs` で、形状の混ぜ具合を表す重みを全フレームで保存値と照合します。`--result` を指定すると、担当者は各形状の `reason`、省略または照合できなかった個数、対応する制御元と出力先を読めます。`verify-glb` は同じファイルの内容を確認し、新しいシーンを元の毎秒のフレーム数に設定して読み込みます。処理は各組で少なくとも一つの重みが指定値を超えた時刻を同時使用と数えます。担当者は `--pair` と `--active-above` の両方を省けます。`--frames 1:30` などで一部だけを確認することもできます。

`max_abs_error` は各キーに記録した重みと整数フレーム再生値の最大差です。`max_interpolated_error` は単精度の時刻で線形補間した予測と再生値の最大差です。これらの値は表情の見栄えを評価しません。`tested` は指定範囲の測定を実施したことを表します。担当者は `unmatched`、`export_status`、`peak` も確認してください。GLB に撮影カメラや照明は入りません。担当者はそれらを編集用の `.blend` で受け渡します。

表情や衣装の変形に負の重みを使う場合、担当者は `export.json` の `morphs.warnings` と `playback.json` の `warnings` を確認してください。両方の `negative_targets` は、GLB の動作全体で一度でも負の重みを記録した形状の数です。読込先が負の値を制限すると、保存時に `verified` でも再生中に形状が変わります。`verify-glb` は実際に再生したフレームで、二つの最大差のいずれかが 0.001 を超えると警告を追加します。処理は警告によって `status` や形状を変更しません。
