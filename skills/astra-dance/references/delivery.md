# 担当エージェントが制作中の合図を残して納品する手順

担当者は配布フォルダーで PowerShell 7 を開き、`$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path` と `& $ad --version` を実行します。担当者はこの手順で 0.8.0 を使います。スキル単体には実行プログラムが含まれません。担当者は入力の原本を残し、保存先には未使用の名前を指定します。

担当者は `audit-mesh` の設定に `outline_materials` を追加し、輪郭専用の材質名を配列で指定できます。処理は `by_material` で表面同士、輪郭を含む面、材質不明の面の交差を分けて記録します。担当者は輪郭線と表地が共有する材質を指定しないでください。`contact_camera` に `{"name":"Camera","max_samples":3}` のように実際の撮影カメラ名を指定すると、処理は交差の候補点と手前の面を調べます。処理は半透明や画面全体の見え方を判定できないため、担当者は実際の描画でも確認してください。

担当者は GLB に負の表情や衣装の値がある場合、書き込んだ値と再生値を区別します。担当者は `verify-glb` で読み直し、負の値が制限されたチャンネルを確認します。処理は正と負の二つの変形への自動変換を行いません。

## 担当者は振り付けの前に音源と骨格を確認します

- 担当者は `analyze-music` の結果で曲の長さ、拍の候補と信頼度を調べます。別の編集版の拍がある場合、担当者は `& $ad align-beats --beats beats.json --audio song.wav -o score.json` を使います。`beats.json` の `times` は秒です。`every: 2` と `phase: 0` または `1` は採用する拍を一つおきに選びます。担当者は `anchors` に `{"beat": 8, "time": 4.0}` のような固定位置を記録できます。担当者は末尾の不足と補間箇所を確認し、曲の区間を編集します。
- 担当者は `& $ad inspect-rig $model --calibrate-soles -o raw.json` を実行し、`ready`、`roles`、`channel_info` を確認します。担当者は `--map mapping.json` で指の曲げ軸、補助骨と表情の担当を指定できます。担当者はプロパティの名前と、それを実際に参照する物体の両方を調べます。
- 担当者は `run` で初稿を作る場合に `--no-auto-refine` を指定します。指や髪の動きを別に編集した場合、担当者は `generate-motion` の `--preserve-from` に同じ骨格と時刻の動作を指定します。担当者は `external.missing` に残った骨を確認してください。

## 担当者は見せ場を撮影します

担当者は `channel_info.expressions` の `shape_candidates` と `verify-model` の `shape_conflicts` を確認します。別の物体にある同名の値が顔の変形を制御している場合、担当者は表情の対応を調べてください。担当者は、まばたきや歌う口の変化を試写でも確認します。

担当者は `$model` に手元のモデルを指定します。次の例では担当者が 16 拍の動作を付け、中央の 8 拍を調整します。担当者が制作中の動作を持つ場合、`run` を省いて `finish` にその動作とモデルを渡します。

```powershell
$model = './character.blend'
& $ad run $model --bpm 120 --beats 16 --style pop --no-auto-refine --export none --preview none -o cue
& $ad finish cue/motion.json $model --beats 4 12 --keep hands,face --margin-px 26 --ease-seconds 0.6 --width 960 --height 540 --audit auto --glb -o take
& $ad diagnose take/before-camera.json --code required_margin --limit 2
& $ad diagnose take/report.json --code collision --limit 3
```

担当者は 1 から数えた `--shot` または 0 から数えた `--beats 4 12` で区間を指定します。`finish` は手と指の表面を自動で選び、顔には代表点を使います。担当者は `--prepare-only` で物体の候補と編集用の設定を先に取り出せます。`--audit auto` の検査対象は候補になった左右の手と前腕、胴と靴底です。担当者は衣装の組や縫い目の除外を `mesh-settings.json` に加え、`--audit ファイル名` で指定できます。

担当者は `delivery.json` の `status` と `next` を読みます。処理が `selection.status` に `revise` を返したら、担当者は `files.blend` と `files.glb` が指す下書き（`draft`）を修正します。`needs_regions` または `needs_framing` は、処理が条件を満たす撮影案を保存できなかったことを示します。`review` は担当者の確認が必要です。担当者は `preview.mp4` で合図と前後の身振りを、`dance.blend` で全曲の動作を確認します。`report.json` の `coverage` が `untested` または `partial` を示す項目に対し、担当者は「問題なし」と報告しないでください。

## 担当者は該当する腕と区間だけを直します

担当者は補正前の画角に指摘がある場合に 1 行目を使います。担当者は手と胴の交差を検出した場合に 2〜4 行目を使います。

```powershell
& $ad render-preview cue/motion.json --model $model --problems take/before-camera.json --problem 1 --padding 0.5 --speed 0.5 --engine quick -o focus.mp4
& $ad refine take/motion.json --fix hand-path --report take/report.json --from-surface --fade 10 -o revised.json
& $ad finish revised.json $model --requirements take/requirements.json --audit take/audit-config.json --width 960 --height 540 -o take2
& $ad compare take/report.json take2/report.json -o change.json
```

担当者は `--problem` に `diagnose` の `items[].problem` を指定します。画角の指摘と動作の指摘には別々の番号があります。担当者は `refine` の対象を一件に限定する場合に `--report` へ渡した動作の指摘番号を使います。

担当者は `finish --audit auto` で前腕と胴、前腕同士も検査できます。処理は手と反対の前腕も調べます。担当者は `regions.json` で袖が選ばれたかを確認します。手と袖の指摘も含む場合、担当者は `--from-surface` を使う際に `--problem` で手と胴の指摘を一件ずつ選びます。

`--from-surface` は、全フレームで検査した `l_hand` または `r_hand` と `torso` の交差を対象にします。担当者は `hand_path.offset_cm` で推定量を確認し、意図的に胴に触れる手を保護してください。処理は同じ手で移行時間が重なる区間をまとめます。担当者は `change.json` の `intersections.status` が `compared` の場合に、`pairs` の `before` と `after` で交差したフレーム数を比較します。処理は未検査や別のモデルで得た数値を比較しません。

担当者は推定量を使わない場合、`--from-surface` を省いて `--offset-cm` に身体の外、前、上への移動量を cm で指定します。担当者はモデルの体格と交差の深さを見て、各方向の移動量を決めてください。両手同士が交差したら、担当者は `--report` を外し、`--joint r_hand --frames 98:124` のように片手と範囲を選びます。担当者は守りたい着点を `--protect` に `{"rules":[{"beat":8,"side":"l"}]}` のような JSON ファイルで指定できます。担当者は採否の理由、指摘の増加、両手を止める時間も確認します。

## 担当者は最終の形式で確認します

担当者は `finish --audit auto` の `missing_regions` と `regions.json` の面数を確認してください。`coverage.intersections` の `tested` は、検査した組だけに適用されます。担当者は検出できなかった部位があれば `mesh-settings.json` に検査する物体と組を指定します。

担当者は `audit-mesh` の `--progress --resume-dir parts` で完了区間を残せます。カメラだけを変えた場合、担当者は `finish` に `--reuse-audit take/motion.json take/audit.json` を渡せます。担当者は `coverage.soles` で足の前後二点、平らな接地、支点切り替え、実際の回転中を分けます。

表情を動かすモデルでは、担当者は `finish` に `--morphs --playback` を追加します。`export.json` は書き出した重みと省略理由を、`playback.json` は再生した重みとの差を示します。カメラと照明は編集用シーンに保存されます。担当者は GLB を使う制作環境で顔と手の見え方を確認します。
