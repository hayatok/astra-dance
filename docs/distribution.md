# Astra Dance 0.8.0 の導入と使い方

Astra Dance は、人型モデルの骨格に合わせて拍ごとの動作を作成します。担当者は、作成した動作の一部を修正したり、指先まで映るように撮影範囲を調整したりできます。ツールは編集用の Blender ファイル、確認用の動画と検査記録を新しい出力先に保存します。

新しい振り付けを考える場合、担当者は [設計表を使った制作手順](docs/composition.md) に沿って、同じ音で足から動く案と視線から動く案を比べます。担当者は試写ページで残す動きと直す箇所を決め、採用した計画を編集用の動作に変換します。下記の `run` はモデルの読み込みと動作を一度に確認するために使えます。

担当者は `docs/staging.md` に従い、曲のどこでどの形を見せるかを指定できます。計画器は 4 拍子の自動計画で、見せ場へ向かう踏み替えや腕の準備を組み立てます。担当者は 0.6.0 の自動計画を使う場合に `--phrasing full` を指定してください。

担当者は `docs/movement.md` に従い、身体が体重を受ける時刻と正面からの見え方を調べます。`report.json` の `selection.status` が `revise` の場合、`run` と `finish` は指定した形式のファイルに `draft` という名前を付けます。`preview` の場合も、担当者は等速の試写で演技を確認してから採用します。

## 担当者は本体を導入します

担当者は Windows で本体 ZIP を展開し、`install.ps1` があるフォルダーで PowerShell 7 を開きます。開発者は Windows 11、Python 3.13.5 と Blender 5.3.0 を使用しました。担当者は `$env:ASTRA_BLENDER` に Blender の実際の場所を指定します。

```powershell
$env:ASTRA_BLENDER = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
./install.ps1 -Pinned
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
& $ad --version
```

インストール処理は現在のフォルダー内に Python の専用環境を作成し、必要なライブラリを取得します。担当者は `-Pinned` で Windows の Python 3.13 向けの版を指定できます。担当者は別の Python を使う場合や外部接続を避ける場合に `docs/install.md` を参照してください。導入済みの担当者は新しい端末で `$env:ASTRA_BLENDER` と `$ad` だけを設定します。

## 担当者は入力に合わせて開始位置を選びます

配布物はモデルや楽曲、作例を含みません。担当者は利用できる人型のリグ付きモデルを用意し、`$model` に実際のパスを指定します。リグはモデルの姿勢を制御する骨格と制約です。担当者は入力の原本を保ち、再実行のたびに未使用の出力先を選んでください。

```powershell
$model = 'D:\Production\character.blend'
& $ad run $model --bpm 120 --beats 16 --style pop --no-auto-refine --export none --preview video --engine quick --width 540 --height 640 -o first
& $ad diagnose first/report.json --limit 3
```

この指定で処理は毎分 120 拍の 16 拍分を作り、自動修正を省きます。担当者は `first/preview.mp4` で動きと速さを確認できます。担当者は手元の音源を使う場合に `--bpm 120 --beats 16` を `--audio 'D:\Production\song.wav'` に置き換えます。処理は `run --audio` の音源を解析し、動画の試写には音声も入れます。担当者が `--score score.json` と `--audio` を一緒に指定して `--preview video` または `--preview diagram` を選ぶと、処理は確定済みの拍を使い、音源を試写だけに使います。担当者は `first/score.json` の拍と曲構成、`first/plan.json` の着点を確認します。処理が終了値 3 で骨格の解析を止めた場合、担当者は `first/rig.json` の `issues` を確認します。

既に Astra Dance の `motion.json` がある場合、担当者は `run` を省略できます。担当者は対応するモデルと動作を次のコマンドに渡し、見せたい拍を指定します。処理は 0 拍目から数え、4 拍目から 12 拍目の直前まで両手と顔に 26 画素の余白を確保する構図を探します。担当者はカット単位で指定する場合に `--beats 4 12` を `--shot 2` のようなカット番号の指定に置き換えます。カット番号は 1 から始まります。

```powershell
& $ad finish first/motion.json $model --beats 4 12 --keep hands,face --margin-px 26 --ease-seconds 0.6 --width 960 --height 540 --audit auto --progress -o cut
& $ad diagnose cut/report.json --limit 3
```

担当者は `cut/delivery.json` の `status` と `next` を確認します。`review` は出力後に確認事項が残っている状態です。処理が部位や画角を確定できない場合、担当者は設定を直してから別の保存先で再実行します。出力後、担当者は `cut/preview.mp4` で動きの大きさと指先の見え方を確認し、`cut/dance.blend` で全時間の動作を編集します。自動の交差検査は選んだ面の組だけを対象とします。担当者は `cut/report.json` の `coverage` で検査範囲を確認してください。

## 担当者は手と胴の交差がある区間を直せます

担当者は `& $ad diagnose cut/report.json --code collision` で交差の指摘を読みます。`hand_path` のある指摘には、処理が手と胴の表面から見積もった移動量が入っています。該当する指摘があるとき、担当者は次の手順で補正案を保存し、同じ条件で再検査できます。担当者は一件だけ試す場合、`refine` に `--problem` と指摘の `problem` 番号を追加します。

```powershell
& $ad refine cut/motion.json --report cut/report.json --fix hand-path --from-surface --fade 10 -o adjusted.json
& $ad finish adjusted.json $model --requirements cut/requirements.json --audit cut/audit-config.json --width 960 --height 540 -o checked
& $ad compare cut/report.json checked/report.json -o change.json
```

担当者は `change.json` の `intersections.status` が `compared` のときに `intersections.pairs` で交差したフレーム数の増減を確認し、映像で手の動きが演出意図に合うかを確かめます。担当者は衣装に意図して触れる動きや顔の近くで止める合図を保持する場合、補正を適用する前に `docs/protection.md` を参照してください。

## 担当者は必要な資料だけを参照できます

| 制作上の目的 | 本体 ZIP 内の資料 |
| --- | --- |
| 担当者が見せ場や再演を設計する | `docs/staging.md` が主題と到達拍の指定を、`docs/highlights.md` が跳躍、旋回、手の保持や表情の試写を説明します。 |
| 担当者が修正と再検査の範囲を絞る | `docs/capabilities.md` が工程の選択を、`docs/elbow.md` が手を残す肘の編集を、`docs/outline-materials.md` が表面、輪郭と撮影カメラの検査を説明します。 |
| 担当者が Codex に制作を依頼する | 担当者は `skills/astra-dance/SKILL.md` を指定し、本体の実行パス、入力、演出の意図と出力先を伝えます。単独のスキル ZIP は同じ手順と参照資料を含みます。 |
| 担当者が動作を計画し、途中から再開する | `docs/manual.md` が計画、診断、部分修正、書き出しを説明します。`docs/diagram.md` が接地と軌跡の確認方法を説明します。 |
| 担当者がカットと衣装を調整する | `docs/delivery.md` が部位指定、手の経路、検査の再開と表情付き GLB の再生を説明します。GLB は形状と動作をまとめるファイル形式です。 |
| 担当者が拍、指、合図を指定する | `docs/beat-alignment.md`、`docs/channels.md`、`docs/protection.md` が外部の拍、各骨の制御元、修正時に残す着点と時間を説明します。 |

担当者は `& $ad --help` でコマンド一覧を、`& $ad schema intent` で演出指示の形式を確認できます。担当者は入力素材と書き出したファイルを使用する前に、それぞれの利用条件を確認してください。本体は Python、Blender、第三者のライブラリや学習済みモデルを同梱しません。
