---
name: astra-dance
description: エージェントは、楽曲や拍に合わせてリグ付き人型モデルに独自のダンスを付けるとき、別の体格へ振り付けを移すとき、または Blender で接地や衣装を検査して部分修正するときに Astra Dance を使います。
---

# Astra Dance で人型モデルの動作を制作する

担当エージェントは、楽曲の中で観客に見せたい動作を決め、各モデルで実行できる姿勢に変換してください。リグはモデルの姿勢を制御する骨格と制約を指します。担当者はリグ付きの入力ファイルと、利用可能なローカル音源、拍時刻表、またはテンポと拍数を用意します。担当者は元ファイルを保ち、新しい出力名を指定してください。

担当者は最初に本番音源の長さと拍の曖昧さを調べ、残すべき手の着点、保持時間、画面に収める部位を決めます。担当者は動作、画角、実際の面の交差を分けて記録し、問題が出た拍やフレームだけを直します。担当者は提供する形式で表情、接地、カメラを確認し、未検査の部分を明記してください。制作済みの動作があるときは、担当者は [撮影、部分修正と書き出し](references/delivery.md) に進めます。

## 担当者は最初に再生できる状態を作ります

担当者は `astra-dance --version` を確認してください。未導入の場合、担当者は配布フォルダーの `install.ps1` を PowerShell 7 から実行し、表示された仮想環境の Python を使えます。担当者は以下のコマンドを本体の展開先で実行します。担当者は導入済みの場合に 1 行目を省き、`$model` を依頼の対象モデルの場所に置き換えてください。スキルだけを展開した場合は、担当者が本体の導入先を確認してください。

```powershell
./install.ps1
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
$model = './character.blend'
& $ad --version
& $ad run $model --bpm 116 --beats 16 --style pop --no-auto-refine --preview sheet -o take01
& $ad diagnose take01/report.json --limit 3
& $ad render-preview take01/motion.json --model $model --engine quick --views front --width 540 --height 640 -o take01/front.mp4
```

処理は標準出力に JSON の概要を返し、`take01` にリグ、拍、計画、動作、評価、プレビュー、編集用の `dance.blend` を保存します。エージェントはエラー時に標準エラーと終了値を確認します。終了値 3 の場合、担当者は保存した `rig.json` の `issues` を読み、[骨格と衣装](references/rig.md) に従って対応を直します。終了値 0 でも担当者は評価の `summary` と動画を確認してください。

スキルと実行プログラムは別々に配置できます。担当者は実際の `$ad` が 0.6.0 以降を指すことを確かめます。担当者は `--no-auto-refine` で初稿を残し、必要な区間だけを修正できます。担当者は手と胴の交差に対して、`finish --audit auto` の診断を読み、`refine --fix hand-path --from-surface` と `--problem` で指定した一件だけを補正できます。簡易描画の `quick` は動きの確認用です。担当者は材質や顔の見え方を調べる場合に `--engine eevee --stage daylight` を指定してください。

## 担当者は目的に合わせて振り付けを設計します

1. 担当者は `analyze-music --audio 曲.wav -o score.json` で拍の時刻を作り、実際の曲と照らして `times` と `sections` を直します。拍番号は 0 から始まり、末尾は終端秒です。フレーム番号は 1 から始まります。音源を使えないときは担当者が拍時刻表か BPM と拍数を用意します。
2. 担当者は、サビで再認識させる短い動きのまとまりを一つ決めます。振付師はこのまとまりをモチーフと呼びます。担当者は A メロに予告、B メロに準備、サビに主題、次のサビに向きや高さを変えた主題を置きます。担当者は [ジャンルと構成](references/design.md) を参照して `intent.json` を作り、`& $ad validate intent.json --kind intent` で項目を確認します。
3. 担当者は [曲の区間ごとの演出](references/direction.md) と [サビの緩急](references/performance.md) を参照します。担当者は足の支持と次の一歩を先に決め、顔を見せたい拍から逆算して肩、肘、手の経路を選びます。担当者は切り替えの前後で腕を通せる空間を確認し、決め姿勢の間も体重移動や呼吸を必要に応じて残します。足を保って腕だけを変える場合、担当者は同じ計画の `hands` を編集し、`phrases` と `footprints` を維持します。
4. 担当者は同じモデルと画角で候補を比較し、等速でリズムと主題、半速で手と顔、足裏と膝を確認します。衣装が広がるモデルでは担当者がメッシュの組を指定し、全フレームで交差を調べます。映像と数値の確認手順は [問題の検出と修正](references/review.md) に記載しています。

```powershell
& $ad inspect-rig $model -o rig.json
& $ad plan-choreography score.json --intent intent.json -o plan.json
& $ad generate-motion plan.json rig.json -o motion.json
& $ad evaluate motion.json -o report.json
& $ad diagnose report.json --limit 4
& $ad refine motion.json --report report.json --frames 12:36 -o revised.json
& $ad evaluate revised.json -o after.json
& $ad compare report.json after.json -o difference.json
& $ad check-camera revised.json --width 1280 --height 720 -o framing.json
& $ad render-preview revised.json --model $model --views mv --width 1280 --height 720 -o rehearsal.mp4
& $ad apply-motion revised.json $model --camera mv --width 1280 --height 720 --stride 1 --result measured.json -o dance.blend
```

担当者は `12:36` を診断した区間に置き換え、元の演出と実測値を確認して採用案を決めます。上の例は修正案を採用する場合を示します。自動修正が対象にしない指摘や過剰な補正について、担当者は動作の着点や時刻を直し、計画から再生成してください。担当者は必要に応じて `export revised.json $model -o dance.glb` も実行します。処理は衣装の物理シミュレーション、すべての制約リグ、専用形式の表情や材質の再現を保証しません。担当者は提供用のファイルを開き直し、評価範囲、手動で判断した箇所、未確認の点を依頼者へ伝えてください。
