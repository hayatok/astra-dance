# Astra Dance 0.5.0

Astra Dance は、エージェントが人型の 3D モデルにオリジナルのダンスを付けるための Python ツールです。エージェントは、曲の構成、足運び、手の着点、視線、強弱と保持時間を拍単位で指定します。生成処理は、モデルの骨の構成と長さに合わせて関節の運動を計算します。担当者は Blender の編集用ファイルと確認映像を出力し、接地や身体の重なりに問題がある区間を修正できます。

## 担当者が最初の作例を作る手順

開発者は Windows 11、Python 3.13.5、PowerShell 7 と Blender 5.3.0 で確認しました。利用者は Astra Modeler を導入する必要がありません。担当者は [インストール手順](docs/install.md) に従い、配布 ZIP を新しいフォルダーに展開します。次の例はその直下で実行します。Git のソースだけを使う場合、担当者は `$model` に手元の人型モデルのパスを指定してください。

```powershell
./install.ps1 -Pinned
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
$model = './samples/athlete.glb'
& $ad run $model --bpm 116 --beats 16 --style pop --preview sheet -o take01
& $ad diagnose take01/report.json --limit 3
& $ad render-preview take01/motion.json --model $model --engine quick --views front --width 540 --height 640 -o take01/front.mp4
```

担当者は `take01/front.mp4` で速さと重心移動を確認し、`take01/dance.blend` で動作を編集できます。ソフトウェアは既存の出力先を上書きしません。担当者は再試行時に新しい名前を使ってください。骨の対応を決められない場合、処理は終了値 3 と `rig.json` の指摘を返します。

## 担当者が目的に合わせて参照する資料

| 目的 | 参照する資料 |
| --- | --- |
| Codex が制作を担当する | 担当者は [SKILL.md](skills/astra-dance/SKILL.md) と同じフォルダー内の参照資料をまとめて使用します。 |
| 踊りを作り直す、途中から再開する | [操作マニュアル](docs/manual.md) がモデルの読み込み、診断、修正、比較、出力を説明します。 |
| 動きを設計する | 担当者は [振り付けの組み立て方](docs/sequences.md) と [構成の考え方](skills/astra-dance/references/design.md) を読み、[40 拍の例](examples/reply)、[移動旋回](examples/sweep)、[跳躍](examples/accent)、[片膝を下げる動作](examples/low)、[股関節からの前傾](examples/hinge) を変更できます。 |
| 入力を作る、機能を組み込む | 担当者は [設計と Python の呼び出し例](docs/architecture.md)、[データ仕様](docs/formats.md)、[JSON の定義](src/astra_dance/schemas) を参照します。 |
| 適用範囲と残る問題を確認する | [リリース時の確認記録](docs/release.md) が対応リグと形式、既知の制約、検証結果を示します。 |
| 根拠と変更点を調べる | [実演の測定](docs/research/videos.md)、[手法の比較](docs/research/methods.md)、[複数モデルの検証](docs/research/variety.md)、[各版の変更記録](docs/research/iterations.md) に開発者が出典と条件を記録しました。 |
| 素材を扱う | 担当者は [利用条件](docs/licenses.md) と [作例の出典](docs/samples-credit.md) を確認してください。 |

この版は、エージェントによる制作を支援します。検査は物理的な安定性、演技の魅力、服の干渉がないことを保証しません。担当者は完成前に対象モデルを等速と低速で見比べてください。
