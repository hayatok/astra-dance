# Astra Dance 0.8.0

Astra Dance は、エージェントが人型の 3D モデルにオリジナルのダンスを付けるための Python ツールです。エージェントは、曲の構成、足運び、手の着点、視線、強弱と保持時間を拍単位で指定します。生成処理は、モデルの骨の構成と長さに合わせて関節の運動を計算します。担当者は Blender の編集用ファイルと確認映像を出力し、接地や身体の重なりに問題がある区間を修正できます。

生成器は全身の重さの配分を仮定し、足を踏み替えるときの腰、跳躍中の重心、腕を振るときの上体の動きを調整します。評価器は、足裏で身体を支えにくい時刻、正面で腕が重なる姿勢、毎回同じ立ち姿に戻る区間を示します。担当者は [身体の動きと採否の判断](docs/movement.md) で調べ方を、[比較記録](docs/research/human-motion.md) で実測値と限界を確認できます。

## 担当者はどの作業から始めるかを選びます

新たに振り付けを作る場合、担当者は [曲から見せ場を作り、試写を経て全曲に広げる手順](docs/composition.md) から始めてください。担当者は `design` で「誰が誰にどんな行動を取るか」を決め、同じ音で手足の入り方を変えた案を作ります。`rehearse` は画面を分けて各案を再生できる動画と、動作の前後に移動できる試写ページを保存します。担当者は残す動きと変える動きを記録し、`plan-choreography` で採用案を全曲の計画に戻します。

担当者は例えば、手元の 16 拍以上の曲に対して `design score.json --focus 0 8 --action invite --reprise 8 insist -o phrases` で、静かに招いた手を再び強く差し出す案を作れます。担当者は初回の `power` を下げ、再演で何を変えるかを決めます。`rehearse phrases rig.json --scenes --takes step look -o rehearsal` は両場面を続けて比較する映像を作ります。担当者は実際の衣装と曲で試すときに `--model` と `--audio` を加えます。

開発者は [同じ曲の初回と再演を作り直した記録](docs/research/design-session.md)、[実演で手と足が開く順を調べた記録](docs/research/eta-study.md)、[速い曲で脚を振り出した比較](docs/research/swing-preparation.md) に制作上の判断と限界を記しました。

担当者は [見せ場の設計](docs/staging.md) で主題となる手の形と動作の順序を指定できます。計画器は歌や打音の強調と準備時間から到達拍を選び、踏み替え、胸の向き、視線、手の保持を組み立てます。担当者は提案された拍を取り出して変更できます。開発者は [実演から緩急を測った記録](docs/research/dance-contrasts.md) と [同じ曲で三つの案を比較した記録](docs/research/arrangement-study.md) に根拠と限界をまとめました。

既に動作がある場合、担当者は [見せ場の音声付き試写](docs/highlights.md)、[手の位置と向きを保つ肘の修正](docs/elbow.md)、[輪郭と表面の交差の区別](docs/outline-materials.md) から選べます。担当者は [操作の使い分けと再検査](docs/capabilities.md) で作業中に調べ直す範囲を絞れます。

## 担当者が手元のモデルに動作を付ける手順

開発者は Windows 11、Python 3.13.5、PowerShell 7 と Blender 5.3.0 で確認しました。利用者は Astra Modeler を導入する必要がありません。担当者は [インストール手順](docs/install.md) に従い、配布 ZIP を新しいフォルダーに展開します。配布物はモデル、音源、映像、振り付けのサンプルを含みません。担当者はインストール先で次のコマンドを実行し、`$model` に手元の人型モデルのパスを指定してください。

```powershell
./install.ps1 -Pinned
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
$model = './character.blend'
& $ad run $model --bpm 116 --beats 16 --style pop --no-auto-refine --preview video --engine quick --width 540 --height 640 -o take01
```

担当者は `take01/preview.mp4` で速さと重心移動を確認し、`take01/report.json` の `selection.status` を読みます。担当者は `revise` なら `take01/draft.blend`、それ以外なら `take01/dance.blend` で動作を編集できます。処理が問題を報告した場合、担当者は `& $ad diagnose take01/report.json --limit 3` で最初の 3 件を確認できます。処理は既存の出力先を上書きしません。担当者は再試行時に新しい名前を使ってください。骨の対応を決められない場合、処理は終了値 3 と `rig.json` の指摘を返します。

## 担当者が合図を残して撮影する手順

担当者は見せたいカットと余白を指定できます。次の例では、担当者は先ほどの初稿の 4 拍目から 12 拍目の直前まで、両手と顔に余白を確保します。処理は曲の先頭を 0 拍目と数えます。`finish` は骨の影響が強い頂点から手の範囲を選び、画角を補正して再検査します。処理は踊りのデータを保持します。

```powershell
& $ad finish take01/motion.json $model --beats 4 12 --keep hands,face --margin-px 26 --ease-seconds 0.6 --width 960 --height 540 --audit auto --glb -o cut
& $ad diagnose cut/report.json --limit 3
```

担当者は `cut/preview.mp4` で合図を、`cut/delivery.json` で検査範囲と次の操作を確認します。`files.blend` は全曲を編集するファイル名、`files.glb` はモデルと動作をまとめたファイル名を示します。担当者は [手とカメラの調整手順](docs/delivery.md) に従い、手が衣装を通った区間だけを修正できます。`diagnose` で `hand_path` が表示された場合、担当者は `refine --fix hand-path --from-surface` と `--report` で手を離す方向と距離を推定し、`--problem` で一件だけを選べます。

## 担当者が目的に合わせて参照する資料

本体 ZIP には [導入と制作の案内](docs/distribution.md)、操作手順とスキルが入ります。以下の表はソースリポジトリで読める資料も案内します。開発者は検証用の設定と研究記録をリポジトリで管理します。

| 目的 | 参照する資料 |
| --- | --- |
| Codex が制作を担当する | 担当者は [SKILL.md](skills/astra-dance/SKILL.md) と同じフォルダー内の参照資料をまとめて使用します。 |
| 別の音源で調べた拍を使う | 担当者は [外部の拍を本番の尺に合わせる方法](docs/beat-alignment.md) を参照します。 |
| 作り込んだ指と表情や見せ場を残す | 担当者は [指と補助骨の担当](docs/channels.md)、[着点の保護](docs/protection.md)、[GLB の再生確認](docs/delivery.md) を参照します。 |
| 踊りを作り直す、途中から再開する | [操作マニュアル](docs/manual.md) がモデルの読み込み、診断、修正、比較、出力を説明します。 |
| 動きを設計する | 担当者は [振り付けの組み立て方](docs/sequences.md) と [構成の考え方](skills/astra-dance/references/design.md) を読み、[40 拍の例](examples/reply)、[移動旋回](examples/sweep)、[跳躍](examples/accent)、[片膝を下げる動作](examples/low)、[股関節からの前傾](examples/hinge) を変更できます。 |
| 入力を作る、機能を組み込む | 担当者は [設計と Python の呼び出し例](docs/architecture.md)、[データ仕様](docs/formats.md)、[JSON の定義](src/astra_dance/schemas) を参照します。 |
| 適用範囲と残る問題を確認する | 開発者は [この版の変更点](docs/release.md) と [試作と一曲分の検証](docs/research/design-session.md) に対応リグと形式、既知の制約、測定結果を記録しました。 |
| 根拠と変更点を調べる | [実演の測定](docs/research/videos.md)、[手法の比較](docs/research/methods.md)、[複数モデルの検証](docs/research/variety.md)、[各版の変更記録](docs/research/iterations.md) に開発者が出典と条件を記録しました。 |
| 素材を扱う | 担当者は [利用条件](docs/licenses.md) と [作例の出典](docs/samples-credit.md) を確認してください。 |

この版は、エージェントによる制作を支援します。検査は物理的な安定性、演技の魅力、服の干渉がないことを保証しません。担当者は完成前に対象モデルを等速と低速で見比べてください。
