# Astra Dance の処理構成と Python からの利用方法

開発者は、同じ振り付けを異なる体格と比較できるように、振り付けを設計する処理と、骨格に合わせて運動を生成する処理の入出力を分けました。CLI は各工程で Python の関数を呼び、結果をファイルに保存します。エージェントは作業を再開するときに必要なデータだけを読み込みます。

## 各処理が受け取るものと返すもの

| 入力 | 処理 | 出力と使い方 |
| --- | --- | --- |
| ローカル音源、拍時刻またはテンポ | `music` が拍の時刻表と強弱を用意します。 | 担当者は `score` の拍と区間を曲に合わせて修正します。 |
| 拍時刻表と演出意図 | `plan` と `phrasing` が動作のまとまりを順番に配置し、左右反転や組み替えを展開します。 | `plan` は足の着地点、身体各部の動き、保持時間と局所調整を拍単位で持ちます。 |
| モデルと任意の骨の対応指定 | `bridge` が別の Blender プロセスを起動し、`worker` が基準姿勢を調べます。`rig` が骨の役割と使用可否を判定します。 | `rig` は対応表、座標軸、単位、寸法、制約と診断を記録します。 |
| 計画と対応表 | `tracks` が拍を時刻に変換し、`motion` が支持位置と腰の高さを求めます。`kinematics` が足首や手首の目標から膝や肘を決めます。 | `motion` はフレームごとの姿勢、位置、接地予定と生成条件を持ちます。担当者は体格が変わったら計画から生成し直します。 |
| 動作、必要に応じて変形後の表面 | `quality` が指摘をまとめ、`refine` が一部の問題の修正候補を作ります。`review` が修正前後の結果を比較します。 | エージェントは `report` の発生範囲、実測値、基準、推奨する操作を読み、修正を採用するか判断します。 |
| 動作、対象モデル、画角 | `camera` が画面上の位置を予測します。`production` が Blender への適用、再計測、描画、書き出しを依頼します。 | 担当者は編集用の .blend、交換用の GLB または FBX、確認用の動画や画像を使い分けます。 |

骨の回転は基準姿勢からの差です。生成処理は腰の平行移動を含めて各フレームの運動を保存します。担当者が別のリグへ動作を移すとき、`retarget` は元の計画と生成条件を使って新しい骨格で位置を計算します。元のモデルを上書きする必要はありません。[リグ、座標と制約](formats.md) が各項目を定義します。

## Python で編集済みの計画を生成する例

担当者はインストール済みの仮想環境で、配布物のルートを作業場所として次のコードを実行できます。例はモデルを読み込み、40 拍の意図を計画に変換し、生成結果と評価を保存します。`write` は数値配列を JSON に変換します。

```python
from astra_dance.io import read, write
from astra_dance.rig import inspect_rig
from astra_dance.plan import plan_choreography
from astra_dance.motion import generate_motion
from astra_dance.quality import evaluate

rig = inspect_rig("samples/athlete.glb")
if not rig["ready"]:
    raise ValueError(rig["issues"])
plan = plan_choreography(read("examples/reply/score.json"), read("examples/reply/intent.json"))
motion = generate_motion(plan, rig, fps=30)
write("reply.motion.json", motion, False)
write("reply.report.json", evaluate(motion))
```

担当者は手足の目標や拍を変えるとき、元の計画を複製してから次の動作を生成してください。生成処理は計画と骨格を複製して動作に記録します。これにより、後の編集が以前の動作の計画を書き換えるのを防ぎます。担当者がフレーム別の詳細を調べるときは [確認図](diagram.md) と [表面の検査](research/mesh.md) を併用できます。

## 開発者が採用した処理と費用の見積もり

- 生成処理は二節の腕と脚について、骨の長さと目標位置から関節を求め、制約があるときに反復補正を加えます。標準経路では学習済みモデルの取得や学習は不要です。開発者は [解法の比較](research/methods.md) と [接地の測定](research/pivot-fit.md) に採否の根拠を記録しました。
- 時系列の姿勢はフレーム数と骨数の積に応じて増えます。長尺では担当者が短い区間で候補を絞り、採用した区間をまとめて再生成すると、接続の問題を確かめられます。表面検査と通常描画は Blender の評価時間がかかります。担当者は確認が必要な時刻を絞り、必要に応じて範囲を広げます。
- 映像用の姿勢推定は任意の研究機能です。生成処理は第三者の映像や推定モデルを読み込みません。エージェントは、[分析結果の限界](research/videos.md) を踏まえ、拍ごとの主題や動きの大小を設計します。
