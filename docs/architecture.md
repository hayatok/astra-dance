# Astra Dance の処理構成と Python からの利用方法

開発者は、同じ振り付けを異なる体格と比較できるように、振り付けを設計する処理と、骨格に合わせて運動を生成する処理の入出力を分けました。CLI は各工程で Python の関数を呼び、結果をファイルに保存します。エージェントは作業を再開するときに必要なデータだけを読み込みます。

## 制作担当者は見せ場を試してから全曲の計画を決めます

計画器は [設計と試写の手順](composition.md) で使う `base.json` を全案に共通する元の計画にします。`composition.new_design` は曲と演出を含む計画から、担当者が編集する設計表を返します。`listening.listening_map` は曲の目印と試作区間のカウントを対応付けます。`composition.compile_design` は元の計画を複製し、`interpretation.arrange` で手、胴、足を別々に展開します。`foot_composition` は着地の時刻、位置と遊脚の通り道を扱います。`body_accents` は手の形を増やさずに肩や膝の短い動作を加えます。

試写処理 `rehearsal.rehearse` は案名をキーとする計画の辞書、骨格の対応表、未使用のフォルダー、`beats` に指定する区間から、全曲の動作と評価、区間の比較映像を作ります。プロセスが一つ前の区間からの勢いを保つため、計算量は選んだ案の数と全曲のフレーム数に応じて増えます。描画の対象は指定した区間です。

`composition.choose` は試写で選んだ案をもう一度展開し、計画の内容から計算した識別値と試写時の `plan_id` を照合します。照合が済んでから処理は所見を加えます。担当者が変更した計画には再度の試写を求めます。この照合は同じモデル、音源、カメラでの試写を保証しません。担当者は `rig_id` と `settings` も確認します。

## 各処理が受け取るものと返すもの

| 入力 | 処理 | 出力と使い方 |
| --- | --- | --- |
| ローカル音源、拍時刻またはテンポ | `music` が拍の時刻表と強弱を用意します。 | 担当者は `score` の拍と区間を曲に合わせて修正します。 |
| 拍時刻表と演出意図 | `plan` が入力に応じて `staging` に全身の構成を依頼するか、`phrasing` と `sequence` を使う従来の処理を選びます。 | `plan` は足の着地点、身体各部の動き、保持時間と局所調整を拍単位で持ちます。 |
| モデルと任意の骨の対応指定 | `bridge` が別の Blender プロセスを起動し、`worker` が基準姿勢を調べます。`rig` が骨の役割と使用可否を判定します。 | `rig` は対応表、座標軸、単位、寸法、制約と診断を記録します。 |
| 計画と対応表 | `tracks` が拍を時刻に変換し、`motion` が支持位置と腰の高さを求めます。`kinematics` が足首や手首の目標から膝や肘を決めます。 | `motion` はフレームごとの姿勢、位置、接地予定と生成条件を持ちます。担当者は体格が変わったら計画から生成し直します。 |
| 動作、必要に応じて変形後の表面 | `quality` が指摘をまとめ、`refine` が一部の問題の修正候補を作ります。`review` が修正前後の結果を比較します。 | エージェントは `report` の発生範囲、実測値、基準、推奨する操作を読み、修正を採用するか判断します。 |
| 動作、対象モデル、画角 | `camera` が画面上の位置を予測します。`production` が Blender への適用、再計測、描画、書き出しを依頼します。 | 担当者は編集用の .blend、交換用の GLB または FBX、確認用の動画や画像を使い分けます。 |

骨の回転は基準姿勢からの差です。生成処理は腰の平行移動を含めて各フレームの運動を保存します。担当者が別のリグへ動作を移すとき、`retarget` は元の計画と生成条件を使って新しい骨格で位置を計算します。元のモデルを上書きする必要はありません。[リグ、座標と制約](formats.md) が各項目を定義します。

## 計画器は見せ場をいつ配置するかを決めます

`staging` は小節の狙いと主な手を決め、腰の準備、踏み替え、胸の開き、手の着点を作ります。`arrivals` は担当者が指定した動作の順番を保ち、前の動作の回復が次の準備より早く終わる時刻を探します。処理はそこまでの最良の組み合わせを再利用する動的計画法を使います。`accents` は実時間の前後差を拍に変換し、動作のために空ける時刻を決めます。処理は候補を出した場合にも、担当者が直接時刻を指定した場合にも同じ時間計算を使います。

`tracks` は着点と手の遅れから各部の目標を補間します。`motion` は指の開閉を個別に指定する前に手首の向きを解き、指の変更が手首まで動かすのを防ぎます。`highlights` は計画の指定と動作の実測から試写するフレームを選び、`video` は許諾のある音声から対応する区間を切り出します。

## 生成器は体重移動を計算し、評価器は動作の採否を保留します

`generate_motion` の `dynamics="auto"` は `staged`、`support="early"`、`reach=True` の組み合わせで有効です。生成器は `on` と `off` のどちらで計算したかを `settings.dynamics` に保存します。`inertia` は足裏の接触、身体各部の位置、推定した質量と運動量を使い、腰の移動と空中での重心を調整します。処理は関節の到達範囲、動作の距離と速度変化を補正前の軌跡と照合し、脚を解き直します。処理は長い動作を最大 8,192 枚の単位に区切り、前後の各 3 秒を含めて計算して中央を使います。`arm_dynamics` と `torso_dynamics` は、対応する上半身の構造と制約を調べ、腕が伸び切る手前の回転と胸から頭が動く時刻を調整します。全身の補正を使うと、腕の変更が腰の移動にも影響します。

`quality.evaluate` は同じ動作から位置を復元します。`screening` は支持、両足で立つときの上下の加速度、跳躍、正面での重なりと立ち姿の反復を検査します。`review.decide` は全体の採用条件と、指定区間だけの修正条件を分けます。`run` と `finish` は全体の選別結果で動作ファイルの名前を決めます。出力の検算は同一の動作とモデルで行い、記録を `coverage` に加えます。担当者は [操作と修正の判断](movement.md) と [仮説、比較の条件と制限](research/human-motion.md) を参照できます。

## Python で編集済みの計画を生成する例

担当者はインストール済みの仮想環境で、配布物のルートを作業場所として次のコードを実行できます。担当者は手元の `character.blend` と、制作に使う拍時刻表 `score.json`、演出指示 `intent.json` を用意します。処理は演出指示を計画に変換し、生成結果と評価を保存します。`write` は数値配列を JSON に変換します。

```python
from astra_dance.io import read, write
from astra_dance.rig import inspect_rig
from astra_dance.plan import plan_choreography
from astra_dance.motion import generate_motion
from astra_dance.quality import evaluate

rig = inspect_rig("character.blend")
if not rig["ready"]:
    raise ValueError(rig["issues"])
plan = plan_choreography(read("score.json"), read("intent.json"))
motion = generate_motion(plan, rig, fps=30)
write("reply.motion.json", motion, False)
write("reply.report.json", evaluate(motion))
```

担当者は手足の目標や拍を変えるとき、元の計画を複製してから次の動作を生成してください。生成処理は計画と骨格を複製して動作に記録します。これにより、後の編集が以前の動作の計画を書き換えるのを防ぎます。担当者がフレーム別の詳細を調べるときは [確認図](diagram.md) と [表面の検査](research/mesh.md) を併用できます。

## 開発者が採用した処理と費用の見積もり

- 生成処理は二節の腕と脚について、骨の長さと目標位置から関節を求め、制約があるときに反復補正を加えます。標準経路では学習済みモデルの取得や学習は不要です。開発者は [解法の比較](research/methods.md) と [接地の測定](research/pivot-fit.md) に採否の根拠を記録しました。
- 時系列の姿勢はフレーム数と骨数の積に応じて増えます。長尺では担当者が短い区間で候補を絞り、採用した区間をまとめて再生成すると、接続の問題を確かめられます。表面検査と通常描画は Blender の評価時間がかかります。担当者は確認が必要な時刻を絞り、必要に応じて範囲を広げます。
- `reference` は任意の姿勢推定で得た動画の速さや手足の動く時刻を集計します。`staging.reference_direction` は撮影と追跡の信頼性を確認して、保持と足の配分を調整する二つの値を返します。通常の生成処理は第三者の映像や推定モデルを読み込みません。エージェントは、[分析結果の限界](research/videos.md) を踏まえ、拍ごとの主題や動きの大小を設計します。

## 制作済みの動作を Python から調整する例

以下の例では、担当者が [制作手順](delivery.md) の `first/motion.json` を用意し、配布フォルダーで Python を起動します。`finish` は入力の計画に含まれる撮影条件を複製先だけで変更します。担当者は `prepare_only=True` を指定して、部位の候補の確認で処理を終えることもできます。

```python
from astra_dance.delivery import finish

result = finish(
    "first/motion.json", "character.blend", "delivery-api",
    beats=[4, 12], keep=["hands", "face"], margin_px=26, ease_seconds=0.6,
    width=960, height=540, audit="auto", glb=True,
)
print(result["status"], result["next"])
```

| API | 入力、処理、出力 |
| --- | --- |
| `beat_alignment.align_beats(beats, audio=path)` | 処理は拍の候補、明示した固定点と音源を照合し、補間した区間を含む拍時刻表を返します。 |
| `delivery.suggest_regions(model, rig)` | 処理は骨の階層と頂点の重みから手と胴の候補を選び、物体別に三角形の数を返します。 |
| `camera.check_camera(m, width, height, requirements=req, model=model)` | 処理は代表点と、指定された場合は Blender で変形した頂点を投影し、カット別の補正案を返します。`framing.adjust_camera(m, result)` は対応する計画の撮影設定を更新します。 |
| `refine.refine(m, fix="hand-path", report=report, offset_cm=[2, 9, 0])` | 処理は交差のあった片手を選び、元の肘の曲がる方向を参照して肩、肘と手首を解き直します。担当者は `refine_protected` で保護する着点と採否の理由も得られます。 |
| `production.audit_mesh(model, m, config, resume_dir=folder, progress=callback)` | Blender は検査済みの区間を個別に保存します。処理は進捗を辞書として関数に渡し、全区間をまとめて返します。 |
| `quality.evaluate(m, audit=audit, camera=camera_report, verification=applied)` | 処理は識別子を確認して計測方法と未検査の範囲を `coverage` に記録します。`audit_from` を渡す場合、処理は撮影条件以外の入力を照合します。 |
| `production.apply_motion(model, m, path, morphs=True)` と `production.verify_glb(path, exported)` | 前者は GLB の重みを保存時に検算し、後者は同じ GLB の内容を照合してから新しいシーンで再生します。 |

カメラの補正処理は、各部位を画面内に入れられる移動量の共通範囲を四辺から求めます。共通範囲がない場合だけ処理は倍率を二分探索します。処理はカット内で必要な最大の移動を使い、必要に応じて開始と終了の速度と加速度が 0 になる五次式で移動量を変えます。処理は手を追って毎フレーム拡大縮小しません。手の修正処理は腕を二つの節として扱い、もとの肘の向きを新しい肩と手首の軸に直交する面へ投影します。処理は角度制限に達したときの誤差を消すために腕を引き伸ばすことはありません。

開発者は、書き出したデータに後から独自の表情トラックを追加する案と、Blender の標準出力を使って値を検算する案を比較しました。開発者は複数の物体の形状名、時刻と重みを照合できる後者を選びました。処理は全フレーム数と表情の形状数の積に比例する記憶領域を使います。表情の出力と再読込は必要な場合だけ選択できます。
