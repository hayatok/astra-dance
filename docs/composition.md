# 担当者が振り付けを設計し、同じ音に合わせた複数の案を試す手順

担当者は、曲の中で最も覚えてほしい身振りを最初に決めます。担当者は「誰に対して、何をしようとして、相手の反応で何が変わるか」を書き、曲の前半でその一部を予告し、同じ歌が戻ったときに続きを変えます。担当者が観客に繰り返し見せる短い動作のまとまりを、この手順ではモチーフと呼びます。

担当者は [導入手順](install.md) に従い、PowerShell 7 で本体の展開先を開きます。以下のファイル名は担当者の手元の入力に置き換えてください。処理は既存の出力先を上書きしません。担当者は設計を作り直すときと、同じ設計で再度試写するときに、新しい出力先を指定します。

## 1. 担当者は音と登場人物を確認します

```powershell
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
$model = './character.blend'
& $ad inspect-rig $model -o rig.json
& $ad analyze-music --audio song.wav -o score.json
& $ad design score.json --style pop --action send -o phrases
```

担当者は `rig.json` の `issues` と `score.json` の `times`、`sections` を調べ、必要な補正を済ませてから `design` を実行してください。担当者は手元に曲がない場合、`analyze-music --bpm 120 --beats 16 -o score.json` のようにテンポと拍数で計画し、以降の `--audio song.wav` を省けます。担当者は既存の演出指示を使う場合に `design score.json --intent intent.json -o phrases`、既に曲全体の計画があれば `design previous.json -o phrases` と指定します。後者では計画のスタイルなどを変更できません。

| ファイル | 内容と次の操作 |
|---|---|
| `phrases/base.json` | 計画器は全曲の足場、手の動き、跳躍や旋回を保存します。担当者はこのファイルを維持します。 |
| `phrases/song.json` | 担当者は `sections` で曲の構成を、`listening` で見せ場の音を確認します。処理は作成時点の時刻を記録するため、担当者が設計表を編集した後の動作には試写の `watch` を使います。 |
| `phrases/design.json` | 担当者は試作する案を `takes` に、各案を使う区間を `scenes` に書きます。担当者は設計を分岐するときにフォルダーを複製します。 |

`--focus` には曲上の開始拍と終了拍を指定します。処理は曲の先頭を 0 拍とし、4～16 拍分を受け付けます。処理はすべての拍区間で開始拍を含み、終了拍を含めません。省略時には計画器が最初に使えるサビを選び、サビがなければ曲の長さと強弱から選びます。担当者は `--hit` で主役の動作を見せる曲上の拍を、`--side l` または `--side r` で演者の左手または右手を指定できます。

担当者は `listening.hit` の時刻を再生し、近くの音 `marks` と聴き比べます。`returns` は曲中で音が似た箇所などを示します。担当者は同じ歌かどうかを自分で確かめます。`--action` は `send` で合図を送る、`invite` で招く、`open` で迎える、`cut` でためらいを振り切る初稿を作ります。`--character` と `--concept` は自由記述を記録します。計画器はこれらの文章から演技を推論しません。担当者は例えば呼びかける人物がためらっている場合、肩が先に客席を向き、伸びかけた手が一度胸に戻るように設計します。

## 2. 担当者は同じ主題で別の動きを書きます

`theme` は観客に覚えてほしい姿勢です。担当者は `hands` の先頭に主役の手を、次に反対の手を指定し、`fingers` で主役の指、`hold` で手を残す時間を指定します。場面、案、設計表全体の順に、最初に見つかった主題を使います。もとの合図や跳躍が優先される場合、担当者は適用後の `composition.scenes[].theme` を確認します。

`step` は足と胸、`look` は視線、`travel` は脚と反対の腕を変えるための初案です。担当者は案を複製し、別の名前と意図 `idea` を付けて編集できます。`base` は元の計画、`keep` はその部位を残す指定です。担当者は案名にこの二語を使えません。

- 担当者は `moves` の各動作に `at` を 0 以上 8 未満の昇順で指定します。担当者は各案で一つだけ `hands` に `theme` を指定します。この位置が主題の着点です。`at` は案の中の時間を 8 等分したときのカウントであり、曲上の拍とは独立です。処理は主題の着点を `hit` に合わせ、前後を別々に伸縮します。
- 担当者は `pose` で演者の行動を指定します。例えば `notice` で相手を見つけ、`pull` で手を引き、`coil` で腰を落とし、`reach` で手を差し出し、`rebound` で返します。担当者が `hands` を省いた場合、処理はこの動作のための手の着点を追加しません。
- 担当者は着点に `heart`、`guard`、`open`、`high`、`wing`、`star`、`waist` などの名前を組み合わせます。担当者は細かく指定するとき、肩から手首への外向き、前向き、上向きの距離を腕の長さに対する比率で順に 3 個指定するか、その後に肘の開き、前腕のひねりと手首の角度、握りを追加して 7 個指定します。角度の単位は度です。`elbows` は肘の開き、`lines` は腕を伸ばす度合いを、主役と反対の順に 0～1 で指定します。`fingers` と `other_fingers` は `point`、`two`、`open`、`soft`、`fist` または 5 本の曲げ量を受け付けます。
- 担当者は `lead` で先行する部位を `eyes`、`chest`、`hips`、または同時に動く `together` から選びます。`opposite: true` は主役の左右をその動作で交換します。担当者は `body` で、腰を沈める量 `drop`、上体の横傾き `lean`、胸の横への曲げ `rib_side`、骨盤の傾き `bank` などを補えます。左右を反転して使う場合、担当者は `written_for` に元の案で主役にした側を記録します。
- 担当者は `effort` を `flow` で通過、`tap` で短い強調、`snap` で鋭い返し、`suspend` で余韻、`hold` で明確な停止にします。`hold` はカウントで数え、両手共通の値または手ごとの 2 個を指定します。`lag` は反対の手の拍のずれです。正なら反対の手が遅れます。`attack` は −1～1 で、正なら初動に速度を寄せます。担当者は `path` に `outside`、`under`、`over`、`forward` を指定し、手の通り道を変えられます。

担当者は [手元の映像を測る手順](staging.md) に従って `analyze-reference` を実行し、`design` に `--study observation.json` を追加できます。計画器は `expansion.status` が `review` のときだけ、手を寄せてから開く動作と足腰が先に動く順序を試す `study` を加えます。`rejected` なら `song.json` の `study.reason` を確認します。担当者は特に人物の入れ替わりと手首の遮蔽を元映像で確認してください。`--reference` は従来の全曲の計画に対する指定です。

## 3. 担当者は場面と足運びを組み立てます

担当者は `scenes` に、互いに重ならない `beats` の区間を曲順に並べ、`purpose` に演者がすること、`side` に主役の側を記します。処理は指定されなかった場面に元の計画を利用します。担当者は `take` で案全体を、`hands`、`body`、`feet` で部位ごとの案名または `keep` を固定できます。処理は部位別の指定、場面の `take`、試写時に選んだ案の順に参照します。

| 担当者の狙い | 指定する内容 |
|---|---|
| 担当者は短く予告し、同じ歌で別の答えを返します。 | 担当者は `part` に案のカウントの一部を指定します。`reply` が `answer` なら、処理は主題の後に十分な時間があるときに聞き返す動作を入れます。担当者は自分で続きを書く場合に `reply` を外します。 |
| 担当者は歌と打音の両方に着点を合わせます。 | 担当者は `pins` にカウントと絶対拍の組を入れます。処理は両端と主題を含めて両方が昇順かを確認します。 |
| 担当者は一部の手だけ別案から使います。 | 担当者は `borrow` に、`from` が案名または `base`、`part` がカウントの区間、`layers` が `hands` または `body` の配列の項目を追加します。元の足を残す場合は場面の `feet` に `keep` を指定します。 |
| 担当者は手の長い動きを残して短い音を取ります。 | 担当者は `rhythm` に曲上の `beat` と `part` を持つ項目を追加します。`part` には `shoulder`、`chest`、`knees`、`nod` が使えます。 |
| 担当者は片手の指先から反対の腕へ動きを伝えます。 | 担当者は `waves` の各 `part` に 1.5～4 秒に相当するカウント区間を指定します。処理は主題の着点、旋回、跳躍や合図を避けるように求めます。 |

担当者は案の `feet` に着地の目印 `pulses`、または足の運び `steps` を書けます。担当者は `steps` の各項目に `at` と `move` を指定します。`open` は外に開き、`collect` は寄せ、`forward` は前、`back` は後ろ、`home` は元の位置に動かします。処理は次の場面に必要な位置へ戻る歩を補います。戻る時間が足りない場合、担当者は最後の一歩を早めるか歩数を減らしてください。

担当者は `lifts` に `at` と `kind` を指定すると、着地点を保って脚を強調できます。`knee` は膝を前に上げ、`heel` はかかとを引き、`sweep` は脚を横に振ります。`leg` の `lead` は場面の主役と同じ側、`other` は反対、`either` はどちらかです。`prepare` が `true` なら処理は両足で支える時間の一部を離地に使えます。`song.json` の `listening.swings` はこの条件で計算した候補です。担当者は `side`、`at`、`sweep` を見て、振り出せる脚と位置を選んでください。処理が脚の指示を使えない場合、試写記録の `skipped` に理由と、候補があれば `alternative` が残ります。

## 4. 担当者は映像を見て採否を決めます

```powershell
& $ad rehearse phrases rig.json --takes step look travel --model $model --audio song.wav --slow -o rehearsal
```

担当者は `--takes` に 2～3 案を左から順に指定します。担当者は `base` を含めると元の計画とも比べられます。`--beats` を省くと、試写は `focus` の前後に最大 1 拍を含みます。担当者は初回と再演を連続で見たい場合、曲中の該当する拍を調べ、例えば 32 拍以上の曲なら `--beats 0 8 --beats 24 32` のように複数の範囲を指定します。指定範囲が短い場合も処理は各案の前後関係を保つために全曲を生成します。

担当者は `rehearsal/review.html` を同じフォルダーの `comparison.mp4` と一緒に保ちます。ページは比較映像を使い、動作の前後へ移動して曲の拍と元のフレームを表示します。担当者は等速で、動きが続いている箇所と形が残る箇所を見分けられるかを確かめます。その後に半速やコマ送りで、体重が移る前に足が上がる、胸で腕が止まる、顔が隠れるといった原因を探ります。

エージェントは `manifest.json` の `takes` で案ごとの計画、動作と評価の相対パスを読めます。`watch` は動作、`checks` は試写に重なる指摘、`skipped` は全曲で省かれた指示です。`preview_s` は比較動画内の秒、`frame` は元の動作の 1 から始まる番号です。全曲の `selection` が `revise` なら、担当者はその案の `report.json` で先に直す位置を確認してください。評価器は観客が好きな動きを決定できません。

## 5. 担当者は採用した計画を保存して仕上げます

担当者は試写ページで案を選び、残す動き、変える動きと理由を書き、記録を保存します。ブラウザーはダウンロード先に `decision.json` を作ります。画面を使わない場合、担当者は `manifest.json` を複製し、`decision` の `chosen` に試写した案名、`keep`、`change`、`reason` に所見を記入します。担当者は次の `decision.json` を実際に保存したパスに置き換えてください。

```powershell
& $ad plan-choreography phrases --decision decision.json -o plan.json
& $ad generate-motion plan.json rig.json -o motion.json
& $ad evaluate motion.json -o report.json
& $ad render-preview motion.json --model $model --audio song.wav --engine quick --views front -o full.mp4
& $ad apply-motion motion.json $model --camera front --audio song.wav --result measured.json -o dance.blend
```

処理は試写時の計画と現在の設計から生成した計画が同一かを照合します。担当者は再生成時に `manifest.json` の `settings` と同じ条件を指定してください。記録の文章は処理が自動的に振り付けへ反映しません。担当者が動作を変更した場合、担当者は別の保存先で試写を繰り返します。`--take` による案名の直接指定は試写との照合を省くため、担当者は下書きの確認に使います。

Blender は `.blend` の時間軸に案名と主題の印を付け、テキストエディターに「Astra Dance • 振り付けの記録」を残します。担当者は `apply-motion` の `--audio` を指定したときだけ、ローカルの音源がファイルに格納されることに注意してください。処理は Blender の映像と音を並べる編集領域に既存の素材がある場合、音源の追加を中止します。担当者は音源の利用条件を確認し、不要なら `--audio` を省きます。担当者は `.glb` と `.fbx` には音源を付けずに書き出してください。

担当者は [身体の動作と判断](movement.md)、[肘だけを回す方法](elbow.md)、[撮影と納品](delivery.md) で必要な箇所の確認と修正を行います。
