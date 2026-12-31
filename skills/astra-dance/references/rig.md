# 担当者はモデルの姿勢と衣装を確認します

## 担当者はアニメーションの前に対応関係を確かめます

担当者は入力ファイルの作業用コピーと再利用できるマッピングファイルを分けて保存します。マッピングはモデルの骨と人体の役割の対応を指定します。担当者は `inspect-rig` が出力した `ready`、`issues`、`roles`、`sources`、`front`、`floor`、`height` を読みます。複数の骨格がある場合、担当者は `--armature` で対象を指定します。

担当者は人物の正面、左右、両足の底、胴と腕の付け根、膝の曲がる方向を確認します。処理は X の正方向を本人の左、Y の負方向を正面、Z の正方向を上にそろえた座標で運動を計算します。担当者はワールド座標で基準姿勢の正面と床の高さを指定できます。例えば次の `map.json` は対応が曖昧な左右の手を指定します。担当者はサンプル中の骨名をモデルの実名に変更します。

```json
{"roles":{"l_hand":"LeftHand","r_hand":"RightHand"},"front":[0,-1,0],"floor":0}
```

```powershell
& $ad inspect-rig $model --map map.json -o corrected.rig.json
& $ad generate-motion plan.json corrected.rig.json -o trial.json
& $ad verify-model trial.json $model --stride 1 -o measured.json
```

担当者は `verification` に記録された最大誤差と対象の役割を確認します。担当者は別の人物へ同じ演出を移すとき、対象モデルの解析後に `retarget trial.json next.rig.json -o next.motion.json` を実行します。生成器は脚長と肩の位置を使って接地と手の経路を計算し直します。担当者は移した後も手と顔の距離と衣装の通過を調べます。

順運動学（FK）は親から順に骨を回転させて位置を求める処理です。逆運動学（IK）は手足の目標から肘と膝などの回転を求める処理です。担当者は通常の FK 骨格では変形用の骨を対応付けます。既存の IK が動作を決めるモデルでは、担当者は `astra-dance schema override` で入力形式を確認し、対応する制御骨を `controls` に指定し、肘や膝の曲がる向きを決めるポールも指定します。処理は同じ骨格内の二節の IK を想定します。担当者は未対応の制約を元データから削除しないでください。

## 担当者はイラストに基づくモデルで輪郭と表情を確認します

1. 担当者は髪飾りや靴底が身長と床の推定に含まれるかを確認し、全身と顔の両方を試し撮りします。担当者は照明を持つ `.blend` では最初に元の照明を保ち、暗いモデルで `--studio` を試します。
2. 担当者は顔の前を手が通るとき `generate-motion` の `--face-space` で腕長に対する余裕を、袖や裾に手が当たるとき `--extra-hem` で脚長に対する追加量を少しずつ変更します。担当者は片方だけを変更し、肘の速度と手の届く範囲も比較します。
3. 担当者はモデルで動作を確かめた数値プロパティだけを `options.channels` に登録します。例として `{"options":{"channels":{"smile":{"object":"Face","property":"Smile"}}}}` が物体 `Face` の `Smile` を操作します。担当者は意図ファイルの `expression.curves.smile` に拍と値の組を並べます。担当者は瞬きの拍を `expression.blink_beats` に指定し、目を閉じる時刻が見せたい視線と重ならないかを確認します。
4. 担当者は独立したメッシュ同士の交差を `audit-mesh` で調べます。メッシュはモデルの表面を構成する頂点と面です。次の設定例で担当者は各物体名を実際の名前に変更します。

```json
{"parts":{"hands":["Hand.L","Hand.R"],"skirt":["Dress"]},"pairs":[["hands","skirt"]],"soles":{"l":["Shoe.L"],"r":["Shoe.R"]}}
```

```powershell
& $ad audit-mesh trial.json $model --config mesh.json -o check.json
& $ad evaluate trial.json --audit check.json -o report.json
```

検査処理は指定した面同士の交差を調べます。担当者は完全に内側へ入った部位、同じ物体の内部で起こる重なり、レンダー時にだけ変形する表面も映像で確認します。髪や布に加えた補助動作は物理シミュレーションの結果とは区別してください。
