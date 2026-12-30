# 外部モデルの出典とリグの予備検証

## 担当者が確認した範囲

リグは、モデルの姿勢を制御する骨格と、関節の動作に条件を与える制約からなります。各骨をボーンと呼び、ボーンが変形させる頂点や面の集合をメッシュと呼びます。モデル担当者は 2026 年 12 月 30 日に、公開配布元の利用条件と取得したファイルを照合しました。担当者は Windows 11 上の Blender 5.3.0（ビルド 02f0899d78e3）で、モデルの基準姿勢、ボーンの親子関係、関節を動かした際の頂点の変位を確認しました。本書の測定値は入力モデルの予備検査を示します。これらの測定だけでは、Astra Dance がすべてのモデルにダンスを適用できたかどうかを判定できません。

担当者は調査ファイルを Git の作業ツリー外に保存しました。再現する担当者は配布元を確認し、新しい作業用ディレクトリを用意して、必要なファイルだけを取得してください。担当者はモデルを読み込むときに Blender の初期設定を使い、ファイル付属スクリプトの自動実行を無効にしました。担当者は入力ファイルに上書き保存していません。

## 利用条件と取得方法

[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode.en) は、権利者が法令上可能な範囲で著作権などを放棄し、放棄が効力を持たない場合には利用を許諾する仕組みです。担当者は CC0 の対象となる素材を改変、再配布できます。CC0 は他者の商標や肖像に関する権利を保証しません。配布担当者は対象モデル、関連ファイル、利用する範囲を個別に照合してください。各配布元の条件は別のモデルやパック全体には適用できない場合があります。

### Kenney の Animated Characters Protagonists 1.2

- 担当者は [Kenney の配布ページ](https://kenney.nl/assets/animated-characters-protagonists) と同梱の `License.txt` で CC0 1.0 の指定を確認しました。作者は Kenney です。
- 再現する担当者は配布ページで「Download」と「Continue without donating」を選び、取得したアーカイブから `Models/GLB format/character-feminine.glb`、`Models/FBX format/character-feminine.fbx`、`Skins/skater-feminine.png` を取り出してください。glTF は形状、材質、アニメーションを渡すための形式で、GLB は glTF のバイナリ版です。FBX は別の 3D 交換形式です。担当者は同じキャラクターの両形式を比較しました。
- 担当者は Blender の glTF インポーターで GLB を開き、材質 `skin` の「プリンシプル BSDF」にある「ベースカラー」に「画像テクスチャ」の「カラー」出力を接続しました。このノードは画像の色を表面に割り当てます。担当者は画像に `skater-feminine.png`、補間に「近接」を指定し、画像をファイル内にパックして別名 `Skater.blend` で保存しました。担当者は再読込後にパック済みの画像が 1 件あることと、元の GLB と同じ変形結果が得られることを確認しました。
- 担当者は同梱の動作ファイルを振り付けに使用していません。担当者は GLB、FBX、材質設定後の Blender ファイルを独立した 3 モデルとして数えません。

### Grab3D の着衣人物

- 担当者は [Female Athlete](https://grab3d.com/models/characters/female-athlete/) と [Woman in Knit Sweater and Jeans](https://grab3d.com/models/characters/woman-in-sweater/) の各ページ、および [Grab3D の利用条件](https://grab3d.com/license/) で CC0 1.0 の指定を確認しました。
- 再現する担当者は各ページの「Rigged」で GLB を選んでください。配布元は [女性アスリートのリグ付きファイル](https://grab3d.com/dl/female-athlete-rigged/female-athlete-rigged.glb) と [セーター姿のリグ付きファイル](https://grab3d.com/dl/woman-in-sweater-rigged/woman-in-sweater-rigged.glb) を静止モデルと分けて提供しています。
- 両モデルには `walk` と `run` のアクションがあります。アクションは Blender がキーフレームをまとめて保つ単位です。担当者は元のファイルを保持し、測定用のメモリ上で既存の動作を外してから姿勢を調べました。

### WillItBlender の Infinity

- 担当者は [Infinity — Rigged Reference Character](https://willitblender.dev/assets/15ba2265-d9de-4d0b-b8c2-e08b34bbbc28) の配布ページと、GLB の `asset.copyright` で CC0 1.0 の指定を確認しました。配布元は MakeHuman/MPFB の素体と [Poly Haven の布地素材](https://polyhaven.com/a/denim_fabric_05) を使用したと説明しています。
- 再現する担当者は同ページから [GLB](https://willitblender.dev/api/public/download/15ba2265-d9de-4d0b-b8c2-e08b34bbbc28) を取得し、`Infinity.glb` として保存してください。担当者は GLB に含まれる 49 個の変形対象メッシュを確認しました。ボーン名の `mixamorig:` は命名の特徴です。この測定は特定のリグサービスを経由したことの証明にはなりません。

### Broadside の Massi #1589

- 担当者は [Massi #1589 の個別配布ページ](https://broadside2037.com/vrchat-avatars/anime-blue-hair-massi-1589)、付属の `README.txt`、モデル内の権利情報で CC0 1.0 の指定を確認しました。Vector Meldrew がキャラクターのデザインと 3D 制作を担当しています。[配布元の説明](https://broadside2037.com/free-3d-anime-characters) は CC0 の対象を該当表示のある作品に限っています。
- 再現する担当者は [個別ダウンロード](https://broadside2037.com/api/vrm/1589?download=1) から `Massi-Broadside-1589.vrm` を取り出し、複製に `Massi.glb` と命名してください。VRM は glTF に人型アバター向けの情報を追加した形式です。この試験では Blender の標準 glTF インポーターがファイル内の共通部分を読み込みました。担当者は VRM 専用の材質表現、揺れ物、表情制御を検証していません。

### Mesh2Motion と Quaternius のマネキン

- 担当者は [Mesh2Motion の素材リポジトリ](https://github.com/Mesh2Motion/mesh2motion-assets/tree/5f5b23426cca0de00093cd6ac81797cf95644278) の [CC0 1.0 の指定](https://github.com/Mesh2Motion/mesh2motion-assets/blob/5f5b23426cca0de00093cd6ac81797cf95644278/LICENSE) および [Quaternius の素材フォルダー内の指定](https://github.com/Mesh2Motion/mesh2motion-assets/blob/5f5b23426cca0de00093cd6ac81797cf95644278/CC0-packs/Quaternius/License.txt) を確認しました。担当者は別の条件が付く `CC-SA` フォルダーを使用していません。
- 再現する担当者は [制約付きの rig-human.blend](https://raw.githubusercontent.com/Mesh2Motion/mesh2motion-assets/5f5b23426cca0de00093cd6ac81797cf95644278/rigs/rig-human.blend) と [制約のない Quaternius-human-packs.blend](https://raw.githubusercontent.com/Mesh2Motion/mesh2motion-assets/5f5b23426cca0de00093cd6ac81797cf95644278/CC0-packs/Quaternius/Quaternius-human-packs.blend) を別々に開いてください。両ファイルは同名のメッシュ `Mannequin` を持ちます。
- 制約付きのファイルでは Blender が 3,546 頂点の元メッシュを左右に複製し、結合後の 7,011 頂点を骨格で変形します。他方のファイルでは元から 7,011 頂点があり、骨格の原点や足首の関節位置が異なります。後者にはアクション 87 件と、複数の動作を重ねる NLA トラック 43 本が含まれていました。担当者は検証において既存の振り付けや動作を生成の入力に使用していません。

### Khronos Group が掲載する Cesium Man

- 担当者は [Cesium Man の GLB](https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/CesiumMan/glTF-Binary/CesiumMan.glb) と [モデル単位の許諾](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/CesiumMan/LICENSE.md) を照合しました。配布元は [権利表示](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/CesiumMan/metadata.json) に 2017 Cesium と記録しています。
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) は著作者、出典、許諾、変更の有無などを適切に表示することを条件に、対象部分の共有や改変を認めます。[商標とロゴの条件](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/6927e3f720516e33929f0361d564a2c075f4b3d2/LICENSES/LicenseRef-LegalMark-Cesium.txt) は別に適用されます。担当者はこの素材を主にローカルで骨の方向を調べるために選びました。配布担当者は商標を含む元ファイルをソフトウェアに同梱しないでください。

### Quaternius の別階層の作例

- 担当者は [Ultimate Animated Character Pack の公式情報](https://quaternius.com/packs/ultimatedanimatedcharacter) と、再配布元の [Casual Female](https://models.codelove.in/models/q-animated-characters-casual-female/)、[Casual2 Female](https://models.codelove.in/models/q-animated-characters-casual2-female/)、[Casual3 Female](https://models.codelove.in/models/q-animated-characters-casual3-female/) および取得した GLB の権利欄で CC0 1.0 の指定を確認しました。再現する担当者は各ページの「Direct .glb link」を選んでください。
- 担当者は 3 ファイルで同じボーン階層を確認しました。これらのモデルでは太腿に対応する骨と `Hips` が `Body` から別々に分岐し、`Foot.L` は左下腿の子孫に属しません。担当者はこの例を自動対応の失敗を調べるために残しました。足先の形状と分岐構造が通常の人型と異なるため、担当者は足裏の接地評価の基準からこの例を外しました。

### 検証用に分離した Vuena のモデル

- 担当者は [作者が公開する無料版の範囲](https://github.com/Vuena/free-low-poly-characters-cc0/tree/2c7dcbfcbbc7ebd977e2713c8effc4a635acd363) と [同梱の宣言](https://github.com/Vuena/free-low-poly-characters-cc0/blob/2c7dcbfcbbc7ebd977e2713c8effc4a635acd363/LICENSE.txt) を確認しました。作者はこのリポジトリ内のモデル、テクスチャ、動作を CC0 1.0 と指定しています。作者は有料版に別の条件を設けています。
- 担当者は [blocky_01_hero.glb](https://raw.githubusercontent.com/Vuena/free-low-poly-characters-cc0/2c7dcbfcbbc7ebd977e2713c8effc4a635acd363/GLB/blocky_01_hero.glb) を初見検証用の別ディレクトリに保存しました。担当者は予備検査時点でファイルの同一性だけを確認し、このモデルを Blender や生成処理で開いていません。後続の検証担当者は開発に使用したモデルと分けて結果を記録してください。

## 測定手順

1. 担当者は空の Blender セッションに GLB を `bpy.ops.import_scene.gltf`、FBX を `bpy.ops.wm.fbx_import` で読み込みました。担当者は Blender ファイルを `bpy.ops.wm.open_mainfile` の `load_ui=False`、`use_scripts=False` で開きました。担当者はすべての試験でファクトリー設定と `--disable-autoexec` を使用しました。
2. 担当者は測定用セッション内で骨格のアニメーションを解除し、各ポーズボーンの局所変換 `matrix_basis` に単位行列を設定しました。担当者はボーン間の制約を残しました。担当者は Blender が制約を反映した結果を基準にしました。
3. 担当者は対象の骨格を参照する Armature モディファイアを持つメッシュを選びました。このモディファイアは骨の動きを頂点に伝える処理です。Blender はオブジェクト間の処理順を管理する依存関係グラフを使い、制約や変形を反映した頂点を計算します。担当者は計算後の頂点をシーン共通のワールド座標に変換し、最大 Z と最小 Z の差を高さとしました。以下の長さの単位は Blender 単位です。担当者はモデル共通の実身長を仮定していません。
4. 担当者は左上腕の基準姿勢でワールド Y 軸を関節の局所座標へ変換し、その軸の周りに 15 度回しました。担当者は変形を容易に識別し、極端な姿勢を避けるため、試験入力として 15 度を選びました。担当者は変形の前後で対応する各頂点間の直線距離を測りました。
5. 担当者は 0.00001 Blender 単位を超えて移動した頂点を数えました。担当者は制約付きリグの再評価で約 0.000002 単位の差を観測したため、丸め誤差の影響を減らす目的でこの境界を設けました。この値は足滑りの許容値や視覚評価の基準には使いません。担当者は最大変位を小数第 6 位まで示します。

| ファイル | 骨数 | 残したポーズ制約数 | 高さ | 評価頂点数 | 移動頂点数 | 最大変位 |
|---|---:|---:|---:|---:|---:|---:|
| character-feminine.glb | 45 | 0 | 3.08274 | 1,131 | 161 | 0.324937 |
| character-feminine.fbx | 58 | 0 | 3.08274 | 888 | 124 | 0.324938 |
| Skater.blend | 45 | 0 | 3.08274 | 1,131 | 161 | 0.324937 |
| female-athlete-rigged.glb | 24 | 0 | 1.72000 | 174,458 | 11,361 | 0.169518 |
| woman-in-sweater-rigged.glb | 24 | 0 | 1.65000 | 211,556 | 24,063 | 0.160259 |
| Infinity.glb | 53 | 0 | 1.62482 | 441,619 | 99,491 | 0.132450 |
| Massi.glb | 69 | 0 | 1.73082 | 6,293 | 968 | 0.174806 |
| Quaternius-human-packs.blend | 66 | 0 | 1.82956 | 7,011 | 2,763 | 0.202260 |
| rig-human.blend の DRV_upper_arm_L | 147 | 80 | 1.82951 | 7,011 | 0 | 0.000002 |
| CesiumMan.glb | 19 | 0 | 1.50655 | 3,273 | 312 | 0.145817 |
| casual-female.glb | 23 | 0 | 3.20448 | 8,956 | 1,043 | 0.341436 |
| casual2-female.glb | 23 | 0 | 3.20448 | 9,089 | 1,043 | 0.341443 |
| casual3-female.glb | 23 | 0 | 3.20447 | 10,757 | 995 | 0.341436 |

担当者は Kenney、Massi、Grab3D の `LeftArm`、Infinity の `mixamorig:LeftArm`、制約のないマネキンの `upperarm_l`、Cesium Man の `Skeleton_arm_joint_L__4_`、Casual 系の `UpperArm.L` を操作しました。表の移動頂点数にはメッシュの細かさと、各頂点に割り当てられたボーンの影響度が反映されます。担当者はこの数字からダンスの自然さやモデルの優劣を判断していません。

## 制約を持つ同一リグでの比較

担当者は `rig-human.blend` の元ファイルを条件ごとに再読込しました。Blender は 147 本のうち 66 本を変形用として設定していました。担当者はポーズの変換を複製する制約 70 件、位置を複製する制約 4 件、回転を複製する制約 2 件、末端の目標位置から関節角を求める逆運動学（IK）の制約 4 件を確認しました。件数には影響度がゼロの項目も含めています。

- 担当者が変形用の `upperarm_l` を 15 度回転したとき、左手首の位置とメッシュは変化しませんでした。担当者は `upperarm_l` が `DRV_upper_arm_L` の変換を影響度 1 で複製していることを確認しました。親から子へ関節角を伝える順運動学（FK）の `FK_upper_arm_L` を同様に操作しても、初期の制御設定ではメッシュは変化しませんでした。
- 担当者が左手の制御用ボーン `CTRL_Arm_L` の姿勢行列にワールド変位 (−0.06, −0.12, 0.08) を与えたとき、左手首 `hand_l` の実測変位は (−0.059983, −0.120005, 0.080002) でした。担当者は 2,783 頂点の移動を確認しました。
- 担当者が `calf_l` を 15 度回転したとき、左足首の位置とメッシュは変化しませんでした。担当者が足の制御用ボーン `CTRL_ILLEG_L` を (0, −0.05, 0.10) 移動したとき、左足首 `foot_l` の実測変位は (−0.0000001, −0.049998, 0.099984) でした。担当者は 444 頂点の移動を確認しました。
- 担当者はこのリグで、IK が参照する目標骨と、関節の曲がる方向を決めるポール骨を確認しました。左腕のポール骨は `POLEARM_L`、左脚は `POLE_Leg_L` です。担当者はこの結果から、制約が変形用ボーンへの書き込みを上書きする場合、エージェントが制御用ボーンの対応を確認する必要があると判断しました。担当者はこの比較から IK と FK のダンス表現の優劣を結論づけていません。

## 失敗例とモデルごとの注意点

- 担当者が初めにすべてのメッシュを含めたとき、Blender の glTF インポートが生成した補助メッシュ `Icosphere` の最下点が高さの測定に混入しました。例えば、Infinity の高さは 2.62487 となりました。担当者が対象の骨格に結び付いたメッシュに限定すると、高さは 1.62482 になりました。担当者は上の表に後者の方法を使用しました。
- 担当者は Blender の Cycles で Skater、Massi、Infinity、Grab3D の 2 例、Casual 系の 3 例を正面からレンダリングし、左右と衣装を確認しました。Massi は正面が +Y で、本人の左腕が −X に伸びます。ほかの正面画像のモデルは −Y を向いていました。担当者は静止画から運動時の服の干渉や足滑りを判定していません。
- Massi では左上腕の骨の終点がほぼ真上を向き、肘の関節は横にありました。Cesium Man では骨格オブジェクトが回転し、骨の終点の向きと肘の位置が一致しませんでした。担当者は関節間の方向を求める際、ワールド座標に変換した親と子の関節始点の差を併用するよう推奨します。
- Grab3D の 2 例は骨格オブジェクトの各軸の拡大率が 0.01 で、背骨の順序は腰側から `Hips`、`Spine02`、`Spine01`、`Spine` です。番号の昇順で役割を決める処理は、上下の役割を誤る可能性があります。
- Kenney の GLB と FBX には `LeftFootIK` などの名前がありました。担当者がインポート後に確認したポーズ制約は両方とも 0 件でした。担当者はボーン名に含まれる IK という文字だけで制御の有効性を判定しません。

## 取得ファイルの同一性

担当者は取得したファイルの内容を照合するため、同じデータから同じ識別値を求める SHA-256 を使いました。再現する担当者は PowerShell で `Get-FileHash -Algorithm SHA256 -LiteralPath .\対象ファイル名` を実行し、結果を比較できます。配布元がファイルを更新した場合、担当者は新しいファイルの利用条件と骨格を再点検してください。

| ファイル | SHA-256 |
|---|---|
| Kenney の原本アーカイブ | `d9c585786aee0bb428554849c0d8b9e562b7f9bfe318411633bd07d43b8daf9f` |
| character-feminine.glb | `fe60ec103e17295503ed9848876ea96fe297d7104e4266702f36816ec18a73e1` |
| character-feminine.fbx | `55b9782bc22a10e7b36e8e1bde9021ce7d8b4a3a9584aa807d1fea0c3f78c561` |
| skater-feminine.png | `e2ab4c1a05eb2f709e9d6545f529ceab5d0cae1c560ddbdf8e51bf18c3702b33` |
| female-athlete-rigged.glb | `c40e86e7e3566990b46472e231b21eb5e10581a1491fc453b49f062c45c332f6` |
| woman-in-sweater-rigged.glb | `6241e2c7e4cd75aa4f303919b1fe78407bb5d30baa2f6b874f6fb9054420dc83` |
| Infinity.glb | `e1ff6b56b43c2d66135b464a2229cafbf71759e42e602807d9de5de08bf8faa8` |
| Massi-Broadside-1589.vrm と Massi.glb | `184fa13e624b9ca21fc614a06975076b0f0a17ec7e7ebf59ee286203b409f798` |
| Quaternius-human-packs.blend | `11dcb101b2006f83e726fd8d3bc56d80fe49a7d453bd3a79c5467b5951d6cc0e` |
| rig-human.blend | `552ec5561b938e289bb7b234a3767984a2e5ba72745b9373699c7965961d9163` |
| CesiumMan.glb | `b7001eaeea8254bd44773bcd247e78696d94169388fbb2a1800fc69434e777d9` |
| casual-female.glb | `65a54ae2000959e7cd221de00f863e454de0c4dd86a3d99d78eedd842e2680c4` |
| casual2-female.glb | `974afdab6e219b1709c7a4b0033efb1a4734f7bcaba056dc3af79b27203d3b6b` |
| casual3-female.glb | `07859c0b644b494ced75e173b480719eccf44aa24d87a0055412a892e5136eaf` |
| blocky_01_hero.glb | `e3dab46732de9bd67258a4aae10c6268c64cfeea6583e93b35d4aad046847205` |
