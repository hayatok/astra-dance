# 作例に使用する人物モデルの出典と利用条件

制作担当者は 2026 年 12 月 30 日に、作例で使う次の 3 体について、公開元の表示と取得した素材を照合しました。表の呼称は作例内でモデルを識別するための名前です。配布担当者は、作例の動画や編集用の Blender ファイルを個別に渡す場合に、受け手が出典を確認できるように本文書を任意で添えられます。

| 作例での呼称 | 原作品と制作者または提供元 | 公開元による指定 |
| --- | --- | --- |
| Athlete | Grab3D が [Female Athlete](https://grab3d.com/models/characters/female-athlete/) の骨格付き版を配布しています。 | [Grab3D の個別の権利表示](https://grab3d.com/dl/female-athlete-rigged/LICENSE.txt) は CC0 1.0 を指定しています。 |
| Skater | Kenney が [Animated Characters Protagonists](https://kenney.nl/assets/animated-characters-protagonists) 1.2 を制作、配布しています。 | Kenney は同梱の `License.txt` で CC0 1.0 を指定し、作者名の表示を任意としています。 |
| Infinity | 配布ファイルは作品を [“Infinity — Rigged Reference Character” made with WillItBlender](https://willitblender.dev/assets/15ba2265-d9de-4d0b-b8c2-e08b34bbbc28) と記載しています。 | 配布ページとモデル内の `asset.copyright` は CC0 1.0 を指定しています。 |

## 制作担当者が使用した部分と変更点

- 制作担当者は **Athlete** の作例で、[骨格付きファイルの明細](https://grab3d.com/dl/female-athlete-rigged/manifest.json) に記載された `female-athlete-rigged.glb` を使いました。GLB は形状、骨格、画像、動作などをまとめるバイナリ形式です。Grab3D は、生成 AI を使う Meshy で形状と表面の画像を作り、Blender で調整したと説明しています。Grab3D は Meshy Auto-Rig によって骨格、各骨が頂点に与える影響、歩行と走行の動作を加えました。入力には `walk` と `run` が含まれます。制作担当者は両動作を振り付けの素材に使用していません。配布担当者は、掲載先が AI 生成物の申告を求める場合に、この制作経緯を参照してください。[Grab3D の共通条件](https://grab3d.com/license/) は改変と再配布を認めています。
- 制作担当者は **Skater** の作例で、同じ配布ファイル内の `Models/GLB format/character-feminine.glb` に、服装や顔の色を指定する画像 `Skins/skater-feminine.png` を割り当てました。担当者は Blender で画像を材質 `skin` に接続し、画像を編集用ファイルに格納しました。Kenney はアーカイブ内の作者表示に `Kenney` または `www.kenney.nl` を挙げています。
- 制作担当者は **Infinity** の作例で、[配布された GLB](https://willitblender.dev/api/public/download/15ba2265-d9de-4d0b-b8c2-e08b34bbbc28) を使いました。配布元は、人体の基本形状に MakeHuman／MPFB、布の凹凸を表す画像に Poly Haven の [Denim Fabric 05](https://polyhaven.com/a/denim_fabric_05) を使用したと説明しています。Poly Haven は同ページに画像の処理担当者として Rico Cilliers を表示しています。[MakeHuman の基本素材](https://static.makehumancommunity.org/mpfb/faq/can_i_sell_models.html) と [Poly Haven の配布素材](https://polyhaven.com/license) は CC0 の対象です。制作担当者は、配布元の制作時に参照された衣装や人物の画像の権利関係までは確認できていません。

制作担当者は Astra Dance で作例の振り付けを設計し、各モデルの複製に骨格の位置と回転を記録しました。担当者は [外部モデルの検査記録](research/models.md) に原本の取得方法と骨格の違いを記載しました。受け手は、下表に示すファイルの内容から計算した識別値（SHA-256）を使って、手元の原素材を照合できます。加工後のファイルの識別値は原素材と異なります。

| 原素材 | SHA-256 |
| --- | --- |
| character-feminine.glb | `fe60ec103e17295503ed9848876ea96fe297d7104e4266702f36816ec18a73e1` |
| skater-feminine.png | `e2ab4c1a05eb2f709e9d6545f529ceab5d0cae1c560ddbdf8e51bf18c3702b33` |
| female-athlete-rigged.glb | `c40e86e7e3566990b46472e231b21eb5e10581a1491fc453b49f062c45c332f6` |
| Infinity.glb | `e1ff6b56b43c2d66135b464a2229cafbf71759e42e602807d9de5de08bf8faa8` |

## CC0 の適用範囲

[CC0 1.0 Universal の原文](https://creativecommons.org/publicdomain/zero/1.0/legalcode.en) は、権利者が法令上可能な範囲で著作権と関連する権利を放棄し、放棄に効力がない範囲で利用を許諾する仕組みを定めています。[Creative Commons の説明](https://creativecommons.org/publicdomain/zero/1.0/) によると、CC0 は対象素材の複製、改変、再配布や商用利用に作者名の表示を条件としていません。この文書は受け手が素材の出典と加工内容をたどれるように作者名などを掲載しています。

CC0 は第三者の商標、特許、肖像やプライバシーに関する権利を処理しません。利用者は、出典の表示を配布元や作者による推薦として扱わないでください。制作担当者は各配布元の権利保有を独自に保証できません。原素材の CC0 表示は、新たに生成した動作、動画、文書、ソフトウェアに対する利用許諾を定めるものではありません。配布担当者は提供するファイルの範囲に応じて、[ソフトウェアなどの条件](licenses.md) と追加素材の条件も確認してください。
