# ソフトウェア、研究資料と作例の利用条件

開発担当者は 2026 年 12 月 30 日に、Windows 11 と Python 3.13.5 の検証環境で、依存先の配布情報、導入したファイルの権利表示、外部ツールの版、モデルの出典を照合しました。本書は確認できた事実と、利用者が用途に応じて確認する事項を記録します。本書は法的助言を提供せず、第三者の権利の処理を保証しません。

## 配布物の範囲と本体の扱い

- 配布担当者は 0.6.0 の本体 ZIP に、本体を導入する Python パッケージ（wheel）、導入スクリプト、依存先の版指定、操作資料とスキルを入れます。配布担当者は同じスキルを単独の ZIP でも提供します。配布担当者はモデル、動作、作例映像、振り付けのサンプルをどちらにも含めません。
- [インストール処理](../install.ps1) は利用者が用意した Python で専用の実行環境を作り、パッケージ管理ツールの [pip](https://github.com/pypa/pip/blob/main/LICENSE.txt)（MIT）を使って依存先を取得します。利用者が `-Wheelhouse` を指定した場合、pip は指定されたローカルのファイル群を参照します。学習済みモデルの重みは、姿勢の推定などに使うモデルが学習で得た係数です。配布担当者は依存先の wheel、Python、Blender、FFmpeg、yt-dlp、学習済みモデルの重み、参考映像と楽曲を ZIP に同梱しません。
- 本書は Astra Dance 本体に新しい利用許諾を設定しません。依存先や素材のライセンスは、本体を再配布する権限を与えません。外部に提供する担当者は、本体の権利者と対象ファイルごとの条件を確認してください。Blender は Python から機能を呼び出すための仕組み（API）を提供します。この API を呼ぶファイルについて、担当者は後述する Blender Foundation の説明も確認してください。

## Python と依存パッケージ

[pyproject.toml](../pyproject.toml) は通常の依存先、選択機能、開発時の依存先と許容する版の範囲を指定しています。[通常用の固定値](../requirements/windows-py313.txt) と [参考映像解析用の固定値](../requirements/reference-py313.txt) は Windows の Python 3.13 用です。`-Pinned` を選ぶと、インストール処理は該当ファイルをバージョンの制約として pip に渡します。これらのファイルは、すべての間接依存先の版まで固定していません。

表のリンクは、各版の配布ページまたは提供者の説明を示します。担当者は Python の標準機能 `importlib.metadata` で導入した版と権利表示を調べました。パッケージに同梱された別のライブラリには追加の条件があります。

### 通常の実行環境

| パッケージと確認した版 | 主な用途 | 確認した表示と対象範囲 |
| --- | --- | --- |
| [CPython 3.13.5](https://www.python.org/downloads/release/python-3135/) | Python はツールを実行します。 | [Python Software Foundation License Version 2 と関連する通知](https://docs.python.org/3.13/license.html) が適用されます。 |
| [numpy 2.6.0](https://pypi.org/project/numpy/2.6.0/) | 生成処理は関節の座標と回転を配列で計算します。 | 配布情報は BSD-3-Clause、0BSD、MIT と CC0-1.0 を併記しています。担当者は数値計算用の同梱ライブラリの通知も参照してください。 |
| [scipy 1.18.1](https://pypi.org/project/scipy/1.18.1/) | 解析処理は時間方向の信号を平滑化します。 | 本体は BSD-3-Clause を採用しています。配布物は数値計算ライブラリなどの条件を別途記載しています。 |
| [Pillow 13.0.0](https://pypi.org/project/pillow/13.0.0/) | 描画処理はフレームや診断図を作ります。 | 配布元は MIT-CMU を指定しています。 |
| [imageio-ffmpeg 0.8.2](https://pypi.org/project/imageio-ffmpeg/0.8.2/) | 入出力処理は FFmpeg の実行ファイルを探し、動画を読み書きします。 | Python 部分は BSD-2-Clause を採用しています。同梱される実行ファイルについては後述します。 |
| [jsonschema 4.26.0](https://pypi.org/project/jsonschema/4.26.0/) | 入力検査は JSON のデータ構造を規則と照合します。 | 配布元は MIT を指定しています。 |
| [attrs 26.1.0](https://pypi.org/project/attrs/26.1.0/)、[jsonschema-specifications 2025.9.1](https://pypi.org/project/jsonschema-specifications/2025.9.1/)、[referencing 0.37.0](https://pypi.org/project/referencing/0.37.0/)、[rpds-py 2026.12.2](https://pypi.org/project/rpds-py/2026.12.2/) | jsonschema はこれらのパッケージで検査規則や規則間の参照を管理します。 | 各パッケージの配布元は MIT を指定しています。 |

### 参考映像の解析と研究

`-Reference` は `reference` に定義した解析用のパッケージを追加します。MediaPipe を使った比較実験には、研究担当者が[別の依存先一覧](../studies/pose/requirements.txt)を用意しました。この比較実験は通常のダンス生成に必要ありません。

| パッケージと確認した版 | 主な用途 | 確認した表示と対象範囲 |
| --- | --- | --- |
| [av 19.1.0（PyAV）](https://pypi.org/project/av/19.1.0/) | 解析処理は映像と各画像の表示時刻を読み出します。 | PyAV 本体は BSD-3-Clause を採用しています。付属の FFmpeg ライブラリには独自の条件があります。 |
| [rtmlib 0.0.16](https://pypi.org/project/rtmlib/0.0.16/) | 解析処理は人物検出器と関節推定器を呼び出します。 | 配布元はコードに Apache-2.0 を指定しています。 |
| [onnxruntime 1.32.0](https://pypi.org/project/onnxruntime/1.32.0/) | 推定処理は学習済みモデルを交換する ONNX 形式のファイルを実行します。 | Microsoft は MIT を指定し、`onnxruntime/ThirdPartyNotices.txt` に同梱部分の通知を記載しています。 |
| [opencv-python 5.1.0.95](https://pypi.org/project/opencv-python/5.1.0.95/)、[opencv-contrib-python 5.1.0.95](https://pypi.org/project/opencv-contrib-python/5.1.0.95/) | 解析処理は画像の特徴点の移動からカメラの動きを推定します。 | パッケージの記録は Apache 2.0 を表示しています。両配布物の `LICENSE.txt` は Python のパッケージ化に関するコードに MIT、`LICENSE-3RD-PARTY.txt` は OpenCV 本体に Apache-2.0 を記載しています。 |
| [tqdm 4.70.2](https://pypi.org/project/tqdm/4.70.2/) | rtmlib は進捗を表示する機能に依存します。 | 配布情報は `MPL-2.0 AND MIT` と記載しています。配布元は [LICENCE](https://github.com/tqdm/tqdm/blob/master/LICENCE) で寄稿者ごとの対象を区別しています。 |
| [mediapipe 1.5.0](https://pypi.org/project/mediapipe/1.5.0/) | 研究担当者は別の手法で関節を推定して結果を比較しました。 | 配布元はコードに Apache-2.0 を指定し、`LICENSE` と `NOTICE` を収録しています。 |

rtmlib 0.0.16 は OpenCV の上記 2 パッケージをともに依存先と宣言しています。一方、[OpenCV の配布元](https://pypi.org/project/opencv-python/5.1.0.95/) は、複数の版が同じ `cv2` という名前でファイルを置くため、同じ環境で 1 種類を選ぶよう案内しています。利用者は、既存の画像処理環境への影響を避けるため、参考映像の解析には新しい専用環境を用意してください。利用者が片方だけを更新または削除すると、共有するファイルが失われるおそれがあります。依存関係の宣言を調べる `pip check` だけでは、この競合を検出できません。

### テストとパッケージ作成

| パッケージと確認した版 | 用途と条件 |
| --- | --- |
| [pytest 9.2.0](https://pypi.org/project/pytest/9.2.0/)、[ruff 0.17.8](https://pypi.org/project/ruff/0.17.8/)、[build 1.6.1](https://pypi.org/project/build/1.6.1/) | `-Test` は自動試験、コード検査、配布物の作成に使う 3 パッケージを追加します。各配布元は MIT を指定しています。 |
| [setuptools 84.2.1](https://pypi.org/project/setuptools/84.2.1/) | 担当者は検証用 wheel の `WHEEL` に記録された生成元の版を確認しました。配布元は MIT を指定しています。ソースから作成する場合、ビルド処理は `pyproject.toml` の `build-system` が指定する範囲で版を選びます。 |

担当者は、上記の構成が追加で使う次のパッケージも検証環境で確認しました。ONNX Runtime は [flatbuffers 25.12.19](https://pypi.org/project/flatbuffers/25.12.19/)（Apache-2.0）、[protobuf 7.37.1](https://pypi.org/project/protobuf/7.37.1/)（BSD-3-Clause）、[packaging 26.4](https://pypi.org/project/packaging/26.4/)（Apache-2.0 または BSD-2-Clause）を要求します。試験や配布物の作成では [iniconfig 2.3.1](https://pypi.org/project/iniconfig/2.3.1/)、[pluggy 1.7.0](https://pypi.org/project/pluggy/1.7.0/)、[pyproject_hooks 1.3.3](https://pypi.org/project/pyproject-hooks/1.3.3/) が MIT、[Pygments 2.21.1](https://pypi.org/project/Pygments/2.21.1/) が BSD-2-Clause、[colorama 0.4.6](https://pypi.org/project/colorama/0.4.6/) が BSD-3-Clause を採用しています。この一覧は他の環境で導入されるすべてのライブラリを保証しません。

## Blender で実行するコードと編集用ファイル

開発担当者は Blender 5.3.0 の Windows 版（ビルド `02f0899d78e3`）を使用しました。[連携処理](../src/astra_dance/bridge.py) は利用者の Blender を別のプロセスで起動し、作業内容を JSON ファイルで渡します。Blender は内部で [worker.py](../src/astra_dance/worker.py) を実行します。この処理と [controllers.py](../src/astra_dance/controllers.py)、[sole.py](../src/astra_dance/sole.py) は、骨格や変形後の形状を扱うために Blender の `bpy` や `mathutils` を使用します。[骨格制御の試験](../studies/ik_trial.py)、[試験用の書き出し処理](../studies/ik_export.py)、[体格間の変換試験](../studies/transfer.py) も Blender の機能を使用します。

Blender の `copyright.txt` はソースの一般的な指定として GNU General Public License（GPL）第 2 版以降を掲げ、同梱部分の条件について `license/license.md` を案内しています。検証した配布版の同文書は Blender 全体に [GPL 第 3 版以降](https://www.gnu.org/licenses/gpl-3.0.html) を示しています。配布担当者は個々のソースの表示と実行ファイル全体の条件を確認してください。

[Blender Foundation の説明](https://www.blender.org/about/license/) は、Blender の Python API を呼ぶスクリプトを共有または公開する場合に、GNU GPL で提供するよう案内しています。起動側が別プロセスを使う構成でも、Blender 内で動くコードは API を直接使います。外部への提供を検討する権利者は、対象となるファイルの範囲、許諾表示と対応するソースの提供方法を決めてください。担当者は、独立した処理を含むパッケージ全体に適用する許諾を本書で判断していません。

同じ公式説明は、通常の編集データである `.blend` をプログラムの出力として扱います。配布担当者は、ファイルに含めるモデル、画像、動作、埋め込みスクリプトの条件を個別に確認してください。Blender の使用だけで、入力素材の権利関係は変わりません。

## 映像、音声と文字の入出力

[FFmpeg の公式説明](https://ffmpeg.org/legal.html) は、映像や音声を変換する FFmpeg の条件が、組み込む機能とビルド時の選択によって変わることを示しています。開発担当者は Windows 環境で以下の 3 通りを区別しました。

| 利用経路 | 開発担当者が確認した内容 |
| --- | --- |
| imageio-ffmpeg 付属の実行ファイル | [Gyan の Windows ビルド](https://www.gyan.dev/ffmpeg/builds/) `9.0.2-essentials_build-www.gyan.dev` は `-version` で `--enable-gpl`、`--enable-version3`、`--enable-libx264` を、`-L` で GPL 第 3 版以降を表示しました。[動画出力処理](../src/astra_dance/video.py) は H.264 形式への変換に libx264 を指定します。 |
| PyAV の共有ライブラリ | 担当者は av 19.1.0 が同梱する `avutil-61` の `avutil_license()` を呼び、GNU Lesser General Public License（LGPL）第 3 版以降の表示を確認しました。担当者は同じパッケージの全ライブラリの表示までは照合していません。 |
| OpenCV の共有ライブラリ | 担当者は両方の OpenCV パッケージに付属する `LICENSE-3RD-PARTY.txt` で、FFmpeg に関する LGPL 第 2.1 版の記載を確認しました。 |

動画の書き出し処理は `ASTRA_FFMPEG`、実行ファイルの検索先にある `ffmpeg`、imageio-ffmpeg が選ぶ実行ファイルの順で候補を探します。楽曲の変換や比較動画の読み出しでは、imageio-ffmpeg が実行ファイルを選びます。利用者が別の版を使う場合は、その版で `-version` と `-L` を確認してください。動画の符号化方式に関する特許や利用地域ごとの条件を、本書は判定しません。

[診断図](../src/astra_dance/diagram.py) と動画の比較処理は、実行環境にある書体で文字を画像に描き込みます。配布担当者はフォントファイルを同梱しません。[Microsoft の書体に関する説明](https://learn.microsoft.com/en-us/typography/fonts/font-faq) は、Windows 付属の書体で文字を画像にした動画とフォントファイルの埋め込みを区別しています。別の書体を利用する担当者は、各提供元の条件を確認してください。

## 参考映像の出典と取得に関する未確認事項

研究担当者は [yt-dlp 2026.12.12](https://pypi.org/project/yt-dlp/2026.12.12/) の Python パッケージと [yt-dlp-ejs 0.9.0](https://pypi.org/project/yt-dlp-ejs/0.9.0/) の導入を確認しました。前者は Unlicense、後者は Unlicense、MIT と ISC を併記しています。[yt-dlp の公式説明](https://github.com/yt-dlp/yt-dlp#licensing) は、PyInstaller でまとめた実行ファイルには GPL 第 3 版以降のコードが含まれると説明しています。通常のインストールはこれらのツールを要求しません。

[映像調査記録](research/videos.md) は、担当者が YouTube の公開映像から映像専用トラックを取得し、音声が含まれないことを確認したと報告しています。[作品別の記録](research/videos.json) は題名、投稿元、URL、対象区間、計測結果と除外理由を示します。[比較実験の記録](research/practice.json) は対象映像と測定条件を補足します。配布物は元の映像、抜き出した画像、楽曲、連続的な関節座標、取得用スクリプトを含みません。

**調査担当者は YouTube と各作品の権利者から個別の許可を取得していません。** [YouTube の利用規約](https://www.youtube.com/static?template=terms) はダウンロードと自動アクセスに制限を設けています。担当者は今回の取得方法について規約上の許可を確認できていません。公開されている事実、解析ツールの利用許諾、音声を除いたことだけでは、映像の取得や再利用について許諾を得たと判断できません。再測定する利用者は、入手方法と解析用途について許諾を確認したローカルの映像を使ってください。楽曲との同期を調べる利用者は、提供された音源、利用条件を確認した手元の音源または拍の時刻を使ってください。

## 人物の姿勢を推定した 2 系統のモデル

### 人物検出用の YOLOX Tiny と関節推定用の RTMPose-m

[映像解析処理](../src/astra_dance/reference.py) はローカルの 2 ファイルを受け取り、人物を囲む長方形を検出した後、各人の関節位置を推定します。担当者は [rtmlib が示す配布元](https://github.com/Tau-J/rtmlib/blob/main/rtmlib/tools/solution/body_with_feet.py) と研究環境のファイルを照合しました。ファイルの内容から求めた SHA-256 の識別値は、いずれも OpenMMLab が配布する各 ZIP 内の `end2end.onnx` と一致しました。

| 研究時の名前 | 公式の配布ファイル | SHA-256 |
| --- | --- | --- |
| `det.onnx` | [YOLOX Tiny、Human-Art 版](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip) | `ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250` |
| `pose.onnx` | [RTMPose-m、Halpe 26 点版](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip) | `26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf` |

[rtmlib](https://github.com/Tau-J/rtmlib) と [MMPose](https://github.com/open-mmlab/mmpose#license) はコードに Apache-2.0 を掲げています。MMPose は[個別条件のある手法](https://github.com/open-mmlab/mmpose/blob/main/LICENSES.md)も公表しています。担当者は上記の ZIP 内で、学習済みの重みの再配布や商用利用を明記した独立の許諾を確認できませんでした。

[Human-Art の提供元](https://github.com/IDEA-Research/HumanArt) はデータセットの取得に非商用目的での申請を求め、第三者への転送を制限しています。[Halpe の配布元](https://github.com/Fang-Haoshu/Halpe-FullBody) は関節点の配置などを説明しています。これらの情報だけでは、担当者はデータセットの条件が各重みに及ぶ範囲を確定できません。利用者は推定モデルの用途や提供先に応じて、重みの配布者と必要な条件を確認してください。通常の振り付け生成は両ファイルを読み込みません。

### MediaPipe Pose Landmarker

[比較試験](research/practice.md) では、研究担当者が [Google の姿勢推定モデル](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#models) の [Lite](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task)、[Full](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task)、[Heavy](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task) を使いました。担当者は上記リンクの `float16/1` の 3 ファイルと、[測定記録](research/practice.json) の `model_sha256` がすべて一致することを確認しました。

[Google のモデル説明書](https://developers.google.com/ml-kit/images/vision/pose-detection/pose_model_card.pdf) は Apache License 2.0 を記載しています。開発元は [Full の当該ファイルに対する回答](https://github.com/google-ai-edge/mediapipe/issues/6306) で同条件を明記し、[一般的な回答](https://github.com/google-ai-edge/mediapipe/issues/6355) で例外の明記がないモデルに Apache-2.0 を適用すると説明しています。担当者は Lite と Heavy の各ファイルだけを名指しする回答までは確認していません。

## 検証用モデルと論文の扱い

担当者は [外部モデルの検査記録](research/models.md) に各モデルの取得方法、許諾の表示、同一性の確認方法を記載しました。配布担当者は [旧版の作例に使った 3 体](samples-credit.md) を含むすべての検証用モデルを配布物から外しました。例えば、[Mesh2Motion の素材](https://github.com/Mesh2Motion/mesh2motion-assets/tree/5f5b23426cca0de00093cd6ac81797cf95644278) にはフォルダーごとに条件の違いがあり、[Cesium Man](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/CesiumMan/LICENSE.md) には CC BY 4.0 と別に商標の扱いがあります。担当者は非公開の入力ファイルを配布しません。

開発担当者は [論文の比較記録](research/methods.md) に、AIST++、FACT、Bailando、EDGE などの原理と選択理由を記載しました。これらの研究で使われた元の映像、モーションデータ、著者の実装やモデルの重みを、開発担当者はツールに組み込んでいません。

## 別の環境で配布条件を点検する手順

1. 担当者は実行環境を有効にした PowerShell で、下記のコマンドを実行してください。最初のコマンドはインストール済みの版を出力します。次のコマンドは動画の書き出し処理が選んだ実行ファイルのパスを取得します。最後の 2 行はその版、構成と権利表示を出力します。

   ```powershell
   python -m pip list --format=json
   $ffmpeg = python -c "from astra_dance.video import ffmpeg; print(ffmpeg())"
   & $ffmpeg -version
   & $ffmpeg -L
   ```

2. 例えば、担当者は `python -m pip show -f numpy` で NumPy の配置先とファイル名を調べられます。担当者は最後の引数を調査対象の名前に置き換え、各配布物の `LICENSE`、`COPYING`、`NOTICE`、第三者ライブラリの通知を確認してください。担当者は Blender のインストール先でも `copyright.txt` と `license/license.md` を確認してください。
3. 担当者が依存先のファイルを追加で再配布する場合は、対象ファイルに応じて著作権表示、許諾文、免責条項を維持してください。担当者は [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) の変更表示と通知、[MPL-2.0](https://www.mozilla.org/en-US/MPL/2.0/) の対象ファイルのソース提供、[GPL](https://www.gnu.org/licenses/gpl-3.0.html) や [LGPL](https://www.gnu.org/licenses/lgpl-3.0.html) の対象物と対応ソースの提供方法などを原文で確認してください。本書の表は各ライセンスの原文を代替しません。
