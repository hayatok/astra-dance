# Astra Dance 0.5.0 を Windows にインストールする手順

担当者は PowerShell 7、Python 3.13、Blender 5.3 を使用します。Python の必要条件は 3.11 以降です。配布物には Windows の Python 3.13 用に依存ライブラリの版を指定したファイルがあります。Astra Dance は独立したコマンドとして動作し、必要な工程で Blender をバックグラウンドで起動します。担当者は Blender にアドオンを追加する必要がありません。

## 1. 担当者は配布物と実行環境を確認します

担当者は配布 ZIP を書き込み可能な新しいフォルダーに展開します。担当者は `install.ps1` がある階層で PowerShell 7 を開き、次のコマンドを実行します。以下の例は Blender の標準的なインストール先を使用します。担当者はインストール先が異なる場合に実際のパスを指定してください。

```powershell
$PSVersionTable.PSVersion
python --version
$env:ASTRA_BLENDER = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
& $env:ASTRA_BLENDER --version
Get-Item ./install.ps1, ./dist/astra_dance-0.5.0-py3-none-any.whl, ./skills/astra-dance/SKILL.md, ./samples/athlete.glb
```

環境変数 `ASTRA_BLENDER` は現在の PowerShell とその子プロセスに適用されます。担当者は特定のコマンドで Blender の場所を指定するときに `--blender` を使えます。配布 ZIP とソースだけを取得した場合では、同梱物が異なります。ソースだけを持つ担当者は、練習用モデルの代わりに利用許諾を確認したリグ付きモデルを用意してください。リグはモデルの姿勢を制御する骨格と制約です。

## 2. 担当者は専用の Python 環境を作成します

`python --version` が 3.13 系を示す場合、担当者は次のコマンドを実行します。インストール処理は、プロジェクト専用の Python とライブラリを置く仮想環境 `.venv` を新規作成します。通常は pip が依存ライブラリを取得するためにネットワーク接続を使用します。

```powershell
./install.ps1 -Pinned
```

インストール処理は `dist` 内に配布用の Python パッケージ（拡張子 `.whl`）が 1 個ある場合にそのパッケージを選びます。該当ファイルがない場合、処理は `pyproject.toml` のあるソースを使います。処理はインストール後に依存関係と Astra Dance の版を確認します。

| 状況 | 担当者が選ぶ方法 |
|---|---|
| `python` が別の版を指しています。 | 担当者は `./install.ps1 -Python 'D:\Python313\python.exe' -Pinned` のパスを実際の Python 3.13 に置き換えます。他の対応版を使う場合、担当者は `-Pinned` を省きます。 |
| `.venv` が存在します。 | 担当者は既存の環境を使うか、`./install.ps1 -Pinned -Destination ./.venv-new` で別の環境を作り、以後の実行パスも変更します。処理は既存の環境を更新しません。 |
| 担当者が外部接続を避けます。 | 担当者は対象の OS と Python に合うすべての依存パッケージを別途用意して、`./install.ps1 -Pinned -Wheelhouse 'D:\wheels'` を実行します。Astra Dance の `.whl` 単体には依存先が含まれません。 |
| 担当者が追加機能を必要とします。 | 担当者は新規作成時に、参考映像の解析用には `-Reference`、開発用のテストには `-Test` を追加します。通常のダンス生成には両方とも不要です。 |

PowerShell がスクリプトの実行を制限する場合、担当者は端末の利用規則に従ってください。Python コマンドの直接実行が許可されている環境では、担当者は Windows の Python 3.13 と未使用の `.venv` を使い、次の手順でも配布パッケージを導入できます。

```powershell
python -m venv .venv
& ./.venv/Scripts/python.exe -I -m pip install -c ./requirements/windows-py313.txt ./dist/astra_dance-0.5.0-py3-none-any.whl
& ./.venv/Scripts/python.exe -I -m pip check
```

## 3. 担当者はコマンドを確認します

```powershell
$ad = (Resolve-Path ./.venv/Scripts/astra-dance.exe).Path
& $ad --version
& $ad --help
& $ad run --help
```

担当者は表示された版が配布版と一致することを確かめます。担当者は新しい PowerShell を開くたびに、展開先で `$ad` と必要な場合は `$env:ASTRA_BLENDER` を設定します。仮想環境の作成は初回だけです。

担当者は [操作マニュアル](manual.md) の例でモデルを動かしてください。Codex に作業を依頼する場合、担当者は展開先の [SKILL.md](../skills/astra-dance/SKILL.md) を読むように指示し、入力モデル、利用できる音源または拍情報、演出の希望と出力先を伝えます。担当者は作例の利用前に [素材の表記](samples-credit.md) と [利用条件](licenses.md) を確認してください。
