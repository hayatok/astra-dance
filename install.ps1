[CmdletBinding()]
param (
    [string]$Python = "python",
    [string]$Destination = (Join-Path $PSScriptRoot ".venv"),
    [string]$Wheelhouse,
    [switch]$Reference,
    [switch]$Test,
    [switch]$Pinned
)
$ErrorActionPreference = "Stop"
$dest = [System.IO.Path]::GetFullPath($Destination, (Get-Location).Path)
if (Test-Path -LiteralPath $dest) {
    throw "インストール処理は既存の場所を変更しません。担当者は新しい -Destination を指定してください。"
}
$details = & $Python -c "import sys; print(sys.version_info.major,sys.version_info.minor)"
if ($LASTEXITCODE -ne 0 -or $details -notmatch '^3 (1[1-9]|[2-9][0-9])$') {
    throw "担当者は Python 3.11 以降の実行ファイルを -Python で指定してください。"
}
if ($Pinned -and ($details -ne '3 13' -or $env:OS -ne 'Windows_NT')) {
    throw "開発者は Windows の Python 3.13 用に依存先を固定しました。担当者は現在の環境で -Pinned を省いてください。"
}
$source = $PSScriptRoot
$dist = Join-Path $source "dist"
if (Test-Path -LiteralPath $dist) {
    $files = @(Get-ChildItem -LiteralPath $dist -File -Filter "astra_dance-*-py3-none-any.whl")
    if ($files.Count -gt 1) {
        throw "担当者は dist に使用する版の wheel だけを置いてください。"
    }
    if ($files.Count -eq 1) {
        $source = $files[0].FullName
    }
}
if ($source -eq $PSScriptRoot -and -not (Test-Path -LiteralPath (Join-Path $source "pyproject.toml"))) {
    throw "インストール処理はソースと wheel を見つけられません。担当者は配布物を展開し直してください。"
}
$extras = @()
if ($Reference) { $extras += "reference" }
if ($Test) { $extras += "test" }
if ($extras.Count) { $source += ("[" + ($extras -join ",") + "]") }
$configure = @("--disable-pip-version-check","--no-input")
if ($Wheelhouse) {
    $configure += @("--no-index","--find-links",(Resolve-Path -LiteralPath $Wheelhouse).Path)
}
if ($Pinned) {
    $lock = if ($Reference) { "reference-py313.txt" } else { "windows-py313.txt" }
    $configure += @("-c",(Join-Path $PSScriptRoot ("requirements/" + $lock)))
}
& $Python -m venv $dest
if ($LASTEXITCODE -ne 0) { throw "担当者は Python の venv と ensurepip が使えるかを確認してください。" }
$exe = if ($env:OS -eq 'Windows_NT') { Join-Path $dest "Scripts/python.exe" } else { Join-Path $dest "bin/python" }
& $exe -I -m pip install @configure $source
if ($LASTEXITCODE -ne 0) { throw "インストール処理が停止しました。担当者は依存先のログと接続を確認してください。" }
& $exe -I -m pip check
if ($LASTEXITCODE -ne 0) { throw "担当者は依存先の不整合を確認してください。" }
$cli = if ($env:OS -eq 'Windows_NT') { Join-Path $dest "Scripts/astra-dance.exe" } else { Join-Path $dest "bin/astra-dance" }
if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) {
    throw "インストール処理は Astra Dance の実行ファイルを確認できません。担当者は仮想環境とインストールのログを確認してください。"
}
& $cli --version
if ($LASTEXITCODE -ne 0) { throw "担当者は Python の版と仮想環境を確認してください。" }
Write-Output "担当者は次のコマンドで、導入した Astra Dance の版を確認できます。"
Write-Output ("& '" + $cli.Replace("'", "''") + "' --version")
