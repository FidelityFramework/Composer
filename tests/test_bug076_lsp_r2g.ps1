param(
    [string]$LspBin = "$env:LOCALAPPDATA\Clef\bin\clef-lsp.exe",
    [switch]$Strict
)
$nodeArgs = @((Join-Path $PSScriptRoot "test_bug076_lsp_r2g.mjs"), "--lsp", $LspBin)
if ($Strict) { $nodeArgs += "--strict" }
& node @nodeArgs
exit $LASTEXITCODE
