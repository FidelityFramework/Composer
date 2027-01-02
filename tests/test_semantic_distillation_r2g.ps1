param(
    [string]$ClefExe = 'clef',
    [switch]$FixturesOnly,
    [switch]$PairedOnly
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$dir = Join-Path $PSScriptRoot 'semantic_distillation'
if (!$FixturesOnly -and !$PairedOnly) {
    & dotnet fsi --nologo --exec (Join-Path $PSScriptRoot 'check_semantic_distillation_retirement.fsx')
    if ($LASTEXITCODE -ne 0) { throw 'Semantic distillation retirement gate failed' }
}
$extra = @()
if ($PairedOnly) { $extra += '--paired-only' }
& dotnet fsi --nologo --exec (Join-Path $PSScriptRoot 'test_semantic_distillation_r2g.fsx') --compiler $ClefExe @extra
$fixtureExit = $LASTEXITCODE
if (!$FixturesOnly -and !$PairedOnly) {
    $outDir = Join-Path $PSScriptRoot '../obj/semantic_distillation'
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
    $binary = Join-Path $outDir 'replay.exe'
    & $ClefExe compile (Join-Path $dir 'Replay.fidproj') --jobs 1 --no-cache -o $binary
    if ($LASTEXITCODE -ne 0) { throw 'Replay fixture compilation failed' }
    $result = & $binary
    if ($LASTEXITCODE -ne 0) { throw "Replay fixture failed at case $LASTEXITCODE" }
    if ($result -cnotcontains 'PASS Replay 44/44') { throw 'Replay entry point did not finish' }
    Write-Output $result
    Write-Output 'PASS canonical IDs and certificate mutations'
}
if ($fixtureExit -ne 0) { throw "Semantic distillation fixture checks failed ($fixtureExit)" }
