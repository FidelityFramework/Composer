param([string]$ClefExe = 'clef')
$ErrorActionPreference = 'Stop'
& dotnet fsi --nologo --exec (Join-Path $PSScriptRoot 'test_a2b_occupancy_r2g.fsx') -- $ClefExe
exit $LASTEXITCODE
