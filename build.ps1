[CmdletBinding()]
param(
    [switch]$Install,
    [switch]$VerifyFixedPoint,
    [switch]$CheckOnly,
    [switch]$EmergencyPreliminaryBootstrap,
    [switch]$SkipMlirArtifact,
    [string]$ClefExe = (Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe'),
    [string]$OutExe = (Join-Path $PSScriptRoot '.artifacts\clef.exe')
)
$ErrorActionPreference = 'Stop'
$fidproj = Join-Path $PSScriptRoot 'src\Composer.fidproj'

function Update-LastValidMlirArtifact([string]$CompilerExe, [string]$ProjectFile, [string]$RepoRoot, [string]$FixedPointSha) {
    $artDir = Join-Path $RepoRoot 'artifacts'
    if (-not (Test-Path -LiteralPath $artDir)) { New-Item -ItemType Directory -Path $artDir -Force | Out-Null }
    $tmpMlir = Join-Path $artDir ('.clef.mlir.tmp.' + $PID)
    $tmpGz   = Join-Path $artDir ('.clef.mlir.gz.tmp.' + $PID)
    $dstGz   = Join-Path $artDir 'clef.mlir.gz'
    $dstSha  = Join-Path $artDir 'clef.mlir.sha256'
    try {
        & $CompilerExe compile $ProjectFile --emit-ir --no-cache -o $tmpMlir
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to emit portable compiler MLIR (exit $LASTEXITCODE); keeping previous valid artifact untouched."
        }
        $fi = Get-Item -LiteralPath $tmpMlir
        if ($fi.Length -lt 1048576) {
            throw "Emitted MLIR unexpectedly small ($($fi.Length) bytes); keeping previous valid artifact untouched."
        }
        $mlirHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $tmpMlir).Hash.ToLowerInvariant()
        # Deterministic gzip compression (zero MTIME in header bytes 4..7)
        $inFs = [System.IO.File]::OpenRead($tmpMlir)
        $outFs = [System.IO.File]::Create($tmpGz)
        try {
            $gz = New-Object System.IO.Compression.GZipStream($outFs, [System.IO.Compression.CompressionLevel]::Optimal, $true)
            try { $inFs.CopyTo($gz) } finally { $gz.Dispose() }
        } finally {
            $inFs.Dispose()
            $outFs.Dispose()
        }
        # Zero gzip header MTIME (offset 4..7) and set OS byte (offset 9) to 0x03 (Unix) for cross-platform byte determinism
        $gzFs = [System.IO.File]::Open($tmpGz, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite)
        try {
            $gzFs.Position = 4
            $gzFs.Write([byte[]]@(0, 0, 0, 0), 0, 4)
            $gzFs.Position = 9
            $gzFs.WriteByte(3)
        } finally { $gzFs.Dispose() }

        $gzHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $tmpGz).Hash.ToLowerInvariant()
        $gzLen  = (Get-Item -LiteralPath $tmpGz).Length
        Move-Item -LiteralPath $tmpGz -Destination $dstGz -Force

        $shaLines = @(
            "$gzHash  clef.mlir.gz"
            "$mlirHash  clef.mlir"
        )
        if (-not [string]::IsNullOrEmpty($FixedPointSha)) {
            $shaLines += "# fixed-point-sha256: $($FixedPointSha.ToLowerInvariant())"
        }
        [System.IO.File]::WriteAllText($dstSha, ($shaLines -join "`n") + "`n", [System.Text.UTF8Encoding]::new($false))
        Write-Host ("Updated last valid compiler MLIR artifact: {0} ({1:N0} bytes gz / {2:N0} bytes raw, sha256={3})" -f $dstGz, $gzLen, $fi.Length, $mlirHash.Substring(0, 16))
    } finally {
        Remove-Item -LiteralPath $tmpMlir -Force -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $tmpGz   -Force -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path -LiteralPath $ClefExe)) {
    throw "Native pure-Clef compiler not found at $ClefExe"
}
if ($EmergencyPreliminaryBootstrap) {
    if ($Install -or $VerifyFixedPoint -or $CheckOnly) {
        throw "REFUSED: -EmergencyPreliminaryBootstrap is strictly for preliminary Stage-1 ProofKernel recovery and CANNOT be combined with -Install, -VerifyFixedPoint, or -CheckOnly."
    }
    if ($env:CLEF_HUMAN_AUTHORIZED_BOOTSTRAP -ne '1') {
        throw "REFUSED: -EmergencyPreliminaryBootstrap requires explicit human authorization via environment variable CLEF_HUMAN_AUTHORIZED_BOOTSTRAP=1."
    }
    $prelimOut = if ($PSBoundParameters.ContainsKey('OutExe')) { $OutExe } else { Join-Path $PSScriptRoot '.artifacts\clef-prelim.exe' }
    $outDir = Split-Path -Parent $prelimOut
    if (-not (Test-Path -LiteralPath $outDir)) { New-Item -ItemType Directory -Path $outDir -Force | Out-Null }
    Write-Warning "HUMAN-AUTHORIZED PRELIMINARY BOOTSTRAP: building UNVERIFIED Stage-1 compiler ($prelimOut) without proof discharge."
    & $ClefExe compile $fidproj --unsafe-emergency-bootstrap-skip-proofs --no-cache -o $prelimOut
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Built UNVERIFIED preliminary compiler: $prelimOut ($((Get-Item $prelimOut).Length) bytes)" -ForegroundColor Yellow
    Write-Host "Next step 1 (verify ProofKernel fix): & '$prelimOut' compile '$fidproj' --check-only --analysis --no-cache" -ForegroundColor Cyan
    Write-Host "Next step 2 (full verified bootstrap): & '$PSCommandPath' -ClefExe '$prelimOut' -VerifyFixedPoint -Install" -ForegroundColor Cyan
    exit 0
}
if ($VerifyFixedPoint -or $Install -or $CheckOnly) {
    & dotnet fsi --nologo --exec (Join-Path $PSScriptRoot 'tests/check_semantic_distillation_retirement.fsx')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($CheckOnly) {
    & $ClefExe compile $fidproj --check-only
    exit $LASTEXITCODE
}
$outDir = Split-Path -Parent $OutExe
if (-not (Test-Path -LiteralPath $outDir)) { New-Item -ItemType Directory -Path $outDir -Force | Out-Null }
& $ClefExe compile $fidproj -o $OutExe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Built pure-Clef compiler: $OutExe ($((Get-Item $OutExe).Length) bytes)"
$verifiedFixedPointSha = ''
if ($VerifyFixedPoint) {
    $stage2 = Join-Path $outDir 'clef-stage2.exe'
    $stage3 = Join-Path $outDir 'clef-stage3.exe'
    & $OutExe compile $fidproj -o $stage2
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $stage2 compile $fidproj -o $stage3
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $h2 = (Get-FileHash -Algorithm SHA256 $stage2).Hash
    $h3 = (Get-FileHash -Algorithm SHA256 $stage3).Hash
    if ($h2 -ne $h3) {
        throw "Fixed-point mismatch! stage2=$h2 stage3=$h3"
    }
    $verifiedFixedPointSha = $h3
    Write-Host "FIXED POINT VERIFIED: SHA-256 = $h3 ($((Get-Item $stage3).Length) bytes)"
    Copy-Item $stage3 $OutExe -Force
    Remove-Item $stage2, $stage3 -Force
}
if (-not $SkipMlirArtifact) {
    Update-LastValidMlirArtifact -CompilerExe $OutExe -ProjectFile $fidproj -RepoRoot $PSScriptRoot -FixedPointSha $verifiedFixedPointSha
}
if ($Install) {
    $binDir = Join-Path $env:LOCALAPPDATA 'Clef\bin'
    if (-not (Test-Path -LiteralPath $binDir)) { New-Item -ItemType Directory -Path $binDir -Force | Out-Null }
    foreach ($name in @('clef.exe','clefx.exe','clef-lsp.exe')) {
        $dst = Join-Path $binDir $name
        $bak = $dst + '.old'
        if (Test-Path -LiteralPath $bak) { try { Remove-Item -LiteralPath $bak -Force } catch {} }
        try {
            Copy-Item $OutExe $dst -Force
        } catch {
            if (Test-Path -LiteralPath $dst) { Move-Item -LiteralPath $dst -Destination $bak -Force }
            Copy-Item $OutExe $dst -Force
        }
    }
    Write-Host "Installed pure-Clef binaries to $binDir (clef.exe, clefx.exe, clef-lsp.exe)"
    $coreSrc = Join-Path (Split-Path -Parent $PSScriptRoot) 'clef\src\Clef.Core'
    if (Test-Path -LiteralPath (Join-Path $coreSrc 'Clef.Core.fidproj')) {
        $coreDst = Join-Path $env:LOCALAPPDATA 'Clef\core'
        if (-not (Test-Path -LiteralPath $coreDst)) { New-Item -ItemType Directory -Path $coreDst -Force | Out-Null }
        Get-ChildItem -LiteralPath $coreDst -Filter '*.clef' -ErrorAction SilentlyContinue | Remove-Item -Force
        Copy-Item -Path (Join-Path $coreSrc 'Clef.Core.fidproj') -Destination $coreDst -Force
        Copy-Item -Path (Join-Path $coreSrc '*.clef') -Destination $coreDst -Force
        $coreCount = (Get-ChildItem -LiteralPath $coreDst -Filter '*.clef').Count
        Write-Host "Installed Clef.Core prelude to $coreDst (Clef.Core.fidproj + $coreCount .clef files)"
    }
}