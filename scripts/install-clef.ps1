<#
.SYNOPSIS
  Publishes the unified standalone NativeAOT `clef` executable and installs `clefx` right beside it.
.EXAMPLE
  .\scripts\install-clef.ps1
  .\scripts\install-clef.ps1 -InstallDir "$env:LOCALAPPDATA\Clef\bin" -AddToPath
#>
param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Clef\bin"),
    [switch]$AddToPath,
    [switch]$NoAot
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$proj = Join-Path $repoRoot "src\Clef.Cli\clef.fsproj"

New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null

$pubArgs = @("publish", $proj, "-c", "Release", "-o", $InstallDir)
if (-not $NoAot) {
    $pubArgs += @("-p:PublishAot=true", "-p:StripSymbols=true")
}

Write-Host "Publishing unified Clef toolchain to $InstallDir ..."
& dotnet @pubArgs
if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed with exit code $LASTEXITCODE" }

$clefExe = Join-Path $InstallDir "clef.exe"
if (-not (Test-Path $clefExe)) { throw "Expected published binary not found: $clefExe" }

& $clefExe install-shims --dir $InstallDir
if ($LASTEXITCODE -ne 0) { throw "clef install-shims failed with exit code $LASTEXITCODE" }

$lspProj = Join-Path (Split-Path -Parent $repoRoot) "clef\src\Clef.LSP\Clef.LSP.fsproj"
if (Test-Path $lspProj) {
    $lspArgs = @("publish", $lspProj, "-c", "Release", "-o", $InstallDir)
    if (-not $NoAot) { $lspArgs += @("-p:PublishAot=true", "-p:StripSymbols=true", "-p:InvariantGlobalization=true") }
    Write-Host "Publishing Clef Language Server (clef-lsp) to $InstallDir ..."
    & dotnet @lspArgs
    if ($LASTEXITCODE -ne 0) { throw "clef-lsp publish failed with exit code $LASTEXITCODE" }
}

if ($AddToPath) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $entries = @()
    if (-not [string]::IsNullOrWhiteSpace($userPath)) {
        $entries = $userPath -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    }
    if ($entries -notcontains $InstallDir) {
        $newPath = ($entries + $InstallDir) -join ';'
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Host "Added $InstallDir to User PATH (open a new shell or update `$env:Path)."
    }
}

Write-Host "Installed:"
Write-Host "  clef     -> $clefExe"
Write-Host "  clefx    -> $(Join-Path $InstallDir 'clefx.exe')"
if (Test-Path (Join-Path $InstallDir 'clef-lsp.exe')) {
    Write-Host "  clef-lsp -> $(Join-Path $InstallDir 'clef-lsp.exe')"
}
