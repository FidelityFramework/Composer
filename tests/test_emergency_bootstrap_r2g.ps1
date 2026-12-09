param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [string]$BuildPs1 = (Join-Path (Split-Path -Parent $PSScriptRoot) 'build.ps1')
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $ClefExe)) { throw "ClefExe not found: $ClefExe" }
if (-not (Test-Path -LiteralPath $BuildPs1)) { throw "BuildPs1 not found: $BuildPs1" }

$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_emerg_boot_r2g_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null

$passed = 0
$failed = 0

function Run-Clef([string]$ArgsStr, [hashtable]$EnvOverrides = @{}) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ClefExe
    $psi.Arguments = $ArgsStr
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    # Always start without CLEF_HUMAN_AUTHORIZED_BOOTSTRAP unless explicitly granted by test
    $psi.EnvironmentVariables.Remove("CLEF_HUMAN_AUTHORIZED_BOOTSTRAP")
    foreach ($k in $EnvOverrides.Keys) {
        if ($null -eq $EnvOverrides[$k]) {
            $psi.EnvironmentVariables.Remove($k)
        } else {
            $psi.EnvironmentVariables[$k] = [string]$EnvOverrides[$k]
        }
    }
    $p = [System.Diagnostics.Process]::Start($psi)
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    $p.WaitForExit()
    return @{ Code = $p.ExitCode; Stdout = $outTask.Result; Stderr = $errTask.Result; Output = ($outTask.Result + "`n" + $errTask.Result) }
}

function Assert-Case([string]$Name, [bool]$Cond, [string]$Detail = "") {
    if ($Cond) {
        Write-Host "  [PASS] $Name" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "  [FAIL] $Name $Detail" -ForegroundColor Red
        $script:failed++
    }
}

Write-Host "=== Emergency Human-Authorized Preliminary Bootstrap Hook R2G Suite ==="

$badProofSrc = @"
module M

let compute (x: int) : int =
    ensure fun r -> r > 999999
    x + 1

[<EntryPoint>]
let main () : int =
    Console.writeln (Format.int (compute 41))
    0
"@
$badFile = Join-Path $tmpRoot "bad_proof.clef"
[System.IO.File]::WriteAllText($badFile, $badProofSrc, (New-Object System.Text.UTF8Encoding($false)))

# EB-01: Normal --check-only MUST strictly fail with CCS8482/CCS8483 (proving bad_proof.clef actually fails ProofKernel)
$rNorm = Run-Clef "compile `"$badFile`" --check-only --analysis --no-cache"
Assert-Case "EB01_NormalCheckRejectsBadProof" ($rNorm.Code -ne 0 -and $rNorm.Output -match 'CCS848[23]') "(rc=$($rNorm.Code))"

# EB-02: --unsafe-emergency-bootstrap-skip-proofs WITHOUT CLEF_HUMAN_AUTHORIZED_BOOTSTRAP=1 MUST fail-closed (exit 2, no exe)
$exeNoAuth = Join-Path $tmpRoot "no_auth.exe"
$rNoAuth = Run-Clef "compile `"$badFile`" --unsafe-emergency-bootstrap-skip-proofs -o `"$exeNoAuth`""
Assert-Case "EB02_RefusesWithoutHumanAuthEnv" ($rNoAuth.Code -eq 2 -and -not (Test-Path $exeNoAuth) -and $rNoAuth.Stderr -match 'CLEF_HUMAN_AUTHORIZED_BOOTSTRAP') "(rc=$($rNoAuth.Code), exists=$(Test-Path $exeNoAuth), err=$($rNoAuth.Stderr.Trim()))"

# EB-03: Wrong env value ("0" or "true") MUST ALSO fail-closed (exact "1" required)
$exeWrongAuth = Join-Path $tmpRoot "wrong_auth.exe"
$rWrongAuth = Run-Clef "compile `"$badFile`" --unsafe-emergency-bootstrap-skip-proofs -o `"$exeWrongAuth`"" @{ CLEF_HUMAN_AUTHORIZED_BOOTSTRAP = "true" }
Assert-Case "EB03_RefusesNonExactAuthValue" ($rWrongAuth.Code -eq 2 -and -not (Test-Path $exeWrongAuth)) "(rc=$($rWrongAuth.Code))"

# EB-04: Forbidden combination with --check-only MUST fail-closed (exit 2)
$rCheckCombo = Run-Clef "compile `"$badFile`" --unsafe-emergency-bootstrap-skip-proofs --check-only" @{ CLEF_HUMAN_AUTHORIZED_BOOTSTRAP = "1" }
Assert-Case "EB04_RefusesWithCheckOnly" ($rCheckCombo.Code -eq 2 -and $rCheckCombo.Stderr -match 'check-only|forbidden|cannot') "(rc=$($rCheckCombo.Code))"

# EB-05: Forbidden combination with --smt or --locked MUST fail-closed (exit 2)
$rSmtCombo = Run-Clef "compile `"$badFile`" --unsafe-emergency-bootstrap-skip-proofs --smt -o `"$exeNoAuth`"" @{ CLEF_HUMAN_AUTHORIZED_BOOTSTRAP = "1" }
$rLockCombo = Run-Clef "compile `"$badFile`" --unsafe-emergency-bootstrap-skip-proofs --locked -o `"$exeNoAuth`"" @{ CLEF_HUMAN_AUTHORIZED_BOOTSTRAP = "1" }
Assert-Case "EB05_RefusesWithSmtOrLocked" ($rSmtCombo.Code -eq 2 -and $rLockCombo.Code -eq 2) "(smt=$($rSmtCombo.Code), locked=$($rLockCombo.Code))"

# EB-06: With explicit CLEF_HUMAN_AUTHORIZED_BOOTSTRAP=1, builds runnable preliminary binary, emits warning, writes NO cache, taints dossier
$exeOk = Join-Path $tmpRoot "prelim_ok.exe"
$cacheDir = Join-Path $tmpRoot "cache_should_be_empty"
$dossierFile = Join-Path $tmpRoot "prelim_dossier.json"
$rOk = Run-Clef "compile `"$badFile`" --unsafe-emergency-bootstrap-skip-proofs --cache-dir `"$cacheDir`" --emit-dossier `"$dossierFile`" -o `"$exeOk`"" @{ CLEF_HUMAN_AUTHORIZED_BOOTSTRAP = "1" }
$exeRan = ""
if ($rOk.Code -eq 0 -and (Test-Path $exeOk)) {
    $exeRan = (& $exeOk | Out-String).Trim()
}
$cacheEmpty = (-not (Test-Path $cacheDir)) -or ((Get-ChildItem -LiteralPath $cacheDir -Recurse -File | Measure-Object).Count -eq 0)
$dossierTainted = (Test-Path $dossierFile) -and (([System.IO.File]::ReadAllText($dossierFile)) -match 'UNVERIFIED_EMERGENCY_BOOTSTRAP')
Assert-Case "EB06_HumanAuthorizedBuildsPrelimNoCacheTaintedDossier" ($rOk.Code -eq 0 -and $exeRan -eq "42" -and $rOk.Stderr -match 'UNVERIFIED' -and $cacheEmpty -and $dossierTainted) "(rc=$($rOk.Code), out='$exeRan', cacheEmpty=$cacheEmpty, dossierTainted=$dossierTainted)"

# EB-07: Emergency mode MUST STILL enforce type checking (e.g., type mismatch fails!)
$typeErrSrc = @"
module M
let bad () : int = "not_an_int"
[<EntryPoint>]
let main () : int = bad ()
"@
$typeErrFile = Join-Path $tmpRoot "type_err.clef"
$exeTypeErr = Join-Path $tmpRoot "type_err.exe"
[System.IO.File]::WriteAllText($typeErrFile, $typeErrSrc, (New-Object System.Text.UTF8Encoding($false)))
$rTypeErr = Run-Clef "compile `"$typeErrFile`" --unsafe-emergency-bootstrap-skip-proofs -o `"$exeTypeErr`"" @{ CLEF_HUMAN_AUTHORIZED_BOOTSTRAP = "1" }
Assert-Case "EB07_StillEnforcesTypeChecking" ($rTypeErr.Code -ne 0 -and -not (Test-Path $exeTypeErr)) "(rc=$($rTypeErr.Code))"

# EB-08: Dynamic `check` in emergency mode MUST NOT be unsafely elided (takes else branch when false at runtime!)
$dynCheckSrc = @"
module M
let probe (x: int) : int =
    check (x > 100) then 1 else 2
[<EntryPoint>]
let main () : int =
    Console.writeln (Format.int (probe 5))
    0
"@
$dynCheckFile = Join-Path $tmpRoot "dyn_check.clef"
$exeDyn = Join-Path $tmpRoot "dyn_check.exe"
[System.IO.File]::WriteAllText($dynCheckFile, $dynCheckSrc, (New-Object System.Text.UTF8Encoding($false)))
$rDyn = Run-Clef "compile `"$dynCheckFile`" --unsafe-emergency-bootstrap-skip-proofs -o `"$exeDyn`"" @{ CLEF_HUMAN_AUTHORIZED_BOOTSTRAP = "1" }
$dynOut = if ($rDyn.Code -eq 0 -and (Test-Path $exeDyn)) { (& $exeDyn | Out-String).Trim() } else { "" }
Assert-Case "EB08_DynamicCheckNotUnsafelyElided" ($rDyn.Code -eq 0 -and $dynOut -eq "2") "(rc=$($rDyn.Code), out='$dynOut')"

# EB-09: Composer/build.ps1 refuses -EmergencyPreliminaryBootstrap with -Install or -VerifyFixedPoint or without auth env
$buildText = [System.IO.File]::ReadAllText($BuildPs1)
$hasSwitch = $buildText -match 'EmergencyPreliminaryBootstrap'
$b1 = $false; $b2 = $false; $b3 = $false
if ($hasSwitch) {
    try { & pwsh -NoProfile -Command "`$env:CLEF_HUMAN_AUTHORIZED_BOOTSTRAP='1'; & '$BuildPs1' -EmergencyPreliminaryBootstrap -Install -ClefExe '$ClefExe'" 2>$null | Out-Null; $b1 = ($LASTEXITCODE -ne 0) } catch { $b1 = $true }
    try { & pwsh -NoProfile -Command "`$env:CLEF_HUMAN_AUTHORIZED_BOOTSTRAP='1'; & '$BuildPs1' -EmergencyPreliminaryBootstrap -VerifyFixedPoint -ClefExe '$ClefExe'" 2>$null | Out-Null; $b2 = ($LASTEXITCODE -ne 0) } catch { $b2 = $true }
    try { & pwsh -NoProfile -Command "Remove-Item Env:CLEF_HUMAN_AUTHORIZED_BOOTSTRAP -ErrorAction SilentlyContinue; & '$BuildPs1' -EmergencyPreliminaryBootstrap -ClefExe '$ClefExe'" 2>$null | Out-Null; $b3 = ($LASTEXITCODE -ne 0) } catch { $b3 = $true }
}
Assert-Case "EB09_BuildPs1GuardrailsEnforced" ($hasSwitch -and $b1 -and $b2 -and $b3) "(hasSwitch=$hasSwitch, refInstall=$b1, refFP=$b2, refNoEnv=$b3)"

Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "=== Emergency Bootstrap R2G: $passed passed, $failed failed ==="
if ($failed -gt 0) { exit 1 }
exit 0
