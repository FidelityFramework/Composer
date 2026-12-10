param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_pk_w2_t5_r2g_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Run-Proc([string]$Exe, [string[]]$ArgList) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(60000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
}

function Parse-Sat([string]$Text) {
    if ($Text -match '\|\s*sat:\s*(\d+)(?:\s*\(mask=(\d+)\))?') {
        $cnt = [int]$matches[1]
        $msk = if ($matches[2]) { [int]$matches[2] } else { 0 }
        return [pscustomobject]@{ Found = $true; Count = $cnt; Mask = $msk }
    }
    return [pscustomobject]@{ Found = $false; Count = -1; Mask = -1 }
}

function Test-PassZeroSat([string]$Name, [string]$Code) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis", "--no-cache")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected exit 0, got $($r.ExitCode): $($combined.Trim())")
        Write-Host "[FAIL] $Name (exit=$($r.ExitCode))" -ForegroundColor Red
        return
    }
    $sat = Parse-Sat $combined
    if (-not $sat.Found -or $sat.Count -ne 0 -or $sat.Mask -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected '| sat: 0', got cnt=$($sat.Count) mask=$($sat.Mask)")
        Write-Host "[FAIL] $Name (sat=$($sat.Count))" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name" -ForegroundColor Green
}

function Test-FailClosed([string]$Name, [string]$Code, [string]$DiagRegex) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        $script:fail++
        $failures.Add("$Name :: SOUNDNESS FAILURE: expected rejection ($DiagRegex), got exit 0")
        Write-Host "[FAIL] $Name (unsound pass)" -ForegroundColor Red
        return
    }
    if ($combined -notmatch $DiagRegex) {
        $script:fail++
        $failures.Add("$Name :: expected diagnostic $DiagRegex, got: $($combined.Trim())")
        Write-Host "[FAIL] $Name (wrong diag)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name" -ForegroundColor Green
}

# 1. Deep 10-level nested if/else joining shared bounds with zero slab overflow
Test-PassZeroSat "t5_deep_nested_if_join_preserves_common_bounds" @'
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let deepNested (b0: bool) (b1: bool) (b2: bool) (b3: bool) (b4: bool) (b5: bool) (b6: bool) (b7: bool) (b8: bool) (b9: bool) (a: int) (b: int) (k: int) : int =
    require (0 <= a && a <= b && b <= 100 && k <> 0 && f a = 7)
    let mutable acc = 0
    if b0 then
        if b1 then
            if b2 then
                if b3 then
                    if b4 then
                        if b5 then
                            if b6 then
                                if b7 then
                                    if b8 then
                                        if b9 then acc <- 10 else acc <- 9
                                    else acc <- 8
                                else acc <- 7
                            else acc <- 6
                        else acc <- 5
                    else acc <- 4
                else acc <- 3
            else acc <- 2
        else acc <- 1
    else acc <- 0
    prove (0 <= acc && acc <= 10 && a <= b && k <> 0 && f a = 7)
    acc
'@

# 2. 60 sequential branches stressing push/restore/pop cleanly with sat: 0
$branchLines = (1..60 | ForEach-Object { "    if x = $_ then acc <- acc + 1 else acc <- acc + 0" }) -join "`n"
Test-PassZeroSat "t5_trail_frame_stress_60_branches" @"
let f (z: int) : int = if z > 0 then z * z + 1 else 1 - z

let stress60 (x: int) (a: int) (b: int) : int =
    require (0 <= a && a <= b && b <= 1000 && f a = 9 && 2 * a + b <= 3000)
    let mutable acc = 0
$branchLines
    prove (0 <= a && a <= b && f a = 9 && 2 * a + b <= 3000)
    acc
"@

# 3a..3d. Negative: then-branch var, rel, lin, neq MUST NOT leak into else-branch
Test-FailClosed "t5_neg_no_then_to_else_leak_var" @'
let badVar (cond: bool) (x: int) : int =
    if cond then
        if x = 5 then 1 else 0
    else
        prove (x = 5)
        2
'@ 'CCS8483'

Test-FailClosed "t5_neg_no_then_to_else_leak_rel" @'
let badRel (cond: bool) (a: int) (b: int) : int =
    if cond then
        if a <= b then 1 else 0
    else
        prove (a <= b)
        2
'@ 'CCS8483'

Test-FailClosed "t5_neg_no_then_to_else_leak_lin" @'
let badLin (cond: bool) (u: int) (v: int) : int =
    if cond then
        if 2 * u + v <= 10 then 1 else 0
    else
        prove (2 * u + v <= 10)
        2
'@ 'CCS8483'

Test-FailClosed "t5_neg_no_then_to_else_leak_neq" @'
let badNeq (cond: bool) (k: int) : int =
    if cond then
        if k <> 0 then 1 else 0
    else
        prove (k <> 0)
        2
'@ 'CCS8483'

# 4. Speculative branch mutating fields rolls back cleanly without corrupting outer field facts
Test-PassZeroSat "t5_speculative_field_havoc_rollback_preserves_outer" @'
type RecF = { mutable f0: int; mutable f1: int; mutable f2: int; mutable f3: int }

let outerSafe (cond: bool) (r: RecF) : int =
    require (r.f0 = 10 && r.f1 = 20 && r.f2 = 30 && r.f3 = 40)
    if cond then
        r.f0 <- 99
        r.f1 <- 88
        r.f2 <- 77
        r.f3 <- 66
        1
    else
        prove (r.f0 = 10 && r.f1 = 20 && r.f2 = 30 && r.f3 = 40)
        2
'@

Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
Write-Host "`nWave 2 Task 5 R2G Summary: $pass PASS, $fail FAIL" -ForegroundColor Cyan
if ($fail -gt 0) {
    foreach ($msg in $failures) { Write-Host "  - $msg" -ForegroundColor Red }
    exit 1
}
exit 0
