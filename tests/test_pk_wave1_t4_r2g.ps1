param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_pk_w1_t4_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Parse-CacheHits([string]$Text) {
    if ($Text -match '\|\s*cache:\s*(\d+)\s*hits') {
        return [int]$matches[1]
    }
    return 0
}

function Test-PassZeroSat([string]$Name, [string]$Code, [int]$MinCacheHits = 0) {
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
    $hits = Parse-CacheHits $combined
    if ($hits -lt $MinCacheHits) {
        $script:fail++
        $failures.Add("$Name :: expected cache hits >= $MinCacheHits, got $hits ($($combined.Trim()))")
        Write-Host "[FAIL] $Name (cache hits=$hits < $MinCacheHits)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name (cache hits=$hits)" -ForegroundColor Green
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

# 1. Theorem cache HIT across unrelated relational edges (connected-component slicing!)
Test-PassZeroSat "t4_thm_cache_hit_across_unrelated_rel_edges" @'
let f1 (x: int) (y: int) (z: int) : int =
    require (x <= y && y <= z)
    prove (x <= z && x <= z + 1)
    x

let f2 (x: int) (y: int) (z: int) (u0: int) (u1: int) (u2: int) (u3: int) (u4: int) (u5: int) (u6: int) (u7: int) (u8: int) (u9: int) : int =
    require (
        x <= y && y <= z &&
        u0 <= u1 && u1 <= u2 && u2 <= u3 && u3 <= u4 && u4 <= u5 &&
        u5 <= u6 && u6 <= u7 && u7 <= u8 && u8 <= u9
    )
    prove (x <= z && x <= z + 1)
    x
'@ 1

# 2. Ex falso disconnected unsat (Review Focus #3a completeness)
Test-FailClosed "t4_ex_falso_disconnected_unsat" @'
let exFalsoRel (a: int) (b: int) (x: int) : int =
    require (a < b && b < a)
    prove (x + 1 > 0 && x + 2 > 0)
    x
'@ 'CLEF1002'
Test-PassZeroSat "t4_disconnected_unreachable_branch" @'
let exFalsoRel (a: int) (b: int) (x: int) : int =
    if a < b && b < a then
        prove (x + 1 > 0 && x + 2 > 0)
        x
    else x
'@

# 3. Negative (Review Focus #3a soundness): disconnected ex falso MUST NOT poison theorem cache for satisfiable caller!
Test-FailClosed "t4_neg_ex_falso_no_cache_poison" @'
let deadBranch (a: int) (b: int) (x: int) : int =
    require (a < b && b < a)
    prove (x + 1 > 0 && x + 2 > 0)
    x

let liveBranch (a: int) (b: int) (x: int) : int =
    require (a <= b)
    prove (x + 1 > 0 && x + 2 > 0)
    x
'@ 'CCS8483'

# 4. Negative: missing bridge edge MUST NOT get stale cache hit
Test-FailClosed "t4_neg_missing_edge_no_stale_hit" @'
let okChain (x: int) (y: int) (z: int) : int =
    require (x <= y && y <= z)
    prove (x <= z && x <= z + 1)
    x

let brokenChain (x: int) (y: int) (z: int) : int =
    require (x <= y)
    prove (x <= z && x <= z + 1)
    x
'@ 'CCS8483'

# 5. Negative: missing interval bound on bridge vertex MUST NOT get stale cache hit
Test-FailClosed "t4_neg_bridge_interval_no_stale_hit" @'
let okBridgeBound (x: int) (y: int) (z: int) : int =
    require (x <= y && y <= 5 && z >= 5)
    prove (x <= z && x <= z + 1)
    x

let badBridgeBound (x: int) (y: int) (z: int) : int =
    require (x <= y && z >= 5)
    prove (x <= z && x <= z + 1)
    x
'@ 'CCS8483'

Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
Write-Host "`nWave 1 Task 4 R2G Summary: $pass PASS, $fail FAIL" -ForegroundColor Cyan
if ($fail -gt 0) {
    foreach ($msg in $failures) { Write-Host "  - $msg" -ForegroundColor Red }
    exit 1
}
exit 0
