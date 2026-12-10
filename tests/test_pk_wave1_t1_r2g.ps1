param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_pk_w1_t1_r2g_" + [guid]::NewGuid().ToString("N"))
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

# 1. Tnum sub & mul optimal transfer functions
Test-PassZeroSat "t1_tnum_sub_mul_mask" @'
let f (a: int) (b: int) (x: int) : int =
    require (0 <= a && a <= 15 && 0 <= b && b <= 3 && 0 <= x && x <= 255)
    prove (((a * 4) &&& 3) = 0)
    prove ((((x &&& 240) - (a &&& 15)) &&& 0) = 0)
    prove ((((x &&& 240) - (b * 16)) &&& 15) = 0)
    prove (((a * b) &&& 63) <= 63)
    a + b
'@

# 2. Bidirectional tnum <-> interval reduced product (non-negative & self-masked)
Test-PassZeroSat "t1_tnum_interval_reduced_product" @'
let g (x: int) (y: int) : int =
    require ((x &&& 15) = x && 0 <= y && y <= 255 && (y &&& 1) = 1)
    prove (0 <= x && x <= 15)
    prove (15 >= x && x >= 0)
    prove (y >= 1 && 1 <= y)
    x + y
'@

# 3. Monotone fixpoint Houdini (>3 rounds: 4-hop interdependent scalar chain drops on round 4 while `m >= 0` is inductive!)
Test-PassZeroSat "t1_houdini_4hop_chain" @'
let h (n: int) : int =
    require (0 <= n && n <= 100)
    let mutable a = 0
    let mutable b = 0
    let mutable c = 0
    let mutable d = 0
    let mutable m = 0
    let mutable k = 0
    while k < n do
        d <- c + 1
        c <- b + 1
        b <- a + 1
        a <- a - 1
        m <- m + 1
        k <- k + 1
    prove (m >= 0 && k >= 0 && k <= n)
    m
'@

# 4. O(1) linear-equality extraction in Groebner-lite (multi-var lin equality)
Test-PassZeroSat "t1_groebner_lin_eq_hash" @'
let p (a: int) (b: int) (c: int) : int =
    require (a + b = c && 0 <= a && a <= 100 && 0 <= b && b <= 100)
    prove ((a + b) * (a + b) = c * c)
    c
'@

# 5. NEGATIVE (Review Focus #2): negative x with even LSB MUST NOT tighten to x >= 0
Test-FailClosed "t1_neg_tnum_signbit63_unsound_guard" @'
let bad1 (x: int) : int =
    require (x < 0 && (x &&& 1) = 0)
    prove (x >= 0)
    x
'@ 'CCS848[23]'

# 6. NEGATIVE (Review Focus #2): unknown-sign x with even LSB MUST NOT tighten to x >= 0
Test-FailClosed "t1_neg_tnum_unknown_sign_guard" @'
let bad2 (x: int) : int =
    require ((x &&& 1) = 0)
    prove (x >= 0)
    x
'@ 'CCS848[23]'

# 7. NEGATIVE: unknown-sign x with (x &&& 1) = 1 MUST NOT prove x >= 1 (x could be -1!)
Test-FailClosed "t1_neg_tnum_neg_odd_not_ge1" @'
let bad3 (x: int) : int =
    require ((x &&& 1) = 1)
    prove (x >= 1)
    x
'@ 'CCS848[23]'

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "`nSummary: $pass passed, $fail failed"
if ($fail -gt 0) {
    foreach ($m in $failures) { Write-Host "  - $m" -ForegroundColor Red }
    exit 1
}
exit 0
