param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w5_redteam_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Run-ClefTimed([string[]]$ArgList) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ClefExe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(15000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $ClefExe $($ArgList -join ' ')"
    }
    $sw.Stop()
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result; ElapsedMs = $sw.ElapsedMilliseconds }
}

function Test-Proved([string]$Name, [string]$Code, [int]$MaxMs = 250) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-ClefTimed @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected exit 0, got $($r.ExitCode): $($combined.Trim())")
        Write-Host "[FAIL] $Name (exit=$($r.ExitCode))" -ForegroundColor Red
        return
    }
    if ($r.ElapsedMs -gt $MaxMs) {
        $script:fail++
        $failures.Add("$Name :: exceeded latency cap ($($r.ElapsedMs)ms > ${MaxMs}ms)")
        Write-Host "[FAIL] $Name ($($r.ElapsedMs)ms > ${MaxMs}ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($r.ElapsedMs)ms)" -ForegroundColor Green
}

function Test-Rejected([string]$Name, [string]$Code, [string]$DiagRegex, [int]$MaxMs = 250) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-ClefTimed @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        $script:fail++
        $failures.Add("$Name :: SOUNDNESS FAILURE: expected rejection ($DiagRegex), got exit 0")
        Write-Host "[FAIL] $Name (SOUNDNESS: exited 0!)" -ForegroundColor Red
        return
    }
    if ($combined -notmatch $DiagRegex) {
        $script:fail++
        $failures.Add("$Name :: expected /$DiagRegex/, got: $($combined.Trim())")
        Write-Host "[FAIL] $Name (wrong diagnostic)" -ForegroundColor Red
        return
    }
    if ($r.ElapsedMs -gt $MaxMs) {
        $script:fail++
        $failures.Add("$Name :: exceeded latency cap ($($r.ElapsedMs)ms > ${MaxMs}ms)")
        Write-Host "[FAIL] $Name ($($r.ElapsedMs)ms > ${MaxMs}ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($r.ElapsedMs)ms)" -ForegroundColor Green
}

# =====================================================================
# Wave 5 Red-Team: Groebner-Lite, BV Word, Transcendentals, Auto-Lite
# =====================================================================

# 1. Sin #9 confluence under arbitrary variable renaming (different hash orderings!)
Test-Proved "RTW5_01_groebner_sin9_var_renaming_confluent" @"
module RTW5_01
prove ren1 (alpha: int) (beta: int) (gamma: int) =
    require (alpha + beta = gamma)
    ensure (alpha * alpha + 2 * alpha * beta + beta * beta = gamma * gamma)
prove ren2 (zzz: int) (aaa: int) (mmm: int) =
    require (mmm = zzz + aaa)
    ensure (zzz * zzz + 2 * aaa * zzz + aaa * aaa = mmm * mmm)
prove dblUnit (x: int) (y: int) =
    require (2 * x = y)
    ensure (4 * x * x = y * y)
"@

# 2. 3-equation Buchberger S-polynomial inter-reduction chain!
Test-Proved "RTW5_02_groebner_3_eq_chain_elimination" @"
module RTW5_02
prove chain3 (a: int) (x: int) (y: int) (z: int) =
    require (x = a + 1 && y = a - 1 && z = x + y)
    ensure (z * z = 4 * a * a)
"@

# 3. Non-unit linear equality (`2*x = 3*y`) fails closed cleanly (`CCS8483`)!
Test-Rejected "RTW5_03_groebner_neg_non_unit_coeff_fail_closed" @"
module RTW5_03
prove nonUnit (x: int) (y: int) =
    require (2 * x = 3 * y)
    ensure (4 * x * x = 9 * y * y)
"@ "CCS8483"

# 4. False degree-4 polynomial fails closed cleanly (never unsoundly proved!)
Test-Rejected "RTW5_04_groebner_neg_false_deg4_rejected" @"
module RTW5_04
prove badDeg4 (x: int) (y: int) =
    require (x = y + 1)
    ensure (x * x * x * x = (y + 1) * (y + 1) * (y + 1) * (y + 1) + 1)
"@ "CCS848[23]"

# 5. 10-equation cyclic chain bomb hits cap and terminates < 250ms!
Test-Rejected "RTW5_05_groebner_cyclic_10eq_bomb_fast" @"
module RTW5_05
prove bomb10 (a: int) (b: int) (c: int) (d: int) (e: int) (f: int) (g: int) (h: int) =
    require (a = b + 1 && b = c + 1 && c = d + 1 && d = e + 1 && e = f + 1 && f = g + 1 && g = h + 1)
    ensure (a * a + b * b + c * c = h * h + 999)
"@ "CCS848[23]" 250

# 6. NEGATIVE BV TRAP: Unbounded `x * 4 = (x <<< 2)` without overflow guard MUST reject (`CCS8483`)!
Test-Rejected "RTW5_06_bv_neg_shift_mul_overflow_unbounded_rejected" @"
module RTW5_06
prove badShl (x: int) =
    ensure (x * 4 = (x <<< 2))
"@ "CCS8483"

# 7. NEGATIVE BV TRAP: Signed `(x >>> 1) = (x / 2)` without `x >= 0` is FALSE for `x = -1`!
Test-Rejected "RTW5_07_bv_neg_signed_shr_div_trap" @"
module RTW5_07
prove badShr (x: int) =
    ensure ((x >>> 1) = (x / 2))
"@ "CCS848[23]"

# 8. NEGATIVE BV TRAP: Non-power-of-two mask `(x &&& 5) = (x % 6)` is FALSE!
Test-Rejected "RTW5_08_bv_neg_non_pow2_mask_mod_trap" @"
module RTW5_08
prove badNonPow2 (x: int) =
    require (x >= 0)
    ensure ((x &&& 5) = (x % 6))
"@ "CCS848[23]"

# 9. Positive GF(2) 3-var parity, mod-2 duplicate cancellation, and Sin #9 reversed mask `(1 &&& _)`!
Test-Proved "RTW5_09_bv_pos_3var_gf2_parity_and_cancel" @"
module RTW5_09
prove gf2Ext (a: int) (b: int) (c: int) =
    ensure ((((a + b + c) &&& 1) = ((a ^^^ b ^^^ c) &&& 1)) && (((a + a + b) &&& 1) = (b &&& 1)) && ((1 &&& (a - b)) = ((b ^^^ a) &&& 1)))
"@

# 10. NEGATIVE TRANSCENDENTAL TRAP: False tight bound `sin x <= 0.5` MUST reject!
Test-Rejected "RTW5_10_transcend_neg_sin_false_tight_bound" @"
module RTW5_10
prove badSin (x: float) =
    ensure (sin x <= 0.5)
"@ "CCS8483"

# 11. NEGATIVE TRANSCENDENTAL TRAP: `sin` is NOT monotone (`x <= y` does NOT imply `sin x <= sin y`)!
Test-Rejected "RTW5_11_transcend_neg_sin_not_monotone" @"
module RTW5_11
prove badSinMono (x: float) (y: float) =
    require (x <= y)
    ensure (sin x <= sin y)
"@ "CCS8483"

# 12. NEGATIVE TRANSCENDENTAL TRAP: `0.0 <= x` allows `x = 0.0` (outside `log` domain `(0, +inf)`) -> MUST reject!
Test-Rejected "RTW5_12_transcend_neg_log_zero_domain_trap" @"
module RTW5_12
prove badLogZero (x: float) (y: float) =
    require (0.0 <= x && x <= y)
    ensure (log x <= log y)
"@ "CCS8483"

# 13. NEGATIVE TRANSCENDENTAL TRAP: `sqrt` monotonicity without `x >= 0.0` MUST reject!
Test-Rejected "RTW5_13_transcend_neg_sqrt_negative_monotone_trap" @"
module RTW5_13
prove badSqrtMono (x: float) (y: float) =
    require (x <= y)
    ensure (sqrt x <= sqrt y)
"@ "CCS8483"

# 14. Positive transcendental composed anchor + unit-box bounds (`exp x >= 1.0`, `sqrt x <= 1.0`, `log (exp 0.0) = 0.0`)!
Test-Proved "RTW5_14_transcend_pos_exp_ge1_and_sqrt_unit_box" @"
module RTW5_14
prove trComp (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (exp x >= 1.0 && 0.0 <= sqrt x && sqrt x <= 1.0 && log (exp 0.0) = 0.0)
"@

# 15. NEGATIVE AUTO-LITE BOMB: Cyclic mutual lemmas hit depth-2/step-16 cap and fail closed < 250ms!
Test-Rejected "RTW5_15_auto_neg_cyclic_mutual_lemmas_bomb_fast" @"
module RTW5_15
let f (x: int) : int = if x > 0 then x else -1
let g (x: int) : int = if x > 0 then x else -1
prove cyc1 (x: int) =
    require (g x > 0)
    ensure (f x > 0)
prove cyc2 (x: int) =
    require (f x > 0)
    ensure (g x > 0)
prove unprovable (a: int) =
    ensure (f a > 0)
"@ "CCS8483" 250

# 16. NEGATIVE AUTO-LITE SOUNDNESS TRAP: Unproved (false) lemma MUST NEVER be indexed to prove downstream theorems!
Test-Rejected "RTW5_16_auto_neg_unproved_lemma_never_indexed" @"
module RTW5_16
let f (x: int) : int = -99
prove fakeLemma (x: int) =
    require (x >= 0)
    ensure (f x >= 100)
prove downstream (a: int) =
    require (a >= 0)
    ensure (f a >= 100)
"@ "CCS848[23]"

# 17. Positive Sin #9 reversed lemma orientation (`ensure (5 <= f x)` discharges `f a >= 5` AND `5 <= f a`)!
Test-Proved "RTW5_17_auto_pos_sin9_reversed_lemma_ensure" @"
module RTW5_17
let f (x: int) : int = if x >= 10 then x - 5 else -1
prove revStep (x: int) =
    require (x >= 10)
    ensure (5 <= f x)
prove useRev (a: int) =
    require (a >= 10)
    ensure (f a + 1 >= 6 && 6 <= f a + 1)
"@

# 18. Positive relational lemma chaining (`f x >= x` => `n >= 10 => f n >= 10`)!
Test-Proved "RTW5_18_auto_pos_relational_lemma_chain" @"
module RTW5_18
let f (x: int) : int = if x >= 0 then x + 1 else -1
prove relStep (x: int) =
    require (x >= 0)
    ensure (f x >= x)
prove useRel (n: int) =
    require (n >= 10)
    ensure (f n >= 10)
"@

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 5 (M11) Red-Team Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
