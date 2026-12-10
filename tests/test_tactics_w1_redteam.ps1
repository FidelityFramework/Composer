param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w1_rt_" + [guid]::NewGuid().ToString("N"))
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
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result; Ms = $sw.Elapsed.TotalMilliseconds }
}

function Test-Proved([string]$Name, [string]$Code, [double]$MaxMs = 2000.0) {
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
    if ($r.Ms -gt $MaxMs) {
        $script:fail++
        $failures.Add("$Name :: latency $([Math]::Round($r.Ms,1)) ms exceeded cap $MaxMs ms")
        Write-Host "[FAIL] $Name (slow: $([Math]::Round($r.Ms,1)) ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host ("[PASS] {0} ({1:F1} ms)" -f $Name, $r.Ms) -ForegroundColor Green
}

function Test-Rejected([string]$Name, [string]$Code, [string]$DiagRegex, [double]$MaxMs = 2000.0) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-ClefTimed @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        $script:fail++
        $failures.Add("$Name :: SOUNDNESS FAILURE: expected rejection ($DiagRegex), got exit 0")
        Write-Host "[FAIL] $Name (unsound pass)" -ForegroundColor Red
        return
    }
    if ($combined -notmatch $DiagRegex) {
        $script:fail++
        $failures.Add("$Name :: expected /$DiagRegex/, got: $($combined.Trim())")
        Write-Host "[FAIL] $Name (wrong diag)" -ForegroundColor Red
        return
    }
    if ($r.Ms -gt $MaxMs) {
        $script:fail++
        $failures.Add("$Name :: latency $([Math]::Round($r.Ms,1)) ms exceeded cap $MaxMs ms")
        Write-Host "[FAIL] $Name (slow: $([Math]::Round($r.Ms,1)) ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host ("[PASS] {0} ({1:F1} ms)" -f $Name, $r.Ms) -ForegroundColor Green
}

# Warm up binary/OS cache before latency-sensitive bomb assertions
$wSrc = Join-Path $tmpDir "warmup.clef"
Set-Content -Path $wSrc -NoNewline -Value "module Warm`nprove ok = ensure (1 = 1)`n"
$null = Run-ClefTimed @("compile", $wSrc, "--check-only")

# 1. Adversarial 20-var SAT bomb (> 16 atoms cap): MUST fail-closed (CCS8483) fast (< 50 ms solver time; total process < 250 ms)
Test-Rejected "RTW1_01_bomb_20var_sat_cap_fast" @"
module RTW1_01
prove bomb20 (p0: bool) (p1: bool) (p2: bool) (p3: bool) (p4: bool) (p5: bool) (p6: bool) (p7: bool) (p8: bool) (p9: bool)
             (q0: bool) (q1: bool) (q2: bool) (q3: bool) (q4: bool) (q5: bool) (q6: bool) (q7: bool) (q8: bool) (q9: bool) =
    ensure ((p0 || p1 || p2 || p3 || p4 || p5 || p6 || p7 || p8 || p9) ||
            (q0 || q1 || q2 || q3 || q4 || q5 || q6 || q7 || q8 || q9))
"@ "CCS8483" 250.0

# 2. Adversarial 16-var pigeonhole / XOR parity DPLL bomb: MUST hit 64-decision cap and fail closed fast!
Test-Rejected "RTW1_02_bomb_16var_dpll_decision_cap_fast" @"
module RTW1_02
prove bomb16 (p0: bool) (p1: bool) (p2: bool) (p3: bool) (p4: bool) (p5: bool) (p6: bool) (p7: bool)
             (q0: bool) (q1: bool) (q2: bool) (q3: bool) (q4: bool) (q5: bool) (q6: bool) (q7: bool) =
    ensure (((p0 <> q0) = (p1 <> q1)) && ((p2 <> q2) = (p3 <> q3)) &&
            ((p4 <> q4) = (p5 <> q5)) && ((p6 <> q6) = (p7 <> q7)) &&
            ((p0 || p2 || p4 || p6) <> (q1 || q3 || q5 || q7)))
"@ "CCS8483" 250.0

# 3. Sin #9 operator-order invariance on 64-bit bitwise: ALL permutations of operands & constants
Test-Proved "RTW1_03_sin9_bv64_operand_permutations" @"
module RTW1_03
prove bv_perm (a: int) (b: int) (c: int) =
    ensure ((((255 &&& a) ||| (65280 &&& a)) = (a &&& 65535)) &&
            (((a &&& 65535)) = ((a &&& 65280) ||| (255 &&& a))) &&
            ((c &&& (b ||| a)) = ((a &&& c) ||| (c &&& b))) &&
            ((b ^^^ (a ^^^ b)) = a))
"@

# 4. Sin #9 operator-order invariance on SAT comparisons (`a < b` vs `b > a` vs `not (a >= b)` vs `not (b <= a)`)
Test-Proved "RTW1_04_sin9_sat_comparison_all_8_orders" @"
module RTW1_04
prove cmp8 (a: int) (b: int) (p: bool) =
    ensure (((a < b) = (b > a)) &&
            ((a <= b) = (b >= a)) &&
            ((a < b) = (not (a >= b))) &&
            ((b > a) = (not (b <= a))) &&
            ((a = b) = (b = a)) &&
            ((a <> b) = (not (b = a))))
"@

# 5. Soundness trap: bitwise with constrained variable (`require (a = b); prove ((a &&& b) = (a ||| b))`) MUST NOT falsely refute!
Test-Proved "RTW1_05_bv64_constrained_vars_not_falsely_refuted" @"
module RTW1_05
prove bv_eq_vars (a: int) (b: int) =
    require (a = b)
    ensure ((a &&& b) = (a ||| b))
"@

# 6. Soundness trap: bitwise with 7 distinct leaves (> 6 cap) MUST fail closed (CCS8483), NEVER unsoundly prove false!
Test-Rejected "RTW1_06_bv64_gt6_leaves_fail_closed" @"
module RTW1_06
prove bv7_false (a: int) (b: int) (c: int) (d: int) (e: int) (f: int) (g: int) =
    ensure ((a ||| b ||| c ||| d ||| e ||| f ||| g) = (a &&& b &&& c &&& d &&& e &&& f &&& g))
"@ "CCS8483"

# 7. Soundness trap: shift (`<<<` / `>>>`) is NOT bit-lane independent -> MUST NOT falsely prove `(a <<< 1) = a`!
Test-Rejected "RTW1_07_bv64_shift_not_bitlane_trap" @"
module RTW1_07
prove bad_shift (a: int) =
    ensure (((a <<< 1) &&& 2) = (a &&& 2))
"@ "CCS8483"

# 8. Soundness trap: bitwise negative constant `~~~0 = -1` and sign-bit 63 (`-9223372036854775808` / `~~~9223372036854775807`)!
Test-Proved "RTW1_08_bv64_sign_bit_and_neg_consts" @"
module RTW1_08
prove bv_sign (x: int) =
    ensure (((x &&& (-1)) = x) &&
            ((x ||| (~~~x)) = (-1)) &&
            ((x &&& (~~~x)) = 0) &&
            (((x &&& 9223372036854775807) ||| (x &&& (~~~9223372036854775807))) = x))
"@

# 9. Soundness trap: unguarded modulo inside SAT boolean tautology MUST reject CCS8481!
Test-Rejected "RTW1_09_neg_sat_unguarded_mod_trap" @"
module RTW1_09
prove bad_mod (x: int) (d: int) =
    ensure (not (x % d = 0) || (x % d = 0))
"@ "CCS8481"

# 10. Soundness trap: unguarded division inside RAA implication MUST reject CCS8481!
Test-Rejected "RTW1_10_neg_raa_unguarded_div_trap" @"
module RTW1_10
prove bad_raa_div (x: int) (y: int) =
    require (x > 0)
    ensure (not (x / y > 0) || x > 0)
"@ "CCS8481"

# 11. RAA sound non-cycle: `a <= b + 2 && b <= c + 3 && c <= a - 5` has 0-weight cycle (SAT at a=0,b=-2,c=-5!) -> MUST NOT prove `false`!
Test-Rejected "RTW1_11_raa_zero_weight_cycle_is_sat_not_unsat" @"
module RTW1_11
prove zero_cycle_sat (a: int) (b: int) (c: int) =
    require (a <= b + 2 && b <= c + 3)
    ensure (not (c <= a - 5))
"@ "CCS8483"

# 12. RAA QF_LRA strict `<` cycle on floats: `a < b && b < c => not (c < a)` (0-weight strict cycle in `distStr`!)
Test-Proved "RTW1_12_raa_float_strict_cycle" @"
module RTW1_12
prove flt_cycle (a: float) (b: float) (c: float) =
    require (a < b && b < c)
    ensure (not (c < a))
"@

# 13. RAA QF_LRA non-strict `<=` on floats: `a <= b && b <= c && c <= a` IS satisfiable (`a=b=c`) -> MUST reject CCS8483!
Test-Rejected "RTW1_13_raa_float_nonstrict_cycle_is_sat" @"
module RTW1_13
prove flt_nonstrict_sat (a: float) (b: float) (c: float) =
    require (a <= b && b <= c)
    ensure (not (c <= a))
"@ "CCS8483"

# 14. RAA LIA integer-gap unsat vs satisfiable boundary (`2*x + y <= 10 && x + 2*y <= 10` allows `x + y = 6` -> `x + y <= 5` MUST FAIL!)
Test-Rejected "RTW1_14_raa_lia_tight_boundary_sat_reject" @"
module RTW1_14
prove lia_sat (x: int) (y: int) =
    require (2 * x + y <= 10 && x + 2 * y <= 10)
    ensure (x + y <= 5)
"@ "CCS8483"

# 15. RAA e-graph non-contradiction: `f x = 1 && f y = 1` does NOT imply `x = y` (non-injective function!) -> MUST reject CCS8483!
Test-Rejected "RTW1_15_raa_egraph_non_injective_fn_reject" @"
module RTW1_15
let f (z: int) : int = z * z
prove non_inj (x: int) (y: int) =
    require (f x = 1 && f y = 1)
    ensure (x = y)
"@ "CCS8483"

# 16. RAA `ccPoolPop` state isolation: RAA contradiction check on branch 1 MUST NOT leak negated assumptions into branch 2!
Test-Rejected "RTW1_16_raa_pool_isolation_no_leak" @"
module RTW1_16
let f (x: int) (y: int) : int =
    require (x >= 0)
    prove (x >= 0 || y > 0)
    prove (y > 0)
    x + y
"@ "CCS8483"

# 17. Bitwise `FE_DEF` expansion: immutable `let m = a ^^^ b` expanded inside `pkBitwiseBoolEquiv64`
Test-Proved "RTW1_17_bv64_let_def_expansion" @"
module RTW1_17
let f (a: int) (b: int) : int =
    let m = a ^^^ b
    let r = m ^^^ b
    prove (r = a)
    r
"@

# 18. DPLL 14-var tautology with `if/then/else` boolean muxes
Test-Proved "RTW1_18_dpll_14var_ite_tautology" @"
module RTW1_18
prove ite14 (c: bool) (a0: bool) (a1: bool) (a2: bool) (a3: bool) (a4: bool) (a5: bool) (a6: bool)
            (b0: bool) (b1: bool) (b2: bool) (b3: bool) (b4: bool) (b5: bool) =
    ensure ((if c then (a0 || not a0) && (a1 || not a1) && (a2 || not a2) && (a3 || not a3) && (a4 || not a4) && (a5 || not a5) && (a6 || not a6)
             else (b0 || not b0) && (b1 || not b1) && (b2 || not b2) && (b3 || not b3) && (b4 || not b4) && (b5 || not b5)))
"@

# 19. Round-2 soundness trap: non-zero offset alias `b = a + 1` MUST NOT collapse `b` to `a` in `pkBvCanonVarHash`!
Test-Rejected "RTW1_19_neg_bv64_nonzero_offset_alias_trap" @"
module RTW1_19
prove bad_off_alias (a: int) (b: int) =
    require (b = a + 1)
    ensure ((a &&& b) = (a ||| b))
"@ "CCS8483"

# 20. Round-2 soundness trap: mutable reassignment MUST NOT retain stale bitwise `FE_DEF`!
Test-Rejected "RTW1_20_neg_bv64_reassigned_mut_def_dropped" @"
module RTW1_20
let f (a: int) (b: int) (c: int) : int =
    let mutable m = a ^^^ b
    m <- c
    prove ((m ^^^ b) = a)
    m
"@ "CCS8483"

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 1 (T1-A) Red-Team Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
