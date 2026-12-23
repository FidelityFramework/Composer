param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w5_r2g_" + [guid]::NewGuid().ToString("N"))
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
    if ($r.ExitCode -ne 1 -or $combined -cnotmatch "(?m)^error\[(?:$DiagRegex)\]") {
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
# Group 1: Degree-Bounded Polynomial Ideal / Hypothesis Elimination (Groebner-Lite)
# =====================================================================

# 1. Single equality hypothesis substitution into quadratic polynomial: `x = y => x*x - y*y = 0` & `x = y + 1 => (x-y)^2 = 1`
Test-Proved "W5_01_groebner_eq_hyp_square_diff" @"
module W5_01
prove sqDiff (x: int) (y: int) =
    require (x = y)
    ensure (x * x - y * y = 0)
prove sqShift (x: int) (y: int) =
    require (x = y + 1)
    ensure (x * x - 2 * x * y + y * y = 1)
"@

# 2. Sum equality hypothesis `a + b = c` eliminated in binomial expansion `a^2 + 2ab + b^2 = c^2`
Test-Proved "W5_02_groebner_sum_hyp_binomial_sq" @"
module W5_02
prove sumSq (a: int) (b: int) (c: int) =
    require (a + b = c)
    ensure ((a + b) * (a + b) = c * c)
prove sumSqExp (a: int) (b: int) (c: int) =
    require (a + b = c)
    ensure (a * a + 2 * a * b + b * b = c * c)
"@

# 3. Multi-hypothesis chain: `x = a + 1 && y = a - 1 => x * y = a * a - 1`
Test-Proved "W5_03_groebner_multivar_hyp_chain" @"
module W5_03
prove diffOfSq (a: int) (x: int) (y: int) =
    require (x = a + 1 && y = a - 1)
    ensure (x * y = a * a - 1)
"@

# 4. Degree-3 polynomial ideal reduction: `a = b + 1 => a^3 - b^3 = 3b^2 + 3b + 1`
Test-Proved "W5_04_groebner_cubic_factor_mod_hyp" @"
module W5_04
prove cubeDiff (a: int) (b: int) =
    require (a = b + 1)
    ensure (a * a * a - b * b * b = 3 * b * b + 3 * b + 1)
"@

# 5. NEGATIVE SOUNDNESS TRAP: False polynomial `a + b = c => a^2 + b^2 = c^2` MUST reject!
Test-Rejected "W5_05_groebner_neg_false_poly_rejected" @"
module W5_05
prove badSq (a: int) (b: int) (c: int) =
    require (a + b = c)
    ensure (a * a + b * b = c * c)
"@ "CCS848[23]"

# =====================================================================
# Group 2: Word-Level Bitvector Carry/Shift/Mod/Parity Identities
# =====================================================================

# 6. Power-of-two shift/multiply equivalence (`x * 2 = x <<< 1`, `x * 8 = x <<< 3`, Sin #9 reversed)
Test-Proved "W5_06_bv_pow2_mul_shift_equiv" @"
module W5_06
prove pow2MulShift (x: int) =
    require (0 <= x && x <= 1000000)
    ensure (x * 2 = (x <<< 1) && x * 8 = (x <<< 3) && (x <<< 4) = 16 * x)
"@

# 7. Non-negative power-of-two mask/mod and shift/div equivalences (`x >= 0`)
Test-Proved "W5_07_bv_nonneg_mask_mod_and_div_shift" @"
module W5_07
prove maskMod (x: int) =
    require (x >= 0)
    ensure ((x &&& 7) = (x % 8) && (x &&& 255) = (x % 256) && (x >>> 3) = (x / 8))
"@

# 8. Additive & subtractive parity identities: `(a + b) &&& 1 = (a ^^^ b) &&& 1` and `(a - b) &&& 1 = (a ^^^ b) &&& 1`
Test-Proved "W5_08_bv_add_sub_parity_xor" @"
module W5_08
prove parityAddSub (a: int) (b: int) =
    ensure (((a + b) &&& 1) = ((a ^^^ b) &&& 1) && ((a - b) &&& 1) = ((a ^^^ b) &&& 1))
"@

# 9. Sub-mask projections & mask absorption: `(x &&& 255) &&& 15 = x &&& 15` and `(x ||| 7) &&& 7 = 7`
Test-Proved "W5_09_bv_submask_and_absorb_projections" @"
module W5_09
prove submask (x: int) =
    ensure ((((x &&& 255) &&& 15) = (x &&& 15)) && (((x ||| 7) &&& 7) = 7) && (((x &&& 15) &&& 255) = (x &&& 15)))
"@

# 10. NEGATIVE SOUNDNESS TRAP: Signed `x &&& 7 = x % 8` WITHOUT `x >= 0` is FALSE (x = -1: 7 <> -1)!
Test-Rejected "W5_10_bv_neg_signed_mod_mask_trap" @"
module W5_10
prove badMask (x: int) =
    ensure ((x &&& 7) = (x % 8))
"@ "CCS848[23]"

# =====================================================================
# Group 3: O(1) Transcendental Range & Monotonicity Transfer Rules
# =====================================================================

# 11. `sin` / `cos` O(1) global range bounds `[-1.0, 1.0]`
Test-Proved "W5_11_transcend_sin_cos_range_bounds" @"
module W5_11
prove trigBnd (x: float) =
    ensure (-1.0 <= sin x && sin x <= 1.0 && -1.0 <= cos x && cos x <= 1.0 && sin x + cos x <= 2.0)
"@

# 12. `exp` / `sqrt` / `log` / `sin` / `cos` range bounds & exact anchor identities
Test-Proved "W5_12_transcend_exp_sqrt_range_and_anchors" @"
module W5_12
prove anchors (x: float) =
    require (x >= 0.0)
    ensure (exp x > 0.0 && sqrt x >= 0.0 && exp 0.0 = 1.0 && log 1.0 = 0.0 && sqrt 0.0 = 0.0 && sqrt 1.0 = 1.0 && sin 0.0 = 0.0 && cos 0.0 = 1.0)
"@

# @spec-test: rule.sqrt.value@0083, rule.elementary.exponential-value@0104
# Distinct arguments can map to the same rounded value.
Test-Proved "W5_13_transcend_monotonicity_exp_sqrt_log" @"
module W5_13
prove monoLe (x: float) (y: float) =
    require (0.0 < x && x <= y)
    ensure (exp x <= exp y && sqrt x <= sqrt y && log x <= log y)
prove monoLt (x: float) (y: float) =
    require (0.0 < x && x < y)
    ensure (exp x <= exp y && sqrt x <= sqrt y && log x <= log y)
"@

foreach ($op in @("sqrt", "log", "exp")) {
    Test-Rejected "W5_13_strict_$op" @"
module W5_13_strict
prove strict (x: float) (y: float) =
    require (0.0 < x && x < y)
    ensure ($op x < $op y)
"@ "CCS8483"
}

# 14. Native compilation & execution of transcendental intrinsics (`sqrt 4.0 + exp 0.0 + cos 0.0 + sin 0.0 + log 1.0 = 4`)
$trSrc = Join-Path $tmpDir "W5_14_transcend_runtime_compile_and_exec.clef"
$trExe = Join-Path $tmpDir "W5_14_transcend_runtime_compile_and_exec.exe"
Set-Content -Path $trSrc -NoNewline -Value @"
module W5_14
[<EntryPoint>]
let main (_argv: string array) : int =
    let s = sqrt 4.0 + exp 0.0 + cos 0.0 + sin 0.0 + log 1.0
    if s >= 3.9 && s <= 4.1 then 4 else 1
"@
$rc14 = Run-ClefTimed @("compile", $trSrc, "-o", $trExe)
if ($rc14.ExitCode -ne 0) {
    $fail++
    $failures.Add("W5_14_transcend_runtime_compile_and_exec :: compile failed: $($rc14.Stdout) $($rc14.Stderr)")
    Write-Host "[FAIL] W5_14_transcend_runtime_compile_and_exec (compile exit=$($rc14.ExitCode))" -ForegroundColor Red
} else {
    $psi14 = New-Object System.Diagnostics.ProcessStartInfo
    $psi14.FileName = $trExe
    $psi14.UseShellExecute = $false
    $p14 = [System.Diagnostics.Process]::Start($psi14)
    [void]$p14.WaitForExit(10000)
    if ($p14.ExitCode -eq 4) {
        $pass++
        Write-Host "[PASS] W5_14_transcend_runtime_compile_and_exec (exit=4, $($rc14.ElapsedMs)ms)" -ForegroundColor Green
    } else {
        $fail++
        $failures.Add("W5_14_transcend_runtime_compile_and_exec :: expected exit 4, got $($p14.ExitCode)")
        Write-Host "[FAIL] W5_14_transcend_runtime_compile_and_exec (exit=$($p14.ExitCode))" -ForegroundColor Red
    }
}

# 15. NEGATIVE SOUNDNESS TRAPS: `sqrt x >= 0.0` without `x >= 0.0` AND `log x <= log y` without `0.0 < x` MUST fail closed!
Test-Rejected "W5_15a_transcend_neg_sqrt_missing_domain" @"
module W5_15a
prove badSqrt (x: float) =
    ensure (sqrt x >= 0.0)
"@ "CCS8483"

Test-Rejected "W5_15b_transcend_neg_log_missing_domain" @"
module W5_15b
prove badLog (x: float) (y: float) =
    require (x <= y)
    ensure (log x <= log y)
"@ "CCS8483"

# =====================================================================
# Group 4: Bounded Depth-2 Lemma Chaining (`auto`-lite)
# =====================================================================

# 16. 1-hop conditional lemma chaining (`f a` nested inside `f a + 1 >= 6`, no manual lemma call!)
Test-Proved "W5_16_auto_chain_1hop_conditional_lemma" @"
module W5_16
let f (x: int) : int = if x >= 10 then x - 5 else -1
prove step1 (x: int) =
    require (x >= 10)
    ensure (f x >= 5)
prove goal1 (a: int) =
    require (a >= 10)
    ensure (f a + 1 >= 6)
"@

# 17. 2-hop conditional lemma chaining (`l1: x > 0 => g x > 0` + `l2: y > 0 => h y >= 1` => `k > 0 => h (g k) >= 1`)
Test-Proved "W5_17_auto_chain_2hop_conditional_lemmas" @"
module W5_17
let g (x: int) : int = if x > 0 then x + 1 else 0
let h (y: int) : int = if y > 0 then y + 2 else -1
prove l1 (x: int) =
    require (x > 0)
    ensure (g x > 0)
prove l2 (y: int) =
    require (y > 0)
    ensure (h y >= 1)
prove goal2 (k: int) =
    require (k > 0)
    ensure (h (g k) >= 1)
"@

# 18. 2-hop chaining with opaque/complex helper bodies via conditional module lemmas
Test-Proved "W5_18_auto_chain_2hop_opaque_composition" @"
module W5_18
let f (x: int) : int = if x >= 0 then x + 2 else -5
let g (y: int) : int = if y >= 2 then y + 8 else -10
prove p1 (x: int) =
    require (x >= 0)
    ensure (f x >= 2)
prove p2 (y: int) =
    require (y >= 2)
    ensure (g y >= 10)
prove goal3 (n: int) =
    require (n >= 0)
    ensure (g (f n) >= 10)
"@

# 19. NEGATIVE SOUNDNESS TRAP: Unmet lemma premise (`a > 0` does NOT imply `a > 10`) MUST reject!
Test-Rejected "W5_19_auto_neg_unmet_premise_rejected" @"
module W5_19
let f (x: int) : int = if x > 10 then 1 else -1
prove l1 (x: int) =
    require (x > 10)
    ensure (f x > 0)
prove badGoal (a: int) =
    require (a > 0)
    ensure (f a > 0)
"@ "CCS8483"

# 20. POSITIVE UNCAP TEST: 3-hop chain now PROVES cleanly (Category 1 artificial CC_AUTO_MAX_DEPTH=2 cap removed; cycles still rejected in RTW5_15)!
Test-Proved "W5_20_auto_pos_depth3_chain_proved" @"
module W5_20
let f1 (x: int) : int = if x > 0 then x + 1 else -1
let f2 (x: int) : int = if x > 0 then x + 1 else -1
let f3 (x: int) : int = if x > 0 then x + 1 else -1
prove c1 (x: int) =
    require (x > 0)
    ensure (f1 x > 0)
prove c2 (x: int) =
    require (x > 0)
    ensure (f2 x > 0)
prove c3 (x: int) =
    require (x > 0)
    ensure (f3 x > 0)
prove depth3 (a: int) =
    require (a > 0)
    ensure (f3 (f2 (f1 a)) > 0)
"@ 250

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 5 (M11 Houston Critique) R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
