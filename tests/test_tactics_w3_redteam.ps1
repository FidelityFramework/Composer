param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w3_rt_" + [guid]::NewGuid().ToString("N"))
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

function Test-Proved([string]$Name, [string]$Code, [int]$MaxMs = 5000) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-ClefTimed @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected exit 0, got $($r.ExitCode): $($combined.Trim())")
        Write-Host "[FAIL] $Name (exit=$($r.ExitCode), $($r.ElapsedMs)ms)" -ForegroundColor Red
        return
    }
    if ($r.ElapsedMs -gt $MaxMs) {
        $script:fail++
        $failures.Add("$Name :: latency $($r.ElapsedMs)ms exceeded budget $($MaxMs)ms")
        Write-Host "[FAIL] $Name (slow: $($r.ElapsedMs)ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($r.ElapsedMs)ms)" -ForegroundColor Green
}

function Test-Rejected([string]$Name, [string]$Code, [string]$DiagRegex, [int]$MaxMs = 5000) {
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
    if ($r.ElapsedMs -gt $MaxMs) {
        $script:fail++
        $failures.Add("$Name :: latency $($r.ElapsedMs)ms exceeded budget $($MaxMs)ms")
        Write-Host "[FAIL] $Name (slow: $($r.ElapsedMs)ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($r.ElapsedMs)ms)" -ForegroundColor Green
}

# 1. ADVERSARIAL BOMB: Mutual cyclic expanding rules terminate fast (< 250ms, CCS8483)!
Test-Rejected "RTW3_01_bomb_cyclic_mutual_rewrites_fast" @"
module Rtw301
type Nat =
    | Zero
    | Succ of Nat
let rec f1 (n: Nat) : Nat =
    decreases n
    match n with
    | Zero -> Zero
    | Succ p -> Succ (f1 p)
let rec g1 (n: Nat) : Nat =
    decreases n
    match n with
    | Zero -> Zero
    | Succ p -> Succ (g1 p)
prove rec r1 (n: Nat) =
    decreases n
    ensure (f1 n = g1 (f1 n))
    match n with
    | Zero -> prove (f1 Zero = g1 (f1 Zero))
    | Succ p ->
        prove (r1 p)
        prove (f1 (Succ p) = g1 (f1 (Succ p)))
prove rec r2 (n: Nat) =
    decreases n
    ensure (g1 n = f1 (g1 n))
    match n with
    | Zero -> prove (g1 Zero = f1 (g1 Zero))
    | Succ p ->
        prove (r2 p)
        prove (g1 (Succ p) = f1 (g1 (Succ p)))
prove badCyclic (a: Nat) (b: Nat) =
    ensure (f1 a = b)
"@ "CCS8483" 250

# 2. More than 32 rules must preserve both the proof and a failing control.
$manyRules = "module Rtw302`ntype Nat =`n    | Zero`n    | Succ of Nat`n"
for ($k = 1; $k -le 34; $k++) {
    $manyRules += "let rec fn$k (n: Nat) : Nat =`n    decreases n`n    match n with`n    | Zero -> Zero`n    | Succ p -> Succ (fn$k p)`n"
    $manyRules += "prove rec rw$k (n: Nat) =`n    decreases n`n    ensure (fn$k n = n)`n    match n with`n    | Zero -> prove (fn$k Zero = Zero)`n    | Succ p ->`n        prove (rw$k p)`n        prove (fn$k (Succ p) = Succ p)`n"
}
$manyRules += "prove overflowRule (m: Nat) =`n    ensure (fn34 (fn34 m) = m)`n"
Test-Proved "RTW3_02_bomb_34_rules" $manyRules 500
Test-Rejected "RTW3_02_bomb_34_rules_cap_fail_closed" ($manyRules.Replace("fn34 (fn34 m) = m", "fn34 (fn34 m) = Zero")) "(?m)^error\[CCS8483\]" 500

# 3. SOUNDNESS TRAP: Non-linear pattern `diffSelf x x = 0` MUST NOT match `diffSelf a b` for distinct `a, b`!
Test-Rejected "RTW3_03_simp_nonlinear_pattern_distinct_rejected" @"
module Rtw303
type Nat =
    | Zero
    | Succ of Nat
let rec eqNat (a: Nat) (b: Nat) : int =
    decreases a
    match a with
    | Zero ->
        match b with
        | Zero -> 1
        | Succ _ -> 0
    | Succ p ->
        match b with
        | Zero -> 0
        | Succ q -> eqNat p q
prove rec eqRefl (n: Nat) =
    decreases n
    ensure (eqNat n n = 1)
    match n with
    | Zero -> prove (eqNat Zero Zero = 1)
    | Succ p ->
        prove (eqRefl p)
        prove (eqNat (Succ p) (Succ p) = 1)
prove badDistinct (a: Nat) (b: Nat) =
    ensure (eqNat a b = 1)
"@ "CCS8483"

# 4. Non-linear pattern `eqNat n n = 1` DOES match `eqNat (Succ m) (Succ m) = 1`!
Test-Proved "RTW3_04_simp_nonlinear_pattern_same_proves" @"
module Rtw304
type Nat =
    | Zero
    | Succ of Nat
let rec eqNat (a: Nat) (b: Nat) : int =
    decreases a
    match a with
    | Zero ->
        match b with
        | Zero -> 1
        | Succ _ -> 0
    | Succ p ->
        match b with
        | Zero -> 0
        | Succ q -> eqNat p q
prove rec eqRefl (n: Nat) =
    decreases n
    ensure (eqNat n n = 1)
    match n with
    | Zero -> prove (eqNat Zero Zero = 1)
    | Succ p ->
        prove (eqRefl p)
        prove (eqNat (Succ p) (Succ p) = 1)
prove okSame (m: Nat) =
    ensure (eqNat (Succ m) (Succ m) = 1)
"@

# 5. Constructor mismatch: `add n Zero = n` MUST NOT match `add m (Succ Zero)`!
Test-Rejected "RTW3_05_simp_ctor_mismatch_rejected" @"
module Rtw305
type Nat =
    | Zero
    | Succ of Nat
let rec add (a: Nat) (b: Nat) : Nat =
    decreases a
    match a with
    | Zero -> b
    | Succ p -> Succ (add p b)
prove rec addZero (n: Nat) =
    decreases n
    ensure (add n Zero = n)
    match n with
    | Zero -> prove (add Zero Zero = Zero)
    | Succ p ->
        prove (addZero p)
        prove (add (Succ p) Zero = Succ p)
prove badOne (m: Nat) =
    ensure (add m (Succ Zero) = m)
"@ "CCS848[23]"

# 6. 3-hop distinct rewrite chain (`f (g x) = g x`, `g (h x) = h x`, `h x = x` -> `f (g (h y)) = y`)!
Test-Proved "RTW3_06_simp_3hop_distinct_chain" @"
module Rtw306
type Nat =
    | Zero
    | Succ of Nat
let rec id1 (n: Nat) : Nat =
    decreases n
    match n with
    | Zero -> Zero
    | Succ p -> Succ (id1 p)
let rec id2 (n: Nat) : Nat =
    decreases n
    match n with
    | Zero -> Zero
    | Succ p -> Succ (id2 p)
let rec id3 (n: Nat) : Nat =
    decreases n
    match n with
    | Zero -> Zero
    | Succ p -> Succ (id3 p)
prove rec r1 (n: Nat) =
    decreases n
    ensure (id1 (id2 n) = id2 n)
    match n with
    | Zero -> prove (id1 (id2 Zero) = id2 Zero)
    | Succ p ->
        prove (r1 p)
        prove (id1 (id2 (Succ p)) = id2 (Succ p))
prove rec r2 (n: Nat) =
    decreases n
    ensure (id2 (id3 n) = id3 n)
    match n with
    | Zero -> prove (id2 (id3 Zero) = id3 Zero)
    | Succ p ->
        prove (r2 p)
        prove (id2 (id3 (Succ p)) = id3 (Succ p))
prove rec r3 (n: Nat) =
    decreases n
    ensure (id3 n = n)
    match n with
    | Zero -> prove (id3 Zero = Zero)
    | Succ p ->
        prove (r3 p)
        prove (id3 (Succ p) = Succ p)
prove threeHop (m: Nat) =
    ensure (id1 (id2 (id3 m)) = m)
"@

# 7. `Proof.equals` calculational step powered by `simp`!
Test-Proved "RTW3_07_simp_proof_equals_calculational" @"
module Rtw307
type Nat =
    | Zero
    | Succ of Nat
let rec add (a: Nat) (b: Nat) : Nat =
    decreases a
    match a with
    | Zero -> b
    | Succ p -> Succ (add p b)
prove rec addZero (n: Nat) =
    decreases n
    ensure (add n Zero = n)
    match n with
    | Zero -> prove (add Zero Zero = Zero)
    | Succ p ->
        prove (addZero p)
        prove (add (Succ p) Zero = Succ p)
prove calcStep (m: Nat) =
    let _ = add (add m Zero) Zero |> Proof.equals m
    ensure (true)
"@

# 8. SOUNDNESS TRAP: ULP scales with magnitude! At x in [1000.0, 2000.0], ½ ulp ~ 1.1e-13 > 1e-15 -> MUST REJECT!
Test-Rejected "RTW3_08_ieee754_large_scale_ulp_rejects_1e15" @"
module Rtw308
prove badLargeScale (x: float) =
    require (1000.0 <= x && x <= 2000.0)
    ensure (abs ((x + 0.1) - (0.1 + x)) <= 1e-15)
"@ "CCS8483"

# 9. Large scale [1000.0, 2000.0] within sound scaled ULP envelope `<= 1e-11` PROVES!
Test-Proved "RTW3_09_ieee754_large_scale_within_1e11_proves" @"
module Rtw309
prove okLargeScale (x: float) =
    require (1000.0 <= x && x <= 2000.0)
    ensure (abs ((x + 0.1) - (0.1 + x)) <= 1e-11)
"@

# 10. SOUNDNESS TRAP: Huge magnitude variable `x <= 1000000000.0` exceeds safe envelope -> fails closed (`CCS8483`)!
Test-Rejected "RTW3_10_ieee754_huge_magnitude_fail_closed" @"
module Rtw310
prove badHuge (x: float) =
    require (0.0 <= x && x <= 1000000000.0)
    ensure (abs ((x + 0.1) - (0.1 + x)) <= 1e-12)
"@ "CCS8483"

# 11. SOUNDNESS TRAP: Real non-zero gap (`0.5` vs `0.4`) MUST REJECT `<= 1e-12` (`CCS8483`)!
Test-Rejected "RTW3_11_ieee754_nonzero_real_gap_rejected" @"
module Rtw311
prove badGap (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (abs ((0.5 * x + 0.5) - (0.5 * x + 0.4)) <= 1e-12)
"@ "CCS8483"

# 12. SOUNDNESS TRAP: Division inside `abs(a - b) <= 1e-15` fails closed (`CCS8483`)!
Test-Rejected "RTW3_12_ieee754_div_fail_closed" @"
module Rtw312
prove badDiv (x: float) =
    require (1.0 <= x && x <= 2.0)
    ensure (abs ((1.0 / x) - (1.0 / x)) <= 1e-15)
"@ "CCS8483"

# 13. Exact dyadic subtraction `0.75 - 0.25 = 0.5` has ZERO rounding error (`<= 0.0` PROVES)!
Test-Proved "RTW3_13_ieee754_exact_dyadic_sub_zero_err" @"
module Rtw313
prove okDyadicSub =
    ensure (abs ((0.75 - 0.25) - 0.5) <= 0.0)
"@

# 14. SOUNDNESS TRAP: Strict `< 0.0` on exact zero error MUST REJECT (`0 < 0` is false)!
Test-Rejected "RTW3_14_ieee754_strict_lt_zero_rejected" @"
module Rtw314
prove badLtZero =
    ensure (abs ((0.5 + 0.25) - 0.75) < 0.0)
"@ "CCS848[23]"

# 15. SOUNDNESS TRAP: Negative epsilon `<= -1.0` MUST REJECT!
Test-Rejected "RTW3_15_ieee754_neg_epsilon_rejected" @"
module Rtw315
prove badNegEps =
    ensure (abs ((0.5 + 0.25) - 0.75) <= -1.0)
"@ "CCS848[23]"

# 16. Sin #9 strict `< 1e-15` and `1e-15 >` both orders PROVE!
Test-Proved "RTW3_16_ieee754_sin9_strict_lt_both_orders" @"
module Rtw316
prove okStrictSym =
    ensure ((abs ((0.1 + 0.2) - 0.3) < 1e-15) && (1e-15 > abs (0.3 - (0.1 + 0.2))))
"@

# 17. Signed 2-variable nested mul+add error envelope PROVES!
Test-Proved "RTW3_17_ieee754_signed_2var_mul_add_envelope" @"
module Rtw317
prove ok2Var (x: float) (y: float) =
    require (-1.0 <= x && x <= 1.0 && -1.0 <= y && y <= 1.0)
    ensure (abs (((0.5 * x + 0.25 * y) * 0.5) - (0.25 * x + 0.125 * y)) <= 1e-12)
"@

# 18. `Proof.atMost` negative trap: non-dyadic `0.1 + 0.2 - 0.3 |> Proof.atMost 0.0` MUST REJECT (`CCS8488`)!
Test-Rejected "RTW3_18_ieee754_proof_atmost_neg_zero_rejected" @"
module Rtw318
prove badBudget =
    let _ = abs ((0.1 + 0.2) - 0.3) |> Proof.atMost 0.0
    ensure (true)
"@ "CCS848[238]"

# 19. Very large scale [0.0, 500000.0] within scaled ULP envelope `<= 1e-9` PROVES (and `<= 1e-13` rejects)!
Test-Proved "RTW3_19_ieee754_500k_scale_within_1e9" @"
module Rtw319
prove ok500k (x: float) =
    require (0.0 <= x && x <= 500000.0)
    ensure (abs ((x + 0.1) - (0.1 + x)) <= 1e-9)
"@

# 20. SOUNDNESS TRAP: 500k scale rejects overly tight `<= 1e-13`!
Test-Rejected "RTW3_20_ieee754_500k_scale_rejects_1e13" @"
module Rtw320
prove bad500k (x: float) =
    require (0.0 <= x && x <= 500000.0)
    ensure (abs ((x + 0.1) - (0.1 + x)) <= 1e-13)
"@ "CCS8483"

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 3 (T1-C) Red-Team Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
