param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w3_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Test-Proved([string]$Name, [string]$Code, [string]$OutRegex = "", [bool]$CheckNoFastMath = $false) {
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
    if ($OutRegex -ne "" -and $combined -notmatch $OutRegex) {
        $script:fail++
        $failures.Add("$Name :: output missing /$OutRegex/: $($combined.Trim())")
        Write-Host "[FAIL] $Name (missing output regex)" -ForegroundColor Red
        return
    }
    if ($CheckNoFastMath) {
        $mlir = Join-Path $tmpDir "$Name.mlir"
        $rm = Run-ClefTimed @("compile", $src, "--emit-ir", "-o", $mlir)
        if ($rm.ExitCode -ne 0 -or -not (Test-Path $mlir)) {
            $script:fail++
            $failures.Add("$Name :: --emit-ir failed: $($rm.Stderr.Trim())")
            Write-Host "[FAIL] $Name (emit-ir)" -ForegroundColor Red
            return
        }
        $mtxt = Get-Content -Path $mlir -Raw
        if ($mtxt -notmatch 'clef\.t4_no_fastmath\s*=\s*true') {
            $script:fail++
            $failures.Add("$Name :: MLIR missing clef.t4_no_fastmath = true")
            Write-Host "[FAIL] $Name (missing no_fastmath)" -ForegroundColor Red
            return
        }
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
        $failures.Add("$Name :: latency $($r.ElapsedMs)ms exceeded $($MaxMs)ms")
        Write-Host "[FAIL] $Name (slow: $($r.ElapsedMs)ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($r.ElapsedMs)ms)" -ForegroundColor Green
}

# =====================================================================
# Group 1: Bounded E-Graph `simp` (Automatic Proved-Lemma Rewriting)
# =====================================================================

# 1. Single-hop automatic rewrite (`inv (inv x) = x` -> `inv (inv (inv (inv y))) = y` without manual lemma call!)
Test-Proved "W3_01_simp_multi_hop_involution" @"
module W3_01
let inv (x: int) : int = 0 - x
prove invInv (x: int) =
    ensure (inv (inv x) = x)
prove fourInv (y: int) =
    ensure (inv (inv (inv (inv y))) = y)
"@

# 2. Chained 2-hop distinct rewrite rules (`wrap (flip b) = flip b` and `flip (flip b) = b` -> `wrap (flip (flip x)) = x`)
Test-Proved "W3_02_simp_chained_two_rules" @"
module W3_02
type Box =
    | B0
    | B1 of int
let wrap (b: Box) : Box =
    match b with
    | B0 -> B0
    | B1 v -> B1 v
let flip (b: Box) : Box =
    match b with
    | B0 -> B0
    | B1 v -> B1 (0 - v)
prove wrapFlip (b: Box) =
    ensure (wrap (flip b) = flip b)
    match b with
    | B0 -> prove (wrap (flip b) = flip b)
    | B1 v -> prove (wrap (flip b) = flip b)
prove flipFlip (b: Box) =
    ensure (flip (flip b) = b)
    match b with
    | B0 -> prove (flip (flip b) = b)
    | B1 v -> prove (flip (flip b) = b)
prove autoChain (x: Box) =
    ensure (wrap (flip (flip x)) = x)
"@

# 3. Inductive Peano `add x Zero = x` automatically applied twice (`add (add n Zero) Zero = n`)!
Test-Proved "W3_03_simp_inductive_add_zero_chain" @"
module W3_03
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
prove autoDoubleAddZero (m: Nat) =
    ensure (add (add m Zero) Zero = m)
"@

# 4. Reverse direction + congruence (`add n Zero = n` -> `double m = double (add m Zero)`)
Test-Proved "W3_04_simp_reverse_and_congruence" @"
module W3_04
type Nat =
    | Zero
    | Succ of Nat
let rec add (a: Nat) (b: Nat) : Nat =
    decreases a
    match a with
    | Zero -> b
    | Succ p -> Succ (add p b)
let rec double (a: Nat) : Nat =
    decreases a
    match a with
    | Zero -> Zero
    | Succ p -> Succ (Succ (double p))
prove rec addZero (n: Nat) =
    decreases n
    ensure (add n Zero = n)
    match n with
    | Zero -> prove (add Zero Zero = Zero)
    | Succ p ->
        prove (addZero p)
        prove (add (Succ p) Zero = Succ p)
prove congAuto (m: Nat) =
    ensure (double m = double (add m Zero))
"@

# 5. 2-argument rewrite chain (`add Zero n = n` + `add n Zero = n` -> `add Zero (add m Zero) = m`)
Test-Proved "W3_05_simp_two_rules_left_right_identity" @"
module W3_05
type Nat =
    | Zero
    | Succ of Nat
let rec add (a: Nat) (b: Nat) : Nat =
    decreases a
    match a with
    | Zero -> b
    | Succ p -> Succ (add p b)
prove addLeftZero (n: Nat) =
    ensure (add Zero n = n)
prove rec addRightZero (n: Nat) =
    decreases n
    ensure (add n Zero = n)
    match n with
    | Zero -> prove (add Zero Zero = Zero)
    | Succ p ->
        prove (addRightZero p)
        prove (add (Succ p) Zero = Succ p)
prove bothSides (m: Nat) =
    ensure (add Zero (add m Zero) = m)
"@

# 6. PhgTheoremStore cache hit on repeated `simp`-discharged equality query
Test-Proved "W3_06_simp_theorem_store_cache_hit" @"
module W3_06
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
prove q1 (m: Nat) =
    ensure (add (add m Zero) Zero = m)
prove q2 (m: Nat) =
    ensure (add (add m Zero) Zero = m)
"@ "cache:\s*[1-9]\d*\s+hits"

# 7. NEGATIVE BOMB: Non-terminating/expanding rewrite rule (`idNat n = idNat (idNat n)`) terminates fast at cap (< 250ms, CCS8483)
Test-Rejected "W3_07_simp_neg_expanding_rule_terminates_fast" @"
module W3_07
type Nat =
    | Zero
    | Succ of Nat
let rec idNat (n: Nat) : Nat =
    decreases n
    match n with
    | Zero -> Zero
    | Succ p -> Succ (idNat p)
prove rec expandRule (n: Nat) =
    decreases n
    ensure (idNat n = idNat (idNat n))
    match n with
    | Zero -> prove (idNat Zero = idNat (idNat Zero))
    | Succ p ->
        prove (expandRule p)
        prove (idNat (Succ p) = idNat (idNat (Succ p)))
prove badGoal (a: Nat) (b: Nat) =
    ensure (idNat a = b)
"@ "CCS8483" 250

# 8. NEGATIVE SOUNDNESS TRAP: Conditional lemma (`require (x > 10)`) MUST NOT fire unconditionally!
Test-Rejected "W3_08_simp_neg_conditional_lemma_not_fired" @"
module W3_08
let clampTag (x: int) : int =
    if x > 10 then 1 else 0
prove condRule (x: int) =
    require (x > 10)
    ensure (clampTag x = 1)
prove badUse (y: int) =
    ensure (clampTag y = 1)
"@ "CCS8483"

# 9. NEGATIVE SOUNDNESS TRAP: Unproved/false equality lemma MUST be rejected and NEVER used as rewrite!
Test-Rejected "W3_09_simp_neg_unproved_lemma_rejected" @"
module W3_09
type Nat =
    | Zero
    | Succ of Nat
let rec bump (n: Nat) : Nat =
    decreases n
    match n with
    | Zero -> Succ Zero
    | Succ p -> Succ (bump p)
prove bogusRule (n: Nat) =
    ensure (bump n = n)
prove tryUse (m: Nat) =
    ensure (bump m = m)
"@ "CCS848[23]"

# =====================================================================
# Group 2: Directed-Rounding IEEE-754 Error Envelopes (Gappa-Lite)
# =====================================================================

# 10. Non-dyadic decimal addition `0.1 + 0.2` bounded within `1e-15` + `clef.t4_no_fastmath = true`!
Test-Proved "W3_10_ieee754_decimal_add_envelope_and_nofastmath" @"
module W3_10
let checkDec () : float =
    prove (abs ((0.1 + 0.2) - 0.3) <= 1e-15)
    0.1 + 0.2
"@ "" $true

# 11. Dyadic affine expression over bounded `x in [0.0, 1.0]`
Test-Proved "W3_11_ieee754_dyadic_affine_x_envelope" @"
module W3_11
prove affineErr (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (abs ((0.5 * x + 0.25) - (0.25 + 0.5 * x)) <= 1e-15)
"@

# 12. Distributive float product error envelope over bounded `x in [0.0, 2.0]`
Test-Proved "W3_12_ieee754_distributive_mul_envelope" @"
module W3_12
prove mulErr (x: float) =
    require (0.0 <= x && x <= 2.0)
    ensure (abs ((0.5 * x + 0.5) * 0.5 - (0.25 * x + 0.25)) <= 1e-12)
"@

# 13. Exact dyadic binary64 addition has ZERO rounding error (`<= 0.0` PROVED!)
Test-Proved "W3_13_ieee754_exact_dyadic_zero_error" @"
module W3_13
prove exactDyadic =
    ensure (abs ((0.5 + 0.25) - 0.75) <= 0.0)
"@

# 14. `Proof.atMost` error budget combinator with float error envelope
Test-Proved "W3_14_ieee754_proof_atmost_error_budget" @"
module W3_14
prove budgetStep (x: float) =
    require (0.0 <= x && x <= 1.0)
    let _ = abs ((0.1 * x + 0.2 * x) - 0.3 * x) |> Proof.atMost 1e-12
    ensure (true)
"@

# 15. Sin #9 operator-order invariance (`1e-15 >= abs (...)` and flipped subtraction order)
Test-Proved "W3_15_ieee754_sin9_order_invariance" @"
module W3_15
prove symErr =
    ensure ((1e-15 >= abs ((0.1 + 0.2) - 0.3)) && (abs (0.3 - (0.1 + 0.2)) <= 1e-15))
"@

# 16. NEGATIVE SOUNDNESS TRAP: Non-dyadic `0.1 + 0.2` MUST NOT prove `<= 0.0` (`CCS8483`)!
Test-Rejected "W3_16_ieee754_neg_non_dyadic_zero_eps_rejected" @"
module W3_16
prove badZero =
    ensure (abs ((0.1 + 0.2) - 0.3) <= 0.0)
"@ "CCS8483"

# 17. NEGATIVE SOUNDNESS TRAP: Overly tight `1e-18` bound on `0.1 + 0.2 - 0.3` rejected (`CCS8483`)!
Test-Rejected "W3_17_ieee754_neg_too_tight_eps_rejected" @"
module W3_17
prove badTight =
    ensure (abs ((0.1 + 0.2) - 0.3) <= 1e-18)
"@ "CCS8483"

# 18. NEGATIVE SOUNDNESS TRAP: Unbounded float variable `x` fails closed (`CCS8483`, overflow/NaN risk)!
Test-Rejected "W3_18_ieee754_neg_unbounded_var_fail_closed" @"
module W3_18
prove badUnbounded (x: float) =
    ensure (abs ((0.1 * x + 0.2 * x) - 0.3 * x) <= 1e-12)
"@ "CCS8483"

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 3 (T1-C) R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
