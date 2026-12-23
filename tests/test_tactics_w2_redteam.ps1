param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w2_rt_" + [guid]::NewGuid().ToString("N"))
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

# 1. SOUNDNESS TRAP: Two distinct `not (for i in ...)` with same binder `i` MUST NOT share Skolem witnesses!
Test-Rejected "RTW2_01_skolem_distinct_witnesses_no_collision" @"
module Rtw201
prove bad_sk_alias (x: int) (y: int) =
    require (not (for i in 0 .. 10 -> x <> i))
    require (not (for i in 0 .. 10 -> y <> i))
    ensure (x = y)
"@ "CCS8483"

# 2. Skolem shadowing outer variable `i` must preserve outer `i = 5`!
Test-Proved "RTW2_02_skolem_preserves_shadowed_outer_var" @"
module Rtw202
prove sk_shadow (a: int array) (i: int) =
    require (i = 5 && a.Length >= 10)
    require (not (for i in 0 .. 9 -> a.[i] >= 0))
    ensure (i = 5)
"@

# 3. Symbolic empty range `lo > hi` + `not (for i in lo..hi -> ...)` derives contradiction!
Test-Rejected "RTW2_03_skolem_symbolic_empty_range_contradiction" @"
module Rtw203
prove sk_sym_empty (a: int array) (lo: int) (hi: int) =
    require (lo > hi && a.Length >= 0)
    require (not (for i in lo .. hi -> a.[i] >= 0))
    ensure (false)
"@ "(?m)^error\[CLEF1002\]"

# 4. Existential goal on negative concrete witness range
Test-Proved "RTW2_04_exists_negative_concrete_witness" @"
module Rtw204
prove ex_neg =
    ensure (not (for i in -5 .. 5 -> i <> -3))
"@

# 5. The last two witnesses straddle the inclusive upper bound.
Test-Proved "RTW2_05_exists_huge_range" @"
module Rtw205
prove ex_huge =
    ensure (not (for i in 0 .. 100000 -> i <> 99999))
"@ 250
Test-Rejected "RTW2_05_exists_huge_range_fail_closed_fast" @"
module Rtw205Outside
prove ex_huge =
    ensure (not (for i in 0 .. 100000 -> i <> 100001))
"@ "(?m)^error\[CCS8482\]" 250

# 6. Array.exists on length-0 array derives contradiction!
Test-Rejected "RTW2_06_array_exists_empty_contradiction" @"
module Rtw206
prove arr_ex_empty (xs: int array) =
    require (xs.Length = 0 && Array.exists (fun x -> x > 0) xs)
    ensure (false)
"@ "(?m)^error\[CLEF1002\]"

# 7. Funext alpha-swapped parameter names (`fun x y -> x - y` == `fun y x -> y - x`)!
Test-Proved "RTW2_07_funext_alpha_swapped_params_ok" @"
module Rtw207
prove fe_swap =
    let _ = (fun (x: int) (y: int) -> x - y) |> Proof.equals (fun (y: int) (x: int) -> y - x)
    ensure (true)
"@

# 8. SOUNDNESS TRAP: Alpha-swapped anti-symmetric functions (`x - y` != `y - x` as positional args)!
Test-Rejected "RTW2_08_funext_alpha_swapped_antisym_rejected" @"
module Rtw208
prove bad_fe_swap =
    let _ = (fun (x: int) (y: int) -> x - y) |> Proof.equals (fun (y: int) (x: int) -> x - y)
    ensure (true)
"@ "CCS848[28]"

# 9. SOUNDNESS TRAP: Mutable-capturing closure MUST NOT pass funext!
Test-Rejected "RTW2_09_funext_mutable_capture_rejected" @"
module Rtw209
let badMutCapture () : int =
    let mutable m = 0
    prove ((fun (x: int) -> x + m) = (fun (y: int) -> y + m))
    m
"@ "(?m)^error\[CLEF4008\]"

# 10. SOUNDNESS TRAP: Outer `x = 0` MUST NOT leak into universal `Proof.equalsPointwise` lambda parameter `fun x -> ...`!
Test-Rejected "RTW2_10_funext_pointwise_outer_var_no_leak" @"
module Rtw210
let f (x: int) : int = x
let g (x: int) : int = 0
prove bad_leak (x: int) =
    require (x = 0)
    let _ = f |> Proof.equalsPointwise g (fun x ->
        prove (x = 0)
        f x |> Proof.equals (g x))
    ensure (true)
"@ "CCS848[238]"

# 11. `Proof.equalsPointwise` + downstream `List.map f xs = List.map g xs` congruence!
Test-Proved "RTW2_11_funext_pointwise_list_map_congruence" @"
module Rtw211
type IntList =
    | Nil
    | Cons of int * IntList
let f (x: int) : int = (x + 2) * (x + 2)
let g (x: int) : int = x * x + 4 * x + 4
prove expand2 (x: int) =
    ensure ((x + 2) * (x + 2) = x * x + 4 * x + 4)
prove fe_list_map (xs: IntList) =
    let _ = f |> Proof.equalsPointwise g (fun x ->
        prove (expand2 x)
        f x |> Proof.equals (g x))
    prove (List.map f xs = List.map g xs)
    ensure (true)
"@

# 12. Funext on polynomial-equivalent 1-shot closures without helper lemma
Test-Proved "RTW2_12_funext_implicit_poly_equiv" @"
module Rtw212
prove fe_poly =
    let _ = (fun (x: int) -> (x + 3) * (x - 3)) |> Proof.equals (fun (z: int) -> z * z - 9)
    ensure (true)
"@

# 13. Quadratic Sin #9 symmetry + Schur-complement shifted bivariate square `(x + y - 1)^2 >= 0`
Test-Proved "RTW2_13_quad_schur_and_sin9_symmetry" @"
module Rtw213
prove q_schur (x: int) (y: int) =
    ensure (((x + y - 1) * (x + y - 1) >= 0) &&
            (0 <= (y + x - 1) * (x + y - 1)) &&
            (2 * x + 2 * y <= x * x + 2 * x * y + y * y + 1) &&
            (x * x + 2 * x * y + y * y + 1 >= 2 * x + 2 * y))
"@

# 14. SOUNDNESS TRAP: `x*x + y*y > 0` without non-zero witness MUST be rejected (`x=0, y=0` fails)!
Test-Rejected "RTW2_14_quad_neg_strict_sos_without_nz" @"
module Rtw214
prove bad_strict_sos (x: int) (y: int) =
    ensure (x * x + y * y > 0)
"@ "CCS8483"

# 15. SOUNDNESS TRAP: Cubic `x*x*x + x*x + 1 >= 0` (degree 3) MUST fail closed (`CCS8483`)!
Test-Rejected "RTW2_15_quad_neg_cubic_degree3" @"
module Rtw215
prove bad_cubic (x: int) =
    ensure (x * x * x + x * x + 1 >= 0)
"@ "CCS8483"

# 16. SOUNDNESS TRAP: Indefinite bivariate `x*x - 3*x*y + y*y >= 0` (`disc = 5 > 0`) rejected!
Test-Rejected "RTW2_16_quad_neg_indefinite_bivariate" @"
module Rtw216
prove bad_bivar (x: int) (y: int) =
    ensure (x * x - 3 * x * y + y * y >= 0)
"@ "CCS8483"

# 17. SOUNDNESS TRAP: Negative leading quadratic `-x*x + 2*x - 1 >= 0` rejected!
Test-Rejected "RTW2_17_quad_neg_negative_leading_coeff" @"
module Rtw217
prove bad_neg_lead (x: int) =
    ensure (0 - x * x + 2 * x - 1 >= 0)
"@ "CCS8483"

# 18. ADVERSARIAL TIMEOUT BOMB: Large multivariate polynomial + huge existential cap -> fail-closed < 250ms!
Test-Rejected "RTW2_18_adversarial_poly_and_skolem_bomb_fast" @"
module Rtw218
prove poly_bomb (a: int) (b: int) (c: int) (d: int) (e: int) =
    ensure ((a + b + c + d + e) * (a + b + c + d + e) * (a + b + c) - a * b * c >= 0)
"@ "CCS8483" 250

# 19. SOUNDNESS TRAP: Impure array-mutating function MUST NOT pass funext!
Test-Rejected "RTW2_19_funext_impure_array_write_rejected" @"
module Rtw219
let mutF (a: int array) : int =
    require (a.Length > 0)
    a.[0] <- 1
    a.[0]
let mutG (a: int array) : int =
    require (a.Length > 0)
    a.[0] <- 1
    a.[0]
prove bad_impure_fe =
    let _ = mutF |> Proof.equals mutG
    ensure (true)
"@ "CCS8488"

# 20. Skolem unsatisfiable witness predicate in `Array.exists` derives contradiction!
Test-Rejected "RTW2_20_array_exists_unsat_pred_contradiction" @"
module Rtw220
prove bad_ex_pred (xs: int array) =
    require (Array.exists (fun x -> x < 0 && x > 0) xs)
    ensure (false)
"@ "(?m)^error\[CLEF1002\]"

# 21. Skolem witness out-of-range contradiction (`0 <= sk <= 5` and `sk = 10` => `false`)!
Test-Rejected "RTW2_21_skolem_witness_out_of_range_contradiction" @"
module Rtw221
prove sk_oor (n: int) =
    require (n = 10)
    require (not (for i in 0 .. 5 -> i <> n))
    ensure (false)
"@ "(?m)^error\[CLEF1002\]"

# 22. `Proof.equalsPointwise` on 2-argument functions + downstream congruence!
$pointwise = @"
module Rtw222
let f (x: int) (y: int) : int = (x + y) * (x + y)
let g (a: int) (b: int) : int = a * a + 2 * a * b + b * b
prove expandSumSq (x: int) (y: int) =
    ensure ((x + y) * (x + y) = x * x + 2 * x * y + y * y)
prove fe_2arg_pw =
    let _ = f |> Proof.equalsPointwise g (fun u v ->
        prove (expandSumSq u v)
        f u v |> Proof.equals (g u v))
    ensure (true)
"@
Test-Proved "RTW2_22_funext_pointwise_2arg" $pointwise
Test-Rejected "RTW2_22_direct_comparison" ($pointwise.Replace("    ensure (true)", "    prove (f = g)`n    ensure (true)")) "(?m)^error\[CLEF4008\]"

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 2 (T1-B) Red-Team Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
