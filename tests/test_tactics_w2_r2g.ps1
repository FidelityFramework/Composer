param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w2_r2g_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Run-Clef([string[]]$ArgList) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $ClefExe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(30000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $ClefExe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
}

function Test-Proved([string]$Name, [string]$Code, [string]$ExpectedOut = "") {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Clef @("compile", $src, "--check-only", "--analysis")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected exit 0, got $($r.ExitCode): $($combined.Trim())")
        Write-Host "[FAIL] $Name (exit=$($r.ExitCode))" -ForegroundColor Red
        return
    }
    if ($ExpectedOut -ne "") {
        $exe = Join-Path $tmpDir "$Name.exe"
        $rc = Run-Clef @("compile", $src, "-o", $exe)
        if ($rc.ExitCode -ne 0) {
            $script:fail++
            $failures.Add("$Name :: native compile failed: $($rc.Stderr.Trim())")
            Write-Host "[FAIL] $Name (native compile)" -ForegroundColor Red
            return
        }
        $rr = & $exe
        $got = ($rr -join "`n").Trim()
        if ($got -ne $ExpectedOut) {
            $script:fail++
            $failures.Add("$Name :: expected output '$ExpectedOut', got '$got'")
            Write-Host "[FAIL] $Name (runtime output)" -ForegroundColor Red
            return
        }
    }
    $script:pass++
    Write-Host "[PASS] $Name" -ForegroundColor Green
}

function Test-Rejected([string]$Name, [string]$Code, [string]$DiagRegex) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Clef @("compile", $src, "--check-only", "--analysis")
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
    $script:pass++
    Write-Host "[PASS] $Name" -ForegroundColor Green
}

# 1. Skolem: `not (for i in 0 .. n - 1 -> a.[i] >= 0)` implies `n > 0`
Test-Proved "W2_01_skolem_not_forall_implies_nonempty" @"
module W2_01
prove sk_nonempty (a: int array) (n: int) =
    require (a.Length >= n && n >= 0)
    require (not (for i in 0 .. n - 1 -> a.[i] >= 0))
    ensure (n > 0)
"@

# 2. Skolem: `not (for i in 0 .. n - 1 -> ...)` with `n = 0` derives contradiction!
Test-Rejected "W2_02_skolem_not_forall_empty_contradiction" @"
module W2_02
prove sk_empty_contra (a: int array) (n: int) =
    require (n = 0 && a.Length >= 0)
    require (not (for i in 0 .. n - 1 -> a.[i] >= 0))
    ensure (false)
"@ "(?m)^error\[CLEF1002\]"

# 3. Skolem witness bound propagates through negated inequality `not (x <> sk)` => `x = sk` => `0 <= x <= 10`
Test-Proved "W2_03_skolem_witness_bound_propagates" @"
module W2_03
prove sk_witness_val (x: int) =
    require (not (for i in 0 .. 10 -> x <> i))
    ensure (0 <= x && x <= 10)
"@

# 4. Collection Skolem: `not (for x in xs -> x >= 0)` implies `xs.Length > 0`
Test-Proved "W2_04_skolem_collection_not_forall_nonempty" @"
module W2_04
prove sk_coll (xs: int array) =
    require (not (for x in xs -> x >= 0))
    ensure (xs.Length > 0)
"@

# 5. Existential goal discharge via bounded concrete search (`hi - lo <= 64`)
Test-Proved "W2_05_exists_goal_concrete_witness" @"
module W2_05
prove ex_conc =
    ensure (not (for i in 0 .. 10 -> i <> 7))
"@

# 6. Existential goal discharge via in-scope symbolic witness `k`
Test-Proved "W2_06_exists_goal_in_scope_witness" @"
module W2_06
prove ex_sym (a: int array) (n: int) (k: int) =
    require (0 <= k && k <= n && n < a.Length && a.[k] < 0)
    ensure (not (for i in 0 .. n -> a.[i] >= 0))
"@

# 7. Array.exists / List.exists contract Skolemization + native execution
Test-Proved "W2_07_array_list_exists_skolem_and_native" @"
module W2_07
type IntList =
    | Nil
    | Cons of int * IntList
let checkExists (xs: int array) : int =
    require (Array.exists (fun x -> x < 0) xs)
    ensure fun r -> r > 0
    xs.Length
[<EntryPoint>]
let main (_argv: string array) : int =
    let a = [| 3; -2; 5 |]
    let b = [| 1; 2; 3 |]
    let xs = Cons (4, Cons (9, Cons (2, Nil)))
    let r1 = if Array.exists (fun x -> x < 0) a then 1 else 0
    let r2 = if Array.exists (fun x -> x < 0) b then 1 else 0
    let r3 = if List.exists (fun x -> x = 9) xs then 1 else 0
    let r4 = if List.exists (fun x -> x = 7) xs then 1 else 0
    Console.writeln (Format.int (r1 * 1000 + r2 * 100 + r3 * 10 + r4))
    0
"@ "1010"

# 8. Soundness law: `not (for i in 1 .. 0 -> false)` MUST be statically REFUTED (CCS8482)!
Test-Rejected "W2_08_skolem_empty_domain_refuted_ccs8482" @"
module W2_08
prove bad_empty =
    ensure (not (for i in 1 .. 0 -> false))
"@ "CCS8482"

# 9. Functional extensionality: implicit 1-shot `Proof.equals` on lambdas
Test-Proved "W2_09_funext_implicit_proof_equals_lambdas" @"
module W2_09
prove fe_lam =
    let _ = (fun (x: int) -> x + x) |> Proof.equals (fun (y: int) -> 2 * y)
    ensure (true)
"@

# 10. Named functions admit a proof step. Direct comparison violates set 0048.
Test-Proved "W2_10_funext_implicit_named_fns" @"
module W2_10
let f (x: int) : int = x + 1 + 1
let g (y: int) : int = y + 2
prove fe_named =
    let _ = f |> Proof.equals g
    ensure (true)
"@
Test-Rejected "W2_10_funext_direct_comparison" @"
module W2_10_direct
let f (x: int) : int = x + 1 + 1
let g (y: int) : int = y + 2
prove fe_named =
    let _ = f |> Proof.equals g
    prove (f = g)
    ensure (true)
"@ "(?m)^error\[CLEF4008\]"

# 11. Functional extensionality: 2-arg pure closures
Test-Proved "W2_11_funext_implicit_2arg_comm" @"
module W2_11
prove fe_2arg =
    let _ = (fun (x: int) (y: int) -> x + y) |> Proof.equals (fun (a: int) (b: int) -> b + a)
    ensure (true)
"@

# 12. Functional extensionality: explicit `Proof.equalsPointwise` + downstream `Array.map f xs = Array.map g xs` congruence!
Test-Proved "W2_12_funext_equalsPointwise_and_map_congruence" @"
module W2_12
let f (x: int) : int = (x + 1) * (x + 1)
let g (x: int) : int = x * x + 2 * x + 1
prove expandSq (x: int) =
    ensure ((x + 1) * (x + 1) = x * x + 2 * x + 1)
prove fe_pointwise (xs: int array) =
    let _ = f |> Proof.equalsPointwise g (fun x ->
        prove (expandSq x)
        f x |> Proof.equals (g x))
    prove (Array.map f xs = Array.map g xs)
    ensure (true)
"@

# 13. Negative trap: `Proof.equalsPointwise` called in runtime code rejected with CCS8485!
Test-Rejected "W2_13_funext_equalsPointwise_runtime_ccs8485" @"
module W2_13
let f (x: int) : int = x + 1
let g (x: int) : int = 1 + x
let bad () : int =
    let h = f |> Proof.equalsPointwise g (fun x -> f x |> Proof.equals (g x))
    h 5
"@ "CCS8485"

# 14. Negative trap: `Proof.equals` on different pure closures rejected!
Test-Rejected "W2_14_funext_neg_different_closures" @"
module W2_14
prove bad_fe =
    let _ = (fun (x: int) -> x + 1) |> Proof.equals (fun (x: int) -> x + 2)
    ensure (true)
"@ "CCS848[28]"

# 15. Negative trap: `Proof.equalsPointwise` missing pointwise equality proof rejected!
Test-Rejected "W2_15_funext_neg_missing_pointwise_eq" @"
module W2_15
let f (x: int) : int = x + 1
let g (x: int) : int = x + 2
prove bad_pw =
    let _ = f |> Proof.equalsPointwise g (fun x ->
        prove (x = x)
        0)
    ensure (true)
"@ "CCS848[28]"

# 16. Quadratic/SOS NIA: sum of squares (non-strict and strict)
Test-Proved "W2_16_quad_sos_sum_of_squares" @"
module W2_16
prove sos (x: int) (y: int) =
    ensure (x * x + y * y >= 0 && x * x + 2 * y * y + 1 > 0)
prove sos_nz (x: int) =
    require (x <> 0)
    ensure (x * x > 0)
"@

# 17. Quadratic/SOS NIA: univariate discriminant (`a*x^2 + b*x + c >= 0`, `> 0`, `<= 0`, `< 0`)
Test-Proved "W2_17_quad_univariate_discriminant" @"
module W2_17
prove quad1 (x: int) =
    ensure ((x * x + 2 * x + 2 > 0) &&
            (4 * x * x - 4 * x + 1 >= 0) &&
            (0 - x * x - 2 * x - 5 < 0) &&
            (0 <= 4 * x * x - 4 * x + 1))
"@

# 18. Quadratic/SOS NIA: bivariate factored square / AM-GM (`x^2 + y^2 >= 2*x*y`, both orders Sin #9)
Test-Proved "W2_18_quad_bivariate_am_gm" @"
module W2_18
prove amgm (x: int) (y: int) =
    ensure ((x * x + y * y >= 2 * x * y) &&
            (x * x - 2 * x * y + y * y >= 0) &&
            (2 * x * y <= x * x + y * y) &&
            (9 * x * x + 4 * y * y >= 12 * x * y))
"@

# 19. Negative trap: indefinite quadratic (`disc = 9 > 0`) MUST reject CCS8483!
Test-Rejected "W2_19_quad_neg_positive_disc_rejected" @"
module W2_19
prove bad_quad (x: int) =
    ensure (x * x - 5 * x + 4 >= 0)
"@ "CCS8483"

# 20. Negative trap: huge quadratic coefficients exceeding overflow guard fail closed (CCS8483)!
Test-Rejected "W2_20_quad_neg_overflow_coeff_fail_closed" @"
module W2_20
prove huge_quad (x: int) =
    ensure (100000000 * x * x - 300000000 * x + 100000000 >= 0)
"@ "CCS8483"

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 2 (T1-B) R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
