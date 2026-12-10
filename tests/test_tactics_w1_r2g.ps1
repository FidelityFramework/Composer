param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w1_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Test-Proved([string]$Name, [string]$Code) {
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

# 1. Peirce's Law via 64-bit truth-table SAT
Test-Proved "W1_01_sat64_peirce_law" @"
module W1_01
prove peirce (p: bool) (q: bool) =
    ensure (not (not (not p || q) || p) || p)
"@

# 2. 6-variable boolean distributivity & symmetry (both operand orders, Sin #9)
Test-Proved "W1_02_sat64_distributivity_6vars" @"
module W1_02
prove dist6 (a: bool) (b: bool) (c: bool) (d: bool) (e: bool) (f: bool) =
    ensure ((((a || b) && c) = ((a && c) || (b && c))) &&
            (((c && b) || (c && a)) = (c && (b || a))) &&
            (not ((not d || e) && (not e || f) && d) || f))
"@

# 3. De Morgan + Boolean Equivalence + Transitivity
Test-Proved "W1_03_sat64_demorgan_syllogism" @"
module W1_03
prove demorgan_syl (a: bool) (b: bool) (c: bool) (d: bool) =
    ensure ((not (a && b) = (not a || not b)) &&
            (not (a || b) = (not a && not b)) &&
            (not ((not a || b) && (not b || c) && (not c || d) && a) || d))
"@

# 4. Theory-implied atom & pair filtering in 64-bit truth table
Test-Proved "W1_04_sat64_theory_atom_filtering" @"
module W1_04
prove theory_filter (x: int) (p: bool) =
    ensure ((not (x < 0) || not (x > 5)) &&
            ((not (x < 0 && p) || not (x > 5 && p))))
"@

# 5. Sin #9 symmetric comparison canonicalization in SAT atoms
Test-Proved "W1_05_sat64_sin9_comparison_equiv" @"
module W1_05
prove cmp_sym (a: int) (b: int) (p: bool) =
    ensure (not ((not (a <= b) || p) && (not (b >= a) || not p)) || (a > b))
"@

# 6. Propositional contradiction statically REFUTED (CCS8482)
Test-Rejected "W1_06_sat64_unsat_refuted" @"
module W1_06
prove unsat_prop (p: bool) (q: bool) =
    ensure ((p || q) && (not p || q) && (p || not q) && (not p || not q))
"@ "CCS8482"

# 7. 10-variable CNF implication chain via capped SoA DPLL (> 6 vars)
Test-Proved "W1_07_dpll_10var_cnf_tautology" @"
module W1_07
prove chain10 (p0: bool) (p1: bool) (p2: bool) (p3: bool) (p4: bool) (p5: bool) (p6: bool) (p7: bool) (p8: bool) (p9: bool) =
    ensure (not ((not p0 || p1) && (not p1 || p2) && (not p2 || p3) && (not p3 || p4) &&
                 (not p4 || p5) && (not p5 || p6) && (not p6 || p7) && (not p7 || p8) &&
                 (not p8 || p9) && p0) || p9)
"@

# 8. 10-variable unsatisfiable CNF refuted (CCS8482) via DPLL
Test-Rejected "W1_08_dpll_10var_unsat_refuted" @"
module W1_08
prove unsat10 (p0: bool) (p1: bool) (p2: bool) (p3: bool) (p4: bool) (p5: bool) (p6: bool) (p7: bool) (p8: bool) (p9: bool) =
    ensure (p0 && (not p0 || p1) && (not p1 || p2) && (not p2 || p3) && (not p3 || p4) &&
            (not p4 || p5) && (not p5 || p6) && (not p6 || p7) && (not p7 || p8) &&
            (not p8 || p9) && not p9)
"@ "CCS8482"

# 9. Exact 64-bit symbolic bitwise De Morgan
Test-Proved "W1_09_bv64_demorgan" @"
module W1_09
prove bv_demorgan (a: int) (b: int) =
    ensure ((~~~(a &&& b) = ((~~~a) ||| (~~~b))) &&
            (~~~(a ||| b) = ((~~~a) &&& (~~~b))))
"@

# 10. Exact 64-bit symbolic bitwise distributivity + operand symmetry (Sin #9)
Test-Proved "W1_10_bv64_distributivity_and_comm" @"
module W1_10
prove bv_dist (a: int) (b: int) (c: int) =
    ensure ((((a ||| b) &&& c) = ((a &&& c) ||| (b &&& c))) &&
            (((c &&& a) ||| (c &&& b)) = (c &&& (b ||| a))))
"@

# 11. XOR cancellation & associative swap identities
Test-Proved "W1_11_bv64_xor_cancellation_and_swap" @"
module W1_11
prove bv_xor (a: int) (b: int) (c: int) =
    ensure ((((a ^^^ b) ^^^ b) = a) &&
            (((a ^^^ b) ^^^ (a ^^^ c)) = (b ^^^ c)))
"@

# 12. Split-byte constant mask recombination (constant equivalence classes)
Test-Proved "W1_12_bv64_split_byte_mask_recombine" @"
module W1_12
prove bv_masks (x: int) (y: int) =
    ensure ((((x &&& 255) ||| (x &&& 65280)) = (x &&& 65535)) &&
            ((((x &&& 15) ||| (y &&& 240)) &&& 255) = ((x &&& 15) ||| (y &&& 240))))
"@

# 13. 6-var majority + mux bitwise identities
Test-Proved "W1_13_bv64_6var_majority_and_mux" @"
module W1_13
prove bv_maj_mux (a: int) (b: int) (c: int) (m: int) (x: int) (y: int) =
    ensure ((((a &&& b) ||| (b &&& c) ||| (c &&& a)) = ((a ||| b) &&& (b ||| c) &&& (c ||| a))) &&
            ((((m &&& x) ||| ((~~~m) &&& y)) ^^^ ((m &&& x) ||| ((~~~m) &&& y))) = 0))
"@

# 14. Bitwise constant contradiction refuted (CCS8482) & non-equal proved
Test-Rejected "W1_14a_bv64_const_contradiction_refuted" @"
module W1_14a
prove bv_false (a: int) =
    ensure ((a ^^^ a) = 1)
"@ "CCS8482"

Test-Proved "W1_14b_bv64_const_neq_proved" @"
module W1_14b
prove bv_neq (a: int) =
    ensure ((a &&& 0) <> 1 && (a ||| (-1)) <> 0)
"@

# 15. RAA discharging trichotomy and linear implication
Test-Proved "W1_15_raa_trichotomy_and_linear" @"
module W1_15
prove raa_lin (a: int) (b: int) (x: int) (y: int) =
    ensure ((a <= b || b < a) &&
            (not (x + y >= 10 && x <= 3) || y >= 7))
"@

# 16. RAA discharging Octagon negative cycle (`a < b && b < c => not (c < a)` and weighted cycle)
Test-Proved "W1_16_raa_octagon_triangle_cycle" @"
module W1_16
prove raa_oct (a: int) (b: int) (c: int) =
    require (a < b && b < c)
    ensure (not (c < a))
prove raa_oct_weighted (a: int) (b: int) (c: int) =
    require (a <= b + 2 && b <= c + 3)
    ensure (not (c <= a - 6))
"@

# 17. RAA discharging multi-variable LIA system unsatisfiability
Test-Proved "W1_17_raa_lia_system_unsat" @"
module W1_17
prove raa_lia (x: int) (y: int) =
    require (2 * x + y <= 10 && x + 2 * y <= 10)
    ensure (x + y <= 6)
"@

# 18. RAA discharging e-graph congruence contradiction (`f x = 1 && f y = 2 => x <> y`)
Test-Proved "W1_18_raa_egraph_contradiction" @"
module W1_18
let f (z: int) : int = z * z + 1
prove raa_eg (x: int) (y: int) =
    require (f x = 1 && f y = 2)
    ensure (x <> y)
"@

# 19. Negative trap: non-tautology rejected (CCS8483)
Test-Rejected "W1_19_neg_sat_non_tautology" @"
module W1_19
prove bad_taut (p: bool) (q: bool) (r: bool) =
    ensure ((p || q) || (not p && not r))
"@ "CCS8483"

# 20. Negative trap: carry-coupled `+` excluded from bit-lane solver (CCS8483)
Test-Rejected "W1_20_neg_bv64_carry_coupled_plus_trap" @"
module W1_20
prove bad_carry (a: int) (b: int) =
    ensure (((a + b) &&& 1) = ((a &&& 1) ||| (b &&& 1)))
"@ "CCS8483"

# 21. Negative trap: false bitwise identity rejected (CCS8483)
Test-Rejected "W1_21_neg_bv64_false_identity_trap" @"
module W1_21
prove bad_bv (a: int) (b: int) =
    ensure ((a &&& b) = (a ||| b))
"@ "CCS8483"

# 22. Negative trap: unguarded division inside SAT/RAA rejected with CCS8481!
Test-Rejected "W1_22_neg_raa_unguarded_div_trap" @"
module W1_22
prove bad_div (x: int) (d: int) =
    ensure (not (x / d = 1) || (x / d = 1))
"@ "CCS8481"

# 23. RAA pure Octagon negative cycle without require preamble
Test-Proved "W1_23_raa_pure_octagon_neg_cycle" @"
module W1_23
prove neg_cycle (a: int) (b: int) (c: int) =
    ensure (not (a < b && b < c && c < a))
"@

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 1 (T1-A) R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
