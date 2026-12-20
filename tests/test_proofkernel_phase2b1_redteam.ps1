# Phase 2B-1 (M3) Adversarial Red-Team Suite
# Targets: QF_LRA strict/open soundness, array frame & alias traps, FE_IDX overflow fail-closed,
# 2D & loop-preserved quantifier edge cases, bare `prove` decls, short-circuit &&/||, and `check`.
$ErrorActionPreference = 'Stop'

$clefExe = if ($env:CLEF_EXE) { $env:CLEF_EXE } else { Join-Path $env:LOCALAPPDATA 'Clef\bin\clef.exe' }
if (-not (Test-Path $clefExe)) { throw "clef.exe not found at $clefExe" }

$tmpDir = Join-Path $env:TEMP ("clef_p2b1_rt_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null

$pass = 0
$fail = 0
$failures = @()

function Test-Pass([string]$name, [string]$src, [string]$expectedStdout = "") {
    $path = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($path, $src)
    $out = & $clefExe compile $path --check-only --analysis 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        $script:fail++
        $script:failures += "$name :: check-only failed (rc=$LASTEXITCODE): $out"
        Write-Host "[FAIL] $name (check-only)" -ForegroundColor Red
        return
    }
    if ($expectedStdout -ne "") {
        $exe = Join-Path $tmpDir "$name.exe"
        $cout = & $clefExe compile $path -o $exe 2>&1 | Out-String
        if ($LASTEXITCODE -ne 0) {
            $script:fail++
            $script:failures += "$name :: compile failed: $cout"
            Write-Host "[FAIL] $name (compile)" -ForegroundColor Red
            return
        }
        $runOut = (& $exe 2>&1 | Out-String).Trim()
        if ($runOut -ne $expectedStdout) {
            $script:fail++
            $script:failures += "$name :: expected stdout '$expectedStdout', got '$runOut'"
            Write-Host "[FAIL] $name (stdout)" -ForegroundColor Red
            return
        }
    }
    $script:pass++
    Write-Host "[PASS] $name" -ForegroundColor Green
}

function Test-Reject([string]$name, [string]$src, [string]$diagRegex) {
    $path = Join-Path $tmpDir "$name.clef"
    [System.IO.File]::WriteAllText($path, $src)
    $out = & $clefExe compile $path --check-only --diag-format json 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0 -or $out -notmatch $diagRegex) {
        $script:fail++
        $script:failures += "$name :: expected rc!=0 & /$diagRegex/, got rc=${LASTEXITCODE}: $out"
        Write-Host "[FAIL] $name" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $name" -ForegroundColor Green
}

try {
    # 1. Float strict open bound must NOT step by sub-tick epsilon
    Test-Reject "RT2B1_01_neg_float_strict_eps_soundness" @'
module Rt2b101
let badEps (x: float) : float =
    require (0.0 < x && x < 1.0)
    prove (x <= 0.999999)
    x
'@ "CCS8483"

    # 2. Sub-tick scientific notation bracketed strictly away from 0
    Test-Pass "RT2B1_02_float_subtick_sci_positive" @'
module Rt2b102
let subtick () : float =
    let eps = 1e-9
    let neps = -1e-9
    prove (eps > 0.0 && 0.0 < eps && eps < 0.000001)
    prove (neps < 0.0 && 0.0 > neps && neps > -0.000001)
    1.0 / eps
'@

    # 3. Sub-tick scientific notation must refute equality to 0.0
    Test-Reject "RT2B1_03_neg_float_subtick_false_eq_zero" @'
module Rt2b103
let badZero () : int =
    let eps = 1e-9
    prove (eps = 0.0)
    0
'@ "CCS8482"

    # 4. Contradictory open/closed float guard `x > 0.0 && x <= 0.0` prunes dead branch
    Test-Pass "RT2B1_04_float_open_closed_contradiction_dead_branch" @'
module Rt2b104
let deadBranch (x: float) : float =
    require (x > 0.0)
    if x <= 0.0 then
        prove (1 = 2)
        0.0
    else
        prove (x > 0.0)
        x
'@

    # 5. Negative float multiplier + Sin #9 operand-order symmetry
    Test-Pass "RT2B1_05_float_neg_mul_and_sin9_symmetry" @'
module Rt2b105
let negScale (x: float) : float =
    require (2.0 <= x && x <= 4.0)
    ensure fun y -> -2.0 <= y && y <= -1.0 && y >= -2.0 && -1.0 >= y
    -0.5 * x
'@

    # 6. Float division with 0.0 inside interval [-1.0, 1.0] must fail definedness
    Test-Reject "RT2B1_06_neg_float_div_zero_in_interval" @'
module Rt2b106
let badDivZeroInRange (y: float) : float =
    require (-1.0 <= y && y <= 1.0)
    prove (1.0 / y >= -10.0)
    y
'@ "CCS8481"

    # 7. Float if/elif/else mixing closed 0.0, open (0.0, 1.0), closed 1.0 -> closed [0.0, 1.0]
    Test-Pass "RT2B1_07_float_if_elif_open_closed_join" @'
module Rt2b107
let clampUnit (x: float) : float =
    ensure fun r -> 0.0 <= r && r <= 1.0
    if x < 0.0 then 0.0
    elif x < 1.0 then x
    else 1.0
'@

    # 8. Joining closed 0.0 with open x > 0.0 MUST NOT claim strict r > 0.0
    Test-Reject "RT2B1_08_neg_float_join_open_plus_closed_not_strict" @'
module Rt2b108
let badStrictJoin (x: float) : float =
    ensure fun r -> r > 0.0
    if x > 0.0 then x else 0.0
'@ "CCS8482|CCS8483"

    # @spec-test: rule.arithmetic.real-rounded@0107
    # Half of the smallest positive binary64 value rounds to zero.
    Test-Reject "RT2B1_09_neg_half_underflow" @'
module Rt2b109
let halfPos (x: float) : float =
    require (x > 0.0)
    ensure fun r -> r > 0.0
    x * 0.5

let invHalf (x: float) : float =
    require (x > 0.0)
    let d = halfPos x
    prove (d > 0.0)
    1.0 / d
'@ "CCS8483"

    # 9. Float strict ensure propagated across user function call into division guard
    Test-Pass "RT2B1_09_float_ensure_across_call" @'
module Rt2b109
let halfPos (x: float) : float =
    require (x >= 0.000001)
    ensure fun r -> r > 0.0
    x * 0.5

let invHalf (x: float) : float =
    require (x >= 0.000001)
    let d = halfPos x
    prove (d > 0.0)
    1.0 / d
'@

    # 10. Distinct constant indices with distinct values refute equality
    Test-Reject "RT2B1_10_neg_array_distinct_values_false_eq" @'
module Rt2b110
let badEq () : int =
    let a : int array = Array.zeroCreate 4
    a.[0] <- 5
    a.[1] <- 9
    prove (a.[0] = a.[1])
    0
'@ "CCS8482"

    # 11. Multi-variable linEnv inequality over array elements invalidated on may-alias write
    Test-Reject "RT2B1_11_neg_array_linenv_may_alias_invalidation" @'
module Rt2b111
let badLinInvalidate (a: int array) (b: int array) (r: int) (c: int) : int =
    require (a.Length >= 4 && b.Length >= 4 && 0 <= r && r < 4 && 0 <= c && c < 4)
    require (a.[r] + b.[c] >= 0)
    a.[0] <- -999
    prove (a.[r] + b.[c] >= 0)
    0
'@ "CCS8483"

    # 12. Snapshot `let x = a.[0]` must NOT stay equal to `a.[0]` after `a.[0] <- 999`
    Test-Reject "RT2B1_12_neg_array_snapshot_let_not_stale_eq" @'
module Rt2b112
let badStaleSnap (a: int array) : int =
    require (a.Length >= 2)
    let x = a.[0]
    a.[0] <- 999
    prove (x = a.[0])
    x
'@ "CCS8483"

    # 13. Snapshot `let x = a.[0]` retains its OWN immutable value after `a.[0]` is overwritten
    Test-Pass "RT2B1_13_array_snapshot_let_bounds_preserved" @'
module Rt2b113
let goodSnap () : int =
    let a : int array = Array.zeroCreate 4
    a.[0] <- 10
    let x = a.[0]
    a.[0] <- -5
    prove (x = 10 && a.[0] = -5)
    x + a.[0]

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (goodSnap ()))
    0
'@ "5"

    # 14. Fresh local array returned through identity helper loses freshness (may alias!)
    Test-Reject "RT2B1_14_neg_fresh_array_returned_alias_invalidates" @'
module Rt2b114
let idArr (x: int array) : int array = x
let badCallAlias () : int =
    let a : int array = Array.zeroCreate 4
    let b = idArr a
    b.[0] <- 10
    a.[0] <- -5
    prove (b.[0] >= 0)
    b.[0]
'@ "CCS8482|CCS8483"

    # 15. Array write inside `if` branch that also mutates a scalar MUST havoc the array element
    Test-Reject "RT2B1_15_neg_array_write_inside_if_with_scalar_mut" @'
module Rt2b115
let badIfArrMut (cond: bool) : int =
    let a : int array = Array.zeroCreate 4
    a.[0] <- 10
    let mutable s = 0
    if cond then
        s <- 1
        a.[0] <- -5
    else
        s <- 2
    prove (a.[0] >= 0)
    a.[0] + s
'@ "CCS8483"

    # 16. Overflowing FE_IDX_MAX (>32 distinct tracked indices) MUST fail closed on may-alias write
    Test-Reject "RT2B1_16_neg_idx_table_overflow_35_fail_closed" @'
module Rt2b116
let badOverflow (k: int) : int =
    require (0 <= k && k < 40)
    let a : int array = Array.zeroCreate 40
    a.[0] <- 1; a.[1] <- 1; a.[2] <- 1; a.[3] <- 1; a.[4] <- 1
    a.[5] <- 1; a.[6] <- 1; a.[7] <- 1; a.[8] <- 1; a.[9] <- 1
    a.[10] <- 1; a.[11] <- 1; a.[12] <- 1; a.[13] <- 1; a.[14] <- 1
    a.[15] <- 1; a.[16] <- 1; a.[17] <- 1; a.[18] <- 1; a.[19] <- 1
    a.[20] <- 1; a.[21] <- 1; a.[22] <- 1; a.[23] <- 1; a.[24] <- 1
    a.[25] <- 1; a.[26] <- 1; a.[27] <- 1; a.[28] <- 1; a.[29] <- 1
    a.[30] <- 1; a.[31] <- 1; a.[32] <- 1; a.[33] <- 1; a.[34] <- 1
    a.[k] <- -5
    prove (a.[0] >= 0)
    a.[0]
'@ "CCS8483"

    # 17. 2D quantifier invalidated when SECOND referenced array `b` is mutated
    Test-Reject "RT2B1_17_neg_2d_quantifier_invalidated_on_b_write" @'
module Rt2b117
let bad2dMutB (a: int array) (b: int array) (n: int) (m: int) (r: int) (c: int) : int =
    require (n > 0 && m > 0 && a.Length >= n && b.Length >= m)
    require (0 <= r && r < n && 0 <= c && c < m)
    require (for i in 0 .. n - 1 -> for j in 0 .. m - 1 -> a.[i] + b.[j] >= 0)
    b.[0] <- -999
    prove (a.[r] + b.[c] >= 0)
    0
'@ "CCS8483"

    # 18. Empty `for i = 5 to 0` must NOT falsely assume the body ran
    Test-Reject "RT2B1_18_neg_empty_for_loop_not_assumed_run" @'
module Rt2b118
let badEmptyFor () : int =
    let mutable x = 0
    for i = 5 to 0 do
        x <- 1
    prove (x = 1)
    x
'@ "CCS8482|CCS8483"

    # 19. Bare boolean `prove name = false_pred` MUST be checked and refuted (no silent skip!)
    Test-Reject "RT2B1_19_neg_bare_prove_false_refuted" @'
module Rt2b119
prove bad_bare = 1 = 2
'@ "CCS8482"

    # 20. `while` stepping by +2 skips `a.[i + 1]` and MUST reject prefix invariant `for k in 0..i-1`
    Test-Reject "RT2B1_20_neg_while_step2_skips_element_reject" @'
module Rt2b120
let badStep2 (a: int array) (n: int) : int =
    require (n > 0 && a.Length >= n + 2)
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n + 1)
        invariant (for k in 0 .. i - 1 -> a.[k] >= 1)
        a.[i] <- 1
        i <- i + 2
    0
'@ "CCS8483"

    # 21. Short-circuit `&&` / `||` discharges callee `require` and div-by-zero cleanly
    Test-Pass "RT2B1_21_short_circuit_and_or_require_and_div" @'
module Rt2b121
let needPos (x: int) : bool =
    require (x > 0)
    x >= 1

let guardCall (x: int) (d: int) : bool =
    let a = x > 0 && needPos x
    let b = x <= 0 || needPos x
    let c = d <> 0 && (x / d >= 0 || x / d < 0)
    a || b || c
'@

    # 22. Reversed short-circuit guard `x / d > 0 && d <> 0` MUST still reject div-by-zero
    Test-Reject "RT2B1_22_neg_short_circuit_reversed_guard_reject" @'
module Rt2b122
let badRevGuard (x: int) (d: int) : int =
    prove (x / d > 0 && d <> 0)
    0
'@ "CCS8481"

    # 23. Negative integer division monotonicity + `check ... else` static elision
    Test-Pass "RT2B1_23_neg_div_monotonicity_and_check_elision" @'
module Rt2b123
let negDiv (p: int) : int =
    require (p <= -1000000)
    ensure fun r -> r <= -1
    p / 1000000

let checkedPos (x: int) : int =
    check (x >= 0) then
        prove (x >= 0)
        x + 1
    else -1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (negDiv (-2500000) + checkedPos 5 + checkedPos (-3)))
    0
'@ "3"

    # 24. Impossible `check` guard MUST be refuted with CCS8482
    Test-Reject "RT2B1_24_neg_check_impossible_guard_refuted" @'
module Rt2b124
let badCheck (x: int) : int =
    require (x < 0)
    check (x >= 0) then x else -1
'@ "CCS8482"

    # 25. Round-2: Snapshot `let x = a.[0]` followed by MAY-ALIAS write `a.[j] <- 999` MUST drop `x = a.[0]`
    Test-Reject "RT2B1_25_neg_array_snapshot_let_may_alias_write" @'
module Rt2b125
let badMayAliasSnap (a: int array) (j: int) : int =
    require (a.Length >= 4 && 0 <= j && j < 4)
    let x = a.[0]
    a.[j] <- 999
    prove (x = a.[0])
    x
'@ "CCS8483"

    # 26. Round-2: Float `let y = if b then x else 0.0` (x > 0.0) joins to closed [0, +inf), so `y > 0.0` is unsettled
    Test-Reject "RT2B1_26_neg_float_join_closed_open_unsettled" @'
module Rt2b126
let badJoinUnsettled (x: float) (b: bool) : float =
    require (x > 0.0)
    let y = if b then x else 0.0
    prove (y > 0.0)
    y
'@ "CCS8483"

    Write-Host "`nPhase 2B-1 Red-Team Summary: $pass/$($pass + $fail) passed, $fail failed." -ForegroundColor $(if ($fail -eq 0) { 'Green' } else { 'Red' })
    if ($fail -gt 0) {
        $failures | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
        exit 1
    }
    exit 0
} finally {
    Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
}
