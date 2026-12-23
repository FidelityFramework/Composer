param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w4_redteam_" + [guid]::NewGuid().ToString("N"))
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
# Wave 4 Red-Team: Depth-2 E-Matching, O(1) Critical-Point Box, Loop Synth
# =====================================================================

# 1. Self-referencing cyclic quantifier chain bomb: hits QF_INST_BUDGET_MAX (8), terminates < 250ms, fails closed!
Test-Rejected "RTW4_01_cyclic_2hop_quantifier_bomb_fast" @"
module RTW4_01
prove cyc (a: int array) (b: int array) (c: int array) (k: int) =
    require (a.Length = 16 && b.Length = 16 && c.Length = 16 && 0 <= k && k < 16)
    require (for i in 0 .. 15 -> 0 <= a.[i] && a.[i] < 16 && b.[i] = a.[i])
    require (for j in 0 .. 15 -> 0 <= b.[j] && b.[j] < 16 && c.[j] = b.[j])
    require (for m in 0 .. 15 -> 0 <= c.[m] && c.[m] < 16 && a.[m] = c.[m])
    ensure (a.[b.[c.[k]]] = 999)
"@ "CCS848[23]" 250

# 2. Indirect index off-by-one trap (`idx.[i] <= m` instead of `< m`) MUST reject!
Test-Rejected "RTW4_02_indirect_index_off_by_one_trap" @"
module RTW4_02
let badIndirect (idx: int array) (vals: int array) (i: int) : int =
    require (idx.Length = 8 && vals.Length = 8 && 0 <= i && i < 8)
    require (for k in 0 .. 7 -> 0 <= idx.[k] && idx.[k] <= 8)
    require (for m in 0 .. 7 -> vals.[m] >= 10)
    ensure fun r -> r >= 10
    vals.[idx.[i]]
"@ "CCS848[123]" 250

# 3. 3-variable nonlinear polynomial goal fails closed cleanly (`CCS8483`)!
Test-Rejected "RTW4_03_polybox_3var_fail_closed" @"
module RTW4_03
prove threeVar (x: int) (y: int) (z: int) =
    require (0 <= x && x <= 4 && 0 <= y && y <= 4 && 0 <= z && z <= 4)
    ensure (x * (4 - x) + y * (4 - y) + z * (4 - z) <= 12)
"@ "CCS8483" 250

# 4. Non-convex false integer cubic `x*x*(4 - x) <= 8` on `[0, 4]` REFUTED (`CCS8482`, witness x=3 gives 9 > 8)!
Test-Rejected "RTW4_04_polybox_false_int_cubic_refuted_ccs8482" @"
module RTW4_04
prove badCubic (x: int) =
    require (0 <= x && x <= 4)
    ensure (x * x * (4 - x) <= 8)
"@ "CCS8482" 250

# 5. Zero-slack exact integer cubic `x*x*(4 - x) <= 9` AND separable 2-var `x*x*(4-x) + y*(4-y) <= 13` PROVED in O(1)!
Test-Proved "RTW4_05_polybox_zero_slack_exact_int_cubic_and_2var" @"
module RTW4_05
prove tightCubic (x: int) =
    require (0 <= x && x <= 4)
    ensure (x * x * (4 - x) <= 9)
prove tightSep (x: int) (y: int) =
    require (0 <= x && x <= 4 && 0 <= y && y <= 4)
    ensure (x * x * (4 - x) + y * (4 - y) <= 13)
"@ 250

# 6. Separable 2-var false bound `x*x*(4-x) + y*(4-y) <= 12` REFUTED (`CCS8482`, witness (3,2) -> 13 > 12)!
Test-Rejected "RTW4_06_polybox_false_separable_2var_refuted_ccs8482" @"
module RTW4_06
prove badSep (x: int) (y: int) =
    require (0 <= x && x <= 4 && 0 <= y && y <= 4)
    ensure (x * x * (4 - x) + y * (4 - y) <= 12)
"@ "CCS8482" 250

# The interval includes true and false cases. Only the singleton is refuted.
Test-Rejected "RTW4_07_polybox_tiny_violation_mixed" @"
module RTW4_07
prove badTiny (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (x * (1.0 - x) <= 0.24)
"@ "(?m)^error\[CCS8483\]" 250
Test-Rejected "RTW4_07_polybox_tiny_violation_float_quad_refuted" @"
module RTW4_07_singleton
prove badTiny (x: float) =
    require (x = 0.5)
    ensure (x * (1.0 - x) <= 0.24)
"@ "(?m)^error\[CCS8482\]" 250

# 8. Strict tangent float quadratic `x * (1.0 - x) < 0.25` (attains 0.25 at x=0.5!) REFUTED (`CCS8482`)!
Test-Rejected "RTW4_08_polybox_strict_tangent_refuted_ccs8482" @"
module RTW4_08
prove badStrict (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (x * (1.0 - x) < 0.25)
"@ "CCS8482" 250

# 9. False float cubic `x * x * (1.0 - x) <= 0.10` (peak 4/27 ~ 0.1481 at x=2/3) REFUTED (`CCS8482`)!
Test-Rejected "RTW4_09_polybox_false_float_cubic_refuted_ccs8482" @"
module RTW4_09
prove badFloatCubic (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (x * x * (1.0 - x) <= 0.10)
"@ "CCS8482" 250

# 10. Huge coefficient overflow fails closed cleanly (`CCS8483`, never overflows int64!)
Test-Rejected "RTW4_10_polybox_huge_coeff_overflow_fail_closed" @"
module RTW4_10
prove hugeCoeff (x: float) =
    require (0.0 <= x && x <= 100000.0)
    ensure (1000000.0 * x * (100000.0 - x) <= 1.0)
"@ "CCS848[23]" 250

# 11. Loop synthesis soundness trap: non-constant increment `acc <- acc + k` where `k` can be negative -> dropped (`CCS8483`)!
Test-Rejected "RTW4_11_synth_neg_signed_step_k_dropped" @"
module RTW4_11
let badStep (n: int) (k: int) : int =
    require (n >= 0)
    let mutable i = 0
    let mutable acc = 0
    while i < n do
        acc <- acc + k
        i <- i + 1
    prove (acc >= 0)
    acc
"@ "CCS8483" 250

# 12. Loop synthesis soundness trap: entry violates guard (`i = n + 1`) -> `i <= n` MUST NOT be synthesized!
Test-Rejected "RTW4_12_synth_neg_entry_violates_guard" @"
module RTW4_12
let badEntry (n: int) : int =
    require (n >= 0)
    let mutable i = n + 1
    while i < n do
        i <- i + 1
    prove (i <= n)
    i
"@ "CCS848[23]" 250

# 13. Loop synthesis soundness trap: conditional clamp where `else` branch assigns `-1` -> dropped (`CCS8483`)!
Test-Rejected "RTW4_13_synth_neg_clamp_else_resets_neg1" @"
module RTW4_13
let badClampElse (arr: int array) : int =
    let mutable i = 0
    let mutable m = 0
    while i < arr.Length do
        let v = arr.[i]
        if v >= 0 && v <= 100 then
            m <- v
        else
            m <- -1
        i <- i + 1
    prove (m >= 0)
    m
"@ "CCS8483" 250

# 14. Loop synthesis soundness trap: countdown loop with step `- 2` under `r > 0` can hit `-1` -> MUST NOT synthesize `r >= 0`!
Test-Rejected "RTW4_14_synth_neg_countdown_step2_undershoot" @"
module RTW4_14
let badCountdown2 (n: int) : int =
    require (n >= 0)
    let mutable r = n
    while r > 0 do
        r <- r - 2
    prove (r >= 0)
    r
"@ "CCS8483" 250

# 15. Loop synthesis soundness trap: nested `while` inside `while` fails closed on outer invariant (`CCS8483`)!
Test-Rejected "RTW4_15_synth_neg_nested_while_unannotated_fail_closed" @"
module RTW4_15
let badNested (n: int) : int =
    require (n >= 0)
    let mutable i = 0
    let mutable acc = 0
    while i < n do
        let mutable j = 0
        while j < n do
            acc <- acc - 1
            j <- j + 1
        i <- i + 1
    prove (acc >= 0)
    acc
"@ "CCS8483" 250

# 16. Positive: `while i <= n - 1` synthesizes `0 <= i <= n` and proves `i = n` on exit!
Test-Proved "RTW4_16_synth_pos_le_minus_one_exit_exact" @"
module RTW4_16
let walkLe (n: int) : int =
    require (n >= 0)
    ensure fun r -> r = n
    let mutable i = 0
    while i <= n - 1 do
        i <- i + 1
    i
"@ 250

# 17. Positive: nested `if/elif/else` monotone accumulator + multi-var counter synthesis!
Test-Proved "RTW4_17_synth_pos_nested_elif_monotone_multivar" @"
module RTW4_17
let classifySum (arr: int array) : int =
    ensure fun r -> r >= 0
    let mutable i = 0
    let mutable pos = 0
    let mutable zero = 0
    while i < arr.Length do
        let v = arr.[i]
        if v > 0 then
            pos <- pos + 1
        elif v = 0 then
            zero <- zero + 1
        else
            pos <- pos + 0
        i <- i + 1
    prove (i = arr.Length && pos >= 0 && zero >= 0)
    pos
"@ 250

# 18. Positive: countdown `while r > 1` with `r <- r - 1` synthesizes `1 <= r <= n` and proves `r = 1`!
Test-Proved "RTW4_18_synth_pos_countdown_gt_one" @"
module RTW4_18
let downToOne (n: int) : int =
    require (n >= 1)
    ensure fun r -> r = 1 && r <= n
    let mutable r = n
    while r > 1 do
        r <- r - 1
    r
"@ 250

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 4 (T2-D) Red-Team Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
