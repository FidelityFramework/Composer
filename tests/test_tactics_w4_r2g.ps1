param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_tactics_w4_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Test-Proved([string]$Name, [string]$Code, [string]$OutRegex = "") {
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
    if ($r.ExitCode -ne 1 -or $combined -cnotmatch "(?m)^error\[(?:$DiagRegex)\]") {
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
# Group 1: Depth-2 Triggered E-Matching (Multi-Hop Quantifiers)
# =====================================================================

# 1. 2-hop transitivity chain: `a.[i] <= b.[i]` + `b.[i] <= c.[i]` -> `a.[k] <= c.[k]`!
Test-Proved "W4_01_ematch_depth2_transitivity_chain" @"
module W4_01
prove qTrans (a: int array) (b: int array) (c: int array) (n: int) (k: int) =
    require (0 <= k && k < n && n <= a.Length && n <= b.Length && n <= c.Length)
    require (for i in 0 .. n - 1 -> a.[i] <= b.[i])
    require (for i in 0 .. n - 1 -> b.[i] <= c.[i])
    ensure (a.[k] <= c.[k])
"@

# 2. 2-hop indirect index chain: `0 <= idx.[i] && idx.[i] < m` + `data.[j] >= 0` -> `data.[idx.[k]] >= 0`!
Test-Proved "W4_02_ematch_depth2_indirect_index_chain" @"
module W4_02
prove qIndirect (idx: int array) (data: int array) (n: int) (m: int) (k: int) =
    require (0 <= k && k < n && n <= idx.Length && 0 < m && m <= data.Length)
    require (for i in 0 .. n - 1 -> 0 <= idx.[i] && idx.[i] < m)
    require (for j in 0 .. m - 1 -> data.[j] >= 0)
    ensure (data.[idx.[k]] >= 0)
"@

# 3. 2-hop affine bound chain: `a.[i] + 1 <= b.[i]` + `b.[i] <= 10` -> `a.[k] <= 9`!
Test-Proved "W4_03_ematch_depth2_affine_chain" @"
module W4_03
prove qAffine (a: int array) (b: int array) (n: int) (k: int) =
    require (0 <= k && k < n && n <= a.Length && n <= b.Length)
    require (for i in 0 .. n - 1 -> a.[i] + 1 <= b.[i])
    require (for i in 0 .. n - 1 -> b.[i] <= 10)
    ensure (a.[k] <= 9)
"@

# 4. 2-hop strict chain: `a.[i] <= b.[i]` + `b.[i] < c.[i]` -> `a.[k] < c.[k]`!
Test-Proved "W4_04_ematch_depth2_strict_chain" @"
module W4_04
prove qStrict (a: int array) (b: int array) (c: int array) (n: int) (k: int) =
    require (0 <= k && k < n && n <= a.Length && n <= b.Length && n <= c.Length)
    require (for i in 0 .. n - 1 -> a.[i] <= b.[i])
    require (for i in 0 .. n - 1 -> b.[i] < c.[i])
    ensure (a.[k] < c.[k])
"@

# 5. NEGATIVE BOMB: Cyclic quantifier chain hits 8-instance budget cleanly (`CCS8483`, < 250ms, no hang!)
Test-Rejected "W4_05_ematch_neg_cyclic_quantifier_budget_fast" @"
module W4_05
prove qCyclic (a: int array) (n: int) (k: int) =
    require (0 <= k && k + 2 < n && n <= a.Length)
    require (for i in 0 .. n - 2 -> a.[i] <= a.[i + 1])
    ensure (a.[k] <= a.[k + 5])
"@ "CCS8483" 250

# 6. NEGATIVE SOUNDNESS TRAP: Out-of-range index `k = n` MUST NOT instantiate `0 .. n - 1`!
Test-Rejected "W4_06_ematch_neg_out_of_range_index_rejected" @"
module W4_06
prove qOob (a: int array) (b: int array) (c: int array) (n: int) (k: int) =
    require (0 <= n && k = n && n < a.Length && n < b.Length && n < c.Length)
    require (for i in 0 .. n - 1 -> a.[i] <= b.[i])
    require (for i in 0 .. n - 1 -> b.[i] <= c.[i])
    ensure (a.[k] <= c.[k])
"@ "CCS8483"

# =====================================================================
# Group 2: Bounded Interval Bisection for Nonlinear Bounds (`nia`/`nra`)
# =====================================================================

# 7. Float dependency-problem classic: `x * (1.0 - x) <= 0.25` on `[0.0, 1.0]`!
Test-Proved "W4_07_bisect_float_x_times_1_minus_x" @"
module W4_07
prove nra1 (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (x * (1.0 - x) <= 0.25)
"@

# 8. Float quadratic lower bound via bisection: `x * x - x >= -0.25` on `[0.0, 1.0]`!
Test-Proved "W4_08_bisect_float_x_sq_minus_x" @"
module W4_08
prove nra2 (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (x * x - x >= -0.25)
"@

# 9. Integer nonlinear cubic bound via bisection (degree 3: cannot be solved by quadratic SOS!): `x*x*(4 - x) <= 10` on `[0, 4]`!
Test-Proved "W4_09_bisect_int_cubic_x2_times_4_minus_x" @"
module W4_09
prove nia1 (x: int) =
    require (0 <= x && x <= 4)
    ensure (x * x * (4 - x) <= 10)
"@

# 10. Float cubic bound via bisection (degree 3): `x*x*(1.0 - x) <= 0.25` on `[0.0, 1.0]` + 2-var bounded box!
Test-Proved "W4_10_bisect_float_cubic_and_2var_box" @"
module W4_10
prove nraCubic (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (x * x * (1.0 - x) <= 0.25)
prove nia2 (x: int) (y: int) =
    require (0 <= x && x <= 4 && 0 <= y && y <= 4)
    ensure (x * x * (4 - x) + y * (4 - y) <= 14)
"@

# 11. Sin #9 operator-order invariance for bisection (`0.25 >= x * (1.0 - x)` and `25 >= (10 - x) * x`)!
Test-Proved "W4_11_bisect_sin9_reversed_orders" @"
module W4_11
prove symNra (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (0.25 >= (1.0 - x) * x)
prove symNia (k: int) =
    require (0 <= k && k <= 10)
    ensure (25 >= (10 - k) * k)
"@

# @spec-test: rule.standing.exactly-one@0009, rule.arithmetic.real-rounded@0107
# The midpoint fails and both endpoints pass. Only the singleton is refuted.
Test-Rejected "W4_12_mixed_float_bound" @"
module W4_12
prove badNra (x: float) =
    require (0.0 <= x && x <= 1.0)
    ensure (x * (1.0 - x) <= 0.20)
"@ "CCS8483"

Test-Rejected "W4_12_midpoint_float_bound" @"
module W4_12_midpoint
prove badNra (x: float) =
    require (x = 0.5)
    ensure (x * (1.0 - x) <= 0.20)
"@ "CCS8482"

# 13. NEGATIVE SOUNDNESS TRAP: Unbounded variable (`x <= 1.0` only; false at `x = -2.0`) fails closed (`CCS8483`)!
Test-Rejected "W4_13_bisect_neg_unbounded_var_fail_closed" @"
module W4_13
prove badUnb (x: float) =
    require (x <= 1.0)
    ensure (x * x * (1.0 - x) <= 0.25)
"@ "CCS8483"

# =====================================================================
# Group 3: Real-Time Numeric Loop-Invariant Synthesis
# =====================================================================

# 14. Unannotated `while i < arr.Length` loop synthesizes `0 <= i <= arr.Length` + `acc >= 0`, eliding `arr.[i]` bounds!
Test-Proved "W4_14_synth_while_counter_and_monotone_acc" @"
module W4_14
let countPos (arr: int array) : int =
    ensure fun r -> r >= 0
    let mutable i = 0
    let mutable acc = 0
    while i < arr.Length do
        if arr.[i] > 0 then
            acc <- acc + 1
        i <- i + 1
    prove (i = arr.Length && acc >= 0)
    acc
"@ "obligations:\s*1/1\s+discharged"

# 15. Unannotated monotone decreasing countdown loop synthesizes `0 <= r <= n`!
Test-Proved "W4_15_synth_while_countdown_decreasing" @"
module W4_15
let countDown (n: int) : int =
    require (n >= 0)
    ensure fun r -> r = 0 && r <= n
    let mutable r = n
    while r > 0 do
        r <- r - 1
    r
"@

# 16. Unannotated conditional clamp loop synthesizes `0 <= m && m <= 100`!
Test-Proved "W4_16_synth_while_conditional_clamp" @"
module W4_16
let trackClamped (arr: int array) : int =
    ensure fun r -> 0 <= r && r <= 100
    let mutable i = 0
    let mutable m = 0
    while i < arr.Length do
        let v = arr.[i]
        if v >= 0 && v <= 100 then
            m <- v
        i <- i + 1
    m
"@

# 17. NEGATIVE SOUNDNESS TRAP: Hidden reset `acc <- -1` drops candidate `acc >= 0` and rejects (`CCS8483`)!
Test-Rejected "W4_17_synth_neg_hidden_reset_drops_candidate" @"
module W4_17
let badAcc (n: int) : int =
    require (n >= 0)
    let mutable i = 0
    let mutable acc = 0
    while i < n do
        if i = 5 then
            acc <- -1
        else
            acc <- acc + 1
        i <- i + 1
    prove (acc >= 0)
    acc
"@ "CCS8483"

# 18. NEGATIVE SOUNDNESS TRAP: Stride-2 loop `i <- i + 2` can overshoot `i <= n`, MUST NOT unsafely synthesize `i = n`!
Test-Rejected "W4_18_synth_neg_stride2_overshoot_rejected" @"
module W4_18
let badStride (n: int) : int =
    require (n >= 0)
    let mutable i = 0
    while i < n do
        i <- i + 2
    prove (i = n)
    i
"@ "CCS8483"

# 19. Parser precedence regression: inline `(a <- 10; b <- 20)` MUST execute both assignments (not `a <- (10; b <- 20)`)!
$semiSrc = Join-Path $tmpDir "W4_19_parser_inline_assign_semicolon.clef"
$semiExe = Join-Path $tmpDir "W4_19_parser_inline_assign_semicolon.exe"
Set-Content -Path $semiSrc -NoNewline -Value @"
module W4_19
[<EntryPoint>]
let main (_argv: string array) : int =
    let mutable a = 0
    let mutable b = 0
    if 1 = 1 then (a <- 10; b <- 20)
    a + b
"@
$rc19 = Run-ClefTimed @("compile", $semiSrc, "-o", $semiExe)
if ($rc19.ExitCode -ne 0) {
    $fail++
    $failures.Add("W4_19_parser_inline_assign_semicolon :: compile failed: $($rc19.Stdout) $($rc19.Stderr)")
    Write-Host "[FAIL] W4_19_parser_inline_assign_semicolon (compile exit=$($rc19.ExitCode))" -ForegroundColor Red
} else {
    $psi19 = New-Object System.Diagnostics.ProcessStartInfo
    $psi19.FileName = $semiExe
    $psi19.UseShellExecute = $false
    $p19 = [System.Diagnostics.Process]::Start($psi19)
    [void]$p19.WaitForExit(10000)
    if ($p19.ExitCode -eq 30) {
        $pass++
        Write-Host "[PASS] W4_19_parser_inline_assign_semicolon (exit=30, $($rc19.ElapsedMs)ms)" -ForegroundColor Green
    } else {
        $fail++
        $failures.Add("W4_19_parser_inline_assign_semicolon :: expected runtime exit 30, got $($p19.ExitCode)")
        Write-Host "[FAIL] W4_19_parser_inline_assign_semicolon (exit=$($p19.ExitCode), expected 30)" -ForegroundColor Red
    }
}

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Wave 4 (T2-D) R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
