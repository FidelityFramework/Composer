param(
    [string]$ClefExe = "C:\wk\ClefWorkspace\Composer\.artifacts\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_pk_uncap_cat1_rt_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Run-Proc([string]$Exe, [string[]]$ArgList, [int]$TimeoutMs = 15000) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    foreach ($a in $ArgList) { [void]$psi.ArgumentList.Add($a) }
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit($TimeoutMs)) {
        try { $p.Kill() } catch {}
        return [pscustomobject]@{ ExitCode = -999; Stdout = ""; Stderr = "TIMEOUT after ${TimeoutMs}ms"; ElapsedMs = $TimeoutMs }
    }
    $sw.Stop()
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result; ElapsedMs = $sw.ElapsedMilliseconds }
}

function Parse-Sat([string]$Text) {
    if ($Text -match '\|\s*sat:\s*(\d+)(?:\s*\(mask=(\d+)\))?') {
        $cnt = [int]$matches[1]
        $msk = if ($matches[2]) { [int]$matches[2] } else { 0 }
        return [pscustomobject]@{ Found = $true; Count = $cnt; Mask = $msk }
    }
    return [pscustomobject]@{ Found = $false; Count = -1; Mask = -1 }
}

function Test-PassZeroSat([string]$Name, [string]$Code, [string[]]$ExtraArgs = @()) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $args = @("compile", $src, "--check-only", "--analysis", "--no-cache") + $ExtraArgs
    $r = Run-Proc $ClefExe $args
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected exit 0, got $($r.ExitCode) ($($r.ElapsedMs)ms): $($combined.Trim())")
        Write-Host "[FAIL] $Name (exit=$($r.ExitCode), $($r.ElapsedMs)ms)" -ForegroundColor Red
        return
    }
    $sat = Parse-Sat $combined
    if (-not $sat.Found -or $sat.Count -ne 0 -or $sat.Mask -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected '| sat: 0', got cnt=$($sat.Count) mask=$($sat.Mask)")
        Write-Host "[FAIL] $Name (sat=$($sat.Count), mask=$($sat.Mask))" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($r.ElapsedMs)ms)" -ForegroundColor Green
}

function Test-FailClosed([string]$Name, [string]$Code, [string]$DiagRegex, [int]$MaxMs = 2000, [string[]]$ExtraArgs = @()) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $args = @("compile", $src, "--check-only", "--analysis", "--no-cache", "--diag-format", "json") + $ExtraArgs
    $r = Run-Proc $ClefExe $args 5000
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq -999) {
        $script:fail++
        $failures.Add("$Name :: HANG / TIMEOUT ($($r.ElapsedMs)ms)")
        Write-Host "[FAIL] $Name (TIMEOUT)" -ForegroundColor Red
        return
    }
    if ($r.ExitCode -eq 0) {
        $script:fail++
        $failures.Add("$Name :: SOUNDNESS FAILURE: expected rejection ($DiagRegex), got exit 0")
        Write-Host "[FAIL] $Name (unsound pass)" -ForegroundColor Red
        return
    }
    if ($combined -notmatch $DiagRegex) {
        $script:fail++
        $failures.Add("$Name :: expected diagnostic $DiagRegex, got: $($combined.Trim())")
        Write-Host "[FAIL] $Name (wrong diag)" -ForegroundColor Red
        return
    }
    if ($r.ElapsedMs -gt $MaxMs) {
        $script:fail++
        $failures.Add("$Name :: latency $($r.ElapsedMs)ms exceeded ${MaxMs}ms")
        Write-Host "[FAIL] $Name (slow: $($r.ElapsedMs)ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($r.ElapsedMs)ms)" -ForegroundColor Green
}

# 1. Deep 50-level nested || with UNGUARDED div-by-zero at bottom MUST catch CCS8481 (not bypass definedness!)
Test-FailClosed "rt_c1_deep50_unguarded_div_caught" @'
module RT_C1_Deep50Bad
let badDeep (x: int) : int =
    require (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (x = 1 || (10 / x >= -100)))))))))))))))))))))))))))))))))))))))))
    x
'@ "CCS8481" 1000

# 2. 20-term deep arithmetic sum (depth > 16 heap fallback in ccEvalArithInto + 20 E-matching instances!)
Test-PassZeroSat "rt_c1_20term_sum_depth_gt16_and_ematch20" @'
module RT_C1_Sum20
prove sum20 (a: int array) =
    require (a.Length = 24)
    require (for k in 0 .. 23 -> a.[k] >= 1 && a.[k] <= 5)
    ensure (a.[0] + a.[1] + a.[2] + a.[3] + a.[4] + a.[5] + a.[6] + a.[7] + a.[8] + a.[9] + a.[10] + a.[11] + a.[12] + a.[13] + a.[14] + a.[15] + a.[16] + a.[17] + a.[18] + a.[19] >= 20)
'@

# 3. Off-by-one trap on 20-term sum MUST reject!
Test-FailClosed "rt_c1_neg_20term_sum_off_by_one" @'
module RT_C1_Sum20Bad
prove sum20Bad (a: int array) =
    require (a.Length = 24)
    require (for k in 0 .. 23 -> a.[k] >= 1 && a.[k] <= 5)
    ensure (a.[0] + a.[1] + a.[2] + a.[3] + a.[4] + a.[5] + a.[6] + a.[7] + a.[8] + a.[9] + a.[10] + a.[11] + a.[12] + a.[13] + a.[14] + a.[15] + a.[16] + a.[17] + a.[18] + a.[19] >= 21)
'@ "CCS848[23]" 1000

# 4. Self-triggering matching loop `a.[a.[i]]` MUST terminate fast via 64-bit ancestry bitmask!
Test-FailClosed "rt_c1_neg_self_matching_loop_fast" @'
module RT_C1_SelfLoop
prove selfLoop (a: int array) (k: int) =
    require (a.Length = 16 && 0 <= k && k < 16)
    require (for i in 0 .. 15 -> 0 <= a.[i] && a.[i] < 16 && a.[a.[i]] >= 0)
    ensure (a.[k] = 999)
'@ "CCS848[23]" 500

# 5. 3-lemma mutual auto cycle MUST terminate fast!
Test-FailClosed "rt_c1_neg_auto_3cycle_fast" @'
module RT_C1_Auto3Cyc
let g1 (x: int) : int = if x > 0 then x else -1
let g2 (x: int) : int = if x > 0 then x else -1
let g3 (x: int) : int = if x > 0 then x else -1
prove c1 (x: int) =
    require (g2 x > 0)
    ensure (g1 x > 0)
prove c2 (x: int) =
    require (g3 x > 0)
    ensure (g2 x > 0)
prove c3 (x: int) =
    require (g1 x > 0)
    ensure (g3 x > 0)
prove bad3 (a: int) =
    ensure (g1 a > 0)
'@ "CCS8483" 500

# 6. Unbounded-integer CutSAT adversarial satisfiable system (tests no hang without PK_CS_MAX_STEPS!)
Test-FailClosed "rt_c1_neg_cutsat_unbounded_sat_no_hang" @'
module RT_C1_CutSatSat
prove satSystem (x0: int) (x1: int) (x2: int) (x3: int) (x4: int) (x5: int) =
    require (2 * x0 - 3 * x1 <= 10 && 3 * x1 - 2 * x2 <= 10 && 2 * x2 - 3 * x3 <= 10 && 3 * x3 - 2 * x4 <= 10 && 2 * x4 - 3 * x5 <= 10 && 3 * x5 - 2 * x0 <= 10)
    ensure (x0 = 99999)
'@ "CCS848[23]" 1000

# 7. Reject contradictory parity premises and prove the integer parity exclusion without them.
Test-FailClosed "rt_c1_cutsat_parity_unsat" @'
module RT_C1_CutSatUnsat
prove parityUnsat (x0: int) (x1: int) (x2: int) (x3: int) (x4: int) (x5: int) =
    require (x0 = x1 && x1 = x2 && x2 = x3 && x3 = x4 && 2 * x4 - 2 * x5 = 1)
    ensure (x0 > 1000)
'@ 'CLEF1002'
Test-PassZeroSat "rt_c1_cutsat_parity_exclusion" @'
module RT_C1_CutSatParity
prove parity (x0: int) (x1: int) (x2: int) (x3: int) (x4: int) (x5: int) =
    require (x0 = x1 && x1 = x2 && x2 = x3 && x3 = x4)
    ensure (2 * x0 - 2 * x5 <> 1)
'@

# 8. DPLL(T) with `--audit-proofs` ON (verifies CDCL_NO_REDUCE preserves RUP audit soundness!)
Test-PassZeroSat "rt_c1_dpllt_audit_proofs_sound" @'
module RT_C1_AuditCdcl
prove dplltAudit (a: int) (b: int) (c: int) (d: int) (e: int) (f: int) (g: int) =
    require ((a > 0 || b > 0) && (b <= 0 || c > 0) && (c <= 0 || d > 0) && (d <= 0 || e > 0) && (e <= 0 || f > 0) && (f <= 0 || g > 0) && (a <= 0 || g > 0))
    ensure (g > 0)
'@ @("--audit-proofs")

# 9. Non-inductive 14-hop Houdini trap (ensure a13 >= 0 MUST reject since a0 decrements!)
Test-FailClosed "rt_c1_neg_houdini_14hop_dropped_var_rejected" @'
module RT_C1_HoudiniTrap
let badChain (n: int) : int =
    require (0 <= n && n <= 100)
    ensure fun r -> r >= 0
    let mutable a0 = 0
    let mutable a1 = 0
    let mutable a2 = 0
    let mutable a3 = 0
    let mutable a4 = 0
    let mutable a5 = 0
    let mutable a6 = 0
    let mutable a7 = 0
    let mutable a8 = 0
    let mutable a9 = 0
    let mutable a10 = 0
    let mutable a11 = 0
    let mutable a12 = 0
    let mutable a13 = 0
    let mutable k = 0
    while k < n do
        a13 <- a12
        a12 <- a11
        a11 <- a10
        a10 <- a9
        a9 <- a8
        a8 <- a7
        a7 <- a6
        a6 <- a5
        a5 <- a4
        a4 <- a3
        a3 <- a2
        a2 <- a1
        a1 <- a0
        a0 <- a0 - 1
        k <- k + 1
    a13
'@ "CCS8483" 1000

# 10. Recursive constant-time cycle in `Trace.ensureSameBranches` caught at first repeat (fail-closed)!
Test-FailClosed "rt_c1_neg_consttime_recursion_cycle" @'
module RT_C1_CtRec
let rec ctLoop (n: int) (secret: int) : int =
    require (0 <= n && n <= 10)
    decreases n
    if n = 0 then secret
    else ctLoop (n - 1) (secret ^^^ 1)
prove badCt (n: int) (s1: int) (s2: int) =
    require (0 <= n && n <= 10)
    let t1 = Trace.of (ctLoop n s1)
    let t2 = Trace.of (ctLoop n s2)
    let _ = (t1, t2) |> Trace.ensureSameBranches
    ()
'@ "CCS848[238]" 1000

# 11. Adversarial CutSAT non-unit integer cut trap (satisfiable rational / infeasible integer vs feasible integer!)
Test-FailClosed "rt_c1_neg_cutsat_nonunit_sat_fast" @'
module RT_C1_CutSatNonUnit
prove nonUnitSat (x0: int) (x1: int) (x2: int) (x3: int) (x4: int) =
    require (3 * x0 + 5 * x1 <= 100 && -3 * x0 - 5 * x1 <= -1 && 2 * x1 + 7 * x2 <= 50 && -2 * x1 - 7 * x2 <= -1 && 5 * x2 + 3 * x3 <= 80 && 7 * x3 + 2 * x4 <= 60)
    ensure (x0 + x1 + x2 + x3 + x4 > 10000)
'@ "CCS848[23]" 1000

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Plan 1 Red-Team Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
