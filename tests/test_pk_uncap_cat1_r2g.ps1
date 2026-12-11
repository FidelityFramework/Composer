param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_pk_uncap_cat1_r2g_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

$pass = 0
$fail = 0
$failures = [System.Collections.Generic.List[string]]::new()

function Run-Proc([string]$Exe, [string[]]$ArgList) {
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
    if (-not $p.WaitForExit(60000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $Exe $($ArgList -join ' ')"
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

function Test-PassZeroSat([string]$Name, [string]$Code) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis", "--no-cache")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected exit 0, got $($r.ExitCode): $($combined.Trim())")
        Write-Host "[FAIL] $Name (exit=$($r.ExitCode), $($r.ElapsedMs)ms)" -ForegroundColor Red
        return
    }
    $sat = Parse-Sat $combined
    if (-not $sat.Found -or $sat.Count -ne 0 -or $sat.Mask -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected '| sat: 0', got cnt=$($sat.Count) mask=$($sat.Mask)")
        Write-Host "[FAIL] $Name (sat=$($sat.Count), mask=$($sat.Mask), $($r.ElapsedMs)ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($r.ElapsedMs)ms)" -ForegroundColor Green
}

function Test-FailClosed([string]$Name, [string]$Code, [string]$DiagRegex, [int]$MaxMs = 2000) {
    $src = Join-Path $tmpDir "$Name.clef"
    Set-Content -Path $src -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $src, "--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    $combined = $r.Stdout + "`n" + $r.Stderr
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

# 1. Task 1 (Houdini): 14-hop interdependent counter chain (exceeds CC_SYNTH_MAX_ROUNDS = 12) + 20-stmt loop block (exceeds bC > 16)
Test-PassZeroSat "c1_houdini_14hop_and_20stmt_block" @'
module C1_Houdini
let loopChain (n: int) : int =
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
    let mutable keep = 0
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
        keep <- keep + 1
        let t0 = keep + 1
        let t1 = t0 + 1
        let t2 = t1 + 1
        let t3 = t2 + 1
        k <- k + 1
    keep
'@

# 2. Task 2 (AST depth): 38-deep nested || chain (exceeds depth > 32 in ccCheckDefinedness -> CCS8488!)
Test-PassZeroSat "c1_ast_deep_38_definedness" @'
module C1_AstDepth
let deepPred (x: int) : int =
    require (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (x = 0 || (10 / x >= -100)))))))))))))))))))))))))))))))))))))
    x
'@

# 3. Task 3 (auto-lite): Valid 6-hop acyclic conditional lemma chain (exceeds CC_AUTO_MAX_DEPTH = 2)
Test-PassZeroSat "c1_auto_6hop_lemma_chain" @'
module C1_Auto6Hop
let f1 (x: int) : int = if x > 0 then x + 1 else -1
let f2 (x: int) : int = if x > 0 then x + 1 else -1
let f3 (x: int) : int = if x > 0 then x + 1 else -1
let f4 (x: int) : int = if x > 0 then x + 1 else -1
let f5 (x: int) : int = if x > 0 then x + 1 else -1
let f6 (x: int) : int = if x > 0 then x + 1 else -1
prove l1 (x: int) =
    require (x > 0)
    ensure (f1 x > 0)
prove l2 (x: int) =
    require (x > 0)
    ensure (f2 x > 0)
prove l3 (x: int) =
    require (x > 0)
    ensure (f3 x > 0)
prove l4 (x: int) =
    require (x > 0)
    ensure (f4 x > 0)
prove l5 (x: int) =
    require (x > 0)
    ensure (f5 x > 0)
prove l6 (x: int) =
    require (x > 0)
    ensure (f6 x > 0)
prove chain6 (a: int) =
    require (a > 0)
    ensure (f6 (f5 (f4 (f3 (f2 (f1 a))))) > 0)
'@

# 4. Task 4 (E-Matching): 12 distinct quantifier instances (exceeds QF_INST_BUDGET_MAX = 8, zero sat!)
Test-PassZeroSat "c1_ematch_12_instances_zero_sat" @'
module C1_EMatch12
prove sum12NonNeg (a: int array) =
    require (a.Length = 16)
    require (for k in 0 .. 15 -> a.[k] >= 1 && a.[k] <= 10)
    ensure (a.[0] + a.[1] + a.[2] + a.[3] + a.[4] + a.[5] + a.[6] + a.[7] + a.[8] + a.[9] + a.[10] + a.[11] >= 12)
'@

# 5. Task 4b (E-Matching): 4-hop acyclic indirect index chain a.[b.[c.[d.[k]]]] >= 5
Test-PassZeroSat "c1_ematch_4hop_indirect_chain" @'
module C1_EMatch4Hop
let indirect4 (a: int array) (b: int array) (c: int array) (d: int array) (k: int) : int =
    require (a.Length = 8 && b.Length = 8 && c.Length = 8 && d.Length = 8 && 0 <= k && k < 8)
    require (for i in 0 .. 7 -> 0 <= d.[i] && d.[i] < 8)
    require (for i in 0 .. 7 -> 0 <= c.[i] && c.[i] < 8)
    require (for i in 0 .. 7 -> 0 <= b.[i] && b.[i] < 8)
    require (for i in 0 .. 7 -> a.[i] >= 5)
    ensure fun r -> r >= 5
    a.[b.[c.[d.[k]]]]
'@

# 6. Task 6 (Groebner): 20-step algebraic reduction chain (exceeds CC_GB_MAX_STEPS = 16)
Test-PassZeroSat "c1_groebner_20_step_reduction" @'
module C1_Groebner20
prove polyChain (x: int) (y: int) (z: int) =
    require (x = y + 1 && y = z + 1 && -10 <= z && z <= 10)
    ensure ((x - z) * (x - z) * (x - z) + (y - z) * (y - z) * (y - z) + (x - y) * (x - y) * (x - y) = 10)
'@

# 7. Negative Cycle Guard: Cyclic mutual auto lemmas MUST reject fast via cycle detection!
Test-FailClosed "c1_neg_auto_cyclic_mutual" @'
module C1_NegAutoCyc
let g1 (x: int) : int = if x > 0 then x else -1
let g2 (x: int) : int = if x > 0 then x else -1
prove m1 (x: int) =
    require (g2 x > 0)
    ensure (g1 x > 0)
prove m2 (x: int) =
    require (g1 x > 0)
    ensure (g2 x > 0)
prove badCyc (a: int) =
    ensure (g1 a > 0)
'@ "CCS848[23]" 500

# 8. Negative Cycle Guard: Cyclic 3-array quantifier bomb MUST reject fast via matching-loop detection!
Test-FailClosed "c1_neg_ematch_cyclic_bomb" @'
module C1_NegEMatchCyc
prove cyc (a: int array) (b: int array) (c: int array) (k: int) =
    require (a.Length = 16 && b.Length = 16 && c.Length = 16 && 0 <= k && k < 16)
    require (for i in 0 .. 15 -> 0 <= a.[i] && a.[i] < 16 && b.[i] = a.[i])
    require (for j in 0 .. 15 -> 0 <= b.[j] && b.[j] < 16 && c.[j] = b.[j])
    require (for m in 0 .. 15 -> 0 <= c.[m] && c.[m] < 16 && a.[m] = c.[m])
    ensure (a.[b.[c.[k]]] = 999)
'@ "CCS848[23]" 500

# 9. Negative Soundness Guard: Missing base premise on 6-hop chain MUST reject!
Test-FailClosed "c1_neg_auto_6hop_missing_premise" @'
module C1_NegAuto6Hop
let f1 (x: int) : int = if x > 0 then x + 1 else -1
let f2 (x: int) : int = if x > 0 then x + 1 else -1
let f3 (x: int) : int = if x > 0 then x + 1 else -1
let f4 (x: int) : int = if x > 0 then x + 1 else -1
let f5 (x: int) : int = if x > 0 then x + 1 else -1
let f6 (x: int) : int = if x > 0 then x + 1 else -1
prove l1 (x: int) =
    require (x > 0)
    ensure (f1 x > 0)
prove l2 (x: int) =
    require (x > 0)
    ensure (f2 x > 0)
prove l3 (x: int) =
    require (x > 0)
    ensure (f3 x > 0)
prove l4 (x: int) =
    require (x > 0)
    ensure (f4 x > 0)
prove l5 (x: int) =
    require (x > 0)
    ensure (f5 x > 0)
prove l6 (x: int) =
    require (x > 0)
    ensure (f6 x > 0)
prove badChain6 (a: int) =
    ensure (f6 (f5 (f4 (f3 (f2 (f1 a))))) > 0)
'@ "CCS8483" 500

try { Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue } catch {}

Write-Host ""
Write-Host "Plan 1 (Category 1 Uncap) R2G Summary: $pass/$($pass + $fail) passed ($fail failed)"
if ($fail -gt 0) {
    foreach ($f in $failures) { Write-Host "  - $f" -ForegroundColor Yellow }
    exit 1
}
exit 0
