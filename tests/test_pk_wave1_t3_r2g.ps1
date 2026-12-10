param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_pk_w1_t3_r2g_" + [guid]::NewGuid().ToString("N"))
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
    $p = [System.Diagnostics.Process]::Start($psi)
    $o = $p.StandardOutput.ReadToEndAsync()
    $e = $p.StandardError.ReadToEndAsync()
    if (-not $p.WaitForExit(60000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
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
        Write-Host "[FAIL] $Name (exit=$($r.ExitCode))" -ForegroundColor Red
        return
    }
    $sat = Parse-Sat $combined
    if (-not $sat.Found -or $sat.Count -ne 0 -or $sat.Mask -ne 0) {
        $script:fail++
        $failures.Add("$Name :: expected '| sat: 0', got cnt=$($sat.Count) mask=$($sat.Mask)")
        Write-Host "[FAIL] $Name (sat=$($sat.Count))" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name" -ForegroundColor Green
}

function Test-FailClosed([string]$Name, [string]$Code, [string]$DiagRegex) {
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
    $script:pass++
    Write-Host "[PASS] $Name" -ForegroundColor Green
}

# 1. Pure EUF equality survives unrelated scalar mutations (previously wiped by ccResetEg!)
Test-PassZeroSat "t3_ssa_survives_unrelated_scalar_mut" @'
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x
let g (x: int) : int = if x > 0 then x * x + 2 else 2 - x

let testMutSurvives (a: int) (b: int) : int =
    require (f a = g b)
    let mutable i = 0
    i <- i + 1
    i <- i + 2
    prove (f a = g b)
    i
'@

# 2. Pure EUF equality survives inside & after a while loop mutating unrelated counters
Test-PassZeroSat "t3_ssa_survives_in_loop_with_counter" @'
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let testLoopSurvives (cfg: int) (n: int) : int =
    require (0 <= n && n <= 100 && f cfg = 42)
    let mutable i = 0
    let mutable acc = 0
    while i < n do
        invariant (0 <= i && i <= n)
        decreases (n - i)
        prove (f cfg = 42)
        acc <- acc + i
        i <- i + 1
    prove (f cfg = 42)
    acc
'@

# 3. 150 scalar mutations while E-graph is active: compaction triggers cleanly with sat: 0
$mutLines = (1..150 | ForEach-Object { "    k <- k + 1" }) -join "`n"
Test-PassZeroSat "t3_ssa_eg_cap_compaction_zero_sat" @"
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let testCompaction (a: int) (b: int) : int =
    require (f a = f b)
    let mutable k = 0
$mutLines
    k
"@

# 4. Branch VarGen rollback isolation: mutating x in `then` must NOT break `f x = 7` in `else`
Test-PassZeroSat "t3_ssa_branch_vargen_rollback" @'
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let testBranchRollback (cond: bool) (a: int) (b: int) : int =
    require (f a = 7)
    let mutable x = a
    if x = a then
        if cond then
            x <- b
            1
        else
            prove (f x = 7)
            2
    else 0
'@

# 5. Negative (Review Focus #1a): Mutated variable MUST NOT keep stale E-graph equality
Test-FailClosed "t3_neg_ssa_mutated_var_no_leak" @'
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let badMut (a: int) (b: int) : int =
    let mutable x = a
    prove (f x = f a)
    x <- b
    prove (f x = f a)
    x
'@ 'CCS8483'

# 6. Negative (Review Focus #1b): Aliased mutable record field write r2.n <- 9 MUST invalidate f(r1.n)
Test-FailClosed "t3_neg_ssa_aliased_field_no_leak" @'
type Cell = { mutable n: int; tag: int }

let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let badAliasField (r1: Cell) (r2: Cell) (oldN: int) : int =
    require (f r1.n = f oldN)
    r2.n <- 9
    prove (f r1.n = f oldN)
    r1.n
'@ 'CCS8483'

# 7. Negative (Review Focus #1c): Array write arr.[i] <- 99 MUST invalidate f(arr.[j]) when i, j may alias
Test-FailClosed "t3_neg_ssa_array_write_no_leak" @'
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let badArrWrite (arr: int array) (i: int) (j: int) (oldV: int) : int =
    require (0 <= i && i < arr.Length && 0 <= j && j < arr.Length && f arr.[j] = f oldV)
    arr.[i] <- 99
    prove (f arr.[j] = f oldV)
    arr.[j]
'@ 'CCS8483'

Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
Write-Host "`nWave 1 Task 3 R2G Summary: $pass PASS, $fail FAIL" -ForegroundColor Cyan
if ($fail -gt 0) {
    foreach ($msg in $failures) { Write-Host "  - $msg" -ForegroundColor Red }
    exit 1
}
exit 0
