param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_pk_w1_t2_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Test-PassZeroSat([string]$Name, [string]$Code, [int]$MaxMs = 0) {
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
    if ($MaxMs -gt 0 -and $r.ElapsedMs -gt $MaxMs) {
        $script:fail++
        $failures.Add("$Name :: latency $($r.ElapsedMs)ms > ${MaxMs}ms")
        Write-Host "[FAIL] $Name (${r.ElapsedMs}ms > ${MaxMs}ms)" -ForegroundColor Red
        return
    }
    $script:pass++
    Write-Host "[PASS] $Name ($($r.ElapsedMs)ms)" -ForegroundColor Green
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

# 1. Deep congruence chain + record updates + array store/select
Test-PassZeroSat "t2_egraph_deep_congruence_chain" @'
type Rec8 = { a0: int; a1: int; a2: int; a3: int; a4: int; a5: int; a6: int; a7: int }
let f (x: int) : int = x * 3 + 7

let testChain (x0: int) (x1: int) (x2: int) (x3: int) (x4: int) (x5: int) (x6: int) (x7: int) (x8: int) (x9: int) (x10: int) (x11: int) (x12: int) (x13: int) (x14: int) (x15: int) (x16: int) (x17: int) (x18: int) (x19: int) (x20: int) (r: Rec8) : int =
    require (
        x0 = x1 && x1 = x2 && x2 = x3 && x3 = x4 && x4 = x5 &&
        x5 = x6 && x6 = x7 && x7 = x8 && x8 = x9 && x9 = x10 &&
        x10 = x11 && x11 = x12 && x12 = x13 && x13 = x14 && x14 = x15 &&
        x15 = x16 && x16 = x17 && x17 = x18 && x18 = x19 && x19 = x20
    )
    prove (f (f x0) = f (f x20))
    let r1 = { r with a0 = x0; a1 = x1; a2 = x2; a3 = x3; a4 = x4; a5 = x5; a6 = x6; a7 = x7 }
    prove (r1.a0 = x20 && r1.a7 = x0)
    f x0
'@

# 2. Nested rollback isolation (contradictory sibling e-graph equalities + match)
Test-PassZeroSat "t2_egraph_rollback_isolation" @'
type Tag =
    | A of int
    | B of int

let g (x: int) : int = x + 1

let testRollback (b1: bool) (b2: bool) (x: int) (y: int) (t: Tag) : int =
    let r1 =
        if b1 then
            if g x = 1 then
                prove (g x = 1)
                if b2 then
                    if g y = 10 then
                        prove (g x = 1 && g y = 10)
                        1
                    else 0
                else
                    if g y = 20 then
                        prove (g x = 1 && g y = 20)
                        2
                    else 0
            else 0
        else
            if g x = 2 then
                prove (g x = 2)
                3
            else 0
    match t with
    | A u ->
        if u = x then
            prove (g u = g x)
            r1 + 1
        else r1
    | B v ->
        if v = y then
            prove (g v = g y)
            r1 + 2
        else r1
'@

# 3. Deferred query flush: && chain followed by constructor injectivity & disjointness
Test-PassZeroSat "t2_egraph_deferred_query_flush" @'
type Box =
    | MkBox of int
    | EmptyBox

let h (z: int) : int = z + 5

let testCtorInjectivity (a: int) (b: int) (c: int) (d: int) : int =
    require (MkBox a = MkBox b && b = c && c = d)
    prove (a = d && h a = h d)
    a

let disjoint (a: int) : int =
    prove (MkBox a <> EmptyBox)
    a
'@
Test-FailClosed "t2_egraph_vacuous_disjoint" @'
type Box =
    | MkBox of int
    | EmptyBox
let testCtorDisjoint (a: int) (x: int) : int =
    require (MkBox a = EmptyBox)
    prove (x > 9999)
    a
'@ 'CLEF1002'

# 4. Commutative binop congruence & linear combination over ClassNext ring
Test-PassZeroSat "t2_egraph_comm_and_linear_ring" @'
let u (k: int) : int = k * 2 + 1

let testCommAndLin (a: int) (b: int) (c: int) : int =
    require (a = c)
    prove (u (a + b) = u (b + c))
    prove (1 + (u a + u b) = (1 + u c) + u b)
    a + b
'@

# 5. Negative: sibling branch MUST NOT leak e-graph equality
Test-FailClosed "t2_neg_egraph_branch_leak" @'
let f (x: int) : int = x + 1

let bad (b: bool) (x: int) : int =
    if b then
        if f x = 1 then
            prove (f x = 1)
            1
        else 0
    else
        prove (f x = 1)
        2
'@ 'CCS8483'

# 6. Negative: constructor injectivity MUST NOT apply to general user functions
Test-FailClosed "t2_neg_ctor_injectivity_not_on_app" @'
let f (x: int) : int = x * x

let badInj (x: int) (y: int) : int =
    require (f x = f y)
    prove (x = y)
    x
'@ 'CCS8483'

Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
Write-Host "`nWave 1 Task 2 R2G Summary: $pass PASS, $fail FAIL" -ForegroundColor Cyan
if ($fail -gt 0) {
    foreach ($msg in $failures) { Write-Host "  - $msg" -ForegroundColor Red }
    exit 1
}
exit 0
