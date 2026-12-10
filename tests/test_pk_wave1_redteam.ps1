param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmpDir = Join-Path $env:TEMP ("clef_pk_w1_redteam_" + [guid]::NewGuid().ToString("N"))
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

# RT-1: 4-orientation symmetry (Sin #9) on tnum reduced product & connected-component theorem cache
Test-PassZeroSat "rt1_four_orientation_symmetry" @'
let symCheck (x: int) (y: int) (z: int) (m: int) : int =
    require (x <= y && y <= z && (m &&& 7) = m)
    prove (x <= z && z >= x && x < z + 1 && z + 1 > x)
    prove (0 <= m && m >= 0 && m <= 7 && 7 >= m)
    x + m
'@

# RT-2: Negative - tnum multiplication overflow cannot claim non-negative product for huge signed inputs
Test-FailClosed "rt2_neg_tnum_mul_overflow_guard" @'
let badMul (a: int) (b: int) : int =
    require (a >= 1000000000000 && b >= 1000000000000)
    prove (((a * b) &&& 1) = 0)
    0
'@ 'CCS8483'

# RT-3: Negative - tnum subtraction with negative operand MUST NOT falsely assume non-negative result
Test-FailClosed "rt3_neg_tnum_sub_underflow" @'
let badSub (a: int) (b: int) : int =
    require (0 <= a && a <= 7 && 0 <= b && b <= 7)
    prove (a - b >= 0)
    a - b
'@ 'CCS8483'

# RT-4: Negative - SSA VarGen nested alias + mutation inside loop MUST NOT keep pre-loop field equality
Test-FailClosed "rt4_neg_ssa_loop_field_mutation" @'
type Box = { mutable v: int; id: int }
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let badLoopField (b1: Box) (b2: Box) (n: int) (orig: int) : int =
    require (0 <= n && n <= 10 && f b1.v = f orig)
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n)
        decreases (n - i)
        b2.v <- i
        i <- i + 1
    prove (f b1.v = f orig)
    b1.v
'@ 'CCS8483'

# RT-5: Positive - SSA field mutation on field `v` MUST preserve unrelated field `id` equality!
Test-PassZeroSat "rt5_ssa_other_field_survives" @'
type Box = { mutable v: int; id: int }
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let okOtherField (b1: Box) (b2: Box) (origId: int) : int =
    require (f b1.id = f origId)
    b2.v <- 99
    prove (f b1.id = f origId)
    b1.id
'@

# RT-6: Negative - Disconnected interval contradiction in sibling function MUST NOT poison cache
Test-FailClosed "rt6_neg_interval_ex_falso_no_cache_poison" @'
let deadInt (a: int) (x: int) : int =
    require (a > 5 && a < 5)
    prove (x > 10 && x > 20)
    x

let liveInt (a: int) (x: int) : int =
    require (a >= 0)
    prove (x > 10 && x > 20)
    x
'@ 'CCS8483'

# RT-7: Negative - Disconnected disequality contradiction MUST NOT poison cache
Test-FailClosed "rt7_neg_neq_ex_falso_no_cache_poison" @'
let deadNeq (a: int) (b: int) (x: int) : int =
    require (a = b && a <> b)
    prove (x > 10 && x > 20)
    x

let liveNeq (a: int) (b: int) (x: int) : int =
    require (a <= b)
    prove (x > 10 && x > 20)
    x
'@ 'CCS8483'

# RT-8: Negative - Houdini MUST fail closed on non-inductive invariant in 4-hop chain (cannot prove `d >= 0` when `a` decreases!)
Test-FailClosed "rt8_neg_houdini_non_inductive_rejected" @'
let badHoudini (n: int) : int =
    require (0 <= n && n <= 100)
    let mutable a = 0
    let mutable b = 0
    let mutable c = 0
    let mutable d = 0
    let mutable k = 0
    while k < n do
        d <- c + 1
        c <- b + 1
        b <- a + 1
        a <- a - 1
        k <- k + 1
    prove (d >= 0)
    d
'@ 'CCS8483'

# RT-9: Negative - Nested `if`/`else` with E-graph congruence + rollback must NOT leak across 3 levels
Test-FailClosed "rt9_neg_3level_egraph_rollback_no_leak" @'
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let badNested (c1: bool) (c2: bool) (x: int) (y: int) : int =
    if c1 then
        if c2 then
            if x = y then
                prove (f x = f y)
                1
            else 0
        else
            prove (f x = f y)
            2
    else 3
'@ 'CCS8483'

# RT-10: Negative - SSA shadowing `let x = b` MUST invalidate previous `f x = f a`
Test-FailClosed "rt10_neg_ssa_let_shadowing_no_leak" @'
let f (x: int) : int = if x > 0 then x * x + 1 else 1 - x

let badShadow (a: int) (b: int) : int =
    let x = a
    prove (f x = f a)
    let x = b
    prove (f x = f a)
    x
'@ 'CCS8483'

Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
Write-Host "`nWave 1 Red-Team Summary: $pass PASS, $fail FAIL" -ForegroundColor Cyan
if ($fail -gt 0) {
    foreach ($msg in $failures) { Write-Host "  - $msg" -ForegroundColor Red }
    exit 1
}
exit 0
