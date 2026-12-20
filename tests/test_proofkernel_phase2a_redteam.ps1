param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_p2a_rt_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp -Force | Out-Null

$passed = 0
$failed = 0

function Assert-Check([string]$Name, [bool]$Cond, [string]$Detail) {
    if ($Cond) {
        Write-Host "[PASS] $Name"
        $script:passed++
    } else {
        Write-Host "[FAIL] $Name :: $Detail"
        $script:failed++
    }
}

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
    if (-not $p.WaitForExit(30000)) {
        try { $p.Kill() } catch {}
        throw "Timeout: $Exe $($ArgList -join ' ')"
    }
    return [pscustomobject]@{ ExitCode = $p.ExitCode; Stdout = $o.Result; Stderr = $e.Result }
}

function Test-Pass([string]$Name, [string]$Code) {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    Assert-Check $Name ($r.ExitCode -eq 0) "expected PASS, got rc=$($r.ExitCode): $($r.Stderr) $($r.Stdout)"
}

function Test-Reject([string]$Name, [string]$Code, [string]$Pattern) {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--diag-format", "json")
    $combined = "$($r.Stdout)`n$($r.Stderr)"
    Assert-Check $Name (($r.ExitCode -ne 0) -and ($combined -match $Pattern)) "expected rc!=0 & /$Pattern/, got rc=$($r.ExitCode): $combined"
}

try {
    Test-Pass "RT2A_01_deep_6arm_elif_join" @'
module Rt2a01
let bucket (x: int) : int =
    ensure fun r -> 0 <= r && r <= 100
    let y =
        if x < 0 then 0
        elif x < 10 then x
        elif x < 25 then 25
        elif x < 50 then x
        elif x <= 100 then x
        else 100
    y
[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Pass "RT2A_02_elif_assign_inside_while" @'
module Rt2a02
let loopClamp (n: int) (arr: int array) : int =
    require (0 <= n && n <= arr.Length)
    ensure fun r -> 0 <= r && r <= 10
    let mutable x = 0
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n && 0 <= x && x <= 10)
        decreases (n - i)
        let v = arr.[i]
        x <- if v < 0 then 0 elif v > 10 then 10 else v
        i <- i + 1
    x
[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Reject "RT2A_03_neg_indirect_closure_mut_havoc" @'
module Rt2a03
let badClo (flag: bool) (f: unit -> unit) : int =
    ensure fun r -> r >= 0
    let mutable x = 5
    if flag then
        x <- 10
        f ()
    x
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Reject "RT2A_04_neg_nested_lambda_mut_havoc" @'
module Rt2a04
let badNest (flag: bool) : int =
    ensure fun r -> r >= 0
    let mutable x = 5
    let bump () = x <- -99
    if flag then
        x <- 10
        bump ()
    x
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Reject "RT2A_05_neg_mutated_partner_invalidates_rel" @'
module Rt2a05
let badPartner (flag: bool) : int =
    let mutable cnt = 10
    let mutable found = 0
    if flag then
        found <- 9
        cnt <- 5
    prove (found < cnt)
    found
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Pass "RT2A_06_dead_branch_mut_preserved" @'
module Rt2a06
let deadMut (n: int) : int =
    require (n > 0)
    ensure fun r -> r >= 0 && r <= 10
    let mutable x = 3
    if n < 0 then
        x <- 999999
    x
[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Reject "RT2A_07_neg_stale_bmeq_after_p_mut" @'
module Rt2a07
let staleP (p0: int) (w: int) : int =
    require ((p0 &&& 511) = w)
    let mutable p = p0
    if (p &&& 511) = w then
        p <- p + 1
        prove ((p &&& 255) = (w &&& 255))
    0
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Reject "RT2A_08_neg_stale_bmeq_after_w_mut" @'
module Rt2a08
let staleW (p: int) (w0: int) : int =
    let mutable w = w0
    if (p &&& 511) = w then
        w <- w + 1
        prove ((p &&& 255) = (w &&& 255))
    0
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Reject "RT2A_09_neg_bmeq_no_branch_leak" @'
module Rt2a09
let noLeak (p: int) (w: int) : int =
    if (p &&& 511) = w then
        prove ((p &&& 255) = (w &&& 255))
    else
        prove ((p &&& 255) = (w &&& 255))
    0
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Pass "RT2A_10_noncontiguous_submask" @'
module Rt2a10
prove noncontig (p: int) (w: int) =
    require ((p &&& 43) = w)
    ensure ((p &&& 33) = (w &&& 33))
[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Reject "RT2A_11_neg_noncontiguous_nonsubmask" @'
module Rt2a11
prove badNoncontig (p: int) (w: int) =
    require ((p &&& 43) = w)
    ensure ((p &&& 37) = (w &&& 37))
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Pass "RT2A_12_all_8_sin9_bound_spellings" @'
module Rt2a12
let literal CAP = 2048

let f1 (x: int) : int =
    ensure fun r -> r >= -1 && r < CAP
    if x >= 0 && x < CAP then x else -1

let f2 (x: int) : int =
    ensure fun r -> -1 <= r && CAP > r
    if 0 <= x && CAP > x then x else -1

let f3 (x: int) : int =
    ensure fun r -> r < CAP && r >= -1
    if x < CAP && x >= 0 then x else -1

let f4 (x: int) : int =
    ensure fun r -> CAP > r && -1 <= r
    if CAP > x && 0 <= x then x else -1

let f5 (x: int) : int =
    ensure fun r -> r <= CAP - 1 && r > -2
    if x <= CAP - 1 && x > -1 then x else -1

let f6 (x: int) : int =
    ensure fun r -> CAP - 1 >= r && -2 < r
    if CAP - 1 >= x && -1 < x then x else -1

let f7 (x: int) : int =
    ensure fun r -> r >= -1 && r <= 2047
    if x >= 0 && x <= 2047 then x else -1

let f8 (x: int) : int =
    ensure fun r -> 2047 >= r && -1 <= r
    if 2047 >= x && 0 <= x then x else -1

let checkAll (x: int) : int =
    let a1 = f1 x + 1
    let a2 = f2 x + 1
    let a3 = f3 x + 1
    let a4 = f4 x + 1
    let a5 = f5 x + 1
    let a6 = f6 x + 1
    let a7 = f7 x + 1
    let a8 = f8 x + 1
    prove (0 <= a1 && a1 <= CAP && 0 <= a2 && a2 <= CAP && 0 <= a3 && a3 <= CAP && 0 <= a4 && a4 <= CAP)
    prove (0 <= a5 && a5 <= CAP && 0 <= a6 && a6 <= CAP && 0 <= a7 && a7 <= CAP && 0 <= a8 && a8 <= CAP)
    a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8

[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Pass "RT2A_13_egraph_comm_congruence_late_eq" @'
module Rt2a13
prove lateEqComm (a: int) (b: int) (x: int) =
    require ((a &&& b) = 5 && a = x)
    ensure ((b &&& x) = 5)
[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Pass "RT2A_14_compound_lit_neg_div_shr" @'
module Rt2a14
let literal NEG_SHIFT = -(1 <<< 4)
let literal QUOT_SHR = (100 / 4) >>> 1
prove neg_and_quot =
    ensure (NEG_SHIFT = -16 && QUOT_SHR = 12)
[<EntryPoint>]
let main (_: string array) : int = 0
'@

    # @spec-test: diag.literal-definition.not-constant@0087
    Test-Reject "RT2A_15_neg_lit_div_zero_no_bogus_proof" @'
module Rt2a15
let literal BAD_DIV = 10 / 0
prove bogus =
    ensure (BAD_DIV = 10)
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CLEF4015"

    Test-Pass "RT2A_16_nested_elif_in_while_cond_mut" @'
module Rt2a16
let nestedCond (n: int) (arr: int array) : int =
    require (0 <= n && n <= arr.Length)
    ensure fun r -> -1 <= r && r <= 100
    let mutable best = -1
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n && -1 <= best && best <= 100)
        decreases (n - i)
        let v = arr.[i]
        if v >= 0 then
            let c = if v > 100 then 100 elif v < 0 then 0 else v
            best <- c
        i <- i + 1
    best
[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Reject "RT2A_17_neg_elif_arm_can_be_zero" @'
module Rt2a17
let badDiv (k: int) : int =
    let d =
        if k < 0 then -1
        elif k = 0 then 0
        else k
    prove (d <> 0)
    0
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Pass "RT2A_18_reversed_off_bounds_bitset_0_63" @'
module Rt2a18
prove rev_bitset (mask: int) (off: int) =
    require (63 >= off && off >= 0)
    ensure (1 = ((((mask ||| (1 <<< off)) >>> off) &&& 1)))
[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Pass "RT2A_19_dead_elif_arm_pruned_soundly" @'
module Rt2a19
let deadElif (n: int) : int =
    require (n > 0)
    ensure fun r -> 1 <= r && r <= 10
    let y =
        if n < 0 then 99999
        elif n <= 10 then n
        else 10
    y
[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Reject "RT2A_20_neg_live_arm_not_pruned" @'
module Rt2a20
let liveElif (n: int) : int =
    require (n >= 0)
    ensure fun r -> 1 <= r && r <= 10
    let y =
        if n = 0 then 99999
        elif n <= 10 then n
        else 10
    y
[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Write-Host ""
    Write-Host "Phase 2A Red-Team Summary: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
}
