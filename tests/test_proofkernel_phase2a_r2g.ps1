param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_p2a_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Test-Pass([string]$Name, [string]$Code, [string]$ExpectedOut = $null) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $irFile  = Join-Path $tmp "$Name.mlir"
    $exeFile = Join-Path $tmp "$Name.exe"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))

    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    if ($rAn.ExitCode -ne 0) {
        Assert-Check $Name $false "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
        return
    }
    if ($null -ne $ExpectedOut) {
        $rIr = Run-Proc $ClefExe @("compile", $srcFile, "--emit-ir", "-o", $irFile)
        if ($rIr.ExitCode -ne 0) {
            Assert-Check $Name $false "emit-ir failed: $($rIr.Stderr)"
            return
        }
        $irText = [System.IO.File]::ReadAllText($irFile)
        if ($irText -match "unrealized_conversion_cast") {
            Assert-Check $Name $false "unrealized_conversion_cast found in MLIR"
            return
        }
        $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
        if ($rBin.ExitCode -ne 0) {
            Assert-Check $Name $false "native compile failed: $($rBin.Stderr)"
            return
        }
        $rRun = Run-Proc $exeFile @()
        $actual = $rRun.Stdout.Trim().Replace("`r`n", "`n")
        $exp = $ExpectedOut.Trim().Replace("`r`n", "`n")
        Assert-Check $Name ($rRun.ExitCode -eq 0 -and $actual -eq $exp) "exit=$($rRun.ExitCode) expected='$exp' actual='$actual'"
    } else {
        Assert-Check $Name $true ""
    }
}

function Test-Reject([string]$Name, [string]$Code, [string]$ExpectedCodePattern) {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--diag-format", "json")
    $combined = "$($r.Stdout)`n$($r.Stderr)"
    $ok = ($r.ExitCode -ne 0) -and ($combined -match $ExpectedCodePattern)
    Assert-Check $Name $ok "expected rc!=0 & /$ExpectedCodePattern/, got rc=$($r.ExitCode): $combined"
}

try {
    # =========================================================================
    # Group 1: Chained if / elif / else Interval Joins (P2A_01 .. P2A_04)
    # =========================================================================

    Test-Pass "P2A_01_elif_clamp_interval" @'
module P2a01
let clamp16 (a: int) : int =
    ensure fun r -> 0 <= r && r <= 16
    let x =
        if a < 0 then 0
        elif a <= 16 then a
        else 16
    x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (clamp16 (-5) * 10000 + clamp16 7 * 100 + clamp16 99))
    0
'@ "716"

    Test-Pass "P2A_02_elif_4arm_neq0_div" @'
module P2a02
let safeDiv (k: int) : int =
    let d =
        if k < -5 then -1
        elif k < 0 then -2
        elif k = 0 then 1
        else k
    prove (d <> 0)
    100 / d

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (safeDiv (-10) + safeDiv (-1) + safeDiv 0 + safeDiv 5))
    0
'@ "-30"

    Test-Pass "P2A_03_elif_classify_meta_dogfood" @'
module P2a03
let clampMeta (armCnt: int) : int =
    ensure fun r -> 0 <= r && r <= 255
    let meta = if armCnt > 255 then 255 elif armCnt < 0 then 0 else armCnt
    meta

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (clampMeta (-1) * 1000000 + clampMeta 42 * 1000 + clampMeta 300))
    0
'@ "42255"

    Test-Reject "P2A_04_neg_elif_unbounded_arm" @'
module P2a04
let badClamp (a: int) : int =
    ensure fun r -> 0 <= r && r <= 16
    let x =
        if a < 0 then 0
        elif a <= 16 then a
        else a
    x

[<EntryPoint>]
let main (_: string array) : int = badClamp 5
'@ "CCS848[23]"

    # =========================================================================
    # Group 2: Conditional Mutable-Update Joins Inside Loops (P2A_05 .. P2A_08)
    # =========================================================================

    Test-Pass "P2A_05_loop_1arm_cond_mut_join" @'
module P2a05
let findIdx (arr: int array) (cnt: int) (needle: int) : int =
    require (cnt > 0 && cnt <= arr.Length)
    ensure fun r -> r >= -1 && r < cnt
    let mutable found = -1
    let mutable i = 0
    while i < cnt do
        invariant (0 <= i && i <= cnt && found >= -1 && found < cnt)
        decreases (cnt - i)
        if arr.[i] = needle then
            found <- i
        i <- i + 1
    found

[<EntryPoint>]
let main (_: string array) : int =
    let a = [| 10; 20; 30; 40 |]
    Console.writeln (Format.int (findIdx a 4 30 * 10 + findIdx a 4 99))
    0
'@ "19"

    Test-Pass "P2A_06_loop_2arm_cond_mut_join" @'
module P2a06
let pickBounded (n: int) (flag: int) : int =
    require (0 <= n && n <= 10)
    ensure fun r -> 0 <= r && r <= 10
    let mutable acc = 0
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n && 0 <= acc && acc <= 10)
        decreases (n - i)
        if (i + flag) % 2 = 0 then
            acc <- i
        else
            acc <- 10 - i
        i <- i + 1
    acc

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (pickBounded 5 1))
    0
'@ "6"

    Test-Reject "P2A_07_neg_loop_1arm_oob_update" @'
module P2a07
let badFind (arr: int array) (cnt: int) (needle: int) : int =
    require (cnt > 0 && cnt <= arr.Length)
    ensure fun r -> r >= -1 && r < cnt
    let mutable found = -1
    let mutable i = 0
    while i < cnt do
        invariant (0 <= i && i <= cnt && found >= -1 && found < cnt)
        decreases (cnt - i)
        if arr.[i] = needle then
            found <- i + 1
        i <- i + 1
    found

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Reject "P2A_08_neg_loop_1arm_unknown_rhs" @'
module P2a08
let badUnk (cnt: int) (unk: int) : int =
    require (cnt > 0)
    ensure fun r -> r >= -1
    let mutable found = -1
    let mutable i = 0
    while i < cnt do
        invariant (0 <= i && i <= cnt && found >= -1)
        decreases (cnt - i)
        if i = 0 then
            found <- unk
        i <- i + 1
    found

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    # =========================================================================
    # Group 3: Compound Bitwise & Arithmetic [<Literal>] Folding (P2A_09..P2A_12)
    # =========================================================================

    Test-Pass "P2A_09_compound_literal_bitmask" @'
module P2a09
let [<Literal>] BASE_OFF = 16
let [<Literal>] FLAG_MASK = (1 <<< 28) ||| 15
let [<Literal>] DERIVED_CAP = (BASE_OFF + 4) * 2

prove lit_fold_ok =
    ensure (FLAG_MASK = 268435471 && DERIVED_CAP = 40)

let maskIt (x: int) : int =
    require (0 <= x && x < DERIVED_CAP)
    ensure fun r -> r >= 0 && r < DERIVED_CAP
    x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (FLAG_MASK + maskIt 39))
    0
'@ "268435510"

    Test-Pass "P2A_10_compound_literal_in_match_pattern" @'
module P2a10
let [<Literal>] M_LOW = (1 <<< 4) - 1
let [<Literal>] M_NEXT = (M_LOW &&& 7) ^^^ 8
let [<Literal>] M_HI = (M_LOW + M_NEXT) % 25

let classify (x: int) : int =
    match x with
    | M_LOW | M_NEXT -> 10
    | M_HI -> 20
    | _ -> 30

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (classify 15 * 1000 + classify 5 * 10 + classify 99))
    0
'@ "10230"

    Test-Pass "P2A_11_chained_literal_exprs" @'
module P2a11
let [<Literal>] A = 16
let [<Literal>] B = A <<< 2
let [<Literal>] C = B ||| (A - 1)
let [<Literal>] D = (~~~0) &&& C

prove chained_lit_eq =
    ensure (A = 16 && B = 64 && C = 79 && D = 79)

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int D)
    0
'@ "79"

    Test-Reject "P2A_12_neg_wrong_compound_literal_prove" @'
module P2a12
let [<Literal>] FLAG_MASK = (1 <<< 28) ||| 15

prove wrong_lit =
    ensure (FLAG_MASK = 15)

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS8482"

    # =========================================================================
    # Group 4: Canonical Equivalence & Cardinal Sin #9 Cure (P2A_13 .. P2A_22)
    # =========================================================================

    Test-Pass "P2A_13_literal_strict_bound_invariance" @'
module P2a13
let [<Literal>] SYM_CAP = 2048

let allocA (sym: int array) : int =
    require (sym.Length >= 1)
    ensure fun r -> r >= -1 && r < SYM_CAP
    let cnt = sym.[0]
    if cnt >= 0 && cnt < SYM_CAP then
        sym.[0] <- cnt + 1
        cnt
    else -1

let allocB (sym: int array) : int =
    require (sym.Length >= 1)
    ensure fun r -> -1 <= r && SYM_CAP > r
    let cnt = sym.[0]
    if 0 <= cnt && SYM_CAP > cnt then
        sym.[0] <- cnt + 1
        cnt
    else -1

let allocC (sym: int array) : int =
    require (sym.Length >= 1)
    ensure fun r -> r >= -1 && r <= SYM_CAP - 1
    let cnt = sym.[0]
    if cnt >= 0 && cnt <= SYM_CAP - 1 then
        sym.[0] <- cnt + 1
        cnt
    else -1

let useAllocs (sym: int array) : int =
    require (sym.Length >= 1)
    let a = allocA sym
    let b = allocB sym
    let c = allocC sym
    prove (a >= -1 && a <= 2047 && -1 <= a && SYM_CAP > a)
    prove (b >= -1 && b < SYM_CAP && b <= SYM_CAP - 1)
    prove (c >= -1 && c < SYM_CAP && SYM_CAP > c)
    a + b + c

[<EntryPoint>]
let main (_: string array) : int =
    let s = [| 0 |]
    Console.writeln (Format.int (useAllocs s))
    0
'@ "3"

    Test-Pass "P2A_14_callee_ensure_conj_and_flipped_inline" @'
module P2a14
let [<Literal>] CAP = 100

let boundedFn (x: int) : int =
    ensure fun r -> -1 <= r && CAP > r
    if x >= 0 && x < CAP then x else -1

let callerInline (x: int) : int =
    let y = (boundedFn x) + 1
    prove (0 <= y && y <= CAP)
    y

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (callerInline 41 * 10 + callerInline 500))
    0
'@ "420"

    Test-Pass "P2A_15_commutative_op_invariance" @'
module P2a15
prove comm_all (a: int) (b: int) (c: int) =
    require ((a + b) <= c && (a * b) <= c && ((a &&& b) = 3) && ((a ||| b) = 7) && ((a ^^^ b) = 4))
    ensure ((b + a) <= c && (b * a) <= c && ((b &&& a) = 3) && ((b ||| a) = 7) && ((b ^^^ a) = 4))

[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Pass "P2A_16_symbolic_bitset_0_to_63" @'
module P2a16
prove an_or_bitmask_insert_in_range (mask: int) (off: int) =
    require (0 <= off && off <= 63)
    ensure ((((mask ||| (1 <<< off)) >>> off) &&& 1) = 1 && ((((1 <<< off) ||| mask) >>> off) &&& 1) = 1 && (((1 <<< off) >>> off) &&& 1) = 1)

[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Pass "P2A_17_def_submask_projection_dogfood" @'
module P2a17
prove selw_submask_dogfood (wWord: int) (dp: int) (rsn: int) (meta: int) (planIdx1: int) =
    require (0 <= wWord && wWord <= 511 && 0 <= dp && dp <= 15 && 0 <= rsn && rsn <= 15 && 0 <= meta && meta <= 255 && 0 <= planIdx1 && planIdx1 <= 65535)
    let packed = wWord ||| (dp <<< 12) ||| (rsn <<< 16) ||| (meta <<< 20) ||| (planIdx1 <<< 28)
    ensure ((packed &&& 511) = wWord && (packed &&& 255) = (wWord &&& 255) && (255 &&& packed) = (255 &&& wWord))

[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Pass "P2A_18_hyp_submask_projection" @'
module P2a18
prove hyp_submask (p: int) (w: int) =
    require ((p &&& 511) = w)
    ensure ((p &&& 255) = (w &&& 255) && (255 &&& p) = (255 &&& w))

prove hyp_submask_flipped (p: int) (w: int) =
    require (w = (511 &&& p))
    ensure ((p &&& 15) = (w &&& 15))

[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Pass "P2A_19_hyp_submask_range_collapse" @'
module P2a19
prove hyp_submask_narrow (p: int) (w: int) =
    require (0 <= w && w <= 255 && (p &&& 511) = w)
    ensure ((p &&& 255) = w)

[<EntryPoint>]
let main (_: string array) : int = 0
'@

    Test-Reject "P2A_20_neg_nonsubmask_rejected" @'
module P2a20
prove bad_supermask (p: int) (w: int) =
    require ((p &&& 255) = w)
    ensure ((p &&& 511) = (w &&& 511))

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Reject "P2A_21_neg_shift_64_rejected" @'
module P2a21
prove bad_shift_64 (mask: int) (off: int) =
    require (0 <= off && off <= 64)
    ensure ((((mask ||| (1 <<< off)) >>> off) &&& 1) = 1)

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Test-Reject "P2A_22_neg_off_by_one_literal_cap" @'
module P2a22
let [<Literal>] SYM_CAP = 2048

let badAlloc (sym: int array) : int =
    require (sym.Length >= 1)
    ensure fun r -> r >= -1 && r < SYM_CAP
    let cnt = sym.[0]
    if cnt >= 0 && cnt <= SYM_CAP then cnt else -1

[<EntryPoint>]
let main (_: string array) : int = 0
'@ "CCS848[23]"

    Write-Host ""
    Write-Host "Phase 2A R2G Summary: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
}
