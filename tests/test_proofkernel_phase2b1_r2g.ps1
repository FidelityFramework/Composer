param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_p2b1_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Test-Pass([string]$Name, [string]$Code, [string]$ExpectedOut = $null, [string]$ExpectedIrRegex = $null) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $irFile  = Join-Path $tmp "$Name.mlir"
    $exeFile = Join-Path $tmp "$Name.exe"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))

    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    if ($rAn.ExitCode -ne 0) {
        Assert-Check $Name $false "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
        return
    }
    if ($null -ne $ExpectedIrRegex -or $null -ne $ExpectedOut) {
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
        if ($null -ne $ExpectedIrRegex -and -not ($irText -match $ExpectedIrRegex)) {
            Assert-Check $Name $false "MLIR missing expected pattern /$ExpectedIrRegex/"
            return
        }
    }
    if ($null -ne $ExpectedOut) {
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
    # Group 1: QF_LRA Floating-Point & float<'u> Reasoning (P2B1_01 .. P2B1_09)
    # =========================================================================

    Test-Pass "P2B1_01_float_linear_interval_and_nofastmath" @'
module P2b101

let halfShift (x: float) : float =
    require (0.0 <= x && x <= 1.0)
    ensure fun r -> 0.5 <= r && r <= 1.5
    0.5 * x + 0.5

let complement (x: float) : float =
    require (0.0 <= x && x <= 1.0)
    ensure fun r -> 0.0 <= r && r <= 1.0
    1.0 - x

let doubleUnit (x: float) : float =
    require (0.0 <= x && x <= 1.0)
    ensure fun r -> 0.0 <= r && r <= 2.0
    x + x

[<EntryPoint>]
let main (_: string array) : int =
    let a = halfShift 0.5
    let b = complement 0.25
    let c = doubleUnit 0.75
    Console.writeln (Format.int (int ((a + b + c) * 100.0)))
    0
'@ "300" "clef\.t4_no_fastmath = true"

    Test-Pass "P2B1_02_float_uom_physics_div" @'
module P2b102

[<Measure>] type m
[<Measure>] type s

let avgSpeed (d: float<m>) (t: float<s>) : float<m/s> =
    require (d >= 0.0<m> && t > 0.0<s>)
    ensure fun v -> v >= 0.0<m/s>
    let v = d / t
    prove (v >= 0.0<m/s>)
    v

[<EntryPoint>]
let main (_: string array) : int =
    let v = avgSpeed 100.0<m> 4.0<s>
    Console.writeln (Format.int (int v))
    0
'@ "25" "clef\.t4_no_fastmath = true"

    Test-Pass "P2B1_03_float_if_elif_clamp_join" @'
module P2b103

let clamp01 (x: float) : float =
    ensure fun r -> 0.0 <= r && r <= 1.0
    if x < 0.0 then 0.0
    elif x > 1.0 then 1.0
    else x

let absF (x: float) : float =
    ensure fun r -> r >= 0.0
    if x < 0.0 then -x else x

[<EntryPoint>]
let main (_: string array) : int =
    let s = clamp01 (-0.5) + clamp01 0.5 + clamp01 2.5 + absF (-3.5)
    Console.writeln (Format.int (int (s * 10.0)))
    0
'@ "50"

    Test-Pass "P2B1_04_float_strict_open_bounds_and_sin9" @'
module P2b104

let openUnit (x: float) (y: float) : float =
    require (0.0 < x && x < 1.0 && 0.0 < y && y < 1.0)
    ensure fun r -> r > 0.0
    prove (x > 0.0 && 0.0 < x && x <> 0.0 && 0.0 <> x)
    prove (x < 1.0 && 1.0 > x && x + y > 0.0 && x + y < 2.0 && y + x < 2.0)
    let inv = 1.0 / x
    prove (inv > 0.0)
    inv

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (int (openUnit 0.5 0.25)))
    0
'@ "2"

    Test-Pass "P2B1_05_float_relational_and_diff" @'
module P2b105

let transitivity (a: float) (b: float) (c: float) : float =
    require (a <= b && b <= c)
    prove (a <= c && c >= a)
    c - a

let boundedDiff (x: float) (y: float) : float =
    require (0.25 <= x && x <= 0.75 && 0.25 <= y && y <= 0.75)
    ensure fun r -> -0.5 <= r && r <= 0.5
    x - y

[<EntryPoint>]
let main (_: string array) : int =
    let t = transitivity 1.0 2.5 4.0
    let d = boundedDiff 0.75 0.25
    Console.writeln (Format.int (int ((t + d) * 10.0)))
    0
'@ "35"

    Test-Reject "P2B1_06_neg_float_strict_not_integer_step" @'
module P2b106
let bad (x: float) : float =
    require (0.0 < x)
    prove (x >= 1.0)
    x
'@ "CCS8483"

    Test-Reject "P2B1_07_neg_float_unguarded_div" @'
module P2b107
let badDiv (x: float) (y: float) : float =
    require (x >= 0.0)
    prove (x / y >= 0.0)
    x
'@ "CCS8481"

    Test-Reject "P2B1_08_neg_float_refuted_bound" @'
module P2b108
let badBound (x: float) : float =
    require (0.0 <= x && x <= 1.0)
    prove (x >= 2.0)
    x
'@ "CCS8482"

    Test-Reject "P2B1_09_neg_float_strict_tiny_step" @'
module P2b109
let badTiny (x: float) : float =
    require (0.0 < x)
    prove (x >= 0.000001)
    x
'@ "CCS8483"

    # =========================================================================
    # Group 2: Targeted Array Frame Reasoning (P2B1_10 .. P2B1_16)
    # =========================================================================

    Test-Pass "P2B1_10_distinct_const_indices_preserved" @'
module P2b110

let frameConsts () : int =
    let a : int array = Array.zeroCreate 4
    a.[0] <- 5
    a.[1] <- 9
    a.[2] <- -3
    prove (a.[0] = 5 && a.[1] = 9 && a.[2] = -3)
    a.[0] + a.[1] + a.[2]

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (frameConsts ()))
    0
'@ "11"

    Test-Pass "P2B1_11_distinct_sym_indices_preserved" @'
module P2b111

let frameSym (a: int array) (k: int) (j: int) : int =
    require (a.Length >= 4 && 0 <= k && k < j && j < a.Length && a.[k] >= 10)
    ensure fun r -> r >= 10
    a.[j] <- -5
    prove (a.[k] >= 10 && a.[j] = -5)
    a.[k]

[<EntryPoint>]
let main (_: string array) : int =
    let a : int array = Array.zeroCreate 4
    a.[1] <- 42
    Console.writeln (Format.int (frameSym a 1 3))
    0
'@ "42"

    Test-Pass "P2B1_12_distinct_local_arrays_preserved" @'
module P2b112

let frameDisjointLocals () : int =
    let a : int array = Array.zeroCreate 4
    let b : int array = Array.zeroCreate 4
    a.[0] <- 7
    b.[0] <- 11
    a.[0] <- -99
    prove (b.[0] = 11 && a.[0] = -99)
    b.[0]

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (frameDisjointLocals ()))
    0
'@ "11"

    Test-Reject "P2B1_13_neg_same_index_overwrite_invalidates" @'
module P2b113
let badOverwrite () : int =
    let a : int array = Array.zeroCreate 4
    a.[0] <- 5
    a.[0] <- -1
    prove (a.[0] >= 0)
    a.[0]
'@ "CCS8482"

    Test-Reject "P2B1_14_neg_may_alias_index_invalidates" @'
module P2b114
let badMayAliasIdx (a: int array) (k: int) (j: int) : int =
    require (a.Length >= 4 && 0 <= k && k < a.Length && 0 <= j && j < a.Length && a.[k] >= 0)
    a.[j] <- -1
    prove (a.[k] >= 0)
    a.[k]
'@ "CCS8483"

    Test-Reject "P2B1_15_neg_param_arrays_may_alias" @'
module P2b115
let badParamAlias (a: int array) (b: int array) : int =
    require (a.Length >= 2 && b.Length >= 2 && b.[0] >= 0)
    a.[0] <- -1
    prove (b.[0] >= 0)
    b.[0]
'@ "CCS8483"

    Test-Reject "P2B1_16_neg_local_alias_invalidates" @'
module P2b116
let badLocalAlias () : int =
    let a : int array = Array.zeroCreate 4
    let b = a
    b.[0] <- 10
    a.[0] <- -5
    prove (b.[0] >= 0)
    b.[0]
'@ "CCS8482|CCS8483"

    # =========================================================================
    # Group 3: Nested & Loop-Preserved Quantifiers (P2B1_17 .. P2B1_24)
    # =========================================================================

    Test-Pass "P2B1_17_nested_forall_symbolic_2d" @'
module P2b117

let nestedSymArith (n: int) (m: int) : int =
    require (n >= 0 && m >= 0)
    prove (for i in 0 .. n -> for j in 0 .. m -> i >= 0 && j >= 0 && i + j >= 0)
    n + m

let nested2dPremise (a: int array) (b: int array) (n: int) (m: int) (r: int) (c: int) : int =
    require (n > 0 && m > 0 && a.Length >= n && b.Length >= m)
    require (0 <= r && r < n && 0 <= c && c < m)
    require (for i in 0 .. n - 1 -> for j in 0 .. m - 1 -> a.[i] + b.[j] >= 0)
    prove (a.[r] + b.[c] >= 0)
    a.[r] + b.[c]

let nested2dBounded (a: int array) (b: int array) (n: int) (m: int) (r: int) (c: int) : int =
    require (n > 0 && m > 0 && a.Length >= n && b.Length >= m)
    require (0 <= r && r < n && 0 <= c && c < m)
    require (for i in 0 .. n - 1 -> for j in 0 .. m - 1 -> a.[i] >= -1000 && a.[i] <= 1000 && b.[j] >= -1000 && b.[j] <= 1000 && a.[i] + b.[j] >= 0)
    ensure fun res -> res >= 0
    a.[r] + b.[c]

[<EntryPoint>]
let main (_: string array) : int =
    let a : int array = Array.zeroCreate 2
    let b : int array = Array.zeroCreate 2
    a.[1] <- 10
    b.[1] <- 5
    Console.writeln (Format.int (nestedSymArith 2 3 + nested2dPremise a b 2 2 1 1 + nested2dBounded a b 2 2 1 1))
    0
'@ "35"

    Test-Pass "P2B1_18_nested_forall_bounded_concrete" @'
module P2b118

prove nested_squares =
    for i in 0 .. 4 -> for j in 0 .. 4 -> i * i + j * j >= 0

prove nested_triangular =
    for i in 0 .. 3 -> for j in i .. 3 -> j - i >= 0

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int 1)
    0
'@ "1"

    Test-Pass "P2B1_19_for_loop_preserved_forall_array_init" @'
module P2b119

let fillFor (a: int array) (n: int) : int =
    require (n > 0 && a.Length >= n)
    ensure (for k in 0 .. n - 1 -> a.[k] >= 1)
    for i = 0 to n - 1 do
        invariant (for k in 0 .. i - 1 -> a.[k] >= 1)
        a.[i] <- i + 1
    prove (a.[0] >= 1)
    a.[0]

[<EntryPoint>]
let main (_: string array) : int =
    let a : int array = Array.zeroCreate 5
    let r = fillFor a 5
    Console.writeln (Format.int (r + a.[4]))
    0
'@ "6"

    Test-Pass "P2B1_20_while_loop_preserved_forall_array_init" @'
module P2b120

let fillWhile (a: int array) (n: int) : int =
    require (n > 0 && a.Length >= n)
    ensure fun r -> r >= 1
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n)
        invariant (for k in 0 .. i - 1 -> a.[k] >= 1)
        decreases (n - i)
        a.[i] <- i + 1
        i <- i + 1
    prove (for k in 0 .. n - 1 -> a.[k] >= 1)
    a.[n - 1]

[<EntryPoint>]
let main (_: string array) : int =
    let a : int array = Array.zeroCreate 6
    Console.writeln (Format.int (fillWhile a 6))
    0
'@ "6"

    Test-Pass "P2B1_21_loop_preserved_forall_disjoint_locals" @'
module P2b121

let copyPlusOne (n: int) : int =
    require (n > 0 && n <= 8)
    ensure fun r -> r >= 6
    let b : int array = Array.zeroCreate 8
    let a : int array = Array.zeroCreate 8
    let mutable j = 0
    while j < n do
        invariant (0 <= j && j <= n)
        invariant (for k in 0 .. j - 1 -> b.[k] >= 5 && b.[k] <= 100)
        decreases (n - j)
        b.[j] <- 5 + j
        j <- j + 1
    prove (for k in 0 .. n - 1 -> b.[k] >= 5 && b.[k] <= 100)
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n)
        invariant (for k in 0 .. i - 1 -> a.[k] >= 6)
        decreases (n - i)
        a.[i] <- b.[i] + 1
        i <- i + 1
    prove (for k in 0 .. n - 1 -> a.[k] >= 6)
    a.[0]

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (copyPlusOne 4))
    0
'@ "6"

    Test-Reject "P2B1_22_neg_nested_forall_refuted" @'
module P2b122
prove bad_nested =
    for i in 0 .. 3 -> for j in 0 .. 3 -> i + j < 5
'@ "CCS8482"

    Test-Reject "P2B1_23_neg_loop_forall_bad_write" @'
module P2b123
let badFill (a: int array) (n: int) : int =
    require (n > 0 && a.Length >= n)
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n)
        invariant (for k in 0 .. i - 1 -> a.[k] >= 0)
        a.[i] <- -1
        i <- i + 1
    0
'@ "CCS8482|CCS8483"

    Test-Reject "P2B1_24_neg_loop_forall_clobbers_prefix" @'
module P2b124
let badClobber (a: int array) (n: int) : int =
    require (n > 0 && a.Length >= n)
    let mutable i = 0
    while i < n do
        invariant (0 <= i && i <= n)
        invariant (for k in 0 .. i - 1 -> a.[k] >= 0)
        a.[i] <- 1
        if i > 0 then a.[0] <- -5
        i <- i + 1
    0
'@ "CCS8482|CCS8483"

    Write-Host ""
    Write-Host "Phase 2B-1 R2G Summary: $passed/$($passed + $failed) passed, $failed failed."
    if ($failed -gt 0) { exit 1 }
} finally {
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
}
