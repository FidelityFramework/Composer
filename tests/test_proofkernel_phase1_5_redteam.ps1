param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_pk15_rt_" + [guid]::NewGuid().ToString("N"))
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

function Test-Accept([string]$Name, [string]$Code, [string]$ExpectedOut) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $irFile  = Join-Path $tmp "$Name.mlir"
    Set-Content -Path $srcFile -NoNewline -Value $Code

    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    if ($rAn.ExitCode -ne 0) {
        Assert-Check $Name $false "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
        return
    }
    $rIr = Run-Proc $ClefExe @("compile", $srcFile, "--emit-ir", "-o", $irFile)
    if ($rIr.ExitCode -ne 0) {
        Assert-Check $Name $false "emit-ir failed (rc=$($rIr.ExitCode)): $($rIr.Stderr)"
        return
    }
    $irText = Get-Content -Path $irFile -Raw
    if ($irText -match "unrealized_conversion_cast") {
        Assert-Check $Name $false "forbidden unrealized_conversion_cast found in MLIR"
        return
    }
    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) {
        Assert-Check $Name $false "native compile failed (rc=$($rBin.ExitCode)): $($rBin.Stderr)"
        return
    }
    $rRun = Run-Proc $exeFile @()
    $actual = $rRun.Stdout.Trim()
    if ($rRun.ExitCode -ne 0 -or $actual -ne $ExpectedOut) {
        Assert-Check $Name $false "native run rc=$($rRun.ExitCode) expected='$ExpectedOut' got='$actual'"
        return
    }
    Assert-Check $Name $true ""
}

function Test-Reject([string]$Name, [string]$Code, [string]$ExpectedRegex) {
    $srcFile = Join-Path $tmp "$Name.clef"
    Set-Content -Path $srcFile -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--diag-format", "json")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        Assert-Check $Name $false "expected rejection ($ExpectedRegex), but compilation SUCCEEDED (SOUNDNESS BYPASS!)"
        return
    }
    if ($combined -notmatch $ExpectedRegex) {
        Assert-Check $Name $false "expected '$ExpectedRegex', got rc=$($r.ExitCode) output: $combined"
        return
    }
    Assert-Check $Name $true ""
}

try {
    # PK15_RT_01: 10-hop nested local function (`CK_FN_LAMBDA`) chain > callDepth 8 MUST fail closed!
    Test-Reject "PK15_RT_01_lambda_calldepth_exceeds_8_fail_closed" @"
module Pk15Rt01

type Box = { mutable n: int }

let bad () : int =
    let b : Box = { n = 1 }
    let l9 (x: Box) : unit = x.n <- 99
    let l8 (x: Box) : unit = l9 x
    let l7 (x: Box) : unit = l8 x
    let l6 (x: Box) : unit = l7 x
    let l5 (x: Box) : unit = l6 x
    let l4 (x: Box) : unit = l5 x
    let l3 (x: Box) : unit = l4 x
    let l2 (x: Box) : unit = l3 x
    let l1 (x: Box) : unit = l2 x
    let l0 (x: Box) : unit = l1 x
    l0 b
    prove (b.n = 1)
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad ()))
    0
"@ "CCS848[23]"

    # PK15_RT_02: Array-element record field inequality invalidated by aliased `x.n <- -5`!
    Test-Reject "PK15_RT_02_array_elem_record_field_alias_ineq" @"
module Pk15Rt02

type Box = { mutable n: int }

let bad (xs: Box array) (x: Box) : int =
    require (xs.Length >= 1)
    check (xs.[0].n > 0) then
        x.n <- -5
        prove (xs.[0].n > 0)
        xs.[0].n
    else 0

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box = { n = 1 }
    let xs : Box array = [| b |]
    Console.writeln (Format.int (bad xs b))
    0
"@ "CCS848[23]"

    # PK15_RT_03: Constant-shifted nested field expression `o.inner.n + 1 > 10` invalidated by `x.n <- -5`!
    Test-Reject "PK15_RT_03_shifted_nested_field_expr_alias" @"
module Pk15Rt03

type Inner = { mutable n: int }
type Outer = { inner: Inner }

let bad (o: Outer) (x: Inner) : int =
    check (o.inner.n + 1 > 10) then
        x.n <- -5
        prove (o.inner.n + 1 > 10)
        o.inner.n
    else 0

[<EntryPoint>]
let main (_: string array) : int =
    let i : Inner = { n = 20 }
    let o : Outer = { inner = i }
    Console.writeln (Format.int (bad o i))
    0
"@ "CCS848[23]"

    # PK15_RT_04: Direct field write `x.n <- 99` after > FE_FLD_MAX (60 fields) MUST fail closed on field #59!
    $fldDecls = (0..59 | ForEach-Object { "    let b$_ : Box = { n = 1 }" }) -join "`n"
    Test-Reject "PK15_RT_04_fld_overflow_direct_assign_fail_closed" @"
module Pk15Rt04

type Box = { mutable n: int }

let bad (x: Box) : int =
$fldDecls
    x.n <- 99
    prove (b59.n = 1)
    b59.n

[<EntryPoint>]
let main (_: string array) : int =
    let x : Box = { n = 1 }
    Console.writeln (Format.int (bad x))
    0
"@ "CCS848[23]"

    # PK15_RT_05: Unary negation wrapping impure user call inside require MUST reject CCS8480 (`NK_UNARY ast.[o+2]` fix)!
    Test-Reject "PK15_RT_05_unary_neg_impure_call_in_require" @"
module Pk15Rt05

type Box = { mutable n: int }

let mutB (b: Box) : int =
    b.n <- 99
    1

let bad (b: Box) : int =
    require (-(mutB b) = -1)
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box = { n = 1 }
    Console.writeln (Format.int (bad b))
    0
"@ "CCS8480"

    # PK15_RT_06 (Positive): Contract.old self-increment + disjoint field preservation both proved + native exec!
    Test-Accept "PK15_RT_06_contract_old_self_inc_and_disjoint_preserved" @"
module Pk15Rt06

type Counter = { mutable n: int; mutable tag: int }

let inc (c: Counter) : int =
    require (c.n >= 0 && c.n <= 1000)
    ensure (c.n = Contract.old c.n + 1)
    ensure (c.tag = Contract.old c.tag)
    c.n <- c.n + 1
    c.n

[<EntryPoint>]
let main (_: string array) : int =
    let c : Counter = { n = 41; tag = 7 }
    let r = inc c
    Console.writeln (Format.int (r + c.tag))
    0
"@ "49"

    # PK15_RT_07: 50-deep nested `if` wrapping record field write inside `while` MUST fail closed!
    $deepIfFld = "b.n <- 99"
    for ($d = 0; $d -lt 50; $d++) {
        $deepIfFld = "(if true then $deepIfFld else ())"
    }
    Test-Reject "PK15_RT_07_deep_nested_if_field_write_in_while" @"
module Pk15Rt07

type Box = { mutable n: int }

let bad () : int =
    let b : Box = { n = 1 }
    let mutable k = 0
    while k < 1 do
        $deepIfFld
        k <- k + 1
    prove (b.n = 1)
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad ()))
    0
"@ "CCS848[23]"

    # PK15_RT_08 (Positive): Larger pure arithmetic helper (15 immutable lets, well below budget=512) accepted in contract!
    Test-Accept "PK15_RT_08_large_pure_helper_below_budget_accept" @"
module Pk15Rt08

let poly15 (x: int) : int =
    require (x >= 0 && x <= 100)
    ensure fun r -> r = x + 15
    let a1 = x + 1
    let a2 = a1 + 1
    let a3 = a2 + 1
    let a4 = a3 + 1
    let a5 = a4 + 1
    let a6 = a5 + 1
    let a7 = a6 + 1
    let a8 = a7 + 1
    let a9 = a8 + 1
    let a10 = a9 + 1
    let a11 = a10 + 1
    let a12 = a11 + 1
    let a13 = a12 + 1
    let a14 = a13 + 1
    a14 + 1

prove check_poly15 (x: int) =
    require (x >= 0 && x <= 100)
    let r = poly15 x
    prove (r = x + 15)

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (poly15 27))
    0
"@ "42"

    Write-Host "========================================"
    Write-Host "Phase 1.5 Reinforcement Red-Team Suite: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
