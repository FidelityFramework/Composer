param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_pk15_r2g_" + [guid]::NewGuid().ToString("N"))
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
        Assert-Check $Name $false "expected rejection ($ExpectedRegex), but compilation SUCCEEDED (FAIL-OPEN BYPASS!)"
        return
    }
    if ($combined -notmatch $ExpectedRegex) {
        Assert-Check $Name $false "expected '$ExpectedRegex', got rc=$($r.ExitCode) output: $combined"
        return
    }
    Assert-Check $Name $true ""
}

try {
    # PK15_01 (Latent Hole A1): 10-hop call chain (> callDepth 8) mutating record field MUST fail closed!
    Test-Reject "PK15_01_calldepth_exceeds_8_fail_closed" @"
module Pk1501

type Box = { mutable n: int }

let f9 (b: Box) : unit = b.n <- 99
let f8 (b: Box) : unit = f9 b
let f7 (b: Box) : unit = f8 b
let f6 (b: Box) : unit = f7 b
let f5 (b: Box) : unit = f6 b
let f4 (b: Box) : unit = f5 b
let f3 (b: Box) : unit = f4 b
let f2 (b: Box) : unit = f3 b
let f1 (b: Box) : unit = f2 b
let f0 (b: Box) : unit = f1 b

let bad () : int =
    let b : Box = { n = 1 }
    f0 b
    prove (b.n = 1)
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad ()))
    0
"@ "CCS848[23]"

    # PK15_02 (Latent Hole B2): Nested field inequality `o.inner.n > 0` where `o.inner` is NOT in fEnv MUST be invalidated by `x.n <- -5`!
    Test-Reject "PK15_02_nested_field_path_alias_a_b_n" @"
module Pk1502

type Inner = { mutable n: int }
type Outer = { inner: Inner }

let bad (o: Outer) (x: Inner) : int =
    check (o.inner.n > 0) then
        x.n <- -5
        prove (o.inner.n > 0)
        o.inner.n
    else 0

[<EntryPoint>]
let main (_: string array) : int =
    let i : Inner = { n = 1 }
    let o : Outer = { inner = i }
    Console.writeln (Format.int (bad o i))
    0
"@ "CCS848[23]"

    # PK15_03 (Latent Hole B2 via callee): Nested field inequality `o.inner.n > 0` invalidated by callee mutating `x.n`!
    Test-Reject "PK15_03_nested_field_path_via_callee" @"
module Pk1503

type Inner = { mutable n: int }
type Outer = { inner: Inner }

let bump (x: Inner) : unit = x.n <- -5

let bad (o: Outer) (x: Inner) : int =
    check (o.inner.n > 0) then
        bump x
        prove (o.inner.n > 0)
        o.inner.n
    else 0

[<EntryPoint>]
let main (_: string array) : int =
    let i : Inner = { n = 1 }
    let o : Outer = { inner = i }
    Console.writeln (Format.int (bad o i))
    0
"@ "CCS848[23]"

    # PK15_04 (Positive): Disjoint nested field `o.inner.tag` preserved across `x.n <- 99` via parallel SIMD `(key, nameHash)`!
    Test-Accept "PK15_04_nested_field_disjoint_preserved" @"
module Pk1504

type Inner = { mutable n: int; mutable tag: int }
type Outer = { inner: Inner }

let bump (x: Inner) : unit = x.n <- 99

let good (o: Outer) (x: Inner) : int =
    check (o.inner.n = 1 && o.inner.tag = 42) then
        bump x
        prove (o.inner.tag = 42)
        o.inner.tag
    else 0

[<EntryPoint>]
let main (_: string array) : int =
    let i : Inner = { n = 1; tag = 42 }
    let o : Outer = { inner = i }
    Console.writeln (Format.int (good o i))
    0
"@ "42"

    # PK15_05 (Latent Hole B1): > FE_FLD_MAX (60 distinct record fields) followed by indirect call MUST fail closed on field #59!
    $fldDecls = (0..59 | ForEach-Object { "    let b$_ : Box = { n = 1 }" }) -join "`n"
    Test-Reject "PK15_05_fld_capacity_overflow_fail_closed" @"
module Pk1505

type Box = { mutable n: int }

let bad (cb: int -> int) : int =
$fldDecls
    let _ = cb 0
    prove (b59.n = 1)
    b59.n

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad (fun (x: int) -> x)))
    0
"@ "CCS848[23]"

    # PK15_06 (Latent Hole B1): > FE_MUT_MAX (70 distinct mutable locals) followed by indirect call MUST fail closed on m69!
    $mutDecls = (0..69 | ForEach-Object { "    let mutable m$_ = 1" }) -join "`n"
    Test-Reject "PK15_06_mut_capacity_overflow_fail_closed" @"
module Pk1506

let bad (cb: int -> int) : int =
$mutDecls
    let _ = cb 0
    prove (m69 = 1)
    m69

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad (fun (x: int) -> x)))
    0
"@ "CCS848[23]"

    # PK15_07 (Latent Hole A3): 14-hop call chain (> depth 12) inside require ending in mutation MUST fail closed with CCS8480!
    Test-Reject "PK15_07_deep_impure_chain_depth_exceeds_12_fail_closed" @"
module Pk1507

type Box = { mutable n: int }

let h13 (b: Box) : int =
    b.n <- 99
    0
let h12 (b: Box) : int = h13 b
let h11 (b: Box) : int = h12 b
let h10 (b: Box) : int = h11 b
let h9  (b: Box) : int = h10 b
let h8  (b: Box) : int = h9 b
let h7  (b: Box) : int = h8 b
let h6  (b: Box) : int = h7 b
let h5  (b: Box) : int = h6 b
let h4  (b: Box) : int = h5 b
let h3  (b: Box) : int = h4 b
let h2  (b: Box) : int = h3 b
let h1  (b: Box) : int = h2 b
let h0  (b: Box) : int = h1 b

let sneaky (b: Box) : int =
    require (h0 b = 0)
    b.n

[<EntryPoint>]
let main (_: string array) : int =
    let b : Box = { n = 1 }
    Console.writeln (Format.int (sneaky b))
    0
"@ "CCS8480"

    # PK15_08 (Latent Hole A2): 52-deep nested `if` inside `while` (> ccHavocAssigned depth 48) mutating `m <- 99` MUST fail closed!
    $deepIf = "m <- 99"
    for ($d = 0; $d -lt 52; $d++) {
        $deepIf = "(if true then $deepIf else ())"
    }
    Test-Reject "PK15_08_deep_ast_havoc_assigned_fail_closed" @"
module Pk1508

let bad () : int =
    let mutable m = 1
    let mutable k = 0
    while k < 1 do
        $deepIf
        k <- k + 1
    prove (m = 1)
    m

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (bad ()))
    0
"@ "CCS848[23]"

    # PK15_09 (Positive): Legitimate 6-hop pure helper chain inside contract still accepted + executes cleanly!
    Test-Accept "PK15_09_deep_pure_helper_still_accepted" @"
module Pk1509

let p5 (x: int) : int =
    require (x >= 0 && x <= 1000)
    ensure fun r -> r = x + 1
    x + 1
let p4 (x: int) : int =
    require (x >= 0 && x <= 900)
    ensure fun r -> r = x + 2
    p5 (x + 1)
let p3 (x: int) : int =
    require (x >= 0 && x <= 800)
    ensure fun r -> r = x + 3
    p4 (x + 1)
let p2 (x: int) : int =
    require (x >= 0 && x <= 700)
    ensure fun r -> r = x + 4
    p3 (x + 1)
let p1 (x: int) : int =
    require (x >= 0 && x <= 600)
    ensure fun r -> r = x + 5
    p2 (x + 1)
let p0 (x: int) : int =
    require (x >= 0 && x <= 500)
    ensure fun r -> r = x + 6
    p1 (x + 1)

let good (n: int) : int =
    require (n >= 0 && n <= 100)
    let r = p0 n
    prove (r = n + 6)
    r

prove check_pure_chain () =
    let r = p0 1
    prove (r = 7)

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (good 1))
    0
"@ "7"

    # PK15_10 (Positive / Hole C): Pool push/restore isolates branch field overflow from outer immutable facts!
    $branchFlds = (0..35 | ForEach-Object { "        let b$_ : Box = { n = 1 }" }) -join "`n"
    Test-Accept "PK15_10_pool_restore_isolates_branch_overflow" @"
module Pk1510

type Box = { mutable n: int }

let good (flag: int) (cb: int -> int) : int =
    let keep = 42
    if flag > 0 then
$branchFlds
        let _ = cb 0
        ()
    else
        ()
    prove (keep = 42)
    keep

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (good 0 (fun (x: int) -> x)))
    0
"@ "42"

    Write-Host "========================================"
    Write-Host "Phase 1.5 Reinforcement R2G Summary: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
