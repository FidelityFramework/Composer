param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_cls_e2e_" + [guid]::NewGuid().ToString("N"))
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

function Test-NativeAndIr([string]$Name, [string]$Code, [string]$ExpectedOut, [scriptblock]$IrCheck = $null) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $irFile  = Join-Path $tmp "$Name.mlir"
    Set-Content -Path $srcFile -NoNewline -Value $Code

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
    if ($null -ne $IrCheck) {
        $irErr = & $IrCheck $irText
        if ($irErr) {
            Assert-Check $Name $false "MLIR check failed: $irErr"
            return
        }
    }

    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) {
        Assert-Check $Name $false "native compile failed (rc=$($rBin.ExitCode)): $($rBin.Stderr)"
        return
    }
    $rRun = Run-Proc $exeFile @()
    $actual = $rRun.Stdout.Trim()
    if ($rRun.ExitCode -ne 0 -or $actual -ne $ExpectedOut) {
        Assert-Check $Name $false "native run rc=$($rRun.ExitCode) expected='$ExpectedOut' got='$actual' stderr=$($rRun.Stderr)"
        return
    }

    # Also check JSIR emission cleanly succeeds (parity with JSIR target)
    $jsirFile = Join-Path $tmp "$Name.jsir.mlir"
    $moduleFile = Join-Path $tmp "$Name.module.clef"
    Set-Content -LiteralPath $moduleFile -NoNewline -Value $Code.Replace('[<EntryPoint>]', '')
    $rJs = Run-Proc $ClefExe @("compile", $moduleFile, "--target", "jsir", "--emit-ir", "-o", $jsirFile)
    if ($rJs.ExitCode -ne 0) {
        Assert-Check $Name $false "jsir emit failed (rc=$($rJs.ExitCode)): $($rJs.Stderr)"
        return
    }

    Assert-Check $Name $true ""
}

try {
    # CLS_01: Spec §8.2 Flagship — Nested recursive named function `sumTo` (zero allocation, parameter passing)
    Test-NativeAndIr "CLS_01_nested_rec_sumTo" @"
module Cls01

let sumTo (n: int) : int =
    let rec loop (acc: int) (i: int) : int =
        if i > n then acc
        else loop (acc + i) (i + 1)
    loop 0 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (sumTo 100))
    0
"@ "5050" {
        param($ir)
        if ($ir -match "@__clef_apply_") { return "non-escaping nested fn emitted indirect apply dispatcher" }
        if ($ir -match "(?ms)func\.func @clef_sumTo\([^\)]*\)[\s\S]*?^\s*func\.return" -and ($Matches[0] -match "memref\.alloc")) {
            return "sumTo should not allocate for nested fn"
        }
        $null
    }

    # CLS_02: Nested named function capturing mutable local by reference (§2.2 + §8.2)
    Test-NativeAndIr "CLS_02_nested_mut_capture" @"
module Cls02

let run () : int =
    let mutable total = 0
    let addToTotal (x: int) : unit =
        total <- total + x
    addToTotal 10
    addToTotal 32
    total

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run ()))
    0
"@ "42" {
        param($ir)
        if ($ir -match "@__clef_apply_") { return "nested mutable capture fn should be direct, not indirect" }
        $null
    }

    # CLS_03: Multi-level nested functions — flat capture, zero linked chain (§10.2)
    Test-NativeAndIr "CLS_03_multilevel_flat" @"
module Cls03

let outer (a: int) : int =
    let mid (b: int) : int =
        let leaf (c: int) : int = a + b + c
        leaf 3
    mid 20

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (outer 10))
    0
"@ "33" {
        param($ir)
        if ($ir -match "@__clef_apply_") { return "multi-level nested direct fns should use parameter passing" }
        $null
    }

    # CLS_04: Scope-bounded stack closure passed to higher-order `applyTwice` (§3.3 + §8.1)
    Test-NativeAndIr "CLS_04_stack_closure_hof" @"
module Cls04

let applyTwice (f: int -> int) (x: int) : int = f (f x)

let demo (n: int) : int =
    applyTwice (fun x -> x + n) 10

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (demo 7))
    0
"@ "24" {
        param($ir)
        if ($ir -notmatch "func\.func @clef_demo[\s\S]*?memref\.alloca\(\) : memref<2xi64>") {
            return "expected stack allocation memref.alloca() : memref<2xi64> inside @clef_demo"
        }
        if ($ir -match "func\.func @clef_demo\([^\)]*\)[\s\S]*?^\s*func\.return" -and ($Matches[0] -match "memref\.alloc\(")) {
            return "@clef_demo must not heap-allocate non-escaping stack closure"
        }
        $null
    }

    # CLS_05: Scope-bounded stack closure capturing mutable local by reference (§2.2 + §3.3)
    Test-NativeAndIr "CLS_05_stack_closure_mut" @"
module Cls05

let applyTwice (f: int -> int) (x: int) : int = f (f x)

let countUp () : int =
    let mutable acc = 0
    let bump = fun (d: int) ->
        acc <- acc + d
        acc
    let _ = applyTwice bump 5
    acc

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (countUp ()))
    0
"@ "10" {
        param($ir)
        if ($ir -notmatch "memref\.alloca\(\) : memref<2xi64>") {
            return "expected stack-allocated closure env memref.alloca() : memref<2xi64>"
        }
        $null
    }

    # CLS_06: Spec §8.1 Flagship — Escaping closure `makeAdder` (two distinct environments)
    Test-NativeAndIr "CLS_06_escaping_makeAdder" @"
module Cls06

let makeAdder (n: int) : int -> int =
    fun x -> x + n

[<EntryPoint>]
let main (_: string array) : int =
    let f = makeAdder 10
    let g = makeAdder 100
    Console.writeln (Format.int (f 5 + g 7))
    0
"@ "122"

    # CLS_07: Escaping closure with mutable capture (`makeCounter` — two independent state cells)
    Test-NativeAndIr "CLS_07_escaping_makeCounter" @"
module Cls07

let makeCounter (start: int) : int -> int =
    let mutable n = start
    fun (step: int) ->
        n <- n + step
        n

[<EntryPoint>]
let main (_: string array) : int =
    let c1 = makeCounter 0
    let c2 = makeCounter 100
    let a = c1 1
    let b = c1 2
    let c = c2 5
    let d = c1 10
    Console.writeln (Format.int (a + b + c + d))
    0
"@ "122"

    # CLS_08: Mixed top-level fn, stack lambda, and nested fn used both directly AND as first-class value
    Test-NativeAndIr "CLS_08_mixed_direct_and_hof" @"
module Cls08

let double (x: int) : int = x * 2
let applyTwice (f: int -> int) (x: int) : int = f (f x)

let run (k: int) : int =
    let step (v: int) : int = v + k
    let a = applyTwice double 3
    let b = applyTwice (fun x -> x + k) 3
    let c = step 1
    let d = applyTwice step 1
    a + b + c + d

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (run 7))
    0
"@ "52"

    # CLS_09: Closures capturing string, float, and int array
    Test-NativeAndIr "CLS_09_poly_type_captures" @"
module Cls09

let applyStr (f: string -> int) (s: string) : int = f s

let makeScaler (arr: int array) (offset: int) : int -> int =
    fun (idx: int) -> if 0 <= idx && idx < arr.Length then arr.[idx] + offset else -1

[<EntryPoint>]
let main (_: string array) : int =
    let prefix = "hello"
    let lenSum = applyStr (fun s -> prefix.Length + s.Length) "world!"
    let data : int array = Array.zeroCreate 2
    data.[0] <- 10
    data.[1] <- 30
    let sc = makeScaler data 5
    Console.writeln (Format.int (lenSum + sc 1))
    if sc 0 = 15 && sc 2 = -1 then 0 else 1
"@ "46"
}
finally {
    Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "Closures E2E Summary: $passed passed, $failed failed"
if ($failed -gt 0) { exit 1 }
exit 0
