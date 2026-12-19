param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_genA_e2e_" + [guid]::NewGuid().ToString("N"))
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

function Test-NativeJsirAndProof([string]$Name, [string]$Code, [string]$ExpectedOut, [int]$MinDischargedObs = 0, [int]$MinProvedContracts = 0) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $exeFile = Join-Path $tmp "$Name.exe"
    $irFile  = Join-Path $tmp "$Name.mlir"
    $jsirFile = Join-Path $tmp "$Name.jsir.mlir"
    Set-Content -Path $srcFile -NoNewline -Value $Code

    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    if ($rAn.ExitCode -ne 0) {
        Assert-Check $Name $false "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
        return
    }
    $anText = $rAn.Stdout + "`n" + $rAn.Stderr
    if ($MinDischargedObs -gt 0) {
        if ($anText -match "obligations:\s*(\d+)/(\d+)\s*discharged") {
            $dis = [int]$Matches[1]
            if ($dis -lt $MinDischargedObs) {
                Assert-Check $Name $false "expected >= $MinDischargedObs discharged obligations, got $dis :: $anText"
                return
            }
        } else {
            Assert-Check $Name $false "missing obligations summary :: $anText"
            return
        }
    }
    if ($MinProvedContracts -gt 0) {
        if ($anText -match "contracts:\s*(\d+)/(\d+)\s*proved") {
            $pr = [int]$Matches[1]
            $tot = [int]$Matches[2]
            if ($pr -lt $MinProvedContracts -or $pr -ne $tot) {
                Assert-Check $Name $false "expected >= $MinProvedContracts proved contracts (all), got $pr/$tot :: $anText"
                return
            }
        } else {
            Assert-Check $Name $false "missing contracts summary :: $anText"
            return
        }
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

    $moduleFile = Join-Path $tmp "$Name.module.clef"
    Set-Content -LiteralPath $moduleFile -NoNewline -Value $Code.Replace('[<EntryPoint>]', '')
    $rJs = Run-Proc $ClefExe @("compile", $moduleFile, "--target", "jsir", "--emit-ir", "-o", $jsirFile)
    if ($rJs.ExitCode -ne 0) {
        Assert-Check $Name $false "jsir emit failed (rc=$($rJs.ExitCode)): $($rJs.Stderr)"
        return
    }
    Assert-Check $Name $true ""
}

function Test-Reject([string]$Name, [string]$Code, [string]$ExpectedCode) {
    $srcFile = Join-Path $tmp "$Name.clef"
    Set-Content -Path $srcFile -NoNewline -Value $Code
    $r = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--diag-format", "json")
    $combined = $r.Stdout + "`n" + $r.Stderr
    if ($r.ExitCode -eq 0) {
        Assert-Check $Name $false "expected rejection with $ExpectedCode, but compilation SUCCEEDED!"
        return
    }
    if ($combined -notmatch [regex]::Escape($ExpectedCode)) {
        Assert-Check $Name $false "expected diagnostic $ExpectedCode, got rc=$($r.ExitCode) output: $combined"
        return
    }
    Assert-Check $Name $true ""
}

try {
    # GENA_01: float array, bool array, char array literals, zeroCreate, index read/write
    Test-NativeJsirAndProof "GENA_01_float_bool_char_arrays" @"
module GenA01

[<EntryPoint>]
let main (_: string array) : int =
    let fs : float array = [| 1.5; 2.5; 3.0 |]
    fs.[1] <- 4.5
    let fsum = int (fs.[0] + fs.[1] + fs.[2])
    let bs : bool array = [| true; false; true |]
    bs.[1] <- true
    let bcnt = (if bs.[0] then 1 else 0) + (if bs.[1] then 1 else 0) + (if bs.[2] then 1 else 0)
    let cs : char array = [| 'A'; 'B'; 'C' |]
    cs.[2] <- 'Z'
    let zf : float array = Array.zeroCreate 2
    zf.[0] <- 2.0
    let cval = (int cs.[0]) + (int cs.[2]) + (int zf.[0])
    Console.writeln (Format.int (fsum * 1000 + bcnt * 100 + cval))
    0
"@ "9457" 0 0

    # GENA_02: Record array and DU array with Array.create + index update + match
    Test-NativeJsirAndProof "GENA_02_record_du_arrays" @"
module GenA02

type Point = { X: int; Y: int }

type Shape =
    | Circle of int
    | Rect of int * int

let area (s: Shape) : int =
    match s with
    | Circle r -> r * r * 3
    | Rect (w, h) -> w * h

[<EntryPoint>]
let main (_: string array) : int =
    let p0 : Point = { X = 2; Y = 3 }
    let pts : Point array = Array.create 3 p0
    pts.[1] <- { X = 10; Y = 20 }
    let psum = pts.[0].X + pts.[1].X + pts.[1].Y + pts.[2].Y
    let shapes : Shape array = [| Circle 2; Rect (3, 4) |]
    shapes.[0] <- Rect (5, 6)
    let ssum = area shapes.[0] + area shapes.[1]
    Console.writeln (Format.int (psum * 100 + ssum))
    0
"@ "3542" 0 0

    # GENA_03: Option<int> array and Result<int, string> array
    Test-NativeJsirAndProof "GENA_03_option_result_arrays" @"
module GenA03

let unwrapOpt (o: Option<int>) : int =
    match o with
    | Some v -> v
    | None -> 0

let unwrapRes (r: Result<int, string>) : int =
    match r with
    | Ok v -> v
    | Error _ -> -1

[<EntryPoint>]
let main (_: string array) : int =
    let opts : Option<int> array = [| Some 10; None; Some 32 |]
    opts.[1] <- Some 5
    let osum = unwrapOpt opts.[0] + unwrapOpt opts.[1] + unwrapOpt opts.[2]
    let ress : Result<int, string> array = [| Ok 7; Error "bad" |]
    let rsum = unwrapRes ress.[0] + unwrapRes ress.[1]
    Console.writeln (Format.int (osum * 10 + rsum))
    0
"@ "476" 0 0

    # GENA_04: Closure array `(int -> int) array` (must heap-escape captured closures!)
    Test-NativeJsirAndProof "GENA_04_closure_arrays" @"
module GenA04

let makeFns (k: int) : (int -> int) array =
    let addK = fun (x: int) -> x + k
    let mulK = fun (x: int) -> x * k
    [| addK; mulK |]

[<EntryPoint>]
let main (_: string array) : int =
    let fns = makeFns 5
    let f0 = fns.[0]
    let f1 = fns.[1]
    Console.writeln (Format.int (f0 10 + f1 4))
    0
"@ "35" 0 0

    # GENA_05: Nested 2D `int array array` and `float array array`
    Test-NativeJsirAndProof "GENA_05_nested_2d_arrays" @"
module GenA05

[<EntryPoint>]
let main (_: string array) : int =
    let r0 : int array = [| 1; 2; 3 |]
    let r1 : int array = [| 4; 5; 6 |]
    let mat : int array array = [| r0; r1 |]
    mat.[1].[2] <- 99
    let fmat : float array array = [| [| 1.0; 2.0 |]; [| 3.0; 4.0 |] |]
    fmat.[0].[1] <- 8.0
    Console.writeln (Format.int (mat.[0].[0] + mat.[1].[2] + int fmat.[0].[1] + int fmat.[1].[1]))
    0
"@ "112" 0 0

    # GENA_06: Array.blit on generic `float array` and `Point array`
    Test-NativeJsirAndProof "GENA_06_generic_array_blit" @"
module GenA06

type Point = { X: int; Y: int }

[<EntryPoint>]
let main (_: string array) : int =
    let srcF : float array = [| 10.0; 20.0; 30.0 |]
    let dstF : float array = Array.zeroCreate 3
    Array.blit srcF 1 dstF 0 2
    let srcP : Point array = [| { X = 1; Y = 2 }; { X = 7; Y = 8 } |]
    let dstP : Point array = Array.create 2 { X = 0; Y = 0 }
    Array.blit srcP 1 dstP 0 1
    Console.writeln (Format.int (int dstF.[0] + int dstF.[1] + dstP.[0].X + dstP.[0].Y))
    0
"@ "65" 0 0

    # GENA_P1: ProofKernel statically discharges `OB_ARR_BOUNDS` on float array, Point array, and 2D int array array!
    Test-NativeJsirAndProof "GENA_P1_bounds_discharge_generic_arr" @"
module GenAP1

type Point = { X: int; Y: int }

let getSum (fs: float array) (pts: Point array) (i: int) : int =
    require (i >= 0 && i < fs.Length && i < pts.Length)
    int fs.[i] + pts.[i].X

[<EntryPoint>]
let main (_: string array) : int =
    let fs : float array = [| 11.0; 22.0 |]
    let pts : Point array = [| { X = 3; Y = 4 }; { X = 5; Y = 6 } |]
    Console.writeln (Format.int (getSum fs pts 1))
    0
"@ "27" 2 1

    # GENA_P2: Negative — Out-of-bounds literal index on `float array` MUST REJECT with CCS8350!
    Test-Reject "GENA_P2_bounds_violated_generic_arr" @"
module GenAP2

[<EntryPoint>]
let main (_: string array) : int =
    let fs : float array = [| 1.0; 2.0; 3.0 |]
    Console.writeln (Format.int (int fs.[5]))
    0
"@ "CCS8350"

    # GENA_P3: ProofKernel `for p in pts -> p.X >= 0` discharges `pts.[i].X >= 0` on `Point array`!
    Test-NativeJsirAndProof "GENA_P3_forall_over_record_array" @"
module GenAP3

type Point = { X: int; Y: int }

let readPosX (pts: Point array) (i: int) : int =
    require (i >= 0 && i < pts.Length)
    require (for p in pts -> p.X >= 0)
    ensure fun r -> r >= 0
    pts.[i].X

[<EntryPoint>]
let main (_: string array) : int =
    let pts : Point array = [| { X = 4; Y = 1 }; { X = 9; Y = 2 } |]
    Console.writeln (Format.int (readPosX pts 1))
    0
"@ "9" 1 3

    # GENA_P4: Negative — T4 `Trace.ensureSameMemoryAddresses` catches secret-indexed `float array`!
    Test-Reject "GENA_P4_t4_secret_index_generic_arr_reject" @"
module GenAP4

let lookupF (fs: float array) (sec: int) : float =
    require (sec >= 0 && sec < fs.Length)
    fs.[sec]

prove lookupF_ct (fs: float array) (s1: int) (s2: int) =
    require (s1 >= 0 && s1 < fs.Length && s2 >= 0 && s2 < fs.Length)
    Trace.ensureSameMemoryAddresses (Trace.of (lookupF fs s1), Trace.of (lookupF fs s2))

[<EntryPoint>]
let main (_: string array) : int =
    let fs : float array = [| 1.0; 2.0 |]
    Console.writeln (Format.int (int (lookupF fs 0)))
    0
"@ "CCS8482"

    # GENA_P5: Negative — Foreign `JsValue` cannot enter `int array` (`CCS8092`)!
    Test-Reject "GENA_P5_foreign_jsval_array_no_subsumption" @"
module GenAP5

let bad (v: JsValue) : int array =
    let xs : int array = [| 1; 2 |]
    xs.[0] <- v
    xs

[<EntryPoint>]
let main (_: string array) : int =
    0
"@ "CCS8092"

    Write-Host "========================================"
    Write-Host "Phase A Generics Arrays E2E: $passed passed, $failed failed"
    if ($failed -gt 0) { exit 1 }
} finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
