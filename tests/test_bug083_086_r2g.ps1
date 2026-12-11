# Locked Red-to-Green Test Suite for Wave 2 (BUG-083 .. BUG-086)
# BUG-083: RFC 0012 non-3D Frame.reorient silently calls fn #0 & Multivector crashes Alex at Flags.[-1]
# BUG-084: Neg/Frac spec alignment, branch-sensitive linearity, Frac.join self-join check, and! ceCollectWrites Match/Binop/alias
# BUG-085: Silent fail-open exit 0 miscompilation in --target npu/gpu/fpga
# BUG-086: RFC 0014 NamedTensorElaborator hardcodes NA_ACTIVE_PLAT = 0 (NA_PLAT_LLVM)
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_bug083_086_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

function Assert-Test {
    param([string]$Name, [scriptblock]$Body)
    try {
        $err = & $Body
        if ($null -eq $err -or $err -eq "") {
            Write-Host "  [PASS] $Name" -ForegroundColor Green
            $script:pass++
        } else {
            Write-Host "  [FAIL] $Name :: $err" -ForegroundColor Red
            $script:fail++
        }
    } catch {
        Write-Host "  [FAIL] $Name :: EXCEPTION $($_.Exception.Message)" -ForegroundColor Red
        $script:fail++
    }
}

function Run-Clef {
    param([string]$Tag, [string]$Src, [string[]]$CliArgs)
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))
    $out = (& $ClefExe compile $f @CliArgs 2>&1) -join "`n"
    return @{ Exit = $LASTEXITCODE; Text = $out; Path = $f }
}

function Compile-And-Run-Parity {
    param([string]$Tag, [string]$Src, [string]$Expected)
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))
    $exe = Join-Path $tmpDir "$Tag.exe"
    $cpuBuild = (& $ClefExe compile $f -o $exe --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "CPU compile failed: $cpuBuild" }
    $cpuOut = ((& $exe 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "CPU run exit=$LASTEXITCODE out=$cpuOut" }
    if ($cpuOut -ne $Expected) { return "CPU mismatch: expected '$Expected', got '$cpuOut'" }

    $mjs = Join-Path $tmpDir "$Tag.mjs"
    $jsBuild = (& $ClefExe compile $f --target jsir -o $mjs --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "JSIR compile failed: $jsBuild" }
    $jsOut = ((& node $mjs 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "JSIR run exit=$LASTEXITCODE out=$jsOut" }
    if ($jsOut -ne $Expected) { return "JSIR mismatch: expected '$Expected', got '$jsOut'" }
    return ""
}

Write-Host "=== Wave 2 R2G Suite (BUG-083 .. BUG-086) ===" -ForegroundColor Cyan

# 1. BUG-083a: Non-3D Frame.reorient MUST fail closed with explicit diagnostic (never silently call fn #0!)
Assert-Test "BUG083a_Non3D_FrameReorient_FailClosed" {
    $src = @'
module TestBug083a
dimension Length
measure m : Length
basis North, East : Length (+)
frame NE = (North, East)
frame EN = (East, -North)

let unrelatedFn0 () : int = 999

let bad (v: Vector<NE, m>) : Vector<EN, m> =
    Frame.reorient<EN> v

[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $r = Run-Clef "bug083a" $src @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r.Exit -eq 0) { return "non-3D Frame.reorient silently passed check-only with exit 0!" }
    if ($r.Text -notmatch 'CCS8542') { return "expected CCS8542 diagnostic for non-3D Frame.reorient, got: $($r.Text)" }
    return ""
}

# 2. BUG-083b: Multivector.scalar / Multivector.blade / arithmetic compile & run cleanly on CPU + JSIR
Assert-Test "BUG083b_Multivector_NativeAndJsir_EndToEnd" {
    $src = @'
module TestBug083b
dimension Length
measure m : Length

algebra PGA =
    basis e1, e2, e3 : 1 (+)
    basis e0         : 1 / Length (0)

let makeTranslator (d: float<m>) : Multivector<PGA, 1> =
    Multivector.scalar 1.0 + Multivector.blade<PGA, e0, e1> (0.5 * d)

let scaled (d: float<m>) : Multivector<PGA, 1> =
    2.0 * (makeTranslator d)

[<EntryPoint>]
let main (argv: string array) : int =
    let _mv = scaled 4.0<m>
    Console.writeln "MV_OK"
    0
'@
    Compile-And-Run-Parity "bug083b_mv" $src "MV_OK"
}

# 3. BUG-084a: Neg.eta / Neg.eps branch-exact linearity (valid both-branch cancel passes; 1-branch leak rejected CCS8475)
Assert-Test "BUG084a_NegEtaEps_BranchSensitive_Linearity" {
    $validSrc = @'
module TestBug084aOk
module Neg =
    let eta () : int * int = (1, 2)
    let eps (a: int) (n: int) : unit = ()

let okBothBranches (cond: bool) : int =
    let (v, n) = Neg.eta ()
    if cond then Neg.eps v n else Neg.eps v n
    v

[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $rOk = Run-Clef "bug084a_ok" $validSrc @("--check-only", "--analysis", "--no-cache")
    if ($rOk.Exit -ne 0) { return "valid both-branch Neg.eps rejected: $($rOk.Text)" }

    $leakOneBranch = @'
module TestBug084aLeak
module Neg =
    let eta () : int * int = (1, 2)
    let eps (a: int) (n: int) : unit = ()

let badOneBranch (cond: bool) : int =
    let (v, n) = Neg.eta ()
    if cond then Neg.eps v n else ()
    v

[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $rBad = Run-Clef "bug084a_bad" $leakOneBranch @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($rBad.Exit -eq 0) { return "single-branch Neg.eps leak was silently accepted!" }
    if ($rBad.Text -notmatch 'CCS8475') { return "expected CCS8475 for single-branch Neg leak, got: $($rBad.Text)" }
    return ""
}

# 4. BUG-084b: Frac.alloc/Frac.discharge leak rejected (CCS8475) AND Frac.join self-join rejected (CCS8471)
Assert-Test "BUG084b_Frac_LeakAndSelfJoin_FailClosed" {
    $allocLeak = @'
module TestBug084b1
module Frac =
    let alloc (x: int) : int * int = (x, x)
    let discharge (x: int) (f: int) : Result<unit, int> = Ok ()

let badLeak () : int =
    let (v, f) = Frac.alloc 7
    v

[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $r1 = Run-Clef "bug084b_alloc" $allocLeak @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r1.Exit -eq 0) { return "uncancelled Frac.alloc leak was silently accepted!" }
    if ($r1.Text -notmatch 'CCS8475') { return "expected CCS8475 for Frac.alloc leak, got: $($r1.Text)" }

    $selfJoin = @'
module TestBug084b2
module Frac =
    let split (x: int) : int * int = (x, x)
    let join (a: int) (b: int) : unit = ()

let badSelfJoin (x: int) : unit =
    let (s0, s1) = Frac.split x
    Frac.join s0 s0

[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $r2 = Run-Clef "bug084b_selfjoin" $selfJoin @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r2.Exit -eq 0) { return "Frac.join s0 s0 (self-join + leaked s1) was silently accepted!" }
    if ($r2.Text -notmatch 'CCS8471') { return "expected CCS8471 for Frac.join s0 s0, got: $($r2.Text)" }
    return ""
}

# 5. BUG-084c: and! write conflict hidden inside NodeKind.Match MUST be caught with CCS8470
Assert-Test "BUG084c_AndBang_WriteInsideMatch_Caught" {
    $src = @'
module TestBug084c

module ParCe : ceBuilder =
    let MergeSources (a: Result<int, int>) (b: Result<int, int>) : Result<int * int, int> =
        match a with
        | Ok x ->
            match b with
            | Ok y -> Ok (x, y)
            | Error e -> Error e
        | Error e -> Error e
    let BindReturn (m: Result<int * int, int>) (f: int * int -> int) : Result<int, int> =
        match m with
        | Ok p -> Ok (f p)
        | Error e -> Error e
    let Return (x: int) : Result<int, int> = Ok x

let racyInMatch (buf: int array) (flag: int) : Result<int, int> =
    require (buf.Length >= 2)
    ParCe {
        let! a =
            match flag with
            | 0 ->
                buf.[0] <- 77
                Ok 1
            | _ -> Ok 2
        and! b = Ok buf.[0]
        return a + b
    }

[<EntryPoint>]
let main (argv: string array) : int = 0
'@
    $r = Run-Clef "bug084c_match" $src @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r.Exit -eq 0) { return "and! write conflict inside match arm was silently accepted!" }
    if ($r.Text -notmatch 'CCS8470') { return "expected CCS8470 for match-arm write conflict, got: $($r.Text)" }
    return ""
}

# 6. BUG-085: --target npu, --target gpu (unsupported op/stmt), --target fpga (unsupported op/stmt) MUST fail closed (non-zero exit)
Assert-Test "BUG085_TargetBackends_FailClosed_OnUnsupported" {
    $src = @'
module TestBug085
let compute (x: int) (y: int) : int =
    let z = x * y
    if z = 0 then 1 else z + 2
[<EntryPoint>]
let main (argv: string array) : int = compute 3 4
'@
    $rNpu = Run-Clef "bug085_npu" $src @("--target", "npu", "--no-cache")
    if ($rNpu.Exit -eq 0) { return "--target npu silently exited 0 with stub copy loop!" }

    $rGpu = Run-Clef "bug085_gpu" $src @("--target", "gpu", "--no-cache")
    if ($rGpu.Exit -eq 0) { return "--target gpu silently exited 0 on unsupported let/if/=!" }

    $rFpga = Run-Clef "bug085_fpga" $src @("--target", "fpga", "--no-cache")
    if ($rFpga.Exit -eq 0) { return "--target fpga silently exited 0 on unsupported let/*!" }
    return ""
}

# 7. BUG-086: RFC 0014 Tensor.pinAxis respects active target platform (--target gpu accepts WarpLane; --target cpu rejects WarpLane)
Assert-Test "BUG086_Rfc0014_ActiveTargetPlatform_PinValidation" {
    $gpuPinSrc = @'
module TestBug086Gpu
axis Batch
axis Channel
let gpuKernel (x: Tensor<float<1>, [Batch; Channel]>) : Tensor<float<1>, [Batch; Channel]> =
    Tensor.pinAxis<Channel, WarpLane> x
'@
    $rGpuOk = Run-Clef "bug086_gpu_ok" $gpuPinSrc @("--target", "gpu", "--check-only", "--no-cache")
    if ($rGpuOk.Exit -ne 0) { return "WarpLane pin failed on --target gpu: $($rGpuOk.Text)" }

    $rCpuReject = Run-Clef "bug086_cpu_rej" $gpuPinSrc @("--target", "cpu", "--check-only", "--no-cache", "--diag-format", "json")
    if ($rCpuReject.Exit -eq 0) { return "WarpLane pin was accepted on --target cpu!" }
    if ($rCpuReject.Text -notmatch 'CCS8565') { return "expected CCS8565 for WarpLane on --target cpu, got: $($rCpuReject.Text)" }
    return ""
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "Wave 2 R2G Summary: $script:pass PASS, $script:fail FAIL" -ForegroundColor Cyan
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
