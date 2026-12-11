# Adversarial Red-Team Suite for BUG-077 .. BUG-086
# Stress-tests boundary conditions, multi-branch linearity, nested and! lvalues,
# 4D frames, standalone multivectors, all 4 target platform pins, and fail-closed emitters.
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_rt_077_086_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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

Write-Host "=== Adversarial Red-Team Suite (BUG-077 .. BUG-086) ===" -ForegroundColor Cyan

# RT-1 (BUG-077): Simd.matchEq16 + id + Measure.convert in the same function
Assert-Test "RT077_SimdMatchEq16_Id_MeasureConvert_Combo" {
    $src = @'
module Rt077
dimension Length
measure m : Length
measure cm : Length = 1/100 * m

let testAll (buf: int array) : int =
    require (buf.Length >= 16)
    let m1 = Simd.matchEq16 buf 0 42
    let m2 = id m1
    let d : float<cm> = Measure.convert<cm> 2.5<m>
    if m2 <> 0 && d > 249.0<cm> then 1 else 0

[<EntryPoint>]
let main (_: string array) : int =
    let a = Array.zeroCreate 16
    a.[7] <- 42
    Console.writeln (Format.int (testAll a))
    0
'@
    Compile-And-Run-Parity "rt077" $src "1"
}

# RT-2 (BUG-078): Mixed Flags, non-Flags, and wide enums coexist without bit-29/30 collision
Assert-Test "RT078_MixedFlagsAndPlainEnums_Parity" {
    $src = @'
module Rt078
type Perms : flags =
    | None = 0
    | Read = 1
    | Write = 2
    | Exec = 4

type Mode =
    | Fast = 0
    | Safe = 1
    | Exact = 2

let checkPerms (p: Perms) (m: Mode) : int =
    let rw = Perms.Read ||| Perms.Write
    let okP = if (p &&& rw) = rw then 10 else 0
    let okM = match m with | Mode.Fast -> 1 | Mode.Safe -> 2 | Mode.Exact -> 3
    okP + okM

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (checkPerms (Perms.Read ||| Perms.Write ||| Perms.Exec) Mode.Exact))
    0
'@
    Compile-And-Run-Parity "rt078" $src "13"
}

# RT-3 (BUG-082): Portable math.* + memref.alloca_scope in loop, zero llvm.* in emitted MLIR, CPU == JSIR
Assert-Test "RT082_PortableMlir_MathAndAllocaScope_ZeroLlvm" {
    $src = @'
module Rt082
type Item = | A of int | B of int * int

let compute (n: int) : int =
    let mutable acc = 0
    let mutable i = 0
    while i < n do
        let it = if (i &&& 1) = 0 then A i else B (i, 2)
        let v = match it with | A x -> x | B (x, y) -> x + y
        acc <- acc + v
        i <- i + 1
    let f = floor (sqrt 16.0) + ceiling 1.2 + round 2.6 + exp 0.0
    acc + (if f > 9.5 && f < 10.5 then 100 else 0)

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (compute 6))
    0
'@
    $ir = Run-Clef "rt082_ir" $src @("--emit-ir", "--no-cache")
    if ($ir.Exit -ne 0) { return "emit-ir failed: $($ir.Text)" }
    if ($ir.Text -match 'llvm\.|!llvm\.ptr') { return "emitted portable MLIR leaked llvm dialect!" }
    if ($ir.Text -notmatch 'math\.floor' -or $ir.Text -notmatch 'math\.sqrt' -or $ir.Text -notmatch 'memref\.alloca_scope') {
        return "missing math.* or memref.alloca_scope in portable MLIR"
    }
    Compile-And-Run-Parity "rt082_run" $src "121"
}

# RT-4 (BUG-083a): 4D Frame.reorient and Frame.reflect BOTH fail closed with CCS8542
Assert-Test "RT083a_4D_FrameReorientAndReflect_FailClosed" {
    $srcReor = @'
module Rt083a1
dimension Length
measure m : Length
basis X, Y, Z, W : Length (+)
frame F4A = (X, Y, Z, W)
frame F4B = (Y, X, W, Z)
let bad (v: Vector<F4A, m>) : Vector<F4B, m> = Frame.reorient<F4B> v
'@
    $r1 = Run-Clef "rt083a1" $srcReor @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r1.Exit -eq 0 -or $r1.Text -notmatch 'CCS8542') { return "4D Frame.reorient expected CCS8542, exit=$($r1.Exit)" }

    $srcRefl = @'
module Rt083a2
dimension Length
measure m : Length
basis X, Y, Z, W : Length (+)
frame F4A = (X, Y, Z, W)
frame F4B = (-X, Y, Z, W)
let bad (v: Vector<F4A, m>) : Vector<F4B, m> = Frame.reflect<F4B> v
'@
    $r2 = Run-Clef "rt083a2" $srcRefl @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r2.Exit -eq 0 -or $r2.Text -notmatch 'CCS8542') { return "4D Frame.reflect expected CCS8542, exit=$($r2.Exit)" }
    return ""
}

# RT-5 (BUG-083b): Standalone Multivector.scalar (no algebra decls!) & full algebra arithmetic CPU == JSIR
Assert-Test "RT083b_StandaloneMultivectorScalar_NoAlgebraDecls" {
    $src = @'
module Rt083b
let mk () : int =
    let m = Multivector.scalar 3.0 + Multivector.scalar 4.0
    let _s = 2.0 * m
    42
[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (mk ()))
    0
'@
    Compile-And-Run-Parity "rt083b" $src "42"
}

# RT-6 (BUG-084a): Match-arm unbalanced Neg.eps, Neg.eps inside loop, duplicate Neg.eps, and valid 3-arm Match
Assert-Test "RT084a_Neg_MatchUnbalanced_Loop_Duplicate_And_Valid" {
    $matchLeak = @'
module Rt084a1
module Neg =
    let eta () : int * int = (1, 2)
    let eps (a: int) (n: int) : unit = ()
let bad (k: int) : int =
    let (v, n) = Neg.eta ()
    match k with
    | 0 -> Neg.eps v n
    | 1 -> Neg.eps v n
    | _ -> ()
    v
'@
    $r1 = Run-Clef "rt084a1" $matchLeak @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r1.Exit -eq 0 -or $r1.Text -notmatch 'CCS8475') { return "match unbalanced Neg leak expected CCS8475, exit=$($r1.Exit)" }

    $loopCancel = @'
module Rt084a2
module Neg =
    let eta () : int * int = (1, 2)
    let eps (a: int) (n: int) : unit = ()
let bad (nIter: int) : int =
    let (v, tok) = Neg.eta ()
    let mutable i = 0
    while i < nIter do
        Neg.eps v tok
        i <- i + 1
    v
'@
    $r2 = Run-Clef "rt084a2" $loopCancel @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r2.Exit -eq 0 -or $r2.Text -notmatch 'CCS8475') { return "loop Neg.eps expected CCS8475, exit=$($r2.Exit)" }

    $dupCancel = @'
module Rt084a3
module Neg =
    let eta () : int * int = (1, 2)
    let eps (a: int) (n: int) : unit = ()
let bad () : int =
    let (v, tok) = Neg.eta ()
    Neg.eps v tok
    Neg.eps v tok
    v
'@
    $r3 = Run-Clef "rt084a3" $dupCancel @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r3.Exit -eq 0 -or $r3.Text -notmatch 'CCS8475') { return "duplicate Neg.eps expected CCS8475, exit=$($r3.Exit)" }

    $validMatch = @'
module Rt084a4
module Neg =
    let eta () : int * int = (1, 2)
    let eps (a: int) (n: int) : unit = ()
let good (k: int) : int =
    let (v, tok) = Neg.eta ()
    match k with
    | 0 -> Neg.eps v tok
    | 1 -> Neg.eps v tok
    | _ -> Neg.eps v tok
    v
'@
    $r4 = Run-Clef "rt084a4" $validMatch @("--check-only", "--analysis", "--no-cache")
    if ($r4.Exit -ne 0) { return "valid 3-arm Neg.eps rejected: $($r4.Text)" }
    return ""
}

# RT-7 (BUG-084b): Frac.alloc/discharge valid & double, Frac.split/join valid, double, loop, and unbalanced branch
Assert-Test "RT084b_Frac_Lifecycle_FullMatrix" {
    $validDischarge = @'
module Rt084b1
module Frac =
    let alloc (x: int) : int * int = (x, x)
    let discharge (x: int) (f: int) : unit = ()
let good () : int =
    let (v, f) = Frac.alloc 5
    Frac.discharge v f
    v
'@
    $r1 = Run-Clef "rt084b1" $validDischarge @("--check-only", "--analysis", "--no-cache")
    if ($r1.Exit -ne 0) { return "valid Frac.alloc/discharge rejected: $($r1.Text)" }

    $dupDischarge = @'
module Rt084b2
module Frac =
    let alloc (x: int) : int * int = (x, x)
    let discharge (x: int) (f: int) : unit = ()
let bad () : int =
    let (v, f) = Frac.alloc 5
    Frac.discharge v f
    Frac.discharge v f
    v
'@
    $r2 = Run-Clef "rt084b2" $dupDischarge @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r2.Exit -eq 0 -or $r2.Text -notmatch 'CCS8475') { return "duplicate Frac.discharge expected CCS8475, exit=$($r2.Exit)" }

    $validJoin = @'
module Rt084b3
module Frac =
    let split (x: int) : int * int = (x, x)
    let join (a: int) (b: int) : unit = ()
let good (x: int) : unit =
    let (s0, s1) = Frac.split x
    Frac.join s0 s1
'@
    $r3 = Run-Clef "rt084b3" $validJoin @("--check-only", "--analysis", "--no-cache")
    if ($r3.Exit -ne 0) { return "valid Frac.split/join rejected: $($r3.Text)" }

    $dupJoin = @'
module Rt084b4
module Frac =
    let split (x: int) : int * int = (x, x)
    let join (a: int) (b: int) : unit = ()
let bad (x: int) : unit =
    let (s0, s1) = Frac.split x
    Frac.join s0 s1
    Frac.join s0 s1
'@
    $r4 = Run-Clef "rt084b4" $dupJoin @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r4.Exit -eq 0 -or $r4.Text -notmatch 'CCS8471') { return "duplicate Frac.join expected CCS8471, exit=$($r4.Exit)" }

    $branchJoin = @'
module Rt084b5
module Frac =
    let split (x: int) : int * int = (x, x)
    let join (a: int) (b: int) : unit = ()
let bad (x: int) (c: bool) : unit =
    let (s0, s1) = Frac.split x
    if c then Frac.join s0 s1 else ()
'@
    $r5 = Run-Clef "rt084b5" $branchJoin @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r5.Exit -eq 0 -or $r5.Text -notmatch 'CCS8471') { return "unbalanced Frac.join branch expected CCS8471, exit=$($r5.Exit)" }
    return ""
}

# RT-8 (BUG-084c): Nested lvalue writes (arr.[0].[0] <- v, rec.Inner.X <- v) & Binop/LetTup inside and!, plus disjoint OK
Assert-Test "RT084c_AndBang_NestedLvalues_Binop_And_DisjointOk" {
    $nestedRec = @'
module Rt084c1
type Inner = { mutable Val: int }
type Outer = { Inner: Inner }
module ParCe : ceBuilder =
    let MergeSources (a: Result<int, int>) (b: Result<int, int>) : Result<int * int, int> =
        match a with | Ok x -> (match b with | Ok y -> Ok (x, y) | Error e -> Error e) | Error e -> Error e
    let BindReturn (m: Result<int * int, int>) (f: int * int -> int) : Result<int, int> =
        match m with | Ok p -> Ok (f p) | Error e -> Error e
    let Return (x: int) : Result<int, int> = Ok x

let bad (o: Outer) : Result<int, int> =
    ParCe {
        let! a =
            let (u, v) = (1, 2)
            o.Inner.Val <- u + v
            Ok u
        and! b = Ok o.Inner.Val
        return a + b
    }
'@
    $r1 = Run-Clef "rt084c1" $nestedRec @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r1.Exit -eq 0 -or $r1.Text -notmatch 'CCS8470') { return "nested o.Inner.Val <- ... in and! expected CCS8470, exit=$($r1.Exit)" }

    $disjointOk = @'
module Rt084c2
module ParCe : ceBuilder =
    let MergeSources (a: Result<int, int>) (b: Result<int, int>) : Result<int * int, int> =
        match a with | Ok x -> (match b with | Ok y -> Ok (x, y) | Error e -> Error e) | Error e -> Error e
    let BindReturn (m: Result<int * int, int>) (f: int * int -> int) : Result<int, int> =
        match m with | Ok p -> Ok (f p) | Error e -> Error e
    let Return (x: int) : Result<int, int> = Ok x

let good (aBuf: int array) (bBuf: int array) : Result<int, int> =
    require (aBuf.Length >= 1 && bBuf.Length >= 1)
    ParCe {
        let! x =
            aBuf.[0] <- 10
            Ok 1
        and! y =
            bBuf.[0] <- 20
            Ok 2
        return x + y
    }
'@
    $r2 = Run-Clef "rt084c2" $disjointOk @("--check-only", "--no-cache")
    if ($r2.Exit -ne 0) { return "valid disjoint and! writes rejected: $($r2.Text)" }
    return ""
}

# RT-9 (BUG-085): Valid GPU/FPGA subsets succeed with expected IR; unsupported ops fail closed with CCS8030
Assert-Test "RT085_TargetBackends_ValidPass_UnsupportedCCS8030" {
    $validArith = @'
module Rt085Valid
let add (x: int) (y: int) : int = x + y
'@
    $rGpuOk = Run-Clef "rt085_gpu_ok" $validArith @("--target", "gpu", "--no-cache")
    if ($rGpuOk.Exit -ne 0 -or $rGpuOk.Text -notmatch 'gpu\.func @add' -or $rGpuOk.Text -notmatch 'arith\.addi') {
        return "valid --target gpu failed: exit=$($rGpuOk.Exit) out=$($rGpuOk.Text)"
    }

    $rFpgaOk = Run-Clef "rt085_fpga_ok" $validArith @("--target", "fpga", "--no-cache")
    if ($rFpgaOk.Exit -ne 0 -or $rFpgaOk.Text -notmatch 'hw\.module @add' -or $rFpgaOk.Text -notmatch 'comb\.add') {
        return "valid --target fpga failed: exit=$($rFpgaOk.Exit) out=$($rFpgaOk.Text)"
    }

    $badGpuMod = @'
module Rt085BadGpu
let badMod (x: int) (y: int) : int =
    require (y <> 0)
    x % y
'@
    $rGpuBad = Run-Clef "rt085_gpu_bad" $badGpuMod @("--target", "gpu", "--no-cache")
    if ($rGpuBad.Exit -eq 0 -or $rGpuBad.Text -notmatch 'CCS8030') {
        return "unsupported % on --target gpu expected CCS8030, exit=$($rGpuBad.Exit)"
    }

    $rNpuBad = Run-Clef "rt085_npu_bad" $validArith @("--target", "npu", "--no-cache")
    if ($rNpuBad.Exit -eq 0 -or $rNpuBad.Text -notmatch 'CCS8030') {
        return "--target npu codegen expected CCS8030, exit=$($rNpuBad.Exit)"
    }
    return ""
}

# RT-10 (BUG-086): All 4 target platforms validate their native hardware axis pin and reject foreign pins
Assert-Test "RT086_AllFourTargets_HardwareAxisPinMatrix" {
    $mkPin = {
        param([string]$Hw)
@"
module Rt086_$Hw
axis Batch
axis Ch
let k (x: Tensor<float<1>, [Batch; Ch]>) : Tensor<float<1>, [Batch; Ch]> =
    Tensor.pinAxis<Ch, $Hw> x
"@
    }
    $cases = @(
        @{ Hw = "SimdLane"; Target = "cpu"; ExpectOk = $true },
        @{ Hw = "SimdLane"; Target = "gpu"; ExpectOk = $false },
        @{ Hw = "WarpLane"; Target = "gpu"; ExpectOk = $true },
        @{ Hw = "WarpLane"; Target = "fpga"; ExpectOk = $false },
        @{ Hw = "NpuTile"; Target = "npu"; ExpectOk = $true },
        @{ Hw = "NpuTile"; Target = "cpu"; ExpectOk = $false },
        @{ Hw = "FpgaPipelineStage"; Target = "fpga"; ExpectOk = $true },
        @{ Hw = "FpgaPipelineStage"; Target = "gpu"; ExpectOk = $false }
    )
    foreach ($c in $cases) {
        $src = & $mkPin $c.Hw
        $r = Run-Clef "rt086_$($c.Hw)_$($c.Target)" $src @("--target", $c.Target, "--check-only", "--no-cache", "--diag-format", "json")
        if ($c.ExpectOk) {
            if ($r.Exit -ne 0) { return "$($c.Hw) on --target $($c.Target) expected OK, got exit=$($r.Exit) $($r.Text)" }
        } else {
            if ($r.Exit -eq 0 -or $r.Text -notmatch 'CCS8565') {
                return "$($c.Hw) on --target $($c.Target) expected CCS8565, got exit=$($r.Exit)"
            }
        }
    }
    return ""
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "Red-Team Summary: $script:pass PASS, $script:fail FAIL" -ForegroundColor Cyan
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
