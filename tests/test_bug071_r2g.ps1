# Locked Red-to-Green + Adversarial Test Suite for BUG-071
# (Alex MLIR float lowering for polymorphic abs / sign / clamp + Clef.Core clamp param order)
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_bug071_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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

function Run-CpuAndJsirParity {
    param([string]$Tag, [string]$Src, [string]$Expected)
    $f = Join-Path $tmpDir "$Tag.clef"
    [System.IO.File]::WriteAllText($f, $Src, [System.Text.UTF8Encoding]::new($false))

    # 1. Check-only + analysis (0 violated)
    $chkOut = (& $ClefExe compile $f --check-only --analysis --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "check-only failed: $chkOut" }
    if ($chkOut -match "[1-9]\d*\s+violated" -or $chkOut -notmatch "sat:\s*0") { return "analysis violated obligations: $chkOut" }

    # 2. Native CPU compile & run
    $exe = Join-Path $tmpDir "$Tag.exe"
    $cpuBuild = (& $ClefExe compile $f -o $exe --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "CPU compile failed: $cpuBuild" }
    $cpuOut = ((& $exe 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "CPU run exit=$LASTEXITCODE out=$cpuOut" }

    # 3. JSIR compile & run under Node
    $mjs = Join-Path $tmpDir "$Tag.mjs"
    $jsBuild = (& $ClefExe compile $f --target jsir -o $mjs --no-cache 2>&1) -join "`n"
    if ($LASTEXITCODE -ne 0) { return "JSIR compile failed: $jsBuild" }
    $jsOut = ((& node $mjs 2>&1) -join "`n").Trim()
    if ($LASTEXITCODE -ne 0) { return "JSIR run exit=$LASTEXITCODE out=$jsOut" }

    if ($cpuOut -ne $Expected) { return "CPU mismatch: expected '$Expected', got '$cpuOut'" }
    if ($jsOut -ne $Expected) { return "JSIR mismatch: expected '$Expected', got '$jsOut'" }
    return ""
}

Write-Host "=== BUG-071 R2G Suite using $ClefExe ==="

# 1. BUG071a: Float abs (negative, positive, zero, -0.0 sign-bit clear, scientific, leaf helper)
Assert-Test "BUG071a_FloatAbs" {
    $src = @'
module TestBug071a

let leafAbs (x: float) : float = abs x

[<EntryPoint>]
let main (argv: string array) : int =
    let a = abs (-3.5)
    let b = abs 3.5
    let c = abs 0.0
    let negZero = 0.0 - 0.0
    let nz = abs (0.0 - 0.0 - 0.0)
    let d = leafAbs (-12.25)
    // Verify -0.0 sign bit is cleared: 1.0 / abs(-0.0) is +Infinity (> 0.0)
    let negZ = -1.0 * 0.0
    let posZ = abs negZ
    let posInfOk = if (1.0 / posZ) > 0.0 then 1 else 0
    let tinyOk = if abs (-1.0e-12) > 0.0 then 1 else 0
    Console.writeln $"{Format.float a}|{Format.float b}|{Format.float c}|{Format.float nz}|{Format.float d}|{Format.int posInfOk}|{Format.int tinyOk}"
    0
'@
    Run-CpuAndJsirParity "bug071a" $src "3.5|3.5|0|0|12.25|1|1"
}

# 2. BUG071b: Float sign (negative, positive, +0.0, -0.0, tiny +/-, int sign)
Assert-Test "BUG071b_FloatSign" {
    $src = @'
module TestBug071b

let leafSign (x: float) : int = sign x

[<EntryPoint>]
let main (argv: string array) : int =
    let s1 = sign (-3.5)
    let s2 = sign 3.5
    let s3 = sign 0.0
    let s4 = sign (-1.0 * 0.0)
    let s5 = leafSign (-1.0e-9)
    let s6 = leafSign 1.0e-9
    let i1 = sign (-5)
    let i2 = sign 0
    let i3 = sign 7
    Console.writeln $"{Format.int s1},{Format.int s2},{Format.int s3},{Format.int s4},{Format.int s5},{Format.int s6}|{Format.int i1},{Format.int i2},{Format.int i3}"
    0
'@
    Run-CpuAndJsirParity "bug071b" $src "-1,1,0,0,-1,1|-1,0,1"
}

# 3. BUG071c: Float clamp (below lo, inside, above hi, negative range, piped, leaf helper, int clamp)
Assert-Test "BUG071c_FloatClamp" {
    $src = @'
module TestBug071c

let clamp01 (t: float) : float = clamp 0.0 1.0 t

[<EntryPoint>]
let main (argv: string array) : int =
    let c1 = clamp 0.0 1.0 (-0.5)
    let c2 = clamp 0.0 1.0 0.25
    let c3 = clamp 0.0 1.0 1.5
    let c4 = clamp (-10.0) 10.0 (-20.0)
    let c5 = clamp (-10.0) 10.0 3.25
    let c6 = clamp (-10.0) 10.0 20.0
    let c7 = (-0.75) |> clamp01
    let c8 = 2.5 |> clamp 0.0 1.0
    let i1 = clamp 0 10 (-3)
    let i2 = clamp 0 10 5
    let i3 = clamp 0 10 25
    Console.writeln $"{Format.float c1},{Format.float c2},{Format.float c3}|{Format.float c4},{Format.float c5},{Format.float c6}|{Format.float c7},{Format.float c8}|{Format.int i1},{Format.int i2},{Format.int i3}"
    0
'@
    Run-CpuAndJsirParity "bug071c" $src "0,0.25,1|-10,3.25,10|0,1|0,5,10"
}

# 4. BUG071d: Float min/max + Ranvier.Science/Anime/D5 combined math + type alias to float
Assert-Test "BUG071d_FloatMinMaxAndCombined" {
    $src = @'
module TestBug071d

type Scalar = float

let approxEq (a: Scalar) (b: Scalar) (tol: Scalar) : bool =
    abs (a - b) <= tol

let stepTowards (cur: float) (target: float) (maxDelta: float) : float =
    let diff = target - cur
    if abs diff <= maxDelta then target
    else cur + float (sign diff) * maxDelta

[<EntryPoint>]
let main (argv: string array) : int =
    let mn = min (-2.5) 1.5
    let mx = max (-2.5) 1.5
    let ok = if approxEq 1.0 1.0001 0.001 then 1 else 0
    let s1 = stepTowards 0.0 10.0 2.5
    let s2 = stepTowards 10.0 0.0 2.5
    let s3 = clamp 0.0 1.0 ((s1 - mn) / (mx - mn))
    Console.writeln $"{Format.float mn},{Format.float mx}|{Format.int ok}|{Format.float s1},{Format.float s2},{Format.float s3}"
    0
'@
    Run-CpuAndJsirParity "bug071d" $src "-2.5,1.5|1|2.5,7.5,1"
}

# 5. BUG071e: Pure int abs/sign/clamp/min/max regression parity
Assert-Test "BUG071e_IntAbsSignClampRegression" {
    $src = @'
module TestBug071e

[<EntryPoint>]
let main (argv: string array) : int =
    let a = abs (-42) + abs 0 + abs 42
    let s = sign (-99) + sign 0 + sign 99
    let c = clamp (-5) 5 (-10) + clamp (-5) 5 3 + clamp (-5) 5 10
    let m = min (-3) 4 + max (-3) 4
    Console.writeln $"{Format.int a}|{Format.int s}|{Format.int c}|{Format.int m}"
    0
'@
    Run-CpuAndJsirParity "bug071e" $src "84|0|3|1"
}

# 6. BUG071f: Clef.Core/Primitives.clef clamp parameter order matches spec (lo, hi, x)
Assert-Test "BUG071f_PrimitivesClampSig" {
    $txt = [System.IO.File]::ReadAllText("C:\wk\ClefWorkspace\clef\src\Clef.Core\Primitives.clef")
    if ($txt -notmatch "val clamp<'T> \(lo: 'T\) \(hi: 'T\) \(x: 'T\) : 'T") {
        return "Primitives.clef clamp does not have (lo: 'T) (hi: 'T) (x: 'T) signature"
    }
    return ""
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "BUG-071 Summary: passed=$($script:pass), failed=$($script:fail) (total=$($script:pass + $script:fail))"
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
