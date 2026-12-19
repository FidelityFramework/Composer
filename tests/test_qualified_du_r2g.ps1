# Locked Red-to-Green Test Suite for Qualified Discriminated Union Access (DuType.Case & Mod.DuType.Case)
# Covers nullary TagOnly DUs, payload DUs, colliding constructor names, module-qualified access,
# or-patterns, nested patterns, exhaustiveness (CCS8483), sealed module opacity (CCS8460/CCS8461),
# negative diagnostics, contracts, FPGA exact bit-width, and CPU == JSIR parity.
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_qdu_r2g_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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

Write-Host "=== Qualified DU Access R2G Suite ===" -ForegroundColor Cyan

# 1. Colliding nullary fieldless DUs disambiguated by DuType.Case (expr, match, =/<>, array)
Assert-Test "QDU_01_NullaryQualified_CollidingNames_Parity" {
    $src = @'
module Qdu01
type TypeA =
    | Idle
    | Int
    | Float

type TypeB =
    | Idle
    | Int
    | Str

let scoreA (a: TypeA) : int =
    match a with
    | TypeA.Idle -> 1
    | TypeA.Int -> 10
    | TypeA.Float -> 100

let scoreB (b: TypeB) : int =
    if b = TypeB.Idle then 2
    elif b <> TypeB.Str then 20
    else 200

[<EntryPoint>]
let main (_: string array) : int =
    let xs : TypeA array = [ TypeA.Idle; TypeA.Int; TypeA.Float ]
    let mutable s = 0
    let mutable i = 0
    while i < xs.Length do
        s <- s + scoreA xs.[i]
        i <- i + 1
    let t = scoreB TypeB.Idle + scoreB TypeB.Int + scoreB TypeB.Str
    Console.writeln (Format.int (s + t))
    0
'@
    Compile-And-Run-Parity "qdu01" $src "333"
}

# 2. Module-qualified Mod.DuType.Case across two modules without opening either
Assert-Test "QDU_02_ModuleQualified_Nullary_Parity" {
    $src = @'
module Qdu02

module ModA =
    type Mode =
        | Fast
        | Safe

module ModB =
    type Mode =
        | Fast
        | Exact

let runA (m: ModA.Mode) : int =
    match m with
    | ModA.Mode.Fast -> 7
    | ModA.Mode.Safe -> 11

let runB (m: ModB.Mode) : int =
    match m with
    | ModB.Mode.Fast -> 13
    | ModB.Mode.Exact -> 17

[<EntryPoint>]
let main (_: string array) : int =
    let r = runA ModA.Mode.Fast + runA ModA.Mode.Safe + runB ModB.Mode.Fast + runB ModB.Mode.Exact
    Console.writeln (Format.int r)
    0
'@
    Compile-And-Run-Parity "qdu02" $src "48"
}

# 3. Payload qualified DUs: DuType.Case arg, DuType.Case (a, b), Mod.DuType.Case arg (expr + match)
Assert-Test "QDU_03_PayloadQualified_ExprAndMatch_Parity" {
    $src = @'
module Qdu03

type ExprA =
    | Empty
    | Val of int
    | Pair of int * int

type ExprB =
    | Empty
    | Val of int

module ModP =
    type ExprC =
        | Empty
        | Val of int
        | Pair of int * int

let evalA (e: ExprA) : int =
    match e with
    | ExprA.Empty -> 1
    | ExprA.Val x -> x
    | ExprA.Pair (a, b) -> a * 10 + b

let evalB (e: ExprB) : int =
    match e with
    | ExprB.Empty -> 2
    | ExprB.Val x -> x + 100

let evalC (e: ModP.ExprC) : int =
    match e with
    | ModP.ExprC.Empty -> 3
    | ModP.ExprC.Val x -> x + 200
    | ModP.ExprC.Pair (a, b) -> a + b

[<EntryPoint>]
let main (_: string array) : int =
    let r =
        evalA ExprA.Empty + evalA (ExprA.Val 5) + evalA (ExprA.Pair (3, 4)) +
        evalB ExprB.Empty + evalB (ExprB.Val 6) +
        evalC ModP.ExprC.Empty + evalC (ModP.ExprC.Val 7) + evalC (ModP.ExprC.Pair (8, 9))
    Console.writeln (Format.int r)
    0
'@
    # 1 + 5 + 34 + 2 + 106 + 3 + 207 + 17 = 375
    Compile-And-Run-Parity "qdu03" $src "375"
}

# 4. Or-patterns, nested qualified patterns, AND non-exhaustive qualified DU match fires CCS8483
Assert-Test "QDU_04_OrPattern_Nested_And_Exhaustiveness" {
    $okSrc = @'
module Qdu04Ok
type Inner =
    | A
    | B
    | C

type Outer =
    | Wrap of Inner
    | Blank

let evalOuter (o: Outer) : int =
    match o with
    | Outer.Blank -> 0
    | Outer.Wrap (Inner.A | Inner.B) -> 10
    | Outer.Wrap Inner.C -> 20

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (evalOuter Outer.Blank + evalOuter (Outer.Wrap Inner.A) + evalOuter (Outer.Wrap Inner.B) + evalOuter (Outer.Wrap Inner.C)))
    0
'@
    $err = Compile-And-Run-Parity "qdu04_ok" $okSrc "40"
    if ($err -ne "") { return $err }

    $badNonExh = @'
module Qdu04Bad
type Color =
    | Red
    | Green
    | Blue

let incomplete (c: Color) : int =
    match c with
    | Color.Red -> 1
    | Color.Green -> 2
'@
    $rBad = Run-Clef "qdu04_bad" $badNonExh @("--check-only", "--no-cache", "--diag-format", "json")
    if ($rBad.Exit -eq 0) { return "non-exhaustive qualified DU match silently passed!" }
    if ($rBad.Text -notmatch 'CCS8483.*Color\.Blue') { return "expected CCS8483 for non-exhaustive qualified DU match, got: $($rBad.Text)" }
    return ""
}

# 5. Sealed module visibility (CCS8460) and abstract DU opacity (CCS8461) enforced on qualified access
Assert-Test "QDU_05_VisibilityAndOpacity_SealedModule" {
    $hiddenSrc = @'
module Qdu05Hidden
signature SecretSig =
    val ok (_: unit) : int

module Secret : SecretSig =
    type HiddenDu =
        | Alpha
        | Beta
    let ok (_: unit) : int = 1

let bad () : int =
    let _x = Secret.HiddenDu.Alpha
    0
'@
    $r1 = Run-Clef "qdu05_hidden" $hiddenSrc @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r1.Exit -eq 0 -or $r1.Text -notmatch 'CCS8460') {
        return "hidden DU qualified access expected CCS8460, exit=$($r1.Exit) text=$($r1.Text)"
    }

    $absSrc = @'
module Qdu05Abs
signature OpaqueSig =
    type Token
    val mk (_: unit) : Token

module Opaque : OpaqueSig =
    type Token =
        | One
        | Two
    let mk (_: unit) : Token = Token.One

let bad (t: Opaque.Token) : int =
    match t with
    | Opaque.Token.One -> 1
    | _ -> 2
'@
    $r2 = Run-Clef "qdu05_abs" $absSrc @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r2.Exit -eq 0 -or $r2.Text -notmatch 'CCS8461') {
        return "abstract DU qualified pattern expected CCS8461, exit=$($r2.Exit) text=$($r2.Text)"
    }
    return ""
}

# 6. Wrong member name or wrong DU type in qualified expression/pattern rejected cleanly
Assert-Test "QDU_06_WrongCaseOrWrongType_Rejected" {
    $badExpr = @'
module Qdu06a
type Color = | Red | Blue
let bad () : Color = Color.Green
'@
    $r1 = Run-Clef "qdu06a" $badExpr @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r1.Exit -eq 0 -or $r1.Text -notmatch 'CCS0039') {
        return "non-existent DU case expected CCS0039, exit=$($r1.Exit) text=$($r1.Text)"
    }

    $badPat = @'
module Qdu06b
type ColorA = | Red | Blue
type ColorB = | Red | Green
let bad (c: ColorA) : int =
    match c with
    | ColorB.Red -> 1
    | _ -> 2
'@
    $r2 = Run-Clef "qdu06b" $badPat @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r2.Exit -eq 0) {
        return "mismatched qualified DU pattern ColorB.Red against ColorA silently passed!"
    }
    return ""
}

# 7. Contracts referencing DuType.Case + FPGA exact i2 wire width for 3-case fieldless DU
Assert-Test "QDU_07_Contracts_And_FpgaExactWidth" {
    $src = @'
module Qdu07
type Mode =
    | Fast
    | Safe
    | Exact

let idMode (m: Mode) : Mode =
    require (m = Mode.Fast || m = Mode.Safe || m = Mode.Exact)
    m
'@
    $rChk = Run-Clef "qdu07_chk" $src @("--check-only", "--analysis", "--no-cache")
    if ($rChk.Exit -ne 0) { return "contract check failed: $($rChk.Text)" }

    $rFpga = Run-Clef "qdu07_fpga" $src @("--target", "fpga", "--no-cache")
    if ($rFpga.Exit -ne 0) { return "fpga compile failed: $($rFpga.Text)" }
    if ($rFpga.Text -notmatch 'in %m : i2' -or $rFpga.Text -notmatch 'out result : i2') {
        return "expected exact i2 FPGA wire width for 3-case TagOnly DU, got: $($rFpga.Text)"
    }
    return ""
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "Qualified DU R2G Summary: $script:pass PASS, $script:fail FAIL" -ForegroundColor Cyan
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
