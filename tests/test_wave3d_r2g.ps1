# Wave 3D Red-to-Green Acceptance & Adversarial Red-Team Suite
# Covers Sets 0161, 0169, 0009, 0209:
#   3D.1 Access modifiers (`public`, `internal`, `private`, `CLEF6001`, `CLEF6002`, Set 0161)
#   3D.2 Type extensions (intrinsic & optional `type T with member ...`, `CLEF3016`, `CLEF3017`, `CLEF3021`, `CLEF3022`, `CCS8461`, Set 0169)
#   3D.3 Vacuous proof refusal (`CLEF1002`, Set 0209) & 4th `Falsifiable` standing (Set 0009)
# @spec-test: rule.accessibility.default-public@0161, rule.accessibility.enforced@0161, rule.accessibility.no-leak@0161, rule.accessibility.private-file-or-block@0161
# @spec-test: rule.type-extension.members-only@0169, rule.type-extension.no-abbreviation@0169, rule.type-extension.intrinsic.part-of-type@0169, rule.type-extension.intrinsic.no-clash@0169, rule.type-extension.optional.open-required@0169, rule.type-extension.optional.precedence@0169, rule.type-extension.optional.no-abstract-internals@0169
# @spec-test: rule.proof-view.vacuous-refused@0209, rule.standing.exactly-one@0009

param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)

$ErrorActionPreference = "Continue"
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_wave3d_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null

$passed = 0
$failed = 0

function Run-CheckNeg([string]$name, [string]$code, [string]$expectedDiag, [string[]]$extraArgs = @()) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code)
    $out = (& $ClefExe compile $src --check-only --analysis --no-cache @extraArgs 2>&1) -join "`n"
    $ec = $LASTEXITCODE
    if ($ec -ne 0 -and $out -match $expectedDiag) {
        Write-Host "[PASS] $name (rejected with $expectedDiag)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected fail+$expectedDiag, got exit=$ec):`n$out"
        $script:failed++
    }
}

function Run-CheckPos([string]$name, [string]$code, [string[]]$extraArgs = @()) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code)
    $out = (& $ClefExe compile $src --check-only --analysis --no-cache @extraArgs 2>&1) -join "`n"
    $ec = $LASTEXITCODE
    if ($ec -eq 0 -and $out -notmatch '\b[1-9]\d*\s+violated\b' -and $out -notmatch 'sat:\s*[1-9]') {
        Write-Host "[PASS] $name (accepted)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected accept, got exit=$ec):`n$out"
        $script:failed++
    }
}

function Run-ProjNeg([string]$name, [hashtable]$files, [string]$projFile, [string]$expectedDiag) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($k in $files.Keys) {
        $p = Join-Path $dir $k
        $parent = Split-Path $p -Parent
        if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
        [System.IO.File]::WriteAllText($p, $files[$k])
    }
    $proj = Join-Path $dir $projFile
    $out = (& $ClefExe compile $proj --check-only --analysis --no-cache 2>&1) -join "`n"
    $ec = $LASTEXITCODE
    if ($ec -ne 0 -and $out -match $expectedDiag) {
        Write-Host "[PASS] $name (rejected with $expectedDiag)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected fail+$expectedDiag, got exit=$ec):`n$out"
        $script:failed++
    }
}

function Run-ProjPos([string]$name, [hashtable]$files, [string]$projFile) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($k in $files.Keys) {
        $p = Join-Path $dir $k
        $parent = Split-Path $p -Parent
        if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
        [System.IO.File]::WriteAllText($p, $files[$k])
    }
    $proj = Join-Path $dir $projFile
    $out = (& $ClefExe compile $proj --check-only --analysis --no-cache 2>&1) -join "`n"
    $ec = $LASTEXITCODE
    if ($ec -eq 0 -and $out -notmatch '\b[1-9]\d*\s+violated\b' -and $out -notmatch 'sat:\s*[1-9]') {
        Write-Host "[PASS] $name (accepted)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected accept, got exit=$ec):`n$out"
        $script:failed++
    }
}

function Run-E2ENative([string]$name, [string]$code, [string]$expectedOut = "") {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    $exe = Join-Path $dir "Test.exe"
    [System.IO.File]::WriteAllText($src, $code)
    $cout = (& $ClefExe compile $src --analysis --no-cache -o $exe 2>&1) -join "`n"
    $cec = $LASTEXITCODE
    if ($cec -ne 0 -or -not (Test-Path $exe)) {
        Write-Host "[FAIL] $name (compile failed exit=$cec):`n$cout"
        $script:failed++
        return
    }
    $rout = (& $exe 2>&1) -join "`n"
    $rec = $LASTEXITCODE
    if ($rec -eq 0 -and ($expectedOut -eq "" -or $rout.Trim() -eq $expectedOut)) {
        Write-Host "[PASS] $name (native compile & run OK)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (native run exit=$rec, expected='$expectedOut', got='$($rout.Trim())')"
        $script:failed++
    }
}

function Run-E2EJsir([string]$name, [string]$code, [string]$expectedOut) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    $js = Join-Path $dir "Test.mjs"
    [System.IO.File]::WriteAllText($src, $code)
    $cout = (& $ClefExe compile $src --target jsir --analysis --no-cache -o $js 2>&1) -join "`n"
    $cec = $LASTEXITCODE
    if ($cec -ne 0 -or -not (Test-Path $js)) {
        Write-Host "[FAIL] $name (JSIR compile failed exit=$cec):`n$cout"
        $script:failed++
        return
    }
    $rout = (& node $js 2>&1) -join "`n"
    $rec = $LASTEXITCODE
    if ($rec -eq 0 -and $rout.Trim() -eq $expectedOut) {
        Write-Host "[PASS] $name (Node.js: $($rout.Trim()))"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (Node.js exit=$rec, expected='$expectedOut', got='$($rout.Trim())')"
        $script:failed++
    }
}

# =========================================================================
# 3D.1 Access modifiers: public, internal, private (Set 0161)
# =========================================================================

$accessOkCode = @'
module TestAccess

module Core =
    type private Hidden = { A: int }
    type internal Shared = { B: int }
    let private secret = 40
    let internal helper (x: int) : int = x + secret
    let public api (x: int) : int =
        let h : Hidden = { A = helper x }
        h.A

[<EntryPoint>]
let main () : int =
    let s : Core.Shared = { B = 2 }
    let r = Core.api s.B
    if r = 42 && Core.helper 0 = 40 then
        Console.writeln "ACCESS_OK"
        0
    else
        Console.writeln $"FAIL r={r}"
        1
'@

Run-E2ENative "T1a_E2E_AccessModifiersSameProjectNative" $accessOkCode "ACCESS_OK"
Run-E2EJsir   "T1b_E2E_AccessModifiersSameProjectJsir"   $accessOkCode "ACCESS_OK"

Run-CheckNeg "T1c_Neg_PrivateFnOutsideNestedModRefused" @'
module Test
module Core =
    let private secret (x: int) : int = x + 1
let bad () : int = Core.secret 5
'@ "CLEF6002"

Run-CheckNeg "T1d_Neg_PrivateValOutsideNestedModRefused" @'
module Test
module Core =
    let private secret = 42
let bad () : int = Core.secret
'@ "CLEF6002"

Run-ProjNeg "T1e_Neg_PrivateFileScopedAcrossMultiFileModRefused" @{
    "App.fidproj" = @'
[package]
name = "App"
version = "0.1.0"

[build]
sources = ["FileA.clef", "FileB.clef"]
'@
    "FileA.clef" = @'
module MyLib.Core
let private secret = 42
let internal helper (x: int) : int = x + secret
'@
    "FileB.clef" = @'
module MyLib.Core
let bad () : int = secret
'@
} "App.fidproj" "CLEF6002"

Run-ProjPos "T1f_Pos_InternalSharedAcrossMultiFileModAccepted" @{
    "App.fidproj" = @'
[package]
name = "App"
version = "0.1.0"

[build]
sources = ["FileA.clef", "FileB.clef"]
'@
    "FileA.clef" = @'
module MyLib.Core
let private secret = 42
let internal helper (x: int) : int = x + secret
'@
    "FileB.clef" = @'
module MyLib.Core
let ok () : int = helper 1
'@
} "App.fidproj"

Run-CheckNeg "T1g_Neg_PrivateTypeOutsideNestedModRefused" @'
module Test
module Core =
    type private Hidden = { A: int }
let bad (h: Core.Hidden) : int = h.A
'@ "CLEF6002"

Run-CheckNeg "T1h_Neg_PublicFnLeaksPrivateReturnTypeRefused" @'
module Test
type private Hidden = { A: int }
let public expose () : Hidden = { A = 1 }
'@ "CLEF6001"

Run-CheckNeg "T1i_Neg_PublicFnLeaksInternalParamTypeRefused" @'
module Test
type internal Secret = { A: int }
let expose (s: Secret) : int = s.A
'@ "CLEF6001"

Run-CheckPos "T1j_Pos_InternalFnUsesInternalTypeAccepted" @'
module Test
type internal Secret = { A: int }
let internal useSecret (s: Secret) : int = s.A
'@

Run-CheckNeg "T1k_Neg_PrivateMemberOutsideEnclosingModRefused" @'
module Test
module M =
    type Counter =
        { Value: int }
        member private this.Raw () : int = this.Value
    let ok (c: Counter) : int = c.Raw ()
let bad (c: M.Counter) : int = c.Raw ()
'@ "CLEF6002"

Run-ProjNeg "T1l_Neg_InternalCrossProjectRefused" @{
    "Lib/Lib.fidproj" = @'
[package]
name = "Lib"
version = "0.1.0"

[build]
sources = ["Lib.clef"]
'@
    "Lib/Lib.clef" = @'
module Lib
let internal hiddenFn (x: int) : int = x + 1
let public apiFn (x: int) : int = hiddenFn x
'@
    "App/App.fidproj" = @'
[package]
name = "App"
version = "0.1.0"

[dependencies]
Lib = { path = "../Lib" }

[build]
sources = ["App.clef"]
'@
    "App/App.clef" = @'
module App
let bad () : int = Lib.hiddenFn 1
'@
} "App/App.fidproj" "CLEF6002"

# =========================================================================
# 3D.2 Type extensions: intrinsic & optional (Set 0169)
# =========================================================================

$extOkCode = @'
module TestTypeExtensions

module Geometry =
    type Point = { X: int; Y: int }

    type Point with
        member this.Norm1 = abs this.X + abs this.Y
        static member Origin = { X = 0; Y = 0 }

module PointExtras =
    open Geometry
    type Point with
        member this.ManhattanTo (other: Point) : int =
            abs (this.X - other.X) + abs (this.Y - other.Y)
        member this.Norm1 = 0

open Geometry
open PointExtras

[<EntryPoint>]
let main () : int =
    let p = { X = -3; Y = 4 }
    let q = { X = 1; Y = 1 }
    let o = Point.Origin
    // Intrinsic Norm1 wins over optional Norm1 (7, not 0); optional ManhattanTo is in scope (7)
    let n = p.Norm1
    let d = p.ManhattanTo q
    if n = 7 && d = 7 && o.X = 0 && o.Y = 0 then
        Console.writeln "EXT_OK"
        0
    else
        Console.writeln $"FAIL n={n} d={d}"
        1
'@

Run-E2ENative "T2a_E2E_TypeExtensionsIntrinsicAndOptionalNative" $extOkCode "EXT_OK"
Run-E2EJsir   "T2b_E2E_TypeExtensionsIntrinsicAndOptionalJsir"   $extOkCode "EXT_OK"

Run-CheckNeg "T2c_Neg_OptionalExtWithoutOpenRefused" @'
module Test
module Geometry =
    type Point = { X: int; Y: int }
module PointExtras =
    open Geometry
    type Point with
        member this.ManhattanTo (other: Point) : int =
            abs (this.X - other.X) + abs (this.Y - other.Y)
open Geometry
let bad (p: Point) (q: Point) : int = p.ManhattanTo q
'@ "CCS0039"

Run-CheckNeg "T2d_Neg_TypeExtOnAbbreviationRefused" @'
module Test
type Pair = int * int
type Pair with
    member this.First = 0
'@ "CLEF3021"

Run-CheckNeg "T2e_Neg_TypeExtWithFieldsRefused" @'
module Test
type Point = { X: int; Y: int }
type Point with { Z: int }
'@ "CLEF3022"

Run-CheckNeg "T2f_Neg_TypeExtWithUnionCasesRefused" @'
module Test
type Color = | Red | Blue
type Color with | Yellow
'@ "CLEF3022"

Run-CheckNeg "T2g_Neg_IntrinsicExtClashesWithFieldRefused" @'
module Test
type Point = { X: int; Y: int }
type Point with
    member this.X = 0
'@ "CLEF3016"

Run-CheckNeg "T2h_Neg_IntrinsicExtDuplicateMemberRefused" @'
module Test
type Point = { X: int; Y: int }
type Point with
    member this.Norm1 = this.X
    member this.Norm1 = this.Y
'@ "CLEF3017"

Run-CheckNeg "T2i_Neg_OptionalExtCannotInspectAbstractInternals" @'
module Test
signature S =
    type Handle
module Resource : S =
    type Handle = { Fd: int }
module Ext =
    open Resource
    type Handle with
        member this.Leak = this.Fd
'@ "CCS8461"

# =========================================================================
# 3D.3 Vacuous proof refusal (CLEF1002, Set 0209) & Falsifiable standing (Set 0009)
# =========================================================================

Run-CheckNeg "T3a_Neg_VacuousContradictorySingleRequireRefused" @'
module Test
let bad (x: int) : int =
    require (x > 0 && x < 0)
    ensure (fun r -> r = 42)
    x
'@ "CLEF1002"

Run-CheckNeg "T3b_Neg_VacuousContradictoryMultiRequireRefused" @'
module Test
let bad (x: int) : int =
    require (x > 10)
    require (x < 5)
    ensure (fun r -> r = 0)
    x
'@ "CLEF1002"

Run-CheckNeg "T3c_Neg_VacuousRequireFalseRefused" @'
module Test
let bad (x: int) : int =
    require false
    x
'@ "CLEF1002"

Run-CheckNeg "T3d_Neg_VacuousLemmaPremiseRefused" @'
module Test
prove badLemma (x: int) =
    require (x > 5 && x < 3)
    ensure (x = 999)
'@ "CLEF1002"

Run-CheckPos "T3e_Pos_SatisfiableRequireAccepted" @'
module Test
let ok (x: int) : int =
    require (x >= 0 && x <= 10)
    ensure (fun r -> r >= 0)
    x
'@

Run-CheckNeg "T3f_Neg_FalsifiableEnsureReportedDistinctly" @'
module Test
let bad (x: int) : int =
    require (x >= 0)
    ensure (fun r -> r > 0)
    x
'@ "ContractFalsifiable"

Run-CheckNeg "T3g_Neg_RefutedEnsureReportedAsRefuted" @'
module Test
let bad (x: int) : int =
    require (x > 0)
    ensure (fun r -> r < 0)
    x
'@ "CCS8482|ContractRefuted"

# =========================================================================
# Adversarial Red-Team Round 1 (RT01..RT34)
# =========================================================================

Run-CheckNeg "RT01_Neg_PrivateRecFnOutsideModRefused" @'
module Test
module Core =
    let rec private fact (n: int) : int = if n <= 1 then 1 else n * fact (n - 1)
let bad () : int = Core.fact 5
'@ "CLEF6002"

Run-CheckNeg "RT02_Neg_PrivateLiteralOutsideModRefused" @'
module Test
module Core =
    let literal private SECRET = 42
let bad () : int = Core.SECRET
'@ "CLEF6002"

Run-ProjNeg "RT03_Neg_PrivateModAcrossFilesRefused" @{
    "App.fidproj" = @'
[package]
name = "App"
version = "0.1.0"

[build]
sources = ["FileA.clef", "FileB.clef"]
'@
    "FileA.clef" = @'
module MyLib.A
module private HiddenMod =
    let f (x: int) : int = x + 1
'@
    "FileB.clef" = @'
module MyLib.B
let bad () : int = HiddenMod.f 1
'@
} "App.fidproj" "CLEF6002"

Run-CheckNeg "RT04_Neg_PublicRecLeaksPrivateFieldType" @'
module Test
type private H = { X: int }
type Pub = { H: H }
'@ "CLEF6001"

Run-CheckNeg "RT05_Neg_PublicDuLeaksInternalPayloadType" @'
module Test
type internal S = { X: int }
type PubDu = | Wrap of S
'@ "CLEF6001"

Run-CheckNeg "RT06_Neg_PublicFnLeaksCompositePrivateType" @'
module Test
type private H = { X: int }
let expose (xs: array<H>) : int = xs.Length
'@ "CLEF6001"

Run-CheckNeg "RT07_Neg_PublicFnInferredReturnLeaksPrivateType" @'
module Test
type private H = { A: int }
let expose () = { A = 1 }
'@ "CLEF6001"

Run-CheckNeg "RT08_Neg_PrivateDuCtorOutsideModRefused" @'
module Test
module M =
    type private PrivDu = | SecretCase of int
let bad () : int =
    match M.PrivDu.SecretCase 1 with
    | M.PrivDu.SecretCase x -> x
'@ "CLEF6002"

Run-CheckNeg "RT09_Neg_PrivateRecLiteralOutsideModRefused" @'
module Test
module M =
    type private Hidden = { SecretField: int }
let bad () : int =
    let h = { SecretField = 7 }
    h.SecretField
'@ "CLEF6002"

Run-ProjNeg "RT10_Neg_InternalTypeCrossProjectRefused" @{
    "Lib/Lib.fidproj" = @'
[package]
name = "Lib"
version = "0.1.0"

[build]
sources = ["Lib.clef"]
'@
    "Lib/Lib.clef" = @'
module Lib
type internal Shared = { V: int }
'@
    "App/App.fidproj" = @'
[package]
name = "App"
version = "0.1.0"

[dependencies]
Lib = { path = "../Lib" }

[build]
sources = ["App.clef"]
'@
    "App/App.clef" = @'
module App
let bad (s: Shared) : int = s.V
'@
} "App/App.fidproj" "CLEF6002"

Run-CheckNeg "RT11_Neg_PrivateExtMemberOutsideModRefused" @'
module Test
module M =
    type Point = { X: int }
    type Point with
        member private this.Secret = this.X
let bad (p: M.Point) : int = p.Secret
'@ "CLEF6002"

Run-CheckNeg "RT12_Neg_PrivateStaticMemberOutsideModRefused" @'
module Test
module M =
    type Point = { X: int }
    type Point with
        static member private Seed = { X = 99 }
let bad () : M.Point = M.Point.Seed
'@ "CLEF6002"

Run-CheckNeg "RT13_Neg_PublicMemberLeaksPrivateReturnType" @'
module Test
type private Secret = { V: int }
type Pub = { X: int }
type Pub with
    member this.Leak () : Secret = { V = this.X }
'@ "CLEF6001"

Run-CheckNeg "RT14_Neg_PrivateEnumOutsideModRefused" @'
module Test
module M =
    type private PrivEnum = | A = 0 | B = 1
let bad () : int = int M.PrivEnum.A
'@ "CLEF6002"

$rt15Code = @'
module TestDuExt
type Shape = | Circle of int | Square of int
type Shape with
    member this.Score =
        match this with
        | Circle r -> r * 3
        | Square s -> s * s
[<EntryPoint>]
let main () : int =
    let a = (Circle 4).Score
    let b = (Square 5).Score
    if a = 12 && b = 25 then
        Console.writeln "DU_EXT_OK"
        0
    else 1
'@
Run-E2ENative "RT15a_E2E_DuTypeExtensionNative" $rt15Code "DU_EXT_OK"
Run-E2EJsir   "RT15b_E2E_DuTypeExtensionJsir"   $rt15Code "DU_EXT_OK"

$rt16Code = @'
module TestEnumExt
type Dir = | N = 0 | S = 1
type Dir with
    member this.Flip =
        match this with
        | Dir.N -> Dir.S
        | Dir.S -> Dir.N
[<EntryPoint>]
let main () : int =
    let d = Dir.N.Flip
    if int d = 1 then
        Console.writeln "ENUM_EXT_OK"
        0
    else 1
'@
Run-E2ENative "RT16a_E2E_EnumTypeExtensionNative" $rt16Code "ENUM_EXT_OK"
Run-E2EJsir   "RT16b_E2E_EnumTypeExtensionJsir"   $rt16Code "ENUM_EXT_OK"

$rt17Code = @'
module TestQualExt
module Geometry =
    type Point = { X: int; Y: int }
    type Point with
        static member Make (x: int) (y: int) : Point = { X = x; Y = y }
        static member Origin = { X = 0; Y = 0 }
module Extras =
    type Geometry.Point with
        member this.Sum = this.X + this.Y
open Extras
[<EntryPoint>]
let main () : int =
    let p = Geometry.Point.Make 10 32
    let o = Geometry.Point.Origin
    if p.Sum = 42 && o.Sum = 0 then
        Console.writeln "QUAL_EXT_OK"
        0
    else 1
'@
Run-E2ENative "RT17a_E2E_QualExtAndStaticMethodNative" $rt17Code "QUAL_EXT_OK"
Run-E2EJsir   "RT17b_E2E_QualExtAndStaticMethodJsir"   $rt17Code "QUAL_EXT_OK"

Run-CheckNeg "RT19_Neg_IntrinsicExtClashesWithDuCase" @'
module Test
type Color = | Red | Blue
type Color with
    member this.Red = 0
'@ "CLEF3016"

Run-CheckNeg "RT20_Neg_IntrinsicExtClashesWithEnumCase" @'
module Test
type Dir = | North = 0 | South = 1
type Dir with
    member this.North = 0
'@ "CLEF3016"

Run-CheckNeg "RT21_Neg_DuplicateMemberAcrossInlineAndExt" @'
module Test
type Point =
    { X: int }
    member this.Get = this.X
type Point with
    member this.Get = 0
'@ "CLEF3017"

Run-ProjPos "RT22_Pos_SameModDiffFileOptionalExtAccepted" @{
    "App.fidproj" = @'
[package]
name = "App"
version = "0.1.0"

[build]
sources = ["FileA.clef", "FileB.clef"]
'@
    "FileA.clef" = @'
module Geo
type Point = { X: int }
'@
    "FileB.clef" = @'
module Geo
type Point with
    member this.Double = this.X * 2
let test (p: Point) : int = p.Double
'@
} "App.fidproj"

Run-CheckNeg "RT25_Neg_VacuousRelationalRequireRefused" @'
module Test
let bad (x: int) (y: int) : int =
    require (x < y && y < x)
    x
'@ "CLEF1002"

Run-CheckNeg "RT26_Neg_VacuousOctagonCycleRefused" @'
module Test
let bad (x: int) (y: int) (z: int) : int =
    require (x < y && y < z && z < x)
    x
'@ "CLEF1002"

Run-CheckNeg "RT27_Neg_VacuousEqNeqContradictionRefused" @'
module Test
let bad (x: int) : int =
    require (x = 5 && x <> 5)
    x
'@ "CLEF1002"

Run-CheckNeg "RT28_Neg_VacuousLiaRequireRefused" @'
module Test
let bad (x: int) (y: int) : int =
    require (x + y > 10 && x + y < 5)
    x
'@ "CLEF1002"

Run-CheckNeg "RT29_Neg_MultiVarFalsifiableEnsure" @'
module Test
let bad (x: int) (y: int) : int =
    require (x >= 0 && y >= 0)
    ensure (fun r -> r > 0)
    x + y
'@ "ContractFalsifiable"

Run-CheckNeg "RT30_Neg_UpperBoundFalsifiableEnsure" @'
module Test
let bad (x: int) : int =
    require (x >= 0 && x <= 10)
    ensure (fun r -> r < 10)
    x
'@ "ContractFalsifiable"

Run-CheckNeg "RT31_Neg_ProveAssertionFalsifiable" @'
module Test
let bad (x: int) : int =
    require (x >= 0)
    prove (x > 0)
    x
'@ "ContractFalsifiable"

Run-CheckNeg "RT32_Neg_BareProveLemmaFalsifiable" @'
module Test
prove badProp (x: int) = x > 0
'@ "ContractFalsifiable"

Run-CheckNeg "RT33_Neg_TrulyUnsettledNotFalsifiable" @'
module Test
let rec opaque (n: int) : int =
    if n <= 0 then 1 else opaque (n - 1)
let g (x: int) : int =
    require (x >= 0)
    ensure (fun r -> r > 0)
    opaque x
'@ "PostconditionUnsettled|ContractUnsettled"

Run-CheckNeg "RT46_Neg_MutatedEGraphStaysUnsettledNotFalsifiable" @'
module Test
type Box = { mutable V: int }
let f (x: int) : int = x * 3 + 1
let badFld (r: Box) (b: int) : int =
    require (f r.V = 7)
    ensure (fun res -> res = 7)
    r.V <- b
    f r.V
'@ "PostconditionUnsettled|ContractUnsettled"

# =========================================================================
# Adversarial Red-Team Round 2 (RT34..RT45)
# =========================================================================

Run-CheckNeg "RT34_Neg_PublicFnLeaksPrivateEnum" @'
module Test
type private PrivEnum = | A = 0 | B = 1
let expose () : PrivEnum = PrivEnum.A
'@ "CLEF6001"

Run-CheckNeg "RT35_Neg_DeepCompositePrivateTypeLeak" @'
module Test
type private Secret = { V: int }
let expose (x: option<int * Secret>) : int =
    match x with
    | Some (k, _) -> k
    | None -> 0
'@ "CLEF6001"

Run-CheckNeg "RT36_Neg_OpenDoesNotExposePrivateFn" @'
module Test
module Core =
    let private secret (x: int) : int = x + 1
open Core
let bad () : int = secret 5
'@ "CLEF6002"

Run-CheckNeg "RT37_Neg_OpenDoesNotExposePrivateNullaryDu" @'
module Test
module Core =
    type private PrivFlag = | On | Off
open Core
let bad () : int =
    match On with
    | On -> 1
    | Off -> 0
'@ "CLEF6002"

Run-CheckNeg "RT38_Neg_PrivateRecOrderOutsideModRefused" @'
module Test
module Core =
    let private rec loop (n: int) : int = if n <= 0 then 0 else loop (n - 1)
let bad () : int = Core.loop 3
'@ "CLEF6002"

$rt39Code = @'
module TestChainedExt
module Geometry =
    type Point = { X: int; Y: int }
    type Point with
        static member Make (x: int) (y: int) : Point = { X = x; Y = y }
        static member Origin = { X = 0; Y = 0 }
module Ops =
    type Geometry.Point with
        member this.ManhattanTo (other: Geometry.Point) : int =
            abs (this.X - other.X) + abs (this.Y - other.Y)
open Ops
[<EntryPoint>]
let main () : int =
    let d = (Geometry.Point.Make (-3) 4).ManhattanTo Geometry.Point.Origin
    if d = 7 then
        Console.writeln "CHAIN_EXT_OK"
        0
    else 1
'@
Run-E2ENative "RT39a_E2E_ChainedExtMethodNative" $rt39Code "CHAIN_EXT_OK"
Run-E2EJsir   "RT39b_E2E_ChainedExtMethodJsir"   $rt39Code "CHAIN_EXT_OK"

$rt40Code = @'
module TestMultiOpenExt
module Core =
    type Box = { V: int }
module Ext1 =
    type Core.Box with
        member this.Tag = 1
module Ext2 =
    type Core.Box with
        member this.Tag = 2
open Ext1
open Ext2
[<EntryPoint>]
let main () : int =
    let b : Core.Box = { V = 10 }
    if b.Tag = 2 then
        Console.writeln "MULTI_OPEN_EXT_OK"
        0
    else 1
'@
Run-E2ENative "RT40a_E2E_MostRecentOpenExtWinsNative" $rt40Code "MULTI_OPEN_EXT_OK"
Run-E2EJsir   "RT40b_E2E_MostRecentOpenExtWinsJsir"   $rt40Code "MULTI_OPEN_EXT_OK"

$rt41Code = @'
module TestNoCopyExt
type Handle : struct, noCopy = { Fd: int }
type Handle with
    member this.Raw = this.Fd
[<EntryPoint>]
let main () : int =
    let h : Handle = { Fd = 9 }
    if h.Raw = 9 then
        Console.writeln "NOCOPY_EXT_OK"
        0
    else 1
'@
Run-E2ENative "RT41a_E2E_NoCopyStructExtNative" $rt41Code "NOCOPY_EXT_OK"
Run-E2EJsir   "RT41b_E2E_NoCopyStructExtJsir"   $rt41Code "NOCOPY_EXT_OK"

Run-CheckNeg "RT42_Neg_VacuousNotEqRefused" @'
module Test
let bad (x: int) : int =
    require (not (x = x))
    x
'@ "CLEF1002"

Run-CheckNeg "RT43_Neg_VacuousConstFalseRefused" @'
module Test
let bad (x: int) : int =
    require (0 = 1)
    x
'@ "CLEF1002"

Run-CheckNeg "RT44_Neg_NegBoundFalsifiableEnsure" @'
module Test
let bad (x: int) : int =
    require (x <= 0)
    ensure (fun r -> r < 0)
    x
'@ "ContractFalsifiable"

Run-CheckNeg "RT45_Neg_JsonOutputVacuousAndFalsifiable" @'
module Test
let badVac (x: int) : int =
    require (x > 5 && x < 2)
    x
let badFals (x: int) : int =
    require (x >= 0)
    ensure (fun r -> r > 0)
    x
'@ '"code":"CLEF1002".*"category":"ContractFalsifiable"|"category":"ContractFalsifiable".*"code":"CLEF1002"' @("--diag-format", "json")

Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "Summary: passed=$passed failed=$failed"
if ($failed -gt 0) { exit 1 } else { exit 0 }
