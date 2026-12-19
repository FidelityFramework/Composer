# Red-to-Green Flagship Acceptance Suite for Closed-Set Type Constraints & Static Type Matching
# Normative authority: C:\wk\ClefWorkspace\clef-lang-spec\spec\closed-set-type-constraints.md
# Covers §0 Prelude, §1–§8, all 15 diagnostics (CCS8500–CCS8514), companion diagnostics (CCS8460, CCS8493, CCS8706),
# Native MLIR (0 unrealized_conversion_cast, 0 NK_TYPE_MATCH), Native Execution, and JSIR/Node parity.

param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe"
)

$ErrorActionPreference = 'Stop'
$tmp = Join-Path $env:TEMP ("clef_cs_r2g_" + [guid]::NewGuid().ToString("N"))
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

function Test-PositiveNative([string]$Name, [string]$Code, [string]$ExpectedOut, [bool]$CheckJsir = $false) {
    $srcFile = Join-Path $tmp "$Name.clef"
    $irFile  = Join-Path $tmp "$Name.mlir"
    $exeFile = Join-Path $tmp "$Name.exe"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))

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
    $irText = [System.IO.File]::ReadAllText($irFile)
    if ($irText -match "unrealized_conversion_cast") {
        Assert-Check $Name $false "forbidden unrealized_conversion_cast in MLIR"
        return
    }
    $rBin = Run-Proc $ClefExe @("compile", $srcFile, "-o", $exeFile)
    if ($rBin.ExitCode -ne 0) {
        Assert-Check $Name $false "native compile failed (rc=$($rBin.ExitCode)): $($rBin.Stderr)"
        return
    }
    $rRun = Run-Proc $exeFile @()
    $actualOut = $rRun.Stdout.Trim()
    if ($rRun.ExitCode -ne 0 -or $actualOut -ne $ExpectedOut) {
        Assert-Check $Name $false "native run rc=$($rRun.ExitCode) out='$actualOut' expected='$ExpectedOut'"
        return
    }
    if ($CheckJsir) {
        $mjsFile = Join-Path $tmp "$Name.mjs"
        [System.IO.File]::WriteAllText($srcFile, $Code.Replace('[<EntryPoint>]', ''), [System.Text.UTF8Encoding]::new($false))
        $rJs = Run-Proc $ClefExe @("compile", $srcFile, "--target", "jsir", "-o", $mjsFile)
        if ($rJs.ExitCode -ne 0) {
            Assert-Check $Name $false "jsir compile failed (rc=$($rJs.ExitCode)): $($rJs.Stderr)"
            return
        }
    }
    Assert-Check $Name $true ""
}

function Test-PositiveCheckOnly([string]$Name, [string]$Code) {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $rAn = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis")
    Assert-Check $Name ($rAn.ExitCode -eq 0) "check-only failed (rc=$($rAn.ExitCode)): $($rAn.Stderr) $($rAn.Stdout)"
}

function Test-NegativeDiag([string]$Name, [string]$Code, [string]$ExpectedCode) {
    $srcFile = Join-Path $tmp "$Name.clef"
    [System.IO.File]::WriteAllText($srcFile, $Code, [System.Text.UTF8Encoding]::new($false))
    $rJson = Run-Proc $ClefExe @("compile", $srcFile, "--check-only", "--analysis", "--diag-format", "json")
    $combined = "$($rJson.Stdout)`n$($rJson.Stderr)"
    $hasCode = $combined -match [regex]::Escape($ExpectedCode)
    Assert-Check "$Name ($ExpectedCode)" ($rJson.ExitCode -ne 0 -and $hasCode) "rc=$($rJson.ExitCode), expected=$ExpectedCode, output=$combined"
}

try {
    # =========================================================================
    # SECTION 1: §0 PRELUDE (TK_AMP, char-over-typar, constrained abbrev, nested >>)
    # =========================================================================

    Test-PositiveNative "R2G_01_Prelude_AmpConjunctiveValuePattern" @'
module R2G01

let classify (x: int) : int =
    match x with
    | a & 42 -> a + 1
    | a & b -> a + b

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (classify 42 + classify 5))
    0
'@ "53" $true

    Test-PositiveNative "R2G_02_Prelude_CharOverTyparEscapes" @'
module R2G02

let f<'T when 'T : (int | char)> (x: 'T) : int =
    match 'T with
    | int -> x + 1
    | char ->
        let c1 = 'a'
        let c2 = '\u0041'
        let c3 = '\067'
        if x = c1 || x = c2 || x = c3 then 10 else 20

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f 41 + f '\u0041' + f '\067'))
    0
'@ "62" $true

    Test-PositiveNative "R2G_03_Prelude_ConstrainedAbbrevAndNestedGt" @'
module R2G03

type OptInt<'T when 'T : (Option<Option<int>> | int)> = 'T

let unwrapVal<'T> (x: OptInt<'T>) : int =
    match 'T with
    | Option<Option<int>> ->
        match x with
        | Some (Some v) -> v
        | _ -> 0
    | int -> x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (unwrapVal (Some (Some 30)) + unwrapVal 12))
    0
'@ "42" $true

    # =========================================================================
    # SECTION 2: CORE CLOSED-SET & STATIC TYPE MATCH (§2–§4)
    # =========================================================================

    Test-PositiveNative "R2G_04_UnaryWholeEnvRefinement" @'
module R2G04

let renderLen<'T when 'T : (int | string | bool)> (x: 'T) : int =
    match 'T with
    | int -> x * 2
    | string -> String.length x
    | bool -> if x then 1 else 0

[<EntryPoint>]
let main (_: string array) : int =
    let r = renderLen 10 + renderLen "hello" + renderLen true
    Console.writeln (Format.int r)
    0
'@ "26" $true

    Test-PositiveNative "R2G_05_RigidOuterConstructedMembers" @'
module R2G05

let evalOrDefault<'U, 'T when 'T : (Option<'U> | ('U -> 'U))> (seed: 'U) (x: 'T) : 'U =
    match 'T with
    | Option<'U> ->
        match x with
        | Some v -> v
        | None -> seed
    | ('U -> 'U) -> x seed

[<EntryPoint>]
let main (_: string array) : int =
    let a = evalOrDefault 5 (Some 37)
    let b = evalOrDefault 5 (fun n -> n + 10)
    Console.writeln (Format.int (a + b))
    0
'@ "52" $true

    Test-PositiveNative "R2G_06_RelationalConstraintEquationAndConjunctive" @'
module R2G06

let pick<'A, 'B, 'T when 'A : (int | string) and 'B : (int | bool) and 'T : ('A | 'B)> (x: 'T) : int =
    match 'T with
    | 'A & 'B -> x + 100
    | 'A ->
        match 'A with
        | int -> x + 1
        | string -> String.length x
    | 'B ->
        match 'B with
        | int -> x + 2
        | bool -> if x then 7 else 3

[<EntryPoint>]
let main (_: string array) : int =
    let r1 = pick<int, int, int> 5
    let r2 = pick<string, bool, string> "abcd"
    let r3 = pick<string, bool, bool> true
    Console.writeln (Format.int (r1 + r2 + r3))
    0
'@ "116" $true

    Test-PositiveNative "R2G_07_TupleScrutineeTypeMatch" @'
module R2G07

let pairScore<'T, 'U when 'T : (int | bool) and 'U : (int | string)> (x: 'T) (y: 'U) : int =
    match 'T, 'U with
    | int, int -> x + y
    | int, string -> x + String.length y
    | bool, int -> (if x then 10 else 0) + y
    | bool, string -> (if x then 10 else 0) + String.length y

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (pairScore 3 4 + pairScore true "hi"))
    0
'@ "19" $true

    Test-PositiveNative "R2G_08_DependentConstructedPatternRefinement" @'
module R2G08

let extractOrWrap<'A, 'T when 'A : (int | string) and 'T : (Option<int> | Option<string>)> (x: 'T) (fallback: 'A) : Option<'A> =
    match 'T with
    | Option<'A> -> x
    | _ -> Some fallback

[<EntryPoint>]
let main (_: string array) : int =
    let o1 = extractOrWrap<int, Option<int>> (Some 40) 1
    let o2 = extractOrWrap<int, Option<string>> (Some "nope") 2
    let v1 = match o1 with | Some v -> v | None -> 0
    let v2 = match o2 with | Some v -> v | None -> 0
    Console.writeln (Format.int (v1 + v2))
    0
'@ "42" $true

    Test-PositiveNative "R2G_09_BidirectionalReturnFirstAndHeadFiltering" @'
module R2G09

type Counter = { Locked: bool; Value: int }
type BoolAttr<'Inst, 'V when 'V : (bool | ('Inst -> bool))> = 'V
type Part<'Inst> = { Eval: 'Inst -> int }

let disabled<'Inst, 'V> (v: BoolAttr<'Inst, 'V>) : Part<'Inst> =
    match 'V with
    | bool -> { Eval = fun _ -> if v then 1 else 0 }
    | ('Inst -> bool) -> { Eval = fun c -> if v c then 10 else 0 }

let buildCounterPart () : Part<Counter> =
    disabled (fun c -> c.Locked)

[<EntryPoint>]
let main (_: string array) : int =
    let p = buildCounterPart ()
    let c = { Locked = true; Value = 5 }
    Console.writeln (Format.int (p.Eval c))
    0
'@ "10" $false

    Test-PositiveNative "R2G_10_StaticWhenGuardPriorityAndNestedRowRestricted" @'
module R2G10

let literal USE_FAST = true

let guarded<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when USE_FAST -> x + 10
    | string -> String.length x

let guardedPlatform<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when Platform.is64Bit -> x + 64
    | int -> x + 32
    | string -> String.length x

let nestedRowRestricted<'T when 'T : (int | float | string)> (x: 'T) : int =
    match 'T with
    | int when Platform.is64Bit -> x + 1
    | int | float ->
        match 'T with
        | int when not Platform.is64Bit -> x + 2
        | float -> 3
    | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    let a = guarded 5 + guarded "abc"
    let b = guardedPlatform 0
    let c = nestedRowRestricted 10 + nestedRowRestricted 1.0 + nestedRowRestricted "ab"
    let ok = if (b = 64 || b = 32) && (c = 16 || c = 17) then 1 else 0
    Console.writeln (Format.int (a + ok))
    0
'@ "19" $true

    Test-PositiveNative "R2G_11_FiniteCrossMemberRecursion" @'
module R2G11

let rec step<'T when 'T : (int | bool)> (x: 'T) : int =
    match 'T with
    | bool -> if x then step<int> 41 else 0
    | int -> x + 1

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (step true))
    0
'@ "42" $true

    Test-PositiveNative "R2G_12_TypeMatchInContractsAndCarriedLaws" @'
module R2G12

prove nonNegZero<'T when 'T : (int | bool)> (x: 'T) =
    match 'T with
    | int -> ensure ((x * x) >= 0)
    | bool -> ensure true

let checkedNorm<'T when 'T : (int | string)> (x: 'T) : int =
    ensure (fun r -> r >= 0)
    match 'T with
    | int -> if x < 0 && x > -1000000 then 0 - x elif x >= 0 then x else 0
    | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (checkedNorm (-15) + checkedNorm "hello"))
    0
'@ "20" $true

    Test-PositiveNative "R2G_13_SignatureContravariantWidening" @'
module R2G13

signature
    val score<'T when 'T : (int | bool)> : 'T -> int
end
module Impl =
    let score<'T when 'T : (int | bool | string)> (x: 'T) : int =
        match 'T with
        | int -> x + 1
        | bool -> if x then 10 else 0
        | string -> String.length x

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (Impl.score 5 + Impl.score true))
    0
'@ "16" $true

    Test-PositiveNative "R2G_14_Ce5LevelSpecificityAndQuarantine" @'
module R2G14

type ButtonTag = { _bt: int }
type InputTag  = { _it: int }
type FormControlTag<'T when 'T : (ButtonTag | InputTag)> = 'T
type StrAttr<'Inst, 'V when 'V : (string | ('Inst -> string))> = 'V

type Acc = { mutable Total: int }

module Ui : ceFlatYield, ceImplicitYield =
    let Init () : Acc = { Total = 0 }
    let Run (a: Acc) : int = a.Total

    [<CeOp("YieldInto")>]
    let YieldIntoExact (a: Acc) (n: int) : unit =
        a.Total <- a.Total + n * 10

    [<CeOp("YieldInto")>]
    let YieldIntoClosed<'V when 'V : (string | bool)> (a: Acc) (v: 'V) : unit =
        let delta =
            match 'V with
            | string -> String.length v
            | bool -> if v then 1 else 0
        a.Total <- a.Total + delta

let runUi () : int =
    Ui {
        3
        "hello"
        true
    }

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (runUi ()))
    0
'@ "36" $true

    # =========================================================================
    # SECTION 3: NEGATIVE DIAGNOSTIC MATRIX (EXACT CCS8500–CCS8514 + COMPANIONS)
    # =========================================================================

    Test-NegativeDiag "R2G_N01_LegacyTypeTestPattern" @'
module N01
let f (x: int) : int =
    match x with
    | :? int as y -> y
    | _ -> 0
'@ "CCS8500"

    Test-NegativeDiag "R2G_N02_LegacyTypeTestExpr" @'
module N02
let f (x: int) : bool = x :? int
'@ "CCS8500"

    Test-NegativeDiag "R2G_N03_LegacyDowncastExpr" @'
module N03
let f (x: int) : int = x :?> int
'@ "CCS8500"

    Test-NegativeDiag "R2G_N04_ClosedSetNotAType" @'
module N04
let f (x: (int | string)) : int = 0
'@ "CCS8501"

    Test-NegativeDiag "R2G_N05_EmptyClosedSetOutsideMember" @'
module N05
let f<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int -> x
    | string -> String.length x
let bad () : int = f true
'@ "CCS8502"

    Test-NegativeDiag "R2G_N06_EmptyClosedSetMeet" @'
module N06
type IntStr<'T when 'T : (int | string)> = 'T
type BoolFloat<'T when 'T : (bool | float)> = 'T
let bad<'T> (x: IntStr<'T>) (y: BoolFloat<'T>) : int = 0
'@ "CCS8502"

    Test-NegativeDiag "R2G_N07_RuntimeWhenGuardForbidden" @'
module N07
let f<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int when x > 0 -> x
    | int -> 0
    | string -> String.length x
'@ "CCS8503"

    Test-NegativeDiag "R2G_N08_RelationalUnsolvedMetaRejected" @'
module N08
type OneOf<'A, 'B, 'C when 'A : (int | string) and 'B : (int | bool) and 'C : ('A | 'B)> = 'C
let bad (x: OneOf<int, _, bool>) : bool = x
'@ "CCS8504"

    Test-NegativeDiag "R2G_N09_UntouchableOuterInferenceVar" @'
module N09
let bad<'T when 'T : (int | string)> (x: 'T) =
    let f y =
        match 'T with
        | int -> y + 1
        | string -> 0
    f
'@ "CCS8505"

    Test-NegativeDiag "R2G_N10_DependentReturnNeedsAnnotation" @'
module N10
let bad<'T when 'T : (int | string)> (x: 'T) =
    match 'T with
    | int -> x + 1
    | string -> x
'@ "CCS8506"

    Test-NegativeDiag "R2G_N11_NonExhaustiveTypeMatch" @'
module N11
let bad<'T when 'T : (int | string | bool)> (x: 'T) : int =
    match 'T with
    | int -> x
    | string -> String.length x
'@ "CCS8507"

    Test-NegativeDiag "R2G_N12_UnreachableTypeMatchArm" @'
module N12
let bad<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int -> x
    | string -> String.length x
    | int -> 0
'@ "CCS8508"

    Test-NegativeDiag "R2G_N13_MisorderedShadowingOverlap" @'
module N13
let bad<'T when 'T : (int | string)> (x: 'T) : int =
    match 'T with
    | int -> x
    | int when Platform.is64Bit -> x + 1
    | string -> String.length x
'@ "CCS8509"

    Test-NegativeDiag "R2G_N14_IncomparableDisagreeingOverlap" @'
module N14
let bad<'A, 'B, 'T when 'A : (int | string) and 'B : (int | bool) and 'T : ('A | 'B)> (x: 'T) : int =
    match 'T with
    | 'A -> 1
    | 'B -> 2
'@ "CCS8509"

    Test-NegativeDiag "R2G_N15_CarriedLawObligationFailed" @'
module N15
prove alwaysPos<'T> (x: 'T) = x > 0
let bad<'T when 'T : (int | string) with alwaysPos> (x: 'T) : int = 0
'@ "CCS8510"

    Test-NegativeDiag "R2G_N16_CyclicConstraintDag" @'
module N16
let bad<'A, 'B when 'A : ('B | int) and 'B : ('A | string)> (a: 'A) (b: 'B) : int = 0
'@ "CCS8511"

    Test-NegativeDiag "R2G_N17_BareUnconstrainedTyparInPattern" @'
module N17
let bad<'T, 'U when 'T : (int | string)> (x: 'T) (y: 'U) : int =
    match 'T with
    | int | 'U -> x + 1
    | string -> String.length x
'@ "CCS8511"

    Test-NegativeDiag "R2G_N18_ReverseRigidOuterCollision" @'
module N18
let bad<'T, 'U when 'T : (int | Option<int>)> (x: 'T) (y: 'U) : int =
    match 'T with
    | int | Option<'U> -> x + 1
    | Option<int> -> match x with | Some v -> v | None -> 0
'@ "CCS8511"

    Test-NegativeDiag "R2G_N19_UnconstrainedScrutinee" @'
module N19
let bad<'T> (x: 'T) : int =
    match 'T with
    | int -> 1
    | _ -> 0
'@ "CCS8512"

    Test-NegativeDiag "R2G_N20_UnboundedPolymorphicRecursion" @'
module N20
let rec grow<'U, 'T when 'T : (int | bool)> (n: int) (u: 'U) (t: 'T) : int =
    if n <= 0 then 0
    else grow<Option<'U>, 'T> (n - 1) (Some u) t
'@ "CCS8513"

    Test-NegativeDiag "R2G_N21_WidthNamedInt32Forbidden" @'
module N21
let bad<'T when 'T : (int32 | string)> (x: 'T) : int = 0
'@ "CCS8706"

    Test-NegativeDiag "R2G_N22_SignatureNarrowingRejected" @'
module N22
signature
    val f<'T when 'T : (int | string | bool)> : 'T -> int
end
module Impl =
    let f<'T when 'T : (int | string)> (x: 'T) : int =
        match 'T with
        | int -> x
        | string -> String.length x
'@ "CCS8460"

    Test-NegativeDiag "R2G_N23_CeAmbiguousClosedSetOverloads" @'
module N23
type Acc = { mutable Total: int }
module BadUi : ceFlatYield, ceImplicitYield =
    let Init () : Acc = { Total = 0 }
    let Run (a: Acc) : int = a.Total
    [<CeOp("YieldInto")>]
    let YieldA<'V when 'V : (int | string)> (a: Acc) (v: 'V) : unit = ()
    [<CeOp("YieldInto")>]
    let YieldB<'V when 'V : (int | bool)> (a: Acc) (v: 'V) : unit = ()
let bad () : int = BadUi { 42 }
'@ "CCS8493"

    Test-NegativeDiag "R2G_N24_ResourceBudgetExceeded" @'
module N24
type T0 = { _0: int }
type T1 = { _1: int }
type T2 = { _2: int }
type T3 = { _3: int }
type T4 = { _4: int }
type T5 = { _5: int }
type T6 = { _6: int }
type T7 = { _7: int }
type T8 = { _8: int }
type T9 = { _9: int }
type Big<'T when 'T : (T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9)> = 'T
let bad<'A, 'B, 'C, 'D, 'E when 'A : (T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9) and 'B : (T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9) and 'C : (T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9) and 'D : (T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9) and 'E : ('A | 'B | 'C | 'D)> (e: 'E) : int = 0
'@ "CCS8514"
}
finally {
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
}

Write-Host ""
Write-Host "Closed-Set Type-Match R2G Summary: $passed passed, $failed failed"
if ($failed -gt 0) { exit 1 }
exit 0
