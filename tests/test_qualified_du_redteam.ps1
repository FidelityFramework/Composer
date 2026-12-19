# Adversarial Red-Team Test Suite for Qualified DU Access & ProofKernel Fieldless DU Support
# Probes colliding builtins/params, ProofKernel soundness (pos + neg), generics + CE,
# invariant DUs (CCS8485 / CCS8482), large TagOnly dispatch, negative patterns, and sealed payload opacity.
param(
    [string]$ClefExe = "$env:LOCALAPPDATA\Clef\bin\clef.exe",
    [switch]$Strict
)

$ErrorActionPreference = 'Stop'
$script:pass = 0
$script:fail = 0
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_qdu_rt_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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

Write-Host "=== Qualified DU Adversarial Red-Team Suite ===" -ForegroundColor Cyan

# RT_01: Colliding builtin case names (`None`, `Ok`, `Error`, `Int`) across 3 DUs + real Option
Assert-Test "RT_01_ShadowingCollision_BuiltinsAndOption" {
    $src = @'
module Rt01
type StatusA =
    | None
    | Ok of int
    | Error of int

type StatusB =
    | None
    | Ok of int
    | Error of int

type TokKind =
    | None
    | Int
    | Str

let checkA (a: StatusA) : int =
    match a with
    | StatusA.None -> 1
    | StatusA.Ok v -> v + 10
    | StatusA.Error e -> e + 100

let checkB (b: StatusB) : int =
    match b with
    | StatusB.None -> 2
    | StatusB.Ok v -> v + 20
    | StatusB.Error e -> e + 200

let checkTok (t: TokKind) : int =
    if t = TokKind.None then 3
    elif t = TokKind.Int then 30
    else 300

let checkOpt (o: int option) : int =
    match o with
    | None -> 4
    | Some x -> x + 40

[<EntryPoint>]
let main (_: string array) : int =
    let r =
        checkA StatusA.None + checkA (StatusA.Ok 5) + checkA (StatusA.Error 6) +
        checkB StatusB.None + checkB (StatusB.Ok 7) + checkB (StatusB.Error 8) +
        checkTok TokKind.None + checkTok TokKind.Int + checkTok TokKind.Str +
        checkOpt None + checkOpt (Some 9)
    Console.writeln (Format.int r)
    0
'@
    # (1 + 15 + 106) + (2 + 27 + 208) + (3 + 30 + 300) + (4 + 49) = 122 + 237 + 333 + 53 = 745
    Compile-And-Run-Parity "rt01" $src "745"
}

# RT_02: ProofKernel fieldless DU contracts, param-name capture immunity, and unsoundness rejection
Assert-Test "RT_02_ProofKernel_NullaryDu_SoundnessAndCaptureImmunity" {
    $posSrc = @'
module Rt02Pos
type Verdict =
    | Admitted
    | Open
    | Rejected

// Parameter literally named `Open` must NOT capture `Verdict.Open` in ProofKernel!
let classify (Open: int) (err: int) : Verdict =
    require (Open >= 0 && err >= 0)
    ensure fun r ->
        (r = Verdict.Admitted || r = Verdict.Open || r = Verdict.Rejected) &&
        (err = 0 || r = Verdict.Rejected)
    if err > 0 then Verdict.Rejected
    elif Open > 0 then Verdict.Open
    else Verdict.Admitted

let unwrapOrZero (v: Verdict) : int =
    require (v <> Verdict.Rejected)
    ensure fun r -> r >= 0 && r <= 1
    match v with
    | Verdict.Admitted -> 0
    | Verdict.Open -> 1
    | Verdict.Rejected -> 999

prove verdict_lemma (Open: int) (err: int) =
    require (Open >= 0 && err >= 0)
    let v =
        if err > 0 then Verdict.Rejected
        elif Open > 0 then Verdict.Open
        else Verdict.Admitted
    ensure ((v = Verdict.Admitted || v = Verdict.Open || v = Verdict.Rejected) &&
            (err = 0 || v = Verdict.Rejected))

[<EntryPoint>]
let main (_: string array) : int =
    let a = unwrapOrZero (classify 0 0)
    let b = unwrapOrZero (classify 3 0)
    Console.writeln (Format.int (a * 10 + b))
    0
'@
    $err = Compile-And-Run-Parity "rt02_pos" $posSrc "1"
    if ($err -ne "") { return "positive failed: $err" }

    # Negative 1: false postcondition on fieldless DU MUST be rejected (CCS8482/CCS8483)
    $neg1 = @'
module Rt02Neg1
type Verdict =
    | Admitted
    | Open
    | Rejected

let bad (err: int) : Verdict =
    require (err >= 0)
    ensure fun r -> r = Verdict.Admitted
    if err > 0 then Verdict.Rejected else Verdict.Admitted
'@
    $r1 = Run-Clef "rt02_neg1" $neg1 @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r1.Exit -eq 0 -or ($r1.Text -notmatch 'CCS8482|CCS8483')) {
        return "false fieldless DU ensure was NOT rejected with CCS8482/CCS8483: $($r1.Text)"
    }

    # Negative 2: payload DU mixed with nullary DU MUST NOT falsely prove nullary equality
    $neg2 = @'
module Rt02Neg2
type Mix =
    | A
    | Mid of int
    | B

let badMix (c: bool) : Mix =
    ensure fun r -> r = Mix.A
    if c then Mix.A else Mix.Mid 5
'@
    $r2 = Run-Clef "rt02_neg2" $neg2 @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r2.Exit -eq 0 -or ($r2.Text -notmatch 'CCS8482|CCS8483')) {
        return "false mixed-payload DU ensure was NOT rejected: $($r2.Text)"
    }
    return ""
}

# RT_03: Generic functions (tcCloneAstSubtree with PatCtor Aux qualifier) + CE blocks
Assert-Test "RT_03_Generics_And_CeBlock_QualifiedDu" {
    $src = @'
module Rt03

type Box =
    | Empty
    | Hold of int

type Step =
    | Start
    | Done

module IdCe : ceBuilder =
    let Bind (x: int) (f: int -> Step) : Step = f x
    let Return (s: Step) : Step = s

let genericUnwrap<'T> (b: Box) (fallback: 'T) (wrap: int -> 'T) : 'T =
    match b with
    | Box.Empty -> fallback
    | Box.Hold n -> wrap n

let runCe (n: int) : Step =
    IdCe {
        let! v = n
        if v > 0 then
            return Step.Done
        else
            return Step.Start
    }

let stepCode (s: Step) : int =
    match s with
    | Step.Start -> 1
    | Step.Done -> 2

[<EntryPoint>]
let main (_: string array) : int =
    let a = genericUnwrap Box.Empty 10 (fun x -> x + 1)
    let b = genericUnwrap (Box.Hold 20) 0 (fun x -> x + 5)
    let c = stepCode (runCe 0) + stepCode (runCe 7) * 10
    Console.writeln (Format.int (a + b + c))
    0
'@
    # a=10, b=25, c=1+20=21 -> 56
    Compile-And-Run-Parity "rt03" $src "56"
}

# RT_04: Invariant DU with qualified construction, violation rejection, and CCS8485 unapplied check
Assert-Test "RT_04_InvariantDu_QualifiedAccess" {
    $okSrc = @'
module Rt04Ok
type PosVal =
    | Zero
    | Pos of int
    invariant fun this -> (match this with | PosVal.Zero -> true | PosVal.Pos n -> n > 0)

let toInt (p: PosVal) : int =
    match p with
    | PosVal.Zero -> 0
    | PosVal.Pos n -> n

[<EntryPoint>]
let main (_: string array) : int =
    let a = PosVal.Zero
    let b = PosVal.Pos 42
    Console.writeln (Format.int (toInt a + toInt b))
    0
'@
    $err = Compile-And-Run-Parity "rt04_ok" $okSrc "42"
    if ($err -ne "") { return "positive invariant DU failed: $err" }

    $badInv = @'
module Rt04BadInv
type PosVal =
    | Zero
    | Pos of int
    invariant fun this -> (match this with | PosVal.Zero -> true | PosVal.Pos n -> n > 0)

let bad () : PosVal = PosVal.Pos (-3)
'@
    $r1 = Run-Clef "rt04_badinv" $badInv @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($r1.Exit -eq 0 -or ($r1.Text -notmatch 'CCS8482|CCS8483')) {
        return "invariant violation on qualified PosVal.Pos (-3) was NOT rejected: $($r1.Text)"
    }

    $badUnapplied = @'
module Rt04BadUnapplied
type PosVal =
    | Zero
    | Pos of int
    invariant fun this -> (match this with | PosVal.Zero -> true | PosVal.Pos n -> n > 0)

let bad () : int =
    let _f = PosVal.Pos
    0
'@
    $r2 = Run-Clef "rt04_unapplied" $badUnapplied @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r2.Exit -eq 0 -or ($r2.Text -notmatch 'CCS8485')) {
        return "expected CCS8485 for unapplied invariant DU ctor PosVal.Pos, got: $($r2.Text)"
    }
    return ""
}

# RT_05: Large 12-case TagOnly DU with or-patterns & switch/bitmask dispatch parity
Assert-Test "RT_05_LargeTagOnlyDu_OrPatterns_DispatchParity" {
    $src = @'
module Rt05
type Op =
    | Nop | Add | Sub | Mul | Div | Mod
    | And | Or  | Xor | Shl | Shr | Ret

let cost (o: Op) : int =
    match o with
    | Op.Nop | Op.Ret -> 1
    | Op.Add | Op.Sub -> 2
    | Op.And | Op.Or | Op.Xor -> 3
    | Op.Shl | Op.Shr -> 4
    | Op.Mul -> 5
    | Op.Div | Op.Mod -> 10

[<EntryPoint>]
let main (_: string array) : int =
    let ops : Op array = [ Op.Nop; Op.Add; Op.Sub; Op.Mul; Op.Div; Op.Mod; Op.And; Op.Or; Op.Xor; Op.Shl; Op.Shr; Op.Ret ]
    let mutable s = 0
    let mutable i = 0
    while i < ops.Length do
        s <- s + cost ops.[i]
        i <- i + 1
    Console.writeln (Format.int s)
    0
'@
    # 1+2+2+5+10+10+3+3+3+4+4+1 = 48
    Compile-And-Run-Parity "rt05" $src "48"
}

# RT_06: Exhaustive negative pattern & expression diagnostics (must fail with exact semantic diagnostics)
Assert-Test "RT_06_NegativePatternsAndExprs_ExactDiagnostics" {
    # 6a: Payload case matched without payload
    $s6a = @'
module Rt06a
type E = | Empty | Val of int
let f (e: E) : int =
    match e with
    | E.Empty -> 0
    | E.Val -> 1
'@
    $r6a = Run-Clef "rt06a" $s6a @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r6a.Exit -eq 0 -or ($r6a.Text -notmatch 'CCS0001|BadPattern|CCS80')) { return "6a payload-without-arg accepted or wrong diag: $($r6a.Text)" }

    # 6b: Nullary case matched WITH payload
    $s6b = @'
module Rt06b
type E = | Empty | Val of int
let f (e: E) : int =
    match e with
    | E.Empty x -> x
    | E.Val n -> n
'@
    $r6b = Run-Clef "rt06b" $s6b @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r6b.Exit -eq 0 -or ($r6b.Text -notmatch 'CCS0001|BadPattern|CCS80')) { return "6b nullary-with-arg accepted or wrong diag: $($r6b.Text)" }

    # 6c: Cross-DU pattern mismatch (`DuB.X` on scrutinee of type `DuA`)
    $s6c = @'
module Rt06c
type DuA = | X | Y
type DuB = | X | Z
let f (a: DuA) : int =
    match a with
    | DuB.X -> 1
    | _ -> 0
'@
    $r6c = Run-Clef "rt06c" $s6c @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r6c.Exit -eq 0 -or ($r6c.Text -notmatch 'CCS0001|BadPattern|CCS80')) { return "6c cross-DU pattern accepted or wrong diag: $($r6c.Text)" }

    # 6d: Guarded arm without unguarded fallback fires CCS8483
    $s6d = @'
module Rt06d
type Color = | Red | Green | Blue
let f (c: Color) (k: int) : int =
    match c with
    | Color.Red when k > 0 -> 1
    | Color.Green -> 2
    | Color.Blue -> 3
'@
    $r6d = Run-Clef "rt06d" $s6d @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r6d.Exit -eq 0 -or ($r6d.Text -notmatch 'CCS8483.*Color\.Red')) { return "6d guarded non-exhaustive match did not fire CCS8483: $($r6d.Text)" }

    # 6e: Non-existent case via module-qualified `M.WrongDu.Case`
    $s6e = @'
module Rt06e
module M =
    type D = | A | B
let f () : M.D = M.D.Nope
'@
    $r6e = Run-Clef "rt06e" $s6e @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r6e.Exit -eq 0 -or ($r6e.Text -notmatch 'CCS0039')) { return "6e unknown Mod.Du.Case did not fire CCS0039: $($r6e.Text)" }
    return ""
}

# RT_07: Sealed module abstract PAYLOAD DU opacity (both construction and pattern matching fire CCS8461)
Assert-Test "RT_07_SealedModule_AbstractPayloadDu_Opacity" {
    $ctorSrc = @'
module Rt07Ctor
signature VaultSig =
    type SecretBox
    val make (x: int) : SecretBox

module Vault : VaultSig =
    type SecretBox =
        | Sealed of int
        | Empty
    let make (x: int) : SecretBox = SecretBox.Sealed x

let leak () : Vault.SecretBox = Vault.SecretBox.Sealed 99
'@
    $r1 = Run-Clef "rt07_ctor" $ctorSrc @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r1.Exit -eq 0 -or ($r1.Text -notmatch 'CCS8461')) {
        return "expected CCS8461 on abstract payload DU ctor outside module, got: $($r1.Text)"
    }

    $patSrc = @'
module Rt07Pat
signature VaultSig =
    type SecretBox
    val make (x: int) : SecretBox

module Vault : VaultSig =
    type SecretBox =
        | Sealed of int
        | Empty
    let make (x: int) : SecretBox = SecretBox.Sealed x

let peek (b: Vault.SecretBox) : int =
    match b with
    | Vault.SecretBox.Sealed x -> x
    | Vault.SecretBox.Empty -> 0
'@
    $r2 = Run-Clef "rt07_pat" $patSrc @("--check-only", "--no-cache", "--diag-format", "json")
    if ($r2.Exit -eq 0 -or ($r2.Text -notmatch 'CCS8461')) {
        return "expected CCS8461 on abstract payload DU pattern outside module, got: $($r2.Text)"
    }
    return ""
}

# RT_08: Multi-payload invariant DU with PatOr + PatTup reduction in ProofKernel
Assert-Test "RT_08_MultiPayloadInvariantDu_PatOrAndTuple" {
    $okSrc = @'
module Rt08Ok
type Span =
    | Empty
    | All
    | Range of int * int
    invariant fun this -> (match this with | Span.Empty | Span.All -> true | Span.Range (lo, hi) -> lo <= hi)

let width (s: Span) : int =
    match s with
    | Span.Empty -> 0
    | Span.All -> 100
    | Span.Range (lo, hi) -> hi - lo

[<EntryPoint>]
let main (_: string array) : int =
    let r = width Span.Empty + width Span.All + width (Span.Range (3, 10))
    Console.writeln (Format.int r)
    0
'@
    $err = Compile-And-Run-Parity "rt08_ok" $okSrc "107"
    if ($err -ne "") { return "positive multi-payload invariant DU failed: $err" }

    $badSrc = @'
module Rt08Bad
type Span =
    | Empty
    | All
    | Range of int * int
    invariant fun this -> (match this with | Span.Empty | Span.All -> true | Span.Range (lo, hi) -> lo <= hi)

let bad () : Span = Span.Range (10, 3)
'@
    $rBad = Run-Clef "rt08_bad" $badSrc @("--check-only", "--analysis", "--no-cache", "--diag-format", "json")
    if ($rBad.Exit -eq 0 -or ($rBad.Text -notmatch 'CCS8482|CCS8483')) {
        return "invalid Span.Range (10, 3) was NOT rejected: $($rBad.Text)"
    }
    return ""
}

# RT_09: Local record variable shadowing DU type name (`let Color = { Red = 99 }; Color.Red`)
Assert-Test "RT_09_LocalRecordShadowsDuTypeName" {
    $src = @'
module Rt09
type Color =
    | Red
    | Green

type Palette = { Red: int; Green: int }

let readLocal () : int =
    let Color : Palette = { Red = 99; Green = 1 }
    Color.Red

let readDu () : int =
    match Color.Red with
    | Color.Red -> 7
    | Color.Green -> 8

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (readLocal () + readDu ()))
    0
'@
    Compile-And-Run-Parity "rt09" $src "106"
}

# @spec-test: rule.pattern.and.matches@0042, rule.pattern.or.matches@0042, rule.match.required@0043
Assert-Test "RT_10_ConstructorPayloadCoverage" {
    $andbad = Run-Clef "rt10_andbad" @'
module Rt10
type Color = | Red | Green | Blue
let f (c: Color) : int = match c with | Red & Green -> 1 | Blue -> 3
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($andbad.Exit -eq 0 -or $andbad.Text -notmatch 'CCS8483.*MatchCoverageUnsettled') { return "unexpected andbad result $($andbad.Text)" }
    $andgood = Run-Clef "rt10_andgood" @'
module Rt10
type Color = | Red | Green | Blue
let f (c: Color) : int = match c with | Red & _ -> 1 | Green | Blue -> 3
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($andgood.Exit -ne 0) { return "unexpected andgood result $($andgood.Text)" }
    $constbad = Run-Clef "rt10_constbad" @'
module Rt10
type Shape = | Circle of int | Square of int | Dot
let f (s: Shape) : int = match s with | Circle 3 -> 1 | Square _ -> 2 | Dot -> 4
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($constbad.Exit -eq 0 -or $constbad.Text -notmatch 'CCS8483.*MatchCoverageUnsettled') { return "unexpected constbad result $($constbad.Text)" }
    $constgood = Run-Clef "rt10_constgood" @'
module Rt10
type Shape = | Circle of int | Square of int | Dot
let f (s: Shape) : int = match s with | Circle 3 -> 1 | Circle _ -> 7 | Square _ -> 2 | Dot -> 4
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($constgood.Exit -ne 0) { return "unexpected constgood result $($constgood.Text)" }
    $diagonal = Run-Clef "rt10_diagonal" @'
module Rt10
type Shape = | Pair of bool * bool | Dot
let f (s: Shape) : int = match s with | Pair (true,true) -> 1 | Pair (false,false) -> 2 | Dot -> 4
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($diagonal.Exit -eq 0 -or $diagonal.Text -notmatch 'CCS8483.*MatchCoverageUnsettled') { return "unexpected diagonal result $($diagonal.Text)" }
    $rows = Run-Clef "rt10_rows" @'
module Rt10
type Shape = | Pair of bool * bool | Dot
let f (s: Shape) : int = match s with | Pair (true,_) -> 1 | Pair (false,_) -> 2 | Dot -> 4
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($rows.Exit -ne 0) { return "unexpected rows result $($rows.Text)" }
    $partialInner = Run-Clef "rt10_partialInner" @'
module Rt10
type Inner = | A | B | C
type Outer = | Wrap of Inner | Blank
let f (s: Outer) : int = match s with | Wrap (A | B) -> 1 | Blank -> 4
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($partialInner.Exit -eq 0 -or $partialInner.Text -notmatch 'CCS8483.*MatchCoverageUnsettled') { return "unexpected partialInner result $($partialInner.Text)" }
    $fullInner = Run-Clef "rt10_fullInner" @'
module Rt10
type Inner = | A | B | C
type Outer = | Wrap of Inner | Blank
let f (s: Outer) : int = match s with | Wrap (A | B) -> 1 | Wrap C -> 2 | Blank -> 4
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($fullInner.Exit -ne 0) { return "unexpected fullInner result $($fullInner.Text)" }
    $earlier = Run-Clef "rt10_earlier" @'
module Rt10
type Color = | Red | Green | Blue
let f (c: Color) : int = match c with | Red -> 4 | Green & Blue -> 1 | Green -> 2 | Blue -> 3
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($earlier.Exit -ne 0) { return "unexpected earlier result $($earlier.Text)" }
    $orGood = Run-Clef "rt10_orGood" @'
module Rt10
type Inner = | A | B | C
type Outer = | Wrap of Inner | Blank
let f (s: Outer) : int = match s with | Wrap A | Wrap B | Wrap C -> 2 | Blank -> 4
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($orGood.Exit -ne 0) { return "unexpected orGood result $($orGood.Text)" }
    $orBad = Run-Clef "rt10_orBad" @'
module Rt10
type Inner = | A | B | C
type Outer = | Wrap of Inner | Blank
let f (s: Outer) : int = match s with | Wrap A | Wrap B -> 2 | Blank -> 4
'@ @("--check-only", "--no-cache", "--diag-format", "json")
    if ($orBad.Exit -eq 0 -or $orBad.Text -notmatch 'CCS8483.*MatchCoverageUnsettled') { return "unexpected orBad result $($orBad.Text)" }
    $pairs = @'
module Rt10Pairs
type Shape = | Pair of bool * bool | Dot
let f (s: Shape) : int = match s with | Pair (true,true) -> 1 | Pair (false,false) -> 2 | Pair (false,true) -> 5 | Pair (true,false) -> 6 | Dot -> 4

[<EntryPoint>]
let main (_: string array) : int =
    Console.writeln (Format.int (f (Pair (true,true)) * 1000 + f (Pair (false,false)) * 100 + f (Pair (false,true)) * 10 + f (Pair (true,false))))
    0
'@
    return (Compile-And-Run-Parity "rt10_pairs" $pairs "1256")
}

Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue

Write-Host ""
Write-Host ("=== Red-Team Summary: {0} PASS, {1} FAIL ===" -f $script:pass, $script:fail) -ForegroundColor $(if ($script:fail -eq 0) { 'Green' } else { 'Red' })
if ($Strict -and $script:fail -gt 0) { exit 1 }
exit 0
