# Wave 3C Red-to-Green Acceptance & Adversarial Red-Team Suite
# Covers Sets 0056, 0074, 0075, 0094, 0138, 0142, 0184:
#   3C.1 Explicit record copy `{ e }` (Set 0056)
#   3C.2 `noCopy` trait enforcement (`CLEF3015`, `CLEF4049`, Set 0142)
#   3C.3 `requireQualifiedAccess` on unions & records + qualified field `T.X` (`CLEF4059`, Sets 0074, 0138)
#   3C.4 `noEquality` & `noComparison` trait enforcement (`CLEF4008`, Set 0075)
#   3C.5 `Comparison` union (`Less | Equal | More`) & `compare` intrinsic (Sets 0094, 0184)
# @spec-test: rule.record-copy.type@0056, rule.record-copy.record-only@0056, rule.record-copy.makes-new-record@0056, rule.record-copy.evaluates-no-field@0056
# @spec-test: rule.no-copy.requires-struct@0142, rule.no-copy.no-implicit-copy@0142, rule.no-copy.explicit-copy-allowed@0142
# @spec-test: rule.require-qualified-access.case-not-in-scope@0074, rule.require-qualified-access.case-alone-in-pattern@0074
# @spec-test: rule.record.qualified-field@0138, rule.require-qualified-access.record-not-inferred@0138
# @spec-test: rule.no-comparison.ordering-refused@0075, rule.no-equality.comparison-refused@0075, rule.ordering.refused-through-elements@0075
# @spec-test: rule.comparison-union.supplied@0094, rule.compare.supplied@0094, rule.compare.type@0094, rule.compare.ordered-type@0094, rule.compare.value@0094, rule.comparison-union.cases-always-qualified@0184

param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)

$ErrorActionPreference = "Continue"
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_wave3c_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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
# 3C.1 Explicit record copy `{ e }` (Set 0056)
# =========================================================================

$recCopyCode = @'
module TestRecCopy

type Inner = { mutable Tag: int }
type Counter = { mutable Value: int; Label: string; Nest: Inner }

let bumpCopy (c: Counter) : int =
    c.Value <- c.Value + 10
    c.Value

[<EntryPoint>]
let main () : int =
    let inner = { Tag = 7 }
    let c = { Value = 0; Label = "ok"; Nest = inner }
    let d = { c }
    d.Value <- 5
    // Shallow copy: `d.Value` is independent, `d.Nest` is shared 1-level deep
    d.Nest.Tag <- 9
    let b = bumpCopy ({ c })
    if c.Value = 0 && d.Value = 5 && c.Label = "ok" && d.Label = "ok" && c.Nest.Tag = 9 && b = 10 then
        Console.writeln "COPY_OK"
        0
    else
        Console.writeln $"FAIL c={c.Value} d={d.Value} tag={c.Nest.Tag} b={b}"
        1
'@

Run-E2ENative "T1a_E2E_RecordCopyNative" $recCopyCode "COPY_OK"
Run-E2EJsir   "T1b_E2E_RecordCopyJsir"   $recCopyCode "COPY_OK"

Run-CheckNeg "T1c_Neg_RecordCopyNonRecordRefused" @'
module Test
let bad () : int =
    let x = 42
    let y = { x }
    y
'@ "CCS(8003|0001)"

# =========================================================================
# 3C.2 `noCopy` trait enforcement (Set 0142)
# =========================================================================

Run-CheckNeg "T2a_Neg_NoCopyWithoutStructRefused" @'
module Test
type Bad : noCopy = { X: int }
'@ "CLEF3015"

Run-CheckNeg "T2b_Neg_NoCopyImplicitLetBindRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let d = b
    d.A
'@ "CLEF4049"

Run-CheckNeg "T2c_Neg_NoCopyImplicitPassByValueRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let f (x: Big) : int = x.A
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    f b
'@ "CLEF4049"

Run-CheckNeg "T2d_Neg_NoCopyImplicitTupleElemRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let t = (b, 1)
    let (_, n) = t
    n
'@ "CLEF4049"

Run-CheckNeg "T2e_Neg_NoCopyImplicitClosureCaptureRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let g () = b.A
    g ()
'@ "CLEF4049"

$noCopyOkCode = @'
module TestNoCopyOk
type Big : struct, noCopy = { A: int; B: int }

let readBig (x: inref<Big>) : int =
    x.A + x.B

[<EntryPoint>]
let main () : int =
    let b : Big = { A = 1; B = 2 }
    let r1 = b.A + readBig &b
    let c = { b }
    let c2 = { b with A = 9 }
    if r1 = 4 && c.A = 1 && c.B = 2 && c2.A = 9 && c2.B = 2 then
        Console.writeln "NOCOPY_OK"
        0
    else
        Console.writeln $"FAIL r1={r1} cA={c.A} c2A={c2.A}"
        1
'@

Run-E2ENative "T2f_E2E_NoCopyExplicitCopyAndInRefNative" $noCopyOkCode "NOCOPY_OK"
Run-E2EJsir   "T2g_E2E_NoCopyExplicitCopyAndInRefJsir"   $noCopyOkCode "NOCOPY_OK"

# =========================================================================
# 3C.3 `requireQualifiedAccess` on unions & records + `T.X` (Sets 0074, 0138)
# =========================================================================

$rqaUnionCode = @'
module TestRqaUnion
type Token : requireQualifiedAccess =
    | Ident of int
    | Eof

let tokVal (t: Token) : int =
    match t with
    | Token.Ident n -> n
    | Token.Eof -> 0

[<EntryPoint>]
let main () : int =
    let requireQualifiedAccess = 2
    let a = tokVal (Token.Ident 40)
    let b = tokVal Token.Eof
    if a + b + requireQualifiedAccess = 42 then
        Console.writeln "RQA_UNION_OK"
        0
    else
        Console.writeln "FAIL"
        1
'@

Run-E2ENative "T3a_E2E_RqaUnionQualifiedNative" $rqaUnionCode "RQA_UNION_OK"
Run-E2EJsir   "T3b_E2E_RqaUnionQualifiedJsir"   $rqaUnionCode "RQA_UNION_OK"

Run-CheckNeg "T3c_Neg_RqaUnionBareExprRefused" @'
module Test
type Token : requireQualifiedAccess =
    | Ident of int
    | Eof
let bad () = Ident 3
'@ "CCS0039"

Run-CheckNeg "T3d_Neg_RqaUnionBarePatternRefused" @'
module Test
type Token : requireQualifiedAccess =
    | Ident of int
    | Eof
let bad (t: Token) : int =
    match t with
    | Token.Ident n -> n
    | Eof -> 0
'@ "CLEF4059"

Run-CheckPos "T3e_Pos_RqaUnionDoesNotShadowEarlierCase" @'
module Test
type OldTok =
    | Eof
    | Val of int
type Token : requireQualifiedAccess =
    | Eof
    | Ident of int
let ok () : OldTok = Eof
'@

$rqaRecCode = @'
module TestRqaRec
type Old = { X: int; Y: int }
type Point : requireQualifiedAccess = { X: int; Y: int }

let getPointX (p: Point) : int = p.X
let matchKnownPoint (p: Point) : int =
    match p with
    | { X = x } -> x
let matchQualPoint p =
    match p with
    | { Point.X = x } -> x

[<EntryPoint>]
let main () : int =
    let o1 : Old = { X = 1; Y = 2 }
    let o2 = { X = 3; Y = 4 }
    let o3 = { Old.X = 5; Y = 6 }
    let p1 = { Point.X = 10; Point.Y = 20 }
    let p2 = { Point.X = 30; Y = 40 }
    let p3 : Point = { X = 50; Y = 60 }
    let p4 = { p1 with X = 70 }
    let sum = o1.X + o2.X + o3.X + getPointX p1 + matchKnownPoint p2 + matchQualPoint p3 + p4.X
    if sum = 169 then
        Console.writeln "RQA_REC_OK"
        0
    else
        Console.writeln $"FAIL sum={sum}"
        1
'@

Run-E2ENative "T3f_E2E_RqaRecordAndQualifiedFieldsNative" $rqaRecCode "RQA_REC_OK"
Run-E2EJsir   "T3g_E2E_RqaRecordAndQualifiedFieldsJsir"   $rqaRecCode "RQA_REC_OK"

Run-CheckNeg "T3h_Neg_RqaRecordBareWhenNoOtherRefused" @'
module Test
type Point : requireQualifiedAccess = { X: int; Y: int }
let bad () = { X = 1; Y = 2 }
'@ "CCS(8702|0039|0001)"

Run-CheckNeg "T3i_Neg_QualifiedFieldsConflictRefused" @'
module Test
type Old = { X: int; Y: int }
type Point : requireQualifiedAccess = { X: int; Y: int }
let bad () = { Point.X = 1; Old.Y = 2 }
'@ "CCS(8003|0001)"

# =========================================================================
# 3C.4 `noEquality` & `noComparison` trait enforcement (Set 0075)
# =========================================================================

Run-CheckPos "T4a_Pos_NoComparisonAllowsEquality" @'
module Test
type Token : noComparison =
    | Ident of int
    | Eof
let ok () : bool =
    (Ident 1 = Ident 1) && ((Ident 1, 2) = (Ident 1, 2))
'@

Run-CheckNeg "T4b_Neg_NoComparisonRefusesOrdering" @'
module Test
type Token : noComparison =
    | Ident of int
    | Eof
let bad () : bool = Ident 1 < Ident 2
'@ "CLEF4008"

Run-CheckNeg "T4c_Neg_NoComparisonRefusesThroughTuple" @'
module Test
type Token : noComparison =
    | Ident of int
    | Eof
let bad () : bool = (Ident 1, 2) < (Ident 1, 3)
'@ "CLEF4008"

Run-CheckNeg "T4d_Neg_NoEqualityRefusesEquality" @'
module Test
type Handle : noEquality = { Id: int }
let bad (h1: Handle) (h2: Handle) : bool = h1 = h2
'@ "CLEF4008"

Run-CheckNeg "T4e_Neg_NoEqualityRefusesOrdering" @'
module Test
type Handle : noEquality = { Id: int }
let bad (h1: Handle) (h2: Handle) : bool = h1 < h2
'@ "CLEF4008"

Run-CheckNeg "T4f_Neg_NoEqualityRefusesThroughArray" @'
module Test
type Handle : noEquality = { Id: int }
let bad (h1: Handle) (h2: Handle) : bool = [ h1 ] = [ h2 ]
'@ "CLEF4008"

Run-CheckPos "T4g_Pos_NoEqualityAllowsFieldCompAndMatch" @'
module Test
type Handle : noEquality = { Id: int }
type Token : noComparison =
    | Ident of int
    | Eof
let ok (h1: Handle) (h2: Handle) (t: Token) : bool =
    let same = h1.Id = h2.Id
    let v = match t with | Ident n -> n | Eof -> 0
    same && v >= 0
'@

# =========================================================================
# 3C.5 `Comparison` union & `compare` intrinsic (Sets 0094, 0184)
# =========================================================================

$compareCode = @'
module TestCompare

type Size =
    | Less
    | More

let cmpSign (c: Comparison) : int =
    match c with
    | Comparison.Less  -> -1
    | Comparison.Equal -> 0
    | Comparison.More  -> 1

[<EntryPoint>]
let main () : int =
    let c1 = compare 1 2
    let c2 = compare "b" "a"
    let c3 = compare 1.5 1.5
    let c4 = compare (1, 'x') (1, 'x')
    let c5 = compare (1, 'a') (1, 'b')
    let c6 = compare [ 1; 2; 3 ] [ 9; 9 ]
    let c7 = compare [ 1; 2 ] [ 1; 3 ]
    let c8 = compare (compare 1 2) Comparison.Equal
    let ordSelf = Comparison.Less < Comparison.Equal && Comparison.Equal < Comparison.More
    let userSz = match Less with | Less -> 1 | More -> 2
    if cmpSign c1 = -1 && cmpSign c2 = 1 && cmpSign c3 = 0
       && cmpSign c4 = 0 && cmpSign c5 = -1 && cmpSign c6 = 1
       && cmpSign c7 = -1 && c8 = Comparison.Less && ordSelf && userSz = 1 then
        Console.writeln "COMPARE_OK"
        0
    else
        Console.writeln "FAIL"
        1
'@

Run-E2ENative "T5a_E2E_CompareAndComparisonNative" $compareCode "COMPARE_OK"
Run-E2EJsir   "T5b_E2E_CompareAndComparisonJsir"   $compareCode "COMPARE_OK"

Run-CheckNeg "T5c_Neg_ComparisonNonExhaustiveMatchRefused" @'
module Test
let bad (a: int) (b: int) : int =
    match compare a b with
    | Comparison.Less -> -1
    | Comparison.More -> 1
'@ "CCS8483"

Run-CheckNeg "T5d_Neg_ComparisonBarePatternRefused" @'
module Test
let bad (a: int) (b: int) : int =
    match compare a b with
    | Less -> -1
    | Comparison.Equal -> 0
    | Comparison.More -> 1
'@ "CLEF4059"

Run-CheckNeg "T5e_Neg_CompareResultNotIntRefused" @'
module Test
let bad (a: int) (b: int) : bool =
    compare a b < 0
'@ "CCS(0001|8003)"

Run-CheckNeg "T5f_Neg_CompareTypeMismatchRefused" @'
module Test
let bad () : Comparison =
    compare 1 2.0
'@ "CCS(0001|8003)"

Run-CheckNeg "T5g_Neg_CompareOnNoComparisonRefused" @'
module Test
type Token : noComparison =
    | Ident of int
    | Eof
let bad () : Comparison =
    compare (Ident 1) (Ident 2)
'@ "CLEF4008"

# =========================================================================
# Adversarial Red-Team Round 1 (RT01..RT26)
# =========================================================================

$rt01Code = @'
module TestRt01
type Box = { mutable V: int }
type Pair : struct = { mutable A: int; B: int }
type Single : struct = { X: int }
let makeBox (calls: ref<int>) (v: int) : Box =
    calls := !calls + 1
    { V = v }

[<EntryPoint>]
let main () : int =
    let calls = ref 0
    let b1 = { V = 10 }
    let b2 = { { b1 } }
    b2.V <- 99
    let p1 : Pair = { A = 1; B = 2 }
    let mutable p2 = { p1 }
    p2.A <- 7
    let s1 : Single = { X = 42 }
    let s2 = { s1 }
    let b3 = { makeBox calls 5 }
    if b1.V = 10 && b2.V = 99 && p1.A = 1 && p2.A = 7 && s2.X = 42 && b3.V = 5 && !calls = 1 then
        Console.writeln "RT01_OK"
        0
    else
        Console.writeln $"FAIL b1={b1.V} b2={b2.V} p1={p1.A} p2={p2.A} s2={s2.X} b3={b3.V} calls={!calls}"
        1
'@
Run-E2ENative "RT01_E2E_RecordCopyNestedStructAndEvalOnceNative" $rt01Code "RT01_OK"
Run-E2EJsir   "RT02_E2E_RecordCopyNestedStructAndEvalOnceJsir"   $rt01Code "RT01_OK"

Run-CheckNeg "RT03_Neg_RecordCopyOnDuRefused" @'
module Test
type U = | A of int | B
let bad () =
    let u = A 1
    { u }
'@ "CCS(0001|8003)"

Run-CheckNeg "RT04_Neg_RecordCopyOnArrayRefused" @'
module Test
let bad () =
    let a = [ 1; 2 ]
    { a }
'@ "CCS(0001|8003)"

Run-CheckNeg "RT05_Neg_NoCopyOnNonStructDuRefused" @'
module Test
type Bad : noCopy = | A of int | B
'@ "CLEF3015"

Run-CheckNeg "RT06_Neg_NoCopyStructDuImplicitCopyRefused" @'
module Test
type Handle : struct, noCopy = | Fd of int | Closed
let bad () : int =
    let h : Handle = Fd 3
    let h2 = h
    match h2 with | Fd n -> n | Closed -> 0
'@ "CLEF4049"

Run-CheckNeg "RT07_Neg_NoCopyInArrayLitRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let xs = [ b ]
    xs.Length
'@ "CLEF4049"

Run-CheckNeg "RT08_Neg_NoCopyInOptionSomeRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let o = Some b
    match o with | Some x -> x.A | None -> 0
'@ "CLEF4049"

Run-CheckNeg "RT09_Neg_NoCopyInRecordFieldRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
type Wrap = { Inner: Big }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let w = { Inner = b }
    w.Inner.A
'@ "CLEF4049"

Run-CheckNeg "RT10_Neg_NoCopyAssignVarRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let mutable c : Big = { A = 0; B = 0 }
    c <- b
    c.A
'@ "CLEF4049"

Run-CheckNeg "RT11_Neg_RqaUnionBarePayloadPatternRefused" @'
module Test
type Token : requireQualifiedAccess =
    | Ident of int
    | Eof
let bad (t: Token) : int =
    match t with
    | Ident n -> n
    | Token.Eof -> 0
'@ "CLEF4059"

Run-CheckNeg "RT12_Neg_QualifiedRecordPatternConflictRefused" @'
module Test
type Old = { X: int; Y: int }
type Point : requireQualifiedAccess = { X: int; Y: int }
let bad (p: Point) : int =
    match p with
    | { Point.X = x; Old.Y = y } -> x + y
'@ "CCS(0001|8003)"

$rt13Code = @'
module TestRt13
type Point : requireQualifiedAccess = { X: int; Y: int }
type Outer : requireQualifiedAccess = { Pt: Point; Tag: int }

let getX (p: Point) : int = p.X
let matchNested (o: Outer) : int =
    match o with
    | { Outer.Pt = { Point.X = x; Y = 20 }; Tag = 1 } -> x + 100
    | { Outer.Pt = { Point.X = x }; Tag = t } -> x + t

[<EntryPoint>]
let main () : int =
    let a = getX { X = 7; Y = 8 }
    let o1 = { Outer.Pt = { Point.X = 5; Y = 20 }; Tag = 1 }
    let o2 = { Outer.Pt = { Point.X = 5; Y = 99 }; Tag = 3 }
    let r1 = matchNested o1
    let r2 = matchNested o2
    if a = 7 && r1 = 105 && r2 = 8 then
        Console.writeln "RT13_OK"
        0
    else
        Console.writeln $"FAIL a={a} r1={r1} r2={r2}"
        1
'@
Run-E2ENative "RT13_E2E_NestedQualRecPatternAndExpectedArgNative" $rt13Code "RT13_OK"
Run-E2EJsir   "RT14_E2E_NestedQualRecPatternAndExpectedArgJsir"   $rt13Code "RT13_OK"

Run-CheckNeg "RT15_Neg_NoComparisonThroughRecordRefused" @'
module Test
type Token : noComparison = | Ident of int | Eof
type Wrap = { Tok: Token }
let bad (a: Wrap) (b: Wrap) : Comparison = compare a b
'@ "CLEF4008"

Run-CheckNeg "RT16_Neg_NoComparisonThroughOptionRefused" @'
module Test
type Token : noComparison = | Ident of int | Eof
let bad (a: Token option) (b: Token option) : Comparison = compare a b
'@ "CLEF4008"

Run-CheckNeg "RT17_Neg_NoComparisonThroughResultRefused" @'
module Test
type Token : noComparison = | Ident of int | Eof
let bad (a: Result<Token, int>) (b: Result<Token, int>) : Comparison = compare a b
'@ "CLEF4008"

Run-CheckNeg "RT18_Neg_NoEqualityThroughRecordEqRefused" @'
module Test
type Handle : noEquality = { Id: int }
type Wrap = { H: Handle }
let bad (a: Wrap) (b: Wrap) : bool = a = b
'@ "CLEF4008"

Run-CheckNeg "RT19_Neg_NoComparisonMinMaxRefused" @'
module Test
type Token : noComparison = | Ident of int | Eof
let bad () = min (Ident 1) (Ident 2)
'@ "CLEF4008"

Run-CheckNeg "RT20_Neg_BareComparisonExprRefused" @'
module Test
let bad () : Comparison = Less
'@ "CCS0039"

Run-CheckNeg "RT21_Neg_CompareMeasureMismatchRefused" @'
module Test
measure m
measure s
let bad (a: float<m>) (b: float<s>) : Comparison = compare a b
'@ "CCS8040"

Run-CheckNeg "RT22_Neg_CompareFunctionsRefused" @'
module Test
let bad () : Comparison =
    let f (x: int) = x + 1
    let g (x: int) = x + 2
    compare f g
'@ "CLEF4008"

$rt23Code = @'
module TestRt23
type Pt = { X: int; Y: int }
type Shape =
    | Circle of int
    | Rect of int * int

let sign (c: Comparison) : int =
    match c with
    | Comparison.Less -> -1
    | Comparison.Equal -> 0
    | Comparison.More -> 1

[<EntryPoint>]
let main () : int =
    let n1 = sign (compare (-5) 3)
    let n2 = sign (compare 10 (-10))
    let f1 = sign (compare (-1.5) 2.5)
    let f2 = sign (compare 9.0 1.0)
    let b1 = sign (compare false true)
    let b2 = sign (compare true false)
    let s1 = sign (compare "ab" "abc")
    let s2 = sign (compare "" "a")
    let s3 = sign (compare "hello" "hello")
    let a0 : int array = []
    let a1 = sign (compare a0 [ 1 ])
    let a2 = sign (compare [ "a"; "b" ] [ "a"; "c" ])
    let r1 = sign (compare { Y = 5; X = 1 } { X = 2; Y = 0 })
    let r2 = sign (compare { Y = 5; X = 1 } { X = 1; Y = 2 })
    let d1 = sign (compare (Circle 100) (Rect (1, 1)))
    let d2 = sign (compare (Rect (1, 2)) (Rect (1, 5)))
    let o1 = sign (compare (None : int option) (Some 0))
    let o2 = sign (compare (Some 1) (Some 2))
    let e1 = sign (compare (Ok 99 : Result<int, int>) (Error 0))
    let e2 = sign (compare (Error 2 : Result<int, int>) (Error 1))
    let ok =
        n1 = -1 && n2 = 1 && f1 = -1 && f2 = 1 && b1 = -1 && b2 = 1
        && s1 = -1 && s2 = -1 && s3 = 0 && a1 = -1 && a2 = -1
        && r1 = -1 && r2 = 1 && d1 = -1 && d2 = -1
        && o1 = -1 && o2 = -1 && e1 = -1 && e2 = 1
    if ok then
        Console.writeln "RT23_OK"
        0
    else
        Console.writeln $"FAIL r1={r1} r2={r2} d1={d1} d2={d2} o1={o1} e1={e1} e2={e2} a2={a2}"
        1
'@
Run-E2ENative "RT23_E2E_CompareCompositeParityNative" $rt23Code "RT23_OK"
Run-E2EJsir   "RT24_E2E_CompareCompositeParityJsir"   $rt23Code "RT23_OK"

Run-CheckPos "RT25_Pos_CompareSameMeasureAccepted" @'
module Test
measure m
let ok (a: float<m>) (b: float<m>) : Comparison = compare a b
'@

Run-CheckPos "RT26_Pos_RqaUnionDoesNotBlockPatternOnEarlierUnion" @'
module Test
type Old = | Eof | Val of int
type New : requireQualifiedAccess = | Eof | Ident of int
let ok (x: Old) : int =
    match x with
    | Eof -> 1
    | Val n -> n
'@

# =========================================================================
# Adversarial Red-Team Round 2 (RT27..RT42)
# =========================================================================

Run-CheckNeg "RT27_Neg_NoCopyAssignFieldAndRefNewRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
type Holder = { mutable Item: Big }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let h = { Item = { A = 0; B = 0 } }
    h.Item <- b
    h.Item.A
'@ "CLEF4049"

Run-CheckNeg "RT28_Neg_NoCopyRefNewRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let r = ref b
    (!r).A
'@ "CLEF4049"

Run-CheckNeg "RT29_Neg_NoCopyIndirectFnCallRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let f = fun (x: Big) -> x.A
    let b : Big = { A = 1; B = 2 }
    f b
'@ "CLEF4049"

Run-CheckNeg "RT30_Neg_NoCopyMatchWholeBindRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    match b with
    | b2 -> b2.A
'@ "CLEF4049"

Run-CheckNeg "RT31_Neg_NoCopyTyAnnotLetRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    let d = (b : Big)
    d.A
'@ "CLEF4049"

$rt32Code = @'
module TestRt32
type Token : noComparison =
    | Ident of int
    | Eof
type PairS : struct = { A: int; B: int }

let sign (c: Comparison) : int =
    match c with
    | Comparison.Less | Comparison.Equal -> if c = Comparison.Less then -1 else 0
    | Comparison.More -> 1

[<EntryPoint>]
let main () : int =
    let eq1 = (Ident 1, 2) = (Ident 1, 2)
    let eq2 = (Ident 1, 2) <> (Ident 2, 2)
    let eq3 = (Ident 1, 2) <> (Eof, 2)
    let arr = [ 10; 20; 30; 40 ]
    let v1 = arr.[0..1]
    let v2 = arr.[1..2]
    let v3 = arr.[0..2]
    let vc1 = sign (compare v1 v2)
    let vc2 = sign (compare v3 v2)
    let ps1 : PairS = { A = 1; B = 5 }
    let ps2 : PairS = { A = 1; B = 9 }
    let sc1 = sign (compare ps1 ps2)
    let sc2 = sign (compare ps2 ps1)
    let cEq = sign (compare 7 7)
    if eq1 && eq2 && eq3 && vc1 = -1 && vc2 = 1 && sc1 = -1 && sc2 = 1 && cEq = 0 then
        Console.writeln "RT32_OK"
        0
    else
        Console.writeln $"FAIL eq1={eq1} eq2={eq2} eq3={eq3} vc1={vc1} vc2={vc2} sc1={sc1} sc2={sc2}"
        1
'@
Run-E2ENative "RT32_E2E_TupleEqViewStructCompareAndOrPatNative" $rt32Code "RT32_OK"
Run-E2EJsir   "RT33_E2E_TupleEqViewStructCompareAndOrPatJsir"   $rt32Code "RT32_OK"

Run-CheckNeg "RT34_Neg_GenericNoComparisonRefused" @'
module Test
type Wrap<'T> : noComparison = { V: 'T }
let bad (a: Wrap<int>) (b: Wrap<int>) : Comparison = compare a b
'@ "CLEF4008"

Run-CheckNeg "RT35_Neg_GenericNoEqualityRefused" @'
module Test
type Box<'T> : noEquality = | B of 'T
let bad (a: Box<int>) (b: Box<int>) : bool = a = b
'@ "CLEF4008"

Run-CheckNeg "RT36_Neg_NoEqualityNeqRefused" @'
module Test
type Handle : noEquality = { Id: int }
let bad (a: Handle) (b: Handle) : bool = a <> b
'@ "CLEF4008"

Run-CheckNeg "RT37_Neg_NoComparisonClampRefused" @'
module Test
type Token : noComparison = | Ident of int | Eof
let bad () = clamp (Ident 1) (Ident 10) (Ident 5)
'@ "CLEF4008"

Run-CheckNeg "RT38_Neg_GenericRqaRecBareRefused" @'
module Test
type Pair<'T> : requireQualifiedAccess = { X: 'T; Y: 'T }
let bad () = { X = 1; Y = 2 }
'@ "CCS(8702|0039|0001)"

Run-CheckPos "RT39_Pos_GenericRqaRecAnnotatedAccepted" @'
module Test
type Pair<'T> : requireQualifiedAccess = { X: 'T; Y: 'T }
let ok () : Pair<int> = { X = 1; Y = 2 }
'@

Run-CheckNeg "RT40_Neg_ComparisonGuardedArmNonExhaustive" @'
module Test
let bad (a: int) (b: int) (flag: bool) : int =
    match compare a b with
    | Comparison.Less when flag -> -1
    | Comparison.Equal -> 0
    | Comparison.More -> 1
'@ "CCS8483"

Run-CheckPos "RT41_Pos_ComparisonWildcardAndOrPatExhaustive" @'
module Test
let ok1 (a: int) (b: int) : int =
    match compare a b with
    | Comparison.Less | Comparison.Equal -> 0
    | Comparison.More -> 1
let ok2 (a: int) (b: int) : int =
    match compare a b with
    | Comparison.Less -> -1
    | _ -> 1
'@

Run-CheckNeg "RT42_Neg_CombinedTraitsEnforced" @'
module Test
type Secret : struct, noCopy, noEquality, noComparison, requireQualifiedAccess = { Code: int }
let bad () : bool =
    let s1 : Secret = { Code = 1 }
    let s2 : Secret = { Code = 2 }
    s1 = s2
'@ "CLEF4008"

# =========================================================================
# Adversarial Red-Team Round 3 (RT43..RT52)
# =========================================================================

Run-CheckNeg "RT43_Neg_NoCopyHigherOrderParamCallRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let bad (f: Big -> int) : int =
    let b : Big = { A = 1; B = 2 }
    f b
'@ "CLEF4049"

Run-CheckNeg "RT44_Neg_NoCopyGenericFnCallRefused" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let getFirst (x: 'T) (y: int) : int = y
let bad () : int =
    let b : Big = { A = 1; B = 2 }
    getFirst b 1
'@ "CLEF4049"

Run-CheckPos "RT45_Pos_NoCopyLocalLambdaInRefAccepted" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let ok () : int =
    let readRef = fun (x: inref<Big>) -> x.A + x.B
    let b : Big = { A = 1; B = 2 }
    readRef &b
'@

Run-CheckPos "RT46_Pos_NoCopyRecordFieldMatchAccepted" @'
module Test
type Big : struct, noCopy = { A: int; B: int }
let ok () : int =
    let b : Big = { A = 1; B = 2 }
    match b with
    | { A = a } -> a
'@

Run-CheckPos "RT47_Pos_NoCopyWithStructOfArraysAccepted" @'
module Test
type SoaBig : structOfArrays, noCopy = { X: int; Y: int }
let ok (x: int) : int = x
'@

Run-CheckNeg "RT48_Neg_NoCopyOnAbbrevRefused" @'
module Test
type Alias : noCopy = int
'@ "CLEF3015"

Run-CheckPos "RT49_Pos_ModuleNestedRqaUnionQualifiedAccepted" @'
module Test
module Inner =
    type Status : requireQualifiedAccess =
        | Good
        | Bad of int
let ok () : int =
    let s = Inner.Status.Bad 7
    match s with
    | Inner.Status.Good -> 0
    | Inner.Status.Bad n -> n
'@

Run-CheckNeg "RT50_Neg_DeepNestedNoComparisonRefused" @'
module Test
type Token : noComparison = | Ident of int | Eof
let bad (a: Option<Result<Token, int>>) (b: Option<Result<Token, int>>) : Comparison = compare a b
'@ "CLEF4008"

$rt51Code = @'
module TestRt51
type Pt = { X: int; Y: int }
let tagOf (c: Comparison) : int =
    match c with
    | Comparison.Less & x -> if x = Comparison.Less then -1 else 9
    | Comparison.Equal -> 0
    | Comparison.More -> 1

[<EntryPoint>]
let main () : int =
    let a1 = [ (1, "a"); (2, "b") ]
    let a2 = [ (1, "a"); (2, "c") ]
    let c1 = tagOf (compare a1 a2)
    let c2 = tagOf (compare a2 a1)
    let c3 = tagOf (compare ({ X = 1; Y = 2 }, 3) ({ X = 1; Y = 2 }, 4))
    let c4 = tagOf (compare ({ X = 1; Y = 2 }, 3) ({ X = 1; Y = 2 }, 3))
    if c1 = -1 && c2 = 1 && c3 = -1 && c4 = 0 then
        Console.writeln "RT51_OK"
        0
    else
        Console.writeln $"FAIL c1={c1} c2={c2} c3={c3} c4={c4}"
        1
'@
Run-E2ENative "RT51_E2E_DeepCompositeCompareAndPatAndNative" $rt51Code "RT51_OK"
Run-E2EJsir   "RT52_E2E_DeepCompositeCompareAndPatAndJsir"   $rt51Code "RT51_OK"

Run-CheckPos "RT53_Pos_GenericPlainDuNotMarkedRqa" @'
module Test
type MyList<'T> =
    | Nil
    | Cons of 'T * MyList<'T>
let headOr (xs: MyList<'T>) (d: 'T) : 'T =
    match xs with
    | Nil -> d
    | Cons (h, _) -> h
let ok () : int = headOr (Cons (7, Nil)) 0
'@

Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "Summary: passed=$passed failed=$failed"
if ($failed -gt 0) { exit 1 } else { exit 0 }
