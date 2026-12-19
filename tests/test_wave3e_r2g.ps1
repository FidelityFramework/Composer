# Wave 3E Red-to-Green Acceptance & Adversarial Red-Team Suite
# Covers Sets 0052, 0220, 0070, 0071, 0054, 0066:
#   3E.1 Anonymous records `{| ... |}` & copy-and-update `{| e with ... |}` (Sets 0052, 0220)
#   3E.2 Union case as function value (Set 0070)
#   3E.3 Named union payload fields & case patterns `C (f1 = p1; ...)` (Set 0071)
#   3E.4 Structural equality & ordering on records, anonymous records, unions, arrays, and views (Sets 0054, 0066)
# @spec-test: rule.type.anonymous-record.same-type@0052, rule.anonymous-record.field-once@0052, rule.anonymous-record-expression.type@0052, rule.anonymous-copy-and-update.is-anonymous-record-expression@0052, rule.anonymous-copy-and-update.source-type@0052
# @spec-test: rule.anonymous-copy-and-update.known-source@0220, rule.anonymous-copy-and-update.updated-fields-do-not-infer-source@0220
# @spec-test: rule.union-case.alone-is-function@0070
# @spec-test: rule.pattern.union-case.by-field-name.matches@0071, rule.pattern.union-case.by-field-name.may-omit@0071, rule.pattern.union-case.by-field-name.field-exists@0071, rule.pattern.union-case.by-field-name.field-once@0071
# @spec-test: rule.equality.record@0054, rule.ordering.record@0054, rule.equality.anonymous-record@0054, rule.ordering.anonymous-record@0054, rule.equality.union@0054, rule.ordering.union@0054, rule.comparison.field-refused@0054
# @spec-test: rule.equality.array@0066, rule.ordering.array@0066, rule.comparison.element-refused@0066

param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)

$ErrorActionPreference = "Continue"
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_wave3e_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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
# 3E.1 Anonymous records & copy-and-update (Sets 0052, 0220)
# =========================================================================

$anonRecCode = @'
module TestAnonRec

type NominalPt = { X: int; Y: int }

let sumXY (r: {| Y: int; X: int |}) : int =
    r.X + r.Y

let addZ (p: NominalPt) (z: int) : {| X: int; Y: int; Z: int |} =
    {| p with Z = z |}

let retypeX (r: {| X: int; Y: int |}) : {| X: string; Y: int; Extra: int |} =
    {| r with X = "ok"; Extra = r.X + r.Y |}

[<EntryPoint>]
let main () : int =
    let a = {| X = 10; Y = 20 |}
    let b : {| Y: int; X: int |} = a
    let s1 = sumXY a + sumXY b
    let np : NominalPt = { X = 3; Y = 4 }
    let extended = addZ np 5
    let s2 = extended.X + extended.Y + extended.Z
    let retyped = retypeX a
    let s3 = retyped.Extra + retyped.Y + (if retyped.X = "ok" then 1 else 0)
    let updated = {| extended with Y = 100 |}
    let s4 = updated.X + updated.Y + updated.Z
    Console.writeln $"{s1},{s2},{s3},{s4}"
    0
'@

Run-E2ENative "3E_01_anon_rec_native" $anonRecCode "60,12,51,108"
Run-E2EJsir   "3E_02_anon_rec_jsir"   $anonRecCode "60,12,51,108"

# Nominal vs anonymous non-interchangeability (Set 0052)
Run-CheckNeg "3E_03_anon_vs_nominal_refused" @'
module TestAnonNomNeg
type Pt = { X: int; Y: int }
let f (p: Pt) : int = p.X
let g () : int = f {| X = 1; Y = 2 |}
'@ "CCS0001|TypeMismatch"

# Duplicate field in anonymous record expression (CLEF4047)
Run-CheckNeg "3E_04_anon_dup_field_expr" @'
module TestAnonDupExpr
let bad () = {| X = 1; X = 2 |}
'@ "CLEF4047"

# Duplicate field in anonymous record type (CLEF4047)
Run-CheckNeg "3E_05_anon_dup_field_type" @'
module TestAnonDupType
let bad (r: {| X: int; X: int |}) : int = r.X
'@ "CLEF4047"

# Non-record source in anonymous copy-and-update (DiagKind.NotRecord)
Run-CheckNeg "3E_06_anon_update_non_record" @'
module TestAnonNonRec
let bad () = {| 42 with Z = 1 |}
'@ "CCS0039|CCS8003|NotRecord|not a known record"

# Unknown source in anonymous copy-and-update (Set 0220 -> CLEF4060)
Run-CheckNeg "3E_07_anon_update_unknown_source" @'
module TestAnonUnknown
let bad r = {| r with Z = 1 |}
'@ "CLEF4060"

# Updated fields must NOT infer a nominal record source (Set 0220 -> CLEF4060)
Run-CheckNeg "3E_08_anon_update_no_field_inference" @'
module TestAnonNoFieldInfer
type Delta = { dx: int; dy: int }
let bad r = {| r with dx = 1 |}
'@ "CLEF4060"

# =========================================================================
# 3E.2 Union case as function value (Set 0070)
# =========================================================================

$caseFnCode = @'
module TestCaseAsFn

type Shape =
    | Point
    | Circle of int
    | Rectangle of int * int

let apply1 (f: int -> Shape) (x: int) : Shape = f x
let apply2 (f: (int * int) -> Shape) (p: int * int) : Shape = f p

let area (s: Shape) : int =
    match s with
    | Point -> 0
    | Circle r -> r * r * 3
    | Rectangle (w, h) -> w * h

[<EntryPoint>]
let main () : int =
    let mkC = Circle
    let mkR = Rectangle
    let s1 = mkC 4
    let s2 = mkR (5, 6)
    let s3 = apply1 Circle 2
    let s4 = apply2 Shape.Rectangle (3, 7)
    Console.writeln $"{area s1},{area s2},{area s3},{area s4}"
    0
'@

Run-E2ENative "3E_09_case_as_fn_native" $caseFnCode "48,30,12,21"
Run-E2EJsir   "3E_10_case_as_fn_jsir"   $caseFnCode "48,30,12,21"

# Comparing payload-bearing union cases as functions must be refused (CLEF4008)
Run-CheckNeg "3E_11_case_as_fn_not_comparable" @'
module TestCaseFnNoCmp
type Shape = | Circle of int | Point
let bad () : bool = Circle = Circle
'@ "CLEF4008"

# Nullary case remains a comparable value
Run-CheckPos "3E_12_nullary_case_comparable" @'
module TestNullaryCmp
type Shape = | Circle of int | Point
let ok () : bool = Point = Point
'@

# =========================================================================
# 3E.3 Named union payload fields & patterns (Set 0071)
# =========================================================================

$namedUnionCode = @'
module TestNamedUnion

type Shape =
    | Circle of radius: int
    | Rectangle of width: int * height: int
    | Box3 of w: int * h: int * d: int
    | Point

let describe (s: Shape) : int =
    match s with
    | Circle (radius = 0) -> 100
    | Circle (radius = r) -> r * 10
    | Rectangle (height = h; width = w) -> w * 100 + h
    | Box3 (d = depth; w = width) -> width * 10 + depth
    | Point -> 0

let heightOnly (s: Shape) : int =
    match s with
    | Rectangle (height = h) -> h
    | _ -> -1

[<EntryPoint>]
let main () : int =
    let a = describe (Circle 0)
    let b = describe (Circle 7)
    let c = describe (Rectangle (3, 4))
    let d = describe (Box3 (5, 99, 2))
    let e = heightOnly (Rectangle (11, 22))
    Console.writeln $"{a},{b},{c},{d},{e}"
    0
'@

Run-E2ENative "3E_13_named_union_native" $namedUnionCode "100,70,304,52,22"
Run-E2EJsir   "3E_14_named_union_jsir"   $namedUnionCode "100,70,304,52,22"

# Unknown field name in union case pattern (CLEF4057)
Run-CheckNeg "3E_15_named_union_no_such_field" @'
module TestUnionBadFld
type Shape = | Circle of radius: int
let f (s: Shape) : int =
    match s with
    | Circle (diameter = d) -> d
'@ "CLEF4057"

# Duplicate field name in union case pattern (CLEF4056)
Run-CheckNeg "3E_16_named_union_dup_field" @'
module TestUnionDupFld
type Shape = | Rectangle of width: int * height: int
let f (s: Shape) : int =
    match s with
    | Rectangle (width = a; width = b) -> a + b
'@ "CLEF4056"

# =========================================================================
# 3E.4 Structural equality & ordering: records, anon records, unions, arrays, views (Sets 0054, 0066)
# =========================================================================

$structEqOrdCode = @'
module TestStructEqOrd

type Pt = { B: int; A: int }
type SPt : struct = { X: int; Y: int }

type Shape =
    | Circle of int
    | Rect of int * int
    | Point

let b2i (b: bool) : int = if b then 1 else 0

[<EntryPoint>]
let main () : int =
    // Nominal record: declaration order (B before A)
    let p1 : Pt = { B = 1; A = 5 }
    let p2 : Pt = { B = 2; A = 0 }
    let p3 : Pt = { B = 1; A = 5 }
    let rEq = b2i (p1 = p3) * 10 + b2i (p1 <> p2)
    let rOrd = b2i (p1 < p2) * 10 + b2i (p2 > p1)

    // Struct record equality & ordering
    let sp1 : SPt = { X = 1; Y = 9 }
    let sp2 : SPt = { X = 2; Y = 0 }
    let srOrd = b2i (sp1 < sp2) * 10 + b2i (sp1 = { X = 1; Y = 9 })

    // Anonymous record: LEXICOGRAPHICAL field-name order (A before B!)
    let ar1 = {| B = 1; A = 5 |}
    let ar2 = {| B = 2; A = 0 |}
    let ar3 = {| A = 5; B = 1 |}
    // A=5 > A=0, so ar1 < ar2 MUST be false (0) and ar1 > ar2 MUST be true (1)!
    let arRes = b2i (ar1 = ar3) * 100 + b2i (ar1 < ar2) * 10 + b2i (ar1 > ar2)

    // Discriminated union: tag order first, then payload order
    let u1 = Circle 9
    let u2 = Point
    let u3 = Circle 2
    let u4 = Rect (1, 5)
    let u5 = Rect (1, 6)
    let uRes = b2i (u1 < u2) * 1000 + b2i (u3 < u1) * 100 + b2i (u4 < u5) * 10 + b2i (u4 = Rect (1, 5))

    // Arrays: LENGTH FIRST! [2] < [1; 1] is true!
    let a1 = [ 2 ]
    let a2 = [ 1; 1 ]
    let a3 = [ 1; 2 ]
    let a4 = [ 1; 3 ]
    let a5 : int array = [ ]
    let arrRes = b2i (a1 < a2) * 1000 + b2i (a3 < a4) * 100 + b2i (a5 < a1) * 10 + b2i (a3 = [ 1; 2 ])

    // Views: LENGTH FIRST!
    let v1 = View.slice 0 0 a1
    let v2 = View.slice 0 1 a2
    let v3 = View.slice 0 1 a3
    let v4 = View.slice 0 1 a4
    let viewRes = b2i (v1 < v2) * 100 + b2i (v3 < v4) * 10 + b2i (v3 = View.slice 0 1 a3)

    Console.writeln $"{rEq},{rOrd},{srOrd},{arRes},{uRes},{arrRes}"
    Console.writeln $"{viewRes}"
    0
'@

Run-E2ENative "3E_17_struct_eq_ord_native" $structEqOrdCode "11,11,11,101,1111,1111`n111"
Run-E2EJsir   "3E_18_struct_eq_ord_jsir"   $structEqOrdCode "11,11,11,101,1111,1111`n111"

# Non-comparable field in anonymous record refused (CLEF4008)
Run-CheckNeg "3E_19_anon_non_comparable_field" @'
module TestAnonNonCmp
let f () : bool =
    let a = {| F = fun (x: int) -> x + 1 |}
    let b = {| F = fun (x: int) -> x + 2 |}
    a = b
'@ "CLEF4008"

# Non-comparable element in array refused (CLEF4008)
Run-CheckNeg "3E_20_arr_non_comparable_elem" @'
module TestArrNonCmp
type Box : noComparison = { V: int }
let f (a: Box array) (b: Box array) : bool = a < b
'@ "CLEF4008"

# Non-comparable field in union refused (CLEF4008)
Run-CheckNeg "3E_21_union_non_comparable_payload" @'
module TestUnionNonCmp
type Box : noEquality = { V: int }
type Wrap = | W of Box
let f (a: Wrap) (b: Wrap) : bool = a = b
'@ "CLEF4008"

# =========================================================================
# Adversarial Red-Team Round 1 (RT-01 .. RT-27)
# =========================================================================

# RT-01: Single evaluation of copy-update base expression + RT-02 interpolation + RT-03 lex-order after adding earlier-named field
$rtAnonEdgeCode = @'
module TestRtAnonEdge

let b2i (b: bool) : int = if b then 1 else 0

[<EntryPoint>]
let main () : int =
    let mutable calls = 0
    let mkBase () : {| Z: int; Y: int |} =
        calls <- calls + 1
        {| Z = calls * 10; Y = calls * 2 |}
    let u1 = {| mkBase () with A = 99 |}
    let u2 = {| mkBase () with A = 100 |}
    // u1 has A=99, Y=2, Z=10; u2 has A=100, Y=4, Z=20; calls MUST be 2 (not 4 or 6!)
    // Also check lex ordering when A is added after Z/Y:
    let x1 = {| {| Z = 50; Y = 50 |} with A = 1 |}
    let x2 = {| {| Z = 0; Y = 0 |} with A = 2 |}
    // A=1 < A=2 so x1 < x2 MUST be true (1), even though Z=50 > Z=0!
    let lexOk = b2i (x1 < x2) * 10 + b2i (not (x1 = x2))
    let interp = $"{({| A = 7; B = 8 |}).A}"
    let interpOk = b2i (interp = "7")
    Console.writeln $"{calls},{u1.A + u1.Y + u1.Z},{u2.A + u2.Y + u2.Z},{lexOk},{interpOk}"
    0
'@

Run-E2ENative "RT_01_02_03_anon_edge_native" $rtAnonEdgeCode "2,111,124,11,1"
Run-E2EJsir   "RT_01_02_03_anon_edge_jsir"   $rtAnonEdgeCode "2,111,124,11,1"

# RT-04: Anonymous record in generic function
$rtAnonGenericCode = @'
module TestRtAnonGeneric

let getX (r: {| X: 'T; Y: int |}) : 'T = r.X

[<EntryPoint>]
let main () : int =
    let a = getX {| Y = 1; X = 42 |}
    let b = getX {| X = "hi"; Y = 2 |}
    Console.writeln $"{a},{b}"
    0
'@

Run-E2ENative "RT_04_anon_generic_native" $rtAnonGenericCode "42,hi"
Run-E2EJsir   "RT_04_anon_generic_jsir"   $rtAnonGenericCode "42,hi"

# RT-05: Duplicate fields in copy-update, nominal literal, nominal decl (CLEF4047)
Run-CheckNeg "RT_05a_anon_update_dup_field" @'
module TestRtDup1
let f (r: {| X: int |}) = {| r with Y = 1; Y = 2 |}
'@ "CLEF4047"

Run-CheckNeg "RT_05b_nominal_lit_dup_field" @'
module TestRtDup2
type P = { X: int; Y: int }
let f () : P = { X = 1; X = 2; Y = 3 }
'@ "CLEF4047"

Run-CheckNeg "RT_05c_nominal_decl_dup_field" @'
module TestRtDup3
type P = { X: int; X: int }
'@ "CLEF4047"

# RT-06: Anonymous copy-update on abstract record outside module (CCS8461)
Run-CheckNeg "RT_06_anon_update_abstract_refused" @'
module TestRtAbsAnon
signature S =
    type T
    val mk : unit -> T
end
module M : S =
    type T = { Secret: int }
    let mk () : T = { Secret = 7 }
let bad () = {| M.mk () with Extra = 1 |}
'@ "CCS8461"

# RT-07: Anonymous copy-update on private record outside module (CLEF6002)
Run-CheckNeg "RT_07_anon_update_private_refused" @'
module TestRtPrivAnon
module M =
    type private Secret = { V: int }
    let make () = { V = 1 }
let bad () = {| M.make () with Extra = 2 |}
'@ "CLEF6002|CLEF6001"

# RT-08: Anonymous copy-update on unannotated lambda param (CLEF4060)
Run-CheckNeg "RT_08_anon_update_lambda_unknown" @'
module TestRtLamUnknown
let bad () = fun r -> {| r with Z = 1 |}
'@ "CLEF4060"

# RT-09 & RT-10: Nested anon/array/union comparisons + `not (a cmp b)` + `compare` builtin
$rtNestedCmpCode = @'
module TestRtNestedCmp

type Item =
    | Empty
    | Leaf of int
    | Pair of int * int

let b2i (b: bool) : int = if b then 1 else 0

[<EntryPoint>]
let main () : int =
    let n1 = {| Tag = "a"; Vals = [ 1; 2 ]; Item = Leaf 5 |}
    let n2 = {| Item = Leaf 5; Vals = [ 1; 2 ]; Tag = "a" |}
    let n3 = {| Tag = "a"; Vals = [ 1; 3 ]; Item = Leaf 5 |}
    let c1 = b2i (n1 = n2) * 100 + b2i (not (n1 = n3)) * 10 + b2i (not (n3 < n1))
    let c2 = b2i (compare {| B = 1; A = 5 |} {| B = 2; A = 0 |} = Comparison.More)
    let c3 = b2i (compare [ 2 ] [ 1; 1 ] = Comparison.Less)
    Console.writeln $"{c1},{c2},{c3}"
    0
'@

Run-E2ENative "RT_09_10_nested_cmp_native" $rtNestedCmpCode "111,1,1"
Run-E2EJsir   "RT_09_10_nested_cmp_jsir"   $rtNestedCmpCode "111,1,1"

# RT-11 & RT-12 & RT-15: Qualified Mod.Shape.Case, RQA qualified case-as-fn, 3-arg case-as-fn, pipeline
$rtCaseFnAdvCode = @'
module TestRtCaseFnAdv

module Geo =
    type Shape : requireQualifiedAccess =
        | Circle of int
        | Box3 of int * int * int

let apply1 (f: int -> Geo.Shape) (x: int) : Geo.Shape = f x
let apply3 (f: (int * int * int) -> Geo.Shape) (t: int * int * int) : Geo.Shape = f t

let eval (s: Geo.Shape) : int =
    match s with
    | Geo.Shape.Circle r -> r
    | Geo.Shape.Box3 (a, b, c) -> a * 100 + b * 10 + c

[<EntryPoint>]
let main () : int =
    let s1 = apply1 Geo.Shape.Circle 9
    let s2 = apply3 Geo.Shape.Box3 (1, 2, 3)
    let f = Geo.Shape.Circle
    let s3 = 7 |> f
    Console.writeln $"{eval s1},{eval s2},{eval s3}"
    0
'@

Run-E2ENative "RT_11_12_15_case_fn_adv_native" $rtCaseFnAdvCode "9,123,7"
Run-E2EJsir   "RT_11_12_15_case_fn_adv_jsir"   $rtCaseFnAdvCode "9,123,7"

# RT-12b: RQA union case alone unqualified must be refused
Run-CheckNeg "RT_12b_rqa_case_fn_unqual_refused" @'
module TestRtRqaCaseFn
type Shape : requireQualifiedAccess = | Circle of int | Point
let f = Circle
'@ "CLEF4059|CCS0039|UndefinedIdent"

# RT-13: Invariant DU case alone must still be refused with CCS8485
Run-CheckNeg "RT_13_inv_du_case_fn_refused" @'
module TestRtInvCaseFn
type Pos = | P of int invariant (match this with | P x -> x > 0)
let f = P
'@ "CCS8485"

# RT-14: Private DU case alone outside module must be refused with CLEF6002
Run-CheckNeg "RT_14_priv_du_case_fn_refused" @'
module TestRtPrivCaseFn
module M =
    type private Secret = | S of int
let bad () = M.Secret.S
'@ "CLEF6002"

# RT-16, RT-17, RT-19, RT-20: Qualified, RQA, generic, nested named union patterns
$rtNamedUnionAdvCode = @'
module TestRtNamedUnionAdv

module M =
    type Inner = | Pt of x: int * y: int
    type RqaOuter : requireQualifiedAccess =
        | Wrap of inner: Inner * scale: int
        | NoneVal

type Pair<'A, 'B> =
    | Mk of first: 'A * second: 'B

let evalOuter (o: M.RqaOuter) : int =
    match o with
    | M.RqaOuter.Wrap (scale = k; inner = M.Inner.Pt (y = b; x = a)) -> (a + b) * k
    | M.RqaOuter.NoneVal -> 0

let evalPair (p: Pair<int, string>) : int =
    match p with
    | Mk (second = s; first = n) -> n + (if s = "ok" then 10 else 0)

[<EntryPoint>]
let main () : int =
    let r1 = evalOuter (M.RqaOuter.Wrap (M.Inner.Pt (3, 4), 5))
    let r2 = evalPair (Mk (7, "ok"))
    Console.writeln $"{r1},{r2}"
    0
'@

Run-E2ENative "RT_16_17_19_20_named_union_adv_native" $rtNamedUnionAdvCode "35,17"
Run-E2EJsir   "RT_16_17_19_20_named_union_adv_jsir"   $rtNamedUnionAdvCode "35,17"

# RT-17b: RQA union named pattern unqualified -> CLEF4059
Run-CheckNeg "RT_17b_rqa_named_pat_unqual_refused" @'
module TestRtRqaNamedPat
type Rqa : requireQualifiedAccess = | C of x: int
let f (v: Rqa) : int =
    match v with
    | C (x = a) -> a
'@ "CLEF4059"

# RT-18: Duplicate field name in DU type declaration -> CLEF4056
Run-CheckNeg "RT_18_du_decl_dup_field_refused" @'
module TestRtDuDeclDup
type Bad = | C of x: int * x: int
'@ "CLEF4056"

# RT-21: Named pattern on unnamed union case -> CLEF4057
Run-CheckNeg "RT_21_unnamed_du_named_pat_refused" @'
module TestRtUnnamedDuPat
type U = | V of int
let f (u: U) : int =
    match u with
    | V (x = a) -> a
'@ "CLEF4057"

# RT-22, RT-23, RT-24, RT-25: Lists (lexicographic vs arrays length-first!), mutable arrays, Option, Result, string ordering, ReadOnlyView
$rtAllOrdCode = @'
module TestRtAllOrd

let b2i (b: bool) : int = if b then 1 else 0

[<EntryPoint>]
let main () : int =
    // Built-in list: LEXICOGRAPHICAL! [2] < [1; 1] is FALSE (0)!
    let l1 = 2 :: Empty
    let l2 = 1 :: 1 :: Empty
    let l3 = 1 :: 2 :: Empty
    let l4 = 1 :: 3 :: Empty
    let lEmpty : int list = Empty
    let listRes = b2i (l1 < l2) * 1000 + b2i (l2 < l1) * 100 + b2i (l3 < l4) * 10 + b2i (l3 = (1 :: 2 :: Empty))
    let listEmptyRes = b2i (lEmpty < l2) * 10 + b2i (lEmpty = Empty)

    // Mutable array: compares CURRENT contents after mutation
    let ma = mutable [ 1; 2 ]
    let mb = mutable [ 1; 2 ]
    let mBefore = b2i (ma = mb)
    ma.[1] <- 5
    let mAfter = b2i (ma > mb) * 10 + b2i (ma <> mb)

    // Option & Result & string ordering
    let oRes = b2i (None < Some 0) * 100 + b2i (Some 1 < Some 2) * 10 + b2i (Some 3 = Some 3)
    let rOk1 : Result<int, int> = Ok 1
    let rOk2 : Result<int, int> = Ok 2
    let rErr : Result<int, int> = Error 0
    let resRes = b2i (rOk1 < rOk2) * 100 + b2i (rOk2 < rErr) * 10 + b2i (rErr = Error 0)
    let sRes = b2i ("ab" < "abc") * 10 + b2i ("abc" < "abd")

    // ReadOnlyView length-first ordering
    let arrA = [ 9 ]
    let arrB = [ 1; 2 ]
    let rvA : ReadOnlyView<int> = View.slice 0 0 arrA
    let rvB : ReadOnlyView<int> = View.slice 0 1 arrB
    let rvRes = b2i (rvA < rvB) * 10 + b2i (rvA = View.slice 0 0 arrA)

    Console.writeln $"{listRes},{listEmptyRes},{mBefore},{mAfter},{oRes},{resRes},{sRes},{rvRes}"
    0
'@

Run-E2ENative "RT_22_25_all_ord_native" $rtAllOrdCode "111,11,1,11,111,111,11,11"
Run-E2EJsir   "RT_22_25_all_ord_jsir"   $rtAllOrdCode "111,11,1,11,111,111,11,11"

# RT-26a: noComparison allows `=` and refuses `<` (CLEF4008)
Run-CheckPos "RT_26a_nocomp_eq_allowed" @'
module TestRtNoCompEq
type Box : noComparison = { V: int }
let f (a: Box) (b: Box) : bool = a = b
'@

Run-CheckNeg "RT_26b_nocomp_nested_anon_ord_refused" @'
module TestRtNoCompAnonOrd
type Box : noComparison = { V: int }
let f (a: Box) (b: Box) : bool = {| B = a |} < {| B = b |}
'@ "CLEF4008"

Run-CheckNeg "RT_26c_noeq_nested_anon_eq_refused" @'
module TestRtNoEqAnonEq
type Box : noEquality = { V: int }
let f (a: Box) (b: Box) : bool = {| B = a |} = {| B = b |}
'@ "CLEF4008"

# =========================================================================
# Adversarial Red-Team Round 2 (RT-28 .. RT-37)
# =========================================================================

# RT-28, RT-29, RT-30, RT-32: Generic anon copy-update, float anon cmp, bounded single-int struct -> anon update, array of anon records
$rtRound2AnonCode = @'
module TestRtRound2Anon

type Small : struct = { V: int } invariant (0 <= V && V <= 100)

let addTag (r: {| V: 'T |}) (t: string) : {| Tag: string; V: 'T |} =
    {| r with Tag = t |}

let b2i (b: bool) : int = if b then 1 else 0

[<EntryPoint>]
let main () : int =
    let t1 = addTag {| V = 42 |} "num"
    let t2 = addTag {| V = "hi" |} "str"
    let gOk = b2i (t1.V = 42 && t1.Tag = "num" && t2.V = "hi" && t2.Tag = "str")

    let f1 = {| B = 1.5; A = 2.5 |}
    let f2 = {| B = 9.9; A = 1.0 |}
    let fOk = b2i (f1 > f2) * 10 + b2i (compare f1 f2 = Comparison.More)

    let sm : Small = { V = 77 }
    let exSm = {| sm with Extra = 3 |}
    let smOk = exSm.V + exSm.Extra

    let arr1 = [ {| B = 1; A = 2 |} ]
    let arr2 = [ {| B = 0; A = 3 |} ]
    let arr3 = [ {| B = 0; A = 0 |}; {| B = 0; A = 0 |} ]
    let arrOk = b2i (arr1 < arr2) * 10 + b2i (arr2 < arr3)

    Console.writeln $"{gOk},{fOk},{smOk},{arrOk}"
    0
'@

Run-E2ENative "RT_28_32_anon_r2_native" $rtRound2AnonCode "1,11,80,11"
Run-E2EJsir   "RT_28_32_anon_r2_jsir"   $rtRound2AnonCode "1,11,80,11"

# RT-31 & RT-34: Named union or-pattern + case-as-function inside anon record field
$rtRound2UnionCode = @'
module TestRtRound2Union

type Shape =
    | Circle of radius: int
    | Rect of w: int * h: int

let classify (s: Shape) : int =
    match s with
    | Circle (radius = 1) | Circle (radius = 2) -> 10
    | Circle (radius = _) -> 20
    | Rect (h = 0) -> 30
    | Rect (w = x) -> x

[<EntryPoint>]
let main () : int =
    let maker = {| MakeC = Circle; MakeR = Rect |}
    let a = classify (maker.MakeC 2)
    let b = classify (maker.MakeC 9)
    let c = classify (maker.MakeR (5, 0))
    let d = classify (maker.MakeR (7, 3))
    Console.writeln $"{a},{b},{c},{d}"
    0
'@

Run-E2ENative "RT_31_34_union_r2_native" $rtRound2UnionCode "10,20,30,7"
Run-E2EJsir   "RT_31_34_union_r2_jsir"   $rtRound2UnionCode "10,20,30,7"

# RT-33: String array (`StrArr`) length-first equality & ordering + tuple ordering
$rtStrArrCode = @'
module TestRtStrArr

let b2i (b: bool) : int = if b then 1 else 0

[<EntryPoint>]
let main () : int =
    // Length-first on string array (`memref<?xmemref<?xi8>>`): ["z"] < ["a"; "a"] is TRUE!
    let s1 = [ "z" ]
    let s2 = [ "a"; "a" ]
    let s3 = [ "a"; "b" ]
    let r = b2i (s1 < s2) * 1000 + b2i (s2 < s3) * 100 + b2i (s1 = [ "z" ]) * 10 + b2i ((1, "a") < (1, "b"))
    Console.writeln $"{r}"
    0
'@

Run-E2ENative "RT_33_str_arr_tup_native" $rtStrArrCode "1111"
Run-E2EJsir   "RT_33_str_arr_tup_jsir"   $rtStrArrCode "1111"

# RT-35, RT-36, RT-37: Negative type mismatches on mismatched anon records and wrong case-as-fn arg type
Run-CheckNeg "RT_35_anon_diff_fields_cmp_refused" @'
module TestRtAnonDiff1
let f () : bool = {| A = 1 |} = {| A = 1; B = 2 |}
'@ "CCS0001|TypeMismatch"

Run-CheckNeg "RT_36_anon_diff_types_cmp_refused" @'
module TestRtAnonDiff2
let f () : bool = {| A = 1 |} = {| A = "1" |}
'@ "CCS0001|TypeMismatch"

Run-CheckNeg "RT_37_case_fn_wrong_arg_refused" @'
module TestRtCaseFnBadArg
type Shape = | Rect of int * int
let f () : Shape =
    let g = Rect
    g 5
'@ "CCS0001|TypeMismatch"

# =========================================================================
# Adversarial Red-Team Round 3 (RT-38 .. RT-42) — Fresh zero-defect check
# =========================================================================

$rtRound3Code = @'
module TestRtRound3

type Shape =
    | Circle of radius: int
    | Rect of w: int * h: int

let mapVal (f: 'A -> 'B) (x: 'A) : 'B = f x

let guardEval (s: Shape) : int =
    match s with
    | Rect (h = h; w = w) when h > w -> h * 10 + w
    | Rect (w = w; h = h) -> w * 10 + h
    | Circle (radius = r) -> r

let b2i (b: bool) : int = if b then 1 else 0

[<EntryPoint>]
let main () : int =
    // RT-38: Multi-line anonymous record (newline-separated fields)
    let ml =
        {|
            E = 5
            D = 4
            C = 3
            B = 2
            A = 1
        |}
    let ml2 = {| A = 1; B = 2; C = 3; D = 4; E = 6 |}
    let mlOk = b2i (ml < ml2) * 10 + b2i (ml <= ml)

    // RT-39: Reflexive <= / >= on composites + unit comparison
    let u = Circle 5
    let arr = [ 1; 2 ]
    let v = View.slice 0 1 arr
    let lst = 1 :: 2 :: Empty
    let reflOk = b2i (u <= u && u >= u && arr <= arr && v >= v && lst <= lst && (() = ()) && (() <= ()) && not (() < ()))

    // RT-40 & RT-41: Named union pattern with `when` guard + generic HOF with case-as-fn
    let s1 = mapVal Circle 8
    let s2 = mapVal Rect (3, 7)
    let s3 = mapVal Rect (7, 3)
    Console.writeln $"{mlOk},{reflOk},{guardEval s1},{guardEval s2},{guardEval s3}"
    0
'@

Run-E2ENative "RT_38_42_r3_native" $rtRound3Code "11,1,8,73,73"
Run-E2EJsir   "RT_38_42_r3_jsir"   $rtRound3Code "11,1,8,73,73"

# =========================================================================
# Adversarial Red-Team Round 4 (RT-43) — Fresh zero-defect check
# =========================================================================
$rtRound4Code = @'
module TestRtRound4

type Msg =
    | Text of body: string
    | Code of n: int

let b2i (b: bool) : int = if b then 1 else 0

[<EntryPoint>]
let main () : int =
    // Zero direct string=string in this file; all string comparisons are transitive inside anon rec / DU / Option / List!
    let a1 = {| K = "alpha" |}
    let a2 = {| K = "beta" |}
    let m1 = Text "abc"
    let m2 = Text "abd"
    let o1 = Some "hi"
    let o2 = Some "hj"
    let l1 = "a" :: "b" :: Empty
    let l2 = "a" :: "c" :: Empty
    let r = b2i (a1 < a2) * 1000 + b2i (m1 < m2) * 100 + b2i (compare o1 o2 = Comparison.Less) * 10 + b2i (l1 < l2)
    Console.writeln $"{r}"
    0
'@

Run-E2ENative "RT_43_r4_transitive_str_native" $rtRound4Code "1111"
Run-E2EJsir   "RT_43_r4_transitive_str_jsir"   $rtRound4Code "1111"

Write-Host ""
Write-Host "========================================="
Write-Host "Wave 3E R2G Summary: $passed passed, $failed failed"
Write-Host "========================================="
Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
if ($failed -gt 0) { exit 1 } else { exit 0 }
