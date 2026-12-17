# Wave 3B Red-to-Green Acceptance & Adversarial Red-Team Suite
# Covers Sets 0139, 0144, 0160 (requireQualifiedAccess), 0183, 0198, 0207, 0224, 0238:
#   3B.1 Stepped `for i in a .. s .. b do body` (Sets 0183, 0198)
#   3B.2 `ref<'T>` cells, `ref x`, `r := v`, `!r`, `r.contents`, `:=` prec (Sets 0207, 0238)
#   3B.3 `requireQualifiedAccess` module enforcement (`CLEF6008`, Set 0160)
#   3B.4 `struct` trait hygiene (`CLEF3013`, `CLEF3014`, `CCS8020`, value-copy, Set 0139)
#   3B.5 `inline` callback non-parameter rejection (`CLEF6014`, Set 0238)
#   3B.6 `use` binding & deterministic `Dispose ()` (`CLEF4016`, `CLEF4017`, `CLEF4061`, Sets 0144, 0224)
# @spec-test: rule.for.stepped-range.demand@0198, rule.for.stepped-range.variable-type@0198, rule.for.stepped-range.premise@0198, rule.range.step-type@0183, rule.range.step-required@0183
# @spec-test: rule.ref-cell.supplied@0207, rule.ref-cell.initial-value@0207, rule.ref-cell.assign@0207, rule.ref-cell.deref@0207, rule.precedence.ref-assign@0238
# @spec-test: rule.module.require-qualified-access.no-open@0160
# @spec-test: rule.struct.records-and-unions-only@0139, rule.struct.not-cyclic-by-value@0139, rule.struct.copied-by-value@0139, rule.struct.mutable-field-needs-mutable-owner@0139
# @spec-test: rule.inline-callback.arrow-chain-binding@0238, rule.inline-callback.parameter-only@0238
# @spec-test: rule.use.demand-and-dispose@0144, rule.use.requires-disposable@0144, rule.use.not-generalized@0144, rule.use.no-escape@0144, rule.use.dispose-member-and-no-copy@0224, rule.use.derived-borrow-no-escape@0224, rule.use.no-manual-dispose@0224

param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)

$ErrorActionPreference = "Continue"
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_wave3b_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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
# 3B.1 Stepped `for i in a .. s .. b do body` (Sets 0183, 0198)
# =========================================================================

$steppedForCode = @'
module TestSteppedFor

let sumDown (n: int) : int =
    require (n >= 0)
    let mutable acc = 0
    for i in n .. -1 .. 0 do
        acc <- acc + i
    acc

let sumStrided () : int =
    let mutable acc = 0
    for i in 0 .. 2 .. 8 do
        acc <- acc + i
    acc

let emptyDown () : int =
    let mutable acc = 0
    for i in 1 .. -1 .. 8 do
        acc <- acc + 1
    acc

let revArrSum (arr: ReadOnlyView<int>) : int =
    let mutable acc = 0
    for i in arr.Length - 1 .. -1 .. 0 do
        acc <- acc + arr.[i]
    acc

let dynStep (step: int) (n: int) : int =
    let mutable acc = 0
    if step <> 0 then
        for i in 0 .. step .. n do
            acc <- acc + i
    acc

[<EntryPoint>]
let main () : int =
    let a = sumDown 10
    let b = sumStrided ()
    let c = emptyDown ()
    let xs = [ 10; 20; 30; 40 ]
    let d = revArrSum (View.asReadOnly xs)
    let e = dynStep 3 9
    let f = dynStep (-3) (-9)
    if a = 55 && b = 20 && c = 0 && d = 100 && e = 18 && f = -18 then
        Console.writeln "STEP_OK"
        0
    else
        Console.writeln $"FAIL a={a} b={b} c={c} d={d} e={e} f={f}"
        1
'@

Run-E2ENative "T1a_E2E_SteppedForNative" $steppedForCode "STEP_OK"
Run-E2EJsir   "T1b_E2E_SteppedForJsir"   $steppedForCode "STEP_OK"

Run-CheckNeg "T1c_Neg_SteppedForZeroStepRefused" @'
module Test
[<EntryPoint>]
let main () : int =
    let mutable acc = 0
    for i in 0 .. 0 .. 8 do
        acc <- acc + i
    acc
'@ "CCS8350"

Run-CheckNeg "T1d_Neg_SteppedForUnguardedDynStepRefused" @'
module Test
let run (step: int) (n: int) : int =
    let mutable acc = 0
    for i in 0 .. step .. n do
        acc <- acc + i
    acc
'@ "CCS8350"

Run-CheckNeg "T1e_Neg_SteppedForNonIntStepRefused" @'
module Test
[<EntryPoint>]
let main () : int =
    let mutable acc = 0
    for i in 0 .. 1.5 .. 8 do
        acc <- acc + i
    acc
'@ "CCS(0001|8003)"

Run-E2ENative "T1f_E2E_SteppedForMeasuredInt" @'
module Test
measure m
[<EntryPoint>]
let main () : int =
    let mutable acc : int<m> = 0<m>
    for i in 1<m> .. 2<m> .. 7<m> do
        acc <- acc + i
    if acc = 16<m> then 0 else 1
'@

# =========================================================================
# 3B.2 `ref<'T>` Cells, `ref x`, `r := v`, `!r`, `r.contents`, `:=` prec (Sets 0207, 0238)
# =========================================================================

$refCellCode = @'
module TestRefCell

let incRef (r: ref<int>) : unit =
    r := !r + 1

[<EntryPoint>]
let main () : int =
    let counter = ref 0
    counter := !counter + 1
    incRef counter
    let v1 = !counter
    counter.contents <- counter.contents + 10
    let v2 = counter.contents
    let pair = ref (0, 0)
    pair := 3, 4
    let (px, py) = !pair
    if v1 = 2 && v2 = 12 && px = 3 && py = 4 then
        Console.writeln "REF_OK"
        0
    else
        Console.writeln $"FAIL v1={v1} v2={v2} px={px} py={py}"
        1
'@

Run-E2ENative "T2a_E2E_RefCellNative" $refCellCode "REF_OK"
Run-E2EJsir   "T2b_E2E_RefCellJsir"   $refCellCode "REF_OK"

Run-CheckNeg "T2c_Neg_RefAssignThroughInRefForbidden" @'
module Test
let bad (r: inref<ref<int>>) : unit =
    r := 5
'@ "CCS8020"

Run-CheckNeg "T2d_Neg_RefAssignInContractForbidden" @'
module Test
let bad (r: ref<int>) : int =
    require (let _ = (r := 1) in true)
    !r
'@ "CCS8480"

Run-CheckNeg "T2e_Neg_RefBangRedefineForbidden" @'
module Test
let (!) (x: int) : int = x + 1
'@ "CCS0010"

Run-CheckPos "T2f_Pos_LocalRefStackPromotesOnMcu" @'
module Test
[<EntryPoint>]
let main () : int =
    let counter = ref 0
    counter := !counter + 1
    !counter
'@ @("--target", "mcu")

Run-CheckNeg "T2g_Neg_EscapingRefOnMcuRefused" @'
module Test
let escape () : ref<int> = ref 0
[<EntryPoint>]
let main () : int =
    let r = escape ()
    !r
'@ "CCS8030" @("--target", "mcu")

# =========================================================================
# 3B.3 `requireQualifiedAccess` Module Enforcement (`CLEF6008`, Set 0160)
# =========================================================================

Run-CheckNeg "T3a_Neg_OpenRequireQualifiedUserModRefused" @'
module TestRqa

module Secret : requireQualifiedAccess =
    let value = 42

open Secret

[<EntryPoint>]
let main () : int = value
'@ "CLEF6008"

Run-CheckPos "T3b_Pos_QualifiedAccessToRqaModAllowed" @'
module TestRqaOk

module Secret : requireQualifiedAccess =
    let value = 42

[<EntryPoint>]
let main () : int = Secret.value - 42
'@

# =========================================================================
# 3B.4 `struct` Trait Hygiene (`CLEF3013`, `CLEF3014`, `CCS8020`, Value-Copy, Set 0139)
# =========================================================================

Run-CheckNeg "T4a_Neg_StructOnAbbrevRefused" @'
module Test
type Alias : struct = int * int
[<EntryPoint>]
let main () : int = 0
'@ "CLEF3014"

Run-CheckNeg "T4b_Neg_DirectCyclicStructRecRefused" @'
module Test
type Bad : struct = { Next: Bad }
[<EntryPoint>]
let main () : int = 0
'@ "CLEF3013"

Run-CheckNeg "T4c_Neg_CyclicStructDuViaTupleRefused" @'
module Test
type Tree : struct =
    | Leaf
    | Node of Tree * Tree
[<EntryPoint>]
let main () : int = 0
'@ "CLEF3013"

Run-CheckNeg "T4d_Neg_MutualCyclicStructRecRefused" @'
module Test
type A : struct = { B: B }
and B : struct = { A: A }
[<EntryPoint>]
let main () : int = 0
'@ "CLEF3013"

Run-CheckPos "T4e_Pos_StructWithNonStructListAllowed" @'
module Test
type Ok : struct = { Children: List<Ok> }
[<EntryPoint>]
let main () : int = 0
'@

Run-CheckNeg "T4f_Neg_MutateFieldOfImmutStructRefused" @'
module Test
type Counter : struct = { mutable Value: int }
[<EntryPoint>]
let main () : int =
    let c : Counter = { Value = 0 }
    c.Value <- 5
    c.Value
'@ "CCS8020"

$structCopyCode = @'
module TestStructCopy
type Counter : struct = { mutable Value: int }

let bumpByVal (c: Counter) : int =
    let mutable local = c
    local.Value <- local.Value + 10
    local.Value

[<EntryPoint>]
let main () : int =
    let mutable c : Counter = { Value = 1 }
    let mutable d = c
    d.Value <- 5
    let b = bumpByVal c
    if c.Value = 1 && d.Value = 5 && b = 11 then
        Console.writeln "STRUCT_COPY_OK"
        0
    else
        Console.writeln $"FAIL c={c.Value} d={d.Value} b={b}"
        1
'@

Run-E2ENative "T4g_E2E_StructValueCopyNative" $structCopyCode "STRUCT_COPY_OK"
Run-E2EJsir   "T4h_E2E_StructValueCopyJsir"   $structCopyCode "STRUCT_COPY_OK"

# =========================================================================
# 3B.5 `inline` Callback Non-Parameter Rejection (`CLEF6014`, Set 0238)
# =========================================================================

Run-CheckNeg "T5a_Neg_InlineFnInRecordFieldRefused" @'
module Test
type Bad = { Cb: inline int -> int }
[<EntryPoint>]
let main () : int = 0
'@ "CLEF6014"

Run-CheckNeg "T5b_Neg_InlineFnInReturnTypeRefused" @'
module Test
let bad () : inline int -> int = fun x -> x
[<EntryPoint>]
let main () : int = 0
'@ "CLEF6014"

Run-CheckPos "T5c_Pos_InlineFnParamArrowChainAccepted" @'
module Test
let apply2 (f: inline int -> int -> int) (a: int) (b: int) : int = f a b
[<EntryPoint>]
let main () : int = apply2 (fun x y -> x + y) 2 3 - 5
'@

# =========================================================================
# 3B.6 `use` Deterministic Disposal (`CLEF4016`, `CLEF4017`, `CLEF4061`, Sets 0144, 0224)
# =========================================================================

$useDisposeCode = @'
module TestUseDispose

type TraceLog = { mutable Trace: int }

type ScopedHandle : struct, noCopy =
    { Id: int; Log: TraceLog }
    member this.Dispose () : unit =
        this.Log.Trace <- this.Log.Trace * 10 + this.Id

let readId (h: inref<ScopedHandle>) : int = h.Id

let runNested (log: TraceLog) : int =
    use a = { Id = 1; Log = log }
    use b = { Id = 2; Log = log }
    let ra = readId &a
    let rb = readId &b
    ra * 10 + rb

[<EntryPoint>]
let main () : int =
    let log = { Trace = 0 }
    let r = runNested log
    if r = 12 && log.Trace = 21 then
        Console.writeln "USE_OK"
        0
    else
        Console.writeln $"FAIL r={r} trace={log.Trace}"
        1
'@

Run-E2ENative "T6a_E2E_UseDisposeLifoNoCopyNative" $useDisposeCode "USE_OK"
Run-E2EJsir   "T6b_E2E_UseDisposeLifoNoCopyJsir"   $useDisposeCode "USE_OK"

Run-CheckNeg "T6c_Neg_UseNonDisposableRefused" @'
module Test
[<EntryPoint>]
let main () : int =
    use n = 42
    n + 1
'@ "CLEF4017"

Run-CheckNeg "T6d_Neg_UseDirectEscapeRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()

let bad () : Res =
    use f = { Id = 1 }
    f
'@ "CLEF4016"

Run-CheckNeg "T6e_Neg_UseClosureCaptureEscapeRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()

let bad () : unit -> int =
    use f = { Id = 1 }
    fun () -> f.Id
'@ "CLEF4016"

Run-CheckNeg "T6f_Neg_UseManualDisposeRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()

let bad () : int =
    use f = { Id = 1 }
    f.Dispose ()
    f.Id
'@ "CLEF4061"

Run-CheckNeg "T6g_Neg_UseDerivedBorrowEscapeRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()

let bad () : inref<int> =
    use f = { Id = 1 }
    &f.Id
'@ "CLEF4016|CCS8023"

Run-CheckPos "T6h_Pos_LetManualDisposeAllowed" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()

let ok () : int =
    let f = { Id = 1 }
    let r = f.Id
    f.Dispose ()
    r
'@

# =========================================================================
# Adversarial Red-Team Round 1 (RT01..RT29)
# =========================================================================

$rtStepSideEffect = @'
module TestRtStepOrder
let evalOrder (trace: ref<int>) : int =
    let mkLo () =
        trace := !trace * 10 + 1
        0
    let mkStep () =
        ensure fun r -> r <> 0
        trace := !trace * 10 + 2
        2
    let mkHi () =
        trace := !trace * 10 + 3
        6
    let mutable sum = 0
    for i in mkLo () .. mkStep () .. mkHi () do
        sum <- sum + i
    sum

[<EntryPoint>]
let main () : int =
    let trace = ref 0
    let s1 = evalOrder trace
    let mutable s2 = 0
    for i in 0 .. 2 .. -4 do
        s2 <- s2 + 1
    let mutable s3 = 0
    for i in 5 .. 1 .. 5 do
        s3 <- s3 + i
    let mutable s4 = 0
    for i in 5 .. -1 .. 5 do
        s4 <- s4 + i
    let mutable s5 = 0
    for i in 0 .. (1 + 1) .. 6 do
        s5 <- s5 + i
    if !trace = 123 && s1 = 12 && s2 = 0 && s3 = 5 && s4 = 5 && s5 = 12 then
        Console.writeln "RT_STEP_OK"
        0
    else
        Console.writeln $"FAIL trace={!trace} s1={s1} s2={s2} s3={s3} s4={s4} s5={s5}"
        1
'@

Run-E2ENative "RT01_E2E_SteppedForOrderAndEdgesNative" $rtStepSideEffect "RT_STEP_OK"
Run-E2EJsir   "RT02_E2E_SteppedForOrderAndEdgesJsir"   $rtStepSideEffect "RT_STEP_OK"

Run-CheckNeg "RT03_Neg_SteppedForGeZeroStillZeroableRefused" @'
module Test
let bad (step: int) (n: int) : int =
    let mutable acc = 0
    if step >= 0 then
        for i in 0 .. step .. n do
            acc <- acc + i
    acc
'@ "CCS8350"

Run-CheckPos "RT04_Pos_SteppedForRequireNonZeroAccepted" @'
module Test
let good (step: int) (n: int) : int =
    require (step <> 0)
    let mutable acc = 0
    for i in 0 .. step .. n do
        acc <- acc + i
    acc
'@

Run-CheckNeg "RT05_Neg_SteppedForMeasureMismatchRefused" @'
module Test
measure m
measure s
let bad () : int =
    let mutable acc = 0<m>
    for i in 0<m> .. 2<s> .. 10<m> do
        acc <- acc + i
    int acc
'@ "CCS8040"

$rtRefPoly = @'
module TestRtRefPoly
type Pt = { X: int; Y: int }

let incRef (r: ref<int>) : unit =
    r := !r + 1

let dbl (x: int) : int = x * 2

[<EntryPoint>]
let main () : int =
    let a = ref 3
    let b = ref 4
    incRef a
    let sum = !a + !b + dbl !a
    let rf = ref 1.5
    rf := !rf + 2.0
    let rb = ref false
    rb := true
    let rp = ref { X = 10; Y = 20 }
    rp := { X = (!rp).X + 5; Y = (!rp).Y + 1 }
    let rt = ref (0, 0)
    rt := 7, 8
    let (tx, ty) = !rt
    if sum = 16 && !rf = 3.5 && !rb && (!rp).X = 15 && (!rp).Y = 21 && tx = 7 && ty = 8 then
        Console.writeln "RT_REF_OK"
        0
    else
        Console.writeln "FAIL"
        1
'@

Run-E2ENative "RT06_E2E_RefPolyAndHelperNative" $rtRefPoly "RT_REF_OK"
Run-E2EJsir   "RT07_E2E_RefPolyAndHelperJsir"   $rtRefPoly "RT_REF_OK"

Run-CheckNeg "RT08_Neg_RefAssignPrecedenceTupleRhsRefused" @'
module Test
let bad () : int =
    let r = ref 0
    let _ = (r := 1, 2)
    !r
'@ "CCS0001"

Run-CheckNeg "RT09_Neg_RefContentsAssignThroughInRefRefused" @'
module Test
let bad (r: inref<ref<int>>) : unit =
    r.contents <- 5
'@ "CCS8020"

Run-CheckPos "RT10_Pos_RefDerefInContractAllowed" @'
module Test
let readNonNeg (r: ref<int>) : int =
    require (!r >= 0)
    !r
'@

Run-CheckNeg "RT11_Neg_RefContentsAssignInContractRefused" @'
module Test
let bad (r: ref<int>) : int =
    require (
        r.contents <- 1
        true
    )
    !r
'@ "CCS8480"

Run-CheckNeg "RT12_Neg_OpenNestedRqaModRefused" @'
module Test
module Outer =
    module Inner : requireQualifiedAccess =
        let x = 42
    open Inner
    let y = x
'@ "CLEF6008"

Run-CheckNeg "RT13_Neg_StructOnEnumRefused" @'
module Test
type Color : struct =
    | Red = 0
    | Green = 1
'@ "CLEF3014"

Run-CheckNeg "RT14_Neg_Struct3WayMutualCycleRefused" @'
module Test
type A : struct = { B: B }
and B : struct = { C: C }
and C : struct = { A: A }
'@ "CLEF3013"

$rtNonStructShare = @'
module TestRtNonStructShare
type Shared = { mutable Value: int }

[<EntryPoint>]
let main () : int =
    let a = { Value = 1 }
    let b = a
    b.Value <- 9
    if a.Value = 9 && b.Value = 9 then
        Console.writeln "RT_SHARE_OK"
        0
    else
        Console.writeln $"FAIL a={a.Value} b={b.Value}"
        1
'@

Run-E2ENative "RT15_E2E_NonStructMutRecordStillSharesNative" $rtNonStructShare "RT_SHARE_OK"
Run-E2EJsir   "RT16_E2E_NonStructMutRecordStillSharesJsir"   $rtNonStructShare "RT_SHARE_OK"

Run-CheckNeg "RT17_Neg_StructImmutByRefMutateRefused" @'
module Test
type Counter : struct = { mutable Value: int }
let bump (c: byref<Counter>) : unit =
    c.Value <- c.Value + 1
let bad () : int =
    let c = { Value = 1 }
    bump &c
    c.Value
'@ "CCS8020"

Run-CheckNeg "RT18_Neg_InlineFnInDuPayloadRefused" @'
module Test
type Box =
    | Fn of (inline int -> int)
'@ "CLEF6014"

Run-CheckNeg "RT19_Neg_InlineFnInTypeAbbrevRefused" @'
module Test
type Callback = inline int -> int
'@ "CLEF6014"

Run-CheckNeg "RT20_Neg_InlineFnInTupleReturnRefused" @'
module Test
let bad (x: int) : (int * (inline int -> int)) =
    (x, fun y -> y)
'@ "CLEF6014"

$rtMultiDispose = @'
module TestRtMultiDispose
type HandleA : struct, noCopy =
    { Id: int; Log: ref<int> }
    member this.Dispose () : unit =
        this.Log := !(this.Log) * 10 + this.Id

type HandleB : struct, noCopy =
    { Code: int; Log: ref<int> }
    member this.Dispose () : unit =
        this.Log := !(this.Log) * 10 + this.Code

let runAll (log: ref<int>) (flag: bool) : int =
    use a = { Id = 1; Log = log }
    use _ = { Code = 2; Log = log }
    let inner =
        if flag then
            use b = { Code = 3; Log = log }
            b.Code
        else 0
    let localRead () = a.Id
    inner + localRead ()

[<EntryPoint>]
let main () : int =
    let log = ref 0
    let r = runAll log true
    // Inner `b` disposes (3) before inner block returns, then outer anon `_` (2), then `a` (1) -> 321
    if r = 4 && !log = 321 then
        Console.writeln "RT_MULTI_USE_OK"
        0
    else
        Console.writeln $"FAIL r={r} log={!log}"
        1
'@

Run-E2ENative "RT21_E2E_TwoTypesDisposeAnonAndNestedUseNative" $rtMultiDispose "RT_MULTI_USE_OK"
Run-E2EJsir   "RT22_E2E_TwoTypesDisposeAnonAndNestedUseJsir"   $rtMultiDispose "RT_MULTI_USE_OK"

Run-CheckNeg "RT23_Neg_UseEscapeViaTupleRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad () : (Res * int) =
    use f = { Id = 1 }
    (f, 2)
'@ "CLEF4016"

Run-CheckNeg "RT24_Neg_UseEscapeViaOptionSomeRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad () : Res option =
    use f = { Id = 1 }
    Some f
'@ "CLEF4016"

Run-CheckNeg "RT25_Neg_UseEscapeViaIfBranchRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad (cond: bool) (other: Res) : Res =
    use f = { Id = 1 }
    if cond then f else other
'@ "CLEF4016"

Run-CheckNeg "RT26_Neg_UseInContractRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad (x: int) : int =
    require (
        use f = { Id = x }
        f.Id >= 0
    )
    x
'@ "CCS8480"

Run-E2ENative "RT27_E2E_UseWithArenaNative" @'
module TestRtUseArena
[<EntryPoint>]
let main () : int =
    use a = Arena.create 256
    let buf = Arena.alloc a 4 0
    buf.[0] <- 10
    buf.[1] <- 32
    let s = buf.[0] + buf.[1]
    if s = 42 then
        Console.writeln "RT_ARENA_OK"
        0
    else 1
'@ "RT_ARENA_OK"

# =========================================================================
# Adversarial Red-Team Round 2 (RT28..RT40)
# =========================================================================

$rtNestedStep = @'
module TestRtNestedStep
[<EntryPoint>]
let main () : int =
    let mutable acc = 0
    for i in 1 .. 2 .. 5 do
        for j in 6 .. -2 .. 2 do
            acc <- acc + i * j
    // (1+3+5) * (6+4+2) = 9 * 12 = 108
    if acc = 108 then
        Console.writeln "RT_NESTED_STEP_OK"
        0
    else
        Console.writeln $"FAIL acc={acc}"
        1
'@

Run-E2ENative "RT28_E2E_SteppedForNestedNative" $rtNestedStep "RT_NESTED_STEP_OK"
Run-E2EJsir   "RT29_E2E_SteppedForNestedJsir"   $rtNestedStep "RT_NESTED_STEP_OK"

Run-CheckNeg "RT30_Neg_SteppedForOobReverseRefused" @'
module Test
let bad (arr: ReadOnlyView<int>) : int =
    let mutable acc = 0
    for i in -1 .. -1 .. -5 do
        acc <- acc + arr.[i]
    acc
'@ "CCS8350"

Run-CheckNeg "RT31_Neg_RefAssignMeasureMismatchRefused" @'
module Test
measure m
measure s
let bad () : int =
    let r = ref 1<m>
    r := 2<s>
    int !r
'@ "CCS(8040|0001)"

$rtRefByRefInRef = @'
module TestRtRefByRefInRef
let addTen (x: byref<ref<int>>) : unit =
    x := !x + 10

let readTwice (x: inref<ref<int>>) : int =
    !x + x.contents

[<EntryPoint>]
let main () : int =
    let mutable r = ref 5
    addTen &r
    let v = readTwice &r
    if v = 30 && !r = 15 then
        Console.writeln "RT_REF_BYREF_OK"
        0
    else
        Console.writeln $"FAIL v={v} r={!r}"
        1
'@

Run-E2ENative "RT32_E2E_RefByRefAndInRefNative" $rtRefByRefInRef "RT_REF_BYREF_OK"
Run-E2EJsir   "RT33_E2E_RefByRefAndInRefJsir"   $rtRefByRefInRef "RT_REF_BYREF_OK"

Run-CheckNeg "RT34_Neg_UseAliasEscapeViaLetRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad () : Res =
    use f = { Id = 1 }
    let alias = f
    alias
'@ "CLEF4016"

Run-CheckNeg "RT35_Neg_UseEscapeViaMatchArmRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad (x: int) (other: Res) : Res =
    use f = { Id = 1 }
    match x with
    | 0 -> f
    | _ -> other
'@ "CLEF4016"

Run-CheckNeg "RT36_Neg_UseEscapeViaRecordLiteralRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
type Wrap = { H: Res }
let bad () : Wrap =
    use f = { Id = 1 }
    { H = f }
'@ "CLEF4016"

Run-CheckNeg "RT37_Neg_UseManualDisposeInBranchRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad (flag: bool) : int =
    use f = { Id = 1 }
    if flag then f.Dispose ()
    f.Id
'@ "CLEF4061"

Run-CheckNeg "RT38_Neg_StructDuMutualCycleRefused" @'
module Test
type A : struct = | WrapB of B
and B : struct = | WrapA of A
'@ "CLEF3013"

$rtStructCopyInExpr = @'
module TestRtStructCopyInExpr
type Counter : struct = { mutable Value: int }

[<EntryPoint>]
let main () : int =
    let mutable c = { Value = 10 }
    let d =
        if c.Value > 0 then
            let copy = c
            copy
        else c
    c.Value <- 99
    if c.Value = 99 && d.Value = 10 then
        Console.writeln "RT_STRUCT_EXPR_OK"
        0
    else
        Console.writeln $"FAIL c={c.Value} d={d.Value}"
        1
'@

Run-E2ENative "RT39_E2E_StructCopyInNestedBlockNative" $rtStructCopyInExpr "RT_STRUCT_EXPR_OK"
Run-E2EJsir   "RT40_E2E_StructCopyInNestedBlockJsir"   $rtStructCopyInExpr "RT_STRUCT_EXPR_OK"

# =========================================================================
# Adversarial Red-Team Round 3 (Convergence Round: RT41..RT48)
# =========================================================================

Run-CheckNeg "RT41_Neg_UseStoreIntoOuterRefRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad (sink: ref<Res>) : unit =
    use f = { Id = 1 }
    sink := f
'@ "CLEF4016"

Run-CheckNeg "RT42_Neg_UseStoreIntoOuterMutRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad (init: Res) : Res =
    let mutable sink = init
    let _ =
        use f = { Id = 1 }
        sink <- f
        0
    sink
'@ "CLEF4016"

Run-CheckNeg "RT43_Neg_UseTupleAliasEscapeRefused" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let bad () : Res =
    use f = { Id = 1 }
    let (a, _) = (f, 2)
    a
'@ "CLEF4016"

Run-CheckNeg "RT44_Neg_RefFloatMeasureMismatchRefused" @'
module Test
measure m
measure s
let bad () : float =
    let r = ref 1.0<m>
    r := 2.0<s>
    float !r
'@ "CCS8040"

Run-CheckPos "RT45_Pos_UseExtractScalarFieldNotTainted" @'
module Test
type Res =
    { Id: int }
    member this.Dispose () : unit = ()
let good () : int =
    use f = { Id = 42 }
    let id = f.Id
    id
'@

$rtCombined = @'
module TestRtCombined
type Counter : struct = { mutable N: int }

type Guard : struct, noCopy =
    { Tag: int; Out: ref<int> }
    member this.Dispose () : unit =
        this.Out := !(this.Out) * 10 + this.Tag

let run (outLog: ref<int>) : int =
    use g1 = { Tag = 1; Out = outLog }
    let mutable c = { N = 0 }
    for i in 10 .. -3 .. 1 do
        c.N <- c.N + i
    let snap = c
    c.N <- 0
    match snap.N with
    | 22 ->
        use g2 = { Tag = 2; Out = outLog }
        snap.N + g1.Tag + g2.Tag
    | _ -> 0

[<EntryPoint>]
let main () : int =
    let log = ref 0
    let r = run log
    // 10+7+4+1 = 22; g2 disposes (2), then g1 disposes (1) -> log = 21; r = 22+1+2 = 25
    if r = 25 && !log = 21 then
        Console.writeln "RT_COMBINED_OK"
        0
    else
        Console.writeln $"FAIL r={r} log={!log}"
        1
'@

Run-E2ENative "RT46_E2E_CombinedSteppedRefStructUseNative" $rtCombined "RT_COMBINED_OK"
Run-E2EJsir   "RT47_E2E_CombinedSteppedRefStructUseJsir"   $rtCombined "RT_COMBINED_OK"

Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
Write-Host ""
Write-Host "Summary: passed=$passed failed=$failed"
if ($failed -gt 0) { exit 1 } else { exit 0 }
