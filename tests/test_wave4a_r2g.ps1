# Wave 4A Red-to-Green Acceptance & Adversarial Red-Team Suite
# Covers Sets 0096, 0097, 0090, 0091, 0093, 0147, 0157, 0183, 0205, 0208, 0216, 0237:
#   4A.1 `lazy` & `Lazy.force` (Sets 0096, 0097)
#   4A.2 Deferred `seq { ... }`, `yield`, `yield!`, `seq { a .. b }`, implicit yield, `while!` (Sets 0090, 0091, 0093, 0147, 0183)
#   4A.3 `Seq.*` deferred producers & short-circuit consumers (Sets 0157, 0237)
#   4A.4 Persistent AVL `Map<'K, 'V>` & `Set<'T>` + proof-gated `Map.find`/`Set.minElement`/`Set.maxElement` (Sets 0205, 0237)
#   4A.5 `List.*`, `Array.*`, `View.*` combinators & proof-gated preconditions (Sets 0208, 0216, 0237)
# @spec-test: rule.lazy-expression.type@0096, rule.lazy-expression.deferred@0096, rule.lazy.force.supplied@0096, rule.lazy.force.type@0096, rule.lazy.force.once@0096, rule.comparison.lazy-refused@0097
# @spec-test: rule.sequence-expression.type@0090, rule.yield.type@0090, rule.yield.only-in-sequence-expression@0090, rule.sequence-expression.deferred@0090, rule.sequence.iteration.elements@0090, rule.sequence.iteration.on-demand@0090, rule.sequence.iteration.independent@0090, rule.yield.delegation@0090, rule.for.sequence@0090
# @spec-test: rule.array-comprehension.which-brackets@0091, rule.array-comprehension.yield-allowed@0091, rule.array-comprehension.yield-type@0091, rule.array-comprehension.yield-is-array-expression@0091, rule.yield.implicit@0091, rule.yield.implicit.with-written@0091
# @spec-test: rule.comparison.sequence-refused@0093
# @spec-test: rule.while-bang.in-ce-only@0147, rule.while-bang.demand-and-bind@0147, rule.while-bang.preamble@0147
# @spec-test: rule.seq.producers.supplied@0157, rule.seq.producers.deferred@0157, rule.seq.take.at-most@0157, rule.seq.consumers.supplied@0157, rule.seq.consumers.short-circuit@0157
# @spec-test: rule.range.step-type@0183, rule.range.step-required@0183, rule.sequence-range.type@0183, rule.sequence-range.iteration@0183
# @spec-test: rule.map.supplied@0205, rule.set.supplied@0205, rule.map-and-set.sentinel-zero@0205, rule.map.find.partial@0205, rule.map.find.required@0205
# @spec-test: rule.list.operations.supplied@0208, rule.list.operations.deferred-operands@0208, rule.list.non-empty-ops.partial@0208, rule.list.non-empty-ops.required@0208, rule.list.tail.partial@0208
# @spec-test: rule.array.operations.supplied@0216, rule.array.non-empty-ops.partial@0216, rule.array.non-empty-ops.required@0216, rule.array.zero-create.zero-inhabited@0216, rule.view.operations.supplied@0216
# @spec-test: rule.collections.additional-ops-supplied@0237, rule.collections.equal-length-and-set-extremes-required@0237

param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)

$ErrorActionPreference = "Continue"
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_wave4a_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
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
        Write-Host "[PASS] $name (JSIR compile & run OK)"
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (JSIR run exit=$rec, expected='$expectedOut', got='$($rout.Trim())')"
        $script:failed++
    }
}

function Run-E2EBoth([string]$name, [string]$code, [string]$expectedOut) {
    Run-E2ENative "${name}_native" $code $expectedOut
    Run-E2EJsir "${name}_jsir" $code $expectedOut
}

Write-Host "=== Wave 4A.1: Lazy Values (Sets 0096, 0097) ==="

Run-E2EBoth "4a1_lazy_deferred_memoized_mutable_e2e" @'
type Cell = { mutable Value: int }

let hold (v: Lazy<int>) : Lazy<int> = v

let main () : int =
    let calls = { Value = 0 }
    let v1 = lazy (calls.Value <- calls.Value + 1; 42)
    let vNever = lazy (calls.Value <- calls.Value + 100; 99)
    let v1b = hold v1
    let beforeForce = calls.Value
    let r1 = Lazy.force v1b
    let r2 = Lazy.force v1
    let afterForce = calls.Value
    let c = { Value = 1 }
    let vc = lazy c.Value
    c.Value <- 9
    let rc1 = Lazy.force vc
    c.Value <- 99
    let rc2 = Lazy.force vc
    let vPure = lazy 7
    let rp = Lazy.force vPure + 1
    let _ = vNever
    Console.writeln $"{beforeForce},{r1},{r2},{afterForce},{rc1},{rc2},{rp}"
    0
'@ "0,42,42,1,9,9,8"

Run-CheckNeg "4a1_lazy_not_int_neg" @'
let main () : int =
    let v = lazy 42
    v + 1
'@ "CCS0001|CCS8003"

Run-CheckNeg "4a1_lazy_eq_refused_neg" @'
let main () : int =
    let v1 = lazy 1
    let v2 = lazy 1
    if v1 = v2 then 1 else 0
'@ "CLEF4008"

Run-CheckNeg "4a1_lazy_compare_refused_neg" @'
let main () : int =
    let v1 = lazy 1
    let v2 = lazy 2
    let _ = compare v1 v2
    0
'@ "CLEF4008"

Run-CheckNeg "4a1_lazy_in_tuple_eq_refused_neg" @'
let main () : int =
    let v1 = lazy 1
    let v2 = lazy 1
    if (1, v1) = (1, v2) then 1 else 0
'@ "CLEF4008"

Write-Host "=== Wave 4A.2: Deferred seq { ... }, Ranges, Implicit Yield & while! (Sets 0090, 0091, 0093, 0147, 0183) ==="

Run-E2EBoth "4a2_seq_deferred_independent_ondemand_e2e" @'
type Counter = { mutable N: int }

let triangular (stepLog: Counter) (count: int) : seq<int> =
    seq {
        let mutable sum = 0
        let mutable i = 1
        while i <= count do
            sum <- sum + i
            yield sum
            stepLog.N <- stepLog.N + 1
            i <- i + 1
    }

let main () : int =
    let log = { N = 0 }
    let s = triangular log 3
    let beforeIter = log.N
    let mutable acc1 = 0
    for x in s do
        acc1 <- acc1 * 10 + x
    let mutable acc2 = 0
    for x in s do
        acc2 <- acc2 * 10 + x
    let log2 = { N = 0 }
    let firstOnly = Seq.tryHead (triangular log2 3)
    let afterHeadLog = log2.N
    let delegated = seq {
        yield 1
        yield! triangular log 2
        yield 9
    }
    let mutable delAcc = 0
    for x in delegated do
        delAcc <- delAcc * 10 + x
    let emptyS : seq<int> = seq { () }
    let mutable emptyCnt = 0
    for _ in emptyS do
        emptyCnt <- emptyCnt + 1
    let fv = Option.defaultValue (-1) firstOnly
    Console.writeln $"{beforeIter},{acc1},{acc2},{fv},{afterHeadLog},{delAcc},{emptyCnt}"
    0
'@ "0,136,136,1,0,1139,0"

Run-E2EBoth "4a2_seq_ranges_and_measures_e2e" @'
measure m

let sumSeq (s: seq<int>) : int =
    Seq.fold (fun acc x -> acc * 10 + x) 0 s

let main () : int =
    let r1 = sumSeq (seq { 1 .. 4 })
    let r2 = sumSeq (seq { 4 .. 1 })
    let r3 = sumSeq (seq { 1 .. 2 .. 8 })
    let r4 = sumSeq (seq { 8 .. -2 .. 1 })
    let r5 = sumSeq (seq { 1 .. -1 .. 8 })
    let ms = seq { 1<m> .. 2<m> .. 7<m> }
    let mSum = Seq.fold (fun (acc: int<m>) (x: int<m>) -> acc + x) 0<m> ms
    Console.writeln $"{r1},{r2},{r3},{r4},{r5},{int mSum}"
    0
'@ "1234,0,1357,8642,0,16"

Run-E2EBoth "4a2_seq_implicit_yield_and_array_comp_e2e" @'
let main () : int =
    let a1 = [ for x in [1; 2; 3] do x * 2 ]
    let a2 = [ for x in [1; 2; 3; 4] do if x % 2 = 0 then x ]
    let a3 = [ for x in [1; 2] do for y in [10; 20] do x + y ]
    let verbose = true
    let a4 = [ if verbose then "--verbose" ]
    let a5 = [ if false then "--quiet" ]
    let a6 = [ yield 0; for x in [1; 2] do x ]
    let s1 = seq { 1; 2; 3 }
    let s2 = seq { yield 1; 2; yield 3 }
    let eqArr = [ yield! s1 ] = [ yield! s2 ]
    Console.writeln $"{a1.[0]}-{a1.[2]},{a2.Length}-{a2.[1]},{a3.[0]}-{a3.[3]},{a4.Length}-{a5.Length},{a6.[0]}-{a6.[2]},{eqArr}"
    0
'@ "2-6,2-4,11-22,1-0,0-2,true"

Run-E2EBoth "4a2_while_bang_in_ce_e2e" @'
module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline Return (x: 'A) : 'A = x
    let inline Zero () : unit = ()
    let inline Combine (a: unit) (b: 'A) : 'A = b
    let inline Delay (f: inline unit -> 'A) : 'A = f ()

module OptCe : ceBuilder =
    let inline Bind (x: Option<'A>) (f: inline 'A -> Option<'B>) : Option<'B> =
        match x with
        | Some v -> f v
        | None -> None
    let inline Return (x: 'A) : Option<'A> = Some x
    let inline Zero () : Option<unit> = Some ()
    let inline Combine (a: Option<unit>) (b: Option<'A>) : Option<'A> =
        match a with
        | Some _ -> b
        | None -> None
    let inline Delay (f: inline unit -> Option<'A>) : Option<'A> = f ()

let main () : int =
    let mutable n = 4
    let mutable acc = 0
    let total = IdCe {
        while! (n > 0) do
            invariant (n >= 0)
            decreases n
            do! (acc <- acc + n)
            n <- n - 1
        return acc
    }
    let mutable k = 3
    let mutable optSum = 0
    let hasK () : Option<bool> = Some (k > 0)
    let stepK () : Option<unit> =
        optSum <- optSum + k
        k <- k - 1
        Some ()
    let optRes = OptCe {
        while! hasK () do
            do! stepK ()
        return optSum
    }
    let optNone = OptCe {
        while! (None : Option<bool>) do
            do! stepK ()
        return 99
    }
    Console.writeln $"{total},{Option.defaultValue (-1) optRes},{Option.isNone optNone}"
    0
'@ "10,6,true"

Run-CheckNeg "4a2_yield_outside_seq_neg" @'
let main () : int =
    yield 1
    0
'@ "CLEF4051"

Run-CheckNeg "4a2_seq_mixed_yield_types_neg" @'
let main () : int =
    let s = seq { yield 1; yield "a" }
    let _ = s
    0
'@ "CCS0001|CCS8003"

Run-CheckNeg "4a2_seq_eq_refused_neg" @'
let main () : int =
    let s1 = seq { yield 1 }
    let s2 = seq { yield 1 }
    if s1 = s2 then 1 else 0
'@ "CLEF4008"

Run-CheckNeg "4a2_seq_lt_refused_neg" @'
let main () : int =
    let s1 = seq { yield 1 }
    let s2 = seq { yield 2 }
    if s1 < s2 then 1 else 0
'@ "CLEF4008"

Run-CheckNeg "4a2_seq_range_zero_step_neg" @'
let main () : int =
    let s = seq { 1 .. 0 .. 8 }
    let _ = s
    0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a2_while_bang_outside_ce_neg" @'
let main () : int =
    while! false do
        ()
    0
'@ "CLEF4028"

Write-Host "=== Wave 4A.3: Seq.* Producers & Consumers (Sets 0157, 0237) ==="

Run-E2EBoth "4a3_seq_ops_infinite_shortcircuit_e2e" @'
type Pulls = { mutable Cnt: int }

let tracked (p: Pulls) : seq<int> =
    seq {
        p.Cnt <- p.Cnt + 1
        yield 10
        p.Cnt <- p.Cnt + 1
        yield 20
        p.Cnt <- p.Cnt + 1
        yield 30
    }

let main () : int =
    let p = { Cnt = 0 }
    let emptyH = Option.isNone (Seq.tryHead (Seq.empty<int>))
    let t0 = Seq.take 0 (tracked p)
    let tNeg = Seq.take (-1) (tracked p)
    let c0 = Seq.fold (fun a _ -> a + 1) 0 t0
    let cNeg = Seq.fold (fun a _ -> a + 1) 0 tNeg
    let pullsAfterZero = p.Cnt
    let shortTake = Seq.take 5 (seq { yield 1; yield 2 })
    let shortArr = Seq.toArray shortTake
    let inf1 = seq { yield 1; while true do yield 2 }
    let exOk = Seq.exists (fun x -> x > 0) inf1
    let inf2 = seq { yield (-1); while true do yield 1 }
    let faOk = not (Seq.forall (fun x -> x > 0) inf2)
    let picked = Seq.tryPick (fun x -> if x % 2 = 0 then Some (x / 2) else None) (seq { 1; 3; 8; 10 })
    let pipe =
        seq { 1 .. 5 }
        |> Seq.filter (fun x -> x % 2 = 1)
        |> Seq.map (fun x -> x * 10)
        |> Seq.collect (fun x -> seq { yield x; yield x + 1 })
        |> Seq.append (seq { yield 99 })
        |> Seq.take 4
    let pipeArr = Seq.toArray pipe
    let pipeList = Seq.toList pipe
    let mutable iterSum = 0
    Seq.iter (fun x -> iterSum <- iterSum + x) pipe
    let p2 = { Cnt = 0 }
    let _ = Seq.toArray (Seq.take 2 (tracked p2))
    let pullsAtMost2 = p2.Cnt
    if pipeArr.Length = 4 then
        Console.writeln $"{emptyH},{c0},{cNeg},{pullsAfterZero},{shortArr.Length},{exOk},{faOk},{Option.defaultValue 0 picked},{pipeArr.[0]}-{pipeArr.[3]},{List.length pipeList},{iterSum},{pullsAtMost2}"
        0
    else 1
'@ "true,0,0,0,2,true,true,4,99-30,4,150,2"

Write-Host "=== Wave 4A.4: Persistent AVL Map & Set (Sets 0205, 0237) ==="

Run-E2EBoth "4a4_map_and_set_avl_e2e" @'
let main () : int =
    let m0 : Map<int, int> = Map.empty
    let e0 = Map.isEmpty m0
    let m1 = m0 |> Map.add 20 200 |> Map.add 10 100 |> Map.add 30 300 |> Map.add 25 250
    let m2 = Map.remove 20 m1
    let m3 = Map.change 10 (fun _ -> Some 111) m2
    let m4 = Map.map (fun k v -> k + v) m3
    let m5 = Map.filter (fun _ v -> v > 150) m4
    let persistOk = Map.containsKey 20 m1 && not (Map.containsKey 20 m2)
    let foundVal = if Map.containsKey 25 m1 then Map.find 25 m1 else -1
    let tryMissing = Option.isNone (Map.tryFind 99 m1)
    let mFromArr = Map.ofArray [ (2, 20); (1, 10) ]
    let mKeys = Seq.toArray (Map.keys mFromArr)
    let mVals = Seq.toArray (Map.values mFromArr)
    let mFold = Map.fold (fun acc k v -> acc + k + v) 0 mFromArr
    let s0 : Set<int> = Set.empty
    let s1 = Set.ofArray [ 3; 1; 2; 2 ]
    let s2 = Set.union (Set.singleton 2) (Set.singleton 4)
    let sInt = Set.intersect s1 s2
    let sDiff = Set.difference s1 s2
    let subOk = Set.isSubset sInt s1 && Set.isSuperset s1 sInt
    let minV = if Set.count s1 > 0 then Set.minElement s1 else -1
    let maxV = if Set.count s1 > 0 then Set.maxElement s1 else -1
    let sArr = Set.toArray sDiff
    if mKeys.Length = 2 && mVals.Length = 2 && sArr.Length = 2 then
        Console.writeln $"{e0},{Map.count m1},{Map.count m5},{persistOk},{foundVal},{tryMissing},{mKeys.[0]}-{mVals.[1]},{mFold},{Set.isEmpty s0},{Set.count s1},{subOk},{minV},{maxV},{sArr.Length}-{sArr.[0]}"
        0
    else 1
'@ "true,4,2,true,250,true,1-20,33,true,3,true,1,3,2-1"

Run-CheckNeg "4a4_map_find_unproved_neg" @'
let f (k: int) (m: Map<int, int>) : int =
    Map.find k m
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a4_map_uncomparable_key_neg" @'
let main () : int =
    let m = Map.add (fun (x: int) -> x) 1 Map.empty
    let _ = m
    0
'@ "CLEF4008"

Run-CheckNeg "4a4_set_min_unproved_neg" @'
let f (s: Set<int>) : int =
    Set.minElement s
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Write-Host "=== Wave 4A.5: List.*, Array.*, View.* Combinators & Proof-Gated Preconditions (Sets 0208, 0216, 0237) ==="

Run-E2EBoth "4a5_list_ops_e2e" @'
let main () : int =
    let xs = List.of [ 3; 1; 4; 1; 5 ]
    let e0 = List.isEmpty List.empty<int>
    let h = if not (List.isEmpty xs) then List.head xs else 0
    let t = if not (List.isEmpty xs) then List.tail xs else Empty
    let l = if not (List.isEmpty xs) then List.last xs else 0
    let red = if not (List.isEmpty xs) then List.reduce (fun a b -> a + b) xs else 0
    let mn = if not (List.isEmpty xs) then List.min xs else 0
    let mx = if not (List.isEmpty xs) then List.max xs else 0
    let revXs = List.rev (List.of [ 1; 2; 3 ])
    let appXs = List.append (List.of [ 1; 2 ]) (List.of [ 3 ])
    let colXs = List.collect (fun x -> List.of [ x; x * 10 ]) (List.of [ 1; 2 ])
    let foldR = List.foldBack (fun x acc -> acc * 10 + x) (List.of [ 1; 2; 3 ]) 0
    let sorted = List.sort (List.of [ 3; 1; 2 ])
    let sortedH = Option.defaultValue 0 (List.tryHead sorted)
    let sortedL = Option.defaultValue 0 (List.tryLast sorted)
    let item1 = Option.defaultValue 0 (List.tryItem 1 sorted)
    let a = List.of [ 1; 2; 3 ]
    let b = List.of [ 10; 20; 30 ]
    let m2 = if List.length a = List.length b then List.map2 (fun x y -> x + y) a b else Empty
    let f2 = if List.length a = List.length b then List.fold2 (fun acc x y -> acc + x * y) 0 a b else 0
    let sSum = List.sum a
    let has4 = List.contains 4 xs
    let allPos = List.forall (fun x -> x > 0) xs
    Console.writeln $"{e0},{h},{List.length t},{l},{red},{mn},{mx},{Option.defaultValue 0 (List.tryHead revXs)},{List.length appXs},{List.length colXs},{foldR},{sortedH}-{item1}-{sortedL},{List.sum m2},{f2},{sSum},{has4},{allPos}"
    0
'@ "true,3,4,5,14,1,5,3,3,4,321,1-2-3,66,140,6,true,true"

Run-E2EBoth "4a5_concat_empty_rows" @'
let main () : int =
    let empty : int array = []
    let rows = Array.concat [ empty; [ 7; 8 ]; empty; [ 9 ] ]
    let none = Array.concat [ empty; empty ]
    let noRows : (int array) array = []
    let zero = Array.concat noRows
    if rows.Length = 3 then
        Console.writeln $"{rows.[0]},{rows.[1]},{rows.[2]},{none.Length},{zero.Length}"
        0
    else 1
'@ "7,8,9,0,0"

Run-E2EBoth "4a5_array_and_view_ops_e2e" @'
let main () : int =
    let a = [ 3; 1; 4 ]
    let b = [ 10; 20; 30 ]
    let ah = if a.Length > 0 then Array.head a else 0
    let al = if a.Length > 0 then Array.last a else 0
    let ared = if a.Length > 0 then Array.reduce (fun x y -> x + y) a else 0
    let amn = if a.Length > 0 then Array.min a else 0
    let amx = if a.Length > 0 then Array.max a else 0
    let mi = Array.mapi (fun i x -> i * 10 + x) a
    let fb = Array.foldBack (fun x acc -> acc * 10 + x) [ 1; 2; 3 ] 0
    let rv = Array.rev a
    let ap = Array.append [ 1; 2 ] [ 3 ]
    let cc = Array.concat [ [ 1; 2 ]; [ 3; 4 ] ]
    let z = if a.Length = b.Length then Array.map2 (fun x y -> x + y) a b else []
    let mutA = Array.copy [ 5; 2; 8; 1 ]
    Array.sortInPlace mutA
    let srcV = View.asReadOnly [ 7; 8; 9 ]
    let dstArr = Array.zeroCreate<int> 3
    let dstV = View.ofArray dstArr
    if srcV.Length <= dstV.Length then
        View.copyTo srcV dstV
    let vSum = View.fold (fun acc x -> acc + x) 0 (View.asReadOnly dstV)
    let vAll = View.forall (fun x -> x >= 7) (View.asReadOnly dstV)
    let vEx = View.exists (fun x -> x = 8) (View.asReadOnly dstV)
    if z.Length = 3 then
        Console.writeln $"{ah},{al},{ared},{amn},{amx},{mi.[2]},{fb},{rv.[0]},{ap.Length},{cc.Length},{z.[1]},{mutA.[0]}-{mutA.[3]},{vSum},{vAll},{vEx}"
        0
    else 1
'@ "3,4,8,1,4,24,321,4,3,4,21,1-8,24,true,true"

Run-CheckNeg "4a5_list_head_empty_neg" @'
let main () : int =
    List.head (Empty : list<int>)
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a5_list_tail_empty_neg" @'
let main () : int =
    let _ = List.tail (Empty : list<int>)
    0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a5_array_head_unproved_neg" @'
let f (a: int array) : int =
    Array.head a
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a5_array_zip_unproved_neg" @'
let f (a: int array) (b: int array) : (int * int) array =
    Array.zip a b
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a5_array_sort_readonly_neg" @'
let main () : int =
    let roArr = [ 3; 1; 2 ]
    Array.sortInPlace roArr
    0
'@ "CCS8020|CCS8022"

Run-CheckNeg "4a5_view_copyto_readonly_neg" @'
let main () : int =
    let src = View.asReadOnly [ 1; 2 ]
    let dst = View.asReadOnly [ 0; 0 ]
    View.copyTo src dst
    0
'@ "CCS8020|CCS8022"

Write-Host "=== Wave 4A.6: Adversarial Red-Team Battery ==="

Run-E2EBoth "4a6_rt_lazy_nested_and_capture_e2e" @'
type Box = { V: int }
let main () : int =
    let mutable x = 10
    let mutable evals = 0
    let l1 = lazy (evals <- evals + 1; x * 2)
    x <- 25
    let before = evals
    let v1 = Lazy.force l1
    x <- 999
    let v2 = Lazy.force l1
    let after = evals
    let nested = lazy (lazy (v1 + 7))
    let nv = Lazy.force (Lazy.force nested)
    let lrec = lazy ({ V = nv + 1 })
    let rv = (Lazy.force lrec).V
    Console.writeln $"{before},{after},{v1},{v2},{nv},{rv}"
    0
'@ "0,1,50,50,57,58"

Run-E2EBoth "4a6_rt_seq_nested_control_and_infinite_collect_e2e" @'
let main () : int =
    let sNested = seq {
        for i in [ 1; 2; 3 ] do
            if i % 2 = 1 then
                match i with
                | 1 -> yield 100
                | _ ->
                    yield! [ i * 10; i * 10 + 1 ]
            else
                let mutable j = 0
                while j < 2 do
                    yield i * 10 + j
                    j <- j + 1
    }
    let arrFromSeq = [ for x in sNested do x ]
    let sSum = Array.fold (fun a b -> a + b) 0 arrFromSeq
    let inf = seq {
        let mutable k = 1
        while true do
            yield k
            k <- k + 1
    }
    let expanded = Seq.collect (fun n -> seq { yield n; yield n * 10 }) inf
    let firstSix = Seq.toArray (Seq.take 6 expanded)
    let infSum = Array.fold (fun a b -> a + b) 0 firstSix
    let viewSrc = View.asReadOnly [ 7; 8 ]
    let fromView = Seq.toArray (seq { yield! viewSrc })
    if fromView.Length = 2 then
        Console.writeln $"{arrFromSeq.Length},{sSum},{firstSix.Length},{infSum},{fromView.[0]}-{fromView.[1]}"
        0
    else 1
'@ "5,202,6,66,7-8"

Run-E2EBoth "4a6_rt_while_bang_result_and_nested_e2e" @'
module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline Return (x: 'A) : 'A = x
    let inline Zero () : unit = ()
    let inline Combine (a: unit) (b: 'A) : 'A = b
    let inline Delay (f: inline unit -> 'A) : 'A = f ()

module ResCe : ceBuilder =
    let inline Bind (x: Result<'A, int>) (f: inline 'A -> Result<'B, int>) : Result<'B, int> =
        match x with
        | Ok v -> f v
        | Error e -> Error e
    let inline Return (x: 'A) : Result<'A, int> = Ok x
    let inline Zero () : Result<unit, int> = Ok ()
    let inline Combine (a: Result<unit, int>) (b: Result<'A, int>) : Result<'A, int> =
        match a with
        | Ok _ -> b
        | Error e -> Error e
    let inline Delay (f: inline unit -> Result<'A, int>) : Result<'A, int> = f ()

let main () : int =
    let mutable outer = 3
    let mutable tot = 0
    let nestedRes = IdCe {
        while! (outer > 0) do
            invariant (outer >= 0)
            decreases outer
            let mutable inner = outer
            while! (inner > 0) do
                invariant (inner >= 0)
                decreases inner
                do! (tot <- tot + 1)
                inner <- inner - 1
            outer <- outer - 1
        return tot
    }
    let mutable step = 0
    let condFail () : Result<bool, int> =
        if step = 2 then Error 77
        else Ok (step < 5)
    let incStep () : Result<unit, int> =
        step <- step + 1
        Ok ()
    let rErr = ResCe {
        while! condFail () do
            do! incStep ()
        return step
    }
    let errCode = match rErr with | Ok v -> v | Error e -> e
    Console.writeln $"{nestedRes},{step},{errCode}"
    0
'@ "6,2,77"

Run-E2EBoth "4a6_rt_avl_map_set_rebalance_stress_e2e" @'
let main () : int =
    let mutable m : Map<int, int> = Map.empty
    let mutable i = 1
    while i <= 25 do
        m <- Map.add i (i * 3) m
        i <- i + 1
    let mutable j = 50
    while j >= 26 do
        m <- Map.add j (j * 3) m
        j <- j - 1
    let mSnap = m
    let mutable r = 10
    while r <= 30 do
        m <- Map.remove r m
        r <- r + 2
    let cntOrig = Map.count mSnap
    let cntAfter = Map.count m
    let has10Orig = Map.containsKey 10 mSnap
    let has10After = Map.containsKey 10 m
    let mList = Map.toList m
    let mutable sorted = true
    let mutable prev = -1
    let mutable cur = mList
    while not (List.isEmpty cur) do
        let (k, _) = List.head cur
        if k <= prev then sorted <- false
        prev <- k
        cur <- List.tail cur
    let sA = Set.ofSeq (seq { 1 .. 15 })
    let sB = Set.ofSeq (seq { 10 .. 20 })
    let sU = Set.union sA sB
    let sI = Set.intersect sA sB
    let sD = Set.difference sA sB
    let sMin = if Set.count sI > 0 then Set.minElement sI else -1
    let sMax = if Set.count sI > 0 then Set.maxElement sI else -1
    Console.writeln $"{cntOrig},{cntAfter},{has10Orig},{has10After},{sorted},{Set.count sU},{Set.count sI},{Set.count sD},{sMin},{sMax}"
    0
'@ "50,39,true,false,true,20,6,9,10,15"

Run-E2EBoth "4a6_rt_sort_edge_and_constraints_e2e" @'
let cmpEq<'T when 'T : equality> (a: 'T) (b: 'T) : bool = a = b
let cmpLt<'T when 'T : comparison> (a: 'T) (b: 'T) : bool = a < b

let main () : int =
    let emptyA : int array = Array.zeroCreate 0
    Array.sortInPlace emptyA
    let oneA = Array.copy [ 42 ]
    Array.sortInPlace oneA
    let dupA = Array.copy [ 5; 1; 5; 2; 1; 3; 2; 5 ]
    Array.sortInPlace dupA
    let eqOk = cmpEq 7 7
    let ltOk = cmpLt "abc" "abd"
    Console.writeln $"{emptyA.Length},{oneA.[0]},{dupA.[0]}-{dupA.[3]}-{dupA.[7]},{eqOk},{ltOk}"
    0
'@ "0,42,1-2-5,true,true"

Run-CheckNeg "4a6_rt_measured_range_zero_step_neg" @'
measure m
let main () : int =
    let s = seq { 1<m> .. 0<m> .. 5<m> }
    let _ = Seq.tryHead s
    0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a6_rt_measured_range_missing_step_neg" @'
measure m
let main () : int =
    let s = seq { 1<m> .. 5<m> }
    let _ = Seq.tryHead s
    0
'@ "CCS8040|CLEF3049"

Run-CheckNeg "4a6_rt_while_bang_bad_decreases_neg" @'
module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline Return (x: 'A) : 'A = x
    let inline Zero () : unit = ()
    let inline Combine (a: unit) (b: 'A) : 'A = b
    let inline Delay (f: inline unit -> 'A) : 'A = f ()

let main () : int =
    let mutable n = 4
    let _ = IdCe {
        while! (n > 0) do
            decreases n
            n <- n + 1
        return n
    }
    0
'@ "CCS8487|CCS8483"

Run-CheckNeg "4a6_rt_set_max_unproved_neg" @'
let f (s: Set<int>) : int =
    Set.maxElement s
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a6_rt_when_equality_noeq_neg" @'
type NoEq : noEquality = { X: int }
let same<'T when 'T : equality> (a: 'T) (b: 'T) : bool = a = b
let main () : int =
    let _ = same { X = 1 } { X = 1 }
    0
'@ "CLEF4008"

Run-CheckNeg "4a6_rt_when_comparison_lazy_neg" @'
let smaller<'T when 'T : comparison> (a: 'T) (b: 'T) : bool = a < b
let main () : int =
    let _ = smaller (lazy 1) (lazy 2)
    0
'@ "CLEF4008"

Run-CheckNeg "4a6_rt_when_comparison_fn_neg" @'
let smaller<'T when 'T : comparison> (a: 'T) (b: 'T) : bool = a < b
let main () : int =
    let f = fun () -> 1
    let g = fun () -> 2
    let _ = smaller f g
    0
'@ "CLEF4008"

Run-CheckNeg "4a6_rt_list_zip_unproved_neg" @'
let f (a: list<int>) (b: list<int>) : list<int * int> =
    List.zip a b
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a6_rt_list_map2_unproved_neg" @'
let f (a: list<int>) (b: list<int>) : list<int> =
    List.map2 (fun x y -> x + y) a b
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a6_rt_list_fold2_unproved_neg" @'
let f (a: list<int>) (b: list<int>) : int =
    List.fold2 (fun acc x y -> acc + x + y) 0 a b
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a6_rt_array_map2_unproved_neg" @'
let f (a: int array) (b: int array) : int array =
    Array.map2 (fun x y -> x + y) a b
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a6_rt_array_iter2_unproved_neg" @'
let f (a: int array) (b: int array) : unit =
    Array.iter2 (fun _ _ -> ()) a b
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Run-CheckNeg "4a6_rt_view_copyto_len_unproved_neg" @'
let f (src: ReadOnlyView<int>) (dst: View<int>) : unit =
    View.copyTo src dst
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Write-Host "=== Wave 4A.7: Adversarial Red-Team Round 2 ==="

Run-E2EBoth "4a7_rt2_seq_measure_fold_and_take_zero_e2e" @'
measure m
measure s
type Counter = { mutable Pulls: int }

let main () : int =
    let c = { Pulls = 0 }
    let tracked = seq {
        c.Pulls <- c.Pulls + 1
        yield 10
        c.Pulls <- c.Pulls + 1
        yield 20
    }
    let t0 = Seq.toArray (Seq.take 0 tracked)
    let tNeg = Seq.toArray (Seq.take (-3) tracked)
    let pullsAfterZero = c.Pulls
    let cB = { Pulls = 0 }
    let sB = seq {
        cB.Pulls <- cB.Pulls + 1
        yield 99
    }
    let appHead = Option.defaultValue (-1) (Seq.tryHead (Seq.append (seq { yield 7 }) sB))
    let pullsB = cB.Pulls
    let dists = seq { 1<m> .. 2<m> .. 5<m> }
    let doubled = Seq.map (fun (d: int<m>) -> d * 2) dists
    let totalSec = Seq.fold (fun (acc: int<s>) (d: int<m>) -> acc + (int d) * 1<s>) 0<s> doubled
    Console.writeln $"{t0.Length},{tNeg.Length},{pullsAfterZero},{appHead},{pullsB},{int totalSec}"
    0
'@ "0,0,0,7,0,18"

Run-E2EBoth "4a7_rt2_list_in_arrcomp_and_map_change_e2e" @'
let main () : int =
    let xs = List.of [ 1; 2; 3; 4 ]
    let filtered = [ for x in xs do if x <> 2 then x * 10 ]
    let m0 = Map.ofList ((1, 10) :: (2, 20) :: Empty)
    let m1 = Map.change 3 (fun _ -> Some 30) m0
    let m2 = Map.change 2 (fun cur -> match cur with | Some v -> Some (v + 5) | None -> None) m1
    let m3 = Map.change 1 (fun _ -> None) m2
    let m4 = Map.map (fun k v -> k + v) m3
    let m5 = Map.filter (fun _ v -> v >= 30) m4
    let v2 = Option.defaultValue (-1) (Map.tryFind 2 m4)
    let v3 = Option.defaultValue (-1) (Map.tryFind 3 m5)
    Console.writeln $"{filtered.Length},{filtered.[0]}-{filtered.[2]},{Map.count m3},{Map.count m5},{v2},{v3}"
    0
'@ "3,10-40,2,1,27,33"

Run-CheckNeg "4a7_rt2_lazy_in_record_eq_neg" @'
type Wrap = { L: Lazy<int> }
let main () : int =
    let a = { L = lazy 1 }
    let b = { L = lazy 2 }
    let _ = a = b
    0
'@ "CLEF4008"

Run-CheckNeg "4a7_rt2_seq_in_record_cmp_neg" @'
type SBox = { S: seq<int> }
let main () : int =
    let a = { S = seq { 1 } }
    let b = { S = seq { 2 } }
    let _ = a < b
    0
'@ "CLEF4008"

Run-CheckNeg "4a7_rt2_seq_range_mixed_measure_neg" @'
measure m
measure s
let main () : int =
    let r = seq { 1<m> .. 1<s> .. 5<m> }
    let _ = Seq.tryHead r
    0
'@ "CCS8040|CCS0001"

Run-CheckNeg "4a7_rt2_array_reduce_unproved_neg" @'
let f (a: int array) : int =
    Array.reduce (fun x y -> x + y) a
let main () : int = 0
'@ "CCS8350|CCS8482|CCS8483"

Write-Host "=== Wave 4A.8: Adversarial Red-Team Round 3 ==="

Run-E2EBoth "4a8_rt3_seq_vacuous_and_list_sort_e2e" @'
let main () : int =
    let emptyS : seq<int> = Seq.empty
    let exEmpty = Seq.exists (fun x -> x > 0) emptyS
    let allEmpty = Seq.forall (fun x -> x > 0) emptyS
    let pickNone = Option.isNone (Seq.tryPick (fun x -> if x > 10 then Some x else None) (seq { 1 .. 5 }))
    let xs = Seq.toList (seq { 5; 2; 4; 1; 3 })
    let sorted = List.sort xs
    let byNeg = List.sortBy (fun x -> -x) xs
    let negIdx = Option.isNone (List.tryItem (-1) sorted)
    let oobIdx = Option.isNone (List.tryItem 5 sorted)
    let okIdx = Option.defaultValue (-1) (List.tryItem 2 sorted)
    let topDesc = Option.defaultValue (-1) (List.tryHead byNeg)
    Console.writeln $"{exEmpty},{allEmpty},{pickNone},{negIdx},{oobIdx},{okIdx},{topDesc}"
    0
'@ "false,true,true,true,true,3,5"

Run-E2EBoth "4a8_rt3_set_subset_and_map_dedup_e2e" @'
let main () : int =
    let e : Set<int> = Set.empty
    let s1 = Set.ofArray [ 3; 1; 2; 1; 3 ]
    let s2 = Set.ofArray [ 1; 2; 3; 4 ]
    let sub1 = Set.isSubset e s1
    let sub2 = Set.isSubset s1 s2
    let sup1 = Set.isSuperset s2 s1
    let notSup = Set.isSuperset s1 s2
    let m = Map.ofArray [ (2, 20); (1, 10); (2, 200) ]
    let ks = Seq.toArray (Map.keys m)
    let vs = Seq.toArray (Map.values m)
    if ks.Length = 2 && vs.Length = 2 then
        Console.writeln $"{Set.count s1},{sub1},{sub2},{sup1},{notSup},{ks.[0]}-{ks.[1]},{vs.[0]}-{vs.[1]}"
        0
    else 1
'@ "3,true,true,true,false,1-2,10-200"

Run-CheckNeg "4a8_rt3_list_last_empty_neg" @'
let main () : int =
    List.last (Empty : list<int>)
'@ "CCS8350|CCS8482|CCS8483"

Write-Host ""
Write-Host "Summary: passed=$passed failed=$failed"
Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
if ($failed -gt 0) { exit 1 } else { exit 0 }
