# Wave 4B Red-to-Green Acceptance & Adversarial Red-Team Suite
# Covers Sets 0175, 0214, 0222, 0231:
#   4B.1 Fractional permissions, WriteOnly split refusal (CCS8472), execution lanes (CCS8473) (Set 0175)
#   4B.2 Optional Neg<'A> & Frac<'A>, strict linearity (CCS8475), no residual escape (CCS8476),
#        tiered Frac.discharge (CCS8477), Neg.adjoint exactness (CCS8478) (Set 0214)
#   4B.3 Native memory lifecycle, hosted dynamic single-owner & recombination (CLEF7012), heap-free refusal (CLEF7027) (Set 0222)
#   4B.4 Split32Seqlock, deterministic replay capture, internal carrier confinement (CCS0039),
#        Actor.runSystem, View.sameLength5 / View.disjointAll5 (CCS8485) (Set 0231)
# @spec-test: rule.fractional.implicit-in-source@0175, rule.fractional.split-and-recombine@0175, rule.fractional.no-write-only-split@0175, rule.fractional.full-share-at-exit@0175, rule.execution-lane.parallel-constraint@0175, rule.fractional.separate-lra-query@0175
# @spec-test: rule.negative-fractional.optional-nominal@0214, rule.negative-fractional.strict-linearity@0214, rule.negative-fractional.no-residual-escape@0214, rule.fractional.tiered-discharge@0214, rule.negative.adjoint-exactness@0214
# @spec-test: rule.memory.deterministic-region-lifecycle@0222, rule.memory.hosted-dynamic-owner-drop@0222, rule.memory.no-dynamic-on-heap-free@0222, rule.memory.hosted-dynamic-ownership-recombined@0222
# @spec-test: rule.atomic.split32-seqlock@0231, rule.scheduler.deterministic-replay-capture@0231, rule.runtime.internal-carrier-confinement@0231, rule.actor.run-system-boundary@0231, rule.view.soa5-predicates-supplied@0231, rule.view.soa5-predicates-erased-only@0231

param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)

$ErrorActionPreference = "Continue"
$tmpRoot = Join-Path $env:TEMP ("clef_wave4b_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null

$passed = 0
$failed = 0

function Run-CheckPos([string]$name, [string]$code, [string[]]$extraArgs = @()) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $src --check-only --analysis --no-cache @extraArgs 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[PASS] $name (check OK)" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (check failed exit=$LASTEXITCODE):" -ForegroundColor Red
        Write-Host $out
        $script:failed++
    }
}

function Run-CheckNeg([string]$name, [string]$code, [string]$expectedPattern, [string[]]$extraArgs = @()) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $src --check-only --analysis --no-cache @extraArgs 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -and ($out -match $expectedPattern)) {
        Write-Host "[PASS] $name (rejected with $expectedPattern)" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "[FAIL] $name (expected fail+$expectedPattern, got exit=$LASTEXITCODE):" -ForegroundColor Red
        Write-Host $out
        $script:failed++
    }
}

function Run-NativeE2E([string]$name, [string]$code, [string]$expectedOut) {
    $dir = Join-Path $tmpRoot ($name + "_native")
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    $exe = Join-Path $dir "Test.exe"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))
    $compOut = & $ClefExe compile $src -o $exe --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $exe)) {
        Write-Host "[FAIL] ${name}_native (compile failed exit=$LASTEXITCODE):" -ForegroundColor Red
        Write-Host $compOut
        $script:failed++
        return
    }
    $runOut = (& $exe 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -and $runOut -eq $expectedOut) {
        Write-Host "[PASS] ${name}_native (native compile & run OK)" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "[FAIL] ${name}_native (native run exit=$LASTEXITCODE, expected='$expectedOut', got='$runOut')" -ForegroundColor Red
        $script:failed++
    }
}

function Run-JsirE2E([string]$name, [string]$code, [string]$expectedOut) {
    $dir = Join-Path $tmpRoot ($name + "_jsir")
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    $mjs = Join-Path $dir "Test.mjs"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))
    $compOut = & $ClefExe compile $src --target jsir -o $mjs --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $mjs)) {
        Write-Host "[FAIL] ${name}_jsir (JSIR compile failed exit=$LASTEXITCODE):" -ForegroundColor Red
        Write-Host $compOut
        $script:failed++
        return
    }
    $runOut = (& node $mjs 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -eq 0 -and $runOut -eq $expectedOut) {
        Write-Host "[PASS] ${name}_jsir (JSIR compile & run OK)" -ForegroundColor Green
        $script:passed++
    } else {
        Write-Host "[FAIL] ${name}_jsir (JSIR run exit=$LASTEXITCODE, expected='$expectedOut', got='$runOut')" -ForegroundColor Red
        $script:failed++
    }
}

function Run-E2EBoth([string]$name, [string]$code, [string]$expectedOut) {
    Run-NativeE2E $name $code $expectedOut
    Run-JsirE2E $name $code $expectedOut
}

Write-Host "=== Wave 4B.1: Fractional Permissions & Execution Lanes (Set 0175) ==="

Run-E2EBoth "4b1_and_bang_implicit_split_recombine_e2e" @'
type Buf =
    { mutable Data: int array; mutable Header: int; mutable Closed: bool }
    member this.Dispose () : unit =
        this.Closed <- true

module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline BindReturn (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline MergeSources (a: 'A) (b: 'B) : 'A * 'B = (a, b)
    let inline Return (x: 'A) : 'A = x
    let inline Zero () : unit = ()
    let inline Combine (a: unit) (b: 'A) : 'A = b
    let inline Using (r: Buf) (f: inline Buf -> 'A) : 'A =
        let res = f r
        r.Dispose ()
        res

let summarize (b: Buf) : int = b.Data.[0] + b.Data.[1]
let checksum (b: Buf) : int = b.Data.[0] * 3 + b.Data.[1] * 5
let writeHeader (b: Buf) (h: int) : unit = b.Header <- h

let main () : int =
    let b = { Data = Array.copy [ 4; 6 ]; Header = 0; Closed = false }
    let r = IdCe {
        use buf = b
        let! s = summarize buf
        and! c = checksum buf
        writeHeader buf (s + c)
        return s + c
    }
    Console.writeln $"{r},{b.Header},{b.Closed}"
    0
'@ "52,52,true"

Run-CheckNeg "4b1_and_bang_mutate_conflict_neg" @'
module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline BindReturn (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline MergeSources (a: 'A) (b: 'B) : 'A * 'B = (a, b)
    let inline Return (x: 'A) : 'A = x

let main () : int =
    let mutable x = 10
    let _ = IdCe {
        let! a = (x <- 20; 1)
        and! b = x + 1
        return a + b
    }
    0
'@ "CCS8470|CLEF4011"

Run-CheckNeg "4b1_and_bang_writeonly_split_neg" @'
module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline BindReturn (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline MergeSources (a: 'A) (b: 'B) : 'A * 'B = (a, b)
    let inline Return (x: 'A) : 'A = x

let writeAt (dst: WriteOnlyView<int>) (idx: int) (v: int) : int =
    require (0 <= idx && idx < dst.Length)
    dst.[idx] <- v
    v

let f (dst: WriteOnlyView<int>) : int =
    require (dst.Length >= 2)
    IdCe {
        let! a = writeAt dst 0 1
        and! b = writeAt dst 1 2
        return a + b
    }

let main () : int = 0
'@ "CCS8472|CLEF7013"

Run-CheckNeg "4b1_parallel_lane_sequential_anchor_neg" @'
let main () : int =
    let mutable acc = 0
    Parallel.forRange 0 4 (fun i ->
        let mutable k = i
        while k > 0 do
            acc <- acc + 1
            k <- k - 1)
    acc
'@ "CCS8473|CLEF7014"

Run-E2EBoth "4b1_parallel_lane_pure_e2e" @'
let main () : int =
    let out = Array.zeroCreate 4
    let dst = View.ofArray out
    Parallel.fillRange 0 4 dst (fun i -> (i + 1) * 10)
    Console.writeln $"{out.[0]},{out.[1]},{out.[2]},{out.[3]}"
    0
'@ "10,20,30,40"

Write-Host "=== Wave 4B.2: Optional Neg<'A> & Frac<'A> (Set 0214) ==="

Run-E2EBoth "4b2_neg_and_frac_valid_e2e" @'
let inc (x: int) : int = x + 1

let checkTier1 (a: int) (b: int) : int =
    let (v, debt) = Frac.alloc a
    match Frac.discharge b debt with
    | Ok () -> v
    | Error debt2 ->
        match Frac.discharge v debt2 with
        | Ok () -> -1
        | Error debt3 ->
            let _ = Frac.discharge v debt3
            -2

let main () : int =
    let (v0, n0) = Neg.eta<int> ()
    Neg.eps v0 n0
    let (v1, n1) = Neg.eta<int> ()
    let adj = Neg.adjoint inc
    let n1Mapped = adj n1
    Neg.eps (inc v1) n1Mapped
    let (x, debt) = Frac.alloc 42
    let r0 = Frac.discharge 42 debt
    let ok0 =
        match r0 with
        | Ok () -> x
        | Error debtR ->
            let _ = Frac.discharge x debtR
            -1
    let rEq = checkTier1 15 15
    let rNeq = checkTier1 15 99
    Console.writeln $"{ok0},{rEq},{rNeq}"
    0
'@ "42,15,-1"

Run-CheckNeg "4b2_frac_drop_mult0_neg" @'
let f () : int =
    let (x, debt) = Frac.alloc 42
    x
let main () : int = f ()
'@ "CCS8475|CLEF7016"

Run-CheckNeg "4b2_neg_dup_mult2_neg" @'
let f () : unit =
    let (x, n) = Neg.eta<int> ()
    let p = (n, n)
    let _ = p
    ()
let main () : int = 0
'@ "CCS8475|CLEF7016"

Run-CheckNeg "4b2_neg_residual_escape_main_neg" @'
let main () : Neg<int> =
    let (_x, n) = Neg.eta<int> ()
    n
'@ "CCS8476|CLEF7017"

Run-CheckNeg "4b2_frac_discharge_unsat_neg" @'
let main () : int =
    let (_x, debt) = Frac.alloc 42
    let _ = Frac.discharge 99 debt
    0
'@ "CCS8477|CLEF7018"

Run-CheckNeg "4b2_neg_adjoint_lossy_float_neg" @'
let main () : int =
    let (x, n) = Neg.eta<float> ()
    let adj = Neg.adjoint (fun (v: float) -> v * 0.1)
    let n2 = adj n
    Neg.eps (x * 0.1) n2
    0
'@ "CCS8478|CLEF7019"

Write-Host "=== Wave 4B.3: Native Memory Lifecycle & Hosted Dynamic Ownership (Set 0222) ==="

Run-E2EBoth "4b3_hosted_dynamic_single_owner_closure_e2e" @'
let makeCounter (start: int) : unit -> int =
    let mutable n = start
    fun () ->
        n <- n + 1
        n

let main () : int =
    let c = makeCounter 10
    let a = c ()
    let b = c ()
    let d = c ()
    Console.writeln $"{a},{b},{d}"
    0
'@ "11,12,13"

Run-CheckNeg "4b3_mcu_heap_free_dynamic_refused_neg" @'
let makeCounter (start: int) : unit -> int =
    let mutable n = start
    fun () ->
        n <- n + 1
        n

let main () : int =
    let c = makeCounter 0
    c ()
'@ "CLEF7027|CCS8380|EscapesLifetime" @("--target", "mcu")

Run-CheckNeg "4b3_hosted_use_escape_leak_neg" @'
type Handle =
    { mutable Fd: int }
    member this.Dispose () : unit =
        this.Fd <- -1

let leakHandle () : unit -> int =
    use h = { Fd = 7 }
    fun () -> h.Fd

let main () : int =
    let f = leakHandle ()
    f ()
'@ "CLEF4016|CCS8471|CLEF7012"

Run-CheckNeg "4b3_hosted_frac_unrecombined_neg" @'
module Frac =
    let split (x: int) : int * int = (x, x)
    let join (a: int) (b: int) : int = a + b

let badUnrecombined (x: int) : int =
    let (s0, s1) = Frac.split x
    s0

let main () : int = badUnrecombined 10
'@ "CCS8471|CLEF7012"

Write-Host "=== Wave 4B.4: Split32Seqlock, Replay Capture, Confinement, Actor.runSystem & View SoA-5 (Set 0231) ==="

Run-E2EBoth "4b4_split32_seqlock_and_replay_e2e" @'
let main () : int =
    let slot = Split32Seqlock.create ()
    Split32Seqlock.write slot 100 200
    let r1 = Split32Seqlock.tryRead slot
    let s1 = match r1 with | Some (lo, hi) -> lo + hi | None -> -1
    let tornOdd = Option.isNone (Split32Seqlock.verifySample 3 100 200 3)
    let tornMismatch = Option.isNone (Split32Seqlock.verifySample 2 100 200 4)
    let cleanSample = Option.isSome (Split32Seqlock.verifySample 4 100 200 4)
    let log = ReplayCapture.create 8
    ReplayCapture.record log ReplayEventKind.Admission 1 10
    ReplayCapture.record log ReplayEventKind.Dispatch 2 20
    ReplayCapture.record log ReplayEventKind.ReplyResolution 3 30
    let ev1 = ReplayCapture.replayNext log
    let ev2 = ReplayCapture.replayNext log
    let ev3 = ReplayCapture.replayNext log
    let replaySum =
        (match ev1 with | Some (_, _, p) -> p | None -> -1)
        + (match ev2 with | Some (_, _, p) -> p | None -> -1)
        + (match ev3 with | Some (_, _, p) -> p | None -> -1)
    let sysOut = Actor.runSystem 16 (fun () -> s1 + replaySum)
    Console.writeln $"{s1},{tornOdd},{tornMismatch},{cleanSample},{replaySum},{sysOut}"
    0
'@ "300,true,true,true,60,360"

Run-E2EBoth "4b4_view_soa5_invariant_e2e" @'
type Table5 : structOfArrays =
    { C1: ReadOnlyView<int>
      C2: ReadOnlyView<int>
      C3: ReadOnlyView<int>
      C4: ReadOnlyView<int>
      C5: ReadOnlyView<int> }
    invariant (View.sameLength5 C1 C2 C3 C4 C5 && View.disjointAll5 C1 C2 C3 C4 C5)

let sumRow0 (t: Table5) : int =
    require (t.C1.Length > 0)
    t.C1.[0] + t.C2.[0] + t.C3.[0] + t.C4.[0] + t.C5.[0]

let main () : int =
    let a1 = [ 1; 2 ]
    let a2 = [ 10; 20 ]
    let a3 = [ 100; 200 ]
    let a4 = [ 1000; 2000 ]
    let a5 = [ 10000; 20000 ]
    let t = { C1 = View.asReadOnly a1; C2 = View.asReadOnly a2; C3 = View.asReadOnly a3; C4 = View.asReadOnly a4; C5 = View.asReadOnly a5 }
    Console.writeln $"{sumRow0 t}"
    0
'@ "11111"

Run-CheckNeg "4b4_view_sameLength5_runtime_neg" @'
let main () : int =
    let a = View.asReadOnly [ 1 ]
    let b = View.sameLength5 a a a a a
    if b then 1 else 0
'@ "CCS8485|CLEF5001"

Run-CheckNeg "4b4_view_disjointAll5_runtime_neg" @'
let main () : int =
    let a = View.asReadOnly [ 1 ]
    let b = View.disjointAll5 a a a a a
    if b then 1 else 0
'@ "CCS8485|CLEF5001"

Run-CheckNeg "4b4_confinement_actor_runtime_neg" @'
open Clef.Core.ActorRuntime
let main () : int = 0
'@ "CCS0039"

Run-CheckNeg "4b4_confinement_dcont_runtime_neg" @'
let main () : int =
    let _ = DContRuntime.step 0
    0
'@ "CCS0039"

Run-CheckNeg "4b4_confinement_incremental_runtime_neg" @'
open IncrementalRuntime
let main () : int = 0
'@ "CCS0039"

Write-Host "=== Wave 4B.5: Adversarial Red-Team Round 1 ==="

Run-CheckNeg "4b5_rt_neg_no_implicit_subtyping_neg" @'
let takeInt (x: int) : int = x + 1
let main () : int =
    let (x, n) = Neg.eta<int> ()
    let r = takeInt n
    Neg.eps x n
    r
'@ "CCS0001|TypeMismatch"

Run-CheckNeg "4b5_rt_frac_no_implicit_subtyping_neg" @'
let takeInt (x: int) : int = x + 1
let main () : int =
    let (x, debt) = Frac.alloc 10
    let r = takeInt debt
    let _ = Frac.discharge x debt
    r
'@ "CCS0001|TypeMismatch"

Run-CheckNeg "4b5_rt_neg_eq_refused_neg" @'
let main () : int =
    let (x1, n1) = Neg.eta<int> ()
    let (x2, n2) = Neg.eta<int> ()
    let same = n1 = n2
    Neg.eps x1 n1
    Neg.eps x2 n2
    if same then 1 else 0
'@ "CLEF4008"

Run-CheckNeg "4b5_rt_frac_discharge_const_arith_unsat_neg" @'
let main () : int =
    let (_x, debt) = Frac.alloc (10 + 5)
    let _ = Frac.discharge (3 * 4) debt
    0
'@ "CCS8477|CLEF7018"

Run-CheckNeg "4b5_rt_frac_residual_in_tuple_main_neg" @'
let main () : int * Frac<int> =
    Frac.alloc 7
'@ "CCS8476|CLEF7017"

Run-CheckNeg "4b5_rt_neg_adjoint_named_float_fn_neg" @'
let scale (x: float) : float = x * 0.5
let main () : int =
    let (x, n) = Neg.eta<float> ()
    let adj = Neg.adjoint scale
    let n2 = adj n
    Neg.eps (scale x) n2
    0
'@ "CCS8478|CLEF7019"

Run-CheckNeg "4b5_rt_neg_adjoint_double_consume_neg" @'
let inc (x: int) : int = x + 1
let main () : int =
    let (x, n) = Neg.eta<int> ()
    let adj = Neg.adjoint inc
    let n2 = adj n
    let n3 = adj n
    Neg.eps (inc x) n2
    Neg.eps (inc x) n3
    0
'@ "CCS8475|CLEF7016"

Run-CheckNeg "4b5_rt_parallel_outer_mut_write_neg" @'
let main () : int =
    let mutable outer = 0
    let out = Array.zeroCreate 4
    let dst = View.ofArray out
    Parallel.fillRange 0 4 dst (fun i -> outer <- outer + 1; i)
    outer
'@ "CCS8473|CLEF7014"

Run-CheckNeg "4b5_rt_parallel_field_write_neg" @'
type Box = { mutable V: int }
let main () : int =
    let b = { V = 0 }
    Parallel.forRange 0 4 (fun i -> b.V <- i)
    b.V
'@ "CCS8473|CLEF7014"

Run-CheckPos "4b5_rt_writeonly_disjoint_slice_pos" @'
module IdCe : ceBuilder =
    let inline Bind (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline BindReturn (x: 'A) (f: inline 'A -> 'B) : 'B = f x
    let inline MergeSources (a: 'A) (b: 'B) : 'A * 'B = (a, b)
    let inline Return (x: 'A) : 'A = x

let writeFirst (dst: WriteOnlyView<int>) (v: int) : int =
    require (dst.Length >= 1)
    dst.[0] <- v
    v

let f (dst: WriteOnlyView<int>) : int =
    require (dst.Length >= 2)
    IdCe {
        let! a = writeFirst (View.slice 0 0 dst) 10
        and! b = writeFirst (View.slice 1 1 dst) 20
        return a + b
    }

let main () : int = 0
'@

Run-CheckNeg "4b5_rt_actor_run_system_zero_actors_neg" @'
let main () : int =
    Actor.runSystem 0 (fun () -> 1)
'@ "CCS8482|CCS8483|CCS8350"

Run-E2EBoth "4b5_rt_replay_reset_and_seqlock_multi_e2e" @'
let main () : int =
    let slot = Split32Seqlock.create ()
    let mutable i = 1
    while i <= 5 do
        Split32Seqlock.write slot (i * 10) (i * 100)
        i <- i + 1
    let latest = match Split32Seqlock.tryRead slot with | Some (lo, hi) -> lo + hi | None -> -1
    let log = ReplayCapture.create 2
    ReplayCapture.record log ReplayEventKind.IncarnationFate 1 7
    ReplayCapture.record log ReplayEventKind.ExternalInput 2 11
    ReplayCapture.record log ReplayEventKind.RestartIntensity 3 999
    let cnt = ReplayCapture.count log
    let pass1 =
        (match ReplayCapture.replayNext log with | Some (_, _, p) -> p | None -> -1)
        + (match ReplayCapture.replayNext log with | Some (_, _, p) -> p | None -> -1)
    let eof1 = Option.isNone (ReplayCapture.replayNext log)
    ReplayCapture.resetCursor log
    let pass2 =
        (match ReplayCapture.replayNext log with | Some (_, _, p) -> p | None -> -1)
        + (match ReplayCapture.replayNext log with | Some (_, _, p) -> p | None -> -1)
    let (seedVal, nSeed) = Neg.etaWith "ok"
    Neg.eps seedVal nSeed
    Console.writeln $"{latest},{slot.Seq},{cnt},{pass1},{pass2},{eof1},{seedVal}"
    0
'@ "550,10,2,18,18,true,ok"

Run-CheckNeg "4b5_rt_confinement_dcont_open_neg" @'
open Clef.Core.DContRuntime
let main () : int = 0
'@ "CCS0039"

Write-Host "=== Wave 4B.6: Adversarial Red-Team Round 2 ==="

Run-CheckNeg "4b6_rt2_neg_unbalanced_if_branch_neg" @'
let f (flag: bool) : int =
    let (x, n) = Neg.eta<int> ()
    if flag then
        Neg.eps x n
        1
    else
        0
let main () : int = f true
'@ "CCS8475|CLEF7016"

Run-CheckNeg "4b6_rt2_frac_discharge_in_loop_neg" @'
let main () : int =
    let (x, debt) = Frac.alloc 7
    let mutable i = 0
    while i < 2 do
        let _ = Frac.discharge x debt
        i <- i + 1
    0
'@ "CCS8475|CLEF7016"

Run-CheckNeg "4b6_rt2_neg_eps_in_loop_neg" @'
let main () : int =
    let (x, n) = Neg.eta<int> ()
    let mutable i = 0
    while i < 2 do
        Neg.eps x n
        i <- i + 1
    0
'@ "CCS8475|CLEF7016"

Run-CheckNeg "4b6_rt2_writeonly_slice_cannot_widen_to_ro_neg" @'
let readFirst (src: ReadOnlyView<int>) : int =
    require (src.Length >= 1)
    src.[0]

let f (dst: WriteOnlyView<int>) : int =
    require (dst.Length >= 2)
    readFirst (View.slice 0 0 dst)

let main () : int = 0
'@ "CCS8022|CCS8021|CCS0001"

Run-CheckNeg "4b6_rt2_neg_adjoint_float_add_neg" @'
let main () : int =
    let (x, n) = Neg.eta<float> ()
    let adj = Neg.adjoint (fun (a: float) -> a + 1.0)
    let n2 = adj n
    Neg.eps (x + 1.0) n2
    0
'@ "CCS8478|CLEF7019"

Run-CheckNeg "4b6_rt2_parallel_fillrange_loop_anchor_neg" @'
let main () : int =
    let out = Array.zeroCreate 4
    let dst = View.ofArray out
    Parallel.fillRange 0 4 dst (fun i ->
        let mutable k = 0
        while k < i do k <- k + 1
        k)
    out.[3]
'@ "CCS8473|CLEF7014"

Run-E2EBoth "4b6_rt2_seqlock_odd_reject_and_actor_e2e" @'
let main () : int =
    let slot = Split32Seqlock.create ()
    Split32Seqlock.write slot 11 22
    let ok1 = match Split32Seqlock.tryRead slot with | Some (a, b) -> a + b | None -> -1
    // Simulate mid-write odd sequence number
    Atomic.Release.store &slot.Seq 3
    let bad = match Split32Seqlock.tryRead slot with | Some _ -> 1 | None -> 0
    // Complete write with even sequence number
    Split32Seqlock.write slot 33 44
    let ok2 = match Split32Seqlock.tryRead slot with | Some (a, b) -> a + b | None -> -1
    let sys = Actor.runSystem 3 (fun () -> ok1 + ok2)
    Console.writeln $"{ok1},{bad},{ok2},{sys}"
    0
'@ "33,0,77,110"

Run-CheckPos "4b6_rt2_view_slice_inline_disjoint_pos" @'
let writeBoth (dst: WriteOnlyView<int>) : unit =
    require (dst.Length >= 4)
    let a = View.slice 0 1 dst
    let b = View.slice 2 3 dst
    prove (View.disjoint a b)
    prove (a.Length = 2 && b.Length = 2)
    a.[0] <- 1
    b.[0] <- 2
let main () : int = 0
'@

Run-E2EBoth "4b6_rt2_combined_4a_4b_measure_seq_e2e" @'
measure m
let main () : int =
    let (x, n) = Neg.eta<int> ()
    Neg.eps x n
    let dists = seq { 1<m> .. 2<m> .. 5<m> }
    let tNeg = Seq.toArray dists
    Console.writeln $"{tNeg.Length},{x}"
    0
'@ "3,0"

Write-Host ""
Write-Host "Summary: passed=$passed failed=$failed"
Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
if ($failed -gt 0) { exit 1 } else { exit 0 }
