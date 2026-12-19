<#
.SYNOPSIS
    Wave 4D Red-to-Green & Adversarial Red-Team Acceptance Suite
    Covers Clef specification spine sets:
      - 0149: Incremental<'T> (demand-driven, height-ordered, cutoff, equality required, no compare)
      - 0179: Observable<'T> & Subscription (no equality required, unbounded push, deterministic unsub, no compare)
      - 0188: Reactive module (Signal, Memo, Effect, Batch, Store, dynamic read tracking, scoped cleanup, target parity)
      - 0230: Incremental prelude combinators, [<IncrementalCutoff>] retirement, Phase B Deterministic Reactors (CCS8379)
      - 0173: Actors, Ariel scheduler contract, synchronous RPC wait classification (CLEF7009, CLEF7010 warning)
      - 0203: Control-plane observability ring (overwrite-oldest, zero fabric traffic, unprivileged drain, LastWordsRegion)
      - 0227: Prospero supervision, Olivier lifecycle, dual handles, two-stage quiescence, PlatformAsync (CCS8370-CCS8375)
      - 0228: DCont prelude & VCs (CCS8364-CCS8367), Actor RPC & linear ReplyToken (CCS8368-CCS8369)
      - 0229: Dynamic Actor.spawn/spawnState, Actor.armTimer, count-bounded star-free Pat protocols (CCS8376-CCS8378)
      - 0215: Freestanding durability coeffect, Modular Blob Storage (MBS), Namespace Storage (NSS) (CLEF7011)
#>
param(
    [string]$ClefExe = "C:\Users\shaya\AppData\Local\Clef\bin\clef.exe"
)

$ErrorActionPreference = "Continue"
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("clef_wave4d_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
$passed = 0
$failed = 0

function Run-E2EBoth([string]$name, [string]$code, [string]$expectedOut) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))

    # Native
    $exe = Join-Path $dir "Test.exe"
    $out = & $ClefExe compile $src -o $exe --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] ${name}_native (compile failed exit=$LASTEXITCODE):`n$out" -ForegroundColor Red
        $script:failed++
    } else {
        $run = (& $exe 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -ne 0 -or $run -ne $expectedOut) {
            Write-Host "[FAIL] ${name}_native (expected '$expectedOut', got '$run', exit=$LASTEXITCODE)" -ForegroundColor Red
            $script:failed++
        } else {
            Write-Host "[PASS] ${name}_native (native compile & run OK)" -ForegroundColor Green
            $script:passed++
        }
    }

    # JSIR
    $mjs = Join-Path $dir "Test.mjs"
    $outJ = & $ClefExe compile $src --target jsir -o $mjs --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] ${name}_jsir (JSIR compile failed exit=$LASTEXITCODE):`n$outJ" -ForegroundColor Red
        $script:failed++
    } else {
        $runJ = (& node $mjs 2>&1 | Out-String).Trim()
        if ($LASTEXITCODE -ne 0 -or $runJ -ne $expectedOut) {
            Write-Host "[FAIL] ${name}_jsir (expected '$expectedOut', got '$runJ', exit=$LASTEXITCODE)" -ForegroundColor Red
            $script:failed++
        } else {
            Write-Host "[PASS] ${name}_jsir (JSIR compile & run OK)" -ForegroundColor Green
            $script:passed++
        }
    }
}

function Run-CheckPos([string]$name, [string]$code, [string]$expectPattern = "") {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $src --check-only --analysis --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] $name (check failed exit=$LASTEXITCODE):`n$out" -ForegroundColor Red
        $script:failed++
    } elseif ($expectPattern -ne "" -and $out -notmatch ("(error|warning)\[(" + $expectPattern + ")\]")) {
        Write-Host "[FAIL] $name (missing expected witness '$expectPattern'):`n$out" -ForegroundColor Red
        $script:failed++
    } else {
        Write-Host "[PASS] $name (check OK$(if ($expectPattern -ne '') { ' + ' + $expectPattern }))" -ForegroundColor Green
        $script:passed++
    }
}

function Run-CheckNeg([string]$name, [string]$code, [string]$expectCode) {
    $dir = Join-Path $tmpRoot $name
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $src = Join-Path $dir "Test.clef"
    [System.IO.File]::WriteAllText($src, $code, [System.Text.UTF8Encoding]::new($false))
    $out = & $ClefExe compile $src --check-only --analysis --no-cache 2>&1 | Out-String
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[FAIL] $name (expected error matching $expectCode, but succeeded)" -ForegroundColor Red
        $script:failed++
    } elseif ($out -notmatch ("error\[(" + $expectCode + ")\]")) {
        Write-Host "[FAIL] $name (wrong error; expected 'error[$expectCode]', got):`n$out" -ForegroundColor Red
        $script:failed++
    } else {
        Write-Host "[PASS] $name (rejected with error[$expectCode])" -ForegroundColor Green
        $script:passed++
    }
}

Write-Host "=== Wave 4D.1: Incremental, Observable, Reactive & Phase B Reactors (Sets 0149, 0179, 0188, 0230) ==="

Run-E2EBoth "4d1_incremental_demand_cutoff_and_order_e2e" @'
let main () : int =
    // Flagship Set 0149 diamond cutoff: A = X % 2, B = Y, C = A + B
    // Changing X 0->2 hits cutoff at A without skipping C update from Y 0->1.
    let g = Incremental.createGraph 16
    let x = Incremental.var g 0
    let y = Incremental.var g 0
    let a = Incremental.map g x (fun v -> v % 2)
    let b = Incremental.map g y (fun v -> v)
    let c = Incremental.zipWith g a b (fun av bv -> av + bv)
    let unobs = Incremental.map g x (fun v -> v * 10)
    Incremental.observe g c
    Incremental.stabilize g
    let c0 = Incremental.read g c
    let u0 = Incremental.recomputeCount g unobs
    Incremental.set g x 2
    Incremental.set g y 1
    Incremental.stabilize g
    let c1 = Incremental.read g c
    let u1 = Incremental.recomputeCount g unobs
    // Custom cutoff via map1 (changes <= 1 cut off)
    let d = Incremental.map1 g (fun o n -> abs (n - o) <= 1) x (fun v -> v)
    Incremental.observe g d
    Incremental.stabilize g
    let d0 = Incremental.read g d
    Incremental.set g x 3
    Incremental.stabilize g
    let d1 = Incremental.read g d
    Incremental.set g x 10
    Incremental.stabilize g
    let d2 = Incremental.read g d
    let r = Incremental.returnVal g 42
    let rVal = Incremental.read g r
    Incremental.unobserve g d
    Console.writeln $"{c0},{c1},{u0},{u1},{d0},{d1},{d2},{rVal}"
    0
'@ "0,1,0,0,2,2,10,42"

Run-CheckNeg "4d1_incremental_non_eq_type_refused_neg" @'
let bad (x: Incremental<int -> int>) : int = 0
let main () : int = 0
'@ "CLEF4008|NotComparable"

Run-CheckNeg "4d1_incremental_compare_refused_neg" @'
let main () : int =
    let g = Incremental.createGraph 8
    let a = Incremental.var g 1
    let b = Incremental.var g 1
    if a = b then 1 else 0
'@ "CLEF4008|NotComparable"

Run-CheckNeg "4d1_incremental_cutoff_attr_retired_neg" @'
[<IncrementalCutoff>]
let myCutoff (a: int) (b: int) : bool = a = b
let main () : int = 0
'@ "CCS0040|RemovedAttr"

Run-E2EBoth "4d1_observable_push_no_eq_and_unsub_e2e" @'
let main () : int =
    // Observable<int -> int> is accepted (no 'T : equality required, Set 0179)
    let fnObs : Observable<int -> int> = Observable.create ()
    let _fnCount = Observable.activeCount fnObs

    let obs : Observable<int> = Observable.create ()
    let log = mutable [ 0; 0; 0; 0; 0; 0 ]
    let mutable idx = 0
    let s1 = Observable.subscribe (fun x ->
        if idx < log.Length then log.[idx] <- x * 10; idx <- idx + 1) obs
    let s2 = Observable.subscribe (fun x ->
        if idx < log.Length then log.[idx] <- x; idx <- idx + 1) obs
    // Unbounded delivery in subscription order with NO implicit duplicate cutoff
    Observable.emit obs 3
    Observable.emit obs 3
    // Deterministic unsubscribe
    Observable.unsubscribe obs s1
    Observable.emit obs 7
    let activeAfter = Observable.activeCount obs
    Observable.unsubscribe obs s2
    Console.writeln $"{idx},{log.[0]},{log.[1]},{log.[2]},{log.[3]},{log.[4]},{activeAfter}"
    0
'@ "5,30,3,30,3,7,1"

Run-CheckNeg "4d1_observable_compare_refused_neg" @'
let main () : int =
    let a : Observable<int> = Observable.create ()
    let b : Observable<int> = Observable.create ()
    if a = b then 1 else 0
'@ "CLEF4008|NotComparable"

Run-E2EBoth "4d1_reactive_signals_batch_dynamic_store_e2e" @'
let main () : int =
    let rt = Reactive.createRuntime 32
    let count = Reactive.Signal.create rt 0
    let doubled = Reactive.Memo.create rt (fun () -> Reactive.Signal.get rt count * 2)
    let mutable effRuns = 0
    let mutable lastSeen = -1
    let eff = Reactive.Effect.create rt (fun () ->
        effRuns <- effRuns + 1
        lastSeen <- Reactive.Memo.get rt doubled)
    // Lazy-by-default: effect has not run until activated
    let beforeAct = effRuns
    Reactive.Effect.activate rt eff
    let afterAct = effRuns
    // Batch coalesces multiple writes into one effect flush while inner memo reads observe intermediate writes
    let mutable midBatch = 0
    Reactive.Batch.run rt (fun () ->
        Reactive.Signal.set rt count 1
        midBatch <- Reactive.Memo.get rt doubled
        Reactive.Signal.set rt count 2)
    let afterBatchRuns = effRuns
    let afterBatchVal = lastSeen
    // Equality cutoff: setting count to 2 again does not re-run effect
    Reactive.Signal.set rt count 2
    let afterCutoffRuns = effRuns
    // Scoped cleanup via createWithCleanup + detach
    let mutable cleaned = 0
    let eff2 = Reactive.Effect.createWithCleanup rt (fun () -> ignore (Reactive.Signal.get rt count)) (fun () -> cleaned <- cleaned + 1)
    Reactive.Effect.activate rt eff2
    Reactive.Effect.detach rt eff2
    // Reactive.Store per-field isolation
    let store = Reactive.Store.create2 rt 10 20
    let mutable f0Reads = 0
    let f0Eff = Reactive.Effect.create rt (fun () ->
        ignore (Reactive.Store.getField rt store 0)
        f0Reads <- f0Reads + 1)
    Reactive.Effect.activate rt f0Eff
    Reactive.Store.setField rt store 1 99
    let f0AfterOtherField = f0Reads
    Reactive.Store.setField rt store 0 55
    let f0AfterOwnField = f0Reads
    Console.writeln $"{beforeAct},{afterAct},{midBatch},{afterBatchRuns},{afterBatchVal},{afterCutoffRuns},{cleaned},{f0AfterOtherField},{f0AfterOwnField}"
    0
'@ "0,1,2,2,4,2,1,1,2"

Run-E2EBoth "4d1_reactor_levelized_soa_and_assoc_join_e2e" @'
signature SumJoin =
    val combine : int -> int -> int
    prove assoc : forall (a: int) (b: int) (c: int).
        combine a (combine b c) = combine (combine a b) c
end

let addCombine (a: int) (b: int) : int = a + b

let main () : int =
    let rg = Reactor.create 8 4
    let n0 = Reactor.addSource rg 10
    let n1 = Reactor.addSource rg 20
    let n2 = Reactor.addJoin rg n0 n1 true addCombine
    let levels = Reactor.levelize rg
    Reactor.observe rg n2
    let res = Reactor.stepTag rg n2
    let resVal = match res with | Some v -> v | None -> -1
    let joined = Reactor.parallelJoin true addCombine 10 20
    Console.writeln $"{levels},{resVal},{joined}"
    0
'@ "2,30,30"

Run-CheckNeg "4d1_reactor_unproved_join_ccs8379_neg" @'
let subCombine (a: int) (b: int) : int = a - b
let main () : int =
    let _r = Reactor.parallelJoin false subCombine 10 3
    0
'@ "CCS8379|CLEF4062"

Write-Host "=== Wave 4D.2: Actors, Ariel Scheduler, RPC Wait Classification & Observability Ring (Sets 0173, 0203) ==="

Run-E2EBoth "4d2_actor_rpc_and_observability_ring_e2e" @'
let main () : int =
    // Acyclic static RPC & priority/supervised/owned variants
    let svc : ActorRef<int> = Actor.makeRef 1 0 1 false
    let r1 = Actor.postAndReply svc 21 (fun x -> x * 2)
    let r2 = Actor.postAndReplyWithPriority 2 svc 5 (fun x -> x + 10)
    let r3 = Actor.postAndReplySupervised 5000 svc 7 (fun x -> x * 3)
    let r4 = Actor.tryPostAndReplyOwned svc 9 false (fun x -> x + 1)
    let v1 = match r1 with | Ok v -> v | Error _ -> -1
    let v2 = match r2 with | Ok v -> v | Error _ -> -1
    let v3 = match r3 with | Ok v -> v | Error _ -> -1
    let v4 = match r4 with | Ok v -> v | Error _ -> -1

    // Wait-free overwrite-oldest ControlPlaneRecord ring (Set 0203)
    let ring = ControlPlaneRecord.create 4
    let mutable k = 0
    while k < 10 do
        ControlPlaneRecord.record ring ControlEventKind.EvtAdmissionRefused k (100 + k)
        k <- k + 1
    let rLen = ControlPlaneRecord.len ring
    let oldestPayload = ControlPlaneRecord.readOldestPayload ring
    let refusals = ControlPlaneRecord.admissionRefusals ring
    // Unprivileged demand-driven drain: 0 steps when no consumer registered
    let drainNoConsumer = ControlPlaneRecord.drainStep ring false
    let drainWithConsumer = ControlPlaneRecord.drainStep ring true
    // Freestanding LastWordsRegion preserved across reset
    let lw = LastWordsRegion.create ()
    LastWordsRegion.saveBeforeReset lw 77 ring
    let (cause, savedRefusals) = LastWordsRegion.readOnBoot lw
    Console.writeln $"{v1},{v2},{v3},{v4},{rLen},{oldestPayload},{refusals},{drainNoConsumer},{drainWithConsumer},{cause},{savedRefusals}"
    0
'@ "42,15,21,10,4,106,10,0,1,77,10"

Run-CheckNeg "4d2_rpc_deadlock_cycle_refused_neg" @'
let main () : int =
    let svc : ActorRef<int> = Actor.makeRef 1 0 2 false
    // Priority 1 calling higher/equal priority 2 contradicts strict blocking priority order -> CLEF7009
    let _r = Actor.postAndReplyWithPriority 1 svc 5 (fun x -> x)
    0
'@ "CLEF7009|RpcDeadlockCycle"

Run-CheckPos "4d2_rpc_unresolved_wait_warn_pos" @'
let main () : int =
    let dynSvc : ActorRef<int> = Actor.makeRef 1 0 0 true
    let _r = Actor.postAndReply dynSvc 5 (fun x -> x)
    0
'@ "CLEF7010|RpcUnresolvedWait"

Run-CheckNeg "4d2_rpc_retired_priority_attr_neg" @'
[<RpcPriority(2)>]
let callSvc (x: int) : int = x
let main () : int = 0
'@ "CCS0040|RemovedAttr"

Run-CheckNeg "4d2_rpc_retired_supervised_attr_neg" @'
[<SupervisedRpc(5000)>]
let callSvc (x: int) : int = x
let main () : int = 0
'@ "CCS0040|RemovedAttr"

Run-CheckNeg "4d2_scheduler_not_user_addressable_neg" @'
open ArielScheduler
let main () : int = 0
'@ "CCS8|CCS0039|CLEF"

Write-Host "=== Wave 4D.3: Prospero Supervision, Olivier Lifecycle & PlatformAsync Quiescence (Set 0227) ==="

Run-E2EBoth "4d3_prospero_lifecycle_quiescence_and_reserve_commit_e2e" @'
let main () : int =
    let cp = Prospero.createControlPlane 4 16 true
    let tok0 = Prospero.activateSlot cp 0
    // Monotone StopSeverity & write-once IncarnationFate
    let sev1 = Prospero.raiseSeverity cp 0 StopSeverity.SevBudgetFault
    let sev2 = Prospero.raiseSeverity cp 0 StopSeverity.SevGraceful
    let fate1 = Prospero.claimFate cp 0 IncarnationFate.FateFaulted
    let fate2 = Prospero.claimFate cp 0 IncarnationFate.FateNormalExit
    // Two-stage quiescence + 3-op PlatformAsync
    let qStart = Prospero.beginQuiescence cp 0
    let pa = PlatformAsync.create ()
    let eid = PlatformAsync.submit pa 0 tok0.Gen
    let cRes = PlatformAsync.cancel pa eid true
    let compOk = PlatformAsync.onComplete pa eid
    let qDone = Prospero.finalizeQuiescence cp 0 RestartStrategy.OneForOne
    // Stale token check after restart
    let staleOk = Prospero.checkIncarnation cp tok0
    let tok1 = Prospero.currentToken cp 0
    let freshOk = Prospero.checkIncarnation cp tok1
    // Two-phase reserve/commit/release bounded send
    let mb = Prospero.createMailbox 2
    let r1 = Prospero.reserveSlot mb
    let r2 = Prospero.reserveSlot mb
    let r3 = Prospero.reserveSlot mb
    let c1 = Prospero.commitSlot mb r1 99
    let rel = Prospero.releaseSlot mb r1
    let r4 = Prospero.reserveSlot mb
    Console.writeln $"{int sev1},{int sev2},{int fate1},{int fate2},{qStart},{int cRes},{compOk},{qDone},{staleOk},{freshOk},{r1 >= 0},{r2 >= 0},{r3 < 0},{c1},{rel},{r4 >= 0}"
    0
'@ "2,2,2,2,true,0,false,true,false,true,true,true,true,true,true,true"

Run-CheckNeg "4d3_prospero_gen_wrap_unbounded_ccs8370_neg" @'
let main () : int =
    // Small genBits (8) with saturateOnMax = false leaves Gen wrap unbounded -> CCS8370
    let _cp = Prospero.createControlPlane 4 8 false
    0
'@ "CCS8370|CLEF7029"

Run-CheckNeg "4d3_prospero_foreign_handle_escape_ccs8371_neg" @'
let main () : int =
    let _esc = Prospero.escapeForeignHandle 1 2
    0
'@ "CCS8371|CLEF7030"

Run-CheckNeg "4d3_prospero_opaque_ffi_no_watchdog_ccs8372_neg" @'
let main () : int =
    let _r = Prospero.callOpaqueFfi false 100
    0
'@ "CCS8372|CLEF7031"

Run-CheckNeg "4d3_platform_async_post_quiesce_ccs8373_neg" @'
let main () : int =
    let pa = PlatformAsync.create ()
    let _ok = PlatformAsync.onCompleteAfterQuiesce pa 0
    0
'@ "CCS8373|CLEF7032"

Run-CheckNeg "4d3_prospero_stale_incarnation_ccs8374_neg" @'
let main () : int =
    let cp = Prospero.createControlPlane 4 16 true
    let tok = Prospero.activateSlot cp 0
    let _ = Prospero.beginQuiescence cp 0
    let _ = Prospero.finalizeQuiescence cp 0 RestartStrategy.OneForOne
    let _v = Prospero.useIncarnation cp tok
    0
'@ "CCS8374|CLEF7033"

Run-CheckNeg "4d3_prospero_data_plane_contention_ccs8375_neg" @'
let main () : int =
    let _r = Prospero.controlPlaneContend 0
    0
'@ "CCS8375|CLEF7034"

Write-Host "=== Wave 4D.4: DCont, Linear ReplyToken & Dependent RPC Contracts (Set 0228) ==="

Run-E2EBoth "4d4_dcont_and_reply_token_e2e" @'
let main () : int =
    // Flat DCont state machine: create -> step (Yielded) -> clone (PureCopyable) -> step (Completed) -> abort
    let h = DCont.create 2 10
    let s1 = DCont.step h 0
    let hClone = DCont.clone h true false
    let s2 = DCont.step h 5
    let s2c = DCont.step hClone 7
    let ab = DCont.abort h
    let v1 = match s1 with | Yielded y -> y | _ -> -1
    let v2 = match s2 with | Completed r -> r | _ -> -1
    let v2c = match s2c with | Completed r -> r | _ -> -1

    // Exact-once atomic replyTable resolution + linear ReplyToken + erased postAndReplyContract
    let rt = ReplyToken.createTable 4
    let tok = ReplyToken.alloc rt 0 1
    let firstWin = ReplyToken.reply rt tok 88
    let lateTimeout = ReplyToken.resolveTimeout rt 0 1
    let resVal = ReplyToken.readResult rt 0
    let svc : ActorRef<int> = Actor.makeRef 1 0 1 false
    let cRes = Actor.postAndReplyContract svc 10 (fun x -> x * 2)
    let cVal = match cRes with | Ok v -> v | Error _ -> -1
    Console.writeln $"{v1},{v2},{v2c},{ab},{firstWin},{lateTimeout},{resVal},{cVal}"
    0
'@ "10,15,17,false,true,false,88,20"

Run-CheckNeg "4d4_dcont_vc_state_ccs8364_neg" @'
let main () : int =
    let h = DCont.create 2 0
    // Discriminant 5 > N + 1 (3) violates VC-STATE -> CCS8364
    DCont.setState h 5
    0
'@ "CCS8364|CLEF7035"

Run-CheckNeg "4d4_dcont_vc_one_ccs8365_neg" @'
let main () : int =
    let h = DCont.create 2 0
    let _s = DCont.resumeWithoutClaim h 1
    0
'@ "CCS8365|CLEF7036"

Run-CheckNeg "4d4_dcont_vc_multi_ccs8366_neg" @'
let main () : int =
    let h = DCont.create 2 0
    // Multi-shot clone on an actor frame or non-PureCopyable capture violates VC-MULTI -> CCS8366
    let _c = DCont.clone h false true
    0
'@ "CCS8366|CLEF7037"

Run-CheckNeg "4d4_dcont_vc_abort_drop_ccs8367_neg" @'
let main () : int =
    let h = DCont.create 2 0
    // Abort drop map overlapping TeardownLedger violates VC-ABORT-DROP -> CCS8367
    DCont.registerAbortDrop h true true
    0
'@ "CCS8367|CLEF7038"

Run-CheckNeg "4d4_reply_token_unconsumed_ccs8368_neg" @'
let handler (rt: ReplyTable) : int =
    let _tok = ReplyToken.alloc rt 0 1
    0
let main () : int = 0
'@ "CCS8368|CLEF7039"

Run-CheckNeg "4d4_reply_token_double_use_ccs8369_neg" @'
let handler (rt: ReplyTable) : int =
    let tok = ReplyToken.alloc rt 0 1
    let _a = ReplyToken.reply rt tok 1
    let _b = ReplyToken.reply rt tok 2
    0
let main () : int = 0
'@ "CCS8369|CLEF7040"

Write-Host "=== Wave 4D.5: Dynamic Spawn, Standalone Timers & Pat Mailbox Protocols (Set 0229) ==="

Run-E2EBoth "4d5_spawn_timer_and_pat_protocol_e2e" @'
measure ms

let main () : int =
    // Dynamic Actor.spawn / Actor.spawnState bounded by maxActors
    let cp = Prospero.createControlPlane 2 16 true
    let r1 = Actor.spawn cp (fun (m: int) -> ignore m)
    let r2 = Actor.spawnState cp (fun (s: int) (m: int) -> s + m) 0
    let r3 = Actor.spawn cp (fun (m: int) -> ignore m)
    let ok1 = match r1 with | Ok _ -> true | Error _ -> false
    let ok2 = match r2 with | Ok _ -> true | Error _ -> false
    let refused3 = match r3 with | Error RpcFault.RpcAdmissionRefused -> true | _ -> false

    // Standalone Actor.armTimer + quiescence stale expiry drop & count
    let tid = Actor.armTimer 50<ms> 7
    let staleDropped = Actor.fireTimerExpiry cp 0 999 tid

    // Count-bounded star-free Pat protocol + O(1) selective receive tag table
    let proto = Pat.createProtocol 3 3
    let sOk = Pat.send proto 0 true
    let sRefused = Pat.send proto 0 false
    let rOk = Pat.recv proto 0
    let tbl = Pat.createSelectTable 4
    Pat.bindTag tbl 0 100
    Pat.bindTag tbl 2 200
    let d0 = Pat.dispatchTag tbl 0
    let d2 = Pat.dispatchTag tbl 2
    Console.writeln $"{ok1},{ok2},{refused3},{tid >= 0},{staleDropped},{sOk},{sRefused},{rOk},{d0},{d2}"
    0
'@ "true,true,true,true,true,true,false,true,100,200"

Run-CheckNeg "4d5_pat_unbounded_star_ccs8376_neg" @'
let main () : int =
    // Negative bound (-1) encodes unbounded `*` repetition -> CCS8376
    let _p = Pat.createProtocol (-1) 3
    0
'@ "CCS8376|CLEF7041"

Run-CheckNeg "4d5_pat_multiset_violation_ccs8377_neg" @'
let main () : int =
    let p = Pat.createProtocol 1 1
    let _a = Pat.send p 0 true
    // Exceeding ! bound or advancing on refused admission -> CCS8377
    let _b = Pat.advanceOnRefused p 0
    0
'@ "CCS8377|CLEF7042"

Run-CheckNeg "4d5_pat_duplicate_tag_ccs8378_neg" @'
let main () : int =
    let tbl = Pat.createSelectTable 4
    Pat.bindTag tbl 2 100
    Pat.bindTag tbl 2 200
    0
'@ "CCS8378|CLEF7043"

Run-CheckNeg "4d5_pat_ghost_state_runtime_ref_ccs8485_neg" @'
let main () : int =
    prove let patGhost = 3
    let x = patGhost + 1
    x
'@ "CCS8485|CLEF5001"

Write-Host "=== Wave 4D.6: Freestanding Durability Coeffect, MBS & NSS (Set 0215) ==="

Run-E2EBoth "4d6_mbs_and_nss_freestanding_e2e" @'
let main () : int =
    // Fixed-slot zero-heap Modular Blob Storage (MBS)
    let store = Mbs.create DurabilityCap.FullFreestanding 2
    let h1 = Mbs.put store 10 1001
    let h2 = Mbs.put store 20 2002
    let h3 = Mbs.put store 30 3003
    let (ok1, v1) =
        match h1 with
        | Ok h ->
            match Mbs.get store h with
            | Ok payload -> (true, payload)
            | Error _ -> (false, -1)
        | Error _ -> (false, -1)
    let fullErr = match h3 with | Error _ -> true | Ok _ -> false
    // Secret-free attribute index scan without unsealing
    let foundAttr = Mbs.findByAttr store 20
    let evictOk =
        match h2 with
        | Ok h -> Mbs.evict store h
        | Error _ -> false

    // Append-only hash-chained Namespace Storage (NSS) over MBS + atomic root swap
    let nss = Nss.create DurabilityCap.FullFreestanding 8 4
    let a1 = Nss.append nss 1 0 111
    let a2 = Nss.append nss 1 111 222
    let resolved = Nss.resolve nss 1
    let rootVer = Nss.checkpoint nss
    let resolvedAfter = Nss.resolve nss 1
    Console.writeln $"{ok1},{v1},{fullErr},{foundAttr >= 0},{evictOk},{a1},{a2},{resolved},{rootVer},{resolvedAfter}"
    0
'@ "true,1001,true,true,true,true,true,222,1,222"

Run-CheckNeg "4d6_durability_ram_only_missing_cap_neg" @'
let main () : int =
    let _s = Mbs.create DurabilityCap.RamOnly 4
    0
'@ "CLEF7011|DurabilityCapMissing"

Run-CheckNeg "4d6_durability_no_sealing_missing_cap_neg" @'
let main () : int =
    let _n = Nss.create DurabilityCap.NoSealing 8 4
    0
'@ "CLEF7011|DurabilityCapMissing"

Write-Host "=== Wave 4D.7: Adversarial Red-Team Round 1 ==="

Run-CheckNeg "4d7_rt1_record_wrapping_incremental_not_comparable_neg" @'
type WrapInc = { H: Incremental<int> }
let main () : int =
    let g = Incremental.createGraph 4
    let w1 = { H = Incremental.var g 1 }
    let w2 = { H = Incremental.var g 1 }
    if w1 = w2 then 1 else 0
'@ "CLEF4008|NotComparable"

Run-CheckNeg "4d7_rt1_record_wrapping_observable_not_comparable_neg" @'
type WrapObs = { O: Observable<int> }
let main () : int =
    let w1 = { O = Observable.create () }
    let w2 = { O = Observable.create () }
    if w1 = w2 then 1 else 0
'@ "CLEF4008|NotComparable"

Run-CheckNeg "4d7_rt1_incremental_of_observable_refused_neg" @'
let bad (_x: Incremental<Observable<int>>) : int = 0
let main () : int = 0
'@ "CLEF4008|NotComparable"

Run-E2EBoth "4d7_rt1_reactive_dynamic_branch_tracking_e2e" @'
let main () : int =
    let rt = Reactive.createRuntime 16
    let cond = Reactive.Signal.create rt 1
    let a = Reactive.Signal.create rt 10
    let b = Reactive.Signal.create rt 20
    let mutable runs = 0
    let mutable lastV = 0
    let eff = Reactive.Effect.create rt (fun () ->
        runs <- runs + 1
        lastV <- if Reactive.Signal.get rt cond <> 0 then Reactive.Signal.get rt a else Reactive.Signal.get rt b)
    Reactive.Effect.activate rt eff
    // cond = 1: changing b must NOT re-run effect
    Reactive.Signal.set rt b 25
    let runsAfterBWhenTrue = runs
    // switching cond to 0 subscribes to b and drops a
    Reactive.Signal.set rt cond 0
    let valAfterSwitch = lastV
    let runsAfterSwitch = runs
    Reactive.Signal.set rt a 99
    let runsAfterAWhenFalse = runs
    Reactive.Signal.set rt b 30
    let valAfterBWhenFalse = lastV
    let runsAfterBWhenFalse = runs
    Console.writeln $"{runsAfterBWhenTrue},{valAfterSwitch},{runsAfterSwitch},{runsAfterAWhenFalse},{valAfterBWhenFalse},{runsAfterBWhenFalse}"
    0
'@ "1,25,2,2,30,3"

Run-E2EBoth "4d7_rt1_prospero_gen_saturation_and_retired_absorbing_e2e" @'
let main () : int =
    let cp = Prospero.createControlPlane 2 2 true
    let _t0 = Prospero.activateSlot cp 0
    // GenMax = 3; restart 3 times -> Gen=3; 4th quiescence saturates to SlotRetired
    let _ = Prospero.beginQuiescence cp 0
    let _ = Prospero.finalizeQuiescence cp 0 RestartStrategy.OneForOne
    let _ = Prospero.beginQuiescence cp 0
    let _ = Prospero.finalizeQuiescence cp 0 RestartStrategy.OneForOne
    let _ = Prospero.beginQuiescence cp 0
    let _ = Prospero.finalizeQuiescence cp 0 RestartStrategy.OneForOne
    let t3 = Prospero.currentToken cp 0
    let aliveAt3 = Prospero.checkIncarnation cp t3
    let _ = Prospero.beginQuiescence cp 0
    let _ = Prospero.finalizeQuiescence cp 0 RestartStrategy.OneForOne
    let retiredState = cp.States.[0] = (int SlotState.SlotRetired)
    let aliveAfterSat = Prospero.checkIncarnation cp t3
    // SlotRetired is absorbing: cannot begin quiescence again
    let qAgain = Prospero.beginQuiescence cp 0
    Console.writeln $"{t3.Gen},{aliveAt3},{retiredState},{aliveAfterSat},{qAgain}"
    0
'@ "3,true,true,false,false"

Run-CheckNeg "4d7_rt1_reply_token_reply_then_fault_double_use_neg" @'
let handler (rt: ReplyTable) : int =
    let tok = ReplyToken.alloc rt 0 1
    let _a = ReplyToken.reply rt tok 1
    let _b = ReplyToken.resolveFault rt tok RpcFault.RpcCalleeFaulted
    0
let main () : int = 0
'@ "CCS8369|CLEF7040"

Run-CheckPos "4d7_rt1_reply_token_resolve_fault_only_pos" @'
let handler (rt: ReplyTable) : int =
    let tok = ReplyToken.alloc rt 0 1
    let _b = ReplyToken.resolveFault rt tok RpcFault.RpcCalleeFaulted
    0
let main () : int = 0
'@

Run-CheckNeg "4d7_rt1_dcont_neg_state_ccs8364_neg" @'
let main () : int =
    let h = DCont.create 2 0
    DCont.setState h (-1)
    0
'@ "CCS8364|CLEF7035"

Run-CheckNeg "4d7_rt1_dcont_clone_actor_frame_ccs8366_neg" @'
let main () : int =
    let h = DCont.create 2 0
    let _c = DCont.clone h true true
    0
'@ "CCS8366|CLEF7037"

Run-CheckNeg "4d7_rt1_dcont_abort_drop_missing_region_ccs8367_neg" @'
let main () : int =
    let h = DCont.create 2 0
    DCont.registerAbortDrop h false false
    0
'@ "CCS8367|CLEF7038"

Run-CheckNeg "4d7_rt1_pat_exceed_send_bound_ccs8377_neg" @'
let main () : int =
    let p = Pat.createProtocol 1 1
    let _a = Pat.send p 0 true
    let _b = Pat.send p 0 true
    0
'@ "CCS8377|CLEF7042"

Run-CheckNeg "4d7_rt1_pat_unbounded_recv_star_ccs8376_neg" @'
let main () : int =
    let _p = Pat.createProtocol 2 (-1)
    0
'@ "CCS8376|CLEF7041"

Run-CheckNeg "4d7_rt1_pat_out_of_range_tag_ccs8378_neg" @'
let main () : int =
    let tbl = Pat.createSelectTable 4
    Pat.bindTag tbl 4 100
    0
'@ "CCS8378|CLEF7043"

Run-CheckNeg "4d7_rt1_pat_neg_tag_ccs8378_neg" @'
let main () : int =
    let tbl = Pat.createSelectTable 4
    Pat.bindTag tbl (-1) 100
    0
'@ "CCS8378|CLEF7043"

Run-CheckNeg "4d7_rt1_durability_no_digest_neg" @'
let main () : int =
    let _s = Mbs.create DurabilityCap.NoDigest 4
    0
'@ "CLEF7011|DurabilityCapMissing"

Run-CheckNeg "4d7_rt1_durability_no_atomic_commit_neg" @'
let main () : int =
    let _n = Nss.create DurabilityCap.NoAtomicCommit 8 4
    0
'@ "CLEF7011|DurabilityCapMissing"

Run-CheckNeg "4d7_rt1_control_plane_runtime_not_user_addressable_neg" @'
open ControlPlaneRuntime
let main () : int = 0
'@ "CCS8|CCS0039|CLEF"

Run-E2EBoth "4d7_rt1_mbs_tamper_nss_hot_overflow_and_owned_fault_e2e" @'
let main () : int =
    // MBS tamper rejection: modifying sealed ciphertext fails AEAD tag verification
    let store = Mbs.create DurabilityCap.FullFreestanding 2
    let hRes = Mbs.put store 5 777
    let tamperRejected =
        match hRes with
        | Ok h ->
            store.SealedPayloads.[0] <- store.SealedPayloads.[0] ^^^ 1
            match Mbs.get store h with
            | Error code -> code = -2
            | Ok _ -> false
        | Error _ -> false

    // NSS hot-set overflow (hotCap = 2, 4 distinct keys) still resolves via ledger fold
    let nss = Nss.create DurabilityCap.FullFreestanding 8 2
    let _ = Nss.append nss 10 0 100
    let _ = Nss.append nss 20 0 200
    let _ = Nss.append nss 30 0 300
    let _ = Nss.append nss 40 0 400
    let r30 = Nss.resolve nss 30
    let r40 = Nss.resolve nss 40

    // Wave 4B + Wave 4D composition: Parallel.forRange + Actor.runSystem + tryPostAndReplyOwned returning unconsumed Req
    let ownedBack =
        Actor.runSystem 4 (fun () ->
            let acc = mutable [ 0 ]
            Parallel.forRange 0 4 (fun i -> acc.[0] <- acc.[0] + i)
            let svc : ActorRef<int> = Actor.makeRef 1 0 1 false
            match Actor.tryPostAndReplyOwned svc (acc.[0] + 100) true (fun x -> x) with
            | Error (RpcOwnedTimeout req) -> req
            | _ -> -1)
    Console.writeln $"{tamperRejected},{r30},{r40},{ownedBack}"
    0
'@ "true,300,400,106"

Write-Host ""
Write-Host "Summary: passed=$passed failed=$failed"
Remove-Item -Recurse -Force $tmpRoot -ErrorAction SilentlyContinue
if ($failed -gt 0) { exit 1 } else { exit 0 }
