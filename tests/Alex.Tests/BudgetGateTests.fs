/// #192 deterministic budget and scaling canary controls.
/// The compile canary is in-process and uses the Zone-B observation sink only.
module BudgetGateTests

open System
open System.Diagnostics
open System.IO
open System.Threading
open Core.Observation
open Core.BudgetGate
open Core.CompilationOrchestrator
open Core.Timing
open Xunit

let private good result =
    match result with
    | Ok value -> value
    | Error reason -> failwith reason

/// Every breach assertion names the exact reason; a substring is never enough
/// to call a breaker green.
let private breachesContain (breaches: string list) (needles: string list) : bool =
    breaches
    |> List.exists (fun breach -> needles |> List.forall (fun needle -> breach.Contains needle))

/// Every fixture is written under the test build workspace, never under /tmp.
let private workspaceRoot () =
    let configured = Environment.GetEnvironmentVariable "COMPOSER_TEST_WORKSPACE"
    let root =
        if String.IsNullOrWhiteSpace configured then
            Path.Combine(AppContext.BaseDirectory, "budget-gate-work")
        else
            Path.GetFullPath configured
    Directory.CreateDirectory root |> ignore
    root

let private withTempDirectory (name: string) (action: string -> 'a) : 'a =
    let path = Path.Combine(workspaceRoot (), "composer-budget-" + name + "-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory path |> ignore
    try action path
    finally
        if Directory.Exists path then
            try Directory.Delete(path, true) with _ -> ()

let private stamp event =
    {
        Invocation = Guid.NewGuid()
        Sequence = 1L
        MonotonicTicks = 0L
        ThreadId = Thread.CurrentThread.ManagedThreadId
        OnCompileThread = true
        ThreadAllocatedBytes = ValueSome 0L
        ProducerOverheadTicks = 0L
        ProducerOverheadBytes = 0L
        Event = event
    }

let private stampWith threadId allocBytes ticks event =
    { stamp event with ThreadId = threadId; ThreadAllocatedBytes = allocBytes; MonotonicTicks = ticks }

let private sampleHelloDirectory () =
    Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../samples/console/FidelityHelloWorld/01_HelloWorldDirect"))

let private helloProjectPath () =
    let project = Path.Combine(sampleHelloDirectory (), "HelloWorld.fidproj")
    if not (File.Exists project) then failwith (sprintf "Canary project '%s' is missing" project)
    project

let private siblingPlatformRoot () =
    Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../..", "Fidelity.Platform"))

let private compileOptions projectPath artifacts =
    {
        ProjectPath = projectPath
        OutputPath = Some(Path.Combine(artifacts, "out-binary"))
        ArtifactsDirectory = Some artifacts
        TargetTriple = None
        NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
        KeepIntermediates = false
        PruneIntermediates = false
        EmitMLIROnly = false
        EmitLLVMOnly = false
        Verbose = false
        ShowTiming = false
        TreatWarningsAsErrors = false
        Deploy = false
    }

let private identityPort = fun port -> port

let private runCanaryAt (artifacts: string) (projectPath: string) wrap =
    let exitCode =
        compileProjectWithBudgetInstrumented false None (defaultPolicy projectPath true) wrap
            (compileOptions projectPath artifacts)
    let receiptPath = Path.Combine(artifacts, "intermediates", "budget-receipt.json")
    if not (File.Exists receiptPath) then
        failwith (sprintf "The budget gate wrote no receipt for '%s' at %s" projectPath receiptPath)
    exitCode, parseReceiptJson (File.ReadAllText receiptPath) |> good

let private tryReadChildVmHwmBytes (pid: int) : int64 option =
    if not (OperatingSystem.IsLinux()) then None
    else
        let statusPath = sprintf "/proc/%d/status" pid
        try
            if not (File.Exists statusPath) then None
            else
                File.ReadLines statusPath
                |> Seq.tryPick (fun line ->
                    if line.StartsWith("VmHWM:", StringComparison.Ordinal) then
                        let parts = line.Substring(6).Trim().Split([| ' '; '\t' |], StringSplitOptions.RemoveEmptyEntries)
                        if parts.Length >= 1 then
                            match Int64.TryParse parts.[0] with
                            | true, kib when kib > 0L -> Some (kib * 1024L)
                            | _ -> None
                        else None
                    else None)
        with _ -> None

/// Execute an emitted native binary once with a single overall deadline covering
/// process exit, forced tree cleanup on timeout, and redirected stream reads.
/// Measures child VmHWM strictly from /proc/<pid>/status while the child runs;
/// if the child exits faster than the first /proc read, returns None rather than
/// substituting compiler RSS or a synthetic number.
let private runBinaryBounded (binary: string) (timeoutMs: int) : int * string * int64 option =
    let deadline = Stopwatch.StartNew()
    let psi =
        ProcessStartInfo(
            FileName = binary,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true)
    use proc = new Process(StartInfo = psi)
    if not (proc.Start()) then
        failwith (sprintf "Failed to start emitted native binary '%s'" binary)
    let pid = proc.Id
    let stdoutTask = proc.StandardOutput.ReadToEndAsync()
    let stderrTask = proc.StandardError.ReadToEndAsync()
    let mutable measuredChildRss : int64 option = None
    while not proc.HasExited && int deadline.ElapsedMilliseconds < timeoutMs do
        match tryReadChildVmHwmBytes pid with
        | Some bytes ->
            measuredChildRss <- Some (max (Option.defaultValue 0L measuredChildRss) bytes)
        | None -> ()
        if not proc.HasExited then Thread.SpinWait(50)
    if not proc.HasExited then
        try proc.Kill(true) with _ -> ()
        let remaining = max 1000 (timeoutMs - int deadline.ElapsedMilliseconds)
        proc.WaitForExit(remaining) |> ignore
        failwith (sprintf "Emitted native binary '%s' timed out after %d ms" binary timeoutMs)
    let remainingWait = max 1000 (timeoutMs - int deadline.ElapsedMilliseconds)
    if not (proc.WaitForExit(remainingWait)) then
        failwith (sprintf "Emitted native binary '%s' did not flush exit state within deadline" binary)
    let ioRemaining = TimeSpan.FromMilliseconds(float (max 1000 (timeoutMs - int deadline.ElapsedMilliseconds)))
    let stdout = stdoutTask.WaitAsync(ioRemaining).GetAwaiter().GetResult()
    let _stderr = stderrTask.WaitAsync(ioRemaining).GetAwaiter().GetResult()
    proc.ExitCode, stdout, measuredChildRss

// ---------------------------------------------------------------------------
// Policy-level controls: exact reasons, no silent defaults.
// ---------------------------------------------------------------------------

[<Fact>]
let ``BudgetGate governs Spatial projection strictly from stamped RootCensus observations`` () =
    let policy = defaultPolicy "cpu-no-modules" true
    // 1. Observed RootCensus(0, 0) + Spatial -> SpatialProjectionOnAbsentModules.
    let refusedZero =
        evaluate policy
            [ stamp (RootCensusEvent (0, 0))
              stamp (ProjectionComputedEvent ProjectionOwner.Spatial) ]
    Assert.False(refusedZero.Accepted)
    Assert.Equal(1, refusedZero.Counters.SpatialProjectionCalls)
    Assert.True(breachesContain refusedZero.Breaches
        [ "SpatialProjectionOnAbsentModules(Spatial)"
          "1 spatial projection calls with hardwareModules=0 and kernelModules=0"
          "the limit is 0" ],
        sprintf "Breaches: %A" refusedZero.Breaches)

    // 2. Observed RootCensus(1, 0) + Spatial -> Accepted.
    let acceptedPresent =
        evaluate policy
            [ stamp (RootCensusEvent (1, 0))
              stamp (ProjectionComputedEvent ProjectionOwner.Spatial) ]
    Assert.True(acceptedPresent.Accepted, sprintf "Breaches: %A" acceptedPresent.Breaches)
    Assert.Equal(1, acceptedPresent.Counters.HardwareModules)
    Assert.Equal(1, acceptedPresent.Counters.SpatialProjectionCalls)

    // 3. Missing RootCensus + Spatial -> MissingRootCensus refusal.
    let refusedMissing = evaluate policy [ stamp (ProjectionComputedEvent ProjectionOwner.Spatial) ]
    Assert.False(refusedMissing.Accepted)
    Assert.True(breachesContain refusedMissing.Breaches
        [ "MissingRootCensus(Spatial)"; "no RootCensus event" ],
        sprintf "Breaches: %A" refusedMissing.Breaches)

[<Fact>]
let ``BudgetGate exact negative duplicate projection trips ProjectionCountExceeded`` () =
    let policy = defaultPolicy "duplicate-projection" true
    let observations =
        [
            stamp (ProjectionComputedEvent ProjectionOwner.Memory)
            stamp (ProjectionComputedEvent ProjectionOwner.Memory)
        ]
    let verdict = evaluate policy observations
    Assert.False(verdict.Accepted)
    Assert.True(breachesContain verdict.Breaches
        [ "ProjectionCountExceeded(Memory): 2 observed calls exceed limit 1" ],
        sprintf "Breaches: %A" verdict.Breaches)

[<Fact>]
let ``BudgetGate refuses a zero Scale_1x denominator instead of reporting a 0.0 slope`` () =
    let policy = defaultPolicy "zero-denominator" true
    let verdict =
        evaluate policy [ stamp (ScalePairEvent { Pass = "ranges"; Scale1xAllocBytes = 0L; Scale4xAllocBytes = 100L;
                                                  Scale1xWallMs = 0.0; Scale4xWallMs = 1.0 }) ]
    Assert.False(verdict.Accepted)
    Assert.True(breachesContain verdict.Breaches
        [ "ScalingRatioUnmeasurable(ranges)"; "zero denominator" ],
        sprintf "Breaches: %A" verdict.Breaches)
    match scalePair "zero-denominator" Map.empty (Map.ofList [ "ranges", 100L ]) with
    | Error reason -> Assert.Contains("Scale_1x", reason)
    | Ok _ -> failwith "An empty Scale_1x measurement must not produce a slope"

[<Fact>]
let ``BudgetGate accepts linear Scale_1x to Scale_4x observation`` () =
    let policy = defaultPolicy "linear-scaling" true
    let observations =
        [
            stamp (ScalePairEvent { Pass = "numeric"; Scale1xAllocBytes = 20_000L; Scale4xAllocBytes = 80_000L; Scale1xWallMs = 20.0; Scale4xWallMs = 80.0 })
            stamp (ScalePairEvent { Pass = "memory"; Scale1xAllocBytes = 20_000L; Scale4xAllocBytes = 81_000L; Scale1xWallMs = 20.0; Scale4xWallMs = 81.0 })
        ]
    let verdict = evaluate policy observations
    Assert.True(verdict.Accepted, sprintf "Breaches: %A" verdict.Breaches)
    Assert.Equal(2, List.length verdict.ScalingPasses)
    verdict.ScalingPasses |> List.iter (fun pass -> Assert.True(pass.Slope <= 6.0))

[<Fact>]
let ``BudgetGate attributes pass allocation and duration to completing pass and refuses cross-thread or off-thread passes`` () =
    let ticksPerMs = Stopwatch.Frequency / 1000L
    let observations =
        [
            stampWith 1 (ValueSome 1_000L) 0L (PassEvent "source-input")
            stampWith 1 (ValueSome 4_500L) (25L * ticksPerMs) (PassEvent "ranges")
            stampWith 1 (ValueSome 9_500L) (1250L * ticksPerMs) (PassEvent "curry")
        ]
    let verdict = evaluate { defaultPolicy "pass-attribution" true with PassDurationLimitMs = Some 1000.0 } observations
    Assert.False(verdict.Accepted)
    Assert.Equal(3_500L, Map.find "ranges" verdict.PassAllocBytes)
    Assert.Equal(5_000L, Map.find "curry" verdict.PassAllocBytes)
    Assert.False(Map.containsKey "source-input" verdict.PassAllocBytes)
    Assert.True(breachesContain verdict.Breaches [ "PassDurationExceeded(curry)"; "exceeds limit 1000.000 ms" ],
        sprintf "Breaches: %A" verdict.Breaches)

    let crossThread =
        [
            stampWith 1 (ValueSome 1_000L) 0L (PassEvent "source-input")
            stampWith 2 ValueNone (10L * ticksPerMs) (PassEvent "ranges")
        ]
    let refusedCross = evaluate (defaultPolicy "pass-thread-switch" true) crossThread
    Assert.False(refusedCross.Accepted)
    Assert.True(breachesContain refusedCross.Breaches
        [ "PassSpanThreadSwitch(ranges)"; "threads 1 -> 2" ],
        sprintf "Breaches: %A" refusedCross.Breaches)

    let offCompileThread =
        [
            stampWith 2 ValueNone 0L (PassEvent "source-input")
            stampWith 2 ValueNone (10L * ticksPerMs) (PassEvent "ranges")
        ]
    let refusedOff = evaluate (defaultPolicy "pass-off-thread" true) offCompileThread
    Assert.False(refusedOff.Accepted)
    Assert.True(breachesContain refusedOff.Breaches
        [ "PassSpanUnmeasurable(ranges)"; "off the compile thread (thread 2)" ],
        sprintf "Breaches: %A" refusedOff.Breaches)

[<Fact>]
let ``BudgetGate enforces per-phase baseline allocation limits`` () =
    let policy =
        { defaultPolicy "phase-alloc-limit" true with
            PhaseAllocationLimits = Map.ofList [ "FrontEnd", 10_000L ] }
    let okVerdict =
        evaluate policy
            [ stamp (PhaseAllocationEvent { Name = "FrontEnd"; StartBytes = 1_000L; EndBytes = 9_500L; ThreadId = 1 }) ]
    Assert.True(okVerdict.Accepted, sprintf "Breaches: %A" okVerdict.Breaches)

    let breachVerdict =
        evaluate policy
            [ stamp (PhaseAllocationEvent { Name = "FrontEnd"; StartBytes = 1_000L; EndBytes = 15_000L; ThreadId = 1 }) ]
    Assert.False(breachVerdict.Accepted)
    Assert.True(breachesContain breachVerdict.Breaches
        [ "PhaseAllocationExceeded(FrontEnd)"; "14000 bytes exceed baseline limit 10000" ],
        sprintf "Breaches: %A" breachVerdict.Breaches)

[<Fact>]
let ``cvc5 spawn cap and +15% allocation baselines bind canonically across absolute, relative, and basename spellings`` () =
    Assert.Equal(4, cvc5SpawnLimit "/repo/samples/console/FidelityHelloWorld/01_HelloWorldDirect/HelloWorld.fidproj" 37)
    Assert.Equal(4, cvc5SpawnLimit "samples/console/FidelityHelloWorld/01_HelloWorldDirect/HelloWorld.fidproj" 37)
    // Same final two path components under an unrelated root must NOT inherit cap 4.
    Assert.Equal(2, cvc5SpawnLimit "/other/01_HelloWorldDirect/HelloWorld.fidproj" 1)
    Assert.Equal(0, cvc5SpawnLimit "/samples/other/01_HelloWorldDirect_fake/HelloWorld.fidproj" 0)
    Assert.Equal(0, cvc5SpawnLimit "server/ChallengeServer.fidproj" 0)
    Assert.Equal(2, cvc5SpawnLimit "server/ChallengeServer.fidproj" 1)
    Assert.Equal(2, cvc5SpawnLimit "server/ChallengeServer.fidproj" 64)
    Assert.Equal(4, cvc5SpawnLimit "server/ChallengeServer.fidproj" 65)
    Assert.Equal(6, cvc5SpawnLimit "server/ChallengeServer.fidproj" 129)
    // Overflow-safe at Int32.MaxValue.
    Assert.True(cvc5SpawnLimit "server/ChallengeServer.fidproj" Int32.MaxValue > 0)

    // Relative, basename, and auto-discovered `./HelloWorld.fidproj` spellings inside 01_HelloWorldDirect
    // must receive the exact same cap (4) and +15% phase allocation limits as the absolute path.
    let prevDir = Directory.GetCurrentDirectory()
    try
        Directory.SetCurrentDirectory(Path.GetDirectoryName(helloProjectPath ()))
        for spelling in [ "HelloWorld.fidproj"; "./HelloWorld.fidproj"; "../01_HelloWorldDirect/HelloWorld.fidproj" ] do
            Assert.Equal(4, cvc5SpawnLimit spelling 37)
            let policy = defaultPolicy spelling true
            Assert.Equal<Map<string, int64>>(helloWorldPhaseAllocationLimits, policy.PhaseAllocationLimits)
    finally
        Directory.SetCurrentDirectory(prevDir)

    // First byte above each derived +15% baseline ceiling trips PhaseAllocationExceeded,
    // and omitting any configured phase trips PhaseAllocationUnmeasured.
    let linkLimit = helloWorldPhaseAllocationLimits.["BackEnd.Link"]
    let linkOnlyPolicy = { defaultPolicy "unit-phase-limit" true with PhaseAllocationLimits = Map.ofList [ "BackEnd.Link", linkLimit ] }
    let atLimitVerdict =
        evaluate linkOnlyPolicy
            [ stamp (PhaseAllocationEvent { Name = "BackEnd.Link"; StartBytes = 0L; EndBytes = linkLimit; ThreadId = 1 }) ]
    Assert.True(atLimitVerdict.Accepted, sprintf "At-limit breaches: %A" atLimitVerdict.Breaches)
    let overLimitVerdict =
        evaluate linkOnlyPolicy
            [ stamp (PhaseAllocationEvent { Name = "BackEnd.Link"; StartBytes = 0L; EndBytes = linkLimit + 1L; ThreadId = 1 }) ]
    Assert.False(overLimitVerdict.Accepted)
    Assert.True(breachesContain overLimitVerdict.Breaches
        [ "PhaseAllocationExceeded(BackEnd.Link)"; sprintf "%d bytes exceed baseline limit %d" (linkLimit + 1L) linkLimit ],
        sprintf "Over-limit breaches: %A" overLimitVerdict.Breaches)

    let helloPolicy = defaultPolicy (helloProjectPath ()) true
    let unmeasuredVerdict =
        evaluate helloPolicy
            [ stamp (PhaseAllocationEvent { Name = "BackEnd.Link"; StartBytes = 0L; EndBytes = linkLimit; ThreadId = 1 }) ]
    Assert.False(unmeasuredVerdict.Accepted)
    Assert.True(breachesContain unmeasuredVerdict.Breaches [ "PhaseAllocationUnmeasured(FrontEnd)" ],
        sprintf "Unmeasured breaches: %A" unmeasuredVerdict.Breaches)

    // Both-sides-missing negative control on scalePairRequired:
    // omitting an expected phase or pass from BOTH Scale_1x and Scale_4x must refuse with its exact name.
    let partialPhases = Map.ofList [ "FrontEnd", 100L; "MiddleEnd", 200L ]
    match scalePairRequired "phase" [ "FrontEnd"; "MiddleEnd"; "BackEnd.Link" ] partialPhases partialPhases with
    | Ok _ -> failwith "Expected both-sides-missing phase to be refused"
    | Error reason -> Assert.Contains("required measurement 'BackEnd.Link' is absent from both Scale_1x and Scale_4x", reason)
    let partialPasses = Map.ofList [ "callable-flows", 100L ]
    match scalePairRequired "pass" [ "callable-flows"; "ranges" ] partialPasses partialPasses with
    | Ok _ -> failwith "Expected both-sides-missing pass to be refused"
    | Error reason -> Assert.Contains("required measurement 'ranges' is absent from both Scale_1x and Scale_4x", reason)

[<Fact>]
let ``ProofDispatch.runStage stops the started child and propagates observer OperationCanceledException without misreporting a timeout`` () =
    let mutable stopCalled = 0
    let mutable awaitCalled = 0
    let fakeOwner (awaitThrowsCancel: bool) : Composer.Hosting.ToolOwner =
        let child =
            Composer.Hosting.OwnedTool.create
                (fun () -> async {
                    awaitCalled <- awaitCalled + 1
                    if awaitThrowsCancel then return raise (OperationCanceledException "tool 30s deadline")
                    else return Ok { ExitCode = 0; StandardOutput = "cvc5"; StandardError = "" }
                })
                (fun () -> async {
                    stopCalled <- stopCalled + 1
                    return Ok ()
                })
        let rec owner : Composer.Hosting.ToolOwner = {
            Start = fun _ -> Ok child
            OpenScope = fun () -> Ok owner
            Seal = ignore
            RetireAsync = fun () -> async { return Ok () }
        }
        owner

    // 1. Observer throws OperationCanceledException during SolverProcessStartedEvent:
    //    child.Stop() must run and OperationCanceledException must propagate directly.
    let cancelingSink : ObservationSink = {
        Offer = fun observation ->
            match observation.Event with
            | SolverProcessStartedEvent _ -> raise (OperationCanceledException "operator stop during solver observation")
            | _ -> OfferOutcome.Admitted
        Close = ignore
        Drain = fun _ -> DrainOutcome.NotApplicable
        Accounting = fun () -> { Dropped = 0L; Drain = DrainOutcome.NotApplicable; Transport = "canceling-test" }
    }
    let capture = ObservationCapture(Thread.CurrentThread.ManagedThreadId, cancelingSink)
    let observer = SolverSpawnObserver(Some capture, [ "/usr/bin/cvc5" ])
    let ex =
        Assert.Throws<OperationCanceledException>(fun () ->
            Core.ProofDispatch.runStage observer "psg" (fakeOwner false) "/usr/bin/cvc5" ["--version"] "" |> ignore)
    Assert.Contains("operator stop during solver observation", ex.Message)
    Assert.Equal(1, stopCalled)
    Assert.Equal(0, awaitCalled)

    // 2. Child Await throws OperationCanceledException (tool deadline):
    //    reported cleanly as a 30-second timeout error.
    let benignCapture = ObservationCapture(Thread.CurrentThread.ManagedThreadId, synchronousSink ())
    let benignObserver = SolverSpawnObserver(Some benignCapture, [ "/usr/bin/cvc5" ])
    match Core.ProofDispatch.runStage benignObserver "psg" (fakeOwner true) "/usr/bin/cvc5" ["--version"] "" with
    | Ok _ -> failwith "Expected tool deadline timeout Error"
    | Error msg -> Assert.Contains("timed out after 30 seconds", msg)

[<Fact>]
let ``BudgetGate refuses spawns above the target specific cap`` () =
    let policy =
        { defaultPolicy "server/ChallengeServer.fidproj" true with
            Cvc5SpawnLimit = cvc5SpawnLimit "server/ChallengeServer.fidproj" 6 }
    let observations =
        [ for _ in 1 .. 5 ->
            stamp (SolverProcessStartedEvent { Phase = "psg"; Stage = "psg"; Kind = SolverKind.Batch;
                                              Anchors = []; ToolIdentity = None }) ]
    let verdict = evaluate policy observations
    Assert.Equal(5, verdict.Counters.Cvc5Spawns)
    Assert.False(verdict.Accepted)
    Assert.True(breachesContain verdict.Breaches [ "SolverSpawnCapExceeded: 5 cvc5 spawns exceed limit 2" ],
        sprintf "Breaches: %A" verdict.Breaches)

[<Fact>]
let ``BudgetGate refuses a phase span measured across two threads`` () =
    let policy = defaultPolicy "thread-switch" true
    let verdict =
        evaluate policy [ stamp (SpanIncompleteEvent { Name = "FrontEnd"; StartThread = 7; EndThread = 11;
                                                      Reason = "the span was closed on a different thread than it was opened" }) ]
    Assert.False(verdict.Accepted)
    Assert.Equal(1, verdict.Counters.IncompletePhaseSpans)
    Assert.True(breachesContain verdict.Breaches
        [ "PhaseSpanThreadSwitch(FrontEnd)"; "thread 7"; "thread 11" ],
        sprintf "Breaches: %A" verdict.Breaches)

[<Fact>]
let ``BudgetGate refuses real capture failures while sink drops stay telemetry-only for #196 transport seam`` () =
    // 1. Real capture failure (e.g. adapter exception) refuses the budget.
    let policy = defaultPolicy "dropped-observation" true
    let failedVerdict = evaluate policy [ stamp (CaptureFailureEvent "host observation adapter failed") ]
    Assert.False(failedVerdict.Accepted)
    Assert.Equal(1, failedVerdict.Counters.CaptureFailures)
    Assert.True(breachesContain failedVerdict.Breaches [ "ObservationCaptureFailure" ],
        sprintf "Breaches: %A" failedVerdict.Breaches)

    // 2. A bounded sink (#196 detail lane) returning Dropped increments telemetry.dropped
    //    and reports its own transport/drain accounting without falsely failing the lossless budget.
    let mutable closed = false
    let droppingSink =
        {
            Offer = fun _ -> Dropped "detail-lane-full"
            Close = fun _ -> closed <- true
            Drain = fun _ -> Drained 0L
            Accounting = fun () -> { Dropped = 1L; Drain = Drained 0L; Transport = "bounded-two-lane" }
        }
    withTempDirectory "sink-drop-receipt" (fun dir ->
        let capture = ObservationCapture(Thread.CurrentThread.ManagedThreadId, droppingSink)
        capture.Record (PhaseEvent "FrontEnd")
        let accounting = capture.CloseAndDrain(ProducerCompleted, TimeSpan.FromSeconds 1.0)
        Assert.True(closed)
        Assert.Equal(1L, accounting.Dropped)
        Assert.Equal("bounded-two-lane", accounting.Transport)
        let receiptPath = Path.Combine(dir, "budget-receipt.json")
        let verdict = emitReceipt receiptPath (defaultPolicy "sink-seam" true) None 0 accounting None capture.Observations |> good
        Assert.True(verdict.Accepted, sprintf "Sink detail drop must not fail lossless in-memory budget; breaches: %A" verdict.Breaches)
        let parsed = parseReceiptJson (File.ReadAllText receiptPath) |> good
        Assert.Equal(1L, parsed.Dropped)
        Assert.Equal("bounded-two-lane", parsed.Transport)
        Assert.Equal("Drained(0)", parsed.Drain))

    // 3. OperationCanceledException from a sink must propagate uncaught, never be swallowed.
    let cancellingSink =
        {
            Offer = fun _ -> raise (OperationCanceledException("cancelled"))
            Close = ignore
            Drain = fun _ -> NotApplicable
            Accounting = fun () -> { Dropped = 0L; Drain = NotApplicable; Transport = "cancelling" }
        }
    let cancelCapture = ObservationCapture(Thread.CurrentThread.ManagedThreadId, cancellingSink)
    Assert.Throws<OperationCanceledException>(fun () -> cancelCapture.Record (PhaseEvent "cancel")) |> ignore

[<Fact>]
let ``Observation capture keeps worker events without stamping compile-thread allocation counters`` () =
    let capture = ObservationCapture(Thread.CurrentThread.ManagedThreadId, synchronousSink ())
    let compileThread = capture.CompileThreadId
    capture.Record (PhaseEvent "main")
    let worker = Thread(ThreadStart(fun () -> capture.Record (ProjectionComputedEvent ProjectionOwner.Memory)))
    worker.Start()
    worker.Join()
    let observations = capture.Observations
    Assert.Equal(2, List.length observations)
    let onThread = observations |> List.find (fun o -> o.OnCompileThread)
    Assert.True(onThread.ThreadAllocatedBytes.IsSome)
    let offThread = capture.OffThreadObservations
    Assert.Equal(1, List.length offThread)
    offThread |> List.iter (fun observation ->
        Assert.NotEqual(compileThread, observation.ThreadId)
        Assert.True(observation.ThreadAllocatedBytes.IsNone,
            "Off-thread events must leave ThreadAllocatedBytes as ValueNone"))

[<Fact>]
let ``Timing records phase allocation even when the timing print is disabled`` () =
    let capture = ObservationCapture(Thread.CurrentThread.ManagedThreadId, synchronousSink ())
    let lines = ResizeArray<string>()
    let session = TimingSession(false, lines.Add, None, Some capture)
    do
        use _span = session.StartPhase("measured", "allocation while printing is off")
        let _work = Array.zeroCreate<byte> 4096
        ()
    let verdict = evaluate (defaultPolicy "quiet" true) capture.Observations
    Assert.Empty(lines)
    Assert.True(Map.containsKey "measured" verdict.PhaseAllocBytes,
        sprintf "PhaseAllocBytes: %A" verdict.PhaseAllocBytes)

[<Fact>]
let ``Timing refuses late spans when capture is absent and records LatePhaseSpan when capture is present`` () =
    // Gate-off (capture = None): preserves original InvalidOperationException refusal.
    let gateOff = TimingSession(true, ignore)
    gateOff.Complete()
    Assert.Throws<InvalidOperationException>(fun () -> gateOff.StartPhase("late", "late") |> ignore) |> ignore

    // Gate-on (capture = Some): records closed outcome + LatePhaseSpan breach.
    let capture = ObservationCapture(Thread.CurrentThread.ManagedThreadId, synchronousSink ())
    let session = Core.Timing.createCompilation true None (Some capture)
    session.Complete()
    let outcome = session.StartPhase("late", "late")
    let phaseOutcome = (outcome :?> PhaseOutcome)
    Assert.True(phaseOutcome.IsClosed)
    outcome.Dispose()
    Assert.Equal(1, session.LatePhaseSpans)
    let verdict = evaluate (defaultPolicy "late-phase" true) capture.Observations
    Assert.False(verdict.Accepted)
    Assert.True(breachesContain verdict.Breaches [ "LatePhaseSpan(late)" ],
        sprintf "Breaches: %A" verdict.Breaches)

[<Fact>]
let ``BudgetGate heavy sink producer overhead is separate from phase allocation`` () =
    let sink =
        {
            Offer = fun _observation ->
                let bytes = Array.zeroCreate<byte> 200_000
                let _ = Array.sum bytes
                Admitted
            Close = ignore
            Drain = fun _timeout -> NotApplicable
            Accounting = fun () -> { Dropped = 0L; Drain = NotApplicable; Transport = "synchronous" }
        }
    let capture = ObservationCapture(Thread.CurrentThread.ManagedThreadId, sink)
    capture.Record (PhaseAllocationEvent { Name = "sink"; StartBytes = 0L; EndBytes = 1_000L;
                                          ThreadId = Thread.CurrentThread.ManagedThreadId })
    let observation = capture.Observations |> List.exactlyOne
    let verdict = evaluate (defaultPolicy "producer-overhead" true) [ observation ]

    Assert.True(observation.ProducerOverheadBytes > 100_000L)
    Assert.True(verdict.ProducerOverheadBytes > 100_000L)
    let phaseAlloc = Map.tryFind "sink" verdict.PhaseAllocBytes |> Option.defaultValue 0L
    Assert.True(phaseAlloc < 10_000L)

let private validReceiptJson () =
    "{\"schemaVersion\":1,\"compileExitCode\":0,\"nativeExitCode\":null,\"phaseAllocBytes\":{\"FrontEnd\":100},\"passAllocBytes\":{\"ranges\":50},\"counters\":{\"platformResolutionReads\":1,\"platformDescriptorsCalls\":0,\"numericProjectionCalls\":1,\"memoryProjectionCalls\":1,\"spatialProjectionCalls\":0,\"boundaryProjectionCalls\":0,\"witnessSegmentationCalls\":0,\"spatialExecuted\":false,\"hardwareModules\":0,\"kernelModules\":0,\"cvc5Spawns\":0,\"uniqueObligations\":0,\"incompletePhaseSpans\":0,\"captureFailures\":0},\"budget\":{\"accepted\":true,\"breaches\":[]},\"telemetry\":{\"transport\":\"synchronous\",\"drain\":\"NotApplicable\",\"dropped\":0,\"nativePeakRssBytes\":null,\"compilePeakRssBytes\":4096}}"

[<Fact>]
let ``BudgetGate receipt parser requires all always-emitted fields and rejects negative or malformed values with field names`` () =
    // Positive control.
    let parsed = parseReceiptJson (validReceiptJson ()) |> good
    Assert.Equal(0, parsed.CompileExitCode)
    Assert.Equal(None, parsed.NativeExitCode)
    Assert.Equal(None, parsed.NativePeakRssBytes)
    Assert.Equal(4096L, parsed.CompilePeakRssBytes)

    // Missing required counter.
    let missingCounter = (validReceiptJson ()).Replace("\"platformResolutionReads\":1,", "")
    match parseReceiptJson missingCounter with
    | Ok _ -> failwith "Missing platformResolutionReads must fail"
    | Error reason -> Assert.Contains("platformResolutionReads", reason)

    // Missing required compileExitCode.
    let missingCompileExit = (validReceiptJson ()).Replace("\"compileExitCode\":0,", "")
    match parseReceiptJson missingCompileExit with
    | Ok _ -> failwith "Missing compileExitCode must fail"
    | Error reason -> Assert.Contains("compileExitCode", reason)

    // Missing required compilePeakRssBytes.
    let missingCompileRss = (validReceiptJson ()).Replace(",\"compilePeakRssBytes\":4096", "")
    match parseReceiptJson missingCompileRss with
    | Ok _ -> failwith "Missing compilePeakRssBytes must fail"
    | Error reason -> Assert.Contains("compilePeakRssBytes", reason)

    // Negative counter refused.
    let negativeSpawns = (validReceiptJson ()).Replace("\"cvc5Spawns\":0", "\"cvc5Spawns\":-1")
    match parseReceiptJson negativeSpawns with
    | Ok _ -> failwith "Negative cvc5Spawns must fail"
    | Error reason -> Assert.Contains("cvc5Spawns", reason)

    // Malformed phaseAllocBytes carries field name.
    let malformedAlloc = (validReceiptJson ()).Replace("\"FrontEnd\":100", "\"FrontEnd\":\"not-a-number\"")
    match parseReceiptJson malformedAlloc with
    | Ok _ -> failwith "Malformed phaseAllocBytes must fail"
    | Error reason -> Assert.Contains("phaseAllocBytes", reason)

let private findRealCvc5 () =
    let paths = Environment.GetEnvironmentVariable "PATH" |> Option.ofObj |> Option.defaultValue ""
    match Composer.Hosting.HostPlatform.tryFindInDirectories (Composer.Hosting.HostPlatform.pathDirectories paths) "cvc5" with
    | Some source ->
        let info = FileInfo source
        let target = info.ResolveLinkTarget true
        if isNull target then info.FullName else target.FullName
    | None -> failwith "cvc5 must be available on PATH to run solver identity controls"

[<Fact>]
let ``Solver identity comes from the manifest, populates SHA-256, and contains unreadable manifests`` () =
    withTempDirectory "renamed-solver" (fun directory ->
        let realCvc5 = findRealCvc5 ()
        let renamed = Path.Combine(directory, "solver-link")
        File.Copy(realCvc5, renamed, true)
        Assert.NotEqual<string>("cvc5", Path.GetFileName renamed)
        let manifestPath = Path.Combine(directory, "tool-manifest.tsv")
        File.WriteAllText(manifestPath, sprintf "cvc5\t%s\t1.3.0\n" realCvc5)

        let priorManifest = Environment.GetEnvironmentVariable "CLEF_TOOL_MANIFEST"
        try
            // 1. Configured manifest identifies renamed copy by SHA-256 with empty SolverPaths.
            Environment.SetEnvironmentVariable("CLEF_TOOL_MANIFEST", manifestPath)
            let capManifest = ObservationCapture(Thread.CurrentThread.ManagedThreadId, synchronousSink ())
            let obsManifest = SolverSpawnObserver(Some capManifest, Seq.empty)
            Core.ProofDispatch.recordSolverSpawn obsManifest "psg" renamed ["--version"] ""
            let eventsManifest = capManifest.Observations
            Assert.Equal(1, List.length eventsManifest)
            match eventsManifest.Head.Event with
            | SolverProcessStartedEvent started ->
                Assert.True(Option.isSome started.ToolIdentity, "Manifest-identified renamed solver must carry its cvc5 ToolIdentity")
                Assert.Equal("cvc5", started.ToolIdentity.Value.Name)
                Assert.True(Option.isSome started.ToolIdentity.Value.Sha256, "Manifest-identified solver must populate Sha256")
            | other -> failwith (sprintf "Unexpected event: %A" other)

            // 2. Unconfigured manifest invents no identity while still counting host-resolved path.
            Environment.SetEnvironmentVariable("CLEF_TOOL_MANIFEST", null)
            let capUnset = ObservationCapture(Thread.CurrentThread.ManagedThreadId, synchronousSink ())
            let obsUnset = SolverSpawnObserver(Some capUnset, [ renamed ])
            Core.ProofDispatch.recordSolverSpawn obsUnset "psg" renamed ["--version"] ""
            let eventsUnset = capUnset.Observations
            Assert.Equal(1, List.length eventsUnset)
            match eventsUnset.Head.Event with
            | SolverProcessStartedEvent started ->
                Assert.True(Option.isNone started.ToolIdentity, "An unconfigured manifest must supply no identity")
            | other -> failwith (sprintf "Unexpected event: %A" other)

            // 3. Configured missing manifest records CaptureFailureEvent.
            Environment.SetEnvironmentVariable("CLEF_TOOL_MANIFEST", Path.Combine(directory, "missing-manifest.tsv"))
            let capMissing = ObservationCapture(Thread.CurrentThread.ManagedThreadId, synchronousSink ())
            let obsMissing = SolverSpawnObserver(Some capMissing, [ renamed ])
            Core.ProofDispatch.recordSolverSpawn obsMissing "psg" renamed ["--version"] ""
            let verdictMissing = evaluate (defaultPolicy "missing-manifest" true) capMissing.Observations
            Assert.False(verdictMissing.Accepted)
            Assert.True(breachesContain verdictMissing.Breaches [ "ObservationCaptureFailure"; "tool manifest unreadable" ],
                sprintf "Breaches: %A" verdictMissing.Breaches)

            // 4. Existing unreadable manifest (chmod 000 on Linux) records CaptureFailureEvent
            //    without throwing AND still counts the already-started solver process.
            if OperatingSystem.IsLinux() then
                let unreadablePath = Path.Combine(directory, "unreadable-manifest.tsv")
                File.WriteAllText(unreadablePath, sprintf "cvc5\t%s\t1.3.0\n" realCvc5)
                File.SetUnixFileMode(unreadablePath, UnixFileMode.None)
                try
                    Environment.SetEnvironmentVariable("CLEF_TOOL_MANIFEST", unreadablePath)
                    let capDenied = ObservationCapture(Thread.CurrentThread.ManagedThreadId, synchronousSink ())
                    let obsDenied = SolverSpawnObserver(Some capDenied, [ renamed ])
                    Core.ProofDispatch.recordSolverSpawn obsDenied "psg" renamed ["--version"] ""
                    let verdictDenied = evaluate (defaultPolicy "denied-manifest" true) capDenied.Observations
                    Assert.False(verdictDenied.Accepted)
                    Assert.Equal(1, verdictDenied.Counters.Cvc5Spawns)
                    Assert.True(breachesContain verdictDenied.Breaches [ "ObservationCaptureFailure"; "tool manifest unreadable" ],
                        sprintf "Breaches: %A" verdictDenied.Breaches)
                finally
                    File.SetUnixFileMode(unreadablePath, UnixFileMode.UserRead ||| UnixFileMode.UserWrite)
        finally
            Environment.SetEnvironmentVariable("CLEF_TOOL_MANIFEST", priorManifest))

// ---------------------------------------------------------------------------
// Live #192 canaries: deterministic driver-path counters, Scale_1x/Scale_4x
// slope, and fault-injection negatives on real observation streams.
// ---------------------------------------------------------------------------

/// Every itemN function is called from main so it remains reachable even under
/// reachability-scoped saturation (Course Correction Phase 3).
let private scalingSource functionCount =
    let declarations = [ for index in 1 .. functionCount -> sprintf "let item%d () = ()" index ]
    let calls = [ for index in 1 .. functionCount -> sprintf "item%d ()" index ] |> String.concat "; "
    "module ScaleFixture" + Environment.NewLine
    + String.concat Environment.NewLine declarations + Environment.NewLine
    + "[<EntryPoint>]" + Environment.NewLine
    + sprintf "let main argv = %s; 0" calls + Environment.NewLine

let private writeFixture (directory: string) (name: string) (source: string) =
    Directory.CreateDirectory directory |> ignore
    let sourcePath = Path.Combine(directory, "Scale.clef")
    let projectPath = Path.Combine(directory, "Scale.fidproj")
    File.WriteAllText(sourcePath, source)
    File.WriteAllText(projectPath,
        "[package]" + Environment.NewLine + "name = " + "\"" + name + "\"" + Environment.NewLine +
        "[compilation]" + Environment.NewLine + "target = \"cpu\"" + Environment.NewLine +
        "[dependencies]" + Environment.NewLine +
        "platform = { path = \"" + siblingPlatformRoot () + "/Profiles/Linux_x86_64_Default/Fidelity.Platform.fidproj\" }" + Environment.NewLine +
        "[build]" + Environment.NewLine + "sources = [\"Scale.clef\"]" + Environment.NewLine +
        "output = \"scale\"" + Environment.NewLine + "output_kind = \"console\"" + Environment.NewLine)
    projectPath

let private expectedScalePhases =
    [ "FrontEnd"; "FrontEnd.Publication"; "FrontEnd.ProofDischarge"; "MiddleEnd"; "BackEnd.MLIRLower"; "BackEnd.Link" ]

let private expectedScalePasses =
    [ "callable-carriers"; "callable-flows"; "checked-witness-preparation"; "curry";
      "environment-settlement"; "final-graph-readiness"; "lazy-settlement";
      "memory-and-boundary-settlement"; "obligation-publication"; "obligations";
      "ordinary-demand"; "program-storage"; "program-storage-settled"; "ranges";
      "sequence-preparation"; "sequence-settlement"; "witness-publication" ]

let private measuredPhaseSlopes (oneX: BudgetReceipt) (fourX: BudgetReceipt) =
    scalePairRequired "phase" expectedScalePhases oneX.PhaseAllocBytes fourX.PhaseAllocBytes |> good

let private measuredPassSlopes (oneX: BudgetReceipt) (fourX: BudgetReceipt) =
    scalePairRequired "pass" expectedScalePasses oneX.PassAllocBytes fourX.PassAllocBytes |> good

[<Fact>]
let ``Live 01_HelloWorldDirect canary records deterministic counters, enforces +15% baseline, and runs emitted binary once`` () =
    withTempDirectory "hello-live" (fun artifacts ->
        let projectPath = helloProjectPath ()
        let exitCode, receipt = runCanaryAt artifacts projectPath identityPort
        Assert.Equal(1, receipt.SchemaVersion)
        Assert.Equal(0, receipt.CompileExitCode)
        // Compiling does not execute emitted binaries; native fields remain None until observed.
        Assert.Equal(None, receipt.NativeExitCode)
        Assert.Equal(None, receipt.NativePeakRssBytes)
        Assert.True(receipt.CompilePeakRssBytes > 0L, "The gated compile recorded no peak resident memory")
        Assert.True(receipt.Cvc5Spawns <= 4, sprintf "cvc5 spawns %d exceed the #192 cap" receipt.Cvc5Spawns)

        // Every driver-path owner is reported truthfully:
        // PlatformReading = 3 (1 in clef + 2 in Composer CompilationOrchestrator:216,:377, tracked in clef #185 / Composer #215).
        Assert.Equal(3, receipt.PlatformResolutionReads)
        Assert.True(receipt.NumericProjectionCalls >= 1, "Numeric projection was not reported by the driver")
        Assert.True(receipt.MemoryProjectionCalls >= 1, "Memory projection was not reported by the driver")
        Assert.Equal(0, receipt.HardwareModules)
        Assert.Equal(0, receipt.KernelModules)

        // The canary test itself runs the emitted artifact once with a bounded deadline.
        let binary = Path.Combine(artifacts, "out-binary")
        Assert.True(File.Exists binary, sprintf "The emitted artifact is missing at %s" binary)
        let nativeCode, stdout, childRss = runBinaryBounded binary 15000
        Assert.Equal(0, nativeCode)
        Assert.Equal("Hello, World!", stdout.Trim())
        // If child VmHWM was sampled before the short-lived binary exited, it must be positive.
        childRss |> Option.iter (fun rss -> Assert.True(rss > 0L))

        // Exact pre-recovery breaches on CPU-only 01_HelloWorldDirect (all 6 phase allocations stay
        // within their derived +15% baseline ceilings):
        // - SpatialProjectionOnAbsentModules(Spatial) (owned by clef #186)
        // - ProjectionCountExceeded(PlatformReading): 3 > 1 (owned by clef #185 / Composer #215)
        Assert.False(receipt.Accepted)
        Assert.Equal(2, List.length receipt.Breaches)
        Assert.True(breachesContain receipt.Breaches
            [ "SpatialProjectionOnAbsentModules(Spatial)"; "hardwareModules=0 and kernelModules=0" ],
            sprintf "Breaches: %A" receipt.Breaches)
        Assert.True(breachesContain receipt.Breaches
            [ "ProjectionCountExceeded(PlatformReading)"; "3 observed calls exceed limit 1" ],
            sprintf "Breaches: %A" receipt.Breaches)
        Assert.NotEqual(0, exitCode))

[<Fact>]
let ``Scale_1x to Scale_4x passes all Clef nanopasses <= 6.0 and refuses inherited Alex #71 MiddleEnd blowup`` () =
    withTempDirectory "scale-pair" (fun root ->
        let onePath = writeFixture (Path.Combine(root, "scale-1x")) "Scale1x" (scalingSource 20)
        let fourPath = writeFixture (Path.Combine(root, "scale-4x")) "Scale4x" (scalingSource 80)
        let oneArtifacts = Path.Combine(root, "artifacts-1x")
        let fourArtifacts = Path.Combine(root, "artifacts-4x")
        let oneExit, oneReceipt = runCanaryAt oneArtifacts onePath identityPort
        let fourExit, fourReceipt = runCanaryAt fourArtifacts fourPath identityPort
        // Persist individual Scale_1x and Scale_4x receipts when requested for audit packets.
        match Environment.GetEnvironmentVariable "COMPOSER_SCALE_1X_RECEIPT_PATH" with
        | null | "" -> ()
        | dst -> File.Copy(Path.Combine(oneArtifacts, "intermediates", "budget-receipt.json"), dst, true)
        match Environment.GetEnvironmentVariable "COMPOSER_SCALE_4X_RECEIPT_PATH" with
        | null | "" -> ()
        | dst -> File.Copy(Path.Combine(fourArtifacts, "intermediates", "budget-receipt.json"), dst, true)
        Assert.Equal(0, oneReceipt.CompileExitCode)
        Assert.Equal(0, fourReceipt.CompileExitCode)
        // Exact pre-recovery breaches on CPU-only non-HelloWorld targets:
        // - SpatialProjectionOnAbsentModules (owned by clef #186 Wave B4 zero-hardware short-circuit)
        // - ProjectionCountExceeded(PlatformReading) 3 > 1 (owned by clef #185 / Composer #215)
        // - SolverSpawnCapExceeded exact 3 > 2 and 5 > 4 (owned by Composer #215 identification cap alignment)
        Assert.NotEqual(0, oneExit)
        Assert.NotEqual(0, fourExit)
        Assert.Equal(3, List.length oneReceipt.Breaches)
        Assert.Equal(3, List.length fourReceipt.Breaches)
        Assert.True(breachesContain oneReceipt.Breaches [ "SpatialProjectionOnAbsentModules(Spatial)" ],
            sprintf "Scale_1x breaches: %A" oneReceipt.Breaches)
        Assert.True(breachesContain oneReceipt.Breaches [ "ProjectionCountExceeded(PlatformReading)"; "3 observed calls exceed limit 1" ],
            sprintf "Scale_1x breaches: %A" oneReceipt.Breaches)
        Assert.True(breachesContain oneReceipt.Breaches [ "SolverSpawnCapExceeded: 3 cvc5 spawns exceed limit 2" ],
            sprintf "Scale_1x breaches: %A" oneReceipt.Breaches)
        Assert.True(breachesContain fourReceipt.Breaches [ "SpatialProjectionOnAbsentModules(Spatial)" ],
            sprintf "Scale_4x breaches: %A" fourReceipt.Breaches)
        Assert.True(breachesContain fourReceipt.Breaches [ "ProjectionCountExceeded(PlatformReading)"; "3 observed calls exceed limit 1" ],
            sprintf "Scale_4x breaches: %A" fourReceipt.Breaches)
        Assert.True(breachesContain fourReceipt.Breaches [ "SolverSpawnCapExceeded: 5 cvc5 spawns exceed limit 4" ],
            sprintf "Scale_4x breaches: %A" fourReceipt.Breaches)

        let phaseSlopes = measuredPhaseSlopes oneReceipt fourReceipt
        Assert.True(List.length phaseSlopes > 0, "No deterministic phase allocation was recorded")
        // MiddleEnd must be present in both Scale_1x and Scale_4x measurements (never silently dropped).
        let middleEnd =
            match phaseSlopes |> List.tryFind (fun p -> p.Pass = "MiddleEnd") with
            | Some found -> found
            | None -> failwithf "MiddleEnd phase measurement is missing from scale pair; observed phases: %A" (phaseSlopes |> List.map _.Pass)
        Assert.True(middleEnd.Measurable, "MiddleEnd has a zero Scale_1x allocation and no measurable slope")
        // Every non-MiddleEnd phase stays within (0, 6.0].
        for phase in phaseSlopes do
            if phase.Pass <> "MiddleEnd" then
                Assert.True(phase.Slope > 0.0 && phase.Slope <= 6.0,
                    sprintf "Scale_4x/Scale_1x for phase %s = %.3f outside (0, 6.0]" phase.Pass phase.Slope)

        let passSlopes = measuredPassSlopes oneReceipt fourReceipt
        Assert.True(List.length passSlopes > 0, "No per-nanopass allocation was recorded from the PassEvent stream")
        for pass in passSlopes do
            Assert.True(pass.Measurable, sprintf "Pass %s has a zero Scale_1x allocation and no measurable slope" pass.Pass)
            Assert.True(pass.Slope > 0.0 && pass.Slope <= 6.0,
                sprintf "Scale_4x/Scale_1x for pass %s = %.3f outside (0, 6.0]" pass.Pass pass.Slope)
        // Prove the 20 vs 80 reachable fixture genuinely exercises N-dependent work (not a constant 1.0x).
        Assert.True(passSlopes |> List.exists (fun p -> p.Slope >= 2.0),
            sprintf "Expected at least one nanopass to scale >= 2.0x on 4x reachable work; slopes: %A"
                (passSlopes |> List.map (fun p -> p.Pass, p.Slope)))

        // Positive control: the 17 Clef nanopass slopes alone pass BudgetGate.evaluate.
        let passOnlyEvents =
            passSlopes
            |> List.map (fun pass ->
                stamp (ScalePairEvent { Pass = pass.Pass; Scale1xAllocBytes = pass.Alloc1xBytes; Scale4xAllocBytes = pass.Alloc4xBytes;
                                       Scale1xWallMs = 0.0; Scale4xWallMs = 0.0 }))
        let passOnlyVerdict = evaluate (defaultPolicy "Scale_1x/Scale_4x-passes" true) passOnlyEvents
        Assert.True(passOnlyVerdict.Accepted, sprintf "Clef nanopass-only verdict breaches: %A" passOnlyVerdict.Breaches)

        // Emit the full Scale_1x/Scale_4x receipt containing BOTH measured phases (including MiddleEnd)
        // AND all Clef nanopasses (persisted to COMPOSER_SCALE_RECEIPT_PATH when set for audit packets).
        // On pre-fix Alex@5e38bda (tracked in Alex #71), MiddleEnd exceeds 6.0x and MUST be refused
        // verbatim in the persisted receipt (never waived). Once Alex #71 lands and MiddleEnd <= 6.0x,
        // this assertion fails loudly to prompt tightening to pairVerdict.Accepted = true.
        let combinedEvents =
            (phaseSlopes @ passSlopes)
            |> List.map (fun item ->
                stamp (ScalePairEvent { Pass = item.Pass; Scale1xAllocBytes = item.Alloc1xBytes; Scale4xAllocBytes = item.Alloc4xBytes;
                                       Scale1xWallMs = 0.0; Scale4xWallMs = 0.0 }))
        let pairReceiptPath =
            match Environment.GetEnvironmentVariable "COMPOSER_SCALE_RECEIPT_PATH" with
            | null | "" -> Path.Combine(root, "scale-pair-receipt.json")
            | configured -> configured
        let accounting = { Dropped = 0L; Drain = DrainOutcome.NotApplicable; Transport = "synchronous" }
        let pairVerdict = emitReceipt pairReceiptPath (defaultPolicy "Scale_1x/Scale_4x" true) None 0 accounting None combinedEvents |> good
        Assert.True(middleEnd.Slope > 6.0,
            sprintf "Alex #71 MiddleEnd scaling blowup appears resolved (slope=%.3f <= 6.0); tighten this test to assert pairVerdict.Accepted = true" middleEnd.Slope)
        Assert.False(pairVerdict.Accepted)
        Assert.Equal(1, List.length pairVerdict.Breaches)
        Assert.True(breachesContain pairVerdict.Breaches [ "ScalingRatioExceeded(MiddleEnd)"; "exceeds limit 6.000" ],
            sprintf "Combined phase+pass scale verdict breaches (expected only Alex #71 MiddleEnd): %A" pairVerdict.Breaches))

[<Fact>]
let ``Fault injection: replaying a driver-path projection observation trips ProjectionCountExceeded`` () =
    withTempDirectory "hello-duplicate-fault" (fun artifacts ->
        let projectPath = helloProjectPath ()
        let duplicateMemory (port: Clef.Compiler.ObservationPort.ObservationPort) =
            Clef.Compiler.ObservationPort.observationPort (fun observation ->
                port.Emit observation
                match observation with
                | Clef.Compiler.ObservationPort.CompilerObservation.ProjectionComputed (Clef.Compiler.ObservationPort.ProjectionOwner.Memory, _) ->
                    port.Emit observation
                | _ -> ())
        let exitCode, receipt = runCanaryAt artifacts projectPath duplicateMemory
        Assert.NotEqual(0, exitCode)
        Assert.True(receipt.MemoryProjectionCalls >= 2,
            sprintf "Memory projection count %d did not include the injected replay" receipt.MemoryProjectionCalls)
        Assert.False(receipt.Accepted)
        Assert.True(breachesContain receipt.Breaches
            [ "ProjectionCountExceeded(Memory)"; "2 observed calls exceed limit 1" ],
            sprintf "Breaches: %A" receipt.Breaches))

[<Fact>]
let ``Fault injection: throwing observation wrapper is contained and fails the gate with ObservationCaptureFailure`` () =
    withTempDirectory "hello-throwing-wrapper" (fun artifacts ->
        let projectPath = helloProjectPath ()
        let throwingWrapper (port: Clef.Compiler.ObservationPort.ObservationPort) =
            Clef.Compiler.ObservationPort.observationPort (fun observation ->
                match observation with
                | Clef.Compiler.ObservationPort.CompilerObservation.ProjectionComputed (Clef.Compiler.ObservationPort.ProjectionOwner.Numeric, _) ->
                    invalidOp "deliberate observer fault"
                | _ -> port.Emit observation)
        let exitCode, receipt = runCanaryAt artifacts projectPath throwingWrapper
        Assert.NotEqual(0, exitCode)
        Assert.Equal(0, receipt.CompileExitCode)
        Assert.False(receipt.Accepted)
        Assert.True(breachesContain receipt.Breaches
            [ "ObservationCaptureFailure"; "deliberate observer fault" ],
            sprintf "Breaches: %A" receipt.Breaches))

[<Fact>]
let ``Fault injection: unwritable receipt, intermediates, and -T timing.json paths report exact errors without throwing`` () =
    let captureStdOutErr (action: unit -> int) =
        let prevOut = Console.Out
        let prevErr = Console.Error
        use outBuf = new StringWriter()
        use errBuf = new StringWriter()
        try
            Console.SetOut(outBuf)
            Console.SetError(errBuf)
            let code = action ()
            code, outBuf.ToString(), errBuf.ToString()
        finally
            Console.SetOut(prevOut)
            Console.SetError(prevErr)

    let projectPath = helloProjectPath ()
    withTempDirectory "unwritable-receipt" (fun artifacts ->
        File.WriteAllText(Path.Combine(artifacts, "intermediates"), "not-a-directory")
        let defaultExit, _, defaultErr =
            captureStdOutErr (fun () ->
                compileProjectWithBudgetInstrumented false None (defaultPolicy projectPath true) identityPort
                    (compileOptions projectPath artifacts))
        Assert.NotEqual(0, defaultExit)
        Assert.Contains("budget-receipt.json was not written", defaultErr)

        let keepExit, keepOut, keepErr =
            captureStdOutErr (fun () ->
                compileProjectWithBudgetInstrumented false None (defaultPolicy projectPath true) identityPort
                    { compileOptions projectPath artifacts with KeepIntermediates = true })
        Assert.NotEqual(0, keepExit)
        Assert.Contains("Unable to prepare intermediates directory", keepOut)
        Assert.Contains("budget-receipt.json was not written", keepErr))

    // With -T (ShowTiming=true) and a directory colliding with timing.json inside an
    // otherwise writable artifacts directory, timing-report I/O must fail nonzero WITHOUT
    // throwing and still publish intermediates/budget-receipt.json.
    withTempDirectory "unwritable-timing" (fun artifacts ->
        Directory.CreateDirectory(Path.Combine(artifacts, "timing.json")) |> ignore
        let timingExit, _, timingErr =
            captureStdOutErr (fun () ->
                compileProjectWithBudgetInstrumented false None (defaultPolicy projectPath true) identityPort
                    { compileOptions projectPath artifacts with ShowTiming = true })
        Assert.NotEqual(0, timingExit)
        Assert.Contains("Unable to write timing report", timingErr)
        let receiptPath = Path.Combine(artifacts, "intermediates", "budget-receipt.json")
        Assert.True(File.Exists receiptPath, sprintf "Expected budget-receipt.json to still be published at %s" receiptPath)
        let parsed = parseReceiptJson (File.ReadAllText receiptPath) |> good
        Assert.Equal(1, parsed.SchemaVersion)
        Assert.Equal(1, parsed.CompileExitCode))

[<Fact>]
let ``Fault injection: an O(N^2) loop inside a pass on real Scale_1x vs Scale_4x compiles trips ScalingRatioExceeded`` () =
    withTempDirectory "quadratic-pair" (fun root ->
        let onePath = writeFixture (Path.Combine(root, "scale-1x")) "Scale1xFault" (scalingSource 20)
        let fourPath = writeFixture (Path.Combine(root, "scale-4x")) "Scale4xFault" (scalingSource 80)
        let injectQuadraticCallableFlows (n: int) (port: Clef.Compiler.ObservationPort.ObservationPort) =
            Clef.Compiler.ObservationPort.observationPort (fun observation ->
                match observation with
                | Clef.Compiler.ObservationPort.CompilerObservation.Pass "callable-flows" ->
                    let mutable checksum = 0L
                    for i in 1 .. n do
                        for j in 1 .. n do
                            let chunk = Array.zeroCreate<byte> 4096
                            chunk.[0] <- byte ((i + j) &&& 0xFF)
                            checksum <- checksum + int64 chunk.[0]
                    if checksum < 0L then failwith "unreachable"
                | _ -> ()
                port.Emit observation)

        let _, oneReceipt = runCanaryAt (Path.Combine(root, "artifacts-1x")) onePath (injectQuadraticCallableFlows 20)
        let _, fourReceipt = runCanaryAt (Path.Combine(root, "artifacts-4x")) fourPath (injectQuadraticCallableFlows 80)
        Assert.Equal(0, oneReceipt.CompileExitCode)
        Assert.Equal(0, fourReceipt.CompileExitCode)

        let passSlopes = measuredPassSlopes oneReceipt fourReceipt
        Assert.True(List.length passSlopes > 0, "No per-nanopass allocation was recorded for O(N^2) fault injection")
        let observations =
            passSlopes
            |> List.map (fun pass ->
                stamp (ScalePairEvent { Pass = pass.Pass; Scale1xAllocBytes = pass.Alloc1xBytes; Scale4xAllocBytes = pass.Alloc4xBytes;
                                       Scale1xWallMs = 0.0; Scale4xWallMs = 0.0 }))
        let faultReceiptPath =
            match Environment.GetEnvironmentVariable "COMPOSER_SCALE_FAULT_RECEIPT_PATH" with
            | null | "" -> Path.Combine(root, "scale-fault-receipt.json")
            | configured -> configured
        let accounting = { Dropped = 0L; Drain = DrainOutcome.NotApplicable; Transport = "synchronous" }
        let verdict = emitReceipt faultReceiptPath (defaultPolicy "quadratic-mutant" true) None 0 accounting None observations |> good
        Assert.False(verdict.Accepted)
        Assert.True(breachesContain verdict.Breaches [ "ScalingRatioExceeded(callable-flows)"; "exceeds limit 6.000" ],
            sprintf "Expected real O(N^2) loop in callable-flows to trip ScalingRatioExceeded(callable-flows); slopes: %A; breaches: %A"
                (passSlopes |> List.map (fun p -> p.Pass, p.Slope)) verdict.Breaches))
