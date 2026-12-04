/// Compilation-owned monotonic timings. Independent workers share a session,
/// never a current-phase slot. Nested and overlapping spans remain independent.
module Core.Timing

open System
open System.Diagnostics
open System.Threading
module J = Core.JsonEncoding

type PhaseTiming = {
    Id: int64
    Name: string
    Description: string
    StartTime: DateTimeOffset
    StartOffsetTicks: int64
    ElapsedTicks: int64
} with
    member this.ElapsedMs = float this.ElapsedTicks * 1000.0 / float Stopwatch.Frequency

[<RequireQualifiedAccess>]
type DebugPhase =
    | Compilation
    | CheckedProject
    | ProgramStorage
    | MemoryAndBoundarySettlement
    | FinalGraphReadiness
    | ObligationPublication
    | CheckedWitnessPreparation
    | RevisionPublication
    | SourceProofDischarge
    | Witnessing
    | BackendCompilation

[<RequireQualifiedAccess>]
type DebugStatus = Started | Completed | Accepted | Refused

/// Host-side instrumentation, independent of source identities and semantics.
/// The output callback is serialized within this session; source compilation
/// and timed work never run under the instrumentation lock.
type PhaseOutcome(isClosed: bool, dispose: unit -> unit) =
    member _.IsClosed = isClosed
    interface IDisposable with
        member _.Dispose() = dispose()

let private closedOutcome (_reason: string) = new PhaseOutcome(true, ignore) :> IDisposable

/// When no observation capture is attached (gate off), a completed session refuses
/// late phase calls with InvalidOperationException. When budget capture is active,
/// late phase calls return a closed outcome and record a LatePhaseSpan breach
/// rather than throwing.
type TimingSession(enabled: bool, output: string -> unit, debugOutput: (string -> unit) option, capture: Core.Observation.ObservationCapture option) =
    let started = Stopwatch.GetTimestamp()
    let gate = obj()
    let debug = debugOutput |> Option.map (fun emit -> Guid.NewGuid(), emit)
    let phases = ResizeArray<PhaseTiming>()
    let mutable nextId = 0L
    let mutable active = 0
    let mutable lateSpans = 0
    let mutable completed: int64 option = None

    new(enabled, output) = TimingSession(enabled, output, None, None)
    new(enabled, output, debugOutput) = TimingSession(enabled, output, debugOutput, None)

    member _.Enabled = enabled
    member _.DebugEnabled = debug.IsSome
    /// Spans opened after the session was completed. They are measured as nothing
    /// and counted, so a late phase can never be presented as a full sample.
    member _.LatePhaseSpans = lock gate (fun () -> lateSpans)

    /// The invocation's monotonic clock is shared across all observed layers.
    /// A phase interrupted before its return has only a start event.
    /// Accepted and Refused describe the named local result.
    member _.Trace(phase: DebugPhase, status: DebugStatus) =
        match debug with
        | None -> ()
        | Some (invocation, emit) ->
            let layer, operation =
                match phase with
                | DebugPhase.Compilation -> "composer", "compilation"
                | DebugPhase.CheckedProject -> "composer", "checked-project"
                | DebugPhase.ProgramStorage -> "clef", "program-storage"
                | DebugPhase.MemoryAndBoundarySettlement -> "clef", "memory-and-boundary-settlement"
                | DebugPhase.FinalGraphReadiness -> "clef", "final-graph-readiness"
                | DebugPhase.ObligationPublication -> "clef", "obligation-publication"
                | DebugPhase.CheckedWitnessPreparation -> "clef", "checked-witness-preparation"
                | DebugPhase.RevisionPublication -> "psg", "revision-publication"
                | DebugPhase.SourceProofDischarge -> "composer", "source-proof-discharge"
                | DebugPhase.Witnessing -> "alex", "witnessing"
                | DebugPhase.BackendCompilation -> "backend", "compilation"
            let state =
                match status with
                | DebugStatus.Started -> "started"
                | DebugStatus.Completed -> "completed"
                | DebugStatus.Accepted -> "accepted"
                | DebugStatus.Refused -> "refused"
            lock gate (fun () ->
                let offset = float (Stopwatch.GetTimestamp() - started) * 1000.0 / float Stopwatch.Frequency
                J.object [ "schemaVersion", J.integer 1; "invocation", J.guid invocation
                           "layer", J.text layer; "phase", J.text operation; "status", J.text state
                           "offsetMilliseconds", J.number offset ]
                |> J.serialize
                |> fun json -> emit ("[CompilerDebug] " + json))

    member this.Observe(phase: DebugPhase, work: unit -> Result<'value, 'error>) =
        this.Trace(phase, DebugStatus.Started)
        let result = work()
        this.Trace(phase, match result with Ok _ -> DebugStatus.Accepted | Error _ -> DebugStatus.Refused)
        result

    /// Allocation capture is driven by the presence of a capture, not by the
    /// printing flag: CLEF_BUDGET_GATE=1 measures every phase even when the
    /// human timing summary is switched off.
    member _.StartPhase(name: string, description: string) : IDisposable =
        if not enabled && Option.isNone capture then new PhaseOutcome(false, ignore) :> IDisposable
        else
            let startedNow = lock gate (fun () ->
                if Option.isSome completed then
                    match capture with
                    | None ->
                        invalidOp "Cannot start a timing phase after completion."
                    | Some recorder ->
                        lateSpans <- lateSpans + 1
                        let callerThread = Thread.CurrentThread.ManagedThreadId
                        recorder.Record (Core.Observation.SpanIncompleteEvent {
                            Name = name
                            StartThread = callerThread
                            EndThread = callerThread
                            Reason = "the timing session was already complete" })
                        None
                else
                    nextId <- nextId + 1L
                    active <- active + 1
                    let start = Stopwatch.GetTimestamp()
                    let wall = DateTimeOffset.UtcNow
                    if enabled then
                        let ts = wall.ToString("HH:mm:ss.fff")
                        output $"[{ts}] [{name}:{nextId}] {description}..."
                    Some (nextId, start, wall))

            match startedNow with
            | None -> closedOutcome "timing session is already complete"
            | Some (id, start, wall) ->
                let startThread = Thread.CurrentThread.ManagedThreadId
                let startAlloc =
                    if Option.isSome capture then GC.GetAllocatedBytesForCurrentThread() else 0L
                let mutable disposed = 0
                new PhaseOutcome(false, fun () ->
                    if Interlocked.Exchange(&disposed, 1) = 0 then
                        let ended = Stopwatch.GetTimestamp()
                        let endThread = Thread.CurrentThread.ManagedThreadId
                        let phase = {
                            Id = id; Name = name; Description = description; StartTime = wall
                            StartOffsetTicks = start - started; ElapsedTicks = ended - start }
                        lock gate (fun () ->
                            phases.Add phase
                            active <- active - 1
                            if enabled then
                                output $"[{name}:{id}] Done ({phase.ElapsedMs:F3}ms)"
                            capture |> Option.iter (fun recorder ->
                                if startThread = endThread then
                                    let endAlloc = GC.GetAllocatedBytesForCurrentThread()
                                    recorder.Record (Core.Observation.PhaseAllocationEvent {
                                        Name = name; StartBytes = startAlloc; EndBytes = endAlloc; ThreadId = startThread })
                                else
                                    // The span's two bounds belong to different threads.
                                    // Report the incomplete span instead of dropping it.
                                    recorder.Record (Core.Observation.SpanIncompleteEvent {
                                        Name = name; StartThread = startThread; EndThread = endThread
                                        Reason = "the span was closed on a different thread than it was opened" })))
                ) :> IDisposable

    /// Call only after all workers and reconciliation have finished. Refusing
    /// active spans prevents a partial sample being presented as a full run.
    member _.Complete() =
        lock gate (fun () ->
            if active <> 0 then invalidOp "Cannot complete timing while worker spans are active."
            if completed.IsNone then completed <- Some (Stopwatch.GetTimestamp()))

    member _.Phases = lock gate (fun () -> phases |> Seq.sortBy _.Id |> Seq.toList)
    member _.ActiveSpans = lock gate (fun () -> active)
    member _.WallElapsedMs =
        lock gate (fun () ->
            let ended = completed |> Option.defaultWith Stopwatch.GetTimestamp
            float (ended - started) * 1000.0 / float Stopwatch.Frequency)

let create enabled = TimingSession(enabled, fun s -> Console.WriteLine(s))
let silent () = TimingSession(false, ignore)

let createCompilation enabled debugOutput capture = TimingSession(enabled, (fun s -> Console.WriteLine(s)), debugOutput, capture)

let timePhase (session: TimingSession) name description f =
    use _span = session.StartPhase(name, description)
    f()

/// Raw observations for comparative runs. The owner supplies unique output
/// directories and records inputs/toolchain/cache conditions with these spans.
let writeReport path (session: TimingSession) =
    session.Complete()
    let phases = session.Phases
    let phase (value: PhaseTiming) =
        J.object [ "Id", J.int64 value.Id; "Name", J.text value.Name; "Description", J.text value.Description
                   "StartTime", J.timestamp value.StartTime; "StartOffsetTicks", J.int64 value.StartOffsetTicks
                   "ElapsedTicks", J.int64 value.ElapsedTicks; "ElapsedMilliseconds", J.number value.ElapsedMs ]
    let report =
        J.object [ "SchemaVersion", J.integer 1; "Enabled", J.boolean session.Enabled
                   "StopwatchFrequency", J.int64 Stopwatch.Frequency
                   "WallElapsedMilliseconds", J.number session.WallElapsedMs
                   "SumOfSpanMilliseconds", J.number (phases |> List.sumBy _.ElapsedMs)
                   "Phases", J.list phase phases ]
    System.IO.File.WriteAllText(path, J.pretty report)

/// Wall time is measured, never obtained by adding overlapping phase durations.
/// Phase sums describe instrumented span time, not CPU time or elapsed latency.
let printSummary (session: TimingSession) =
    session.Complete()
    if session.Enabled then
        Console.WriteLine()
        Console.WriteLine("Compilation timing")
        for phase in session.Phases do
            let namePadded = phase.Name.PadRight(24)
            let msStr = phase.ElapsedMs.ToString("F3", System.Globalization.CultureInfo.InvariantCulture).PadLeft(10)
            Console.WriteLine($"  {namePadded} {msStr} ms  {phase.Description}")
        let phaseSum = session.Phases |> List.sumBy _.ElapsedMs
        let wallStr = session.WallElapsedMs.ToString("F3", System.Globalization.CultureInfo.InvariantCulture).PadLeft(10)
        let sumStr = phaseSum.ToString("F3", System.Globalization.CultureInfo.InvariantCulture).PadLeft(10)
        Console.WriteLine($"  Wall elapsed             {wallStr} ms")
        Console.WriteLine($"  Sum of phase spans       {sumStr} ms (may overlap)")
        Console.WriteLine()
