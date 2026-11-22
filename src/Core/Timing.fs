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
type TimingSession(enabled: bool, output: string -> unit, debugOutput: (string -> unit) option) =
    let started = Stopwatch.GetTimestamp()
    let gate = obj()
    let debug = debugOutput |> Option.map (fun emit -> Guid.NewGuid(), emit)
    let phases = ResizeArray<PhaseTiming>()
    let mutable nextId = 0L
    let mutable active = 0
    let mutable completed: int64 option = None

    new(enabled, output) = TimingSession(enabled, output, None)

    member _.Enabled = enabled
    member _.DebugEnabled = debug.IsSome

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

    member _.StartPhase(name: string, description: string) : IDisposable =
        if not enabled then { new IDisposable with member _.Dispose() = () }
        else
            let id, start, wall = lock gate (fun () ->
                if completed.IsSome then invalidOp "A completed timing session cannot accept new spans."
                nextId <- nextId + 1L
                active <- active + 1
                let start = Stopwatch.GetTimestamp()
                let wall = DateTimeOffset.UtcNow
                output (sprintf "[%s] [%s:%d] %s..." (wall.ToString("HH:mm:ss.fff")) name nextId description)
                nextId, start, wall)
            let mutable disposed = 0
            { new IDisposable with
                member _.Dispose() =
                    if Interlocked.Exchange(&disposed, 1) = 0 then
                        let ended = Stopwatch.GetTimestamp()
                        let phase = {
                            Id = id; Name = name; Description = description; StartTime = wall
                            StartOffsetTicks = start - started; ElapsedTicks = ended - start }
                        lock gate (fun () ->
                            phases.Add phase
                            active <- active - 1
                            output (sprintf "[%s:%d] Done (%.3fms)" name id phase.ElapsedMs)) }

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

let create enabled = TimingSession(enabled, printfn "%s")
let silent () = TimingSession(false, ignore)

let createCompilation enabled debugOutput = TimingSession(enabled, printfn "%s", debugOutput)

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
        printfn ""
        printfn "Compilation timing"
        for phase in session.Phases do
            printfn "  %-24s %10.3f ms  %s" phase.Name phase.ElapsedMs phase.Description
        let phaseSum = session.Phases |> List.sumBy _.ElapsedMs
        printfn "  Wall elapsed             %10.3f ms" session.WallElapsedMs
        printfn "  Sum of phase spans       %10.3f ms (may overlap)" phaseSum
        printfn ""
