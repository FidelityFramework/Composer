/// Composer-side Zone-B observation vocabulary for #192.
///
/// The capture adapter is lossless in memory. Optional debug rendering is delegated
/// underneath the sink; #196 may replace the sink without changing this schema.
/// Every event a producer offers is recorded, whatever thread offered it. Only the
/// compile thread's allocation counter is stamped; off-thread events retain their
/// thread identity with ThreadAllocatedBytes = ValueNone so a worker counter is
/// never compared with or substituted for the compile thread.
module Core.Observation

open System
open System.Diagnostics
open System.Threading

[<RequireQualifiedAccess>]
type ProjectionOwner =
    | PlatformReading
    | PlatformDescriptors
    | Numeric
    | Memory
    | Spatial
    | Boundary
    | WitnessSegmentation

[<RequireQualifiedAccess>]
type SolverKind =
    | Identification
    | Batch

/// The identity the tool manifest owns for the executable the host actually
/// started. `None` means the manifest named no such tool: the spawn is still
/// counted, but no identity is invented for it.
type ToolIdentity = {
    Name: string
    Executable: string
    Sha256: string option
    Version: string option
}

type SolverProcessStarted = {
    Phase: string
    Stage: string
    Kind: SolverKind
    Anchors: string list
    ToolIdentity: ToolIdentity option
}

type ScalingPair = {
    Pass: string
    Scale1xAllocBytes: int64
    Scale4xAllocBytes: int64
    Scale1xWallMs: float
    Scale4xWallMs: float
}

type BoundaryCounter = {
    Name: string
    Value: int64
}

/// Both bounds are taken from the same thread's allocation counter.
type PhaseAllocation = {
    Name: string
    StartBytes: int64
    EndBytes: int64
    ThreadId: int
}

/// A span whose open and close ran on different threads or after completion.
/// Its byte delta is not a measurement, so it is reported as evidence rather
/// than discarded.
type IncompleteSpan = {
    Name: string
    StartThread: int
    EndThread: int
    Reason: string
}

/// The host ran the emitted artifact and observed its real exit code.
/// PeakRssBytes is Some only when actually measured from the child process;
/// absent measurement is None, never a substituted compiler RSS or fake zero.
type NativeExecution = {
    ExitCode: int
    PeakRssBytes: int64 option
    Executable: string
}

type ObservationEvent =
    | PhaseEvent of string
    | PhaseAllocationEvent of PhaseAllocation
    | PassEvent of string
    | ProjectionComputedEvent of ProjectionOwner
    | RootCensusEvent of hardwareModules: int * kernelModules: int
    | BoundaryCounterEvent of BoundaryCounter
    | ScalePairEvent of ScalingPair
    | SolverProcessStartedEvent of SolverProcessStarted
    | NativeExitEvent of NativeExecution
    | CompilePeakRssEvent of int64
    | SpanIncompleteEvent of IncompleteSpan
    | CaptureFailureEvent of string

type StampedObservation = {
    Invocation: Guid
    Sequence: int64
    MonotonicTicks: int64
    ThreadId: int
    OnCompileThread: bool
    ThreadAllocatedBytes: int64 voption
    ProducerOverheadTicks: int64
    ProducerOverheadBytes: int64
    Event: ObservationEvent
}

type OfferOutcome =
    | Admitted
    | Dropped of string

type CloseReason =
    | ProducerCompleted
    | ProducerCancelled of string
    | BudgetBreach of string

type DrainOutcome =
    | NotApplicable
    | Drained of int64
    | CutShort of int64 * int64
    | WriterFailed of string * int64

type SinkAccounting = {
    Dropped: int64
    Drain: DrainOutcome
    Transport: string
}

type ObservationSink = {
    Offer: StampedObservation -> OfferOutcome
    Close: CloseReason -> unit
    Drain: TimeSpan -> DrainOutcome
    Accounting: unit -> SinkAccounting
}

let synchronousSink () =
    let accounting =
        { Dropped = 0L; Drain = NotApplicable; Transport = "synchronous" }
    {
        Offer = fun _observation -> Admitted
        Close = ignore
        Drain = fun _timeout -> NotApplicable
        Accounting = fun () -> accounting
    }

let describeDrainOutcome (outcome: DrainOutcome) : string =
    match outcome with
    | NotApplicable -> "NotApplicable"
    | Drained count -> sprintf "Drained(%d)" count
    | CutShort (written, remaining) -> sprintf "CutShort(%d,%d)" written remaining
    | WriterFailed (reason, written) -> sprintf "WriterFailed(%s,%d)" reason written

/// The compile thread is recorded for attribution, not for filtering. Events
/// from worker threads are kept with ThreadAllocatedBytes = ValueNone so a
/// worker's counter is never mixed into compile-thread pass measurements.
/// Optional diagnostic sink drops are counted in `Dropped` without failing
/// budget evaluation, because the lossless in-memory stream already retained
/// every stamped observation; unexpected sink exceptions still record
/// `CaptureFailureEvent`, and `OperationCanceledException` always propagates.
type ObservationCapture(compileThreadId: int, sink: ObservationSink) =
    let invocation = Guid.NewGuid()
    let started = Stopwatch.GetTimestamp()
    let gate = obj()
    let items = ResizeArray<StampedObservation>()
    let mutable sequence = 0L
    let mutable dropped = 0L

    member _.Invocation = invocation
    member _.CompileThreadId = compileThreadId
    member _.Dropped = lock gate (fun () -> dropped)

    member _.Record event =
        lock gate (fun () ->
            let executingThread = Thread.CurrentThread.ManagedThreadId
            let onCompileThread = executingThread = compileThreadId
            let tickBefore = Stopwatch.GetTimestamp()
            let bytesBefore = GC.GetAllocatedBytesForCurrentThread()
            sequence <- sequence + 1L
            let initial = {
                Invocation = invocation
                Sequence = sequence
                MonotonicTicks = tickBefore - started
                ThreadId = executingThread
                OnCompileThread = onCompileThread
                ThreadAllocatedBytes = if onCompileThread then ValueSome bytesBefore else ValueNone
                ProducerOverheadTicks = 0L
                ProducerOverheadBytes = 0L
                Event = event
            }

            let outcome =
                try Ok (sink.Offer initial)
                with
                | :? OperationCanceledException -> reraise ()
                | error -> Error ("Observation sink threw: " + error.Message)

            // The same thread ran the offer, so this delta is a real segment.
            let tickAfter = Stopwatch.GetTimestamp()
            let bytesAfter = GC.GetAllocatedBytesForCurrentThread()

            items.Add {
                initial with
                    ProducerOverheadTicks = tickAfter - tickBefore
                    ProducerOverheadBytes = max 0L (bytesAfter - bytesBefore)
            }

            match outcome with
            | Ok Admitted -> ()
            | Ok (Dropped _reason) ->
                // The in-memory acceptance stream retained the observation; count
                // the downstream sink drop in telemetry without failing the budget.
                dropped <- dropped + 1L
            | Error reason ->
                dropped <- dropped + 1L
                sequence <- sequence + 1L
                items.Add {
                    initial with
                        Sequence = sequence
                        ProducerOverheadTicks = tickAfter - tickBefore
                        ProducerOverheadBytes = max 0L (bytesAfter - bytesBefore)
                        Event = CaptureFailureEvent reason })

    member _.CloseAndDrain(reason: CloseReason, timeout: TimeSpan) : SinkAccounting =
        sink.Close reason
        let drainOutcome = sink.Drain timeout
        let reported = sink.Accounting()
        let totalDropped = lock gate (fun () -> max reported.Dropped dropped)
        {
            Dropped = totalDropped
            Drain = drainOutcome
            Transport = reported.Transport
        }

    member _.Observations = lock gate (fun () -> items |> Seq.toList)

    /// Events offered by a producer other than the compile thread, kept for audit.
    member _.OffThreadObservations =
        lock gate (fun () -> items |> Seq.toList |> List.filter (fun observation -> not observation.OnCompileThread))

/// Thread-safe Zone B host observer: the invocation-local set of solver
/// executables this compile resolved, plus the capture that counts real child
/// process starts.
type SolverSpawnObserver(capture: ObservationCapture option, initialPaths: string seq) =
    let gate = obj()
    let paths = System.Collections.Generic.HashSet<string>(initialPaths, StringComparer.Ordinal)

    member _.Capture = capture
    member _.AddSolverPath(path: string) =
        if not (String.IsNullOrWhiteSpace path) then
            lock gate (fun () -> paths.Add path |> ignore)
    member _.ContainsSolverPath(path: string) =
        lock gate (fun () -> paths.Contains path)

let emptyObserver () : SolverSpawnObserver = SolverSpawnObserver(None, Seq.empty)
