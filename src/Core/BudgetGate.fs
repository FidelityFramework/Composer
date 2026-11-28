/// Deterministic budget evaluation and the closed schemaVersion:1 receipt shape.
/// Core evaluation (`evaluate`, `scalePair`, `parseReceiptJson`) operates on
/// already-stamped observations without reading environment variables or ambient GC;
/// Zone B host helpers canonicalize target paths and write receipts to disk.
module Core.BudgetGate

open System
open System.Diagnostics
open System.IO
open Fidelity.Data.JSON
open Core.Observation
module J = Core.JsonEncoding

type BudgetPolicy = {
    Enabled: bool
    Target: string
    Cvc5SpawnLimit: int
    ScalingRatioLimit: float
    ProjectionLimits: Map<ProjectionOwner, int>
    UniqueObligations: int
    /// Per-phase allocation ceilings (bytes), e.g., baseline * 1.15.
    PhaseAllocationLimits: Map<string, int64>
    /// Optional single ceiling applied to every measured phase.
    PhaseAllocationLimit: int64 option
    /// Optional per-nanopass duration ceiling (ms) per #192#11173.
    PassDurationLimitMs: float option
}

type BudgetCounters = {
    PlatformResolutionReads: int
    PlatformDescriptorsCalls: int
    NumericProjectionCalls: int
    MemoryProjectionCalls: int
    SpatialProjectionCalls: int
    BoundaryProjectionCalls: int
    WitnessSegmentationCalls: int
    SpatialExecuted: bool
    RootCensusObserved: bool
    HardwareModules: int
    KernelModules: int
    ProjectionCoverageScope: string
    Cvc5Spawns: int
    Cvc5SpawnsByPhase: Map<string, int>
    Cvc5SpawnCoverage: string
    UniqueObligations: int
    IncompletePhaseSpans: int
    CaptureFailures: int
    NativeExitCode: int option
    NativePeakRssBytes: int64 option
    CompilePeakRssBytes: int64
}

type ScalingPass = {
    Pass: string
    Alloc1xBytes: int64
    Alloc4xBytes: int64
    Slope: float
    Measurable: bool
}

type BudgetReceipt = {
    SchemaVersion: int
    NativeExitCode: int option
    CompileExitCode: int
    PhaseAllocBytes: Map<string, int64>
    PassAllocBytes: Map<string, int64>
    PlatformResolutionReads: int
    PlatformDescriptorsCalls: int
    NumericProjectionCalls: int
    MemoryProjectionCalls: int
    SpatialProjectionCalls: int
    BoundaryProjectionCalls: int
    WitnessSegmentationCalls: int
    SpatialExecuted: bool
    HardwareModules: int
    KernelModules: int
    Cvc5Spawns: int
    UniqueObligations: int
    NativePeakRssBytes: int64 option
    CompilePeakRssBytes: int64
    Accepted: bool
    Breaches: string list
    Transport: string
    Drain: string
    Dropped: int64
}

type BudgetVerdict = {
    Accepted: bool
    Breaches: string list
    Counters: BudgetCounters
    ScalingPasses: ScalingPass list
    PhaseAllocBytes: Map<string, int64>
    PassAllocBytes: Map<string, int64>
    PassTimingsMs: Map<string, float>
    ProducerOverheadBytes: int64
    ProducerOverheadTicks: int64
    Observations: int64
}

let private helloWorldSuffix =
    [ "samples"; "console"; "FidelityHelloWorld"; "01_HelloWorldDirect"; "HelloWorld.fidproj" ]

let private matchesHelloWorldSuffix (path: string) : bool =
    let segments =
        path.Split([| Path.DirectorySeparatorChar; Path.AltDirectorySeparatorChar |], StringSplitOptions.RemoveEmptyEntries)
        |> Array.filter (fun seg -> seg <> ".")
        |> Array.toList
    let tailLen = List.length helloWorldSuffix
    if List.length segments < tailLen then false
    else
        segments
        |> List.skip (List.length segments - tailLen)
        |> List.forall2 (fun actual expected -> String.Equals(actual, expected, StringComparison.Ordinal)) helloWorldSuffix

/// Canonical sample-path match for `samples/console/FidelityHelloWorld/01_HelloWorldDirect/HelloWorld.fidproj`.
/// Resolves relative paths and `..` segments against the current working directory so
/// `composer compile HelloWorld.fidproj`, `./HelloWorld.fidproj`, and `../01_HelloWorldDirect/HelloWorld.fidproj`
/// receive the same policy as the absolute path, while unrelated `/other/01_HelloWorldDirect/HelloWorld.fidproj`
/// does not inherit the cap of 4.
let isHelloWorldDirectTarget (target: string) : bool =
    if String.IsNullOrWhiteSpace target then false
    else
        let segments =
            target.Split([| Path.DirectorySeparatorChar; Path.AltDirectorySeparatorChar |], StringSplitOptions.RemoveEmptyEntries)
            |> Array.filter (fun seg -> seg <> ".")
            |> Array.toList
        let hasParent = segments |> List.exists (fun seg -> seg = "..")
        if not hasParent && matchesHelloWorldSuffix target then true
        elif hasParent || not (Path.IsPathRooted target) then
            try matchesHelloWorldSuffix (Path.GetFullPath target)
            with
            | :? OperationCanceledException -> reraise ()
            | _ -> false
        else false

/// Initial Phase 0.5 per-phase allocation baselines on `01_HelloWorldDirect`
/// captured under `#192` instrumentation on `Composer@cdc1553` / `clef@2034d4b`
/// (`Composer@cdc1553` predates `CLEF_BUDGET_GATE=1`). Enforces wiki §3 Layer A
/// (+15% ceiling derived directly from these baselines) while Phase 1-3 recovery
/// ratchets them down.
let helloWorldPhaseAllocationBaselines : Map<string, int64> =
    Map.ofList [
        "FrontEnd", 33_453_273_720L
        "FrontEnd.Publication", 2_672L
        "FrontEnd.ProofDischarge", 2_831_456L
        "MiddleEnd", 198_025_272L
        "BackEnd.MLIRLower", 148_168L
        "BackEnd.Link", 148_816L
    ]

let private withFifteenPercentMargin (baselineBytes: int64) : int64 =
    baselineBytes + (baselineBytes * 15L) / 100L

let helloWorldPhaseAllocationLimits : Map<string, int64> =
    helloWorldPhaseAllocationBaselines
    |> Map.map (fun _ baseline -> withFifteenPercentMargin baseline)

/// The `cvc5` launch budget for one compilation. `01_HelloWorldDirect/HelloWorld.fidproj`
/// carries the literal whole-run cap of four from #192; every other target is bounded by
/// the number of distinct obligations it must discharge, in 64-query batches, with
/// one identification and one solve per batch. Uses overflow-safe ceiling division.
let cvc5SpawnLimit (target: string) (uniqueObligations: int) : int =
    if isHelloWorldDirectTarget target then 4
    elif uniqueObligations <= 0 then 0
    else (1 + (uniqueObligations - 1) / 64) * 2

let defaultPolicy (target: string) (enabled: bool) : BudgetPolicy =
    {
        Enabled = enabled
        Target = target
        Cvc5SpawnLimit = cvc5SpawnLimit target 0
        ScalingRatioLimit = 6.0
        ProjectionLimits =
            Map.ofList [
                ProjectionOwner.PlatformReading, 1
                ProjectionOwner.PlatformDescriptors, 1
                ProjectionOwner.Numeric, 1
                ProjectionOwner.Memory, 1
                ProjectionOwner.Spatial, 1
                ProjectionOwner.Boundary, 1
                ProjectionOwner.WitnessSegmentation, 1
            ]
        UniqueObligations = 0
        PhaseAllocationLimits =
            if isHelloWorldDirectTarget target then helloWorldPhaseAllocationLimits else Map.empty
        PhaseAllocationLimit = None
        PassDurationLimitMs = None
    }

let private findOr (fallback: 'a) (map: Map<'k, 'a>) (key: 'k) : 'a =
    match Map.tryFind key map with
    | Some value -> value
    | None -> fallback

let private countProjection (owner: ProjectionOwner) (observations: StampedObservation list) : int =
    observations
    |> List.sumBy (fun observation ->
        match observation.Event with
        | ProjectionComputedEvent countedOwner when countedOwner = owner -> 1
        | _ -> 0)

let private solverSpawnEvents (observations: StampedObservation list) : int =
    observations
    |> List.sumBy (fun observation ->
        match observation.Event with
        | SolverProcessStartedEvent _ -> 1
        | _ -> 0)

let private rootCensusFrom (observations: StampedObservation list) : bool * int * int =
    observations
    |> List.fold (fun (seen, hw, kn) observation ->
        match observation.Event with
        | RootCensusEvent (hardware, kernels) -> true, hardware, kernels
        | _ -> seen, hw, kn) (false, 0, 0)

let private projectionCounters (policy: BudgetPolicy) (observations: StampedObservation list) : BudgetCounters =
    let censusSeen, hwModules, knModules = rootCensusFrom observations
    let nativePeak =
        observations
        |> List.fold (fun acc observation ->
            match observation.Event with
            | NativeExitEvent { PeakRssBytes = Some rss } ->
                match acc with
                | None -> Some rss
                | Some prev -> Some (max prev rss)
            | _ -> acc) None
    {
        PlatformResolutionReads = countProjection ProjectionOwner.PlatformReading observations
        PlatformDescriptorsCalls = countProjection ProjectionOwner.PlatformDescriptors observations
        NumericProjectionCalls = countProjection ProjectionOwner.Numeric observations
        MemoryProjectionCalls = countProjection ProjectionOwner.Memory observations
        SpatialProjectionCalls = countProjection ProjectionOwner.Spatial observations
        BoundaryProjectionCalls = countProjection ProjectionOwner.Boundary observations
        WitnessSegmentationCalls = countProjection ProjectionOwner.WitnessSegmentation observations
        SpatialExecuted =
            observations
            |> List.exists (fun observation ->
                match observation.Event with
                | ProjectionComputedEvent ProjectionOwner.Spatial -> true
                | _ -> false)
        RootCensusObserved = censusSeen
        HardwareModules = hwModules
        KernelModules = knModules
        ProjectionCoverageScope = "driver-path"
        Cvc5Spawns = solverSpawnEvents observations
        Cvc5SpawnsByPhase =
            observations
            |> List.fold (fun acc observation ->
                match observation.Event with
                | SolverProcessStartedEvent started -> Map.add started.Phase (findOr 0 acc started.Phase + 1) acc
                | _ -> acc) Map.empty
        Cvc5SpawnCoverage = "composer-proof-dispatch"
        UniqueObligations = policy.UniqueObligations
        IncompletePhaseSpans =
            observations
            |> List.sumBy (fun observation ->
                match observation.Event with
                | SpanIncompleteEvent _ -> 1
                | _ -> 0)
        CaptureFailures =
            observations
            |> List.sumBy (fun observation ->
                match observation.Event with
                | CaptureFailureEvent _ -> 1
                | _ -> 0)
        NativeExitCode =
            observations
            |> List.tryPick (fun observation ->
                match observation.Event with
                | NativeExitEvent execution -> Some execution.ExitCode
                | _ -> None)
        NativePeakRssBytes = nativePeak
        CompilePeakRssBytes =
            observations
            |> List.fold (fun acc observation ->
                match observation.Event with
                | CompilePeakRssEvent rss -> max acc rss
                | _ -> acc) 0L
    }

let private phaseAllocationMap (observations: StampedObservation list) : Map<string, int64> =
    observations
    |> List.fold (fun acc observation ->
        match observation.Event with
        | PhaseAllocationEvent phase ->
            let delta = max 0L (phase.EndBytes - phase.StartBytes)
            Map.add phase.Name (findOr 0L acc phase.Name + delta) acc
        | _ -> acc) Map.empty

type private PassAnomaly =
    | PassThreadSwitch of name: string * startThread: int * endThread: int
    | PassOffCompileThread of name: string * threadId: int

/// Clef emits each Pass marker when that pass completes (after an initial
/// baseline marker). The allocation and monotonic-tick deltas between
/// consecutive pass boundaries belong to the completing (second) pass when both
/// markers ran on the compile thread. Cross-thread or off-compile-thread pass
/// pairs are returned explicitly so evaluation refuses them rather than
/// silently dropping or borrowing worker counters.
let private passMeasurements (observations: StampedObservation list) : Map<string, int64> * Map<string, float> * PassAnomaly list =
    let passObservations =
        observations
        |> List.choose (fun observation ->
            match observation.Event with
            | PassEvent name -> Some (name, observation.ThreadId, observation.ThreadAllocatedBytes, observation.MonotonicTicks)
            | _ -> None)
    passObservations
    |> List.pairwise
    |> List.fold (fun (allocs, timings, anomalies) pair ->
        let (_, prevThread, lower, prevTicks) = fst pair
        let (currName, currThread, upper, currTicks) = snd pair
        let elapsedMs =
            if currTicks >= prevTicks then float (currTicks - prevTicks) * 1000.0 / float Stopwatch.Frequency
            else 0.0
        let nextTimings = Map.add currName (findOr 0.0 timings currName + elapsedMs) timings
        if prevThread <> currThread then
            allocs, nextTimings, PassThreadSwitch (currName, prevThread, currThread) :: anomalies
        else
            match lower, upper with
            | ValueSome before, ValueSome after when after >= before ->
                Map.add currName (findOr 0L allocs currName + (after - before)) allocs, nextTimings, anomalies
            | ValueNone, _ | _, ValueNone ->
                allocs, nextTimings, PassOffCompileThread (currName, currThread) :: anomalies
            | _ -> allocs, nextTimings, anomalies) (Map.empty, Map.empty, [])
    |> fun (allocs, timings, anomalies) -> allocs, timings, List.rev anomalies

let private scalingPasses (observations: StampedObservation list) : ScalingPass list =
    observations
    |> List.choose (fun observation ->
        match observation.Event with
        | ScalePairEvent pair ->
            let measurable = pair.Scale1xAllocBytes > 0L
            Some { Pass = pair.Pass; Alloc1xBytes = pair.Scale1xAllocBytes; Alloc4xBytes = pair.Scale4xAllocBytes; Slope = (if measurable then float pair.Scale4xAllocBytes / float pair.Scale1xAllocBytes else Double.NaN); Measurable = measurable }
        | _ -> None)

/// Build the measured Scale_1x/Scale_4x pair from two recorded compilations.
/// An empty measurement, a phase missing from either side, or a zero denominator
/// is a refusal: it is never reported as a slope of 0.0.
let scalePair (label: string) (oneX: Map<string, int64>) (fourX: Map<string, int64>) : Result<ScalingPass list, string> =
    if Map.isEmpty oneX then Error (sprintf "%s: the Scale_1x side recorded no measured allocation" label)
    elif Map.isEmpty fourX then Error (sprintf "%s: the Scale_4x side recorded no measured allocation" label)
    else
        oneX
        |> Map.toList
        |> List.fold (fun acc (name, oneBytes) ->
            acc
            |> Result.bind (fun passes ->
                match Map.tryFind name fourX with
                | None -> Error (sprintf "%s: %s is measured in Scale_1x but absent from Scale_4x" label name)
                | Some fourBytes ->
                    if oneBytes <= 0L then
                        Error (sprintf "%s: %s has a zero Scale_1x denominator; the slope is not measurable" label name)
                    else Ok (passes @ [ { Pass = name; Alloc1xBytes = oneBytes; Alloc4xBytes = fourBytes; Slope = float fourBytes / float oneBytes; Measurable = true } ]))
            ) (Ok [])
        |> Result.bind (fun passes ->
            fourX
            |> Map.toList
            |> List.fold (fun acc (name, _) ->
                acc |> Result.bind (fun passes ->
                    if List.exists (fun pass -> pass.Pass = name) passes then Ok passes
                    else Error (sprintf "%s: %s is measured in Scale_4x but absent from Scale_1x" label name))) (Ok passes))
        |> Result.map (fun passes -> passes |> List.sortBy _.Pass)

/// Build the measured Scale_1x/Scale_4x pair while also refusing any expected
/// phase or pass name omitted from both runs (preventing silent measurement drops).
let scalePairRequired (label: string) (requiredNames: string list) (oneX: Map<string, int64>) (fourX: Map<string, int64>) : Result<ScalingPass list, string> =
    let missingFromBoth =
        requiredNames
        |> List.filter (fun name -> not (Map.containsKey name oneX) && not (Map.containsKey name fourX))
    match missingFromBoth with
    | first :: _ ->
        Error (sprintf "%s: required measurement '%s' is absent from both Scale_1x and Scale_4x" label first)
    | [] -> scalePair label oneX fourX

let private ownerName (owner: ProjectionOwner) : string =
    match owner with
    | ProjectionOwner.PlatformReading -> "PlatformReading"
    | ProjectionOwner.PlatformDescriptors -> "PlatformDescriptors"
    | ProjectionOwner.Numeric -> "Numeric"
    | ProjectionOwner.Memory -> "Memory"
    | ProjectionOwner.Spatial -> "Spatial"
    | ProjectionOwner.Boundary -> "Boundary"
    | ProjectionOwner.WitnessSegmentation -> "WitnessSegmentation"

let private mapToObject (encode: 'a -> JsonValue) (values: Map<'k, 'a>) : JsonValue =
    values
    |> Map.toList
    |> List.map (fun (key, value) -> (string key, encode value))
    |> J.object

let evaluate (policy: BudgetPolicy) (observations: StampedObservation list) : BudgetVerdict =
    let counters = projectionCounters policy observations
    let phaseAlloc = phaseAllocationMap observations
    let passAlloc, passTimings, passAnomalies = passMeasurements observations
    let passes = scalingPasses observations
    let producerOverhead = observations |> List.sumBy (fun o -> o.ProducerOverheadBytes)
    let producerOverheadTicks = observations |> List.sumBy (fun o -> o.ProducerOverheadTicks)

    let breaches =
        [
            for (owner, limit) in Map.toList policy.ProjectionLimits do
                let count = countProjection owner observations
                if count > limit then
                    yield sprintf "ProjectionCountExceeded(%s): %d observed calls exceed limit %d" (ownerName owner) count limit

            // Spatial settlement is governed strictly by the observed RootCensus stream.
            if counters.SpatialProjectionCalls > 0 then
                if not counters.RootCensusObserved then
                    yield sprintf "MissingRootCensus(Spatial): %d spatial projection calls observed with no RootCensus event" counters.SpatialProjectionCalls
                elif counters.HardwareModules = 0 && counters.KernelModules = 0 then
                    yield sprintf "SpatialProjectionOnAbsentModules(Spatial): %d spatial projection calls with hardwareModules=0 and kernelModules=0; the limit is 0" counters.SpatialProjectionCalls

            if counters.Cvc5Spawns > policy.Cvc5SpawnLimit then
                yield sprintf "SolverSpawnCapExceeded: %d cvc5 spawns exceed limit %d" counters.Cvc5Spawns policy.Cvc5SpawnLimit

            for pass in passes do
                if not pass.Measurable then
                    yield sprintf "ScalingRatioUnmeasurable(%s): Scale_1x recorded %d bytes; a zero denominator is refused rather than reported as 0.0" pass.Pass pass.Alloc1xBytes
                elif pass.Slope > policy.ScalingRatioLimit then
                    yield sprintf "ScalingRatioExceeded(%s): Scale_4x / Scale_1x = %.3f exceeds limit %.3f" pass.Pass pass.Slope policy.ScalingRatioLimit

            for anomaly in passAnomalies do
                match anomaly with
                | PassThreadSwitch (passName, startThread, endThread) ->
                    yield sprintf "PassSpanThreadSwitch(%s): pass spanned threads %d -> %d; its allocation is not measurable" passName startThread endThread
                | PassOffCompileThread (passName, threadId) ->
                    yield sprintf "PassSpanUnmeasurable(%s): pass observed off the compile thread (thread %d); its allocation is not measurable" passName threadId

            for span in observations do
                match span.Event with
                | SpanIncompleteEvent incomplete ->
                    if incomplete.Reason = "the timing session was already complete" then
                        yield sprintf "LatePhaseSpan(%s): the span opened on thread %d after the timing session was complete; its allocation is not measurable" incomplete.Name incomplete.StartThread
                    else
                        yield sprintf "PhaseSpanThreadSwitch(%s): the span opened on thread %d and closed on thread %d (%s); its allocation is not measurable" incomplete.Name incomplete.StartThread incomplete.EndThread incomplete.Reason
                | CaptureFailureEvent reason ->
                    yield sprintf "ObservationCaptureFailure: budget evidence was dropped: %s" reason
                | _ -> ()

            for (phase, limit) in Map.toList policy.PhaseAllocationLimits do
                match Map.tryFind phase phaseAlloc with
                | None ->
                    yield sprintf "PhaseAllocationUnmeasured(%s): required phase allocation was not measured" phase
                | Some allocated when allocated > limit ->
                    yield sprintf "PhaseAllocationExceeded(%s): %d bytes exceed baseline limit %d" phase allocated limit
                | Some _ -> ()

            for (phase, allocated) in Map.toList phaseAlloc do
                match policy.PhaseAllocationLimit with
                | Some limit when allocated > limit ->
                    yield sprintf "PhaseAllocationExceeded(%s): %d bytes exceed limit %d" phase allocated limit
                | _ -> ()

            match policy.PassDurationLimitMs with
            | Some maxMs ->
                for (passName, elapsedMs) in Map.toList passTimings do
                    if elapsedMs > maxMs then
                        yield sprintf "PassDurationExceeded(%s): %.3f ms exceeds limit %.3f ms" passName elapsedMs maxMs
            | None -> ()
        ]

    {
        Accepted = List.isEmpty breaches
        Breaches = breaches
        Counters = counters
        ScalingPasses = passes
        PhaseAllocBytes = phaseAlloc
        PassAllocBytes = passAlloc
        PassTimingsMs = passTimings
        ProducerOverheadBytes = producerOverhead
        ProducerOverheadTicks = producerOverheadTicks
        Observations = int64 (List.length observations)
    }

let private requireNonNegativeInt (fieldName: string) (value: int64) : Result<int, string> =
    if value < 0L then Error (sprintf "%s: counter must be a non-negative integer, got %d" fieldName value)
    elif value > int64 Int32.MaxValue then Error (sprintf "%s: value %d exceeds int32 range" fieldName value)
    else Ok (int value)

let private requireNonNegativeInt64 (fieldName: string) (value: int64) : Result<int64, string> =
    if value < 0L then Error (sprintf "%s: value must be non-negative, got %d" fieldName value)
    else Ok value

let private requireIntField (fieldName: string) (parent: JsonValue) : Result<int64, string> =
    J.tryField fieldName parent
    |> Result.mapError (fun err -> sprintf "%s: %s" fieldName err)
    |> Result.bind (fun value ->
        J.tryAsInt64 value
        |> Result.mapError (fun err -> sprintf "%s: %s" fieldName err))

let private requireBoolField (fieldName: string) (parent: JsonValue) : Result<bool, string> =
    J.tryField fieldName parent
    |> Result.mapError (fun err -> sprintf "%s: %s" fieldName err)
    |> Result.bind (fun value ->
        J.tryAsBoolean value
        |> Result.mapError (fun err -> sprintf "%s: %s" fieldName err))

let private requireStringField (fieldName: string) (parent: JsonValue) : Result<string, string> =
    J.tryField fieldName parent
    |> Result.mapError (fun err -> sprintf "%s: %s" fieldName err)
    |> Result.bind (fun value ->
        match value with
        | JsonValue.String text -> Ok text
        | _ -> Error (sprintf "%s: expected a JSON string" fieldName))

let private optionalNullableInt64Field (fieldName: string) (parent: JsonValue) : Result<int64 option, string> =
    match J.tryField fieldName parent with
    | Error _ -> Ok None
    | Ok JsonValue.Null -> Ok None
    | Ok value ->
        J.tryAsInt64 value
        |> Result.mapError (fun err -> sprintf "%s: %s" fieldName err)
        |> Result.map Some

let private allocationField name root =
    match J.tryField name root with
    | Error reason -> Error (sprintf "%s: %s" name reason)
    | Ok (JsonValue.Object fields) ->
        fields
        |> List.fold (fun acc (key, value) ->
            match acc with
            | Error reason -> Error reason
            | Ok map ->
                J.tryAsInt64 value
                |> Result.mapError (fun err -> sprintf "%s.%s: %s" name key err)
                |> Result.bind (requireNonNegativeInt64 (sprintf "%s.%s" name key))
                |> Result.map (fun bytes -> Map.add key bytes map)) (Ok Map.empty)
    | Ok _ -> Error (sprintf "%s: expected a JSON object" name)

type private ResultBuilder() =
    member _.Bind(m, f) = Result.bind f m
    member _.Return(x) = Ok x
    member _.ReturnFrom(m) = m

let private result = ResultBuilder()

let parseReceiptJson text : Result<BudgetReceipt, string> =
    result {
        let! root = J.tryParse text
        match root with
        | JsonValue.Object _ ->
            let requireObject name =
                J.tryField name root
                |> Result.mapError (fun err -> sprintf "%s: %s" name err)
                |> Result.bind (function JsonValue.Object _ as obj -> Ok obj | _ -> Error (sprintf "%s: expected a JSON object" name))
            let! countersObj = requireObject "counters"
            let! budgetObj = requireObject "budget"
            let! telemetryObj = requireObject "telemetry"
            let! phaseAlloc = allocationField "phaseAllocBytes" root
            let! passAlloc = allocationField "passAllocBytes" root
            let! schema = requireIntField "schemaVersion" root
            if schema <> 1L then
                return! Error (sprintf "schemaVersion: expected 1, got %d" schema)
            else
            let! nativeOpt = optionalNullableInt64Field "nativeExitCode" root
            let! nativeCode =
                match nativeOpt with
                | None -> Ok None
                | Some v when v < int64 Int32.MinValue || v > int64 Int32.MaxValue ->
                    Error (sprintf "nativeExitCode: value %d exceeds int32 range" v)
                | Some v -> Ok (Some (int v))
            let! compileVal = requireIntField "compileExitCode" root
            let! compileCode =
                if compileVal < int64 Int32.MinValue || compileVal > int64 Int32.MaxValue then
                    Error (sprintf "compileExitCode: value %d exceeds int32 range" compileVal)
                else Ok (int compileVal)
            let! platform = requireIntField "platformResolutionReads" countersObj |> Result.bind (requireNonNegativeInt "platformResolutionReads")
            let! descriptors = requireIntField "platformDescriptorsCalls" countersObj |> Result.bind (requireNonNegativeInt "platformDescriptorsCalls")
            let! numeric = requireIntField "numericProjectionCalls" countersObj |> Result.bind (requireNonNegativeInt "numericProjectionCalls")
            let! memory = requireIntField "memoryProjectionCalls" countersObj |> Result.bind (requireNonNegativeInt "memoryProjectionCalls")
            let! spatial = requireIntField "spatialProjectionCalls" countersObj |> Result.bind (requireNonNegativeInt "spatialProjectionCalls")
            let! boundary = requireIntField "boundaryProjectionCalls" countersObj |> Result.bind (requireNonNegativeInt "boundaryProjectionCalls")
            let! witnessSeg = requireIntField "witnessSegmentationCalls" countersObj |> Result.bind (requireNonNegativeInt "witnessSegmentationCalls")
            let! spatialExecuted = requireBoolField "spatialExecuted" countersObj
            let! hardware = requireIntField "hardwareModules" countersObj |> Result.bind (requireNonNegativeInt "hardwareModules")
            let! kernel = requireIntField "kernelModules" countersObj |> Result.bind (requireNonNegativeInt "kernelModules")
            let! cvc5 = requireIntField "cvc5Spawns" countersObj |> Result.bind (requireNonNegativeInt "cvc5Spawns")
            let! obligations = requireIntField "uniqueObligations" countersObj |> Result.bind (requireNonNegativeInt "uniqueObligations")
            let! nativeRssOpt = optionalNullableInt64Field "nativePeakRssBytes" telemetryObj
            let! nativeRss =
                match nativeRssOpt with
                | None -> Ok None
                | Some v -> requireNonNegativeInt64 "nativePeakRssBytes" v |> Result.map Some
            let! compileRss = requireIntField "compilePeakRssBytes" telemetryObj |> Result.bind (requireNonNegativeInt64 "compilePeakRssBytes")
            let! transport = requireStringField "transport" telemetryObj
            let! drain = requireStringField "drain" telemetryObj
            let! dropped = requireIntField "dropped" telemetryObj |> Result.bind (requireNonNegativeInt64 "dropped")
            let! accepted = requireBoolField "accepted" budgetObj
            let! breachNames =
                match J.tryField "breaches" budgetObj with
                | Ok (JsonValue.Array rows) ->
                    rows
                    |> List.fold (fun acc row ->
                        match acc with
                        | Error reason -> Error reason
                        | Ok names ->
                            match row with
                            | JsonValue.String text -> Ok (names @ [text])
                            | _ -> Error "breaches: expected a string element") (Ok [])
                | Ok _ -> Error "breaches: expected a JSON array"
                | Error reason -> Error (sprintf "breaches: %s" reason)
            return {
                SchemaVersion = 1
                NativeExitCode = nativeCode
                CompileExitCode = compileCode
                PhaseAllocBytes = phaseAlloc
                PassAllocBytes = passAlloc
                PlatformResolutionReads = platform
                PlatformDescriptorsCalls = descriptors
                NumericProjectionCalls = numeric
                MemoryProjectionCalls = memory
                SpatialProjectionCalls = spatial
                BoundaryProjectionCalls = boundary
                WitnessSegmentationCalls = witnessSeg
                SpatialExecuted = spatialExecuted
                HardwareModules = hardware
                KernelModules = kernel
                Cvc5Spawns = cvc5
                UniqueObligations = obligations
                NativePeakRssBytes = nativeRss
                CompilePeakRssBytes = compileRss
                Accepted = accepted
                Breaches = breachNames
                Transport = transport
                Drain = drain
                Dropped = dropped
            }
        | _ -> return! Error "Expected a JSON object for the budget receipt."
    }

let private receiptJson (policy: BudgetPolicy) (verdict: BudgetVerdict) (nativeExitCode: int option) (compileExitCode: int) (accounting: SinkAccounting) (timing: Core.Timing.TimingSession option) : JsonValue =
    let phaseTimings =
        timing
        |> Option.map (fun session ->
            session.Phases
            |> List.fold (fun acc phase -> Map.add phase.Name (findOr 0.0 acc phase.Name + phase.ElapsedMs) acc) Map.empty)
        |> Option.defaultValue Map.empty

    let totalAllocBytes =
        verdict.PhaseAllocBytes |> Map.toList |> List.fold (fun acc (_, value) -> acc + value) 0L
    let scale1xAllocBytes = verdict.ScalingPasses |> List.fold (fun acc pass -> acc + pass.Alloc1xBytes) 0L
    let scale4xAllocBytes = verdict.ScalingPasses |> List.fold (fun acc pass -> acc + pass.Alloc4xBytes) 0L
    let measurableSlopes = verdict.ScalingPasses |> List.filter _.Measurable
    let scalingSlopeJson =
        if List.isEmpty measurableSlopes then JsonValue.Null
        else J.number (measurableSlopes |> List.map _.Slope |> List.max)
    let nativeExitJson =
        match nativeExitCode with
        | Some code -> J.integer code
        | None -> JsonValue.Null
    let nativePeakRssJson =
        match verdict.Counters.NativePeakRssBytes with
        | Some bytes -> J.int64 bytes
        | None -> JsonValue.Null

    J.object [
        ("schemaVersion", J.integer 1)
        ("target", J.text policy.Target)
        ("nativeExitCode", nativeExitJson)
        ("compileExitCode", J.integer compileExitCode)
        ("totalAllocBytes", J.int64 totalAllocBytes)
        ("phaseTimingsMs", mapToObject J.number phaseTimings)
        ("passTimingsMs", mapToObject J.number verdict.PassTimingsMs)
        ("phaseAllocBytes", mapToObject J.int64 verdict.PhaseAllocBytes)
        ("passAllocBytes", mapToObject J.int64 verdict.PassAllocBytes)
        ("counters", J.object [
            ("platformResolutionReads", J.integer verdict.Counters.PlatformResolutionReads)
            ("platformDescriptorsCalls", J.integer verdict.Counters.PlatformDescriptorsCalls)
            ("numericProjectionCalls", J.integer verdict.Counters.NumericProjectionCalls)
            ("memoryProjectionCalls", J.integer verdict.Counters.MemoryProjectionCalls)
            ("spatialProjectionCalls", J.integer verdict.Counters.SpatialProjectionCalls)
            ("boundaryProjectionCalls", J.integer verdict.Counters.BoundaryProjectionCalls)
            ("witnessSegmentationCalls", J.integer verdict.Counters.WitnessSegmentationCalls)
            ("spatialExecuted", J.boolean verdict.Counters.SpatialExecuted)
            ("hardwareModules", J.integer verdict.Counters.HardwareModules)
            ("kernelModules", J.integer verdict.Counters.KernelModules)
            ("projectionCoverage", J.object [
                ("scope", J.text verdict.Counters.ProjectionCoverageScope)
                // Never guessed: the host does not enumerate legacy projection
                // sites, so it reports the absence of a measurement.
                ("legacySites", J.text "not measured")
            ])
            ("cvc5Spawns", J.integer verdict.Counters.Cvc5Spawns)
            ("cvc5SpawnsByPhase", mapToObject J.integer verdict.Counters.Cvc5SpawnsByPhase)
            ("cvc5SpawnCoverage", J.text verdict.Counters.Cvc5SpawnCoverage)
            ("uniqueObligations", J.integer verdict.Counters.UniqueObligations)
            ("incompletePhaseSpans", J.integer verdict.Counters.IncompletePhaseSpans)
            ("captureFailures", J.integer verdict.Counters.CaptureFailures)
        ])
        ("scaling", J.object [
            ("scale1xAllocBytes", J.int64 scale1xAllocBytes)
            ("scale4xAllocBytes", J.int64 scale4xAllocBytes)
            ("scalingSlope", scalingSlopeJson)
            ("scalingPasses", J.list (fun pass -> J.object [
                ("pass", J.text pass.Pass)
                ("alloc1xBytes", J.int64 pass.Alloc1xBytes)
                ("alloc4xBytes", J.int64 pass.Alloc4xBytes)
                ("slope", if pass.Measurable then J.number pass.Slope else JsonValue.Null)
                ("measurable", J.boolean pass.Measurable)
            ]) verdict.ScalingPasses)
        ])
        ("telemetry", J.object [
            ("transport", J.text accounting.Transport)
            ("dropped", J.int64 accounting.Dropped)
            ("drain", J.text (describeDrainOutcome accounting.Drain))
            ("observations", J.int64 verdict.Observations)
            ("producerOverheadBytes", J.int64 verdict.ProducerOverheadBytes)
            ("producerOverheadTicks", J.int64 verdict.ProducerOverheadTicks)
            ("nativePeakRssBytes", nativePeakRssJson)
            ("compilePeakRssBytes", J.int64 verdict.Counters.CompilePeakRssBytes)
        ])
        ("budget", J.object [
            ("accepted", J.boolean verdict.Accepted)
            ("breaches", J.list J.text verdict.Breaches)
        ])
    ]

/// The exit code the host observed for the emitted native artifact. It comes from
/// an actual execution of the artifact, never from the fact that it was written.
let private nativeExitFrom (observations: StampedObservation list) : int option =
    observations
    |> List.tryPick (fun observation ->
        match observation.Event with
        | NativeExitEvent execution -> Some execution.ExitCode
        | _ -> None)

let emitReceipt (path: string) (policy: BudgetPolicy) (nativeExitCode: int option) (compileExitCode: int) (accounting: SinkAccounting) (timing: Core.Timing.TimingSession option) (observations: StampedObservation list) : Result<BudgetVerdict, string> =
    let verdict = evaluate policy observations
    let native = nativeExitCode |> Option.orElse (nativeExitFrom observations)
    try
        let directory = Path.GetDirectoryName path
        if not (String.IsNullOrWhiteSpace directory) then Directory.CreateDirectory directory |> ignore
        File.WriteAllText(path, J.pretty (receiptJson policy verdict native compileExitCode accounting timing))
        Ok verdict
    with
    | :? OperationCanceledException -> reraise ()
    | error ->
        Error (sprintf "budget-receipt.json was not written: %s" error.Message)
