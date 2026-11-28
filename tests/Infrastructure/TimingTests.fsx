#r "../../src/bin/Debug/net10.0/XParsec.dll"
#r "../../src/bin/Debug/net10.0/Fidelity.Data.dll"
#load "../../src/Core/JsonEncoding.fs"
#load "../../src/Core/Observation.fs"
#load "../../src/Core/Timing.fs"

open System
open System.Threading.Tasks
open Core.Timing

let check condition message = if not condition then failwith message
let refuses action =
    try action(); false
    with :? InvalidOperationException -> true

// No compiler output lease: this exercises only the production host timer.
let session = TimingSession(true, ignore)
let first = session.StartPhase("unit", "first segment")
let second = session.StartPhase("unit", "second segment")
check (session.ActiveSpans = 2) "Starting a second phase stopped the first."
check (refuses session.Complete) "A live worker was counted as a completed run."
second.Dispose()
check (session.ActiveSpans = 1) "A span completed a different worker's span."
check (session.Phases |> List.map _.Description = ["second segment"]) "A completed span lost its own identity."
first.Dispose()
first.Dispose()
session.Complete()
check (session.Phases.Length = 2) "Disposing twice duplicated a phase."
check (session.Phases |> List.map _.Description = ["first segment"; "second segment"]) "Observation order was replaced by worker completion order."
check (refuses (fun () -> session.StartPhase("late", "late") |> ignore)) "Completed session accepted new work."
let finishedWall = session.WallElapsedMs
session.Complete()
check (session.WallElapsedMs = finishedWall) "Repeated completion changed the timing sample."

let concurrent = TimingSession(true, ignore)
let other = TimingSession(true, ignore)
let release = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
let ready = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
let mutable started = 0
let counts = obj()
let workers =
    [| for index in 0 .. 31 -> Task.Run(Func<Task>(fun () -> (task {
        use _span = concurrent.StartPhase("segment", string index)
        lock counts (fun () ->
            started <- started + 1
            if started = 32 then ready.SetResult(()))
        do! release.Task
        if index % 2 = 0 then
            use _nested = concurrent.StartPhase("verify", string index)
            () } :> Task))) |]
try
    ready.Task.WaitAsync(TimeSpan.FromSeconds 10.0).GetAwaiter().GetResult()
    check (concurrent.ActiveSpans = 32) "Parallel spans shared a current-phase slot."
    use _other = other.StartPhase("independent", "another compilation")
    check (concurrent.Phases.IsEmpty) "Another compilation altered this session."
finally
    release.TrySetResult(()) |> ignore
Task.WhenAll(workers).WaitAsync(TimeSpan.FromSeconds 10.0).GetAwaiter().GetResult() |> ignore
concurrent.Complete()
other.Complete()
check (concurrent.Phases.Length = 48 && other.Phases.Length = 1) "Concurrent compilation observations were lost or mixed."
check (concurrent.Phases |> List.map _.Id |> Set.ofList |> Set.count = 48) "Concurrent spans reused an identity."
check (concurrent.Phases |> List.forall (fun p -> p.StartOffsetTicks >= 0L && p.ElapsedTicks >= 0L)) "Monotonic duration was negative."

let disabled = silent()
let ignored = disabled.StartPhase("disabled", "disabled")
ignored.Dispose()
disabled.Complete()
check disabled.Phases.IsEmpty "Disabled timing recorded work."
let failed = TimingSession(true, ignore)
try timePhase failed "failed" "failed phase" (fun () -> invalidOp "deliberate")
with :? InvalidOperationException -> ()
failed.Complete()
check (failed.Phases.Length = 1 && failed.ActiveSpans = 0) "A throwing phase left the session active."
let report = System.IO.Path.GetTempFileName()
try
    writeReport report concurrent
    let json = System.IO.File.ReadAllText report |> Core.JsonEncoding.parse
    check ((json |> Core.JsonEncoding.field "Phases" |> Core.JsonEncoding.asArray |> List.length) = 48) "Machine report lost spans."
    check ((json |> Core.JsonEncoding.field "WallElapsedMilliseconds" |> Fidelity.Data.JSON.JsonValue.asNumber) = Some concurrent.WallElapsedMs) "Machine report substituted a span sum for elapsed time."
finally
    System.IO.File.Delete report

let lines = ResizeArray<string>()
let debug = TimingSession(false, ignore, Some lines.Add)
let complete: Result<int, string> = debug.Observe(DebugPhase.CheckedProject, fun () -> Ok 42)
debug.Trace(DebugPhase.ProgramStorage, DebugStatus.Started)
debug.Trace(DebugPhase.ProgramStorage, DebugStatus.Completed)
let refused: Result<int, string> = debug.Observe(DebugPhase.RevisionPublication, fun () -> Error "deliberate")
let interrupted =
    refuses (fun () ->
        debug.Observe(DebugPhase.Witnessing, fun () -> invalidOp "no result") |> ignore)
check (complete = Ok 42 && refused = Error "deliberate" && interrupted) "Debug observations changed the checked result."
check debug.Phases.IsEmpty "Debug observations enabled legacy timing."
let prefix = "[CompilerDebug] "
let events =
    lines |> Seq.map (fun line ->
        check (line.StartsWith prefix) "A debug event lost its stream prefix."
        line.Substring(prefix.Length) |> Core.JsonEncoding.parse) |> Seq.toList
let textField name = Core.JsonEncoding.field name >> Core.JsonEncoding.asText
let observed = events |> List.map (fun event -> textField "layer" event, textField "phase" event, textField "status" event)
let expected =
    [ "composer", "checked-project", "started"; "composer", "checked-project", "accepted"
      "clef", "program-storage", "started"; "clef", "program-storage", "completed"
      "psg", "revision-publication", "started"; "psg", "revision-publication", "refused"
      "alex", "witnessing", "started" ]
check (observed = expected) "Debug events misreported a layer, refusal or interrupted phase."
check (events |> List.map (Core.JsonEncoding.field "invocation" >> Core.JsonEncoding.asGuid) |> Set.ofList |> Set.count = 1)
    "One compiler invocation used more than one identity."
let offsets = events |> List.map (Core.JsonEncoding.field "offsetMilliseconds" >> Fidelity.Data.JSON.JsonValue.asNumber)
check (offsets |> List.forall (Option.exists (fun offset -> offset >= 0.0))) "An event lost its monotonic offset."
check (List.sort offsets = offsets) "Debug events went backward in time."
check (not disabled.DebugEnabled && disabled.Observe(DebugPhase.Compilation, fun () -> Ok 42) = Ok 42)
    "The default timing session enabled debug output or changed a result."
printfn "PASS: timing and opt-in compiler debug observations, including refusal and interruption"
