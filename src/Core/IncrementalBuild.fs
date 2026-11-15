/// An edit generation owns fresh proof and one atomic current-artifact pointer.
/// Baker publication happens before this boundary; this service never checks or
/// settles source. Retained Alex/native states advance only with accepted output.
module Core.IncrementalBuild

open System
open System.IO
open System.Diagnostics
open System.Runtime.ExceptionServices
open System.Security.Cryptography
open System.Text
open System.Threading
open System.Threading.Tasks
open Core.Types.Pipeline
open Core.Types.WitnessArtifacts
module J = Core.JsonEncoding

[<assembly: System.Runtime.CompilerServices.InternalsVisibleTo("Alex.Tests")>]
do ()

/// Physical process ownership, independent of artifact acceptance. The caller
/// supplies the exact readers started for this process and retains it until this
/// operation has joined exit and both readers, including after cancellation.
module internal ProcessLifetime =
    let collectAsync childProcess stdout stderr cancellation =
        Composer.Hosting.ProcessLifetime.collectAsync childProcess stdout stderr None cancellation

type Ticket = private { Session: Guid; Generation: int64; SourceVersion: string }

type Request = {
    Revision: Fidelity.PSG.Revision
    SourceProof: SourceProofReceipt
    Target: Core.Types.Dialects.TargetPlatform
    Libraries: Set<string>
    Context: BackEndContext
}

type Accepted = {
    Generation: int64
    SourceVersion: string
    ArtifactPath: string
    ArtifactSha256: string
    ObjectManifest: string
    Witnesses: Alex.Traversal.SelectiveTraversal.Statistics
    CompiledObjects: string list
    ReusedObjects: string list
    RetiredObjects: string list
}

type Run = {
    Generation: int64
    SourceVersion: string
    ExitCode: int
    StandardOutput: string
    StandardError: string
}

let private fileHash path = File.ReadAllBytes path |> SHA256.HashData |> Convert.ToHexString

let private disposeFailedConstruction failure (resources: IDisposable list) =
    let errors = ResizeArray<exn>()
    for resource in resources do
        try resource.Dispose()
        with error -> errors.Add error
    if errors.Count > 0 then
        raise (AggregateException("Session initialization and cleanup failed.", Seq.append [failure] errors))

/// One serialized build worker and an independently reservable edit generation.
/// Cancellation can supersede a running external tool; its result stays private
/// and cannot become Current. The explicit host owner retains native tools
/// through physical termination and all redirected I/O.
type Session internal (directory: string, tools: Composer.Hosting.ToolOwner, ownsTools: bool,
                       artifactLauncher: (Composer.Hosting.ToolRequest -> Result<Composer.Hosting.OwnedTool, string>) option) =
    let directory = Path.GetFullPath directory
    let identity = Guid.NewGuid()
    let gate = obj()
    let startArtifact = defaultArg artifactLauncher tools.Start
    let mutable generation = 0L
    let mutable disposed = false
    let mutable disposalFailure: ExceptionDispatchInfo option = None
    let owned = System.Collections.Generic.HashSet<TaskCompletionSource<unit>>()
    let mutable closeTask: Task option = None
    let mutable consumed = false
    let mutable current: Accepted option = None
    let mutable witnesses: Alex.Traversal.SelectiveTraversal.State option = None
    let mutable objects: BackEnd.LLVM.DifferentialRegions.State option = None
    let worker, shutdown, lease =
        let worker = new SemaphoreSlim(1, 1)
        try
            let shutdown = new CancellationTokenSource()
            try
                Directory.CreateDirectory directory |> ignore
                let lease = new FileStream(Path.Combine(directory, ".session.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None)
                worker, shutdown, lease
            with error ->
                disposeFailedConstruction error [shutdown]
                reraise ()
        with error ->
            disposeFailedConstruction error [worker]
            reraise ()

    let manifestPath = Path.Combine(directory, "current.json")

    // Register ownership before dispatch, so close cannot miss an admitted
    // operation whose async prefix has not run yet. The lease covers callbacks,
    // native tools, processes and output readers until the operation returns.
    let own (cancellation: CancellationToken) refused (operation: CancellationToken -> Task<Result<'value, string>>) =
        let admitted = lock gate (fun () ->
            if disposed then None
            else
                let source = new CancellationTokenSource()
                let callbackFailures = System.Collections.Concurrent.ConcurrentQueue<exn>()
                let request () =
                    try source.Cancel()
                    with error -> callbackFailures.Enqueue error
                // Unlike linked-CTS disposal, disposing these registrations
                // asynchronously joins an already executing forwarding callback,
                // including all callbacks synchronously invoked by source.Cancel.
                let callerRegistration = cancellation.Register(Action request)
                let shutdownRegistration = shutdown.Token.Register(Action request)
                let completion = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
                owned.Add completion |> ignore
                Some(source, callerRegistration, shutdownRegistration, callbackFailures, completion))
        match admitted with
        | None -> Task.FromResult refused
        | Some(source, callerRegistration, shutdownRegistration, callbackFailures, completion) -> task {
            try
                let! result = task {
                    try return! operation source.Token
                    with error -> return Error ("Owned operation failed: " + error.Message)
                }
                try
                    do! Task.WhenAll [| callerRegistration.DisposeAsync().AsTask(); shutdownRegistration.DisposeAsync().AsTask() |]
                with error -> callbackFailures.Enqueue error
                if callbackFailures.IsEmpty then return result
                else
                    let error = AggregateException("Owned cancellation callbacks failed.", callbackFailures)
                    return Error (error.ToString())
            finally
                try source.Dispose()
                finally
                    lock gate (fun () ->
                        owned.Remove completion |> ignore
                        completion.TrySetResult() |> ignore)
        }
    let writeStatus (ticket: Ticket) status (accepted: Accepted option) reason =
        let text =
            J.object [ "schema", J.integer 1; "session", J.guid identity; "generation", J.int64 ticket.Generation
                       "sourceVersion", J.text ticket.SourceVersion; "status", J.text status
                       "artifact", J.text (accepted |> Option.map _.ArtifactPath |> Option.defaultValue "")
                       "artifactSha256", J.text (accepted |> Option.map _.ArtifactSha256 |> Option.defaultValue "")
                       "objectManifest", J.text (accepted |> Option.map _.ObjectManifest |> Option.defaultValue "")
                       "reason", J.text reason ] |> J.pretty
        let temporary = Path.Combine(directory, ".current-" + Guid.NewGuid().ToString("N") + ".json")
        try
            let bytes = Encoding.UTF8.GetBytes text
            use output = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None, 4096, FileOptions.WriteThrough)
            output.Write(bytes, 0, bytes.Length)
            output.Flush(true)
            output.Close()
            File.Move(temporary, manifestPath, true)
        finally
            if File.Exists temporary then File.Delete temporary

    let isCurrent ticket = not disposed && ticket.Session = identity && ticket.Generation = generation
    let fail ticket reason =
        lock gate (fun () ->
            if isCurrent ticket then
                consumed <- true
                current <- None
                writeStatus ticket "failed" None reason)
        Error reason
    let tryFail (ticket: Ticket) (reason: string) : Result<'a, string> =
        lock gate (fun () ->
            if isCurrent ticket then
                consumed <- true
                current <- None
                try
                    writeStatus ticket "failed" None reason
                    Error reason
                with error ->
                    Error (reason + "; status persistence failed: " + error.Message)
            else Error reason)

    // Called under the publication gate after selecting the current artifact.
    let withdraw (accepted: Accepted) reason =
        current <- None
        writeStatus { Session = identity; Generation = accepted.Generation; SourceVersion = accepted.SourceVersion } "failed" None reason
        reason

    let validateArtifact validateCurrent (accepted: Accepted) =
        try
            if fileHash accepted.ArtifactPath <> accepted.ArtifactSha256 then Error "Accepted artifact content changed before or during execution"
            else validateCurrent accepted
        with error -> Error ("Accepted artifact validation refused: " + error.Message)

    do
        try writeStatus { Session = identity; Generation = 0L; SourceVersion = "" } "idle" None ""
        with error ->
            disposeFailedConstruction error [lease; shutdown; worker]
            reraise ()

    new(directory: string) = new Session(directory, Composer.Hosting.ManagedTools.create(), true, None)
    new(directory: string, parentTools: Composer.Hosting.ToolOwner) =
        let tools = parentTools.OpenScope() |> Result.defaultWith invalidOp
        new Session(directory, tools, true, None)
    static member Create(directory: string, parentTools: Composer.Hosting.ToolOwner) : Result<Session, string> =
        parentTools.OpenScope()
        |> Result.bind (fun tools ->
            try Ok (new Session(directory, tools, true, None))
            with error ->
                let retireError =
                    try
                        tools.Seal()
                        match Async.RunSynchronously(tools.RetireAsync(), cancellationToken = CancellationToken.None) with
                        | Ok () -> None
                        | Error reason -> Some reason
                    with ex -> Some ex.Message
                match retireError with
                | None -> Error ("Session initialization refused: " + error.Message)
                | Some retireMsg -> Error ("Session initialization refused: " + error.Message + "; tool scope cleanup failed: " + retireMsg))
    internal new(directory: string, launch: Process -> bool) =
        let tools, startArtifact = Composer.Hosting.ManagedTools.createWithArtifactLauncher launch
        new Session(directory, tools, true, Some startArtifact)

    /// Source preparation shares the native session's physical ownership. This
    /// does not grant checking, proof or artifact authority to arbitrary work.
    member internal _.OwnAsync(cancellation, operation) =
        own cancellation (Error "Build session is closing or closed") operation

    member _.Current = lock gate (fun () -> current)
    member _.ManifestPath = manifestPath
    member internal _.IsCurrent(ticket) = lock gate (fun () -> isCurrent ticket)

    /// An observed selected input change withdraws this generation, including
    /// an in-flight build. Restoring equal bytes cannot revive the old ticket.
    member internal _.InvalidateInputs(ticket: Ticket, sourceVersion: string, reason: string) =
        lock gate (fun () ->
            if not (isCurrent ticket) then false
            else
                generation <- generation + 1L
                consumed <- true
                current <- None
                writeStatus { ticket with Generation = generation; SourceVersion = sourceVersion } "failed" None reason
                true)

    member _.TryReserve(sourceVersion: string) : Result<Ticket, string> =
        if String.IsNullOrWhiteSpace sourceVersion then Error "A source version identity is required"
        else
            lock gate (fun () ->
                if disposed then Error "Build session is closing or closed"
                else
                    generation <- generation + 1L
                    consumed <- false
                    current <- None
                    let ticket = { Session = identity; Generation = generation; SourceVersion = sourceVersion }
                    try
                        writeStatus ticket "pending" None ""
                        Ok ticket
                    with error ->
                        consumed <- true
                        Error ("Session reservation refused: " + error.Message))

    /// Call when accepting an edit, before source checking starts. An older
    /// artifact immediately ceases to represent the current source generation.
    member _.Reserve(sourceVersion: string) =
        if String.IsNullOrWhiteSpace sourceVersion then invalidArg (nameof sourceVersion) "A source version identity is required"
        lock gate (fun () ->
            if disposed then raise (ObjectDisposedException(nameof Session))
            generation <- generation + 1L
            consumed <- false
            current <- None
            let ticket = { Session = identity; Generation = generation; SourceVersion = sourceVersion }
            writeStatus ticket "pending" None ""
            ticket)

    /// Record a source-check refusal without invoking Alex or a backend.
    member _.Reject(ticket, reason: string) = fail ticket reason
    member _.TryReject<'a>(ticket: Ticket, reason: string) : Result<'a, string> = tryFail ticket reason

    /// Bind a reserved edit to the exact checked input receipt, before its one
    /// build attempt. The caller keeps the returned ticket for that attempt.
    member _.BindSourceVersion(ticket: Ticket, sourceVersion: string) =
        lock gate (fun () ->
            if String.IsNullOrWhiteSpace sourceVersion then Error "A checked input identity is required"
            elif not (isCurrent ticket) || consumed then Error "Cannot bind a superseded or consumed build generation"
            else
                let bound = { ticket with SourceVersion = sourceVersion }
                writeStatus bound "pending" None ""
                Ok bound)

    /// The project host supplies a fresh input check before backend work and
    /// again within the atomic acceptance gate. It must perform read-only work.
    member _.BuildValidatedAsync(ticket: Ticket, request: Request, validateCurrent: unit -> Result<unit, string>, cancellation: CancellationToken) =
      own cancellation (Error "Build session is closing or closed") (fun cancellation -> task {
        try
            do! worker.WaitAsync cancellation
            try
                let prior = lock gate (fun () ->
                    if isCurrent ticket && not consumed then
                        consumed <- true
                        Some(witnesses, objects)
                    else None)
                match prior with
                | None -> return Error "Build generation is superseded, already consumed, or belongs to another session"
                | Some(priorWitnesses, priorObjects) ->
                    if not (Core.WitnessArtifacts.sameRevision request.Revision request.SourceProof.Revision) then
                        return fail ticket "Source proof receipt belongs to another published revision"
                    elif request.Target <> Core.Types.Dialects.TargetPlatform.CPU then
                        return fail ticket "Incremental native session currently admits the CPU backend only"
                    else
                        let generationDirectory = Path.Combine(directory, sprintf "generation-%d-%s" ticket.Generation (Guid.NewGuid().ToString("N")))
                        Directory.CreateDirectory generationDirectory |> ignore
                        let artifacts = Path.Combine(generationDirectory, "evidence")
                        Directory.CreateDirectory artifacts |> ignore
                        let context =
                            { request.Context with NativeTools = tools
                                                   OutputPath = Path.Combine(generationDirectory, "program")
                                                   IntermediatesDir = Some artifacts }
                        let! built = System.Threading.Tasks.Task.Run((fun () ->
                            Core.Witnessing.witnessSelective request.Revision request.Target (Some artifacts) request.Libraries (Some request.SourceProof) priorWitnesses
                            |> Result.mapError _.Reason
                            |> Result.bind (fun witnessed ->
                                cancellation.ThrowIfCancellationRequested()
                                if not (lock gate (fun () -> isCurrent ticket)) then Error "Build generation was superseded before backend realization"
                                else
                                    validateCurrent()
                                    |> Result.bind (fun () ->
                                        cancellation.ThrowIfCancellationRequested()
                                        let context = { context with ExternLibraries = Set.union context.ExternLibraries witnessed.Outcome.Links }
                                        BackEnd.LLVM.DifferentialRegions.compile priorObjects (Path.Combine(directory, "lto-cache")) witnessed.Outcome.Input context
                                        |> Result.map (fun native -> witnessed, native)))), cancellation)
                        match built with
                        | Error reason when cancellation.IsCancellationRequested ->
                            return fail ticket ("Build generation was canceled: " + reason)
                        | Error reason -> return fail ticket reason
                        | Ok(witnessed, native) ->
                            cancellation.ThrowIfCancellationRequested()
                            return lock gate (fun () ->
                                cancellation.ThrowIfCancellationRequested()
                                if not (isCurrent ticket) then Error "Completed artifact belongs to a superseded build generation"
                                else
                                    validateCurrent()
                                    |> Result.bind (fun () ->
                                        match native.Artifact with
                                        | NativeBinary path -> Ok path
                                        | _ -> Error "Incremental build refused: Expected a native generation artifact")
                                    |> Result.bind (fun artifact ->
                                        let accepted =
                                            { Generation = ticket.Generation; SourceVersion = ticket.SourceVersion
                                              ArtifactPath = artifact; ArtifactSha256 = fileHash artifact
                                              ObjectManifest = native.ManifestPath; Witnesses = witnessed.Statistics
                                              CompiledObjects = native.Compiled; ReusedObjects = native.Reused; RetiredObjects = native.Retired }
                                        let evidence =
                                            J.object [ "schema", J.integer 1; "generation", J.int64 accepted.Generation; "sourceVersion", J.text accepted.SourceVersion
                                                       "artifact", J.text accepted.ArtifactPath; "artifactSha256", J.text accepted.ArtifactSha256
                                                       "objectManifest", J.text accepted.ObjectManifest
                                                       "changedWitnesses", J.list J.text accepted.Witnesses.Changed
                                                       "retainedWitnesses", J.list J.text accepted.Witnesses.Retained
                                                       "retiredWitnesses", J.list J.text accepted.Witnesses.Retired
                                                       "witnessVisits", accepted.Witnesses.WitnessedNodes |> Map.toList |> J.list (fun (region, count) ->
                                                           J.object [ "region", J.text region; "count", J.integer count ])
                                                       "compiledObjects", J.list J.text accepted.CompiledObjects
                                                       "reusedObjects", J.list J.text accepted.ReusedObjects
                                                       "retiredObjects", J.list J.text accepted.RetiredObjects ]
                                        File.WriteAllText(Path.Combine(generationDirectory, "accepted.json"), J.pretty evidence)
                                        writeStatus ticket "accepted" (Some accepted) ""
                                        witnesses <- Some witnessed.State
                                        objects <- Some native.State
                                        current <- Some accepted
                                        Ok accepted)
                                    |> Result.mapError (fun reason -> fail ticket reason |> ignore; reason))
            finally
                worker.Release() |> ignore
        with
        | :? OperationCanceledException -> return fail ticket "Build generation was canceled"
        | error -> return fail ticket ("Incremental build refused: " + error.Message)
      })

    member this.BuildAsync(ticket: Ticket, request: Request, cancellation: CancellationToken) =
        this.BuildValidatedAsync(ticket, request, (fun () -> Ok ()), cancellation)

    /// Launch only the accepted current artifact and bind captured output to its
    /// generation. An edit during execution makes the result superseded.
    member _.RunValidatedAsync(arguments: string list, validateCurrent: Accepted -> Result<unit, string>, cancellation: CancellationToken) =
      own cancellation (Error "No accepted artifact for the current source generation") (fun cancellation -> task {
        try
            let started = lock gate (fun () ->
                match current with
                | None -> Error "No accepted artifact for the current source generation"
                | Some accepted ->
                    validateArtifact validateCurrent accepted
                    |> Result.mapError (withdraw accepted)
                    |> Result.bind (fun () ->
                        cancellation.ThrowIfCancellationRequested()
                        startArtifact (Composer.Hosting.ToolRequest.create accepted.ArtifactPath arguments)
                        |> Result.map (fun child -> accepted, child)))
            match started with
            | Error reason -> return Error reason
            | Ok(accepted, child) ->
                let! outcome = task {
                    try return! Async.StartAsTask(child.Await(), cancellationToken = cancellation)
                    with error ->
                        let! _ = Async.StartAsTask(child.Stop(), cancellationToken = CancellationToken.None)
                        return raise error
                }
                return outcome |> Result.bind (fun output -> lock gate (fun () ->
                    if current |> Option.exists (fun latest -> latest.Generation = accepted.Generation && latest.ArtifactSha256 = accepted.ArtifactSha256) then
                        validateArtifact validateCurrent accepted
                        |> Result.mapError (withdraw accepted)
                        |> Result.map (fun () ->
                            { Generation = accepted.Generation; SourceVersion = accepted.SourceVersion; ExitCode = output.ExitCode
                              StandardOutput = output.StandardOutput; StandardError = output.StandardError })
                    else Error "Execution result belongs to a superseded source generation"))
        with
        | :? OperationCanceledException -> return Error "Current generation execution was canceled"
        | error -> return Error ("Current generation execution refused: " + error.Message)
      })

    member this.RunCurrentAsync(arguments: string list, cancellation: CancellationToken) =
        this.RunValidatedAsync(arguments, (fun _ -> Ok ()), cancellation)

    /// Retire synchronously, then join every admitted operation and cancellation
    /// callback outside the publication gate before releasing directory ownership.
    /// One stable task retains the original persistence failure across retries.
    member _.CloseAsync() =
        lock gate (fun () ->
            match closeTask with
            | Some closing -> closing
            | None ->
                disposed <- true
                generation <- generation + 1L
                current <- None
                try writeStatus { Session = identity; Generation = generation; SourceVersion = "" } "closed" None ""
                with error -> disposalFailure <- Some(ExceptionDispatchInfo.Capture error)
                let pending = owned |> Seq.map (fun completion -> completion.Task) |> Seq.toArray
                if ownsTools then tools.Seal()
                let closing = Task.Run(Func<Task>(fun () -> task {
                    let toolClose =
                        if ownsTools then
                            Async.StartAsTask(tools.RetireAsync(), cancellationToken = CancellationToken.None)
                        else Task.FromResult(Ok ())
                    // Cancel invokes registrations synchronously, hence it too
                    // belongs to this physical join and never runs under gate.
                    try shutdown.Cancel()
                    with error ->
                        if disposalFailure.IsNone then disposalFailure <- Some(ExceptionDispatchInfo.Capture error)
                    let! _ = Task.WhenAll pending
                    // Native retirement is already running: no admitted
                    // operation can hold this close behind a stuck tool.
                    let! toolsClosed = toolClose
                    match toolsClosed with
                    | Error reason when disposalFailure.IsNone -> disposalFailure <- Some(ExceptionDispatchInfo.Capture(InvalidOperationException reason))
                    | _ -> ()
                    try lease.Dispose()
                    with error ->
                        if disposalFailure.IsNone then disposalFailure <- Some(ExceptionDispatchInfo.Capture error)
                    shutdown.Dispose()
                    worker.Dispose()
                    disposalFailure |> Option.iter (fun failure -> failure.Throw())
                }))
                closeTask <- Some closing
                closing)

    member this.BeginClose() = this.CloseAsync() |> ignore

    interface IDisposable with
        member this.Dispose() = this.CloseAsync().GetAwaiter().GetResult()
