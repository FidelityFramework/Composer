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
open System.Text.Json
open System.Threading
open Core.Types.Pipeline
open Core.Types.WitnessArtifacts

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

/// One serialized build worker and an independently reservable edit generation.
/// Cancellation can supersede a running external tool; its result stays private
/// and cannot become Current. Tool termination itself is not promised here.
type Session(directory: string) =
    let directory = Path.GetFullPath directory
    let identity = Guid.NewGuid()
    let gate = obj()
    let worker = new SemaphoreSlim(1, 1)
    let mutable generation = 0L
    let mutable disposed = false
    let mutable disposalFailure: ExceptionDispatchInfo option = None
    let mutable consumed = false
    let mutable current: Accepted option = None
    let mutable witnesses: Alex.Traversal.SelectiveTraversal.State option = None
    let mutable objects: BackEnd.LLVM.IncrementalRegions.State option = None
    do Directory.CreateDirectory directory |> ignore
    let lease = new FileStream(Path.Combine(directory, ".session.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None)

    let manifestPath = Path.Combine(directory, "current.json")
    let writeStatus (ticket: Ticket) status (accepted: Accepted option) reason =
        let text = JsonSerializer.Serialize(
            {| schema = 1; session = identity; generation = ticket.Generation; sourceVersion = ticket.SourceVersion; status = status
               artifact = accepted |> Option.map _.ArtifactPath |> Option.defaultValue ""
               artifactSha256 = accepted |> Option.map _.ArtifactSha256 |> Option.defaultValue ""
               objectManifest = accepted |> Option.map _.ObjectManifest |> Option.defaultValue ""
               reason = reason |}, JsonSerializerOptions(WriteIndented = true))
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

    do writeStatus { Session = identity; Generation = 0L; SourceVersion = "" } "idle" None ""

    member _.Current = lock gate (fun () -> current)
    member _.ManifestPath = manifestPath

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
    member _.BuildValidatedAsync(ticket: Ticket, request: Request, validateCurrent: unit -> Result<unit, string>, cancellation: CancellationToken) = task {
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
                    if not (Object.ReferenceEquals(request.Revision, request.SourceProof.Revision)) then
                        return fail ticket "Source proof receipt belongs to another published revision"
                    elif request.Target <> Core.Types.Dialects.TargetPlatform.CPU then
                        return fail ticket "Incremental native session currently admits the CPU backend only"
                    else
                        let generationDirectory = Path.Combine(directory, sprintf "generation-%d-%s" ticket.Generation (Guid.NewGuid().ToString("N")))
                        Directory.CreateDirectory generationDirectory |> ignore
                        let artifacts = Path.Combine(generationDirectory, "evidence")
                        Directory.CreateDirectory artifacts |> ignore
                        let context =
                            { request.Context with OutputPath = Path.Combine(generationDirectory, "program")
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
                                        let context = { context with ExternLibraries = Set.union context.ExternLibraries witnessed.Outcome.Links }
                                        BackEnd.LLVM.IncrementalRegions.compile priorObjects witnessed.Outcome.Input context
                                        |> Result.map (fun native -> witnessed, native)))), cancellation)
                        match built with
                        | Error reason -> return fail ticket reason
                        | Ok(witnessed, native) ->
                            cancellation.ThrowIfCancellationRequested()
                            return lock gate (fun () ->
                                cancellation.ThrowIfCancellationRequested()
                                if not (isCurrent ticket) then Error "Completed artifact belongs to a superseded build generation"
                                else
                                    validateCurrent()
                                    |> Result.bind (fun () ->
                                        let artifact = match native.Artifact with NativeBinary path -> path | _ -> failwith "Expected a native generation artifact"
                                        let accepted =
                                            { Generation = ticket.Generation; SourceVersion = ticket.SourceVersion
                                              ArtifactPath = artifact; ArtifactSha256 = fileHash artifact
                                              ObjectManifest = native.ManifestPath; Witnesses = witnessed.Statistics
                                              CompiledObjects = native.Compiled; ReusedObjects = native.Reused; RetiredObjects = native.Retired }
                                        File.WriteAllText(Path.Combine(generationDirectory, "accepted.json"), JsonSerializer.Serialize(
                                            {| schema = 1; generation = accepted.Generation; sourceVersion = accepted.SourceVersion
                                               artifact = accepted.ArtifactPath; artifactSha256 = accepted.ArtifactSha256
                                               objectManifest = accepted.ObjectManifest
                                               changedWitnesses = List.toArray accepted.Witnesses.Changed
                                               retainedWitnesses = List.toArray accepted.Witnesses.Retained
                                               retiredWitnesses = List.toArray accepted.Witnesses.Retired
                                               witnessVisits = accepted.Witnesses.WitnessedNodes |> Map.toArray |> Array.map (fun (region, count) -> {| region = region; count = count |})
                                               compiledObjects = List.toArray accepted.CompiledObjects
                                               reusedObjects = List.toArray accepted.ReusedObjects
                                               retiredObjects = List.toArray accepted.RetiredObjects |}, JsonSerializerOptions(WriteIndented = true)))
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
    }

    member this.BuildAsync(ticket: Ticket, request: Request, cancellation: CancellationToken) =
        this.BuildValidatedAsync(ticket, request, (fun () -> Ok ()), cancellation)

    /// Launch only the accepted current artifact and bind captured output to its
    /// generation. An edit during execution makes the result superseded.
    member _.RunValidatedAsync(arguments: string list, validateCurrent: Accepted -> Result<unit, string>, cancellation: CancellationToken) = task {
        try
            let started = lock gate (fun () ->
                match current with
                | None -> Error "No accepted artifact for the current source generation"
                | Some accepted ->
                    validateArtifact validateCurrent accepted
                    |> Result.mapError (withdraw accepted)
                    |> Result.bind (fun () ->
                        cancellation.ThrowIfCancellationRequested()
                        let start = ProcessStartInfo(accepted.ArtifactPath, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
                        for argument in arguments do start.ArgumentList.Add argument
                        let programProcess = new Process(StartInfo = start)
                        if programProcess.Start() then Ok(accepted, programProcess)
                        else programProcess.Dispose(); Error "Could not start the accepted native artifact"))
            match started with
            | Error reason -> return Error reason
            | Ok(accepted, programProcess) ->
                use programProcess = programProcess
                let stdout = programProcess.StandardOutput.ReadToEndAsync()
                let stderr = programProcess.StandardError.ReadToEndAsync()
                try
                    do! programProcess.WaitForExitAsync cancellation
                    let! output = stdout
                    let! errors = stderr
                    return lock gate (fun () ->
                        if current |> Option.exists (fun latest -> latest.Generation = accepted.Generation && latest.ArtifactSha256 = accepted.ArtifactSha256) then
                            validateArtifact validateCurrent accepted
                            |> Result.mapError (withdraw accepted)
                            |> Result.map (fun () ->
                                { Generation = accepted.Generation; SourceVersion = accepted.SourceVersion; ExitCode = programProcess.ExitCode
                                  StandardOutput = output; StandardError = errors })
                        else Error "Execution result belongs to a superseded source generation")
                finally
                    if not programProcess.HasExited then programProcess.Kill(true)
        with
        | :? OperationCanceledException -> return Error "Current generation execution was canceled"
        | error -> return Error ("Current generation execution refused: " + error.Message)
    }

    member this.RunCurrentAsync(arguments: string list, cancellation: CancellationToken) =
        this.RunValidatedAsync(arguments, (fun _ -> Ok ()), cancellation)

    interface IDisposable with
        member _.Dispose() =
            lock gate (fun () ->
                if not disposed then
                    // Retirement is irreversible even when its status cannot be persisted.
                    disposed <- true
                    generation <- generation + 1L
                    current <- None
                    try
                        try
                            writeStatus { Session = identity; Generation = generation; SourceVersion = "" } "closed" None ""
                        with error ->
                            disposalFailure <- Some(ExceptionDispatchInfo.Capture error)
                    finally
                        try lease.Dispose()
                        with error ->
                            if disposalFailure.IsNone then
                                disposalFailure <- Some(ExceptionDispatchInfo.Capture error)
                // A replacement may now own the directory. Never retry persistence;
                // repeated disposal reports the first failure with its original stack.
                disposalFailure |> Option.iter (fun failure -> failure.Throw()))
