/// Incremental build session over `Fidelity.PHG.PhgRevision` + `ClefCompilerService.ProjectService.ClefWorkspace`.
/// Zero legacy `Fidelity.PSG`, zero `Alex.Traversal`, zero `DifferentialRegions`.
module Core.IncrementalBuild

open System
open System.IO
open System.Security.Cryptography
open System.Threading
open System.Threading.Tasks
open ClefCompilerService.CompilerTypes
open Core.Types.Pipeline
open Core.Types.WitnessArtifacts
module J = Core.JsonEncoding

module internal ProcessLifetime =
    let collectAsync childProcess stdout stderr cancellation =
        Composer.Hosting.ProcessLifetime.collectAsync childProcess stdout stderr None cancellation

type Ticket = private { Session: Guid; Generation: int64; SourceVersion: string }

[<NoEquality; NoComparison>]
type Request = {
    Check: CheckResult
    Platform: PlatformProfile
    ModuleName: string
    SourceProof: SourceProofReceipt
    Target: Core.Types.Dialects.TargetPlatform
    Context: BackEndContext
}

type Accepted = {
    Generation: int64
    SourceVersion: string
    ArtifactPath: string
    ArtifactSha256: string
    RevisionSha256: string
    VerifiedAnchors: int
}

type Run = {
    Generation: int64
    SourceVersion: string
    ExitCode: int
    StandardOutput: string
    StandardError: string
}

let private fileHash path = File.ReadAllBytes path |> SHA256.HashData |> Convert.ToHexString

/// Serialized differential build session owning generation tickets and atomic current-artifact promotion.
type Session(directory: string, tools: Composer.Hosting.ToolOwner, ownsTools: bool) =
    let directory = Path.GetFullPath directory
    let identity = Guid.NewGuid()
    let gate = obj()
    let worker = new SemaphoreSlim(1, 1)
    let mutable generation = 0L
    let mutable disposed = false
    let mutable current : Accepted option = None

    do Directory.CreateDirectory directory |> ignore

    member _.Directory = directory
    member _.Current = lock gate (fun () -> current)

    member _.Reserve(sourceVersion: string) : Ticket =
        lock gate (fun () ->
            if disposed then invalidOp "Incremental build session is disposed"
            generation <- generation + 1L
            { Session = identity; Generation = generation; SourceVersion = sourceVersion })

    member _.BuildAsync(ticket: Ticket, request: Request, cancellation: CancellationToken) : Task<Result<Accepted, string>> =
        task {
            if ticket.Session <> identity then
                return Error "Build ticket belongs to a different incremental session"
            else
                do! worker.WaitAsync(cancellation)
                try
                    let latest = lock gate (fun () -> generation)
                    if ticket.Generation <> latest then
                        return Error "Build ticket was superseded by a newer edit generation"
                    else
                        let intermediates = Some (Path.Combine(directory, sprintf "gen-%d" ticket.Generation))
                        match Core.Witnessing.witnessWithTiming (Some request.Context.Timing) request.Check request.Platform request.ModuleName intermediates (Some request.SourceProof) with
                        | Error refusal ->
                            Core.IntermediateSinks.awaitAll refusal.Layers |> ignore
                            return Error refusal.Reason
                        | Ok outcome ->
                            Core.IntermediateSinks.awaitAll outcome.Layers |> ignore
                            let backend =
                                match request.Target with
                                | Core.Types.Dialects.TargetPlatform.CPU
                                | Core.Types.Dialects.TargetPlatform.Library -> BackEnd.LLVM.Pipeline.backend
                                | _ -> BackEnd.LLVM.Pipeline.backend
                            let outPath = Path.Combine(directory, sprintf "artifact-gen-%d" ticket.Generation)
                            let ctx = { request.Context with OutputPath = outPath; IntermediatesDir = intermediates }
                            match backend.Compile outcome.Input ctx with
                            | Error err -> return Error err
                            | Ok (NativeBinary path) ->
                                let accepted = {
                                    Generation = ticket.Generation
                                    SourceVersion = ticket.SourceVersion
                                    ArtifactPath = path
                                    ArtifactSha256 = fileHash path
                                    RevisionSha256 = request.SourceProof.Digest.Sha256
                                    VerifiedAnchors = outcome.Input.Catalog |> Option.map (fun c -> c.Correspondence.VerifiedAnchorCount) |> Option.defaultValue 0
                                }
                                lock gate (fun () ->
                                    if ticket.Generation = generation then
                                        current <- Some accepted)
                                return Ok accepted
                            | Ok other ->
                                return Error (sprintf "Incremental build expected a native binary, got %A" other)
                finally
                    worker.Release() |> ignore
        }

    member _.Dispose() =
        lock gate (fun () ->
            if not disposed then
                disposed <- true
                worker.Dispose()
                ignore (ownsTools, tools))

    interface IDisposable with
        member this.Dispose() = this.Dispose()
