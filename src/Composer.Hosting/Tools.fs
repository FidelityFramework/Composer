namespace Composer.Hosting

/// Argument parsing belongs to the host adapter. New callers should supply an
/// argument list; CommandLine preserves existing tool command contracts.
type ToolArguments = Arguments of string list | CommandLine of string

type ToolRequest = {
    Executable: string
    Arguments: ToolArguments
    WorkingDirectory: string option
    Environment: Map<string, string>
    StandardInput: string option
    /// None is unbounded. A specified deadline must be nonnegative.
    TimeoutMilliseconds: int option
}

type ToolOutput = { ExitCode: int; StandardOutput: string; StandardError: string }

/// Observations are cold; Start is the explicit effect that acquires a child.
type OwnedTool = private {
    Observe: unit -> Async<Result<ToolOutput, string>>
    Terminate: unit -> Async<Result<unit, string>>
} with
    member this.Await() = this.Observe()
    member this.Stop() = this.Terminate()

module OwnedTool =
    /// Supply another host implementation without exposing its process/device
    /// representation. Stop must join actual completion and all owned I/O;
    /// returning Error still attests that physical drain has completed.
    let create observe terminate = { Observe = observe; Terminate = terminate }

/// Sealing and registering a real launch are mutually exclusive. A failed
/// termination request retains ownership until actual exit and I/O drain.
/// RetireAsync remains pending while that join is outstanding; even an Error
/// result is delivered only after physical drain, and retirement may be retried.
type ToolOwner = {
    Start: ToolRequest -> Result<OwnedTool, string>
    /// Descendant ownership shares its parent's physical registry. Closing a
    /// child refuses and retires only that subtree; closing a parent covers all.
    OpenScope: unit -> Result<ToolOwner, string>
    Seal: unit -> unit
    RetireAsync: unit -> Async<Result<unit, string>>
}

module ToolRequest =
    let create executable arguments =
        { Executable = executable; Arguments = Arguments arguments
          WorkingDirectory = None; Environment = Map.empty
          StandardInput = None; TimeoutMilliseconds = None }

module Tool =
    let run (owner: ToolOwner) request = async {
        match owner.Start request with
        | Error error -> return Error error
        | Ok child -> return! child.Await()
    }

    let runSynchronously owner request = run owner request |> Async.RunSynchronously

/// The hosted implementation is the only place the capability depends on CLR
/// process, task and cancellation mechanics. It owns each actual root and its
/// redirected streams, not arbitrary descendants that detach from that root.
module ManagedTools =
    open System
    open System.Diagnostics
    open System.Threading
    open System.Threading.Tasks

    type private Scope = { Parent: Scope option; mutable IsSealed: bool }

    let rec private isSealed scope =
        scope.IsSealed || (scope.Parent |> Option.exists isSealed)

    let rec private belongsTo ancestor scope =
        obj.ReferenceEquals(ancestor, scope) || (scope.Parent |> Option.exists (belongsTo ancestor))

    // Joining cleanup cannot be abandoned by the caller's ambient cancellation.
    let private join (pending: Task<'T>) =
        Async.FromContinuations(fun (success, failure, _) ->
            pending.ContinueWith((fun (completed: Task<'T>) ->
                try success (completed.GetAwaiter().GetResult())
                with error -> failure error), CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default) |> ignore)

    let private createBoundary (terminate: Process -> unit) =
        let gate = obj()
        let children = System.Collections.Generic.Dictionary<int64, Scope * (unit -> Task<Result<unit, string>>)>()
        let root = { Parent = None; IsSealed = false }
        let mutable nextId = 0L

        let start scope (launch: Process -> bool) (request: ToolRequest) =
            let acquired = lock gate (fun () ->
                if request.TimeoutMilliseconds |> Option.exists (fun timeout -> timeout < 0) then
                    Error "Native tool timeout must be nonnegative; use None for an unbounded observation."
                elif isSealed scope then Error "Native tool owner is retiring; new launches are refused."
                else
                    let start = ProcessStartInfo(request.Executable, UseShellExecute = false, CreateNoWindow = true,
                                                 RedirectStandardOutput = true, RedirectStandardError = true,
                                                 RedirectStandardInput = request.StandardInput.IsSome)
                    match request.Arguments with
                    | Arguments arguments -> for argument in arguments do start.ArgumentList.Add argument
                    | CommandLine arguments -> start.Arguments <- arguments
                    request.WorkingDirectory |> Option.iter (fun directory -> start.WorkingDirectory <- directory)
                    for KeyValue(key, value) in request.Environment do start.Environment[key] <- value
                    let child = new Process(StartInfo = start)
                    let mutable registered = false
                    try
                        let launchResult = try Ok (launch child) with error -> Error error
                        let launched, launchFailure =
                            match launchResult with
                            | Ok true -> true, None
                            | result ->
                                // A test/adapter may start the real process and then
                                // throw. Its return value cannot erase that child.
                                let associated =
                                    try child.Id |> ignore; true
                                    with :? InvalidOperationException -> false
                                let reason =
                                    match result with
                                    | Error error -> "Native tool launch failed: " + error.Message
                                    | _ -> "Could not start native tool " + request.Executable
                                associated, Some reason
                        if not launched then
                            child.Dispose()
                            Error (Option.defaultValue ("Could not start native tool " + request.Executable) launchFailure)
                        else
                            nextId <- nextId + 1L
                            let id = nextId
                            let completed = TaskCompletionSource<Result<ToolOutput, string>>(TaskCreationOptions.RunContinuationsAsynchronously)
                            let completion = completed.Task
                            let mutable killRequested = false
                            let stop () = task {
                                let mutable killFailure = None
                                try
                                    lock gate (fun () ->
                                        if not completion.IsCompleted && not killRequested && not child.HasExited then
                                            terminate child
                                            killRequested <- true)
                                with error -> killFailure <- Some ("Native tool termination failed: " + error.Message)
                                // Failure to request termination is not completion.
                                // Retain ownership until actual exit and I/O join.
                                let! result = completion
                                return match killFailure, result with
                                       | None, result -> Result.map ignore result
                                       | Some error, Ok _ -> Error error
                                       | Some error, Error cleanup -> Error (error + "\n" + cleanup)
                            }
                            // Register before starting any I/O that could fail.
                            children.Add(id, (scope, stop))
                            registered <- true
                            let read (getStream: unit -> System.IO.StreamReader) =
                                try getStream().ReadToEndAsync()
                                with error -> Task.FromException<string> error
                            // Streams begin with the explicit launch, so a noisy
                            // child cannot fill its pipe before the first observer.
                            let output = read (fun () -> child.StandardOutput)
                            let errors = read (fun () -> child.StandardError)
                            let input = task {
                                match request.StandardInput with
                                | None -> ()
                                | Some text ->
                                    try do! child.StandardInput.WriteAsync text
                                    finally child.StandardInput.Close()
                            }
                            let drain = task {
                                let failures = ResizeArray<string>()
                                try do! child.WaitForExitAsync CancellationToken.None
                                with error ->
                                    failures.Add error.Message
                                    // Keep the exact Process alive for an actual
                                    // join even if the event-based wait failed.
                                    do! Task.Run(fun () -> child.WaitForExit())
                                try do! Task.WhenAll [| output :> Task; errors :> Task; input :> Task |]
                                with error -> failures.Add error.Message
                                let result =
                                    if failures.Count = 0 then
                                        Ok { ExitCode = child.ExitCode; StandardOutput = output.Result; StandardError = errors.Result }
                                    else Error ("Native tool completion failed: " + String.concat "; " failures)
                                lock gate (fun () ->
                                    children.Remove id |> ignore
                                    child.Dispose()
                                    completed.TrySetResult result |> ignore)
                            }
                            // This work belongs to completion above. If an OS wait
                            // fails without observing exit, retain the owner rather
                            // than interpreting the fault as a completed drain.
                            drain.ContinueWith((fun (finished: Task<unit>) ->
                                if finished.IsFaulted then finished.Exception |> ignore), TaskScheduler.Default) |> ignore
                            let observe () = async {
                                let! cancellation = Async.CancellationToken
                                return! join (task {
                                    use deadline = CancellationTokenSource.CreateLinkedTokenSource cancellation
                                    request.TimeoutMilliseconds |> Option.iter deadline.CancelAfter
                                    let interrupted = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
                                    use registration = deadline.Token.Register(fun () -> interrupted.TrySetResult() |> ignore)
                                    let! finished = Task.WhenAny(completion :> Task, interrupted.Task :> Task)
                                    if obj.ReferenceEquals(finished, completion) then return! completion
                                    else
                                        let! stopped = stop()
                                        return match stopped with
                                               | Error error -> Error error
                                               | Ok () -> Error (if cancellation.IsCancellationRequested then "Native tool execution canceled; process and I/O joined." else "Native tool execution exceeded its deadline; process and I/O joined.")
                                })
                            }
                            Ok (OwnedTool.create observe (fun () -> async { return! join (stop()) }), launchFailure)
                    with error ->
                        // Registered ownership must survive any later setup fault.
                        if not registered then child.Dispose()
                        Error ("Native tool launch failed: " + error.Message))
            match acquired with
            | Error error -> Error error
            | Ok(child, None) -> Ok child
            | Ok(child, Some launchFailure) ->
                // The real launch is registered. Leave the gate before cleanup
                // so the physical completion can settle through that same owner.
                match Async.RunSynchronously(child.Stop(), cancellationToken = CancellationToken.None) with
                | Ok () -> Error launchFailure
                | Error cleanup -> Error (launchFailure + "\n" + cleanup)

        let rec owner scope =
            { Start = start scope (fun child -> child.Start())
              OpenScope = fun () -> lock gate (fun () ->
                  if isSealed scope then Error "Native tool owner is retiring; new scopes are refused."
                  else Ok (owner { Parent = Some scope; IsSealed = false }))
              Seal = fun () -> lock gate (fun () -> scope.IsSealed <- true)
              RetireAsync = fun () -> async {
                  let stops = lock gate (fun () ->
                      scope.IsSealed <- true
                      children.Values
                      |> Seq.choose (fun (childScope, stop) -> if belongsTo scope childScope then Some stop else None)
                      |> Seq.toArray)
                  let! results = join (Task.WhenAll(stops |> Array.map (fun stop -> stop())))
                  let errors = results |> Array.choose (function Error error -> Some error | Ok () -> None)
                  return if Array.isEmpty errors then Ok () else Error (String.concat "\n" errors)
              } }
        owner root, start root

    let internal createWithOperations launch terminate =
        let owner, start = createBoundary terminate
        { owner with Start = start launch }

    /// The artifact-launch regression can intercept Run without intercepting
    /// compiler tools. Both launch functions register in this same boundary.
    let internal createWithArtifactLauncher launch =
        let owner, start = createBoundary (fun child -> child.Kill(true))
        owner, start launch

    let internal createWithLauncher launch = createWithOperations launch (fun child -> child.Kill(true))

    let create () = createWithLauncher (fun child -> child.Start())

    /// A scoped owner for standalone CLI APIs. Worker paths receive their owner
    /// explicitly and never create one of these per invocation.
    let withOwner action =
        let owner = create()
        try action owner
        finally
            owner.Seal()
            Async.RunSynchronously(owner.RetireAsync(), cancellationToken = CancellationToken.None)
            |> Result.defaultWith invalidOp

/// The LLVM-family gate's pinned executable identities. Resolution and checks
/// live together so callers can execute the exact paths they verified.
module NativeToolchain =
    open System
    open System.IO
    open System.Security.Cryptography
    open System.Text

    type Specification = { Name: string; Version: string; Sha256: string; Directory: string }
    type VerifiedTool = { Name: string; Path: string; Version: string; Sha256: string }
    type Receipt = { ManifestSha256: string; Tools: VerifiedTool list }

    let manifest = [
        { Name = "opt"; Version = "23.1.3"; Sha256 = "8d1896089e1c694d93f81a1d30f13cce2ff4c82dab9fc01e72a54a02f634ef01"; Directory = "llvm-23.1.3" }
        { Name = "ld.lld"; Version = "23.1.3"; Sha256 = "1bb1fd7c5ad0b108384da843887f4a5f5a7dd1e41ce0ddb5ae139cffb98988ae"; Directory = "llvm-23.1.3" }
        { Name = "llvm-dis"; Version = "23.1.3"; Sha256 = "52a2775dd1e203a83420ea879111222f3aa6162c100e2039729c73b7d8f662a5"; Directory = "llvm-23.1.3" }
        { Name = "mlir-opt"; Version = "22.1.8"; Sha256 = "45092a31bf61175e2917ce59e12e71f8e287a73bb6bb241142b362f2c1e03850"; Directory = "mlir-22.1.8" }
        { Name = "mlir-translate"; Version = "22.1.8"; Sha256 = "d7b45c78ebde8830f3951f5f7845b9c584d33dcafebc93aafdc32ae53168fb65"; Directory = "mlir-22.1.8" }
    ]

    let private digest bytes = SHA256.HashData(bytes: byte array) |> Convert.ToHexString |> _.ToLowerInvariant()

    /// Hash a stable, newline-terminated representation, independent of paths.
    let identity =
        manifest
        |> List.map (fun tool -> String.concat "\t" [tool.Name; tool.Version; tool.Sha256; tool.Directory])
        |> String.concat "\n"
        |> fun text -> Encoding.UTF8.GetBytes(text + "\n") |> digest

    let private candidates overrideDirectory (tool: Specification) =
        match overrideDirectory with
        | Some directory -> [Path.Combine(directory, tool.Name)]
        | None ->
            let home = Environment.GetFolderPath Environment.SpecialFolder.UserProfile
            let roots =
                Path.Combine(home, ".local", "toolchains") ::
                (["one"; "two"; "three"] |> List.map (fun node -> Path.Combine("/mnt/apps", "gpu-" + node, "toolchains")))
            let parity = roots |> List.map (fun root -> Path.Combine(root, tool.Directory, "bin", tool.Name))
            let path = Environment.GetEnvironmentVariable "PATH" |> Option.ofObj |> Option.defaultValue ""
            parity @ (path.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries) |> Array.map (fun directory -> Path.Combine(directory, tool.Name)) |> Array.toList)

    let verify owner overrideDirectory names =
        let check name =
            match manifest |> List.tryFind (fun tool -> tool.Name = name) with
            | None -> Error ("Toolchain manifest has no entry for " + name)
            | Some tool ->
                match candidates overrideDirectory tool |> List.tryFind File.Exists with
                | None -> Error ("Toolchain tool missing: " + name)
                | Some candidate ->
                    let path = Path.GetFullPath candidate
                    let request = { ToolRequest.create path ["--version"] with TimeoutMilliseconds = Some 10000 }
                    match Tool.runSynchronously owner request with
                    | Error reason -> Error (sprintf "Toolchain version check failed for %s: %s" name reason)
                    | Ok output when output.ExitCode <> 0 -> Error (sprintf "Toolchain version check failed for %s: exit %d" name output.ExitCode)
                    | Ok output when not ((output.StandardOutput + output.StandardError).Contains(tool.Version, StringComparison.Ordinal)) ->
                        Error (sprintf "Toolchain version mismatch for %s: expected substring %s, got %s" name tool.Version ((output.StandardOutput + output.StandardError).Trim()))
                    | Ok _ ->
                        try
                            use stream = File.OpenRead path
                            let actual = SHA256.HashData stream |> Convert.ToHexString |> _.ToLowerInvariant()
                            if actual <> tool.Sha256 then Error (sprintf "Toolchain sha256 mismatch for %s: expected %s, got %s" name tool.Sha256 actual)
                            else Ok { Name = name; Path = path; Version = tool.Version; Sha256 = actual }
                        with error -> Error (sprintf "Toolchain sha256 check failed for %s: %s" name error.Message)
        names
        |> List.fold (fun state name -> state |> Result.bind (fun tools -> check name |> Result.map (fun tool -> tool :: tools))) (Ok [])
        |> Result.map (fun tools -> { ManifestSha256 = identity; Tools = List.rev tools })

    /// One controlled tool directory for a gate's negative controls.
    let overrideVariable = "COMPOSER_NATIVE_TOOLCHAIN_DIR"

    let configuredOverride () =
        Environment.GetEnvironmentVariable overrideVariable |> Option.ofObj |> Option.filter (String.IsNullOrWhiteSpace >> not)

    /// Generated IR never reaches a compiler driver, a standalone code
    /// generator or a module merger (ledger BACKEND-ROUTE, COMBINED-MODULE-TOOL).
    let refused = set ["llc"; "llvm-link"; "clang"; "clang++"; "gcc"; "g++"; "cc"; "c++"]

    let private pinned = (manifest |> List.map _.Name |> Set.ofList) + set ["wasm-ld"; "ld64.lld"; "lld-link"; "lld"]

    /// Route every launch of a pinned tool name to the exact path the receipt
    /// verified, and refuse unverified copies and refused drivers before any
    /// process starts. Other executables (proof tools) pass through unchanged.
    let rec bind (receipt: Receipt) (record: VerifiedTool -> unit) (owner: ToolOwner) : ToolOwner =
        let admit (request: ToolRequest) =
            let name = Path.GetFileName request.Executable
            if refused.Contains name then Error ("Native tool refused by the LLVM-family route: " + name)
            elif not (pinned.Contains name) then Ok request
            else
                match receipt.Tools |> List.tryFind (fun tool -> tool.Name = name) with
                | None -> Error ("Native tool is not verified for this gate: " + name)
                | Some tool when Path.IsPathRooted request.Executable && Path.GetFullPath request.Executable <> tool.Path ->
                    Error (sprintf "Native tool %s is not its verified path %s" request.Executable tool.Path)
                | Some tool ->
                    record tool
                    Ok { request with Executable = tool.Path }
        { Start = fun request -> admit request |> Result.bind owner.Start
          OpenScope = fun () -> owner.OpenScope() |> Result.map (bind receipt record)
          Seal = owner.Seal
          RetireAsync = owner.RetireAsync }
