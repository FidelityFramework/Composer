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
    /// Run independent synchronous tool requests with a bounded number of active workers.
    let runIndependent limit run (requests: 'Request array) =
        let workers = min limit (max 1 System.Environment.ProcessorCount)
        requests
        |> Array.map (fun request -> async { return run request })
        |> fun work -> Async.Parallel(work, maxDegreeOfParallelism = workers)
        |> Async.RunSynchronously

    [<Literal>]
    let JoinedDeadline = "Native tool execution exceeded its deadline; process and I/O joined."

    [<Literal>]
    let JoinedCancellation = "Native tool execution canceled; process and I/O joined."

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

    type private Scope = { Id: int64; Parent: Scope option; mutable IsSealed: bool }

    let rec private isSealed scope =
        scope.IsSealed || (scope.Parent |> Option.exists isSealed)

    let rec private belongsTo ancestor scope =
        ancestor.Id = scope.Id || (scope.Parent |> Option.exists (belongsTo ancestor))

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
        let root = { Id = 0L; Parent = None; IsSealed = false }
        let mutable nextId = 0L
        let mutable nextScopeId = 0L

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
                                    let! finished =
                                        Task.WhenAny(
                                            completion.ContinueWith((fun (_: Task<Result<ToolOutput, string>>) -> true), TaskContinuationOptions.ExecuteSynchronously),
                                            interrupted.Task.ContinueWith((fun (_: Task<unit>) -> false), TaskContinuationOptions.ExecuteSynchronously))
                                    let! isCompletion = finished
                                    if isCompletion then return! completion
                                    else
                                        let! stopped = stop()
                                        return match stopped with
                                               | Error error -> Error error
                                               | Ok () -> Error (if cancellation.IsCancellationRequested then Tool.JoinedCancellation else Tool.JoinedDeadline)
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
                  else
                      nextScopeId <- nextScopeId + 1L
                      Ok (owner { Id = nextScopeId; Parent = Some scope; IsSealed = false }))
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

    let withOwner (action: ToolOwner -> Result<'T, string>) : Result<'T, string> =
        let owner = create()
        let mutable retired = false
        let retire () =
            retired <- true
            owner.Seal()
            Async.RunSynchronously(owner.RetireAsync(), cancellationToken = CancellationToken.None)
        try
            let outcome = action owner
            match retire () with
            | Ok () -> outcome
            | Error reason ->
                match outcome with
                | Error existing -> Error (existing + "; " + reason)
                | Ok _ -> Error reason
        finally
            if not retired then
                match retire () with
                | Ok () -> ()
                | Error reason -> Console.Error.WriteLine("ManagedTools.withOwner retire failed during unwind: " + reason)

/// The LLVM-family gate's pinned executable identities. Resolution and checks
/// live together so callers can execute the exact paths they verified.
module NativeToolchain =
    open System
    open System.IO
    open System.Security.Cryptography
    open System.Text

    type Specification = NativeToolSpecification
    type VerifiedTool = { Name: string; Path: string; Version: string; Sha256: string }
    type Receipt = { ManifestSha256: string; Tools: VerifiedTool list }

    let manifest =
        if Runtime.InteropServices.RuntimeInformation.OSArchitecture <> Runtime.InteropServices.Architecture.X64 then []
        elif OperatingSystem.IsLinux() then LinuxNativeToolchain.manifest
        elif OperatingSystem.IsWindows() then WindowsNativeToolchain.manifest
        else []

    let private digest bytes = SHA256.HashData(bytes: byte array) |> Convert.ToHexString |> _.ToLowerInvariant()

    /// Hash a stable, newline-terminated representation, independent of paths.
    let identity =
        manifest
        |> List.map (fun tool -> String.concat "\t" [tool.Name; tool.Version; tool.Sha256; tool.Directory])
        |> String.concat "\n"
        |> fun text -> Encoding.UTF8.GetBytes(text + "\n") |> digest

    let private candidates overrideDirectory (tool: Specification) =
        HostPlatform.toolchainCandidates overrideDirectory tool.Directory tool.Name

    let private checkHash name path expected =
        try
            use stream = File.OpenRead path
            let actual = SHA256.HashData stream |> Convert.ToHexString |> _.ToLowerInvariant()
            if actual <> expected then Error (sprintf "Toolchain sha256 mismatch for %s: expected %s, got %s" name expected actual)
            else Ok ()
        with error -> Error (sprintf "Toolchain sha256 check failed for %s: %s" name error.Message)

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
                    checkHash name path tool.Sha256
                    |> Result.bind (fun () ->
                        match Tool.runSynchronously owner request with
                        | Error reason -> Error (sprintf "Toolchain version check failed for %s: %s" name reason)
                        | Ok output when output.ExitCode <> 0 -> Error (sprintf "Toolchain version check failed for %s: exit %d" name output.ExitCode)
                        | Ok output when not ((output.StandardOutput + output.StandardError).Contains(tool.Version, StringComparison.Ordinal)) ->
                            Error (sprintf "Toolchain version mismatch for %s: expected substring %s, got %s" name tool.Version ((output.StandardOutput + output.StandardError).Trim()))
                        | Ok _ ->
                            checkHash name path tool.Sha256
                            |> Result.map (fun () -> { Name = name; Path = path; Version = tool.Version; Sha256 = tool.Sha256 }))
        let admittedNames =
            if List.isEmpty manifest then Error "No reviewed native-tool manifest exists for this host architecture."
            else Ok names
        admittedNames |> Result.bind (fun names ->
            names
            |> List.fold (fun state name -> state |> Result.bind (fun tools -> check name |> Result.map (fun tool -> tool :: tools))) (Ok [])
            |> Result.map (fun tools -> { ManifestSha256 = identity; Tools = List.rev tools }))

    /// One controlled tool directory for a gate's negative controls.
    let overrideVariable = "COMPOSER_NATIVE_TOOLCHAIN_DIR"

    let configuredOverride () =
        Environment.GetEnvironmentVariable overrideVariable |> Option.ofObj |> Option.filter (String.IsNullOrWhiteSpace >> not)

    /// Generated IR never reaches a compiler driver, a standalone code
    /// generator or a module merger (ledger BACKEND-ROUTE, COMBINED-MODULE-TOOL).
    let refused = set ["llc"; "llvm-link"; "clang"; "clang++"; "gcc"; "g++"; "cc"; "c++"]

    let private pinned = ((LinuxNativeToolchain.manifest @ WindowsNativeToolchain.manifest) |> List.map _.Name |> Set.ofList) + set ["wasm-ld"; "ld64.lld"; "lld-link"; "lld"]

    /// Route every launch of a pinned tool name to the exact path the receipt
    /// verified, and refuse unverified copies and refused drivers before any
    /// process starts. Other executables (proof tools) pass through unchanged.
    let rec bind (receipt: Receipt) (record: VerifiedTool -> unit) (owner: ToolOwner) : ToolOwner =
        let admit (request: ToolRequest) =
            let name = HostPlatform.toolName request.Executable
            if not (HostPlatform.hasCanonicalExecutableSpelling request.Executable) then
                Error "Windows executable paths must not be quoted or have leading/trailing whitespace or a trailing dot."
            elif refused.Contains name then Error ("Native tool refused by the LLVM-family route: " + name)
            elif not (pinned.Contains name) then Ok (request, None)
            else
                match receipt.Tools |> List.tryFind (fun tool -> tool.Name = name) with
                | None -> Error ("Native tool is not verified for this gate: " + name)
                | Some tool when Path.IsPathRooted request.Executable && not (HostPlatform.samePath request.Executable tool.Path) ->
                    Error (sprintf "Native tool %s is not its verified path %s" request.Executable tool.Path)
                | Some tool ->
                    checkHash tool.Name tool.Path tool.Sha256
                    |> Result.map (fun () -> { request with Executable = tool.Path }, Some tool)
        let start request =
            admit request |> Result.bind (fun (request, verified) ->
                owner.Start request |> Result.map (fun child ->
                    match verified with
                    | None -> child
                    | Some tool ->
                        OwnedTool.create
                            (fun () -> async {
                                let! result = child.Await()
                                return result |> Result.bind (fun output ->
                                    checkHash tool.Name tool.Path tool.Sha256
                                    |> Result.map (fun () -> record tool; output))
                            })
                            child.Stop))
        { Start = start
          OpenScope = fun () -> owner.OpenScope() |> Result.map (bind receipt record)
          Seal = owner.Seal
          RetireAsync = owner.RetireAsync }
