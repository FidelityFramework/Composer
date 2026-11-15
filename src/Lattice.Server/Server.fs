namespace Lattice.Server

open System
open System.IO
open Fidelity.Data.JSON
open System.Threading
open System.Threading.Tasks
open System.Collections.Generic
open Clef.Compiler.Editor
open StreamJsonRpc

module J = Core.JsonEncoding

[<assembly: System.Runtime.CompilerServices.InternalsVisibleTo("CCS.Editor.Tests")>]
do ()

type private ProofCompletion<'T> =
    | Succeeded of 'T
    | Faulted of exn
    | Canceled of CancellationToken

/// Physical CLR work ownership only. Query identity, caching and invalidation
/// remain in Server; clearing a cache never forgets these completion joins.
type internal ProofTaskOwnership() =
    let gate = obj()
    let pending = HashSet<Task>()
    let failures = ResizeArray<exn>()
    let mutable sealedAdmission = false

    member _.Own(start: unit -> Task<'T>) : Result<Task<'T>, string> =
        let result = TaskCompletionSource<'T>(TaskCreationOptions.RunContinuationsAsynchronously)
        let joined = TaskCompletionSource<unit>(TaskCreationOptions.RunContinuationsAsynchronously)
        let admitted =
            lock gate (fun () ->
                if sealedAdmission then false
                else
                    pending.Add joined.Task |> ignore
                    true)
        if not admitted then
            Error "Proof work admission is closed."
        else
            // Record ownership before dispatching the possibly synchronous process
            // prefix. No solver or cancellation callback runs under the server gate.
            let finish (outcome: ProofCompletion<'T>) =
                lock gate (fun () ->
                    match outcome with
                    | Succeeded value -> result.TrySetResult value |> ignore
                    | Canceled token -> result.TrySetCanceled(token) |> ignore
                    | Faulted error ->
                        failures.Add error
                        result.TrySetException error |> ignore
                    joined.TrySetResult () |> ignore
                    pending.Remove joined.Task |> ignore)
            Async.Start(async {
                // The bridge joins the exact Task and preserves its error. Keep that
                // Task's terminal kind too: a faulted OCE or a throwing factory is
                // a fault, regardless of the exception's token or request state.
                let mutable physical: Task<'T> option = None
                let invoke () =
                    let work = start ()
                    if not (isNull work) then physical <- Some work
                    work
                let failed (error: exn) =
                    match physical with
                    | Some work when work.IsCanceled ->
                        let token =
                            match error with
                            | :? OperationCanceledException as cancellation -> cancellation.CancellationToken
                            | _ -> CancellationToken.None
                        finish (Canceled token)
                    | _ -> finish (Faulted error)
                Async.StartWithContinuations(
                    Fidelity.FSharp.Incremental.Hosting.ClrInterop.fromUncancelledTask invoke,
                    (Succeeded >> finish), failed,
                    (fun error -> failed error), CancellationToken.None)
            }, CancellationToken.None)
            Ok result.Task

    member this.Retire(source: CancellationTokenSource) : Task<unit> =
        let jobs = lock gate (fun () -> pending |> Seq.toArray)
        // CancelAsync marks the token now and runs registered callbacks outside
        // this call. Their completion and the original jobs precede CTS disposal.
        let callbacks = source.CancelAsync()
        let retireWork () = task {
            try do! Task.WhenAll(Array.append [| callbacks |] jobs)
            finally source.Dispose()
        }
        match this.Own retireWork with
        | Ok work -> work
        | Error _ -> retireWork ()

    member _.Seal() = lock gate (fun () -> sealedAdmission <- true)

    member _.JoinAsync() : Task =
        let run () = task {
            let jobs = lock gate (fun () -> pending |> Seq.toArray)
            do! Task.WhenAll jobs
            let errors = lock gate (fun () -> failures |> Seq.toArray)
            if errors.Length > 0 then
                do! Task.FromException(AggregateException("Owned proof work failed after cleanup.", errors))
        }
        run () :> Task

module private Wire =
    let field = J.field
    let text name value = field name value |> J.asText
    let number name value = field name value |> J.asInt32
    let optional name = function
        | JsonValue.Object fields -> fields |> List.rev |> List.tryPick (fun (key, value) -> if key = name then Some value else None)
        | _ -> None
    let tryPath (uri: string) : Result<string, int * string> =
        let mutable value = null
        if Uri.TryCreate(uri, UriKind.Absolute, &value) && value.IsFile then
            Ok (Path.GetFullPath(value.LocalPath).Replace('\\', '/'))
        else
            Error (-32602, "Only local file URIs are supported.")
    let uri file = Uri(Path.GetFullPath file).AbsoluteUri
    let range (span: SourceSpan) =
        J.object [
            "start", J.object ["line", J.integer span.StartLine; "character", J.integer span.StartCharacter]
            "end", J.object ["line", J.integer span.EndLine; "character", J.integer span.EndCharacter] ]
    let location (span: SourceSpan) = J.object ["uri", J.text (uri span.FilePath); "range", range span]
    let node (value: NodeView) =
        J.object ["nodeId", J.integer value.NodeId; "name", J.optional J.text value.Name
                  "kind", J.text value.Kind; "type", J.text value.Type; "location", J.optional location value.Range]
    let error code (message: string) : int * string = code, message
    let changed () : int * string = error -32801 "The checked project changed; request current results."
    let toRpcResultTask (result: Result<'T, int * string>) : Task<'T> =
        match result with
        | Ok value -> Task.FromResult value
        | Error (code, message) -> Task.FromException<'T>(LocalRpcException(message, ErrorCode = code))
    let toRpcUnitTask (result: Result<unit, int * string>) : Task =
        (toRpcResultTask result) :> Task
    let toRpcTask (work: Task<Result<'T, int * string>>) : Task<'T> = task {
        match! work with
        | Ok value -> return value
        | Error (code, message) -> return! Task.FromException<'T>(LocalRpcException(message, ErrorCode = code))
    }

/// The clefProofs v1 rendering of one obligation and its design-time result.
/// Every verdict field is clef's receipt verbatim (Composer #128): the typed
/// verdict, its reason, per-clause non-vacuity, premise and evidence stages and
/// participants. Only `state` classifies that verdict for display.
module internal ProofView =
    module Discharge = Clef.Compiler.Nanopass.ObligationDischarge

    let stage (row: Discharge.ProofStageReceipt) =
        J.object [ "stage", J.text row.Stage; "obligationId", J.text row.ObligationId
                   "clauseIndex", J.optional J.integer row.ClauseIndex; "clause", J.optional J.text row.Clause
                   "participantVariables", J.list J.text row.ParticipantVariables
                   "verdict", J.text row.Verdict; "query", J.text row.Query ]

    let verdict (value: Discharge.DesignTimeVerdict) =
        match value with
        | Discharge.DesignTimeVerdict.Proved -> J.object [ "case", J.text "Proved" ]
        | Discharge.DesignTimeVerdict.Refuted -> J.object [ "case", J.text "Refuted" ]
        | Discharge.DesignTimeVerdict.VacuousPremises -> J.object [ "case", J.text "VacuousPremises" ]
        | Discharge.DesignTimeVerdict.ValidWithoutPremises(clauseIndex, clause) ->
            J.object [ "case", J.text "ValidWithoutPremises"; "clauseIndex", J.integer clauseIndex; "clause", J.text clause ]
        | Discharge.DesignTimeVerdict.IgnoresParticipants variables ->
            J.object [ "case", J.text "IgnoresParticipants"; "variables", J.list J.text variables ]
        | Discharge.DesignTimeVerdict.Pending blockers ->
            J.object [ "case", J.text "Pending"; "blockers", J.list J.text blockers ]
        | Discharge.DesignTimeVerdict.Undecided stageName ->
            J.object [ "case", J.text "Undecided"; "stage", J.text stageName ]
        | Discharge.DesignTimeVerdict.SolverUnavailable -> J.object [ "case", J.text "SolverUnavailable" ]

    let diagnostic (obligation: ObligationView) (result: ProofResult) =
        let severity =
            match result.State with
            | "refuted" | "vacuous" | "counterexample" -> Some 1
            | "pending" -> Some 3
            | _ -> None
        match obligation.Range, severity, result.Detail with
        | Some span, Some level, Some detail ->
            Some (span.FilePath, J.object [
                "range", Wire.range span; "severity", J.integer level
                "code", J.text obligation.Id; "source", J.text "CCS"; "message", J.text detail ])
        | _ -> None

    let obligation (obligation: ObligationView) (result: ProofResult) =
        let receipt = result.Receipt
        let stages select = receipt |> Option.map (select >> J.list stage) |> Option.defaultValue (J.list stage [])
        J.object [
            "id", J.text obligation.Id; "kind", J.text obligation.Kind; "logic", J.text obligation.Logic
            "statement", J.text obligation.Statement; "source", J.text obligation.Source; "refs", J.list J.text obligation.Refs
            "premises", obligation.Premises |> J.list (fun p -> J.text (sprintf "%s: %s (%s, node %d)" (p.Name |> Option.defaultValue p.Kind) p.Type p.Kind p.NodeId))
            "location", J.optional Wire.location obligation.Range; "smtLib", J.optional J.text obligation.SmtLib
            "queryHash", J.optional J.text obligation.QueryHash; "missingPremises", J.list J.text obligation.MissingPremises
            "premisesSmtLib", J.optional J.text obligation.PremisesSmtLib
            "role", J.optional J.text obligation.Role; "trustedBase", JsonValue.Array obligation.TrustedBase
            "participants", J.list J.text (receipt |> Option.map _.Participants |> Option.defaultValue [])
            "ignoredParticipants", J.list J.text (receipt |> Option.map _.IgnoredParticipants |> Option.defaultValue [])
            "premiseChecks", stages _.Premises
            "nonVacuity", stages _.NonVacuity
            "clauseResults", stages _.NonVacuity
            "evidence", stages _.Evidence
            "status", J.object [ "phase", J.text "source"; "state", J.text result.State
                                 "detail", J.optional J.text result.Detail; "solver", J.text result.Solver
                                 "verdict", J.optional verdict (receipt |> Option.map _.Verdict) ] ]

/// Standard LSP transport over the compiler-owned editing session. No inference
/// or obligation construction is performed by this adapter.
type Server(rpc: JsonRpc, configuredProject: string) =
    let gate = obj()
    let lifecycleGate = obj()
    let dispatchSlots = new SemaphoreSlim(2)
    let mutable session: EditorSession option = None
    let mutable sources: Map<string, string> = Map.empty
    let mutable versions: Map<string, int> = Map.empty
    let mutable generation = 0L
    let mutable pending: Task<EditorSnapshot option> = Task.FromResult None
    let mutable proofCancellation = new CancellationTokenSource()
    let mutable proofResults: Map<string, ProofResult> = Map.empty
    let mutable receiptCache: Map<string * string option * string option * string, ProofResult> = Map.empty
    let proofOwnership = ProofTaskOwnership()
    let mutable stopping = false
    let mutable published: Set<string> = Set.empty
    let mutable inputFiles: Set<string> = Set.empty
    let mutable watchers: FileSystemWatcher list = []
    let mutable inputChanged: unit -> unit = ignore

    let watchInputs files =
        let next = files |> Set.ofList
        let changed = next <> inputFiles
        if changed then
            for watcher in watchers do watcher.Dispose()
            inputFiles <- next
            let directories = next |> Seq.map Path.GetDirectoryName |> Seq.distinct |> Seq.filter Directory.Exists
            watchers <-
                [ for directory in directories do
                    let watcher = new FileSystemWatcher(directory)
                    watcher.NotifyFilter <- NotifyFilters.FileName ||| NotifyFilters.LastWrite ||| NotifyFilters.Size
                    let changed path =
                        let relevant = lock gate (fun () -> not stopping && Set.contains (Path.GetFullPath(path).Replace('\\', '/')) inputFiles)
                        if relevant then inputChanged()
                    watcher.Changed.Add(fun e -> changed e.FullPath)
                    watcher.Created.Add(fun e -> changed e.FullPath)
                    watcher.Deleted.Add(fun e -> changed e.FullPath)
                    watcher.Renamed.Add(fun e -> changed e.OldFullPath; changed e.FullPath)
                    // An overflow means the event stream cannot establish freshness.
                    watcher.Error.Add(fun _ -> if not stopping then inputChanged())
                    watcher.EnableRaisingEvents <- true
                    yield watcher ]
        changed

    let notify methodName value =
        let fields =
            match value with
            | JsonValue.Object fields -> fields
            | _ -> []
        let parameters = Dictionary<string, obj>()
        for name, value in fields do parameters[name] <- box value
        rpc.NotifyWithParameterObjectAsync(methodName, parameters)
    let log message = notify "window/logMessage" (J.object ["type", J.integer 1; "message", J.text message])
    let invalidateProofs () =
        generation <- generation + 1L
        let previous = proofCancellation
        proofCancellation <- new CancellationTokenSource()
        proofResults <- Map.empty
        proofOwnership.Retire previous |> ignore

    let invalidate () : Result<unit, string> =
        invalidateProofs()
        match session with
        | None -> Ok ()
        | Some s -> s.Invalidate() |> Result.map ignore

    let closeEditor (editor: EditorSession option) : Result<unit, string> =
        match editor with
        | None -> Ok ()
        | Some value ->
            let closeOutcome =
                try
                    match value.CloseAsync().GetAwaiter().GetResult() with
                    | Ok () -> Ok ()
                    | Error error ->
                        let detail =
                            match error with
                            | Clef.Compiler.Project.ProjectWorkspaceError.Closed -> "Closed"
                            | Clef.Compiler.Project.ProjectWorkspaceError.Superseded -> "Superseded"
                            | Clef.Compiler.Project.ProjectWorkspaceError.Released -> "Released"
                            | Clef.Compiler.Project.ProjectWorkspaceError.InvalidRevision -> "InvalidRevision"
                            | Clef.Compiler.Project.ProjectWorkspaceError.ConflictingInputs -> "ConflictingInputs"
                            | Clef.Compiler.Project.ProjectWorkspaceError.Busy -> "Busy"
                            | Clef.Compiler.Project.ProjectWorkspaceError.LifetimeLimitReached -> "LifetimeLimitReached"
                            | Clef.Compiler.Project.ProjectWorkspaceError.CheckFailed reason -> sprintf "CheckFailed \"%s\"" reason
                            | Clef.Compiler.Project.ProjectWorkspaceError.HostFailed reason -> sprintf "HostFailed \"%s\"" reason
                        Error (sprintf "Editor close failed: %s" detail)
                with error -> Error error.Message
            // Close has joined the checker, so withdrawn consumers cannot add
            // another diagnostic after this final drain. A closed transport
            // falls back to stderr without hiding the original close failure.
            for diagnostic in value.DrainDiagnostics() do
                let (Fidelity.FSharp.Incremental.AttemptId attempt) = diagnostic.Attempt
                let message = sprintf "CCS attempt AttemptId %dUL: %s: %s" attempt diagnostic.Failure.Code diagnostic.Failure.Message
                try log message |> fun work -> work.GetAwaiter().GetResult()
                with _ -> Console.Error.WriteLine message
            closeOutcome

    let closeOwners editor : Result<unit, string> =
        let failures = ResizeArray<string>()
        match closeEditor editor with
        | Ok () -> ()
        | Error reason -> failures.Add reason
        // Always join solver/process work, even when compiler close failed.
        try proofOwnership.JoinAsync().GetAwaiter().GetResult()
        with error -> failures.Add error.Message
        if failures.Count > 0 then
            Error ("Editor ownership failed after cleanup: " + String.concat "; " failures)
        else
            Ok ()

    let stop () : Result<unit, string> =
        lock lifecycleGate (fun () ->
            let editor = lock gate (fun () ->
                if not stopping then
                    stopping <- true
                    // Retirement does not need another bounded edit admission.
                    invalidateProofs()
                    receiptCache <- Map.empty
                    proofOwnership.Seal()
                let previous = session
                session <- None
                previous)
            // The compiler owns physical checking. Never wait for it while
            // holding the gate needed by check completion and publication.
            let outcome = closeOwners editor
            match outcome with
            | Ok () -> ()
            | Error reason -> Console.Error.WriteLine reason
            outcome)

    let sendDiagnostics (stamp: int64) (snapshot: EditorSnapshot) = task {
        let sends = lock gate (fun () ->
            if generation <> stamp || stopping then []
            else
                let byFile = snapshot.Diagnostics |> List.choose (fun d -> d.Range |> Option.map (fun r -> r.FilePath, (d, r))) |> List.groupBy fst |> Map.ofList
                let proofDiagnostics =
                    snapshot.Obligations |> List.choose (fun obligation ->
                        Map.tryFind obligation.Id proofResults |> Option.bind (ProofView.diagnostic obligation))
                    |> List.groupBy fst |> Map.ofList
                let files = Set.unionMany [published; snapshot.Sources |> Seq.map (fun s -> s.FilePath) |> Set.ofSeq; proofDiagnostics |> Map.keys |> Set.ofSeq]
                published <- files
                [ for file in files do
                    let diagnostics =
                        Map.tryFind file byFile |> Option.defaultValue []
                        |> List.map (fun (_, (d, span)) ->
                            J.object [
                                "range", Wire.range span
                                "severity", J.integer (match d.EffectiveSeverity with "Error" -> 1 | "Warning" -> 2 | _ -> 3)
                                "tags", J.list J.integer (if d.IsUnnecessary then [1] else [])
                                "code", J.text d.Code; "source", J.text "CCS"; "message", J.text d.Message ])
                        |> fun diagnostics -> diagnostics @ (Map.tryFind file proofDiagnostics |> Option.defaultValue [] |> List.map snd)
                    // Omit version for a file that has not been opened by this client.
                    let payload = J.object [
                        "uri", J.text (Wire.uri file)
                        match Map.tryFind file versions with Some version -> "version", J.integer version | None -> ()
                        "diagnostics", JsonValue.Array diagnostics ]
                    yield notify "textDocument/publishDiagnostics" payload ])
        do! Task.WhenAll(sends)
        if lock gate (fun () -> generation = stamp && not stopping) then
            do! notify "clef/proofsChanged" (J.object ["checkGeneration", J.text (string stamp)])
    }

    let receiptKey (snapshot: EditorSnapshot) (obligation: ObligationView) =
        obligation.QueryHash |> Option.map (fun _ -> snapshot.CompilerIdentity, obligation.QueryHash, obligation.PremisesSmtLib, ProofReceipts.solver())

    let publish (stamp: int64) (snapshot: EditorSnapshot) = task {
        let token = lock gate (fun () -> proofCancellation.Token)
        let proceed = lock gate (fun () ->
            if generation <> stamp || stopping then false
            elif watchInputs snapshot.InputFiles then
                inputChanged()
                false
            else true)
        if proceed then
            try
                lock gate (fun () ->
                    if generation = stamp && not stopping then
                        for obligation in snapshot.Obligations do
                            match receiptKey snapshot obligation |> Option.bind (fun key -> Map.tryFind key receiptCache) with
                            | Some result when result.Receipt |> Option.exists (fun receipt -> receipt.ObligationId = obligation.Id) ->
                                proofResults <- Map.add obligation.Id result proofResults
                            | _ -> ())
                do! sendDiagnostics stamp snapshot
                // Pending receipts do not invoke the solver. Publish compiler
                // diagnostics first, then add clef's exact pending blockers.
                let pending = snapshot.Obligations |> List.filter (fun obligation -> obligation.SmtLib.IsNone)
                let pendingAdmission = lock gate (fun () ->
                    if generation <> stamp || stopping then Error "Generation superseded or server stopping."
                    else
                        let rec loop acc = function
                            | [] -> Ok (List.rev acc)
                            | obligation :: rest ->
                                match proofOwnership.Own(fun () -> ProofReceipts.checkAsync obligation token) with
                                | Ok work -> loop ((obligation, work) :: acc) rest
                                | Error reason -> Error reason
                        loop [] pending)
                match pendingAdmission with
                | Error reason ->
                    if lock gate (fun () -> generation = stamp && not stopping) then
                        do! log ("Pending proof admission refused: " + reason)
                | Ok pendingTasks ->
                    let! pendingResults = Task.WhenAll(pendingTasks |> List.map snd)
                    lock gate (fun () ->
                        if generation = stamp && not stopping then
                            for (obligation, _), result in List.zip pendingTasks (Array.toList pendingResults) do
                                proofResults <- Map.add obligation.Id result proofResults)
                    if not pending.IsEmpty then do! sendDiagnostics stamp snapshot
                    let dispatch = lock gate (fun () ->
                        if generation <> stamp || stopping || not snapshot.ParseFailures.IsEmpty || snapshot.Failure.IsSome ||
                           (snapshot.Diagnostics |> List.exists (fun d -> d.EffectiveSeverity = "Error" && d.Code <> "CCS8403")) then []
                        else snapshot.Obligations |> List.filter (fun obligation -> not (Map.containsKey obligation.Id proofResults)))
                    for obligation in dispatch do
                        let dispatchOutcome = lock gate (fun () ->
                            if generation <> stamp || stopping then Ok ()
                            else
                                proofOwnership.Own(fun () -> task {
                                    try
                                        do! dispatchSlots.WaitAsync token
                                        let! result = task {
                                            try return! ProofReceipts.checkAsync obligation token
                                            finally dispatchSlots.Release() |> ignore
                                        }
                                        let current = lock gate (fun () ->
                                            if generation <> stamp || stopping then false
                                            else
                                                proofResults <- Map.add obligation.Id result proofResults
                                                if List.contains result.State ["proved"; "refuted"; "vacuous"; "counterexample"] then
                                                    receiptKey snapshot obligation |> Option.iter (fun key -> receiptCache <- Map.add key result receiptCache)
                                                true)
                                        if current then do! sendDiagnostics stamp snapshot
                                    with :? OperationCanceledException when token.IsCancellationRequested -> ()
                                })
                                |> Result.map ignore)
                        match dispatchOutcome with
                        | Ok () -> ()
                        | Error reason ->
                            if lock gate (fun () -> generation = stamp && not stopping) then
                                do! log ("Proof dispatch admission refused: " + reason)
            with :? OperationCanceledException when token.IsCancellationRequested -> ()
        if lock gate (fun () -> generation = stamp) then
            for failure in snapshot.ParseFailures do
                do! log (sprintf "%s: %s" failure.FilePath (String.concat "\n" failure.Messages))
            for diagnostic in snapshot.Diagnostics do
                if diagnostic.Range.IsNone then do! log (sprintf "%s: %s" diagnostic.Code diagnostic.Message)
            match snapshot.Failure with
            | Some message -> do! log message
            | None -> ()
    }

    let startCheck () =
        let scheduled = lock gate (fun () ->
            // A queued watcher callback may arrive after shutdown or disposal.
            if stopping then None
            else
                let invalidationLog =
                    match invalidate() with
                    | Ok () -> []
                    | Error reason -> [ log ("Editor invalidation refused: " + reason) ]
                let withdrawals =
                    invalidationLog @
                    [ for file in published do
                        yield notify "textDocument/publishDiagnostics" (J.object [
                            "uri", J.text (Wire.uri file)
                            "diagnostics", JsonValue.Array [] ]) ]
                match session with
                | Some s ->
                    let requested, inputs, token = generation, sources, proofCancellation.Token
                    pending <- task {
                        try
                            // Invalidate immediately, but let a burst of edits or file
                            // notifications settle before entering the compiler.
                            do! Task.Delay(150, token)
                            let work = lock gate (fun () ->
                                if stopping || requested <> generation then Task.FromResult None
                                else s.CheckAsync inputs)
                            return! work.WaitAsync(token)
                        with :? OperationCanceledException -> return None
                    }
                    Some (generation, pending, withdrawals)
                | None -> None)
        match scheduled with
        | None -> ()
        | Some (stamp, work, withdrawals) ->
            let completion = task {
                do! Task.WhenAll withdrawals
                if not withdrawals.IsEmpty && lock gate (fun () -> generation = stamp && not stopping) then
                    do! notify "clef/proofsChanged" (J.object ["checkGeneration", J.text (string stamp)])
                let! result = work
                match result with
                | Some snapshot ->
                    let publication: Task = lock gate (fun () ->
                        if generation = stamp && not stopping then
                            match proofOwnership.Own(fun () -> publish stamp snapshot) with
                            | Ok taskWork -> taskWork :> Task
                            | Error reason -> log ("Snapshot publication refused: " + reason)
                        else Task.CompletedTask)
                    do! publication
                | None -> ()
            }
            completion.ContinueWith((fun (t: Task) -> if t.IsFaulted then Console.Error.WriteLine(t.Exception.GetBaseException().Message)), TaskScheduler.Default) |> ignore

    do inputChanged <- startCheck

    let current (file: string) (expectedVersion: int option) (cancellation: CancellationToken) : Task<Result<int64 * EditorSnapshot, int * string>> = task {
        cancellation.ThrowIfCancellationRequested()
        let stamp, work = lock gate (fun () -> generation, pending)
        // A caller may abandon its wait without cancelling the shared check.
        let! snapshot = work.WaitAsync(cancellation)
        return lock gate (fun () ->
            cancellation.ThrowIfCancellationRequested()
            if stopping || stamp <> generation then Error (Wire.changed())
            else
                match expectedVersion with
                | Some expected when Map.tryFind file versions <> Some expected -> Error (Wire.changed())
                | _ ->
                    match snapshot with
                    | Some value when watchInputs value.InputFiles ->
                        inputChanged()
                        Error (Wire.changed())
                    | Some value when not value.ParseFailures.IsEmpty ->
                        let files = value.ParseFailures |> List.map (fun f -> Path.GetFileName f.FilePath) |> String.concat ", "
                        Error (Wire.error -32002 ("CCS could not parse " + files + ". See Lattice output for parser messages."))
                    | Some value when value.Failure.IsNone -> Ok (stamp, value)
                    | Some value -> Error (Wire.error -32002 (value.Failure |> Option.defaultValue "Project checking failed."))
                    | None -> Error (Wire.error -32002 "No checked project is available."))
    }

    [<JsonRpcMethod("initialize")>]
    member _.Initialize(parameters: JsonValue) : Task<JsonValue> =
        let rootResult =
            match Wire.optional "rootUri" parameters with
            | Some (JsonValue.String value) -> Wire.tryPath value
            | _ -> Ok (Directory.GetCurrentDirectory())
        rootResult
        |> Result.bind (fun root ->
            if configuredProject <> "" then Ok (Path.GetFullPath configuredProject)
            else
                match Directory.GetFiles(root, "*.fidproj") with
                | [| project |] -> Ok project
                | [||] -> Error (Wire.error -32602 "Open a folder containing one .fidproj, or configure --project with an explicit path.")
                | _ -> Error (Wire.error -32602 "Multiple .fidproj files: select one with --project."))
        |> Result.bind (fun project ->
            lock lifecycleGate (fun () ->
                let previousResult = lock gate (fun () ->
                    if stopping then Error (Wire.error -32002 "The server is shutting down.")
                    else
                        // Replace by closing the old owner, not by reserving an edit.
                        invalidateProofs()
                        let previous = session
                        session <- None
                        pending <- Task.FromResult None
                        Ok previous)
                previousResult
                |> Result.bind (fun previous ->
                    closeOwners previous |> Result.mapError (Wire.error -32002))
                |> Result.map (fun () ->
                    lock gate (fun () -> session <- Some (EditorSession project)))))
        |> Result.map (fun () ->
            J.object [
                "capabilities", J.object [
                    "positionEncoding", J.text "utf-16"
                    "textDocumentSync", J.object ["openClose", J.boolean true; "change", J.integer 1]
                    "hoverProvider", J.boolean true; "definitionProvider", J.boolean true
                    "experimental", J.object ["clefProofs", J.object ["version", J.integer 1]] ]
                "serverInfo", J.object ["name", J.text "Lattice (CCS)"; "version", J.text "0.1.0"] ])
        |> Wire.toRpcResultTask

    [<JsonRpcMethod("initialized")>]
    member _.Initialized(_parameters: JsonValue) = startCheck()

    [<JsonRpcMethod("textDocument/didOpen")>]
    member _.Open(parameters: JsonValue) =
        let document = Wire.field "textDocument" parameters
        match Wire.tryPath (Wire.text "uri" document) with
        | Error _ -> ()
        | Ok file ->
            if Wire.text "languageId" document = "clef" && (file.EndsWith(".clef", StringComparison.Ordinal) || file.EndsWith(".fs", StringComparison.Ordinal)) then
                lock gate (fun () ->
                    sources <- Map.add file (Wire.text "text" document) sources
                    versions <- Map.add file (Wire.number "version" document) versions
                    startCheck())

    [<JsonRpcMethod("textDocument/didChange")>]
    member _.Change(parameters: JsonValue) : Task =
        let document = Wire.field "textDocument" parameters
        Wire.tryPath (Wire.text "uri" document)
        |> Result.bind (fun file ->
            let version = Wire.number "version" document
            let changes = Wire.field "contentChanges" parameters |> J.asArray |> List.toArray
            if changes.Length <> 1 then
                Error (Wire.error -32602 "Lattice currently requires full-document synchronization.")
            elif Wire.optional "range" changes[0] |> Option.isSome then
                Error (Wire.error -32602 "Ranged edits were not negotiated.")
            else
                lock gate (fun () ->
                    match Map.tryFind file versions with
                    | Some previous when version > previous ->
                        versions <- Map.add file version versions
                        sources <- Map.add file (Wire.text "text" changes[0]) sources
                        startCheck()
                    | _ -> ())
                Ok ())
        |> Wire.toRpcUnitTask

    [<JsonRpcMethod("textDocument/didClose")>]
    member _.Close(parameters: JsonValue) =
        match Wire.field "textDocument" parameters |> Wire.text "uri" |> Wire.tryPath with
        | Error _ -> ()
        | Ok file ->
            lock gate (fun () ->
                sources <- Map.remove file sources
                versions <- Map.remove file versions
                startCheck())

    [<JsonRpcMethod("workspace/didChangeWatchedFiles")>]
    member _.FilesChanged(_parameters: JsonValue) = startCheck()

    [<JsonRpcMethod("$/setTrace")>]
    member _.Trace(_parameters: JsonValue) = ()

    [<JsonRpcMethod("textDocument/hover")>]
    member _.Hover(parameters: JsonValue) : Task<JsonValue> =
        Wire.toRpcTask (task {
            match Wire.field "textDocument" parameters |> Wire.text "uri" |> Wire.tryPath with
            | Error err -> return Error err
            | Ok file ->
                let position = Wire.field "position" parameters
                match! current file None CancellationToken.None with
                | Error err -> return Error err
                | Ok (stamp, snapshot) ->
                    return lock gate (fun () ->
                        if stamp <> generation then Error (Wire.changed())
                        else
                            match session |> Option.bind (fun s -> s.TryHover(snapshot.Revision, file, Wire.number "line" position, Wire.number "character" position)) with
                            | None -> Ok JsonValue.Null
                            | Some hover ->
                                let title = match hover.Name with Some name -> name + ": " + hover.Type | None -> hover.Type
                                let facts =
                                    (hover.ValueRange |> Option.map (fun r -> "\nRange: " + r) |> Option.defaultValue "")
                                    + (hover.SelectedRepresentation |> Option.map (fun r -> "\nRepresentation: " + r) |> Option.defaultValue "")
                                Ok (J.object ["contents", J.object ["kind", J.text "plaintext"; "value", J.text (title + facts)]
                                              "range", Wire.range hover.Range]))
        })

    [<JsonRpcMethod("textDocument/definition")>]
    member _.Definition(parameters: JsonValue) : Task<JsonValue> =
        Wire.toRpcTask (task {
            match Wire.field "textDocument" parameters |> Wire.text "uri" |> Wire.tryPath with
            | Error err -> return Error err
            | Ok file ->
                let position = Wire.field "position" parameters
                match! current file None CancellationToken.None with
                | Error err -> return Error err
                | Ok (stamp, snapshot) ->
                    return lock gate (fun () ->
                        if stamp <> generation then Error (Wire.changed())
                        else
                            session |> Option.bind (fun s -> s.TryHover(snapshot.Revision, file, Wire.number "line" position, Wire.number "character" position))
                            |> Option.bind (fun h -> h.Definition) |> J.optional Wire.location |> Ok)
        })

    /// Read-only startup projection; all order, source identity and pending
    /// facts were constructed in CCS. The transport performs no selection.
    [<JsonRpcMethod("clef/programInitialization")>]
    member _.ProgramInitialization(parameters: JsonValue) : Task<JsonValue> =
        Wire.toRpcTask (task {
            let document = Wire.field "textDocument" parameters
            let uri = Wire.text "uri" document
            match Wire.tryPath uri with
            | Error err -> return Error err
            | Ok file ->
                let version = Wire.number "version" document
                match! current file (Some version) CancellationToken.None with
                | Error err -> return Error err
                | Ok (stamp, snapshot) ->
                    return lock gate (fun () ->
                        if generation <> stamp || Map.tryFind file versions <> Some version then Error (Wire.changed())
                        else
                            let plan = snapshot.ProgramInitialization |> J.optional (fun value ->
                                J.object ["entry", Wire.node value.Entry; "sourceEntry", Wire.node value.SourceEntry
                                          "spineNodeId", J.integer value.SpineNodeId; "entryCallNodeId", J.integer value.EntryCallNodeId
                                          "initializers", value.Initializers |> J.list (fun row ->
                                              J.object ["ordinal", J.integer row.Ordinal; "module", Wire.node row.Module
                                                        "binding", Wire.node row.Binding; "value", Wire.node row.Value
                                                        "requiresProgramStorage", J.boolean row.RequiresProgramStorage
                                                        "hasProgramAuthority", J.boolean row.HasProgramAuthority]) ])
                            Ok (J.object ["textDocument", J.object ["uri", J.text uri; "version", J.integer version]
                                          "checkGeneration", J.text (string stamp); "compilerIdentity", J.text snapshot.CompilerIdentity; "plan", plan
                                          "pending", snapshot.ProgramInitializationPending |> J.list (fun value ->
                                              J.object ["site", Wire.node value.Site; "sources", J.list Wire.node value.Sources; "reason", J.text value.Reason]) ]))
        })

    [<JsonRpcMethod("clef/proofs")>]
    member _.Proofs(parameters: JsonValue, cancellation: CancellationToken) : Task<JsonValue> =
        Wire.toRpcTask (task {
            let document = Wire.field "textDocument" parameters
            let uri = Wire.text "uri" document
            match Wire.tryPath uri with
            | Error err -> return Error err
            | Ok file ->
                let version = Wire.number "version" document
                match! current file (Some version) cancellation with
                | Error err -> return Error err
                | Ok (stamp, snapshot) ->
                    let selected = snapshot.Obligations |> List.filter (fun o ->
                        o.Range |> Option.exists (fun r -> r.FilePath = file)
                        || o.Premises |> List.exists (fun p -> p.Range |> Option.exists (fun r -> r.FilePath = file)))
                    return lock gate (fun () ->
                        cancellation.ThrowIfCancellationRequested()
                        if generation <> stamp || Map.tryFind file versions <> Some version then Error (Wire.changed())
                        else
                            let obligations = selected |> List.map (fun obligation ->
                                let result = Map.tryFind obligation.Id proofResults |> Option.defaultWith (fun () ->
                                    { State = "not-dispatched"; Detail = None; Solver = ProofReceipts.solver ()
                                      QueryHash = obligation.QueryHash; Receipt = None })
                                ProofView.obligation obligation result)
                            Ok (J.object ["textDocument", J.object ["uri", J.text uri; "version", J.integer version]
                                          "checkGeneration", J.text (string stamp); "compilerIdentity", J.text snapshot.CompilerIdentity
                                          "obligations", J.list id obligations]))
        })

    [<JsonRpcMethod("shutdown")>]
    member _.Shutdown() =
        match stop() with
        | Ok () -> JsonValue.Null
        | Error reason -> J.object ["error", J.text reason]

    [<JsonRpcMethod("exit")>]
    member _.Exit() = rpc.Dispose()

    interface IDisposable with
        member _.Dispose() =
            try
                match stop() with
                | Ok () -> ()
                | Error reason -> Console.Error.WriteLine("Lattice server dispose stop failure: " + reason)
            with error ->
                Console.Error.WriteLine("Lattice server dispose exception: " + error.Message)
            for watcher in watchers do watcher.Dispose()
            proofCancellation.Dispose()
            dispatchSlots.Dispose()
