namespace Clef.Compiler.Editor

open System
open System.IO
open System.Security.Cryptography
open System.Text
open System.Threading
open System.Threading.Tasks
open Microsoft.FSharp.Reflection
open Fidelity.Data.JSON
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Clef.Compiler.PSGSaturation.SemanticGraph.Core
open Clef.Compiler.Project
module CompilerDiagnostics = Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics
module Discharge = Clef.Compiler.Nanopass.ObligationDischarge
module ProgramInitialization = Clef.Compiler.PSGSaturation.SemanticGraph.ProgramInitialization

module private Projection =
    let path (value: string) = Path.GetFullPath(value).Replace('\\', '/')
    let hash (bytes: byte array) = Convert.ToHexStringLower(SHA256.HashData bytes)
    let compilerIdentity =
        lazy (typeof<SemanticNode>.Assembly.Location |> File.ReadAllBytes |> hash)

    let inputFiles projectPath =
        let visited = System.Collections.Generic.HashSet<string>(StringComparer.Ordinal)
        let inputs = System.Collections.Generic.SortedSet<string>(StringComparer.Ordinal)
        let rec visit manifest =
            let manifest = path manifest
            inputs.Add manifest |> ignore
            if visited.Add manifest then
                // Use the compiler loader's exact dependency paths and declared
                // source base. There is no manifest-name or directory heuristic.
                match FidprojLoader.load manifest with
                | Error _ -> () // Keep its known path for repair; the check reports the failure.
                | Ok options ->
                    for source in options.SourceFiles do
                        inputs.Add(path (Path.Combine(options.ProjectDirectory, source))) |> ignore
                    for dependency in options.Dependencies do
                        // This matches SourceResolver: dependencies without a
                        // local Path are not source inputs in current CCS.
                        dependency.Path |> Option.iter visit
        visit projectPath
        inputs |> Seq.toList

    let span (range: SourceRange) : SourceSpan option =
        if String.IsNullOrWhiteSpace range.File || range.Start.Line < 1 || range.End.Line < 1 then None
        else
            Some {
                FilePath = path range.File
                StartLine = range.Start.Line - 1; StartCharacter = range.Start.Column
                EndLine = range.End.Line - 1; EndCharacter = range.End.Column
            }

    let kindName kind =
        let case, _ = FSharpValue.GetUnionFields(kind, typeof<SemanticKind>)
        case.Name

    let sourceType (value: SemanticNode) =
        // Closure elaboration adds semantic capture formals. Public source views
        // use the compiler-retained signature, including its inferred dimensions.
        match value.Metadata.TryFind ClosureMetadata.SourceSignature with
        | Some (MetadataValue.Type signature) -> signature
        | _ -> value.Type

    let capturedReference graph =
        let captured = Clef.Compiler.PSGSaturation.SemanticGraph.ClosureEnvironments.tryCapturedSourceReference graph
        let lazyCaptured = Clef.Compiler.PSGSaturation.SemanticGraph.LazyValues.tryCapturedSourceReference graph
        fun occurrence -> captured occurrence |> Option.orElseWith (fun () -> lazyCaptured occurrence)

    let sourceDefinition graph =
        let promoted = Clef.Compiler.PSGSaturation.SemanticGraph.ClosureEnvironments.trySourceDeclaration graph
        let captured = capturedReference graph
        fun (value: SemanticNode) ->
            let declaration =
                match captured value.Id |> Option.orElseWith (fun () -> promoted value.Id) with
                | Some declaration -> Some declaration
                | None ->
                    match value.Kind with
                    | SemanticKind.VarRef(_, Some declaration) -> Some declaration
                    | _ -> None
            declaration |> Option.map (Clef.Compiler.PSGSaturation.SemanticGraph.DirectCaptures.sourceDefinition graph)

    let declarationName kind =
        match kind with
        | SemanticKind.Binding(name, _, _, _) | SemanticKind.VarRef(name, _)
        | SemanticKind.PatternBinding name -> Some name
        | _ -> None

    let node (value: SemanticNode) : NodeView = {
        NodeId = NodeId.value value.Id
        Name = declarationName value.Kind
        Kind = kindName value.Kind
        // Reading substitutions and formatting remain compiler operations.
        Type = sourceType value |> Clef.Compiler.NativeTypedTree.UnionFind.applySubst |> formatType
        Range = span value.Range
        IsReachable = value.IsReachable
        ValueRange = value.ValueRange |> Option.map ValueRange.render
    }

    let diagnostic (value: CompilerDiagnostics.Diagnostic) : DiagnosticView = {
        Severity = string value.Severity
        EffectiveSeverity = string (CompilerDiagnostics.Diagnostic.effectiveSeverity value)
        Code = value.Code; Message = value.Message; Range = span value.Range
        RelatedNodeIds = value.RelatedNodes |> List.map NodeId.value
        Reachability = string value.Reachability
        IsUnnecessary = CompilerDiagnostics.Diagnostic.isUnnecessary value
    }

    let private ledgerFields (obligation: ObligationInfo) : Result<string option * JsonValue list, string> =
        let field name fields =
            fields
            |> List.tryPick (fun (key, value) -> if key = name then Some value else None)

        match Discharge.ledgerJson [ obligation ] |> Json.parse with
        | Error err -> Error (sprintf "Obligation ledger JSON parse failed for '%s': %s" obligation.Id err)
        | Ok(JsonValue.Object root) ->
            match field "obligations" root with
            | Some(JsonValue.Array [ JsonValue.Object fields ]) ->
                let roleResult =
                    match field "role" fields with
                    | None | Some JsonValue.Null -> Ok None
                    | Some(JsonValue.String value) -> Ok (Some value)
                    | _ -> Error (sprintf "Obligation ledger 'role' must be a JSON string for '%s'." obligation.Id)
                let trustedResult =
                    match field "trustedBase" fields with
                    | None | Some JsonValue.Null -> Ok []
                    | Some(JsonValue.Array rows) -> Ok rows
                    | _ -> Error (sprintf "Obligation ledger 'trustedBase' must be a JSON array for '%s'." obligation.Id)
                roleResult |> Result.bind (fun role -> trustedResult |> Result.map (fun trusted -> role, trusted))
            | _ -> Error (sprintf "Obligation ledger JSON must contain exactly one obligation object for '%s'." obligation.Id)
        | _ -> Error (sprintf "Obligation ledger JSON root must be an object for '%s'." obligation.Id)

    let private premisesQuery (obligation: ObligationInfo) =
        match obligation.Body with
        | ObligationBody.ForeignResultCoverage model ->
            model
            |> Clef.Compiler.Baker.Ingredients.PublishedFactRows.mapForeignResultCoverageModel
            |> Fidelity.PSG.ForeignResultCoverage.ofModel
            |> Result.toOption
            |> Option.map Fidelity.PSG.ForeignResultCoverage.premisesQuery
        | _ -> None

    let freeze revision projectPath (result: ProjectCheckResult) =
        let graph = result.CheckResult.Graph
        let nodes = graph.Nodes |> Map.map (fun _ value -> node value)
        let startup = ProgramInitialization.read graph |> Option.map (fun plan -> {
            Entry = nodes[plan.EntryBinding]; SourceEntry = nodes[plan.SourceBinding]
            SpineNodeId = NodeId.value plan.Spine; EntryCallNodeId = NodeId.value plan.EntryCall
            Initializers = plan.Initializers |> List.map (fun row -> {
                Ordinal = row.Ordinal; Module = nodes[row.Module]
                Binding = nodes[row.Binding]; Value = nodes[row.Initializer]
                RequiresProgramStorage = plan.ValueBindings.Contains row.Binding
                HasProgramAuthority = (ProgramInitialization.tryValueAuthority graph row.Binding).IsSome }) })
        let startupPending = graph.Edges |> List.choose (fun edge ->
            match edge.Class, edge.Role with
            | EdgeClass.Provenance, EdgeRole.ProgramInitializationPending reason ->
                Some { Site = nodes[edge.Target]; Sources = edge.Sources |> List.map (fun id -> nodes[id]); Reason = reason }
            | _ -> None)
        let ledgerErrors = ResizeArray<string>()
        let obligations =
            SemanticGraph.obligations graph
            |> List.map (fun (value, obligation) ->
                let query, missing =
                    match Discharge.trySmtLib [obligation] with
                    | Ok query -> Some query, []
                    | Error unavailable -> None, unavailable |> List.collect _.MissingPremises
                let premises =
                    SemanticGraph.edgesInto value.Id graph
                    |> List.filter (fun edge -> edge.Class = EdgeClass.Obligation)
                    |> List.collect (fun edge -> edge.Sources)
                    |> List.distinct
                    |> List.choose (fun id -> Map.tryFind id nodes)
                let role, trusted =
                    match ledgerFields obligation with
                    | Ok (r, t) -> r, t
                    | Error err ->
                        ledgerErrors.Add err
                        None, []
                {
                    Id = obligation.Id; NodeId = NodeId.value value.Id
                    Kind = obligation.Kind; Logic = obligation.Logic
                    Statement = obligation.Statement; Source = obligation.Source; Refs = obligation.Refs
                    Range = span value.Range; Premises = premises
                    SmtLib = query; QueryHash = query |> Option.map (Encoding.UTF8.GetBytes >> hash)
                    MissingPremises = missing
                    PremisesSmtLib = premisesQuery obligation
                    Role = role; TrustedBase = trusted
                    Obligation = obligation
                })
        let sourceDefinition = sourceDefinition graph
        let capturedReference = capturedReference graph
        let domains = graph.Edges |> List.choose (fun edge -> match edge.Role with EdgeRole.NumericDomain domain -> Some domain | _ -> None)
        let carriers = graph.Edges |> List.choose (fun edge -> match edge.Role with EdgeRole.NumericCarrier carrier -> Some carrier | _ -> None)
        let slot = function
            | SettledSlot.Integer(bits, representation) ->
                Some (sprintf "%d-bit%s" bits (representation |> Option.map (sprintf " %s") |> Option.defaultValue ""))
            | SettledSlot.Real bits -> Some (sprintf "%d-bit real" bits)
            | _ -> None
        let representation id anchors =
            let pending =
                domains |> List.tryPick (fun domain ->
                    domain.Unresolved.TryFind id
                    |> Option.orElseWith (fun () ->
                        match domain.OccurrenceRepresentations.TryFind id with
                        | Some (Error reason) -> Some reason
                        | _ -> None))
                |> Option.orElseWith (fun () ->
                    obligations |> List.tryPick (fun obligation ->
                        if (obligation.Kind = "numeric-carrier-coverage" || obligation.Kind = "numeric-operation-proof")
                           && not obligation.MissingPremises.IsEmpty
                           && (List.contains obligation.Id anchors || obligation.Premises |> List.exists (fun premise -> premise.NodeId = NodeId.value id)) then
                            Some (String.concat ", " obligation.MissingPremises)
                        else None))
            let settled =
                domains |> List.tryPick (fun domain ->
                    domain.Values |> List.tryPick (fun carrier ->
                        if carrier.Site = id || carrier.Declaration = Some id then slot carrier.Slot else None)
                    |> Option.orElseWith (fun () -> domain.Elements.TryFind id |> Option.bind slot)
                    |> Option.orElseWith (fun () ->
                        match domain.OccurrenceRepresentations.TryFind id with
                        | Some (Ok (ValueRepresentation.Scalar value)) -> slot value
                        | _ -> None))
                |> Option.orElseWith (fun () -> carriers |> List.tryPick (fun carrier ->
                    if carrier.Site = id || carrier.Declaration = Some id then slot carrier.Slot else None))
            pending |> Option.map (sprintf "pending (%s)") |> Option.orElse settled
        let hovers =
            graph.Nodes
            |> Map.toList
            |> List.choose (fun (id, value) ->
                let view = nodes[id]
                match view.Range, value.Kind with
                | None, _ | _, SemanticKind.Obligation _ -> None
                | Some range, _ ->
                    let definition =
                        sourceDefinition value |> Option.bind (fun source -> nodes.TryFind source)
                    let name =
                        match view.Name, value.Kind with
                        | None, (SemanticKind.EnvironmentRead _ | SemanticKind.EnvironmentBorrow _ | SemanticKind.LazyRead _) ->
                            definition |> Option.bind (fun declaration -> declaration.Name)
                        | _ -> view.Name
                    let anchors =
                        match Map.tryFind ObligationMetadata.Anchors value.Metadata with
                        | Some (MetadataValue.StringList values) -> values
                        | _ -> []
                    Some {
                        NodeId = view.NodeId; Name = name
                        Kind = if capturedReference id |> Option.isSome then "VarRef" else view.Kind
                        Type = view.Type
                        Range = range; Definition = definition |> Option.bind (fun declaration -> declaration.Range); IsReachable = view.IsReachable
                        ValueRange = view.ValueRange
                        SelectedRepresentation = representation id anchors |> Option.orElseWith (fun () -> sourceDefinition value |> Option.bind (fun id -> representation id anchors))
                        ObligationIds = anchors
                    })
        let snapshot = {
            Revision = revision; ProjectPath = projectPath
            CompilerIdentity = compilerIdentity.Value
            Sources = result.SourceFiles |> List.map (fun (file, content) -> { FilePath = path file; Content = content })
            InputFiles = result.InputFiles |> List.map (fst >> path) |> List.distinct |> List.sort
            Diagnostics = result.CheckResult.Diagnostics |> List.map diagnostic
            ParseFailures = result.ParseErrors |> Map.toList |> List.map (fun (file, messages) -> { FilePath = path file; Messages = messages })
            Obligations = obligations; ProgramInitialization = startup
            ProgramInitializationPending = startupPending
            Failure = if ledgerErrors.Count = 0 then None else Some (String.concat "; " ledgerErrors)
        }
        snapshot, hovers

/// A serialized editor read service over the current main CCS project reference.
/// It does not merge or substitute the separate fidelity worktree's semantics.
/// Checks follow CCS's authoritative .fidproj source ordering and platform facts.
type EditorSession(projectPath: string) =
    let projectPath = Projection.path projectPath
    let stateGate = obj()
    let mutable revision = 0L
    let mutable closed = false
    let mutable current: (EditorSnapshot * Map<string, HoverView list>) option = None
    let workspace = new ProjectWorkspace<_>(projectPath, fun result ->
        // Freeze all graph/union-find-dependent presentation while CCS owns its
        // process gate. The editor revision is attached after this immutable view.
        let snapshot, hovers = Projection.freeze 0L projectPath result
        snapshot, (hovers |> List.groupBy (fun view -> view.Range.FilePath) |> Map.ofList))
    let observed work = Async.StartAsTask(work, cancellationToken = CancellationToken.None)
    let describeWorkspaceError = function
        | ProjectWorkspaceError.Closed -> "Closed"
        | ProjectWorkspaceError.Superseded -> "Superseded"
        | ProjectWorkspaceError.Released -> "Released"
        | ProjectWorkspaceError.InvalidRevision -> "InvalidRevision"
        | ProjectWorkspaceError.ConflictingInputs -> "ConflictingInputs"
        | ProjectWorkspaceError.Busy -> "Busy"
        | ProjectWorkspaceError.LifetimeLimitReached -> "LifetimeLimitReached"
        | ProjectWorkspaceError.CheckFailed reason -> sprintf "CheckFailed \"%s\"" reason
        | ProjectWorkspaceError.HostFailed reason -> sprintf "HostFailed \"%s\"" reason

    let reserve () : Result<_, string> =
        lock stateGate (fun () ->
            if closed then Error "The editor session is closed."
            else
                current <- None
                match workspace.BeginReserve() with
                | Error error -> Error (sprintf "Editor reservation refused: %s" (describeWorkspaceError error))
                | Ok reservation ->
                    revision <- reservation.Revision
                    Ok reservation)

    member _.Revision = lock stateGate (fun () -> revision)
    member _.Current = lock stateGate (fun () -> current |> Option.map fst)
    member _.DrainDiagnostics() : Fidelity.FSharp.Incremental.Hosting.HostDiagnostic list = workspace.DrainDiagnostics()
    member _.Invalidate() : Result<int64, string> = reserve () |> Result.map _.Revision

    member _.CheckAsync(volatileContent: Map<string, string>) : Task<EditorSnapshot option> =
        match reserve () with
        | Error reason ->
            let failureSnapshot =
                { Revision = lock stateGate (fun () -> revision)
                  ProjectPath = projectPath
                  CompilerIdentity = Projection.compilerIdentity.Value
                  Sources = []; InputFiles = Projection.inputFiles projectPath
                  Diagnostics = []; ParseFailures = []; Obligations = []
                  ProgramInitialization = None; ProgramInitializationPending = []
                  Failure = Some reason }
            Task.FromResult<EditorSnapshot option>(Some failureSnapshot)
        | Ok reservation ->
            let requested = reservation.Revision
            let inputs = volatileContent |> Map.toList |> List.map (fun (file, text) -> Projection.path file, text) |> Map.ofList
            Task.Run<EditorSnapshot option>(Func<Task<EditorSnapshot option>>(fun () -> task {
                let! acknowledged = reservation.ObserveAsync() |> observed
                let! checkedView = task {
                    match acknowledged with
                    | Error error -> return Error error
                    | Ok _ ->
                        match workspace.BeginDemand(requested, inputs) with
                        | Error error -> return Error error
                        | Ok demand ->
                            let! observedResult =
                                task {
                                    try
                                        return! demand.ObserveAsync() |> observed
                                    with error ->
                                        return Error (ProjectWorkspaceError.CheckFailed error.Message)
                                }
                            let! released = demand.ReleaseAsync() |> observed
                            return released |> Result.bind (fun () -> observedResult)
                }
                let snapshot, index =
                    match checkedView with
                    | Ok(snapshot, index) -> { snapshot with Revision = requested }, index
                    | Error failure ->
                        { Revision = requested; ProjectPath = projectPath
                          CompilerIdentity = Projection.compilerIdentity.Value
                          Sources = []; InputFiles = Projection.inputFiles projectPath
                          Diagnostics = []; ParseFailures = []; Obligations = []
                          ProgramInitialization = None; ProgramInitializationPending = []
                          Failure = Some(describeWorkspaceError failure) }, Map.empty
                return lock stateGate (fun () ->
                    if closed || requested <> revision then None
                    else
                        current <- Some(snapshot, index)
                        Some snapshot)
            }))

    member _.CloseAsync() =
        lock stateGate (fun () ->
            if not closed then
                closed <- true
                current <- None
                revision <- revision + 1L
            workspace.BeginClose() |> ignore)
        workspace.CloseAsync() |> observed

    member _.TryHover(expectedRevision: int64, filePath: string, line: int, character: int) : HoverView option =
        let file = Projection.path filePath
        lock stateGate (fun () ->
            match current with
            | Some (snapshot, index) when snapshot.Revision = expectedRevision ->
                index
                |> Map.tryFind file
                |> Option.bind (fun candidates ->
                    candidates
                    |> List.filter (fun view ->
                        let range = view.Range
                        (line, character) >= (range.StartLine, range.StartCharacter)
                        && (line, character) < (range.EndLine, range.EndCharacter))
                    // Select by the compiler's source intervals. References carry
                    // their resolved definition identity; names are never searched.
                    |> List.sortBy (fun view ->
                        let r = view.Range
                        r.EndLine - r.StartLine, r.EndCharacter - r.StartCharacter,
                        (match view.Kind with "VarRef" | "EnvironmentRead" | "EnvironmentBorrow" -> 0 | "Binding" | "PatternBinding" -> 1 | _ -> 2), view.NodeId)
                    |> List.tryHead
                    // Keep the error node in interval selection so an unresolved name
                    // cannot fall back to a containing expression's unrelated type.
                    |> Option.filter (fun view -> view.Kind <> "Error"))
            | _ -> None)
