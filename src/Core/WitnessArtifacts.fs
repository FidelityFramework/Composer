/// Validate the correspondence received from Alex before target realization.
module Core.WitnessArtifacts

open System
open System.Security.Cryptography
open System.Text
open System.IO
module J = Core.JsonEncoding
open Fidelity.PSG
open Alex.Correspondence
open Alex.Dialects.Core.Types
open Core.Types.WitnessArtifacts

/// Structural operation walking is only physical inventory validation; it does
/// not traverse or reconstruct any source computation.
let rec flatten operation = seq {
    yield operation
    match operation with
    | MLIROp.FuncOp(FuncDef(_, _, _, body, _))
    | MLIROp.NoUnwindFunction(FuncDef(_, _, _, body, _))
    | MLIROp.HWOp(HWModule(_, _, _, body))
    | MLIROp.Block(_, body) | MLIROp.Region body -> yield! Seq.collect flatten body
    | MLIROp.SCFOp(SCFOp.If(_, yes, no, _)) ->
        yield! Seq.collect flatten yes
        yield! Seq.collect flatten (Option.defaultValue [] no)
    | MLIROp.SCFOp(SCFOp.While(condition, body)) -> yield! Seq.collect flatten (condition @ body)
    | MLIROp.SCFOp(SCFOp.For(_, _, _, _, body)) -> yield! Seq.collect flatten body
    | MLIROp.SCFOp(SCFOp.IndexSwitch(_, cases, fallback, _)) ->
        yield! Seq.collect flatten ((List.collect snd cases) @ fallback)
    | _ -> ()
}

let private hash text = SHA256.HashData(Encoding.UTF8.GetBytes(text: string)) |> Convert.ToHexString

let private expectedOutcomes obligations =
    obligations |> List.map (fun (ob: ObligationInfo) -> { Anchor = ob.Id; Source = ob.Source; Verdict = "unsat" })

/// Exact current-source and physical-transcription correspondence. This checks
/// evidence identity; it does not decide an obligation or invoke a solver.
let validateProof scope (proof: ProofEnvelope) =
    let fail message = Error ("Witness proof envelope: " + message)
    let current = (graph scope).Obligations
    let sourceQuery = (graph scope).ObligationQuery
    let sourceFailure =
        proof.Source |> Option.bind (fun receipt ->
            if not (Object.ReferenceEquals(receipt.Revision, graph scope)) || receipt.Obligations <> current then
                Some "PSG discharge belongs to a different graph snapshot or obligation inventory"
            elif receipt.Query <> sourceQuery || receipt.Evidence.InputSha256 <> hash sourceQuery
                 || receipt.Evidence.QuerySha256 <> hash sourceQuery
                 || receipt.Evidence.Stage <> "psg" || receipt.Evidence.Invocation = Guid.Empty
                 || receipt.Evidence.Outcomes <> expectedOutcomes current then
                Some "PSG discharge evidence differs from the exact required queries and outcomes"
            else None)
    let mlirFailure =
        proof.Mlir |> Option.bind (fun receipt ->
            if not (sameScope scope receipt.Scope) || receipt.Operations <> proof.Operations || receipt.Text <> proof.Text then
                Some "MLIR discharge belongs to different witnessed operations or scope"
            else
                match proof.Source with
                | Some source when Object.ReferenceEquals(source, receipt.Source)
                                   && receipt.Evidence.Invocation = source.Evidence.Invocation
                                   && receipt.Evidence.Stage = "mlir"
                                   && receipt.Evidence.InputSha256 = hash proof.Text
                                   && receipt.Evidence.QuerySha256 = hash receipt.Query
                                   && receipt.Evidence.Outcomes = expectedOutcomes current -> None
                | _ -> Some "MLIR discharge is not paired with the exact PSG discharge" )
    if not (sameScope scope proof.Scope) then fail "different graph snapshot or witness run"
    elif proof.Obligations <> current then fail "missing, changed or reordered source obligation inventory"
    elif (current |> List.map _.Id |> Set.ofList).Count <> current.Length then fail "duplicate source obligation anchors"
    elif proof.Operations <> Alex.Traversal.SMTTransfer.operations current then fail "typed SMT differs from the source obligation transcription"
    elif proof.Text <> Alex.Traversal.SMTTransfer.transfer current then fail "SMT text differs from the exact typed obligation operations"
    elif sourceFailure.IsSome then fail sourceFailure.Value
    elif mlirFailure.IsSome then fail mlirFailure.Value
    else Ok ()

/// Backend production admission requires a current source-stage receipt before
/// native realization. Fixture catalog construction alone does not grant it.
let validateRequiredProof (catalog: Catalog) =
    let required = (graph catalog.Scope).Obligations
    match catalog.Proof with
    | None when not required.IsEmpty -> Error "Required proof envelope is missing for the current source obligations"
    | None -> Ok ()
    | Some proof ->
        validateProof catalog.Scope proof
        |> Result.bind (fun () ->
            if not required.IsEmpty && proof.Source.IsNone then Error "Required PSG obligations have no current compilation solver discharge"
            else Ok ())

let private imports operations =
    operations |> List.choose (function
        | MLIROp.FuncOp(FuncDecl(name, arguments, results, visibility, byval)) ->
            Some { Symbol = name; Arguments = arguments; Results = results; Visibility = visibility; Byval = byval; Boundary = None; IntrinsicWrite = None }
        | MLIROp.FuncOp(BoundaryFuncDecl declaration) ->
            Some { Symbol = declaration.Symbol; Arguments = BoundaryAbi.parameters declaration
                   Results = BoundaryAbi.results declaration; Visibility = FuncVisibility.Private
                   Byval = []; Boundary = Some declaration; IntrinsicWrite = None }
        | MLIROp.FuncOp(IntrinsicWriteDecl declaration) ->
            Some { Symbol = declaration.Symbol; Arguments = IntrinsicWriteAbi.parameters declaration
                   Results = IntrinsicWriteAbi.results declaration; Visibility = FuncVisibility.Private
                   Byval = []; Boundary = None; IntrinsicWrite = Some declaration }
        | _ -> None)

let private spatialModules operations =
    operations |> List.choose (function MLIROp.SpatialModule declaration -> Some declaration | _ -> None)

let private startup scope activation =
    match activation with
    | TargetModuleActivation -> None
    | CheckedProgramStartup ->
        (graph scope).Emission.Storage.Startup
        |> Option.map (fun plan -> plan.EntryLambda, plan.Symbol)

let private regionHash scope operations =
    Alex.Generation.serialize (graph scope).Platform.Pointer (Some "main") operations |> hash

let private validateRegions scope operations definitions (regions: RegionUnit list) =
    if regions.IsEmpty then Ok ()
    else
        let revision = graph scope
        let expected = revision.Codata.WitnessSegmentation |> Option.map _.Regions |> Option.defaultValue []
        let current = regions |> List.map _.Region
        let expectedById = expected |> List.map (fun region -> region.Identity, region) |> Map.ofList
        let currentById = current |> List.map (fun region -> region.Identity, region) |> Map.ofList
        if expected.IsEmpty || expectedById <> currentById || currentById.Count <> current.Length then
            Error "region inventory differs from the complete current Baker segmentation"
        elif regions |> List.exists (fun region -> not (sameScope scope region.Scope)) then
            Error "region output belongs to a different current graph or witness run"
        elif (regions |> List.collect _.Operations) <> operations then
            Error "region operations do not exactly cover the assembled portable module"
        elif (regions |> List.collect _.Definitions |> List.map _.Operation) <> (definitions |> List.map _.Operation) then
            Error "region definitions do not exactly cover current definition correspondence"
        elif regions |> List.exists (fun region -> region.ContentHash <> regionHash scope region.Operations) then
            Error "region operation content changed after catalog construction"
        elif regions |> List.exists (fun region ->
            region.Definitions |> List.exists (fun definition ->
                validateOccurrence scope definition.Occurrence |> Result.isError ||
                not (region.Region.Members.Contains definition.Occurrence.Focus.Id))) then
            Error "region definition lacks a current occurrence in its published members"
        elif regions |> List.exists (fun region ->
            (region.Operations |> List.filter isOwnedOperation) <> (region.Definitions |> List.map _.Operation)) then
            Error "region has missing or changed definition ownership"
        else Ok ()

let validate scope operations text writable (catalog: Catalog) =
    let fail message = Error ("Witness artifact catalog: " + message)
    if not (sameScope scope catalog.Scope) then fail "different graph snapshot or witness run"
    else
        match catalog.Units with
        | [unit] when unit.Id = "whole-module" && sameScope scope unit.Scope ->
            let definitions = operations |> List.filter isOwnedOperation
            let recorded = unit.Definitions |> List.map _.Operation
            let symbols = definitions |> List.choose definitionSymbol
            let occurrenceFailure =
                unit.Definitions |> List.tryPick (fun row ->
                    match validateOccurrence scope row.Occurrence with Error message -> Some message | Ok () -> None)
            let all = operations |> List.collect (flatten >> Seq.toList)
            let signatures =
                all |> List.choose (function
                    | MLIROp.FuncOp(FuncDef(name, args, results, _, _))
                    | MLIROp.NoUnwindFunction(FuncDef(name, args, results, _, _)) -> Some(name, (List.map snd args, results))
                    | MLIROp.FuncOp(FuncDecl(name, args, results, _, _)) -> Some(name, (args, results))
                    | MLIROp.FuncOp(BoundaryFuncDecl declaration) ->
                        Some(declaration.Symbol, (BoundaryAbi.parameters declaration, BoundaryAbi.results declaration))
                    | MLIROp.FuncOp(IntrinsicWriteDecl declaration) ->
                        Some(declaration.Symbol, (IntrinsicWriteAbi.parameters declaration, IntrinsicWriteAbi.results declaration))
                    | _ -> None)
                |> List.groupBy fst
            let conflicting = signatures |> List.exists (fun (_, rows) -> rows |> List.map snd |> List.distinct |> List.length <> 1)
            let signatureMap = signatures |> List.map (fun (name, rows) -> name, snd rows.Head) |> Map.ofList
            let globalTypes =
                definitions |> List.choose (function
                    | MLIROp.GlobalMemref(name, ty, _) -> Some(name, ty)
                    | MLIROp.GlobalArray(name, ty, _) -> Some(name, ty)
                    | MLIROp.GlobalString(name, _, length, _) -> Some(name, TMemRefStatic(length, TInt(IntWidth 8)))
                    | MLIROp.GlobalBytePool(name, bytes, _, _) -> Some(name, TMemRefStatic(bytes.Length, TInt(IntWidth 8)))
                    | _ -> None) |> Map.ofList
            let referenceFailure =
                all |> List.tryPick (function
                    | MLIROp.FuncOp(FuncCall(results, name, args)) ->
                        if signatureMap.TryFind name = Some(List.map (fun (v: Val) -> v.Type) args, List.map (fun (v: Val) -> v.Type) results) then None
                        else Some (sprintf "unowned or mistyped function call '%s'" name)
                    | MLIROp.FuncOp(FuncConstant(_, name, ty)) ->
                        match signatureMap.TryFind name with
                        | Some(args, results) when ty = TFunc(args, results) -> None
                        | _ -> Some(sprintf "unowned or mistyped function address '%s'" name)
                    | MLIROp.MemRefOp(MemRefOp.GetGlobal(_, name, ty)) when globalTypes.TryFind name <> Some ty ->
                        Some(sprintf "unowned or mistyped global reference '%s'" name)
                    | _ -> None)
            let duplicateRecords = recorded |> List.distinct |> List.length <> recorded.Length
            let ownedWritable = definitions |> List.choose (function MLIROp.GlobalMemref(name, _, Some entry) -> Some(name, entry) | _ -> None)
            let unownedWritable = definitions |> List.exists (function MLIROp.GlobalMemref(_, _, None) -> true | _ -> false)
            let opaque = definitions |> List.exists (function MLIROp.RawMLIR _ -> true | _ -> false)
            let expectedStartup = startup scope catalog.Activation
            let boundaryFailure =
                let retained = unit.Imports |> List.choose _.Boundary
                let writes = unit.Imports |> List.choose _.IntrinsicWrite
                let publication = (graph scope).Emission.Boundary
                let retainedMap = retained |> List.map (fun declaration -> declaration.Identity, declaration) |> Map.ofList
                let writeMap = writes |> List.map (fun declaration -> declaration.Identity, declaration) |> Map.ofList
                if retainedMap = publication.Imports && retained.Length = retainedMap.Count
                   && writeMap = publication.IntrinsicWriteImports && writes.Length = writeMap.Count then None
                else Some "boundary declaration differs from its source-published ABI"
            let startupOwners =
                match expectedStartup with
                | None -> 0
                | Some(node, symbol) ->
                    unit.Definitions |> List.filter (fun row -> row.Occurrence.Focus.Id = node && definitionSymbol row.Operation = Some symbol) |> List.length
            let memoryFailure =
                let arrays = definitions |> List.choose (function MLIROp.GlobalArray(_, ty, authority) -> Some(ty, authority) | _ -> None)
                let memory = (graph scope).Emission.Memory
                let expected = memory.Operations |> Map.toList |> List.choose (function
                    | site, MemoryWitnessOperation.ArrayLiteral ({ Residence = MemoryResidence.ImmutableProgram _ } as authority) -> Some(site, authority)
                    | _ -> None) |> Map.ofList
                let retained = arrays |> List.map (fun (_, authority) -> authority.Site, authority) |> Map.ofList
                if retained <> expected || retained.Count <> arrays.Length then
                    Some "immutable array inventory differs from its source-published storage identities"
                elif arrays |> List.exists (fun (ty, authority) ->
                    let expectedType = SettledScalar.tryType authority.Element |> Option.map (fun element -> TMemRefStatic(authority.Length, element))
                    expectedType <> Some ty || authority.Initializers.IsNone) then
                    Some "immutable array differs from its source-published initializer, representation or residence"
                else None
            let spatialFailure =
                let retained = spatialModules operations
                let hardware = retained |> List.choose (function SpatialModuleWitness.Hardware plan -> Some(plan.Site,plan) | _ -> None)
                let kernels = retained |> List.choose (function SpatialModuleWitness.Kernel plan -> Some(plan.Site,plan) | _ -> None)
                let occurrenceAgrees = unit.Definitions |> List.forall (fun row ->
                    match row.Operation with
                    | MLIROp.SpatialModule(SpatialModuleWitness.Hardware plan) -> row.Occurrence.Focus.Id=plan.Site
                    | MLIROp.SpatialModule(SpatialModuleWitness.Kernel plan) -> row.Occurrence.Focus.Id=plan.Site
                    | _ -> true)
                let publication = (graph scope).Emission.Spatial
                if unit.SpatialModules<>retained || not occurrenceAgrees ||
                   Map.ofList hardware<>publication.Hardware || Map.ofList kernels<>publication.Kernels ||
                   hardware.Length<>publication.Hardware.Count || kernels.Length<>publication.Kernels.Count then
                    Some "spatial module differs from its complete source-published plan or declaration occurrence"
                else None
            let proofFailure =
                catalog.Proof |> Option.bind (fun proof ->
                    match validateProof scope proof with Error reason -> Some reason | Ok () -> None)
            let regionFailure =
                match validateRegions scope operations unit.Definitions catalog.Regions with
                | Error reason -> Some reason
                | Ok () -> None
            if occurrenceFailure.IsSome then fail occurrenceFailure.Value
            elif regionFailure.IsSome then fail regionFailure.Value
            elif proofFailure.IsSome then fail proofFailure.Value
            elif boundaryFailure.IsSome then fail boundaryFailure.Value
            elif memoryFailure.IsSome then fail memoryFailure.Value
            elif spatialFailure.IsSome then fail spatialFailure.Value
            elif symbols.Length <> (Set.ofList symbols).Count then fail "duplicate symbol definition ownership"
            elif duplicateRecords || definitions.Length <> recorded.Length || definitions |> List.exists (fun op -> not (List.contains op recorded)) then
                fail "missing, duplicate or changed emitted definition correspondence"
            elif all |> List.filter isOwnedOperation |> List.length <> definitions.Length then fail "nested definition has no module-unit ownership"
            elif all |> List.choose (function MLIROp.FuncOp(FuncDecl _ | BoundaryFuncDecl _ | IntrinsicWriteDecl _) as op -> Some op | _ -> None) |> List.length <> (imports operations).Length then
                fail "nested external declaration has no module import ownership"
            elif conflicting then fail "conflicting typed import/definition signatures"
            elif unit.Imports <> imports operations || unit.Imports.Length <> (unit.Imports |> List.map _.Symbol |> Set.ofList).Count then
                fail "missing, changed or duplicate typed import inventory"
            elif referenceFailure.IsSome then fail referenceFailure.Value
            elif unownedWritable || unit.WritableStorage <> writable || ownedWritable <> writable then fail "writable storage ownership differs from admitted source inventory"
            elif unit.Startup <> expectedStartup || (expectedStartup.IsSome && startupOwners <> 1) then
                fail "planned startup requires exactly one corresponding emitted definition"
            elif unit.HasOpaqueTargetContent <> opaque then fail "opaque target-content coverage differs"
            elif unit.ContentHash <> hash text then fail "portable artifact content changed after catalog construction"
            else Ok ()
        | _ -> fail "current whole-graph witness run requires exactly one whole-module unit"

let private createCore proof scope activation definitions operations text writable =
    let unit =
        { Id = "whole-module"; Scope = scope; Definitions = definitions
          Imports = imports operations; SpatialModules = spatialModules operations; WritableStorage = writable
          Startup = startup scope activation
          HasOpaqueTargetContent = operations |> List.exists (function MLIROp.RawMLIR _ -> true | _ -> false)
          ContentHash = hash text }
    let catalog = { Scope = scope; Activation = activation; Units = [unit]; Regions = []; Proof = proof }
    validate scope operations text writable catalog |> Result.map (fun () -> catalog)

let create scope activation definitions operations text writable =
    createCore None scope activation definitions operations text writable

let createWithProof proof scope activation definitions operations text writable =
    createCore (Some proof) scope activation definitions operations text writable

/// Attach the exact source-authored partition after the complete aggregate has
/// passed its existing ABI, storage, symbol, occurrence and proof checks.
let withRegions (regions: Alex.Traversal.SelectiveTraversal.RegionOutput list) operations text writable (catalog: Catalog) =
    let current =
        { catalog with
            Regions = regions |> List.map (fun region ->
                { Region = region.Region; Scope = catalog.Scope; Operations = region.Operations
                  Definitions = region.Definitions; Reused = region.Reused
                  ContentHash = regionHash catalog.Scope region.Operations }) }
    validate catalog.Scope operations text writable current |> Result.map (fun () -> current)

/// A diagnostic manifest of validated current correspondence. It is not a
/// persistent cache key or permission to reuse another generation's objects.
let write path (catalog: Catalog) =
    let units =
        catalog.Units |> List.map (fun unit ->
            J.object [ "id", J.text unit.Id; "contentSha256", J.text unit.ContentHash
                       "opaqueTargetContent", J.boolean unit.HasOpaqueTargetContent
                       "definitions", unit.Definitions |> J.list (fun row ->
                           J.object [ "symbol", J.text (definitionSymbol row.Operation |> Option.defaultValue "<opaque-target-unit>")
                                      "sourceNode", J.integer (NodeId.value row.Occurrence.Focus.Id)
                                      "traversalRoot", J.integer (NodeId.value row.Occurrence.Anchor)
                                      "path", row.Occurrence.Path |> J.list (fun frame ->
                                          J.object [ "parent", J.integer (NodeId.value frame.Parent); "port", J.text (string frame.Port)
                                                     "ordinal", J.integer frame.Ordinal; "extent", J.integer frame.Extent; "stamp", J.text frame.Stamp ]) ])
                       "imports", unit.Imports |> J.list (fun row ->
                           J.object [ "symbol", J.text row.Symbol; "arguments", J.list (string >> J.text) row.Arguments
                                      "results", J.list (string >> J.text) row.Results
                                      "sourceBoundary", row.Boundary |> J.optional (fun declaration ->
                                          J.object [ "declaration", J.integer (NodeId.value declaration.Identity); "library", J.text declaration.Library
                                                     "convention", J.text (string declaration.CallingConvention)
                                                     "parameters", J.list (snd >> string >> J.text) declaration.Parameters
                                                     "result", J.optional (string >> J.text) declaration.Result ])
                                      "intrinsicWrite", row.IntrinsicWrite |> J.optional (fun declaration ->
                                          J.object [ "declaration", J.integer (NodeId.value declaration.Identity); "core", J.integer (NodeId.value declaration.Core)
                                                     "endpoint", J.integer (NodeId.value declaration.Endpoint); "surface", J.integer (NodeId.value declaration.Surface)
                                                     "syscallNumber", J.text (string declaration.SyscallNumber)
                                                     "returnContract", J.integer (NodeId.value declaration.ReturnContract)
                                                     "fd", J.text (string declaration.Fd); "count", J.text (string declaration.Count)
                                                     "result", J.text (string declaration.Result); "byteRepresentation", J.text declaration.ByteRepresentation.Name ]) ])
                       "writableSymbols", J.list (fst >> J.text) unit.WritableStorage
                       "startup", unit.Startup |> J.optional (fun (node, symbol) ->
                           J.object [ "node", J.integer (NodeId.value node); "symbol", J.text symbol ]) ])
    let proof =
        catalog.Proof |> J.optional (fun envelope ->
            J.object [ "obligations", envelope.Obligations |> J.list (fun ob ->
                           J.object [ "anchor", J.text ob.Id; "source", J.text ob.Source; "kind", J.text ob.Kind ])
                       "mlirSha256", J.text (hash envelope.Text)
                       "source", envelope.Source |> J.optional (fun value -> Core.ProofEvidenceJson.stage value.Evidence)
                       "mlir", envelope.Mlir |> J.optional (fun value -> Core.ProofEvidenceJson.stage value.Evidence) ])
    let regions = catalog.Regions |> List.map (fun region ->
        J.object [ "identity", J.text region.Region.Identity; "flavor", J.text (string region.Region.Flavor)
                   "fingerprint", J.text region.Region.Fingerprint; "dependencies", region.Region.Dependencies |> Set.toList |> J.list J.text
                   "members", region.Region.Members |> Set.toList |> J.list (NodeId.value >> J.integer)
                   "contentSha256", J.text region.ContentHash; "reusedWitness", J.boolean region.Reused
                   "definitions", region.Definitions |> List.choose (fun definition -> definitionSymbol definition.Operation) |> J.list J.text ])
    J.object [ "schema", J.integer 3; "witnessRun", J.guid (witnessRun catalog.Scope); "semanticScope", J.text "whole-checked-graph"
               "activation", J.text (string catalog.Activation); "units", J.list id units; "regions", J.list id regions; "proof", proof ]
    |> J.pretty |> fun text -> File.WriteAllText(path, text)
