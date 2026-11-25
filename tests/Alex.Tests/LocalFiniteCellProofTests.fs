module Alex.Tests.LocalFiniteCellProofTests

open System
open System.IO
open Xunit
open Fidelity.PSG
module Native = Clef.Compiler.PSGSaturation.SemanticGraph.Types
module NativeTypes = Clef.Compiler.NativeTypedTree.NativeTypes
module Diagnostics = Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics
module FiniteCells = Clef.Compiler.PSGSaturation.SemanticGraph.FiniteCellRanges
module Published = Clef.Compiler.Baker.Ingredients.PublishedFactRows

let private good = function Result.Ok value -> value | Result.Error reason -> failwith reason

[<Fact>]
let ``MLIR export scopes retain their exact bytes and typed anchors`` () =
    let claims =
        [ for i in 0 .. Core.ProofBatch.batchChunkSize ->
            { Id = sprintf "range_%d" i; Source = "range.clef"; Refs = []; Kind = "range"
              Logic = "QF_LIA"; Statement = "zero is in range"; Body = ObligationBody.IntegerLiteralRange(0I, 0I, 0I) } ]
    let scope i (claim: ObligationInfo) =
        sprintf "; solver scope %d\r\n(set-logic QF_LIA)\r\n(declare-const %s Bool)\r\n(assert %s)\r\n(check-sat)\r\n(reset)\r" i claim.Id claim.Id
    let scopes = List.mapi scope claims
    let exported = String.concat "\n" scopes + "\n"
    let split query = Core.ProofDispatch.mlirQueryBlocks claims query
    let blocks = split exported |> good |> Option.get
    Assert.Equal(claims.Length, blocks.Length)
    Assert.Equal(exported, String.concat "\n" blocks)
    let wrongAnchor = exported.Replace("declare-const range_64 ", "declare-const other_range ")
    match split wrongAnchor with
    | Error reason -> Assert.Equal("Proof query does not retain exactly one declaration of obligation 'range_64' (range.clef)", reason)
    | Ok _ -> failwith "The final scope was attributed to a different claim"
    let extraCheck = exported.Replace("(declare-const range_64 Bool)", "(declare-const range_64 Bool)\r\n(check-sat)")
    match split extraCheck with
    | Error reason -> Assert.Equal("Proof query contains 2 checks for 1 required obligations: 'range_64' (range.clef)", reason)
    | Ok _ -> failwith "An extra check in the final scope was accepted"
    let acrossScopes =
        exported.Replace("(declare-const range_1 Bool)\r\n", "")
                .Replace("(declare-const range_0 Bool)", "(declare-const range_0 Bool)\r\n(declare-const range_1 Bool)")
    Core.WitnessArtifacts.validateQuery claims acrossScopes |> good
    match split acrossScopes with
    | Error reason -> Assert.Equal("Proof query does not retain exactly one declaration of obligation 'range_1' (range.clef)", reason)
    | Ok _ -> failwith "A declaration from the preceding scope satisfied an independent scope"
    let wrongOrdinal = exported.Replace("; solver scope 64", "; solver scope 65")
    Assert.Equal(Error "MLIR solver scopes do not reassemble in the exported order", split wrongOrdinal)
    let missingReset = exported.Replace("(reset)\r\n; solver scope 1\r", "; solver scope 1\r")
    Assert.Equal(Error "MLIR solver scope boundaries do not match the independent obligation inventory", split missingReset)
    Assert.Equal(Error "MLIR solver resets have no corresponding exported scope inventory", split "(check-sat)\n(reset)\n(check-sat)")
    Assert.Equal(Error "MLIR solver scope inventory does not start at the beginning of the export", split ("; preamble\n" + exported))
    let interiorReset = exported.Replace("(assert range_1)", "(reset)\n(assert range_1)")
    Assert.Equal(Error "MLIR solver scope boundaries do not match the independent obligation inventory", split interiorReset)
    let shared =
        claims |> List.map (fun claim -> sprintf "(declare-const %s Bool)\n(check-sat)" claim.Id) |> String.concat "\n"
    for query in [shared; "; solver scope 0\n" + shared + "\n(reset)\n"] do
        Core.WitnessArtifacts.validateQuery claims query |> good
        Assert.Equal(Ok None, split query)
    let mixed = "; solver scope 0\n(declare-const range_0 Bool)\n(check-sat)\n(declare-const range_1 Bool)\n(assert (= range_1 range_0))\n(check-sat)\n(reset)\n" + scope 1 claims[2]
    let three = List.take 3 claims
    Core.WitnessArtifacts.validateQuery three mixed |> good
    Assert.Equal(Ok None, Core.ProofDispatch.mlirQueryBlocks three mixed)
    Assert.Equal(Error "MLIR solver scope check count does not match the obligation inventory", Core.ProofDispatch.mlirQueryBlocks claims mixed)

[<Fact>]
let ``Ordinary local cell recurrence keeps paired solver evidence and rejects a foreign revision receipt`` () =
    let source = String.concat "\n" [
        "module LocalFiniteCellProof"
        "[<EntryPoint>]"
        "let main _ ="
        "    let mutable state = 0"
        "    state <- state + 1"
        "    state <- state + 2"
        "    state"
        "" ]
    let checkedSource = MemoryWitnessTests.checkMemoryProgram source "local-finite-cell-proof.clef"
    let errors =
        checkedSource.Diagnostics |> List.filter (fun diagnostic ->
            Diagnostics.Diagnostic.effectiveSeverity diagnostic = Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.True(errors.IsEmpty, sprintf "Local-cell source admission failed: %A" errors)
    let native = checkedSource.Graph
    let cell =
        native.Nodes.Values
        |> Seq.filter (fun node ->
            node.IsReachable &&
            match node.Kind with
            | Native.SemanticKind.Binding("state", true, false, None) -> true
            | _ -> false)
        |> Assert.Single
    let startup =
        Clef.Compiler.PSGSaturation.SemanticGraph.ProgramInitialization.read native
        |> Option.defaultWith (fun () -> failwith "The checked source lacks its startup plan")
    Assert.DoesNotContain(cell.Id, startup.ValueBindings)
    let sourceClaimId, sourceObligation =
        native.Nodes.Values
        |> Seq.choose (fun node ->
            match node.Kind with
            | Native.SemanticKind.Obligation info when info.Kind = "finite-cell-effects" -> Some(node.Id, info)
            | _ -> None)
        |> Assert.Single
    // The recurrence's cell/writer association is a source-owner oracle;
    // private analytical incidence is not transported to the passive reader.
    let bound = FiniteCells.recognize native |> Assert.Single
    Assert.Equal(cell.Id, bound.Cell)
    Assert.Equal(2, bound.Writes.Length)
    Assert.Equal<bigint list>([1I; 1I], bound.Writes |> List.map _.MaximumActivations)
    Assert.Equal<Native.ObligationBody>(Native.ObligationBody.FiniteLinearRecurrence bound.Certificate, sourceObligation.Body)
    Assert.True(FiniteCells.evidenceCurrent native)
    let cellRange =
        native.Edges
        |> List.filter (fun edge -> edge.Role = Native.EdgeRole.FiniteCellRange && edge.Target = cell.Id)
        |> Assert.Single
    Assert.Equal(Native.EdgeClass.Range, cellRange.Class)
    Assert.Equal(0, cellRange.Ordinal)
    Assert.Equal<NativeTypes.NodeId list>(Set.toList bound.Participants, cellRange.Sources)
    let dispatch : Native.ProofDispatchPlan =
        native.Codata.Value.ProofDispatch
        |> Option.defaultWith (fun () -> failwith "The checked source lacks its prepared proof dispatch")
    let revision = Fixtures.publish native
    let finite =
        revision.Obligations |> List.filter (fun info -> info.Kind = "finite-cell-effects") |> Assert.Single
    Assert.Equal<ObligationInfo>(Published.mapObligationInfo sourceObligation, finite)
    Assert.Equal<ObligationInfo>(finite, revision.CurrentClaims[Fixtures.psg sourceClaimId])
    Assert.False(revision.Nodes.ContainsKey(Fixtures.psg sourceClaimId))
    let expectedClaims =
        dispatch.Required |> List.map (fun (id, info) -> Fixtures.psg id, Published.mapObligationInfo info) |> Map.ofList
    let expectedGroups =
        dispatch.SourceGroups |> Map.toSeq
        |> Seq.map (fun (id, groups) -> Fixtures.psg id, groups |> List.map (List.map Fixtures.psg)) |> Map.ofSeq
    Assert.Equal<Map<NodeId, ObligationInfo>>(expectedClaims, revision.CurrentClaims)
    Assert.Equal<Map<NodeId, NodeId list list>>(expectedGroups, revision.ObligationSources)
    Assert.Equal<NativeTypes.NodeId list list>([Set.toList bound.Participants], dispatch.SourceGroups[sourceClaimId])
    match finite.Body with
    | ObligationBody.FiniteLinearRecurrence model ->
        Assert.Equal(2I, model.MaximumIterations)
        Assert.Equal<bigint list>([4I; 1I], model.Upper)
    | body -> failwithf "The local cell lacks its source recurrence certificate: %A" body
    let directory = Path.Combine(Path.GetTempPath(), "composer-local-finite-proof-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let sourceProof = Core.ProofDispatch.dischargeSource revision (Some directory) |> good
        let input, _ = Fixtures.witness revision Core.Types.Dialects.CPU (Some directory) Set.empty (Some sourceProof) |> good
        let catalog = input.Catalog.Value
        let proof = catalog.Proof.Value
        let mutable calls = 0
        let mlirProof =
            Composer.Hosting.ManagedTools.withOwner (fun owner ->
                let start (request: Composer.Hosting.ToolRequest) =
                    match request.StandardInput with
                    | Some input when input.Contains("(check-sat)") ->
                        System.Threading.Interlocked.Increment(&calls) |> ignore
                        Assert.Contains("(echo ", input)
                        let count = input.Split("(check-sat)").Length - 1
                        Assert.InRange(count, 1, Core.ProofBatch.batchChunkSize)
                    | _ -> ()
                    owner.Start request
                Core.ProofDispatch.dischargeMlirWithOwner { owner with Start = start } proof (Some directory)) |> good
        Assert.True(proof.Obligations.Length > 1)
        Assert.Equal((proof.Obligations.Length + Core.ProofBatch.batchChunkSize - 1) / Core.ProofBatch.batchChunkSize, calls)
        Assert.Equal(proof.Text, File.ReadAllText(Path.Combine(directory, "09_obligations.mlir")))
        Assert.Equal(mlirProof.Query, File.ReadAllText(Path.Combine(directory, "09_obligations.smt2")))
        let digest (text: string) = Text.Encoding.UTF8.GetBytes text |> Security.Cryptography.SHA256.HashData |> Convert.ToHexString
        Assert.Equal(digest proof.Text, mlirProof.Evidence.InputSha256)
        Assert.Equal(digest mlirProof.Query, mlirProof.Evidence.QuerySha256)
        Assert.NotEqual(Guid.Empty, sourceProof.Evidence.Invocation)
        Assert.Equal(sourceProof.Evidence.Invocation, mlirProof.Evidence.Invocation)
        Assert.Equal<ObligationInfo list>(revision.Obligations, proof.Obligations)
        let anchors = revision.Obligations |> List.map _.Id
        for receipt in [sourceProof.Evidence; mlirProof.Evidence] do
            Assert.Equal<string list>(anchors, receipt.Outcomes |> List.map _.Anchor)
            Assert.Equal("", receipt.StandardError)
            Assert.All(receipt.Outcomes, fun outcome -> Assert.Equal("unsat", outcome.Verdict))
            Assert.Contains(receipt.Outcomes, fun outcome -> outcome.Anchor = finite.Id && outcome.Source = finite.Source)
        let complete = { proof with Mlir = Some mlirProof }
        Core.WitnessArtifacts.validateProof catalog.Scope complete |> good
        // Value-equal structural copy has no CLR heap-identity dependency, while an
        // unpaired fresh invocation is refused distinctly from a changed graph snapshot.
        let equalRevision = Fixtures.publish { native with Nodes = native.Nodes }
        Assert.NotSame(revision, equalRevision)
        Assert.True(Core.WitnessArtifacts.sameRevision revision equalRevision)
        let equalSource = Core.ProofDispatch.dischargeSource equalRevision (Some(Path.Combine(directory, "equal-revision"))) |> good
        Assert.Equal(sourceProof.Query, equalSource.Query)
        Assert.NotEqual(sourceProof.Evidence.Invocation, equalSource.Evidence.Invocation)
        Core.WitnessArtifacts.validateProof catalog.Scope { proof with Source = Some equalSource; Mlir = None } |> good
        match Core.WitnessArtifacts.validateProof catalog.Scope { complete with Source = Some equalSource } with
        | Result.Error reason -> Assert.Contains("MLIR discharge is not paired with the exact PSG discharge", reason)
        | Result.Ok () -> failwith "Unpaired source discharge invocation authorized an existing MLIR discharge"
        // Equal queries are not revision authority: a genuinely different checked revision
        // carrying the exact same SMT query must still be refused as a different graph snapshot.
        let changedRevision = { revision with DeclarationRoots = [] }
        Assert.Empty(Fidelity.PSG.Integrity.check changedRevision)
        Assert.False(Core.WitnessArtifacts.sameRevision revision changedRevision)
        let otherSource = Core.ProofDispatch.dischargeSource changedRevision (Some(Path.Combine(directory, "other-revision"))) |> good
        Assert.Equal(sourceProof.Query, otherSource.Query)
        Assert.NotEqual(sourceProof.Evidence.Invocation, otherSource.Evidence.Invocation)
        match Core.WitnessArtifacts.validateProof catalog.Scope { complete with Source = Some otherSource } with
        | Result.Error reason -> Assert.Contains("different graph snapshot", reason)
        | Result.Ok () -> failwith "An equal query authorized the local recurrence under a different revision"
        Core.WitnessArtifacts.validateProof catalog.Scope complete |> good
    finally
        Directory.Delete(directory, true)
