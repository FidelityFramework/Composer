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
        let mlirProof = Core.ProofDispatch.dischargeMlir proof (Some directory) |> good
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
        // Equal queries are not revision authority. This receipt is genuine,
        // but it belongs to a separate publication of unchanged source roots.
        let otherRevision = Fixtures.publish { native with Nodes = native.Nodes }
        Assert.False(Object.ReferenceEquals(revision, otherRevision))
        let otherSource = Core.ProofDispatch.dischargeSource otherRevision (Some(Path.Combine(directory, "other-revision"))) |> good
        Assert.Equal(sourceProof.Query, otherSource.Query)
        Assert.NotEqual(sourceProof.Evidence.Invocation, otherSource.Evidence.Invocation)
        match Core.WitnessArtifacts.validateProof catalog.Scope { complete with Source = Some otherSource } with
        | Result.Error reason -> Assert.Contains("different graph snapshot", reason)
        | Result.Ok () -> failwith "An equal query authorized the local recurrence under a different revision"
        Core.WitnessArtifacts.validateProof catalog.Scope complete |> good
    finally
        Directory.Delete(directory, true)
