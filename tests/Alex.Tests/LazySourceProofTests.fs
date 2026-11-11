module Alex.Tests.LazySourceProofTests

open System
open System.IO
open Xunit
open Fidelity.PSG


let private good = function Result.Ok value -> value | Result.Error reason -> failwith reason

let private source = String.concat "\n" [
    "module LazyArtifactScalar"
    "open Console"
    "[<EntryPoint>]"
    "let main _ ="
    "    let left = lazy (Console.writeln \"left-cold\"; false)"
    "    let right = lazy (Console.writeln \"right-cold\"; true)"
    "    let alias = left"
    "    Console.writeln (if Lazy.force alias then \"FAIL\" else \"left-first\")"
    "    Console.writeln (if Lazy.force right then \"right-first\" else \"FAIL\")"
    "    Console.writeln (if Lazy.force left then \"FAIL\" else \"left-cached\")"
    "    Console.writeln (if Lazy.force right then \"right-cached\" else \"FAIL\")"
    "    0"
    "" ]


let private temporary () =
    let path = Path.Combine(Fixtures.scratchRoot, "composer-lazy-source-proof-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory path |> ignore
    path

let private withDirectory work =
    let directory = temporary ()
    try work directory
    finally Directory.Delete(directory, true)

let private checkedRevision directory =
    let projectTemplate = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../samples/console/FidelityHelloWorld/04d_IncrementalScalarRegions/IncrementalScalarRegions.fidproj"))
    let project = Path.Combine(directory, "LazyArtifactScalar.fidproj")
    let projectText = File.ReadAllText(projectTemplate).Replace("IncrementalScalarRegions", "LazyArtifactScalar") |> Fixtures.rewritePlatformProject
    File.WriteAllText(project, projectText)
    File.WriteAllText(Path.Combine(directory, "LazyArtifactScalar.clef"), source)
    // The real source gate stays ahead of publication and paired proof discharge.
    // Literal writes inside each thunk must retain their complete borrow authority.
    let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject project |> good
    let errors = checkedProject.CheckResult.Diagnostics |> List.filter (fun diagnostic ->
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.True(errors.IsEmpty, sprintf "Source admission failed before publication: %A" errors)
    let native = checkedProject.CheckResult.Graph
    let revision = Fixtures.publish native
    let sourceProof = Core.ProofDispatch.dischargeSource revision (Some directory) |> good
    let original, _ = Fixtures.witness revision Core.Types.Dialects.CPU (Some directory) Set.empty (Some sourceProof) |> good
    let catalog = original.Catalog.Value
    let proof = catalog.Proof.Value
    let mlirProof = Core.ProofDispatch.dischargeMlir proof (Some directory) |> good
    Assert.NotEqual(Guid.Empty, sourceProof.Evidence.Invocation)
    Assert.Equal(sourceProof.Evidence.Invocation, mlirProof.Evidence.Invocation)
    Assert.NotEmpty sourceProof.Evidence.Outcomes
    Assert.NotEmpty mlirProof.Evidence.Outcomes
    for receipt in [sourceProof.Evidence; mlirProof.Evidence] do
        Assert.Equal("", receipt.StandardError)
        Assert.All(receipt.Outcomes, fun outcome -> Assert.Equal("unsat", outcome.Verdict))
    Core.WitnessArtifacts.validateProof catalog.Scope { proof with Mlir = Some mlirProof } |> good
    native, revision

let private contracts (native: Clef.Compiler.PSGSaturation.SemanticGraph.Types.SemanticGraph) (revision: Revision) =
    let storage = revision.Emission.Storage
    Assert.Equal(2, storage.Lazies.Count)
    Assert.Empty storage.LazyPrograms
    Assert.Empty revision.Codata.LazyDestinations
    Assert.Empty storage.ProgramStorage.Entries
    let binding name =
        revision.Nodes.Values
        |> Seq.filter (fun node -> node.IsReachable && match node.Kind with SemanticKind.Binding(actual, false, _, _) -> actual = name | _ -> false)
        |> Assert.Single
    let owner name = storage.LazyOccurrences[(binding name).Id]
    let left, right = owner "left", owner "right"
    Assert.NotEqual(left, right)
    Assert.Equal(left, owner "alias")
    let layouts = [storage.Lazies[left].Layout; storage.Lazies[right].Layout]
    // Formation, residence and force incidence are checked at their source owner.
    // They are not an emission query or a delivered analysis-edge inventory.
    let incidence = native.Edges |> List.map Clef.Compiler.Baker.Ingredients.PublishedFactRows.mapHyperedge
    Assert.Empty revision.Edges
    let rows role target = incidence |> List.filter (fun edge -> edge.Role = role && edge.Target = target)
    let forces = incidence |> List.filter (fun edge -> edge.Role = EdgeRole.LazyMemoization)
    Assert.Equal(4, forces.Length)
    for layout in layouts do
        Assert.Equal(layout, revision.Codata.LazyLayouts[layout.Owner])
        Assert.Equal(2, layout.Slots.Length)
        Assert.All(layout.Slots, fun slot ->
            Assert.False slot.IsCapture
            Assert.Equal(CaptureSlotKind.Scalar SettledSlot.Bool, slot.Holds))
        let instance = rows EdgeRole.LazyInstance layout.Owner |> Assert.Single
        let environment =
            match instance.Sources with
            | [thunk; body; environment; formal; computed; cached; initial] ->
                Assert.Equal(layout.Thunk, thunk)
                Assert.Equal(storage.Lazies[layout.Owner].ThunkBody, body)
                Assert.Equal(layout.Formal, formal)
                Assert.Equal(layout.Computed, computed)
                Assert.Equal(layout.Cached, cached)
                let initialKind = native.Nodes[Fixtures.sourceId initial].Kind |> Clef.Compiler.Baker.Ingredients.PublishedFactRows.mapSemanticKind
                Assert.Equal(SemanticKind.Literal(NativeLiteral.Bool false), initialKind)
                environment
            | other -> failwithf "Incomplete lazy formation participants: %A" other
        Assert.Equal(Some EscapeKind.StackScoped, revision.Codata.Escapes.TryFind environment)
        let residence = rows EdgeRole.LazyResidence layout.Owner |> Assert.Single
        Assert.Equal(environment, residence.Sources.Head)
        Assert.True(residence.Sources.Length >= 2)
        Assert.True(revision.Nodes[residence.Sources[1]].IsReachable)
        let layoutRow = rows EdgeRole.LazyLayout layout.Owner |> Assert.Single
        Assert.NotEmpty layout.Obligations
        for obligation in layout.Obligations do
            Assert.Contains(obligation, layoutRow.Sources)
            let info = revision.CurrentClaims.TryFind obligation |> Option.defaultWith (fun () -> failwith "Missing current lazy layout claim")
            Assert.Contains(info, revision.Obligations)
            Assert.False(revision.Nodes.ContainsKey obligation)
            let sourceGroups = incidence |> List.filter (fun edge -> edge.Role = EdgeRole.Constrains && edge.Target = obligation) |> List.map _.Sources
            Assert.Equal<NodeId list list>(sourceGroups, revision.ObligationSources[obligation])
        Assert.Empty(incidence |> List.filter (fun edge ->
            match edge.Role, edge.Sources with
            | EdgeRole.LazyCapture _, owner :: _ -> owner = layout.Owner
            | _ -> false))
        let owned = forces |> List.filter (fun edge -> List.tryHead edge.Sources = Some layout.Owner)
        Assert.Equal(2, owned.Length)
        for force in owned do
            Assert.Equal(11, force.Sources.Length)
            Assert.True(revision.Nodes[force.Target].IsReachable)
            Assert.Equal(Some layout.Owner, storage.LazyOccurrences.TryFind force.Sources[1])
    // Same physical schema must never merge the two source instances.
    let shape (layout: LazyLayout) = layout.Bytes, layout.Alignment, (layout.Slots |> List.map (fun slot -> slot.Holds, slot.Field.Offset, slot.Field.Size, slot.Field.Align))
    Assert.Equal(shape layouts[0], shape layouts[1])
    layouts

[<Fact>]
let ``capture free Boolean lazy effects retain two stack instances and four source force protocols`` () =
    withDirectory (fun directory ->
        let native, revision = checkedRevision directory
        contracts native revision |> ignore)
