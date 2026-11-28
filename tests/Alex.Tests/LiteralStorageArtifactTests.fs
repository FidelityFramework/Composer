module Alex.Tests.LiteralStorageArtifactTests

// Integration checks of the complete pipeline for a string literal that no
// demanded position reads. The program is checked under the platform the samples
// select, published once, discharged at the source, witnessed, discharged at the
// MLIR, checked against the linked artifact, linked and run. The control is the
// same program with the literal demanded.

open System
open System.Diagnostics
open System.IO
open System.Text
open Fidelity.Data.JSON
module J = Core.JsonEncoding
open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Core.Types.Pipeline

let private good = function Ok value -> value | Error reason -> failwith reason

[<Theory>]
[<InlineData(0)>]
[<InlineData(3)>]
let ``artifact omission evidence preserves call position and distinguishes an initializer`` ordinal =
    let call =
        BackEnd.LLVM.ArtifactProof.encodeOmissionEvidence
            { Site = 11; Origin = Fidelity.PSG.OrdinaryOmissionOrigin.CallArgument ordinal; Actual = 29 }
    let initializer =
        BackEnd.LLVM.ArtifactProof.encodeOmissionEvidence
            { Site = 11; Origin = Fidelity.PSG.OrdinaryOmissionOrigin.BindingInitializer; Actual = 29 }
    for encoded in [call; initializer] do
        Assert.Equal(11, encoded |> J.field "Site" |> J.asInt32)
        Assert.Equal(29, encoded |> J.field "Actual" |> J.asInt32)
    let callOrigin = call |> J.field "Origin"
    Assert.Equal("CallArgument", callOrigin |> J.field "Kind" |> J.asText)
    Assert.Equal(ordinal, callOrigin |> J.field "Ordinal" |> J.asInt32)
    Assert.Equal("BindingInitializer", initializer |> J.field "Origin" |> J.field "Kind" |> J.asText)
    Assert.DoesNotContain("\"Ordinal\"", initializer |> J.pretty)
    Assert.DoesNotContain("CallArgument", initializer |> J.pretty)

let private platform =
    Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Linux_x86_64_Default/Fidelity.Platform.fidproj"))

/// `discard` returns `formal`. With "0" its formal is unused, so ordinary demand
/// omits the actual that writes "never demanded"; with "value" the actual is demanded.
let private program formal (first: string) (second: string) =
    "module LiteralStorage\n\n" +
    "let discard (value: int) = " + formal + "\n\n" +
    "[<EntryPoint>]\n" +
    "let main _ =\n" +
    "    if discard (Console.writeln \"" + first + "\"; 0) = 0 then Console.writeln \"" + second + "\"\n" +
    "    0\n"

let private source formal = program formal "never demanded" "kept"

let private project =
    "[package]\nname = \"LiteralStorage\"\nversion = \"0.1.0\"\n\n" +
    "[compilation]\ntarget = \"cpu\"\n\n" +
    "[dependencies]\nplatform = { path = \"" + platform + "\" }\n\n" +
    "[build]\nsources = [\"LiteralStorage.clef\"]\noutput = \"literal_storage\"\noutput_kind = \"console\"\n"

let private context output =
    { NativeTools = Composer.Hosting.ManagedTools.create(); Timing = Core.Timing.silent(); OutputPath = output; IntermediatesDir = None
      SolverObserver = Core.Observation.emptyObserver ()
      TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64; TargetCpu = None
      PlatformOS = Some "linux"; RuntimeModel = Some RuntimeModel.Libc; DeploymentMode = Core.Types.Dialects.Console
      EmitIntermediateOnly = false; ExternLibraries = Set.empty; NativeLink = NativeLinkOptions.Empty
      EmbeddedTarget = None; XtensaTarget = None; Deploy = false }

let private execute (program: string) =
    let start = ProcessStartInfo(program, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true,
                                 StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8)
    use child = new Process(StartInfo = start)
    Assert.True(child.Start(), "The linked program did not start")
    let output, errors = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
    if not (child.WaitForExit 20000) then
        child.Kill true
        child.WaitForExit()
        failwith "The linked program did not terminate"
    child.ExitCode, output.GetAwaiter().GetResult(), errors.GetAwaiter().GetResult()

/// What one compilation produced: the checked graph, the published revision, the
/// executable's exit code, output and error output, and the artifact receipt.
type private Compiled = {
    Graph: SemanticGraph
    Revision: Fidelity.PSG.Revision
    Exit: int
    Output: string
    Errors: string
    Receipt: string
}

let private compileText (text: string) : Compiled =
    let directory = Path.Combine(Path.GetTempPath(), "composer-literal-storage-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        File.WriteAllText(Path.Combine(directory, "LiteralStorage.clef"), text)
        let path = Path.Combine(directory, "LiteralStorage.fidproj")
        File.WriteAllText(path, project)
        let checkedProject = FrontEnd.ProjectLoader.load path |> good
        let errors = checkedProject.CheckResult.Diagnostics |> List.filter (fun diagnostic ->
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
                Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
        Assert.Empty errors
        let graph = checkedProject.CheckResult.Graph
        let platformContext = Core.CCS.Integration.platformContext checkedProject.CheckResult |> Option.defaultWith (fun () -> failwith "No platform context")
        let revision = Core.Witnessing.publish graph |> good
        let sourceProof = Core.ProofDispatch.dischargeSource revision None |> good
        let witnessed, _ = Fixtures.witness revision Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> good
        let output = Path.Combine(directory, "literal_storage")
        match BackEnd.LLVM.Pipeline.backend.Compile witnessed (context output) |> good with
        | NativeBinary binary ->
            Assert.Equal(output, binary)
            let exit, stdout, stderr = execute binary
            let evidence = Directory.GetDirectories(directory, "literal_storage.proof-*") |> Assert.Single
            { Graph = graph; Revision = revision; Exit = exit; Output = stdout; Errors = stderr
              Receipt = File.ReadAllText(Path.Combine(evidence, "artifact-receipt.json")) }
        | other -> failwithf "Expected a checked native artifact: %A" other
    finally Directory.Delete(directory, true)

let private compile formal = compileText (source formal)

let private anchors (element: JsonValue) = (element |> J.asArray) |> Seq.map (fun row -> (row |> J.asText)) |> Set.ofSeq

/// Both solver stages returned `unsat` for every solver-dispatched obligation
/// of the revision (excluding `OmittedNulSentinel`, which has no solver scope).
let private discharged (compiled: Compiled) (root: JsonValue) =
    let allObligations = compiled.Revision.Obligations |> List.map _.Id |> Set.ofList
    let solverExpected = Core.WitnessArtifacts.solverObligations compiled.Revision.Obligations
    let solverExpectedIds = solverExpected |> List.map _.Id |> Set.ofList
    for stage in ["SourceEvidence"; "MlirEvidence"] do
        let outcomes = (root |> J.field stage |> J.field "Outcomes" |> J.asArray) |> Seq.toList
        Assert.Equal(solverExpected.Length, outcomes.Length)
        Assert.Equal<Set<string>>(solverExpectedIds, outcomes |> List.map (fun row -> (row |> J.field "Anchor" |> J.asText)) |> Set.ofList)
        Assert.All(outcomes, fun row -> Assert.Equal("unsat", (row |> J.field "Verdict" |> J.asText)))
    allObligations

let private stageOutcomeAnchors (root: JsonValue) (stage: string) =
    (root |> J.field stage |> J.field "Outcomes" |> J.asArray)
    |> List.map (fun row -> row |> J.field "Anchor" |> J.asText)
    |> Set.ofList

let private currentClaimByAnchor (compiled: Compiled) (anchor: string) =
    compiled.Revision.CurrentClaims.Values
    |> Seq.filter (fun info -> info.Id = anchor)
    |> Assert.Single

let private literalProofs = set ["storage_never_demanded"; "view_never_demanded"; "sentinel_never_demanded"]

/// The reachable node of a text in the checked graph.
let private literal (graph: SemanticGraph) text =
    graph.Nodes.Values |> Seq.filter (fun node -> node.IsReachable && node.Kind = SemanticKind.Literal(NativeLiteral.String text))
    |> Seq.map _.Id |> Seq.exactlyOne

/// The omission relations of ordinary demand (call site, ordinal, actual) whose
/// actual structurally contains the node.
let private omissionsContaining (graph: SemanticGraph) id =
    let rec ancestors found current =
        match graph.Nodes.TryFind current |> Option.bind _.Parent with
        | Some parent when not (Set.contains parent found) -> ancestors (Set.add parent found) parent
        | _ -> found
    let enclosing = ancestors (Set.singleton id) id
    graph.Edges |> List.choose (fun edge ->
        match edge.Class, edge.Role, edge.Sources with
        | EdgeClass.Demand, EdgeRole.OrdinaryUnusedActual, _ :: _ :: actual :: _ when enclosing.Contains actual ->
            let (NodeId site), (NodeId actual) = edge.Target, actual
            Some(site, edge.Ordinal, actual)
        | _ -> None) |> Set.ofList

[<Fact>]
let ``a literal no demanded position reads compiles links runs and its receipt states its proofs without storage and the premise`` () =
    let compiled = compile "0"
    Assert.Equal(0, compiled.Exit)
    Assert.Equal("kept\n", compiled.Output)
    Assert.Equal("", compiled.Errors)
    let receipt = J.parse compiled.Receipt
    let root = receipt
    let obligations = discharged compiled root
    Assert.True(Set.isSubset literalProofs obligations)
    let omittedClaim = currentClaimByAnchor compiled "sentinel_never_demanded"
    Assert.Equal(Fidelity.PSG.ObligationBody.OmittedNulSentinel, omittedClaim.Body)
    let keptClaim = currentClaimByAnchor compiled "sentinel_kept"
    Assert.True(match keptClaim.Body with Fidelity.PSG.ObligationBody.MaterializedNulSentinel _ -> true | _ -> false)
    for stage in ["SourceEvidence"; "MlirEvidence"] do
        let stageAnchors = stageOutcomeAnchors root stage
        Assert.DoesNotContain("sentinel_never_demanded", stageAnchors)
        Assert.Contains("sentinel_kept", stageAnchors)
    let claimed = (root |> J.field "Claims" |> J.asArray) |> Seq.map (fun row -> (row |> J.field "Anchor" |> J.asText)) |> Set.ofSeq
    Assert.Empty(Set.intersect claimed literalProofs)
    let never = literal compiled.Graph "never demanded"
    let premise = omissionsContaining compiled.Graph never
    Assert.NotEmpty premise
    let row = (root |> J.field "UnmaterializedLiterals" |> J.asArray) |> Assert.Single
    let (NodeId expected) = never
    Assert.Equal(expected, (row |> J.field "Literal" |> J.asInt32))
    Assert.Equal<Set<string>>(literalProofs, anchors (row |> J.field "Anchors"))
    let stated =
        (row |> J.field "Omissions" |> J.asArray)
        |> Seq.map (fun omission ->
            let origin = omission |> J.field "Origin"
            Assert.Equal("CallArgument", origin |> J.field "Kind" |> J.asText)
            (omission |> J.field "Site" |> J.asInt32), (origin |> J.field "Ordinal" |> J.asInt32), (omission |> J.field "Actual" |> J.asInt32))
        |> Set.ofSeq
    Assert.Equal<Set<int * int * int>>(premise, stated)
    // Every obligation is accounted once: a claim, a solver-only anchor, or a literal proof without storage.
    let solverOnly = anchors (root |> J.field "SolverOnlyAnchors")
    Assert.Equal(obligations.Count, claimed.Count + solverOnly.Count + literalProofs.Count)
    Assert.Equal<Set<string>>(obligations, Set.unionMany [claimed; solverOnly; literalProofs])

[<Fact>]
let ``the same literal demanded compiles links runs and its proofs are claims of its pool entry`` () =
    let compiled = compile "value"
    Assert.Equal(0, compiled.Exit)
    Assert.Equal("never demanded\nkept\n", compiled.Output)
    Assert.Equal("", compiled.Errors)
    let receipt = J.parse compiled.Receipt
    let root = receipt
    let obligations = discharged compiled root
    let demandedClaim = currentClaimByAnchor compiled "sentinel_never_demanded"
    Assert.True(match demandedClaim.Body with Fidelity.PSG.ObligationBody.MaterializedNulSentinel _ -> true | _ -> false)
    for stage in ["SourceEvidence"; "MlirEvidence"] do
        Assert.Contains("sentinel_never_demanded", stageOutcomeAnchors root stage)
    let claimed = (root |> J.field "Claims" |> J.asArray) |> Seq.map (fun row -> (row |> J.field "Anchor" |> J.asText)) |> Set.ofSeq
    Assert.True(Set.isSubset literalProofs claimed)
    // Every obligation is a claim or a solver-only anchor.
    let solverOnly = anchors (root |> J.field "SolverOnlyAnchors")
    Assert.Equal<Set<string>>(obligations, Set.union claimed solverOnly)

[<Fact>]
let ``a text written by a demanded call and inside an omitted actual runs and its receipt lists the occurrence without storage and the premise`` () =
    let compiled = compileText (program "0" "both" "both")
    Assert.Equal(0, compiled.Exit)
    Assert.Equal("both\n", compiled.Output)
    Assert.Equal("", compiled.Errors)
    let receipt = J.parse compiled.Receipt
    let root = receipt
    let obligations = discharged compiled root
    let bothClaim = currentClaimByAnchor compiled "sentinel_both"
    Assert.True(match bothClaim.Body with Fidelity.PSG.ObligationBody.MaterializedNulSentinel _ -> true | _ -> false)
    for stage in ["SourceEvidence"; "MlirEvidence"] do
        Assert.Contains("sentinel_both", stageOutcomeAnchors root stage)
    let occurrences =
        compiled.Graph.Nodes.Values |> Seq.filter (fun node -> node.IsReachable && node.Kind = SemanticKind.Literal(NativeLiteral.String "both"))
        |> Seq.map _.Id |> Seq.toList
    Assert.Equal(2, occurrences.Length)
    let omitted, demanded = occurrences |> List.partition (fun id -> not (omissionsContaining compiled.Graph id).IsEmpty)
    let omitted, demanded = Assert.Single omitted, Assert.Single demanded
    let (NodeId omittedNumber), (NodeId demandedNumber) = omitted, demanded
    let rows = (root |> J.field "UnmaterializedLiterals" |> J.asArray) |> Seq.toList
    // The occurrence inside the omitted actual is listed with its premise, although
    // the demanded occurrence of the same text is materialized.
    let row = rows |> List.filter (fun row -> (row |> J.field "Literal" |> J.asInt32) = omittedNumber) |> Assert.Single
    Assert.Single rows |> ignore
    Assert.DoesNotContain(rows, fun row -> (row |> J.field "Literal" |> J.asInt32) = demandedNumber)
    let stated =
        (row |> J.field "Omissions" |> J.asArray)
        |> Seq.map (fun omission ->
            let origin = omission |> J.field "Origin"
            Assert.Equal("CallArgument", origin |> J.field "Kind" |> J.asText)
            (omission |> J.field "Site" |> J.asInt32), (origin |> J.field "Ordinal" |> J.asInt32), (omission |> J.field "Actual" |> J.asInt32))
        |> Set.ofSeq
    Assert.Equal<Set<int * int * int>>(omissionsContaining compiled.Graph omitted, stated)
    let proofs = set ["storage_both"; "view_both"; "sentinel_both"]
    Assert.Equal<Set<string>>(proofs, anchors (row |> J.field "Anchors"))
    // The proofs of the text keep their claims, from the entry of the demanded occurrence.
    let claimed = (root |> J.field "Claims" |> J.asArray) |> Seq.map (fun row -> (row |> J.field "Anchor" |> J.asText)) |> Set.ofSeq
    Assert.True(Set.isSubset proofs claimed)
    Assert.Equal<Set<string>>(obligations, Set.union claimed (anchors (root |> J.field "SolverOnlyAnchors")))
