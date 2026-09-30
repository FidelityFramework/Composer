module Alex.Tests.SequenceBoundaryTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Traversal.NanopassArchitecture
open Alex.Traversal.ScopeContext
open Alex.Tests.Fixtures
module Zipper = Alex.Traversal.PSGZipper

let private observe (position: Zipper.PSGZipper) =
    let operands = MLIRAccumulator.empty ()
    MLIRAccumulator.bindNode position.Focus.Id (Arg 0) (TInt(IntWidth 1)) operands
    let nodes, types = operands.NodeAssoc, operands.SSATypes
    let rootScope = ref (ScopeContext.root ())
    let scope = ref (ScopeContext.createChild rootScope.Value FunctionLevel)
    let originalRoot, originalScope = rootScope.Value, scope.Value
    let visited = ref Set.empty
    let ctx: WitnessContext =
        { Coeffects = coeffects position.Graph 64
          Accumulator = operands; RootAccumulator = operands
          ScopeContext = scope; RootScopeContext = rootScope
          Graph = position.Graph; Zipper = position
          GlobalVisited = visited; TraversalVisited = visited }
    let output = Alex.Witnesses.SeqWitness.nanopass.Witness ctx position.Focus
    Assert.Empty(output.InlineOps)
    Assert.Empty(output.TopLevelOps)
    Assert.Same(position.Graph, ctx.Graph)
    Assert.Same(position.Graph.Nodes, ctx.Graph.Nodes)
    Assert.Same(position.Graph.ObligationSources, ctx.Graph.ObligationSources)
    Assert.Same(position, ctx.Zipper)
    Assert.Same(position.Path, ctx.Zipper.Path)
    Assert.Same(nodes, operands.NodeAssoc)
    Assert.Same(types, operands.SSATypes)
    Assert.Same(originalRoot, rootScope.Value)
    Assert.Same(originalScope, scope.Value)
    Assert.Empty(visited.Value)
    Assert.Empty(operands.AllOps)
    Assert.Empty(operands.Errors)
    Assert.Empty(operands.EmittedGlobals)
    Assert.Empty(operands.EmittedStaticGlobals)
    Assert.Empty(operands.PendingStaticGlobals)
    output.Result

let private retainedYield (graph: SemanticGraph) owner site =
    let generator = match graph.Nodes[owner].Kind with
                    | SemanticKind.SeqExpr(generator, _) -> generator
                    | _ -> failwith "Retained yield lost its sequence owner."
    let payload = match graph.Nodes[site].Kind with
                  | SemanticKind.Yield payload -> payload
                  | _ -> failwith "Expected the retained source yield."
    let state = graph.Edges |> List.choose (fun edge ->
        match edge.Role with
        | EdgeRole.SuspensionCut state when edge.Target = site ->
            Assert.Equal<NodeId list>([owner; generator; payload], edge.Sources)
            Some state
        | _ -> None) |> Assert.Single
    let resume = graph.Edges |> List.filter (fun edge ->
        edge.Role = EdgeRole.SuspensionResume state && edge.Sources = [owner; generator; site]) |> Assert.Single
    let rec descendants seen id =
        if Set.contains id seen then seen
        else graph.Nodes[id].Children |> List.fold descendants (Set.add id seen)
    let current = descendants Set.empty generator
    Assert.Contains(resume.Target, current)
    Assert.DoesNotContain(site, current)
    let revision = publish graph
    Assert.True(revision.Emission.Storage.Sequences.ContainsKey(psg owner))
    let frame = revision.Codata.ContinuationFrames[psg owner]
    Assert.Equal(psg owner, frame.Owner)
    Assert.Equal(psg generator, frame.Generator)
    Assert.Contains(state, frame.ResumeStates)
    Assert.False(revision.Nodes[psg site].IsReachable)
    // The raw Yield is retained source history tied to the current machine
    // above. Its old Parent chain is not an executable zipper path. Observe
    // that actual resident node directly: provenance and even a recalled SSA
    // cannot authorize replaying it or reconstructing its continuation.
    Zipper.create revision (psg site) |> require "Missing retained source yield"

[<Fact>]
let ``checked delegation retains origin and ownership without authorizing frame-less witnessing`` () =
    let source = """module SequenceBoundary
let input = seq { yield true }
let outer = seq { yield! input }
[<EntryPoint>]
let main _ = ignore outer; 0
"""
    // The program initializes two values at module level, so the description declares
    // the program spaces.
    let graph = checkProgramWithSpaces 64 source "sequence-boundary.clef"
    Assert.DoesNotContain(graph.Nodes.Values, fun node ->
        match node.Kind with SemanticKind.Error _ -> true | _ -> false)
    let origin = graph.Edges |> List.filter (fun edge ->
        edge.Class = EdgeClass.Provenance && edge.Role = EdgeRole.DelegationOrigin) |> Assert.Single
    match origin.Sources with
    | [wrapper; input] ->
        Assert.Equal<NativeType>(Types.unitType, graph.Nodes[wrapper].Type)
        Assert.Equal<NativeType>(Types.mkSeqType Types.boolType, graph.Nodes[input].Type)
        match graph.Nodes[wrapper].Kind with
        | SemanticKind.Sequential [_] -> ()
        | kind -> failwithf "Delegation lost its source wrapper: %A" kind
    | sources -> failwithf "Delegation lost its source/input provenance: %A" sources
    match graph.Nodes[origin.Target].Kind with
    | SemanticKind.Yield current -> Assert.Equal<NativeType>(Types.boolType, graph.Nodes[current].Type)
    | kind -> failwithf "Baker did not produce a typed delegated yield: %A" kind
    let ownership = graph.Edges |> List.filter (fun edge ->
        edge.Class = EdgeClass.Suspension && edge.Role = EdgeRole.Delimiter && edge.Target = origin.Target) |> Assert.Single
    let owner =
        match ownership.Sources with
        | [owner; generator] ->
            match graph.Nodes[owner].Kind with
            | SemanticKind.SeqExpr(actual, _) -> Assert.Equal(generator, actual)
            | kind -> failwithf "Delegated yield has no sequence owner: %A" kind
            owner
        | sources -> failwithf "Delegated yield lost its owner/generator: %A" sources
    let position = retainedYield graph owner origin.Target
    Assert.Empty(position.Path)
    match observe position with
    | TRError diagnostic ->
        Assert.Equal("Yield requires Baker-settled suspension segments, frame and resumption; delimiter ownership alone is insufficient", diagnostic.Message)
    | result -> failwithf "Ownership and delegation provenance authorized an unsettled frame: %A" result

[<Fact>]
let ``checked guarded loop retains evaluation facts without authorizing frame-less witnessing`` () =
    let source = """module SequenceEvaluationBoundary
let outer (gate: bool) = seq {
    let mutable active = true
    while active do
        if gate && active then yield gate
        active <- false
}
[<EntryPoint>]
let main _ = ignore (outer true); 0
"""
    let graph = checkProgram 64 source "sequence-evaluation-boundary.clef"
    Assert.DoesNotContain(graph.Nodes.Values, fun node ->
        match node.Kind with SemanticKind.Error _ -> true | _ -> false)
    let site = graph.Nodes.Values |> Seq.filter (fun node ->
        match node.Kind with SemanticKind.Yield _ -> true | _ -> false) |> Assert.Single
    let payload = match site.Kind with SemanticKind.Yield value -> value | _ -> failwith "Missing yield"
    let ownership = graph.Edges |> List.filter (fun edge ->
        edge.Class = EdgeClass.Suspension && edge.Role = EdgeRole.Delimiter && edge.Target = site.Id) |> Assert.Single
    let owner = List.head ownership.Sources
    let facts = graph.Edges |> List.filter (fun edge -> edge.Class = EdgeClass.Evaluation)
    let flow target fromPort toPort transfer =
        facts |> List.filter (fun edge ->
            edge.Target = target && edge.Role = EdgeRole.EvaluationFlow(fromPort, toPort, transfer)) |> Assert.Single
    let demand = facts |> List.filter (fun edge ->
        edge.Target = site.Id && edge.Role = EdgeRole.EvaluationOperand EvaluationAccess.Value) |> Assert.Single
    Assert.Equal(0, demand.Ordinal)
    Assert.Equal<NodeId list>([owner; payload], demand.Sources)
    let ready = flow site.Id (EvaluationPort.OperandExit 0) EvaluationPort.Ready EvaluationTransfer.Continue
    Assert.Equal<NodeId list>([owner; payload], ready.Sources)
    let resume = flow site.Id EvaluationPort.Ready EvaluationPort.Exit EvaluationTransfer.Resume
    Assert.Equal<NodeId list>([owner], resume.Sources)
    // Complete settlement retains the source loop and constructs a runtime
    // dispatch loop. These assertions concern this owner's source evaluation.
    let loop = graph.Nodes.Values |> Seq.filter (fun node ->
        match node.Kind with
        | SemanticKind.WhileLoop _ ->
            facts |> List.exists (fun edge ->
                edge.Target = node.Id &&
                edge.Role = EdgeRole.EvaluationFlow(EvaluationPort.OperandExit 1, EvaluationPort.OperandEntry 0, EvaluationTransfer.Continue) &&
                (edge.Sources |> List.tryHead) = Some owner)
        | _ -> false) |> Assert.Single
    match loop.Kind with
    | SemanticKind.WhileLoop(guard, body) ->
        let back = flow loop.Id (EvaluationPort.OperandExit 1) (EvaluationPort.OperandEntry 0) EvaluationTransfer.Continue
        Assert.Equal<NodeId list>([owner; body; guard], back.Sources)
        flow loop.Id (EvaluationPort.OperandExit 0) (EvaluationPort.OperandEntry 1) EvaluationTransfer.WhenTrue |> ignore
        flow loop.Id (EvaluationPort.OperandExit 0) EvaluationPort.Ready EvaluationTransfer.WhenFalse |> ignore
    | _ -> failwith "Missing loop"
    let position = retainedYield graph owner site.Id
    Assert.Empty(position.Path)
    match observe position with
    | TRError diagnostic ->
        Assert.Equal("Yield requires Baker-settled suspension segments, frame and resumption; delimiter ownership alone is insufficient", diagnostic.Message)
    | result -> failwithf "Local evaluation contracts authorized an unsettled frame: %A" result
