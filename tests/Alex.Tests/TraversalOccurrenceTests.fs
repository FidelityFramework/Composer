module Alex.Tests.TraversalOccurrenceTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Clef.Compiler.PSGSaturation.SemanticGraph.NodeBuilder
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Traversal.NanopassArchitecture
open Alex.Traversal.ScopeContext
open Alex.Tests.Fixtures
module Zipper = Alex.Traversal.PSGZipper

let private context graph position visited =
    let accumulator = MLIRAccumulator.empty ()
    let scope = ref (ScopeContext.root ())
    { Coeffects = coeffects graph 64; Accumulator = accumulator; RootAccumulator = accumulator
      ScopeContext = scope; RootScopeContext = scope; Graph = graph; Zipper = position
      GlobalVisited = visited; TraversalVisited = visited }

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``driver rejects a foreign occurrence even if its node was previously visited`` alreadyVisited =
    let builder = NodeBuilder()
    let value = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
    let root = builder.Create(SemanticKind.Sequential [value.Id], Types.boolType, dummyRange)
    let graph = builder.Build [] |> prepareSource |> publish
    let position = Zipper.create graph (psg root.Id) |> require "Missing root"
    let initial = if alreadyVisited then Set.singleton (psg value.Id) else Set.empty
    let visited = ref initial
    let ctx = context graph position visited
    let mutable observed = false
    visitAllNodes (fun _ _ -> observed <- true; WitnessOutput.skip) ctx graph.Nodes[psg value.Id] visited
    Assert.False observed
    Assert.Equal<Set<Fidelity.PSG.NodeId>>(initial, visited.Value)
    Assert.Single ctx.Accumulator.Errors |> ignore
    Assert.Empty (ScopeContext.getOps ctx.ScopeContext.Value)

[<Fact>]
let ``driver rejects a zipper from another graph snapshot before witnessing`` () =
    let builder = NodeBuilder()
    let value = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
    let oldSource = builder.Build [] |> prepareSource
    // Two snapshots are two revisions: each is published from its own prepared source.
    let oldGraph = publish oldSource
    let graph = { oldSource with DeclarationRoots = [value.Id, DeclRoot.EntryPoint] } |> prepareSource |> publish
    let position = Zipper.create oldGraph (psg value.Id) |> require "Missing old occurrence"
    let visited = ref Set.empty
    let ctx = context graph position visited
    let mutable observed = false
    visitAllNodes (fun _ _ -> observed <- true; WitnessOutput.skip) ctx graph.Nodes[psg value.Id] visited
    Assert.False observed
    Assert.Empty visited.Value
    Assert.Single ctx.Accumulator.Errors |> ignore

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``source-only deferred helpers emit nothing and stale source authority refuses traversal`` removeAuthority =
    let source = """module DeferredHelper
let helper () = "COLD-HELPER-BODY"
let discard (value: string) = 0
[<EntryPoint>]
let main _ = discard (helper ())
"""
    let graph = checkScalarProgram source "deferred-helper.clef"
    let helper =
        graph.Nodes.Values |> Seq.find (fun node ->
            node.IsReachable && (match node.Kind with SemanticKind.Binding("helper", false, _, _) -> true | _ -> false))
    let projection =
        match Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.tryOrdinary graph with
        | Result.Ok projection -> projection
        | Result.Error reason -> failwith reason
    Assert.Contains(helper.Id, projection.DeferredOnly)
    let revision = publish graph
    let position = Zipper.create revision (psg helper.Id) |> require "Missing original helper declaration"
    let visited = ref Set.empty
    let ctx = context revision position visited
    let graph =
        if removeAuthority then
            { graph with Edges = graph.Edges |> List.filter (fun edge -> edge.Role <> EdgeRole.OrdinaryUnusedActual) }
            |> unpublished
        else graph
    let observed = ResizeArray<Fidelity.PSG.NodeId>()
    let witness (_: WitnessContext) (node: Fidelity.PSG.SemanticNode) =
        observed.Add node.Id
        WitnessOutput.empty
    // Intentionally withhold source publication after editing its premises.
    // Alex receives a revision: the edited graph yields the one refusal of its
    // publication and no traversal; emission cannot infer an eager fallback.
    if removeAuthority then Assert.Single (tryPublish graph |> function Result.Error reason -> [reason] | Result.Ok _ -> []) |> ignore
    else
        visitAllNodes witness ctx position.Focus visited
        Assert.Empty ctx.Accumulator.Errors
    Assert.Empty observed
    Assert.Empty visited.Value
    Assert.Empty ctx.GlobalVisited.Value
    Assert.Empty (ScopeContext.getOps ctx.ScopeContext.Value)
    Assert.True graph.Nodes[helper.Id].IsReachable

[<Fact>]
let ``an explicitly invalidated source projection cannot enter transfer or claim coverage`` () =
    let builder = NodeBuilder()
    let value = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
    let original = builder.Build [] |> prepareSource
    let copied = { original with Nodes = original.Nodes }
    Assert.True(Result.isOk(Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.tryRead copied))
    let graph = unpublished copied
    Assert.False(obj.ReferenceEquals(original, graph))
    Assert.True(graph.Nodes.ContainsKey value.Id)
    // Alex receives a revision. The invalidated projection is refused where a
    // revision would be published: there is no traversal, transfer or coverage
    // reading of it, because none of them can be handed the graph.
    match tryPublish graph with
    | Result.Error reason -> Assert.Contains("Source emission admission", reason)
    | Result.Ok _ -> failwith "An unpublished graph entered production witnessing"

[<Fact>]
let ``match scrutinee bindings guard and body retain the declared structural occurrence`` () =
    let builder = NodeBuilder()
    let scrutinee = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
    let initial = builder.Create(SemanticKind.Literal(NativeLiteral.Bool false), Types.boolType, dummyRange)
    let binding = builder.Create(SemanticKind.Binding("condition", false, false, None), Types.boolType, dummyRange,
                                 children = [initial.Id])
    let read = builder.Create(SemanticKind.VarRef("condition", Some binding.Id), Types.boolType, dummyRange)
    let guard = builder.Create(SemanticKind.Sequential [read.Id], Types.boolType, dummyRange)
    let yes = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
    let no = builder.Create(SemanticKind.Literal(NativeLiteral.Bool false), Types.boolType, dummyRange)
    let fallback = builder.Create(SemanticKind.Literal(NativeLiteral.Bool false), Types.boolType, dummyRange)
    let guarded = builder.Create(SemanticKind.IfThenElse(guard.Id, yes.Id, Some no.Id), Types.boolType, dummyRange)
    let selected = builder.Create(SemanticKind.Sequential [binding.Id; guarded.Id], Types.boolType, dummyRange)
    let arms =
        [{ Pattern = Pattern.Const(NativeLiteral.Bool true); Bindings = []; Guard = None; Body = selected.Id }
         { Pattern = Pattern.Wildcard; Bindings = []; Guard = None; Body = fallback.Id }]
    let choice = builder.Create(SemanticKind.CaseElimination(scrutinee.Id, arms), Types.boolType, dummyRange)
    let root = builder.Create(SemanticKind.Sequential [choice.Id], Types.boolType, dummyRange)
    let graph = builder.Build [] |> prepareSource |> publish
    let position = Zipper.create graph (psg root.Id) |> require "Missing root"
    let visited = ref Set.empty
    let ctx = context graph position visited
    let occurrences = ResizeArray<Fidelity.PSG.NodeId * Fidelity.PSG.NodeId list>()
    let expected =
        Map.ofList [scrutinee.Id, [choice.Id; root.Id]
                    binding.Id, [selected.Id; choice.Id; root.Id]
                    guard.Id, [guarded.Id; selected.Id; choice.Id; root.Id]
                    read.Id, [guard.Id; guarded.Id; selected.Id; choice.Id; root.Id]
                    yes.Id, [guarded.Id; selected.Id; choice.Id; root.Id]
                    no.Id, [guarded.Id; selected.Id; choice.Id; root.Id]
                    fallback.Id, [choice.Id; root.Id]]
        |> Map.toList |> List.map (fun (id, path) -> psg id, List.map psg path) |> Map.ofList
    let rec witness ctx (node: Fidelity.PSG.SemanticNode) =
        Assert.Equal(node.Id, ctx.Zipper.Focus.Id)
        if Map.containsKey node.Id expected then
            occurrences.Add(node.Id, ctx.Zipper.Path |> List.map (fun step -> step.Parent.Id))
        match node.Kind with
        | Fidelity.PSG.SemanticKind.CaseElimination _ -> (Alex.Witnesses.MatchWitness.createNanopass (fun () -> witness)).Witness ctx node
        | Fidelity.PSG.SemanticKind.IfThenElse _ -> (Alex.Witnesses.ControlFlowWitness.createNanopass (fun () -> witness)).Witness ctx node
        | Fidelity.PSG.SemanticKind.Binding _ -> Alex.Witnesses.BindingWitness.nanopass.Witness ctx node
        | Fidelity.PSG.SemanticKind.VarRef _ -> Alex.Witnesses.VarRefWitness.nanopass.Witness ctx node
        | Fidelity.PSG.SemanticKind.Literal _ -> Alex.Witnesses.LiteralWitness.nanopass.Witness ctx node
        | _ -> Alex.Witnesses.StructuralWitness.nanopass.Witness ctx node
    visitAllNodes witness ctx position.Focus visited
    Assert.Empty ctx.Accumulator.Errors
    Assert.Equal(expected.Count, occurrences.Count)
    for id, path in occurrences do
        Assert.Equal<Fidelity.PSG.NodeId list>(expected[id], path)
    let result, resultType = MLIRAccumulator.recallNode (psg root.Id) ctx.Accumulator |> require "Match lost its result"
    let body = ScopeContext.getOps ctx.ScopeContext.Value @ [MLIROp.FuncOp(FuncOp.Return [{ SSA = result; Type = resultType }])]
    let declaration = MLIROp.FuncOp(FuncOp.FuncDef("match_occurrences", [], [resultType], body, FuncVisibility.Private))
    let text = Alex.Dialects.Core.Serialize.moduleToString (Ok 64) "match_occurrences" [declaration]
    MlirComponentTests.mlirOpt ["--verify-each"] text |> ignore

[<Fact>]
let ``match refuses an unsettled source guard before visiting any child`` () =
    let builder = NodeBuilder()
    let value = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
    let arm = { Pattern = Pattern.Wildcard; Bindings = []; Guard = Some value.Id; Body = value.Id }
    let choice = builder.Create(SemanticKind.CaseElimination(value.Id, [arm]), Types.boolType, dummyRange)
    let graph = builder.Build [] |> prepareSource |> publish
    let position = Zipper.create graph (psg choice.Id) |> require "Missing match"
    let visited = ref Set.empty
    let ctx = context graph position visited
    let mutable observed = false
    let output =
        (Alex.Witnesses.MatchWitness.createNanopass (fun () -> fun _ _ -> observed <- true; WitnessOutput.skip)).Witness ctx position.Focus
    Assert.False observed
    match output.Result with TRError _ -> () | other -> failwithf "Expected selected-scope diagnostic, got %A" other
    Assert.Empty output.InlineOps
