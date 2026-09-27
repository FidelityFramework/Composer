module Alex.Tests.TraversalOccurrenceTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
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
