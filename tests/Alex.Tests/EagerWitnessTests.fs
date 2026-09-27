module Alex.Tests.EagerWitnessTests

open Xunit
open Clef.Compiler.NativeService
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Traversal.ScopeContext
open Alex.Tests.Fixtures
module Zipper = Alex.Traversal.PSGZipper

let private context graph position accumulator =
    let scope = ref (ScopeContext.root ())
    let visited = ref Set.empty
    { Coeffects = coeffects graph 64; Accumulator = accumulator; RootAccumulator = accumulator
      ScopeContext = scope; RootScopeContext = scope; Graph = graph; Zipper = position
      GlobalVisited = visited; TraversalVisited = visited }

[<Fact>]
let ``eager lazy value preserves its actual code and environment without forcing the payload`` () =
    let source = "module EagerLazy\n[<EntryPoint>]\nlet main _ =\n    let pending = lazy true\n    let demanded = eager pending\n    ignore (Lazy.force demanded)\n    0\n"
    let graph = checkProgram 64 source "eager-lazy.clef"
    let marker = graph.Nodes.Values |> Seq.filter (fun node -> node.IsReachable && match node.Kind with SemanticKind.EagerExpr _ -> true | _ -> false) |> Assert.Single
    let operand = Clef.Compiler.PSGSaturation.SemanticGraph.ExplicitDemand.operand graph marker.Id |> require "Missing source operand" |> psg
    let graph = publish graph
    let accumulator = MLIRAccumulator.empty ()
    let position = Zipper.create graph (psg marker.Id) |> require "Missing lazy marker"
    let ctx = context graph position accumulator
    let shape = Alex.Traversal.LazyOperands.project ctx operand |> Result.defaultWith failwith
    let code = { SSA = Arg 0; Type = Alex.Traversal.LazyOperands.functionType shape }
    let environment = { SSA = Arg 1; Type = Alex.Traversal.LazyOperands.environmentType shape }
    let value = Alex.Traversal.LazyOperands.create shape code environment |> Result.defaultWith failwith
    MLIRAccumulator.bindLazy operand value accumulator |> Result.defaultWith failwith
    let output = Alex.Witnesses.EagerWitness.nanopass.Witness ctx position.Focus
    match output.Result with
    | TRLazy result ->
        Assert.Equal(psg marker.Id, Alex.Traversal.LazyOperands.occurrence result)
        Assert.Equal<Val list>([code; environment], Alex.Traversal.LazyOperands.values result)
    | other -> failwithf "Explicit demand changed the lazy pair: %A" other
    Assert.Empty output.InlineOps
    Assert.Empty output.TopLevelOps
    Assert.Empty accumulator.AllOps
    Assert.Empty ctx.TraversalVisited.Value
