module Alex.Tests.UnitResultTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Tests.Fixtures
module Zipper = Alex.Traversal.PSGZipper

let private unitType = TInt(IntWidth 32)

let private unitComparison predicate =
    let source = sprintf "module UnitOperation\nlet compare (left:unit) (right:unit) = left %s right\n[<EntryPoint>]\nlet main _ = if compare () () then 0 else 1\n" (if predicate = "eq" then "=" else "<>")
    let graph = checkScalarProgram source "unit-operation.clef"
    let numeric = Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.tryNumeric graph |> Result.defaultWith failwith
    let operation = numeric.Operations.Values |> Seq.filter (fun operation -> graph.Nodes[operation.Site].IsReachable) |> Assert.Single
    Assert.Equal(NumericOperationForm.Unit, operation.Form)
    let left, right =
        match operation.Operands with
        | [left; right] -> psg left.Actual, psg right.Actual
        | _ -> failwith "Unit comparison lost its source ordered operands"
    let graph = publish graph
    let operands = MLIRAccumulator.empty ()
    for actual, ssa in [left,Arg 0; right,Arg 1] do
        let ty = Alex.CodeGeneration.TypeMapping.valueTypeAt graph actual |> Result.defaultWith failwith
        Assert.Equal(unitType, ty)
        MLIRAccumulator.bindNode actual ssa ty operands
    let position = Zipper.create graph (psg operation.Site) |> require "Missing unit equality occurrence"
    position, left, right, operands

[<Theory>]
[<InlineData("eq")>]
[<InlineData("ne")>]
let ``unit equality compares already witnessed carriers without inventing numeric ranges`` predicate =
    let position, left, right, operands = unitComparison predicate
    Assert.True(position.Graph.Nodes[left].ValueRange.IsNone)
    Assert.True(position.Graph.Nodes[right].ValueRange.IsNone)
    match matchAt (Alex.Patterns.ApplicationPatterns.pNumericOperation position.Focus.Id) position 64 operands with
    | Result.Ok (([MLIROp.ArithOp(ArithOp.CmpI(_, actual, Arg 0, Arg 1, carrier))] as operations, TRValue result), _) ->
        Assert.Equal((if predicate = "eq" then ICmpPred.Eq else ICmpPred.Ne), actual)
        Assert.Equal(unitType, carrier)
        let definition = MLIROp.FuncOp(FuncOp.FuncDef("unit_equality", [Arg 0, unitType; Arg 1, unitType], [result.Type],
            operations @ [MLIROp.FuncOp(FuncOp.Return [result])], FuncVisibility.Private))
        let text = Alex.Dialects.Core.Serialize.moduleToString (Ok 64) "unit_equality" [definition] |> Result.defaultWith failwith
        let verified = Alex.Tests.Fixtures.mlirOpt ["--verify-each"] text
        Assert.Contains("arith.cmpi " + predicate, verified)
    | other -> failwithf "Unit comparison lost its actual carriers: %A" other

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``unit equality refuses absent or noncanonical witnessed operands`` absent =
    let position, _, right, operands = unitComparison "eq"
    if absent then operands.NodeAssoc <- operands.NodeAssoc.Remove right
    else MLIRAccumulator.bindNode right (Arg 1) (TInt(IntWidth 8)) operands
    match matchAt (Alex.Patterns.ApplicationPatterns.pNumericOperation position.Focus.Id) position 64 operands with
    | Result.Error message ->
        Assert.Contains((if absent then "not yet witnessed" else "operand differs from its source-published carrier"), message)
    | Result.Ok _ -> failwith "Unit comparison manufactured an operand"
    Assert.Empty operands.AllOps
