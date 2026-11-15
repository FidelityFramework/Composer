module Alex.Tests.NumericOperationTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.CodeGeneration.TypeMapping
open Alex.Traversal.TransferTypes
open Alex.Tests.Fixtures
module Publication = Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission
module Zipper = Alex.Traversal.PSGZipper
module Published = Clef.Compiler.Baker.Ingredients.PublishedFactRows

let private fixture category =
    let expression, actuals =
        match category with
        | "divide" -> "first / second", "(-7) 700"
        | "unsigned-divide" -> "first / second", "7 3"
        | "compare" -> "if first < second then 1 else 0", "(-7) 700"
        | "negate" -> "-first", "(-7) 700"
        | "repeat" -> "first + first", "(-7) 700"
        | _ -> "first + second", "(-7) 700"
    let source = sprintf "module PublishedNumericOperation\nlet calculate first second = %s\n[<EntryPoint>]\nlet main _ = calculate %s\n" expression actuals
    let graph = checkScalarProgram source (category + "-numeric-operation.clef")
    let numeric = Publication.tryNumeric graph |> Result.defaultWith failwith
    let operation = numeric.Operations.Values |> Seq.filter (fun operation -> graph.Nodes[operation.Site].IsReachable) |> Assert.Single
    // Published once: the revision and the published operation cross together.
    graph, publish graph, Published.mapNumericOperationWitness operation

let private operands graph (operation: Fidelity.PSG.NumericOperationWitness) repeat wrong =
    let accumulator = MLIRAccumulator.empty ()
    let parameters = operation.Operands |> List.mapi (fun ordinal operand ->
        let ty = valueTypeAt graph operand.Actual |> Result.defaultWith failwith
        let supplied = if wrong && ordinal = 0 then TInt(IntWidth 16) else ty
        let ssa = Arg(if repeat then 0 else ordinal)
        MLIRAccumulator.bindNode operand.Actual ssa supplied accumulator
        ssa, supplied)
    accumulator, List.distinct parameters

let private run graph (operation: Fidelity.PSG.NumericOperationWitness) accumulator =
    try
        let position = Zipper.create graph operation.Site |> require "Missing numeric operation occurrence"
        match matchAt (Alex.Patterns.ApplicationPatterns.pNumericOperation operation.Site) position 64 accumulator with
        | Result.Ok ((operations, result), _) -> Result.Ok(operations, result)
        | Result.Error reason -> Result.Error reason
    with error -> Result.Error error.Message

[<Theory>]
[<InlineData("add")>]
[<InlineData("divide")>]
[<InlineData("unsigned-divide")>]
[<InlineData("compare")>]
[<InlineData("negate")>]
[<InlineData("repeat")>]
let ``published numeric operation composes canonical adaptations and ordered actual values`` category =
    let _, graph, operation = fixture category
    let accumulator, parameters = operands graph operation (category = "repeat") false
    let operations, result = run graph operation accumulator |> Result.defaultWith failwith
    let value = match result with TRValue value -> value | other -> failwithf "Missing numeric result: %A" other
    Assert.Equal(scalarCarrierType operation.Result |> Result.defaultWith failwith, value.Type)
    let adapted operand fallback =
        match meetFor graph operation.Site operand with
        | Some(_, ssa) -> ssa
        | None -> fallback
    let expected = operation.Operands |> List.mapi (fun ordinal operand -> adapted operand.Actual (Arg(if category = "repeat" then 0 else ordinal)))
    let operationType = operation.OperationCarrier |> Option.bind SettledScalar.tryType |> require "Missing published operation type"
    let position = Zipper.create graph operation.Site |> require "Missing numeric operation occurrence"
    let owners = Zipper.enclosingLambdaIds position
    let resultSSA = Alex.Traversal.Values.resultOf Alex.Target.CPU graph owners operation.Site |> Result.defaultWith failwith
    let names = Alex.Traversal.Values.valuesOf Alex.Target.CPU graph owners operation.Site |> Result.defaultWith failwith
    let exact =
        match category, expected with
        | "divide", [left; right] -> MLIROp.ArithOp(ArithOp.DivSI(resultSSA,left,right,operationType))
        | "unsigned-divide", [left; right] -> MLIROp.ArithOp(ArithOp.DivUI(resultSSA,left,right,operationType))
        | "compare", [left; right] -> MLIROp.ArithOp(ArithOp.CmpI(resultSSA,ICmpPred.Slt,left,right,operationType))
        | "negate", [operand] -> MLIROp.ArithOp(ArithOp.SubI(resultSSA,names[1],operand,operationType))
        | _, [left; right] -> MLIROp.ArithOp(ArithOp.AddI(resultSSA,left,right,operationType))
        | _ -> failwith "Unexpected source operation arity"
    Assert.Contains(exact, operations)
    if category <> "repeat" && category <> "unsigned-divide" then
        let actual = operation.Operands.Head.Actual
        let meet, ssa = meetFor graph operation.Site actual |> require "Expected source signed extension"
        Assert.Equal(Published.mapMeetKind MeetKind.ExtendSigned, meet.Adapt)
        Assert.Equal(8, meet.From)
        Assert.Equal(32, meet.To)
        Assert.Contains(MLIROp.ArithOp(ArithOp.ExtSI(ssa,Arg 0,TInt(IntWidth 8),TInt(IntWidth 32))), operations)
    let definition = MLIROp.FuncOp(FuncOp.FuncDef("numeric_operation",parameters,[value.Type],operations @ [MLIROp.FuncOp(FuncOp.Return[value])],FuncVisibility.Private))
    let text = Alex.Dialects.Core.Serialize.moduleToString (Result.Ok 64) "numeric_operation" [definition] |> Result.defaultWith failwith
    Alex.Tests.Fixtures.mlirOpt ["--verify-each"] text |> ignore

[<Theory>]
[<InlineData("wrong-carrier")>]
[<InlineData("unpublished")>]
[<InlineData("stale-range")>]
[<InlineData("missing-meet")>]
let ``numeric operations refuse missing or contradictory premises without reselecting widths`` defect =
    let graph, revision, operation = fixture "add"
    let site = sourceId operation.Site
    let accumulator, _ = operands revision operation false (defect = "wrong-carrier")
    let priorTypes = accumulator.SSATypes
    let changed =
        match defect with
        | "unpublished" -> Publication.invalidate graph
        | "stale-range" ->
            let id = sourceId operation.Operands.Head.Actual
            { graph with Nodes=graph.Nodes.Add(id,{graph.Nodes[id] with ValueRange=Some(ValueRange.Bounded(-65536I,65536I))}) }
        | "missing-meet" ->
            let previous = graph.Codata.Value
            {graph with Codata=lazy {previous with Meets=previous.Meets.Remove site}}
        | _ -> graph
    // The compiler service publishes no revision from a changed graph.
    if defect = "unpublished" || defect = "stale-range" || defect = "missing-meet" then
        let admission =
            if defect = "unpublished" then "Source emission admission: The current graph has no complete source witness projection."
            else "Source emission admission: The current graph differs from its source witness projection input"
        Assert.Contains(admission, publicationRefusal changed)
    // Alex is given a revision with the same defect.
    let numeric = revision.Emission.Numeric
    let defective =
        match defect with
        | "unpublished" ->
            { revision with Emission = { revision.Emission with Numeric = { numeric with Operations = numeric.Operations.Remove operation.Site } } }
        | "stale-range" ->
            let id = operation.Operands.Head.Actual
            { revision with
                Nodes = revision.Nodes.Add(id, { revision.Nodes[id] with ValueRange = Some(Fidelity.PSG.ValueRange.Bounded(-65536I, 65536I)) }) }
        | "missing-meet" ->
            { revision with Codata = { revision.Codata with Meets = revision.Codata.Meets.Remove operation.Site } }
        | _ -> revision
    match defect, run defective operation accumulator with
    | "stale-range", Result.Ok witnessed ->
        // A range is no premise of a width. The carriers are as published, so the
        // operations are those of the unchanged revision.
        let unchanged, _ = operands revision operation false false
        Assert.Equal(run revision operation unchanged, Result.Ok witnessed)
        Assert.Equal<Map<SSA, MLIRType>>(priorTypes, accumulator.SSATypes)
    | "stale-range", Result.Error reason -> failwithf "A changed range altered the witness: %s" reason
    | _, Result.Error reason ->
        let expected =
            match defect with
            | "wrong-carrier" -> "operand differs from its source-published carrier"
            | "unpublished" -> "has no source-published operation contract"
            | _ -> "Published adaptation disagrees with its exact source numeric meet"
        Assert.Contains(expected, reason)
        Assert.Equal<Map<SSA, MLIRType>>(priorTypes, accumulator.SSATypes)
    | _, Result.Ok _ -> failwithf "Numeric operation accepted %s" defect
