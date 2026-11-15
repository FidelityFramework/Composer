module Alex.Tests.CallableAggregateSourceTests

open Xunit
open Alex.Dialects.Core.Types
open Alex.CodeGeneration.TypeMapping
open Alex.Traversal.TransferTypes
open Alex.Tests.Fixtures

module SourceGraph = Clef.Compiler.PSGSaturation.SemanticGraph.Types
module SourcePlacement = Clef.Compiler.PSGSaturation.SemanticGraph.Placement
module SourceRange = Clef.Compiler.PSGSaturation.SemanticGraph.RangeAnalysis

// Inspect the emitted operation tree, including both selection arms. No
// source graph owner is rerun to obtain these witness results.
let rec private operations values =
    values |> List.collect (fun value ->
        let nested =
            match value with
            | MLIROp.FuncOp(FuncOp.FuncDef(_, _, _, body, _))
            | MLIROp.NoUnwindFunction(FuncOp.FuncDef(_, _, _, body, _))
            | MLIROp.Block(_, body) | MLIROp.Region body
            | MLIROp.SCFOp(SCFOp.For(_, _, _, _, body))
            | MLIROp.HWOp(HWOp.HWModule(_, _, _, body))
            | MLIROp.SMTOp(SMTOp.SMTSolver body) -> body
            | MLIROp.SCFOp(SCFOp.If(_, yes, no, _)) -> yes @ (Option.defaultValue [] no)
            | MLIROp.SCFOp(SCFOp.While(condition, body)) -> condition @ body
            | MLIROp.SCFOp(SCFOp.IndexSwitch(_, cases, fallback, _)) -> (cases |> List.collect snd) @ fallback
            | _ -> []
        value :: operations nested)

let rec private containsCode = function
    | TFunc _ -> true
    | TMemRef value | TMemRefStatic(_, value) | TMemRefScalar value | TVector(_, value) -> containsCode value
    | TStruct(fields, _) -> fields |> List.exists (snd >> containsCode)
    | _ -> false

[<Theory>]
[<InlineData(true)>]
[<InlineData(false)>]
let ``published closed callable aggregates reconstruct first without storing a code value`` record =
    let source =
        if record then """
module StoredCallable
type Holder = { Apply: bool -> bool }
let first (value: bool) = value
[<EntryPoint>]
let main _ =
    let holder = { Apply = first }
    if holder.Apply true then 0 else 1
"""
        else """
module StoredCallable
let first (value: bool) = value
let fallback (value: bool) = false
let input () : Result<bool -> bool, bool> = Ok first
[<EntryPoint>]
let main _ = if Result.defaultValue fallback (input ()) true then 0 else 1
"""
    let graph = checkScalarProgram source "stored-callable-witness.clef"
    if not record then
        let tag =
            graph.Nodes.Values
            |> Seq.filter (fun node ->
                node.IsReachable &&
                match node.Kind with SourceGraph.SemanticKind.DUGetTag _ -> true | _ -> false)
            |> Seq.exactlyOne
        let unionType =
            match tag.Kind with
            | SourceGraph.SemanticKind.DUGetTag(_, ty) -> ty
            | other -> failwithf "Expected a DU tag read, got %A" other
        let tagBits =
            SourcePlacement.tryUnionTagBits graph unionType
            |> Option.defaultWith (fun () -> failwith "The union discriminant was not settled")
        let targetBits = SourceRange.heldWidth graph tag.Id |> Option.get
        Assert.True(targetBits > tagBits, "This source must exercise a tag widening")
        let meet =
            graph.Codata.Value.Meets[tag.Id]
            |> List.filter (fun value -> value.Operand = tag.Id)
            |> List.exactlyOne
        Assert.Equal(tagBits, meet.From)
        Assert.Equal(targetBits, meet.To)
        Assert.Equal(SourceGraph.MeetKind.ExtendUnsigned, meet.Adapt)
        let refreshed = Clef.Compiler.PSGSaturation.SemanticGraph.Meets.renewUnionTagReads graph.Platform graph
        Assert.Same(graph, refreshed)
        let unsettled = { graph with Layouts = lazy Map.empty }
        Assert.True(SourcePlacement.tryUnionTagBits unsettled unionType |> Option.isNone)
    let revision = publish graph
    Assert.Empty(Fidelity.PSG.Integrity.check revision)
    let rows = revision.Emission.Callable.AggregateValues.Values |> Seq.collect id |> Seq.toList
    Assert.NotEmpty rows
    // Closure Representation §2.4: a singleton closed callable occupies no
    // component storage. Code is reconstructed as a function value at use.
    for row in rows do Assert.Equal(0, row.Bytes)
    let witnessed =
        match Alex.Generation.generate {Revision = revision; Target = Alex.Target.CPU; LinkedLibraries = Set.empty} with
        | Result.Ok witnessed -> witnessed
        | Result.Error refusal -> failwithf "Aggregate source witnessing refused: %s" refusal.Reason
    mlirOpt ["--verify-each"] (Alex.Tests.Fixtures.requirePortableText witnessed.Text) |> ignore
    let emitted = operations witnessed.Operations
    if not record then
        let tag =
            revision.Nodes.Values
            |> Seq.filter (fun node ->
                node.IsReachable &&
                match node.Kind with Fidelity.PSG.SemanticKind.DUGetTag _ -> true | _ -> false)
            |> Seq.exactlyOne
        let meet, result = Alex.Traversal.TransferTypes.meetFor revision tag.Id tag.Id |> Option.get
        Assert.Equal(8, meet.From)
        Assert.Equal(32, meet.To)
        Assert.Contains(emitted, fun operation ->
            match operation with
            | MLIROp.ArithOp(ArithOp.ExtUI(actual, _, TInt(IntWidth 8), TInt(IntWidth 32))) -> actual = result
            | _ -> false)
        let sourceId =
            match tag.Kind with
            | Fidelity.PSG.SemanticKind.DUGetTag(sourceId, _) -> sourceId
            | other -> failwithf "Expected a DU tag read, got %A" other
        let carrier = valueTypeAt revision sourceId |> Result.defaultWith failwith
        let witnessTag graph =
            try
                let position = Alex.Traversal.PSGZipper.create graph tag.Id |> Option.get
                let pattern = Alex.Patterns.DUPatterns.pBuildDUGetTag tag.Id (Arg 0) carrier
                match matchAt pattern position 64 (MLIRAccumulator.empty ()) with
                | Result.Ok _ -> Result.Ok ()
                | Result.Error reason -> Result.Error reason
            with error -> Result.Error error.Message
        let withoutMeet =
            { revision with Codata = { revision.Codata with Meets = revision.Codata.Meets.Remove tag.Id } }
        match witnessTag withoutMeet with
        | Result.Error reason -> Assert.Contains("source-published carrier", reason)
        | Result.Ok () -> failwith "The tag witness accepted a missing widening meet."
        let changed =
            revision.Codata.Meets[tag.Id]
            |> List.map (fun item -> if item.Operand = tag.Id then { item with From = item.From + 1 } else item)
        let wrongFrom =
            { revision with Codata = { revision.Codata with Meets = revision.Codata.Meets.Add(tag.Id, changed) } }
        match witnessTag wrongFrom with
        | Result.Error reason -> Assert.Contains("adaptOperand", reason)
        | Result.Ok () -> failwith "The tag witness accepted a meet with the wrong source width."
    let construction =
        rows |> List.filter (fun row -> row.Operation = Fidelity.PSG.CallableAggregateOperation.Construct)
        |> Assert.Single
    let alternative = Assert.Single construction.Alternatives
    let carrier = revision.Emission.Callable.Carriers[alternative.Carrier]
    let implementation =
        Alex.CodeGeneration.CallableSymbols.tryBinding revision carrier.Implementation
        |> Option.defaultWith (fun () -> failwith "The selected construction carrier has no published symbol.")
    // Closure Representation §2.4: "Each alternative retains its actual
    // formation and environment instance." Source checking eta-expands first;
    // require that exact formation's constant and its forwarding body, rather
    // than demanding an unperformed eta-reduction or accepting any constant.
    Assert.Contains(emitted, fun operation ->
        match operation with
        | MLIROp.FuncOp(FuncOp.FuncConstant(_, name, TFunc _)) -> name = implementation
        | _ -> false)
    let parameters, body =
        emitted |> List.choose (function
            | MLIROp.FuncOp(FuncOp.FuncDef(name, parameters, _, body, _))
            | MLIROp.NoUnwindFunction(FuncOp.FuncDef(name, parameters, _, body, _)) when name = implementation ->
                Some(parameters, body)
            | _ -> None)
        |> Assert.Single
    let parameter, parameterType = Assert.Single parameters
    let results, arguments =
        body |> List.choose (function
            | MLIROp.FuncOp(FuncOp.FuncCall(results, "StoredCallable.first", arguments)) -> Some(results, arguments)
            | _ -> None)
        |> Assert.Single
    Assert.Equal<Val>({ SSA = parameter; Type = parameterType }, Assert.Single arguments)
    let returned =
        body |> List.choose (function MLIROp.FuncOp(FuncOp.Return values) -> Some values | _ -> None)
        |> Assert.Single |> Assert.Single
    Assert.Equal<Val>(Assert.Single results, returned)
    if not record then
        let thenId, elseId =
            revision.Nodes.Values |> Seq.choose (fun node ->
                match node.Kind, revision.Emission.Callable.ValueShapes.TryFind node.Id with
                | Fidelity.PSG.SemanticKind.IfThenElse(_, yes, Some no), Some(Fidelity.PSG.CallableValueShape.Callable _) ->
                    Some(yes, no)
                | _ -> None)
            |> Assert.Single
        let cases, fallback =
            emitted |> List.choose (function
                | MLIROp.SCFOp(SCFOp.IndexSwitch(_, cases, fallback, [(_, TFunc _)])) -> Some(cases, fallback)
                | _ -> None)
            |> Assert.Single
        let ordinal, thenOps = Assert.Single cases
        Assert.Equal(1L, ordinal)
        let checkArm sourceId arm =
            let source = revision.Emission.Callable.Carriers[sourceId]
            let expected =
                Alex.CodeGeneration.CallableSymbols.tryBinding revision source.Implementation
                |> Option.defaultWith (fun () -> failwith "A conditional arm lacks its published implementation symbol.")
            let yielded, _ =
                arm |> List.choose (function MLIROp.SCFOp(SCFOp.Yield values) -> Some values | _ -> None)
                |> Assert.Single |> Assert.Single
            // An eager argument can be witnessed before the conditional;
            // follow the exact yielded SSA to its definition. MLIR verification
            // above independently checks that definition dominates this use.
            let actual =
                emitted |> List.choose (function
                    | MLIROp.FuncOp(FuncOp.FuncConstant(value, name, TFunc _)) when value = yielded -> Some name
                    | _ -> None)
                |> Assert.Single
            Assert.Equal(expected, actual)
            actual
        Assert.NotEqual<string>(checkArm thenId thenOps, checkArm elseId fallback)
    for operation in emitted do
        match operation with
        | MLIROp.MemRefOp(MemRefOp.Store(_, _, _, valueType, storageType))
        | MLIROp.MemRefOp(MemRefOp.StoreAligned(_, _, _, valueType, storageType, _)) ->
            Assert.False(containsCode valueType || containsCode storageType, sprintf "Stored code value: %A" operation)
        | _ -> ()
