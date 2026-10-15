module Alex.Tests.CallableAggregateSourceTests

open Xunit
open Alex.Dialects.Core.Types
open Alex.Tests.Fixtures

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
    let revision = checkScalarProgram source "stored-callable-witness.clef" |> publish
    Assert.Empty(Fidelity.PSG.Integrity.check revision)
    let rows = revision.Emission.Callable.AggregateValues.Values |> Seq.collect id |> Seq.toList
    Assert.NotEmpty rows
    // Closure Representation §2.4: a singleton closed callable occupies no
    // component storage. Code is reconstructed as a function value at use.
    for row in rows do Assert.Equal(0, row.Bytes)
    let witnessed =
        match Alex.Generation.generate {Revision = revision; Target = Alex.Target.CPU; LinkedLibraries = Set.empty} with
        | Ok witnessed -> witnessed
        | Error refusal -> failwithf "Aggregate source witnessing refused: %s" refusal.Reason
    mlirOpt ["--verify-each"] (Alex.Tests.Fixtures.requirePortableText witnessed.Text) |> ignore
    let emitted = operations witnessed.Operations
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
