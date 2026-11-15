module Alex.Tests.NumericPublicationTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.CodeGeneration.TypeMapping
open Alex.XParsec.PSGCombinators
open Alex.Traversal.TransferTypes
open Alex.Traversal.NanopassArchitecture
open Alex.Traversal.ScopeContext
open Alex.Tests.Fixtures
module Publication = Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission
module Zipper = Alex.Traversal.PSGZipper
module Published = Clef.Compiler.Baker.Ingredients.PublishedFactRows

// Numeric facts come from the real source owners and declared offered carriers.
// Negative seven fits four bits; its offered int8 carrier discriminates
// publication reads from a witness recomputing ValueRange.width.
let private sample = lazy (
    let source = """module NumericWitness
type Pair = { Value: int; Ready: bool }
[<EntryPoint>]
let main _ =
    let pair = { Value = -7; Ready = true }
    if pair.Ready then pair.Value else 0
"""
    let graph = checkScalarProgram source "numeric-witness.clef"
    let facts = Publication.tryNumeric graph |> Result.defaultWith failwith
    let literal =
        graph.Nodes.Values |> Seq.find (fun node ->
            node.IsReachable &&
            (match node.Kind with
             | SemanticKind.Literal(NativeLiteral.Int(value, _)) -> value = -7L
             | _ -> false))
    let record =
        graph.Nodes.Values |> Seq.find (fun node ->
            match node.Kind with
            | SemanticKind.RecordExpr(fields, _) -> List.map fst fields = ["Value"; "Ready"]
            | _ -> false)
    Assert.Equal(TInt(IntWidth 8), scalarCarrierType (Published.mapScalarCarrier facts.Values[literal.Id]) |> Result.defaultWith failwith)
    Assert.Contains(literal.Id, facts.ResultSites)
    // Published once: every reader in this file receives this revision.
    let revision = publish graph
    graph, revision, facts, literal, record)

let private platform graph fabric =
    { coeffects graph 64 with TargetPlatform = if fabric then Alex.Target.FPGA else Alex.Target.CPU }

let private context graph nodeId fabric : WitnessContext =
    let position = Zipper.create graph nodeId |> require "Missing numeric occurrence"
    let accumulator = MLIRAccumulator.empty ()
    let scope = ref (ScopeContext.root ())
    let visited = ref Set.empty
    { Graph = graph; Zipper = position; Coeffects = platform graph fabric
      Accumulator = accumulator; RootAccumulator = accumulator
      ScopeContext = scope; RootScopeContext = scope
      GlobalVisited = visited; TraversalVisited = visited }

let private refuses (part: string) (action: unit -> Result<'a, string>) =
    match action () with
    | Result.Error message -> Assert.Contains(part, message)
    | Result.Ok _ -> failwithf "Expected refusal containing '%s', but succeeded" part

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``all target readers retain the source offered carrier instead of range width`` fabric =
    let _, graph, facts, literal, _ = sample.Value
    let literalId = psg literal.Id
    Assert.Equal(Result.Ok(Some(IntWidth 8)), nodeWidth graph literalId)
    Assert.Equal(Result.Ok(IntWidth 8), requireNodeWidth graph literalId)
    let selected = scalarCarrierType (Published.mapScalarCarrier facts.Values[literal.Id]) |> Result.defaultWith failwith
    Assert.Equal(Result.Ok selected, mapTypeAt literalId (context graph literalId fabric))
    Assert.Equal(Result.Ok selected, requireValueType graph literalId selected)

[<Theory>]
[<InlineData(0)>]
[<InlineData(1)>]
[<InlineData(16)>]
[<InlineData(32)>]
let ``a missing or different carrier cannot bypass exact source selection`` bits =
    let _, graph, _, literal, _ = sample.Value
    refuses "instead of its source-published carrier" (fun () ->
        requireValueType graph (psg literal.Id) (TInt(IntWidth bits)))

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``missing or stale numeric publication cannot rerun width selection`` stale =
    let graph, revision, _, literal, _ = sample.Value
    let id = psg literal.Id
    let changed =
        if stale then
            { graph with Nodes = graph.Nodes.Add(literal.Id, { literal with ValueRange = Some(ValueRange.Bounded(0I, 65535I)) }) }
        else Publication.invalidate graph
    // The compiler service publishes no revision from the changed graph.
    let admission =
        if stale then "Source emission admission: The current graph differs from its source witness projection input"
        else "Source emission admission: The current graph has no complete source witness projection."
    Assert.Contains(admission, publicationRefusal changed)
    // Alex is given a revision with the same defect and reads the carrier only.
    let numeric = revision.Emission.Numeric
    if stale then
        let widened =
            { revision with
                Nodes = revision.Nodes.Add(id, { revision.Nodes[id] with ValueRange = Some(Fidelity.PSG.ValueRange.Bounded(0I, 65535I)) }) }
        Assert.Equal(Result.Ok(Some(IntWidth 8)), nodeWidth widened id)
        Assert.Equal(Result.Ok(TInt(IntWidth 8)), requireValueType widened id (TInt(IntWidth 8)))
        refuses "instead of its source-published carrier" (fun () -> requireValueType widened id (TInt(IntWidth 16)))
    else
        let lacking =
            { revision with
                Emission =
                    { revision.Emission with
                        Numeric =
                            { numeric with
                                Values = numeric.Values.Remove id
                                OccurrenceRepresentations = numeric.OccurrenceRepresentations.Remove id } } }
        refuses "source Numeric publication omitted the required carrier" (fun () -> nodeWidth lacking id)
        refuses "source publication omitted value occurrence" (fun () -> requireValueType lacking id (TInt(IntWidth 8)))

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``aggregate readers on every target use the same published field slots`` fabric =
    let _, graph, facts, _, record = sample.Value
    let recordId = psg record.Id
    let mapped = valueTypeAt graph recordId |> Result.defaultWith failwith
    let actual = mapTypeAt recordId (context graph recordId fabric) |> Result.defaultWith failwith
    Assert.Equal(Result.Ok mapped, requireValueType graph recordId actual)
    match facts.Layouts[facts.SourceTypes[record.Id]], actual with
    | SettledLayout.Record(slots, _, _), TStruct(fields, _) ->
        Assert.Equal<string list>(slots |> List.map _.Name, fields |> List.map fst)
        Assert.Equal(TInt(IntWidth 8), fields |> List.find (fst >> (=) "Value") |> snd)
        Assert.Equal(TInt(IntWidth 1), fields |> List.find (fst >> (=) "Ready") |> snd)
    | other -> failwithf "Expected an exact published record layout: %A" other

[<Theory>]
[<InlineData("width")>]
[<InlineData("order")>]
[<InlineData("missing")>]
let ``aggregate correspondence refuses wrong fields and concrete widths`` corruption =
    let _, graph, _, _, record = sample.Value
    let mapped = valueTypeAt graph (psg record.Id) |> Result.defaultWith failwith
    let changed =
        match mapped with
        | TStruct(fields, bytes) ->
            let fields =
                match corruption with
                | "width" -> fields |> List.map (fun (name, ty) -> name, if name = "Value" then TInt(IntWidth 32) else ty)
                | "order" -> List.rev fields
                | _ -> List.tail fields
            TStruct(fields, bytes)
        | other -> failwithf "Expected a record carrier, got %A" other
    refuses "source-published" (fun () -> requireValueType graph (psg record.Id) changed)

[<Theory>]
[<InlineData("wrong-width")>]
[<InlineData("unresolved-width")>]
[<InlineData("void")>]
let ``driver rejects arbitrary witness result bypass before committing operations or value`` corruption =
    let _, graph, _, literal, _ = sample.Value
    let position = Zipper.create graph (psg literal.Id) |> require "Missing numeric occurrence"
    let accumulator = MLIRAccumulator.empty ()
    let scope = ref (ScopeContext.root ())
    let visited = ref Set.empty
    let ctx: WitnessContext =
        { Graph = graph; Zipper = position; Coeffects = coeffects graph 64
          Accumulator = accumulator; RootAccumulator = accumulator
          ScopeContext = scope; RootScopeContext = scope
          GlobalVisited = visited; TraversalVisited = visited }
    let supplied = Alex.Traversal.Values.value (psg literal.Id) 0
    let result =
        match corruption with
        | "void" -> TRVoid
        | "unresolved-width" -> TRValue { SSA = supplied; Type = TInt(IntWidth 0) }
        | _ -> TRValue { SSA = supplied; Type = TInt(IntWidth 32) }
    let bypass _ _ =
        { InlineOps = [MLIROp.RawMLIR "// must not be committed"]
          TopLevelOps = []; Result = result }
    visitAllNodes bypass ctx position.Focus visited
    let error = Assert.Single accumulator.Errors
    Assert.Equal(Some "published numeric result", error.Phase)
    Assert.Contains("source", error.Message)
    Assert.Empty (ScopeContext.getOps scope.Value)
    Assert.Equal(None, MLIRAccumulator.recallNode (psg literal.Id) accumulator)
    Assert.Empty accumulator.SSATypes

[<Fact>]
let ``driver commits an arbitrary witness only at its exact published scalar carrier`` () =
    let _, graph, facts, literal, _ = sample.Value
    let position = Zipper.create graph (psg literal.Id) |> require "Missing numeric occurrence"
    let accumulator = MLIRAccumulator.empty ()
    accumulator.WitnessScope <- Some (Alex.Correspondence.beginWholeGraphWitness graph)
    let scope = ref (ScopeContext.root ())
    let visited = ref Set.empty
    let ctx: WitnessContext =
        { Graph = graph; Zipper = position; Coeffects = coeffects graph 64
          Accumulator = accumulator; RootAccumulator = accumulator
          ScopeContext = scope; RootScopeContext = scope
          GlobalVisited = visited; TraversalVisited = visited }
    let supplied = Alex.Traversal.Values.value (psg literal.Id) 0
    let ty = scalarCarrierType (Published.mapScalarCarrier facts.Values[literal.Id]) |> Result.defaultWith failwith
    Assert.Equal(Result.Ok ty, mapTypeAt (psg literal.Id) ctx)
    let exact _ _ =
        { InlineOps = [MLIROp.ArithOp(ArithOp.ConstI(supplied, -7I, ty))]
          TopLevelOps = []; Result = TRValue { SSA = supplied; Type = ty } }
    visitAllNodes exact ctx position.Focus visited
    Assert.Empty accumulator.Errors
    Assert.Single (ScopeContext.getOps scope.Value) |> ignore
    Assert.Equal(Some(supplied, ty), MLIRAccumulator.recallNode (psg literal.Id) accumulator)

[<Theory>]
[<InlineData(false, 6, 200000, 100000)>]
[<InlineData(true, 12, 400, 200)>]
let ``application result carriers preserve shared callable interfaces through full witnessing``
  (higherOrder: bool) (smallResult: int) (largeResult: int) (largestInput: int) =
  let source =
    String.concat "\n"
      ([ "module ApplicationNumericWitness"
         "let double (input: int) : int = input * 2" ] @
       (if higherOrder then [ "let twice (callback: int -> int) (start: int) : int = callback (callback start)" ] else []) @
       [ "[<EntryPoint>]"; "let main _ =" ] @
       (if higherOrder then
          [ "    let small = twice double 3"; "    let large = twice double 100" ]
        else
          [ "    let small = double 3"; "    let large = double 100000" ]) @
       [ "    small + large" ])
  // Use the compilation pipeline once. The witness receives the exact published
  // occurrence carriers and the shared implementation's distinct interface.
  let graph = checkProgram 32 source "application-numeric-witness.clef"
  let numeric = Publication.tryNumeric graph |> Result.defaultWith failwith
  let revision = publish graph
  Assert.Empty(Fidelity.PSG.Integrity.check revision)
  let binding name =
    graph.Nodes.Values
    |> Seq.filter (fun node ->
      node.IsReachable &&
      match node.Kind with SemanticKind.Binding(actual, _, _, _) -> actual = name | _ -> false)
    |> Assert.Single
  let input =
    graph.Nodes.Values
    |> Seq.filter (fun node ->
      node.IsReachable &&
      match node.Kind with SemanticKind.PatternBinding "input" -> true | _ -> false)
    |> Assert.Single
  let body =
    graph.Nodes.Values
    |> Seq.choose (fun node ->
      match node.Kind with
      | SemanticKind.Lambda(parameters, body, _, _, _)
          when parameters |> List.exists (fun (_, _, id) -> id = input.Id) -> Some body
      | _ -> None)
    |> Assert.Single
  Assert.Equal(Some(ValueRange.Bounded(3I, bigint largestInput)), input.ValueRange)
  Assert.Equal(Some(ValueRange.Bounded(6I, bigint largeResult)), graph.Nodes[body].ValueRange)
  Assert.Equal(
    scalarCarrierType (Published.mapScalarCarrier numeric.Values[input.Id]),
    valueTypeAt revision (psg input.Id))
  Assert.Equal(Result.Ok(TInt(IntWidth 32)), valueTypeAt revision (psg body))
  for name, expected, bits in [ "small", smallResult, 8; "large", largeResult, 32 ] do
    let result = binding name
    let call = Assert.Single result.Children
    Assert.Equal(Some(ValueRange.point (bigint expected)), result.ValueRange)
    Assert.Equal(Some(ValueRange.point (bigint expected)), graph.Nodes[call].ValueRange)
    let carrier = scalarCarrierType (Published.mapScalarCarrier numeric.Values[call]) |> Result.defaultWith failwith
    Assert.Equal(TInt(IntWidth bits), carrier)
    Assert.Equal(Result.Ok carrier, valueTypeAt revision (psg call))
  let witnessed =
    match Alex.Generation.generate { Revision = revision; Target = Alex.Target.CPU; LinkedLibraries = Set.empty } with
    | Result.Ok witnessed -> witnessed
    | Result.Error refusal -> failwithf "Application source witnessing refused: %A" refusal
  Assert.NotEmpty witnessed.Operations
  // The verifier checks complete definitions, arguments and results together;
  // a narrow occurrence must not change the common callee's physical signature.
  mlirOpt [ "--verify-each" ] (Alex.Tests.Fixtures.requirePortableText witnessed.Text) |> ignore
