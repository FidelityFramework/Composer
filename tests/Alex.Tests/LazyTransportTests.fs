module Alex.Tests.LazyTransportTests

open Xunit
open Clef.Compiler.NativeService
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Tests.Fixtures
open Alex.Patterns.LazyPatterns
module Operands = Alex.Traversal.LazyOperands
module Zipper = Alex.Traversal.PSGZipper

let private ok = function Result.Ok value -> value | Result.Error reason -> failwith reason

let private platform : PlatformContext =
    { PlatformId = "lazy-transport-test"; Dimensions = Map.ofList ["Pointer", 64; "Register", 64]
      Representations = Map.empty; EndpointReturns = Map.empty
      PlatformLibraryPath = None; PlatformLoading = None; PlatformDescription = None; PlatformArchitecture = None; PlatformOS = None
      PlatformSourcePaths = Set.empty; Predicates = Map.empty; FreestandingStartup = None
      SubstrateKind = None; RuntimeModel = None; AvailableMemorySpaces = []; DefaultMemorySpace = None
      ClockFrequencyMhz = None; NsPerWeightUnit = None ; ProjectMemoryPolicy = None}

/// Source settlement proves one schema, two caller-owned instances and all
/// force/lifetime obligations. Only already witnessed SSA values are supplied.
let private fixture () =
    let source = """
module LazyTransport
let make (value: bool) = lazy value
[<EntryPoint>]
let main _ =
    let first = make false
    let second = make true
    let forwarded =
        let saved = first
        (saved: Lazy<bool>)
    let chosen = if Lazy.force first then forwarded else second
    ignore (Lazy.force chosen)
    0
"""
    let graph = checkProgram 64 source "lazy-transport.clef"
    let binding name = graph.Nodes.Values |> Seq.find (fun node ->
        node.IsReachable && match node.Kind with SemanticKind.Binding(actual, false, _, _) -> actual = name | _ -> false)
    let saved = binding "saved"
    let block = (binding "forwarded").Children |> Assert.Single
    let annotation =
        match graph.Nodes[block].Kind with SemanticKind.Sequential values -> List.last values | kind -> failwithf "Expected source block: %A" kind
    let reference =
        match graph.Nodes[annotation].Kind with SemanticKind.TypeAnnotation(value, _) -> value | kind -> failwithf "Expected source annotation: %A" kind
    let choice = (binding "chosen").Children |> Assert.Single
    let condition, left, right =
        match graph.Nodes[choice].Kind with SemanticKind.IfThenElse(condition, left, Some right) -> condition, left, right | _ -> failwith "Expected source choice"
    graph, saved.Id, reference, annotation, block, condition, left, right, choice

/// The fixture as Alex receives it: one revision and its published identities.
let private publishedFixture () =
    let source, saved, reference, annotation, block, condition, left, right, choice = fixture ()
    publish source, psg saved, psg reference, psg annotation, psg block, psg condition, psg left, psg right, psg choice

let private context graph position accumulator =
    let scope = ref (Alex.Traversal.ScopeContext.ScopeContext.root ())
    let visited = ref Set.empty
    { Coeffects = coeffects graph 64; Accumulator = accumulator; RootAccumulator = accumulator
      ScopeContext = scope; RootScopeContext = scope; Graph = graph; Zipper = position
      GlobalVisited = visited; TraversalVisited = visited }

let private seed ctx occurrence codeIndex environmentIndex =
    let shape = Operands.project ctx occurrence |> ok
    let code = { SSA = Arg codeIndex; Type = Operands.functionType shape }
    let environment = { SSA = Arg environmentIndex; Type = Operands.environmentType shape }
    let value = Operands.create shape code environment |> ok
    MLIRAccumulator.bindLazy occurrence value ctx.Accumulator |> ok
    value

[<Fact>]
let ``passive lazy witnesses preserve the actual pair at each nested Huet occurrence`` () =
    let graph, saved, reference, annotation, block, _, _, _, _ = publishedFixture ()
    let accumulator = MLIRAccumulator.empty ()
    let root = Zipper.create graph block |> require "Missing source block"
    let original = seed (context graph root accumulator) (Assert.Single graph.Nodes[saved].Children) 0 1
    let witnesses =
        [saved, atChild saved root, Alex.Witnesses.BindingWitness.nanopass
         reference, atChild annotation root |> atChild reference, Alex.Witnesses.VarRefWitness.nanopass
         annotation, atChild annotation root, Alex.Witnesses.TypeAnnotationWitness.nanopass
         block, root, Alex.Witnesses.StructuralWitness.nanopass]
    for occurrence, position, witness in witnesses do
        let ctx = context graph position accumulator
        let output = witness.Witness ctx graph.Nodes[occurrence]
        match output.Result with
        | TRLazy value ->
            Assert.Equal(occurrence, Operands.occurrence value)
            Assert.Equal<Val list>(Operands.values original, Operands.values value)
            MLIRAccumulator.bindLazy occurrence value accumulator |> ok
        | other -> failwithf "Lost actual lazy pair: %A" other
        Assert.Empty output.InlineOps
        Assert.Empty output.TopLevelOps
        Assert.True((MLIRAccumulator.recallNode occurrence accumulator).IsNone)
        Assert.Same(position, ctx.Zipper)
        Assert.Empty ctx.TraversalVisited.Value

[<Fact>]
let ``lazy forwarding rejects a scalar substitute and a foreign Huet occurrence`` () =
    let graph, saved, reference, annotation, block, _, _, _, _ = publishedFixture ()
    let accumulator = MLIRAccumulator.empty ()
    let root = Zipper.create graph block |> require "Missing source block"
    let position = atChild saved root
    let ctx = context graph position accumulator
    let source = Assert.Single graph.Nodes[saved].Children
    let shape = Operands.project ctx source |> ok
    MLIRAccumulator.bindNode source (Arg 0) (Operands.environmentType shape) accumulator
    Assert.True(Result.isError (matchAt (pLazyForward ctx source) position 64 accumulator))
    seed ctx source 1 2 |> ignore
    let foreign = atChild annotation root |> atChild reference
    Assert.True(Result.isError (matchAt (pLazyForward ctx source) foreign 64 accumulator))
    Assert.Empty accumulator.AllOps

let private yields = function
    | [MLIROp.SCFOp(SCFOp.Yield values)] -> values
    | operations -> failwithf "Unexpected lazy arm operations: %A" operations

let private pair value = Operands.values value |> List.map (fun value -> value.SSA, value.Type)

[<Fact>]
let ``lazy conditional selects both actual components from the same runtime instance`` () =
    let graph, _, _, _, _, _, left, right, choice = publishedFixture ()
    let accumulator = MLIRAccumulator.empty ()
    let position = Zipper.create graph choice |> require "Missing conditional"
    let ctx = context graph position accumulator
    let first, second = seed ctx left 0 1, seed ctx right 2 3
    Assert.Equal((Operands.layoutOf first).Owner, (Operands.layoutOf second).Owner)
    Assert.NotEqual((Operands.environment first).SSA, (Operands.environment second).SSA)
    let condition = { SSA = Arg 4; Type = TInt(IntWidth 1) }
    match matchAt (pLazyConditional ctx condition left [] right []) position 64 accumulator with
    | Result.Ok (([MLIROp.IndexOp(IndexOp.IndexCastU(selector, test, _, TIndex));
                    MLIROp.SCFOp(SCFOp.IndexSwitch(actual, cases, fallback, results))], TRLazy value), _) ->
        Assert.Equal(condition.SSA, test)
        Assert.Equal(selector, actual)
        let label, branch = Assert.Single cases
        Assert.Equal(1L, label)
        Assert.Equal<(SSA * MLIRType) list>(pair first, yields branch)
        Assert.Equal<(SSA * MLIRType) list>(pair second, yields fallback)
        Assert.Equal<(SSA * MLIRType) list>(pair value, results)
    | other -> failwithf "Conditional did not retain the selected lazy pair: %A" other
    Assert.Empty ctx.TraversalVisited.Value

[<Fact>]
let ``lazy dispatch preserves each arm pair and refuses an unwitnessed alternative`` () =
    let published, _, _, _, _, selector, left, right, choice = publishedFixture ()
    // The source has a conditional at this occurrence. The test states a dispatch
    // there, so it states the selector transport a dispatch carries. The Pattern reads
    // the site, the operand, the carrier, the pointer width and the sign. The carrier
    // is the published carrier of the selector. No declaration or obligation exists
    // for a stated dispatch, and the row names the occurrence in their place.
    let numeric = published.Emission.Numeric
    let carrier = numeric.Values[selector]
    let transport : Fidelity.PSG.NumericIndexTransport =
        { Site = choice; Operand = selector; Carrier = carrier
          PointerDeclaration = choice; PointerBits = 64; Unsigned = true
          Capacity = Fidelity.PSG.ValueRange.Bounded(0I, 1I); Obligation = choice
          Participants = Set.ofList [choice; selector] }
    let graph =
        { published with
            Emission = { published.Emission with Numeric = { numeric with IndexTransports = numeric.IndexTransports.Add(choice, transport) } } }
    let selectorType = Alex.CodeGeneration.TypeMapping.scalarCarrierType carrier |> Result.defaultWith failwith
    let accumulator = MLIRAccumulator.empty ()
    let position = Zipper.create graph choice |> require "Missing choice"
    let ctx = context graph position accumulator
    let first, second = seed ctx left 0 1, seed ctx right 2 3
    MLIRAccumulator.bindNode selector (Arg 4) selectorType accumulator
    match matchAt (pLazyDispatch ctx selector [7, left, []] (right, [])) position 64 accumulator with
    | Result.Ok (([cast; MLIROp.SCFOp(SCFOp.IndexSwitch(actual, cases, fallback, results))], TRLazy value), _) ->
        let index = Alex.Traversal.Values.value choice 2
        Assert.Equal(MLIROp.IndexOp(IndexOp.IndexCastU(index, Arg 4, selectorType, TIndex)), cast)
        Assert.Equal(index, actual)
        let label, branch = Assert.Single cases
        Assert.Equal(7L, label)
        Assert.Equal<(SSA * MLIRType) list>(pair first, yields branch)
        Assert.Equal<(SSA * MLIRType) list>(pair second, yields fallback)
        Assert.Equal<(SSA * MLIRType) list>(pair value, results)
    | other -> failwithf "Dispatch did not preserve its complete pairs: %A" other
    let missing = MLIRAccumulator.empty ()
    let missingCtx = context graph position missing
    seed missingCtx left 0 1 |> ignore
    MLIRAccumulator.bindNode selector (Arg 4) selectorType missing
    match matchAt (pLazyDispatch missingCtx selector [7, left, []] (right, [])) position 64 missing with
    | Result.Error reason -> Assert.Contains("Lazy source has not been witnessed at this operation scope.", reason)
    | Result.Ok _ -> failwith "A dispatch was witnessed with an arm that no witness produced"
    // The published revision states no dispatch at the occurrence, and the Pattern refuses it.
    let unstated = MLIRAccumulator.empty ()
    let unstatedPosition = Zipper.create published choice |> require "Missing choice"
    let unstatedCtx = context published unstatedPosition unstated
    seed unstatedCtx left 0 1 |> ignore
    seed unstatedCtx right 2 3 |> ignore
    MLIRAccumulator.bindNode selector (Arg 4) selectorType unstated
    match matchAt (pLazyDispatch unstatedCtx selector [7, left, []] (right, [])) unstatedPosition 64 unstated with
    | Result.Error reason -> Assert.Contains("Dispatch selector lacks its exact source-published index transport.", reason)
    | Result.Ok _ -> failwith "A dispatch was witnessed with no published selector transport"

[<Fact>]
let ``lazy witness forwarding retracts when the destination layout proof is removed`` () =
    let original, saved, _, _, block, _, _, _, _ = fixture ()
    let graph = publish original
    let accumulator = MLIRAccumulator.empty ()
    let root = Zipper.create graph (psg block) |> require "Missing block"
    let source = Assert.Single graph.Nodes[psg saved].Children
    seed (context graph root accumulator) source 0 1 |> ignore
    // The compiler service publishes no revision once the layout proof is removed.
    { original with Edges = original.Edges |> List.filter (fun edge -> edge.Role <> EdgeRole.LazyLayout) }
    |> refusePublication "Lazy" |> ignore
    // Alex is given the revision with the layout contract withdrawn.
    let changed = withoutLazyContracts graph
    let position = Zipper.create changed (psg block) |> require "Missing changed block" |> atChild (psg saved)
    let ctx = context changed position accumulator
    let output = Alex.Witnesses.BindingWitness.nanopass.Witness ctx changed.Nodes[psg saved]
    match output.Result with
    | TRError _ -> ()
    | other -> failwithf "A stale source layout was reconstructed by passive forwarding: %A" other
    Assert.Empty output.InlineOps

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``validated lazy code is globally observed once while formations remain local`` invalidated =
    let original, _, _, _, _, _, _, _, _ = fixture ()
    let layout = original.Codata.Value.LazyLayouts.Values |> Assert.Single
    let owner, thunk = psg layout.Owner, psg layout.Thunk
    let accumulator = MLIRAccumulator.empty ()
    let globalVisited = ref Set.empty
    let observations = ResizeArray<Fidelity.PSG.NodeId>()
    // This checks traversal ownership, not native emission or lazy pair
    // transport. The observer supplies the exact declared scalar-result
    // protocol with placeholder SSA identities; it emits no MLIR operations.
    let observer (ctx: WitnessContext) (node: Fidelity.PSG.SemanticNode) =
        observations.Add node.Id
        let numeric = ctx.Graph.Emission.Numeric
        if numeric.ResultSites.Contains node.Id then
            Assert.False(ctx.Graph.Emission.Storage.LazyValues.Contains node.Id,
                         "A scalar-only observer cannot stand in for a required lazy pair.")
            let carrier = numeric.Values.TryFind node.Id |> require "Missing declared scalar result carrier"
            { WitnessOutput.empty with
                Result = TRValue { SSA = Alex.Traversal.Values.value node.Id 0
                                   Type = Alex.CodeGeneration.TypeMapping.scalarCarrierType carrier |> Result.defaultWith failwith } }
        else WitnessOutput.empty
    if invalidated then
        // The compiler service publishes no revision once the layout proof is removed.
        { original with Edges = original.Edges |> List.filter (fun edge -> edge.Role <> EdgeRole.LazyLayout) }
        |> refusePublication "Lazy" |> ignore
        // Alex is given the revision with the layout contract withdrawn. It refuses at
        // its entry on each attempt, names the table, and witnesses no operation.
        let changed = settleDemand original |> publish |> withoutLazyContracts
        for _ in [1; 2] do
            let refusal = entryRefusal changed
            Assert.Contains("The revision is not well formed.", refusal.Reason)
            Assert.Contains("Emission.Storage.LazyOccurrences", refusal.Reason)
            Assert.Empty refusal.Witnessed
    else
        let graph = settleDemand original |> publish
        accumulator.WitnessScope <- Some (Alex.Correspondence.beginWholeGraphWitness graph)
        let ownerContext = graph.SourceReadings.Contexts.TryFind owner |> require "Missing formation contexts" |> Assert.Single
        let position = Zipper.createAt graph owner ownerContext |> require "Missing declared formation occurrence"
        let missingScope = MLIRAccumulator.empty ()
        let missingContext = context graph position missingScope
        Alex.Traversal.NanopassArchitecture.visitAllNodes observer missingContext position.Focus missingContext.TraversalVisited
        let firstError = missingScope.Errors |> List.rev |> List.head
        Assert.Equal("Witness result capture requires the checked revision witness scope", firstError.Message)
        observations.Clear()
        Assert.Contains(thunk, graph.Emission.Storage.DefinitionOnlyThunks)
        let thunkOrdinal = position.Focus.Children |> List.findIndex ((=) thunk)
        let children = graph.SourceReadings.Children.TryFind owner |> require "Missing formation child dispositions"
        let child = children |> List.item thunkOrdinal
        Assert.Equal(thunkOrdinal, child.Ordinal)
        match child.Traversal with
        | Fidelity.PSG.ChildTraversal.EnterLocal identity -> Assert.Equal(thunk, identity)
        | other -> failwithf "This formation fixture must explicitly admit its thunk code child: %A" other
        // The source admits this code child locally. Observing its definition
        // during formation traversal does not execute the lazy body. Its exact
        // global code identity is observed once across local formation revisits.
        for _ in [1; 2] do
            let ctx = { context graph position accumulator with GlobalVisited = globalVisited }
            Alex.Traversal.NanopassArchitecture.visitAllNodes observer ctx position.Focus ctx.TraversalVisited
        Assert.Empty accumulator.Errors
        Assert.Equal(2, observations |> Seq.filter ((=) owner) |> Seq.length)
        Assert.Equal(1, observations |> Seq.filter ((=) thunk) |> Seq.length)
        Assert.Empty accumulator.AllOps
