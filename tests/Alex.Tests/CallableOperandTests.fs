module Alex.Tests.CallableOperandTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Clef.Compiler.PSGSaturation.SemanticGraph.NodeBuilder
module Carriers = Clef.Compiler.PSGSaturation.SemanticGraph.CallableCarriers

type Fixture = {
    Graph: SemanticGraph
    Inputs: Carriers.Inputs
    Owner: NodeId
    Alias: NodeId
    Other: NodeId
    Implementation: NodeId
    Formal: NodeId
}

/// These are the resident participants supplied to the source carrier projector.
/// They establish its physical-signature/environment checks while final Codata
/// is being constructed. They are not a fully prepared source publication:
/// declaration, residence and native execution admission are separate gates.
let private fixtureWithEnvironmentType captured environmentType =
    let builder = NodeBuilder()
    let sourceType = NativeType.TFun(Types.boolType, Types.boolType)
    let formal = builder.Create(SemanticKind.PatternBinding "environment", environmentType, dummyRange)
    let argument = builder.Create(SemanticKind.PatternBinding "argument", Types.boolType, dummyRange)
    let capture = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
    let body = builder.Create(SemanticKind.VarRef("argument", Some argument.Id), Types.boolType, dummyRange)
    let parameters =
        (if captured then ["environment", environmentType, formal.Id] else []) @
        ["argument", Types.boolType, argument.Id]
    let implementation = builder.Create(
        SemanticKind.Lambda(parameters, body.Id, [], None, LambdaContext.RegularClosure),
        (if captured then NativeType.TFun(environmentType, sourceType) else sourceType), dummyRange)
    let owner = builder.Create(SemanticKind.PatternBinding "owner", sourceType, dummyRange)
    let environment = builder.Create(SemanticKind.EnvironmentCreate(owner.Id, [capture.Id, capture.Id]), environmentType, dummyRange)
    let owner =
        if captured then builder.CompleteNode(owner.Id, SemanticKind.ClosureValue(implementation.Id, environment.Id), [])
        else builder.CompleteNode(owner.Id, SemanticKind.Binding("plainCode", false, false, None), [implementation.Id])
    let alias = builder.Create(SemanticKind.VarRef("first", Some owner.Id), sourceType, dummyRange)
    let other = builder.Create(SemanticKind.VarRef("second", Some owner.Id), sourceType, dummyRange)
    let slot: ContinuationSlot =
        { Source = capture.Id; ValueType = Types.boolType; IsCapture = true; Holds = CaptureSlotKind.Scalar SettledSlot.Bool
          Field = { Name = "capture"; Slot = SettledSlot.Bool; Offset = Some 0; Size = Some 1; Align = Some 1 } }
    let layout: EnvironmentLayout =
        { Owner = owner.Id; Implementation = implementation.Id; Formal = formal.Id
          Slots = [slot]; Bytes = 1; Alignment = 1; Obligations = [] }
    let ids = [owner.Id; alias.Id; other.Id]
    let inputs: Carriers.Inputs =
        { Layouts = if captured then Map.ofList [owner.Id, layout] else Map.empty
          Origins = if captured then (formal.Id :: ids) |> List.map (fun id -> id, owner.Id) |> Map.ofList else Map.empty
          Known = if captured then ids |> List.map (fun id -> id, { Implementation = implementation.Id; EnvironmentOwner = owner.Id }) |> Map.ofList else Map.empty
          Contracts = Map.empty }
    let raw = builder.Build []
    let raw =
        { raw with Edges = raw.Edges @
                            (if captured then
                                [{ Class = EdgeClass.Provenance; Role = EdgeRole.EnvironmentFormal
                                   Sources = [owner.Id; implementation.Id]; Target = formal.Id; Ordinal = 0 }
                                 { Class = EdgeClass.Provenance; Role = EdgeRole.EnvironmentCapture false
                                   Sources = [owner.Id; capture.Id; capture.Id]; Target = environment.Id; Ordinal = 0 }]
                             else []) }
    // The source projection must be usable while final Codata is being built.
    let unpublished = { raw with Codata = lazy (failwith "Premature Codata force") }
    let carriers, residuals = Carriers.settle inputs unpublished
    let graph =
        { raw with Codata = lazy { raw.Codata.Value with
                                      CallableCarriers = carriers; KnownCallables = inputs.Known
                                      EnvironmentLayouts = inputs.Layouts; EnvironmentOrigins = inputs.Origins } }
    ({ Graph = graph; Inputs = inputs; Owner = owner.Id; Alias = alias.Id; Other = other.Id
       Implementation = implementation.Id; Formal = formal.Id } : Fixture), residuals

let fixture captured =
    let value, residuals = fixtureWithEnvironmentType captured Types.internalStorageType
    Assert.Empty residuals
    value

[<Fact>]
let ``source carrier refuses an array-typed environment`` () =
    let value, residuals = fixtureWithEnvironmentType true (Types.mkArrayType Types.uint8Type)
    Assert.False(value.Graph.Codata.Value.CallableCarriers.ContainsKey value.Alias)
    Assert.Contains(residuals, fun residual ->
        residual.Occurrence = value.Alias
        && residual.Reason = "Callable environment is not the settled nonempty environment at this occurrence and its first formal.")

[<Fact>]
let ``source carrier keeps declared physical formals and distinct actual occurrences`` () =
    let fixture = fixture true
    let first, second = fixture.Graph.Codata.Value.CallableCarriers[fixture.Alias], fixture.Graph.Codata.Value.CallableCarriers[fixture.Other]
    Assert.Equal(fixture.Implementation, first.Implementation)
    Assert.Equal(first.Implementation, second.Implementation)
    Assert.Equal(fixture.Alias, first.Occurrence)
    Assert.Equal(fixture.Other, second.Occurrence)
    Assert.Equal(2, first.Parameters.Length)
    Assert.Equal(fixture.Formal, let _, _, id = first.Parameters.Head in id)

[<Theory>]
[<InlineData("environment-last")>]
[<InlineData("foreign-origin")>]
[<InlineData("body-type")>]
[<InlineData("source-type")>]
[<InlineData("capture-authority")>]
let ``source carrier rejects changed signature and environment participants`` defect =
    let fixture = fixture true
    let implementation = fixture.Graph.Nodes[fixture.Implementation]
    let graph, inputs =
        match defect, implementation.Kind with
        | "environment-last", SemanticKind.Lambda(parameters, body, captures, enclosing, context) ->
            let parameters = List.rev parameters
            let ty = NativeType.TFun(Types.boolType, NativeType.TFun(Types.internalStorageType, Types.boolType))
            let changed = { implementation with Kind = SemanticKind.Lambda(parameters, body, captures, enclosing, context); Type = ty }
            { fixture.Graph with Nodes = fixture.Graph.Nodes.Add(implementation.Id, changed) }, fixture.Inputs
        | "foreign-origin", _ -> fixture.Graph, { fixture.Inputs with Origins = fixture.Inputs.Origins.Add(fixture.Alias, fixture.Implementation) }
        | "body-type", SemanticKind.Lambda(_, body, _, _, _) ->
            let result = fixture.Graph.Nodes[body]
            { fixture.Graph with Nodes = fixture.Graph.Nodes.Add(body, { result with Type = Types.unitType }) }, fixture.Inputs
        | "source-type", _ ->
            let source = fixture.Graph.Nodes[fixture.Alias]
            let changed = { source with Type = NativeType.TFun(Types.boolType, Types.unitType) }
            { fixture.Graph with Nodes = fixture.Graph.Nodes.Add(source.Id, changed) }, fixture.Inputs
        | "capture-authority", _ ->
            let edges = fixture.Graph.Edges |> List.filter (fun edge ->
                match edge.Role with EdgeRole.EnvironmentCapture _ -> false | _ -> true)
            { fixture.Graph with Edges = edges }, fixture.Inputs
        | _ -> failwith "Unknown carrier defect"
    let carriers, residuals = Carriers.settle inputs graph
    Assert.False(carriers.ContainsKey fixture.Alias)
    Assert.Contains(residuals, fun residual -> residual.Occurrence = fixture.Alias)
