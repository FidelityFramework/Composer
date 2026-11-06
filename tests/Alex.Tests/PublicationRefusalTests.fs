module Alex.Tests.PublicationRefusalTests

// The tests of Alex that build their input by hand moved to the Alex repository,
// where a test states a revision from contract values. At Composer commit 896ef98
// those tests also examined the compiler service: a settlement step left no residual,
// and the compiler service refused to publish a fixture after a change. The Alex
// repository holds no compiler service, so those assertions are kept here.
//
// Each finite fixture states its resolved declarations, resident participants and
// physical widths explicitly. A refusal test first requires source preparation and
// publication of that fixture, then changes the relevant premise and requires the
// owning diagnostic. These fixtures do not establish whole-language conformance.
//
// A fixture that the compiler service refuses as built has no test here, because a
// refusal of its changed copy would not show that the change caused it.

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Clef.Compiler.PSGSaturation.SemanticGraph.NodeBuilder
open Alex.Tests.Fixtures
module Carriers = Clef.Compiler.PSGSaturation.SemanticGraph.CallableCarriers
module Flows = Clef.Compiler.PSGSaturation.SemanticGraph.CallableFlows
module Storage = Clef.Compiler.PSGSaturation.SemanticGraph.MutableCallableStorage
module Emission = Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission

// These component fixtures use the 64-bit physical forms their tests inspect.
// Bool/unit and explicitly Fixed64 reals need no invented integer offers, source
// representation declaration, runtime or program storage authority.
let private platform : PlatformContext =
    { PlatformId = "publication-component"; Dimensions = Map.ofList ["Pointer", 64; "Register", 64]
      Representations = Map.empty; EndpointReturns = Map.empty
      PlatformLibraryPath = None; PlatformLoading = None; PlatformDescription = None; PlatformArchitecture = None; PlatformOS = None
      PlatformSourcePaths = Set.empty; Predicates = Map.empty; FreestandingStartup = None
      SubstrateKind = None; RuntimeModel = None; AvailableMemorySpaces = []; DefaultMemorySpace = None
      ClockFrequencyMhz = None; NsPerWeightUnit = None ; ProjectMemoryPolicy = None}

/// The compiler service accepts the graph as built. It publishes the graph, and it
/// prepares the graph again through the steps that Fixtures.refusePublication applies
/// to a changed copy. A refusal of a changed copy is then caused by the change.
let private accepted (graph: SemanticGraph) : SemanticGraph =
    publish graph |> ignore
    match graph |> unpublished |> Clef.Compiler.Nanopass.OrdinaryDemand.normalize |> Emission.prepare with
    | Result.Ok _ -> graph
    | Result.Error failures ->
        failures
        |> List.map (fun failure -> sprintf "%A: %s" failure.Occurrence failure.Reason)
        |> String.concat "\n"
        |> failwithf "The compiler service refuses the fixture as built:\n%s"

/// The fixture of CallableFlowTests.
module private CallableFlow =
    let fixture () =
        let builder = NodeBuilder()
        let callbackType = NativeType.TFun(Types.boolType, Types.boolType)
        let make name =
            let argument = builder.Create(SemanticKind.PatternBinding "argument", Types.boolType, dummyRange)
            let body = builder.Create(SemanticKind.VarRef("argument", Some argument.Id), Types.boolType, dummyRange)
            let code = builder.Create(SemanticKind.Lambda(["argument", Types.boolType, argument.Id], body.Id,
                                                        [], None, LambdaContext.RegularClosure), callbackType, dummyRange)
            let binding = builder.Create(SemanticKind.Binding(name, false, false, None), callbackType, dummyRange, children = [code.Id])
            builder.SetParent(code.Id, binding.Id)
            builder.Create(SemanticKind.VarRef(name, Some binding.Id), callbackType, dummyRange)
        let first, second = make "first", make "second"
        let formal = builder.Create(SemanticKind.PatternBinding "callback", callbackType, dummyRange)
        let alias = builder.Create(SemanticKind.VarRef("callback", Some formal.Id), callbackType, dummyRange)
        let value = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
        let body = builder.Create(SemanticKind.Application(alias.Id, [value.Id]), Types.boolType, dummyRange)
        let ty = NativeType.TFun(callbackType, Types.boolType)
        let higher = builder.Create(SemanticKind.Lambda(["callback", callbackType, formal.Id], body.Id,
                                                      [], None, LambdaContext.RegularClosure), ty, dummyRange)
        let binding = builder.Create(SemanticKind.Binding("higher", false, false, None), ty, dummyRange, children = [higher.Id])
        let apply actual =
            let reference = builder.Create(SemanticKind.VarRef("higher", Some binding.Id), ty, dummyRange)
            builder.Create(SemanticKind.Application(reference.Id, [actual]), Types.boolType, dummyRange)
        let firstCall, secondCall = apply first.Id, apply second.Id
        let opaque = builder.Create(SemanticKind.PatternBinding "opaque", callbackType, dummyRange)
        let unit = builder.Create(SemanticKind.PatternBinding "unit", Types.unitType, dummyRange)
        let spine = builder.Create(SemanticKind.Sequential [firstCall.Id; secondCall.Id], Types.boolType, dummyRange)
        let entryType = NativeType.TFun(Types.unitType, Types.boolType)
        let entry = builder.Create(SemanticKind.Lambda(["unit", Types.unitType, unit.Id], spine.Id,
                                                     [], None, LambdaContext.RegularClosure), entryType, dummyRange)
        let main = builder.Create(SemanticKind.Binding("main", false, false, Some DeclRoot.EntryPoint), entryType, dummyRange, children = [entry.Id])
        builder.SetParent(entry.Id, main.Id)
        let raw, startupErrors = Clef.Compiler.Nanopass.ProgramInitialization.normalize [main.Id] (builder.BuildWithPlatform([main.Id, DeclRoot.EntryPoint], platform))
        Assert.Empty startupErrors
        let raw = Clef.Compiler.Nanopass.OrdinaryDemand.normalize raw
        let carriers, _ = Carriers.settle { Layouts = Map.empty; Origins = Map.empty; Known = Map.empty; Contracts = Map.empty } raw
        let flows, residuals = Flows.settle
                                { Carriers = carriers; Joins = Map.empty; Layouts = Map.empty
                                  SequenceFlows = Map.empty; SequenceFamilies = Map.empty } raw
        Assert.Empty residuals
        let codata = { raw.Codata.Value with CallableCarriers = carriers; CallableFlows = flows }
        settleCallableComponent { raw with Codata = lazy codata }, formal.Id, alias.Id, first.Id, secondCall.Id, opaque.Id

/// The fixture of CallableSymbolTests.
module private CallableSymbol =
    type Callable = { Binding: NodeId; Lambda: NodeId; Argument: NodeId; Reference: NodeId; Call: NodeId }

    /// Resolved component inputs: two separate scopes deliberately use the same
    /// source spelling. This does not reproduce name resolution or curry analysis.
    let unsettledFixture saturated =
        let builder = NodeBuilder()
        let callable () =
            let parameter = builder.Create(SemanticKind.PatternBinding "value", Types.boolType, dummyRange)
            let body = builder.Create(SemanticKind.VarRef("value", Some parameter.Id), Types.boolType, dummyRange)
            let ty = NativeType.TFun(Types.boolType, Types.boolType)
            let fn = builder.Create(SemanticKind.Lambda(["value", Types.boolType, parameter.Id], body.Id,
                                                       [], None, LambdaContext.RegularClosure), ty, dummyRange)
            let binding = builder.Create(SemanticKind.Binding("read", false, false, None), ty, dummyRange, children = [fn.Id])
            builder.SetParent(fn.Id, binding.Id)
            builder.SetParent(parameter.Id, fn.Id)
            builder.SetParent(body.Id, fn.Id)
            let argument = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
            let reference = builder.Create(SemanticKind.VarRef("read", Some binding.Id), ty, dummyRange)
            let call = builder.Create(SemanticKind.Application(reference.Id, [argument.Id]), Types.boolType, dummyRange)
            let scope = builder.Create(SemanticKind.Sequential [binding.Id; call.Id], Types.boolType, dummyRange)
            builder.SetParent(binding.Id, scope.Id)
            builder.SetParent(call.Id, scope.Id)
            builder.SetParent(reference.Id, call.Id)
            builder.SetParent(argument.Id, call.Id)
            { Binding = binding.Id; Lambda = fn.Id; Argument = argument.Id; Reference = reference.Id; Call = call.Id }
        let first, second = callable (), callable ()
        let raw = builder.BuildWithPlatform([], platform)
        let codata =
            if saturated then
                let calls =
                    [first; second]
                    |> List.map (fun fn -> fn.Call, { TargetBindingId = fn.Binding; AllArgNodes = [fn.Argument] })
                    |> Map.ofList
                { Codata.empty with Curry = { Codata.empty.Curry with SaturatedCalls = calls } }
            else Codata.empty
        let carriers, residuals = Clef.Compiler.PSGSaturation.SemanticGraph.CallableCarriers.settle
                                    { Layouts = Map.empty; Origins = Map.empty; Known = Map.empty; Contracts = Map.empty } raw
        Assert.Empty residuals
        { raw with Codata = lazy { codata with CallableCarriers = carriers } }, [first; second]

    let fixture saturated =
        let graph, functions = unsettledFixture saturated
        settleCallableComponent graph, functions

/// The fixtures of CallableOperandTests that are built on the fixture which stays in
/// that file.
module private CallableOperand =
    /// Adapt the carrier-projector participants to a source publication fixture.
    /// A resolved use names a declaration; the closure value remains the distinct
    /// resident environment owner and retains its existing capture provenance.
    let private unsettledFixture captured =
        let carrierFixture = Alex.Tests.CallableOperandTests.fixture captured
        let raw = { carrierFixture.Graph with Platform = Some platform }
        if not captured then
            { carrierFixture with Graph = raw }, carrierFixture.Owner
        else
            let builder = NodeBuilder()
            let declaration =
                builder.Create(SemanticKind.Binding("capturedCode", false, false, None), raw.Nodes[carrierFixture.Owner].Type,
                               dummyRange, children = [carrierFixture.Owner])
            let reference id =
                { raw.Nodes[id] with Kind = SemanticKind.VarRef("capturedCode", Some declaration.Id) }
            let owner = { raw.Nodes[carrierFixture.Owner] with Parent = Some declaration.Id }
            let nodes =
                raw.Nodes.Add(declaration.Id, declaration).Add(owner.Id, owner)
                    .Add(carrierFixture.Alias, reference carrierFixture.Alias).Add(carrierFixture.Other, reference carrierFixture.Other)
            let known = carrierFixture.Inputs.Known[carrierFixture.Owner]
            let inputs =
                { carrierFixture.Inputs with
                    Known = carrierFixture.Inputs.Known.Add(declaration.Id, known)
                    Origins = carrierFixture.Inputs.Origins.Add(declaration.Id, carrierFixture.Owner) }
            let raw = { raw with Nodes = nodes }
            let carriers, residuals = Carriers.settle inputs raw
            Assert.Empty residuals
            let graph =
                { raw with Codata = lazy { raw.Codata.Value with
                                            CallableCarriers = carriers; KnownCallables = inputs.Known
                                            EnvironmentOrigins = inputs.Origins } }
            { carrierFixture with Graph = graph; Inputs = inputs }, declaration.Id

    // Extended components finish construction before any receiving contract is
    // authored. No builder renews a previously prepared component as a shortcut.
    let fixture captured =
        let callableValue, declaration = unsettledFixture captured
        {callableValue with Graph = settleCallableComponent callableValue.Graph}, declaration

    let higherOrder captured returnsCallable =
        let fixture, declaration = unsettledFixture captured
        let builder = NodeBuilder()
        let callableType = fixture.Graph.Nodes[fixture.Owner].Type
        let parameterType = if returnsCallable then Types.boolType else callableType
        let parameter = builder.Create(SemanticKind.PatternBinding "input", parameterType, dummyRange)
        let body =
            if returnsCallable then builder.Create(SemanticKind.VarRef("returned", Some declaration), callableType, dummyRange)
            else
                // This fixture tests transported callable components. Its formal is
                // demanded, because an unused argument is lawfully omitted.
                let callback = builder.Create(SemanticKind.VarRef("input", Some parameter.Id), callableType, dummyRange)
                let actual = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
                builder.Create(SemanticKind.Application(callback.Id, [actual.Id]), Types.boolType, dummyRange)
        let ty = NativeType.TFun(parameterType, body.Type)
        let implementation = builder.Create(SemanticKind.Lambda(["input", parameterType, parameter.Id], body.Id,
                                                                [], None, LambdaContext.RegularClosure), ty, dummyRange)
        let binding = builder.Create(SemanticKind.Binding("higher", false, false, None), ty, dummyRange, children = [implementation.Id])
        let main =
            if returnsCallable then None
            else
                // A formal may inherit an actual's carrier only through complete
                // internal ingress rooted in a real startup activation.
                let callee = builder.Create(SemanticKind.VarRef("higher", Some binding.Id), ty, dummyRange)
                let call = builder.Create(SemanticKind.Application(callee.Id, [fixture.Owner]), body.Type, dummyRange)
                let unit = builder.Create(SemanticKind.PatternBinding "unit", Types.unitType, dummyRange)
                let entryType = NativeType.TFun(Types.unitType, body.Type)
                let entry = builder.Create(SemanticKind.Lambda(["unit", Types.unitType, unit.Id], call.Id,
                                                             [], None, LambdaContext.RegularClosure), entryType, dummyRange)
                let main = builder.Create(SemanticKind.Binding("main", false, false, Some DeclRoot.EntryPoint), entryType,
                                          dummyRange, children = [entry.Id])
                builder.SetParent(entry.Id, main.Id)
                Some main.Id
        let roots = main |> Option.map (fun id -> [id, DeclRoot.EntryPoint]) |> Option.defaultValue []
        let extension = builder.Build roots
        let raw =
            { fixture.Graph with Nodes = extension.Nodes |> Map.fold (fun nodes id node -> Map.add id node nodes) fixture.Graph.Nodes
                                 Edges = fixture.Graph.Edges @ extension.Edges
                                 DeclarationRoots = roots }
        let raw, startupErrors = Clef.Compiler.Nanopass.ProgramInitialization.normalize (Option.toList main) raw
        Assert.Empty startupErrors
        let raw = Clef.Compiler.Nanopass.OrdinaryDemand.normalize raw
        let callable = if returnsCallable then body.Id else parameter.Id
        let inputs =
            if captured then
                { fixture.Inputs with
                    Known = fixture.Inputs.Known.Add(callable, fixture.Inputs.Known[fixture.Owner])
                    Origins = fixture.Inputs.Origins.Add(callable, fixture.Owner) }
            else fixture.Inputs
        let carriers, residuals = Carriers.settle inputs raw
        Assert.Empty residuals
        let graph =
            { raw with Codata = lazy { raw.Codata.Value with
                                          CallableCarriers = carriers; KnownCallables = inputs.Known
                                          EnvironmentLayouts = inputs.Layouts; EnvironmentOrigins = inputs.Origins } }
        settleCallableComponent graph, binding.Id, callable, fixture.Owner

    /// Component fixture for a checker-quantified, representation-neutral measure.
    /// The code and capture layout stay shared. Each alias retains its exact unit.
    let private unsettledMeasuredFixture () =
        let existing, oldDeclaration = unsettledFixture true
        let graph = existing.Graph
        let variable = Clef.Compiler.NativeTypedTree.UnionFind.freshMeasureVar (Some "u")
        let parameter = Clef.Compiler.NativeTypedTree.UnionFind.measureCellOf variable
        let measure = Clef.Compiler.NativeTypedTree.DimensionAlgebra.Dimension.ofVar variable
        let measured dimension = NativeType.TNum(CarrierRef.Carrier Types.floatTyCon, dimension)
        let functionOf dimension = NativeType.TFun(measured dimension, measured dimension)
        let genericType = functionOf measure
        let scheme = NativeType.TForall([parameter], genericType)
        let declarationId = NodeId.fresh()
        let code = graph.Nodes[existing.Implementation]
        let parameters, body =
            match code.Kind with
            | SemanticKind.Lambda(parameters, body, [], _, _) -> parameters, body
            | _ -> failwith "Expected fixture code"
        let name, _, argument = List.last parameters
        let parameters = [List.head parameters; name, measured measure, argument]
        let code =
            { code with Kind = SemanticKind.Lambda(parameters, body, [], None, LambdaContext.RegularClosure)
                        Type = NativeType.TFun(graph.Nodes[existing.Formal].Type, genericType)
                        Metadata = code.Metadata.Add(ClosureMetadata.SourceSignature, MetadataValue.Type genericType)
                                                 .Add(SchemeMetadata.Declaration, MetadataValue.Type scheme)
                                                 .Add(SchemeMetadata.ImplementationDeclaration, MetadataValue.NodeId declarationId) }
        let owner = { graph.Nodes[existing.Owner] with Type = genericType; Parent = Some declarationId }
        let declaration =
            { owner with Id = declarationId; Kind = SemanticKind.Binding("measured", false, false, None)
                         Parent = None; Children = [owner.Id]
                         Metadata = Map.ofList [SchemeMetadata.Declaration, MetadataValue.Type scheme] }
        let alias id unitName =
            let dimension = Clef.Compiler.NativeTypedTree.DimensionAlgebra.Dimension.ofBase { Name = unitName; Module = ["Fixture"] }
            { graph.Nodes[id] with Kind = SemanticKind.VarRef("measured", Some declarationId); Type = functionOf dimension
                                   Metadata = Map.ofList [SchemeMetadata.Definition, MetadataValue.NodeId declarationId
                                                          SchemeMetadata.Declaration, MetadataValue.Type scheme
                                                          SchemeMetadata.argument 0, MetadataValue.Type(NativeType.TMeasure dimension)] }
        let nodes =
            graph.Nodes.Remove(oldDeclaration).Add(code.Id, code).Add(owner.Id, owner).Add(declarationId, declaration)
                .Add(argument, { graph.Nodes[argument] with Type = measured measure })
                .Add(body, { graph.Nodes[body] with Type = measured measure })
                .Add(existing.Alias, alias existing.Alias "m")
                .Add(existing.Other, alias existing.Other "s")
        let inputs =
            { existing.Inputs with Known = existing.Inputs.Known.Remove(oldDeclaration).Add(declarationId, existing.Inputs.Known[owner.Id])
                                   Origins = existing.Inputs.Origins.Remove(oldDeclaration).Add(declarationId, owner.Id) }
        let raw = { graph with Nodes = nodes }
        let carriers, residuals = Carriers.settle inputs raw
        Assert.Empty residuals
        let graph = { raw with Codata = lazy { graph.Codata.Value with CallableCarriers = carriers; KnownCallables = inputs.Known; EnvironmentOrigins = inputs.Origins } }
        graph, declarationId, existing.Alias, existing.Other, code.Id

    let measuredFixture () =
        let graph, declaration, alias, other, implementation = unsettledMeasuredFixture ()
        settleCallableComponent graph, declaration, alias, other, implementation

    let measuredCallFixture () =
        let graph, _, occurrence, _, implementation = unsettledMeasuredFixture ()
        let code = graph.Nodes[implementation]
        let parameters, _ = match code.Kind with SemanticKind.Lambda(parameters, body, _, _, _) -> parameters, body | _ -> failwith "Missing code"
        let valueType = match graph.Nodes[occurrence].Type with NativeType.TFun(input, _) -> input | _ -> failwith "Missing public signature"
        let model = graph.Nodes[occurrence]
        let fresh kind ty children = { model with Id = NodeId.fresh(); Kind = kind; Type = ty; Children = children; Metadata = Map.empty; Parent = None }
        let binding = fresh (SemanticKind.Binding("physical", false, false, None)) code.Type [implementation]
        let callee = fresh (SemanticKind.VarRef("physical", Some binding.Id)) code.Type []
        let environment = fresh (SemanticKind.EnvironmentReference occurrence) (List.head parameters |> fun (_, ty, _) -> ty) [occurrence]
        let argument = fresh (SemanticKind.Literal(NativeLiteral.Float(3.0, NTUKind.NTUfloat(NTUWidth.Fixed 64)))) valueType []
        let call = fresh (SemanticKind.Application(callee.Id, [environment.Id; argument.Id])) valueType [callee.Id; environment.Id; argument.Id]
        let nodes = [binding; callee; environment; argument; call] |> List.fold (fun nodes node -> Map.add node.Id node nodes) graph.Nodes
        let row = { Sources = [occurrence; implementation; environment.Id; argument.Id]; Target = call.Id
                    Class = EdgeClass.Provenance; Role = EdgeRole.EnvironmentInvocation; Ordinal = 0 }
        settleCallableComponent { graph with Nodes = nodes; Edges = row :: graph.Edges }, call.Id, implementation, parameters, row

/// The fixtures of CallableTransportTests.
module private CallableTransport =
    /// Settled component inputs use the source-owned carrier projector. These
    /// fixtures establish passive physical transport, not source lifetime proof.
    let fixture captured =
        let builder = NodeBuilder()
        let ty = NativeType.TFun(Types.boolType, Types.boolType)
        let envTy = Types.internalStorageType
        let formal = builder.Create(SemanticKind.PatternBinding "environment", envTy, dummyRange)
        let argument = builder.Create(SemanticKind.PatternBinding "value", Types.boolType, dummyRange)
        let result = builder.Create(SemanticKind.VarRef("value", Some argument.Id), Types.boolType, dummyRange)
        let parameters = (if captured then ["environment", envTy, formal.Id] else []) @ ["value", Types.boolType, argument.Id]
        let physical = if captured then NativeType.TFun(envTy, ty) else ty
        let implementation = builder.Create(SemanticKind.Lambda(parameters, result.Id, [], None, LambdaContext.RegularClosure), physical, dummyRange)
        let code = builder.Create(SemanticKind.Binding("code", false, false, None), physical, dummyRange, children = [implementation.Id])
        builder.SetParent(implementation.Id, code.Id)
        let capture = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
        let pending = builder.Create(SemanticKind.PatternBinding "closure", ty, dummyRange)
        let environment = builder.Create(SemanticKind.EnvironmentCreate(pending.Id, [capture.Id, capture.Id]), envTy, dummyRange)
        let owner =
            if captured then builder.CompleteNode(pending.Id, SemanticKind.ClosureValue(implementation.Id, environment.Id), [implementation.Id; environment.Id])
            else code
        let alias = builder.Create(SemanticKind.Binding("alias", false, false, None), ty, dummyRange, children = [owner.Id])
        let reference = builder.Create(SemanticKind.VarRef("alias", Some alias.Id), ty, dummyRange)
        let annotation = builder.Create(SemanticKind.TypeAnnotation(reference.Id, ty), ty, dummyRange, children = [reference.Id])
        let named = builder.Create(SemanticKind.VarRef("code", Some code.Id), physical, dummyRange)
        let sequence = builder.Create(SemanticKind.Sequential [alias.Id; named.Id; annotation.Id], ty, dummyRange, children = [alias.Id; named.Id; annotation.Id])
        builder.SetParent(alias.Id, sequence.Id)
        builder.SetParent(named.Id, sequence.Id)
        builder.SetParent(annotation.Id, sequence.Id)
        builder.SetParent(reference.Id, annotation.Id)
        let ids = [owner.Id; alias.Id; reference.Id; annotation.Id; sequence.Id]
        let slot: ContinuationSlot =
            { Source = capture.Id; ValueType = Types.boolType; Holds = CaptureSlotKind.Scalar SettledSlot.Bool; IsCapture = true
              Field = { Name = "capture"; Slot = SettledSlot.Bool; Offset = Some 0; Size = Some 1; Align = Some 1 } }
        let layout: EnvironmentLayout =
            { Owner = owner.Id; Implementation = implementation.Id; Formal = formal.Id; Slots = [slot]; Bytes = 1; Alignment = 1; Obligations = [] }
        let inputs: Carriers.Inputs =
            { Layouts = if captured then Map.ofList [owner.Id, layout] else Map.empty
              Origins = if captured then (formal.Id :: ids) |> List.map (fun id -> id, owner.Id) |> Map.ofList else Map.empty
              Known = if captured then ids |> List.map (fun id -> id, { Implementation = implementation.Id; EnvironmentOwner = owner.Id }) |> Map.ofList else Map.empty
              Contracts = Map.empty }
        let raw = builder.BuildWithPlatform([], platform)
        let edges =
            if captured then
                [{ Class = EdgeClass.Provenance; Role = EdgeRole.EnvironmentFormal; Sources = [owner.Id; implementation.Id]; Target = formal.Id; Ordinal = 0 }
                 { Class = EdgeClass.Provenance; Role = EdgeRole.EnvironmentCapture false; Sources = [owner.Id; capture.Id; capture.Id]; Target = environment.Id; Ordinal = 0 }]
            else []
        let raw = { raw with Edges = raw.Edges @ edges }
        let carriers, residuals = Carriers.settle inputs raw
        Assert.Empty residuals
        let graph =
            { raw with Codata = lazy { raw.Codata.Value with
                                        CallableCarriers = carriers
                                        EnvironmentLayouts = inputs.Layouts
                                        EnvironmentOrigins = inputs.Origins
                                        KnownCallables = inputs.Known } }
        settleCallableComponent graph, owner.Id, alias.Id, reference.Id, annotation.Id, sequence.Id, named.Id

    /// A named callee under the given number of type annotations, applied once.
    let namedCallee depth =
        let builder = NodeBuilder()
        let signature = NativeType.TFun(Types.boolType, Types.boolType)
        let parameter = builder.Create(SemanticKind.PatternBinding "value", Types.boolType, dummyRange)
        let result = builder.Create(SemanticKind.VarRef("value", Some parameter.Id), Types.boolType, dummyRange)
        let implementation = builder.Create(
            SemanticKind.Lambda(["value", Types.boolType, parameter.Id], result.Id, [], None, LambdaContext.RegularClosure),
            signature, dummyRange, children = [parameter.Id; result.Id])
        let declaration = builder.Create(SemanticKind.Binding("identity", false, false, None), signature, dummyRange, children = [implementation.Id])
        builder.SetParent(implementation.Id, declaration.Id)
        builder.SetParent(parameter.Id, implementation.Id)
        builder.SetParent(result.Id, implementation.Id)
        let reference = builder.Create(SemanticKind.VarRef("identity", Some declaration.Id), signature, dummyRange)
        let annotations =
            [1 .. depth] |> List.scan (fun inner _ ->
                let annotation = builder.Create(SemanticKind.TypeAnnotation(inner, signature), signature, dummyRange, children = [inner])
                builder.SetParent(inner, annotation.Id)
                annotation.Id) reference.Id |> List.tail
        let callee = annotations |> List.tryLast |> Option.defaultValue reference.Id
        let argument = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
        let application = builder.Create(SemanticKind.Application(callee, [argument.Id]), Types.boolType, dummyRange, children = [callee; argument.Id])
        builder.SetParent(callee, application.Id)
        builder.SetParent(argument.Id, application.Id)
        let root = builder.Create(SemanticKind.Sequential [declaration.Id; application.Id], Types.boolType, dummyRange, children = [declaration.Id; application.Id])
        builder.SetParent(declaration.Id, root.Id)
        builder.SetParent(application.Id, root.Id)
        let raw = builder.BuildWithPlatform([], platform)
        let carriers, residuals = Carriers.settle { Layouts = Map.empty; Origins = Map.empty; Known = Map.empty; Contracts = Map.empty } raw
        Assert.Empty residuals
        let graph = { raw with Codata = lazy { raw.Codata.Value with CallableCarriers = carriers } } |> settleCallableComponent
        graph

/// The fixture of MutableClosureTests.
module private MutableClosure =
    let fixture () =
        let builder = NodeBuilder()
        let functionType = NativeType.TFun(Types.unitType, Types.boolType)
        let named name value =
            let parameter = builder.Create(SemanticKind.PatternBinding "_", Types.unitType, dummyRange)
            let body = builder.Create(SemanticKind.Literal(NativeLiteral.Bool value), Types.boolType, dummyRange)
            let code = builder.Create(SemanticKind.Lambda(["_", Types.unitType, parameter.Id], body.Id, [], None,
                                                        LambdaContext.RegularClosure), functionType, dummyRange)
            let declaration = builder.Create(SemanticKind.Binding(name, false, false, None), functionType,
                                             dummyRange, children = [code.Id])
            let reference = builder.Create(SemanticKind.VarRef(name, Some declaration.Id), functionType, dummyRange)
            declaration, reference
        let firstCode, initial = named "initial_code" false
        let secondCode, replacement = named "replacement_code" true
        let cell = builder.Create(SemanticKind.Binding("selectedThunk", true, false, None), functionType,
                                  dummyRange, children = [initial.Id])
        let firstRead = builder.Create(SemanticKind.VarRef("selectedThunk", Some cell.Id), functionType, dummyRange)
        let snapshot = builder.Create(SemanticKind.Binding("snapshot", false, false, None), functionType,
                                      dummyRange, children = [firstRead.Id])
        let target = builder.Create(SemanticKind.VarRef("selectedThunk", Some cell.Id), functionType, dummyRange)
        let assignment = builder.Create(SemanticKind.Set(target.Id, replacement.Id), Types.unitType, dummyRange)
        let latestRead = builder.Create(SemanticKind.VarRef("selectedThunk", Some cell.Id), functionType, dummyRange)
        let snapshotRead = builder.Create(SemanticKind.VarRef("snapshot", Some snapshot.Id), functionType, dummyRange)
        let immutableFunction = builder.Create(SemanticKind.Binding("unchanged", false, false, None), functionType,
                                               dummyRange, children = [initial.Id])
        let root = builder.Create(SemanticKind.Sequential
                                    [firstCode.Id; secondCode.Id; cell.Id; snapshot.Id; assignment.Id
                                     latestRead.Id; snapshotRead.Id; immutableFunction.Id], functionType, dummyRange)
        let raw = builder.BuildWithPlatform([], platform)
        let carriers, residuals = Carriers.settle { Layouts = Map.empty; Origins = Map.empty; Known = Map.empty; Contracts = Map.empty } raw
        Assert.Empty residuals
        let storage = Storage.settle Carriers.sourceType Carriers.valueShape Clef.Compiler.PSGSaturation.SemanticGraph.RangeAnalysis.selectedConvention carriers Map.empty raw
        Assert.Empty storage.Residuals
        let codata =
            { raw.Codata.Value with
                CallableCarriers = carriers
                CallableJoins = storage.Joins
                MutableCallableStorage = storage.Storage
                Escapes = Map.ofList [cell.Id, EscapeKind.StackScoped] }
        let graph = { raw with Codata = lazy codata } |> settleCallableComponent
        graph, assignment.Id, target.Id, initial.Id

/// The fixture of LambdaOccurrenceTests for a definition that a dependency reaches first.
module private LambdaOccurrence =
    let dependencyChain (structuralOccurrence: bool) =
        let builder = NodeBuilder()
        let functionType = NativeType.TFun(Types.boolType, Types.boolType)
        let makeFunction name (dependencies: SemanticNode list) =
            let formal = builder.Create(SemanticKind.PatternBinding "value", Types.boolType, dummyRange)
            let read = builder.Create(SemanticKind.VarRef("value", Some formal.Id), Types.boolType, dummyRange)
            let calls = dependencies |> List.map (fun dependency ->
                let reference = builder.Create(SemanticKind.VarRef("dependency", Some dependency.Id), functionType, dummyRange)
                let call = builder.Create(SemanticKind.Application(reference.Id, [read.Id]), Types.boolType, dummyRange)
                builder.SetParent(reference.Id, call.Id)
                call.Id)
            let body = builder.Create(SemanticKind.Sequential (calls @ [read.Id]), Types.boolType, dummyRange)
            let fn = builder.Create(SemanticKind.Lambda(["value", Types.boolType, formal.Id], body.Id,
                                                       [], None, LambdaContext.RegularClosure), functionType, dummyRange)
            let binding = builder.Create(SemanticKind.Binding(name, false, false, None), functionType,
                                         dummyRange, children = [fn.Id])
            for child, parent in [formal.Id, fn.Id; body.Id, fn.Id; fn.Id, binding.Id; read.Id, body.Id] do
                builder.SetParent(child, parent)
            for call in calls do builder.SetParent(call, body.Id)
            binding, fn
        let dependency, dependencyLambda = makeFunction "dependency" []
        let middle, _ = makeFunction "middle" [dependency]
        let caller, callerLambda = makeFunction "caller" [middle; dependency]
        let raw = builder.BuildWithPlatform([], platform)
        let graph =
            if structuralOccurrence then
                let bodyId =
                    match callerLambda.Kind with
                    | SemanticKind.Lambda (_, body, _, _, _) -> body
                    | _ -> failwith "Fixture caller is not a lambda"
                let body = raw.Nodes[bodyId]
                let children = body.Children.Head :: dependencyLambda.Id :: body.Children.Tail
                // Materialized ClosureValue nodes and the implementation's named
                // binding both structurally reference the same code Lambda. Its
                // canonical parent still identifies the one code declaration.
                let updated = { body with Kind = SemanticKind.Sequential children; Children = children }
                { raw with Nodes = Map.add bodyId updated raw.Nodes }
            else raw
        let inputs: Clef.Compiler.PSGSaturation.SemanticGraph.CallableCarriers.Inputs =
            { Layouts = Map.empty; Origins = Map.empty; Known = Map.empty; Contracts = Map.empty }
        let carriers, residuals = Clef.Compiler.PSGSaturation.SemanticGraph.CallableCarriers.settle inputs graph
        Assert.Empty residuals
        let graph = { graph with Codata = lazy { graph.Codata.Value with CallableCarriers = carriers } } |> settleCallableComponent
        graph

// The compiler service steps of CallableFlowTests.

[<Fact>]
let ``the compiler service settles the callable flow fixture with no startup error and no residual`` () =
    // The fixture requires that program initialization reports no error and that the
    // settlement of callable flows leaves no residual.
    let graph, _, _, _, _, _ = CallableFlow.fixture ()
    publish graph |> ignore

[<Fact>]
let ``the compiler service refuses to publish a call whose actual became an opaque formal`` () =
    let graph, _, _, _, call, opaque = CallableFlow.fixture ()
    let graph = accepted graph
    let node = graph.Nodes[call]
    let callee = match node.Kind with SemanticKind.Application(callee, _) -> callee | _ -> failwith "Missing fixture call"
    let changed = { node with Kind = SemanticKind.Application(callee, [opaque]); Children = [callee; opaque] }
    { graph with Nodes = graph.Nodes.Add(call, changed) } |> refusePublication "Callable" |> ignore

// The compiler service steps of CallableSymbolTests.

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``the compiler service settles the carriers of two callables of one local name with no residual`` saturated =
    // The fixture requires that the settlement of callable carriers leaves no residual.
    let graph, _ = CallableSymbol.fixture saturated
    publish graph |> ignore

[<Fact>]
let ``the compiler service prepares a callable under a module, as an external and with a native address plan`` () =
    // Scope is part of the component's initial source, before its receiving
    // convention is settled. Only the address-plan edit below has held facts.
    let graph, functions = CallableSymbol.unsettledFixture false
    let fn = functions.Head
    let builder = NodeBuilder()
    let moduleNode = builder.Create(SemanticKind.ModuleDef("Library", [fn.Binding]), Types.unitType, dummyRange)
    let binding = graph.Nodes[fn.Binding]
    let moduleGraph = { graph with Nodes = graph.Nodes.Add(moduleNode.Id, moduleNode).Add(fn.Binding, { binding with Parent = Some moduleNode.Id }) } |> settleCallableComponent
    publish moduleGraph |> ignore
    let externalGraph = { graph with Nodes = graph.Nodes.Add(fn.Binding, { binding with Parent = None }) } |> settleCallableComponent
    publish externalGraph |> ignore
    let addresses = Map.ofList [fn.Call, FunctionPointerPlan.Address("Library.read", fn.Lambda)]
    let addressGraph = { moduleGraph with Codata = lazy { moduleGraph.Codata.Value with FunctionPointers = addresses } } |> prepareSource
    Assert.Same(moduleGraph.Codata.Value.CallableContracts, addressGraph.Codata.Value.CallableContracts)
    publish addressGraph |> ignore

// The compiler service steps of CallableOperandTests.

[<Theory>]
[<InlineData(false, false)>]
[<InlineData(false, true)>]
[<InlineData(true, true)>]
let ``the compiler service settles a higher order callable fixture with no startup error and no residual`` captured returnsCallable =
    // The fixture requires that program initialization reports no error and that the
    // settlement of callable carriers leaves no residual.
    let graph, _, _, _ = CallableOperand.higherOrder captured returnsCallable
    publish graph |> ignore

[<Fact>]
let ``the compiler service settles a measure quantified callable fixture with no residual`` () =
    // The fixture requires that the settlement of callable carriers leaves no residual.
    let graph, _, _, _, _ = CallableOperand.measuredFixture ()
    publish graph |> ignore

[<Theory>]
[<InlineData(false, false)>]
[<InlineData(false, true)>]
[<InlineData(true, true)>]
let ``the compiler service refuses to publish a higher order callable whose carrier was removed`` captured returnsCallable =
    let graph, _, callable, _ = CallableOperand.higherOrder captured returnsCallable
    let graph = accepted graph
    { graph with Codata = lazy { graph.Codata.Value with CallableCarriers = graph.Codata.Value.CallableCarriers.Remove callable } }
    |> refusePublication "Callable carrier" |> ignore

[<Fact>]
let ``the compiler service refuses to publish a carrier that names another implementation of equal shape`` () =
    let fixture, _ = CallableOperand.fixture false
    accepted fixture.Graph |> ignore
    let builder = NodeBuilder()
    let original = fixture.Graph.Nodes[fixture.Implementation]
    let replacement = builder.Create(original.Kind, original.Type, dummyRange)
    let raw = builder.Build []
    let alien = { fixture.Graph.Codata.Value.CallableCarriers[fixture.Other] with Implementation = replacement.Id }
    { fixture.Graph with
        Nodes = fixture.Graph.Nodes.Add(replacement.Id, raw.Nodes[replacement.Id])
        Codata = lazy { fixture.Graph.Codata.Value with CallableCarriers = fixture.Graph.Codata.Value.CallableCarriers.Add(fixture.Other, alien) } }
    |> refusePublication "Callable carrier" |> ignore

[<Fact>]
let ``the compiler service refuses to publish a callable carrier that refers to itself`` () =
    let graph, binding, input, _ = CallableOperand.higherOrder false false
    let graph = accepted graph
    let source = graph.Codata.Value.CallableCarriers[binding]
    let cyclic = { source with Occurrence = input; SourceType = graph.Nodes[input].Type }
    { graph with Codata = lazy { graph.Codata.Value with CallableCarriers = graph.Codata.Value.CallableCarriers.Add(input, cyclic) } }
    |> refusePublication "Callable carrier" |> ignore

[<Fact>]
let ``the compiler service refuses to publish measured code whose scheme declaration was removed`` () =
    let graph, _, _, _, implementation = CallableOperand.measuredFixture ()
    let graph = accepted graph
    let changedCode = { graph.Nodes[implementation] with Metadata = graph.Nodes[implementation].Metadata.Remove SchemeMetadata.Declaration }
    { graph with Nodes = graph.Nodes.Add(implementation, changedCode) } |> refusePublication "Callable" |> ignore

[<Theory>]
[<InlineData("missing source call")>]
[<InlineData("wrong source callable")>]
[<InlineData("changed argument dimension")>]
let ``the compiler service refuses to publish a measured call whose instance correspondence was broken`` change =
    let graph, _, implementation, _, row = CallableOperand.measuredCallFixture ()
    let graph = accepted graph
    let graph =
        match change with
        | "missing source call" -> { graph with Edges = List.tail graph.Edges }
        | "wrong source callable" -> { graph with Edges = { row with Sources = implementation :: List.tail row.Sources } :: List.tail graph.Edges }
        | "changed argument dimension" ->
            let argument = graph.Nodes[List.last row.Sources]
            { graph with Nodes = graph.Nodes.Add(argument.Id, { argument with Type = Types.floatType }) }
        | _ -> failwith "Unknown mutation"
    refusePublication "Callable" graph |> ignore

// The compiler service steps of CallableTransportTests.

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``the compiler service settles the callable transport fixture with no residual`` captured =
    // The fixture requires that the settlement of callable carriers leaves no residual.
    let graph, _, _, _, _, _, _ = CallableTransport.fixture captured
    publish graph |> ignore

[<Theory>]
[<InlineData(0)>]
[<InlineData(1)>]
[<InlineData(2)>]
let ``the compiler service settles a named callee under type annotations with no residual`` (depth: int) =
    // The fixture requires that the settlement of callable carriers leaves no residual.
    CallableTransport.namedCallee depth |> publish |> ignore

[<Fact>]
let ``the compiler service refuses to publish a callable alias whose carrier was removed`` () =
    let graph, _, alias, _, _, _, _ = CallableTransport.fixture true
    let graph = accepted graph
    { graph with Codata = lazy { graph.Codata.Value with CallableCarriers = graph.Codata.Value.CallableCarriers.Remove alias } }
    |> refusePublication "Callable carrier" |> ignore

// The compiler service steps of MutableClosureTests.

[<Fact>]
let ``the compiler service settles mutable callable storage with no residual`` () =
    // The fixture requires that the settlement of callable carriers and the settlement
    // of mutable callable storage leave no residual.
    let graph, _, _, _ = MutableClosure.fixture ()
    publish graph |> ignore

[<Fact>]
let ``the compiler service refuses to publish a mutable callable whose write was changed`` () =
    let graph, assignment, target, initial = MutableClosure.fixture ()
    let graph = accepted graph
    let changed = { graph.Nodes[assignment] with Kind = SemanticKind.Set(target, initial) }
    { graph with Nodes = graph.Nodes.Add(assignment, changed) }
    |> refusePublication "Mutable callable storage" |> ignore

// The compiler service steps of LambdaOccurrenceTests.

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``the compiler service settles the carriers of a dependency chain with no residual`` (structuralOccurrence: bool) =
    // The fixture requires that the settlement of callable carriers leaves no residual.
    LambdaOccurrence.dependencyChain structuralOccurrence |> publish |> ignore

// The compiler service steps of TraversalOccurrenceTests.

[<Fact>]
let ``the compiler service reads a copied projection and refuses to publish an invalidated one`` () =
    let builder = NodeBuilder()
    builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange) |> ignore
    let original = builder.BuildWithPlatform([], platform) |> settleDataComponent |> accepted
    let copied = { original with Nodes = original.Nodes }
    Assert.True(Result.isOk(Emission.tryRead copied))
    let graph = unpublished copied
    Assert.False(obj.ReferenceEquals(original, graph))
    Assert.Contains("Source emission admission: The current graph has no complete source witness projection.", publicationRefusal graph)

[<Fact>]
let ``source republication preserves exact callable support and refuses retired numeric premises`` () =
    // Baker Saturation Architecture §3: the owner of changed support must renew
    // its dependent facts. Preparing a witness cannot replay that owner or mint
    // a replacement receiving convention after numeric evidence was retired.
    let source = """module PreparedSource
let compare (left: unit) (right: unit) = left = right
[<EntryPoint>]
let main _ = if compare () () then 0 else 1
"""
    let graph = checkScalarProgram source "prepared-source.clef"
    let contracts = graph.Codata.Value.CallableContracts
    Assert.NotEmpty contracts
    let ownerIds (graph: SemanticGraph) =
        graph.Edges |> List.choose (fun edge ->
            match edge.Role with EdgeRole.NumericDomain _ -> Some edge.Target | _ -> None)
    let prepared = prepareSource graph
    Assert.Equal<Map<NodeId, CallableContract>>(contracts, prepared.Codata.Value.CallableContracts)
    Assert.Equal<NodeId list>(ownerIds graph, ownerIds prepared)
    publish prepared |> ignore

    let retired = graph |> unpublished |> Clef.Compiler.Nanopass.NumericSettlement.normalize
    Assert.NotEqual<NodeId list>(ownerIds graph, ownerIds retired)
    Assert.Equal<Map<NodeId, CallableContract>>(contracts, retired.Codata.Value.CallableContracts)
    let heldSupport =
        contracts.Values |> Seq.collect (fun contract -> contract.Participants)
        |> Seq.filter (fun participant -> participant.Role = ParticipantRole.Source)
        |> Seq.map _.Node |> Set.ofSeq
    Assert.Contains(heldSupport, fun node -> not (retired.Nodes.ContainsKey node))
    let refusal = Assert.Throws<System.Exception>(fun () -> prepareSource retired |> ignore)
    Assert.Contains("Callable contract:", refusal.Message)
    Assert.Contains("owning recipe must settle the convention", refusal.Message)
    // Initial data fixtures also cannot silently repair a held callable graph.
    let wrongOwner = Assert.Throws<System.Exception>(fun () -> settleDataComponent retired |> ignore)
    Assert.Contains("cannot renew callable owners", wrongOwner.Message)

[<Fact>]
let ``initial callable settlement refuses held receiving contracts without changing their source`` () =
    // Baker Saturation Architecture §3 assigns renewal to the owning fold. An
    // initial component helper cannot replay numeric ownership on held facts.
    let graph, _ = CallableSymbol.fixture false
    let nodes, edges, facts = graph.Nodes, graph.Edges, graph.Codata.Value
    Assert.NotEmpty facts.CallableContracts
    let admitted = publish graph
    let refusal = Assert.Throws<System.Exception>(fun () -> settleCallableComponent graph |> ignore)
    Assert.Equal("The callable component fixture cannot replay numeric settlement for held receiving contracts.", refusal.Message)
    Assert.Same(nodes, graph.Nodes)
    Assert.Same(edges, graph.Edges)
    Assert.Same(facts, graph.Codata.Value)
    Assert.True(Result.isOk(Emission.tryRead graph))
    let stillAdmitted = publish graph
    Assert.Equal<Map<Fidelity.PSG.NodeId, Fidelity.PSG.CallableContract>>(
        admitted.Emission.Callable.Contracts, stillAdmitted.Emission.Callable.Contracts)

// The compiler service steps of RequirementTests.

[<Theory>]
[<InlineData("missing-evidence")>]
[<InlineData("wrong-order")>]
[<InlineData("wrong-condition")>]
let ``the compiler service refuses to publish a requirement whose evidence was changed`` defect =
    let graph, _, frontier, site, _ = Alex.Tests.RequirementTests.fixture ()
    let graph = accepted graph
    let changed =
        match defect with
        | "missing-evidence" -> { graph with Edges = graph.Edges |> List.filter (fun edge -> edge.Role <> EdgeRole.MatchRequirement) }
        | "wrong-order" ->
            let node = graph.Nodes[frontier]
            { graph with Nodes = graph.Nodes.Add(frontier, { node with Children = List.rev node.Children }) }
        | "wrong-condition" ->
            let edges =
                graph.Edges |> List.map (fun edge ->
                    if edge.Role = EdgeRole.MatchRequirement then { edge with Sources = [site; site; List.last edge.Sources] } else edge)
            { graph with Edges = edges }
        | other -> failwithf "Unknown requirement defect %s" other
    changed |> refusePublication "Requirement" |> ignore
