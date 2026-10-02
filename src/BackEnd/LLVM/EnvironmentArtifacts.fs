/// Clerical correspondence for closed, scalar-copy program environments.
/// Source residence, identities, placement and phases are published by Baker.
/// This module checks their realization; it does not discover a replacement plan.
module BackEnd.LLVM.EnvironmentArtifacts

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline
module Names = Alex.Traversal.Values
module Catalog = Core.WitnessArtifacts

let private require condition reason = if not condition then invalidOp ("Environment artifact correspondence: " + reason)
let private only reason = function [value] -> value | _ -> invalidOp ("Environment artifact correspondence: " + reason)
let private need reason = Option.defaultWith (fun () -> invalidOp ("Environment artifact correspondence: " + reason))

type Object = {
    Allocation: NodeId; Binding: NodeId; Initializer: NodeId; Ordinal: int
    Symbol: string; Entry: ProgramStorageEntry; Call: NodeId
    Constructor: NodeId; Factory: NodeId; Destination: NodeId
    Reservation: ObligationInfo
}

type OrderedRead = { Binding: NodeId; Use: NodeId; Phase: int; Function: string; Position: int }
type Call = { Site: NodeId; Function: string; Position: int; Callee: string; Object: string; Extent: int; Scalar: int64; Bits: int }
type Plan = private {
    Layout: EnvironmentLayout
    Objects: Object list
    Memory: MemRefOp list
    Claims: Map<string, ObligationInfo>
    Factory: string
    Implementation: string
    Startup: string
    Entry: string
    Calls: Call list
    Reads: OrderedRead list
    ScalarBits: int
    FactoryPointer: int
    FactoryScalar: int
    ImplementationPointer: int
}

let memory plan = plan.Memory
let objects plan = plan.Objects
let claims plan = plan.Claims
let layout plan = plan.Layout
let orderedReads plan = plan.Reads
let calls plan = plan.Calls

/// Absence of writable source objects does not admit stack/cell environments.
/// Their operations remain outside the enclosing artifact inventory.
let prepare (input: BackEndInput) : Plan option =
    if input.WritableStorage.IsEmpty then None else
    let graph = Alex.Correspondence.graph input.Catalog.Value.Scope
    let publication = graph.Emission
    let startup = publication.Storage.Startup |> need "Writable environment lacks its settled startup."
    require (publication.Storage.ProgramStorage.Unresolved.IsEmpty) "Writable source inventory is unresolved."
    let layout = graph.Codata.EnvironmentLayouts.Values |> Seq.toList |> only "Only one closed scalar environment schema is currently admitted."
    let slot = layout.Slots |> only "Only one copied scalar field is currently admitted; retained references and larger schemas require their own correspondence."
    let scalarType =
        match slot.Holds, slot.Field.Slot with
        | CaptureSlotKind.Scalar((SettledSlot.Integer _ | SettledSlot.Bool) as settled), actual when settled = actual ->
            SettledScalar.tryType settled |> need "The settled scalar field has no admitted physical vocabulary."
        | _ -> invalidOp "Environment artifact correspondence: Only copied integer/Boolean fields are admitted; captured views, pointers, cells and deferred identities require separate lifetime evidence."
    let bits =
        match scalarType with
        | TInt(IntWidth bits) when bits > 0 && bits <= 64 -> bits
        | _ -> invalidOp "Environment artifact correspondence: The settled scalar field exceeds the bounded integer/Boolean observer."
    require (slot.IsCapture && slot.Field.Offset = Some 0 && slot.Field.Size = Some layout.Bytes &&
             slot.Field.Align = Some layout.Alignment && layout.Bytes = (bits + 7) / 8)
        "The copied scalar field does not exactly occupy its source-owned allocation."
    let envType = TMemRefStatic(layout.Bytes, TInt(IntWidth 8))
    let fieldType = TMemRefStatic(1, scalarType)
    let nodes = graph.Nodes
    let info id =
        match graph.CurrentClaims.TryFind id with
        | Some info when List.contains info graph.Obligations -> info
        | _ -> invalidOp "Environment artifact correspondence: Required current claim is absent."
    let constraintSources id expected =
        require (graph.ObligationSources.TryFind id = Some [expected]) "Proof citizen has missing, duplicated or stale constraints."
    let proofClaims = ResizeArray<ObligationInfo>()
    let layoutProof = layout.Obligations |> only "Environment requires one exact layout proof."
    let layoutInfo = info layoutProof
    require (layoutInfo.Body = ObligationBody.ContinuationLayout([(0, layout.Bytes, layout.Alignment)], layout.Bytes, layout.Alignment))
        "Layout proof differs from the exact copied field."
    let layoutSources = graph.ObligationSources.TryFind layoutProof |> need "Layout proof has no constraints." |> only "Layout proof has duplicate constraints."
    require ([layout.Owner; slot.Source; layout.Implementation; layout.Formal] |> List.forall (fun id -> List.contains id layoutSources))
        "Layout proof omits an environment participant."
    proofClaims.Add layoutInfo
    let rows role group (participants: Participant list) = participants |> List.filter (fun p -> p.Role = role && p.Group = group)
    let one role group participants = rows role group participants |> only (sprintf "Missing or duplicate %A participant." role) |> _.Node
    let definitions = input.Catalog.Value.Units |> List.collect _.Definitions |> List.choose (fun row ->
        match row.Operation with
        | MLIROp.FuncOp(FuncDef(symbol, parameters, results, body, _)) -> Some(symbol, row.Occurrence.Focus.Id, parameters, results, body)
        | _ -> None)
    let definition symbol = definitions |> List.filter (fun (name, _, _, _, _) -> name = symbol) |> only ("Missing or duplicate definition " + symbol)
    let symbol id = Alex.CodeGeneration.CallableSymbols.tryBinding graph id |> need "Source callable lacks its published symbol."
    let implementationSymbol = symbol layout.Implementation
    let _, implementationOwner, implementationParameters, _, implementationBody = definition implementationSymbol
    let formal owner id =
        publication.Callable.Arguments.TryFind owner |> Option.bind (Map.tryFind id)
        |> need "Source formal lacks physical components." |> only "Unsupported multi-component source formal."
    let environmentFormal = formal implementationOwner layout.Formal
    require (environmentFormal = 0 && (implementationParameters |> List.tryHead |> Option.exists (fun (_, ty) -> ty = envType)))
        "Implementation environment is not its exact leading formal."
    let reservations = publication.Storage.EnvironmentReservations
    let objects = input.WritableStorage |> List.map (fun (name, entry) ->
        let allocation = match entry.Identity with ProgramStorageIdentity.Allocation id -> id | _ -> invalidOp "Environment artifact correspondence: Binding-slot storage requires a separate correspondence."
        require (publication.Storage.ProgramStorage.Entries.TryFind entry.Identity = Some entry && entry.Shape = ProgramStorageShape.Bytes)
            "Writable object lost its exact source inventory entry."
        require (entry.Space.Kind = BAREWire.Platform.MemoryKind.Data)
            "Only file-backed data residence is currently admitted; other writable regions require separate artifact accounting."
        require (entry.Bytes = layout.Bytes && entry.Alignment = layout.Alignment &&
                 graph.Codata.Escapes.TryFind allocation = Some EscapeKind.StaticLifetime)
            "Allocation lacks its exact extent, alignment and no-release program residence."
        require (name = Alex.Patterns.MemoryPatterns.staticValueName allocation) "Writable symbol no longer names its source allocation."
        require (match nodes[allocation].Kind with SemanticKind.EnvironmentAllocate owner -> owner = layout.Owner | _ -> false)
            "Only explicit program environment allocations are admitted."
        let residence = publication.Storage.EnvironmentResidences.TryFind allocation |> need "Allocation lacks its current admitted residence account."
        let reservationAccount = reservations.TryFind residence.ReservationClaim |> need "Allocation lacks its exact current reservation account."
        let participants = reservationAccount.Participants
        require (residence.Allocation = allocation && reservationAccount.Claim = residence.ReservationClaim &&
                 reservationAccount.Allocation = allocation && reservationAccount.Binding = residence.Binding &&
                 residence.Owner = layout.Owner && residence.Implementation = layout.Implementation && residence.Formal = layout.Formal &&
                 residence.LayoutClaims = layout.Obligations)
            "Residence and reservation accounts disagree with the current allocation and layout."
        constraintSources reservationAccount.Claim (List.map (fun (participant: Participant) -> participant.Node) participants)
        let binding = one ParticipantRole.EnvironmentBinding allocation participants
        let initializer = one ParticipantRole.EnvironmentInitializer allocation participants
        require (binding = reservationAccount.Binding && initializer = reservationAccount.Initializer)
            "Reservation binding or initializer differs from its current participant account."
        require (one ParticipantRole.EnvironmentOwner allocation participants = layout.Owner &&
                 one ParticipantRole.EnvironmentImplementation allocation participants = layout.Implementation &&
                 one ParticipantRole.EnvironmentFormal allocation participants = layout.Formal &&
                 one ParticipantRole.EnvironmentLayoutProof allocation participants = layoutProof &&
                 one ParticipantRole.EnvironmentSpace allocation participants = entry.SpaceNode)
            "Reservation role identities disagree with the source allocation."
        require (not (rows ParticipantRole.EnvironmentAuthorityInput allocation participants).IsEmpty &&
                 not (rows ParticipantRole.EnvironmentDeclarationInput allocation participants).IsEmpty)
            "Reservation omits source ownership or space declaration premises."
        let constructor = one ParticipantRole.EnvironmentConstructor allocation participants
        require (List.contains constructor layoutSources) "Layout proof omits the constructor."
        let callParticipant = participants |> List.filter (fun p -> p.Role = ParticipantRole.EnvironmentCall) |> only "Allocation requires one exact factory call."
        let call = callParticipant.Node
        require (callParticipant.Group = call) "Factory call group is stale."
        let factory = one ParticipantRole.EnvironmentFactory call participants
        let destination = one ParticipantRole.EnvironmentDestination call participants
        let resultFormal = one ParticipantRole.EnvironmentFormal call participants
        require (one ParticipantRole.EnvironmentConstructor call participants = constructor &&
                 one ParticipantRole.EnvironmentAllocation call participants = allocation &&
                 graph.Codata.EnvironmentDestinations.TryFind constructor = Some resultFormal)
            "Factory destination no longer owns this allocation."
        let resultAccount = publication.Storage.EnvironmentFactoryResults.TryFind call |> need "Factory call lacks its current result account."
        require (resultAccount.Call = call && resultAccount.Ordinal = callParticipant.Ordinal &&
                 resultAccount.Factory = factory && resultAccount.Constructor = constructor && resultAccount.Formal = resultFormal &&
                 resultAccount.Allocation = allocation && resultAccount.Destination = destination)
            "Factory call has no exact source result correspondence."
        let instance = publication.Callable.ProgramInstances.TryFind binding |> need "Binding has no source-owned program instance."
        require (instance.Allocation = Some allocation && instance.Carrier.Implementation = layout.Implementation && instance.Participants.Contains allocation)
            "Binding instance differs from its owned allocation."
        let initialization = startup.Initializers |> List.filter (fun row -> row.Binding = binding && row.Initializer = initializer) |> only "Allocation has no exact startup initializer."
        let reservation = info reservationAccount.Claim
        require (reservation.Body = ObligationBody.EnvironmentStorageReservation(Some entry.Bytes, Some entry.Alignment, Some entry.Space.Capacity, Some entry.Space.Alignment, Some entry.Space.Granularity))
            "Reservation formula differs from actual source object and space."
        proofClaims.Add reservation
        { Allocation = allocation; Binding = binding; Initializer = initializer; Ordinal = initialization.Ordinal; Symbol = name; Entry = entry
          Call = call; Constructor = constructor; Factory = factory; Destination = destination; Reservation = reservation })
    let admittedClaims = objects |> List.map (fun row -> publication.Storage.EnvironmentResidences[row.Allocation].ReservationClaim) |> Set.ofList
    require (objects.Length = publication.Storage.ProgramStorage.Entries.Count &&
             admittedClaims = Set.ofSeq reservations.Keys && objects.Length = publication.Storage.EnvironmentResidences.Count)
        "Source writable/reservation inventories have an unpaired object."
    let factory = objects |> List.map _.Factory |> List.distinct |> only "Only one scalar-copy factory is currently admitted."
    let constructor = objects |> List.map _.Constructor |> List.distinct |> only "Factory constructors differ."
    let factorySymbol = symbol factory
    let _, factoryOwner, factoryParameters, _, factoryBody = definition factorySymbol
    let destination = graph.Codata.EnvironmentDestinations[constructor]
    let destinationFormal = formal factoryOwner destination
    let source =
        match nodes[constructor].Kind with
        | SemanticKind.EnvironmentCreate(owner, [(field, source)]) when owner = layout.Owner && field = slot.Source -> source
        | _ -> invalidOp "Environment artifact correspondence: Constructor does not copy its exact scalar field."
    let sourceFormal = formal factoryOwner source
    require (destinationFormal = 0 && sourceFormal = 1 && (factoryParameters |> List.map snd) = [envType; scalarType])
        "Only an exact leading destination and one copied scalar formal are admitted."
    let expectedMemory = ResizeArray<MemRefOp>()
    let all = input.Operations |> List.collect (Catalog.flatten >> Seq.toList)
    let findOperation expected =
        definitions |> List.collect (fun (symbol, _, _, _, body) -> body |> List.mapi (fun index operation -> symbol, index, operation))
        |> List.filter (fun (_, _, operation) -> operation = expected) |> only "Required environment operation lacks one exact top-level occurrence."
    let expect body operation = require (body |> List.filter ((=) operation) |> List.length = 1) (sprintf "Missing or duplicated field operand/operation: %A" operation)
    let expectMemory body operation = expect body (MLIROp.MemRefOp operation); expectedMemory.Add operation
    let initializerNames = Names.continuationValue constructor 1
    expect factoryBody (MLIROp.ArithOp(ArithOp.ConstI(initializerNames 0, 0L, TIndex)))
    expectMemory factoryBody (MemRefOp.View(initializerNames 1, Arg destinationFormal, initializerNames 0, envType, fieldType))
    expect factoryBody (MLIROp.ArithOp(ArithOp.ConstI(initializerNames 2, 0L, TIndex)))
    let store = MemRefOp.StoreAligned(Arg sourceFormal, initializerNames 1, [initializerNames 2], scalarType, fieldType, 1)
    expectMemory factoryBody store
    let storePosition = factoryBody |> List.findIndex ((=) (MLIROp.MemRefOp store))
    let returns = factoryBody |> List.indexed |> List.choose (fun (index, operation) -> match operation with MLIROp.FuncOp(Return values) -> Some(index, values) | _ -> None)
    let returnPosition, returned = returns |> only "Factory must have one direct return."
    require (storePosition < returnPosition && (returned |> List.map _.SSA) = [Names.callableCode layout.Owner; Arg destinationFormal])
        "Factory must initialize and return the exact owned environment."
    let reads = nodes.Values |> Seq.choose (fun node ->
        match node.Kind with
        | SemanticKind.EnvironmentRead(environment, field) when node.IsReachable -> Some(node.Id, environment, field)
        | SemanticKind.EnvironmentBorrow _ | SemanticKind.EnvironmentWrite _ when node.IsReachable -> invalidOp "Environment artifact correspondence: Borrowed or mutable environment fields need their own lifetime/access proof."
        | _ -> None) |> Seq.toList
    require (not reads.IsEmpty) "The closed environment has no admitted read."
    for site, environment, field in reads do
        require ((environment = layout.Formal || publication.Callable.AliasTargets.TryFind environment = Some layout.Formal) && field = slot.Source)
            "Read names a foreign environment or field."
        let s = Names.value site
        expect implementationBody (MLIROp.ArithOp(ArithOp.ConstI(s 2, 0L, TIndex)))
        expectMemory implementationBody (MemRefOp.View(s 3, Arg environmentFormal, s 2, envType, fieldType))
        expect implementationBody (MLIROp.ArithOp(ArithOp.ConstI(s 4, 0L, TIndex)))
        expectMemory implementationBody (MemRefOp.LoadAligned(s 0, s 3, [s 4], scalarType, fieldType, 1))
    let orderRows = publication.Storage.ProgramInitializationOrders |> Map.toList
    let observedReads = ResizeArray<OrderedRead>()
    let initializationPositions = ResizeArray<int * int>()
    let callFacts = ResizeArray<Call>()
    let startupSymbol = startup.Symbol
    let _, startupOwner, _, _, startupBody = definition startupSymbol
    let scalarName owner id = Names.resultOf Alex.Target.TargetPlatform.CPU graph [owner] id
    let exactCall site target owner body environment scalar =
        let matching = body |> List.indexed |> List.choose (fun (position, operation) ->
            match operation with
            | MLIROp.FuncOp(FuncCall(results, callee, arguments)) when results |> List.exists (fun result -> result.SSA = Names.value site 0) -> Some(position, callee, arguments)
            | _ -> None)
        let position, callee, arguments = matching |> only "Source call has no unique physical occurrence."
        require (callee = target && arguments = [{ SSA = environment; Type = envType }; { SSA = scalarName owner scalar; Type = scalarType }])
            "Call substituted its environment instance or copied scalar operand."
        let value = body |> List.choose (function MLIROp.ArithOp(ArithOp.ConstI(result, value, ty)) when result = scalarName owner scalar && ty = scalarType -> Some value | _ -> None) |> only "This bounded lowering observer requires the source call's concrete scalar constant."
        let literal = publication.Callable.AliasTargets.TryFind scalar |> need "Scalar actual lacks its source endpoint."
        require (match nodes[literal].Kind with
                 | SemanticKind.Literal(NativeLiteral.Int(expected, _)) -> slot.Field.Slot <> SettledSlot.Bool && value = expected
                 | SemanticKind.Literal(NativeLiteral.UInt(expected, _)) -> slot.Field.Slot <> SettledSlot.Bool && uint64 value = expected
                 | SemanticKind.Literal(NativeLiteral.Bool expected) -> slot.Field.Slot = SettledSlot.Bool && value = (if expected then 1L else 0L)
                 | _ -> false) "Call constant differs from its exact source literal; nonliteral scalar ingress requires further correspondence."
        position, value
    for object in objects do
        let operation = MemRefOp.GetGlobal(Names.value object.Allocation 0, object.Symbol, envType)
        expectMemory startupBody operation
        let call = publication.Callable.Calls.TryFind object.Call |> need "Factory invocation lacks its source call projection."
        let scalar = List.zip call.Parameters call.Arguments |> List.choose (fun ((_, _, parameter), actual) -> if parameter = source then Some actual else None) |> only "Factory source call does not retain its copied scalar actual."
        let position, value = exactCall object.Call factorySymbol startupOwner startupBody (Names.value object.Allocation 0) scalar
        initializationPositions.Add(object.Ordinal, position)
        callFacts.Add { Site = object.Call; Function = startupSymbol; Position = position; Callee = factorySymbol; Object = object.Symbol; Extent = layout.Bytes; Scalar = value; Bits = bits }
    for bindingKey, orderAccount in orderRows do
        let participants = orderAccount.Participants
        require (bindingKey = orderAccount.Binding) "Order account differs from its current binding identity."
        constraintSources orderAccount.Claim (List.map (fun (participant: Participant) -> participant.Node) participants)
        let bindingParticipant = participants |> List.filter (fun p -> p.Role = ParticipantRole.InitializationBinding) |> only "Order proof lacks its exact binding."
        let binding = bindingParticipant.Node
        require (bindingParticipant.Group = binding && binding = orderAccount.Binding) "Order binding group is stale."
        let initialization = startup.Initializers |> List.filter (fun row -> row.Binding = binding) |> only "Order binding is absent from startup."
        require (one ParticipantRole.InitializationValue binding participants = initialization.Initializer &&
                 one ParticipantRole.InitializationSpine binding participants = startup.Spine &&
                 one ParticipantRole.InitializationEntry binding participants = startup.EntryLambda)
            "Order relation disagrees with current startup identities."
        let phases = participants |> List.filter (fun p -> p.Role = ParticipantRole.InitializationPhase)
        let proof = info orderAccount.Claim
        require (proof.Body = ObligationBody.ProgramInitializationOrder(initialization.Ordinal, startup.Initializers.Length, phases |> List.map (fun (p: Participant) -> p.Ordinal)))
            "Order formula does not retain its source phases."
        proofClaims.Add proof
        let instance = publication.Callable.ProgramInstances.TryFind binding |> need "Order binding lacks its initialized instance."
        let allocation = instance.Allocation |> need "Order binding lacks a program allocation."
        let object = objects |> List.filter (fun row -> row.Allocation = allocation) |> only "Order binding aliases a foreign allocation."
        let uses = participants |> List.filter (fun p -> p.Role = ParticipantRole.InitializationUse)
        for useSite in uses do
            require (useSite.Group = useSite.Node && (match nodes[useSite.Node].Kind with SemanticKind.VarRef(_, Some target) -> target = binding | _ -> false))
                "Only explicit source callable reads are supported in this bounded artifact proof."
            let operation = MemRefOp.GetGlobal(Names.value useSite.Node 0, object.Symbol, envType)
            let functionName, position, _ = findOperation (MLIROp.MemRefOp operation)
            expectedMemory.Add operation
            let phase = phases |> List.filter (fun p -> p.Group = useSite.Node) |> only "Read requires one current source activation phase."
            require (initialization.Ordinal < phase.Ordinal && phase.Ordinal <= startup.Initializers.Length) "Read phase does not follow initialization."
            if phase.Ordinal < startup.Initializers.Length then
                require (functionName = startupSymbol && phase.Node = startup.Initializers[phase.Ordinal].Binding) "Startup read has a foreign phase root."
                initializationPositions.Add(phase.Ordinal, position)
            else require (functionName = symbol startup.SourceLambda && phase.Node = startup.EntryCall) "Read has no supported source-entry activation."
            observedReads.Add { Binding = binding; Use = useSite.Node; Phase = phase.Ordinal; Function = functionName; Position = position }
    require (orderRows.Length = startup.ValueBindings.Count && startup.ValueBindings = Set.ofSeq publication.Callable.ProgramInstances.Keys)
        "Current order/instance inventory is incomplete or includes unsupported program values."
    let positions = initializationPositions |> Seq.sortBy fst |> Seq.toList
    require (positions |> List.pairwise |> List.forall (fun ((phase, before), (next, after)) -> phase < next && before < after))
        "Startup initializer/read order differs from source phases."
    let entrySymbol = symbol startup.SourceLambda
    let entryPosition = startupBody |> List.indexed |> List.choose (fun (position, operation) -> match operation with MLIROp.FuncOp(FuncCall(_, callee, [])) when callee = entrySymbol -> Some position | _ -> None) |> only "Startup has no unique source-entry call."
    require (positions |> List.forall (fun (_, position) -> position < entryPosition)) "Source entry occurs before program initialization completes."
    let programReads = observedReads |> Seq.filter (fun row -> row.Phase = startup.Initializers.Length) |> Seq.toList
    for read in programReads do
        let _, owner, _, _, body = definition read.Function
        let actualCalls = publication.Callable.Calls.Values |> Seq.filter (fun call ->
            call.Implementation = layout.Implementation &&
            (call.Arguments |> List.exists (fun argument -> match nodes[argument].Kind with SemanticKind.EnvironmentReference source -> source = read.Use | _ -> false))) |> Seq.toList
        let call = actualCalls |> only "Environment read requires one exact source invocation."
        let scalar = List.zip call.Parameters call.Arguments |> List.filter (fun ((_, _, formal), _) -> formal <> layout.Formal) |> List.map snd |> only "Only one scalar invocation argument is currently supported."
        let position, value = exactCall call.Site implementationSymbol owner body (Names.value read.Use 0) scalar
        let instance = publication.Callable.ProgramInstances[read.Binding]
        let object = objects |> List.find (fun object -> instance.Allocation = Some object.Allocation)
        callFacts.Add { Site = call.Site; Function = read.Function; Position = position; Callee = implementationSymbol; Object = object.Symbol; Extent = layout.Bytes; Scalar = value; Bits = bits }
    let allowedCalls = callFacts |> Seq.map _.Site |> Set.ofSeq
    let environmentCalls = publication.Callable.Calls.Values |> Seq.filter (fun call -> call.Implementation = layout.Implementation || call.Implementation = factory) |> Seq.map _.Site |> Set.ofSeq
    require (allowedCalls = environmentCalls) "A callable environment has an unpaired or escaping invocation."
    require (all |> List.forall (function MLIROp.FuncOp(FuncCallIndirect _) -> false | _ -> true)) "Indirect calls require a separate environment transport proof."
    let expectedSymbols = Set.ofList [factorySymbol; implementationSymbol]
    let physicalCalls = all |> List.filter (function MLIROp.FuncOp(FuncCall(_, callee, _)) -> expectedSymbols.Contains callee | _ -> false)
    require (physicalCalls.Length = callFacts.Count) "An environment call was duplicated or omitted."
    let claims = proofClaims |> Seq.map (fun claim -> claim.Id, claim) |> Map.ofSeq
    require (claims.Count = proofClaims.Count) "Environment proof anchors are duplicated."
    Some { Layout = layout; Objects = objects; Memory = List.ofSeq expectedMemory; Claims = claims
           Factory = factorySymbol; Implementation = implementationSymbol; Startup = startupSymbol; Entry = entrySymbol
           Calls = List.ofSeq callFacts; Reads = List.ofSeq observedReads; ScalarBits = bits
           FactoryPointer = 1; FactoryScalar = 5; ImplementationPointer = 1 }

type LoweredCall = { Site: int; Function: string; Instruction: int; Callee: string; Allocation: string; Scalar: int64 }
type LoweredEvidence = {
    BitcodeSha256: string
    DataLayout: string
    Calls: LoweredCall array
    FactoryStore: int
    FactoryReturn: int
    ImplementationReads: int array
    StartupEntry: int
    NoRelease: bool
}

/// Match source-linked portable facts against the module that will be linked.
/// The admitted pointer graph is closed: global descriptors enter only their
/// factory/implementation; factory pointers occur only in the exact store and
/// returned descriptor; implementation pointers occur only in the exact load.
/// Program calls use the published global instance directly. The factory's
/// returned descriptor must have no LLVM consumers in this bounded family.
let verifyBitcode path (plan: Plan) : Result<LoweredEvidence, string> =
    try
        let image = EnvironmentLLVM.observe path |> function Ok image -> image | Error reason -> invalidOp reason
        let fn name = image.Functions |> List.filter (fun fn -> fn.Symbol = name) |> only ("Lowered function is missing or duplicated: " + name)
        let factory, implementation, startup = fn plan.Factory, fn plan.Implementation, fn plan.Startup
        require (factory.ParameterCount = 6 && implementation.ParameterCount = 6 && factory.Blocks = 1 && startup.Blocks = 1)
            "Lowered factory/implementation ABI or finite startup control shape changed."
        let accesses (functionValue: EnvironmentLLVM.Function) = functionValue.Instructions |> List.filter (fun instruction -> instruction.Opcode = 27 || instruction.Opcode = 28)
        let store = accesses factory |> only "Lowered factory must retain exactly one initialization store."
        require (store.Opcode = 28 && store.Bits = plan.ScalarBits && store.Alignment = 1 &&
                 store.Operands = [EnvironmentLLVM.Parameter plan.FactoryScalar; EnvironmentLLVM.Parameter plan.FactoryPointer])
            "Lowered initialization store changed its value, pointer, width or alignment."
        let loads = accesses implementation
        require (loads.Length = (plan.Memory |> List.filter (function MemRefOp.LoadAligned _ -> true | _ -> false)).Length)
            "Lowered implementation omitted or duplicated a field read."
        for load in loads do
            require (load.Opcode = 27 && load.Bits = plan.ScalarBits && load.Alignment = 1 &&
                     load.Operands = [EnvironmentLLVM.Parameter plan.ImplementationPointer])
                "Lowered field read changed its pointer, width or alignment."
        let returned = factory.Instructions |> List.filter (fun instruction -> instruction.Opcode = 1) |> only "Lowered factory has no unique direct return."
        let result = returned.Operands |> only "Lowered factory return lost its pair."
        require (store.Index < returned.Index && EnvironmentLLVM.field [0] result = Some(EnvironmentLLVM.Global plan.Implementation))
            "Lowered factory returns before initialization or changed its code identity."
        for ordinal in 0 .. 4 do
            require (EnvironmentLLVM.field [1; ordinal] result = Some(EnvironmentLLVM.Parameter ordinal) ||
                     (ordinal >= 3 && EnvironmentLLVM.field [1; ordinal; 0] result = Some(EnvironmentLLVM.Parameter ordinal)))
                "Lowered factory replaced a component of its actual environment descriptor."
        let signed bits value = if bits = 64 then value else (value <<< (64 - bits)) >>> (64 - bits)
        let observedCalls = ResizeArray<LoweredCall>()
        let allowedCallLocations = ResizeArray<string * int>()
        for functionName, expectedCalls in plan.Calls |> List.groupBy _.Function do
            let expectedCalls = expectedCalls |> List.sortBy _.Position
            let body = (fn functionName).Instructions
            let calls = body |> List.filter (fun instruction ->
                instruction.Opcode = 45 && (instruction.Callee = Some plan.Factory || instruction.Callee = Some plan.Implementation))
            require (calls.Length = expectedCalls.Length) "Lowered invocation inventory differs from the source-linked calls."
            for expected, actual in List.zip expectedCalls calls do
                let operands = [EnvironmentLLVM.Address 3735928559L; EnvironmentLLVM.Global expected.Object
                                EnvironmentLLVM.Integer(64, 0L); EnvironmentLLVM.Integer(64, int64 expected.Extent)
                                EnvironmentLLVM.Integer(64, 1L); EnvironmentLLVM.Integer(expected.Bits, signed expected.Bits expected.Scalar)]
                require (actual.Callee = Some expected.Callee && actual.Operands = operands)
                    "Lowered invocation changed its allocation, descriptor component or scalar actual."
                observedCalls.Add { Site = NodeId.value expected.Site; Function = functionName; Instruction = actual.Index
                                    Callee = expected.Callee; Allocation = expected.Object; Scalar = expected.Scalar }
                allowedCallLocations.Add(functionName, actual.Index)
        let entry = startup.Instructions |> List.filter (fun instruction -> instruction.Opcode = 45 && instruction.Callee = Some plan.Entry) |> only "Lowered startup has no unique source-entry call."
        require (entry.Operands.IsEmpty && (observedCalls |> Seq.filter (fun call -> call.Function = plan.Startup) |> Seq.forall (fun call -> call.Instruction < entry.Index)))
            "Lowered source entry occurs before program initialization completes."
        let globalNames = plan.Objects |> List.map _.Symbol |> Set.ofList
        require (image.GlobalReferences |> List.forall (fun name -> not (globalNames.Contains name)))
            "A global initializer retains an owned environment address."
        let rec contains predicate = function
            | EnvironmentLLVM.Aggregate values | EnvironmentLLVM.Expression(_, values) -> List.exists (contains predicate) values
            | EnvironmentLLVM.Insert(previous, value, _) -> contains predicate previous || contains predicate value
            | value -> predicate value
        let descriptorResults = observedCalls |> Seq.filter (fun call -> call.Callee = plan.Factory)
                                |> Seq.map (fun call -> call.Function, call.Instruction) |> Set.ofSeq
        for functionValue in image.Functions do
            for instruction in functionValue.Instructions do
                let operands = instruction.Operands @ Option.toList instruction.CallTarget
                require (operands |> List.forall (fun operand -> not (contains (function
                    | EnvironmentLLVM.Computed index -> descriptorResults.Contains(functionValue.Symbol, index)
                    | _ -> false) operand)))
                    "Factory descriptor result has a consumer outside the exact published-global invocation inventory."
                let hasGlobal = operands |> List.exists (contains (function EnvironmentLLVM.Global name -> globalNames.Contains name | _ -> false))
                if hasGlobal then
                    require (instruction.Opcode = 45 && allowedCallLocations.Contains(functionValue.Symbol, instruction.Index))
                        "A lowered program-environment address escaped its closed invocation inventory."
                let hasFormal = operands |> List.exists (contains ((=) (EnvironmentLLVM.Parameter 1)))
                if hasFormal && functionValue.Symbol = plan.Factory then
                    require (instruction.Index = store.Index || instruction.Index = returned.Index || instruction.Opcode = 54)
                        "Factory environment pointer escapes initialization/return; no-release residence cannot be established."
                if hasFormal && functionValue.Symbol = plan.Implementation then
                    require (loads |> List.exists (fun load -> load.Index = instruction.Index))
                        "Implementation environment pointer escapes its exact scalar reads."
                if instruction.Opcode = 45 && (instruction.Callee = Some plan.Factory || instruction.Callee = Some plan.Implementation) then
                    require (allowedCallLocations.Contains(functionValue.Symbol, instruction.Index)) "A foreign caller acquired an owned environment."
        Ok { BitcodeSha256 = image.Sha256; DataLayout = image.DataLayout; Calls = observedCalls.ToArray()
             FactoryStore = store.Index; FactoryReturn = returned.Index; ImplementationReads = loads |> List.map _.Index |> List.toArray
             StartupEntry = entry.Index; NoRelease = true }
    with error -> Error("Environment lowered correspondence: " + error.Message)
