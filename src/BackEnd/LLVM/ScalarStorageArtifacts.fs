module BackEnd.LLVM.ScalarStorageArtifacts

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

type Plan = { Symbol: string; Entry: ProgramStorageEntry; Memory: MemRefOp list; Claims: ObligationInfo list }
let private require condition message = if not condition then invalidOp ("Scalar storage correspondence: " + message)

// Source inventory and slot authority decide residence and representation.
// This checks the bounded physical access protocol; it does not infer an
// allocation or claim instruction equivalence from emitted operations.
let prepareWithViews (views: Map<NodeId,MLIRType>) (input: BackEndInput) =
    let entries = input.WritableStorage |> List.filter (fun (_, row) ->
        match row.Identity, row.Shape with
        | ProgramStorageIdentity.BindingSlot _, ProgramStorageShape.Scalar _ -> true
        | ProgramStorageIdentity.BindingSlot binding, ProgramStorageShape.ValueView _ -> views.ContainsKey binding
        | _ -> false)
    if entries.IsEmpty then [] else
    let graph = Alex.Correspondence.graph input.Catalog.Value.Scope
    let storage = graph.Emission.Storage
    let startup = storage.Startup |> Option.defaultWith (fun () -> invalidOp "Scalar storage has no source startup")
    let all = input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
    let body = input.Operations |> List.choose (function
        | FuncOp(FuncDef(name, _, _, body, _)) when name = startup.Symbol -> Some body
        | _ -> None) |> List.exactlyOne
    let sourceEntry = Alex.CodeGeneration.CallableSymbols.tryBinding graph startup.SourceLambda |> Option.get
    let call = body |> List.findIndex (function FuncOp(FuncCall(_, name, _)) -> name = sourceEntry | _ -> false)
    require (body |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList) |> List.forall (function
        | FuncOp(FuncCall(_, name, _)) -> name = sourceEntry
        | _ -> true)) "Scalar startup helper calls require a separate initialization correspondence"
    require (body |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList) |> List.filter (function
        | FuncOp(FuncCall(_, name, _)) -> name = sourceEntry
        | _ -> false) |> List.length = 1) "Scalar startup requires exactly one direct source entry call"
    let stores = entries |> List.map (fun (_, entry) ->
        let binding = match entry.Identity with ProgramStorageIdentity.BindingSlot binding -> binding | _ -> invalidOp "Not a binding"
        let ordinal = startup.Initializers |> List.find (fun initializer -> initializer.Binding = binding) |> _.Ordinal
        let reference = Alex.Traversal.Values.value binding 0
        let position = body |> List.findIndex (function MemRefOp(MemRefOp.Store(_, target, _, _, _)) -> target = reference | _ -> false)
        ordinal, position) |> List.sortBy fst
    require (stores |> List.pairwise |> List.forall (fun ((_, left), (_, right)) -> left < right))
        "Scalar initializers differ from the source startup order"
    let storedValue site operand operation =
        let owners = input.Operations |> List.choose (function
            | FuncOp(FuncDef(name, _, _, operations, _)) when operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList) |> List.contains (MemRefOp operation) -> Some(name, operations)
            | _ -> None)
        let _, operations = List.exactlyOne owners
        let emission = input.Catalog.Value.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = operand) |> List.exactlyOne
        Alex.Correspondence.validateOccurrence input.Catalog.Value.Scope emission.Occurrence |> Result.defaultWith invalidOp
        let raw =
            match emission.Result with
            | Alex.Traversal.TransferTypes.TRValue value -> value.SSA
            | _ -> invalidOp "Scalar store operand has no current witnessed value"
        match Alex.Traversal.TransferTypes.meetFor graph site operand with
        | None -> raw
        | Some(meet, destination) ->
            let fromType, toType = TInt(IntWidth meet.From), TInt(IntWidth meet.To)
            let conversion =
                match meet.Adapt with
                | MeetKind.ExtendUnsigned -> ArithOp.ExtUI(destination, raw, fromType, toType)
                | MeetKind.ExtendSigned -> ArithOp.ExtSI(destination, raw, fromType, toType)
                | MeetKind.Truncate -> ArithOp.TruncI(destination, raw, fromType, toType)
                | _ -> invalidOp "Unsupported scalar store adaptation"
            require (operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
                     |> List.filter ((=) (ArithOp conversion)) |> List.length = 1) "Scalar store lost its exact source conversion"
            destination
    entries |> List.map (fun (symbol, entry) ->
        let binding, element =
            match entry.Identity, entry.Shape with
            | ProgramStorageIdentity.BindingSlot binding, ProgramStorageShape.Scalar scalar ->
                let ty = SettledScalar.tryType scalar |> Option.defaultWith (fun () -> invalidOp "Unsupported scalar representation")
                require (match ty with TInt(IntWidth bits) -> bits > 0 && bits <= 64 | _ -> false) "Only bounded integer and Boolean scalar slots are admitted"
                binding, ty
            | ProgramStorageIdentity.BindingSlot binding, ProgramStorageShape.ValueView _ -> binding, views[binding]
            | _ -> invalidOp "Not a scalar slot"
        require (storage.SlotAuthorities.Contains binding && storage.ProgramStorage.Entries.TryFind entry.Identity = Some entry)
            "Missing current source slot authority"
        let slot = TMemRefStatic(1, element)
        require (all |> List.filter ((=) (GlobalMemref(symbol, slot, Some entry))) |> List.length = 1)
            "Missing or duplicate exact source scalar declaration"
        let initialization = startup.Initializers |> List.filter (fun row -> row.Binding = binding) |> List.exactlyOne
        let initializerPosition = stores |> List.find (fst >> (=) initialization.Ordinal) |> snd
        let gets = all |> List.choose (function
            | MemRefOp(MemRefOp.GetGlobal(reference, name, ty)) when name = symbol -> Some(reference, ty)
            | _ -> None)
        let memory = gets |> List.collect (fun (reference, ty) ->
            require (ty = slot) "Scalar reference type differs from its source slot"
            let site = match reference with V(id, 0) -> NodeId id | _ -> invalidOp "Scalar reference lacks a source occurrence"
            let kind = graph.Nodes[site].Kind
            let isRead = match kind with SemanticKind.VarRef(_, Some target) when target = binding -> true | _ -> false
            let isWrite =
                if site = binding then true else
                match kind with
                | SemanticKind.Set(target, _) ->
                    match graph.Nodes[target].Kind with SemanticKind.VarRef(_, Some target) -> target = binding | _ -> false
                | _ -> false
            require (isRead <> isWrite) "Scalar access lacks its exact source read or write occurrence"
            let index = Alex.Traversal.Values.value site 1
            require (all |> List.filter ((=) (IndexOp(IndexOp.IndexConst(index, 0L)))) |> List.length = 1)
                "Scalar access is not exactly index zero"
            let operations = all |> List.choose (function
                | MemRefOp((MemRefOp.Load(_, pointer, _, _, _) | MemRefOp.Store(_, pointer, _, _, _)) as operation) when pointer = reference -> Some operation
                | _ -> None)
            let access = List.exactlyOne operations
            match access with
            | MemRefOp.Load(result, _, [actualIndex], actualElement, actualSlot) ->
                require (isRead && result = Alex.Traversal.Values.value site 2 && actualIndex = index && actualElement = element && actualSlot = slot)
                    "Scalar read differs from its source occurrence"
            | MemRefOp.Store(value, _, [actualIndex], actualElement, actualSlot) ->
                require (not (views.ContainsKey binding) || site = binding) "Readonly array descriptor cannot be reassigned"
                require (isWrite && actualIndex = index && actualElement = element && actualSlot = slot)
                    "Scalar write differs from its source occurrence"
                let operand = if site = binding then initialization.Initializer else
                              match kind with SemanticKind.Set(_, value) -> value | _ -> invalidOp "Missing source assignment"
                let expectedValue = storedValue site operand access
                require (value = expectedValue)
                    (sprintf "Scalar store value differs from its source operand: site %d, operand %d, actual %s, expected %s"
                        (NodeId.value site) (NodeId.value operand)
                        (Alex.Dialects.Core.Serialize.ssaToString value)
                        (Alex.Dialects.Core.Serialize.ssaToString expectedValue))
                if site = binding then
                    require (body |> List.findIndex ((=) (MemRefOp access)) < call) "Scalar initializer does not precede source entry"
            | _ -> invalidOp "Unsupported scalar access"
            body |> List.tryFindIndex (fun operation -> Core.WitnessArtifacts.flatten operation |> Seq.contains (MemRefOp access)) |> Option.iter (fun position ->
                if site <> binding then require (position > initializerPosition) "Scalar startup access precedes its initializer")
            [MemRefOp.GetGlobal(reference, symbol, slot); access])
        require (gets |> List.exists (fun (reference, _) -> reference = Alex.Traversal.Values.value binding 0))
            "Scalar initializer is absent"
        let claims =
            storage.ProgramInitializationOrders.TryFind binding |> Option.map (fun order ->
                let proof = graph.CurrentClaims[order.Claim]
                require (List.contains proof graph.Obligations) "Stale scalar initialization claim"
                let phases = order.Participants |> List.filter (fun participant -> participant.Role = ParticipantRole.InitializationPhase)
                require (proof.Body = ObligationBody.ProgramInitializationOrder(initialization.Ordinal, startup.Initializers.Length, phases |> List.map _.Ordinal))
                    "Scalar initialization formula differs from current source order"
                proof) |> Option.toList
        { Symbol = symbol; Entry = entry; Memory = memory; Claims = claims })

let prepare input = prepareWithViews Map.empty input
