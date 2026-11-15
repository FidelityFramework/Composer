module BackEnd.LLVM.ScalarStorageArtifacts

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

type Plan = { Symbol: string; Entry: ProgramStorageEntry; Memory: MemRefOp list; Claims: ObligationInfo list }

type private ResultBuilder() =
    member _.Return(x: 'T) : Result<'T, string> = Ok x
    member _.ReturnFrom(m: Result<'T, string>) : Result<'T, string> = m
    member _.Bind(m: Result<'T, string>, f: 'T -> Result<'U, string>) : Result<'U, string> = Result.bind f m
    member _.Zero() : Result<unit, string> = Ok ()
    member _.Delay(f: unit -> Result<'T, string>) : unit -> Result<'T, string> = f
    member _.Run(f: unit -> Result<'T, string>) : Result<'T, string> = f ()
    member this.Combine(m: Result<unit, string>, f: unit -> Result<'T, string>) : Result<'T, string> = this.Bind(m, f)
    member _.While(guard: unit -> bool, body: unit -> Result<unit, string>) : Result<unit, string> =
        let mutable state = Ok ()
        while Result.isOk state && guard () do
            state <- body ()
        state
    member this.For(xs: seq<'T>, body: 'T -> Result<unit, string>) : Result<unit, string> =
        use e = xs.GetEnumerator()
        this.While((fun () -> e.MoveNext()), (fun () -> body e.Current))

let private result = ResultBuilder()
let private require condition message : Result<unit, string> =
    if condition then Ok () else Error ("Scalar storage correspondence: " + message)
let private only message : 'T list -> Result<'T, string> =
    function [value] -> Ok value | _ -> Error ("Scalar storage correspondence: " + message)
let private needOption message : 'T option -> Result<'T, string> =
    function Some value -> Ok value | None -> Error ("Scalar storage correspondence: " + message)
let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs
let private collectList (f: 'T -> Result<'U list, string>) (xs: 'T list) : Result<'U list, string> =
    mapList f xs |> Result.map List.concat

// Source inventory and slot authority decide residence and representation.
// This checks the bounded physical access protocol; it does not infer an
// allocation or claim instruction equivalence from emitted operations.
let prepareWithViews (views: Map<NodeId,MLIRType>) (input: BackEndInput) : Result<Plan list, string> =
    let entries = input.WritableStorage |> List.filter (fun (_, row) ->
        match row.Identity, row.Shape with
        | ProgramStorageIdentity.BindingSlot _, ProgramStorageShape.Scalar _ -> true
        | ProgramStorageIdentity.BindingSlot binding, ProgramStorageShape.ValueView _ -> views.ContainsKey binding
        | _ -> false)
    if entries.IsEmpty then Ok [] else
    result {
        let! catalog = input.Catalog |> needOption "Scalar storage lacks its current source catalog"
        let graph = Alex.Correspondence.graph catalog.Scope
        let storage = graph.Emission.Storage
        let! startup = storage.Startup |> needOption "Scalar storage has no source startup"
        let all = input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
        let! body =
            input.Operations |> List.choose (function
                | FuncOp(FuncDef(name, _, _, body, _)) when name = startup.Symbol -> Some body
                | _ -> None) |> only "Scalar startup definition is missing or duplicated"
        let! sourceEntry = Alex.CodeGeneration.CallableSymbols.tryBinding graph startup.SourceLambda |> needOption "Scalar startup source entry symbol is absent"
        let! call =
            body |> List.tryFindIndex (function FuncOp(FuncCall(_, name, _)) -> name = sourceEntry | _ -> false)
            |> needOption "Scalar startup source entry call is absent"
        do! require (body |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList) |> List.forall (function
            | FuncOp(FuncCall(_, name, _)) -> name = sourceEntry
            | _ -> true)) "Scalar startup helper calls require a separate initialization correspondence"
        do! require (body |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList) |> List.filter (function
            | FuncOp(FuncCall(_, name, _)) -> name = sourceEntry
            | _ -> false) |> List.length = 1) "Scalar startup requires exactly one direct source entry call"
        let! stores =
            entries |> mapList (fun (_, entry) ->
                result {
                    let! binding =
                        match entry.Identity with
                        | ProgramStorageIdentity.BindingSlot binding -> Ok binding
                        | _ -> Error "Scalar storage correspondence: Not a binding"
                    let! initRow = startup.Initializers |> List.tryFind (fun initializer -> initializer.Binding = binding) |> needOption "Scalar initializer is absent from startup"
                    let ordinal = initRow.Ordinal
                    let reference = Alex.Traversal.Values.value binding 0
                    let! position =
                        body |> List.tryFindIndex (function MemRefOp(MemRefOp.Store(_, target, _, _, _)) -> target = reference | _ -> false)
                        |> needOption "Scalar initializer store is absent from startup body"
                    return ordinal, position
                })
            |> Result.map (List.sortBy fst)
        do! require (stores |> List.pairwise |> List.forall (fun ((_, left), (_, right)) -> left < right))
                "Scalar initializers differ from the source startup order"
        let storedValue site operand operation =
            result {
                let owners = input.Operations |> List.choose (function
                    | FuncOp(FuncDef(name, _, _, operations, _)) when operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList) |> List.contains (MemRefOp operation) -> Some(name, operations)
                    | _ -> None)
                let! _, operations = owners |> only "Scalar store lacks a unique owning definition"
                let! emission = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = operand) |> only "Scalar store operand lacks a unique emission"
                do! Alex.Correspondence.validateOccurrence catalog.Scope emission.Occurrence
                let! raw =
                    match emission.Result with
                    | Alex.Traversal.TransferTypes.TRValue value -> Ok value.SSA
                    | _ -> Error "Scalar storage correspondence: Scalar store operand has no current witnessed value"
                match Alex.Traversal.TransferTypes.meetFor graph site operand with
                | None -> return raw
                | Some(meet, destination) ->
                    let fromType, toType = TInt(IntWidth meet.From), TInt(IntWidth meet.To)
                    let! conversion =
                        match meet.Adapt with
                        | MeetKind.ExtendUnsigned -> Ok (ArithOp.ExtUI(destination, raw, fromType, toType))
                        | MeetKind.ExtendSigned -> Ok (ArithOp.ExtSI(destination, raw, fromType, toType))
                        | MeetKind.Truncate -> Ok (ArithOp.TruncI(destination, raw, fromType, toType))
                        | _ -> Error "Scalar storage correspondence: Unsupported scalar store adaptation"
                    do! require (operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
                                 |> List.filter ((=) (ArithOp conversion)) |> List.length = 1) "Scalar store lost its exact source conversion"
                    return destination
            }
        return!
            entries |> mapList (fun (symbol, entry) ->
                result {
                    let! binding, element =
                        match entry.Identity, entry.Shape with
                        | ProgramStorageIdentity.BindingSlot binding, ProgramStorageShape.Scalar scalar ->
                            result {
                                let! ty = SettledScalar.tryType scalar |> needOption "Unsupported scalar representation"
                                do! require (match ty with TInt(IntWidth bits) -> bits > 0 && bits <= 64 | _ -> false) "Only bounded integer and Boolean scalar slots are admitted"
                                return binding, ty
                            }
                        | ProgramStorageIdentity.BindingSlot binding, ProgramStorageShape.ValueView _ ->
                            views.TryFind binding |> needOption "Scalar view slot is absent" |> Result.map (fun ty -> binding, ty)
                        | _ -> Error "Scalar storage correspondence: Not a scalar slot"
                    do! require (storage.SlotAuthorities.Contains binding && storage.ProgramStorage.Entries.TryFind entry.Identity = Some entry)
                            "Missing current source slot authority"
                    let slot = TMemRefStatic(1, element)
                    do! require (all |> List.filter ((=) (GlobalMemref(symbol, slot, Some entry))) |> List.length = 1)
                            "Missing or duplicate exact source scalar declaration"
                    let! initialization = startup.Initializers |> List.filter (fun row -> row.Binding = binding) |> only "Missing or duplicate scalar initialization"
                    let! initializerPosition = stores |> List.tryFind (fst >> (=) initialization.Ordinal) |> Option.map snd |> needOption "Scalar initializer store position is absent"
                    let gets = all |> List.choose (function
                        | MemRefOp(MemRefOp.GetGlobal(reference, name, ty)) when name = symbol -> Some(reference, ty)
                        | _ -> None)
                    let! memory =
                        gets |> collectList (fun (reference, ty) ->
                            result {
                                do! require (ty = slot) "Scalar reference type differs from its source slot"
                                let! site =
                                    match reference with
                                    | V(id, 0) -> Ok (NodeId id)
                                    | _ -> Error "Scalar storage correspondence: Scalar reference lacks a source occurrence"
                                let! node = graph.Nodes.TryFind site |> needOption "Scalar reference site is absent from graph"
                                let kind = node.Kind
                                let isRead = match kind with SemanticKind.VarRef(_, Some target) when target = binding -> true | _ -> false
                                let isWrite =
                                    if site = binding then true else
                                    match kind with
                                    | SemanticKind.Set(target, _) ->
                                        match graph.Nodes.TryFind target with Some { Kind = SemanticKind.VarRef(_, Some target) } -> target = binding | _ -> false
                                    | _ -> false
                                do! require (isRead <> isWrite) "Scalar access lacks its exact source read or write occurrence"
                                let index = Alex.Traversal.Values.value site 1
                                do! require (all |> List.filter ((=) (IndexOp(IndexOp.IndexConst(index, 0L)))) |> List.length = 1)
                                        "Scalar access is not exactly index zero"
                                let operations = all |> List.choose (function
                                    | MemRefOp((MemRefOp.Load(_, pointer, _, _, _) | MemRefOp.Store(_, pointer, _, _, _)) as operation) when pointer = reference -> Some operation
                                    | _ -> None)
                                let! access = operations |> only "Missing or duplicate scalar access operation"
                                match access with
                                | MemRefOp.Load(result, _, [actualIndex], actualElement, actualSlot) ->
                                    do! require (isRead && result = Alex.Traversal.Values.value site 2 && actualIndex = index && actualElement = element && actualSlot = slot)
                                            "Scalar read differs from its source occurrence"
                                | MemRefOp.Store(value, _, [actualIndex], actualElement, actualSlot) ->
                                    do! require (not (views.ContainsKey binding) || site = binding) "Readonly array descriptor cannot be reassigned"
                                    do! require (isWrite && actualIndex = index && actualElement = element && actualSlot = slot)
                                            "Scalar write differs from its source occurrence"
                                    let! operand =
                                        if site = binding then Ok initialization.Initializer else
                                        match kind with SemanticKind.Set(_, value) -> Ok value | _ -> Error "Scalar storage correspondence: Missing source assignment"
                                    let! expectedValue = storedValue site operand access
                                    do! require (value = expectedValue)
                                            (sprintf "Scalar store value differs from its source operand: site %d, operand %d, actual %s, expected %s"
                                                (NodeId.value site) (NodeId.value operand)
                                                (Alex.Dialects.Core.Serialize.ssaToString value)
                                                (Alex.Dialects.Core.Serialize.ssaToString expectedValue))
                                    if site = binding then
                                        let! storePos = body |> List.tryFindIndex ((=) (MemRefOp access)) |> needOption "Scalar initializer store is absent from startup body"
                                        do! require (storePos < call) "Scalar initializer does not precede source entry"
                                | _ -> return! Error "Scalar storage correspondence: Unsupported scalar access"
                                match body |> List.tryFindIndex (fun operation -> Core.WitnessArtifacts.flatten operation |> Seq.contains (MemRefOp access)) with
                                | Some position when site <> binding ->
                                    do! require (position > initializerPosition) "Scalar startup access precedes its initializer"
                                | _ -> ()
                                return [MemRefOp.GetGlobal(reference, symbol, slot); access]
                            })
                    do! require (gets |> List.exists (fun (reference, _) -> reference = Alex.Traversal.Values.value binding 0))
                            "Scalar initializer is absent"
                    let! claims =
                        match storage.ProgramInitializationOrders.TryFind binding with
                        | None -> Ok []
                        | Some order ->
                            result {
                                let! proof = graph.CurrentClaims.TryFind order.Claim |> needOption "Missing scalar initialization claim"
                                do! require (List.contains proof graph.Obligations) "Stale scalar initialization claim"
                                let phases = order.Participants |> List.filter (fun participant -> participant.Role = ParticipantRole.InitializationPhase)
                                do! require (proof.Body = ObligationBody.ProgramInitializationOrder(initialization.Ordinal, startup.Initializers.Length, phases |> List.map _.Ordinal))
                                        "Scalar initialization formula differs from current source order"
                                return [proof]
                            }
                    return { Symbol = symbol; Entry = entry; Memory = memory; Claims = claims }
                })
    }

let prepare input = prepareWithViews Map.empty input
