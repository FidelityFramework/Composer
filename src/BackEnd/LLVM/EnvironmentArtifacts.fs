/// Clerical correspondence for closed, scalar-copy program environments.
/// Source residence, identities, placement and phases are published by Baker.
/// This module checks their realization; it does not discover a replacement plan.
module BackEnd.LLVM.EnvironmentArtifacts

open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline
module Names = Alex.Traversal.Values
module Catalog = Core.WitnessArtifacts

type RealizationError = string

module private Result =
    let bind f r = Microsoft.FSharp.Core.Result.bind f r
    let map f r = Microsoft.FSharp.Core.Result.map f r
    let mapError f r = Microsoft.FSharp.Core.Result.mapError f r
    let isOk r = Microsoft.FSharp.Core.Result.isOk r
    let isError r = Microsoft.FSharp.Core.Result.isError r

type private ResultBuilder() =
    member _.Return(x) = Ok x
    member _.ReturnFrom(m: Result<'T, 'E>) = m
    member _.Bind(m: Result<'T, 'E>, f: 'T -> Result<'U, 'E>) = Result.bind f m
    member _.Zero() = Ok ()
    member _.Combine(a: Result<unit, 'E>, f: unit -> Result<'T, 'E>) =
        match a with
        | Ok () -> f ()
        | Error e -> Error e
    member _.Delay(f: unit -> Result<'T, 'E>) = f
    member _.Run(f: unit -> Result<'T, 'E>) = f ()
    member _.TryFinally(body: unit -> Result<'T, 'E>, compensation: unit -> unit) =
        try body ()
        finally compensation ()
    member _.Using(resource: 'T when 'T :> System.IDisposable, body: 'T -> Result<'U, 'E>) =
        try body resource
        finally
            if not (isNull (box resource)) then
                resource.Dispose()
    member _.While(guard: unit -> bool, body: unit -> Result<unit, 'E>) =
        let mutable state = Ok ()
        while Result.isOk state && guard () do
            state <- body ()
        state
    member this.For(sequence: seq<'T>, body: 'T -> Result<unit, 'E>) =
        use enumerator = sequence.GetEnumerator()
        this.While((fun () -> enumerator.MoveNext()), (fun () -> body enumerator.Current))

let private result = ResultBuilder()

let private mapList (f: 'T -> Result<'U, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | head :: tail ->
            match f head with
            | Ok value -> loop (value :: acc) tail
            | Error err -> Error err
    loop [] items

let private mapListIndexed (f: int -> 'T -> Result<'U, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop index acc = function
        | [] -> Ok (List.rev acc)
        | head :: tail ->
            match f index head with
            | Ok value -> loop (index + 1) (value :: acc) tail
            | Error err -> Error err
    loop 0 [] items

let private chooseList (f: 'T -> Result<'U option, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | head :: tail ->
            match f head with
            | Ok (Some value) -> loop (value :: acc) tail
            | Ok None -> loop acc tail
            | Error err -> Error err
    loop [] items

let private chooseListIndexed (f: int -> 'T -> Result<'U option, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop index acc = function
        | [] -> Ok (List.rev acc)
        | head :: tail ->
            match f index head with
            | Ok (Some value) -> loop (index + 1) (value :: acc) tail
            | Ok None -> loop (index + 1) acc tail
            | Error err -> Error err
    loop 0 [] items

let private collectList (f: 'T -> Result<'U list, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc |> List.concat)
        | head :: tail ->
            match f head with
            | Ok values -> loop (values :: acc) tail
            | Error err -> Error err
    loop [] items

let private filterList (f: 'T -> Result<bool, 'E>) (items: 'T list) : Result<'T list, 'E> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | head :: tail ->
            match f head with
            | Ok true -> loop (head :: acc) tail
            | Ok false -> loop acc tail
            | Error err -> Error err
    loop [] items

let private foldList (f: 'State -> 'T -> Result<'State, 'E>) (initial: 'State) (items: 'T list) : Result<'State, 'E> =
    let rec loop state = function
        | [] -> Ok state
        | head :: tail ->
            match f state head with
            | Ok nextState -> loop nextState tail
            | Error err -> Error err
    loop initial items

let private iterList (f: 'T -> Result<unit, 'E>) (items: 'T list) : Result<unit, 'E> =
    let rec loop = function
        | [] -> Ok ()
        | head :: tail ->
            match f head with
            | Ok () -> loop tail
            | Error err -> Error err
    loop items

let private forallList (f: 'T -> Result<bool, 'E>) (items: 'T list) : Result<bool, 'E> =
    let rec loop = function
        | [] -> Ok true
        | head :: tail ->
            match f head with
            | Ok true -> loop tail
            | Ok false -> Ok false
            | Error err -> Error err
    loop items

let private existsList (f: 'T -> Result<bool, 'E>) (items: 'T list) : Result<bool, 'E> =
    let rec loop = function
        | [] -> Ok false
        | head :: tail ->
            match f head with
            | Ok true -> Ok true
            | Ok false -> loop tail
            | Error err -> Error err
    loop items

let private tryPickList (f: 'T -> Result<'U option, 'E>) (items: 'T list) : Result<'U option, 'E> =
    let rec loop = function
        | [] -> Ok None
        | head :: tail ->
            match f head with
            | Ok (Some value) -> Ok (Some value)
            | Ok None -> loop tail
            | Error err -> Error err
    loop items

let private unfoldList (step: 'State -> Result<('T * 'State) option, 'E>) (initial: 'State) : Result<'T list, 'E> =
    let rec loop acc state =
        match step state with
        | Error err -> Error err
        | Ok None -> Ok (List.rev acc)
        | Ok (Some (item, nextState)) -> loop (item :: acc) nextState
    loop [] initial

let private mapOption (f: 'T -> Result<'U, 'E>) (opt: 'T option) : Result<'U option, 'E> =
    match opt with
    | None -> Ok None
    | Some value -> f value |> Result.map Some

let private bindOption (f: 'T -> Result<'U option, 'E>) (opt: 'T option) : Result<'U option, 'E> =
    match opt with
    | None -> Ok None
    | Some value -> f value

let private iterOption (f: 'T -> Result<unit, 'E>) (opt: 'T option) : Result<unit, 'E> =
    match opt with
    | None -> Ok ()
    | Some value -> f value

let private require condition reason : Result<unit, RealizationError> =
    if condition then
        Ok ()
    else
        Error ("Environment artifact correspondence: " + reason)

let private only reason : 'T list -> Result<'T, RealizationError> =
    function
    | [ value ] -> Ok value
    | _ -> Error ("Environment artifact correspondence: " + reason)

let private need reason : 'T option -> Result<'T, RealizationError> =
    function
    | Some value -> Ok value
    | None -> Error ("Environment artifact correspondence: " + reason)

let private requireOwnedCells (graph: Revision) sites memory : Result<Set<NodeId>, RealizationError> =
    LocalScalarArtifacts.requireOwnedCells graph sites memory
    |> Result.mapError (fun msg -> "Environment artifact correspondence: " + msg)

let private hashFile (file: string) : Result<string, RealizationError> =
    try
        Ok (System.IO.File.ReadAllBytes file |> System.Security.Cryptography.SHA256.HashData |> System.Convert.ToHexString)
    with
    | :? System.IO.IOException
    | :? System.UnauthorizedAccessException as ex -> Error ex.Message

let private describeMemRefOp (op: MemRefOp) =
    match Alex.Dialects.Core.Serialize.memrefOpToString (Ok 64) op with
    | Ok s -> s
    | Error e -> e

let private describeMLIROp (op: MLIROp) =
    match Alex.Dialects.Core.Serialize.opToString (Ok 64) op with
    | Ok s -> s
    | Error e -> e

let private describeParticipantRole = function
    | ParticipantRole.EnvironmentAllocation -> "EnvironmentAllocation"
    | ParticipantRole.EnvironmentBinding -> "EnvironmentBinding"
    | ParticipantRole.EnvironmentInitializer -> "EnvironmentInitializer"
    | ParticipantRole.EnvironmentOwner -> "EnvironmentOwner"
    | ParticipantRole.EnvironmentImplementation -> "EnvironmentImplementation"
    | ParticipantRole.EnvironmentFormal -> "EnvironmentFormal"
    | ParticipantRole.EnvironmentConstructor -> "EnvironmentConstructor"
    | ParticipantRole.EnvironmentFactory -> "EnvironmentFactory"
    | ParticipantRole.EnvironmentCall -> "EnvironmentCall"
    | ParticipantRole.EnvironmentDestination -> "EnvironmentDestination"
    | ParticipantRole.EnvironmentLayoutProof -> "EnvironmentLayoutProof"
    | ParticipantRole.EnvironmentSpace -> "EnvironmentSpace"
    | ParticipantRole.EnvironmentDeclarationInput -> "EnvironmentDeclarationInput"
    | ParticipantRole.EnvironmentAuthorityInput -> "EnvironmentAuthorityInput"
    | ParticipantRole.InitializationBinding -> "InitializationBinding"
    | ParticipantRole.InitializationValue -> "InitializationValue"
    | ParticipantRole.InitializationSpine -> "InitializationSpine"
    | ParticipantRole.InitializationEntry -> "InitializationEntry"
    | ParticipantRole.InitializationUse -> "InitializationUse"
    | ParticipantRole.InitializationScope -> "InitializationScope"
    | ParticipantRole.InitializationParent -> "InitializationParent"
    | ParticipantRole.InitializationPhase -> "InitializationPhase"
    | ParticipantRole.InitializationCaller -> "InitializationCaller"
    | ParticipantRole.InitializationCallee -> "InitializationCallee"
    | ParticipantRole.InitializationPremise -> "InitializationPremise"
    | _ -> "ParticipantRole"

// Share the backend typed-use census with target frame-field realization.
let private mentions = Lowering.typedValueMentions

/// The positions in `body` of every operation that mentions `name`.
let private positionsMentioning (body: MLIROp list) name : Result<int list, RealizationError> =
    body
    |> List.indexed
    |> chooseList (fun (index, operation) ->
        result {
            let! names = mentions operation
            return if List.contains name names then Some index else None
        })

/// Every operation of an inspected body, nested regions included, must be typed portable
/// vocabulary; the walk refuses opaque text and unknown containers.
let private requireTyped (body: MLIROp list) : Result<unit, RealizationError> =
    iterList (fun operation -> mentions operation |> Result.map ignore) body

// Compare the source integer with the signed observation at its declared width.
let private integerMatches bits (expected: bigint) = function
    | EnvironmentLLVM.Integer(width, observed) when width = bits ->
        let signed = bigint observed
        expected = signed || (observed < 0L && expected = signed + (1I <<< bits))
    | _ -> false

// Finite observation helpers shared by the closed array profiles. These inspect
// actual LLVM incidence, never source syntax or a replacement memory plan.
let private requireAcyclic incoming reason region : Result<unit, RealizationError> =
    let removeReady (remaining: Set<int>) =
        result {
            if remaining.IsEmpty then
                return None
            else
                let ready =
                    remaining
                    |> Set.filter (fun block ->
                        incoming block |> List.forall (fun parent -> not (remaining.Contains parent)))

                do! require (not ready.IsEmpty) reason
                return Some((), Set.difference remaining ready)
        }

    unfoldList removeReady region |> Result.map ignore

let private containsOperand root operand =
    let step (pending, seen) =
        match pending with
        | [] -> None
        | value :: rest when Set.contains value seen -> Some(false, (rest, seen))
        | value :: rest ->
            let children =
                match value with
                | EnvironmentLLVM.Aggregate values
                | EnvironmentLLVM.Expression(_, values) -> values
                | EnvironmentLLVM.Insert(previous, value, _) -> [ previous; value ]
                | EnvironmentLLVM.Extract(aggregate, indices) ->
                    EnvironmentLLVM.field indices aggregate
                    |> Option.map List.singleton
                    |> Option.defaultValue [ aggregate ]
                | _ -> []

            Some((value = root), (children @ rest, seen.Add value))

    List.unfold step ([ operand ], Set.empty) |> List.exists id

let private observedDominators (fn: EnvironmentLLVM.Function) : Result<(int -> int list) * Set<int> * Map<int, Set<int>>, RealizationError> =
    result {
        let predecessors target =
            fn.ControlFlow
            |> List.filter (fun block -> List.contains target block.Successors)
            |> List.map _.Index

        let blockSet = fn.ControlFlow |> List.map _.Index |> Set.ofList

        let initial =
            blockSet
            |> Seq.map (fun block -> block, if block = 0 then Set.singleton 0 else blockSet)
            |> Map.ofSeq

        let advance (held: Map<int, Set<int>>) =
            fn.ControlFlow
            |> foldList
                (fun updated block ->
                    result {
                        if block.Index = 0 then
                            return updated
                        else
                            let incoming = predecessors block.Index
                            do! require (not incoming.IsEmpty) "Observed array profile has a detached control block."

                            let common =
                                incoming |> List.map (fun parent -> held[parent]) |> List.reduce Set.intersect

                            return Map.add block.Index (common.Add block.Index) updated
                    })
                held

        let! steps =
            unfoldList
                (fun held ->
                    result {
                        let! next = advance held
                        return if next = held then None else Some(next, next)
                    })
                initial

        let dominators = (initial :: steps) |> List.last

        return predecessors, blockSet, dominators
    }

type Object = {
    Allocation: NodeId; Binding: NodeId; Initializer: NodeId; Ordinal: int
    Symbol: string; Entry: ProgramStorageEntry; Call: NodeId
    Constructor: NodeId; Factory: NodeId; Destination: NodeId
    Reservation: ObligationInfo
}

type OrderedRead = { Binding: NodeId; Use: NodeId; Phase: int; Function: string; Position: int }
type Call = { Site: NodeId; Function: string; Position: int; Callee: string; Object: string; Extent: int; Scalar: bigint; Bits: int }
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

/// A closed callback retains the original source function and the exact native
/// receiving position. This is correspondence, not a contract about foreign effects.
type ClosedCallbackCall =
    {
        Site: NodeId
        Caller: string
        Receiver: string
        Position: int
        Parameter: int
        Arity: int
        /// Source-plan case and anchor. None belongs only to a plain callback.
        OptionalConversion: (int * string) option
    }

/// The exact admitted source relation accompanies its existing receiving row
/// through final image observation; it supplies no independent lifetime policy.
type private ResultRetirementPlan = {
    Account: CallableAggregateResultRetirement
    Helper: string
    Call: ClosedCallbackCall
    CaseOrdinal: int
}

type ClosedCallbackPlan =
    private
        {
            Formation: NodeId
            Declaration: NodeId
            Implementation: NodeId
            Invocation: NodeId
            Import: NodeId
            Formal: NodeId
            Scope: NodeId
            Symbol: string
            Parameters: MLIRType list
            Results: MLIRType list
            ReceiverParameters: MLIRType list
            ReceiverResults: MLIRType list
            Hypothesis: BAREWire.Descriptors.ExternalExecutionHypothesis
            Extent: BoundaryCallbackExtent
            Registrations: BoundaryCallbackRegistration list
            Calls: ClosedCallbackCall list
            Memory: MemRefOp list
            Retirements: ResultRetirementPlan list
        }

/// Complete typed token correspondence, including an admitted Result release.
/// Allocator success is not established by this finite instruction inventory.
let closedCallbackMemory (plan: ClosedCallbackPlan) = plan.Memory

let internal closedCallbackCalls (plans: ClosedCallbackPlan list) =
    plans |> List.collect (fun plan ->
        plan.Calls |> List.map (fun call -> plan.Formation, plan.Invocation, plan.Symbol, call))

type ClosedCallbackEvidence =
    {
        Formation: int
        Declaration: int
        Implementation: int
        Invocation: int
        Import: int
        Formal: int
        Scope: int
        Symbol: string
        BitcodeSha256: string
        DataLayout: string
        Parameters: int list
        Result: int option
        Hypothesis: BAREWire.Descriptors.ExternalExecutionHypothesis
        Extent: string
        ExitBinding: int option
        SuccessStatus: int option
        Owner: int option
        Releases: string array
        Registrations: BoundaryCallbackRegistration array
        Calls: ClosedCallbackCall array
    }

type private OptionalResultTransport = {
    Returned: MLIROp
    HelperCall: MLIROp
    Release: MemRefOp
    Account: CallableAggregateResultRetirement
    Helper: string
}

/// A Result row owns the callee/caller bridge. A shared static construction or
/// an allocation opcode cannot authorize transport between function activations.
let private optionalTokenOrigin (input: BackEndInput) (construction: NodeId) (occurrence: NodeId)
        (owner: NodeId) (body: MLIROp list) (receiving: MLIROp) (actual: Val)
        (closedCode: (int * Val * string * MLIRType) option)
        (expectedRetirement: CallableAggregateResultRetirement option) =
    result {
        let! catalog = input.Catalog |> need "Optional result token lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let bytes = TMemRefStatic(1, TInt(IntWidth 8))
        do! require ((Integrity.check graph).IsEmpty)
                "Optional result token lacks a complete current source account."
        let! account =
            graph.Codata.CallableAggregateDependencies.TryFind occurrence
            |> need "Optional result token lacks its actual source dependency account."
        let results = account.Values |> List.filter (fun row -> row.Operation = CallableAggregateOperation.Result)
        match results with
        | [] ->
            do! require expectedRetirement.IsNone "A direct optional conversion invents a Result retirement."
            return owner, body, None // Existing case-specific direct SSA checks remain below.
        | [resultRow] ->
            do! require (List.contains construction resultRow.FormationInputs)
                    "Optional result token lost its exact source Result construction."
            let participant role group =
                resultRow.Participants |> List.filter (fun part -> part.Role = role && part.Ordinal = 0 && part.Group = group)
                |> only "Optional result token lost its exact ordered source participant."
                |> Result.map _.Node
            let application = resultRow.Occurrence
            let! retirement =
                match resultRow.ResultRetirement with
                | Some(Ok retirement) -> Ok retirement
                | Some(Error reason) -> Error ("Optional result retirement remains source-pending: " + reason)
                | None -> Error "Optional result retirement lacks its source-owned allocation and retirement relation."
            let! receiver =
                match receiving with
                | MLIROp.OptionalEntryCall(site, _, _, _) -> Ok site
                | _ -> Error "Optional result retirement lacks its exact typed receiving call."
            do! require (expectedRetirement = Some retirement && account.MemoryPolicy = Some retirement.Policy
                         && retirement.Application = application && retirement.Caller = owner
                         && retirement.Construction = construction && retirement.Actual = occurrence
                         && retirement.Receiver = receiver
                         && List.tryHead retirement.Uses = Some application && List.tryLast retirement.Uses = Some receiver
                         && List.contains occurrence retirement.Uses
                         && (retirement.Uses |> Set.ofList |> Set.count) = retirement.Uses.Length)
                    "Optional result retirement changed its current per-use source account or policy support."
            let! helper = participant ParticipantRole.Callee application
            let! returnBody = participant ParticipantRole.CalleeBody helper
            let! callee = participant ParticipantRole.Path application
            let! argument = participant ParticipantRole.CalleeArgument application
            let! formal = participant ParticipantRole.CalleeParameter application
            let! participantsMatch =
                result {
                    if resultRow.Aggregate <> application then
                        return false
                    else
                        let! siteParticipant = participant ParticipantRole.Site application
                        if siteParticipant <> application then
                            return false
                        else
                            let! implParticipant = participant ParticipantRole.CallableImplementation application
                            if implParticipant <> helper then
                                return false
                            else
                                let! ctorParticipant = participant ParticipantRole.AggregateConstructor application
                                return ctorParticipant = construction
                }
            do! require (participantsMatch
                         && resultRow.FormationInputs = [callee; argument; helper; formal; returnBody; construction] @ Option.toList resultRow.Value
                         && (resultRow.Tag |> Option.exists (fun tag -> tag.Constructor = construction))
                         && (match graph.Nodes.TryFind construction with Some {Kind = SemanticKind.DUConstruct _} -> true | _ -> false)
                         && graph.Codata.Escapes.TryFind construction = Some EscapeKind.EscapesViaReturn)
                    "Optional result token requires its exact returned DU construction and EscapesViaReturn fact."
            let representation = graph.Emission.Numeric.OccurrenceRepresentations.TryFind construction
            do! require (representation = graph.Emission.Numeric.OccurrenceRepresentations.TryFind application
                         && representation = graph.Emission.Numeric.OccurrenceRepresentations.TryFind occurrence
                         && (match representation with
                             | Some(Ok(ValueRepresentation.Union([(_, []); (_, [ValueRepresentation.CallableComponent(_, ValueRepresentation.Record([], Some([], 0, 1)))])], Some(1, 1, 1)))) -> true
                             | _ -> false))
                    "Optional result token requires all three complete one-byte source representations."
            let! helperPair =
                account.Symbols |> List.filter (fst >> (=) helper)
                |> only "Optional result token lacks its source-account helper symbol."
            let helperName = snd helperPair
            do! require (graph.Emission.Callable.Symbols.TryFind helper = Some helperName)
                    "Optional result token changed its source-account helper symbol."
            let! helperSymbol =
                Alex.CodeGeneration.CallableSymbols.tryBinding graph helper
                |> need "Optional result token lacks its rendered source-account helper symbol."
            let! helperBody =
                catalog.Units |> List.collect _.Definitions |> List.choose (fun definition ->
                    match definition.Operation with
                    | MLIROp.FuncOp(FuncDef(symbol, parameters, results, operations, _)) when
                        definition.Occurrence.Focus.Id = helper && symbol = helperSymbol
                        && parameters.IsEmpty && results = [bytes] -> Some(OperationStructure.flatten operations)
                    | _ -> None)
                |> only "Optional result token lacks its exact nullary typed helper definition."
            let! tokenSSA = Names.resultOf Alex.Target.TargetPlatform.CPU graph [helper] construction
            let token = { SSA = tokenSSA; Type = bytes }
            let returned = MLIROp.FuncOp(Return [token])
            do! require (List.tryLast helperBody = Some returned
                         && (helperBody |> List.filter (function MLIROp.FuncOp(Return _) -> true | _ -> false)) = [returned]
                         && (match graph.Nodes.TryFind helper with
                             | Some {Kind = SemanticKind.Lambda(_, sourceBody, _, _, _)} -> sourceBody = returnBody
                             | _ -> false))
                    "Optional result token lost its exact terminal helper Return."
            do! require (actual = { SSA = Names.value application 0; Type = bytes })
                    "Optional result token changed its exact caller result SSA."
            let calls = input.Operations |> OperationStructure.flatten |> List.choose (function
                | (MLIROp.FuncOp(FuncCall(results, symbol, arguments)) as operation) when symbol = helperSymbol ->
                    Some(operation, results, arguments)
                | _ -> None)
            let! call, results, arguments = calls |> only "Optional result token requires one static helper callsite."
            do! require (results = [actual] && arguments.IsEmpty)
                    "Optional result token changed its exact helper call result or arguments."
            let! bridge =
                match closedCode, receiving with
                | None, _ -> Ok []
                | Some(ordinal, code, symbol, signature), MLIROp.OptionalEntryCall(site, _, _, _) ->
                    result {
                        do! require (code = {SSA = Names.aggregateComponent site resultRow.Slot ordinal 14; Type = signature})
                                "Optional result callback changed its exact caller-local closed code."
                        let constant = MLIROp.FuncOp(FuncConstant(code.SSA, symbol, signature))
                        do! require ((body |> List.filter ((=) constant)).Length = 1)
                                "Optional result callback lost its exact caller-local closed code constant."
                        return [constant]
                    }
                | _ -> Error "Optional result callback lacks its original typed receiving call."
            let callPositions = body |> List.indexed |> List.choose (fun (position, operation) -> if operation = call then Some position else None)
            let receivingPositions = body |> List.indexed |> List.choose (fun (position, operation) -> if operation = receiving then Some position else None)
            do! require (match callPositions, receivingPositions with
                         | [call], [receiving] -> receiving = call + bridge.Length + 1
                                                && (body |> List.skip (call + 1) |> List.take bridge.Length) = bridge
                         | _ -> false)
                    "Optional result token has an intervening operation or repeated receiving use."
            let release = MemRefOp.Dealloc(actual.SSA, actual.Type)
            let releasePositions = body |> List.indexed |> List.choose (fun (position, operation) ->
                if operation = MLIROp.MemRefOp release then Some position else None)
            do! require (match receivingPositions, releasePositions with [receiver], [release] -> release = receiver + 1 | _ -> false)
                    "Optional result retirement lost its unique caller cleanup after the exact receiver."
            return
                helper, helperBody,
                Some {Returned = returned; HelperCall = call; Release = release; Account = retirement; Helper = helperSymbol}
        | _ -> return! Error "Environment artifact correspondence: Optional result token lacks its unique source Result relation."
    }

type private ConditionalOptionalVerified = {
    PresentSelected: BoundaryOptionalEntry
    PresentClaim: ObligationInfo
    PresentModel: OptionalEntryArgumentConversionModel
    ExpectedCode: Val
    SomeMemory: MemRefOp list
    SomeScope: SSA list * MLIROp list * MLIROp * MLIROp list
    AbsentSelected: BoundaryOptionalEntry
    AbsentClaim: ObligationInfo
    AbsentModel: OptionalEntryAbsenceArgumentConversionModel
    Absence: BoundaryCallbackAbsence
    NoneMemory: MemRefOp list
    NoneScope: SSA list * MLIROp list * MLIROp * MLIROp list
    CallerSymbol: string
    Position: int
    CallResults: Val list
}

let private validateConditionalOptionalSelection (input: BackEndInput) (graph: Revision)
        (call: BoundaryCall) (ordinal: int) (operand: BoundaryOperand) : Result<ConditionalOptionalVerified, RealizationError> =
    result {
        let! catalog = input.Catalog |> need "Conditional optional-entry lacks its current source catalog."
        let! (selection, tagProjection, selectedRow, whenTrueIsSome, (presentSelected, presentClaim, presentModel), (absentSelected, absentClaim, absentModel, absence)) =
            BoundaryAbi.optionalEntryConditionalAt graph call ordinal operand
        do! require (presentModel.ResultRetirement.IsNone && absentModel.ResultRetirement.IsNone)
                "Conditional optional-entry token does not admit Result retirement."
        let someNode = graph.Nodes[presentModel.Construction]
        let! someRow =
            match Alex.Patterns.CallableAggregatePatterns.validateOperation graph someNode.Id someNode.Kind with
            | Ok rows -> rows |> only "Optional callback token requires one current source component."
            | Error diagnostic -> Error ("Optional callback token: " + diagnostic.Message)
        let nativePayload = ValueRepresentation.CallableComponent(someRow.Slot, ValueRepresentation.Record([], Some([], 0, 1)))
        do! require
                (someRow.Operation = CallableAggregateOperation.Construct && someRow.Aggregate = presentModel.Construction
                 && someRow.Value = Some presentModel.Payload
                 && (match graph.Emission.Numeric.OccurrenceRepresentations.TryFind presentModel.Construction with
                     | Some(Ok(ValueRepresentation.Union([(_, []); (_, [payload])], Some(1, 1, 1)))) -> payload = nativePayload
                     | _ -> false))
                "Optional callback token requires its exact published one-byte tag and zero-byte native payload."
        do! require
                (match graph.Emission.Numeric.OccurrenceRepresentations.TryFind absentModel.Construction with
                 | Some(Ok(ValueRepresentation.Union([(_, []); (_, [ValueRepresentation.CallableComponent(_, ValueRepresentation.Record([], Some([], 0, 1)))])], Some(1, 1, 1)))) -> true
                 | _ -> false)
                "Optional absence token requires its exact published one-byte tag and zero-byte native payload."
        let! _, symbol, signature =
            Alex.Patterns.FunctionPointerPatterns.closedFunctionAddress graph presentModel.Formation
        let expectedCode = { SSA = Names.aggregateComponent call.Site selectedRow.Slot ordinal 14; Type = signature }
        let candidates =
            catalog.Units
            |> List.collect _.Definitions
            |> List.choose (fun definition ->
                match definition.Operation with
                | MLIROp.FuncOp(FuncDef(callerSymbol, _, _, rawBody, _))
                | MLIROp.NoUnwindFunction(FuncDef(callerSymbol, _, _, rawBody, _)) ->
                    Some(definition.Occurrence.Focus.Id, callerSymbol, OperationStructure.flatten rawBody)
                | _ -> None)
            |> List.collect (fun (owner, callerSymbol, flattenedBody) ->
                flattenedBody
                |> List.indexed
                |> List.choose (fun (position, operation) ->
                    match operation with
                    | (MLIROp.OptionalEntryCall(site, arguments, slots, callResults)
                      | MLIROp.BoundaryBufferCall(site, arguments, slots, _, callResults)) when
                        site = call.Site && arguments.Length = call.Arguments.Length ->
                        match slots |> List.filter (fun s -> s.Ordinal = ordinal), List.tryItem ordinal arguments with
                        | [slot], Some actual ->
                            Some(owner, callerSymbol, flattenedBody, position, operation, actual, slot, callResults)
                        | _ -> None
                    | _ -> None))
        let! owner, callerSymbol, flattenedBody, position, operation, actual, slot, callResults =
            candidates |> only "Conditional optional-entry token lacks its unique original typed call use."
        let! tagVal =
            match slot.Choice with
            | OptionalEntrySlotChoice.Conditional(actualSelection, tagVal, whenTrueArm, whenFalseArm) ->
                result {
                    let presentArm, absentArm =
                        if whenTrueIsSome then whenTrueArm, whenFalseArm
                        else whenFalseArm, whenTrueArm
                    do! require
                            (actualSelection = selection
                             && presentArm = { CaseOrdinal = 1; Claim = presentSelected.Obligation; Code = Some expectedCode }
                             && absentArm = { CaseOrdinal = 0; Claim = absentSelected.Obligation; Code = None })
                            "Conditional optional-entry slot changed its exact selection, arm claims or caller-local closed code."
                    return tagVal
                }
            | _ -> Error "Environment artifact correspondence: Conditional optional-entry slot lost its conditional choice."
        let codeConstant = MLIROp.FuncOp(FuncConstant(expectedCode.SSA, symbol, signature))
        do! require ((flattenedBody |> List.filter ((=) codeConstant)).Length = 1)
                "Conditional optional-entry callback lost its exact caller-local closed code constant."
        let bytes = TMemRefStatic(1, TInt(IntWidth 8))
        let! selectionValues = Names.valuesOf Alex.Target.TargetPlatform.CPU graph [owner] selection
        let! selectedToken =
            selectionValues
            |> List.tryHead
            |> need "Conditional optional-entry token lacks its selection SSA."
        do! require (actual = { SSA = selectedToken; Type = bytes }
                     && Ok actual.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt graph operand.Actual)
                "Conditional optional-entry token changed its original selection SSA or source argument type."
        let! condSSA, thenOps, elseOps, ifOp =
            flattenedBody
            |> List.choose (function
                | MLIROp.SCFOp(SCFOp.If(condSSA, thenOps, Some elseOps, Some(ifResSSA, ifResTy)) as ifOp)
                    when ifResSSA = selectedToken && ifResTy = bytes ->
                    Some(condSSA, thenOps, elseOps, ifOp)
                | _ -> None)
            |> only "Conditional optional-entry token lacks its unique typed selection branch."
        do! require ((flattenedBody |> List.filter ((=) (MLIROp.SCFOp ifOp))).Length = 1)
                "Conditional optional-entry token duplicated its typed selection branch."
        let someBranchOps, noneBranchOps =
            if whenTrueIsSome then OperationStructure.flatten thenOps, OperationStructure.flatten elseOps
            else OperationStructure.flatten elseOps, OperationStructure.flatten thenOps
        let checkBranch construction tagByte branchOps label =
            result {
                let! token = Names.resultOf Alex.Target.TargetPlatform.CPU graph [owner] construction
                let tag, view, index = Names.value construction 1, Names.value construction 2, Names.value construction 3
                let memory =
                    [MemRefOp.AllocStatic(token, bytes, None)
                     MemRefOp.ReinterpretCast(view, token, 0, 1, bytes, bytes)
                     MemRefOp.StoreAligned(tag, view, [index], TInt(IntWidth 8), bytes, 1)]
                let yieldOp = MLIROp.SCFOp(SCFOp.Yield [token, bytes])
                let constants =
                    [MLIROp.ArithOp(ArithOp.ConstI(tag, tagByte, TInt(IntWidth 8)))
                     MLIROp.ArithOp(ArithOp.ConstI(index, 0I, TIndex))
                     yieldOp]
                for expected in (memory |> List.map MLIROp.MemRefOp) @ constants do
                    do! require ((branchOps |> List.filter ((=) expected)).Length = 1
                                 && (flattenedBody |> List.filter ((=) expected)).Length = 1)
                            (label + " token changed its exact allocation, tag, view, offset, extent, aligned store or branch yield.")
                do! require (List.tryLast branchOps = Some yieldOp)
                        (label + " token lost its terminal branch yield.")
                return [token; tag; view; index], memory, constants
            }
        let! someProtectedLocal, someBranchMemory, someBranchConstants =
            checkBranch presentModel.Construction 1I someBranchOps "Optional callback"
        let! noneProtectedLocal, noneBranchMemory, noneBranchConstants =
            checkBranch absentModel.Construction 0I noneBranchOps "Optional absence"
        let! tagSSAs = Names.valuesOf Alex.Target.TargetPlatform.CPU graph [owner] tagProjection
        do! require (tagSSAs.Length >= 3) "Conditional optional-entry tag read lacks its three SSA slots."
        let castSSA, zeroSSA, rawTagSSA = tagSSAs[0], tagSSAs[1], tagSSAs[2]
        let tagMemory =
            [MemRefOp.ReinterpretCast(castSSA, selectedToken, 0, 1, bytes, bytes)
             MemRefOp.LoadAligned(rawTagSSA, castSSA, [zeroSSA], TInt(IntWidth 8), bytes, 1)]
        let! meetOps, expectedTagSSA, expectedTagTy =
            match Alex.Traversal.TransferTypes.meetFor graph tagProjection tagProjection with
            | Some(meet, adapted) ->
                result {
                    let! meetOperation = Alex.XParsec.PSGCombinators.meetOp meet adapted rawTagSSA
                    return [meetOperation], adapted, TInt(IntWidth meet.To)
                }
            | None -> Ok([], rawTagSSA, TInt(IntWidth 8))
        do! require (tagVal = { SSA = expectedTagSSA; Type = expectedTagTy }
                     && Ok expectedTagTy = Alex.CodeGeneration.TypeMapping.valueTypeAt graph tagProjection)
                "Conditional optional-entry tag read changed its exact adapted SSA or carrier."
        let tagConstants = MLIROp.ArithOp(ArithOp.ConstI(zeroSSA, 0I, TIndex)) :: meetOps
        for expected in (tagMemory |> List.map MLIROp.MemRefOp) @ tagConstants do
            do! require ((flattenedBody |> List.filter ((=) expected)).Length = 1)
                    "Conditional optional-entry tag read changed its exact cast, zero index, aligned load or width adaptation."
        let sharedProtected =
            [selectedToken; castSSA; zeroSSA; rawTagSSA]
            @ (if expectedTagSSA = rawTagSSA then [] else [expectedTagSSA])
        let someProtected = someProtectedLocal @ sharedProtected
        let noneProtected = noneProtectedLocal @ sharedProtected
        do! require (not (List.contains condSSA someProtected) && not (List.contains condSSA noneProtected))
                "Conditional optional-entry predicate depends on a protected token value."
        return
            { PresentSelected = presentSelected
              PresentClaim = presentClaim
              PresentModel = presentModel
              ExpectedCode = expectedCode
              SomeMemory = someBranchMemory @ tagMemory
              SomeScope = (someProtected, someBranchConstants @ [MLIROp.SCFOp ifOp] @ tagConstants, operation, flattenedBody)
              AbsentSelected = absentSelected
              AbsentClaim = absentClaim
              AbsentModel = absentModel
              Absence = absence
              NoneMemory = noneBranchMemory @ tagMemory
              NoneScope = (noneProtected, noneBranchConstants @ [MLIROp.SCFOp ifOp] @ tagConstants, operation, flattenedBody)
              CallerSymbol = callerSymbol
              Position = position
              CallResults = callResults }
    }

let private prepareClosedCallbackPlans (input: BackEndInput) =
    result {
        let! catalog = input.Catalog |> need "Closed callback lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let boundary = graph.Emission.Boundary

        do! BoundaryAdmission.validateEntryArguments graph

        let definitions =
            catalog.Units
            |> List.collect _.Definitions
            |> List.choose (fun row ->
                match row.Operation with
                | MLIROp.FuncOp(FuncDef(symbol, parameters, results, body, _))
                | MLIROp.NoUnwindFunction(FuncDef(symbol, parameters, results, body, _)) ->
                    Some(row.Occurrence.Focus.Id, symbol, parameters, results, body |> List.collect (Catalog.flatten >> Seq.toList))
                | _ -> None)

        let! entryGroups =
            boundary.ClosedEntries
            |> Map.toList
            |> collectList (fun (formation, entry) ->
                result {
                    let! optionalUses =
                        boundary.Calls.Values |> Seq.toList |> collectList (fun call ->
                            call.Arguments |> List.mapi (fun ordinal operand -> ordinal, operand)
                            |> chooseList (fun (ordinal, operand) ->
                                let checkModel (model: OptionalEntryArgumentConversionModel) =
                                    result {
                                        let invocation = boundary.CallbackInvocations[model.Invocation]
                                        do! require (model.Formation = formation && model.Call = call.Site && invocation.Identity = model.Invocation
                                                     && model.Parameter = ordinal && invocation.Parameter = ordinal
                                                     && invocation.Import = call.Import && invocation.Formal = operand.Formal
                                                     && invocation.Extent = BoundaryCallbackExtent.DuringCall)
                                                "Optional callback changed its exact per-use invocation, import or ordinal."
                                        return Some(model.Invocation, (call.Site, ordinal))
                                    }
                                match operand.OptionalEntry with
                                | Some (BoundaryOptionalEntryChoice.Direct selected) when selected.Formation = Some formation ->
                                    result {
                                        let! _, _, model =
                                            BoundaryAbi.optionalEntryConversionAt graph call ordinal operand
                                        return! checkModel model
                                    }
                                | Some (BoundaryOptionalEntryChoice.Conditional _) ->
                                    result {
                                        let! _, _, _, _, (selected, _, model), _ =
                                            BoundaryAbi.optionalEntryConditionalAt graph call ordinal operand
                                        if selected.Formation = Some formation then return! checkModel model else return None
                                    }
                                | _ -> Ok None))
                    let plainUse =
                        boundary.Calls.Values |> Seq.exists (fun call ->
                            call.Arguments |> List.exists (fun operand ->
                                operand.OptionalEntry.IsNone && entry.Transport.Contains operand.Actual
                                && (match operand.Abi with BoundaryScalar.Entry _ -> true | _ -> false)))
                    if optionalUses.IsEmpty || plainUse then
                        do! require (optionalUses |> List.forall (fst >> (=) entry.Invocation))
                                "A non-optional closed callback cannot share different receiving invocation contracts."
                        return [formation, entry, entry.Invocation, None]
                    else
                        let witness = boundary.CallbackInvocations[entry.Invocation]
                        do! require (witness.Extent = BoundaryCallbackExtent.DuringCall && entry.Registrations.IsEmpty)
                                "Shared optional callback requires its common during-call ABI witness."
                        return!
                            optionalUses |> List.groupBy fst |> mapList (fun (identity, uses) ->
                                result {
                                    let invocation = boundary.CallbackInvocations[identity]
                                    do! require (invocation.Signature = witness.Signature
                                                 && invocation.Extent = BoundaryCallbackExtent.DuringCall)
                                            "Shared optional callback invocation disagrees with its common native ABI or extent."
                                    return formation, entry, identity, Some(uses |> List.map snd |> Set.ofList)
                                })
                })

        return!
            entryGroups
            |> mapList (fun (formation, entry, invocationIdentity, optionalUses) ->
                result {
                    let! invocation =
                        boundary.CallbackInvocations.TryFind invocationIdentity
                        |> need "Closed callback lacks its receiving contract."

                    let! imported =
                        boundary.Imports.TryFind invocation.Import
                        |> need "Closed callback lacks its exact receiving import."

                    let! signature =
                        BoundaryAbi.tryCallbackSignatureTypeAt graph invocation.Identity
                        |> Result.mapError (fun reason -> "Environment artifact correspondence: " + reason)

                    let! parameters, results =
                        match signature with
                        | TFunc(parameters, results) -> Ok(parameters, results)
                        | _ -> Error "Closed callback signature is not a function."

                    let! owner, symbol, actualParameters, actualResults, _ =
                        definitions
                        |> List.filter (fun (owner, _, _, _, _) -> owner = entry.Implementation)
                        |> only "Closed callback lacks its unique original definition."

                    let! carrier =
                        graph.Emission.Callable.Carriers.TryFind formation
                        |> need "Closed callback lacks its source parameter account."

                    let nativeFormals =
                        entry.Formals
                        |> List.filter (fun formal -> not (carrier.OmittedParameters.Contains formal))

                    do! require
                            (formation = entry.Formation
                             && entry.Lifetime.Binding = entry.Declaration
                             && entry.Lifetime.Implementation = owner
                             && nativeFormals.Length = parameters.Length
                             && actualParameters = (parameters |> List.mapi (fun ordinal ty -> Arg ordinal, ty))
                             && actualResults = results)
                            "Closed callback definition changed its original identity or full native signature."

                    let all = input.Operations |> List.collect (Catalog.flatten >> Seq.toList)

                    let codeAt role occurrence =
                        all
                        |> List.choose (function
                            | MLIROp.FuncOp(FuncConstant((V(node, _) as value), name, ty)) when
                                node = NodeId.value occurrence && name = symbol && ty = signature -> Some value
                            | _ -> None)
                        |> only $"Closed callback lacks its unique exact typed {role}."

                    let! originalCode = codeAt "formation" formation
                    let expectedMemory = ResizeArray<MemRefOp>()
                    let optionalTokenScopes = ResizeArray<SSA list * MLIROp list * MLIROp * MLIROp list>()

                    let optionalToken (call: BoundaryCall) (argument: BoundaryOperand) (model: OptionalEntryArgumentConversionModel) =
                        result {
                            let node = graph.Nodes[model.Construction]
                            let! row =
                                match Alex.Patterns.CallableAggregatePatterns.validateOperation graph node.Id node.Kind with
                                | Ok rows -> rows |> only "Optional callback token requires one current source component."
                                | Error diagnostic -> Error ("Optional callback token: " + diagnostic.Message)
                            let nativePayload = ValueRepresentation.CallableComponent(row.Slot, ValueRepresentation.Record([], Some([], 0, 1)))
                            do! require
                                    (row.Operation = CallableAggregateOperation.Construct && row.Aggregate = model.Construction
                                     && row.Value = Some model.Payload && model.Formation = formation
                                     && (match graph.Emission.Numeric.OccurrenceRepresentations.TryFind model.Construction with
                                         | Some(Ok(ValueRepresentation.Union([(_, []); (_, [payload])], Some(1, 1, 1)))) -> payload = nativePayload
                                         | _ -> false))
                                    "Optional callback token requires its exact published one-byte tag and zero-byte native payload."
                            let! owner, body, operation, actual, code =
                                definitions |> List.collect (fun (owner, _, _, _, body) ->
                                    body |> List.choose (function
                                        | ((MLIROp.OptionalEntryCall(site, arguments, slots, _)
                                           | MLIROp.BoundaryBufferCall(site, arguments, slots, _, _)) as operation) when site = call.Site ->
                                            match List.tryItem invocation.Parameter arguments,
                                                  slots |> List.filter (fun slot -> slot.Ordinal = invocation.Parameter) with
                                            | Some actual, [{Choice = OptionalEntrySlotChoice.Direct ({Code = Some code} as arm)}]
                                                when (match argument.OptionalEntry with Some (BoundaryOptionalEntryChoice.Direct selected) -> arm.Claim = selected.Obligation | _ -> false)
                                                     && arm.CaseOrdinal = 1 && code.Type = signature ->
                                                Some(owner, body, operation, actual, code)
                                            | _ -> None
                                        | _ -> None))
                                |> only "Optional callback token lacks its unique original typed call use."
                            let! memoryOwner, memoryBody, transport =
                                optionalTokenOrigin input model.Construction argument.Actual owner body operation actual
                                    (Some(invocation.Parameter, code, symbol, signature)) model.ResultRetirement
                            do! require (transport.IsSome || code = {SSA = originalCode; Type = signature})
                                    "Optional callback token changed its original closed code."
                            let! token = Names.resultOf Alex.Target.TargetPlatform.CPU graph [memoryOwner] model.Construction
                            let tag, view, index = Names.value model.Construction 1, Names.value model.Construction 2, Names.value model.Construction 3
                            let bytes = TMemRefStatic(1, TInt(IntWidth 8))
                            do! require ((transport.IsSome || actual = {SSA = token; Type = bytes})
                                         && Ok actual.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt graph argument.Actual)
                                    "Optional callback token changed its original construction SSA or source argument type."
                            let memory =
                                [MemRefOp.AllocStatic(token, bytes, None)
                                 MemRefOp.ReinterpretCast(view, token, 0, 1, bytes, bytes)
                                 MemRefOp.StoreAligned(tag, view, [index], TInt(IntWidth 8), bytes, 1)]
                            let constants =
                                [MLIROp.ArithOp(ArithOp.ConstI(tag, 1I, TInt(IntWidth 8)))
                                 MLIROp.ArithOp(ArithOp.ConstI(index, 0I, TIndex))]
                            for expected in (memory |> List.map MLIROp.MemRefOp) @ constants do
                                do! require ((memoryBody |> List.filter ((=) expected)).Length = 1)
                                        "Optional callback token changed its exact allocation, tag, view, offset, extent or aligned store."
                            memory |> List.iter expectedMemory.Add
                            match transport with
                            | None -> optionalTokenScopes.Add([token; tag; view; index], constants, operation, body)
                            | Some transport ->
                                expectedMemory.Add transport.Release
                                let protectedValues = [token; tag; view; index; actual.SSA]
                                optionalTokenScopes.Add(protectedValues, constants @ [transport.Returned], operation, memoryBody)
                                optionalTokenScopes.Add(protectedValues, [transport.HelperCall; MLIROp.MemRefOp transport.Release], operation, body)
                            return code.SSA, transport
                        }

                    let recordToken (projection: CallableAggregateValue) =
                        result {
                            let! construction =
                                match projection.FormationInputs with
                                | [construction; selected] when selected = formation -> Ok construction
                                | _ -> Error "Closed callback record token lost its exact source construction."
                            let node = graph.Nodes[construction]
                            let! constructed =
                                match Alex.Patterns.CallableAggregatePatterns.validateOperation graph construction node.Kind with
                                | Ok rows -> rows |> only "Closed callback record token requires one current component."
                                | Error error -> Error ("Closed callback record token: " + error.Message)
                            let! representation =
                                match graph.Emission.Numeric.OccurrenceRepresentations.TryFind construction with
                                | Some (Ok rep) -> Ok rep
                                | _ -> Error "Environment artifact correspondence: Closed callback record token lacks its settled data layout."
                            let! logicalType = Alex.CodeGeneration.TypeMapping.representationType representation
                            do! require
                                    (match node.Kind, representation, constructed.Alternatives with
                                     | SemanticKind.RecordExpr([(_, actual)], None),
                                       ValueRepresentation.Record([(_, ValueRepresentation.CallableComponent(slot, ValueRepresentation.Record([], Some([], 0, 1))))], Some([0], 0, 1)),
                                       [alternative] ->
                                         actual = formation && slot = projection.Slot && constructed.Slot = slot &&
                                         constructed.Value = Some formation && constructed.SelectedAlternative = Some 0 &&
                                         constructed.Bytes = 0 && constructed.Alignment = 1 &&
                                         alternative.Formation = formation && alternative.EnvironmentValue.IsNone &&
                                         alternative.EnvironmentPlacement.IsNone && alternative.Adapter.IsNone
                                     | _ -> false)
                                    "Closed callback record token requires its exact zero-byte singleton native layout."
                            let! wrapperFormal =
                                graph.SourceReadings.BindingUses.TryFind projection.Aggregate
                                |> Option.filter (fun useRow ->
                                    match graph.Nodes.TryFind projection.Aggregate with
                                    | Some { Kind = SemanticKind.VarRef(_, Some binding) } -> binding = useRow.Binding
                                    | _ -> false)
                                |> Option.map _.Binding
                                |> need "Closed callback record token lacks its exact source wrapper formal read."
                            let! wrapperOwner, wrapper, wrapperParameters, _, wrapperBody =
                                definitions
                                |> List.filter (fun (owner, _, _, _, body) ->
                                    match graph.Nodes[owner].Kind with
                                    | SemanticKind.Lambda([(_, _, formal)], _, [], _, _) ->
                                        formal = wrapperFormal &&
                                        (body |> List.exists (function
                                            | MLIROp.FuncOp(FuncConstant(V(site, _), _, _)) -> site = NodeId.value projection.Occurrence
                                            | _ -> false))
                                    | _ -> false)
                                |> only "Closed callback record token lacks its exact source wrapper formal."
                            let token = Names.value construction 0
                            let tokenType = TMemRefStatic(0, TInt(IntWidth 8))
                            let allocation = MemRefOp.AllocStatic(token, tokenType, None)
                            let! _, _, _, _, callerBody =
                                definitions
                                |> List.filter (fun (_, _, _, _, body) -> List.contains (MLIROp.MemRefOp allocation) body)
                                |> only "Closed callback record token lacks its exact zero-byte allocation."
                            do! require
                                    (wrapperParameters = [Arg 0, logicalType] || wrapperParameters = [Arg 0, tokenType])
                                    "Closed callback record token changed its typed wrapper formal."
                            let! actualCall, sourceCall =
                                callerBody
                                |> List.choose (function
                                    | MLIROp.FuncOp(FuncCall([callResult], name, [argument])) when
                                        name = wrapper && argument.SSA = token && argument.Type = logicalType ->
                                            match callResult.SSA with
                                            | V(site, _) -> Some(MLIROp.FuncOp(FuncCall([callResult], name, [argument])), NodeId site)
                                            | _ -> None
                                    | _ -> None)
                                |> only "Closed callback record token changed its typed source wrapper call use."
                            do! require
                                    (match graph.Nodes.TryFind sourceCall with
                                     | Some { Kind = SemanticKind.Application(callee, [actual]) } when
                                         actual = construction ||
                                         (match graph.Nodes.TryFind actual, graph.SourceReadings.BindingUses.TryFind actual with
                                          | Some { Kind = SemanticKind.VarRef(_, Some binding) }, Some useRow when
                                              binding = useRow.Binding && useRow.Class = SourceBindingClass.ImmutableValue ->
                                              graph.Nodes.TryFind binding
                                              |> Option.exists (fun binding ->
                                                  match binding.Kind with
                                                  | SemanticKind.Binding(_, false, false, _) -> binding.Children = [construction]
                                                  | _ -> false)
                                          | _ -> false) ->
                                         graph.SourceReadings.BindingUses.TryFind callee
                                         |> Option.exists (fun useRow ->
                                             graph.Nodes.TryFind useRow.Binding
                                             |> Option.exists (fun binding -> binding.Children = [wrapperOwner]))
                                     | _ -> false)
                                    "Closed callback record token lacks its exact source wrapper call."
                            // A bounded token reference check over typed portable operations.
                            // Structured containers strip child bodies (which appear separately in
                            // callerBody/wrapperBody) while checking container header operands.
                            do! requireTyped callerBody
                            do! requireTyped wrapperBody
                            let shallowMentions = function
                                | MLIROp.SCFOp(SCFOp.If(cond, _, _, res)) -> mentions (MLIROp.SCFOp(SCFOp.If(cond, [], None, res)))
                                | MLIROp.SCFOp(SCFOp.While _) -> mentions (MLIROp.SCFOp(SCFOp.While([], [])))
                                | MLIROp.SCFOp(SCFOp.For(iv, lo, hi, step, _)) -> mentions (MLIROp.SCFOp(SCFOp.For(iv, lo, hi, step, [])))
                                | MLIROp.SCFOp(SCFOp.IndexSwitch(arg, _, _, res)) -> mentions (MLIROp.SCFOp(SCFOp.IndexSwitch(arg, [], [], res)))
                                | MLIROp.Block(label, _) -> mentions (MLIROp.Block(label, []))
                                | MLIROp.Region _ -> Ok []
                                | operation -> mentions operation
                            let referencing target (body: MLIROp list) =
                                body |> filterList (fun operation ->
                                    result {
                                        let! mentioned = shallowMentions operation
                                        return List.contains target mentioned
                                    })
                            let! callerRefs = referencing token callerBody
                            let! wrapperRefs = referencing (Arg 0) wrapperBody
                            do! require
                                    ((callerBody |> List.filter ((=) actualCall) |> List.length) = 1 &&
                                     callerRefs = [MLIROp.MemRefOp allocation; actualCall] &&
                                     wrapperRefs.IsEmpty)
                                    "Closed callback record token has an extra or unsupported typed use or escape."
                            expectedMemory.Add allocation
                        }

                    let receivingCode actual =
                        match graph.Nodes.TryFind actual with
                        | Some { Kind = SemanticKind.FieldGet _ } ->
                            result {
                                let! projection =
                                    graph.Emission.Callable.AggregateValues.TryFind actual
                                    |> Option.defaultValue []
                                    |> List.filter (fun row -> row.Operation = CallableAggregateOperation.Project)
                                    |> only "Closed callback lacks its exact source-published projection."

                                do! require
                                        (projection.Occurrence = actual
                                         && (match projection.FormationInputs, projection.Alternatives with
                                             | [_; selected], [alternative] ->
                                                 selected = formation && alternative.Formation = formation && alternative.Carrier = formation
                                             | _ -> false))
                                        "Closed callback projection changed its original formation."

                                let! code = codeAt "projection" actual
                                do! recordToken projection
                                return code
                            }
                        | Some { Kind = (SemanticKind.TupleGet _ | SemanticKind.DUEliminate _) } ->
                            Error "Closed callback transport requires the supported source record-field profile."
                        | Some _ -> Ok originalCode
                        | None -> Error "Closed callback receiving operand is absent from the current source revision."

                    let! callsAndRetirements =
                        boundary.Calls
                        |> Map.toList
                        |> chooseList (fun (site, call) ->
                            if call.Import <> invocation.Import
                               || (optionalUses |> Option.exists (fun uses -> not (uses.Contains(site, invocation.Parameter)))) then
                                Ok None
                            else
                                result {
                                    let! argument =
                                        call.Arguments
                                        |> List.tryItem invocation.Parameter
                                        |> need "Closed callback receiving ordinal is missing."

                                    if not (entry.Transport.Contains argument.Actual) then
                                        return None
                                    else
                                        do! require
                                                (argument.Abi = BoundaryScalar.Entry invocation.Identity)
                                                "Closed callback receiving operand changed its source contract."

                                        match argument.OptionalEntry with
                                        | Some (BoundaryOptionalEntryChoice.Conditional _) ->
                                            let! verified = validateConditionalOptionalSelection input graph call invocation.Parameter argument
                                            do! require
                                                    (verified.PresentModel.Formation = formation
                                                     && verified.PresentSelected.Formation = Some formation
                                                     && verified.PresentModel.Invocation = invocation.Identity
                                                     && verified.PresentModel.Call = site
                                                     && verified.PresentModel.Parameter = invocation.Parameter
                                                     && invocation.Import = call.Import
                                                     && invocation.Extent = BoundaryCallbackExtent.DuringCall
                                                     && Ok (List.map (fun (value: Val) -> value.Type) verified.CallResults) = BoundaryAbi.resultsIn boundary imported)
                                                    "Optional callback changed its retained source formation or during-call signature."
                                            verified.SomeMemory |> List.iter expectedMemory.Add
                                            optionalTokenScopes.Add verified.SomeScope
                                            return
                                                Some(
                                                    { Site = site
                                                      Caller = verified.CallerSymbol
                                                      Receiver = imported.Symbol
                                                      Position = verified.Position
                                                      Parameter = invocation.Parameter
                                                      Arity = call.Arguments.Length
                                                      OptionalConversion = Some(1, verified.PresentClaim.Id) },
                                                    None)
                                        | _ ->
                                            let! conversion, code, transport =
                                                match argument.OptionalEntry with
                                                | None ->
                                                    result {
                                                        let! code = receivingCode argument.Actual
                                                        return None, code, None
                                                    }
                                                | Some _ ->
                                                    result {
                                                        let! selected, claim, model =
                                                            BoundaryAbi.optionalEntryConversionAt graph call invocation.Parameter argument
                                                        do! require (model.Formation = formation && selected.Formation = Some formation
                                                                     && model.Invocation = invocation.Identity && model.Call = site
                                                                     && model.Parameter = invocation.Parameter && invocation.Import = call.Import)
                                                                "Optional callback changed its retained source formation."
                                                        let! code, transport = optionalToken call argument model
                                                        return Some(selected.CaseOrdinal, claim.Id), code, transport
                                                    }

                                            let! candidates =
                                                definitions
                                                |> collectList (fun (_, caller, _, _, body) ->
                                                    body
                                                    |> List.indexed
                                                    |> chooseList (fun (position, operation) ->
                                                        match operation with
                                                        | MLIROp.FuncOp(FuncCall(results, receiver, arguments)) when
                                                            conversion.IsNone && receiver = imported.Symbol && arguments.Length = call.Arguments.Length
                                                            ->
                                                            match List.tryItem invocation.Parameter arguments with
                                                            | Some actual when actual.SSA = code && actual.Type = signature ->
                                                                result {
                                                                    do! require
                                                                            (match invocation.Extent, results with
                                                                             | BoundaryCallbackExtent.DuringCall, _ -> true
                                                                             | BoundaryCallbackExtent.ProcessExit _, [callResult] -> callResult.Type = TInt(IntWidth 32)
                                                                             | BoundaryCallbackExtent.Retained _, _ -> true
                                                                             | _ -> false)
                                                                            "Process-exit callback registration changed its signed32 result carrier."
                                                                    return
                                                                        Some
                                                                            {
                                                                                Site = site
                                                                                Caller = caller
                                                                                Receiver = receiver
                                                                                Position = position
                                                                                Parameter = invocation.Parameter
                                                                                Arity = arguments.Length
                                                                                OptionalConversion = None
                                                                            }
                                                                }
                                                            | _ -> Ok None
                                                        | MLIROp.BoundaryBufferCall(actualSite, arguments, _, _, results) when
                                                            conversion.IsNone && actualSite = site && arguments.Length = call.Arguments.Length
                                                            ->
                                                            match List.tryItem invocation.Parameter arguments with
                                                            | Some actual when actual.SSA = code && actual.Type = signature ->
                                                                result {
                                                                    do! require
                                                                            (match invocation.Extent, results with
                                                                             | BoundaryCallbackExtent.DuringCall, _ -> true
                                                                             | BoundaryCallbackExtent.ProcessExit _, [callResult] -> callResult.Type = TInt(IntWidth 32)
                                                                             | BoundaryCallbackExtent.Retained _, _ -> true
                                                                             | _ -> false)
                                                                            "Process-exit callback registration changed its signed32 result carrier."
                                                                    return
                                                                        Some
                                                                            {
                                                                                Site = site
                                                                                Caller = caller
                                                                                Receiver = imported.Symbol
                                                                                Position = position
                                                                                Parameter = invocation.Parameter
                                                                                Arity = arguments.Length
                                                                                OptionalConversion = None
                                                                            }
                                                                }
                                                            | _ -> Ok None
                                                        | (MLIROp.OptionalEntryCall(actualSite, arguments, slots, results)
                                                          | MLIROp.BoundaryBufferCall(actualSite, arguments, slots, _, results)) when
                                                            actualSite = site && conversion.IsSome
                                                            && arguments.Length = call.Arguments.Length ->
                                                            result {
                                                                let! selected =
                                                                    match argument.OptionalEntry with
                                                                    | Some (BoundaryOptionalEntryChoice.Direct entry) -> Ok entry
                                                                    | _ -> Error "Conditional optional-entry artifact has no admitted direct conversion."
                                                                let expected = slots |> List.filter (fun slot -> slot.Ordinal = invocation.Parameter)
                                                                match expected with
                                                                | [{Choice = OptionalEntrySlotChoice.Direct arm}] when
                                                                    arm.Claim = selected.Obligation && arm.CaseOrdinal = selected.CaseOrdinal
                                                                    && arm.Code = Some {SSA = code; Type = signature}
                                                                    && Ok arguments[invocation.Parameter].Type = Alex.CodeGeneration.TypeMapping.valueTypeAt graph argument.Actual ->
                                                                    do! require (invocation.Extent = BoundaryCallbackExtent.DuringCall
                                                                                 && Ok (List.map (fun (value: Val) -> value.Type) results) = BoundaryAbi.resultsIn boundary imported)
                                                                            "Optional callbacks require their exact during-call signature and result carriers."
                                                                    return
                                                                        Some { Site = site; Caller = caller; Receiver = imported.Symbol
                                                                               Position = position; Parameter = invocation.Parameter; Arity = arguments.Length
                                                                               OptionalConversion = conversion }
                                                                | _ -> return None
                                                            }
                                                        | _ -> Ok None))

                                            let! observed = candidates |> only "Closed callback lacks one exact typed receiving call operand."
                                            return
                                                Some(observed, transport |> Option.map (fun transport ->
                                                    {Account = transport.Account; Helper = transport.Helper; Call = observed; CaseOrdinal = 1}))
                                })

                    let calls = callsAndRetirements |> List.map fst
                    let retirements = callsAndRetirements |> List.choose snd

                    do! require (not calls.IsEmpty) "Closed callback has no source-accounted receiving call."

                    let! registrations =
                        entry.Registrations
                        |> Map.toList
                        |> mapList (fun ((site, parameter, context), row) ->
                            result {
                                do! require
                                        (site = row.Call && parameter = row.Parameter && context = row.Context
                                         && row.Formation = formation && row.Invocation = entry.Invocation
                                         && row.Result = site && parameter = invocation.Parameter
                                         && (calls |> List.exists (fun call -> call.Site = site)))
                                        "Process-exit callback registration lost its source call, result or application context."
                                return row
                            })

                    do! require
                            (match invocation.Extent with
                             | BoundaryCallbackExtent.DuringCall -> registrations.IsEmpty
                             | BoundaryCallbackExtent.ProcessExit _ ->
                                 not registrations.IsEmpty
                                 && (calls |> List.forall (fun call -> registrations |> List.exists (fun row -> row.Call = call.Site)))
                             | BoundaryCallbackExtent.Retained(ownerOrdinal, _) ->
                                 not registrations.IsEmpty
                                 && (calls |> List.forall (fun call -> registrations |> List.exists (fun row -> row.Call = call.Site)))
                                 && (match List.tryItem ownerOrdinal imported.Parameters with
                                     | Some(_, BoundaryScalar.ResourceHandle(decl, _)) -> boundary.ResourceDeclarations.ContainsKey decl
                                     | _ -> false))
                            "Closed callback registration inventory disagrees with its published extent."

                    let! receiverParameters = BoundaryAbi.tryParametersInRevision graph imported
                    let! receiverResults = BoundaryAbi.resultsIn boundary imported

                    return
                        {
                            Formation = formation
                            Declaration = entry.Declaration
                            Implementation = entry.Implementation
                            Invocation = invocation.Identity
                            Import = invocation.Import
                            Formal = invocation.Formal
                            Scope = invocation.Scope
                            Symbol = symbol
                            Parameters = parameters
                            Results = results
                            ReceiverParameters = receiverParameters
                            ReceiverResults = receiverResults
                            Hypothesis = invocation.Contract.Hypothesis
                            Extent = invocation.Extent
                            Registrations = registrations
                            Calls = calls
                            Memory = expectedMemory |> Seq.distinct |> Seq.toList
                            Retirements = retirements
                        }, List.ofSeq optionalTokenScopes
                })
    }

/// Match complete receiving calls once, then retain each source ordinal's
/// correspondence. Present code and absence never select separate inventories.
let internal receivingCalls (image: EnvironmentLLVM.Image)
        (rows: (ClosedCallbackCall * MLIRType list * MLIRType list * EnvironmentLLVM.Operand) list) =
    result {
        let exact expected (actual: EnvironmentLLVM.MemoryType) =
            match expected with
            | TFunc _ | TOpaqueHandle _ | TResourceOption _ -> actual.Kind = 12
            | TInt(IntWidth bits) when bits = 32 || bits = 64 -> actual.Kind = 8 && actual.IntegerBits = Some bits
            | _ -> false
        let groups = rows |> List.groupBy (fun ((call: ClosedCallbackCall), _, _, _) -> call.Caller, call.Receiver)
        let receivers = groups |> List.map (fst >> snd) |> Set.ofList
        let actualGroups =
            image.Functions |> List.collect (fun fn ->
                fn.Instructions |> List.choose (fun row ->
                    match row.Opcode, row.Callee with
                    | 45, Some receiver when receivers.Contains receiver -> Some((fn.Symbol, receiver), row)
                    | _ -> None))
            |> List.groupBy fst |> List.map (fun (key, rows) -> key, List.map snd rows) |> Map.ofList
        do! require (Set.ofList (List.map fst groups) = Set.ofSeq actualGroups.Keys)
                "Native entry complete receiving-call caller inventory changed."
        let! pairs =
            groups |> collectList (fun ((caller, receiver), slots) ->
                result {
                    let! _ = image.Functions |> List.filter (fun fn -> fn.Symbol = caller) |> only "Native entry lost its exact lowered caller."
                    let first, parameters, results, _ = List.head slots
                    do! require (slots |> List.forall (fun (call, actualParameters, actualResults, _) ->
                        call.Arity = first.Arity && actualParameters = parameters && actualResults = results))
                            "Native entry typed receiving-call signatures disagree."
                    let expected = slots |> List.groupBy (fun (call, _, _, _) -> call.Site, call.Position) |> List.sortBy (fst >> snd)
                    do! require ((expected |> List.map (fst >> snd) |> Set.ofList).Count = expected.Length)
                            "Native entry typed receiving-call positions are duplicated."
                    let actual = Map.find (caller, receiver) actualGroups |> List.sortBy _.Index
                    do! require (actual.Length = expected.Length) "Native entry complete receiving-call inventory changed."
                    return!
                        List.zip expected actual |> collectList (fun ((_, slots), row) ->
                            result {
                                let source, _, _, _ = List.head slots
                                do! require ((slots |> List.map (fun (call, _, _, _) -> call.Parameter) |> Set.ofList).Count = slots.Length)
                                        "Native entry typed receiving-call ordinals are duplicated."
                                do! require (slots |> List.forall (fun (call, _, _, _) -> call.Parameter >= 0 && call.Parameter < call.Arity))
                                        "Native entry typed receiving-call ordinal is out of range."
                                do! require (row.CallTarget = Some(EnvironmentLLVM.Global receiver) && row.Operands.Length = source.Arity)
                                        "Native entry changed its exact direct receiving target or arity."
                                do! require (match row.CallSignature with
                                             | Some signature -> signature.CallingConvention = 0u && not signature.Variadic
                                                                 && signature.Parameters.Length = parameters.Length
                                                                 && List.forall2 exact parameters signature.Parameters
                                                                 && (match results with
                                                                     | [] -> signature.Result.Kind = 0
                                                                     | [callResult] -> exact callResult signature.Result
                                                                     | _ -> false)
                                             | None -> false)
                                        "Native entry lowered receiving call changed its complete CDecl signature."
                                return!
                                    slots |> mapList (fun (call, _, _, operand) ->
                                        result {
                                            do! require (List.tryItem call.Parameter row.Operands = Some operand)
                                                    (match operand with
                                                     | EnvironmentLLVM.NullPointer -> "Optional absence native operand is not direct null at its exact receiving ordinal."
                                                     | _ -> "Closed callback lowered receiving operand changed its original code identity or ordinal.")
                                            return call, row
                                        })
                            })
                })
        return Map.ofList pairs
    }

let private closedCallbackEvidence (image: EnvironmentLLVM.Image)
        (observed: Map<ClosedCallbackCall, EnvironmentLLVM.Instruction>)
        (codeUses: Map<ClosedCallbackCall, EnvironmentLLVM.Instruction>)
        (plans: ClosedCallbackPlan list) =
    result {
        let functionAt symbol =
            image.Functions
            |> List.filter (fun row -> row.Symbol = symbol)
            |> only "Closed callback lacks its exact lowered definition."

        let integer =
            function
            | TInt(IntWidth bits) when bits = 32 || bits = 64 -> Ok bits
            | TOpaqueHandle _ | TResourceOption _ -> Ok 64
            | _ -> Error "Closed callback has an unsupported native carrier."

        let exact expected (actual: EnvironmentLLVM.MemoryType) =
            match expected with
            | TInt(IntWidth bits) when bits = 32 || bits = 64 -> actual.Kind = 8 && actual.IntegerBits = Some bits
            | TOpaqueHandle _ | TResourceOption _ -> actual.Kind = 12
            | _ -> false

        // Invocation groups share one code address. Count every native use once
        // against the complete formation inventory, retaining separate activations.
        do!
            plans |> List.groupBy _.Formation |> iterList (fun (_, shared) ->
                result {
                    let symbol = shared.Head.Symbol
                    do! require (shared |> List.forall (fun plan -> plan.Symbol = symbol))
                            "Shared closed callback changed its original code symbol."
                    let uses =
                        image.Functions |> List.collect (fun fn ->
                            fn.Instructions |> List.choose (fun row ->
                                if List.contains (EnvironmentLLVM.Global symbol) row.Operands then Some(fn.Symbol, row.Index)
                                else None))
                    let expected =
                        shared |> List.collect (fun plan -> plan.Calls)
                        |> List.map (fun call -> call.Caller, codeUses[call].Index) |> List.distinct
                    do! require (List.sort uses = List.sort expected)
                            "Closed callback code address has an unaccounted lowered use."
                })

        let! evidenceList =
            plans
            |> mapList (fun plan ->
                result {
                    let! implementation = functionAt plan.Symbol
                    let! parameters = plan.Parameters |> mapList integer

                    let! callResult =
                        match plan.Results with
                        | [] -> Ok None
                        | [ res ] -> integer res |> Result.map Some
                        | _ -> Error "Closed callback has multiple native results."

                    do! require
                            (implementation.CallingConvention = 0u
                             && not implementation.Variadic
                             && implementation.ParameterCount = parameters.Length
                             && implementation.Parameters.Length = parameters.Length
                             && List.forall2 exact plan.Parameters implementation.Parameters
                             && (match plan.Results with
                                 | [ res ] -> exact res implementation.Result
                                 | [] -> implementation.Result.Kind = 0
                                 | _ -> false))
                            "Closed callback lowered definition changed its exact CDecl signature."

                    do! require (not (List.contains plan.Symbol image.GlobalReferences)) "Closed callback escapes through a global initializer."

                    let! calls =
                        plan.Calls
                        |> mapList (fun source ->
                            result {
                                let row = observed[source]
                                do! require
                                        (match plan.Extent with
                                         | BoundaryCallbackExtent.DuringCall -> true
                                         | BoundaryCallbackExtent.ProcessExit _ -> row.Bits = 32
                                         | BoundaryCallbackExtent.Retained _ -> true)
                                        "Process-exit callback lowered registration changed its signed32 result carrier."

                                return { source with Position = row.Index }
                            })

                    let extentName, exitBinding, successStatus, owner, releases =
                        match plan.Extent with
                        | BoundaryCallbackExtent.DuringCall -> "during_call", None, None, None, [||]
                        | BoundaryCallbackExtent.ProcessExit(binding, status) ->
                            "process_exit", binding |> Option.map NodeId.value, Some status, None, [||]
                        | BoundaryCallbackExtent.Retained(ownerOrdinal, releaseList) ->
                            let releaseNames =
                                releaseList
                                |> Array.map (function
                                    | BAREWire.Descriptors.RetentionRelease.Redefinition keys ->
                                        "redefinition:" + (keys |> Array.map string |> String.concat ",")
                                    | BAREWire.Descriptors.RetentionRelease.OwnerRelease rel -> rel.Binding)
                            "retained", None, None, Some ownerOrdinal, releaseNames

                    return
                        {
                            Formation = NodeId.value plan.Formation
                            Declaration = NodeId.value plan.Declaration
                            Implementation = NodeId.value plan.Implementation
                            Invocation = NodeId.value plan.Invocation
                            Import = NodeId.value plan.Import
                            Formal = NodeId.value plan.Formal
                            Scope = NodeId.value plan.Scope
                            Symbol = plan.Symbol
                            BitcodeSha256 = image.Sha256
                            DataLayout = image.DataLayout
                            Parameters = parameters
                            Result = callResult
                            Hypothesis = plan.Hypothesis
                            Extent = extentName
                            ExitBinding = exitBinding
                            SuccessStatus = successStatus
                            Owner = owner
                            Releases = releases
                            Registrations = List.toArray plan.Registrations
                            Calls = List.toArray calls
                        }
                })
        return List.toArray evidenceList
    }

/// Absence retains its own receiving promise. It has no code formation,
/// implementation, callback symbol or code-lifetime surrogate.
type OptionalAbsencePlan = private {
    Account: BoundaryCallbackAbsence
    Call: ClosedCallbackCall
    ReceiverParameters: MLIRType list
    ReceiverResults: MLIRType list
    Memory: MemRefOp list
    Retirements: ResultRetirementPlan list
}

type OptionalAbsenceEvidence = {
    Absence: int
    Invocation: int
    Import: int
    Formal: int
    Hypothesis: BAREWire.Descriptors.ExternalExecutionHypothesis
    BitcodeSha256: string
    DataLayout: string
    Call: ClosedCallbackCall
}

let optionalAbsenceMemory (plan: OptionalAbsencePlan) = plan.Memory
let internal optionalAbsenceCalls (plans: OptionalAbsencePlan list) =
    plans |> List.map (fun plan -> plan.Account.Quote, plan.Account.Invocation, plan.Call)

let private prepareOptionalAbsencePlans (input: BackEndInput) =
    result {
        let! catalog = input.Catalog |> need "Optional absence lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let boundary = graph.Emission.Boundary
        let definitions = catalog.Units |> List.collect _.Definitions |> List.choose (fun definition ->
            match definition.Operation with
            | MLIROp.FuncOp(FuncDef(symbol, _, _, body, _))
            | MLIROp.NoUnwindFunction(FuncDef(symbol, _, _, body, _)) -> Some(definition.Occurrence.Focus.Id, symbol, OperationStructure.flatten body)
            | _ -> None)
        let! prepared =
            boundary.Calls |> Map.toList |> collectList (fun (_, call) ->
                call.Arguments |> List.mapi (fun ordinal operand -> ordinal, operand)
                |> chooseList (fun (ordinal, operand) ->
                    match operand.OptionalEntry with
                    | Some (BoundaryOptionalEntryChoice.Conditional _) ->
                        result {
                            let! verified = validateConditionalOptionalSelection input graph call ordinal operand
                            let absence = verified.Absence
                            let! imported = boundary.Imports.TryFind call.Import |> need "Optional absence lacks its current receiving import."
                            let! invocation = boundary.CallbackInvocations.TryFind absence.Invocation |> need "Optional absence lacks its real receiving descriptor."
                            do! require (call.Entry.IsNone && call.Resource.IsNone && call.Result = imported.Result
                                         && imported.CallingConvention = "CDecl" && invocation.Extent = BoundaryCallbackExtent.DuringCall
                                         && invocation.Import = absence.Import && invocation.Parameter = ordinal
                                         && (call.Arguments |> List.map (fun argument -> argument.Formal, argument.Abi)) = imported.Parameters
                                         && Ok (verified.CallResults |> List.map _.Type) = BoundaryAbi.resultsIn boundary imported)
                                    "Optional absence changed its exact direct during-call receiving signature."
                            let receiving =
                                { Site = call.Site
                                  Caller = verified.CallerSymbol
                                  Receiver = imported.Symbol
                                  Position = verified.Position
                                  Parameter = ordinal
                                  Arity = call.Arguments.Length
                                  OptionalConversion = Some(0, verified.AbsentClaim.Id) }
                            let! receiverParameters = BoundaryAbi.tryParametersInRevision graph imported
                            let! receiverResults = BoundaryAbi.resultsIn boundary imported
                            return
                                Some({ Account = absence
                                       Call = receiving
                                       ReceiverParameters = receiverParameters
                                       ReceiverResults = receiverResults
                                       Memory = verified.NoneMemory
                                       Retirements = [] },
                                     [verified.NoneScope])
                        }
                    | Some (BoundaryOptionalEntryChoice.Direct selected) when selected.CaseOrdinal = 0 ->
                        result {
                            let! selected, claim, model, absence =
                                BoundaryAbi.optionalEntryAbsenceConversionAt graph call ordinal operand
                            let! imported = boundary.Imports.TryFind call.Import |> need "Optional absence lacks its current receiving import."
                            let! invocation = boundary.CallbackInvocations.TryFind absence.Invocation |> need "Optional absence lacks its real receiving descriptor."
                            do! require (call.Entry.IsNone && call.Resource.IsNone && call.Result = imported.Result
                                         && imported.CallingConvention = "CDecl" && invocation.Extent = BoundaryCallbackExtent.DuringCall
                                         && invocation.Import = absence.Import && invocation.Parameter = ordinal
                                         && (call.Arguments |> List.map (fun argument -> argument.Formal, argument.Abi)) = imported.Parameters)
                                    "Optional absence changed its exact direct during-call receiving signature."
                            let candidates = definitions |> List.collect (fun (owner, caller, body) ->
                                body |> List.indexed |> List.choose (fun (position, operation) ->
                                    match operation with
                                    | (MLIROp.OptionalEntryCall(site, arguments, slots, results)
                                      | MLIROp.BoundaryBufferCall(site, arguments, slots, _, results)) when site = call.Site ->
                                        match slots |> List.filter (fun slot -> slot.Ordinal = ordinal), List.tryItem ordinal arguments with
                                        | [{Choice = OptionalEntrySlotChoice.Direct arm}], Some actual
                                            when arm.Claim = selected.Obligation && arm.CaseOrdinal = 0 && arm.Code.IsNone
                                                 && arguments.Length = call.Arguments.Length
                                                 && Ok actual.Type = Alex.CodeGeneration.TypeMapping.valueTypeAt graph operand.Actual
                                                 && Ok (results |> List.map _.Type) = BoundaryAbi.resultsIn boundary imported ->
                                            Some(owner, body, operation, actual,
                                                 { Site = call.Site; Caller = caller; Receiver = imported.Symbol
                                                   Position = position; Parameter = ordinal; Arity = arguments.Length
                                                   OptionalConversion = Some(0, claim.Id) })
                                        | _ -> None
                                    | _ -> None))
                            let! owner, body, operation, actual, receiving = candidates |> only "Optional absence lacks its exact unique original typed intent."
                            do! require
                                    (match graph.Emission.Numeric.OccurrenceRepresentations.TryFind model.Construction with
                                     | Some(Ok(ValueRepresentation.Union([(_, []); (_, [ValueRepresentation.CallableComponent(_, ValueRepresentation.Record([], Some([], 0, 1)))])], Some(1, 1, 1)))) -> true
                                     | _ -> false)
                                    "Optional absence token requires its exact published one-byte tag and zero-byte native payload."
                            let! memoryOwner, memoryBody, transport =
                                optionalTokenOrigin input model.Construction operand.Actual owner body operation actual None model.ResultRetirement
                            let! token = Names.resultOf Alex.Target.TargetPlatform.CPU graph [memoryOwner] model.Construction
                            let tag, view, index = Names.value model.Construction 1, Names.value model.Construction 2, Names.value model.Construction 3
                            let bytes = TMemRefStatic(1, TInt(IntWidth 8))
                            do! require (transport.IsSome || actual = {SSA = token; Type = bytes})
                                    "Optional absence token changed its original construction SSA or source argument type."
                            let memory =
                                [MemRefOp.AllocStatic(token, bytes, None)
                                 MemRefOp.ReinterpretCast(view, token, 0, 1, bytes, bytes)
                                 MemRefOp.StoreAligned(tag, view, [index], TInt(IntWidth 8), bytes, 1)]
                            let constants =
                                [MLIROp.ArithOp(ArithOp.ConstI(tag, 0I, TInt(IntWidth 8)))
                                 MLIROp.ArithOp(ArithOp.ConstI(index, 0I, TIndex))]
                            for expected in (memory |> List.map MLIROp.MemRefOp) @ constants do
                                do! require ((memoryBody |> List.filter ((=) expected)).Length = 1)
                                        "Optional absence token changed its exact allocation, tag, view, offset, extent or aligned store."
                            let memory = memory @ (transport |> Option.map (fun transport -> transport.Release) |> Option.toList)
                            let scopes =
                                match transport with
                                | None -> [[token; tag; view; index], constants, operation, body]
                                | Some transport ->
                                    let protectedValues = [token; tag; view; index; actual.SSA]
                                    [protectedValues, constants @ [transport.Returned], operation, memoryBody
                                     protectedValues, [transport.HelperCall; MLIROp.MemRefOp transport.Release], operation, body]
                            let! receiverParameters = BoundaryAbi.tryParametersInRevision graph imported
                            let! receiverResults = BoundaryAbi.resultsIn boundary imported
                            return
                                Some({ Account = absence; Call = receiving
                                       ReceiverParameters = receiverParameters
                                       ReceiverResults = receiverResults; Memory = memory
                                       Retirements = transport |> Option.map (fun transport ->
                                           {Account = transport.Account; Helper = transport.Helper; Call = receiving; CaseOrdinal = 0}) |> Option.toList },
                                     scopes)
                        }
                    | _ -> Ok None))
        return prepared
    }

/// Both source-selected cases share one token-use inventory. Their source
/// accounts and exact tag operations remain owned by the distinct builders.
let prepareOptionalEntries (input: BackEndInput) =
    result {
        let! callbacks = prepareClosedCallbackPlans input
        let! absences = prepareOptionalAbsencePlans input
        let callbackPlans = callbacks |> List.map fst
        let absencePlans = absences |> List.map fst
        let memory =
            (callbackPlans |> List.collect _.Memory) @ (absencePlans |> List.collect _.Memory)
            |> List.distinct
        let scopes =
            (callbacks |> List.collect (fun (_, scopes) -> scopes |> List.map (fun scope -> "Optional callback", scope)))
            @ (absences |> List.collect (fun (_, scopes) -> scopes |> List.map (fun scope -> "Optional absence", scope)))
        let slotValues (slots: OptionalEntrySlot list) =
            slots |> List.collect (fun slot ->
                match slot.Choice with
                | OptionalEntrySlotChoice.Direct arm -> Option.toList arm.Code
                | OptionalEntrySlotChoice.Conditional(_, tag, whenTrue, whenFalse) ->
                    tag :: Option.toList whenTrue.Code @ Option.toList whenFalse.Code)
        let absenceValues (absences: BufferAbsenceSlot list) =
            absences |> List.collect (fun slot ->
                match slot.Plan with
                | BufferAbsenceSlotChoice.Direct arm -> Option.toList arm.Buffer
                | BufferAbsenceSlotChoice.Conditional(_, tag, whenTrue, whenFalse) ->
                    tag :: Option.toList whenTrue.Buffer @ Option.toList whenFalse.Buffer)
        for label, (protectedValues, constants, _, body) in scopes do
            let safe value = not (List.contains value protectedValues)
            let values rows = rows |> List.forall (fun (value: Val) -> safe value.SSA)
            let allowedCalls = scopes |> List.choose (fun (_, (held, _, call, _)) -> if held = protectedValues then Some call else None)
            let scoped = function
                | operation when List.contains operation constants || List.contains operation allowedCalls -> Ok true
                | MLIROp.MemRefOp(MemRefOp.Dealloc _) -> Ok false
                | MLIROp.MemRefOp operation -> Ok (List.contains operation memory)
                | MLIROp.FuncOp(FuncConstant(res, _, _)) -> Ok (safe res)
                | MLIROp.ArithOp arithOp -> mentions arithOp |> Result.map (List.forall safe)
                | MLIROp.IndexOp indexOp -> mentions indexOp |> Result.map (List.forall safe)
                | MLIROp.FuncOp(FuncCall(results, _, arguments)) -> Ok (values (results @ arguments))
                | MLIROp.OptionalEntryCall(_, arguments, slots, results) -> Ok (values (arguments @ results @ slotValues slots))
                | MLIROp.BoundaryBufferCall(_, arguments, slots, absences, results) -> Ok (values (arguments @ results @ slotValues slots @ absenceValues absences))
                | MLIROp.FuncOp(Return arguments) -> Ok (values arguments)
                | MLIROp.SCFOp(SCFOp.If(condition, _, _, res)) -> Ok (safe condition && (res |> Option.forall (fst >> safe)))
                | MLIROp.SCFOp(SCFOp.Yield arguments) -> Ok (arguments |> List.forall (fst >> safe))
                | MLIROp.Assert(condition, _) -> Ok (safe condition)
                | _ -> Ok false
            let! allScoped = body |> forallList scoped
            do! require allScoped
                    (label + " token has an extra or unsupported typed use, redefinition or escape.")
        return callbackPlans, absencePlans
    }

let prepareClosedCallbacks input = prepareOptionalEntries input |> Result.map fst
let prepareOptionalAbsences input = prepareOptionalEntries input |> Result.map snd

// Observe the selected backend's realization of an already authorized lifetime.
// Neither malloc nor free creates source permission to transport or retire it.
let private verifyResultRetirements (image: EnvironmentLLVM.Image)
        (observed: Map<ClosedCallbackCall, EnvironmentLLVM.Instruction>) (plans: ResultRetirementPlan list) =
    result {
        let plans = plans |> List.distinct
        let calls = image.Functions |> List.collect (fun fn ->
            fn.Instructions |> List.filter (fun row -> row.Opcode = 45) |> List.map (fun row -> fn.Symbol, row))
        let signature arguments result (row: EnvironmentLLVM.Instruction) =
            row.CallSignature |> Option.exists (fun abi ->
                abi.CallingConvention = 0u && not abi.Variadic
                && (abi.Parameters |> List.map (fun ty -> ty.Kind, ty.IntegerBits)) = arguments
                && (abi.Result.Kind, abi.Result.IntegerBits) = result)
        let! admitted =
            plans |> mapList (fun plan ->
                result {
                    let! helper =
                        image.Functions |> List.filter (fun fn -> fn.Symbol = plan.Helper)
                        |> only "Result retirement lost its exact lowered helper definition."
                    do! require (helper.ParameterCount = 0 && helper.Blocks = 1 && helper.CallingConvention = 0u && not helper.Variadic
                                 && helper.Instructions.Length = 8)
                            "Result retirement changed its complete helper allocation and return inventory."
                    let! allocation =
                        helper.Instructions |> List.filter (fun row -> row.Opcode = 45)
                        |> only "Result retirement requires one helper allocation."
                    do! require (allocation.Callee = Some "malloc" && allocation.CallTarget = Some(EnvironmentLLVM.Global "malloc")
                                 && allocation.Operands = [EnvironmentLLVM.Integer(64, 1L)]
                                 && signature [8, Some 64] (12, None) allocation)
                            "Result retirement changed its exact one-byte helper allocation."
                    let! returned =
                        helper.Instructions |> List.filter (fun row -> row.Opcode = 1)
                        |> only "Result retirement lost its unique helper return."
                    let! descriptor = returned.Operands |> only "Result retirement changed its returned descriptor."
                    let pointer = EnvironmentLLVM.Computed allocation.Index
                    do! require (EnvironmentLLVM.field [0] descriptor = Some pointer
                                 && EnvironmentLLVM.field [1] descriptor = Some pointer
                                 && EnvironmentLLVM.field [2] descriptor = Some(EnvironmentLLVM.Integer(64, 0L))
                                 && EnvironmentLLVM.field [3; 0] descriptor = Some(EnvironmentLLVM.Integer(64, 1L))
                                 && EnvironmentLLVM.field [4; 0] descriptor = Some(EnvironmentLLVM.Integer(64, 1L))
                                 && (helper.Instructions |> List.filter (fun row -> row.Opcode = 54)).Length = 5)
                            "Result retirement changed its returned allocation descriptor fields."
                    let! store =
                        helper.Instructions |> List.filter (fun row -> row.Opcode = 28)
                        |> only "Result retirement lost its unique helper tag store."
                    do! require (store.Operands = [EnvironmentLLVM.Integer(8, int64 plan.CaseOrdinal); pointer]
                                 && store.Alignment = 1 && allocation.Index < store.Index && store.Index < returned.Index)
                            "Result retirement changed its exact helper tag or allocation order."
                    let! callerSymbol, call =
                        calls |> List.filter (fun (_, row) -> row.CallTarget = Some(EnvironmentLLVM.Global plan.Helper))
                        |> only "Result retirement requires one static helper callsite."
                    do! require (not (List.contains plan.Helper image.GlobalReferences)
                                 && callerSymbol = plan.Call.Caller && call.Callee = Some plan.Helper && call.Operands.IsEmpty
                                 && signature [] (helper.Result.Kind, helper.Result.IntegerBits) call)
                            "Result retirement changed its exact caller and helper call."
                    do! require (image.Functions |> List.forall (fun fn -> fn.Instructions |> List.forall (fun row ->
                        not (row.Operands |> List.exists (containsOperand (EnvironmentLLVM.Global plan.Helper)))
                        && (row.CallTarget |> Option.forall (fun target ->
                            not (containsOperand (EnvironmentLLVM.Global plan.Helper) target)
                            || (fn.Symbol = callerSymbol && row = call))))))
                            "Result retirement has an unaccounted lowered helper-address use."
                    let! caller =
                        image.Functions |> List.filter (fun fn -> fn.Symbol = callerSymbol)
                        |> only "Result retirement lost its lowered caller."
                    let! release =
                        caller.Instructions |> List.filter (fun row -> row.CallTarget = Some(EnvironmentLLVM.Global "free"))
                        |> only "Result retirement lost its unique caller free."
                    let returnedInstance = EnvironmentLLVM.Computed call.Index
                    do! require (release.Callee = Some "free"
                                 && release.Operands = [EnvironmentLLVM.Extract(returnedInstance, [0])]
                                 && signature [12, None] (0, None) release)
                            "Result retirement frees a different returned instance or descriptor field."
                    let receiver = observed[plan.Call]
                    do! require (call.Block = receiver.Block && receiver.Block = release.Block
                                 && call.Index < receiver.Index && receiver.Index < release.Index)
                            "Result retirement does not free its instance after the exact receiving call."
                    let uses = caller.Instructions |> List.filter (fun row ->
                        row.Operands @ Option.toList row.CallTarget |> List.exists (containsOperand returnedInstance))
                    do! require (uses.Length = 2 && List.contains release uses
                                 && (uses |> List.filter (fun row -> row.Opcode = 53)).Length = 1)
                            "Result retirement has an extra lowered returned-instance use or escape."
                    return (callerSymbol, release), (helper.Symbol, allocation)
                })
        if not plans.IsEmpty then
            let protectedBodies = plans |> List.collect (fun plan -> [plan.Helper; plan.Call.Caller]) |> Set.ofList
            let protectedCalls = calls |> List.filter (fun (owner, _) -> Set.contains owner protectedBodies)
            let releases = protectedCalls |> List.filter (fun (_, row) -> row.Callee = Some "free" || row.CallTarget = Some(EnvironmentLLVM.Global "free"))
            let expectedReleases = admitted |> List.map fst
            do! require (releases.Length = expectedReleases.Length && (releases |> List.forall (fun row -> List.contains row expectedReleases)))
                    "Result retirement has a missing, duplicate or unaccounted lowered free."
            let allocations = protectedCalls |> List.filter (fun (_, row) -> row.Callee = Some "malloc" || row.CallTarget = Some(EnvironmentLLVM.Global "malloc"))
            let expectedAllocations = admitted |> List.map snd |> List.distinct
            do! require (allocations.Length = expectedAllocations.Length && (allocations |> List.forall (fun row -> List.contains row expectedAllocations)))
                    "Result retirement has a missing, duplicate or unaccounted lowered allocation."
    }

type private OptionalSlotExpectation =
    | DirectSlot of ClosedCallbackCall * EnvironmentLLVM.Operand
    | ConditionalSlot of presentCall: ClosedCallbackCall * absentCall: ClosedCallbackCall * symbol: string

let private verifyConditionalSelect (fn: EnvironmentLLVM.Function) (callRow: EnvironmentLLVM.Instruction)
        (parameter: int) (symbol: string) : Result<EnvironmentLLVM.Instruction, RealizationError> =
    result {
        let! selectIdx =
            match List.tryItem parameter callRow.Operands with
            | Some(EnvironmentLLVM.Computed idx) -> Ok idx
            | _ -> Error "Environment artifact correspondence: Conditional optional-entry operand is not a lowered select instruction."
        let! selectRow =
            fn.Instructions
            |> List.tryFind (fun row -> row.Index = selectIdx)
            |> need "Conditional optional-entry lost its lowered select instruction."
        do! require
                (selectRow.Opcode = 46 && selectRow.Index < callRow.Index
                 && selectRow.Operands = [EnvironmentLLVM.Computed(match selectRow.Operands with EnvironmentLLVM.Computed idx :: _ -> idx | _ -> -1)
                                          EnvironmentLLVM.Global symbol
                                          EnvironmentLLVM.NullPointer])
                "Conditional optional-entry lowered select changed its condition, retained code symbol or null arm."
        let selectUses =
            fn.Instructions
            |> List.filter (fun row -> row.Operands |> List.exists (containsOperand (EnvironmentLLVM.Computed selectIdx)))
            |> List.map _.Index
        do! require (selectUses = [callRow.Index])
                "Conditional optional-entry lowered select result has an unaccounted use."
        let! icmpIdx =
            match selectRow.Operands with
            | EnvironmentLLVM.Computed idx :: _ -> Ok idx
            | _ -> Error "Environment artifact correspondence: Conditional optional-entry select lacks its lowered tag comparison."
        let! icmpRow =
            fn.Instructions
            |> List.tryFind (fun row -> row.Index = icmpIdx)
            |> need "Conditional optional-entry lost its lowered tag comparison."
        do! require
                (icmpRow.Opcode = 42 && icmpRow.Bits = 1 && icmpRow.Comparison = Some 32 && icmpRow.Index < selectRow.Index)
                "Conditional optional-entry lowered tag comparison is not an i1 equality check against tag 1."
        let! tagOperand, cmpBits =
            match icmpRow.Operands with
            | [tagOp; EnvironmentLLVM.Integer(bits, 1L)]
            | [EnvironmentLLVM.Integer(bits, 1L); tagOp] -> Ok (tagOp, bits)
            | _ -> Error "Environment artifact correspondence: Conditional optional-entry lowered tag comparison does not compare against constant 1."
        let! loadIdx =
            match tagOperand with
            | EnvironmentLLVM.Computed idx when cmpBits = 8 -> Ok idx
            | EnvironmentLLVM.Computed zextIdx when cmpBits = 32 || cmpBits = 64 ->
                result {
                    let! zextRow =
                        fn.Instructions
                        |> List.tryFind (fun row -> row.Index = zextIdx)
                        |> need "Conditional optional-entry lost its lowered tag zero-extension."
                    do! require
                            (zextRow.Opcode = 31 && zextRow.Bits = cmpBits && zextRow.Index < icmpRow.Index)
                            "Conditional optional-entry lowered tag adaptation is not an unsigned extension from i8."
                    match zextRow.Operands with
                    | [EnvironmentLLVM.Computed idx] -> return idx
                    | _ -> return! Error "Environment artifact correspondence: Conditional optional-entry tag extension lacks its lowered i8 load."
                }
            | _ -> Error "Environment artifact correspondence: Conditional optional-entry lowered tag comparison operand is not a tag load."
        let! loadRow =
            fn.Instructions
            |> List.tryFind (fun row -> row.Index = loadIdx)
            |> need "Conditional optional-entry lost its lowered i8 tag load."
        do! require
                (loadRow.Opcode = 27 && loadRow.Bits = 8 && loadRow.Alignment = 1 && loadRow.Index < icmpRow.Index)
                "Conditional optional-entry lowered tag load changed its byte width or alignment."
        let instructions = fn.Instructions |> List.map (fun row -> row.Index, row) |> Map.ofList
        let blocks = fn.ControlFlow |> List.map (fun row -> row.Index, row) |> Map.ofList
        do! require
                (not fn.ControlFlow.IsEmpty
                 && blocks.ContainsKey loadRow.Block
                 && blocks.ContainsKey icmpRow.Block
                 && blocks.ContainsKey selectRow.Block
                 && blocks.ContainsKey callRow.Block)
                "Conditional optional-entry lowered function lacks complete control-flow observation."
        let! _, _, dominators = observedDominators fn
        let dominates (before: EnvironmentLLVM.Instruction) (after: EnvironmentLLVM.Instruction) =
            dominators[after.Block].Contains before.Block
            && (before.Block <> after.Block || before.Index < after.Index)
        do! require (dominates loadRow icmpRow && dominates icmpRow selectRow && dominates selectRow callRow)
                "Conditional optional-entry lowered tag load does not dominate its comparison, select and receiving call."
        let! loadedPtr =
            match loadRow.Operands with
            | [ operand ] -> Ok operand
            | _ -> Error "Environment artifact correspondence: Conditional optional-entry lowered tag load lacks its single pointer operand."
        let rec unwrapZeroGep (beforeRow: EnvironmentLLVM.Instruction) seen operand =
            match operand with
            | EnvironmentLLVM.Computed idx when not (Set.contains idx seen) ->
                match instructions.TryFind idx with
                | Some gep when gep.Opcode = 29 ->
                    match gep.Operands with
                    | basePtr :: (_ :: _ as indices)
                        when indices |> List.forall (function EnvironmentLLVM.Integer(_, 0L) -> true | _ -> false)
                             && dominates gep beforeRow ->
                        unwrapZeroGep beforeRow (Set.add idx seen) basePtr
                    | _ ->
                        Error "Environment artifact correspondence: Conditional optional-entry lowered tag load reads an offset or foreign pointer."
                | _ -> Ok operand
            | _ -> Ok operand
        let! tagSource = unwrapZeroGep loadRow Set.empty loadedPtr
        let! phiRow, phiArms =
            match tagSource with
            | EnvironmentLLVM.Extract(EnvironmentLLVM.Computed phiIdx, [ 1 ]) ->
                result {
                    let! phiRow =
                        instructions.TryFind phiIdx
                        |> need "Conditional optional-entry lost its lowered tag phi."
                    do! require (phiRow.Opcode = 44 && dominates phiRow loadRow && phiRow.PhiIncoming.Length = 2)
                            "Conditional optional-entry lowered tag load is not bound to a two-branch conditional phi."
                    let! arms =
                        phiRow.PhiIncoming
                        |> mapList (fun incoming ->
                            match EnvironmentLLVM.field [ 0 ] incoming.Value,
                                  EnvironmentLLVM.field [ 1 ] incoming.Value,
                                  EnvironmentLLVM.field [ 2 ] incoming.Value,
                                  EnvironmentLLVM.field [ 3; 0 ] incoming.Value,
                                  EnvironmentLLVM.field [ 4; 0 ] incoming.Value with
                            | Some(EnvironmentLLVM.Computed alloc0),
                              Some(EnvironmentLLVM.Computed alloc1),
                              Some(EnvironmentLLVM.Integer(_, 0L)),
                              Some(EnvironmentLLVM.Integer(_, 1L)),
                              Some(EnvironmentLLVM.Integer(_, 1L)) when alloc0 = alloc1 ->
                                Ok (incoming.Predecessor, alloc0)
                            | _ ->
                                Error "Environment artifact correspondence: Conditional optional-entry lowered tag descriptor phi lost its one-byte static extent or zero offset.")
                    return phiRow, arms
                }
            | EnvironmentLLVM.Computed phiIdx ->
                result {
                    let! phiRow =
                        instructions.TryFind phiIdx
                        |> need "Conditional optional-entry lost its lowered tag phi."
                    if phiRow.Opcode <> 44 then
                        return! Error "Environment artifact correspondence: Conditional optional-entry lowered tag load is not bound to conditional token phi storage."
                    else
                        do! require (dominates phiRow loadRow && phiRow.PhiIncoming.Length = 2)
                                "Conditional optional-entry lowered tag load is not bound to a two-branch conditional phi."
                        let! arms =
                            phiRow.PhiIncoming
                            |> mapList (fun incoming ->
                                result {
                                    let! unwrapped = unwrapZeroGep phiRow Set.empty incoming.Value
                                    match unwrapped with
                                    | EnvironmentLLVM.Computed allocIdx -> return incoming.Predecessor, allocIdx
                                    | _ ->
                                        return! Error "Environment artifact correspondence: Conditional optional-entry lowered tag phi arm lacks its lowered allocation."
                                })
                        return phiRow, arms
                }
            | _ ->
                Error "Environment artifact correspondence: Conditional optional-entry lowered tag load is not bound to conditional token phi storage."
        let! (pred0, alloc0), (pred1, alloc1) =
            match phiArms with
            | [ first; second ] -> Ok (first, second)
            | _ -> Error "Environment artifact correspondence: Conditional optional-entry lowered tag phi requires two incoming arms."
        do! require (pred0 <> pred1 && alloc0 <> alloc1 && blocks.ContainsKey pred0 && blocks.ContainsKey pred1)
                "Conditional optional-entry lowered tag phi does not join two distinct branch allocations."
        let rowOperands (row: EnvironmentLLVM.Instruction) =
            row.Operands
            @ (row.PhiIncoming |> List.map _.Value)
            @ Option.toList row.CallTarget
            @ Option.toList row.BranchCondition
        let mentionsAny (ids: Set<int>) (row: EnvironmentLLVM.Instruction) =
            rowOperands row
            |> List.exists (fun op -> ids |> Set.exists (fun id -> containsOperand (EnvironmentLLVM.Computed id) op))
        let isZeroOffsetGep (beforeRow: EnvironmentLLVM.Instruction) (ids: Set<int>) (row: EnvironmentLLVM.Instruction) =
            row.Opcode = 29
            && match row.Operands with
               | basePtr :: (_ :: _ as indices) ->
                   (ids |> Set.exists (fun id -> containsOperand (EnvironmentLLVM.Computed id) basePtr))
                   && (indices |> List.forall (function EnvironmentLLVM.Integer(_, 0L) -> true | _ -> false))
                   && dominates row beforeRow
               | _ -> false
        let expandClosedForwarders seed canAdd =
            let rec loop known =
                let next =
                    fn.Instructions
                    |> List.fold (fun (acc: Set<int>) row ->
                        if acc.Contains row.Index || not (canAdd acc row) then acc
                        else acc.Add row.Index)
                        known
                if next = known then known else loop next
            loop seed
        let verifyBranchTagStore predBlock otherPredBlock allocIdx =
            result {
                let! allocRow =
                    instructions.TryFind allocIdx
                    |> need "Conditional optional-entry branch lost its lowered token allocation."
                let oneByteOperand =
                    match allocRow.Operands with
                    | [ EnvironmentLLVM.Integer(bits, 1L) ] when bits = 32 || bits = 64 -> true
                    | _ -> false
                let isTagAlloc =
                    (allocRow.Opcode = 45
                     && allocRow.Callee = Some "malloc"
                     && allocRow.CallTarget = Some(EnvironmentLLVM.Global "malloc")
                     && oneByteOperand
                     && (allocRow.CallSignature |> Option.exists (fun abi ->
                         abi.Parameters.Length = 1 && abi.Result.Kind = 12)))
                    || (allocRow.Opcode = 26
                        && allocRow.Alignment = 1
                        && oneByteOperand
                        && (allocRow.MemoryType |> Option.exists (fun ty -> ty.Kind = 8 && ty.IntegerBits = Some 8)))
                do! require isTagAlloc
                        "Conditional optional-entry branch allocation is not a one-byte token allocation."
                let predTerminator = instructions[blocks[predBlock].Terminator]
                do! require
                        (dominators[predBlock].Contains allocRow.Block
                         && (allocRow.Block <> predBlock || allocRow.Index < predTerminator.Index)
                         && not (dominators[otherPredBlock].Contains allocRow.Block))
                        "Conditional optional-entry branch allocation is not confined to its incoming branch."
                let allocAliases =
                    expandClosedForwarders (Set.singleton allocIdx) (fun known row ->
                        row.Index <> phiRow.Index
                        && ((row.Opcode = 54 && mentionsAny known row)
                            || isZeroOffsetGep predTerminator known row))
                let stores =
                    fn.Instructions
                    |> List.filter (fun row ->
                        row.Opcode = 28
                        && (row.Operands |> List.tryItem 1
                            |> Option.exists (fun target ->
                                allocAliases |> Set.exists (fun id -> containsOperand (EnvironmentLLVM.Computed id) target))))
                let! storeRow =
                    stores
                    |> only "Conditional optional-entry branch lacks a unique tag store for its token allocation."
                let! tagByte =
                    match storeRow.Operands with
                    | [ EnvironmentLLVM.Integer(8, tag); ptrOp ]
                        when storeRow.Bits = 8 && storeRow.Alignment = 1
                             && (tag = 0L || tag = 1L) ->
                        result {
                            let! unwrapped = unwrapZeroGep storeRow Set.empty ptrOp
                            if unwrapped = EnvironmentLLVM.Computed allocIdx then
                                return tag
                            else
                                return! Error "Environment artifact correspondence: Conditional optional-entry branch store changed its byte width, alignment, tag constant or token slot."
                        }
                    | _ ->
                        Error "Environment artifact correspondence: Conditional optional-entry branch store changed its byte width, alignment, tag constant or token slot."
                do! require
                        (dominates allocRow storeRow
                         && dominators[predBlock].Contains storeRow.Block
                         && (storeRow.Block <> predBlock || storeRow.Index < predTerminator.Index)
                         && not (dominators[otherPredBlock].Contains storeRow.Block))
                        "Conditional optional-entry branch tag store is not ordered on its incoming branch before the merge."
                let unaccountedAllocUses =
                    fn.Instructions
                    |> List.filter (fun row ->
                        mentionsAny allocAliases row
                        && not (allocAliases.Contains row.Index)
                        && row.Index <> phiRow.Index
                        && row.Index <> storeRow.Index)
                do! require unaccountedAllocUses.IsEmpty
                        "Conditional optional-entry branch token allocation has an unaccounted write, conversion or escape."
                return tagByte
            }
        let! tag0 = verifyBranchTagStore pred0 pred1 alloc0
        let! tag1 = verifyBranchTagStore pred1 pred0 alloc1
        do! require (Set.ofList [ tag0; tag1 ] = set [ 0L; 1L ])
                "Conditional optional-entry branch tag stores do not witness distinct Some (1) and None (0) cases."
        let phiAliases =
            expandClosedForwarders (Set.singleton phiRow.Index) (fun known row ->
                (row.Opcode = 53
                 && match row.Operands with [ EnvironmentLLVM.Computed src ] -> known.Contains src | _ -> false)
                || isZeroOffsetGep loadRow known row)
        let unaccountedPhiUses =
            fn.Instructions
            |> List.filter (fun row ->
                mentionsAny phiAliases row
                && not (phiAliases.Contains row.Index)
                && row.Index <> loadRow.Index)
        do! require unaccountedPhiUses.IsEmpty
                "Conditional optional-entry lowered tag phi has an unaccounted write, conversion or escape."
        return selectRow
    }

let verifyOptionalEntriesImage (image: EnvironmentLLVM.Image)
        (callbacks: ClosedCallbackPlan list) (absences: OptionalAbsencePlan list) =
    result {
        let callbackEntries =
            callbacks |> List.collect (fun plan ->
                plan.Calls |> List.map (fun call ->
                    (call.Site, call.Caller, call.Receiver, call.Position, call.Parameter),
                    (plan, call)))
        let absenceBySlot =
            absences
            |> List.map (fun plan ->
                (plan.Call.Site, plan.Call.Caller, plan.Call.Receiver, plan.Call.Position, plan.Call.Parameter),
                plan)
        let conditionalKeys =
            Set.intersect
                (callbackEntries |> List.map fst |> Set.ofList)
                (absenceBySlot |> List.map fst |> Set.ofList)
        if conditionalKeys.IsEmpty then
            let rows =
                (callbacks |> List.collect (fun plan -> plan.Calls |> List.map (fun call ->
                    call, plan.ReceiverParameters, plan.ReceiverResults, EnvironmentLLVM.Global plan.Symbol)))
                @ (absences |> List.map (fun plan ->
                    plan.Call, plan.ReceiverParameters, plan.ReceiverResults, EnvironmentLLVM.NullPointer))
            let! observed = receivingCalls image rows
            do! verifyResultRetirements image observed
                    ((callbacks |> List.collect _.Retirements) @ (absences |> List.collect _.Retirements))
            let absent = absences |> List.map (fun plan ->
                let actual = observed[plan.Call]
                { Absence = NodeId.value plan.Account.Quote; Invocation = NodeId.value plan.Account.Invocation
                  Import = NodeId.value plan.Account.Import; Formal = NodeId.value plan.Account.Formal
                  Hypothesis = plan.Account.Contract.Hypothesis; BitcodeSha256 = image.Sha256; DataLayout = image.DataLayout
                  Call = {plan.Call with Position = actual.Index} }) |> List.toArray
            let! cbEvidence = closedCallbackEvidence image observed observed callbacks
            return cbEvidence, absent
        else
            let exact expected (actual: EnvironmentLLVM.MemoryType) =
                match expected with
                | TFunc _ -> actual.Kind = 12
                | TInt(IntWidth bits) when bits = 32 || bits = 64 -> actual.Kind = 8 && actual.IntegerBits = Some bits
                | _ -> false
            let! conditionalRows =
                conditionalKeys |> Set.toList |> mapList (fun key ->
                    result {
                        let! cbPlan, cbCall =
                            callbackEntries |> List.filter (fst >> (=) key) |> List.map snd
                            |> only "Conditional optional-entry slot has duplicate callback plans."
                        let! absPlan =
                            absenceBySlot |> List.filter (fst >> (=) key) |> List.map snd
                            |> only "Conditional optional-entry slot has duplicate absence plans."
                        do! require
                                (cbCall.OptionalConversion.IsSome && absPlan.Call.OptionalConversion.IsSome
                                 && cbCall.Arity = absPlan.Call.Arity
                                 && cbPlan.ReceiverParameters = absPlan.ReceiverParameters
                                 && cbPlan.ReceiverResults = absPlan.ReceiverResults)
                                "Conditional optional-entry paired plans disagree on arity or receiver signature."
                        return cbCall, cbPlan.ReceiverParameters, cbPlan.ReceiverResults, ConditionalSlot(cbCall, absPlan.Call, cbPlan.Symbol)
                    })
            let directCallbackRows =
                callbackEntries
                |> List.filter (fun (key, _) -> not (conditionalKeys.Contains key))
                |> List.map (fun (_, (plan, call)) ->
                    call, plan.ReceiverParameters, plan.ReceiverResults, DirectSlot(call, EnvironmentLLVM.Global plan.Symbol))
            let directAbsenceRows =
                absenceBySlot
                |> List.filter (fun (key, _) -> not (conditionalKeys.Contains key))
                |> List.map (fun (_, plan) ->
                    plan.Call, plan.ReceiverParameters, plan.ReceiverResults, DirectSlot(plan.Call, EnvironmentLLVM.NullPointer))
            let slotRows = conditionalRows @ directCallbackRows @ directAbsenceRows
            let groups = slotRows |> List.groupBy (fun (call, _, _, _) -> call.Caller, call.Receiver)
            let receivers = groups |> List.map (fst >> snd) |> Set.ofList
            let actualGroups =
                image.Functions |> List.collect (fun fn ->
                    fn.Instructions |> List.choose (fun row ->
                        match row.Opcode, row.Callee with
                        | 45, Some receiver when receivers.Contains receiver -> Some((fn.Symbol, receiver), row)
                        | _ -> None))
                |> List.groupBy fst |> List.map (fun (key, rows) -> key, List.map snd rows) |> Map.ofList
            do! require (Set.ofList (List.map fst groups) = Set.ofSeq actualGroups.Keys)
                    "Native entry complete receiving-call caller inventory changed."
            let! pairs =
                groups |> collectList (fun ((caller, receiver), slots) ->
                    result {
                        let! fn = image.Functions |> List.filter (fun fn -> fn.Symbol = caller) |> only "Native entry lost its exact lowered caller."
                        let first, parameters, results, _ = List.head slots
                        do! require (slots |> List.forall (fun (call, actualParameters, actualResults, _) ->
                            call.Arity = first.Arity && actualParameters = parameters && actualResults = results))
                                "Native entry typed receiving-call signatures disagree."
                        let expected = slots |> List.groupBy (fun (call, _, _, _) -> call.Site, call.Position) |> List.sortBy (fst >> snd)
                        do! require ((expected |> List.map (fst >> snd) |> Set.ofList).Count = expected.Length)
                                "Native entry typed receiving-call positions are duplicated."
                        let actual = Map.find (caller, receiver) actualGroups |> List.sortBy _.Index
                        do! require (actual.Length = expected.Length) "Native entry complete receiving-call inventory changed."
                        return!
                            List.zip expected actual |> collectList (fun ((_, slots), row) ->
                                result {
                                    let source, _, _, _ = List.head slots
                                    do! require ((slots |> List.map (fun (call, _, _, _) -> call.Parameter) |> Set.ofList).Count = slots.Length)
                                            "Native entry typed receiving-call ordinals are duplicated."
                                    do! require (slots |> List.forall (fun (call, _, _, _) -> call.Parameter >= 0 && call.Parameter < call.Arity))
                                            "Native entry typed receiving-call ordinal is out of range."
                                    do! require (row.CallTarget = Some(EnvironmentLLVM.Global receiver) && row.Operands.Length = source.Arity)
                                            "Native entry changed its exact direct receiving target or arity."
                                    do! require (match row.CallSignature with
                                                 | Some signature -> signature.CallingConvention = 0u && not signature.Variadic
                                                                     && signature.Parameters.Length = parameters.Length
                                                                     && List.forall2 exact parameters signature.Parameters
                                                                     && (match results with
                                                                         | [] -> signature.Result.Kind = 0
                                                                         | [result] -> exact result signature.Result
                                                                         | _ -> false)
                                                 | None -> false)
                                            "Native entry lowered receiving call changed its complete CDecl signature."
                                    return!
                                        slots |> collectList (fun (call, _, _, expectation) ->
                                            result {
                                                match expectation with
                                                | DirectSlot(directCall, operand) ->
                                                    do! require (List.tryItem directCall.Parameter row.Operands = Some operand)
                                                            (match operand with
                                                             | EnvironmentLLVM.NullPointer -> "Optional absence native operand is not direct null at its exact receiving ordinal."
                                                             | _ -> "Closed callback lowered receiving operand changed its original code identity or ordinal.")
                                                    return [(directCall, row), Some(directCall, row)]
                                                | ConditionalSlot(presentCall, absentCall, symbol) ->
                                                    let! selectRow = verifyConditionalSelect fn row call.Parameter symbol
                                                    return [(presentCall, row), Some(presentCall, selectRow)
                                                            (absentCall, row), None]
                                            })
                                })
                    })
            let observedPairs, codeUsePairs = List.unzip pairs
            let observed = Map.ofList observedPairs
            let codeUses = codeUsePairs |> List.choose id |> Map.ofList
            do! verifyResultRetirements image observed
                    ((callbacks |> List.collect _.Retirements) @ (absences |> List.collect _.Retirements))
            let absent = absences |> List.map (fun plan ->
                let actual = observed[plan.Call]
                { Absence = NodeId.value plan.Account.Quote; Invocation = NodeId.value plan.Account.Invocation
                  Import = NodeId.value plan.Account.Import; Formal = NodeId.value plan.Account.Formal
                  Hypothesis = plan.Account.Contract.Hypothesis; BitcodeSha256 = image.Sha256; DataLayout = image.DataLayout
                  Call = {plan.Call with Position = actual.Index} }) |> List.toArray
            let! cbEvidence = closedCallbackEvidence image observed codeUses callbacks
            return cbEvidence, absent
    }

let verifyClosedCallbackImage image plans = verifyOptionalEntriesImage image plans [] |> Result.map fst
let verifyOptionalAbsenceImage image plans = verifyOptionalEntriesImage image [] plans |> Result.map snd

let verifyOptionalEntriesBitcode path callbacks absences =
    EnvironmentLLVM.observe path |> Result.bind (fun image ->
        verifyOptionalEntriesImage image callbacks absences
        |> Result.mapError (fun reason -> "Native entry lowered correspondence: " + reason))

let verifyClosedCallbackBitcode path plans = verifyOptionalEntriesBitcode path plans [] |> Result.map fst
let verifyOptionalAbsenceBitcode path plans = verifyOptionalEntriesBitcode path [] plans |> Result.map snd

/// The correspondence that owns one writable program storage entry. Each entry has
/// exactly one owner, decided by its published identity and shape alone; an entry no
/// correspondence claims stays an explicit admission failure (ledger R-FINAL).
type WritableOwner =
    | NativeEntryStorage
    | ProgramCallableCell
    | ClosedEnvironment
    | Unclaimed

let writableOwner (graph: Revision) (entry: ProgramStorageEntry) =
    match entry.Identity, entry.Shape with
    | _, ProgramStorageShape.NativeEntry _ -> NativeEntryStorage
    | ProgramStorageIdentity.BindingSlot _, ProgramStorageShape.CallableCell _ -> ProgramCallableCell
    | ProgramStorageIdentity.Allocation allocation, ProgramStorageShape.Bytes
        when (match graph.Nodes.TryFind allocation with
              | Some node -> (match node.Kind with SemanticKind.EnvironmentAllocate _ -> true | _ -> false)
              | None -> false) -> ClosedEnvironment
    | _ -> Unclaimed

/// One program-long mutable callable cell (Farscape #109) and the typed memory
/// operations its source-published writes and reads account for.
type CallableCellPlan = { Binding: NodeId; Symbol: string; Entry: ProgramStorageEntry; Memory: MemRefOp list; Claims: Map<string, ObligationInfo> }

let callableCellSymbol (binding: NodeId) = sprintf "__clef_callable_cell_%d" (NodeId.value binding)
let callableCellMemory (plan: CallableCellPlan) = plan.Memory
let callableCellEntries (plans: CallableCellPlan list) = plans |> List.map (fun plan -> plan.Symbol, plan.Entry)
let callableCellClaims (plans: CallableCellPlan list) = plans |> List.collect (fun plan -> plan.Claims |> Map.toList) |> Map.ofList

let private containsOperation target operation = Catalog.flatten operation |> Seq.contains target

let rec private dominatesInSeq (operations: MLIROp list) earlier later =
    match operations with
    | [] -> false
    | operation :: rest when operation = earlier ->
        rest |> List.exists (containsOperation later)
    | operation :: rest ->
        let nestedDominates =
            if containsOperation earlier operation && containsOperation later operation then
                match operation with
                | MLIROp.SCFOp(SCFOp.If(_, yes, no, _)) ->
                    dominatesInSeq yes earlier later
                    || (match no with Some ops -> dominatesInSeq ops earlier later | None -> false)
                | MLIROp.SCFOp(SCFOp.IndexSwitch(_, cases, fallback, _)) ->
                    (cases |> List.exists (fun (_, body) -> dominatesInSeq body earlier later))
                    || dominatesInSeq fallback earlier later
                | MLIROp.SCFOp(SCFOp.While(condition, body)) ->
                    dominatesInSeq condition earlier later
                    || (List.contains earlier condition && (body |> List.exists (containsOperation later)))
                    || dominatesInSeq body earlier later
                | MLIROp.SCFOp(SCFOp.For(_, _, _, _, body))
                | MLIROp.Block(_, body)
                | MLIROp.Region body ->
                    dominatesInSeq body earlier later
                | _ -> false
            else false
        nestedDominates || dominatesInSeq rest earlier later

/// Account for the portable operations of source-published local callable cells.
let prepareStackCallableCellMemory (input: BackEndInput) : Result<MemRefOp list, RealizationError> =
    result {
        let fail reason = Error ("Callable cell artifact correspondence: " + reason)
        let! catalog =
            match input.Catalog with
            | Some c -> Ok c
            | None -> fail "Stack callable cell lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let all = input.Operations |> List.collect (Catalog.flatten >> Seq.toList)
        let check condition reason = if condition then Ok () else fail reason
        let functions =
            all
            |> List.choose (function
                | MLIROp.FuncOp(FuncDef(name, _, _, body, _))
                | MLIROp.NoUnwindFunction(FuncDef(name, _, _, body, _)) -> Some(name, body)
                | _ -> None)
        let value = Names.value
        let cellType = TMemRefStatic(1, TIndex)
        return!
            graph.Emission.Callable.MutableStorage
            |> Map.toList
            |> collectList (fun (binding, storage) ->
                result {
                    if graph.Codata.Escapes.TryFind binding <> Some EscapeKind.StackScoped then
                        return []
                    else
                        do! check (storage.Binding = binding && storage.Captures.IsEmpty && storage.Borrows.IsEmpty && storage.EnvironmentBytes.IsNone)
                                "The stack cell differs from its published storage protocol."
                        let cell = value binding 0
                        let checkZero index =
                            check ((all |> List.filter ((=) (MLIROp.IndexOp(IndexOp.IndexConst(index, 0L))))).Length = 1)
                                "The stack cell access has no exact zero index."
                        let exactSingle op reason =
                            check ((all |> List.filter ((=) op)).Length = 1) reason
                        let! ownerBody, allocaMem =
                            result {
                                let allocaMem = MemRefOp.Alloca(cell, cellType, None)
                                let allocaOp = MLIROp.MemRefOp allocaMem
                                do! exactSingle allocaOp "The stack cell allocation is missing or duplicated."
                                let owners = functions |> List.filter (fun (_, body) -> body |> List.exists (containsOperation allocaOp))
                                match owners with
                                | [(_, body)] -> return body, allocaMem
                                | _ -> return! fail "The stack cell allocation lacks a unique owning function."
                            }
                        let writeOps constants (write: MutableCallableWrite) =
                            result {
                                do! checkZero (value constants 2)
                                do! check (List.tryItem write.Alternative storage.Alternatives = Some write.Value
                                           && (all |> List.filter ((=) (MLIROp.IndexOp(IndexOp.IndexConst(value constants 3, int64 write.Alternative))))).Length = 1)
                                        "A cell write stores a discriminator other than its published alternative."
                                return MemRefOp.Store(value constants 3, cell, [value constants 2], TIndex, cellType)
                            }
                        let! initMem = writeOps binding storage.Initializer
                        let initOp = MLIROp.MemRefOp initMem
                        do! exactSingle initOp "The stack cell initializer store is missing or duplicated."
                        do! check (dominatesInSeq ownerBody (MLIROp.MemRefOp allocaMem) initOp)
                                "A stack cell initializer precedes or is unreachable from its allocation."
                        let! writeMems =
                            storage.Writes |> mapList (fun write ->
                                result {
                                    let! mem = writeOps write.Site write
                                    let op = MLIROp.MemRefOp mem
                                    do! exactSingle op "The stack cell write is missing or duplicated."
                                    do! check (dominatesInSeq ownerBody initOp op)
                                            "A stack cell write precedes or is unreachable from its initializer."
                                    return mem
                                })
                        let! readMems =
                            storage.Reads |> Set.toList |> mapList (fun read ->
                                result {
                                    do! checkZero (value read 0)
                                    let mem = MemRefOp.Load(value read 1, cell, [value read 0], TIndex, cellType)
                                    let op = MLIROp.MemRefOp mem
                                    do! exactSingle op "The stack cell read is missing or duplicated."
                                    do! check (dominatesInSeq ownerBody initOp op)
                                            "A stack cell read precedes or is unreachable from its initializer."
                                    return mem
                                })
                        return allocaMem :: initMem :: (writeMems @ readMems)
                })
    }

/// Correspondence for each program-long callable cell, keyed to its own inventory
/// entry: Baker's residence, the published storage protocol, the index-word extent,
/// the startup initializer and every published write and read. It checks their
/// realization; it does not discover a replacement plan.
let prepareCallableCells (input: BackEndInput) : Result<CallableCellPlan list, RealizationError> =
    let cells = input.WritableStorage |> List.filter (fun (_, entry) ->
        match entry.Shape with ProgramStorageShape.CallableCell _ -> true | _ -> false)
    if cells.IsEmpty then Ok [] else
    result {
        let fail reason = Error ("Callable cell artifact correspondence: " + reason)
        let check condition reason = if condition then Ok () else fail reason
        let! catalog =
            match input.Catalog with
            | Some c -> Ok c
            | None -> fail "Callable cell lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let publication = graph.Emission
        let! startup =
            match publication.Storage.Startup with
            | Some startup -> Ok startup
            | None -> fail "The cell has no settled program startup."
        let all = input.Operations |> List.collect (Catalog.flatten >> Seq.toList)
        let! startupBody =
            input.Operations |> List.choose (function
                | MLIROp.FuncOp(FuncDef(symbol, _, _, body, _)) when symbol = startup.Symbol -> Some body
                | _ -> None)
            |> function [body] -> Ok body | _ -> fail "The program startup definition is missing or duplicated."
        let cellType = TMemRefStatic(1, TIndex)
        let value = Names.value
        let writeOps (cellRef: SSA) (constants: NodeId) (write: MutableCallableWrite) symbol =
            result {
                let tag = value constants 3
                do! check ((all |> List.filter ((=) (MLIROp.IndexOp(IndexOp.IndexConst(tag, int64 write.Alternative))))).Length = 1)
                        "A cell write stores a discriminator other than its published alternative."
                return
                    [ MemRefOp.GetGlobal(cellRef, symbol, cellType)
                      MemRefOp.Store(tag, cellRef, [value constants 2], TIndex, cellType) ]
            }
        return!
            cells |> mapList (fun (symbol, entry) ->
                result {
                    let! binding = match entry.Identity with ProgramStorageIdentity.BindingSlot binding -> Ok binding | _ -> fail "The cell is not a binding slot."
                    do! check (graph.Codata.Escapes.TryFind binding = Some EscapeKind.StaticLifetime)
                            "The cell lacks its published program-long residence."
                    do! check (publication.Storage.ProgramStorage.Entries.TryFind entry.Identity = Some entry)
                            "The cell lost its exact source inventory entry."
                    do! check (symbol = callableCellSymbol binding) "The cell symbol no longer names its source binding."
                    let! storage =
                        match publication.Callable.MutableStorage.TryFind binding with
                        | Some storage when storage.Binding = binding && storage.SourceType = entry.SourceType
                                            && entry.Shape = ProgramStorageShape.CallableCell storage.EnvironmentBytes -> Ok storage
                        | _ -> fail "The cell entry differs from its published storage protocol."
                    do! check storage.EnvironmentBytes.IsNone "A retained-environment cell requires its environment correspondence."
                    let! bits =
                        graph.Platform.Pointer
                        |> Result.mapError (fun reason -> "Callable cell artifact: The cell extent or alignment differs from its index word: " + reason)
                    do! check (bits > 0 && bits % 8 = 0 && entry.Bytes = bits / 8 && entry.Alignment = bits / 8)
                            "The cell extent or alignment differs from its index word."
                    do! check (all |> List.exists (function
                               | MLIROp.GlobalMemref(name, ty, Some authority) -> name = symbol && ty = cellType && authority = entry
                               | _ -> false))
                            "The cell global differs from its index-word declaration."
                    do! check (startup.ValueBindings.Contains binding
                               && (startup.Initializers |> List.filter (fun row -> row.Binding = binding)).Length = 1)
                            "The cell has no exact startup initializer."
                    let! initializer = writeOps (value binding 0) binding storage.Initializer symbol
                    do! check (initializer |> List.forall (fun operation -> startupBody |> List.contains (MLIROp.MemRefOp operation)))
                            "The cell initializer is not written by its startup definition."
                    // Typed-order account: the startup writes the cell before it enters the source program.
                    let! entrySymbol =
                        match Alex.CodeGeneration.CallableSymbols.tryBinding graph startup.SourceLambda with
                        | Some s -> Ok s
                        | None -> fail "The program startup has no published source entry symbol."
                    let entryCall = startupBody |> List.tryFindIndex (function MLIROp.FuncOp(FuncCall(_, callee, _)) -> callee = entrySymbol | _ -> false)
                    let initializerStore = startupBody |> List.tryFindIndex ((=) (MLIROp.MemRefOp(List.last initializer)))
                    do! check (match initializerStore, entryCall with Some store, Some call -> store < call | _ -> false)
                            "The cell initializer is not written before the startup enters the source program."
                    // The cell's initialization order: every published use of the cell is ordered
                    // after its startup initializer, under the current order proof for this binding.
                    let! order =
                        match publication.Storage.ProgramInitializationOrders.TryFind binding with
                        | Some o -> Ok o
                        | None -> fail "The cell has no initialization order account."
                    let participants = order.Participants
                    let role r = participants |> List.filter (fun (p: Participant) -> p.Role = r)
                    let single r = match role r with [p] -> Ok p.Node | _ -> fail "The cell's order relation disagrees with its startup identities."
                    let initialization = startup.Initializers |> List.find (fun row -> row.Binding = binding)
                    let! initBinding = single ParticipantRole.InitializationBinding
                    let! initValue = single ParticipantRole.InitializationValue
                    let! initSpine = single ParticipantRole.InitializationSpine
                    let! initEntry = single ParticipantRole.InitializationEntry
                    do! check (order.Binding = binding
                               && initBinding = binding
                               && initValue = initialization.Initializer
                               && initSpine = startup.Spine
                               && initEntry = startup.EntryLambda)
                            "The cell's order relation disagrees with its startup identities."
                    do! check (graph.ObligationSources.TryFind order.Claim = Some [participants |> List.map (fun p -> p.Node)])
                            "The cell's order proof has missing, duplicated or stale constraints."
                    let uses = role ParticipantRole.InitializationUse
                    let phases = role ParticipantRole.InitializationPhase
                    // The order account names exactly the cell's published uses: every read and every
                    // write destination, each once. A use left out of the account is never ordered.
                    let publishedUses = Set.union storage.Reads (storage.Writes |> List.map (fun w -> w.Destination) |> Set.ofList)
                    let orderedUses = uses |> List.map (fun u -> u.Node)
                    do! check (uses |> List.forall (fun u -> u.Group = u.Node)
                               && orderedUses.Length = (List.distinct orderedUses).Length
                               && Set.ofList orderedUses = publishedUses)
                            "The cell's order account does not name exactly its published reads and write destinations."
                    do! check ((phases |> List.map (fun p -> p.Group) |> List.sort) = (uses |> List.map (fun u -> u.Node) |> List.sort)
                               && phases |> List.forall (fun p -> initialization.Ordinal < p.Ordinal && p.Ordinal <= startup.Initializers.Length))
                            "A cell use is not ordered after its initialization."
                    let! proof =
                        match graph.CurrentClaims.TryFind order.Claim with
                        | Some info when List.contains info graph.Obligations -> Ok info
                        | _ -> fail "The cell's order proof is not a current claim."
                    do! check (proof.Body = ObligationBody.ProgramInitializationOrder(initialization.Ordinal, startup.Initializers.Length, phases |> List.map (fun p -> p.Ordinal)))
                            "The cell's order formula does not retain its source phases."
                    let! writes = storage.Writes |> collectList (fun write -> writeOps (value write.Site 5) write.Site write symbol)
                    let reads = storage.Reads |> Set.toList |> List.collect (fun read ->
                        [ MemRefOp.GetGlobal(value read 5, symbol, cellType)
                          MemRefOp.Load(value read 1, value read 5, [value read 0], TIndex, cellType) ])
                    return { Binding = binding; Symbol = symbol; Entry = entry; Memory = initializer @ writes @ reads; Claims = Map.ofList [ proof.Id, proof ] }
                })
    }

/// Absence of writable source objects does not admit stack/cell environments.
/// Their operations remain outside the enclosing artifact inventory. This
/// correspondence owns only the closed environment allocations (`writableOwner`);
/// other writable entries are claimed by their own correspondences.
let prepare (input: BackEndInput) : Result<Plan option, RealizationError> =
    if input.WritableStorage.IsEmpty then Ok None else
    result {
        let! catalog = input.Catalog |> need "Writable environment lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let owned = input.WritableStorage |> List.filter (fun (_, entry) -> writableOwner graph entry = ClosedEnvironment)
        if owned.IsEmpty then return None else
        let publication = graph.Emission
        let! startup = publication.Storage.Startup |> need "Writable environment lacks its settled startup."
        do! require (publication.Storage.ProgramStorage.Unresolved.IsEmpty) "Writable source inventory is unresolved."
        let! ownedLayouts =
            owned |> mapList (fun (_, entry) ->
                match entry.Identity with
                | ProgramStorageIdentity.Allocation allocation ->
                    match graph.Nodes[allocation].Kind with
                    | SemanticKind.EnvironmentAllocate owner ->
                        graph.Codata.EnvironmentLayouts.TryFind owner |> need "An environment allocation lacks its published layout."
                    | _ -> Error "Environment artifact correspondence: Only explicit program environment allocations are admitted."
                | _ -> Error "Environment artifact correspondence: Binding-slot storage requires a separate correspondence.")
            |> Result.map List.distinct
        let! layout = ownedLayouts |> only "Only one closed scalar environment schema is currently admitted."
        let! slot = layout.Slots |> only "Only one copied scalar field is currently admitted; retained references and larger schemas require their own correspondence."
        let! scalarType =
            match slot.Holds, slot.Field.Slot with
            | CaptureSlotKind.Scalar((SettledSlot.Integer _ | SettledSlot.Bool) as settled), actual when settled = actual ->
                SettledScalar.tryType settled |> need "The settled scalar field has no admitted physical vocabulary."
            | _ -> Error "Environment artifact correspondence: Only copied integer/Boolean fields are admitted; captured views, pointers, cells and deferred identities require separate lifetime evidence."
        let! bits =
            match scalarType with
            | TInt(IntWidth bits) when bits > 0 && bits <= 64 -> Ok bits
            | _ -> Error "Environment artifact correspondence: The settled scalar field exceeds the bounded integer/Boolean observer."
        do! require (slot.IsCapture && slot.Field.Offset = Some 0 && slot.Field.Size = Some layout.Bytes &&
                     slot.Field.Align = Some layout.Alignment && layout.Bytes = (bits + 7) / 8)
                "The copied scalar field does not exactly occupy its source-owned allocation."
        let envType = TMemRefStatic(layout.Bytes, TInt(IntWidth 8))
        let fieldType = TMemRefStatic(1, scalarType)
        let nodes = graph.Nodes
        let info id =
            match graph.CurrentClaims.TryFind id with
            | Some info when List.contains info graph.Obligations -> Ok info
            | _ -> Error "Environment artifact correspondence: Required current claim is absent."
        let constraintSources id expected =
            require (graph.ObligationSources.TryFind id = Some [expected]) "Proof citizen has missing, duplicated or stale constraints."
        let proofClaims = ResizeArray<ObligationInfo>()
        let! layoutProof = layout.Obligations |> only "Environment requires one exact layout proof."
        let! layoutInfo = info layoutProof
        do! require (layoutInfo.Body = ObligationBody.ContinuationLayout([(0, layout.Bytes, layout.Alignment)], layout.Bytes, layout.Alignment))
                "Layout proof differs from the exact copied field."
        let! layoutSourcesList = graph.ObligationSources.TryFind layoutProof |> need "Layout proof has no constraints."
        let! layoutSources = layoutSourcesList |> only "Layout proof has duplicate constraints."
        do! require ([layout.Owner; slot.Source; layout.Implementation; layout.Formal] |> List.forall (fun id -> List.contains id layoutSources))
                "Layout proof omits an environment participant."
        proofClaims.Add layoutInfo
        let rows role group (participants: Participant list) = participants |> List.filter (fun p -> p.Role = role && p.Group = group)
        let one role group participants = rows role group participants |> only (sprintf "Missing or duplicate %s participant." (describeParticipantRole role)) |> Result.map _.Node
        let definitions = catalog.Units |> List.collect _.Definitions |> List.choose (fun row ->
            match row.Operation with
            | MLIROp.FuncOp(FuncDef(symbol, parameters, results, body, _)) -> Some(symbol, row.Occurrence.Focus.Id, parameters, results, body)
            | _ -> None)
        let definition symbol = definitions |> List.filter (fun (name, _, _, _, _) -> name = symbol) |> only ("Missing or duplicate definition " + symbol)
        let symbol id = Alex.CodeGeneration.CallableSymbols.tryBinding graph id |> need "Source callable lacks its published symbol."
        let! implementationSymbol = symbol layout.Implementation
        let! _, implementationOwner, implementationParameters, _, implementationBody = definition implementationSymbol
        do! requireTyped implementationBody
        let formal owner id =
            result {
                let! compList =
                    publication.Callable.Arguments.TryFind owner |> Option.bind (Map.tryFind id)
                    |> need "Source formal lacks physical components."
                return! compList |> only "Unsupported multi-component source formal."
            }
        let! environmentFormal = formal implementationOwner layout.Formal
        do! require (environmentFormal = 0 && (implementationParameters |> List.tryHead |> Option.exists (fun (_, ty) -> ty = envType)))
                "Implementation environment is not its exact leading formal."
        // The invocation scalar is the implementation lambda's other source formal. Its
        // physical component (Callable.Arguments) and carrier (the occurrence representation
        // LambdaWitness emits the parameter from) are published; the emitted parameter list
        // must realize them, it is never the authority for them.
        let! scalarFormal =
            match nodes[layout.Implementation].Kind with
            | SemanticKind.Lambda(parameters, _, _, _, _) ->
                parameters |> List.map (fun (_, _, id) -> id) |> List.filter ((<>) layout.Formal)
                |> only "Only one scalar invocation formal beside the environment is admitted."
            | _ -> Error "Environment artifact correspondence: Implementation is not its source lambda."
        let! implScalarFormalComp = formal implementationOwner scalarFormal
        do! require (implScalarFormalComp = 1) "Implementation scalar formal is not its exact second physical component."
        let! implementationScalarType = Alex.CodeGeneration.TypeMapping.valueTypeAt graph scalarFormal
        let! implementationScalarBits =
            match implementationScalarType with
            | TInt(IntWidth width) when width > 0 && width <= 64 -> Ok width
            | _ -> Error "Environment artifact correspondence: The invocation scalar formal exceeds the bounded integer/Boolean observer."
        do! require ((implementationParameters |> List.map snd) = [envType; implementationScalarType])
                "Implementation formals differ from their source-published carriers."
        let reservations = publication.Storage.EnvironmentReservations
        let! objects = owned |> mapList (fun (name, entry) ->
            result {
                let! allocation = match entry.Identity with ProgramStorageIdentity.Allocation id -> Ok id | _ -> Error "Environment artifact correspondence: Binding-slot storage requires a separate correspondence."
                do! require (publication.Storage.ProgramStorage.Entries.TryFind entry.Identity = Some entry && entry.Shape = ProgramStorageShape.Bytes)
                        "Writable object lost its exact source inventory entry."
                do! require (entry.Space.Kind = BAREWire.Platform.MemoryKind.Data)
                        "Only file-backed data residence is currently admitted; other writable regions require separate artifact accounting."
                do! require (entry.Bytes = layout.Bytes && entry.Alignment = layout.Alignment &&
                             graph.Codata.Escapes.TryFind allocation = Some EscapeKind.StaticLifetime)
                        "Allocation lacks its exact extent, alignment and no-release program residence."
                do! require (name = Alex.Patterns.MemoryPatterns.staticValueName allocation) "Writable symbol no longer names its source allocation."
                do! require (match nodes[allocation].Kind with SemanticKind.EnvironmentAllocate owner -> owner = layout.Owner | _ -> false)
                        "Only explicit program environment allocations are admitted."
                let! residence = publication.Storage.EnvironmentResidences.TryFind allocation |> need "Allocation lacks its current admitted residence account."
                let! reservationAccount = reservations.TryFind residence.ReservationClaim |> need "Allocation lacks its exact current reservation account."
                let participants = reservationAccount.Participants
                do! require (residence.Allocation = allocation && reservationAccount.Claim = residence.ReservationClaim &&
                             reservationAccount.Allocation = allocation && reservationAccount.Binding = residence.Binding &&
                             residence.Owner = layout.Owner && residence.Implementation = layout.Implementation && residence.Formal = layout.Formal &&
                             residence.LayoutClaims = layout.Obligations)
                        "Residence and reservation accounts disagree with the current allocation and layout."
                do! constraintSources reservationAccount.Claim (List.map (fun (participant: Participant) -> participant.Node) participants)
                let! binding = one ParticipantRole.EnvironmentBinding allocation participants
                let! initializer = one ParticipantRole.EnvironmentInitializer allocation participants
                do! require (binding = reservationAccount.Binding && initializer = reservationAccount.Initializer)
                        "Reservation binding or initializer differs from its current participant account."
                let checkOne role group expected reason =
                    result {
                        let! actual = one role group participants
                        do! require (actual = expected) reason
                    }
                do! checkOne ParticipantRole.EnvironmentOwner allocation layout.Owner "Reservation role identities disagree with the source allocation."
                do! checkOne ParticipantRole.EnvironmentImplementation allocation layout.Implementation "Reservation role identities disagree with the source allocation."
                do! checkOne ParticipantRole.EnvironmentFormal allocation layout.Formal "Reservation role identities disagree with the source allocation."
                do! checkOne ParticipantRole.EnvironmentLayoutProof allocation layoutProof "Reservation role identities disagree with the source allocation."
                do! checkOne ParticipantRole.EnvironmentSpace allocation entry.SpaceNode "Reservation role identities disagree with the source allocation."
                do! require (not (rows ParticipantRole.EnvironmentAuthorityInput allocation participants).IsEmpty &&
                             not (rows ParticipantRole.EnvironmentDeclarationInput allocation participants).IsEmpty)
                        "Reservation omits source ownership or space declaration premises."
                let! constructor = one ParticipantRole.EnvironmentConstructor allocation participants
                do! require (List.contains constructor layoutSources) "Layout proof omits the constructor."
                let! callParticipant = participants |> List.filter (fun p -> p.Role = ParticipantRole.EnvironmentCall) |> only "Allocation requires one exact factory call."
                let call = callParticipant.Node
                do! require (callParticipant.Group = call) "Factory call group is stale."
                let! factory = one ParticipantRole.EnvironmentFactory call participants
                let! destination = one ParticipantRole.EnvironmentDestination call participants
                let! resultFormal = one ParticipantRole.EnvironmentFormal call participants
                do! checkOne ParticipantRole.EnvironmentConstructor call constructor "Factory destination no longer owns this allocation."
                do! checkOne ParticipantRole.EnvironmentAllocation call allocation "Factory destination no longer owns this allocation."
                do! require (graph.Codata.EnvironmentDestinations.TryFind constructor = Some resultFormal)
                        "Factory destination no longer owns this allocation."
                let! resultAccount = publication.Storage.EnvironmentFactoryResults.TryFind call |> need "Factory call lacks its current result account."
                do! require (resultAccount.Call = call && resultAccount.Ordinal = callParticipant.Ordinal &&
                             resultAccount.Factory = factory && resultAccount.Constructor = constructor && resultAccount.Formal = resultFormal &&
                             resultAccount.Allocation = allocation && resultAccount.Destination = destination)
                        "Factory call has no exact source result correspondence."
                let! instance = publication.Callable.ProgramInstances.TryFind binding |> need "Binding has no source-owned program instance."
                do! require (instance.Allocation = Some allocation && instance.Carrier.Implementation = layout.Implementation && instance.Participants.Contains allocation)
                        "Binding instance differs from its owned allocation."
                let! initialization = startup.Initializers |> List.filter (fun row -> row.Binding = binding && row.Initializer = initializer) |> only "Allocation has no exact startup initializer."
                let! reservation = info reservationAccount.Claim
                do! require (reservation.Body = ObligationBody.EnvironmentStorageReservation(Some entry.Bytes, Some entry.Alignment, Some entry.Space.Capacity, Some entry.Space.Alignment, Some entry.Space.Granularity))
                        "Reservation formula differs from actual source object and space."
                proofClaims.Add reservation
                return
                    { Allocation = allocation; Binding = binding; Initializer = initializer; Ordinal = initialization.Ordinal; Symbol = name; Entry = entry
                      Call = call; Constructor = constructor; Factory = factory; Destination = destination; Reservation = reservation }
            })
        let admittedClaims = objects |> List.map (fun row -> publication.Storage.EnvironmentResidences[row.Allocation].ReservationClaim) |> Set.ofList
        let ownedEntries = publication.Storage.ProgramStorage.Entries.Values |> Seq.filter (fun entry -> writableOwner graph entry = ClosedEnvironment) |> Seq.length
        do! require (objects.Length = ownedEntries &&
                     admittedClaims = Set.ofSeq reservations.Keys && objects.Length = publication.Storage.EnvironmentResidences.Count)
                "Source writable/reservation inventories have an unpaired object."
        let! factory = objects |> List.map _.Factory |> List.distinct |> only "Only one scalar-copy factory is currently admitted."
        let! constructor = objects |> List.map _.Constructor |> List.distinct |> only "Factory constructors differ."
        let! factorySymbol = symbol factory
        let! _, factoryOwner, factoryParameters, _, factoryBody = definition factorySymbol
        do! requireTyped factoryBody
        let destination = graph.Codata.EnvironmentDestinations[constructor]
        let! destinationFormal = formal factoryOwner destination
        let! source =
            match nodes[constructor].Kind with
            | SemanticKind.EnvironmentCreate(owner, [(field, source)]) when owner = layout.Owner && field = slot.Source -> Ok source
            | _ -> Error "Environment artifact correspondence: Constructor does not copy its exact scalar field."
        let! sourceFormal = formal factoryOwner source
        do! require (destinationFormal = 0 && sourceFormal = 1 && (factoryParameters |> List.map snd) = [envType; scalarType])
                "Only an exact leading destination and one copied scalar formal are admitted."
        let expectedMemory = ResizeArray<MemRefOp>()
        let all = input.Operations |> List.collect (Catalog.flatten >> Seq.toList)
        let findOperation expected =
            definitions |> List.collect (fun (symbol, _, _, _, body) -> body |> List.mapi (fun index operation -> symbol, index, operation))
            |> List.filter (fun (_, _, operation) -> operation = expected) |> only "Required environment operation lacks one exact top-level occurrence."
        let expect body operation = require (body |> List.filter ((=) operation) |> List.length = 1) (sprintf "Missing or duplicated field operand/operation: %s" (describeMLIROp operation))
        let expectMemory body operation =
            result {
                do! expect body (MLIROp.MemRefOp operation)
                expectedMemory.Add operation
            }
        let initializerNames = Names.continuationValue constructor 1
        do! expect factoryBody (MLIROp.ArithOp(ArithOp.ConstI(initializerNames 0, 0I, TIndex)))
        do! expectMemory factoryBody (MemRefOp.View(initializerNames 1, Arg destinationFormal, initializerNames 0, envType, fieldType))
        do! expect factoryBody (MLIROp.ArithOp(ArithOp.ConstI(initializerNames 2, 0I, TIndex)))
        let store = MemRefOp.StoreAligned(Arg sourceFormal, initializerNames 1, [initializerNames 2], scalarType, fieldType, 1)
        do! expectMemory factoryBody store
        let storePosition = factoryBody |> List.findIndex ((=) (MLIROp.MemRefOp store))
        let returns = factoryBody |> List.indexed |> List.choose (fun (index, operation) -> match operation with MLIROp.FuncOp(Return values) -> Some(index, values) | _ -> None)
        let! returnPosition, returned = returns |> only "Factory must have one direct return."
        do! require (storePosition < returnPosition && (returned |> List.map _.SSA) = [Names.callableCode layout.Owner; Arg destinationFormal])
                "Factory must initialize and return the exact owned environment."
        let! reads =
            nodes.Values
            |> Seq.toList
            |> chooseList (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentRead(environment, field) when node.IsReachable -> Ok (Some(node.Id, environment, field))
                | SemanticKind.EnvironmentBorrow _ | SemanticKind.EnvironmentWrite _ when node.IsReachable ->
                    Error "Environment artifact correspondence: Borrowed or mutable environment fields need their own lifetime/access proof."
                | _ -> Ok None)
        do! require (not reads.IsEmpty) "The closed environment has no admitted read."
        for site, environment, field in reads do
            do! require ((environment = layout.Formal || publication.Callable.AliasTargets.TryFind environment = Some layout.Formal) && field = slot.Source)
                    "Read names a foreign environment or field."
            let s = Names.value site
            do! expect implementationBody (MLIROp.ArithOp(ArithOp.ConstI(s 2, 0I, TIndex)))
            do! expectMemory implementationBody (MemRefOp.View(s 3, Arg environmentFormal, s 2, envType, fieldType))
            do! expect implementationBody (MLIROp.ArithOp(ArithOp.ConstI(s 4, 0I, TIndex)))
            do! expectMemory implementationBody (MemRefOp.LoadAligned(s 0, s 3, [s 4], scalarType, fieldType, 1))
        let orderRows = publication.Storage.ProgramInitializationOrders |> Map.toList
        let observedReads = ResizeArray<OrderedRead>()
        let initializationPositions = ResizeArray<int * int>()
        let callFacts = ResizeArray<Call>()
        let startupSymbol = startup.Symbol
        let! _, startupOwner, _, _, startupBody = definition startupSymbol
        do! requireTyped startupBody
        let scalarName owner id = Names.resultOf Alex.Target.TargetPlatform.CPU graph [owner] id
        // Each verified call's scalar constant, keyed by its body and name: one literal may feed
        // several verified calls through an immutable local alias, which is checked after all
        // calls are known.
        let constantUses = ResizeArray<(string * SSA) * (MLIROp list * int * int)>()
        // A scalar actual reaches its formal at the formal's width. Its published carrier
        // (the occurrence representation Alex emits the constant at) either already has that
        // width, or CCS publishes one meet for this call and operand (Codata.Meets) that Alex
        // transcribes (PSGCombinators.adaptOperand). Both are read here, never inferred: a
        // missing, foreign, narrowing or lossy meet, a constant at another width, or any other
        // producer or consumer of the constant and the meet value is a refusal.
        let exactCall symbol site target owner body environment scalar formalBits =
            result {
                let formalType = TInt(IntWidth formalBits)
                let matching = body |> List.indexed |> List.choose (fun (position, operation) ->
                    match operation with
                    | MLIROp.FuncOp(FuncCall(results, callee, arguments)) when results |> List.exists (fun result -> result.SSA = Names.value site 0) -> Some(position, callee, arguments)
                    | _ -> None)
                let! position, callee, arguments = matching |> only "Source call has no unique physical occurrence."
                let! constant = scalarName owner scalar
                let! carrier = Alex.CodeGeneration.TypeMapping.valueTypeAt graph scalar
                let published = Alex.Traversal.TransferTypes.meetFor graph site scalar
                let! actual, consumer =
                    match published with
                    | None ->
                        result {
                            do! require (carrier = formalType) "Scalar actual carrier differs from its formal width without a published meet."
                            return constant, position
                        }
                    | Some(meet, adapted) ->
                        result {
                            do! require (meet.Consumer = site && meet.Operand = scalar) "Published scalar meet names a different consumer or operand."
                            do! require (meet.To = formalBits && meet.From > 0 && meet.From < meet.To) "Published scalar meet does not widen the scalar actual to its exact formal width."
                            do! require (carrier = TInt(IntWidth meet.From)) "Published scalar meet does not start at the actual's published carrier."
                            let! extension =
                                match meet.Adapt with
                                | MeetKind.ExtendUnsigned -> Ok (ArithOp.ExtUI(adapted, constant, carrier, formalType))
                                | MeetKind.ExtendSigned -> Ok (ArithOp.ExtSI(adapted, constant, carrier, formalType))
                                | _ -> Error "Environment artifact correspondence: Published scalar meet is not an integer extension."
                            let! extensionPosition =
                                body |> List.indexed |> List.filter (fun (_, operation) -> operation = MLIROp.ArithOp extension) |> List.map fst
                                |> only "Call lost its exact source-published scalar extension."
                            do! require (extensionPosition < position) "Scalar extension does not precede its call."
                            let! mentioned = positionsMentioning body adapted
                            do! require (mentioned = [extensionPosition; position])
                                    "Scalar extension value is defined or used outside its exact call."
                            return adapted, extensionPosition
                        }
                do! require (callee = target && arguments = [{ SSA = environment; Type = envType }; { SSA = actual; Type = formalType }])
                        "Call substituted its environment instance or copied scalar operand."
                let! constantPosition, value =
                    body |> List.indexed |> List.choose (function
                        | index, MLIROp.ArithOp(ArithOp.ConstI(result, value, ty)) when result = constant && ty = carrier -> Some(index, value)
                        | _ -> None)
                    |> only "This bounded lowering observer requires the source call's concrete scalar constant."
                do! require (constantPosition < consumer) "Scalar constant does not precede its extension or call."
                constantUses.Add((symbol, constant), (body, constantPosition, consumer))
                match published with
                | Some(meet, _) ->
                    let bound exponent = System.Numerics.BigInteger.Pow(2I, exponent)
                    let preserved =
                        match meet.Adapt with
                        | MeetKind.ExtendUnsigned -> value >= 0I && value < bound meet.From
                        | MeetKind.ExtendSigned -> value >= -(bound (meet.From - 1)) && value < bound (meet.From - 1)
                        | _ -> false
                    do! require preserved "Scalar extension does not preserve the exact source literal."
                | None -> ()
                let! literal = publication.Callable.AliasTargets.TryFind scalar |> need "Scalar actual lacks its source endpoint."
                do! require (match nodes[literal].Kind with
                             | SemanticKind.Literal(NativeLiteral.Int(expected, _)) -> slot.Field.Slot <> SettledSlot.Bool && value = bigint expected
                             | SemanticKind.Literal(NativeLiteral.UInt(expected, _)) -> slot.Field.Slot <> SettledSlot.Bool && value = bigint expected
                             | SemanticKind.Literal(NativeLiteral.Bool expected) -> slot.Field.Slot = SettledSlot.Bool && value = (if expected then 1I else 0I)
                             | _ -> false) "Call constant differs from its exact source literal; nonliteral scalar ingress requires further correspondence."
                return position, value
            }
        for object in objects do
            let operation = MemRefOp.GetGlobal(Names.value object.Allocation 0, object.Symbol, envType)
            do! expectMemory startupBody operation
            let! call = publication.Callable.Calls.TryFind object.Call |> need "Factory invocation lacks its source call projection."
            do! require (call.Parameters.Length = call.Arguments.Length) "Factory source call parameter and argument counts differ."
            let! scalar = List.zip call.Parameters call.Arguments |> List.choose (fun ((_, _, parameter), actual) -> if parameter = source then Some actual else None) |> only "Factory source call does not retain its copied scalar actual."
            let! position, value = exactCall startupSymbol object.Call factorySymbol startupOwner startupBody (Names.value object.Allocation 0) scalar bits
            initializationPositions.Add(object.Ordinal, position)
            callFacts.Add { Site = object.Call; Function = startupSymbol; Position = position; Callee = factorySymbol; Object = object.Symbol; Extent = layout.Bytes; Scalar = value; Bits = bits }
        for bindingKey, orderAccount in orderRows do
            let participants = orderAccount.Participants
            do! require (bindingKey = orderAccount.Binding) "Order account differs from its current binding identity."
            do! constraintSources orderAccount.Claim (List.map (fun (participant: Participant) -> participant.Node) participants)
            let! bindingParticipant = participants |> List.filter (fun p -> p.Role = ParticipantRole.InitializationBinding) |> only "Order proof lacks its exact binding."
            let binding = bindingParticipant.Node
            do! require (bindingParticipant.Group = binding && binding = orderAccount.Binding) "Order binding group is stale."
            let! initialization = startup.Initializers |> List.filter (fun row -> row.Binding = binding) |> only "Order binding is absent from startup."
            let checkOrderOne role expected =
                result {
                    let! actual = one role binding participants
                    do! require (actual = expected) "Order relation disagrees with current startup identities."
                }
            do! checkOrderOne ParticipantRole.InitializationValue initialization.Initializer
            do! checkOrderOne ParticipantRole.InitializationSpine startup.Spine
            do! checkOrderOne ParticipantRole.InitializationEntry startup.EntryLambda
            let phases = participants |> List.filter (fun p -> p.Role = ParticipantRole.InitializationPhase)
            let! proof = info orderAccount.Claim
            do! require (proof.Body = ObligationBody.ProgramInitializationOrder(initialization.Ordinal, startup.Initializers.Length, phases |> List.map (fun (p: Participant) -> p.Ordinal)))
                    "Order formula does not retain its source phases."
            proofClaims.Add proof
            let! instance = publication.Callable.ProgramInstances.TryFind binding |> need "Order binding lacks its initialized instance."
            let! allocation = instance.Allocation |> need "Order binding lacks a program allocation."
            let! object = objects |> List.filter (fun row -> row.Allocation = allocation) |> only "Order binding aliases a foreign allocation."
            let uses = participants |> List.filter (fun p -> p.Role = ParticipantRole.InitializationUse)
            for useSite in uses do
                do! require (useSite.Group = useSite.Node && (match nodes[useSite.Node].Kind with SemanticKind.VarRef(_, Some target) -> target = binding | _ -> false))
                        "Only explicit source callable reads are supported in this bounded artifact proof."
                let operation = MemRefOp.GetGlobal(Names.value useSite.Node 0, object.Symbol, envType)
                let! functionName, position, _ = findOperation (MLIROp.MemRefOp operation)
                expectedMemory.Add operation
                let! phase = phases |> List.filter (fun p -> p.Group = useSite.Node) |> only "Read requires one current source activation phase."
                do! require (initialization.Ordinal < phase.Ordinal && phase.Ordinal <= startup.Initializers.Length) "Read phase does not follow initialization."
                if phase.Ordinal < startup.Initializers.Length then
                    do! require (functionName = startupSymbol && phase.Node = startup.Initializers[phase.Ordinal].Binding) "Startup read has a foreign phase root."
                    initializationPositions.Add(phase.Ordinal, position)
                else
                    let! sourceLambdaSym = symbol startup.SourceLambda
                    do! require (functionName = sourceLambdaSym && phase.Node = startup.EntryCall) "Read has no supported source-entry activation."
                observedReads.Add { Binding = binding; Use = useSite.Node; Phase = phase.Ordinal; Function = functionName; Position = position }
        do! require (orderRows.Length = startup.ValueBindings.Count && startup.ValueBindings = Set.ofSeq publication.Callable.ProgramInstances.Keys)
                "Current order/instance inventory is incomplete or includes unsupported program values."
        let positions = initializationPositions |> Seq.sortBy fst |> Seq.toList
        do! require (positions |> List.pairwise |> List.forall (fun ((phase, before), (next, after)) -> phase < next && before < after))
                "Startup initializer/read order differs from source phases."
        let! entrySymbol = symbol startup.SourceLambda
        let! entryPosition = startupBody |> List.indexed |> List.choose (fun (position, operation) -> match operation with MLIROp.FuncOp(FuncCall(_, callee, [])) when callee = entrySymbol -> Some position | _ -> None) |> only "Startup has no unique source-entry call."
        do! require (positions |> List.forall (fun (_, position) -> position < entryPosition)) "Source entry occurs before program initialization completes."
        let programReads = observedReads |> Seq.filter (fun row -> row.Phase = startup.Initializers.Length) |> Seq.toList
        for read in programReads do
            let! _, owner, _, _, body = definition read.Function
            do! requireTyped body
            let actualCalls = publication.Callable.Calls.Values |> Seq.filter (fun call ->
                call.Implementation = layout.Implementation &&
                (call.Arguments |> List.exists (fun argument -> match nodes[argument].Kind with SemanticKind.EnvironmentReference source -> source = read.Use | _ -> false))) |> Seq.toList
            let! call = actualCalls |> only "Environment read requires one exact source invocation."
            do! require (call.Parameters.Length = call.Arguments.Length) "Environment read call parameter and argument counts differ."
            let! scalar = List.zip call.Parameters call.Arguments |> List.filter (fun ((_, _, formal), _) -> formal = scalarFormal) |> List.map snd |> only "Only one scalar invocation argument is currently supported."
            let! position, value = exactCall read.Function call.Site implementationSymbol owner body (Names.value read.Use 0) scalar implementationScalarBits
            let! instance = publication.Callable.ProgramInstances.TryFind read.Binding |> need "Environment read lacks its published program instance."
            let! object = objects |> List.filter (fun object -> instance.Allocation = Some object.Allocation) |> only "Environment read lacks its unique object allocation."
            callFacts.Add { Site = call.Site; Function = read.Function; Position = position; Callee = implementationSymbol; Object = object.Symbol; Extent = layout.Bytes; Scalar = value; Bits = implementationScalarBits }
        // A shared literal constant still has exactly one producer, placed before every verified
        // consumer, and no other mention in its body.
        for (_, constant), uses in constantUses |> Seq.groupBy fst do
            let uses = uses |> Seq.map snd |> List.ofSeq
            let body, _, _ = uses.Head
            let! producer = uses |> List.map (fun (_, producer, _) -> producer) |> List.distinct |> only "Scalar constant has more than one producer."
            let consumers = uses |> List.map (fun (_, _, consumer) -> consumer) |> List.sort
            let! mentioned = positionsMentioning body constant
            do! require (mentioned = producer :: consumers)
                    "Scalar constant is defined or used outside its exact extension or call."
        let allowedCalls = callFacts |> Seq.map _.Site |> Set.ofSeq
        let environmentCalls = publication.Callable.Calls.Values |> Seq.filter (fun call -> call.Implementation = layout.Implementation || call.Implementation = factory) |> Seq.map _.Site |> Set.ofSeq
        do! require (allowedCalls = environmentCalls) "A callable environment has an unpaired or escaping invocation."
        do! require (all |> List.forall (function MLIROp.FuncOp(FuncCallIndirect _) -> false | _ -> true)) "Indirect calls require a separate environment transport proof."
        let expectedSymbols = Set.ofList [factorySymbol; implementationSymbol]
        let physicalCalls = all |> List.filter (function MLIROp.FuncOp(FuncCall(_, callee, _)) -> expectedSymbols.Contains callee | _ -> false)
        do! require (physicalCalls.Length = callFacts.Count) "An environment call was duplicated or omitted."
        let claims = proofClaims |> Seq.map (fun claim -> claim.Id, claim) |> Map.ofSeq
        do! require (claims.Count = proofClaims.Count) "Environment proof anchors are duplicated."
        return Some { Layout = layout; Objects = objects; Memory = List.ofSeq expectedMemory; Claims = claims
                      Factory = factorySymbol; Implementation = implementationSymbol; Startup = startupSymbol; Entry = entrySymbol
                      Calls = List.ofSeq callFacts; Reads = List.ofSeq observedReads; ScalarBits = bits
                      FactoryPointer = 1; FactoryScalar = 5; ImplementationPointer = 1 }
    }

type StackEnvironmentPlan = {
    Layouts: EnvironmentLayout list
    Memory: MemRefOp list
    Claims: Map<string, ObligationInfo>
}

let stackEnvironmentMemory (plan: StackEnvironmentPlan) = plan.Memory
let stackEnvironmentClaims (plan: StackEnvironmentPlan) = plan.Claims

/// Correspondence for stack-scoped closure and continuation environments whose
/// allocations, constructors, views, reads, writes and borrows remain local to
/// emitted MLIR functions rather than writable program globals.
type AsyncInvocation = private { Implementation:string; Operation:MLIROp }

type AsyncPlan = private {
    Claims: Map<string, ObligationInfo>
    Sites: Set<NodeId>
    Memory: MemRefOp list
    Joins: Lowering.AsyncJoin list
    Invocations: AsyncInvocation list
}

let asyncClaims (plan: AsyncPlan) = plan.Claims
let asyncSites (plan: AsyncPlan) = plan.Sites
let asyncMemory (plan: AsyncPlan) = plan.Memory
let asyncJoins (plan: AsyncPlan) = plan.Joins

let private unionFieldBytes (input: BackEndInput) slot fieldType =
    match slot, fieldType with
    | SettledSlot.Pointer 5, TMemRef(TInt(IntWidth 8)) -> input.PointerBits |> Result.map (fun bits -> 5 * (bits / 8))
    | slot, ty when SettledScalar.tryType slot = Some ty ->
        match slot with
        | SettledSlot.Integer(bits, _) | SettledSlot.Real bits -> Ok((bits + 7) / 8)
        | SettledSlot.Bool -> Ok 1
        | SettledSlot.Char | SettledSlot.Unit -> Ok 4
        | _ -> Error "Environment artifact correspondence: Union payload has no admitted scalar storage."
    | _ -> Error "Environment artifact correspondence: Union payload read differs from its source slot."

/// The existing source union layout fixes tag and payload geometry. Callers
/// supply the lifetime/activation account that admits each reading occurrence.
let private unionReadMemory (input: BackEndInput) site subject = result {
    let! catalog = input.Catalog |> need "Union read lacks its current catalog."
    let graph = Alex.Correspondence.graph catalog.Scope
    let emitted id = result {
        let! row = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = id)
                   |> only "Union read lacks its unique current occurrence."
        do! Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence
        return row
    }
    let! source = emitted subject
    let! value = match source.Result with Alex.Traversal.TransferTypes.TRValue value -> Ok value | _ -> Error "Environment artifact correspondence: Union subject has no witnessed value."
    let! row = emitted site
    let! layout = Alex.CodeGeneration.TypeMapping.settledLayoutAt graph subject
    let! cases, offset, bytes =
        match layout with
        | Some(SettledLayout.Union(cases, Some offset, Some bytes, Some alignment)) when bytes > 0 && offset >= 1 && offset < bytes && alignment > 0 -> Ok(cases, offset, bytes)
        | _ -> Error "Environment artifact correspondence: Union read lacks its complete source layout."
    let byte = TInt(IntWidth 8)
    do! require (value.Type = TMemRefStatic(bytes, byte)) "Union subject changed its exact byte carrier."
    let s = Names.value site
    let constant name (number: int) = MLIROp.ArithOp(ArithOp.ConstI(name, bigint number, TIndex))
    let! constants, memory =
        match graph.Nodes[site].Kind with
        | SemanticKind.CaseElimination(actual, [arm]) when actual = subject && arm.Guard.IsNone && arm.Bindings.IsEmpty -> result {
            let! body = emitted arm.Body
            let sameResult =
                match row.Result, body.Result with
                | Alex.Traversal.TransferTypes.TRValue left, Alex.Traversal.TransferTypes.TRValue right -> left = right
                | Alex.Traversal.TransferTypes.TRVoid, Alex.Traversal.TransferTypes.TRVoid -> true
                | _ -> false
            do! require (sameResult && row.InlineOps = body.InlineOps && body.TopLevelOps.IsEmpty)
                    "Selected union arm changed its exact body forwarding."
            return [], []
          }
        | SemanticKind.CaseElimination(actual, _) when actual = subject ->
            let shape = TMemRef byte
            Ok([constant (s 2) 0], [MemRefOp.ReinterpretCast(s 1, value.SSA, 0, 1, value.Type, shape); MemRefOp.Load(s 3, s 1, [s 2], byte, shape)])
        | SemanticKind.DUGetTag(actual, _) when actual = subject ->
            let shape = TMemRefStatic(1, byte)
            Ok([constant (s 1) 0], [MemRefOp.ReinterpretCast(s 0, value.SSA, 0, 1, value.Type, shape); MemRefOp.LoadAligned(s 2, s 0, [s 1], byte, shape, 1)])
        | SemanticKind.DUEliminate(actual, ordinal, name, _) when actual = subject -> result {
            let! slot = cases |> List.tryItem ordinal |> Option.bind (fun (actual, slot) -> if actual = name then slot else None)
                        |> need "Union payload read changed its selected case."
            let! fieldType = Alex.CodeGeneration.TypeMapping.valueTypeAt graph site
            let! fieldBytes = unionFieldBytes input slot fieldType
            do! require (offset + fieldBytes <= bytes) "Union payload exceeds its source allocation."
            let shape = TMemRefStatic(1, fieldType)
            return [constant (s 0) offset; constant (s 2) 0],
                   [MemRefOp.View(s 1, value.SSA, s 0, value.Type, shape); MemRefOp.LoadAligned(s 3, s 1, [s 2], fieldType, shape, 1)]
          }
        | _ -> Error "Environment artifact correspondence: Union read has no exact current source subject."
    do! require (row.TopLevelOps.IsEmpty && constants |> List.forall (fun op -> row.InlineOps |> List.filter ((=) op) |> List.length = 1))
            (sprintf "Union read at %d changed its exact field constants." (NodeId.value site))
    let actual = row.InlineOps |> List.choose (function MLIROp.MemRefOp op -> Some op | _ -> None)
    do! require (actual = memory) (sprintf "Union read at %d changed its complete typed field-memory inventory." (NodeId.value site))
    return memory
}

/// Async control is already explicit in the published revision. Account for
/// its deferred formation, exact activation operands and resumption cases;
/// frame memory is checked by the shared placed-storage correspondence below.
let prepareAsync (input: BackEndInput) : Result<AsyncPlan option, RealizationError> =
    result {
        let! catalog = input.Catalog |> need "Async realization lacks its source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let codata = graph.Codata
        if codata.AsyncFormations.IsEmpty && codata.AsyncOrchestrations.IsEmpty then return None else
        let claims = ResizeArray<ObligationInfo>()
        let invocations = ResizeArray<AsyncInvocation>()
        let emissions site = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = site)
        let claim ids =
            ids |> mapList (fun id ->
                result {
                    let! info = graph.CurrentClaims.TryFind id |> need "Async obligation lacks its current source citizen."
                    do! require (List.contains info graph.Obligations) "Async obligation is outside the source proof inventory."
                    match info.Body with
                    | ObligationBody.ContinuationLayout(slots, bytes, alignment) ->
                        do! require (bytes >= 0 && alignment > 0 && slots |> List.forall (fun (offset, size, align) ->
                            offset >= 0 && size > 0 && align > 0 && offset % align = 0 && offset + size <= bytes))
                                "Async obligation has invalid settled geometry."
                    | _ -> return! Error "Async control requires its settled continuation layout obligation."
                    claims.Add info
                    return info.Body
                })
        for formation in codata.AsyncFormations.Values do
            let! frame = codata.ContinuationFrames.TryFind formation.Frame |> need "Async formation lacks its continuation frame."
            do! require (frame.Generator = formation.Callable) "Async frame belongs to another deferred callable."
            let! _ = claim formation.Obligations
            for emitted in emissions formation.Formation do
                do! Alex.Correspondence.validateOccurrence catalog.Scope emitted.Occurrence
                do! require (emitted.InlineOps.IsEmpty && emitted.TopLevelOps.IsEmpty) "Async formation executes operations before activation."
                match emitted.Result with
                | Alex.Traversal.TransferTypes.TRCallable value ->
                    do! require (Alex.Traversal.CallableOperands.exactCarrier value |> Option.exists (fun carrier ->
                        carrier.Formation = formation.Formation && carrier.Implementation = formation.Callable))
                            "Async formation does not carry its exact deferred callable."
                | _ -> return! Error "Async formation has no witnessed callable."
        for activation in codata.AsyncActivations.Values do
            let! formation = codata.AsyncFormations.TryFind activation.Formation |> need "Async activation lacks its formation."
            let! bodies = claim activation.Obligations
            let! formationBodies = formation.Obligations |> mapList (fun id ->
                graph.CurrentClaims.TryFind id |> need "Async formation result claim disappeared." |> Result.map _.Body)
            do! require (bodies = formationBodies) "Async activation result layout differs from formation."
            let emitted = emissions activation.Site
            if graph.Emission.Ordinary.DeferredOnly.Contains activation.Site then
                do! require emitted.IsEmpty "Deferred-only async activation unexpectedly executes."
            else
                do! require (not emitted.IsEmpty) "Demanded async activation has no witnessed call."
                let! operand, destination =
                    match graph.Nodes.TryFind activation.Site with
                    | Some { Kind = SemanticKind.Application(_, [operand]) } -> Ok(operand, None)
                    | Some { Kind = SemanticKind.Application(_, [operand; destination]) } when destination = activation.ResultTarget ->
                        match graph.Nodes.TryFind destination, graph.Nodes.TryFind formation.ResultStorage with
                        | Some { Kind = SemanticKind.AggregateStorage owner; Type = actual }, Some { Kind = SemanticKind.PatternBinding _; Type = expected }
                            when owner = activation.Site && actual = formation.ResultType && expected = actual -> Ok(operand, Some destination)
                        | _ -> Error "Async result destination lost its source-owned allocation or typed formal."
                    | _ -> Error "Async activation lost its exact source operand inventory."
                let! operandEmission,value =
                    emissions operand |> List.choose (fun row ->
                        match row.Result with Alex.Traversal.TransferTypes.TRCallable value -> Some(row,value) | _ -> None)
                    |> only "Async activation operand lacks a unique witnessed callable."
                do! Alex.Correspondence.validateOccurrence catalog.Scope operandEmission.Occurrence
                let! resultArguments =
                    match destination with
                    | None -> Ok []
                    | Some destination ->
                        emissions destination |> List.choose (fun row ->
                            match row.Result with Alex.Traversal.TransferTypes.TRValue value -> Some value | _ -> None)
                        |> only "Async result destination lacks its witnessed storage value."
                        |> Result.map List.singleton
                for row in emitted do
                    let! results, code, arguments =
                        row.InlineOps |> List.choose (function
                            | MLIROp.FuncOp(FuncCallIndirect(results, code, arguments)) -> Some(results, code, arguments)
                            | _ -> None) |> only "Async activation requires exactly one indirect call."
                    do! require (
                        Alex.Traversal.CallableOperands.exactCarrier value |> Option.exists (fun carrier -> carrier.Implementation = formation.Callable)
                        && (Alex.Traversal.CallableOperands.code value).SSA = code
                        && Option.toList (Alex.Traversal.CallableOperands.environment value) @ resultArguments = arguments)
                            "Async activation changed its deferred code, captured environment or result destination."
                    do! require (results.Length <= 1) "Async activation has unsupported multiple results."
                    do! Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence
                    let! implementation=Alex.CodeGeneration.CallableSymbols.tryBinding graph formation.Callable |> need "Async activation lacks its published implementation symbol."
                    invocations.Add {Implementation=implementation;Operation=MLIROp.FuncOp(FuncCallIndirect(results,code,arguments))}
        for cut in codata.AsyncSuspensions.Values do
            let! frame = codata.ContinuationFrames.TryFind cut.Frame |> need "Async suspension lacks its settled frame."
            do! require (List.contains cut.StateOrdinal frame.ResumeStates && codata.AsyncActivations.ContainsKey cut.Site)
                    "Async suspension lacks its state or awaited activation."
            do! require (cut.LiveSlots |> List.forall (fun id -> frame.Slots |> List.exists (fun slot -> slot.Source = id)))
                    "Async suspension retains an unplaced slot."
            let! _ = claim cut.Obligations
            for retention in cut.SpanningRetentions do
                let! info = graph.CurrentClaims.TryFind retention.RetirementCheck |> need "Async retention lacks its current scope claim."
                let! region = codata.RegionAllocations.TryFind retention.BackingRegion |> need "Async retention lacks its declared backing region."
                let releases = region.ScopeExitReleases |> List.map snd |> List.distinct |> List.sort
                do! require (List.contains info graph.Obligations && List.contains retention.Binding cut.LiveSlots &&
                             cut.InitializedSlots.Contains retention.Binding && List.contains retention.Binding region.AllocatedValues &&
                             not releases.IsEmpty && List.sort retention.InvalidatedBy = releases)
                        "Async retention changed its initialized value or complete region release frontier."
                match info.Body with
                | ObligationBody.BorrowedResultViewScope model ->
                    let! allocation =
                        match graph.Emission.Memory.Operations.TryFind model.Call with
                        | Some(MemoryWitnessOperation.Region row) when row.Kind = MemoryRegionKind.Allocate || row.Kind = MemoryRegionKind.CopyTo || row.Kind = MemoryRegionKind.CopyOut -> Ok row
                        | _ -> Error "Async retention has no published region reservation."
                    do! require (model.Declaration = cut.Site && model.View = retention.Binding && model.Owner = region.Region &&
                                 region.Region = retention.BackingRegion && allocation.Region = region.Region && allocation.Site = model.Call &&
                                 graph.Emission.Callable.AliasTargets.TryFind retention.Binding = Some allocation.Site &&
                                 model.NullToNoneBoundary && not model.ReadOrders.IsEmpty && model.InvalidationOrders.Length = releases.Length)
                            "Async retention scope model differs from its exact binding, allocation, suspension or backing region."
                    for release in releases do
                        do! require (graph.Emission.Memory.Operations.TryFind release |> Option.exists (function
                            | MemoryWitnessOperation.Region row ->
                                row.Site = release && row.Region = region.Region &&
                                (row.Kind = MemoryRegionKind.Release || row.Kind = MemoryRegionKind.RetireCopy)
                            | _ -> false)) "Async retention release differs from its published region endpoint."
                    let subjects = [cut.Site; retention.Binding; retention.BackingRegion; model.Call; retention.RetainedUntil] @ releases
                    let! sourceRows = graph.ObligationSources.TryFind retention.RetirementCheck |> need "Async retention claim has no current source participants."
                    let! sources = sourceRows |> only "Async retention claim has ambiguous source participants."
                    do! require (subjects |> List.forall (fun site -> List.contains site sources)) "Async retention claim omits a current storage or retirement participant."
                    do! require ([retention.Binding; retention.BackingRegion; retention.RetainedUntil; retention.RetirementCheck] @ releases
                                 |> List.forall (fun site -> cut.Participants |> List.exists (fun participant -> participant.Node = site)))
                            "Async suspension omits a current retention participant."
                    claims.Add info
                | _ -> return! Error "Async retention requires its exact source-issued scope model."
            ()
        for node in graph.Nodes.Values do
            match node.Kind with
            | SemanticKind.ContinuationDispatch(_, cases, _) when node.IsReachable ->
                for row in emissions node.Id do
                    let! actual = row.InlineOps |> List.choose (function
                        | MLIROp.SCFOp(IndexSwitch(_, cases, _, _)) -> Some(cases |> List.map fst)
                        | _ -> None) |> only "Async resumption lacks its witnessed state dispatch."
                    do! require (actual = (cases |> List.map (fst >> int64))) "Async resumption cases differ from source settlement."
            | _ -> ()
        let flat = input.Operations |> List.collect(Catalog.flatten >> Seq.toList)
        let exact operation = require (flat |> List.filter((=) operation) |> List.length=1) "Async storage lost its unique exact typed operation."
        let value site =
            emissions site |> List.choose(fun row ->
                match row.Result with Alex.Traversal.TransferTypes.TRValue value -> Some value | _ -> None)
            |> List.distinct |> only "Async storage operand lacks its witnessed value."
        let scalarType carrier = Alex.CodeGeneration.TypeMapping.scalarCarrierType carrier
        let adapt site operand expected (raw:Val) =
            result {
                match expected,Alex.Traversal.TransferTypes.meetFor graph site operand with
                | None,None -> return raw
                | Some expected,Some(actual,destination) when expected=actual ->
                    let source,target=TInt(IntWidth actual.From),TInt(IntWidth actual.To)
                    do! require (raw.Type=source) "Async result adaptation changed its source carrier."
                    let! op =
                        match actual.Adapt with
                        | MeetKind.ExtendUnsigned -> Ok(ArithOp.ExtUI(destination,raw.SSA,source,target))
                        | MeetKind.ExtendSigned -> Ok(ArithOp.ExtSI(destination,raw.SSA,source,target))
                        | MeetKind.Truncate -> Ok(ArithOp.TruncI(destination,raw.SSA,source,target))
                        | _ -> Error "Async result has an unsupported adaptation."
                    do! exact(MLIROp.ArithOp op)
                    return {SSA=destination;Type=target}
                | _ -> return! Error "Async result adaptation differs from the published memory operation."
            }
        let memory=ResizeArray<MemRefOp>()
        let sites=ResizeArray<NodeId>()
        let aggregateTypes =
            codata.AsyncFormations.Values |> Seq.map _.ResultType |> Set.ofSeq
            |> Set.filter (fun identity ->
                match graph.Emission.Numeric.Layouts.TryFind identity with
                | Some(SettledLayout.Union(cases, Some _, Some bytes, Some alignment)) when bytes > 0 && alignment > 0 ->
                    (cases |> List.map fst = ["Ok"; "Error"] || cases |> List.map fst = ["None"; "Some"]) &&
                    (cases |> List.forall (fun (_, slot) -> slot |> Option.forall (function
                        | SettledSlot.Integer _ | SettledSlot.Bool | SettledSlot.Char | SettledSlot.Unit | SettledSlot.Real _ -> true
                        | _ -> false)))
                | _ -> false)
        let aggregate id = graph.Emission.Numeric.SourceTypes.TryFind id |> Option.exists aggregateTypes.Contains
        let recordMemory site expected = result {
            let! row = emissions site |> only "Async aggregate lacks its exact occurrence."
            do! Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence
            let actual = row.InlineOps |> List.choose (function MLIROp.MemRefOp op -> Some op | _ -> None)
            do! require (row.TopLevelOps.IsEmpty && actual = expected) (sprintf "Async aggregate at %d changed its complete typed memory inventory." (NodeId.value site))
            for op in expected do
                do! exact(MLIROp.MemRefOp op)
                memory.Add op
        }
        let initialize site target name (ordinal: int) (payload: NodeId option) = result {
            let! destination = value target
            let! layout = Alex.CodeGeneration.TypeMapping.settledLayoutAt graph target
            let! cases, offset, bytes =
                match layout with
                | Some(SettledLayout.Union(cases, Some offset, Some bytes, Some _)) -> Ok(cases, offset, bytes)
                | _ -> Error "Environment artifact correspondence: Async aggregate initialization lacks its source layout."
            let! slot = cases |> List.tryItem ordinal |> need "Async aggregate initialization has no selected case."
            do! require (fst slot = name && (snd slot).IsSome = payload.IsSome && destination.Type = TMemRefStatic(bytes, TInt(IntWidth 8)))
                    "Async aggregate initialization changed its case, payload or destination."
            do! require (offset >= 1 && offset < bytes) "Async aggregate has an invalid source payload offset."
            let s = Names.value site
            let byte = TInt(IntWidth 8)
            let tagShape = TMemRefStatic(1, byte)
            do! exact(MLIROp.ArithOp(ArithOp.ConstI(s 1, bigint ordinal, byte)))
            do! exact(MLIROp.ArithOp(ArithOp.ConstI(s 3, 0I, TIndex)))
            let tag = [MemRefOp.ReinterpretCast(s 2, destination.SSA, 0, 1, destination.Type, tagShape)
                       MemRefOp.StoreAligned(s 1, s 2, [s 3], byte, tagShape, 1)]
            match payload, snd slot with
            | Some payload, Some slot ->
                let! raw = value payload
                let meet = Alex.Traversal.TransferTypes.meetFor graph site payload |> Option.map fst
                let! stored = adapt site payload meet raw
                do! require (SettledScalar.tryType slot = Some stored.Type) "Async aggregate payload changed its settled scalar carrier."
                let! fieldBytes = unionFieldBytes input slot stored.Type
                do! require (offset + fieldBytes <= bytes) "Async aggregate payload exceeds its source allocation."
                let shape = TMemRefStatic(1, stored.Type)
                do! exact(MLIROp.ArithOp(ArithOp.ConstI(s 4, bigint offset, TIndex)))
                do! exact(MLIROp.ArithOp(ArithOp.ConstI(s 6, 0I, TIndex)))
                return tag @ [MemRefOp.View(s 5, destination.SSA, s 4, destination.Type, shape)
                              MemRefOp.StoreAligned(stored.SSA, s 5, [s 6], stored.Type, shape, 1)]
            | None, None -> return tag
            | _ -> return! Error "Environment artifact correspondence: Async aggregate has inconsistent payload presence."
        }
        for node in graph.Nodes.Values do
            if node.IsReachable && not (emissions node.Id).IsEmpty then
                match node.Kind with
                | SemanticKind.DUConstruct(name, ordinal, payload, _) when aggregate node.Id ->
                    do! require (codata.Escapes.TryFind node.Id = Some EscapeKind.StackScoped)
                            "Async aggregate constructor lacks source-proved local residence."
                    let! destination = value node.Id
                    let! writes = initialize node.Id node.Id name ordinal payload
                    do! recordMemory node.Id (MemRefOp.Alloca(destination.SSA, destination.Type, None) :: writes)
                | SemanticKind.AggregateStorage _ when aggregate node.Id ->
                    let! destination = value node.Id
                    let! layout = Alex.CodeGeneration.TypeMapping.settledLayoutAt graph node.Id
                    match layout with
                    | Some(SettledLayout.Union(_, _, Some bytes, Some alignment)) when codata.Escapes.TryFind node.Id = Some EscapeKind.StackScoped ->
                        do! require (destination.Type = TMemRefStatic(bytes, TInt(IntWidth 8))) "Async caller storage changed its union carrier."
                        do! recordMemory node.Id [MemRefOp.Alloca(destination.SSA, destination.Type, Some alignment)]
                    | _ -> do! Error "Environment artifact correspondence: Async caller storage lacks its complete stack layout."
                | SemanticKind.DUInitialize(target, name, ordinal, payload) when aggregate target ->
                    let! writes = initialize node.Id target name ordinal payload
                    do! recordMemory node.Id writes
                | SemanticKind.DUGetTag(subject, _) | SemanticKind.DUEliminate(subject, _, _, _)
                | SemanticKind.CaseElimination(subject, _) when aggregate subject ->
                    let! reads = unionReadMemory input node.Id subject
                    do! recordMemory node.Id reads
                | _ -> ()
        let! joins = codata.AsyncOrchestrations.Values |> Seq.toList |> mapList(fun row ->
            result {
                let dependencies =
                    match row.Mode with
                    | AsyncOrchestrationMode.Parallel -> []
                    | AsyncOrchestrationMode.Sequential -> List.pairwise row.Children
                do! require (row.WorkDependencies=dependencies
                             && row.Children.Length=row.ResultCapacity && row.ResultCapacity>0
                             && row.ResultOrdering=(row.Children |> List.mapi(fun ordinal child -> ordinal,child)))
                        "Async orchestration requires its exact mode-specific dependencies and ordered result account."
                let! _ = claim row.SynchronizationObligations
                let! allocation =
                    match graph.Emission.Memory.Operations.TryFind row.ResultStorage with
                    | Some(MemoryWitnessOperation.ArrayAllocation allocation) -> Ok allocation
                    | _ -> Error "Async join lacks its source result allocation."
                do! require (allocation.Construction.Owner=row.Site && allocation.ElementBytes=row.ElementStride
                             && allocation.CountCarrier.Range=ValueRange.Bounded(bigint row.ResultCapacity,bigint row.ResultCapacity)
                             && allocation.MinimumCount=bigint row.ResultCapacity && allocation.MaximumCount=bigint row.ResultCapacity
                             && (match allocation.Residence with MemoryResidence.Stack _ -> true | _ -> false))
                        "Async result allocation differs from its source capacity, stride or local lifetime."
                let! element=SettledScalar.tryType allocation.Element |> need "Async result element is unsettled."
                let! count=value allocation.Count
                let! countType=scalarType allocation.CountCarrier
                do! require (count.Type=countType) "Async result allocation count changed its source carrier."
                let countIndex=Names.value allocation.Site 0
                let cast=if allocation.IndexUnsigned then IndexOp.IndexCastU(countIndex,count.SSA,countType,TIndex)
                         else IndexOp.IndexCastS(countIndex,count.SSA,countType,TIndex)
                do! exact(MLIROp.IndexOp cast)
                let! buffer=value allocation.Site
                do! require (buffer.Type=TMemRef element) "Async result allocation changed its element type."
                let alloca=MemRefOp.AllocaDynamic(buffer.SSA,countIndex,element,allocation.Alignment)
                do! exact(MLIROp.MemRefOp alloca)
                memory.Add alloca
                sites.Add allocation.Site
                let owned = graph.CurrentClaims |> Map.toList |> List.choose(fun (citizen,info) ->
                    if graph.ObligationSources.TryFind citizen |> Option.exists(List.exists(function first::_ -> first=allocation.Site | _ -> false)) then
                        match info.Body with
                        | ObligationBody.ContinuationLayout _ | ObligationBody.CapacityFits _ -> Some info
                        | _ -> None
                    else None)
                do! require (owned.Length=2 && owned |> List.exists(fun info ->
                    info.Body=ObligationBody.ContinuationLayout([0,allocation.ElementBytes,allocation.Alignment],allocation.ElementBytes,allocation.Alignment)))
                        "Async allocation lacks its exact current element-layout claim."
                for info in owned do
                    do! require (List.contains info graph.Obligations) "Async storage claim is not current."
                    match info.Body with
                    | ObligationBody.CapacityFits(bytes,capacity) ->
                        do! require (bigint bytes=bigint row.ResultCapacity*bigint row.ElementStride && bytes<=capacity)
                                "Async storage capacity differs from its result extent."
                    | _ -> ()
                    claims.Add info
                let deliveries=ResizeArray<NodeId*MLIROp>()
                for KeyValue(site,operation) in graph.Emission.Memory.Operations do
                    match operation with
                    | MemoryWitnessOperation.ArrayAccess access ->
                        let! source=value access.Buffer
                        if source=buffer then
                            do! require (access.Element=allocation.Element) "Async array access changed its element carrier."
                            let! index=value access.Index
                            let! indexType=scalarType access.Bounds.IndexCarrier
                            do! require (index.Type=indexType) "Async array index changed its source carrier."
                            let position=Names.value site 0
                            let cast=if access.Bounds.IndexUnsigned then IndexOp.IndexCastU(position,index.SSA,index.Type,TIndex)
                                     else IndexOp.IndexCastS(position,index.SSA,index.Type,TIndex)
                            do! exact(MLIROp.IndexOp cast)
                            let! physical =
                                match access.Value with
                                | Some child ->
                                    result {
                                        do! require (List.contains child row.Children) "Async result array has an unrelated writer."
                                        let ordinal=row.ResultOrdering |> List.find(fun (_,site) -> site=child) |> fst
                                        do! require (access.Bounds.Index=access.Index && access.Bounds.IndexCarrier.Range=ValueRange.Bounded(bigint ordinal,bigint ordinal))
                                                "Async child delivers into another result ordinal."
                                        let! raw=value child
                                        let! stored=adapt site child access.Adaptation raw
                                        do! require (stored.Type=element) "Async child result differs from its array carrier."
                                        let op=MemRefOp.Store(stored.SSA,buffer.SSA,[position],element,buffer.Type)
                                        deliveries.Add(child,MLIROp.MemRefOp op)
                                        return op
                                    }
                                | None ->
                                    result {
                                        let! result=adapt site site access.Adaptation {SSA=Names.value site 1;Type=element}
                                        let! observed=value site
                                        do! require (observed=result) "Async result read changed its source adaptation."
                                        return MemRefOp.Load(Names.value site 1,buffer.SSA,[position],element,buffer.Type)
                                    }
                            do! exact(MLIROp.MemRefOp physical)
                            memory.Add physical
                            sites.Add site
                    | MemoryWitnessOperation.ArrayExtent extent ->
                        let! source=value extent.Source
                        if source=buffer then
                            do! require (extent.Element=allocation.Element) "Async result extent changed its element carrier."
                            let dimension=MemRefOp.Dim(Names.value site 1,buffer.SSA,Names.value site 0,buffer.Type)
                            do! exact(MLIROp.IndexOp(IndexOp.IndexConst(Names.value site 0,0L)))
                            do! exact(MLIROp.MemRefOp dimension)
                            let! result=value site
                            let! resultType=scalarType extent.Result
                            do! require (result.Type=resultType) "Async array extent changed its source carrier."
                            do! exact(MLIROp.IndexOp(IndexOp.IndexCastU(result.SSA,Names.value site 1,TIndex,resultType)))
                            memory.Add dimension
                            sites.Add site
                    | _ -> ()
                let! children = row.Children |> mapList(fun child ->
                    result {
                        let! call=emissions child |> List.collect _.InlineOps |> List.filter(function MLIROp.FuncOp(FuncCallIndirect _) -> true | _ -> false)
                                  |> only "Async child lacks its unique activation."
                        let! delivery=deliveries |> Seq.filter(fun (site,_) -> site=child) |> Seq.map snd |> Seq.toList
                                      |> only "Async child lacks its unique result delivery."
                        return ({Site=child;Call=call;Delivery=delivery}:Lowering.AsyncWork)
                    })
                let! owner = input.Operations |> List.choose(function
                    | MLIROp.FuncOp(FuncDef(name,_,_,body,_)) when children |> List.forall(fun child -> List.contains child.Call body && List.contains child.Delivery body) -> Some name
                    | _ -> None) |> only "Async join calls and deliveries do not belong to one explicit function body."
                return
                    match row.Mode with
                    | AsyncOrchestrationMode.Parallel -> Some({Site=row.Site;Function=owner;Children=children}:Lowering.AsyncJoin)
                    | AsyncOrchestrationMode.Sequential -> None
            })
        let byId = claims |> Seq.map (fun info -> info.Id, info) |> Map.ofSeq
        do! require (byId.Count = claims.Count) "Async control shares a required obligation identity."
        return Some { Claims=byId;Sites=Set.ofSeq sites;Memory=List.ofSeq memory;Joins=List.choose id joins;Invocations=List.ofSeq invocations }
    }

/// Observe all launches before the blocking join, and one await of the actual
/// returned token per child. Stock coroutine conversion and the async runtime
/// remain explicit backend hypotheses, not source semantic authorities.
let verifyAsyncScheduling (plan:AsyncPlan) (image:EnvironmentLLVM.Image) =
    result {
        let runtimeTarget name =
            image.Functions |> List.exists(fun fn ->
                fn.Symbol=name
                && (fn.Instructions |> List.exists(fun op -> op.Callee=Some "mlirAsyncRuntimeCreateToken"))
                && (fn.Instructions |> List.exists(fun op -> op.Callee=Some "mlirAsyncRuntimeExecute")))
        for owner,joins in plan.Joins |> List.groupBy _.Function do
            do! require (joins.Length=1) "Async scheduling observation currently requires one join per source function."
            let! fn=image.Functions |> List.filter(fun fn -> fn.Symbol=owner) |> only "Async scheduling lost its source function."
            let launches=fn.Instructions |> List.filter(fun op -> op.Callee |> Option.exists runtimeTarget)
            let waits=fn.Instructions |> List.filter(fun op -> op.Callee=Some "mlirAsyncRuntimeAwaitToken")
            do! require (launches.Length=joins.Head.Children.Length && waits.Length=launches.Length)
                    "Async linker input changed the complete launch/join token inventory."
            let lastLaunch=launches |> List.map(fun (launch:EnvironmentLLVM.Instruction) -> launch.Index) |> List.max
            do! require (waits |> List.forall(fun wait -> lastLaunch<wait.Index))
                    "Async linker input joins before every independent child is launched."
            do! require (List.zip launches waits |> List.forall(fun (launch,wait) -> wait.Operands=[EnvironmentLLVM.Computed launch.Index]))
                    "Async join no longer awaits each actual launched token in result order."
        do! require (image.Functions |> List.forall(fun fn -> fn.Instructions |> List.forall(fun op ->
            op.Callee |> Option.forall(fun name -> not(name.StartsWith("llvm.coro.",System.StringComparison.Ordinal))))))
                "Async linker input retains an unlowered coroutine intrinsic."
    }

type RegionNativeSite = { Row:MemoryRegionWitness; Function:string; Position:int; SourceRegion:NodeId option; SourceOffset:int64 option }

type RegionAsyncInvocation = {
    Implementation:string; Factory:string; Caller:string; ResultBits:int
    EnvironmentAllocation:int; EnvironmentBytes:int; EnvironmentAlignment:int
}
type RegionFrameSlot = { Function:string; Allocation:int; Capacity:int; Alignment:int; Offset:int; Reads:int; Writes:int }

type RegionPlan = {
    Rows: MemoryRegionWitness list
    Sites: Set<NodeId>
    Memory: MemRefOp list
    Claims: Map<string, ObligationInfo>
    Native: RegionNativeSite list
    Calls: Map<string * string, int>
    AsyncInvocations: RegionAsyncInvocation list
    FrameSlots: RegionFrameSlot list
    Callbacks: ClosedCallbackPlan list
}

/// Bind the exact source-selected reservations, copies and guarded accesses to
/// their typed operations before the LLVM leg realizes OS allocation calls.
let prepareRegions (claimed: Set<NodeId>) (asyncPlan:AsyncPlan option) (stackPlan:StackEnvironmentPlan option) (callbacks: ClosedCallbackPlan list) (input: BackEndInput) = result {
    let! catalog=input.Catalog |> need "Region storage lacks its current source catalog."
    let graph=Alex.Correspondence.graph catalog.Scope
    let memory=graph.Emission.Memory
    let rows=memory.Operations.Values |> Seq.choose(function MemoryWitnessOperation.Region row -> Some row | _ -> None) |> Seq.toList
    if rows.IsEmpty then return None else
    let flat=input.Operations |> List.collect(Catalog.flatten >> Seq.toList)
    let exact operation = require (flat |> List.filter((=) operation) |> List.length=1) "Region storage lost an exact typed operation."
    let ordered before after =
        require (flat |> List.exists(function
            | MLIROp.FuncOp(FuncDef(_,_,_,body,_)) | MLIROp.NoUnwindFunction(FuncDef(_,_,_,body,_)) -> dominatesInSeq body before after
            | _ -> false)) "Region memory lost its source guard, copy or storage ordering."
    let value site =
        catalog.Emissions |> List.filter(fun row -> row.Occurrence.Focus.Id=site)
        |> List.choose(fun row -> match row.Result with Alex.Traversal.TransferTypes.TRValue value -> Some value | _ -> None)
        |> List.distinct |> only "Region storage operand has no unique witnessed value."
    let scalar slot=SettledScalar.tryType slot |> need "Region storage lacks its settled scalar element."
    let expected=ResizeArray<MemRefOp>()
    let sites=ResizeArray<NodeId>()
    let claims=ResizeArray<ObligationInfo>()
    let native=ResizeArray<RegionNativeSite>()
    let locate (row:MemoryRegionWitness) operation = result {
        let! owner = flat |> List.choose(function
            | MLIROp.FuncOp(FuncDef(symbol,_,_,body,_))
            | MLIROp.NoUnwindFunction(FuncDef(symbol,_,_,body,_)) ->
                OperationStructure.flatten body |> List.tryFindIndex((=) operation) |> Option.map(fun position -> symbol,position)
            | _ -> None) |> only "Region operation lacks a unique owning function."
        let copy=graph.Codata.RegionCopyEndpoints.TryFind row.Site
        let! sourceOffset =
            match copy with
            | None -> Ok None
            | Some copy ->
                match memory.Operations.TryFind copy.EscapingValue with
                | Some(MemoryWitnessOperation.Region source) when source.Region=copy.SourceRegion -> Ok(Some source.Offset)
                | _ -> Error "Region copy lacks its source reservation offset."
        native.Add {Row=row;Function=fst owner;Position=snd owner;SourceRegion=copy |> Option.map _.SourceRegion;SourceOffset=sourceOffset}
    }
    let addClaim id = result {
        let! claim=graph.CurrentClaims.TryFind id |> need "Region storage lacks a current obligation citizen."
        do! require (List.contains claim graph.Obligations) "Region obligation is outside the source proof inventory."
        claims.Add claim
    }
    let adapt site operand meet (raw:Val) = result {
        match meet,Alex.Traversal.TransferTypes.meetFor graph site operand with
        | None,None -> return raw
        | Some expected,Some(actual,destination) when expected=actual ->
            let source,target=TInt(IntWidth actual.From),TInt(IntWidth actual.To)
            do! require (raw.Type=source) "Region access adaptation changed its input carrier."
            let! operation =
                match actual.Adapt with
                | MeetKind.ExtendUnsigned -> Ok(ArithOp.ExtUI(destination,raw.SSA,source,target))
                | MeetKind.ExtendSigned -> Ok(ArithOp.ExtSI(destination,raw.SSA,source,target))
                | MeetKind.Truncate -> Ok(ArithOp.TruncI(destination,raw.SSA,source,target))
                | _ -> Error "Region access uses an unsupported adaptation."
            do! exact(MLIROp.ArithOp operation)
            return {SSA=destination;Type=target}
        | _ -> return! Error "Region access differs from its published adaptation."
    }
    for row in rows do
        let! element=scalar row.Element
        let v=Names.value row.Site
        let staticType=TMemRefStatic(row.Length,element)
        let dynamicType=TMemRef element
        for id in row.Obligations do do! addClaim id
        match row.Kind with
        | MemoryRegionKind.Release | MemoryRegionKind.RetireCopy ->
            let! operand=row.Operand |> need "Region release lacks its operand."
            let! region=value operand
            let expectedType=if row.Kind=MemoryRegionKind.Release then TMemRef(TInt(IntWidth 8)) else dynamicType
            do! require (region.Type=expectedType) "Region release changed its storage carrier."
            let operation=MemRefOp.Dealloc(region.SSA,region.Type)
            expected.Add operation
            do! locate row (MLIROp.MemRefOp operation)
        | _ ->
            match row.Kind with
            | MemoryRegionKind.Create | MemoryRegionKind.CopyOut ->
                if row.Kind=MemoryRegionKind.CopyOut then
                    do! require (graph.Codata.RegionCopyEndpoints.TryFind row.Site |> Option.bind _.Returned |> Option.exists(fun life -> life.Space=row.Space && not life.Retirements.IsEmpty))
                            "Region copyOut lacks a source-published destination residence and retirement operation."
                let operation=MemRefOp.AllocStatic(v 0,staticType,Some row.Alignment)
                expected.Add operation
                do! locate row (MLIROp.MemRefOp operation)
            | MemoryRegionKind.Allocate | MemoryRegionKind.CopyTo ->
                let! operand=row.Operand |> need "Region view lacks its operand."
                let! region=value operand
                do! require (region.Type=TMemRef(TInt(IntWidth 8))) "Region view changed its byte backing."
                do! exact(MLIROp.IndexOp(IndexOp.IndexConst(v 2,row.Offset)))
                let view=MemRefOp.View(v 0,region.SSA,v 2,region.Type,staticType)
                expected.Add view
                if row.Kind=MemoryRegionKind.Allocate then do! locate row (MLIROp.MemRefOp view)
            | MemoryRegionKind.Release | MemoryRegionKind.RetireCopy -> ()
            match row.Source with
            | None -> ()
            | Some source ->
                let! source=value source
                do! require (source.Type=dynamicType) "Region copy changed its source element carrier."
                expected.Add(MemRefOp.ReinterpretCast(v 3,source.SSA,0,row.Length,source.Type,staticType))
                expected.Add(MemRefOp.Copy(v 3,v 0,staticType,staticType))
                do! ordered (MLIROp.MemRefOp(MemRefOp.ReinterpretCast(v 3,source.SSA,0,row.Length,source.Type,staticType)))
                            (MLIROp.MemRefOp(MemRefOp.Copy(v 3,v 0,staticType,staticType)))
                if row.Kind=MemoryRegionKind.CopyTo then do! locate row (MLIROp.MemRefOp(MemRefOp.Copy(v 3,v 0,staticType,staticType)))
            let! output=value row.Site
            do! require (output.Type=dynamicType && output.SSA=v 511) "Region storage changed its result carrier."
            expected.Add(MemRefOp.Cast(output.SSA,v 0,staticType,dynamicType))
        sites.Add row.Site
    for passing in graph.Codata.RegionCallPassings.Values do
        for id in passing.Obligations do do! addClaim id
    for KeyValue(site,operation) in memory.Operations do
        if not(claimed.Contains site) then
            let v=Names.value site
            match operation with
            | MemoryWitnessOperation.ArrayExtent row ->
                let! buffer=value row.Source
                let! element=scalar row.Element
                let! output=value site
                let! resultType=Alex.CodeGeneration.TypeMapping.scalarCarrierType row.Result
                do! require (buffer.Type=TMemRef element && output.Type=resultType) "Region extent changed its source carrier."
                do! exact(MLIROp.IndexOp(IndexOp.IndexConst(v 0,0L)))
                do! exact(MLIROp.IndexOp(IndexOp.IndexCastU(output.SSA,v 1,TIndex,resultType)))
                expected.Add(MemRefOp.Dim(v 1,buffer.SSA,v 0,buffer.Type))
                sites.Add site
            | MemoryWitnessOperation.ArrayAccess row ->
                let! buffer=value row.Buffer
                let! element=scalar row.Element
                let! index=value row.Index
                let! indexType=Alex.CodeGeneration.TypeMapping.scalarCarrierType row.Bounds.IndexCarrier
                do! require (buffer.Type=TMemRef element && index.Type=indexType && row.Bounds.Buffer=row.Buffer && row.Bounds.Index=row.Index
                             && graph.Emission.Storage.Requirements.TryFind row.Bounds.Requirement.Site=Some row.Bounds.Requirement)
                            "Region access changed its exact source bounds or operands."
                let! condition=value row.Bounds.Requirement.Condition
                let guard=MLIROp.Assert(condition.SSA,row.Bounds.Requirement.Diagnostic)
                do! exact guard
                let cast=if row.Bounds.IndexUnsigned then IndexOp.IndexCastU(v 0,index.SSA,index.Type,TIndex) else IndexOp.IndexCastS(v 0,index.SSA,index.Type,TIndex)
                do! exact(MLIROp.IndexOp cast)
                match row.Value with
                | Some stored ->
                    let! raw=value stored
                    let! stored=adapt site stored row.Adaptation raw
                    do! require (stored.Type=element) "Region write changed its element carrier."
                    let operation=MemRefOp.Store(stored.SSA,buffer.SSA,[v 0],element,buffer.Type)
                    expected.Add operation
                    do! ordered guard (MLIROp.MemRefOp operation)
                | None ->
                    let! actual=value site
                    let! output=adapt site site row.Adaptation {SSA=v 1;Type=element}
                    do! require (actual=output) "Region read changed its source result."
                    let operation=MemRefOp.Load(v 1,buffer.SSA,[v 0],element,buffer.Type)
                    expected.Add operation
                    do! ordered guard (MLIROp.MemRefOp operation)
                sites.Add site
            | _ -> ()
    for operation in expected do do! exact(MLIROp.MemRefOp operation)
    let owners=native |> Seq.map _.Function |> Set.ofSeq
    let definitions=flat |> List.choose(function
        | MLIROp.FuncOp(FuncDef(name,args,results,body,_)) | MLIROp.NoUnwindFunction(FuncDef(name,args,results,body,_)) -> Some(name,args,results,OperationStructure.flatten body)
        | _ -> None)
    let stackMemory = match stackPlan with Some plan -> plan.Memory | None -> []
    let! frameSlots=definitions |> List.filter(fun (name,_,_,_) -> owners.Contains name)
                   |> collectList(fun (name,_,_,body) -> result {
        let allocations=body |> List.choose(function MLIROp.MemRefOp(MemRefOp.Alloca _ as op) -> Some op | _ -> None)
        let! fields=body |> List.choose(function
            | MLIROp.MemRefOp(MemRefOp.View(view,frame,shift,_,TMemRefStatic(1,TMemRef _)) as operation) when List.contains operation stackMemory -> Some(view,frame,shift)
            | _ -> None) |> mapList(fun (view,frame,shift) -> result {
            let! allocation,capacity,alignment =
                allocations |> List.indexed |> List.choose(function
                    | ordinal,MemRefOp.Alloca(actual,TMemRefStatic(bytes,TInt(IntWidth 8)),Some alignment) when actual=frame -> Some(ordinal,bytes,alignment)
                    | _ -> None) |> only "Region descriptor frame lacks its witnessed local allocation."
            let! offset=body |> List.choose(function MLIROp.ArithOp(ArithOp.ConstI(actual,value,TIndex)) when actual=shift -> Some value | _ -> None)
                        |> only "Region descriptor frame lacks its exact slot offset."
            do! require (offset>=0I && offset+40I<=bigint capacity && input.PointerBits=Ok 64) "Region descriptor slot exceeds its frame."
            let accesses=body |> List.choose(function
                | MLIROp.MemRefOp(MemRefOp.LoadAligned(_,actual,_,TMemRef _,_,1) as op) when actual=view -> Some(op,true)
                | MLIROp.MemRefOp(MemRefOp.StoreAligned(_,actual,_,TMemRef _,_,1) as op) when actual=view -> Some(op,false)
                | _ -> None)
            do! require (not accesses.IsEmpty && accesses |> List.forall(fun (op,_) -> List.contains op stackMemory)) "Region descriptor access lacks its current frame receipt."
            return (allocation,capacity,alignment,int offset),accesses
          })
        if not fields.IsEmpty then
            do! require (body |> List.forall(function MLIROp.MemRefOp(MemRefOp.AllocaDynamic _) -> false | _ -> true)) "Region descriptor frame has an unsupported dynamic allocation inventory."
        return fields |> List.groupBy fst |> List.map(fun ((allocation,capacity,alignment,offset),rows) ->
            let accesses=rows |> List.collect snd
            {Function=name;Allocation=allocation;Capacity=capacity;Alignment=alignment;Offset=offset;
             Reads=accesses |> List.filter snd |> List.length;Writes=accesses |> List.filter(snd >> not) |> List.length})
      })
    let! asyncInvocations = (match asyncPlan with Some plan -> plan.Invocations | None -> [])
                           |> List.filter(fun row -> owners.Contains row.Implementation)
                           |> mapList(fun invocation -> result {
        let! caller,_,_,body=definitions |> List.filter(fun (_,_,_,body) -> List.contains invocation.Operation body)
                             |> only "Region async activation lacks its unique source function."
        do! exact invocation.Operation
        let! code,environment,resultBits =
            match invocation.Operation with
            | MLIROp.FuncOp(FuncCallIndirect([{Type=TInt(IntWidth bits)}],code,[environment])) -> Ok(code,environment,bits)
            | _ -> Error "Region async activation requires its exact environment-only signature."
        let! factory,factoryArguments =
            body |> List.choose(function
                | MLIROp.FuncOp(FuncCall([actualCode;actualEnvironment],factory,arguments)) when actualCode.SSA=code && actualEnvironment=environment -> Some(factory,arguments)
                | _ -> None) |> only "Region async activation lacks its exact returned callable pair."
        let! _,parameters,_,factoryBody=definitions |> List.filter(fun (name,_,_,_) -> name=factory) |> only "Region async factory is absent or duplicated."
        let! returned = factoryBody |> List.choose(function MLIROp.FuncOp(Return values) -> Some values | _ -> None)
                        |> only "Region async factory must return one exact callable pair."
        let! environmentParameter =
            match returned with
            | [returnedCode;returnedEnvironment] -> result {
                do! require (factoryBody |> List.filter(function MLIROp.FuncOp(FuncConstant(code,symbol,_)) -> code=returnedCode.SSA && symbol=invocation.Implementation | _ -> false) |> List.length=1)
                            "Region async factory returns another implementation."
                return! parameters |> List.indexed |> List.choose(fun (i,(ssa,ty)) -> if returnedEnvironment={SSA=ssa;Type=ty} then Some i else None)
                        |> only "Region async factory must return its declared environment parameter."
              }
            | _ -> Error "Region async factory changed its code/environment result inventory."
        let! uses=mentions body
        do! require ((uses |> List.filter((=) code) |> List.length)=2 && (uses |> List.filter((=) environment.SSA) |> List.length)=2)
                    "Region async callable escapes its factory/activation pair."
        do! require (environmentParameter=0 && (match environment.Type with TMemRefStatic(_,TInt(IntWidth 8)) -> true | _ -> false))
                    "Region async factory requires its leading byte-frame environment parameter."
        let! backing=factoryArguments |> List.tryHead |> need "Region async factory lacks its backing environment argument."
        do! require (backing.Type=environment.Type && body |> List.forall(function MLIROp.MemRefOp(MemRefOp.AllocaDynamic _) -> false | _ -> true))
                    "Region async factory environment differs from its returned carrier or has dynamic storage."
        let! allocation,bytes,alignment =
            body |> List.choose(function MLIROp.MemRefOp(MemRefOp.Alloca _ as op) -> Some op | _ -> None)
            |> List.indexed |> List.choose(function
                | ordinal,(MemRefOp.Alloca(ssa,TMemRefStatic(bytes,TInt(IntWidth 8)),Some alignment) as op)
                    when ssa=backing.SSA && List.contains op stackMemory -> Some(ordinal,bytes,alignment)
                | _ -> None) |> only "Region async factory lacks its exact source-backed local environment allocation."
        return {Implementation=invocation.Implementation;Factory=factory;Caller=caller;ResultBits=resultBits;
                EnvironmentAllocation=allocation;EnvironmentBytes=bytes;EnvironmentAlignment=alignment}
      })
    let calls=flat |> List.collect(function
        | MLIROp.FuncOp(FuncDef(caller,_,_,body,_)) | MLIROp.NoUnwindFunction(FuncDef(caller,_,_,body,_)) ->
            OperationStructure.flatten body |> List.choose(function
                | MLIROp.FuncOp(FuncCall(_,callee,_)) when owners.Contains callee -> Some(caller,callee)
                | _ -> None)
        | _ -> []) |> List.countBy id |> Map.ofList
    return Some {Rows=rows;Sites=Set.ofSeq sites;Memory=List.ofSeq expected
                 Claims=claims |> Seq.map(fun claim -> claim.Id,claim) |> Map.ofSeq;Native=List.ofSeq native;Calls=calls;AsyncInvocations=asyncInvocations;FrameSlots=frameSlots
                 Callbacks=callbacks |> List.filter (fun callback -> owners.Contains callback.Symbol)}
}

/// Recheck the exact linker input: generated mapping ABI, success guards,
/// allocation identities, copy direction/count and retirement order.
let verifyRegionBitcode path (plan:RegionPlan) = result {
    let! image=EnvironmentLLVM.observe path
    let allocations=System.Collections.Generic.Dictionary<string*int,NodeId>()
    let nativeCalls=ResizeArray<RegionNativeSite*EnvironmentLLVM.Function*EnvironmentLLVM.Instruction>()
    let acquire kind=kind=MemoryRegionKind.Create || kind=MemoryRegionKind.CopyOut
    let release kind=kind=MemoryRegionKind.Release || kind=MemoryRegionKind.RetireCopy
    let functions=image.Functions |> List.map(fun fn -> fn.Symbol,fn) |> Map.ofList
    let signature parameters resultType (instruction:EnvironmentLLVM.Instruction) =
        instruction.CallSignature |> Option.exists(fun observed -> observed.Parameters |> List.map _.Spelling=parameters && observed.Result.Spelling=resultType && observed.CallingConvention=0u && not observed.Variadic)
    for symbol,sites in plan.Native |> List.groupBy _.Function do
        let! fn=functions.TryFind symbol |> need "Region owning function disappeared from the linker input."
        for select,name in [acquire,"mmap";release,"munmap"] do
            let expected=sites |> List.filter(fun site -> select site.Row.Kind) |> List.sortBy _.Position
            let observed=fn.Instructions |> List.filter(fun instruction -> instruction.Callee=Some name)
            do! require (expected.Length=observed.Length) "Region mapping call inventory differs from its source occurrences."
            for site,instruction in List.zip expected observed do
                let! runtime=site.Row.Runtime |> need "Region linker input has no source runtime contract."
                let contract=runtime.Contract
                let integer bits value=EnvironmentLLVM.Integer(bits,value)
                do! require (instruction.CallTarget=Some(EnvironmentLLVM.Global name)) "Region mapping call target changed."
                if select MemoryRegionKind.Create then
                    do! require (signature ["ptr";"i64";"i32";"i32";"i32";"i64"] "ptr" instruction &&
                                 instruction.Operands=[EnvironmentLLVM.NullPointer;integer 64 site.Row.Capacity;integer 32 contract.Protection;integer 32 contract.Flags;integer 32 contract.FileDescriptor;integer 64 contract.Offset])
                            "Region acquisition changed its exact generated ABI or declared arguments."
                    allocations.Add((symbol,instruction.Index),site.Row.Site)
                else
                    do! require (signature ["ptr";"i64"] "i32" instruction && instruction.Operands.Length=2 && instruction.Operands[1]=integer 64 site.Row.Capacity)
                            "Region retirement changed its generated ABI or exact byte capacity."
                nativeCalls.Add(site,fn,instruction)
    let mappingCalls=image.Functions |> List.collect(fun fn -> fn.Instructions |> List.filter(fun row -> row.Callee=Some "mmap" || row.Callee=Some "munmap"))
    do! require (mappingCalls.Length=nativeCalls.Count) "The linker input contains an unaccounted region mapping call."
    let owners=plan.Native |> List.map _.Function |> Set.ofList
    let asyncCalls=ResizeArray<(string*string)*(EnvironmentLLVM.Function*EnvironmentLLVM.Instruction)>()
    let allowedAddressRows=System.Collections.Generic.HashSet<string*int>()
    let descriptorFields=[[0];[1];[2];[3;0];[4;0]]
    for receipt in plan.AsyncInvocations do
        let! factory=functions.TryFind receipt.Factory |> need "Region async factory disappeared."
        let! caller=functions.TryFind receipt.Caller |> need "Region async activation caller disappeared."
        let! implementation=functions.TryFind receipt.Implementation |> need "Region async implementation disappeared."
        let! returned=factory.Instructions |> List.filter(fun row -> row.Opcode=1) |> only "Region async factory no longer has one return."
        let! pair=returned.Operands |> only "Region async factory changed its result pair."
        do! require (EnvironmentLLVM.field [0] pair=Some(EnvironmentLLVM.Global receipt.Implementation) &&
                     descriptorFields |> List.mapi(fun ordinal fields -> EnvironmentLLVM.field (1::fields) pair=Some(EnvironmentLLVM.Parameter ordinal)) |> List.forall id)
                    "Region async factory changed its returned code or environment."
        // Only the pair construction and its return may mention the implementation address.
        let address=EnvironmentLLVM.Global receipt.Implementation
        let! constructionOperands =
            match pair with
            | EnvironmentLLVM.Insert(previous,environment,[1]) -> Ok [previous;environment]
            | _ -> Error "Region async factory lacks its exact pair construction."
        let! _=factory.Instructions |> List.filter(fun row -> row.Opcode=54 && row.Operands=constructionOperands)
               |> only "Region async factory pair construction is absent or duplicated."
        for row in factory.Instructions do
            if row.Operands |> List.exists(containsOperand address) then
                do! require ((row.Index=returned.Index || (row.Opcode=54 && row.Operands=constructionOperands)) && row.CallTarget.IsNone && row.PhiIncoming.IsEmpty && row.BranchCondition.IsNone)
                            "Region async implementation address escapes its returned pair."
                allowedAddressRows.Add(factory.Symbol,row.Index) |> ignore
        let! constructed=image.Functions |> List.collect(fun fn -> fn.Instructions |> List.choose(fun row -> if row.Callee=Some receipt.Factory then Some(fn,row) else None))
                         |> only "Region async factory has an unaccounted invocation."
        let actualCaller,construction=constructed
        do! require (actualCaller.Symbol=caller.Symbol && construction.CallTarget=Some(EnvironmentLLVM.Global receipt.Factory)) "Region async factory changed its caller."
        let! backing=caller.Instructions |> List.filter(fun row -> row.Opcode=26) |> List.tryItem receipt.EnvironmentAllocation
                     |> need "Region async factory lost its source-backed environment allocation."
        do! require (backing.Operands=[EnvironmentLLVM.Integer(64,int64 receipt.EnvironmentBytes)] && backing.Alignment=receipt.EnvironmentAlignment &&
                     backing.MemoryType |> Option.bind _.IntegerBits=Some 8 && backing.AddressSpace=Some 0u)
                    "Region async factory changed its environment allocation geometry."
        let environment=EnvironmentLLVM.Computed backing.Index
        let expectedEnvironment=[environment;environment;EnvironmentLLVM.Integer(64,0L);EnvironmentLLVM.Integer(64,int64 receipt.EnvironmentBytes);EnvironmentLLVM.Integer(64,1L)]
        do! require (construction.Operands.Length>=5 && List.take 5 construction.Operands=expectedEnvironment &&
                     signature (factory.Parameters |> List.map _.Spelling) factory.Result.Spelling construction && factory.CallingConvention=0u && not factory.Variadic)
                    "Region async factory changed its exact environment instance or call signature."
        let factoryAddress=EnvironmentLLVM.Global receipt.Factory
        for fn in image.Functions do
            for row in fn.Instructions do
                let uses=row.Operands @ Option.toList row.BranchCondition @ (row.PhiIncoming |> List.map _.Value)
                do! require (not(uses |> List.exists(containsOperand factoryAddress)) &&
                             (row.CallTarget |> Option.forall(fun target ->
                                 not(containsOperand factoryAddress target) ||
                                 (fn.Symbol=caller.Symbol && row.Index=construction.Index && target=factoryAddress))))
                            "Region async factory address has an unaccounted use."
        let root=EnvironmentLLVM.Computed construction.Index
        let target=EnvironmentLLVM.Extract(root,[0])
        let arguments=descriptorFields |> List.map(fun fields -> EnvironmentLLVM.Extract(root,1::fields))
        let! activation=caller.Instructions |> List.filter(fun row -> row.CallTarget=Some target) |> only "Region async returned code lacks its exact activation."
        let parameterTypes=["ptr";"ptr";"i64";"i64";"i64"]
        let resultType=sprintf "i%d" receipt.ResultBits
        do! require (activation.Operands=arguments && signature parameterTypes resultType activation &&
                     implementation.Parameters |> List.map _.Spelling=parameterTypes && implementation.Result.Spelling=resultType &&
                     implementation.CallingConvention=0u && not implementation.Variadic)
                    "Region async activation changed its signature or environment projections."
        let! _,_,dominators=observedDominators caller
        do! require (if backing.Block=construction.Block then backing.Index<construction.Index else dominators[construction.Block].Contains backing.Block)
                    "Region async factory precedes its backing allocation."
        do! require (if construction.Block=activation.Block then construction.Index<activation.Index else dominators[activation.Block].Contains construction.Block)
                    "Region async activation precedes its factory result."
        let uses=caller.Instructions |> List.filter(fun row ->
            (row.Operands @ Option.toList row.CallTarget @ Option.toList row.BranchCondition @ (row.PhiIncoming |> List.map _.Value)) |> List.exists(containsOperand root))
        do! require (uses.Length=7 && uses |> List.forall(fun row -> row.Index=activation.Index || (row.Opcode=53 && row.Operands=[root] && row.CallTarget.IsNone && row.PhiIncoming.IsEmpty && row.BranchCondition.IsNone)))
                    "Region async returned pair escapes its complete extraction/activation inventory."
        do! require (not(List.contains receipt.Factory image.GlobalReferences)) "Region async factory address escaped to global storage."
        asyncCalls.Add((caller.Symbol,receipt.Implementation),(caller,activation))
    let directCalls=image.Functions |> List.collect(fun fn -> fn.Instructions |> List.choose(fun row ->
        row.Callee |> Option.filter owners.Contains |> Option.map(fun callee -> (fn.Symbol,callee),(fn,row))))
    do! require (directCalls |> List.map fst |> List.countBy id |> Map.ofList=plan.Calls) "Region helper invocation inventory changed in the linker input."
    let calls=directCalls @ List.ofSeq asyncCalls
    for _,(fn,call) in calls do
        let rec reaches seen block =
            if block=call.Block then true
            elif Set.contains block seen then false
            else fn.ControlFlow |> List.tryFind(fun row -> row.Index=block)
                 |> Option.exists(fun row -> row.Successors |> List.exists(reaches (Set.add block seen)))
        let cyclic=fn.ControlFlow |> List.tryFind(fun row -> row.Index=call.Block)
                   |> Option.exists(fun row -> row.Successors |> List.exists(reaches Set.empty))
        do! require (not cyclic) "Region helper invocation moved into a repeated control-flow path."
    let rec referencesOwner = function
        | EnvironmentLLVM.Global symbol -> owners.Contains symbol
        | EnvironmentLLVM.Extract(value,_) -> referencesOwner value
        | EnvironmentLLVM.Insert(previous,value,_) -> referencesOwner previous || referencesOwner value
        | EnvironmentLLVM.Aggregate values | EnvironmentLLVM.Expression(_,values) -> List.exists referencesOwner values
        | _ -> false
    // A region created inside a closed native callback belongs to each callback
    // activation. Reuse its already-admitted receiving relation; an arbitrary
    // address escape still cannot authorize invocation of a region owner.
    let! callbackCalls = receivingCalls image (plan.Callbacks |> List.collect (fun callback ->
        callback.Calls |> List.map (fun call -> call, callback.ReceiverParameters, callback.ReceiverResults, EnvironmentLLVM.Global callback.Symbol)))
    for (caller, index), group in callbackCalls |> Map.toList |> List.groupBy (fun (call, row) -> call.Caller, row.Index) do
        let row = group.Head |> snd
        let parameters = group |> List.map (fst >> _.Parameter) |> Set.ofList
        do! require (row.Operands |> List.indexed |> List.forall (fun (ordinal, operand) ->
            not (referencesOwner operand) || parameters.Contains ordinal))
                "Region callback address escaped its exact admitted receiving ordinal."
        allowedAddressRows.Add(caller, index) |> ignore
    do! require (not(image.GlobalReferences |> List.exists owners.Contains) &&
                 not(image.Functions |> List.exists(fun fn -> fn.Instructions |> List.exists(fun row ->
                     not(allowedAddressRows.Contains(fn.Symbol,row.Index)) &&
                     ((row.Operands @ Option.toList row.BranchCondition @ (row.PhiIncoming |> List.map _.Value)) |> List.exists referencesOwner)))))
            "Region helper acquired an unaccounted address use."
    for fn in image.Functions do
        for row in fn.Instructions do
            if row.CallTarget |> Option.exists referencesOwner then
                do! require (directCalls |> List.exists(fun ((_,target),(caller,call)) -> caller.Symbol=fn.Symbol && call.Index=row.Index && row.CallTarget=Some(EnvironmentLLVM.Global target)))
                            "Region helper acquired an unaccounted indirect call target."
    let descriptorLoads=System.Collections.Generic.Dictionary<string*int,EnvironmentLLVM.Operand>()
    let descriptorType="{ ptr, ptr, i64, [1 x i64], [1 x i64] }"
    for (symbol,ordinal),slots in plan.FrameSlots |> List.groupBy(fun slot -> slot.Function,slot.Allocation) do
        let! fn=functions.TryFind symbol |> need "Region descriptor frame owner disappeared."
        let! allocation=fn.Instructions |> List.filter(fun row -> row.Opcode=26) |> List.tryItem ordinal |> need "Region descriptor frame allocation disappeared."
        let first=slots.Head
        do! require (allocation.Operands=[EnvironmentLLVM.Integer(64,int64 first.Capacity)] && allocation.Alignment=first.Alignment &&
                     allocation.MemoryType |> Option.bind _.IntegerBits=Some 8 && allocation.AddressSpace=Some 0u)
                    "Region descriptor frame changed its allocation geometry."
        let root=EnvironmentLLVM.Computed allocation.Index
        let rec address depth operand =
            if depth>32 then None
            elif operand=root then Some 0L
            else
                match operand with
                | EnvironmentLLVM.Computed id ->
                    fn.Instructions |> List.tryFind(fun row -> row.Index=id) |> Option.bind(fun row ->
                        match row.Opcode,row.Operands,row.MemoryType |> Option.bind _.IntegerBits with
                        | 29,[baseValue;EnvironmentLLVM.Integer(_,offset)],Some 8 -> address (depth+1) baseValue |> Option.map((+) offset)
                        | _ -> None)
                | _ -> None
        let! _,_,dominators=observedDominators fn
        let dominates (before:EnvironmentLLVM.Instruction) (after:EnvironmentLLVM.Instruction)=
            if before.Block=after.Block then before.Index<after.Index else dominators[after.Block].Contains before.Block
        // The local frame address may only form exact byte GEPs and be used as a
        // memory address. In particular no call, store-value or return can alias it.
        for row in fn.Instructions do
            let operands=row.Operands @ Option.toList row.CallTarget @ Option.toList row.BranchCondition @ (row.PhiIncoming |> List.map _.Value)
            if operands |> List.exists(fun operand -> (address 0 operand).IsSome || containsOperand root operand) then
                let admitted =
                    match row.Opcode,row.Operands with
                    | 29,[baseValue;EnvironmentLLVM.Integer(_,offset)] ->
                        (address 0 baseValue |> Option.exists(fun start -> start+offset>=0L && start+offset<int64 first.Capacity)) &&
                        row.MemoryType |> Option.bind _.IntegerBits=Some 8
                    | 27,[pointer] -> (address 0 pointer).IsSome
                    | 28,[value;pointer] -> (address 0 pointer).IsSome && (address 0 value).IsNone && not(containsOperand root value)
                    | _ -> false
                do! require admitted "Region descriptor frame address escaped its closed memory inventory."
        for slot in slots do
            let atSlot pointer=address 0 pointer=Some(int64 slot.Offset)
            let loads=fn.Instructions |> List.filter(fun row -> row.Opcode=27 && (match row.Operands with [pointer] -> atSlot pointer | _ -> false))
            let stores=fn.Instructions |> List.filter(fun row -> row.Opcode=28 && (match row.Operands with [_;pointer] -> atSlot pointer | _ -> false))
            do! require (loads.Length=slot.Reads && stores.Length=slot.Writes && stores.Length=1 && not loads.IsEmpty)
                        "Region descriptor slot changed its complete read/write inventory."
            let store=stores.Head
            for row in loads @ stores do
                do! require (row.Alignment=1 && row.MemoryType |> Option.exists(fun ty -> ty.Spelling=descriptorType)) "Region descriptor access changed its type or alignment."
            for load in loads do
                do! require (dominates store load) "Region descriptor reload precedes its unique store."
                descriptorLoads.Add((symbol,load.Index),store.Operands[0])
            for row in fn.Instructions |> List.filter(fun row -> row.Opcode=28 && row.Index<>store.Index) do
                match row.Operands with
                | [_;pointer] ->
                    match address 0 pointer with
                    | Some offset ->
                        let! bytes = row.MemoryType |> Option.bind(fun ty ->
                            match ty.IntegerBits,ty.Spelling with
                            | Some bits,_ when bits>0 -> Some(int64((bits+7)/8))
                            | _,"ptr" -> Some 8L
                            | _,actual when actual=descriptorType -> Some 40L
                            | _ -> None) |> need "Region frame write has an unaccounted native extent."
                        do! require (offset+bytes<=int64 slot.Offset || offset>=int64 slot.Offset+40L) "Region descriptor slot has an overlapping write."
                    | None -> ()
                | _ -> ()
    let rec constant depth (frames:(EnvironmentLLVM.Function*EnvironmentLLVM.Operand list) list) (fn:EnvironmentLLVM.Function) operand indices =
        if depth>32 then None else
        let next operand indices=constant (depth+1) frames fn operand indices
        match operand,indices with
        | EnvironmentLLVM.Integer(_,value),[] -> Some value
        | EnvironmentLLVM.Extract(value,fields),_ -> next value (fields@indices)
        | EnvironmentLLVM.Insert(_,value,fields),_ when fields.Length<=indices.Length && List.take fields.Length indices=fields -> next value (List.skip fields.Length indices)
        | EnvironmentLLVM.Insert(previous,_,_),_ -> next previous indices
        | EnvironmentLLVM.Aggregate values,field::rest when field>=0 && field<values.Length -> next values[field] rest
        | EnvironmentLLVM.Parameter ordinal,_ ->
            match frames with
            | (caller,actuals)::outer when ordinal<actuals.Length -> constant (depth+1) outer caller actuals[ordinal] indices
            | _ -> None
        | EnvironmentLLVM.Computed id,[] ->
            match fn.Instructions |> List.tryFind(fun row -> row.Index=id) with
            | Some row when row.Bits=64 && row.Operands.Length=2 ->
                match next row.Operands[0] [],next row.Operands[1] [] with
                | Some left,Some right ->
                    match row.Opcode with 8 -> Some(left+right) | 10 -> Some(left-right) | 12 -> Some(left*right) | _ -> None
                | _ -> None
            | _ -> None
        | _ -> None
    let rec locations depth (frames:(EnvironmentLLVM.Function*EnvironmentLLVM.Operand list) list) (fn:EnvironmentLLVM.Function) operand indices =
        if depth>32 then Set.empty else
        let next operand indices=locations (depth+1) frames fn operand indices
        let alternatives values =
            let combined=Set.unionMany values
            match List.distinct values with
            | [_] -> combined
            | _ -> combined |> Set.map(fun (owner,_) -> owner,None)
        match operand,indices with
        | EnvironmentLLVM.Extract(value,fields),_ -> next value (fields@indices)
        | EnvironmentLLVM.Insert(previous,value,fields),_ when List.length fields<=List.length indices && List.take fields.Length indices=fields -> next value (List.skip fields.Length indices)
        | EnvironmentLLVM.Insert(previous,_,_),_ -> next previous indices
        | EnvironmentLLVM.Aggregate values,field::rest when field>=0 && field<values.Length -> next values[field] rest
        | EnvironmentLLVM.Parameter ordinal,_ ->
            match frames with
            | (caller,actuals)::outer when ordinal<actuals.Length -> locations (depth+1) outer caller actuals[ordinal] indices
            | _ -> Set.empty
        | EnvironmentLLVM.Computed id,_ ->
            match allocations.TryGetValue((fn.Symbol,id)) with
            | true,site when indices.IsEmpty -> Set.singleton(site,Some 0L)
            | _ when descriptorLoads.ContainsKey((fn.Symbol,id)) -> next descriptorLoads[(fn.Symbol,id)] indices
            | _ ->
                match fn.Instructions |> List.tryFind(fun row -> row.Index=id) with
                | Some row when row.Opcode=29 && not row.Operands.IsEmpty ->
                    let offset =
                        match row.Operands,row.MemoryType |> Option.bind _.IntegerBits with
                        | [_;index],Some bits when bits>0 && bits%8=0 -> constant (depth+1) frames fn index [] |> Option.map(fun index -> index*int64(bits/8))
                        | _ -> None
                    next row.Operands[0] indices |> Set.map(fun (owner,current) ->
                        owner,(match current,offset with Some current,Some offset -> Some(current+offset) | _ -> None))
                | Some row when row.Opcode=41 || row.Opcode=40 || row.Opcode=39 -> row.Operands |> List.tryHead |> Option.map(fun value -> next value indices) |> Option.defaultValue Set.empty
                | Some row when row.Opcode=44 -> row.PhiIncoming |> List.map(fun incoming -> next incoming.Value indices) |> alternatives
                | Some row when row.CallTarget.IsSome ->
                    let callee=asyncCalls |> Seq.tryPick(fun ((_,target),(caller,call)) -> if caller.Symbol=fn.Symbol && call.Index=row.Index then Some target else None)
                               |> Option.orElse row.Callee
                    match callee |> Option.bind functions.TryFind with
                    | Some callee -> callee.Instructions |> List.filter(fun row -> row.Opcode=1) |> List.collect _.Operands |> List.map(fun value -> locations (depth+1) ((fn,row.Operands)::frames) callee value indices) |> alternatives
                    | None when row.Bits=0 -> row.Operands |> List.map(fun operand -> next operand indices) |> Set.unionMany |> Set.map(fun (owner,_) -> owner,None)
                    | None -> Set.empty
                | Some row when row.Opcode<>27 && row.Opcode<>28 ->
                    row.Operands |> List.map(fun operand -> next operand indices) |> Set.unionMany |> Set.map(fun (owner,_) -> owner,None)
                | _ -> Set.empty
        | _ -> Set.empty
    let roots fn operand = locations 0 [] fn operand [] |> Set.map fst
    for site,fn,instruction in nativeCalls do
        let! _,_,dominators=observedDominators fn
        let dominates (before:EnvironmentLLVM.Instruction) (after:EnvironmentLLVM.Instruction)=
            if before.Block=after.Block then before.Index<after.Index else dominators[after.Block].Contains before.Block
        let result=EnvironmentLLVM.Computed instruction.Index
        let isResult operand =
            if operand=result then true else
            match operand with
            | EnvironmentLLVM.Computed id -> fn.Instructions |> List.exists(fun row -> row.Index=id && row.Opcode=39 && row.Operands=[result])
            | _ -> false
        let sentinel=if acquire site.Row.Kind then -1L else 0L
        let matchesSentinel = function EnvironmentLLVM.Integer(_,value) | EnvironmentLLVM.Address value -> value=sentinel | EnvironmentLLVM.NullPointer -> sentinel=0L | _ -> false
        let comparisons = fn.Instructions |> List.filter(fun row ->
            row.Opcode=42 && (row.Comparison=Some 32 || row.Comparison=Some 33) &&
            (match row.Operands with
             | [left;right] -> (isResult left && matchesSentinel right)||(isResult right && matchesSentinel left)
             | _ -> false))
        let! comparison=comparisons |> only "Region mapping result lacks its exact declared success/failure comparison."
        let! branch=fn.Instructions |> List.filter(fun row -> row.BranchCondition=Some(EnvironmentLLVM.Computed comparison.Index)) |> only "Region mapping status is not guarded."
        let! block=fn.ControlFlow |> List.filter(fun block -> block.Terminator=branch.Index && block.Successors.Length=2) |> only "Region mapping guard lacks two explicit successors."
        let successWhenEqual=release site.Row.Kind
        let trueIsSuccess=(comparison.Comparison=Some 32)=successWhenEqual
        let success,failure=if trueIsSuccess then block.Successors[0],block.Successors[1] else block.Successors[1],block.Successors[0]
        do! require (dominates instruction comparison && dominates comparison branch &&
                     fn.Instructions |> List.exists(fun row -> row.Block=failure && row.Callee=Some "abort")) "Region mapping failure does not reach its declared abort guard."
        if release site.Row.Kind then
            let owner=if site.Row.Kind=MemoryRegionKind.RetireCopy then site.Row.CopyOwner else Some site.Row.Region
            do! require (owner |> Option.exists(fun owner -> locations 0 [] fn instruction.Operands[0] []=Set.singleton(owner,Some 0L))) "Region retirement consumes another allocation or an interior pointer."
            let rec reaches seen current target =
                if current=target then true
                elif Set.contains current seen then false
                else
                fn.ControlFlow |> List.tryFind(fun block -> block.Index=current)
                |> Option.exists(fun block -> block.Successors |> List.exists(fun next -> reaches (Set.add current seen) next target))
            for useRow in fn.Instructions do
                if useRow.Index<>instruction.Index && (useRow.Opcode=27 || useRow.Opcode=28 || useRow.CallTarget.IsSome) &&
                   (useRow.Operands |> List.exists(fun operand -> owner |> Option.exists(fun owner -> (roots fn operand).Contains owner))) then
                    do! require (if useRow.Block=instruction.Block then useRow.Index<instruction.Index else not(reaches Set.empty success useRow.Block))
                            "Region storage remains usable after its release."
        else
            for useRow in fn.Instructions do
                if (useRow.Opcode=27 || useRow.Opcode=28 || useRow.CallTarget.IsSome) && useRow.Operands |> List.exists(fun operand -> (roots fn operand).Contains site.Row.Site) then
                    do! require (dominators[useRow.Block].Contains success) "Region memory use precedes its allocation success guard."
    for site in plan.Native |> List.filter(fun site -> site.Row.Kind=MemoryRegionKind.CopyOut || site.Row.Kind=MemoryRegionKind.CopyTo) do
        let fn=functions[site.Function]
        let! source=site.SourceRegion |> need "Region copy lost its source allocation identity."
        let! sourceOffset=site.SourceOffset |> need "Region copy lost its source reservation offset."
        let destination=if site.Row.Kind=MemoryRegionKind.CopyOut then site.Row.Site else site.Row.Region
        let expectedBytes=int64 site.Row.Length*int64 site.Row.ElementBytes
        let copies=fn.Instructions |> List.filter(fun row ->
            row.Callee |> Option.exists(fun name -> name.StartsWith("llvm.memcpy.",System.StringComparison.Ordinal)) &&
            (match row.Operands with
             | [target;input;EnvironmentLLVM.Integer(64,bytes);EnvironmentLLVM.Integer(1,0L)] ->
                 bytes=expectedBytes && locations 0 [] fn target []=Set.singleton(destination,Some site.Row.Offset) && locations 0 [] fn input []=Set.singleton(source,Some sourceOffset)
             | _ -> false))
        let! _=copies |> only "Region copy lost its exact source, destination or byte count in the linker input."
        ()
    return image.Sha256
}

let prepareStackEnvironments (input: BackEndInput) (closedEnvironment: Plan option) : Result<StackEnvironmentPlan option, RealizationError> =
    result {
        let! catalog = input.Catalog |> need "Stack environment lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let publication = graph.Emission
        let nodes = graph.Nodes
        let asyncFrames = graph.Codata.AsyncFormations.Values |> Seq.map _.Frame |> Set.ofSeq
        let origin source =
            match graph.Codata.EnvironmentOrigins.TryFind source with
            | Some owner -> Some owner
            | None -> graph.Codata.SequenceOrigins.TryFind source |> Option.filter asyncFrames.Contains
        let closedOwners =
            match closedEnvironment with
            | Some plan -> Set.singleton plan.Layout.Owner
            | None -> Set.empty
        let allocations =
            nodes.Values |> Seq.choose (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentAllocate owner when node.IsReachable && not (closedOwners.Contains owner) -> Some(node.Id, owner)
                | SemanticKind.ContinuationAllocate owner when node.IsReachable && asyncFrames.Contains owner -> Some(node.Id, owner)
                | _ -> None) |> Seq.toList
        let creations =
            nodes.Values |> Seq.choose (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentCreate(owner, initializers) when node.IsReachable && not (closedOwners.Contains owner) ->
                    Some(node.Id, owner, initializers)
                | _ -> None) |> Seq.toList
        let accesses =
            nodes.Values |> Seq.choose (fun node ->
                match node.Kind with
                | SemanticKind.EnvironmentRead(env, slotId) when node.IsReachable -> Some(node.Id, env, slotId, false, None)
                | SemanticKind.EnvironmentBorrow(env, slotId) when node.IsReachable -> Some(node.Id, env, slotId, true, None)
                | SemanticKind.EnvironmentWrite(env, slotId, valueId) when node.IsReachable -> Some(node.Id, env, slotId, false, Some valueId)
                | SemanticKind.FrameRead(env, slotId) when node.IsReachable && (origin env).IsSome -> Some(node.Id, env, slotId, false, None)
                | SemanticKind.FrameBorrow(env, slotId) when node.IsReachable && (origin env).IsSome -> Some(node.Id, env, slotId, true, None)
                | SemanticKind.FrameWrite(env, slotId, valueId) when node.IsReachable && (origin env).IsSome -> Some(node.Id, env, slotId, false, Some valueId)
                | _ -> None)
            |> Seq.filter (fun (_, env, _, _, _) ->
                match origin env with
                | Some owner -> not (closedOwners.Contains owner)
                | None -> true)
            |> Seq.toList
        if allocations.IsEmpty && creations.IsEmpty && accesses.IsEmpty then return None else
        let all = input.Operations |> List.collect (Catalog.flatten >> Seq.toList)
        let definitions = catalog.Units |> List.collect _.Definitions |> List.choose (fun row ->
            match row.Operation with
            | MLIROp.FuncOp(FuncDef(symbol, parameters, results, body, _))
            | MLIROp.NoUnwindFunction(FuncDef(symbol, parameters, results, body, _)) ->
                Some(symbol, row.Occurrence.Focus.Id, parameters, results, body)
            | _ -> None)
        let expectedMemory = ResizeArray<MemRefOp>()
        let proofClaims = ResizeArray<ObligationInfo>()
        let refuse reason = Error ("Environment artifact correspondence: " + reason)
        let! pointerBytes =
            match input.PointerBits with
            | Ok bits when bits > 0 && bits % 8 = 0 -> Ok (bits / 8)
            | _ -> refuse "Stack environment requires a byte-aligned target pointer width."
        let settledPlacement (layout: EnvironmentLayout) (field: SettledField) =
            result {
                let! offset = field.Offset |> need "Stack environment slot lacks settled offset."
                let! size = field.Size |> need "Stack environment slot lacks settled size."
                let! alignment = field.Align |> need "Stack environment slot lacks settled alignment."
                do! require (offset >= 0 && offset <= layout.Bytes && size > 0 && alignment > 0 && offset % alignment = 0 && size <= layout.Bytes - offset)
                        "Stack environment slot placement exceeds or misaligns within its frame."
                return offset, size, alignment
            }
        let verifiedLayouts = System.Collections.Generic.Dictionary<NodeId, EnvironmentLayout>()
        let info id =
            match graph.CurrentClaims.TryFind id with
            | Some claim when List.contains claim graph.Obligations -> Ok claim
            | _ -> refuse "Required stack environment claim is absent."
        let validateLayout owner =
            match verifiedLayouts.TryGetValue owner with
            | true, cached -> Ok cached
            | false, _ ->
                result {
                    let! layout =
                        if asyncFrames.Contains owner then
                            graph.Codata.ContinuationFrames.TryFind owner
                            |> Option.map (fun frame ->
                                { Owner = frame.Owner; Implementation = frame.Generator; Formal = frame.Formal
                                  Slots = frame.Slots; Bytes = frame.Bytes; Alignment = frame.Alignment; Obligations = frame.Obligations }: EnvironmentLayout)
                            |> need "Async continuation lacks its settled layout."
                        else graph.Codata.EnvironmentLayouts.TryFind owner |> need "Stack environment lacks its settled layout."
                    do! require (layout.Bytes >= 0 && layout.Alignment > 0 && (layout.Bytes > 0 || layout.Alignment = 1))
                            "Stack environment has invalid byte extent or alignment."
                    let! layoutProof = layout.Obligations |> only "Stack environment requires one exact layout proof."
                    let! layoutInfo = info layoutProof
                    let! slotTriples = layout.Slots |> mapList (fun slot -> settledPlacement layout slot.Field)
                    do! require (layoutInfo.Body = ObligationBody.ContinuationLayout(slotTriples, layout.Bytes, layout.Alignment))
                            "Stack environment layout proof differs from its settled slot geometry."
                    let! layoutSourcesList =
                        graph.ObligationSources.TryFind layoutProof
                        |> need "Stack environment layout proof has no constraints."
                    let! layoutSources =
                        layoutSourcesList
                        |> only "Stack environment layout proof has duplicate constraints."
                    let participants =
                        if asyncFrames.Contains owner then [layout.Owner; layout.Implementation]
                        else [layout.Owner; layout.Implementation; layout.Formal] @ (layout.Slots |> List.map _.Source)
                    do! require (participants
                                 |> List.forall (fun id -> List.contains id layoutSources))
                            "Stack environment layout proof omits an environment participant."
                    verifiedLayouts[owner] <- layout
                    proofClaims.Add layoutInfo
                    return layout
                }
        let slotPlacement (layout: EnvironmentLayout) (slot: ContinuationSlot) =
            result {
                let! offset, size, alignment = settledPlacement layout slot.Field
                let! fieldType, expectedSize =
                    match slot.Holds with
                    | CaptureSlotKind.Scalar settled ->
                        result {
                            do! require (slot.Field.Slot = settled) "Stack environment scalar slot disagrees with its settled field."
                            match settled with
                            | SettledSlot.Integer(bits, _) when bits > 0 -> return TInt(IntWidth bits), (bits + 7) / 8
                            | SettledSlot.Bool -> return TInt(IntWidth 1), 1
                            | SettledSlot.Char | SettledSlot.Unit -> return TInt(IntWidth 32), 4
                            | SettledSlot.Real 32 -> return TFloat F32, 4
                            | SettledSlot.Real 64 -> return TFloat F64, 8
                            | SettledSlot.CHandle(identity, bits, alignment) when bits = pointerBytes * 8 && alignment > 0 ->
                                return TOpaqueHandle(identity, bits, alignment), pointerBytes
                            | SettledSlot.Pointer 1 -> return TIndex, pointerBytes
                            | _ -> return! refuse "Stack environment scalar slot has unsupported settled representation."
                        }
                    | CaptureSlotKind.CellView _ ->
                        result {
                            do! require (slot.Field.Slot = SettledSlot.Pointer 5) "Stack environment cell capture requires a complete descriptor field."
                            let! valTy = Alex.CodeGeneration.TypeMapping.valueTypeAt graph slot.Source
                            return TMemRefStatic(1, valTy), 5 * pointerBytes
                        }
                    | CaptureSlotKind.InlineValue _ ->
                        match Alex.CodeGeneration.TypeMapping.settledLayoutAt graph slot.Source with
                        | Ok(Some(SettledLayout.Union(_, _, Some bytes, Some align)))
                            when bytes > 0 && align > 0 && not slot.IsCapture
                                 && slot.Field.Slot = SettledSlot.InlineBytes(bytes, align)
                                 && slot.Field.Size = Some bytes && slot.Field.Align = Some align ->
                            Ok (TMemRefStatic(bytes, TInt(IntWidth 8)), bytes)
                        | _ -> refuse "Stack environment aggregate slot lacks its settled union layout."
                    | CaptureSlotKind.ValueView _ ->
                        result {
                            do! require (slot.Field.Slot = SettledSlot.Pointer 5) "Stack environment value capture requires a complete descriptor field."
                            let! descriptorType =
                                match graph.Codata.SequenceOrigins.TryFind slot.Source with
                                | Some seqOwner ->
                                    result {
                                        let! frame = graph.Codata.ContinuationFrames.TryFind seqOwner |> need "Stack environment sequence capture lacks its continuation frame."
                                        return TMemRefStatic(frame.Bytes, TInt(IntWidth 8))
                                    }
                                | None ->
                                    result {
                                        let! ty = Alex.CodeGeneration.TypeMapping.valueTypeAt graph slot.Source
                                        match ty with
                                        | TMemRef _ | TMemRefStatic _ -> return ty
                                        | TStruct(_, Some structBytes) ->
                                            do! require (structBytes.Size = 5 * pointerBytes && structBytes.Align = alignment && structBytes.Align >= pointerBytes && structBytes.Align % pointerBytes = 0)
                                                    "Stack environment struct value capture disagrees with its descriptor width."
                                            return ty
                                        | _ -> return! refuse "Stack environment value capture lacks a settled descriptor carrier."
                                    }
                            return descriptorType, 5 * pointerBytes
                        }
                    | CaptureSlotKind.EnvironmentView nestedOwner ->
                        result {
                            do! require (slot.Field.Slot = SettledSlot.Pointer 5) "Stack environment nested capture requires a complete descriptor field."
                            let! nested = graph.Codata.EnvironmentLayouts.TryFind nestedOwner |> need "Stack environment nested capture lacks its settled layout."
                            do! require (nested.Bytes >= 0 && nested.Alignment > 0) "Stack environment nested capture has invalid extent or alignment."
                            return TMemRefStatic(nested.Bytes, TInt(IntWidth 8)), 5 * pointerBytes
                        }
                    | _ -> refuse "Stack environment slot has unsupported capture kind."
                do! require (size = expectedSize) "Stack environment slot width differs from its settled field size."
                return offset, fieldType
            }
        let exactSingle op reason =
            require ((all |> List.filter ((=) op)).Length = 1) reason
        let ownerOf op reason =
            definitions
            |> List.filter (fun (_, _, _, _, body) -> body |> List.exists (containsOperation op))
            |> only reason
        let rec chaseNodeTarget (destinationLayout: EnvironmentLayout option) sourceNodeId remaining =
            result {
                do! require (remaining > 0) "Stack environment reference alias chain exceeded bound."
                let next =
                    match publication.Callable.AliasTargets.TryFind sourceNodeId with
                    | Some candidate when candidate <> sourceNodeId -> Some candidate
                    | _ ->
                        match nodes.TryFind sourceNodeId with
                        | Some { Kind = SemanticKind.VarRef(_, Some refTarget) } when refTarget <> sourceNodeId -> Some refTarget
                        | Some { Kind = SemanticKind.EnvironmentCreate(createOwner, _) }
                            when (match destinationLayout with Some layout -> createOwner = layout.Owner | None -> false) ->
                            match graph.Codata.EnvironmentDestinations.TryFind sourceNodeId with
                            | Some dest when dest <> sourceNodeId -> Some dest
                            | _ -> None
                        | _ -> None
                match next with
                | Some target -> return! chaseNodeTarget destinationLayout target (remaining - 1)
                | None -> return sourceNodeId
            }
        let chaseFrameTarget (layout: EnvironmentLayout) sourceNodeId remaining =
            chaseNodeTarget (Some layout) sourceNodeId remaining
        let resolveFrameSSA (layout: EnvironmentLayout) ownerFuncId parameters body sourceNodeId envType remaining =
            result {
                let! target = chaseFrameTarget layout sourceNodeId remaining
                match publication.Callable.Arguments.TryFind ownerFuncId |> Option.bind (Map.tryFind target) with
                | Some [formalIndex] ->
                    do! require (List.tryItem formalIndex parameters = Some(Arg formalIndex, envType))
                            "Stack environment formal carrier differs from its settled layout."
                    return Arg formalIndex, None
                | Some _ -> return! refuse "Unsupported multi-component stack environment formal."
                | None ->
                    match nodes.TryFind target with
                    | Some { Kind = SemanticKind.EnvironmentAllocate allocOwner }
                    | Some { Kind = SemanticKind.ContinuationAllocate allocOwner } when allocOwner = layout.Owner ->
                        let allocaOp = MLIROp.MemRefOp(MemRefOp.Alloca(Names.value target 0, envType, Some layout.Alignment))
                        do! exactSingle allocaOp "Stack environment local allocation is missing or duplicated."
                        do! require (body |> List.exists (containsOperation allocaOp)) "Stack environment local allocation escapes its owning definition."
                        return Names.value target 0, Some allocaOp
                    | Some { Kind = SemanticKind.EnvironmentCreate(createOwner, _) } when createOwner = layout.Owner ->
                        let allocaOp = MLIROp.MemRefOp(MemRefOp.Alloca(Names.value target 0, envType, Some layout.Alignment))
                        do! exactSingle allocaOp "Stack environment inline allocation is missing or duplicated."
                        do! require (body |> List.exists (containsOperation allocaOp)) "Stack environment inline allocation escapes its owning definition."
                        return Names.value target 0, Some allocaOp
                    | _ -> return! refuse "Stack environment operand lacks a source-settled frame or formal."
            }
        let emissionsByNode =
            catalog.Emissions
            |> List.groupBy (fun row -> row.Occurrence.Focus.Id)
            |> Map.ofList
        let rec lastValueNode id remaining =
            result {
                do! require (remaining > 0) "Stack environment store operand nesting exceeded bound."
                match nodes.TryFind id with
                | Some { Kind = SemanticKind.Sequential ids } ->
                    match List.tryLast ids with
                    | Some last -> return! lastValueNode last (remaining - 1)
                    | None -> return id
                | Some { Kind = SemanticKind.TypeAnnotation(inner, _) } -> return! lastValueNode inner (remaining - 1)
                | Some _ -> return id
                | None -> return! refuse "Stack environment store operand is not in the graph."
            }
        let floatType = function
            | 32 -> Ok (TFloat F32)
            | 64 -> Ok (TFloat F64)
            | _ -> refuse "Stack environment store adaptation uses an unsupported float width."
        let resolveStoredSource ownerFuncId parameters body bodyFlat consumerId sourceId (slot: ContinuationSlot) fieldType isCreate =
            result {
                let resolveFormalArg () =
                    match publication.Callable.Arguments.TryFind ownerFuncId |> Option.bind (Map.tryFind sourceId) with
                    | Some [formalIndex] ->
                        result {
                            let! argSSA, argType = List.tryItem formalIndex parameters |> need "Stack environment formal store operand is absent."
                            do! require (argSSA = Arg formalIndex) "Stack environment formal store operand disagrees with its block argument."
                            return argSSA, argType
                        }
                    | _ -> refuse "Stack environment formal store operand lacks a unique block argument."
                let! rawSSA, recalled =
                    match emissionsByNode.TryFind sourceId with
                    | Some rows ->
                        result {
                            let! emission = rows |> only "Stack environment store operand lacks a unique witnessed emission."
                            match Alex.Correspondence.validateOccurrence catalog.Scope emission.Occurrence with
                            | Ok () -> ()
                            | Error err -> do! refuse err
                            match slot.Holds, emission.Result with
                            | CaptureSlotKind.EnvironmentView nestedOwner, Alex.Traversal.TransferTypes.TRCallable callable ->
                                match Alex.Traversal.CallableOperands.exactCarrier callable |> Option.bind _.Environment, Alex.Traversal.CallableOperands.environment callable with
                                | Some contract, Some env when contract.Owner = nestedOwner -> return env.SSA, env.Type
                                | _ -> return! refuse "Stack environment capture lacks its actual instance."
                            | CaptureSlotKind.EnvironmentView nestedOwner, Alex.Traversal.TransferTypes.TRValue value ->
                                do! require (not isCreate) "Stack environment constructor nested capture requires a callable instance."
                                do! require (graph.Codata.EnvironmentOrigins.TryFind sourceId = Some nestedOwner
                                             && publication.Callable.ValueShapes.TryFind sourceId = Some(CallableValueShape.Data sourceId)
                                             && value.Type = fieldType)
                                        "Stack environment descriptor disagrees with its settled field."
                                return value.SSA, value.Type
                            | CaptureSlotKind.EnvironmentView _, _ ->
                                return! refuse "Stack environment nested capture lacks a supported callable or descriptor value."
                            | CaptureSlotKind.ValueView(TypeIdentity.Sequence _ | TypeIdentity.Enumerator _), Alex.Traversal.TransferTypes.TRSequence sequence ->
                                do! require (graph.Codata.SequenceOrigins.TryFind sourceId |> Option.exists (fun seqOwner ->
                                             graph.Emission.Storage.Sequences.TryFind sourceId |> Option.exists (fun contract -> contract.Flow.Owners = Set.singleton seqOwner)))
                                        "Stack environment sequence capture lacks its exact source-proved origin."
                                let env = Alex.Traversal.SequenceOperands.environment sequence
                                return env.SSA, env.Type
                            | CaptureSlotKind.ValueView(TypeIdentity.Sequence _ | TypeIdentity.Enumerator _), Alex.Traversal.TransferTypes.TRValue value ->
                                do! require (not isCreate) "Stack environment constructor sequence capture requires an actual sequence operand."
                                do! require (publication.Callable.ValueShapes.TryFind sourceId = Some(CallableValueShape.Data sourceId)
                                             && publication.Callable.ValueShapes.TryFind slot.Source = Some(CallableValueShape.Data slot.Source)
                                             && graph.Codata.SequenceOrigins.TryFind sourceId = graph.Codata.SequenceOrigins.TryFind slot.Source
                                             && graph.Codata.SequenceOrigins.ContainsKey sourceId)
                                        "Stack environment sequence store lacks its exact source-proved origin."
                                return value.SSA, value.Type
                            | CaptureSlotKind.ValueView(TypeIdentity.Sequence _ | TypeIdentity.Enumerator _), _ ->
                                return! refuse "Stack environment sequence capture lacks a supported sequence or descriptor value."
                            | _, Alex.Traversal.TransferTypes.TRValue value -> return value.SSA, value.Type
                            | _, (Alex.Traversal.TransferTypes.TRVoid | Alex.Traversal.TransferTypes.TRSkip)
                                when (match nodes.TryFind sourceId with Some { Kind = SemanticKind.PatternBinding _ } -> true | _ -> false) ->
                                return! resolveFormalArg ()
                            | _ -> return! refuse "Stack environment store operand has no supported witnessed value."
                        }
                    | None ->
                        match nodes.TryFind sourceId with
                        | Some { Kind = SemanticKind.PatternBinding _ } -> resolveFormalArg ()
                        | _ -> refuse "Stack environment store operand lacks a witnessed emission."
                let! rawType, cellAllocaOpOpt =
                    match slot.Holds, recalled, fieldType with
                    | CaptureSlotKind.CellView _, TMemRef elem, TMemRefStatic(1, payload) when elem = payload ->
                        result {
                            do! require isCreate "Stack environment cell write cannot override a dynamic view with a local allocation."
                            let! cellTarget = chaseNodeTarget None sourceId 16
                            match nodes.TryFind cellTarget with
                            | Some { Kind = SemanticKind.Binding(_, true, _, _) } when cellTarget = slot.Source && rawSSA = Names.value cellTarget 0 -> ()
                            | _ -> do! refuse "Stack environment cell capture lacks its mutable binding origin."
                            let! cellAllocaCandidates =
                                bodyFlat |> chooseList (function
                                    | MLIROp.MemRefOp(MemRefOp.Alloca(res, ty, alignOpt)) as op when res = rawSSA && ty = fieldType ->
                                        result {
                                            do! iterOption (fun align -> require (align > 0) "Stack environment cell allocation has invalid alignment.") alignOpt
                                            return Some op
                                        }
                                    | _ -> Ok None)
                            let! cellAllocaOp = cellAllocaCandidates |> only "Stack environment cell allocation is missing or duplicated."
                            do! exactSingle cellAllocaOp "Stack environment cell allocation is duplicated across functions."
                            return fieldType, Some cellAllocaOp
                        }
                    | CaptureSlotKind.CellView _, TMemRefStatic(1, elem), TMemRefStatic(1, payload) when isCreate && elem = payload ->
                        result {
                            let! cellTarget = chaseNodeTarget None sourceId 16
                            let! borrowOp =
                                match nodes.TryFind cellTarget with
                                | Some ({ Kind = SemanticKind.EnvironmentBorrow(parentEnv, parentSlotId) } as borrowNode)
                                    when borrowNode.IsReachable && rawSSA = Names.value cellTarget 0 ->
                                    result {
                                        let! parentOwner = graph.Codata.EnvironmentOrigins.TryFind parentEnv |> need "Stack environment borrowed cell capture lacks its parent origin."
                                        let! parentLayout = validateLayout parentOwner
                                        let! parentSlot = parentLayout.Slots |> List.tryFind (fun s -> s.Source = parentSlotId) |> need "Stack environment borrowed cell capture names an absent parent slot."
                                        do! require (parentSlot.Source = slot.Source) "Stack environment borrowed cell capture disagrees with its parent slot."
                                        let borrowS = Names.value cellTarget
                                        match parentSlot.Holds with
                                        | CaptureSlotKind.CellView _ ->
                                            let viewType = TMemRefStatic(1, fieldType)
                                            let op = MLIROp.MemRefOp(MemRefOp.LoadAligned(rawSSA, borrowS 3, [borrowS 4], fieldType, viewType, 1))
                                            return! bodyFlat |> List.filter ((=) op) |> only "Stack environment borrowed cell capture load is missing or duplicated in constructor."
                                        | CaptureSlotKind.Scalar _ ->
                                            let parentEnvType = TMemRefStatic(parentLayout.Bytes, TInt(IntWidth 8))
                                            return!
                                                bodyFlat |> List.choose (function
                                                    | MLIROp.MemRefOp(MemRefOp.View(res, _, off, envTy, destTy)) as op
                                                        when res = rawSSA && off = borrowS 1 && envTy = parentEnvType && destTy = fieldType -> Some op
                                                    | _ -> None)
                                                |> only "Stack environment borrowed cell capture view is missing or duplicated in constructor."
                                        | _ -> return! refuse "Stack environment borrowed cell capture disagrees with its parent slot."
                                    }
                                | _ -> refuse "Stack environment cell capture lacks its mutable binding or borrowed cell origin."
                            return recalled, Some borrowOp
                        }
                    | _ -> Ok (recalled, None)
                let! adaptedMeet =
                    match Alex.Traversal.TransferTypes.meetFor graph consumerId sourceId with
                    | Some found -> Ok (Some found)
                    | None ->
                        result {
                            let! lastId = lastValueNode sourceId 32
                            return Alex.Traversal.TransferTypes.meetFor graph consumerId lastId
                        }
                match adaptedMeet with
                | None -> return rawSSA, rawType, None, cellAllocaOpOpt
                | Some(meet, adaptedSSA) ->
                    let! adaptOp, adaptedType =
                        match rawType, meet.Adapt with
                        | TInt(IntWidth from), MeetKind.ExtendUnsigned when from = meet.From ->
                            Ok (MLIROp.ArithOp(ArithOp.ExtUI(adaptedSSA, rawSSA, TInt(IntWidth meet.From), TInt(IntWidth meet.To))), TInt(IntWidth meet.To))
                        | TInt(IntWidth from), MeetKind.ExtendSigned when from = meet.From ->
                            Ok (MLIROp.ArithOp(ArithOp.ExtSI(adaptedSSA, rawSSA, TInt(IntWidth meet.From), TInt(IntWidth meet.To))), TInt(IntWidth meet.To))
                        | TInt(IntWidth from), MeetKind.Truncate when from = meet.From ->
                            Ok (MLIROp.ArithOp(ArithOp.TruncI(adaptedSSA, rawSSA, TInt(IntWidth meet.From), TInt(IntWidth meet.To))), TInt(IntWidth meet.To))
                        | _, MeetKind.ExtendFloat ->
                            result {
                                let! fromTy = floatType meet.From
                                if rawType = fromTy then
                                    let! toTy = floatType meet.To
                                    return MLIROp.ArithOp(ArithOp.ExtF(adaptedSSA, rawSSA, fromTy, toTy)), toTy
                                else
                                    return! refuse "Stack environment store adaptation disagrees with its settled operand carrier."
                            }
                        | _, MeetKind.TruncateFloat ->
                            result {
                                let! fromTy = floatType meet.From
                                if rawType = fromTy then
                                    let! toTy = floatType meet.To
                                    return MLIROp.ArithOp(ArithOp.TruncF(adaptedSSA, rawSSA, fromTy, toTy)), toTy
                                else
                                    return! refuse "Stack environment store adaptation disagrees with its settled operand carrier."
                            }
                        | _ -> refuse "Stack environment store adaptation disagrees with its settled operand carrier."
                    let! _ = bodyFlat |> List.filter ((=) adaptOp) |> only "Stack environment store adaptation is missing or duplicated."
                    do! exactSingle adaptOp "Stack environment store adaptation is duplicated across functions."
                    return adaptedSSA, adaptedType, Some adaptOp, cellAllocaOpOpt
            }
        let resolveExpectedStore body bodyFlat castTargetSSA adaptedSSA storedType fieldType adaptOpOpt cellAllocaOpOpt allowCast =
            result {
                let! castMemOpt =
                    match storedType, fieldType with
                    | TMemRefStatic(_, element), TMemRef expectedElement when allowCast && element = expectedElement ->
                        result {
                            let castMem = MemRefOp.Cast(castTargetSSA, adaptedSSA, storedType, fieldType)
                            let castOp = MLIROp.MemRefOp castMem
                            let! _ = bodyFlat |> List.filter ((=) castOp) |> only "Stack environment field store cast is missing or duplicated."
                            do! exactSingle castOp "Stack environment field store cast is duplicated across functions."
                            return Some castMem
                        }
                    | _ when storedType = fieldType -> Ok None
                    | _ -> refuse "Stack environment field store operand lacks its settled carrier."
                let expectedStoredSSA =
                    match castMemOpt with
                    | Some _ -> castTargetSSA
                    | None -> adaptedSSA
                let verifyDominance storeOp =
                    result {
                        do! cellAllocaOpOpt |> iterOption (fun cellAllocaOp ->
                            require (dominatesInSeq body cellAllocaOp storeOp) "Stack environment cell allocation must precede its constructor store.")
                        match adaptOpOpt, castMemOpt with
                        | Some adaptOp, Some castMem ->
                            let castOp = MLIROp.MemRefOp castMem
                            do! require (dominatesInSeq body adaptOp castOp) "Stack environment store adaptation must precede its cast."
                            do! require (dominatesInSeq body castOp storeOp) "Stack environment field cast must precede its store."
                        | Some adaptOp, None ->
                            do! require (dominatesInSeq body adaptOp storeOp) "Stack environment store adaptation must precede its store."
                        | None, Some castMem ->
                            do! require (dominatesInSeq body (MLIROp.MemRefOp castMem) storeOp) "Stack environment field cast must precede its store."
                        | None, None -> ()
                        castMemOpt |> Option.iter expectedMemory.Add
                    }
                return expectedStoredSSA, verifyDominance
            }
        for nodeId, owner in allocations do
            let! layout = validateLayout owner
            do! require (graph.Codata.Escapes.TryFind nodeId = Some EscapeKind.StackScoped)
                    "Stack environment allocation requires stack residence."
            let envType = TMemRefStatic(layout.Bytes, TInt(IntWidth 8))
            let alloca = MemRefOp.Alloca(Names.value nodeId 0, envType, Some layout.Alignment)
            let allocaOp = MLIROp.MemRefOp alloca
            do! exactSingle allocaOp "Stack environment allocation is missing or duplicated."
            let! _ = ownerOf allocaOp "Stack environment allocation lacks a unique owning definition."
            expectedMemory.Add alloca
        let constructorStores = System.Collections.Generic.Dictionary<NodeId * NodeId * SSA * NodeId, MLIROp list>()
        for nodeId, owner, initializers in creations do
            let! layout = validateLayout owner
            let envType = TMemRefStatic(layout.Bytes, TInt(IntWidth 8))
            let supplied = initializers |> List.map fst
            let expected = layout.Slots |> List.map _.Source
            do! require (Set.ofList supplied = Set.ofList expected && supplied.Length = expected.Length && (Set.ofList expected).Count = expected.Length)
                    "Stack environment constructor does not initialize its exact settled slot set."
            let destination = graph.Codata.EnvironmentDestinations.TryFind nodeId
            let! selfAlloca =
                match destination with
                | Some _ -> Ok None
                | None ->
                    result {
                        do! require (graph.Codata.Escapes.TryFind nodeId = Some EscapeKind.StackScoped)
                                "Stack environment inline constructor requires stack residence."
                        let alloca = MemRefOp.Alloca(Names.value nodeId 0, envType, Some layout.Alignment)
                        let allocaOp = MLIROp.MemRefOp alloca
                        do! exactSingle allocaOp "Stack environment constructor allocation is missing or duplicated."
                        expectedMemory.Add alloca
                        return Some(Names.value nodeId 0, allocaOp)
                    }
            if not initializers.IsEmpty then
                let firstSlotId = fst initializers.Head
                let! firstSlot = layout.Slots |> List.tryFind (fun s -> s.Source = firstSlotId) |> need "Stack environment constructor names an absent slot."
                let! firstOffset, _ = slotPlacement layout firstSlot
                let firstAnchor = MLIROp.ArithOp(ArithOp.ConstI(Names.continuationValue nodeId 1 0, bigint firstOffset, TIndex))
                do! exactSingle firstAnchor "Stack environment constructor offset constant is missing or duplicated."
                let! _, ownerFuncId, parameters, _, body = ownerOf firstAnchor "Stack environment constructor lacks a unique owning definition."
                let bodyFlat = body |> List.collect (Catalog.flatten >> Seq.toList)
                let! frameSSA, precedingAlloca =
                    match selfAlloca, destination with
                    | Some(ssa, op), None ->
                        result {
                            do! require (body |> List.exists (containsOperation op)) "Stack environment constructor allocation escapes its definition."
                            return ssa, Some op
                        }
                    | None, Some dest -> resolveFrameSSA layout ownerFuncId parameters body dest envType 16
                    | _ -> refuse "Stack environment constructor residence mismatch."
                let! _ =
                    initializers |> mapListIndexed (fun ordinal (slotId, sourceId) ->
                        result {
                            let! slot = layout.Slots |> List.tryFind (fun s -> s.Source = slotId) |> need "Stack environment constructor names an absent slot."
                            let! offset, fieldType = slotPlacement layout slot
                            let viewType = TMemRefStatic(1, fieldType)
                            let s = Names.continuationValue nodeId (ordinal + 1)
                            let offsetOp = MLIROp.ArithOp(ArithOp.ConstI(s 0, bigint offset, TIndex))
                            let viewMem = MemRefOp.View(s 1, frameSSA, s 0, envType, viewType)
                            let viewOp = MLIROp.MemRefOp viewMem
                            let zeroOp = MLIROp.ArithOp(ArithOp.ConstI(s 2, 0I, TIndex))
                            do! exactSingle offsetOp "Stack environment constructor field offset constant is missing or duplicated."
                            do! exactSingle viewOp "Stack environment constructor field view is missing or duplicated."
                            do! exactSingle zeroOp "Stack environment constructor field zero constant is missing or duplicated."
                            do! require (dominatesInSeq body offsetOp viewOp) "Stack environment constructor field offset must precede its view."
                            do! precedingAlloca |> iterOption (fun allocOp ->
                                require (dominatesInSeq body allocOp viewOp) "Stack environment constructor field view must follow its allocation.")
                            let! adaptedSSA, storedType, adaptOpOpt, cellAllocaOpOpt = resolveStoredSource ownerFuncId parameters body bodyFlat nodeId sourceId slot fieldType true
                            let! expectedStoredSSA, verifyStoreAncestors = resolveExpectedStore body bodyFlat (s 3) adaptedSSA storedType fieldType adaptOpOpt cellAllocaOpOpt true
                            let! storeMem =
                                bodyFlat |> List.choose (function
                                    | MLIROp.MemRefOp(MemRefOp.StoreAligned(stored, target, [zero], ty, vty, 1) as mem)
                                        when stored = expectedStoredSSA && target = s 1 && zero = s 2 && ty = fieldType && vty = viewType -> Some mem
                                    | _ -> None)
                                |> only "Stack environment constructor field store is missing or duplicated."
                            let storeOp = MLIROp.MemRefOp storeMem
                            do! exactSingle storeOp "Stack environment constructor field store is duplicated across functions."
                            do! require (dominatesInSeq body viewOp storeOp && dominatesInSeq body zeroOp storeOp)
                                    "Stack environment constructor field store must follow its view and zero index."
                            do! verifyStoreAncestors storeOp
                            let key = owner, ownerFuncId, frameSSA, slotId
                            let existingStores = match constructorStores.TryGetValue key with true, xs -> xs | false, _ -> []
                            constructorStores[key] <- storeOp :: existingStores
                            expectedMemory.Add viewMem
                            expectedMemory.Add storeMem
                        })
                ()
            else
                match selfAlloca, destination with
                | Some(_, op), None ->
                    let! _ = ownerOf op "Stack environment empty constructor allocation lacks a unique owning definition."
                    ()
                | None, Some dest ->
                    do! require (graph.Codata.EnvironmentOrigins.TryFind dest = Some layout.Owner)
                            "Stack environment constructor destination lacks its settled layout identity."
                    let! destRoot = chaseFrameTarget layout dest 16
                    let formalOwners =
                        definitions |> List.filter (fun (_, funcId, _, _, _) ->
                            match publication.Callable.Arguments.TryFind funcId with
                            | Some argMap -> argMap.ContainsKey destRoot
                            | None -> false)
                    match formalOwners with
                    | [(_, ownerFuncId, parameters, _, body)] ->
                        let! _ = resolveFrameSSA layout ownerFuncId parameters body dest envType 16
                        ()
                    | [] ->
                        match nodes.TryFind destRoot with
                        | Some { Kind = SemanticKind.EnvironmentAllocate allocOwner } when allocOwner = layout.Owner ->
                            let allocaOp = MLIROp.MemRefOp(MemRefOp.Alloca(Names.value destRoot 0, envType, Some layout.Alignment))
                            do! exactSingle allocaOp "Stack environment destination allocation is missing or duplicated."
                            let! _, ownerFuncId, parameters, _, body = ownerOf allocaOp "Stack environment destination allocation lacks a unique owning definition."
                            let! _ = resolveFrameSSA layout ownerFuncId parameters body dest envType 16
                            ()
                        | _ -> do! refuse "Stack environment constructor destination lacks a source-settled frame or formal."
                    | _ -> do! refuse "Stack environment destination formal has duplicate owning definitions."
                | _ -> do! refuse "Stack environment constructor residence mismatch."
        for nodeId, env, slotId, isBorrow, writeValueOpt in accesses do
            let! owner = origin env |> need "Stack environment access lacks its origin owner."
            let! layout = validateLayout owner
            let! slot = layout.Slots |> List.tryFind (fun s -> s.Source = slotId) |> need "Stack environment access names an absent slot."
            let! offset, fieldType = slotPlacement layout slot
            let envType = TMemRefStatic(layout.Bytes, TInt(IntWidth 8))
            let viewType = TMemRefStatic(1, fieldType)
            let s = Names.value nodeId
            let isScalarBorrow = isBorrow && (match slot.Holds with CaptureSlotKind.Scalar _ -> true | _ -> false)
            let offsetConstSSA = if isScalarBorrow then s 1 else s 2
            let offsetOp = MLIROp.ArithOp(ArithOp.ConstI(offsetConstSSA, bigint offset, TIndex))
            do! exactSingle offsetOp "Stack environment access offset constant is missing or duplicated."
            let! _, ownerFuncId, parameters, _, body = ownerOf offsetOp "Stack environment access lacks a unique owning definition."
            let bodyFlat = body |> List.collect (Catalog.flatten >> Seq.toList)
            let! frameSSA, precedingAlloca = resolveFrameSSA layout ownerFuncId parameters body env envType 16
            let checkAfterConstructor accessOp =
                match constructorStores.TryGetValue((owner, ownerFuncId, frameSSA, slotId)) with
                | true, ctorStores ->
                    ctorStores |> iterList (fun ctorStoreOp ->
                        require (dominatesInSeq body ctorStoreOp accessOp)
                            "Stack environment access precedes or is unreachable from its constructor store.")
                | false, _ -> Ok ()
            let checkView resultSSA destTy =
                result {
                    let viewMem = MemRefOp.View(resultSSA, frameSSA, offsetConstSSA, envType, destTy)
                    let viewOp = MLIROp.MemRefOp viewMem
                    do! exactSingle viewOp "Stack environment access field view is missing or duplicated."
                    do! require (dominatesInSeq body offsetOp viewOp) "Stack environment access offset constant must precede its view."
                    do! precedingAlloca |> iterOption (fun allocOp ->
                        require (dominatesInSeq body allocOp viewOp) "Stack environment access view must follow its allocation.")
                    expectedMemory.Add viewMem
                    return viewOp
                }
            let checkZero zeroSSA =
                result {
                    let zeroOp = MLIROp.ArithOp(ArithOp.ConstI(zeroSSA, 0I, TIndex))
                    do! exactSingle zeroOp "Stack environment access zero index is missing or duplicated."
                    return zeroOp
                }
            match isBorrow, writeValueOpt, slot.Holds with
            | false, None, CaptureSlotKind.InlineValue _ ->
                let! viewOp = checkView (s 0) fieldType
                do! checkAfterConstructor viewOp
            | false, None, CaptureSlotKind.CellView _ ->
                let! payloadType = match fieldType with TMemRefStatic(1, payload) -> Ok payload | _ -> refuse "CellView must wrap a single-element descriptor."
                let! viewOp = checkView (s 3) viewType
                let! z4 = checkZero (s 4)
                let loadDescMem = MemRefOp.LoadAligned(s 1, s 3, [s 4], fieldType, viewType, 1)
                let loadDescOp = MLIROp.MemRefOp loadDescMem
                do! exactSingle loadDescOp "Stack environment cell descriptor load is missing or duplicated."
                do! require (dominatesInSeq body viewOp loadDescOp && dominatesInSeq body z4 loadDescOp)
                        "Stack environment cell descriptor load must follow its view and zero index."
                let! z5 = checkZero (s 5)
                let loadValMem = MemRefOp.Load(s 0, s 1, [s 5], payloadType, fieldType)
                let loadValOp = MLIROp.MemRefOp loadValMem
                do! exactSingle loadValOp "Stack environment cell value load is missing or duplicated."
                do! require (dominatesInSeq body loadDescOp loadValOp && dominatesInSeq body z5 loadValOp)
                        "Stack environment cell value load must follow its descriptor load and zero index."
                do! checkAfterConstructor loadDescOp
                do! checkAfterConstructor loadValOp
                expectedMemory.Add loadDescMem
                expectedMemory.Add loadValMem
            | false, None, _ ->
                let! viewOp = checkView (s 3) viewType
                let! z4 = checkZero (s 4)
                let loadMem = MemRefOp.LoadAligned(s 0, s 3, [s 4], fieldType, viewType, 1)
                let loadOp = MLIROp.MemRefOp loadMem
                do! exactSingle loadOp "Stack environment field load is missing or duplicated."
                do! require (dominatesInSeq body viewOp loadOp && dominatesInSeq body z4 loadOp)
                        "Stack environment field load must follow its view and zero index."
                do! checkAfterConstructor loadOp
                expectedMemory.Add loadMem
            | true, None, CaptureSlotKind.CellView _ ->
                let! viewOp = checkView (s 3) viewType
                let! z4 = checkZero (s 4)
                let loadMem = MemRefOp.LoadAligned(s 0, s 3, [s 4], fieldType, viewType, 1)
                let loadOp = MLIROp.MemRefOp loadMem
                do! exactSingle loadOp "Stack environment cell borrow load is missing or duplicated."
                do! require (dominatesInSeq body viewOp loadOp && dominatesInSeq body z4 loadOp)
                        "Stack environment cell borrow load must follow its view and zero index."
                do! checkAfterConstructor loadOp
                expectedMemory.Add loadMem
            | true, None, CaptureSlotKind.Scalar _ ->
                let! viewOp = checkView (s 0) viewType
                do! checkAfterConstructor viewOp
            | true, None, _ ->
                do! refuse "Stack environment borrow requires a scalar or cell slot."
            | false, Some valueId, CaptureSlotKind.CellView _ ->
                let! payloadType = match fieldType with TMemRefStatic(1, payload) -> Ok payload | _ -> refuse "CellView must wrap a single-element descriptor."
                let! viewOp = checkView (s 3) viewType
                let! z4 = checkZero (s 4)
                let loadDescMem = MemRefOp.LoadAligned(s 1, s 3, [s 4], fieldType, viewType, 1)
                let loadDescOp = MLIROp.MemRefOp loadDescMem
                do! exactSingle loadDescOp "Stack environment cell write descriptor load is missing or duplicated."
                do! require (dominatesInSeq body viewOp loadDescOp && dominatesInSeq body z4 loadDescOp)
                        "Stack environment cell write descriptor load must follow its view and zero index."
                let! z5 = checkZero (s 5)
                let! adaptedSSA, storedType, adaptOpOpt, _ = resolveStoredSource ownerFuncId parameters body bodyFlat nodeId valueId slot fieldType false
                do! require (storedType = payloadType) "Stack environment cell write operand lacks its settled payload carrier."
                let! storeValMem =
                    bodyFlat |> List.choose (function
                        | MLIROp.MemRefOp(MemRefOp.Store(stored, target, [zero], ty, vty) as mem)
                            when stored = adaptedSSA && target = s 1 && zero = s 5 && ty = payloadType && vty = fieldType -> Some mem
                        | _ -> None)
                    |> only "Stack environment cell value store is missing or duplicated."
                let storeValOp = MLIROp.MemRefOp storeValMem
                do! exactSingle storeValOp "Stack environment cell value store is duplicated across functions."
                do! require (dominatesInSeq body loadDescOp storeValOp && dominatesInSeq body z5 storeValOp)
                        "Stack environment cell value store must follow its descriptor load and zero index."
                do! adaptOpOpt |> iterOption (fun adaptOp ->
                    require (dominatesInSeq body adaptOp storeValOp) "Stack environment cell write adaptation must precede its store.")
                do! checkAfterConstructor loadDescOp
                do! checkAfterConstructor storeValOp
                expectedMemory.Add loadDescMem
                expectedMemory.Add storeValMem
            | false, Some valueId, _ ->
                do! require (match slot.Holds with CaptureSlotKind.InlineValue _ -> false | _ -> true)
                        "Stack environment aggregate field write is not directly supported."
                let! viewOp = checkView (s 3) viewType
                let! z4 = checkZero (s 4)
                let! adaptedSSA, storedType, adaptOpOpt, cellAllocaOpOpt = resolveStoredSource ownerFuncId parameters body bodyFlat nodeId valueId slot fieldType false
                let allowCast = match slot.Holds with CaptureSlotKind.ValueView _ -> true | _ -> false
                let! expectedStoredSSA, verifyStoreAncestors = resolveExpectedStore body bodyFlat (s 6) adaptedSSA storedType fieldType adaptOpOpt cellAllocaOpOpt allowCast
                let! storeMem =
                    bodyFlat |> List.choose (function
                        | MLIROp.MemRefOp(MemRefOp.StoreAligned(stored, target, [zero], ty, vty, 1) as mem)
                            when stored = expectedStoredSSA && target = s 3 && zero = s 4 && ty = fieldType && vty = viewType -> Some mem
                        | _ -> None)
                    |> only "Stack environment field store is missing or duplicated."
                let storeOp = MLIROp.MemRefOp storeMem
                do! exactSingle storeOp "Stack environment field store is duplicated across functions."
                do! require (dominatesInSeq body viewOp storeOp && dominatesInSeq body z4 storeOp)
                        "Stack environment field store must follow its view and zero index."
                do! verifyStoreAncestors storeOp
                do! checkAfterConstructor storeOp
                expectedMemory.Add storeMem
            | true, Some _, _ -> do! refuse "Invalid combined borrow/write operation."
        let claims = proofClaims |> Seq.map (fun claim -> claim.Id, claim) |> Map.ofSeq
        do! require (claims.Count = proofClaims.Count) "Stack environment proof anchors are duplicated."
        return Some { Layouts = verifiedLayouts.Values |> Seq.toList; Memory = List.ofSeq expectedMemory; Claims = claims }
    }

type LoweredCall = { Site: int; Function: string; Instruction: int; Callee: string; Allocation: string; Scalar: bigint }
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
let verifyBitcode path (plan: Plan) : Result<LoweredEvidence, RealizationError> =
    result {
        let! image = EnvironmentLLVM.observe path
        let fn name = image.Functions |> List.filter (fun fn -> fn.Symbol = name) |> only ("Lowered function is missing or duplicated: " + name)
        let! factory = fn plan.Factory
        let! implementation = fn plan.Implementation
        let! startup = fn plan.Startup
        do! require (factory.ParameterCount = 6 && implementation.ParameterCount = 6 && factory.Blocks = 1 && startup.Blocks = 1)
                "Lowered factory/implementation ABI or finite startup control shape changed."
        let accesses (functionValue: EnvironmentLLVM.Function) = functionValue.Instructions |> List.filter (fun instruction -> instruction.Opcode = 27 || instruction.Opcode = 28)
        let! store = accesses factory |> only "Lowered factory must retain exactly one initialization store."
        do! require (store.Opcode = 28 && store.Bits = plan.ScalarBits && store.Alignment = 1 &&
                     store.Operands = [EnvironmentLLVM.Parameter plan.FactoryScalar; EnvironmentLLVM.Parameter plan.FactoryPointer])
                "Lowered initialization store changed its value, pointer, width or alignment."
        let loads = accesses implementation
        do! require (loads.Length = (plan.Memory |> List.filter (function MemRefOp.LoadAligned _ -> true | _ -> false)).Length)
                "Lowered implementation omitted or duplicated a field read."
        for load in loads do
            do! require (load.Opcode = 27 && load.Bits = plan.ScalarBits && load.Alignment = 1 &&
                         load.Operands = [EnvironmentLLVM.Parameter plan.ImplementationPointer])
                    "Lowered field read changed its pointer, width or alignment."
        let! returned = factory.Instructions |> List.filter (fun instruction -> instruction.Opcode = 1) |> only "Lowered factory has no unique direct return."
        let! result = returned.Operands |> only "Lowered factory return lost its pair."
        do! require (store.Index < returned.Index && EnvironmentLLVM.field [0] result = Some(EnvironmentLLVM.Global plan.Implementation))
                "Lowered factory returns before initialization or changed its code identity."
        for ordinal in 0 .. 4 do
            do! require (EnvironmentLLVM.field [1; ordinal] result = Some(EnvironmentLLVM.Parameter ordinal) ||
                         (ordinal >= 3 && EnvironmentLLVM.field [1; ordinal; 0] result = Some(EnvironmentLLVM.Parameter ordinal)))
                    "Lowered factory replaced a component of its actual environment descriptor."
        let observedCalls = ResizeArray<LoweredCall>()
        let allowedCallLocations = ResizeArray<string * int>()
        for functionName, expectedCalls in plan.Calls |> List.groupBy _.Function do
            let expectedCalls = expectedCalls |> List.sortBy _.Position
            let! fnVal = fn functionName
            let body = fnVal.Instructions
            let calls = body |> List.filter (fun instruction ->
                instruction.Opcode = 45 && (instruction.Callee = Some plan.Factory || instruction.Callee = Some plan.Implementation))
            do! require (calls.Length = expectedCalls.Length) "Lowered invocation inventory differs from the source-linked calls."
            for expected, actual in List.zip expectedCalls calls do
                let operands = [EnvironmentLLVM.Address 3735928559L; EnvironmentLLVM.Global expected.Object
                                EnvironmentLLVM.Integer(64, 0L); EnvironmentLLVM.Integer(64, int64 expected.Extent)
                                EnvironmentLLVM.Integer(64, 1L)]
                do! require (actual.Callee = Some expected.Callee && actual.Operands.Length = operands.Length + 1 &&
                             List.take operands.Length actual.Operands = operands &&
                             integerMatches expected.Bits expected.Scalar (List.last actual.Operands))
                        "Lowered invocation changed its allocation, descriptor component or scalar actual."
                observedCalls.Add { Site = NodeId.value expected.Site; Function = functionName; Instruction = actual.Index
                                    Callee = expected.Callee; Allocation = expected.Object; Scalar = expected.Scalar }
                allowedCallLocations.Add(functionName, actual.Index)
        let! entry = startup.Instructions |> List.filter (fun instruction -> instruction.Opcode = 45 && instruction.Callee = Some plan.Entry) |> only "Lowered startup has no unique source-entry call."
        do! require (entry.Operands.IsEmpty && (observedCalls |> Seq.filter (fun call -> call.Function = plan.Startup) |> Seq.forall (fun call -> call.Instruction < entry.Index)))
                "Lowered source entry occurs before program initialization completes."
        let globalNames = plan.Objects |> List.map _.Symbol |> Set.ofList
        do! require (image.GlobalReferences |> List.forall (fun name -> not (globalNames.Contains name)))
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
                do! require (operands |> List.forall (fun operand -> not (contains (function
                    | EnvironmentLLVM.Computed index -> descriptorResults.Contains(functionValue.Symbol, index)
                    | _ -> false) operand)))
                        "Factory descriptor result has a consumer outside the exact published-global invocation inventory."
                let hasGlobal = operands |> List.exists (contains (function EnvironmentLLVM.Global name -> globalNames.Contains name | _ -> false))
                if hasGlobal then
                    do! require (instruction.Opcode = 45 && allowedCallLocations.Contains(functionValue.Symbol, instruction.Index))
                            "A lowered program-environment address escaped its closed invocation inventory."
                let hasFormal = operands |> List.exists (contains ((=) (EnvironmentLLVM.Parameter 1)))
                if hasFormal && functionValue.Symbol = plan.Factory then
                    do! require (instruction.Index = store.Index || instruction.Index = returned.Index || instruction.Opcode = 54)
                            "Factory environment pointer escapes initialization/return; no-release residence cannot be established."
                if hasFormal && functionValue.Symbol = plan.Implementation then
                    do! require (loads |> List.exists (fun load -> load.Index = instruction.Index))
                            "Implementation environment pointer escapes its exact scalar reads."
                if instruction.Opcode = 45 && (instruction.Callee = Some plan.Factory || instruction.Callee = Some plan.Implementation) then
                    do! require (allowedCallLocations.Contains(functionValue.Symbol, instruction.Index)) "A foreign caller acquired an owned environment."
        return
            { BitcodeSha256 = image.Sha256; DataLayout = image.DataLayout; Calls = observedCalls.ToArray()
              FactoryStore = store.Index; FactoryReturn = returned.Index; ImplementationReads = loads |> List.map _.Index |> List.toArray
              StartupEntry = entry.Index; NoRelease = true }
    }
    |> Result.mapError (fun reason -> "Environment lowered correspondence: " + reason)

/// One bounded snapshot's source objects, never ELF addresses for stack data.
type SnapshotSourceObject =
    {
        Site: NodeId
        Symbol: string
        Bytes: byte list
        Alignment: int
    }

/// The checked conversion's published memory rows close the selected finite
/// lifetime, including a returned result only when its caller is accounted for.
type CheckedTextPlan = private {
    Source: SnapshotSourceObject option
    SourceCopy: MemoryArrayCopyWitness option
    SourceValue: Val
    Owner: NodeId
    Validator: NodeId
    Snapshot: NodeId
    Retirement: NodeId
    Success: NodeId
    Failure: NodeId
    Function: string
    Returned: (MemoryCheckedResultLifetime * string * int64) option
    Count: int64 option
    CountCarrier: ScalarCarrier
    CountValue: Val
    OutcomeBytes: int
    OutcomeAlignment: int
    CounterBits: int
    SomeConstant: int64 option
    NoneConstant: int64
    ResultBits: int
    ScalarResult: Val
    Memory: MemRefOp list
    EmptyBuffers: MLIROp list
    Globals: MLIROp list
    Sites: Set<NodeId>
    Claims: Map<string, ObligationInfo>
}

let checkedTextSources plan =
    plan.Source |> Option.filter(fun source -> not (plan.Count=Some 0L && source.Bytes.IsEmpty)) |> Option.toList
let checkedTextMemory plan = plan.Memory
let checkedTextEmptyBuffers plan = plan.EmptyBuffers
let checkedTextGlobals plan = plan.Globals
let checkedTextSites plan = plan.Sites
let checkedTextClaims plan = plan.Claims
let checkedTextReturned plan = plan.Returned.IsSome
let checkedTextEmpty plan = not plan.EmptyBuffers.IsEmpty

let prepareCheckedText (input: BackEndInput) : Result<CheckedTextPlan option, RealizationError> =
    result {
        let! catalog = input.Catalog |> need "Checked text has no current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let memory, numeric = graph.Emission.Memory, graph.Emission.Numeric
        let validators =
            memory.Operations.Values
            |> Seq.choose (function
                | MemoryWitnessOperation.Utf8Validation row -> Some row
                | _ -> None)
            |> Seq.toList
        if validators.IsEmpty then
            return None
        else
        let! validation = validators |> only "Checked text requires one exact source validator."
        let construction = validation.Construction
        let! copy = memory.ArrayCopies.TryFind construction.Snapshot |> need "Checked text lacks its exact source snapshot copy."
        let! allocation,empty =
            result {
                match validation.Storage with
                | MemoryCheckedSnapshotStorage.Allocated allocation ->
                    do! require (memory.Operations.TryFind allocation.Site=Some(MemoryWitnessOperation.ArrayAllocation allocation))
                            "Checked text lacks its exact source snapshot allocation."
                    return Some allocation,None
                | MemoryCheckedSnapshotStorage.Empty empty ->
                    do! require (memory.Operations.TryFind empty.Site=Some(MemoryWitnessOperation.EmptySnapshot empty) &&
                                 empty.Snapshot=construction.Snapshot && empty.Owner=construction.Owner && empty.Count=copy.CountOperand.Reference &&
                                 numeric.SourceTypes.TryFind empty.Site=Some empty.SourceType)
                            "Checked text lacks its exact source empty snapshot."
                    return None,Some empty
            }
        let! storageSite =
            match allocation,empty with
            | Some row,_ -> Ok row.Site
            | _,Some row -> Ok row.Site
            | _ -> Error "Checked text storage is absent."
        let! view =
            match memory.Operations.TryFind construction.Text with
            | Some(MemoryWitnessOperation.StringView row) -> Ok row
            | _ -> Error "Checked text lacks its exact checked source view."
        let! retirement =
            match memory.Operations.TryFind construction.Retirement with
            | Some(MemoryWitnessOperation.SnapshotRetirement row) -> Ok row
            | _ -> Error "Checked text lacks its exact source snapshot retirement."
        do! require
                (validation.Site=construction.Validation && validation.Copy=copy &&
                 copy.Site=construction.Snapshot && copy.Source=construction.Input && copy.Count=construction.Length &&
                 copy.Allocation=Some storageSite && retirement.Construction=construction && retirement.Storage=validation.Storage &&
                 view.Owner=construction.Owner && view.Checked=Some construction && view.Snapshot=copy.Site &&
                 view.Direction=MemoryStringViewDirection.FromBytes && construction.Validator="RFC3629-v1")
                "Checked text changed its exact source copy, validator, view or retirement incidence."
        let alias site = graph.Emission.Callable.AliasTargets.TryFind site |> need "Checked text lacks its published alias endpoint."
        let point = function
            | ValueRange.Bounded(lower,upper) when lower=upper -> Ok lower
            | _ -> Error "Checked text requires a settled singleton byte count."
        let! minimumCount,maximumCount =
            match copy.CountCarrier.Range with
            | ValueRange.Bounded(lower,upper) when lower>=0I && lower<=upper && upper<=255I -> Ok(lower,upper)
            | _ -> Error "Checked text requires a bounded byte count within its selected cursor profile."
        let count = if minimumCount=maximumCount then Some minimumCount else None
        let! storageCountMatches =
            result {
                match allocation,empty with
                | Some allocation,_ ->
                    let! allocCountAlias = alias allocation.Count
                    let! copyCountAlias = alias copy.Count
                    return allocation.CountCarrier.Range=copy.CountCarrier.Range && allocation.MinimumCount=minimumCount && allocation.MaximumCount=maximumCount && allocCountAlias=copyCountAlias
                | _,Some empty ->
                    let! emptyCountAlias = alias empty.Count
                    let! copyCountAlias = alias copy.Count
                    let! emptyCountPoint = point numeric.Values[empty.Count].Range
                    return count=Some 0I && emptyCountAlias=copyCountAlias && emptyCountPoint=0I
                | _ -> return false
            }
        let! copySourceOffsetPoint = point numeric.Values[copy.SourceOffset].Range
        let! copyDestOffsetPoint = point numeric.Values[copy.DestinationOffset].Range
        do! require
                (storageCountMatches && view.Extent=copy.CountCarrier &&
                 copySourceOffsetPoint=0I && copyDestOffsetPoint=0I)
                "Checked text changed its exact allocation/copy count or zero-based window."
        let! sourceSite = alias copy.Source
        let! literal,sourceCopy =
            result {
                match memory.Operations.TryFind sourceSite with
                | Some(MemoryWitnessOperation.ArrayLiteral row) -> return Some row,None
                | _ ->
                    let copiedSite =
                        match graph.Nodes.TryFind sourceSite with
                        | Some node ->
                            match node.Kind,node.Children with
                            | SemanticKind.EagerExpr copied,[child] when copied=child -> copied
                            | _ -> sourceSite
                        | None -> sourceSite
                    let! prefix = memory.ArrayCopies.TryFind copiedSite
                                  |> need "Checked text requires its current literal or exact copied-prefix source."
                    let! prefixAllocation =
                        match prefix.Allocation |> Option.bind memory.Operations.TryFind with
                        | Some(MemoryWitnessOperation.ArrayAllocation row) -> Ok row
                        | _ -> Error "Checked text copied prefix lacks its exact current allocation."
                    let! prefixSourceOffsetPoint = point numeric.Values[prefix.SourceOffset].Range
                    let! prefixDestOffsetPoint = point numeric.Values[prefix.DestinationOffset].Range
                    do! require
                            (prefix.Site=copiedSite && prefix.Site<>copy.Site &&
                             prefixAllocation.Construction.Owner=prefix.Site &&
                             prefixAllocation.Count=prefix.CountOperand.Reference &&
                             prefixAllocation.Construction.Count=prefix.CountOperand &&
                             prefixAllocation.CountCarrier.Range=copy.CountCarrier.Range &&
                             prefixAllocation.ElementBytes=1 && prefixAllocation.Alignment=1 &&
                             (match prefixAllocation.Element with SettledSlot.Integer(8,_) -> true | _ -> false) &&
                             prefixSourceOffsetPoint=0I &&
                             prefixDestOffsetPoint=0I && minimumCount>0I &&
                             (match memory.Operations.TryFind copy.Count with
                              | Some(MemoryWitnessOperation.ArrayExtent row) ->
                                  row.Site=copy.Count && row.Source=copy.Source && row.Result=copy.CountCarrier
                              | _ -> false))
                            "Checked text copied prefix changed its exact allocation, extent or byte window."
                    return None,Some prefix
            }
        let returned = construction.Returned
        let! allocationScope,outcomeResidence =
            match allocation,empty,returned with
            | Some allocation,_,None ->
                match allocation.Residence with
                | MemoryResidence.Stack(scope,_) -> Ok(scope,allocation.Residence)
                | _ -> Error "Checked text local snapshot lacks its source stack residence."
            | Some allocation,_,Some lifetime when
                allocation.Residence=MemoryResidence.Heap(lifetime.Application,lifetime.Space) && literal.IsSome && minimumCount>0I -> Ok(lifetime.Implementation,allocation.Residence)
            | _,Some _,Some lifetime when count=Some 0I -> Ok(lifetime.Implementation,MemoryResidence.Heap(lifetime.Application,lifetime.Space))
            | _ -> Error "Checked text snapshot lacks its source-authorized stack or exact returned heap residence."
        for prefix in Option.toList sourceCopy do
            let! prefixAllocation =
                match prefix.Allocation |> Option.bind memory.Operations.TryFind with
                | Some(MemoryWitnessOperation.ArrayAllocation row) -> Ok row
                | _ -> Error "Checked text copied prefix lost its exact current allocation."
            do! require (returned.IsNone && prefixAllocation.Residence=outcomeResidence)
                    "Checked text copied prefix lacks the same exact source stack residence."
        do! require
                ((match allocation with
                  | Some allocation -> allocation.ElementBytes=1 && allocation.Alignment=1 && (match allocation.Element with SettledSlot.Integer(8,_) -> true | _ -> false)
                  | None -> true)) "Checked text changed its exact snapshot octet layout."
        let! bytes =
            literal |> mapOption(fun literal ->
                result {
                    do! require
                            ((match literal.Residence with MemoryResidence.ImmutableProgram _ -> true | _ -> false) &&
                             count=Some(bigint literal.Length) && literal.Elements.Length=literal.Length &&
                             literal.ElementBytes=1 && literal.Alignment=1 &&
                             (match literal.Element with SettledSlot.Integer(8,_) -> true | _ -> false))
                            "Checked text changed its immutable source or exact octet layout."
                    let! initializers = literal.Initializers |> need "Checked text source lacks its complete initializers."
                    let! bytes =
                        initializers |> mapList(function
                            | NativeLiteral.Int(value,_) when value>=0L && value<=255L -> Ok(byte value)
                            | _ -> Error "Checked text source initializer is not an exact byte.")
                    do! require (bytes.Length=literal.Length) "Checked text source initializer extent changed."
                    return bytes
                })
        let constructed site =
            match memory.Operations.TryFind site with
            | Some(MemoryWitnessOperation.ConstructedValue row) when
                row.Site=site && row.Owner=construction.Owner && row.Residence=outcomeResidence &&
                numeric.SourceTypes.TryFind site=Some row.SourceType && row.Uses.Contains construction.Decision -> Ok row
            | _ -> Error "Checked text outcome lacks its exact source-authorized constructed-value residence and use closure."
        let! success = constructed construction.Success
        let! failure = constructed construction.Failure
        do! require (success.SourceType=failure.SourceType)
                "Checked text cases disagree on their exact source type."
        let! payloadOffset,total,alignment =
            match numeric.Layouts.TryFind success.SourceType with
            | Some(SettledLayout.Union([("None",None);("Some",Some(SettledSlot.Pointer 5))],Some offset,Some bytes,Some align)) -> Ok(offset,bytes,align)
            | _ -> Error "Checked text outcomes lack their exact native value-option layout."
        do! require (payloadOffset=8 && total=48 && alignment=8)
                "Checked text requires the selected five-word native descriptor layout."
        let definitions =
            catalog.Units |> List.collect _.Definitions |> List.choose(fun row ->
                match row.Operation with
                | MLIROp.FuncOp(FuncDef(name,parameters,_,body,_)) -> Some(name,row.Occurrence.Focus.Id,parameters,body)
                | _ -> None)
        let! functionName,owner,parameters,body =
            definitions |> List.filter(fun (_,_,_,body) ->
                body |> List.collect(Catalog.flatten >> Seq.toList) |> List.exists(function
                    | MLIROp.Utf8Validate(site,_,_) -> site=validation.Site
                    | _ -> false))
            |> only "Checked text lacks one exact owning definition."
        do! require (parameters.IsEmpty && owner=allocationScope) "Checked text source scope is not its closed owning activation."
        let! caller =
            returned |> mapOption(fun lifetime ->
                result {
                    let! definition =
                        definitions |> List.filter(fun (_,site,_,_) -> site=lifetime.Caller)
                        |> only "Checked text returned result lacks its exact caller definition."
                    let _,_,parameters,_ = definition
                    do! require parameters.IsEmpty "Checked text returned caller is not its closed owning activation."
                    return definition
                })
        let flat =
            (body :: (caller |> Option.map(fun (_,_,_,body) -> body) |> Option.toList))
            |> List.collect(List.collect(Catalog.flatten >> Seq.toList))
        let byteType = TInt(IntWidth 8)
        let dynamicType = TMemRef byteType
        let outcomeType = TMemRefStatic(total,byteType)
        // Opaque results belong to the successful current occurrence, not a name.
        let receipt site =
            result {
                let! row = catalog.Emissions |> List.filter(fun row -> row.Occurrence.Focus.Id=site)
                           |> only "Checked text requires one exact current witness occurrence receipt."
                do! require (Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence |> Result.isOk)
                        "Checked text witness occurrence receipt has a stale or different scope/path."
                let within scope = site=scope || row.Occurrence.Path |> List.exists(fun crumb -> crumb.Parent=scope)
                do! require (within owner || returned |> Option.exists(fun lifetime -> within lifetime.Caller))
                        "Checked text witness occurrence is outside its source-owned activation."
                return row
            }
        let assigned site =
            result {
                let! row = receipt site
                match row.Result with
                | Alex.Traversal.TransferTypes.TRValue value -> return value
                | _ -> return! Error "Checked text witness occurrence has no assigned value result."
            }
        let emitted site =
            result {
                let! row = receipt site
                // Child containers remain children.  Their memory belongs to their
                // own occurrence and is inspected through the exact branch below.
                return row.InlineOps @ row.TopLevelOps
            }
        for lifetime in Option.toList returned do
            let! appOps = emitted lifetime.Application
            let! actualAssigned = assigned lifetime.Actual
            let! call =
                appOps |> List.choose(function
                    | MLIROp.FuncOp(FuncCall([result],name,arguments)) as operation when
                        name=functionName && result=actualAssigned && arguments.IsEmpty -> Some(operation,result)
                    | _ -> None)
                |> only "Checked text returned result lost its exact closed helper call."
            do! require
                    ((flat |> List.filter(function MLIROp.FuncOp(FuncCall(_,name,_)) -> name=functionName | _ -> false))=[fst call])
                    "Checked text returned helper has an extra or missing typed application."
            do! require ((snd call).Type=outcomeType && lifetime.Body=construction.Owner &&
                         lifetime.SomeUse<>lifetime.NoneUse && lifetime.Caller<>owner)
                    "Checked text returned lifetime changed its helper, caller or scalar-use incidence."
        let memAt site choose reason =
            result {
                let! ops = emitted site
                return! ops |> List.choose(function MLIROp.MemRefOp row -> choose row | _ -> None) |> only reason
            }
        let constAt site value (number: int64) ty =
            result {
                let! ops = emitted site
                return ops |> List.exists(function
                    | MLIROp.ArithOp(ArithOp.ConstI(result,actual,actualType)) -> result=value && actual=bigint number && actualType=ty
                    | MLIROp.IndexOp(IndexOp.IndexConst(result,actual)) -> result=value && actual=number && ty=TIndex
                    | _ -> false)
            }
        let indexCast site (source:Val) target unsigned =
            result {
                let! ops = emitted site
                return ops |> List.exists(function
                    | MLIROp.IndexOp(IndexOp.IndexCastU(result,input,fromType,TIndex)) -> unsigned && result=target && input=source.SSA && fromType=source.Type
                    | MLIROp.IndexOp(IndexOp.IndexCastS(result,input,fromType,TIndex)) -> not unsigned && result=target && input=source.SSA && fromType=source.Type
                    | _ -> false)
            }
        let! sourceValue = assigned sourceSite
        let! copySourceAssigned = assigned copy.Source
        do! require (sourceValue.Type=dynamicType && copySourceAssigned=sourceValue)
                "Checked text source alias lost its exact assigned byte-array value."
        let expected = ResizeArray<MemRefOp>()
        let! sourceObject,sourceGlobals =
            result {
                match literal,bytes with
                | Some literal,Some bytes ->
                    let sourceType = TMemRefStatic(literal.Length,byteType)
                    let! sourceGlobal =
                        catalog.Emissions |> List.collect(fun row -> row.TopLevelOps)
                        |> List.collect(Catalog.flatten >> Seq.toList)
                        |> List.filter(function MLIROp.GlobalArray(_,ty,row) -> ty=sourceType && row=literal | _ -> false)
                        |> List.distinct |> only "Checked text source lacks its current emitted global declaration."
                    let! symbol = match sourceGlobal with MLIROp.GlobalArray(symbol,_,_) -> Ok symbol | _ -> Error "Checked text source declaration changed."
                    let! globalAccess,globalValue =
                        memAt literal.Site (function
                            | MemRefOp.GetGlobal(result,name,ty) as row when name=symbol && ty=sourceType -> Some(row,result)
                            | _ -> None) "Checked text source lost its exact owned global access."
                    expected.Add globalAccess
                    let! castOp =
                        memAt literal.Site (function
                            | MemRefOp.Cast(result,input,fromType,toType) as row when result=sourceValue.SSA && input=globalValue && fromType=sourceType && toType=dynamicType -> Some row
                            | _ -> None) "Checked text source lost its assigned dynamic byte-array descriptor."
                    expected.Add castOp
                    return Some {Site=literal.Site;Symbol=symbol;Bytes=bytes;Alignment=literal.Alignment},[sourceGlobal]
                | None,None ->
                    let! prefix = sourceCopy |> need "Checked text runtime source lost its exact current copy."
                    let! prefixAssigned = assigned prefix.Site
                    do! require (prefixAssigned=sourceValue)
                            "Checked text runtime source lost its exact assigned copied-prefix descriptor."
                    return None,[]
                | _ -> return! Error "Checked text source initializer account is inconsistent."
            }
        let! destination = assigned storageSite
        let! countValue = assigned copy.Count
        do! require (destination.Type=dynamicType && Ok countValue.Type=Alex.CodeGeneration.TypeMapping.scalarCarrierType copy.CountCarrier)
                "Checked text snapshot lost its exact assigned count or descriptor."
        for allocation in Option.toList allocation do
            let! allocCountAssigned = assigned allocation.Count
            do! require (allocCountAssigned=countValue) "Checked text allocation changed its assigned source count."
            let! snapshotMemory,snapshotCount =
                memAt allocation.Site (function
                    | MemRefOp.AllocaDynamic(result,count,element,align) as row when returned.IsNone && result=destination.SSA && element=byteType && align=allocation.Alignment -> Some(row,count)
                    | MemRefOp.Alloc(result,count,element,Some align) as row when returned.IsSome && result=destination.SSA && element=byteType && align=allocation.Alignment -> Some(row,count)
                    | _ -> None) "Checked text snapshot lost its source-authorized allocation."
            let! hasCast = indexCast allocation.Site countValue snapshotCount allocation.IndexUnsigned
            do! require hasCast
                    "Checked text allocation lost its exact assigned count transport."
            expected.Add snapshotMemory
        let! emptyBuffers =
            empty
            |> mapOption(fun empty ->
                result {
                    let operation=MLIROp.EmptyBuffer(empty.Site,destination)
                    let! emptyOps = emitted empty.Site
                    do! require ((emptyOps |> List.filter((=) operation))=[operation] &&
                                 (flat |> List.filter(function MLIROp.EmptyBuffer _ -> true | _ -> false))=[operation])
                            "Checked text empty snapshot lost its unique current neutral descriptor intent."
                    return operation
                })
            |> Result.map Option.toList
        let sites = ResizeArray<NodeId>([copy.Site;storageSite;view.Site;validation.Site;retirement.Site;success.Site;failure.Site])
        literal |> Option.iter(fun row -> sites.Add row.Site)
        let! counterBits =
            result {
                if count=Some 0I then
                    do! require (copy.Read.IsNone && copy.Write.IsNone && copy.Loop.IsNone)
                            "Checked text empty copy acquired a source access or cursor loop."
                    return 0
                else
                    let! allocation = allocation |> need "Checked text nonempty copy lacks its allocated storage."
                    let! read = copy.Read |> need "Checked text snapshot has no exact source read."
                    let! write = copy.Write |> need "Checked text snapshot has no exact destination write."
                    let! readBufferAlias = alias read.Buffer
                    let! writeBufferAlias = alias write.Buffer
                    let! readBufferAssigned = assigned read.Buffer
                    let! writeBufferAssigned = assigned write.Buffer
                    do! require
                            (memory.Operations.TryFind read.Site=Some(MemoryWitnessOperation.ArrayAccess read) &&
                             memory.Operations.TryFind write.Site=Some(MemoryWitnessOperation.ArrayAccess write) &&
                             read.Value.IsNone && write.Value=Some read.Site && read.Adaptation.IsNone && write.Adaptation.IsNone &&
                             readBufferAlias=sourceSite && writeBufferAlias=allocation.Site &&
                             readBufferAssigned=sourceValue && writeBufferAssigned=destination)
                            "Checked text changed its exact source read and destination initialization write."
                    let cells = graph.SourceReadings.BindingUses |> Map.toList |> List.filter(fun (site,row) ->
                        copy.Participants.Contains site && row.Class=SourceBindingClass.MutableCell && not row.IsProgramSlotIntent)
                    let! cell = cells |> List.map(snd >> _.Binding) |> List.distinct |> only "Checked text copy lacks one exact source-owned cursor."
                    let! cellType = Alex.CodeGeneration.TypeMapping.scalarCarrierType numeric.Values[cell]
                    let! bits = match cellType with TInt(IntWidth bits) when bits>0 && bits<=64 -> Ok bits | _ -> Error "Checked text cursor is not a settled integer."
                    do! require (maximumCount<(1I <<< bits)) "Checked text cursor could wrap before completing the copy."
                    let cellMemory = TMemRefStatic(1,cellType)
                    let! cellAllocation,cellValue =
                        memAt cell (function
                            | MemRefOp.Alloca(result,ty,None) as row when ty=cellMemory -> Some(row,result)
                            | _ -> None) "Checked text cursor lost its owned stack cell."
                    expected.Add cellAllocation
                    let! ownedCells = requireOwnedCells graph [cell] [cellAllocation]
                    sites.AddRange ownedCells
                    let! initial = graph.Nodes[cell].Children |> only "Checked text cursor lacks its exact initializer."
                    let! initialValue = assigned initial
                    let! initialPoint = point numeric.Values[initial].Range
                    do! require (initialPoint=0I && initialValue.Type=cellType)
                            "Checked text cursor is not initialized to zero."
                    let! initialization,cellIndex =
                        memAt cell (function
                            | MemRefOp.Store(value,target,[index],element,shape) as row when value=initialValue.SSA && target=cellValue && element=cellType && shape=cellMemory -> Some(row,index)
                            | _ -> None) "Checked text cursor lost its exact assigned initialization."
                    let! hasInitConst = constAt cell cellIndex 0L TIndex
                    do! require hasInitConst "Checked text cursor initialization changed its zero cell index."
                    expected.Add initialization
                    for site,_ in cells do
                        let! result = assigned site
                        let! load,index =
                            memAt site (function
                                | MemRefOp.Load(value,target,[index],element,shape) as row when value=result.SSA && result.Type=cellType && target=cellValue && element=cellType && shape=cellMemory -> Some(row,index)
                                | _ -> None) "Checked text cursor read lost its actual assigned occurrence result."
                        let! hasLoadConst = constAt site index 0L TIndex
                        do! require hasLoadConst "Checked text cursor read changed its zero cell index."
                        expected.Add load
                    let cellUses = cells |> List.map fst |> Set.ofList
                    let! copyCountAlias = alias copy.Count
                    let! guardCandidates =
                        numeric.Operations.Values |> Seq.toList |> filterList(fun row ->
                            result {
                                if row.Kind=NumericOperationKind.Less && row.Operands.Length=2 && cellUses.Contains row.Operands[0].Actual then
                                    let! op1Alias = alias row.Operands[1].Actual
                                    return op1Alias=copyCountAlias
                                else return false
                            })
                    let! guard = guardCandidates |> only "Checked text copy lacks its exact source count guard."
                    let! incrementCandidates =
                        numeric.Operations.Values |> Seq.toList |> filterList(fun row ->
                            result {
                                if row.Kind=NumericOperationKind.Add && row.Operands.Length=2 && copy.Participants.Contains row.Site && cellUses.Contains row.Operands[0].Actual then
                                    let! op1Point = point numeric.Values[row.Operands[1].Actual].Range
                                    return op1Point=1I
                                else return false
                            })
                    let! increment = incrementCandidates |> only "Checked text copy lacks its exact unit cursor increment."
                    let! guardValue = assigned guard.Site
                    let! incrementValue = assigned increment.Site
                    let! copyLoopSite = copy.Loop |> need "Checked text copy has no current source loop."
                    let! loopOps = emitted copyLoopSite
                    let! before,after =
                        loopOps |> List.choose(function MLIROp.SCFOp(SCFOp.While(before,after)) -> Some(before,after) | _ -> None)
                        |> only "Checked text copy requires its unique source-owned structured loop."
                    let! guardOp0Assigned = assigned guard.Operands[0].Actual
                    let! incOp0Assigned = assigned increment.Operands[0].Actual
                    let! incOp1Assigned = assigned increment.Operands[1].Actual
                    do! require
                            (List.contains (MLIROp.ArithOp(ArithOp.CmpI(guardValue.SSA,ICmpPred.Ult,guardOp0Assigned.SSA,countValue.SSA,cellType))) before &&
                             List.contains (MLIROp.SCFOp(SCFOp.Condition(guardValue.SSA,[]))) before &&
                             List.contains (MLIROp.ArithOp(ArithOp.AddI(incrementValue.SSA,incOp0Assigned.SSA,incOp1Assigned.SSA,cellType))) after)
                            "Checked text copy changed its assigned guard or unit increment."
                    let! incReceipt = receipt increment.Site
                    let! updateCrumb =
                        incReceipt.Occurrence.Path |> List.tryHead
                        |> need "Checked text cursor increment lost its exact source update occurrence."
                    let updateSite = updateCrumb.Parent
                    let! updateReceipt = receipt updateSite
                    do! require
                            (updateReceipt.Occurrence.Path |> List.exists(fun crumb -> Some crumb.Parent=copy.Loop))
                            "Checked text cursor update escaped its source-owned copy loop."
                    do! require
                            (match graph.Nodes[updateSite].Kind with
                             | SemanticKind.Set(target,value) when value=increment.Site ->
                                 match graph.Nodes[target].Kind with
                                 | SemanticKind.VarRef(_,Some binding) -> binding=cell
                                 | _ -> false
                             | _ -> false)
                            "Checked text cursor update lost its exact source mutable-cell incidence."
                    let! updateOps = emitted updateSite
                    let! updateCandidates =
                        updateOps |> chooseList(function
                            | MLIROp.MemRefOp(MemRefOp.Store(value,target,[index],element,shape) as row) when
                                value=incrementValue.SSA && target=cellValue && element=cellType && shape=cellMemory ->
                                result {
                                    let! isZero = constAt updateSite index 0L TIndex
                                    return if isZero then Some row else None
                                }
                            | _ -> Ok None)
                    let! update = updateCandidates |> only "Checked text copy lost its exact assigned cursor update."
                    do! require (List.contains (MLIROp.MemRefOp update) after)
                            "Checked text cursor update receipt is outside its exact copy-loop body."
                    expected.Add update
                    let! readResult = assigned read.Site
                    let! readIndex = assigned read.Index
                    let! writeIndex = assigned write.Index
                    let! readMemory,readOffset =
                        memAt read.Site (function
                            | MemRefOp.Load(result,buffer,[index],element,shape) as row when result=readResult.SSA && readResult.Type=byteType && buffer=sourceValue.SSA && element=byteType && shape=dynamicType -> Some(row,index)
                            | _ -> None) "Checked text source read lost its exact assigned byte access."
                    let! writeMemory,writeOffset =
                        memAt write.Site (function
                            | MemRefOp.Store(value,buffer,[index],element,shape) as row when value=readResult.SSA && buffer=destination.SSA && element=byteType && shape=dynamicType -> Some(row,index)
                            | _ -> None) "Checked text destination write lost its exact assigned source byte."
                    let! hasReadCast = indexCast read.Site readIndex readOffset read.Bounds.IndexUnsigned
                    let! hasWriteCast = indexCast write.Site writeIndex writeOffset write.Bounds.IndexUnsigned
                    do! require (hasReadCast && hasWriteCast)
                            "Checked text byte access lost its exact assigned index transport."
                    expected.Add readMemory
                    expected.Add writeMemory
                    sites.Add read.Site
                    sites.Add write.Site
                    return bits
            }
        let addExtent site source =
            result {
                let! sourceValue = assigned source
                let! dimension,dimResult,index =
                    memAt site (function
                        | MemRefOp.Dim(result,input,index,ty) as row when input=sourceValue.SSA && sourceValue.Type=dynamicType && ty=dynamicType -> Some(row,result,index)
                        | _ -> None) "Checked text extent lost its assigned source descriptor."
                let! hasZeroConst = constAt site index 0L TIndex
                do! require hasZeroConst "Checked text extent changed its rank-one dimension."
                let! result = assigned site
                do! require (Ok result.Type=Alex.CodeGeneration.TypeMapping.scalarCarrierType numeric.Values[site])
                        "Checked text extent occurrence has a different source numeric carrier."
                let! siteOps = emitted site
                do! require
                        (siteOps |> List.exists(function
                            | MLIROp.IndexOp(IndexOp.IndexCastU(output,input,TIndex,ty)) -> output=result.SSA && input=dimResult && ty=result.Type
                            | MLIROp.IndexOp(IndexOp.IndexCastS(output,input,TIndex,ty)) -> output=result.SSA && input=dimResult && ty=result.Type
                            | _ -> false))
                        "Checked text extent lost its actual assigned numeric result."
                sites.Add site
                expected.Add dimension
            }
        for KeyValue(site,operation) in memory.Operations do
            match operation with
            | MemoryWitnessOperation.ArrayExtent row ->
                let! rowSourceAlias = alias row.Source
                if rowSourceAlias=sourceSite || rowSourceAlias=storageSite then
                    do! addExtent site row.Source
            | MemoryWitnessOperation.BufferExtent row when row.Extent.ExtentSource=view.Site ->
                do! addExtent site row.Source
            | _ -> ()
        let outcomeMemory site tag payload =
            result {
                let! token = assigned site
                do! require (token.Type=outcomeType) "Checked text outcome occurrence has a different assigned type."
                let! allocation =
                    memAt site (function
                        | MemRefOp.Alloca(result,ty,Some align) as row when returned.IsNone && result=token.SSA && ty=outcomeType && align=alignment -> Some row
                        | MemRefOp.AllocStatic(result,ty,Some align) as row when returned.IsSome && result=token.SSA && ty=outcomeType && align=alignment -> Some row
                        | _ -> None) "Checked text outcome lost its source-authorized assigned object."
                let! reinterpret,tagPointer =
                    memAt site (function
                        | MemRefOp.ReinterpretCast(result,input,0,1,fromType,toType) as row when input=token.SSA && fromType=outcomeType && toType=TMemRefStatic(1,byteType) -> Some(row,result)
                        | _ -> None) "Checked text outcome lost its exact tag storage view."
                let! siteOps = emitted site
                let! storeCandidates =
                    siteOps |> chooseList(function
                        | MLIROp.MemRefOp(MemRefOp.StoreAligned(value,target,[index],element,shape,1) as row) when target=tagPointer && element=byteType && shape=TMemRefStatic(1,byteType) ->
                            result {
                                let! isTag = constAt site value tag byteType
                                let! isZero = constAt site index 0L TIndex
                                return if isTag && isZero then Some row else None
                            }
                        | _ -> Ok None)
                let! store = storeCandidates |> only "Checked text outcome lost its exact assigned native tag."
                let! payloadOps =
                    result {
                        if payload then
                            let! viewCandidates =
                                siteOps |> chooseList(function
                                    | MLIROp.MemRefOp(MemRefOp.View(viewRes,input,offset,fromType,toType) as row) when input=token.SSA && fromType=outcomeType && toType=TMemRefStatic(1,dynamicType) ->
                                        result {
                                            let! isOffset = constAt site offset (int64 payloadOffset) TIndex
                                            return if isOffset then Some(row,viewRes) else None
                                        }
                                    | _ -> Ok None)
                            let! view,viewResult = viewCandidates |> only "Checked text Some outcome lost its exact payload offset."
                            let! payloadStoreCandidates =
                                siteOps |> chooseList(function
                                    | MLIROp.MemRefOp(MemRefOp.StoreAligned(value,target,[index],element,shape,1) as row) when value=destination.SSA && target=viewResult && element=dynamicType && shape=TMemRefStatic(1,dynamicType) ->
                                        result {
                                            let! isZero = constAt site index 0L TIndex
                                            return if isZero then Some row else None
                                        }
                                    | _ -> Ok None)
                            let! payloadStore = payloadStoreCandidates |> only "Checked text Some outcome lost its exact copied snapshot descriptor."
                            return [view;payloadStore]
                        else
                            return []
                    }
                return [allocation;reinterpret;store] @ payloadOps
            }
        let! successMemory = outcomeMemory success.Site 1L true
        let! failureMemory = outcomeMemory failure.Site 0L false
        let! decisionValue = assigned construction.Decision
        let! ownerValue = assigned construction.Owner
        let! validatorValue = assigned validation.Site
        do! require (decisionValue=ownerValue && decisionValue.Type=outcomeType && validatorValue.Type=TInt(IntWidth 1))
                "Checked text outcome lost its actual assigned source meet."
        let! decisionOps = emitted construction.Decision
        let! decisionThen,decisionElse =
            decisionOps |> List.choose(function
                | MLIROp.SCFOp(SCFOp.If(condition,yes,Some no,Some(result,ty))) when condition=validatorValue.SSA && result=decisionValue.SSA && ty=outcomeType -> Some(yes,no)
                | _ -> None) |> only "Checked text lacks its exact assigned source outcome decision."
        let branchMemory branch = branch |> List.collect(Catalog.flatten >> Seq.toList) |> List.choose(function MLIROp.MemRefOp row -> Some row | _ -> None)
        let! failedRetirement =
            result {
                match returned,empty with
                | Some _,None ->
                    let! deallocOp =
                        memAt retirement.Site (function
                            | MemRefOp.Dealloc(value,ty) as row when value=destination.SSA && ty=destination.Type -> Some row
                            | _ -> None) "Checked text failed returned snapshot lost its exact heap release."
                    return [deallocOp]
                | _ -> return []
            }
        do! require (branchMemory decisionThen=successMemory && branchMemory decisionElse=failedRetirement@failureMemory)
                "Checked text branch receipt does not dominate its exact per-case memory."
        for site,branch in [success.Site,decisionThen;failure.Site,decisionElse] do
            let! siteAssigned = assigned site
            do! require (List.contains (MLIROp.SCFOp(SCFOp.Yield[siteAssigned.SSA,outcomeType])) branch)
                    "Checked text case receipt escaped its exact source-owned branch yield."
        let! retirementOps = emitted retirement.Site
        do! require
                ((if empty.IsSome then
                    failedRetirement.IsEmpty && retirementOps.IsEmpty &&
                    (flat |> List.forall(function MLIROp.Utf8SnapshotRetire _ -> false | _ -> true))
                  elif returned.IsSome then failedRetirement.Length=1 else
                    (match decisionElse with MLIROp.Utf8SnapshotRetire(site,value)::_ -> site=retirement.Site && value=destination | _ -> false) &&
                    flat |> List.filter((=) (MLIROp.Utf8SnapshotRetire(retirement.Site,destination))) |> List.length=1) &&
                 flat |> List.filter((=) (MLIROp.Utf8Validate(validation.Site,destination,validatorValue))) |> List.length=1)
                "Checked text changed its exact assigned validation or failure retirement."
        expected.AddRange successMemory
        expected.AddRange failureMemory
        expected.AddRange failedRetirement
        let! ownerValue =
            match returned with
            | Some lifetime -> assigned lifetime.Actual
            | None -> Ok ownerValue
        let outcomeSource = returned |> Option.map _.Actual |> Option.defaultValue construction.Owner

        // The remaining case reads are derived below from the same authored use
        // closure, never copied wholesale from witnessed memory.
        let consumers (uses:Set<NodeId>) =
            uses |> Set.filter(fun site ->
                match graph.Nodes[site].Kind with
                | SemanticKind.CaseElimination _ | SemanticKind.DUEliminate _ -> true
                | _ -> false)
        let outcomeUses = returned |> Option.map(fun lifetime -> Set.ofList lifetime.Uses) |> Option.defaultValue success.Uses
        let! caseUses =
            result {
                match returned with
                | None -> return consumers outcomeUses
                | Some lifetime ->
                    // Uses is the published call-result alias chain. Its named
                    // elimination retains this exact authored two-level case shape.
                    let! someArm,fallback =
                        match graph.Nodes[lifetime.Elimination].Kind with
                        | SemanticKind.CaseElimination(_,[someArm;fallback]) -> Ok(someArm,fallback)
                        | _ -> Error "Checked text returned result lost its exact source elimination."
                    let! projection =
                        match graph.Nodes[someArm.Body].Kind with
                        | SemanticKind.Sequential [binding;_] ->
                            match graph.Nodes[binding].Kind,graph.Nodes[binding].Children with
                            | SemanticKind.Binding _,[projection] -> Ok projection
                            | _ -> Error "Checked text returned Some arm lost its exact payload binding."
                        | _ -> Error "Checked text returned Some arm lost its exact payload prefix."
                    let! test,inner =
                        match graph.Nodes[fallback.Body].Kind with
                        | SemanticKind.Sequential [requirement;inner] ->
                            match graph.Nodes[requirement].Kind with
                            | SemanticKind.Require(condition,_) -> Ok(condition,inner)
                            | _ -> Error "Checked text returned None arm lost its exact requirement."
                        | _ -> Error "Checked text returned None arm lost its exact source wrapper."
                    return Set.ofList [lifetime.Elimination;projection;test;inner]
            }
        do! require (returned.IsSome || caseUses=consumers failure.Uses) "Checked text cases disagree on their complete source case-use closure."
        let sameOutcome value =
            result {
                match graph.Nodes[value].Kind,graph.Nodes[value].Children with
                | SemanticKind.TypeAnnotation(inner,ty),[child] when
                    inner=child && ty=success.SourceType && outcomeUses.Contains inner ->
                    let! innerAlias = alias inner
                    let! outcomeSourceAlias = alias outcomeSource
                    let! valueAssigned = assigned value
                    let! innerAssigned = assigned inner
                    return innerAlias=outcomeSourceAlias && valueAssigned=ownerValue && innerAssigned=ownerValue
                | _ ->
                    let! valueAlias = alias value
                    let! outcomeSourceAlias = alias outcomeSource
                    let! valueAssigned = assigned value
                    return valueAlias=outcomeSourceAlias && valueAssigned=ownerValue
            }
        let! tagTests =
            caseUses |> Set.toList |> chooseList(fun site ->
                result {
                    match graph.Nodes[site].Kind with
                    | SemanticKind.CaseElimination(value,[first;fallback]) when
                        first.Guard.IsNone && fallback.Guard.IsNone && fallback.Pattern=Pattern.Wildcard ->
                        match first.Pattern with
                        | Pattern.Union(name,tag,_,ty) when
                            (name="ValueSome" && tag=1 || name="ValueNone" && tag=0) && ty=success.SourceType ->
                            let! isSame = sameOutcome value
                            do! require isSame "Checked text case test names a different source outcome."
                            return Some(site,tag,first.Body)
                        | _ -> return! Error "Checked text case use is outside its exact native value-option pattern."
                    | SemanticKind.CaseElimination(_,[single]) when single.Guard.IsNone -> return None
                    | SemanticKind.DUEliminate _ -> return None
                    | _ -> return! Error "Checked text has an unsupported source case consumer."
                })
        do! require (tagTests |> List.map(fun (_,tag,_) -> tag) |> List.sort = [0;1]) "Checked text requires its exact two source case tag tests."
        let armResult test tag body =
            result {
                let! selected =
                    result {
                        match graph.Nodes[body].Kind with
                        | SemanticKind.Sequential [prefix;resultNode] ->
                            match graph.Nodes[prefix].Kind with
                            | SemanticKind.Binding _ -> return resultNode
                            | SemanticKind.Require(condition,_) when condition=test ->
                                match graph.Nodes[resultNode].Kind with
                                | SemanticKind.CaseElimination(value,[arm]) when arm.Guard.IsNone ->
                                    let! isSame = sameOutcome value
                                    if isSame then
                                        match arm.Pattern with
                                        | Pattern.Union(name,actualTag,_,ty) when
                                            actualTag=tag && ty=success.SourceType && (tag=0 && name="ValueNone" || tag=1 && name="ValueSome") -> return arm.Body
                                        | _ -> return! Error "Checked text required case result changed its exact source pattern."
                                    else
                                        return! Error "Checked text required case result lost its exact source outcome."
                                | _ -> return! Error "Checked text required case result lost its exact source outcome."
                            | _ -> return! Error "Checked text case result has an unsupported source prefix."
                        | _ -> return body
                    }
                match returned with
                | None -> return selected
                | Some lifetime ->
                    let source,retirements =
                        if tag=1 then lifetime.SomeUse,[lifetime.SomeBackingRetirement;lifetime.SomeCarrierRetirement]
                        else lifetime.NoneUse,[lifetime.NoneCarrierRetirement]
                    match graph.Nodes[selected].Kind with
                    | SemanticKind.Sequential sequence when sequence.Length=retirements.Length+2 ->
                        let binding,last = sequence.Head,List.last sequence
                        let! lastAssigned = assigned last
                        let! sourceAssigned = assigned source
                        do! require
                                ((match graph.Nodes[binding].Kind,graph.Nodes[binding].Children with
                                  | SemanticKind.Binding _,[value] -> value=source
                                  | _ -> false) &&
                                 (sequence |> List.skip 1 |> List.take retirements.Length)=retirements &&
                                 (match graph.Nodes[last].Kind with SemanticKind.VarRef(_,Some target) -> target=binding | _ -> false) &&
                                 lastAssigned=sourceAssigned)
                                "Checked text returned scalar is not saved before its exact ordered cleanup."
                        return source
                    | _ -> return! Error "Checked text returned arm lost its exact saved-result cleanup sequence."
            }
        let armConstant test tag body =
            result {
                let! resultNode = armResult test tag body
                match graph.Nodes[resultNode].Kind with
                | SemanticKind.Literal(NativeLiteral.Int(value,_)) ->
                    let! resultPoint = point numeric.Values[resultNode].Range
                    do! require (resultPoint=bigint value)
                            "Checked text case literal lost its exact current numeric value."
                    return Some(value,resultNode)
                | _ -> return None
            }
        let someTest,someBody = tagTests |> List.pick(fun (site,tag,body) -> if tag=1 then Some(site,body) else None)
        let noneTest = tagTests |> List.pick(fun (site,tag,_) -> if tag=0 then Some site else None)
        let! noneBody =
            match graph.Nodes[someTest].Kind with
            | SemanticKind.CaseElimination(_,[_;fallback]) when fallback.Pattern=Pattern.Wildcard && fallback.Guard.IsNone -> Ok fallback.Body
            | _ -> Error "Checked text result lost its exact source fallback arm."
        let! someConstantRow = armConstant someTest 1 someBody
        let someConstant = someConstantRow |> Option.map fst
        let! noneConstantRow = armConstant noneTest 0 noneBody
        let! noneConstant,_ = noneConstantRow |> need "Checked text None case is not its exact source integer literal."
        let! resultBits =
            match Alex.CodeGeneration.TypeMapping.scalarCarrierType numeric.Values[someTest] with
            | Ok(TInt(IntWidth bits)) when bits>0 && bits<=64 -> Ok bits
            | _ -> Error "Checked text case result lacks its exact source integer carrier."
        let! tagBranches =
            tagTests |> mapList(fun (site,tag,_) ->
                result {
                    let! view,tagPointer =
                        memAt site (function
                            | MemRefOp.ReinterpretCast(result,input,0,1,fromType,toType) as row when
                                input=ownerValue.SSA && fromType=outcomeType && toType=dynamicType -> Some(row,result)
                            | _ -> None) "Checked text case test lost its assigned outcome tag view."
                    let! load,tagValue,index =
                        memAt site (function
                            | MemRefOp.Load(result,input,[index],element,shape) as row when
                                input=tagPointer && element=byteType && shape=dynamicType -> Some(row,result,index)
                            | _ -> None) "Checked text case test lost its exact assigned tag read."
                    let! hasZeroIndex = constAt site index 0L TIndex
                    do! require hasZeroIndex "Checked text case test changed its zero tag index."
                    let! siteOps = emitted site
                    let! conditionCandidates =
                        siteOps |> chooseList(function
                            | MLIROp.ArithOp(ArithOp.CmpI(cmpRes,ICmpPred.Eq,left,right,ty)) when
                                left=tagValue && ty=byteType ->
                                result {
                                    let! isTagConst = constAt site right (int64 tag) byteType
                                    return if isTagConst then Some cmpRes else None
                                }
                            | _ -> Ok None)
                    let! condition = conditionCandidates |> only "Checked text case test changed its exact source tag comparison."
                    let! assignedRes = assigned site
                    do! require (Ok assignedRes.Type=Alex.CodeGeneration.TypeMapping.scalarCarrierType numeric.Values[site])
                            "Checked text case-test occurrence has a different source result carrier."
                    let! yes,no =
                        siteOps |> List.choose(function
                            | MLIROp.SCFOp(SCFOp.If(actual,yes,Some no,Some(output,ty))) when
                                actual=condition && output=assignedRes.SSA && ty=assignedRes.Type -> Some(yes,no)
                            | _ -> None) |> only "Checked text case test lost its actual assigned branch result."
                    expected.Add view
                    expected.Add load
                    return site,view,load,yes,no
                })
        let _,_,_,someBranch,noneBranch = tagBranches |> List.find(fun (site,_,_,_,_) -> site=someTest)
        let _,noneView,noneLoad,_,_ = tagBranches |> List.find(fun (site,_,_,_,_) -> site=noneTest)
        do! require
                ((branchMemory noneBranch |> List.filter(fun row -> row=noneView || row=noneLoad))=[noneView;noneLoad] &&
                 branchMemory someBranch |> List.forall(fun row -> row<>noneView && row<>noneLoad))
                "Checked text None tag receipt is outside its exact source fallback branch."
        let! projections =
            caseUses |> Set.toList |> chooseList(fun site ->
                result {
                    match graph.Nodes[site].Kind with
                    | SemanticKind.DUEliminate(value,1,"ValueSome",_) ->
                        let! isSame = sameOutcome value
                        do! require isSame "Checked text payload projection names a different source outcome."
                        return Some site
                    | _ -> return None
                })
        do! require (projections.Length<=1 && (someConstant.IsSome || projections.Length=1))
                "Checked text requires its exact source string payload projection or literal case result."
        let payloadMemory = ResizeArray<MemRefOp>()
        for site in projections do
            let! assignedRes = assigned site
            do! require (assignedRes.Type=dynamicType) "Checked text payload occurrence has a different assigned type."
            let! siteOps = emitted site
            let! viewCandidates =
                siteOps |> chooseList(function
                    | MLIROp.MemRefOp(MemRefOp.View(output,input,offset,fromType,toType) as row) when
                        input=ownerValue.SSA && fromType=outcomeType && toType=TMemRefStatic(1,dynamicType) ->
                        result {
                            let! isOffset = constAt site offset (int64 payloadOffset) TIndex
                            return if isOffset then Some(row,output) else None
                        }
                    | _ -> Ok None)
            let! view,viewValue = viewCandidates |> only "Checked text payload projection changed its exact source layout offset."
            let! loadCandidates =
                siteOps |> chooseList(function
                    | MLIROp.MemRefOp(MemRefOp.LoadAligned(output,input,[index],element,shape,1) as row) when
                        output=assignedRes.SSA && input=viewValue && element=dynamicType && shape=TMemRefStatic(1,dynamicType) ->
                        result {
                            let! isZero = constAt site index 0L TIndex
                            return if isZero then Some row else None
                        }
                    | _ -> Ok None)
            let! load = loadCandidates |> only "Checked text payload projection lost its actual assigned descriptor."
            payloadMemory.Add view
            payloadMemory.Add load
            expected.Add view
            expected.Add load
        let! lengths =
            memory.Operations.Values |> Seq.toList |> chooseList(function
                | MemoryWitnessOperation.BufferExtent row ->
                    result {
                        let! rowSourceAlias = alias row.Source
                        if projections |> List.contains rowSourceAlias then return Some row else return None
                    }
                | _ -> Ok None)
        do! require (lengths.Length=(if someConstant.IsNone then 1 else 0))
                "Checked text Some arm lost its exact source extent or literal consumer."
        for length in lengths do
            let! matchesSomeArm =
                result {
                    if returned.IsSome then
                        let! someArmRes = armResult someTest 1 someBody
                        return someArmRes=length.Site
                    else
                        return (match graph.Nodes[someBody].Kind with SemanticKind.Sequential [_;result] -> result=length.Site | _ -> false)
                }
            let! lenSourceAssigned = assigned length.Source
            let! lenSourceAlias = alias length.Source
            let! lenSourceAliasAssigned = assigned lenSourceAlias
            do! require
                    (matchesSomeArm &&
                     length.Extent.Source=length.Source && length.Extent.ExtentSource=length.Source &&
                     numeric.Values.TryFind length.Site=Some length.Result && lenSourceAssigned=lenSourceAliasAssigned)
                    "Checked text extent consumer changed its exact source arm or payload incidence."
            let previous = expected.Count
            do! addExtent length.Site length.Source
            payloadMemory.Add expected[previous]
        let cleanup site target value =
            result {
                match memory.Operations.TryFind site with
                | Some(MemoryWitnessOperation.CheckedResultRetirement row) when
                    row.Site=site && row.Target=target && row.Value=value && row.Construction=construction ->
                    sites.Add site
                    if target=MemoryCheckedRetirementTarget.EmptyBacking then
                        let! siteOps = emitted site
                        do! require (empty.IsSome && siteOps.IsEmpty)
                                "Checked text empty backing discard acquired a physical release."
                        return []
                    else
                        let! physical = assigned row.Value
                        let! operation =
                            memAt site (function
                                | MemRefOp.Dealloc(actual,ty) as operation when actual=physical.SSA && ty=physical.Type -> Some operation
                                | _ -> None) "Checked text returned cleanup lost its exact assigned descriptor."
                        expected.Add operation
                        return [operation]
                | _ -> return! Error "Checked text returned cleanup lacks its exact current source witness."
            }
        let! someCleanup,noneCleanup =
            result {
                match returned with
                | None -> return [],[]
                | Some lifetime ->
                    do! require (someConstant.IsNone && projections.Length=1 && lengths.Length=1)
                            "Checked text returned Some arm requires its exact scalar length consumer."
                    let backing = lengths.Head.Source
                    let! someBacking = cleanup lifetime.SomeBackingRetirement (if empty.IsSome then MemoryCheckedRetirementTarget.EmptyBacking else MemoryCheckedRetirementTarget.Backing) backing
                    let! someCarrier = cleanup lifetime.SomeCarrierRetirement MemoryCheckedRetirementTarget.Carrier lifetime.Actual
                    let! noneCarrier = cleanup lifetime.NoneCarrierRetirement MemoryCheckedRetirementTarget.Carrier lifetime.Actual
                    return (someBacking @ someCarrier), noneCarrier
            }
        payloadMemory.AddRange someCleanup
        do! require (branchMemory someBranch=List.ofSeq payloadMemory)
                "Checked text payload receipt does not dominate its exact source Some branch memory."
        if returned.IsSome then
            do! require (branchMemory noneBranch=[noneView;noneLoad]@noneCleanup)
                    "Checked text None branch changed its exact tag-read and carrier-retirement inventory."
        let resultType = TInt(IntWidth resultBits)
        let! someTestAssigned = assigned someTest
        do! require (someTestAssigned.Type=resultType)
                "Checked text result occurrence has a different source integer carrier."
        let integerLiteral (value,site) =
            result {
                let! result = assigned site
                let! isConst = constAt site result.SSA value result.Type
                do! require isConst
                        "Checked text case literal lost its actual assigned constant."
                return result
            }
        let! someSite,someValue =
            result {
                let! someConst = armConstant someTest 1 someBody
                match someConst with
                | Some((_,site) as row) ->
                    let! litVal = integerLiteral row
                    return site,litVal
                | None ->
                    let! lenRow = lengths |> only "Checked text Some result has no exact source extent."
                    let site = lenRow.Site
                    let! siteAssigned = assigned site
                    return site,siteAssigned
            }
        let! noneConstOpt = armConstant noneTest 0 noneBody
        let! noneLiteral = noneConstOpt |> need "Checked text None result lost its source literal."
        let! noneLitVal = integerLiteral noneLiteral
        let noneSite,noneValue = snd noneLiteral,noneLitVal
        let yielded sourceSite sourceBody (source:Val) branch =
            result {
                let! result,ty =
                    branch |> List.choose(function
                        | MLIROp.SCFOp(SCFOp.Yield[(value,ty)]) -> Some(value,ty)
                        | _ -> None) |> only "Checked text source arm lost its unique returned result."
                do! require (ty=resultType) "Checked text source arm changed its integer result type."
                if source.Type=resultType then
                    do! require (result=source.SSA)
                            "Checked text source arm lost its exact assigned integer result transport."
                else
                    // These are the finite source arm wrappers checked above, not an
                    // inferred terminal-value walk or an emission naming convention.
                    let operands =
                        match graph.Nodes[sourceBody].Kind with
                        | SemanticKind.Sequential [_;last] -> Set.ofList[sourceBody;last;sourceSite]
                        | _ -> Set.ofList[sourceBody;sourceSite]
                    let! meet =
                        graph.Codata.Meets.TryFind someTest |> Option.defaultValue []
                        |> List.filter(fun row -> row.Consumer=someTest && operands.Contains row.Operand)
                        |> only "Checked text arm lacks its exact current source result meet."
                    let! meetOpAssigned = assigned meet.Operand
                    let! meetOpVal = Alex.XParsec.PSGCombinators.meetOp meet result source.SSA
                    do! require
                            (source.Type=TInt(IntWidth meet.From) && resultType=TInt(IntWidth meet.To) &&
                             meetOpAssigned=source &&
                             List.contains meetOpVal branch)
                            "Checked text source arm lost its exact assigned integer result transport."
            }
        do! yielded someSite someBody someValue someBranch
        do! yielded noneSite noneBody noneValue noneBranch
        let sourceClaims site predicate =
            result {
                let! proof = catalog.Proof |> need "Checked text lacks its current proof account."
                return
                    graph.CurrentClaims |> Map.toList |> List.choose(fun (citizen,info) ->
                        if predicate info.Body && graph.ObligationSources.TryFind citizen |> Option.exists(List.exists(function first::_ -> first=site | _ -> false)) &&
                           List.contains info proof.Obligations then Some info else None)
            }
        let layout site slots bytes align =
            result {
                let! claims =
                    sourceClaims site (function
                        | ObligationBody.ContinuationLayout(actual,total,alignment) -> actual=slots && total=bytes && alignment=align
                        | _ -> false)
                return! claims |> only "Checked text object lacks its exact current source layout claim."
            }
        let capacity site bytes =
            result {
                let! claims =
                    sourceClaims site (function
                        | ObligationBody.CapacityFits(actual,limit) -> actual=bytes && bytes>=0L && bytes<=limit
                        | _ -> false)
                return! claims |> only "Checked text object lacks its exact current source capacity claim."
            }
        let! literalClaims =
            match literal with
            | Some literal ->
                result {
                    let! lay = layout literal.Site (List.init literal.Length (fun index->index,1,1)) literal.Length 1
                    let! cap = capacity literal.Site (int64 maximumCount)
                    return [lay;cap]
                }
            | None -> Ok []
        let! successLay = layout success.Site [0,total,alignment] total alignment
        let! successCap = capacity success.Site (int64 total)
        let! failureLay = layout failure.Site [0,total,alignment] total alignment
        let! failureCap = capacity failure.Site (int64 total)
        let! allocClaims =
            match allocation with
            | Some allocation ->
                result {
                    let! lay = layout allocation.Site [0,1,1] 1 1
                    let! cap = capacity allocation.Site (int64 maximumCount)
                    return [lay;cap]
                }
            | None -> Ok []
        let objectClaims =
            literalClaims @
            [successLay;successCap;failureLay;failureCap] @
            allocClaims
        do! require (objectClaims |> List.map _.Id |> Set.ofList |> Set.count=objectClaims.Length) "Checked text source layout/capacity claims are duplicated."
        let! indexAndAddress =
            match allocation with
            | Some allocation ->
                sourceClaims allocation.Site (function
                    | ObligationBody.IntegerRepresentationCoverage(lower,upper,minimum,maximum) ->
                        (lower=0I || lower=minimumCount) && upper=maximumCount && minimum=0I && maximum>=maximumCount
                    | _ -> false)
            | None -> Ok []
        do! require (indexAndAddress.Length=(if allocation.IsSome then 2 else 0)) "Checked text lacks its exact current allocation index/address claims."
        let claims = objectClaims @ indexAndAddress
        let! claims =
            result {
                match returned with
                | None -> return claims
                | Some lifetime ->
                    let! combined = graph.CurrentClaims.TryFind lifetime.Capacity
                                    |> need "Checked text returned lifetime lacks its exact combined capacity claim."
                    do! require
                            ((match combined.Body with
                              | ObligationBody.CapacityFits(actual,limit) ->
                                  actual=lifetime.MaximumLiveBytes && actual=int64 maximumCount+int64 total && actual<=limit
                              | _ -> false) &&
                             catalog.Proof |> Option.exists(fun proof -> List.contains combined proof.Obligations))
                            "Checked text returned lifetime changed its combined logical live-byte budget."
                    return combined::claims
            }
        do! require (Integrity.check graph |> List.isEmpty) "Checked text source revision is not current and well formed."
        let actual = flat |> List.choose(function MLIROp.MemRefOp row -> Some row | _ -> None)
        let remaining = ResizeArray<MemRefOp>(expected)
        let unaccounted = ResizeArray<MemRefOp>()
        for operation in actual do
            let index = remaining.IndexOf operation
            if index<0 then unaccounted.Add operation else remaining.RemoveAt index
        // Runtime-prefix memory belongs to the writable profile, and closed-callback
        // record tokens belong to the closed-callback profile. This profile accounts
        // for its own exact occurrence-owned operations; ArtifactProof checks
        // completeness of their joint module inventory.
        let! closedCallbacks = prepareClosedCallbacks input
        let callbackMemory = closedCallbacks |> List.collect closedCallbackMemory |> Set.ofList
        do! require
                ((if sourceCopy.IsSome then
                      unaccounted |> Seq.forall(fun operation -> not (expected.Contains operation))
                  else
                      unaccounted |> Seq.forall callbackMemory.Contains) &&
                 remaining.Count=0)
                (sprintf "Checked text typed memory inventory differs: unaccounted=[%s] missing=[%s]"
                    (unaccounted |> Seq.map describeMemRefOp |> String.concat "; ")
                    (remaining |> Seq.map describeMemRefOp |> String.concat "; "))
        for sourceGlobal in sourceGlobals do
            do! require (input.Operations |> List.collect(Catalog.flatten >> Seq.toList) |> List.filter((=) sourceGlobal) |> List.length=1)
                    "Checked text changed its exact immutable source global."
        let! returnedPlan =
            match returned, caller with
            | Some lifetime, Some(name,_,_,_) ->
                match graph.CurrentClaims[lifetime.Capacity].Body with
                | ObligationBody.CapacityFits(_,limit) -> Ok(Some(lifetime,name,limit))
                | _ -> Error "Checked text returned capacity lost its current claim kind."
            | _ -> Ok None
        let! scalarResult = assigned someTest
        return Some {Source=sourceObject;SourceCopy=sourceCopy;SourceValue=sourceValue
                     Owner=construction.Owner;Validator=validation.Site;Snapshot=copy.Site;Retirement=retirement.Site
                     Success=success.Site;Failure=failure.Site;Function=functionName
                     Returned=returnedPlan
                     Count=Option.map int64 count;CountCarrier=copy.CountCarrier;CountValue=countValue
                     OutcomeBytes=total;OutcomeAlignment=alignment
                     CounterBits=counterBits;SomeConstant=someConstant;NoneConstant=noneConstant;ResultBits=resultBits
                     ScalarResult=scalarResult
                     Memory=List.ofSeq expected;EmptyBuffers=emptyBuffers;Globals=sourceGlobals;Sites=Set.ofSeq sites;Claims=claims |> List.map(fun row->row.Id,row) |> Map.ofList}
    }

type CheckedTextReturnedEvidence = {
    SourceApplication: int
    SourceActual: int
    SourceImplementation: int
    SourceCaller: int
    SourceSomeUse: int
    SourceNoneUse: int
    SourceSomeBackingRetirement: int
    SourceSomeCarrierRetirement: int
    SourceNoneCarrierRetirement: int
    Caller: string
    Call: int
    HelperReturn: int
    SnapshotPhysicalBytes: int64
    CarrierPhysicalBytes: int64 list
    LogicalMaximumLiveBytes: int64
    DeclaredCapacity: int64
    MaximumPhysicalRequestedBytes: int64
    HelperFailureFree: int option
    SomeBackingFree: int option
    SomeCarrierFree: int
    NoneCarrierFree: int
}

type CheckedTextLoweredEvidence = {
    BitcodeSha256: string
    DataLayout: string
    SourceBytesSha256: string option
    Function: string
    SourceOwner: int
    SourceValidator: int
    SourceSnapshot: int
    SourceRetirement: int
    SourceSuccess: int
    SourceFailure: int
    Count: int64 option
    /// Function-local observation identity of the actual runtime extent.
    RuntimeExtent: int option
    OutcomeBytes: int
    OutcomeAlignment: int
    Allocation: int option
    IndexCell: int option
    CopyRead: int option
    CopyWrite: int option
    ValidatorRead: int option
    OutcomeAllocations: int list
    TagStores: int list
    PayloadStore: int option
    TagReads: int list
    PayloadRead: int option
    Returned: CheckedTextReturnedEvidence option
    ClosedPointers: bool
    CheckerSha256: string
    ObserverLibrarySha256: string
}

// Physical roles already checked by the owning writable/source-copy verifier;
// the checked conversion contributes a disjoint inventory, not a second plan.
type private CheckedTextPrelude = {
    Function: EnvironmentLLVM.Function
    SourcePointer: EnvironmentLLVM.Operand
    SourceExtent: EnvironmentLLVM.Operand
    Memory: EnvironmentLLVM.Instruction list
    PointerUses: (EnvironmentLLVM.Operand * int list) list
    ConstructionRequirement: EnvironmentLLVM.Instruction
    AccessRequirements: EnvironmentLLVM.Instruction list
    NoneRequirement: EnvironmentLLVM.Instruction
}

type private CheckedTextPhysicalDraft = {
    Evidence: CheckedTextLoweredEvidence
    ScalarResult: EnvironmentLLVM.Instruction
    Memory: EnvironmentLLVM.Instruction list
    PointerUses: (EnvironmentLLVM.Operand * int list) list
    Backedges: (int * int) list
    Adaptations: EnvironmentLLVM.Instruction list
}

let private currentGuardPredicate
    (rows: EnvironmentLLVM.Instruction list)
    (incoming: EnvironmentLLVM.PhiIncoming list)
    successors
    reason : Result<EnvironmentLLVM.Instruction, RealizationError> =
    result {
        let! predicate =
            rows |> List.filter(fun row ->
                row.Bits=1 && row.PhiIncoming.Length=incoming.Length &&
                Set.ofList row.PhiIncoming=Set.ofList incoming)
            |> only (reason+" Guard phi.")
        do! require (incoming |> List.forall(fun edge -> successors edge.Predecessor=[predicate.Block]))
                (reason+" Guard predecessor edges.")
        return predicate
    }

let private currentGuardRequirement
    (helpers: EnvironmentLLVM.Instruction list)
    (predicate: EnvironmentLLVM.Instruction)
    (effect: EnvironmentLLVM.Instruction)
    dominates
    reason : Result<EnvironmentLLVM.Instruction, RealizationError> =
    result {
        let! requirement =
            helpers |> List.filter(fun row -> row.Operands=[EnvironmentLLVM.Computed predicate.Index])
            |> only (reason+" Call operand.")
        do! require (dominates predicate requirement && dominates requirement effect) (reason+" Call dominance.")
        return requirement
    }

let private verifyCheckedTextCore path (prelude:CheckedTextPrelude option) (plan:CheckedTextPlan) : Result<CheckedTextPhysicalDraft,RealizationError> =
    result {
        let! image = EnvironmentLLVM.observe path
        do! require (prelude.IsSome=plan.SourceCopy.IsSome && prelude.IsSome=plan.Source.IsNone)
                "Checked text changed its literal or composed copied-prefix source profile."
        let! sourceBytes =
            plan.Source |> mapOption(fun expectedSource ->
                result {
                    let sources = image.ByteGlobals |> List.filter(fun row -> row.Symbol=expectedSource.Symbol)
                    match sources with
                    | [source] ->
                        do! require (source.Constant && source.Bytes=expectedSource.Bytes && source.Alignment=expectedSource.Alignment)
                                "Checked text linker input changed source bytes, mutability or alignment."
                        return source.Bytes
                    | [] when plan.Count=Some 0L && expectedSource.Bytes.IsEmpty -> return []
                    | _ ->
                        let! source = only "Checked text linker input lost its exact source byte global." sources
                        return source.Bytes
                })
        let! fn = image.Functions |> List.filter(fun row -> row.Symbol=plan.Function)
                  |> only "Checked text linker input lost its exact owning activation."
        do! require (fn.ParameterCount=0 && fn.CallingConvention=0u && not fn.Variadic)
                "Checked text linker input changed its closed owning activation."
        for prefix in Option.toList prelude do
            do! require (prefix.Function=fn) "Checked text copied prefix changed its exact observed owning activation."
        let rows = fn.Instructions
        let instructions = rows |> List.map(fun row -> row.Index,row) |> Map.ofList
        let blocks = fn.ControlFlow |> List.map(fun row -> row.Index,row) |> Map.ofList
        let! predecessors,_,dominators = observedDominators fn
        let computed = EnvironmentLLVM.Computed
        let integer bits value = EnvironmentLLVM.Integer(bits,value)
        let dominates (before:EnvironmentLLVM.Instruction) (after:EnvironmentLLVM.Instruction) =
            dominators[after.Block].Contains before.Block && (before.Block<>after.Block || before.Index<after.Index)
        let isByte (row:EnvironmentLLVM.Instruction) =
            row.MemoryType |> Option.exists(fun ty -> ty.Kind=8 && ty.IntegerBits=Some 8)
        let isDescriptor (row:EnvironmentLLVM.Instruction) =
            row.MemoryType |> Option.exists(fun ty ->
                ty.Kind=10 && ty.Spelling="{ ptr, ptr, i64, [1 x i64], [1 x i64] }")
        let preludeMemory=prelude |> Option.map _.Memory |> Option.defaultValue []
        let preludeIds=preludeMemory |> List.map _.Index |> Set.ofList
        do! require (preludeIds.Count=preludeMemory.Length && (preludeMemory |> List.forall(fun row ->
                (row.Opcode=26 || row.Opcode=27 || row.Opcode=28) && instructions.TryFind row.Index=Some row)))
                "Checked text prelude memory partition is duplicated or not its exact current observation."
        for prefix in Option.toList prelude do
            let! sourceAllocation = preludeMemory |> List.filter(fun row -> computed row.Index=prefix.SourcePointer)
                                    |> only "Checked text prelude lost its exact copied source allocation."
            do! require (sourceAllocation.Opcode=26 && isByte sourceAllocation && sourceAllocation.Alignment=1 &&
                         sourceAllocation.AddressSpace=Some 0u && sourceAllocation.Operands=[prefix.SourceExtent] &&
                         (match prefix.SourceExtent with EnvironmentLLVM.Computed index -> instructions[index].Bits=64 | _ -> false))
                    "Checked text prelude changed its exact copied allocation or runtime extent."
        let allocations = rows |> List.filter(fun row -> row.Opcode=26 && not(preludeIds.Contains row.Index))
        let returned = plan.Returned.IsSome
        do! require (prelude.IsNone || not returned) "Checked text runtime prefix cannot borrow a returned-helper realization."
        let zeroCount=plan.Count=Some 0L
        let staticCount ()=plan.Count |> need "Checked text static or returned profile lacks its exact source count."
        let empty = checkedTextEmpty plan
        do! require (not empty || returned && zeroCount) "Checked text no-backing descriptor is outside its exact returned empty profile."
        do! require (allocations.Length=(if empty then 0 elif returned then 1 elif zeroCount then 3 else 4)) "Checked text linker input changed its complete stack-allocation inventory."
        let signature arguments resultType (row:EnvironmentLLVM.Instruction) =
            row.CallSignature |> Option.exists(fun abi ->
                abi.CallingConvention=0u && not abi.Variadic &&
                (abi.Parameters |> List.map _.Spelling)=arguments && abi.Result.Spelling=resultType)
        for prefix in Option.toList prelude do
            let requirements=prefix.ConstructionRequirement::prefix.NoneRequirement::prefix.AccessRequirements
            do! require
                    (prefix.AccessRequirements.Length=2 &&
                     (requirements |> List.map _.Index |> Set.ofList).Count=4 &&
                     requirements |> List.forall(fun row ->
                         instructions.TryFind row.Index=Some row && row.Opcode=45 &&
                         row.Callee.IsSome && row.CallTarget=Option.map EnvironmentLLVM.Global row.Callee &&
                         signature ["i1"] "void" row))
                    "Checked text prelude lost its exact current requirement-role inventory."
        let heapAllocations = rows |> List.filter(fun row -> row.Callee=Some "malloc" || row.CallTarget=Some(EnvironmentLLVM.Global "malloc"))
        if not returned then
            do! require (rows |> List.forall(fun row -> row.Callee<>Some "malloc" && row.Callee<>Some "free"))
                    "Checked text linker input acquired unowned heap allocation or release."
        let! snapshotHeap =
            if not returned || empty then Ok None else
            result {
                do! require (heapAllocations.Length=3) "Checked text returned helper changed its exact heap-allocation inventory."
                let! stored = rows |> List.filter(fun row -> row.Opcode=28 && isDescriptor row)
                              |> only "Checked text returned helper lost its unique snapshot descriptor store."
                let root = stored.Operands |> List.tryHead |> Option.bind (EnvironmentLLVM.field [0])
                let! found = heapAllocations |> List.filter(fun row -> root=Some(computed row.Index))
                             |> only "Checked text returned snapshot lost its allocated-pointer identity."
                return Some found
            }
        if empty then do! require (heapAllocations.Length=2) "Checked text empty returned helper acquired snapshot allocation."
        let! alignmentsList =
            heapAllocations |> mapList(fun allocation ->
                result {
                    let snapshot = snapshotHeap |> Option.exists(fun row -> row.Index=allocation.Index)
                    let! bytes,alignment =
                        if snapshot then
                            result {
                                let! sc = staticCount()
                                return sc,1
                            }
                        else Ok (int64 plan.OutcomeBytes,plan.OutcomeAlignment)
                    do! require (allocation.Callee=Some "malloc" && allocation.CallTarget=Some(EnvironmentLLVM.Global "malloc") &&
                                 allocation.Operands=[integer 64 (bytes+int64 alignment)] && signature ["i64"] "ptr" allocation)
                            "Checked text returned allocation changed its exact physical request or allocator ABI."
                    let exact opcode bits operands reason =
                        rows |> List.filter(fun row -> row.Opcode=opcode && row.Bits=bits && row.Operands=operands)
                        |> only reason
                    let! address=exact 39 64 [computed allocation.Index] "Checked text allocated pointer lost its exact alignment conversion."
                    let! adjusted=exact 8 64 [computed address.Index;integer 64 (int64 alignment-1L)] "Checked text allocation changed its alignment adjustment."
                    let! remainder=exact 17 64 [computed adjusted.Index;integer 64 (int64 alignment)] "Checked text allocation changed its alignment modulus."
                    let! aligned=exact 10 64 [computed adjusted.Index;computed remainder.Index] "Checked text allocation changed its aligned address subtraction."
                    let! pointer=exact 40 0 [computed aligned.Index] "Checked text allocation lost its aligned pointer."
                    let chain=[allocation;address;adjusted;remainder;aligned;pointer]
                    do! require (chain |> List.pairwise |> List.forall(fun (before,after) -> dominates before after))
                            "Checked text returned allocation changed its physical alignment order."
                    return allocation.Index,(computed pointer.Index,bytes+int64 alignment,chain)
                })
        let alignments = alignmentsList |> Map.ofList
        let aligned (allocation:EnvironmentLLVM.Instruction) = if returned then let value,_,_=alignments[allocation.Index] in value else computed allocation.Index
        let branchFor (comparison:EnvironmentLLVM.Instruction) reason =
            rows |> List.filter(fun row -> row.Opcode=2 && row.BranchCondition=Some(computed comparison.Index) && row.Block=comparison.Block)
            |> only reason
        let! sourcePointer =
            match plan.Source,prelude with
            | Some source,None -> Ok (EnvironmentLLVM.Global source.Symbol)
            | None,Some prefix -> Ok prefix.SourcePointer
            | _ -> Error "Checked text has no exact literal or checked-prefix source pointer."
        let! countOperand,extentOperand =
            result {
                match prelude with
                | None ->
                    let! sc = staticCount()
                    return integer plan.CounterBits sc,integer 64 sc
                | Some prefix ->
                    do! require (match plan.CountCarrier.Slot with SettledSlot.Integer(bits,_) -> bits=plan.CounterBits | _ -> false)
                            "Checked text runtime count changed its source-selected cursor carrier."
                    if plan.CounterBits=64 then return prefix.SourceExtent,prefix.SourceExtent
                    else
                        do! require (plan.CounterBits>0 && plan.CounterBits<64)
                                "Checked text runtime count is outside its current extent adaptation profile."
                        let pairs =
                            rows
                            |> List.filter(fun row -> row.Opcode=30 && row.Bits=plan.CounterBits && row.Operands=[prefix.SourceExtent])
                            |> List.collect(fun count ->
                                rows
                                |> List.filter(fun extent ->
                                    extent.Opcode=31 && extent.Bits=64 && extent.Operands=[computed count.Index] &&
                                    (allocations |> List.exists(fun allocation -> isByte allocation && allocation.Operands=[computed extent.Index] && allocation.Alignment=1)))
                                |> List.map(fun extent -> count,extent))
                        let! count,extent=pairs |> only "Checked text runtime snapshot lost its exact source extent/count adaptation."
                        do! require (dominates count extent) "Checked text runtime extent precedes its current count adaptation."
                        return computed count.Index,computed extent.Index
            }
        let closedLoop (guard:EnvironmentLLVM.Instruction) (advance:EnvironmentLLVM.Instruction) required =
            result {
                let header=blocks[guard.Block]
                do! require (header.Successors.Length=2 && header.Terminator=guard.Index) "Checked text loop lost its controlling two-way branch."
                let exit=header.Successors[1]
                do! require (predecessors exit=[header.Index] && dominators[exit].Contains header.Index)
                        "Checked text loop exit has an unaccounted incoming edge."
                let step (pending:int list,seen:Set<int>) =
                    result {
                        match pending with
                        | [] -> return None
                        | block::rest when block=header.Index || seen.Contains block -> return Some(None,(rest,seen))
                        | block::rest ->
                            do! require (block<>exit) "Checked text loop body bypasses its exact completed iteration."
                            let held=blocks[block]
                            do! require (dominators[block].Contains header.Index) "Checked text loop body has an outside entry."
                            if held.Successors.IsEmpty then
                                do! require (instructions[held.Terminator].Opcode=7 && held.Instructions |> List.exists(fun id -> instructions[id].Callee=Some "abort"))
                                        "Checked text loop body has an unsupported early exit."
                            return Some(Some block,(held.Successors@rest,seen.Add block))
                    }
                let! unfolded = unfoldList step ([header.Successors[0]],Set.empty)
                let region = unfolded |> List.choose id |> Set.ofList
                do! require (predecessors header.Index |> List.filter region.Contains = [advance.Block])
                        "Checked text loop has an unaccounted progress backedge."
                for row:EnvironmentLLVM.Instruction in required do
                    do! require (region.Contains row.Block && dominates row advance) "Checked text loop advances before its exact memory effect."
                for block in region do
                    do! require (predecessors block |> List.forall(fun previous -> previous=header.Index || region.Contains previous))
                            "Checked text loop body has an unaccounted incoming edge."
                do! requireAcyclic predecessors "Checked text loop body contains an internal cycle." region
                return exit
            }
        // Snapshot and cursor can both be one byte. Establish the cursor's
        // existing initialization/read/guard/update role before disambiguating.
        let! copyCursor =
            if zeroCount then Ok None
            else
                result {
                    let candidates =
                        rows |> List.filter(fun row ->
                            row.Opcode=28 && row.Operands.Length=2 && row.Operands[0]=integer plan.CounterBits 0L &&
                            (allocations |> List.exists(fun allocation -> row.Operands[1]=computed allocation.Index && allocation.Operands=[integer 64 1L] && allocation.Alignment=1)))
                    let! initial =
                        candidates |> List.filter(fun initial ->
                            let reads=rows |> List.filter(fun row -> row.Opcode=27 && row.Operands=[initial.Operands[1]])
                            rows |> List.exists(fun row ->
                                row.Opcode=42 && row.Comparison=Some 36 && row.Operands.Length=2 &&
                                row.Operands[1]=countOperand && (reads |> List.exists(fun read -> row.Operands[0]=computed read.Index))))
                        |> only "Checked text linker input lost its exact zero cursor initialization."
                    let! cell = allocations |> List.filter(fun row -> initial.Operands[1]=computed row.Index)
                                |> only "Checked text cursor initialization names no exact stack cell."
                    do! require (cell.MemoryType |> Option.exists(fun ty -> ty.IntegerBits=Some plan.CounterBits) && cell.AddressSpace=Some 0u &&
                                 initial.Bits=plan.CounterBits && initial.Alignment=1)
                            "Checked text linker input changed its physical cursor layout."
                    let cellLoads = rows |> List.filter(fun row -> row.Opcode=27 && row.Operands=[computed cell.Index])
                    do! require (cellLoads.Length=2 && cellLoads |> List.forall(fun row -> row.Bits=plan.CounterBits && row.Alignment=1))
                            "Checked text linker input changed its cursor-read inventory."
                    let cellRead value = cellLoads |> List.tryFind(fun row -> value=computed row.Index)
                    let! copyBound =
                        rows |> List.filter(fun row ->
                            row.Opcode=42 && row.Comparison=Some 36 && row.Operands.Length=2 &&
                            (cellRead row.Operands[0]).IsSome && row.Operands[1]=countOperand &&
                            (cellLoads |> List.forall(fun load -> dominators[load.Block].Contains row.Block)))
                        |> only "Checked text copy guard no longer bounds its exact source count."
                    let! copyGuard = branchFor copyBound "Checked text copy comparison lost its exact controlling branch."
                    let! sourceAddress =
                        rows |> List.filter(fun row ->
                            row.Opcode=29 && row.Operands.Length=2 && row.Operands[0]=sourcePointer &&
                            (match row.Operands[1] with
                             | EnvironmentLLVM.Computed index ->
                                 let cast=instructions[index]
                                 cast.Opcode=31 && cast.Bits=64 && cast.Operands.Length=1 && (cellRead cast.Operands.Head).IsSome
                             | _ -> false))
                        |> only "Checked text copy lost its exact source byte address."
                    let indexRead = function
                        | EnvironmentLLVM.Computed index ->
                            let row=instructions[index]
                            if row.Opcode=31 && row.Bits=64 && row.Operands.Length=1 then cellRead row.Operands[0] else None
                        | _ -> None
                    let! index = indexRead sourceAddress.Operands[1] |> need "Checked text source byte address lost its current copy cursor."
                    let! increment = rows |> List.filter(fun row -> row.Opcode=8 && row.Bits=plan.CounterBits && row.Operands=[computed index.Index;integer plan.CounterBits 1L])
                                     |> only "Checked text copy lost its exact unit cursor increment."
                    let! update = rows |> List.filter(fun row -> row.Opcode=28 && row.Operands=[computed increment.Index;computed cell.Index])
                                  |> only "Checked text copy lost its exact cursor update."
                    do! require (update.Bits=plan.CounterBits && update.Alignment=1 && dominates initial copyBound && dominates increment update)
                            "Checked text copy changed its initialization/read/write/progress order."
                    return Some(initial,cell,cellLoads,copyBound,copyGuard,sourceAddress,indexRead,index,increment,update)
                }
        let cursorCell = copyCursor |> Option.map(fun (_,cell,_,_,_,_,_,_,_,_) -> cell.Index)
        let! allocation =
            if empty then Ok None else
            match snapshotHeap with
            | Some row -> Ok (Some row)
            | None -> allocations |> List.filter(fun row -> isByte row && row.Operands=[extentOperand] && row.Alignment=1 && Some row.Index<>cursorCell)
                      |> only "Checked text linker input lost its exact private snapshot allocation." |> Result.map Some
        if not returned then
          for allocation in Option.toList allocation do
            do! require (allocation.AddressSpace=Some 0u) "Checked text private snapshot changed its source address space."
        let copiedExtent (extent:EnvironmentLLVM.Operand) predicate left reason =
            if plan.CounterBits=64 then Ok extent
            else
                rows |> List.filter(fun row ->
                    row.Opcode=30 && row.Bits=plan.CounterBits && row.Operands=[extent] &&
                    (rows |> List.exists(fun comparison ->
                        comparison.Opcode=42 && comparison.Comparison=Some predicate &&
                        comparison.Operands=[left;computed row.Index])))
                |> only (reason+" Extent adaptation.") |> Result.map(fun row -> computed row.Index)
        for prefix in Option.toList prelude do
            let reason="Checked text snapshot construction lost its exact current guard requirement."
            let! allocation=allocation |> need reason
            let! sourceExtent=copiedExtent prefix.SourceExtent 37 countOperand reason
            let! lower =
                rows |> List.filter(fun row ->
                    row.Opcode=42 && row.Comparison=Some 35 &&
                    row.Operands=[countOperand;integer plan.CounterBits 0L] && dominates row allocation)
                |> only reason
            let! lowerBranch=branchFor lower reason
            let lowerBlock=blocks[lowerBranch.Block]
            do! require (lowerBlock.Successors.Length=2) reason
            let offsetBranch=instructions[blocks[lowerBlock.Successors[0]].Terminator]
            let offsetBlock=blocks[offsetBranch.Block]
            do! require (offsetBranch.Opcode=2 && offsetBranch.BranchCondition=Some(integer 1 -1L) &&
                         offsetBlock.Successors.Length=2) reason
            let! upper =
                rows |> List.filter(fun row ->
                    row.Opcode=42 && row.Comparison=Some 37 && row.Block=offsetBlock.Successors[0] &&
                    row.Operands=[countOperand;sourceExtent] && dominates lower row)
                |> only reason
            let! window =
                currentGuardPredicate rows
                    [{Value=integer 1 0L;Predecessor=offsetBlock.Successors[1]}
                     {Value=computed upper.Index;Predecessor=offsetBlock.Successors[0]}]
                    (fun block -> blocks[block].Successors) reason
            let! continuation=blocks[window.Block].Successors |> only reason
            let! predicate =
                currentGuardPredicate rows
                    [{Value=integer 1 0L;Predecessor=lowerBlock.Successors[1]}
                     {Value=computed window.Index;Predecessor=continuation}]
                    (fun block -> blocks[block].Successors) reason
            let! _ = currentGuardRequirement [prefix.ConstructionRequirement] predicate allocation dominates reason
            ()
        let outcomes = if returned then heapAllocations |> List.filter(fun row -> allocation |> Option.forall(fun snapshot -> row.Index<>snapshot.Index)) else allocations |> List.filter(fun row -> row.Alignment=plan.OutcomeAlignment)
        do! require (outcomes.Length=2 && (returned || outcomes |> List.forall(fun row ->
                isByte row && row.Operands=[integer 64 (int64 plan.OutcomeBytes)] && row.AddressSpace=Some 0u)))
                "Checked text linker input changed its source-authorized outcome size, alignment or address space."
        let! copyExit,copyMemory,copyPointerUses,copyDestinations,cellIndex,copyReadIndex,copyWriteIndex =
            if zeroCount then
                Ok ((allocation |> Option.map _.Block),[],[sourcePointer,[]],[],None,None,None)
            else
                result {
                    let! allocation=allocation |> need "Checked text nonempty copy lacks its physical allocation."
                    let! initial,cell,cellLoads,copyBound,copyGuard,sourceAddress,indexRead,index,increment,update =
                        copyCursor |> need "Checked text nonempty copy has no exact cursor role."
                    let! destinationAddress =
                        rows |> List.filter(fun row ->
                            row.Opcode=29 && row.Operands.Length=2 && row.Operands[0]=aligned allocation && indexRead row.Operands[1]=Some index)
                        |> only "Checked text copy lost its matching private destination byte address."
                    do! require ([sourceAddress;destinationAddress] |> List.forall(fun row -> isByte row && row.AddressSpace=Some 0u && row.InBounds=Some true))
                            "Checked text copy changed its exact octet addresses."
                    let! read = rows |> List.filter(fun row -> row.Opcode=27 && row.Operands=[computed sourceAddress.Index])
                                |> only "Checked text copy lost its exact source load."
                    let! copied = rows |> List.filter(fun row -> row.Opcode=28 && row.Operands=[computed read.Index;computed destinationAddress.Index])
                                  |> only "Checked text copy lost its exact source-byte store."
                    do! require (read.Bits=8 && copied.Bits=8 && read.Alignment=1 && copied.Alignment=1)
                            "Checked text copy changed byte width or alignment."
                    do! require (dominates allocation initial && dominates copyBound read && dominates read copied && dominates copied update)
                            "Checked text copy changed its initialization/read/write/progress order."
                    for prefix in Option.toList prelude do
                        let guardedAccess (access:EnvironmentLLVM.Instruction) extent reason =
                            result {
                                let! upperExtent=copiedExtent extent 36 (computed index.Index) reason
                                let! lower =
                                    rows |> List.filter(fun row ->
                                        row.Opcode=42 && row.Comparison=Some 35 &&
                                        row.Operands=[computed index.Index;integer plan.CounterBits 0L] &&
                                        dominates index row && dominates row access)
                                    |> List.filter(fun row ->
                                        let block=blocks[row.Block]
                                        block.Successors.Length=2 &&
                                        instructions[block.Terminator].BranchCondition=Some(computed row.Index) &&
                                        (rows |> List.exists(fun upper ->
                                            upper.Opcode=42 && upper.Comparison=Some 36 &&
                                            upper.Block=block.Successors[0] &&
                                            upper.Operands=[computed index.Index;upperExtent])))
                                    |> only (reason+" Lower comparison.")
                                let! lowerBranch=branchFor lower reason
                                let lowerBlock=blocks[lowerBranch.Block]
                                do! require (lowerBlock.Successors.Length=2) reason
                                let! upper =
                                    rows |> List.filter(fun row ->
                                        row.Opcode=42 && row.Comparison=Some 36 && row.Block=lowerBlock.Successors[0] &&
                                        row.Operands=[computed index.Index;upperExtent])
                                    |> only (reason+" Upper comparison.")
                                let! predicate =
                                    currentGuardPredicate rows
                                        [{Value=integer 1 0L;Predecessor=lowerBlock.Successors[1]}
                                         {Value=computed upper.Index;Predecessor=lowerBlock.Successors[0]}]
                                        (fun block -> blocks[block].Successors) reason
                                return! currentGuardRequirement prefix.AccessRequirements predicate access dominates reason
                            }
                        let! readRequirement =
                            guardedAccess read prefix.SourceExtent
                                "Checked text source read lost its exact current bound requirement."
                        let! writeRequirement =
                            guardedAccess copied extentOperand
                                "Checked text destination write lost its exact current bound requirement."
                        do! require (readRequirement.Index<>writeRequirement.Index)
                                "Checked text source and destination share a bound requirement."
                    let! exit = closedLoop copyGuard update [read;copied]
                    let memory = cellLoads @ [initial;update;read;copied]
                    let uses =
                        [ computed cell.Index,([initial.Index;update.Index] @ (cellLoads |> List.map(fun row -> row.Index)))
                          computed sourceAddress.Index,[read.Index]
                          computed destinationAddress.Index,[copied.Index]
                          sourcePointer,[sourceAddress.Index] ]
                    return Some exit,memory,uses,[destinationAddress.Index],Some cell.Index,Some read.Index,Some copied.Index
                }
        let! scanIndex =
            rows |> List.filter(fun row ->
                row.Opcode=44 && row.Bits=64 && row.PhiIncoming.Length=2 &&
                (row.PhiIncoming |> List.exists(fun incoming -> incoming.Value=integer 64 0L)))
            |> only "Checked text validator lost its exact zero-based scan cursor."
        let! scanStep = rows |> List.filter(fun row -> row.Opcode=8 && row.Bits=64 && row.Operands=[computed scanIndex.Index;integer 64 1L])
                        |> only "Checked text validator lost its exact unit scan increment."
        let! scanSeed = scanIndex.PhiIncoming |> List.filter(fun incoming -> incoming.Value=integer 64 0L)
                        |> only "Checked text validator lost its exact zero scan entry."
        let entry =
            match copyExit with
            | Some exit -> scanSeed.Predecessor=exit && dominators[scanIndex.Block].Contains exit
            | None -> empty && dominators[scanIndex.Block].Contains scanSeed.Predecessor &&
                      (predecessors scanIndex.Block |> List.filter((<>) scanStep.Block))=[scanSeed.Predecessor]
        do! require (scanIndex.PhiIncoming |> List.exists(fun incoming -> incoming.Value=computed scanStep.Index && incoming.Predecessor=scanStep.Block) && entry)
                "Checked text validator starts before its complete private snapshot copy."
        let! scanBound =
            rows |> List.filter(fun row ->
                row.Opcode=42 && row.Comparison=Some 40 && row.Operands=[computed scanIndex.Index;extentOperand])
            |> only "Checked text validator guard no longer bounds its exact snapshot extent."
        let! scanGuard = branchFor scanBound "Checked text validator span comparison lost its exact controlling branch."
        do! require (scanBound.Block=scanIndex.Block) "Checked text validator uses a guard outside its current scan header."
        let snapshotPointer = allocation |> Option.map aligned |> Option.defaultValue EnvironmentLLVM.NullPointer
        let! scanAddress = rows |> List.filter(fun row -> row.Opcode=29 && row.Operands=[snapshotPointer;computed scanIndex.Index])
                           |> only "Checked text validator byte address is not its exact private snapshot/current scan cursor."
        let! scanRead = rows |> List.filter(fun row -> row.Opcode=27 && row.Operands=[computed scanAddress.Index])
                        |> only "Checked text validator lost its exact single-byte scan read."
        do! require (isByte scanAddress && scanAddress.AddressSpace=Some 0u && scanAddress.InBounds=Some true && scanRead.Bits=8 && scanRead.Alignment=1 &&
                     dominates scanBound scanAddress && dominates scanAddress scanRead)
                "Checked text validator reads outside its exact guarded octet span."
        let! scanExit = closedLoop scanGuard scanStep [scanRead]
        let! state =
            rows |> List.filter(fun row ->
                row.Opcode=44 && row.Bits=8 && row.Block=scanIndex.Block && row.PhiIncoming.Length=2 &&
                (row.PhiIncoming |> List.exists(fun incoming -> incoming.Predecessor=scanSeed.Predecessor && incoming.Value=integer 8 0L)))
            |> only "Checked text validator lost its exact initial automaton state."
        let! valid = rows |> List.filter(fun row -> row.Opcode=42 && row.Comparison=Some 32 && row.Operands=[computed state.Index;integer 8 0L] && row.Block=scanExit)
                     |> only "Checked text outcomes are not selected by their exact completed validator state."
        let! decision = branchFor valid "Checked text completed validator has no exact outcome branch."
        let tagStore tag =
            rows |> List.filter(fun row ->
                row.Opcode=28 && row.Operands.Length=2 && row.Operands[0]=integer 8 tag &&
                (outcomes |> List.exists(fun allocation -> row.Operands[1]=aligned allocation)))
            |> only "Checked text outcome lost its exact native case tag store."
        let! someTag = tagStore 1L
        let! noneTag = tagStore 0L
        let someAllocation = outcomes |> List.find(fun row -> someTag.Operands[1]=aligned row)
        let noneAllocation = outcomes |> List.find(fun row -> noneTag.Operands[1]=aligned row)
        do! require (someAllocation.Index<>noneAllocation.Index && someTag.Alignment=1 && noneTag.Alignment=1 &&
                     blocks[decision.Block].Successors=[someTag.Block;noneTag.Block] && dominates someAllocation someTag && dominates noneAllocation noneTag)
                "Checked text native tags/instances changed their exact validator-controlled cases."
        let descriptor (allocation:EnvironmentLLVM.Instruction) extent value =
            [ [0],computed allocation.Index;[1],aligned allocation;[2],integer 64 0L;[3;0],extent;[4;0],integer 64 1L ]
            |> List.forall(fun (path,expected) -> EnvironmentLLVM.field path value=Some expected)
        let emptyDescriptor = EnvironmentLLVM.Aggregate [EnvironmentLLVM.NullPointer;EnvironmentLLVM.NullPointer;integer 64 0L;EnvironmentLLVM.Aggregate[integer 64 0L];EnvironmentLLVM.Aggregate[integer 64 1L]]
        let! payloadAddress = rows |> List.filter(fun row -> row.Opcode=29 && row.Operands=[aligned someAllocation;integer 32 8L])
                              |> only "Checked text Some payload lost its exact native union offset."
        let! payloadStore =
            rows |> List.filter(fun row ->
                row.Opcode=28 && row.Operands.Length=2 && row.Operands[1]=computed payloadAddress.Index &&
                (if empty then row.Operands[0]=emptyDescriptor else allocation |> Option.exists(fun alloc -> descriptor alloc extentOperand row.Operands[0])))
            |> only "Checked text Some payload is not its exact copied snapshot descriptor."
        do! require (isByte payloadAddress && isDescriptor payloadStore && payloadStore.Alignment=1 && payloadStore.Block=someTag.Block && dominates someTag payloadStore)
                "Checked text descriptor store changed its case or physical layout."
        let! mergedResult =
            rows |> List.filter(fun row ->
                row.Opcode=44 && row.PhiIncoming.Length=2 &&
                (row.PhiIncoming |> List.exists(fun incoming -> incoming.Predecessor=someTag.Block && descriptor someAllocation (integer 64 (int64 plan.OutcomeBytes)) incoming.Value)) &&
                (row.PhiIncoming |> List.exists(fun incoming -> incoming.Predecessor=noneTag.Block && descriptor noneAllocation (integer 64 (int64 plan.OutcomeBytes)) incoming.Value)))
            |> only "Checked text native result lost its exact per-case descriptor merge."
        let helperRows,helperResult = rows,mergedResult
        let! helperReturn,helperFailureFree,consumer,consumerResult =
            match plan.Returned with
            | None -> Ok (None,None,fn,mergedResult)
            | Some(_,caller,_) ->
                result {
                    let! returned = rows |> List.filter(fun row -> row.Opcode=1)
                                    |> only "Checked text returned helper lost its unique descriptor return."
                    do! require (returned.Operands=[computed mergedResult.Index])
                            "Checked text helper returns a different descriptor."
                    let frees = rows |> List.filter(fun row -> row.Callee=Some "free" || row.CallTarget=Some(EnvironmentLLVM.Global "free"))
                    let! free =
                        if empty then
                            result {
                                do! require frees.IsEmpty "Checked text empty returned helper acquired a backing release."
                                return None
                            }
                        else
                            result {
                                let! free=frees |> only "Checked text returned helper lost its unique failure snapshot free."
                                let! alloc = allocation |> need "Checked text returned helper lacks its snapshot allocation."
                                do! require (free.Callee=Some "free" && free.CallTarget=Some(EnvironmentLLVM.Global "free") &&
                                             free.Operands=[computed alloc.Index] && signature ["ptr"] "void" free &&
                                             free.Block=noneTag.Block && dominates free noneAllocation)
                                        "Checked text helper failure does not free its exact allocated snapshot before the None carrier."
                                return Some free
                            }
                    let calls = image.Functions |> List.collect(fun owner -> owner.Instructions |> List.filter(fun row ->
                        row.Callee=Some fn.Symbol || row.CallTarget=Some(EnvironmentLLVM.Global fn.Symbol)) |> List.map(fun row -> owner,row))
                    let! owner,call = calls |> only "Checked text returned helper requires one exact lowered application."
                    do! require (owner.Symbol=caller && owner.ParameterCount=0 && owner.CallingConvention=0u && not owner.Variadic &&
                                 call.Callee=Some fn.Symbol && call.CallTarget=Some(EnvironmentLLVM.Global fn.Symbol) &&
                                 call.Operands.IsEmpty && signature [] fn.Result.Spelling call &&
                                 not(List.contains fn.Symbol image.GlobalReferences))
                            "Checked text returned helper changed its exact closed caller or ABI."
                    do! require (image.Functions |> List.forall(fun owner -> owner.Instructions |> List.forall(fun row ->
                            not(row.Operands |> List.exists(containsOperand (EnvironmentLLVM.Global fn.Symbol))) &&
                            (row.CallTarget |> Option.forall(fun target ->
                                not(containsOperand (EnvironmentLLVM.Global fn.Symbol) target) || owner.Symbol=caller && row=call)))))
                            "Checked text returned helper address escaped its exact direct application."
                    return Some returned,free,owner,call
                }
        // Instruction ordinals are function-local. The caller receives only the
        // returned descriptor, never any recalled helper SSA.
        let rows = consumer.Instructions
        let instructions = rows |> List.map(fun row -> row.Index,row) |> Map.ofList
        let blocks = consumer.ControlFlow |> List.map(fun row -> row.Index,row) |> Map.ofList
        let! _,_,dominators = observedDominators consumer
        let dominates (before:EnvironmentLLVM.Instruction) (after:EnvironmentLLVM.Instruction) =
            dominators[after.Block].Contains before.Block && (before.Block<>after.Block || before.Index<after.Index)
        let branchFor (comparison:EnvironmentLLVM.Instruction) reason =
            rows |> List.filter(fun row -> row.Opcode=2 && row.BranchCondition=Some(computed comparison.Index) && row.Block=comparison.Block) |> only reason
        let resultPointer = EnvironmentLLVM.Extract(computed consumerResult.Index,[1])
        let tagReads = rows |> List.filter(fun row -> row.Opcode=27 && row.Operands=[resultPointer])
        do! require (tagReads.Length=2 && tagReads |> List.forall(fun row -> row.Bits=8 && row.Alignment=1))
                "Checked text native case-reader inventory changed."
        let! someTest =
            rows |> List.filter(fun row ->
                row.Opcode=42 && row.Comparison=Some 32 && row.Operands.Length=2 && row.Operands[1]=integer 8 1L &&
                (tagReads |> List.exists(fun read -> row.Operands[0]=computed read.Index)))
            |> only "Checked text native string read lost its exact Some-tag test."
        let! someBranch = branchFor someTest "Checked text native Some-tag test lost its controlling branch."
        let someBlock = blocks[someBranch.Block].Successors.Head
        let resultExtracts = rows |> List.filter(fun row -> row.Opcode=53 && row.Operands=[computed consumerResult.Index])
        let projected = rows |> List.filter(fun row -> row.Opcode=29 && row.Operands=[resultPointer;integer 32 8L])
        let! projection, payloadRead, lengthExtract, someResult =
            match plan.SomeConstant with
            | Some value ->
                result {
                    do! require (projected.IsEmpty && resultExtracts.Length=2)
                            "Checked text literal Some result acquired an unsupported payload read."
                    return None,None,None,integer plan.ResultBits value
                }
            | None ->
                result {
                    do! require (resultExtracts.Length=(if returned then 5 else 3) && plan.ResultBits=64) "Checked text native outcome descriptor has an extra or missing field read."
                    let! address = projected |> only "Checked text native string projection lost its exact selected payload offset."
                    let! read = rows |> List.filter(fun row -> row.Opcode=27 && row.Operands=[computed address.Index])
                                |> only "Checked text native string projection lost its exact descriptor load."
                    do! require (isByte address && isDescriptor read && read.Alignment=1)
                            "Checked text native string projection changed its descriptor layout."
                    do! require (someBlock=read.Block && dominates someTest read)
                            "Checked text native payload read is outside its exact Some case."
                    let! length = rows |> List.filter(fun row -> row.Opcode=53 && row.Bits=64 && row.Operands=[computed read.Index])
                                  |> only "Checked text native string descriptor lost its exact extent extraction."
                    do! require (dominates read length) "Checked text native string extent precedes its source payload read."
                    return Some address,Some read,Some length,EnvironmentLLVM.Extract(computed read.Index,[3;0])
                }
        let! returnedScalar =
            rows |> List.filter(fun row ->
                row.Opcode=44 && row.Bits=plan.ResultBits && row.PhiIncoming.Length=2 &&
                (row.PhiIncoming |> List.exists(fun incoming -> incoming.Value=someResult && incoming.Predecessor=someBlock)) &&
                (row.PhiIncoming |> List.exists(fun incoming -> incoming.Value=integer plan.ResultBits plan.NoneConstant)))
            |> only "Checked text native result lost its exact source case-arm result correspondence."
        for prefix in Option.toList prelude do
            let reason="Checked text None case lost its exact current tag assertion."
            let! noneTest =
                rows |> List.filter(fun row ->
                    row.Opcode=42 && row.Comparison=Some 32 && row.Operands.Length=2 &&
                    row.Operands[1]=integer 8 0L &&
                    (tagReads |> List.exists(fun read -> row.Operands[0]=computed read.Index)))
                |> only reason
            let! noneBranch=branchFor noneTest reason
            let noneBlock=blocks[noneBranch.Block]
            do! require (noneBlock.Successors.Length=2 &&
                         blocks[someBranch.Block].Successors[1]=noneBlock.Index) reason
            let! predicate =
                currentGuardPredicate rows
                    [{Value=integer 1 -1L;Predecessor=noneBlock.Successors[0]}
                     {Value=integer 1 0L;Predecessor=noneBlock.Successors[1]}]
                    (fun block -> blocks[block].Successors) reason
            let continuation=instructions[blocks[prefix.NoneRequirement.Block].Terminator]
            let! assertion=currentGuardRequirement [prefix.NoneRequirement] predicate continuation dominates reason
            let noneIncoming =
                returnedScalar.PhiIncoming |> List.filter(fun incoming ->
                    incoming.Value=integer plan.ResultBits plan.NoneConstant)
            do! require
                    (noneIncoming=[{Value=integer plan.ResultBits plan.NoneConstant;Predecessor=assertion.Block}] &&
                     blocks[assertion.Block].Successors=[returnedScalar.Block]) reason
        if prelude.IsNone then
            do! require (rows |> List.filter(fun row -> row.Opcode=1 && row.Operands=[computed returnedScalar.Index]) |> List.length=1)
                    "Checked text native case-arm value escaped its exact scalar return."
        let! returnedEvidence,callerFrees =
            match plan.Returned with
            | None -> Ok (None,[])
            | Some(lifetime,_,capacity) ->
                result {
                    let! read=payloadRead |> need "Checked text returned Some arm lost its payload descriptor."
                    let! scalar=lengthExtract |> need "Checked text returned Some arm lost its scalar extraction."
                    let frees = rows |> List.filter(fun row -> row.Callee=Some "free" || row.CallTarget=Some(EnvironmentLLVM.Global "free"))
                    do! require (frees.Length=(if empty then 2 else 3) && frees |> List.forall(fun row ->
                            row.Callee=Some "free" && row.CallTarget=Some(EnvironmentLLVM.Global "free") && signature ["ptr"] "void" row))
                            "Checked text returned caller changed its complete free inventory or ABI."
                    let! backing =
                        if empty then Ok None else
                        frees |> List.filter(fun row -> row.Operands=[EnvironmentLLVM.Extract(computed read.Index,[0])])
                        |> only "Checked text returned caller lost its exact allocated backing free." |> Result.map Some
                    let carriers = frees |> List.filter(fun row -> row.Operands=[EnvironmentLLVM.Extract(computed consumerResult.Index,[0])])
                    do! require (carriers.Length=2) "Checked text returned caller lost its exact allocated carrier frees."
                    let! someCarrier = carriers |> List.filter(fun row -> row.Block=someBlock)
                                       |> only "Checked text returned caller lost its Some carrier free."
                    let! noneCarrier = carriers |> List.filter(fun row -> row.Index<>someCarrier.Index)
                                       |> only "Checked text returned caller lost its None carrier free."
                    let! noneResult = returnedScalar.PhiIncoming |> List.filter(fun incoming -> incoming.Value=integer plan.ResultBits plan.NoneConstant)
                                      |> only "Checked text returned None scalar lost its exact source arm."
                    do! require ((match backing with
                                  | Some backing -> backing.Block=someBlock && dominates scalar backing && dominates backing someCarrier
                                  | None -> empty && dominates scalar someCarrier) &&
                                 someCarrier.Index<blocks[someBlock].Terminator && noneCarrier.Block=noneResult.Predecessor &&
                                 noneCarrier.Index<blocks[noneCarrier.Block].Terminator && noneCarrier.Block<>someBlock &&
                                 rows |> List.forall(fun row -> row.Callee<>Some "malloc" && row.CallTarget<>Some(EnvironmentLLVM.Global "malloc")))
                            "Checked text returned cleanup does not follow scalar extraction, backing retirement and carrier retirement on its exact arms."
                    let! noneBlock =
                        match blocks[someBranch.Block].Successors with
                        | _ :: tail -> tail |> only "Checked text returned Some branch lost its exact fallback successor."
                        | [] -> Error "Environment artifact correspondence: Checked text returned Some branch lost its exact fallback successor."
                    let carrierUses =
                        tagReads @ resultExtracts @ Option.toList projection @ [read] @
                        (rows |> List.filter(fun row -> row.Opcode=53 && row.Operands=[computed read.Index]))
                    do! require (carrierUses |> List.forall(fun operation ->
                            if dominators[operation.Block].Contains someBlock then dominates operation someCarrier
                            elif dominators[operation.Block].Contains noneBlock then dominates operation noneCarrier
                            else dominates operation someCarrier && dominates operation noneCarrier))
                            "Checked text returned carrier use does not precede its arm retirement."
                    let snapshotBytes=allocation |> Option.map(fun allocation -> let _,bytes,_=alignments[allocation.Index] in bytes) |> Option.defaultValue 0L
                    let carrierBytes=outcomes |> List.map(fun row -> let _,bytes,_=alignments[row.Index] in bytes)
                    let maximum=carrierBytes |> List.map((+) snapshotBytes) |> List.max
                    do! require (maximum<=capacity) "Checked text physical allocator requests exceed the declared capacity."
                    let! hRet = helperReturn |> need "Checked text returned helper lacks its descriptor return."
                    return Some {SourceApplication=NodeId.value lifetime.Application;SourceActual=NodeId.value lifetime.Actual
                                 SourceImplementation=NodeId.value lifetime.Implementation;SourceCaller=NodeId.value lifetime.Caller
                                 SourceSomeUse=NodeId.value lifetime.SomeUse;SourceNoneUse=NodeId.value lifetime.NoneUse
                                 SourceSomeBackingRetirement=NodeId.value lifetime.SomeBackingRetirement
                                 SourceSomeCarrierRetirement=NodeId.value lifetime.SomeCarrierRetirement
                                 SourceNoneCarrierRetirement=NodeId.value lifetime.NoneCarrierRetirement
                                 Caller=consumer.Symbol;Call=consumerResult.Index;HelperReturn=hRet.Index
                                 SnapshotPhysicalBytes=snapshotBytes;CarrierPhysicalBytes=carrierBytes
                                 LogicalMaximumLiveBytes=lifetime.MaximumLiveBytes;DeclaredCapacity=capacity;MaximumPhysicalRequestedBytes=maximum
                                 HelperFailureFree=helperFailureFree |> Option.map _.Index;SomeBackingFree=backing |> Option.map _.Index
                                 SomeCarrierFree=someCarrier.Index;NoneCarrierFree=noneCarrier.Index},frees
                }
        let expectedMemory =
            (if returned then [] else allocations @ copyMemory @ [scanRead;someTag;noneTag;payloadStore]) @ Option.toList payloadRead @ tagReads
        let observedMemory = rows |> List.filter(fun row -> row.Opcode=26 || row.Opcode=27 || row.Opcode=28)
        let checkedMemoryIds=expectedMemory |> List.map _.Index |> Set.ofList
        do! require (checkedMemoryIds.Count=expectedMemory.Length && (Set.intersect checkedMemoryIds preludeIds |> Set.isEmpty))
                "Checked text and prelude memory roles overlap or duplicate a physical operation."
        let completeMemory=preludeMemory@expectedMemory
        do! require (observedMemory.Length=completeMemory.Length &&
                     (observedMemory |> List.map _.Index |> Set.ofList)=(completeMemory |> List.map _.Index |> Set.ofList))
                "Checked text linker input contains an omitted or unaccounted memory operation."
        let descriptorInserts (inventory:EnvironmentLLVM.Instruction list) root =
            inventory |> List.filter(fun row -> row.Opcode=54 && row.Operands |> List.exists(containsOperand root))
        let snapshotDescriptor = allocation |> Option.map(fun allocation -> descriptorInserts helperRows (computed allocation.Index)) |> Option.defaultValue []
        let someDescriptor,noneDescriptor = descriptorInserts helperRows (computed someAllocation.Index),descriptorInserts helperRows (computed noneAllocation.Index)
        do! require (snapshotDescriptor.Length=(if empty then 0 else 5) && someDescriptor.Length=5 && noneDescriptor.Length=5)
                "Checked text native descriptor construction inventory changed."
        let mutable pointerUses=[]
        let closed inventory root allowed =
            result {
                pointerUses <- pointerUses@[root,allowed]
                let! sharedOpt =
                    prelude |> mapOption(fun prefix ->
                        result {
                            let matches=prefix.PointerUses |> List.filter(fun (held,_) -> held=root)
                            do! require (matches.Length<=1 && (matches.IsEmpty || root=prefix.SourcePointer))
                                    "Checked text and prelude share an unowned pointer role."
                            return matches |> List.collect snd
                        })
                let shared = sharedOpt |> Option.defaultValue []
                let all=shared@allowed
                do! require (prelude.IsNone || all.Length=(all |> Set.ofList).Count)
                        "Checked text and prelude duplicate a shared pointer consumer."
                for row:EnvironmentLLVM.Instruction in inventory do
                    if row.Operands @ (row.PhiIncoming |> List.map _.Value) @ Option.toList row.CallTarget |> List.exists(containsOperand root) then
                        do! require (List.contains row.Index all) "Checked text pointer escaped its exact source-owned memory/use inventory."
            }
        let indices (items:EnvironmentLLVM.Instruction list) = items |> List.map(fun row -> row.Index)
        if empty then
            // Constants have no instruction identity. Close the complete
            // aggregate and its actual null fields, not a fabricated pointer.
            let operands (row:EnvironmentLLVM.Instruction) = row.Operands @ (row.PhiIncoming |> List.map _.Value) @ Option.toList row.CallTarget
            do! require (helperRows |> List.collect operands |> List.filter((=) emptyDescriptor) |> List.length=1)
                    "Checked text empty snapshot lost its unique canonical descriptor construction."
            for row in helperRows do
                if operands row |> List.exists(containsOperand EnvironmentLLVM.NullPointer) then
                    do! require ((row.Index=payloadStore.Index && row.Operands=[emptyDescriptor;computed payloadAddress.Index]) ||
                                 (row.Index=scanAddress.Index && row.Operands=[EnvironmentLLVM.NullPointer;computed scanIndex.Index]))
                            "Checked text empty descriptor acquired an unrelated null operand or escape."
            do! require (rows |> List.forall(fun row -> operands row |> List.forall(containsOperand EnvironmentLLVM.NullPointer >> not)))
                    "Checked text empty descriptor acquired a caller null operand or foreign absence."
        for root,uses in copyPointerUses do do! closed helperRows root uses
        let ownedAllocation (allocation:EnvironmentLLVM.Instruction) descriptor direct =
            result {
                if returned then
                    let pointer,_,chain=alignments[allocation.Index]
                    let address,adjusted,remainder,subtraction,alignedPointer=chain[1],chain[2],chain[3],chain[4],chain[5]
                    let alignedDescriptor=descriptorInserts helperRows pointer
                    let snapshot=snapshotHeap |> Option.exists(fun row -> row.Index=allocation.Index)
                    let failure=if snapshot then helperFailureFree |> Option.map _.Index |> Option.toList else []
                    let aggregateUse=if snapshot then [payloadStore.Index] else [helperResult.Index]
                    do! closed helperRows (computed allocation.Index) ([address.Index] @ indices descriptor @ failure @ aggregateUse)
                    do! closed helperRows (computed address.Index) [adjusted.Index]
                    do! closed helperRows (computed adjusted.Index) [remainder.Index;subtraction.Index]
                    do! closed helperRows (computed remainder.Index) [subtraction.Index]
                    do! closed helperRows (computed subtraction.Index) [alignedPointer.Index]
                    do! closed helperRows pointer (direct @ indices alignedDescriptor @ aggregateUse)
                else do! closed helperRows (computed allocation.Index) (direct @ indices descriptor)
            }
        for allocation in Option.toList allocation do
            do! ownedAllocation allocation snapshotDescriptor (copyDestinations @ [scanAddress.Index;payloadStore.Index])
        do! ownedAllocation someAllocation someDescriptor [someTag.Index;payloadAddress.Index;helperResult.Index]
        do! ownedAllocation noneAllocation noneDescriptor [noneTag.Index;helperResult.Index]
        do! closed helperRows (computed scanAddress.Index) [scanRead.Index]
        do! closed helperRows (computed payloadAddress.Index) [payloadStore.Index]
        if returned then
            let expected=allocations @ copyMemory @ [scanRead;someTag;noneTag;payloadStore]
            let actual=helperRows |> List.filter(fun row -> row.Opcode=26 || row.Opcode=27 || row.Opcode=28)
            do! require ((indices expected |> Set.ofList)=(indices actual |> Set.ofList) && expected.Length=actual.Length)
                    "Checked text returned helper contains an omitted or unaccounted memory operation."
            let! hRet = helperReturn |> need "Checked text returned helper lacks its descriptor return."
            do! closed helperRows (computed helperResult.Index) [hRet.Index]
            let observed=image.Functions |> List.collect(fun owner -> owner.Instructions |> List.choose(fun row ->
                if row.Callee=Some "malloc" || row.Callee=Some "free" || row.CallTarget=Some(EnvironmentLLVM.Global "malloc") || row.CallTarget=Some(EnvironmentLLVM.Global "free") then Some(owner.Symbol,row.Index) else None)) |> Set.ofList
            let expected=([for row in heapAllocations -> fn.Symbol,row.Index] @ [for row in Option.toList helperFailureFree -> fn.Symbol,row.Index] @ [for row in callerFrees -> consumer.Symbol,row.Index]) |> Set.ofList
            do! require (observed=expected) "Checked text returned image changed its complete malloc/free census."
        let projectionUses = projection |> Option.toList |> indices
        do! closed rows (computed consumerResult.Index) (projectionUses @ indices resultExtracts @ indices tagReads @ indices callerFrees)
        do! closed rows resultPointer (projectionUses @ indices tagReads)
        match projection,payloadRead,lengthExtract with
        | Some address,Some read,Some _ ->
            let extracts=rows |> List.filter(fun row -> row.Opcode=53 && row.Operands=[computed read.Index])
            do! require (extracts.Length=(if returned && not empty then 2 else 1)) "Checked text payload descriptor field-read inventory changed."
            do! closed rows (computed address.Index) [read.Index]
            do! closed rows (computed read.Index) (indices extracts @ [returnedScalar.Index] @ indices callerFrees)
        | None,None,None -> ()
        | _ -> return! Error "Checked text native source projection evidence is incomplete."
        let! library = System.Diagnostics.Process.GetCurrentProcess().Modules |> Seq.cast<System.Diagnostics.ProcessModule>
                       |> Seq.filter(fun row -> row.ModuleName.StartsWith("libLLVM",System.StringComparison.Ordinal)) |> Seq.toList
                       |> only "Checked text observer lacks its unique actual LLVM library identity."
        let! checkerSha256 = hashFile typeof<CheckedTextLoweredEvidence>.Assembly.Location
        let! observerLibrarySha256 = hashFile library.FileName
        let evidence =
            {
                BitcodeSha256 = image.Sha256
                DataLayout = image.DataLayout
                SourceBytesSha256 =
                    sourceBytes |> Option.map(fun bytes ->
                        System.Security.Cryptography.SHA256.HashData(Array.ofList bytes) |> System.Convert.ToHexString)
                Function = fn.Symbol
                SourceOwner = NodeId.value plan.Owner
                SourceValidator = NodeId.value plan.Validator
                SourceSnapshot = NodeId.value plan.Snapshot
                SourceRetirement = NodeId.value plan.Retirement
                SourceSuccess = NodeId.value plan.Success
                SourceFailure = NodeId.value plan.Failure
                Count = plan.Count
                RuntimeExtent =
                    match prelude,extentOperand with
                    | Some _,EnvironmentLLVM.Computed index -> Some index
                    | _ -> None
                OutcomeBytes = plan.OutcomeBytes
                OutcomeAlignment = plan.OutcomeAlignment
                Allocation = allocation |> Option.map _.Index
                IndexCell = cellIndex
                CopyRead = copyReadIndex
                CopyWrite = copyWriteIndex
                ValidatorRead = Some scanRead.Index
                OutcomeAllocations = outcomes |> List.map _.Index
                TagStores = [someTag.Index;noneTag.Index]
                PayloadStore = Some payloadStore.Index
                TagReads = tagReads |> List.map _.Index
                PayloadRead = payloadRead |> Option.map _.Index
                Returned = returnedEvidence
                ClosedPointers = prelude.IsNone
                CheckerSha256 = checkerSha256
                ObserverLibrarySha256 = observerLibrarySha256
            }
        let backedges =
            [scanStep.Block,scanGuard.Block] @
            (copyCursor |> Option.map(fun (_,_,_,_,guard,_,_,_,_,advance) -> advance.Block,guard.Block) |> Option.toList)
        let! adaptations =
            match prelude,copyCursor with
            | Some prefix,Some(_,_,_,_,_,sourceAddress,_,current,_,_) ->
                result {
                    let cast value =
                        match value with
                        | EnvironmentLLVM.Computed index -> Ok instructions[index]
                        | _ -> Error "Checked text runtime adaptation lost its exact instruction."
                    let bound predicate left right =
                        rows |> List.filter(fun row ->
                            row.Opcode=30 && row.Bits=plan.CounterBits && row.Operands=[right] &&
                            (rows |> List.exists(fun comparison -> comparison.Opcode=42 && comparison.Comparison=Some predicate && comparison.Operands=[left;computed row.Index])))
                        |> only "Checked text runtime bound lost its exact extent adaptation."
                    let! destinationAddress=copyDestinations |> only "Checked text runtime copy lost its unique destination address."
                    let! c1 = cast countOperand
                    let! c2 = cast extentOperand
                    let! c3 = cast sourceAddress.Operands[1]
                    let! c4 = cast instructions[destinationAddress].Operands[1]
                    let! b1 = bound 37 countOperand prefix.SourceExtent
                    let! b2 = bound 36 (computed current.Index) prefix.SourceExtent
                    let! b3 = bound 36 (computed current.Index) extentOperand
                    return [c1;c2;c3;c4;b1;b2;b3]
                }
            | None,_ -> Ok []
            | _ -> Error "Checked text runtime adaptations lack their complete source copy."
        return {Evidence=evidence;ScalarResult=returnedScalar;Memory=expectedMemory;PointerUses=pointerUses;Backedges=backedges;Adaptations=adaptations}
    }
    |> Result.mapError (fun reason -> "Checked text lowered correspondence: " + reason)

let verifyCheckedTextBitcode path (plan:CheckedTextPlan) : Result<CheckedTextLoweredEvidence,string> =
    verifyCheckedTextCore path None plan |> Result.map _.Evidence

type SnapshotIdentity =
    {
        View: NodeId
        Copy: NodeId
        Allocation: NodeId
        IndexCell: NodeId
        Count: int64
        Function: string
        Write: NodeId
        WriteSymbol: string
        Fd: int64
    }

type private StaticSnapshotPlan =
    private
        {
            Source: SnapshotSourceObject
            Identity: SnapshotIdentity
            Memory: MemRefOp list
            Sites: Set<NodeId>
            Claims: Map<string, ObligationInfo>
            Buffers: Map<NodeId, SSA>
            Global: MLIROp
            CounterBits: int
        }

type private DynamicSnapshotPlan = {
    Source: MemoryArrayAllocationWitness
    Allocation: MemoryArrayAllocationWitness
    Copy: MemoryArrayCopyWitness
    View: MemoryStringViewWitness
    Write: IntrinsicWriteCall
    Function: string
    Owner: NodeId
    Count: SSA
    TrueCount: int64
    FalseCount: int64
    Minimum: bigint
    Maximum: bigint
    Fill: MemoryArrayAccessWitness
    FillCell: NodeId
    CopyCell: NodeId
    Memory: MemRefOp list
    Sites: Set<NodeId>
    Claims: Map<string, ObligationInfo>
    Buffers: Map<NodeId, SSA>
    Symbol: string
    Fd: int64
}

type SnapshotPlan = private StaticSnapshot of StaticSnapshotPlan | DynamicZeroSnapshot of DynamicSnapshotPlan

let snapshotSource = function StaticSnapshot plan -> Some plan.Source | DynamicZeroSnapshot _ -> None
let snapshotIdentity = function StaticSnapshot plan -> Some plan.Identity | DynamicZeroSnapshot _ -> None
let snapshotWrite = function StaticSnapshot plan -> plan.Identity.Write | DynamicZeroSnapshot plan -> plan.Write.Site
let snapshotMemory = function StaticSnapshot plan -> plan.Memory | DynamicZeroSnapshot plan -> plan.Memory
let snapshotSites = function StaticSnapshot plan -> plan.Sites | DynamicZeroSnapshot plan -> plan.Sites
let snapshotClaims = function StaticSnapshot plan -> plan.Claims | DynamicZeroSnapshot plan -> plan.Claims
let snapshotBuffer plan id =
    match plan with StaticSnapshot plan -> plan.Buffers.TryFind id | DynamicZeroSnapshot plan -> plan.Buffers.TryFind id
let snapshotGlobal = function StaticSnapshot plan -> Some plan.Global | DynamicZeroSnapshot _ -> None
let snapshotDynamicFacts = function
    | StaticSnapshot _ -> None
    | DynamicZeroSnapshot plan -> Some(plan.Source.Site, plan.View.Site, plan.Copy.Site, plan.Allocation.Site,
                                      plan.Write.Site, plan.Function, plan.Minimum, plan.Maximum)

/// Match only the finite immutable-byte-source / copied stack snapshot family.
/// Every identity and range below is a published source-owner account. The
/// portable inventory is checked against those accounts, not used to infer them.
let private prepareStaticSnapshot (input: BackEndInput) : Result<StaticSnapshotPlan option, RealizationError> =
    result {
        let! catalog = input.Catalog |> need "Snapshot lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope

        let boundary, memory, numeric =
            graph.Emission.Boundary, graph.Emission.Memory, graph.Emission.Numeric

        let! runtime =
            boundary.IntrinsicWrites.Values
            |> Seq.toList
            |> chooseList (fun call ->
                result {
                    let! view =
                        boundary.ByteViews.TryFind call.Buffer
                        |> need "Runtime snapshot write lacks its published byte view."
                    return if view.StaticOrigins.IsEmpty then Some(call, view) else None
                })

        if runtime.IsEmpty then
            return None
        else
            let! call, view = runtime |> only "Runtime snapshot requires one exact native write."

            do!
                require
                    (boundary.IntrinsicWrites.Count = 1 && memory.ArrayCopies.Count = 1)
                    "Mixed or multiple runtime snapshot writes require separate artifact correspondence."

            let! extent =
                boundary.StringExtents.TryFind call.Count
                |> need "Runtime snapshot write lacks its published string extent."

            let! snapshot =
                match memory.Operations.TryFind view.ExtentSource with
                | Some(MemoryWitnessOperation.StringView fact) when fact.Direction = MemoryStringViewDirection.FromBytes ->
                    Ok fact
                | _ -> Error "Runtime snapshot lacks its exact FromBytes source view."

            let! copy =
                memory.ArrayCopies.TryFind snapshot.Snapshot
                |> need "Runtime snapshot lacks its exact copy."

            let! allocationSite =
                copy.Allocation |> need "Runtime snapshot copy has no stated allocation."

            let! allocation =
                match memory.Operations.TryFind allocationSite with
                | Some(MemoryWitnessOperation.ArrayAllocation fact) -> Ok fact
                | _ -> Error "Runtime snapshot lacks its exact allocation."

            let alias id =
                graph.Emission.Callable.AliasTargets.TryFind id
                |> need "Snapshot operand has no source-published alias endpoint."

            let point (range: ValueRange) =
                match range with
                | ValueRange.Bounded(lower, upper) when lower = upper -> Ok lower
                | _ -> Error "Runtime snapshot requires an actual singleton extent."

            let! count = point copy.CountCarrier.Range

            do!
                require
                    (count > 0I && count <= 255I)
                    "Runtime snapshot count, allocation and borrowed descriptor correspondence changed."

            let! allocationCount = point allocation.CountCarrier.Range

            do!
                require
                    (allocationCount = count
                     && allocation.MinimumCount = count
                     && allocation.MaximumCount = count)
                    "Runtime snapshot count, allocation and borrowed descriptor correspondence changed."

            let! allocationCountAlias = alias allocation.Count
            let! copyCountAlias = alias copy.Count

            do!
                require
                    (allocationCountAlias = copyCountAlias
                     && snapshot.Extent = copy.CountCarrier
                     && view.ExtentSource = extent.ExtentSource
                     && extent.StaticOrigins.IsEmpty)
                    "Runtime snapshot count, allocation and borrowed descriptor correspondence changed."

            let! sourceSite = alias copy.Source

            let! literal =
                match memory.Operations.TryFind sourceSite with
                | Some(MemoryWitnessOperation.ArrayLiteral fact) -> Ok fact
                | _ -> Error "Runtime snapshot requires its admitted immutable byte-array source."

            do!
                require
                    (match literal.Residence with
                     | MemoryResidence.ImmutableProgram _ -> true
                     | _ -> false)
                    "Runtime snapshot source is not an immutable program array."

            do!
                require
                    (match allocation.Residence with
                     | MemoryResidence.Stack _ -> true
                     | _ -> false)
                    "Runtime snapshot has no same-activation stack residence."

            let octet =
                function
                | SettledSlot.Integer(8, _) -> true
                | _ -> false

            do!
                require
                    (octet literal.Element
                     && octet allocation.Element
                     && literal.ElementBytes = 1
                     && allocation.ElementBytes = 1
                     && literal.Length = int count
                     && literal.Elements.Length = int count
                     && literal.Alignment = 1
                     && allocation.Alignment = 1)
                    "Runtime snapshot requires exact byte elements, initializer extent and alignment."

            let! initializers =
                literal.Initializers
                |> need "Immutable snapshot source has no complete initializer."

            let! bytes =
                initializers
                |> mapList (function
                    | NativeLiteral.Int(value, _) when value >= 0L && value <= 255L -> Ok(byte value)
                    | _ -> Error "Runtime snapshot source initializer is not an exact byte.")

            do!
                require
                    (bytes.Length = literal.Length)
                    "Runtime snapshot source bytes or zero-based copy window changed."

            let! sourceOffset = point numeric.Values[copy.SourceOffset].Range

            do!
                require
                    (sourceOffset = 0I)
                    "Runtime snapshot source bytes or zero-based copy window changed."

            let! destinationOffset = point numeric.Values[copy.DestinationOffset].Range

            do!
                require
                    (destinationOffset = 0I)
                    "Runtime snapshot source bytes or zero-based copy window changed."

            let! read = copy.Read |> need "Snapshot has no source read."
            let! write = copy.Write |> need "Snapshot has no destination write."

            do!
                require
                    (write.Value = Some read.Site
                     && read.Value.IsNone
                     && read.Adaptation.IsNone
                     && write.Adaptation.IsNone)
                    "Snapshot copy changed its exact source/destination byte correspondence."

            let! readBufferAlias = alias read.Buffer

            do!
                require
                    (readBufferAlias = sourceSite)
                    "Snapshot copy changed its exact source/destination byte correspondence."

            let! writeBufferAlias = alias write.Buffer

            do!
                require
                    (writeBufferAlias = allocationSite)
                    "Snapshot copy changed its exact source/destination byte correspondence."

            let cells =
                graph.SourceReadings.BindingUses
                |> Map.toList
                |> List.filter (fun (site, reading) ->
                    copy.Participants.Contains site
                    && reading.Class = SourceBindingClass.MutableCell
                    && not reading.IsProgramSlotIntent)

            let! cell =
                cells
                |> List.map (snd >> _.Binding)
                |> List.distinct
                |> only "Snapshot loop lacks one source-owned local index cell."

            let! cellType =
                Alex.CodeGeneration.TypeMapping.scalarCarrierType numeric.Values[cell]

            let! bits =
                match cellType with
                | TInt(IntWidth bits) when bits > 0 && bits <= 64 -> Ok bits
                | _ -> Error "Snapshot counter is not a settled integer."

            do! require (count < (1I <<< bits)) "Snapshot counter would wrap before completing the copy."
            let definitions = catalog.Units |> List.collect _.Definitions
            let declaration = boundary.IntrinsicWriteImports[call.Import]

            let functions =
                definitions
                |> List.choose (fun row ->
                    match row.Operation with
                    | MLIROp.FuncOp(FuncDef(name, _, _, body, _)) ->
                        let flat = body |> List.collect (Catalog.flatten >> Seq.toList)

                        if
                            flat
                            |> List.exists (function
                                | MLIROp.FuncOp(FuncCall(_, symbol, _)) -> symbol = declaration.Symbol
                                | _ -> false)
                        then
                            Some(name, row.Occurrence.Focus.Id, body, flat)
                        else
                            None
                    | _ -> None)

            let! functionName, owner, body, flat =
                functions |> only "Snapshot has no unique native-write definition."

            let scalar id =
                Names.resultOf Alex.Target.CPU graph [ owner ] id

            let buffer id =
                result {
                    let! endpoint = alias id
                    return Names.value endpoint (Names.Family - 1)
                }

            let dynamicType, staticType =
                TMemRef(TInt(IntWidth 8)), TMemRefStatic(literal.Length, TInt(IntWidth 8))

            let! sourceBuffer = buffer copy.Source
            let! destinationBuffer = buffer copy.Destination
            let cellBuffer = Names.value cell 0

            let symbol = Alex.Patterns.MemoryPatterns.staticValueName literal.Site
            let sourceGlobal = MLIROp.GlobalArray(symbol, staticType, literal)
            let expected = ResizeArray<MemRefOp>()
            expected.Add(MemRefOp.GetGlobal(Names.value literal.Site 0, symbol, staticType))
            expected.Add(MemRefOp.Cast(sourceBuffer, Names.value literal.Site 0, staticType, dynamicType))

            expected.Add(
                MemRefOp.AllocaDynamic(
                    destinationBuffer,
                    Names.value allocation.Site 0,
                    TInt(IntWidth 8),
                    allocation.Alignment
                )
            )

            let! countCast =
                result {
                    let! countScalar = scalar allocation.Count
                    let! carrierType = Alex.CodeGeneration.TypeMapping.scalarCarrierType allocation.CountCarrier
                    if allocation.IndexUnsigned then
                        return
                            IndexOp.IndexCastU(
                                Names.value allocation.Site 0,
                                countScalar,
                                carrierType,
                                TIndex
                            )
                    else
                        return
                            IndexOp.IndexCastS(
                                Names.value allocation.Site 0,
                                countScalar,
                                carrierType,
                                TIndex
                            )
                }

            do!
                require
                    (flat |> List.filter ((=) (MLIROp.IndexOp countCast)) |> List.length = 1)
                    "Snapshot allocation lost its actual count transport."

            let cellMemory = TMemRefStatic(1, cellType)
            expected.Add(MemRefOp.Alloca(cellBuffer, cellMemory, None))

            let! initial =
                graph.Nodes[cell].Children
                |> only "Snapshot index binding has no exact initializer."

            let! initialPoint = point numeric.Values[initial].Range
            do! require (initialPoint = 0I) "Snapshot index is not initialized to zero."
            let! initialScalar = scalar initial
            expected.Add(MemRefOp.Store(initialScalar, cellBuffer, [ Names.value cell 1 ], cellType, cellMemory))

            for site, _ in cells do
                expected.Add(MemRefOp.Load(Names.value site 1, cellBuffer, [ Names.value site 0 ], cellType, cellMemory))

            let cellUses = cells |> List.map fst |> Set.ofList

            let! loopGuards =
                numeric.Operations.Values
                |> Seq.toList
                |> filterList (fun operation ->
                    result {
                        if
                            operation.Kind = NumericOperationKind.Less
                            && operation.Operands.Length = 2
                            && cellUses.Contains operation.Operands[0].Actual
                        then
                            let! op1Alias = alias operation.Operands[1].Actual
                            let! copyCountAlias = alias copy.Count
                            return op1Alias = copyCountAlias
                        else
                            return false
                    })

            let! loopGuard =
                loopGuards
                |> only "Snapshot loop lacks its exact source count guard."

            let! increments =
                numeric.Operations.Values
                |> Seq.toList
                |> filterList (fun operation ->
                    result {
                        if
                            operation.Kind = NumericOperationKind.Add
                            && operation.Operands.Length = 2
                            && copy.Participants.Contains operation.Site
                            && cellUses.Contains operation.Operands[0].Actual
                        then
                            let! op1Point = point numeric.Values[operation.Operands[1].Actual].Range
                            return op1Point = 1I
                        else
                            return false
                    })

            let! increment =
                increments |> only "Snapshot loop lacks one source-owned unit increment."

            let loops =
                body
                |> List.choose (function
                    | MLIROp.SCFOp(SCFOp.While(before, after)) -> Some(before, after)
                    | _ -> None)

            let! before, after =
                loops |> only "Snapshot copy requires its unique source-owned structured loop."

            let! loopGuardScalar = scalar loopGuard.Site
            let! copyCountScalar = scalar copy.Count

            let comparison =
                MLIROp.ArithOp(
                    ArithOp.CmpI(
                        loopGuardScalar,
                        ICmpPred.Ult,
                        Names.value loopGuard.Operands[0].Actual 1,
                        copyCountScalar,
                        cellType
                    )
                )

            do!
                require
                    (List.contains comparison before
                     && List.contains (MLIROp.SCFOp(SCFOp.Condition(loopGuardScalar, []))) before)
                    "Snapshot typed loop guard no longer compares its own index with the actual count."

            let! incrementScalar = scalar increment.Site
            let! incrementOp1Scalar = scalar increment.Operands[1].Actual

            do!
                require
                    (List.contains
                        (MLIROp.ArithOp(
                            ArithOp.AddI(
                                incrementScalar,
                                Names.value increment.Operands[0].Actual 1,
                                incrementOp1Scalar,
                                cellType
                            )
                        ))
                        after)
                    "Snapshot typed loop increment no longer advances its own index by one."

            let cellStores =
                after
                |> List.choose (function
                    | MLIROp.MemRefOp(MemRefOp.Store(value, target, indices, element, memory)) when target = cellBuffer ->
                        Some(value, target, indices, element, memory)
                    | _ -> None)

            let! value, target, indices, element, cellShape =
                cellStores |> only "Snapshot loop has no unique index update."

            do!
                require
                    (value = incrementScalar
                     && element = cellType
                     && cellShape = cellMemory
                     && indices.Length = 1)
                    "Snapshot loop changed its exact index update."

            expected.Add(MemRefOp.Store(value, target, indices, element, cellShape))

            let supported =
                ResizeArray<NodeId>([ literal.Site; allocation.Site; snapshot.Site; snapshot.Snapshot; read.Site; write.Site ])

            for KeyValue(site, operation) in memory.Operations do
                match operation with
                | MemoryWitnessOperation.BufferExtent fact when
                    fact.Extent.ExtentSource = snapshot.Site
                    ->
                    supported.Add site
                    expected.Add(MemRefOp.Dim(Names.value site 1, destinationBuffer, Names.value site 0, dynamicType))
                | MemoryWitnessOperation.ArrayExtent fact ->
                    let! factSourceAlias = alias fact.Source
                    if factSourceAlias = sourceSite || factSourceAlias = allocationSite then
                        supported.Add site
                        let! factSourceScalar = scalar fact.Source
                        expected.Add(MemRefOp.Dim(Names.value site 1, factSourceScalar, Names.value site 0, dynamicType))
                | _ -> ()

            expected.Add(
                MemRefOp.Load(
                    Names.value read.Site 1,
                    sourceBuffer,
                    [ Names.value read.Site 0 ],
                    TInt(IntWidth 8),
                    dynamicType
                )
            )

            expected.Add(
                MemRefOp.Store(
                    Names.value read.Site 1,
                    destinationBuffer,
                    [ Names.value write.Site 0 ],
                    TInt(IntWidth 8),
                    dynamicType
                )
            )

            let actual =
                flat
                |> List.choose (function
                    | MLIROp.MemRefOp operation -> Some operation
                    | _ -> None)

            let remaining = ResizeArray<MemRefOp>(expected)

            for operation in actual do
                let index = remaining.IndexOf operation
                do! require (index >= 0) (sprintf "Snapshot typed memory inventory contains an unaccounted operation: %s" (describeMemRefOp operation))
                remaining.RemoveAt index

            do! require (remaining.Count = 0) "Snapshot typed memory inventory is incomplete."

            do!
                require
                    (input.Operations
                     |> List.collect (Catalog.flatten >> Seq.toList)
                     |> List.filter ((=) sourceGlobal)
                     |> List.length
                        =
                        1)
                    "Snapshot source global changed its exact initializer or residence."

            let! callArgs =
                flat
                |> List.choose (function
                    | MLIROp.FuncOp(FuncCall(_, symbol, args)) when symbol = declaration.Symbol -> Some args
                    | _ -> None)
                |> only "Snapshot has no unique typed native write."

            do!
                require
                    (callArgs.Length = 3 && callArgs[1].SSA = destinationBuffer)
                    "Snapshot native write consumes a different pointer."

            let! loopPosition =
                body
                |> List.tryFindIndex (function
                    | MLIROp.SCFOp(SCFOp.While _) -> true
                    | _ -> false)
                |> need "Snapshot copy loop is missing from owning body."

            let! writePosition =
                body
                |> List.tryFindIndex (function
                    | MLIROp.FuncOp(FuncCall(_, symbol, _)) -> symbol = declaration.Symbol
                    | _ -> false)
                |> need "Snapshot native write is missing from owning body."

            do! require (loopPosition < writePosition) "Snapshot native write occurs before its complete copy."

            let! proof =
                catalog.Proof |> need "Snapshot has no current proof account."

            let sourceClaims site predicate =
                graph.CurrentClaims
                |> Map.toList
                |> List.choose (fun (citizen, info) ->
                    if
                        predicate info.Body
                        && graph.ObligationSources.TryFind citizen
                           |> Option.exists (fun rows ->
                               rows
                               |> List.exists (function
                                   | first :: _ -> first = site
                                   | _ -> false))
                        && List.contains info proof.Obligations
                    then
                        Some info
                    else
                        None)

            let layout site slots extent =
                sourceClaims site (function
                    | ObligationBody.ContinuationLayout(actual, bytes, alignment) ->
                        actual = slots && bytes = extent && alignment = 1
                    | _ -> false)
                |> only "Snapshot object lacks its exact current layout claim."

            let capacity site bytes =
                sourceClaims site (function
                    | ObligationBody.CapacityFits(actual, capacity) -> actual = bytes && bytes > 0L && bytes <= capacity
                    | _ -> false)
                |> only "Snapshot object lacks its exact current capacity claim."

            let! borrow =
                boundary.IntrinsicWriteProofs[call.Site]
                |> List.filter (fun row ->
                    row.Ordinal = 1
                    && row.Body = ObligationBody.InputBufferBound(int64 count, int64 count))
                |> only "Snapshot write lacks its actual inclusive count/allocation claim."

            let borrowInfo = graph.CurrentClaims[borrow.Obligation]

            do!
                require
                    (List.contains borrowInfo proof.Obligations && borrowInfo.Body = borrow.Body)
                    "Snapshot consumed borrow claim is absent or stale."

            let! literalLayout = layout literal.Site (List.init literal.Length (fun index -> index, 1, 1)) literal.Length
            let! literalCapacity = capacity literal.Site (int64 count)
            let! allocationLayout = layout allocation.Site [ 0, 1, 1 ] 1
            let! allocationCapacity = capacity allocation.Site (int64 count)

            let claims =
                [
                    literalLayout
                    literalCapacity
                    allocationLayout
                    allocationCapacity
                    borrowInfo
                ]
                |> List.map (fun info -> info.Id, info)
                |> Map.ofList

            do! require (claims.Count = 5) "Snapshot consumed claims are duplicated."

            let! callBufferAlias = alias call.Buffer

            let initialBuffers =
                graph.Emission.Callable.AliasTargets
                |> Map.toList
                |> List.choose (fun (id, endpoint) ->
                    if endpoint = sourceSite then
                        Some(id, sourceBuffer)
                    elif endpoint = allocationSite || endpoint = snapshot.Site then
                        Some(id, destinationBuffer)
                    else
                        None)
                |> Map.ofList
                |> Map.add sourceSite sourceBuffer
                |> Map.add allocationSite destinationBuffer
                |> Map.add snapshot.Site destinationBuffer
                |> Map.add callBufferAlias destinationBuffer

            let! buffers =
                memory.Operations.Values
                |> Seq.toList
                |> foldList
                    (fun buffers operation ->
                        result {
                            match operation with
                            | MemoryWitnessOperation.BufferExtent fact when fact.Extent.ExtentSource = snapshot.Site ->
                                let! factSourceAlias = alias fact.Source
                                return buffers |> Map.add fact.Source destinationBuffer |> Map.add factSourceAlias destinationBuffer
                            | _ -> return buffers
                        })
                    initialBuffers

            let! fdPoint = point numeric.Values[call.Fd].Range
            let! ownedCells = requireOwnedCells graph [cell] (List.ofSeq expected)

            return
                Some
                    {
                        Source =
                            {
                                Site = literal.Site
                                Symbol = symbol
                                Bytes = bytes
                                Alignment = literal.Alignment
                            }
                        Identity =
                            {
                                View = snapshot.Site
                                Copy = copy.Site
                                Allocation = allocation.Site
                                IndexCell = cell
                                Count = int64 count
                                Function = functionName
                                Write = call.Site
                                WriteSymbol = declaration.Symbol
                                Fd = int64 fdPoint
                            }
                        Memory = List.ofSeq expected
                        Sites = Set.union (Set.ofSeq supported) ownedCells
                        Claims = claims
                        Buffers = buffers
                        Global = sourceGlobal
                        CounterBits = bits
                    }
    }

let private prepareDynamicSnapshot (input: BackEndInput) : Result<DynamicSnapshotPlan, RealizationError> =
    result {
        let! catalog = input.Catalog |> need "Dynamic snapshot lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let boundary, memory, numeric = graph.Emission.Boundary, graph.Emission.Memory, graph.Emission.Numeric
        let alias id = graph.Emission.Callable.AliasTargets.TryFind id |> need "Dynamic snapshot lacks its published alias endpoint."
        let! call = boundary.IntrinsicWrites.Values |> Seq.toList |> only "Dynamic snapshot requires one exact write."
        let! view = boundary.ByteViews.TryFind call.Buffer |> need "Dynamic snapshot write lacks its published byte view."
        let! snapshot =
            match memory.Operations.TryFind view.ExtentSource with
            | Some(MemoryWitnessOperation.StringView row) when row.Direction = MemoryStringViewDirection.FromBytes -> Ok row
            | _ -> Error "Dynamic snapshot lacks its original FromBytes view."
        let! copy = memory.ArrayCopies.TryFind snapshot.Snapshot |> need "Dynamic snapshot lacks its exact copy."
        let allocation id =
            match memory.Operations.TryFind id with
            | Some(MemoryWitnessOperation.ArrayAllocation row) -> Ok row
            | _ -> Error "Dynamic snapshot lacks its published allocation."
        let! sourceOwner = alias copy.Source
        let! source =
            memory.Operations.Values
            |> Seq.choose (function
                | MemoryWitnessOperation.ArrayAllocation row when row.Construction.Owner = sourceOwner -> Some row
                | _ -> None)
            |> Seq.toList
            |> only "Dynamic snapshot source lacks its exact construction/allocation join."
        let! destinationId = copy.Allocation |> need "Dynamic snapshot copy lacks its allocation account."
        let! destination = allocation destinationId
        let! init = source.Construction.Initialization |> need "Dynamic snapshot source lacks its zero-create initialization account."
        let! zero = source.Construction.Default |> need "Dynamic snapshot source lacks its published zero default."
        let point id value = numeric.Values.TryFind id |> Option.exists (fun row -> row.Range = ValueRange.Bounded(value, value))
        let! lower, upper =
            match copy.CountCarrier.Range with
            | ValueRange.Bounded(lo, hi) when 0I < lo && lo <= hi && hi < 256I -> Ok(lo, hi)
            | _ -> Error "Dynamic snapshot requires a finite positive octet count domain."
        do!
            require
                (point zero 0I && point copy.SourceOffset 0I && point copy.DestinationOffset 0I
                 && source.Site <> destination.Site && source.CountCarrier.Range = copy.CountCarrier.Range
                 && destination.CountCarrier.Range = copy.CountCarrier.Range && snapshot.Extent = copy.CountCarrier
                 && destination.Construction.Count = copy.CountOperand
                 && destination.Construction.Default.IsNone && destination.Construction.Initialization.IsNone)
                "Dynamic snapshot construction/count/zero-based copy accounts disagree."
        let! owner =
            match source.Residence, destination.Residence with
            | MemoryResidence.Stack(owner, space), MemoryResidence.Stack(other, otherSpace) when owner = other && space = otherSpace -> Ok owner
            | _ -> Error "Dynamic snapshot allocations lack one exact stack activation."
        do!
            require
                (source.Element = destination.Element && source.ElementBytes = 1 && destination.ElementBytes = 1
                 && source.Alignment = 1 && destination.Alignment = 1 && source.Element = SettledSlot.Integer(8, Some "octet"))
                "Dynamic zero snapshot requires the source-settled octet layout."
        let! fill =
            memory.Operations.Values
            |> Seq.choose (function
                | MemoryWitnessOperation.ArrayAccess row when row.Bounds.Requirement.Frontier = init.Write -> Some row
                | _ -> None)
            |> Seq.toList
            |> only "Dynamic snapshot initialization lost its original guarded write."
        do!
            require
                (fill.Bounds.Requirement.Continuation = fill.Site && fill.Buffer = init.Buffer)
                "Dynamic snapshot guarded write differs from its original initialization."
        let! fillBufferAlias = alias fill.Buffer
        do!
            require
                (fillBufferAlias = source.Site
                 && fill.Index = init.Current && fill.Value = Some zero && fill.Adaptation.IsNone)
                "Dynamic snapshot guarded write differs from its original initialization."
        let! read = copy.Read |> need "Dynamic snapshot copy lacks its guarded source read."
        let! write = copy.Write |> need "Dynamic snapshot copy lacks its guarded destination write."
        let! readBufferAlias = alias read.Buffer
        do!
            require
                (readBufferAlias = source.Construction.Owner)
                "Dynamic snapshot copy changed its exact byte source/destination."
        let! writeBufferAlias = alias write.Buffer
        do!
            require
                (writeBufferAlias = destination.Site
                 && write.Value = Some read.Site && read.Value.IsNone && read.Adaptation.IsNone && write.Adaptation.IsNone)
                "Dynamic snapshot copy changed its exact byte source/destination."
        let definitions = catalog.Units |> List.collect _.Definitions
        let! functionName, arguments, body =
            definitions
            |> List.choose (fun row ->
                match row.Operation with
                | MLIROp.FuncOp(FuncDef(name, arguments, _, body, _)) when row.Occurrence.Focus.Id = owner -> Some(name, arguments, body)
                | _ -> None)
            |> only "Dynamic snapshot lacks its original containing definition."
        do! require (arguments = [Arg 0, TInt(IntWidth 1)]) "Dynamic zero snapshot requires its original single Boolean formal."
        let flat = OperationStructure.flatten body
        let scalar id = Names.resultOf Alex.Target.CPU graph [owner] id
        let! sourceBuffer = scalar source.Site
        let! destinationBuffer = scalar destination.Site
        let buffer id =
            result {
                let! endpoint = alias id
                if endpoint = source.Construction.Owner || endpoint = source.Site then
                    return sourceBuffer
                elif endpoint = destination.Site || endpoint = snapshot.Site then
                    return destinationBuffer
                else
                    return! Error "Dynamic snapshot names an unrelated buffer."
            }
        let! sourceCountAlias = alias source.Count
        let countSite = NodeId.value sourceCountAlias
        let! choices =
            body
            |> List.choose (function
                | MLIROp.SCFOp(SCFOp.If(Arg 0, [MLIROp.ArithOp(ArithOp.ConstI(a, yes, ty)); MLIROp.SCFOp(SCFOp.Yield [(a', ty')])],
                     Some [MLIROp.ArithOp(ArithOp.ConstI(b, no, otherTy)); MLIROp.SCFOp(SCFOp.Yield [(b', otherTy')])], Some(result, resultTy)))
                     when (match result with V(node,_) -> node=countSite | _ -> false) && a = a' && b = b' && ty = TInt(IntWidth 8) && ty' = ty && otherTy = ty && otherTy' = ty && resultTy = ty -> Some(result, yes, no)
                | _ -> None)
            |> only "Dynamic snapshot count lost its exact original Boolean selection."
        let count, yes, no = choices
        do!
            require
                (min yes no = lower && max yes no = upper && yes <> no)
                "Dynamic snapshot selected count differs from its complete source domain."
        let yes, no = if yes = lower then int64 lower, int64 upper else int64 upper, int64 lower
        let binding id =
            graph.SourceReadings.BindingUses.TryFind id
            |> Option.bind (fun row ->
                if row.Class = SourceBindingClass.MutableCell && not row.IsProgramSlotIntent then Some row.Binding else None)
        let! copyGuards =
            numeric.Operations.Values
            |> Seq.toList
            |> filterList (fun row ->
                result {
                    if
                        row.Kind = NumericOperationKind.Less
                        && row.Operands.Length = 2
                        && copy.Participants.Contains row.Site
                        && (binding row.Operands[0].Actual |> Option.isSome)
                    then
                        let! op1Alias = alias row.Operands[1].Actual
                        let! copyCountAlias = alias copy.Count
                        return op1Alias = copyCountAlias
                    else
                        return false
                })
        let! copyGuard = copyGuards |> only "Dynamic snapshot copy lacks its published count guard."
        let! copyCell = binding copyGuard.Operands[0].Actual |> need "Dynamic snapshot copy guard lacks its original index cell."
        do! require (copyCell <> init.Index) "Dynamic snapshot fill/copy index cells are not independent."
        let dynamicType, cellType = TMemRef(TInt(IntWidth 8)), TInt(IntWidth 8)
        let cellMemory = TMemRefStatic(1, cellType)
        let requireOp op reason = require (flat |> List.filter ((=) op) |> List.length = 1) reason
        let! arrayMemory =
            [source; destination]
            |> mapList (fun row ->
                result {
                    let! countValue = if row.Site = source.Site then Ok count else scalar row.Count
                    do!
                        requireOp
                            (MLIROp.IndexOp(IndexOp.IndexCastU(Names.value row.Site 0, countValue, cellType, TIndex)))
                            "Dynamic snapshot allocation lost its actual source count."
                    let! rowScalar = scalar row.Site
                    return MemRefOp.AllocaDynamic(rowScalar, Names.value row.Site 0, cellType, 1)
                })
        let! indexMemory =
            [init.Index, source.Construction.Participants; copyCell, copy.Participants]
            |> collectList (fun (cell, participants) ->
                result {
                    let cellBuffer = Names.value cell 0
                    let! initial = graph.Nodes[cell].Children |> only "Dynamic snapshot index has no exact initializer."
                    do! require (point initial 0I) "Dynamic snapshot index is not initialized to zero."
                    let loads =
                        graph.SourceReadings.BindingUses
                        |> Map.toList
                        |> List.choose (fun (site, use') ->
                            if participants.Contains site && use'.Binding = cell && use'.Class = SourceBindingClass.MutableCell then
                                Some(MemRefOp.Load(Names.value site 1, cellBuffer, [Names.value site 0], cellType, cellMemory))
                            else None)
                    let! increment =
                        numeric.Operations.Values
                        |> Seq.filter (fun row ->
                            row.Kind = NumericOperationKind.Add && row.Operands.Length = 2 && participants.Contains row.Site
                            && binding row.Operands[0].Actual = Some cell && point row.Operands[1].Actual 1I)
                        |> Seq.toList
                        |> only "Dynamic snapshot lacks its exact index increment."
                    let! incrementScalar = scalar increment.Site
                    let! incrementOp1Scalar = scalar increment.Operands[1].Actual
                    do!
                        requireOp
                            (MLIROp.ArithOp(ArithOp.AddI(incrementScalar, Names.value increment.Operands[0].Actual 1, incrementOp1Scalar, cellType)))
                            "Dynamic snapshot changed its typed index step."
                    let stores =
                        flat
                        |> List.choose (function
                            | MLIROp.MemRefOp(MemRefOp.Store(value, target, indices, element, shape) as operation)
                                when target = cellBuffer && value = incrementScalar && element = cellType && shape = cellMemory && indices.Length = 1 -> Some operation
                            | _ -> None)
                    let! initialScalar = scalar initial
                    let! storeOp = stores |> only "Dynamic snapshot index update is absent or duplicated."
                    return
                        [MemRefOp.Alloca(cellBuffer, cellMemory, None)
                         MemRefOp.Store(initialScalar, cellBuffer, [Names.value cell 1], cellType, cellMemory)]
                        @ loads
                        @ [storeOp]
                })
        let! counters = requireOwnedCells graph [init.Index; copyCell] indexMemory
        let allowed = Set.union counters (Set.ofList [source.Site; destination.Site; snapshot.Site; fill.Site; read.Site; write.Site])
        let! accesses =
            memory.Operations
            |> Map.toList
            |> chooseList (fun (site, operation) ->
                result {
                    match operation with
                    | MemoryWitnessOperation.ArrayAccess row when allowed.Contains site ->
                        let! op =
                            match row.Value with
                            | None ->
                                result {
                                    let! buf = buffer row.Buffer
                                    return MemRefOp.Load(Names.value row.Site 1, buf, [Names.value row.Site 0], cellType, dynamicType)
                                }
                            | Some value ->
                                result {
                                    let! valueSsa = if value = read.Site then Ok(Names.value value 1) else scalar value
                                    let! buf = buffer row.Buffer
                                    return MemRefOp.Store(valueSsa, buf, [Names.value row.Site 0], cellType, dynamicType)
                                }
                        return Some(site, op)
                    | MemoryWitnessOperation.ArrayExtent row ->
                        let! buf = buffer row.Source
                        return Some(site, MemRefOp.Dim(Names.value site 1, buf, Names.value site 0, dynamicType))
                    | MemoryWitnessOperation.BufferExtent row when row.Extent.ExtentSource = snapshot.Site ->
                        return Some(site, MemRefOp.Dim(Names.value site 1, destinationBuffer, Names.value site 0, dynamicType))
                    | _ when allowed.Contains site -> return None
                    | _ -> return! Error "Dynamic snapshot contains an unrelated source memory operation."
                })
        let expected = arrayMemory @ indexMemory @ List.map snd accesses
        let sites = Set.union allowed (accesses |> List.map fst |> Set.ofList) |> Set.add snapshot.Snapshot
        let actual = flat |> List.choose (function MLIROp.MemRefOp operation -> Some operation | _ -> None)
        do! require (List.sort actual = List.sort expected) "Dynamic snapshot typed memory inventory changed."
        let loops = body |> List.indexed |> List.choose (fun (position, operation) -> match operation with MLIROp.SCFOp(SCFOp.While _) -> Some position | _ -> None)
        let declaration = boundary.IntrinsicWriteImports[call.Import]
        let! callPosition =
            body |> List.indexed |> List.choose (fun (position, operation) ->
                match operation with MLIROp.FuncOp(FuncCall(_, symbol, _)) when symbol = declaration.Symbol -> Some position | _ -> None)
            |> only "Dynamic snapshot lacks its exact typed write."
        do! require (loops.Length = 2 && loops[0] < loops[1] && loops[1] < callPosition) "Dynamic snapshot fill/copy/write order changed."
        let! proof = catalog.Proof |> need "Dynamic snapshot lacks its current required proof inventory."
        let claims =
            graph.CurrentClaims |> Map.toList |> List.choose (fun (citizen, info) ->
                let owned = graph.ObligationSources.TryFind citizen |> Option.exists (List.exists (function first :: _ -> first = source.Site || first = destination.Site | _ -> false))
                match info.Body with
                | ObligationBody.ContinuationLayout _ | ObligationBody.CapacityFits _ when owned && List.contains info proof.Obligations -> Some(info.Id, info)
                | _ -> None) |> Map.ofList
        for allocation in [source; destination] do
            let owned =
                claims.Values |> Seq.filter (fun info -> graph.CurrentClaims |> Map.exists (fun citizen current ->
                    current = info && (graph.ObligationSources.TryFind citizen |> Option.exists (List.exists (function first::_ -> first=allocation.Site | _ -> false))))) |> Seq.toList
            do!
                require
                    (owned.Length = 2 && (owned |> List.exists (fun info -> info.Body = ObligationBody.ContinuationLayout([(0,1,1)],1,1))) &&
                     (owned |> List.exists (fun info -> match info.Body with ObligationBody.CapacityFits(count,capacity) -> bigint count = upper && count <= capacity | _ -> false)))
                    "Dynamic snapshot lacks its exact current byte-layout/capacity claims."
        do! require (claims.Count = 4) "Dynamic snapshot geometry claims are duplicated."
        let buffers =
            graph.Emission.Callable.AliasTargets |> Map.toList |> List.choose (fun (site, endpoint) ->
                if endpoint = source.Construction.Owner || endpoint = source.Site then Some(site, sourceBuffer)
                elif endpoint = destination.Site || endpoint = snapshot.Site then Some(site, destinationBuffer)
                else None)
            |> Map.ofList |> Map.add source.Site sourceBuffer |> Map.add destination.Site destinationBuffer |> Map.add snapshot.Site destinationBuffer
        let! buffers =
            memory.Operations.Values
            |> Seq.toList
            |> foldList
                (fun buffers operation ->
                    result {
                        match operation with
                        | MemoryWitnessOperation.BufferExtent row when row.Extent.ExtentSource = snapshot.Site ->
                            let! rowSourceAlias = alias row.Source
                            return buffers |> Map.add row.Source destinationBuffer |> Map.add rowSourceAlias destinationBuffer
                        | _ -> return buffers
                    })
                buffers
        let! fd =
            match numeric.Values[call.Fd].Range with
            | ValueRange.Bounded(a,b) when a=b -> Ok(int64 a)
            | _ -> Error "Dynamic snapshot fd is not exact."
        return
            {Source=source;Allocation=destination;Copy=copy;View=snapshot;Write=call;Function=functionName;Owner=owner;Count=count
             TrueCount=yes;FalseCount=no;Minimum=lower;Maximum=upper;Fill=fill;FillCell=init.Index;CopyCell=copyCell
             Memory=expected;Sites=sites;Claims=claims;Buffers=buffers;Symbol=declaration.Symbol
             Fd=fd}
    }

let prepareSnapshot (input: BackEndInput) : Result<SnapshotPlan option, RealizationError> =
    result {
        let! catalog = input.Catalog |> need "Snapshot lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let dynamic =
            graph.Emission.Boundary.IntrinsicWriteProofs.Values
            |> Seq.collect id
            |> Seq.exists (fun row ->
                match row.Body with
                | ObligationBody.SnapshotBorrowBound _ -> true
                | _ -> false)
        if dynamic then
            let! plan = prepareDynamicSnapshot input
            return Some(DynamicZeroSnapshot plan)
        else
            let! plan = prepareStaticSnapshot input
            return plan |> Option.map StaticSnapshot
    }

type StaticSnapshotLoweredEvidence =
    {
        BitcodeSha256: string
        DataLayout: string
        SourceBytesSha256: string
        Function: string
        Allocation: int
        IndexCell: int
        Initialization: int
        LoopHeader: int
        Read: int
        Copy: int
        Increment: int
        LoopExit: int
        Write: int
        Count: int64
        ClosedPointers: bool
        CheckerSha256: string
        ObserverLibrarySha256: string
    }

/// Structural correspondence of the exact module the linker consumes. Finite
/// arithmetic facts are proved separately; this is not instruction equivalence.
let private verifyStaticSnapshotBitcode path (plan: StaticSnapshotPlan) : Result<StaticSnapshotLoweredEvidence, string> =
    result {
        let! image = EnvironmentLLVM.observe path

        let! source =
            image.ByteGlobals
            |> List.filter (fun row -> row.Symbol = plan.Source.Symbol)
            |> only "Snapshot linker input lost its source byte global."

        do!
            require
                (source.Bytes = plan.Source.Bytes
                 && source.Constant
                 && source.Alignment = plan.Source.Alignment)
                "Snapshot linker input changed source global bytes, mutability or alignment."

        let! fn =
            image.Functions
            |> List.filter (fun row -> row.Symbol = plan.Identity.Function)
            |> only "Snapshot linker input lost its exact owning function."

        do! require (fn.ParameterCount = 0) "Snapshot stack observer requires the source's closed activation."
        let rows = fn.Instructions

        let instruction id =
            rows |> List.tryFind (fun row -> row.Index = id)

        let computed = EnvironmentLLVM.Computed
        let integer bits value = EnvironmentLLVM.Integer(bits, value)
        let storage = rows |> List.filter (fun row -> row.Opcode = 26)
        do! require (storage.Length = 2) "Snapshot linker input changed its complete allocation inventory."

        let initializations =
            rows
            |> List.filter (fun row ->
                row.Opcode = 28
                && row.Operands.Length = 2
                && row.Operands[0] = integer plan.CounterBits 0L
                && storage
                   |> List.exists (fun allocation -> row.Operands[1] = computed allocation.Index))

        let! initialization =
            initializations
            |> only "Snapshot linker input lost its zero index initialization."

        let! cell =
            storage
            |> List.filter (fun row -> initialization.Operands[1] = computed row.Index)
            |> only "Snapshot initialization names no exact index cell."

        let! allocation =
            storage
            |> List.filter (fun row -> row.Index <> cell.Index)
            |> only "Snapshot has no distinct actual byte allocation."

        let scalarStorage bits count (row: EnvironmentLLVM.Instruction) =
            row.MemoryType
            |> Option.exists (fun observed -> observed.IntegerBits = Some bits)
            && row.AddressSpace = Some 0u
            && row.Operands = [ integer 64 count ]
            && row.Alignment = 1

        do!
            require
                (scalarStorage 8 plan.Identity.Count allocation
                 && scalarStorage plan.CounterBits 1L cell)
                "Snapshot linker input changed actual allocation count, type, address space or alignment."

        let cellLoads =
            rows
            |> List.filter (fun row -> row.Opcode = 27 && row.Operands = [ computed cell.Index ])

        do!
            require
                (cellLoads.Length = 2
                 && cellLoads
                    |> List.forall (fun row -> row.Bits = plan.CounterBits && row.Alignment = 1))
                "Snapshot linker input changed the index-cell read inventory."

        let cellRead operand =
            cellLoads |> List.tryFind (fun row -> operand = computed row.Index)

        let comparisons =
            rows
            |> List.filter (fun row ->
                row.Opcode = 42
                && row.Comparison = Some 36
                && row.Operands.Length = 2
                && (cellRead row.Operands[0]).IsSome
                && row.Operands[1] = integer plan.CounterBits plan.Identity.Count
                && rows
                   |> List.exists (fun branch -> branch.BranchCondition = Some(computed row.Index)))

        let! comparison =
            comparisons
            |> only "Snapshot linker input changed the exact unsigned index/count loop guard."

        let! guard =
            rows
            |> List.filter (fun row -> row.Opcode = 2 && row.BranchCondition = Some(computed comparison.Index))
            |> only "Snapshot count guard has no exact controlling branch."

        let! header =
            fn.ControlFlow
            |> List.filter (fun block -> block.Index = guard.Block)
            |> only "Snapshot loop guard block is missing."

        do!
            require
                (header.Successors.Length = 2
                 && header.Terminator = guard.Index
                 && comparison.Block = header.Index)
                "Snapshot loop guard no longer controls its exact copy and exit edges."

        let exit = header.Successors[1]

        let sourceAddresses =
            rows
            |> List.filter (fun row ->
                row.Opcode = 29
                && row.Operands.Length = 2
                && row.Operands[0] = EnvironmentLLVM.Global plan.Source.Symbol)

        let! sourceAddress =
            sourceAddresses
            |> only "Snapshot linker input lost its exact source byte address."

        let destinationAddresses =
            rows
            |> List.filter (fun row ->
                row.Opcode = 29
                && row.Operands.Length = 2
                && row.Operands[0] = computed allocation.Index)

        let! destinationAddress =
            destinationAddresses
            |> only "Snapshot linker input lost its exact destination byte address."

        let indexRead operand =
            match operand with
            | EnvironmentLLVM.Computed index ->
                match instruction index with
                | Some cast when cast.Opcode = 31 && cast.Bits = 64 && cast.Operands.Length = 1 ->
                    cellRead cast.Operands[0]
                | _ ->
                    None
            | _ -> None

        let! index =
            indexRead sourceAddress.Operands[1]
            |> need "Snapshot source byte index is not its own current loop index."

        do!
            require
                (indexRead destinationAddress.Operands[1] = Some index
                 && [ sourceAddress; destinationAddress ]
                    |> List.forall (fun row ->
                        row.AddressSpace = Some 0u
                        && row.InBounds = Some true
                        && row.MemoryType |> Option.exists (fun observed -> observed.IntegerBits = Some 8)))
                "Snapshot linker input changed source/destination indices, byte layout or address space."

        let! read =
            rows
            |> List.filter (fun row -> row.Opcode = 27 && row.Operands = [ computed sourceAddress.Index ])
            |> only "Snapshot linker input lost its exact source byte load."

        let! copy =
            rows
            |> List.filter (fun row ->
                row.Opcode = 28
                && row.Operands = [ computed read.Index; computed destinationAddress.Index ])
            |> only "Snapshot linker input lost its exact copied byte store."

        do!
            require
                (read.Bits = 8 && copy.Bits = 8 && read.Alignment = 1 && copy.Alignment = 1)
                "Snapshot linker input changed copied byte width or alignment."

        let additions =
            rows
            |> List.filter (fun row ->
                row.Opcode = 8
                && row.Bits = plan.CounterBits
                && row.Operands = [ computed index.Index; integer plan.CounterBits 1L ])

        let! increment =
            additions
            |> only "Snapshot linker input changed its exact unit index increment."

        let! update =
            rows
            |> List.filter (fun row ->
                row.Opcode = 28
                && row.Operands = [ computed increment.Index; computed cell.Index ])
            |> only "Snapshot linker input lost its exact index update."

        do!
            require
                (update.Bits = plan.CounterBits && update.Alignment = 1)
                "Snapshot index update changed its physical carrier."

        let writes =
            rows
            |> List.filter (fun row -> row.Opcode = 45 && row.Callee = Some plan.Identity.WriteSymbol)

        let! write = writes |> only "Snapshot linker input has no exact native write."

        do!
            require
                (write.Operands =
                    [
                        integer 64 plan.Identity.Fd
                        computed allocation.Index
                        computed allocation.Index
                        integer 64 0L
                        integer 64 plan.Identity.Count
                        integer 64 1L
                        integer 64 plan.Identity.Count
                    ])
                "Snapshot linker input changed its exact write pointer, descriptor or count."
        // Compute dominance over the observed finite control graph. This checks
        // actual branch correspondence, not source control-flow reconstruction.
        let blocks = fn.ControlFlow |> List.map _.Index |> Set.ofList

        let predecessors target =
            fn.ControlFlow
            |> List.filter (fun block -> List.contains target block.Successors)
            |> List.map _.Index

        let mutable dominators =
            blocks
            |> Seq.map (fun block -> block, if block = 0 then Set.singleton 0 else blocks)
            |> Map.ofSeq

        let mutable changed = true

        while changed do
            changed <- false

            for block in fn.ControlFlow do
                if block.Index <> 0 then
                    let incoming = predecessors block.Index
                    do! require (not incoming.IsEmpty) "Snapshot control graph contains an unaccounted detached block."

                    let common =
                        incoming
                        |> List.map (fun predecessor -> dominators[predecessor])
                        |> List.reduce Set.intersect

                    let next = Set.add block.Index common

                    if next <> dominators[block.Index] then
                        dominators <- dominators.Add(block.Index, next)
                        changed <- true

        let dominates (before: EnvironmentLLVM.Instruction) (after: EnvironmentLLVM.Instruction) =
            dominators[after.Block].Contains before.Block
            && (before.Block <> after.Block || before.Index < after.Index)

        do!
            require
                (dominates allocation initialization
                 && dominates initialization comparison
                 && dominates comparison read
                 && dominates read copy
                 && dominates copy update
                 && dominates increment update)
                "Snapshot linker input changed allocation, initialization or complete-copy instruction order."

        let backEdges =
            fn.ControlFlow
            |> List.filter (fun block ->
                List.contains header.Index block.Successors
                && block.Index <> initialization.Block)

        let! backEdge = backEdges |> only "Snapshot loop has an unaccounted back edge."

        do!
            require
                (update.Block = backEdge.Index
                 && copy.Block = backEdge.Index
                 && (predecessors exit = [ header.Index ])
                 && write.Block = exit)
                "Snapshot copy can be bypassed or native write can occur before complete loop exit."

        let memoryRows =
            rows
            |> List.filter (fun row -> row.Opcode = 26 || row.Opcode = 27 || row.Opcode = 28)

        let expectedMemoryRows =
            Set.ofList (
                [
                    allocation.Index
                    cell.Index
                    initialization.Index
                    read.Index
                    copy.Index
                    update.Index
                ]
                @ (cellLoads |> List.map _.Index)
            )

        do!
            require
                (memoryRows.Length = 8
                 && Set.ofList (memoryRows |> List.map _.Index) = expectedMemoryRows)
                "Snapshot linker input contains an omitted or unaccounted memory operation."

        let rec refers root =
            function
            | EnvironmentLLVM.Computed index -> index = root
            | EnvironmentLLVM.Aggregate values
            | EnvironmentLLVM.Expression(_, values) -> List.exists (refers root) values
            | EnvironmentLLVM.Insert(previous, value, _) -> refers root previous || refers root value
            | _ -> false

        for row in rows do
            if row.Operands |> List.exists (refers allocation.Index) then
                do!
                    require
                        (row.Index = destinationAddress.Index || row.Index = write.Index)
                        "Snapshot stack pointer escaped its exact copied-read-only use inventory."

            if row.Operands |> List.exists (refers cell.Index) then
                do!
                    require
                        (row.Index = initialization.Index
                         || row.Index = update.Index
                         || cellLoads |> List.exists (fun load -> load.Index = row.Index))
                        "Snapshot index-cell address escaped its exact local loop inventory."

            if row.Operands |> List.exists (refers destinationAddress.Index) then
                do! require (row.Index = copy.Index) "Snapshot byte address escapes its exact initialization store."

            if row.Operands |> List.exists (refers sourceAddress.Index) then
                do! require (row.Index = read.Index) "Snapshot source address escapes its exact byte read."

        let! library =
            System.Diagnostics.Process.GetCurrentProcess().Modules
            |> Seq.cast<System.Diagnostics.ProcessModule>
            |> Seq.filter (fun moduleInfo ->
                moduleInfo.ModuleName.StartsWith("libLLVM", System.StringComparison.Ordinal))
            |> Seq.toList
            |> only "Snapshot LLVM observer has no unique loaded library identity."

        let! checkerSha256 = hashFile typeof<StaticSnapshotLoweredEvidence>.Assembly.Location
        let! observerLibrarySha256 = hashFile library.FileName

        return
            {
                BitcodeSha256 = image.Sha256
                DataLayout = image.DataLayout
                SourceBytesSha256 =
                    System.Security.Cryptography.SHA256.HashData(Array.ofList source.Bytes)
                    |> System.Convert.ToHexString
                Function = fn.Symbol
                Allocation = allocation.Index
                IndexCell = cell.Index
                Initialization = initialization.Index
                LoopHeader = header.Index
                Read = read.Index
                Copy = copy.Index
                Increment = increment.Index
                LoopExit = exit
                Write = write.Index
                Count = plan.Identity.Count
                ClosedPointers = true
                CheckerSha256 = checkerSha256
                ObserverLibrarySha256 = observerLibrarySha256
            }
    }
    |> Result.mapError (fun reason -> "Snapshot lowered correspondence: " + reason)

type DynamicSnapshotLoweredEvidence = {
    BitcodeSha256: string; DataLayout: string; Function: string
    Source: int; View: int; CopySite: int; AllocationSite: int; WriteSite: int
    CountPhi: int; TruePredecessor: int; FalsePredecessor: int; TrueCount: int64; FalseCount: int64
    Minimum: bigint; Maximum: bigint
    SourceAllocation: int; Allocation: int; FillIndexCell: int; CopyIndexCell: int
    FillInitialization: int; CopyInitialization: int; FillHeader: int; CopyHeader: int
    Fill: int; Read: int; Copy: int; FillIncrement: int; CopyIncrement: int
    FillExit: int; CopyExit: int; Write: int; ClosedPointers: bool
    CheckerSha256: string; ObserverLibrarySha256: string
}

type SnapshotLoweredEvidence =
    | StaticSnapshotEvidence of StaticSnapshotLoweredEvidence
    | DynamicSnapshotEvidence of DynamicSnapshotLoweredEvidence

let private verifyDynamicSnapshotBitcode path (plan: DynamicSnapshotPlan) : Result<DynamicSnapshotLoweredEvidence, string> =
    result {
        let! image = EnvironmentLLVM.observe path
        let! fn = image.Functions |> List.filter (fun row -> row.Symbol = plan.Function) |> only "Dynamic snapshot lost its original function."
        do!
            require
                (fn.Parameters |> List.map (fun ty -> ty.Kind, ty.IntegerBits) = [8, Some 1]
                 && fn.CallingConvention = 0u && not fn.Variadic)
                "Dynamic snapshot changed its original Boolean formal."
        let rows = fn.Instructions
        let instructions = rows |> List.map (fun row -> row.Index, row) |> Map.ofList
        let blocks = fn.ControlFlow |> List.map (fun row -> row.Index, row) |> Map.ofList
        let entry = blocks[0]
        let branch = instructions[entry.Terminator]
        do!
            require
                (branch.BranchCondition = Some(EnvironmentLLVM.Parameter 0) && entry.Successors.Length = 2)
                "Dynamic snapshot lost its exact formal-controlled count selection."
        let yes, no = entry.Successors[0], entry.Successors[1]
        let expectedIncoming = [yes, bigint plan.TrueCount; no, bigint plan.FalseCount]
        let! count =
            rows |> List.filter (fun row ->
                row.Bits = 8 && row.PhiIncoming.Length = 2
                && (expectedIncoming |> List.forall (fun (predecessor, expected) ->
                    row.PhiIncoming |> List.exists (fun incoming ->
                        incoming.Predecessor = predecessor && integerMatches 8 expected incoming.Value))))
            |> only "Dynamic snapshot changed its selected true/false count correspondence."
        do!
            require
                (blocks[yes].Successors = [count.Block] && blocks[no].Successors = [count.Block])
                "Dynamic snapshot count predecessor no longer belongs to its formal branch."
        let root = EnvironmentLLVM.Computed count.Index
        let normalize operand =
            let step (value, seen) =
                match value with
                | EnvironmentLLVM.Computed index when not(Set.contains index seen) ->
                    match instructions.TryFind index with
                    | Some row when (row.Opcode = 31 && row.Bits = 64 || row.Opcode = 30 && row.Bits = 8) && row.Operands.Length = 1 ->
                        Some(row.Operands.Head, (row.Operands.Head, seen.Add index))
                    | _ -> None
                | _ -> None
            operand :: List.unfold step (operand, Set.empty) |> List.last
        let isByte (row: EnvironmentLLVM.Instruction) =
            row.MemoryType |> Option.exists (fun ty -> ty.Kind = 8 && ty.IntegerBits = Some 8)
        let allocations = rows |> List.filter (fun row -> row.Opcode = 26)
        do!
            require
                (allocations.Length = 4 && allocations |> List.forall (fun row -> isByte row && row.Alignment = 1 && row.AddressSpace = Some 0u))
                "Dynamic snapshot changed its complete byte/index allocation inventory."
        let arrays = allocations |> List.filter (fun row -> row.Operands.Length = 1 && normalize row.Operands.Head = root)
        do! require (arrays.Length = 2) "Dynamic snapshot source/destination allocation lost its actual selected count."
        let source, destination = arrays[0], arrays[1]
        let cells = allocations |> List.filter (fun row -> row.Operands = [EnvironmentLLVM.Integer(64,1L)])
        do! require (cells.Length = 2) "Dynamic snapshot lost its independent fill/copy index cells."
        let computed (row: EnvironmentLLVM.Instruction) = EnvironmentLLVM.Computed row.Index
        let predecessors target = fn.ControlFlow |> List.filter (fun block -> List.contains target block.Successors) |> List.map _.Index
        let blockSet = fn.ControlFlow |> List.map _.Index |> Set.ofList
        let initialDominators = blockSet |> Seq.map (fun block -> block, if block = 0 then Set.singleton 0 else blockSet) |> Map.ofSeq
        let advance (held: Map<int,Set<int>>) =
            fn.ControlFlow
            |> foldList
                (fun updated block ->
                    result {
                        if block.Index = 0 then
                            return updated
                        else
                            let incoming = predecessors block.Index
                            do! require (not incoming.IsEmpty) "Dynamic snapshot has a detached control block."
                            let common = incoming |> List.map (fun parent -> held[parent]) |> List.reduce Set.intersect
                            return Map.add block.Index (common.Add block.Index) updated
                    })
                held
        let! unfoldedDominators =
            unfoldList
                (fun held ->
                    result {
                        let! next = advance held
                        if next = held then return None else return Some(next, next)
                    })
                initialDominators
        let dominators = initialDominators :: unfoldedDominators |> List.last
        let dominates (first: EnvironmentLLVM.Instruction) (last: EnvironmentLLVM.Instruction) =
            if first.Block = last.Block then first.Index <= last.Index else dominators[last.Block].Contains first.Block
        let loop (cell: EnvironmentLLVM.Instruction) =
            result {
                let! init =
                    rows |> List.filter (fun row ->
                        row.Opcode = 28 && row.Bits = 8 && row.Alignment = 1
                        && row.Operands = [EnvironmentLLVM.Integer(8,0L); computed cell])
                    |> only "Dynamic snapshot index initialization changed."
                let loads = rows |> List.filter (fun row -> row.Opcode = 27 && row.Operands = [computed cell])
                do!
                    require
                        (loads.Length = 2 && loads |> List.forall (fun row -> row.Bits = 8 && row.Alignment = 1))
                        "Dynamic snapshot index-read inventory changed."
                let! guard =
                    rows |> List.filter (fun row ->
                        row.Opcode = 42 && row.Comparison = Some 36 && row.Operands.Length = 2
                        && (loads |> List.exists (fun load -> row.Operands.Head = computed load))
                        && normalize row.Operands[1] = root
                        && instructions[blocks[row.Block].Terminator].BranchCondition = Some(computed row))
                    |> only "Dynamic snapshot loop lost its actual count bound."
                let header = blocks[guard.Block]
                let! guardLoad =
                    loads |> List.filter (fun row -> guard.Operands.Head = computed row)
                    |> only "Dynamic snapshot guard lost its exact index read."
                do!
                    require
                        (header.Successors.Length = 2 && instructions[header.Terminator].BranchCondition = Some(computed guard) && dominates init guard)
                        "Dynamic snapshot loop guard/initialization control changed."
                let! increment =
                    rows |> List.filter (fun row ->
                        row.Opcode = 8 && row.Bits = 8 && row.Operands.Length = 2
                        && (loads |> List.exists (fun load -> row.Operands.Head = computed load))
                        && row.Operands[1] = EnvironmentLLVM.Integer(8,1L))
                    |> only "Dynamic snapshot index step changed."
                let! current = loads |> List.filter (fun row -> increment.Operands.Head = computed row) |> only "Dynamic snapshot index step lost its own read."
                do! require (current.Block = header.Successors[0]) "Dynamic snapshot loop body no longer follows its true edge."
                let! update =
                    rows |> List.filter (fun row ->
                        row.Opcode = 28 && row.Bits = 8 && row.Alignment = 1
                        && row.Operands = [computed increment; computed cell])
                    |> only "Dynamic snapshot index update changed."
                do!
                    require
                        (blocks[update.Block].Successors = [header.Index] && dominates increment update)
                        "Dynamic snapshot loop lost its own backedge."
                return init, loads, header, guardLoad, current, increment, update
            }
        let! fillInit, fillLoads, fillHeader, fillGuardLoad, fillCurrent, fillIncrement, fillUpdate = loop cells[0]
        let! copyInit, copyLoads, copyHeader, copyGuardLoad, copyCurrent, copyIncrement, copyUpdate = loop cells[1]
        let gep allocation current =
            rows |> List.filter (fun row ->
                row.Opcode = 29 && row.Operands.Length = 2 && row.Operands.Head = computed allocation
                && normalize row.Operands[1] = computed current && isByte row && row.AddressSpace = Some 0u && row.InBounds = Some true)
            |> only "Dynamic snapshot byte address lost its actual source/index/layout."
        let! fillAddress = gep source fillCurrent
        let! readAddress = gep source copyCurrent
        let! copyAddress = gep destination copyCurrent
        let! fill =
            rows |> List.filter (fun row ->
                row.Opcode = 28 && row.Bits = 8 && row.Alignment = 1
                && row.Operands = [EnvironmentLLVM.Integer(8,0L); computed fillAddress])
            |> only "Dynamic snapshot zero initialization changed."
        let! read =
            rows |> List.filter (fun row ->
                row.Opcode = 27 && row.Bits = 8 && row.Alignment = 1
                && row.Operands = [computed readAddress])
            |> only "Dynamic snapshot copy lost its source byte read."
        let! copy =
            rows |> List.filter (fun row ->
                row.Opcode = 28 && row.Bits = 8 && row.Alignment = 1
                && row.Operands = [computed read; computed copyAddress])
            |> only "Dynamic snapshot copy changed its exact read byte."
        let! write =
            rows |> List.filter (fun row -> row.Opcode = 45 && row.Callee = Some plan.Symbol && row.CallTarget = Some(EnvironmentLLVM.Global plan.Symbol))
            |> only "Dynamic snapshot lost its exact native write."
        do!
            require
                (write.CallSignature |> Option.exists (fun signature ->
                    signature.Parameters |> List.map (fun ty -> ty.Kind, ty.IntegerBits) =
                        [8,Some 64;12,None;12,None;8,Some 64;8,Some 64;8,Some 64;8,Some 64]
                    && signature.Result.Kind = 8 && signature.Result.IntegerBits = Some 64
                    && signature.CallingConvention = 0u && not signature.Variadic))
                "Dynamic snapshot native write signature changed."
        do!
            require
                (write.Operands.Length = 7 && write.Operands[0] = EnvironmentLLVM.Integer(64,plan.Fd)
                 && write.Operands[1] = computed destination && write.Operands[2] = computed destination
                 && write.Operands[3] = EnvironmentLLVM.Integer(64,0L) && write.Operands[5] = EnvironmentLLVM.Integer(64,1L)
                 && normalize write.Operands[4] = root && normalize write.Operands[6] = root)
                "Dynamic snapshot write pointer/descriptor/actual count changed."
        let fillExit, copyExit = fillHeader.Successors[1], copyHeader.Successors[1]
        let closedLoop (initial: EnvironmentLLVM.Instruction) (header: EnvironmentLLVM.Block)
                       (guardLoad: EnvironmentLLVM.Instruction) (update: EnvironmentLLVM.Instruction) =
            result {
                let exit = header.Successors[1]
                do!
                    require
                        (predecessors exit = [header.Index] && dominators[exit].Contains header.Index)
                        "Dynamic snapshot loop exit bypasses its own header."
                do!
                    require
                        (guardLoad.Block = header.Index && guardLoad.Index < header.Terminator)
                        "Dynamic snapshot loop guard does not freshly read its index in the header."
                let preheader = blocks[initial.Block]
                do!
                    require
                        (initial.Block <> header.Index && initial.Block <> update.Block
                         && preheader.Successors = [header.Index] && initial.Index < preheader.Terminator
                         && instructions[preheader.Terminator].Opcode = 2
                         && instructions[preheader.Terminator].BranchCondition.IsNone)
                        "Dynamic snapshot index initialization is not in its unique preheader."
                do!
                    require
                        (Set.ofList (predecessors header.Index) = Set.ofList [initial.Block;update.Block]
                         && (predecessors header.Index).Length = 2)
                        "Dynamic snapshot header has an omitted or extra initialization/backedge predecessor."
                let step (pending: int list, seen: Set<int>) =
                    result {
                        match pending with
                        | [] -> return None
                        | block::rest when block = header.Index || seen.Contains block -> return Some(None,(rest,seen))
                        | block::rest ->
                            do! require (block <> exit) "Dynamic snapshot loop body bypasses its complete iteration."
                            let current = blocks[block]
                            do!
                                require
                                    (not current.Successors.IsEmpty && dominators[block].Contains header.Index)
                                    "Dynamic snapshot loop body has an unsupported exit or outside entry."
                            return Some(Some block,(current.Successors @ rest,seen.Add block))
                    }
                let! unfoldedRegion = unfoldList step ([header.Successors[0]],Set.empty)
                let region = unfoldedRegion |> List.choose id |> Set.ofList
                do!
                    require
                        (not(region.Contains initial.Block))
                        "Dynamic snapshot index initialization is inside its loop body."
                for block in region do
                    do!
                        require
                            (predecessors block |> List.forall (fun parent -> parent = header.Index || region.Contains parent))
                            "Dynamic snapshot loop body has an outside entry."
                let backedges = predecessors header.Index |> List.filter region.Contains
                do! require (backedges = [update.Block]) "Dynamic snapshot iteration bypasses its complete index update."
                // Removing the sole header backedge must leave an acyclic body;
                // a seen set alone would conceal a non-progressing internal cycle.
                do! requireAcyclic predecessors "Dynamic snapshot loop body contains an internal cycle." region
            }
        do! closedLoop fillInit fillHeader fillGuardLoad fillUpdate
        do! closedLoop copyInit copyHeader copyGuardLoad copyUpdate
        let loopBackedges = Set.ofList [fillUpdate.Block,fillHeader.Index;copyUpdate.Block,copyHeader.Index]
        let forwardPredecessors target = predecessors target |> List.filter (fun source -> not(loopBackedges.Contains(source,target)))
        do! requireAcyclic forwardPredecessors "Dynamic snapshot control flow contains a cycle outside its two exact loop backedges." blockSet
        do!
            require
                (source.Index <> destination.Index && dominates source fillInit
                 && dominators[destination.Block].Contains fillExit && dominates destination copyInit
                 && dominators[write.Block].Contains copyExit && dominates fill fillUpdate && dominates read copy
                 && dominates copy copyUpdate)
                "Dynamic snapshot fill/copy/write order or distinct storage changed."
        let memory = rows |> List.filter (fun row -> row.Opcode = 26 || row.Opcode = 27 || row.Opcode = 28)
        let expectedMemory = allocations @ fillLoads @ copyLoads @ [fillInit;copyInit;fillUpdate;copyUpdate;fill;read;copy]
        do!
            require
                (memory.Length = 15 && Set.ofList (List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) memory) = Set.ofList (List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) expectedMemory))
                "Dynamic snapshot memory inventory contains an omitted or extra access."
        // This selected zero-create profile retains the stock-lowered guard
        // diamonds and adapters observed from the original witnessed input.
        // An extra non-memory instruction is not silently outside the census.
        let inventory = rows |> List.countBy _.Opcode |> Map.ofList
        do!
            require
                (inventory = Map.ofList [1,1;2,30;8,2;26,4;27,5;28,6;29,3;30,7;31,6;42,11;44,6;45,6])
                "Dynamic snapshot complete instruction inventory changed."
        let helperCalls = rows |> List.filter (fun row -> row.Opcode = 45 && row.Index <> write.Index)
        let expectedHelpers = [Some "__clef_requirement_0";Some "__clef_requirement_1";Some "__clef_requirement_2";Some "__clef_requirement_3";Some "__clef_requirement_3"]
        do!
            require
                ((helperCalls |> List.map _.Callee |> List.sort) = expectedHelpers
                 && (helperCalls |> List.forall (fun row -> row.CallTarget = Option.map EnvironmentLLVM.Global row.Callee && row.Operands.Length = 1)))
                "Dynamic snapshot requirement call inventory changed."
        for root, consumers in [source,[fillAddress.Index;readAddress.Index]; destination,[copyAddress.Index;write.Index]
                                cells[0], [fillInit.Index;fillUpdate.Index] @ List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) fillLoads
                                cells[1], [copyInit.Index;copyUpdate.Index] @ List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) copyLoads
                                fillAddress,[fill.Index];readAddress,[read.Index];copyAddress,[copy.Index]] do
            for row in rows do
                if (row.Operands @ (row.PhiIncoming |> List.map (fun incoming -> incoming.Value))) |> List.exists (containsOperand (computed root)) then
                    do! require (List.contains row.Index consumers) "Dynamic snapshot pointer escaped its exact access inventory."
        let! library =
            System.Diagnostics.Process.GetCurrentProcess().Modules |> Seq.cast<System.Diagnostics.ProcessModule>
            |> Seq.filter (fun row -> row.ModuleName.StartsWith("libLLVM",System.StringComparison.Ordinal)) |> Seq.toList |> only "Dynamic snapshot observer lacks its loaded library identity."
        let! checkerSha256 = hashFile typeof<DynamicSnapshotLoweredEvidence>.Assembly.Location
        let! observerLibrarySha256 = hashFile library.FileName
        return
            {BitcodeSha256=image.Sha256;DataLayout=image.DataLayout;Function=fn.Symbol
             Source=NodeId.value plan.Source.Site;View=NodeId.value plan.View.Site;CopySite=NodeId.value plan.Copy.Site;AllocationSite=NodeId.value plan.Allocation.Site;WriteSite=NodeId.value plan.Write.Site
             CountPhi=count.Index;TruePredecessor=yes;FalsePredecessor=no;TrueCount=plan.TrueCount;FalseCount=plan.FalseCount;Minimum=plan.Minimum;Maximum=plan.Maximum
             SourceAllocation=source.Index;Allocation=destination.Index;FillIndexCell=cells[0].Index;CopyIndexCell=cells[1].Index
             FillInitialization=fillInit.Index;CopyInitialization=copyInit.Index;FillHeader=fillHeader.Index;CopyHeader=copyHeader.Index
             Fill=fill.Index;Read=read.Index;Copy=copy.Index;FillIncrement=fillIncrement.Index;CopyIncrement=copyIncrement.Index
             FillExit=fillExit;CopyExit=copyExit;Write=write.Index;ClosedPointers=true
             CheckerSha256=checkerSha256;ObserverLibrarySha256=observerLibrarySha256}
    }
    |> Result.mapError (fun reason -> "Dynamic snapshot lowered correspondence: " + reason)

let verifySnapshotBitcode path = function
    | StaticSnapshot plan -> verifyStaticSnapshotBitcode path plan |> Result.map StaticSnapshotEvidence
    | DynamicZeroSnapshot plan -> verifyDynamicSnapshotBitcode path plan |> Result.map DynamicSnapshotEvidence

// The writable owner has already checked the call, its versioned hypothesis,
// logical result and controlling branches. The snapshot owner receives those
// exact values; it does not infer a new boundary or positive result premise.
type private WritableSnapshotHandoff =
    {
        Buffer: SSA
        BufferOrigin: NodeId
        LogicalResult: SSA
        Call: NodeId
        Scope: NodeId
        PositiveRegion: MLIROp list
        Count: bigint
        Capacity: bigint
        ResultType: MLIRType
    }

type private WritablePrefixSnapshotPlan =
    {
        CheckedText: CheckedTextPlan option
        Copy: MemoryArrayCopyWitness
        Allocation: MemoryArrayAllocationWitness
        Read: MemoryArrayAccessWitness
        Write: MemoryArrayAccessWitness
        Length: NodeId
        Cell: NodeId
        CounterBits: int
        CountValue: SSA
        CountAdaptation: Meet option
        Numeric: NumericWitnessProjection
        Memory: MemRefOp list
        Sites: Set<NodeId>
        Claims: Map<string, ObligationInfo>
        RefinedCoverage: ObligationInfo
    }

type private WritableCallerPlan =
    | WritableProbe of read: NodeId * index: int64 * expectedByte: int64
    | WritablePrefix of WritablePrefixSnapshotPlan

let private validateWritableMemoryInventory
    (required: Set<NodeId>)
    (parts: (Set<NodeId> * MemRefOp list) list)
    (actual: MemRefOp list)
    : Result<unit, RealizationError>
    =
    result {
        let! claimed =
            parts
            |> foldList
                (fun held (sites, _) ->
                    result {
                        do!
                            require
                                (Set.intersect held sites |> Set.isEmpty)
                                "Writable owners claimed the same source memory site twice."

                        return Set.union held sites
                    })
                Set.empty

        do!
            require (claimed = required)
                (sprintf "Writable source memory inventory contains an unclaimed or extra operation/copy. Missing=[%s] Extra=[%s]"
                    (Set.difference required claimed |> Seq.map (NodeId.value >> sprintf "NodeId %d") |> String.concat "; ")
                    (Set.difference claimed required |> Seq.map (NodeId.value >> sprintf "NodeId %d") |> String.concat "; "))

        do!
            require
                (parts |> List.collect snd |> List.sort = List.sort actual)
                "Writable typed memory multiset contains an omitted, duplicated or unaccounted operation."
    }

let private prepareWritablePrefixSnapshot
    (input: BackEndInput)
    (handoff: WritableSnapshotHandoff)
    (checkedText: CheckedTextPlan option)
    : Result<WritablePrefixSnapshotPlan, RealizationError>
    =
    result {
        let! catalog =
            input.Catalog |> need "Writable prefix lacks its current source catalog."

        let graph = Alex.Correspondence.graph catalog.Scope
        let memory, numeric = graph.Emission.Memory, graph.Emission.Numeric

        let alias id =
            graph.Emission.Callable.AliasTargets.TryFind id
            |> need "Writable prefix lost its published alias."

        let! copyCandidates =
            memory.ArrayCopies.Values
            |> Seq.toList
            |> filterList (fun row ->
                result {
                    let! sourceAlias = alias row.Source
                    return sourceAlias = handoff.BufferOrigin
                })

        let! copy =
            copyCandidates
            |> only "Writable prefix requires one exact boundary-source copy."

        for checkedPlan in Option.toList checkedText do
            do!
                require
                    (checkedPlan.Source.IsNone && checkedPlan.SourceCopy = Some copy)
                    "Writable checked text lost its exact copied-prefix source account."

        let scalar id =
            Names.resultOf Alex.Target.CPU graph [ handoff.Scope ] id

        let flat = OperationStructure.flatten handoff.PositiveRegion

        let exact operation reason =
            require (flat |> List.filter ((=) operation) |> List.length = 1) reason

        let integerBits id =
            match numeric.Values.TryFind id with
            | Some {
                       Slot = SettledSlot.Integer(bits, Some _)
                   } -> Ok bits
            | _ -> Error "Writable prefix lost its current integer carrier."

        let point id value =
            numeric.Values.TryFind id
            |> Option.exists (fun row -> row.Range = ValueRange.Bounded(value, value))

        let! allocation =
            match copy.Allocation |> Option.bind memory.Operations.TryFind with
            | Some(MemoryWitnessOperation.ArrayAllocation row) -> Ok row
            | _ -> Error "Writable prefix lost its current destination allocation."

        let! read = copy.Read |> need "Writable prefix lost its exact guarded read."
        let! write = copy.Write |> need "Writable prefix lost its exact guarded write."

        let! constructionLength =
            allocation.Construction.Guard.Length
            |> need "Writable prefix lost its original construction extent."

        let reference = copy.CountOperand.Reference

        let! prefixAccountValid =
            result {
                if
                    not (
                        copy.Count = copy.CountOperand.Actual
                        && copy.CountCarrier = numeric.Values[copy.Count]
                        && copy.CountCarrier.Range = ValueRange.Bounded(0I, handoff.Count)
                        && numeric.Values[reference].Range = ValueRange.Bounded(1I, handoff.Count)
                    )
                then
                    return false
                else
                    let! countAlias = alias copy.Count
                    if countAlias <> handoff.Call then
                        return false
                    else
                        let! referenceAlias = alias reference
                        if
                            not (
                                referenceAlias = handoff.Call
                                && graph.Nodes[copy.CountOperand.Binding].Children = [ copy.CountOperand.Actual ]
                                && (graph.SourceReadings.BindingUses.TryFind reference
                                    |> Option.exists (fun use' -> use'.Binding = copy.CountOperand.Binding))
                                && allocation.Count = reference
                                && allocation.Construction.Count = copy.CountOperand
                                && allocation.MinimumCount = 1I
                                && allocation.MaximumCount = handoff.Count
                                && allocation.Construction.Owner = copy.Site
                                && allocation.Construction.Guard.Count = reference
                                && allocation.Construction.Guard.Buffer = Some read.Buffer
                                && numeric.Values[constructionLength].Range = ValueRange.Bounded(handoff.Capacity, handoff.Capacity)
                                && allocation.Construction.Initialization.IsNone
                                && allocation.Construction.Default.IsNone
                                && (match allocation.Residence with
                                    | MemoryResidence.Stack(scope, _) -> scope = handoff.Scope
                                    | _ -> false)
                                && allocation.ElementBytes = 1
                                && allocation.Alignment = 1
                                && (match allocation.Element with
                                    | SettledSlot.Integer(8, _) -> true
                                    | _ -> false)
                                && point copy.SourceOffset 0I
                                && point copy.DestinationOffset 0I
                            )
                        then
                            return false
                        else
                            let! readBufferAlias = alias read.Buffer
                            let! copySourceAlias = alias copy.Source
                            if readBufferAlias <> copySourceAlias || copySourceAlias <> handoff.BufferOrigin then
                                return false
                            else
                                let! writeBufferAlias = alias write.Buffer
                                return
                                    writeBufferAlias = allocation.Site
                                    && write.Value = Some read.Site
                                    && read.Value.IsNone
                                    && read.Adaptation.IsNone
                                    && write.Adaptation.IsNone
                                    && read.Bounds.ExtentCarrier.Range = ValueRange.Bounded(handoff.Capacity, handoff.Capacity)
                                    && write.Bounds.ExtentCarrier.Range = ValueRange.Bounded(1I, handoff.Count)
            }

        do!
            require
                prefixAccountValid
                "Writable prefix changed its exact outer/refined count, scope or source copy account."

        let binding id =
            graph.SourceReadings.BindingUses.TryFind id
            |> Option.bind (fun row ->
                if row.Class = SourceBindingClass.MutableCell && not row.IsProgramSlotIntent then
                    Some row.Binding
                else
                    None)

        let! guard =
            numeric.Operations.Values
            |> Seq.filter (fun row ->
                row.Kind = NumericOperationKind.Less
                && row.Operands.Length = 2
                && copy.Participants.Contains row.Site
                && binding row.Operands[0].Actual |> Option.isSome
                && row.Operands[1].Actual = reference)
            |> Seq.toList
            |> only "Writable prefix lost its exact source copy-loop guard."

        let! cell =
            binding guard.Operands[0].Actual
            |> need "Writable prefix lacks its original mutable index."

        let! bits = integerBits cell

        let ty, bytes, shape =
            TInt(IntWidth bits), TMemRef(TInt(IntWidth 8)), TMemRefStatic(1, TInt(IntWidth bits))

        let! logicalBits = integerBits handoff.Call

        let! countValue, countAdaptation =
            result {
                match Alex.Traversal.TransferTypes.meetFor graph copy.Count copy.Count with
                | None ->
                    let! copyCountBits = integerBits copy.Count
                    if copyCountBits = logicalBits then
                        return handoff.LogicalResult, None
                    else
                        return! Error "Writable prefix count differs from its current source occurrence carrier."
                | Some(meet, destination) when
                    meet.Consumer = copy.Count
                    && meet.Operand = copy.Count
                    && meet.From = logicalBits
                    ->
                    let! copyCountBits = integerBits copy.Count
                    if
                        meet.To = copyCountBits
                        && meet.From > meet.To
                        && meet.Adapt = MeetKind.Truncate
                    then
                        do!
                            exact
                                (MLIROp.ArithOp(
                                    ArithOp.TruncI(
                                        destination,
                                        handoff.LogicalResult,
                                        TInt(IntWidth logicalBits),
                                        TInt(IntWidth meet.To)
                                    )
                                ))
                                "Writable prefix lost its exact source count occurrence adaptation."

                        return destination, Some meet
                    else
                        return! Error "Writable prefix count differs from its current source occurrence carrier."
                | _ ->
                    return! Error "Writable prefix count differs from its current source occurrence carrier."
            }

        let adapt consumer actual recorded =
            result {
                let! from = integerBits actual
                let! source = scalar actual

                match recorded, Alex.Traversal.TransferTypes.meetFor graph consumer actual with
                | None, None when from = bits -> return source
                | Some expected, Some(current, destination) when
                    current = expected
                    && current.Consumer = consumer
                    && current.Operand = actual
                    && current.From = from
                    && current.To = bits
                    && current.Adapt = MeetKind.ExtendUnsigned
                    ->
                    do!
                        exact
                            (MLIROp.ArithOp(ArithOp.ExtUI(destination, source, TInt(IntWidth from), ty)))
                            "Writable prefix lost its exact source-selected counter extension."

                    return destination
                | _ ->
                    return! Error "Writable prefix counter adaptation differs from its current source account."
            }

        let! initial =
            graph.Nodes[cell].Children
            |> only "Writable prefix index lost its unique initializer."

        do! require (point initial 0I) "Writable prefix index is not initialized to zero."

        let initialMeet =
            graph.Codata.Meets.TryFind cell
            |> Option.defaultValue []
            |> List.filter (fun row -> row.Consumer = cell && row.Operand = initial)

        let! initialMeet =
            match initialMeet with
            | [] -> Ok None
            | [ row ] -> Ok(Some row)
            | _ -> Error "Writable prefix index has duplicate initial adaptations."

        let! initialValue = adapt cell initial initialMeet

        let! increment =
            numeric.Operations.Values
            |> Seq.filter (fun row ->
                row.Kind = NumericOperationKind.Add
                && row.Operands.Length = 2
                && copy.Participants.Contains row.Site
                && binding row.Operands[0].Actual = Some cell
                && point row.Operands[1].Actual 1I)
            |> Seq.toList
            |> only "Writable prefix lost its exact source index increment."

        let! loopCarriersValid =
            result {
                if
                    not (
                        increment.OperationCarrier = Some numeric.Values[cell].Slot
                        && increment.Operands[0].Adaptation.IsNone
                        && guard.OperationCarrier = Some numeric.Values[cell].Slot
                        && guard.Operands[0].Adaptation.IsNone
                        && guard.Operands[1].Adaptation.IsNone
                    )
                then
                    return false
                else
                    let! referenceBits = integerBits reference
                    return referenceBits = bits
            }

        do!
            require
                loopCarriersValid
                "Writable prefix loop changed its current source-selected operand carriers."

        let! step =
            adapt increment.Site increment.Operands[1].Actual increment.Operands[1].Adaptation

        let! incrementScalar = scalar increment.Site

        do!
            exact
                (MLIROp.ArithOp(ArithOp.AddI(incrementScalar, Names.value increment.Operands[0].Actual 1, step, ty)))
                "Writable prefix lost its exact typed index step."

        let! guardScalar = scalar guard.Site

        do!
            exact
                (MLIROp.ArithOp(
                    ArithOp.CmpI(guardScalar, ICmpPred.Ult, Names.value guard.Operands[0].Actual 1, countValue, ty)
                ))
                "Writable prefix lost its exact typed source guard."

        let! referenceBits = integerBits reference

        do!
            exact
                (MLIROp.IndexOp(
                    IndexOp.IndexCastU(Names.value allocation.Site 0, countValue, TInt(IntWidth referenceBits), TIndex)
                ))
                "Writable prefix allocation changed its refined source count."

        let! destination = scalar allocation.Site
        let cellBuffer = Names.value cell 0

        let! loads =
            graph.SourceReadings.BindingUses
            |> Map.toList
            |> chooseList (fun (site, row) ->
                result {
                    if
                        copy.Participants.Contains site
                        && row.Class = SourceBindingClass.MutableCell
                        && row.Binding = cell
                    then
                        let! siteBits = integerBits site
                        do! require (siteBits = bits) "Writable prefix index load changed its settled carrier."
                        return Some(MemRefOp.Load(Names.value site 1, cellBuffer, [ Names.value site 0 ], ty, shape))
                    else
                        return None
                })

        let! updateCandidates =
            flat
            |> chooseList (function
                | MLIROp.MemRefOp(MemRefOp.Store(value, target, indices, element, memory) as operation) when
                    target = cellBuffer
                    && value = incrementScalar
                    && element = ty
                    && memory = shape
                    && indices.Length = 1
                    ->
                    result {
                        do!
                            exact
                                (MLIROp.IndexOp(IndexOp.IndexConst(indices.Head, 0L)))
                                "Writable prefix update lost its exact index-cell address."

                        return Some operation
                    }
                | _ -> Ok None)

        let! update =
            updateCandidates
            |> only "Writable prefix lost its unique index update."

        let isCopyResult source =
            result {
                match graph.SourceReadings.BindingUses.TryFind source with
                | Some use' when use'.Class = SourceBindingClass.ImmutableValue && not use'.IsProgramSlotIntent ->
                    match graph.Nodes[use'.Binding].Children with
                    | [ wrapper ] ->
                        let! sourceAlias = alias source
                        if sourceAlias = wrapper then
                            match graph.Nodes[wrapper].Kind with
                            | SemanticKind.EagerExpr copied ->
                                return
                                    copied = copy.Site
                                    && graph.Nodes[wrapper].Children = [ copy.Site ]
                                    && graph.Nodes[copy.Site].Parent = Some wrapper
                            | _ -> return false
                        else
                            return false
                    | _ -> return false
                | _ -> return false
            }

        let! lengthCandidates =
            memory.Operations.Values
            |> Seq.toList
            |> chooseList (function
                | MemoryWitnessOperation.ArrayExtent row ->
                    result {
                        let! matches =
                            match checkedText with
                            | None ->
                                result {
                                    let! copyRes = isCopyResult row.Source
                                    return copyRes && not (copy.Participants.Contains row.Site)
                                }
                            | Some checkedPlan ->
                                Ok(row.Site = checkedPlan.CountCarrier.Site && row.Result = checkedPlan.CountCarrier)

                        if matches then
                            return Some row
                        else
                            return None
                    }
                | _ -> Ok None)

        let! length =
            lengthCandidates
            |> only "Writable prefix lost its exact caller Length projection."

        match checkedText with
        | None ->
            let! lengthBits = integerBits length.Site
            do!
                require
                    (TInt(IntWidth lengthBits) = handoff.ResultType)
                    "Writable prefix Length changed its current scalar result carrier."
            let! lengthScalar = scalar length.Site
            do!
                require
                    (List.tryLast handoff.PositiveRegion = Some(MLIROp.SCFOp(SCFOp.Yield[lengthScalar, handoff.ResultType])))
                    "Writable prefix escaped through its source return instead of yielding Length."
        | Some checkedPlan ->
            let! checkedContinuationValid =
                result {
                    if checkedPlan.SourceValue <> { SSA = destination; Type = bytes } then
                        return false
                    else
                        let! lengthScalar = scalar length.Site
                        let! lengthBits = integerBits length.Site
                        return
                            checkedPlan.CountValue = { SSA = lengthScalar; Type = TInt(IntWidth lengthBits) }
                            && checkedPlan.ScalarResult.Type = handoff.ResultType
                            && List.tryLast handoff.PositiveRegion = Some(MLIROp.SCFOp(SCFOp.Yield[checkedPlan.ScalarResult.SSA, handoff.ResultType]))
                }
            do!
                require
                    checkedContinuationValid
                    "Writable prefix escaped its exact current checked-text continuation."

        let accessSites =
            Set.ofList[read.Site
                       write.Site]

        let! accesses =
            memory.Operations
            |> Map.toList
            |> chooseList (fun (site, operation) ->
                result {
                    match operation with
                    | MemoryWitnessOperation.ArrayAccess row when accessSites.Contains site ->
                        let buffer = if row.Site = read.Site then handoff.Buffer else destination

                        let operation =
                            match row.Value with
                            | None ->
                                MemRefOp.Load(Names.value site 1, buffer, [ Names.value site 0 ], TInt(IntWidth 8), bytes)
                            | Some value ->
                                MemRefOp.Store(Names.value value 1, buffer, [ Names.value site 0 ], TInt(IntWidth 8), bytes)

                        return Some(site, operation)
                    | MemoryWitnessOperation.ArrayExtent row when
                        site = read.Bounds.Length
                        || site = write.Bounds.Length
                        || site = constructionLength
                        || (checkedText.IsNone && site = length.Site)
                        ->
                        let! isDestination =
                            if site = length.Site then
                                Ok true
                            else
                                result {
                                    let! sourceAlias = alias row.Source
                                    return sourceAlias = allocation.Site
                                }

                        let buffer =
                            if isDestination then
                                destination
                            else
                                handoff.Buffer

                        return Some(site, MemRefOp.Dim(Names.value site 1, buffer, Names.value site 0, bytes))
                    | _ -> return None
                })

        let expected =
            [
                MemRefOp.AllocaDynamic(destination, Names.value allocation.Site 0, TInt(IntWidth 8), 1)
                MemRefOp.Alloca(cellBuffer, shape, None)
                MemRefOp.Store(initialValue, cellBuffer, [ Names.value cell 1 ], ty, shape)
            ]
            @ loads
            @ [ update ]
            @ List.map snd accesses

        for operation in expected do
            do! exact (MLIROp.MemRefOp operation) "Writable prefix lost an exact source-owned typed memory operation."

        let! proof =
            catalog.Proof |> need "Writable prefix lost its paired current proof account."

        let! claimPairs =
            graph.CurrentClaims
            |> Map.toList
            |> chooseList (fun (citizen, info) ->
                result {
                    let owned =
                        graph.ObligationSources.TryFind citizen
                        |> Option.exists (
                            List.exists (function
                                | first :: _ -> first = allocation.Site
                                | _ -> false)
                        )

                    match info.Body with
                    | ObligationBody.ContinuationLayout _
                    | ObligationBody.CapacityFits _
                    | ObligationBody.IntegerRepresentationCoverage _ when owned ->
                        do!
                            require
                                (List.contains info proof.Obligations)
                                "Writable prefix claim lost its current paired proof support."

                        return Some(info.Id, info)
                    | _ -> return None
                })

        let claims = Map.ofList claimPairs

        do! require (claims.Count = 4) "Writable prefix lost its exact current layout/capacity/index/address citizens."

        let refinedClaims =
            numeric.Values[reference].Obligations
            |> List.choose (fun citizen ->
                match graph.CurrentClaims.TryFind citizen, graph.ObligationSources.TryFind citizen with
                | Some info, Some groups when not groups.IsEmpty && (groups |> List.forall (not << List.isEmpty)) ->
                    match info.Body with
                    | ObligationBody.IntegerRepresentationCoverage(lower, upper, _, _) when
                        lower = 1I
                        && upper = handoff.Count
                        && List.contains info proof.Obligations
                        && (groups |> List.concat |> List.contains reference)
                        && (groups |> List.concat |> List.contains copy.CountOperand.Binding)
                        ->
                        Some info
                    | _ -> None
                | _ -> None)

        do!
            require
                (refinedClaims.Length = 1)
                "Writable prefix refined count lost its exact current numeric citizen or source support."

        do!
            Catalog.validateRequiredProof catalog
            |> Result.mapError (fun reason ->
                "Writable prefix refined count lost its current paired source proof: " + reason)

        let! ownedPrefixCells = requireOwnedCells graph [cell] expected
        let sites = Set.union (Set.ofList (copy.Site :: allocation.Site :: (accesses |> List.map fst)))
                        ownedPrefixCells
        let! refinedCoverage = refinedClaims |> only "Writable prefix refined count lost its current paired source proof."

        return
            {
                CheckedText = checkedText
                Copy = copy
                Allocation = allocation
                Read = read
                Write = write
                Length = length.Site
                Cell = cell
                CounterBits = bits
                CountValue = countValue
                CountAdaptation = countAdaptation
                Numeric = numeric
                Memory = expected
                Sites = sites
                Claims = claims
                RefinedCoverage = refinedCoverage
            }
    }

/// A finite, source-issued writable borrow. The foreign implementation remains
/// an external hypothesis; this plan checks addresses, counts and fresh reads.
/// Current same-call scalar coverage and the two source-selected adaptations.
/// This profile does not infer an enclosure from its observed branches.
type WritableBufferResultPlan =
    private
        {
            Hypothesis: ForeignResultHypothesis
            Claims: Map<string, ObligationInfo>
            LogicalBits: int
            ObservedBits: int
            ZeroAdaptation: Meet option
        }

/// Scalar correspondence for the finite fd prefix. Its carrier and adaptation
/// come from the existing source numeric/boundary account.
type WritableBufferScalarEvidence =
    {
        Ordinal: int
        Source: NodeId
        LogicalBits: int
        AbiBits: int
        Value: int64
        Adaptation: Meet option
    }

type WritableBufferPlan =
    private
        {
            Use: BoundaryWritableBufferUse
            Declaration: BoundaryWritableBufferDeclaration
            Import: BoundaryImport
            Call: BoundaryCall
            Fd: WritableBufferScalarEvidence option
            Allocation: MemoryArrayAllocationWitness
            Function: string
            Symbol: string
            Memory: MemRefOp list
            Sites: Set<NodeId>
            Claims: Map<string, ObligationInfo>
            Caller: WritableCallerPlan
            FillIndex: NodeId
            Fill: NodeId
            CounterBits: int
            Result: WritableBufferResultPlan option
            ResultType: MLIRType
        }

let writableBufferMemory (plan: WritableBufferPlan) = plan.Memory
let writableBufferSites (plan: WritableBufferPlan) = plan.Sites
let writableBufferClaims (plan: WritableBufferPlan) = plan.Claims
let writableBufferCheckedText (plan: WritableBufferPlan) =
    match plan.Caller with
    | WritableProbe _ -> None
    | WritablePrefix prefix -> prefix.CheckedText

let prepareWritableBuffer (input: BackEndInput) : Result<WritableBufferPlan option, RealizationError> =
    result {
        let! catalog =
            input.Catalog |> need "Writable borrow lacks its current source catalog."

        let graph = Alex.Correspondence.graph catalog.Scope

        let boundary, memory, numeric =
            graph.Emission.Boundary, graph.Emission.Memory, graph.Emission.Numeric

        if boundary.WritableBufferUses.IsEmpty then
            return None
        else
            let! use' =
                boundary.WritableBufferUses.Values
                |> Seq.toList
                |> only "Writable artifact requires one exact direct borrow."

            let! checkedText = prepareCheckedText input

            let declaration = boundary.WritableBufferDeclarations[use'.Declaration]
            let call = boundary.Calls[use'.Call]
            let imported = boundary.Imports[call.Import]

            let! allocation =
                match memory.Operations[use'.Allocation] with
                | MemoryWitnessOperation.ArrayAllocation row -> Ok row
                | _ -> Error "Writable borrow lacks its original allocation."

            let! init =
                allocation.Construction.Initialization
                |> need "Writable borrow lacks its zero initialization."

            let! zero =
                allocation.Construction.Default
                |> need "Writable borrow lacks its zero default."

            let alias id =
                graph.Emission.Callable.AliasTargets.TryFind id
                |> need "Writable borrow lacks an exact alias endpoint."

            let point id value =
                numeric.Values.TryFind id
                |> Option.exists (fun row -> row.Range = ValueRange.Bounded(value, value))

            let! count =
                match numeric.Values.TryFind use'.Count with
                | Some {
                           Range = ValueRange.Bounded(lower, upper)
                       } when lower = upper -> Ok lower
                | _ -> Error "Writable artifact lacks its exact current singleton count."

            let capacity = allocation.MinimumCount
            let relational = call.Result = Some(BoundaryScalar.Integer(64, true))

            let! fdOrdinal =
                match BoundaryAdmission.writableSignature imported with
                | Some(identity, bufferOrdinal, countOrdinal) when
                    identity = use'.Declaration
                    && bufferOrdinal = use'.Parameter
                    && countOrdinal = use'.CountParameter
                    ->
                    if bufferOrdinal = 1 && countOrdinal = 2 then
                        Ok(Some 0)
                    else
                        Ok None
                | _ ->
                    Error
                        "Writable artifact differs from its declared finite native signature or buffer/count ordinals."

            let! borrowAccountValid =
                result {
                    if
                        not (
                            use'.Parameter = declaration.Parameter
                            && use'.CountParameter = declaration.CountParameter
                            && declaration.Descriptor = imported.Identity
                            && declaration.Declaration = imported.Binding
                            && call.Result = imported.Result
                            && (call.Arguments |> List.map (fun operand -> operand.Formal, operand.Abi)) = imported.Parameters
                            && (if relational then
                                    count > 0I && count <= capacity
                                else
                                    count = 3I && capacity = 4I)
                            && capacity > 0I
                            && capacity <= bigint System.Int64.MaxValue
                            && point use'.Capacity capacity
                            && point zero 0I
                            && allocation.MaximumCount = capacity
                            && allocation.ElementBytes = 1
                            && allocation.Alignment = 1
                            && allocation.Construction.Count.Actual = use'.Capacity
                        )
                    then
                        return false
                    else
                        let! bufferAlias = alias use'.Buffer
                        return
                            bufferAlias = allocation.Construction.Owner
                            && call.Entry.IsNone
                            && call.Resource.IsNone
                            && (call.Result.IsNone || call.Result = Some(BoundaryScalar.Integer(64, true)))
                            && call.Arguments.Length = imported.Parameters.Length
                            && call.Arguments[use'.Parameter].Actual = use'.Buffer
                            && call.Arguments[use'.CountParameter].Actual = use'.Count
                }

            do!
                require
                    borrowAccountValid
                    "Writable artifact requires its exact fixed initialized byte capacity and current bounded singleton borrow."

            let! owner =
                match allocation.Residence with
                | MemoryResidence.Stack(owner, _) -> Ok owner
                | _ -> Error "Writable artifact requires one stack activation."

            let! definition =
                catalog.Units
                |> List.collect _.Definitions
                |> List.choose (fun row ->
                    match row.Operation with
                    | MLIROp.FuncOp(FuncDef(name, arguments, results, body, _)) when row.Occurrence.Focus.Id = owner ->
                        Some(name, arguments, results, body)
                    | _ -> None)
                |> only "Writable artifact lost its original containing definition."

            let name, arguments, results, body = definition
            do! require arguments.IsEmpty "Writable artifact requires a closed activation."

            let! resultType =
                results |> only "Writable artifact requires its exact scalar return."

            let flat = OperationStructure.flatten body

            let scalar id =
                Names.resultOf Alex.Target.CPU graph [ owner ] id

            let! buffer = scalar allocation.Site
            let byteType = TInt(IntWidth 8)
            let arrayType = TMemRef byteType

            let integerBits id =
                match numeric.Values.TryFind id with
                | Some {
                           Slot = SettledSlot.Integer(bits, Some _)
                       } -> Ok bits
                | _ -> Error "Writable initialization lacks its exact current integer carrier."

            let! counterBits = integerBits init.Index
            let counterType = TInt(IntWidth counterBits)
            let! allocationCountBits = integerBits allocation.Count
            let capacityType = TInt(IntWidth allocationCountBits)
            let cellType = TMemRefStatic(1, counterType)

            let exact operation reason =
                require (flat |> List.filter ((=) operation) |> List.length = 1) reason

            let counterOperand consumer operand recorded =
                result {
                    let! bits = integerBits operand

                    match recorded, Alex.Traversal.TransferTypes.meetFor graph consumer operand with
                    | None, None when bits = counterBits -> return! scalar operand
                    | Some expected, Some(actual, destination) when
                        expected = actual
                        && actual.Consumer = consumer
                        && actual.Operand = operand
                        && actual.From = bits
                        && actual.To = counterBits
                        && actual.Adapt = MeetKind.ExtendUnsigned
                        ->
                        let! operandScalar = scalar operand
                        do!
                            exact
                                (MLIROp.ArithOp(ArithOp.ExtUI(destination, operandScalar, TInt(IntWidth bits), counterType)))
                                "Writable initialization lost its exact source-selected counter extension."

                        return destination
                    | _ ->
                        return! Error "Writable initialization counter adaptation differs from its current source account."
                }

            let! fill =
                memory.Operations.Values
                |> Seq.choose (function
                    | MemoryWitnessOperation.ArrayAccess row when row.Bounds.Requirement.Frontier = init.Write -> Some row
                    | _ -> None)
                |> Seq.toList
                |> only "Writable initialization lost its original guarded write."

            let! fillValid =
                result {
                    if
                        not (
                            fill.Bounds.Requirement.Continuation = fill.Site
                            && fill.Buffer = init.Buffer
                            && fill.Index = init.Current
                            && fill.Value = Some zero
                            && fill.Adaptation.IsNone
                        )
                    then
                        return false
                    else
                        let! fillBufferAlias = alias fill.Buffer
                        return fillBufferAlias = allocation.Site
                }

            do!
                require
                    fillValid
                    "Writable initialization changed its exact buffer/index/default incidence."

            let reads =
                memory.Operations.Values
                |> Seq.choose (function
                    | MemoryWitnessOperation.ArrayAccess row when row.Value.IsNone -> Some row
                    | _ -> None)
                |> Seq.toList

            let! probeRead =
                if memory.ArrayCopies.IsEmpty then
                    result {
                        let! read =
                            reads |> only "Writable probe requires one exact guarded post-call byte read."

                        let! readBufferAlias = alias read.Buffer

                        do!
                            require
                                (readBufferAlias = allocation.Construction.Owner
                                 && point read.Index 0I
                                 && read.Adaptation.IsNone)
                                "Writable probe post-call read differs from the original byte-zero access."

                        return Some read
                    }
                else
                    Ok None

            let! indexInitial =
                graph.Nodes[init.Index].Children
                |> only "Writable initialization index lacks its exact initializer."

            do! require (point indexInitial 0I) "Writable initialization index is not zero."

            let! initIncidenceValid =
                result {
                    if indexInitial <> init.Initial then
                        return false
                    else
                        let! currentBits = integerBits init.Current
                        return currentBits = counterBits
                }

            do!
                require
                    initIncidenceValid
                    "Writable initialization changed its original counter/initializer incidence."

            let initialMeet =
                graph.Codata.Meets.TryFind init.Index
                |> Option.defaultValue []
                |> List.filter (fun meet -> meet.Consumer = init.Index && meet.Operand = indexInitial)

            let! initialMeet =
                match initialMeet with
                | [] -> Ok None
                | [ meet ] -> Ok(Some meet)
                | _ -> Error "Writable initialization has duplicate source counter adaptations."

            let! initialValue = counterOperand init.Index indexInitial initialMeet
            let cell = Names.value init.Index 0

            let! loads =
                graph.SourceReadings.BindingUses
                |> Map.toList
                |> chooseList (fun (site, row) ->
                    result {
                        if
                            allocation.Construction.Participants.Contains site
                            && row.Binding = init.Index
                            && row.Class = SourceBindingClass.MutableCell
                        then
                            let! siteBits = integerBits site
                            do!
                                require
                                    (siteBits = counterBits)
                                    "Writable initialization load changed its current counter carrier."

                            return Some(MemRefOp.Load(Names.value site 1, cell, [ Names.value site 0 ], counterType, cellType))
                        else
                            return None
                    })

            let! increment =
                numeric.Operations.Values
                |> Seq.filter (fun row ->
                    row.Kind = NumericOperationKind.Add
                    && row.Operands.Length = 2
                    && allocation.Construction.Participants.Contains row.Site
                    && (graph.SourceReadings.BindingUses.TryFind row.Operands[0].Actual
                        |> Option.exists (fun use' -> use'.Binding = init.Index))
                    && point row.Operands[1].Actual 1I)
                |> Seq.toList
                |> only "Writable initialization lost its exact index increment."

            do!
                require
                    (increment.Site = init.Step
                     && increment.Operands[0].Actual = init.Current
                     && increment.Operands[0].Adaptation.IsNone
                     && increment.OperationCarrier = Some(numeric.Values[init.Index].Slot)
                     && increment.Result.Slot = numeric.Values[init.Index].Slot
                     && increment.ResultAdaptation.IsNone)
                    "Writable initialization increment differs from its current counter carrier."

            let! incrementValue =
                counterOperand increment.Site increment.Operands[1].Actual increment.Operands[1].Adaptation

            let! incrementScalar = scalar increment.Site

            do!
                exact
                    (MLIROp.ArithOp(
                        ArithOp.AddI(
                            incrementScalar,
                            Names.value increment.Operands[0].Actual 1,
                            incrementValue,
                            counterType
                        )
                    ))
                    "Writable initialization changed its typed unit increment."

            let! update =
                flat
                |> List.choose (function
                    | MLIROp.MemRefOp(MemRefOp.Store(value, target, indices, element, shape) as operation) when
                        target = cell
                        && value = incrementScalar
                        && element = counterType
                        && shape = cellType
                        && indices.Length = 1
                        ->
                        Some operation
                    | _ -> None)
                |> only "Writable initialization lost its typed index update."

            let! allocationCountScalar = scalar allocation.Count

            do!
                exact
                    (MLIROp.IndexOp(
                        IndexOp.IndexCastU(Names.value allocation.Site 0, allocationCountScalar, capacityType, TIndex)
                    ))
                    "Writable allocation changed its actual capacity operand."

            let expected =
                [
                    MemRefOp.AllocaDynamic(buffer, Names.value allocation.Site 0, byteType, 1)
                    MemRefOp.Alloca(cell, cellType, None)
                    MemRefOp.Store(initialValue, cell, [ Names.value init.Index 1 ], counterType, cellType)
                ]
                @ loads
                @ [ update ]

            let! accesses =
                memory.Operations
                |> Map.toList
                |> chooseList (fun (site, operation) ->
                    result {
                        match operation with
                        | MemoryWitnessOperation.ArrayAllocation row when row = allocation -> return None
                        | MemoryWitnessOperation.ArrayAccess row when row = fill ->
                            let! zeroScalar = scalar zero
                            return Some(site, MemRefOp.Store(zeroScalar, buffer, [ Names.value site 0 ], byteType, arrayType))
                        | MemoryWitnessOperation.ArrayAccess row when Some row = probeRead ->
                            return Some(site, MemRefOp.Load(Names.value site 1, buffer, [ Names.value site 0 ], byteType, arrayType))
                        | MemoryWitnessOperation.ArrayExtent row ->
                            let! sourceAlias = alias row.Source
                            if
                                (sourceAlias = allocation.Site
                                 || sourceAlias = allocation.Construction.Owner)
                                && not (
                                    memory.ArrayCopies.Values
                                    |> Seq.exists (fun copy -> copy.Participants.Contains site)
                                )
                            then
                                return Some(site, MemRefOp.Dim(Names.value site 1, buffer, Names.value site 0, arrayType))
                            else
                                return None
                        | _ -> return None
                    })

            let expected = expected @ List.map snd accesses

            let actual =
                flat
                |> List.choose (function
                    | MLIROp.MemRefOp row -> Some row
                    | _ -> None)

            let! ownedInitCells = requireOwnedCells graph [init.Index] expected
            let boundarySites = Set.union (Set.ofList (allocation.Site :: (accesses |> List.map fst)))
                                    ownedInitCells

            let typedCalls =
                flat
                |> List.choose (function
                    | WritableBufferCall(site, args, result) -> Some(site, args, result)
                    | _ -> None)

            let! site, args, typedResult =
                typedCalls |> only "Writable artifact lost its unique typed native call."

            let! countValue =
                result {
                    match
                        call.Arguments[use'.CountParameter].Adaptation,
                        Alex.Traversal.TransferTypes.meetFor graph site use'.Count
                    with
                    | None, None -> return! scalar use'.Count
                    | Some expected, Some(actual, destination) when expected = actual ->
                        do!
                            require
                                (actual.Adapt = MeetKind.ExtendUnsigned && actual.To = 64)
                                "Writable count has an unsupported source-selected ABI adaptation."

                        let! countScalar = scalar use'.Count

                        do!
                            exact
                                (MLIROp.ArithOp(
                                    ArithOp.ExtUI(
                                        destination,
                                        countScalar,
                                        TInt(IntWidth actual.From),
                                        TInt(IntWidth actual.To)
                                    )
                                ))
                                "Writable count lost its exact source-selected unsigned extension."

                        return destination
                    | _ ->
                        return! Error "Writable count adaptation differs from its original source account."
                }

            let! fd, fdValue =
                match fdOrdinal with
                | None -> Ok(None, None)
                | Some ordinal ->
                    result {
                        let operand = call.Arguments[ordinal]

                        let! value =
                            numeric.Values.TryFind operand.Actual
                            |> need "Writable fd lacks its current source scalar account."

                        let! logicalBits =
                            match value.Slot with
                            | SettledSlot.Integer(bits, _) -> Ok bits
                            | _ -> Error "Writable fd requires its current integer carrier."

                        let! literal =
                            match value.Range, operand.Abi with
                            | ValueRange.Bounded(lower, upper), BoundaryScalar.Integer(32, true) when
                                lower = upper
                                && lower >= bigint System.Int32.MinValue
                                && upper <= bigint System.Int32.MaxValue
                                ->
                                Ok(int64 lower)
                            | _ -> Error "Writable fd requires a current singleton within its declared signed32 ABI."

                        let! source = scalar operand.Actual
                        let sourceType = TInt(IntWidth logicalBits)
                        let abiType = TInt(IntWidth 32)

                        do!
                            exact
                                (MLIROp.ArithOp(ArithOp.ConstI(source, bigint literal, sourceType)))
                                "Writable fd lost its exact source literal."

                        let! actual =
                            result {
                                match operand.Adaptation, Alex.Traversal.TransferTypes.meetFor graph site operand.Actual with
                                | None, None when logicalBits = 32 -> return source
                                | Some expected, Some(current, destination) when expected = current ->
                                    do!
                                        require
                                            (current.Consumer = site
                                             && current.Operand = operand.Actual
                                             && current.From = logicalBits
                                             && current.To = 32)
                                            "Writable fd adaptation differs from its current source carrier or native width."

                                    let! operation =
                                        match current.Adapt with
                                        | MeetKind.ExtendUnsigned when current.From < current.To ->
                                            Ok(ArithOp.ExtUI(destination, source, sourceType, abiType))
                                        | MeetKind.ExtendSigned when current.From < current.To ->
                                            Ok(ArithOp.ExtSI(destination, source, sourceType, abiType))
                                        | MeetKind.Truncate when current.From > current.To ->
                                            Ok(ArithOp.TruncI(destination, source, sourceType, abiType))
                                        | _ -> Error "Writable fd has an unsupported current scalar adaptation."

                                    do! exact (MLIROp.ArithOp operation) "Writable fd lost its exact source-selected scalar adaptation."
                                    return destination
                                | _ -> return! Error "Writable fd adaptation differs from its original source account."
                            }

                        return
                            Some
                                {
                                    Ordinal = ordinal
                                    Source = operand.Actual
                                    LogicalBits = logicalBits
                                    AbiBits = 32
                                    Value = literal
                                    Adaptation = operand.Adaptation
                                },
                            Some { SSA = actual; Type = abiType }
                    }

            let! expectedArguments =
                call.Arguments
                |> mapListIndexed (fun ordinal _ ->
                    if ordinal = use'.Parameter then
                        Ok { SSA = buffer; Type = arrayType }
                    elif ordinal = use'.CountParameter then
                        Ok
                            {
                                SSA = countValue
                                Type = TInt(IntWidth 64)
                            }
                    else
                        fdValue
                        |> need "Writable argument vector contains an unaccounted scalar position.")

            do!
                require
                    (site = use'.Call && args = expectedArguments)
                    "Writable artifact changed its typed ordered native argument vector."

            let! observation =
                probeRead
                |> mapOption (fun read ->
                    result {
                        let! comparison, compared =
                            flat
                            |> List.choose (function
                                | MLIROp.ArithOp(ArithOp.CmpI(result, ICmpPred.Eq, left, right, TInt(IntWidth 8))) when
                                    left = Names.value read.Site 1
                                    ->
                                    Some(result, right)
                                | _ -> None)
                            |> only "Writable artifact lost its fresh byte equality observation."

                        let! expectedByte =
                            flat
                            |> List.choose (function
                                | MLIROp.ArithOp(ArithOp.ConstI(result, value, TInt(IntWidth 8))) when result = compared ->
                                    Some value
                                | _ -> None)
                            |> only "Writable artifact lost its source observation constant."

                        do! require (expectedByte = 102I) "Writable artifact requires the original byte-102 observation profile."
                        return comparison, 102L
                    })

            let yielded operations value =
                match List.tryLast operations with
                | Some(MLIROp.SCFOp(SCFOp.Yield [ (actual, ty) ])) -> actual = value && ty = resultType
                | _ -> false

            let constantYield consumer (expected: int64) operations =
                result {
                    let! value, source, ty =
                        operations
                        |> List.choose (function
                            | MLIROp.ArithOp(ArithOp.ConstI((V(node, _) as source), value, ty)) when value = bigint expected ->
                                Some(value, (NodeId node, source), ty)
                            | _ -> None)
                        |> only "Writable branch lost its exact source constant."

                    let site, source = source

                    let! constantCarrierValid =
                        result {
                            if not (point site value) then
                                return false
                            else
                                let! siteBits = integerBits site
                                return ty = TInt(IntWidth siteBits)
                        }

                    do!
                        require
                            constantCarrierValid
                            "Writable branch constant differs from its current source carrier."

                    let! siteBits = integerBits site

                    let! adapted, adapters =
                        match Alex.Traversal.TransferTypes.meetFor graph consumer site with
                        | None when ty = resultType -> Ok(source, [])
                        | Some(meet, destination) when
                            meet.Consumer = consumer
                            && meet.Operand = site
                            && meet.From = siteBits
                            && TInt(IntWidth meet.To) = resultType
                            && meet.Adapt = MeetKind.ExtendUnsigned
                            ->
                            Ok(destination, [ MLIROp.ArithOp(ArithOp.ExtUI(destination, source, ty, resultType)) ])
                        | _ -> Error "Writable branch lost its exact current result adaptation."

                    return
                        operations = [ MLIROp.ArithOp(ArithOp.ConstI(source, value, ty)) ]
                                     @ adapters
                                     @ [ MLIROp.SCFOp(SCFOp.Yield[adapted, resultType]) ]
                }

            let branch condition operations reason =
                operations
                |> List.choose (function
                    | MLIROp.SCFOp(SCFOp.If(actual, yes, Some no, Some(result, ty))) when
                        actual = condition && ty = resultType
                        ->
                        Some(yes, no, result)
                    | _ -> None)
                |> only reason

            let sourceId =
                function
                | V(node, _) -> Ok(NodeId node)
                | _ -> Error "Writable branch result lacks its original source occurrence."

            let! probe =
                observation
                |> mapOption (fun (comparison, expectedByte) ->
                    result {
                        do! require (resultType = TInt(IntWidth 8)) "Writable probe changed its source byte result."

                        let! byteYes, byteNo, byteResult =
                            branch comparison flat "Writable artifact lost its original observed-byte success/failure branch."

                        let! byteResultId = sourceId byteResult
                        let! yesValid = constantYield byteResultId 0L byteYes

                        let! alternativesValid =
                            if not yesValid then
                                Ok false
                            else
                                constantYield byteResultId (if call.Result.IsSome then 13L else 1L) byteNo

                        do!
                            require
                                alternativesValid
                                "Writable artifact changed its observed-byte source alternatives."

                        return comparison, expectedByte, byteResult
                    })

            let! returned, resultProfile, prefix =
                match call.Result, typedResult with
                | None, None ->
                    result {
                        let! _, _, byteResult =
                            probe |> need "Writable unit result requires its original probe family."

                        return byteResult, None, None
                    }
                | Some(BoundaryScalar.Integer(64, true)), Some raw when raw.Type = TInt(IntWidth 64) ->
                    result {
                        let! logicalBits = integerBits site

                        let! adaptation =
                            call.ResultAdaptation
                            |> need "Writable result lost its current source-selected logical adaptation."

                        do!
                            require
                                (adaptation.Consumer = site
                                 && adaptation.Operand = site
                                 && adaptation.From = 64
                                 && adaptation.To = logicalBits
                                 && adaptation.Adapt = MeetKind.Truncate)
                                "Writable result changed its current source-selected logical adaptation."

                        let! logical =
                            match Alex.Traversal.TransferTypes.meetFor graph site site with
                            | Some(actual, destination) when actual = adaptation -> Ok destination
                            | _ -> Error "Writable result lost its current logical adaptation destination."

                        do!
                            exact
                                (MLIROp.ArithOp(ArithOp.TruncI(logical, raw.SSA, TInt(IntWidth 64), TInt(IntWidth logicalBits))))
                                "Writable result lost its exact typed raw-to-logical adaptation."

                        let sourceComparison kind predicate =
                            result {
                                let! operation =
                                    numeric.Operations.Values
                                    |> Seq.toList
                                    |> filterList (fun row ->
                                        result {
                                            if row.Kind = kind && row.Operands.Length = 2 then
                                                let! leftAlias = alias row.Operands[0].Actual
                                                return leftAlias = site && point row.Operands[1].Actual 0I
                                            else
                                                return false
                                        })
                                    |> Result.bind (only "Writable result lacks its unique current source zero comparison.")

                                let! bits =
                                    match operation.OperationCarrier with
                                    | Some(SettledSlot.Integer(bits, _)) -> Ok bits
                                    | _ -> Error "Writable comparison lacks its current integer operation carrier."

                                let ty = TInt(IntWidth bits)

                                // A narrowed VarRef is an already settled source occurrence,
                                // separate from any adaptation owned by this comparison.
                                let leftOccurrence = operation.Operands[0].Actual
                                let! leftBits = integerBits leftOccurrence

                                let! leftSource, occurrenceAdaptation =
                                    result {
                                        match Alex.Traversal.TransferTypes.meetFor graph leftOccurrence leftOccurrence with
                                        | None when leftBits = logicalBits -> return logical, None
                                        | Some(meet, destination) when
                                            meet.Consumer = leftOccurrence
                                            && meet.Operand = leftOccurrence
                                            && meet.From = logicalBits
                                            && meet.To = leftBits
                                            && meet.From > meet.To
                                            && meet.Adapt = MeetKind.Truncate
                                            ->
                                            do!
                                                exact
                                                    (MLIROp.ArithOp(
                                                        ArithOp.TruncI(
                                                            destination,
                                                            logical,
                                                            TInt(IntWidth logicalBits),
                                                            TInt(IntWidth leftBits)
                                                        )
                                                    ))
                                                    "Writable comparison lost its exact source occurrence adaptation."

                                            return destination, Some meet
                                        | _ ->
                                            return! Error "Writable comparison differs from its current source occurrence carrier."
                                    }

                                let operand ordinal =
                                    result {
                                        let operand = operation.Operands[ordinal]
                                        let! from = integerBits operand.Actual
                                        let! source = if ordinal = 0 then Ok leftSource else scalar operand.Actual

                                        match
                                            operand.Adaptation, Alex.Traversal.TransferTypes.meetFor graph operation.Site operand.Actual
                                        with
                                        | None, None when from = bits -> return source
                                        | Some expected, Some(actual, destination) when
                                            expected = actual
                                            && actual.Consumer = operation.Site
                                            && actual.Operand = operand.Actual
                                            && actual.From = from
                                            && actual.To = bits
                                            ->
                                            let fromType = TInt(IntWidth from)

                                            let! adaptation =
                                                match actual.Adapt with
                                                | MeetKind.ExtendUnsigned when from < bits ->
                                                    Ok(ArithOp.ExtUI(destination, source, fromType, ty))
                                                | MeetKind.ExtendSigned when from < bits ->
                                                    Ok(ArithOp.ExtSI(destination, source, fromType, ty))
                                                | MeetKind.Truncate when from > bits ->
                                                    Ok(ArithOp.TruncI(destination, source, fromType, ty))
                                                | _ -> Error "Writable comparison has an unsupported current scalar adaptation."

                                            do!
                                                exact
                                                    (MLIROp.ArithOp adaptation)
                                                    "Writable comparison lost its exact source-selected operand adaptation."

                                            return destination
                                        | _ ->
                                            return! Error "Writable comparison differs from its current operand/consumer meet."
                                    }

                                let zeroOperand = operation.Operands[1].Actual
                                let! zeroOperandScalar = scalar zeroOperand
                                let! zeroOperandBits = integerBits zeroOperand

                                do!
                                    exact
                                        (MLIROp.ArithOp(ArithOp.ConstI(zeroOperandScalar, 0I, TInt(IntWidth zeroOperandBits))))
                                        "Writable comparison lost its exact source zero literal."

                                let! left = operand 0
                                let! right = operand 1
                                let! result = scalar operation.Site

                                do!
                                    exact
                                        (MLIROp.ArithOp(ArithOp.CmpI(result, predicate, left, right, ty)))
                                        "Writable result lost its exact source-selected comparison."

                                let! observedAdaptation =
                                    match occurrenceAdaptation, operation.Operands[0].Adaptation with
                                    | None, adaptation
                                    | adaptation, None -> Ok adaptation
                                    | Some _, Some _ ->
                                        Error "Writable comparison requires more than its finite source adaptation profile."

                                return result, bits, observedAdaptation
                            }

                        let! negative, negativeBits, _ =
                            sourceComparison NumericOperationKind.Less ICmpPred.Slt

                        do!
                            require
                                (negativeBits = adaptation.To)
                                "Writable negative comparison changed its current logical carrier."

                        let! zero, observedBits, zeroAdaptation =
                            sourceComparison NumericOperationKind.Equal ICmpPred.Eq

                        let! errorBody, remaining, returned =
                            branch negative body "Writable result lost its original negative branch."

                        let! eofBody, positiveBody, remainingResult =
                            branch zero remaining "Writable result lost its original zero branch."

                        let! returnedId = sourceId returned
                        let! errorValid = constantYield returnedId 11L errorBody

                        let! continuationValid =
                            if not errorValid then
                                Ok false
                            else
                                result {
                                    let! remainingResultId = sourceId remainingResult
                                    let! eofValid = constantYield remainingResultId 12L eofBody
                                    return eofValid && yielded remaining remainingResult
                                }

                        do!
                            require
                                continuationValid
                                "Writable result changed its exact source error/zero continuation."

                        let! account =
                            numeric.ForeignResultUses
                            |> List.filter (fun row ->
                                row.Application.Call = site && row.Application.Declaration = imported.Binding)
                            |> only "Writable result lost its exact current same-call source account."

                        let! hypothesis =
                            account.Application.Hypothesis
                            |> need "Writable result lacks its separate behavior hypothesis."

                        do!
                            require
                                (hypothesis.Lower = ForeignResultBound.Constant -1I
                                 && hypothesis.Upper = ForeignResultBound.Argument use'.CountParameter
                                 && List.contains hypothesis boundary.ResultHypotheses
                                 && (account.Application.Arguments |> List.map (fun row -> row.Index, row.Node)) = (call.Arguments
                                                                                                                    |> List.map
                                                                                                                        _.Actual
                                                                                                                    |> List.indexed)
                                 && List.map fst account.Claims = [
                                     ForeignResultProofRole.LogicalCoverage
                                     ForeignResultProofRole.AbiNarrowing
                                 ]
                                 && (List.map snd account.Claims |> Set.ofList).Count = 2)
                                "Writable result differs from its exact current hypothesis, ordered actuals or claim roles."

                        let! proof =
                            catalog.Proof |> need "Writable result lacks its current proof inventory."

                        let! claimPairs =
                            account.Claims
                            |> mapList (fun (role, citizen) ->
                                result {
                                    let! info =
                                        graph.CurrentClaims.TryFind citizen
                                        |> need "Writable result lost its exact current claim citizen."

                                    do!
                                        require
                                            (use'.Participants.Contains citizen
                                             && List.contains info proof.Obligations
                                             && (match info.Body with
                                                 | ObligationBody.ForeignResultCoverage model ->
                                                     model.Application = account.Application
                                                     && model.Role = role
                                                     && model.ResultRange = ValueRange.Bounded(-1I, count)
                                                     && model.AbiRange = ValueRange.Bounded(-(1I <<< 63), (1I <<< 63) - 1I)
                                                 | _ -> false))
                                            "Writable result coverage is absent or stale."

                                    return info.Id, info
                                })

                        let claims = Map.ofList claimPairs

                        let! prefix =
                            match probe, probeRead with
                            | Some(comparison, _, byteResult), Some read ->
                                result {
                                    let! _, _, positiveResult =
                                        branch comparison positiveBody "Writable result lost its positive-arm byte branch."

                                    do!
                                        require
                                            (yielded positiveBody positiveResult
                                             && positiveResult = byteResult
                                             && (OperationStructure.flatten positiveBody
                                                 |> List.contains (
                                                     MLIROp.MemRefOp(
                                                         MemRefOp.Load(
                                                             Names.value read.Site 1,
                                                             buffer,
                                                             [ Names.value read.Site 0 ],
                                                             byteType,
                                                             arrayType
                                                         )
                                                     )
                                                 )))
                                            "Writable result changed its original positive probe continuation."

                                    return None
                                }
                            | None, None ->
                                result {
                                    let! snapshot =
                                        prepareWritablePrefixSnapshot
                                            input
                                            {
                                                Buffer = buffer
                                                BufferOrigin = allocation.Construction.Owner
                                                LogicalResult = logical
                                                Call = site
                                                Scope = owner
                                                PositiveRegion = positiveBody
                                                Count = count
                                                Capacity = capacity
                                                ResultType = resultType
                                            }
                                            checkedText

                                    return Some snapshot
                                }
                            | _ -> Error "Writable caller must match exactly one complete probe or prefix family."

                        return
                            returned,
                            Some
                                {
                                    Hypothesis = hypothesis
                                    Claims = claims
                                    LogicalBits = adaptation.To
                                    ObservedBits = observedBits
                                    ZeroAdaptation = zeroAdaptation
                                },
                            prefix
                    }
                | _ -> Error "Writable result differs from its exact typed native result signature."

            do!
                exact
                    (MLIROp.FuncOp(Return [ { SSA = returned; Type = resultType } ]))
                    "Writable artifact return differs from its original observed-byte branch."

            let! proof =
                catalog.Proof
                |> need "Writable artifact lacks its source and typed proof inventory."

            let coverage citizen body =
                result {
                    let! info =
                        graph.CurrentClaims.TryFind citizen
                        |> need "Writable artifact lost its exact coverage citizen."

                    do!
                        require
                            (info.Body = body && List.contains info proof.Obligations)
                            "Writable artifact coverage is absent or stale."

                    return info
                }

            let sourceClaims =
                graph.CurrentClaims
                |> Map.toList
                |> List.choose (fun (citizen, info) ->
                    let owned =
                        graph.ObligationSources.TryFind citizen
                        |> Option.exists (
                            List.exists (function
                                | first :: _ -> first = allocation.Site
                                | _ -> false)
                        )

                    match info.Body with
                    | ObligationBody.ContinuationLayout _
                    | ObligationBody.CapacityFits _ when owned && List.contains info proof.Obligations -> Some info
                    | _ -> None)

            do! require (sourceClaims.Length = 2) "Writable artifact lacks its exact byte-layout/capacity claims."

            let! countCoverageClaim =
                coverage use'.CountCoverage (ObligationBody.IntegerRepresentationCoverage(count, count, 0I, capacity))

            let! storageCoverageClaim =
                coverage use'.StorageCoverage (ObligationBody.IntegerRepresentationCoverage(0I, 255I, 0I, 255I))

            let coverageClaims =
                [
                    countCoverageClaim
                    storageCoverageClaim
                ]

            let! caller =
                match probe, probeRead, prefix with
                | Some(_, expectedByte, _), Some read, None -> Ok(WritableProbe(read.Site, 0L, expectedByte))
                | None, None, Some prefix -> Ok(WritablePrefix prefix)
                | _ -> Error "Writable caller must match exactly one complete probe or prefix family."

            let prefixSites, prefixMemory, prefixClaims =
                match caller with
                | WritableProbe _ -> Set.empty, [], []
                | WritablePrefix prefix -> prefix.Sites, prefix.Memory, prefix.Claims.Values |> Seq.toList

            do!
                require
                    (checkedText.IsNone || (match caller with WritablePrefix _ -> true | _ -> false))
                    "Writable checked text requires its exact guarded prefix continuation."

            let checkedSites, checkedMemory =
                match checkedText with
                | None -> Set.empty, []
                | Some checkedPlan -> checkedPlan.Sites, checkedPlan.Memory

            let! callbacks = prepareClosedCallbacks input

            let callbackMemorySet =
                callbacks
                |> List.collect closedCallbackMemory
                |> Set.ofList

            let callbackLocalMemory =
                if callbackMemorySet.IsEmpty then []
                else actual |> List.filter callbackMemorySet.Contains

            let requiredSites =
                Set.union (Set.ofSeq memory.Operations.Keys) (Set.ofSeq memory.ArrayCopies.Keys)

            do!
                validateWritableMemoryInventory
                    requiredSites
                    [ boundarySites, expected
                      prefixSites, prefixMemory
                      checkedSites, checkedMemory
                      Set.empty, callbackLocalMemory ]
                    actual

            return
                Some
                    {
                        Use = use'
                        Declaration = declaration
                        Import = imported
                        Call = call
                        Fd = fd
                        Allocation = allocation
                        Function = name
                        Symbol = imported.Symbol
                        Memory = expected @ prefixMemory
                        Sites = Set.union boundarySites prefixSites
                        Claims =
                            (sourceClaims
                             @ coverageClaims
                             @ prefixClaims
                             @ (resultProfile
                                |> Option.map (fun row -> row.Claims.Values |> Seq.toList)
                                |> Option.defaultValue [])
                             |> List.map (fun row -> row.Id, row)
                             |> Map.ofList)
                        Caller = caller
                        FillIndex = init.Index
                        Fill = fill.Site
                        CounterBits = counterBits
                        Result = resultProfile
                        ResultType = resultType
                    }
    }

type WritableBufferResultEvidence =
    {
        Hypothesis: ForeignResultHypothesis
        Coverage: string list
        LogicalBits: int
        ObservedBits: int
        LogicalAdaptation: int
        ZeroAdaptation: int option
        NegativeComparison: int
        ZeroComparison: int
        NegativeBranch: int
        ZeroBranch: int
        PositiveEntry: int
        ByteResult: int option
        ZeroResult: int
        Result: int
    }

type WritableProbeEvidence =
    {
        ReadSite: int
        ReadIndex: int64
        ComparedByte: int64
        Read: int
        Comparison: int
    }

type WritablePrefixEvidence =
    {
        CopySite: int
        AllocationSite: int
        LengthSite: int
        Allocation: int
        IndexCell: int
        Initialization: int
        LoopHeader: int
        LoopExit: int
        Read: int
        Copy: int
        Increment: int
        Length: int
        CountValue: int
        CountBits: int
        CountAdaptation: int option
        Coverage: string list
        RefinedCoverage: string
    }

type WritableCallerEvidence =
    | ProbeEvidence of WritableProbeEvidence
    | PrefixEvidence of WritablePrefixEvidence

type WritableBufferEvidence =
    {
        BitcodeSha256: string
        DataLayout: string
        Function: string
        Symbol: string
        CallSite: int
        Declaration: int
        AllocationSite: int
        Capacity: int64
        Count: int64
        Allocation: int
        IndexCell: int
        Initialization: int
        Fill: int
        LoopHeader: int
        LoopExit: int
        NativeCall: int
        Caller: WritableCallerEvidence
        CountCoverage: string
        StorageCoverage: string
        BufferParameter: int
        CountParameter: int
        Fd: WritableBufferScalarEvidence option
        Result: WritableBufferResultEvidence option
        CheckedText: CheckedTextLoweredEvidence option
        Hypothesis: BAREWire.Descriptors.ExternalExecutionHypothesis
        ClosedPointers: bool
        CheckerSha256: string
        ObserverLibrarySha256: string
    }

/// Finite backend correspondence only. The descriptor does not prove that the
/// external function writes any particular byte or returns successfully.
let verifyWritableBufferBitcode path (plan: WritableBufferPlan) : Result<WritableBufferEvidence, string> =
    result {
        let prefix =
            match plan.Caller with
            | WritablePrefix prefix -> Some prefix
            | WritableProbe _ -> None

        let checkedText=prefix |> Option.bind _.CheckedText

        let capacity = int64 plan.Allocation.MinimumCount

        let! countInfo =
            plan.Claims.Values
            |> Seq.filter (fun info -> info.Kind = "foreign-writable-buffer-count")
            |> Seq.toList
            |> only "Writable evidence lost its exact count coverage citizen."

        let! count =
            match countInfo.Body with
            | ObligationBody.IntegerRepresentationCoverage(lower, upper, minimum, maximum) when
                lower = upper && minimum = 0I && maximum = plan.Allocation.MinimumCount
                ->
                Ok(int64 lower)
            | _ -> Error "Writable evidence changed its current singleton count coverage."

        do!
            require
                (plan.CounterBits > 0 && plan.CounterBits % 8 = 0)
                "Writable initialization counter lacks its exact whole-byte physical carrier."

        let counterBytes = plan.CounterBits / 8
        let! image = EnvironmentLLVM.observe path

        let! fn =
            image.Functions
            |> List.filter (fun row -> row.Symbol = plan.Function)
            |> only "Writable linker input lost its original function."

        do!
            require
                (fn.Parameters.IsEmpty
                 && fn.Result.IntegerBits = (match plan.ResultType with
                                             | TInt(IntWidth bits) -> Some bits
                                             | _ -> None)
                 && fn.CallingConvention = 0u
                 && not fn.Variadic)
                "Writable linker input changed its original closed byte-result activation."

        let rows = fn.Instructions
        let instructions = rows |> List.map (fun row -> row.Index, row) |> Map.ofList
        let blocks = fn.ControlFlow |> List.map (fun row -> row.Index, row) |> Map.ofList
        let! predecessors, blockSet, dominators = observedDominators fn
        let computed (row: EnvironmentLLVM.Instruction) = EnvironmentLLVM.Computed row.Index
        let integer value = EnvironmentLLVM.Integer(8, value)

        let counter value =
            EnvironmentLLVM.Integer(plan.CounterBits, value)

        let dominates (first: EnvironmentLLVM.Instruction) (last: EnvironmentLLVM.Instruction) =
            if first.Block = last.Block then
                first.Index < last.Index
            else
                dominators[last.Block].Contains first.Block

        let byteStorage (row: EnvironmentLLVM.Instruction) =
            row.MemoryType
            |> Option.exists (fun ty -> ty.Kind = 8 && ty.IntegerBits = Some 8)

        let! nativeCall =
            rows
            |> List.filter (fun row ->
                row.Opcode = 45
                && row.Callee = Some plan.Symbol
                && row.CallTarget = Some(EnvironmentLLVM.Global plan.Symbol))
            |> only "Writable linker input lost its exact native call."

        let allocations = rows |> List.filter (fun row -> row.Opcode = 26)

        do!
            require
                (allocations.Length = (if checkedText.IsSome then 8 elif prefix.IsSome then 4 else 2))
                "Writable linker input changed its complete byte/index allocation inventory."

        let! allocation =
            allocations
            |> List.filter (fun row ->
                row.Operands = [ EnvironmentLLVM.Integer(64, capacity) ]
                && byteStorage row
                && row.Alignment = 1
                && row.AddressSpace = Some 0u)
            |> only "Writable linker input changed its exact source byte capacity allocation."

        let! cell =
            allocations
            |> List.filter (fun row ->
                row.Operands = [ EnvironmentLLVM.Integer(64, 1L) ]
                && dominates row nativeCall
                && (row.MemoryType
                    |> Option.exists (fun ty -> ty.Kind = 8 && ty.IntegerBits = Some plan.CounterBits))
                && row.Alignment = counterBytes
                && row.AddressSpace = Some 0u)
            |> only "Writable linker input lost its distinct initialization index cell."

        let! initialization =
            rows
            |> List.filter (fun row ->
                row.Opcode = 28
                && row.Bits = plan.CounterBits
                && row.Alignment = counterBytes
                && row.Operands = [ counter 0L; computed cell ])
            |> only "Writable linker input changed its zero index initialization."

        let loads =
            rows
            |> List.filter (fun row -> row.Opcode = 27 && row.Operands = [ computed cell ])

        do!
            require
                (loads.Length = 2
                 && (loads
                     |> List.forall (fun row -> row.Bits = plan.CounterBits && row.Alignment = counterBytes)))
                "Writable linker input changed its exact index-read inventory."

        let! guard =
            rows
            |> List.filter (fun row ->
                row.Opcode = 42
                && row.Comparison = Some 36
                && row.Operands.Length = 2
                && (loads |> List.exists (fun load -> row.Operands.Head = computed load))
                && row.Operands[1] = counter capacity
                && instructions[blocks[row.Block].Terminator].BranchCondition = Some(computed row))
            |> only "Writable linker input lost its exact initialization count bound."

        let header = blocks[guard.Block]

        let! guardLoad =
            loads
            |> List.filter (fun row -> guard.Operands.Head = computed row)
            |> only "Writable initialization guard lost its own index read."

        do!
            require
                (header.Successors.Length = 2
                 && guardLoad.Block = header.Index
                 && guardLoad.Index < header.Terminator
                 && dominates initialization guard)
                "Writable initialization guard does not freshly read its initialized index."

        let! increment =
            rows
            |> List.filter (fun row ->
                row.Opcode = 8
                && row.Bits = plan.CounterBits
                && row.Operands.Length = 2
                && (loads |> List.exists (fun load -> row.Operands.Head = computed load))
                && row.Operands[1] = counter 1L)
            |> only "Writable initialization changed its exact unit increment."

        let! current =
            loads
            |> List.filter (fun row -> increment.Operands.Head = computed row)
            |> only "Writable initialization increment lost its own index read."

        let! update =
            rows
            |> List.filter (fun row ->
                row.Opcode = 28
                && row.Bits = plan.CounterBits
                && row.Alignment = counterBytes
                && row.Operands = [ computed increment; computed cell ])
            |> only "Writable initialization lost its exact index update."

        let normalizeIndex operand =
            match operand with
            | EnvironmentLLVM.Computed id ->
                match instructions.TryFind id with
                | Some row when row.Opcode = 31 && row.Bits = 64 && row.Operands.Length = 1 -> row.Operands.Head
                | _ -> operand
            | _ -> operand

        let! fillAddress =
            rows
            |> List.filter (fun row ->
                row.Opcode = 29
                && row.Operands.Length = 2
                && row.Operands.Head = computed allocation
                && normalizeIndex row.Operands[1] = computed current
                && byteStorage row
                && row.AddressSpace = Some 0u
                && row.InBounds = Some true)
            |> only "Writable initialization address lost its original allocation/index."

        let! fill =
            rows
            |> List.filter (fun row ->
                row.Opcode = 28
                && row.Bits = 8
                && row.Alignment = 1
                && row.Operands = [ integer 0L; computed fillAddress ])
            |> only "Writable linker input changed its exact zero fill."

        let exit = header.Successors[1]

        do!
            require
                (predecessors exit = [ header.Index ] && dominators[exit].Contains header.Index)
                "Writable initialization exit bypasses its complete loop."

        let preheader = blocks[initialization.Block]

        do!
            require
                (initialization.Block <> header.Index
                 && initialization.Block <> update.Block
                 && preheader.Successors = [ header.Index ]
                 && initialization.Index < preheader.Terminator
                 && instructions[preheader.Terminator].Opcode = 2
                 && instructions[preheader.Terminator].BranchCondition.IsNone
                 && Set.ofList (predecessors header.Index) = Set.ofList [ initialization.Block; update.Block ]
                 && (predecessors header.Index).Length = 2)
                "Writable initialization lost its unique preheader and backedge."

        let step (pending, seen: Set<int>) =
            match pending with
            | [] -> Ok None
            | block :: rest when block = header.Index || seen.Contains block -> Ok(Some(None, (rest, seen)))
            | block :: rest ->
                result {
                    do!
                        require
                            (block <> exit
                             && not blocks[block].Successors.IsEmpty
                             && dominators[block].Contains header.Index)
                            "Writable initialization body bypasses its complete iteration."

                    return Some(Some block, (blocks[block].Successors @ rest, seen.Add block))
                }

        let! unfoldedRegion = unfoldList step ([ header.Successors[0] ], Set.empty)

        let region =
            unfoldedRegion
            |> List.choose id
            |> Set.ofList

        do!
            require
                (not (region.Contains initialization.Block)
                 && blocks[update.Block].Successors = [ header.Index ]
                 && (predecessors header.Index |> List.filter region.Contains) = [ update.Block ]
                 && dominates fill update
                 && dominates increment update)
                "Writable initialization can reset or bypass its complete zero fill/index update."

        for block in region do
            do!
                require
                    (predecessors block
                     |> List.forall (fun parent -> parent = header.Index || region.Contains parent))
                    "Writable initialization body has an outside entry."

        do! requireAcyclic predecessors "Writable initialization body contains an internal cycle." region

        let forward target =
            predecessors target
            |> List.filter (fun source -> source <> update.Block || target <> header.Index)

        if prefix.IsNone then
            do! requireAcyclic forward "Writable control flow contains an unaccounted cycle." blockSet

        let! nativeCall =
            rows
            |> List.filter (fun row ->
                row.Opcode = 45
                && row.Callee = Some plan.Symbol
                && row.CallTarget = Some(EnvironmentLLVM.Global plan.Symbol))
            |> only "Writable linker input lost its exact native call."

        let! signatureValid =
            match nativeCall.CallSignature with
            | None -> Ok false
            | Some signature ->
                result {
                    let! expectedParameters =
                        plan.Import.Parameters
                        |> mapList (fun (_, scalar) ->
                            match scalar with
                            | BoundaryScalar.WritableBytes _ -> Ok(12, None)
                            | BoundaryScalar.Integer(bits, _) -> Ok(8, Some bits)
                            | _ -> Error "Writable native signature contains an unaccounted ABI position.")

                    return
                        (signature.Parameters |> List.map (fun ty -> ty.Kind, ty.IntegerBits)) = expectedParameters
                        && (match plan.Result with
                            | None -> signature.Result.Kind = 0
                            | Some _ -> signature.Result.Kind = 8 && signature.Result.IntegerBits = Some 64)
                        && signature.CallingConvention = 0u
                        && not signature.Variadic
                }

        do!
            require
                signatureValid
                "Writable linker input changed its exact native byte-pointer/count/result signature."

        do!
            require
                (nativeCall.Operands.Length = plan.Call.Arguments.Length
                 && nativeCall.Operands[plan.Use.CountParameter] = EnvironmentLLVM.Integer(64, count))
                "Writable linker input changed its exact requested native count."

        let bufferOperand = nativeCall.Operands[plan.Use.Parameter]

        let! addressChain =
            if bufferOperand = computed allocation then
                Ok []
            else
                result {
                    let! pointer =
                        match bufferOperand with
                        | EnvironmentLLVM.Computed id -> Ok instructions[id]
                        | _ -> Error "Writable native pointer is not its original allocated byte address."

                    do!
                        require
                            (pointer.Opcode = 40 && pointer.Operands.Length = 1)
                            "Writable native pointer has an unsupported address conversion."

                    let! address =
                        match pointer.Operands.Head with
                        | EnvironmentLLVM.Computed id -> Ok instructions[id]
                        | _ -> Error "Writable native address lost its exact allocation."

                    let! baseAddress, offset =
                        if
                            address.Opcode = 8
                            && address.Bits = 64
                            && address.Operands.Length = 2
                            && address.Operands[1] = EnvironmentLLVM.Integer(64, 0L)
                        then
                            match address.Operands.Head with
                            | EnvironmentLLVM.Computed id -> Ok(instructions[id], [ address ])
                            | _ -> Error "Writable descriptor base address is unsupported."
                        else
                            Ok(address, [])

                    do!
                        require
                            (baseAddress.Opcode = 39
                             && baseAddress.Bits = 64
                             && baseAddress.Operands = [ computed allocation ])
                            "Writable native pointer changed its actual allocation or descriptor offset."

                    return baseAddress :: offset @ [ pointer ]
                }

        let! expectedArguments =
            plan.Call.Arguments
            |> mapListIndexed (fun ordinal _ ->
                if ordinal = plan.Use.Parameter then
                    Ok bufferOperand
                elif ordinal = plan.Use.CountParameter then
                    Ok(EnvironmentLLVM.Integer(64, count))
                else
                    result {
                        let! fd =
                            plan.Fd
                            |> need "Writable native vector contains an unaccounted scalar position."

                        do! require (ordinal = fd.Ordinal) "Writable native vector changed its declared fd ordinal."
                        return EnvironmentLLVM.Integer(fd.AbiBits, fd.Value)
                    })

        do!
            require
                (nativeCall.Operands = expectedArguments)
                "Writable linker input changed its exact ordered native argument vector or fd scalar."

        let helpers =
            rows
            |> List.filter (fun row -> row.Opcode = 45 && row.Index <> nativeCall.Index)

        do!
            require
                ((helpers |> List.map _.Callee |> List.sort) = (if checkedText.IsSome then
                                                                    [Some "__clef_requirement_0";Some "__clef_requirement_1";Some "__clef_requirement_2"
                                                                     Some "__clef_requirement_3";Some "__clef_requirement_3";Some "__clef_requirement_4"
                                                                     Some "__clef_requirement_5";Some "__clef_requirement_5";Some "__clef_requirement_6"]
                                                                elif prefix.IsSome then
                                                                    [
                                                                        Some "__clef_requirement_0"
                                                                        Some "__clef_requirement_1"
                                                                        Some "__clef_requirement_2"
                                                                        Some "__clef_requirement_3"
                                                                        Some "__clef_requirement_3"
                                                                    ]
                                                                else
                                                                    [
                                                                        Some "__clef_requirement_0"
                                                                        Some "__clef_requirement_1"
                                                                        Some "__clef_requirement_2"
                                                                    ])
                 && (helpers
                     |> List.forall (fun row ->
                         row.CallTarget = Option.map EnvironmentLLVM.Global row.Callee
                         && row.Operands.Length = 1)))
                "Writable linker input contains an unaccounted call."

        let helper name =
            helpers
            |> List.filter (fun row -> row.Callee = Some name)
            |> only "Writable linker input lost its original requirement call."

        let! constructionGuard = helper "__clef_requirement_0"
        let! fillGuard = helper "__clef_requirement_1"

        // EnvironmentLLVM records LLVM's sign-extended integer observation:
        // the true i1 bit pattern is -1 here, not a source integer convention.
        do!
            require
                (constructionGuard.Operands = [ EnvironmentLLVM.Integer(1, -1L) ]
                 && dominates constructionGuard allocation)
                "Writable allocation lost its original nonnegative construction guard."

        let! lower =
            rows
            |> List.filter (fun row ->
                row.Opcode = 42
                && row.Comparison = Some 35
                && row.Operands = [ computed current; counter 0L ])
            |> only "Writable initialization lost its original lower index guard."

        let lowerBlock = blocks[lower.Block]

        do!
            require
                (lower.Block = current.Block
                 && lower.Block = header.Successors[0]
                 && lowerBlock.Successors.Length = 2
                 && instructions[lowerBlock.Terminator].BranchCondition = Some(computed lower))
                "Writable initialization lower bound lost its exact controlling branch."

        let! upper =
            rows
            |> List.filter (fun row ->
                row.Opcode = 42
                && row.Comparison = Some 36
                && row.Operands = [ computed current; counter capacity ]
                && row.Block = lowerBlock.Successors[0])
            |> only "Writable initialization lost its original upper index guard."

        let expectedFillPredicate: EnvironmentLLVM.PhiIncoming list =
            [
                {
                    Value = EnvironmentLLVM.Integer(1, 0L)
                    Predecessor = lowerBlock.Successors[1]
                }
                {
                    Value = computed upper
                    Predecessor = lowerBlock.Successors[0]
                }
            ]

        let! fillPredicate =
            rows
            |> List.filter (fun row -> row.Bits = 1 && Set.ofList row.PhiIncoming = Set.ofList expectedFillPredicate)
            |> only "Writable initialization lost its exact guarded write predicate."

        do!
            require
                (fillGuard.Operands = [ computed fillPredicate ]
                 && dominates fillGuard fill
                 && blocks[lowerBlock.Successors[0]].Successors = [ fillPredicate.Block ]
                 && blocks[lowerBlock.Successors[1]].Successors = [ fillPredicate.Block ])
                "Writable initialization store bypasses its exact original requirement."

        let finish caller resultEvidence checkedEvidence =
            result {
                let hash file =
                    System.IO.File.ReadAllBytes file
                    |> System.Security.Cryptography.SHA256.HashData
                    |> System.Convert.ToHexString

                let! library =
                    System.Diagnostics.Process.GetCurrentProcess().Modules
                    |> Seq.cast<System.Diagnostics.ProcessModule>
                    |> Seq.filter (fun row -> row.ModuleName.StartsWith("libLLVM", System.StringComparison.Ordinal))
                    |> Seq.toList
                    |> only "Writable observer lacks its loaded library identity."

                let coverage body =
                    plan.Claims.Values
                    |> Seq.filter (fun info -> info.Body = body)
                    |> Seq.toList
                    |> only "Writable evidence lost its exact coverage anchor."

                let! countCoverage =
                    coverage (
                        ObligationBody.IntegerRepresentationCoverage(
                            bigint count,
                            bigint count,
                            0I,
                            bigint capacity
                        )
                    )

                let! storageCoverage =
                    coverage (ObligationBody.IntegerRepresentationCoverage(0I, 255I, 0I, 255I))

                return
                    {
                        BitcodeSha256 = image.Sha256
                        DataLayout = image.DataLayout
                        Function = fn.Symbol
                        Symbol = plan.Symbol
                        CallSite = NodeId.value plan.Use.Call
                        Declaration = NodeId.value plan.Use.Declaration
                        AllocationSite = NodeId.value plan.Allocation.Site
                        Capacity = capacity
                        Count = count
                        Allocation = allocation.Index
                        IndexCell = cell.Index
                        Initialization = initialization.Index
                        Fill = fill.Index
                        LoopHeader = header.Index
                        LoopExit = exit
                        NativeCall = nativeCall.Index
                        Caller = caller
                        CountCoverage = countCoverage.Id
                        StorageCoverage = storageCoverage.Id
                        BufferParameter = plan.Use.Parameter
                        CountParameter = plan.Use.CountParameter
                        Fd = plan.Fd
                        Result = resultEvidence
                        CheckedText = checkedEvidence
                        Hypothesis = plan.Declaration.Contract.Hypothesis
                        ClosedPointers = true
                        CheckerSha256 = hash typeof<WritableBufferEvidence>.Assembly.Location
                        ObserverLibrarySha256 = hash library.FileName
                    }
            }

        let observeScalarResult (profile: WritableBufferResultPlan) =
            result {
                let! logical =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 30
                        && row.Bits = profile.LogicalBits
                        && row.Operands = [ computed nativeCall ])
                    |> only "Writable result lost its exact raw-to-logical adaptation."

                let compare predicate value bits reason =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 42
                        && row.Comparison = Some predicate
                        && row.Operands = [ computed value; EnvironmentLLVM.Integer(bits, 0L) ])
                    |> only reason

                let! negative =
                    compare 40 logical profile.LogicalBits "Writable result changed its exact negative comparison."

                let! zero =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 42
                        && row.Comparison = Some 32
                        && row.Operands.Length = 2
                        && row.Operands[1] = EnvironmentLLVM.Integer(profile.ObservedBits, 0L)
                        && (match profile.ZeroAdaptation, row.Operands.Head with
                            | None, value -> profile.ObservedBits = profile.LogicalBits && value = computed logical
                            | Some meet, EnvironmentLLVM.Computed id when
                                meet.From = profile.LogicalBits
                                && meet.To = profile.ObservedBits
                                && meet.Adapt = MeetKind.Truncate
                                ->
                                let cast = instructions[id]

                                cast.Opcode = 30
                                && cast.Bits = profile.ObservedBits
                                && (cast.Operands = [ computed logical ] || cast.Operands = [ computed nativeCall ])
                            | _ -> false))
                    |> only "Writable result lost its source-selected zero-arm adaptation or comparison."

                let! observed =
                    match zero.Operands.Head with
                    | EnvironmentLLVM.Computed id -> Ok instructions[id]
                    | _ -> Error "Writable result zero comparison lost its adapted value."

                let conditional (comparison: EnvironmentLLVM.Instruction) =
                    result {
                        let block = blocks[comparison.Block]
                        let branch = instructions[block.Terminator]

                        do!
                            require
                                (branch.Opcode = 2
                                 && branch.BranchCondition = Some(computed comparison)
                                 && block.Successors.Length = 2)
                                "Writable result lost its exact controlling branch."

                        return block, branch
                    }

                let! negativeBlock, negativeBranch = conditional negative
                let! zeroBlock, zeroBranch = conditional zero

                do!
                    require
                        (negative.Block = nativeCall.Block
                         && dominates nativeCall logical
                         && dominates logical negative
                         && zero.Block = negativeBlock.Successors[1]
                         && dominates observed zero)
                        "Writable result lost its exact source-selected negative/zero ordering."

                return logical, observed, negative, zero, negativeBlock, negativeBranch, zeroBlock, zeroBranch
            }

        let verifyRawResultConsumers
            (logical: EnvironmentLLVM.Instruction)
            (observed: EnvironmentLLVM.Instruction)
            (extra: EnvironmentLLVM.Instruction list)
            =
            let rawConsumers =
                rows
                |> List.filter (fun row ->
                    row.Operands
                    @ List.map (fun (incoming: EnvironmentLLVM.PhiIncoming) -> incoming.Value) row.PhiIncoming
                    |> List.exists (containsOperand (computed nativeCall)))
                |> List.map _.Index
                |> Set.ofList

            let expectedRawConsumers =
                logical :: observed :: extra
                |> List.filter (fun row -> row.Operands = [ computed nativeCall ])
                |> List.map _.Index
                |> Set.ofList

            require
                (rawConsumers = expectedRawConsumers)
                "Writable raw result escaped its exact source-selected adaptation inventory."

        let verifyPrefixSnapshot (prefix: WritablePrefixSnapshotPlan) =
            result {
                let! profile =
                    plan.Result |> need "Writable prefix requires its exact native result account."

                let! logical, observed, negative, zero, negativeBlock, negativeBranch, zeroBlock, zeroBranch =
                    observeScalarResult profile

                let bits = prefix.CounterBits
                do! require (bits > 0 && bits % 8 = 0) "Writable prefix lacks its exact whole-byte counter carrier."
                let scalar value = EnvironmentLLVM.Integer(bits, value)

                let! resultBits =
                    match plan.ResultType with
                    | TInt(IntWidth bits) -> Ok bits
                    | _ -> Error "Writable prefix lacks its exact scalar return type."

                let positive = zeroBlock.Successors[1]

                let! countBits =
                    match prefix.Copy.CountCarrier.Slot with
                    | SettledSlot.Integer(bits, _) -> Ok bits
                    | _ -> Error "Writable prefix count lost its source-selected integer carrier."

                let countValueMatches =
                    function
                    | EnvironmentLLVM.Computed id when prefix.CountAdaptation.IsNone ->
                        countBits = profile.LogicalBits && id = logical.Index
                    | EnvironmentLLVM.Computed id ->
                        match prefix.CountAdaptation with
                        | Some meet when
                            meet.Consumer = prefix.Copy.Count
                            && meet.Operand = prefix.Copy.Count
                            && meet.From = profile.LogicalBits
                            && meet.To = countBits
                            && meet.Adapt = MeetKind.Truncate
                            ->
                            let cast = instructions[id]

                            cast.Opcode = 30
                            && cast.Bits = countBits
                            && (cast.Operands = [ computed logical ] || cast.Operands = [ computed nativeCall ])
                        | _ -> false
                    | _ -> false

                let! dynamicCount =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 31
                        && row.Bits = 64
                        && row.Operands.Length = 1
                        && countValueMatches row.Operands.Head
                        && (allocations
                            |> List.exists (fun allocation ->
                                byteStorage allocation && allocation.Operands = [ computed row ])))
                    |> only "Writable prefix allocation lost its exact source-selected count extension."

                let! countValue =
                    match dynamicCount.Operands.Head with
                    | EnvironmentLLVM.Computed id -> Ok instructions[id]
                    | _ -> Error "Writable prefix lost its physical count value."

                do! verifyRawResultConsumers logical observed (if prefix.CountAdaptation.IsSome then [ countValue ] else [])

                let! destination =
                    allocations
                    |> List.filter (fun row ->
                        byteStorage row
                        && row.Alignment = 1
                        && row.AddressSpace = Some 0u
                        && row.Operands = [ computed dynamicCount ])
                    |> only "Writable prefix lost its exact count-sized destination allocation."

                let! copyCell =
                    allocations
                    |> List.filter (fun row ->
                        row.Index <> cell.Index
                        && row.Operands = [ EnvironmentLLVM.Integer(64, 1L) ]
                        && row.Alignment = bits / 8
                        && row.AddressSpace = Some 0u
                        && row.MemoryType
                           |> Option.exists (fun ty -> ty.Kind = 8 && ty.IntegerBits = Some bits))
                    |> List.filter(fun candidate ->
                        let reads=rows |> List.filter(fun row -> row.Opcode=27 && row.Operands=[computed candidate])
                        let indexFromCell = function
                            | EnvironmentLLVM.Computed id when reads |> List.exists(fun read -> read.Index=id) -> true
                            | EnvironmentLLVM.Computed id ->
                                let cast=instructions[id]
                                cast.Opcode=31 && cast.Bits=64 &&
                                (reads |> List.exists(fun read -> cast.Operands=[computed read]))
                            | _ -> false
                        rows |> List.exists(fun row ->
                            row.Opcode=29 && row.Operands.Length=2 && row.Operands.Head=computed destination &&
                            indexFromCell row.Operands[1] &&
                            (rows |> List.exists(fun store ->
                                store.Opcode=28 && store.Operands.Length=2 && store.Operands[1]=computed row))))
                    |> only "Writable prefix lost its distinct source-selected copy index cell."

                let! copyInitial =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 28
                        && row.Bits = bits
                        && row.Alignment = bits / 8
                        && row.Operands = [ scalar 0L; computed copyCell ])
                    |> only "Writable prefix index initialization changed."

                let copyLoads =
                    rows
                    |> List.filter (fun row -> row.Opcode = 27 && row.Operands = [ computed copyCell ])

                do!
                    require
                        (copyLoads.Length = 2
                         && copyLoads
                            |> List.forall (fun row -> row.Bits = bits && row.Alignment = bits / 8))
                        "Writable prefix index-read inventory changed."

                let! copyGuard =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 42
                        && row.Comparison = Some 36
                        && row.Operands.Length = 2
                        && copyLoads |> List.exists (fun load -> row.Operands.Head = computed load)
                        && row.Operands[1] = computed countValue)
                    |> only "Writable prefix lost its exact result-bounded copy guard."

                let copyHeader = blocks[copyGuard.Block]

                let! copyGuardLoad =
                    copyLoads
                    |> List.filter (fun row -> copyGuard.Operands.Head = computed row)
                    |> only "Writable prefix copy guard lost its own fresh index read."

                do!
                    require
                        (copyHeader.Successors.Length = 2
                         && instructions[copyHeader.Terminator].BranchCondition = Some(computed copyGuard)
                         && copyGuardLoad.Block = copyHeader.Index
                         && dominates copyInitial copyGuard)
                        "Writable prefix copy guard changed its source control incidence."

                let! copyIncrement =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 8
                        && row.Bits = bits
                        && row.Operands.Length = 2
                        && copyLoads |> List.exists (fun load -> row.Operands.Head = computed load)
                        && row.Operands[1] = scalar 1L)
                    |> only "Writable prefix lost its exact unit index increment."

                let! copyCurrent =
                    copyLoads
                    |> List.filter (fun row -> copyIncrement.Operands.Head = computed row)
                    |> only "Writable prefix increment lost its exact source index read."

                let! copyUpdate =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 28
                        && row.Bits = bits
                        && row.Alignment = bits / 8
                        && row.Operands = [ computed copyIncrement; computed copyCell ])
                    |> only "Writable prefix index update changed."

                let address root =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 29
                        && row.Operands.Length = 2
                        && row.Operands.Head = computed root
                        && normalizeIndex row.Operands[1] = computed copyCurrent
                        && byteStorage row
                        && row.AddressSpace = Some 0u
                        && row.InBounds = Some true)
                    |> only "Writable prefix byte address lost its exact allocation/index incidence."

                let! readAddress = address allocation
                let! copyAddress = address destination

                let! read =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 27
                        && row.Bits = 8
                        && row.Alignment = 1
                        && row.Operands = [ computed readAddress ])
                    |> only "Writable prefix lost its original guarded byte read."

                let! copy =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 28
                        && row.Bits = 8
                        && row.Alignment = 1
                        && row.Operands = [ computed read; computed copyAddress ])
                    |> only "Writable prefix changed its exact copied byte."

                let copyExit = copyHeader.Successors[1]
                let copyPreheader = blocks[copyInitial.Block]

                do!
                    require
                        (dominators[destination.Block].Contains positive
                         && dominates nativeCall destination
                         && dominates dynamicCount destination
                         && dominates destination copyInitial
                         && copyPreheader.Successors = [ copyHeader.Index ]
                         && copyInitial.Block <> copyHeader.Index
                         && copyInitial.Block <> copyUpdate.Block
                         && Set.ofList (predecessors copyHeader.Index) = Set.ofList[copyInitial.Block
                                                                                    copyUpdate.Block]
                         && (predecessors copyHeader.Index).Length = 2
                         && copyCurrent.Block = copyHeader.Successors[0]
                         && blocks[copyUpdate.Block].Successors = [ copyHeader.Index ]
                         && predecessors copyExit = [ copyHeader.Index ]
                         && dominates read copy
                         && dominates copy copyUpdate
                         && dominates copyIncrement copyUpdate)
                        "Writable prefix copy can bypass, reset or escape its complete guarded loop."

                let walk (pending, seen) =
                    match pending with
                    | [] -> Ok None
                    | block :: rest when block = copyHeader.Index || Set.contains block seen -> Ok(Some(None, (rest, seen)))
                    | block :: rest ->
                        result {
                            do!
                                require
                                    (block <> copyExit
                                     && not blocks[block].Successors.IsEmpty
                                     && dominators[block].Contains copyHeader.Index)
                                    "Writable prefix copy body bypasses its complete iteration."

                            return Some(Some block, (blocks[block].Successors @ rest, Set.add block seen))
                        }

                let! unfoldedCopyRegion = unfoldList walk ([ copyHeader.Successors[0] ], Set.empty)

                let copyRegion =
                    unfoldedCopyRegion
                    |> List.choose id
                    |> Set.ofList

                do!
                    require
                        (not (copyRegion.Contains copyInitial.Block)
                         && (predecessors copyHeader.Index |> List.filter copyRegion.Contains) = [ copyUpdate.Block ])
                        "Writable prefix copy has a resetting or extra backedge."

                for block in copyRegion do
                    do!
                        require
                            (predecessors block
                             |> List.forall (fun parent -> parent = copyHeader.Index || copyRegion.Contains parent))
                            "Writable prefix copy has an outside body entry."

                do! requireAcyclic predecessors "Writable prefix copy body has an internal cycle." copyRegion

                let backedges =
                    Set.ofList[update.Block, header.Index
                               copyUpdate.Block, copyHeader.Index]

                if prefix.CheckedText.IsNone then
                    do!
                        requireAcyclic
                            (fun target ->
                                predecessors target
                                |> List.filter (fun source -> not (backedges.Contains(source, target))))
                            "Writable prefix control has a cycle outside its two published loops."
                            blockSet

                let numericOperand site ordinal =
                    result {
                        let! operation =
                            prefix.Numeric.Operations.TryFind site
                            |> need "Writable prefix bound lost its current numeric operation."

                        let! operand =
                            operation.Operands
                            |> List.tryItem ordinal
                            |> need "Writable prefix bound lost its current numeric operand."

                        let! carrier =
                            operand.Carrier
                            |> need "Writable prefix bound lost its current operand carrier."

                        let! width =
                            match carrier.Slot with
                            | SettledSlot.Integer(bits, _) -> Ok bits
                            | _ -> Error "Writable prefix bound has no current integer carrier."

                        return operand, carrier, width
                    }

                let constantOperand site ordinal (value: int64) =
                    result {
                        let! _, carrier, width = numericOperand site ordinal

                        do!
                            require
                                (carrier.Range = ValueRange.Bounded(bigint value, bigint value))
                                "Writable prefix bound changed its exact source constant."

                        return EnvironmentLLVM.Integer(width, value)
                    }

                let adaptedOperand site ordinal value =
                    result {
                        let! operand, _, width = numericOperand site ordinal

                        let! operationWidth =
                            match prefix.Numeric.Operations[site].OperationCarrier with
                            | Some(SettledSlot.Integer(bits, _)) -> Ok bits
                            | Some _ -> Error "Writable prefix bound has no current integer operation carrier."
                            | None -> Error "Writable prefix bound lost its current operation carrier."

                        let! actualWidth =
                            match value with
                            | EnvironmentLLVM.Integer(bits, _) -> Ok bits
                            | EnvironmentLLVM.Computed id -> Ok instructions[id].Bits
                            | _ -> Error "Writable prefix bound has no exact physical integer value."

                        do! require (actualWidth = width) "Writable prefix bound changed its unadapted source carrier width."

                        match operand.Adaptation with
                        | None ->
                            do! require (width = operationWidth) "Writable prefix bound changed its current operand adaptation."

                            return value, None
                        | Some meet ->
                            do!
                                require
                                    (meet.Consumer = site
                                     && meet.Operand = operand.Actual
                                     && meet.From = width
                                     && meet.To = operationWidth)
                                    "Writable prefix bound changed its current operand adaptation."

                            let! opcode =
                                match meet.Adapt with
                                | MeetKind.ExtendUnsigned when meet.To > width -> Ok 31
                                | MeetKind.Truncate when meet.To < width -> Ok 30
                                | _ -> Error "Writable prefix bound has an unsupported source-selected adaptation."

                            match value with
                            | EnvironmentLLVM.Integer(_, 0L) -> return EnvironmentLLVM.Integer(meet.To, 0L), None
                            | _ ->
                                let! cast =
                                    rows
                                    |> List.filter (fun row ->
                                        row.Opcode = opcode && row.Bits = meet.To && row.Operands = [ value ])
                                    |> only "Writable prefix bound lost its exact source-selected physical adaptation."

                                return computed cast, Some cast
                    }

                let guardOperands site left right =
                    result {
                        let! left, leftCast = adaptedOperand site 0 left
                        let! right, rightCast = adaptedOperand site 1 right
                        return [ left; right ], List.choose id [ leftCast; rightCast ]
                    }

                let guardedAccess (access: EnvironmentLLVM.Instruction) lowerSite upperSite upperBound =
                    result {
                        let! lowerZero = constantOperand lowerSite 1 0L

                        let! lowerOperands, lowerCasts =
                            guardOperands lowerSite (computed copyCurrent) lowerZero

                        let! upperOperands, upperCasts =
                            guardOperands upperSite (computed copyCurrent) upperBound

                        let! lower =
                            rows
                            |> List.filter (fun row ->
                                row.Opcode = 42
                                && row.Comparison = Some 35
                                && row.Operands = lowerOperands
                                && dominates copyCurrent row
                                && dominates row access)
                            |> List.filter (fun row ->
                                blocks[row.Block].Successors.Length = 2
                                && instructions[blocks[row.Block].Terminator].BranchCondition = Some(computed row))
                            |> List.filter (fun row ->
                                rows
                                |> List.exists (fun upper ->
                                    upper.Opcode = 42
                                    && upper.Comparison = Some 36
                                    && upper.Block = blocks[row.Block].Successors[0]
                                    && upper.Operands = upperOperands))
                            |> only "Writable prefix access lost its exact source lower/upper guard."

                        let lowerBlock = blocks[lower.Block]

                        let! upper =
                            rows
                            |> List.filter (fun row ->
                                row.Opcode = 42
                                && row.Comparison = Some 36
                                && row.Block = lowerBlock.Successors[0]
                                && row.Operands = upperOperands)
                            |> only "Writable prefix access changed its exact upper bound."

                        let incoming: EnvironmentLLVM.PhiIncoming list =
                            [
                                {
                                    Value = EnvironmentLLVM.Integer(1, 0L)
                                    Predecessor = lowerBlock.Successors[1]
                                }
                                {
                                    Value = computed upper
                                    Predecessor = lowerBlock.Successors[0]
                                }
                            ]

                        let! predicate =
                            currentGuardPredicate rows incoming (fun block -> blocks[block].Successors)
                                "Writable prefix access changed its exact guard conjunction."

                        let! requirement =
                            currentGuardRequirement helpers predicate access dominates
                                "Writable prefix access lost its exact requirement call."

                        return requirement, lowerCasts @ upperCasts
                    }

                let! readUpperBound = constantOperand prefix.Read.Bounds.Upper 1 capacity

                let! readRequirement, readCasts =
                    guardedAccess
                        read
                        prefix.Read.Bounds.Lower
                        prefix.Read.Bounds.Upper
                        readUpperBound

                let! lengthCast =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 30
                        && row.Bits = bits
                        && row.Operands = [ computed dynamicCount ]
                        && copyRegion.Contains row.Block)
                    |> only "Writable prefix destination bounds lost its exact descriptor extent."

                let! writeRequirement, writeCasts =
                    guardedAccess copy prefix.Write.Bounds.Lower prefix.Write.Bounds.Upper (computed lengthCast)

                let! length =
                    result {
                        let! lengthBits =
                            match prefix.CheckedText with
                            | None -> Ok resultBits
                            | Some conversion ->
                                match conversion.CountCarrier.Slot with
                                | SettledSlot.Integer(bits,_) -> Ok bits
                                | _ -> Error "Writable checked prefix lost its exact count carrier."
                        return!
                            rows
                            |> List.filter (fun row ->
                                row.Opcode = 30
                                && row.Bits = lengthBits
                                && row.Operands = [ computed dynamicCount ]
                                && row.Block = copyExit)
                            |> only "Writable prefix lost its exact nonescaping scalar Length projection."
                    }

                let! prefixRequirement = helper "__clef_requirement_2"

                do!
                    require
                        (dominates prefixRequirement destination
                         && dominators[prefixRequirement.Block].Contains positive)
                        "Writable prefix allocation bypasses its positive-region construction requirement."

                let constructionLowerSite = prefix.Allocation.Construction.Guard.NonnegativeCount

                let! constructionUpperSite =
                    prefix.Allocation.Construction.Guard.Within
                    |> need "Writable prefix lost its current construction upper bound."

                let! constructionLowerZero = constantOperand constructionLowerSite 1 0L

                let! constructionLowerOperands, constructionLowerCasts =
                    guardOperands constructionLowerSite (computed countValue) constructionLowerZero

                let! constructionUpperCapacity = constantOperand constructionUpperSite 1 capacity

                let! constructionUpperOperands, constructionUpperCasts =
                    guardOperands
                        constructionUpperSite
                        (computed countValue)
                        constructionUpperCapacity

                let! constructionLower =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 42
                        && row.Comparison = Some 35
                        && row.Operands = constructionLowerOperands
                        && row.Block = positive)
                    |> only "Writable prefix construction lost its current nonnegative-count guard."

                let! constructionUpper =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 42
                        && row.Comparison = Some 37
                        && row.Operands = constructionUpperOperands
                        && dominates constructionLower row
                        && dominators[row.Block].Contains positive)
                    |> only "Writable prefix construction lost its exact current capacity bound."
                // Both source guard diamonds and their conjunctions remain actual
                // control-flow predecessors of the allocation requirement.
                let lowerBlock = blocks[constructionLower.Block]

                do!
                    require
                        (instructions[lowerBlock.Terminator].BranchCondition = Some(computed constructionLower)
                         && lowerBlock.Successors.Length = 2
                         && dominators[constructionUpper.Block].Contains lowerBlock.Successors[0])
                        "Writable prefix construction guard lost its exact controlling branch."

                let! outer =
                    match prefixRequirement.Operands with
                    | [ EnvironmentLLVM.Computed id ] -> Ok instructions[id]
                    | _ -> Error "Writable prefix construction lost its source conjunction."

                let! inner =
                    outer.PhiIncoming
                    |> List.choose (fun incoming ->
                        match incoming.Value with
                        | EnvironmentLLVM.Computed id -> Some instructions[id]
                        | _ -> None)
                    |> only "Writable prefix construction lost its exact inner count/offset guard."

                do!
                    require
                        (outer.Bits = 1
                         && outer.PhiIncoming.Length = 2
                         && inner.Bits = 1
                         && inner.PhiIncoming.Length = 2
                         && outer.PhiIncoming
                            |> List.exists (fun incoming ->
                                incoming.Value = EnvironmentLLVM.Integer(1, 0L)
                                && incoming.Predecessor = lowerBlock.Successors[1])
                         && inner.PhiIncoming
                            |> List.exists (fun incoming ->
                                incoming.Value = computed constructionUpper
                                && incoming.Predecessor = constructionUpper.Block)
                         && inner.PhiIncoming
                            |> List.exists (fun incoming -> incoming.Value = EnvironmentLLVM.Integer(1, 0L)))
                        "Writable prefix construction changed its ordered source count/offset conjunction."

                let sourcePrefixMemory =
                    [allocation;cell;destination;copyCell] @ loads @ copyLoads @
                    [initialization;fill;update;copyInitial;copyUpdate;read;copy]

                let nativeUses =
                    if addressChain.IsEmpty then
                        [ nativeCall.Index ]
                    else
                        [ addressChain.Head.Index ]

                let pointerUses =
                    [
                        allocation, [ fillAddress.Index; readAddress.Index ] @ nativeUses
                        cell,
                        [ initialization.Index; update.Index ]
                        @ List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) loads
                        destination, [ copyAddress.Index ]
                        copyCell,
                        [ copyInitial.Index; copyUpdate.Index ]
                        @ List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) copyLoads
                        fillAddress, [ fill.Index ]
                        readAddress, [ read.Index ]
                        copyAddress, [ copy.Index ]
                    ]
                    @ (addressChain
                       |> List.mapi (fun index row ->
                           row,
                           [
                               if index + 1 < addressChain.Length then
                                   addressChain[index + 1].Index
                               else
                                   nativeCall.Index
                           ]))

                let! checkedDraft =
                    prefix.CheckedText
                    |> mapOption(fun conversion ->
                        result {
                            let! constructionRequirement = helper "__clef_requirement_4"
                            let accessRequirements = helpers |> List.filter(fun row -> row.Callee=Some "__clef_requirement_5")
                            let! noneRequirement = helper "__clef_requirement_6"
                            let context={Function=fn;SourcePointer=computed destination;SourceExtent=computed dynamicCount
                                         Memory=sourcePrefixMemory;PointerUses=pointerUses |> List.map(fun (row,uses) -> computed row,uses)
                                         ConstructionRequirement=constructionRequirement
                                         AccessRequirements=accessRequirements
                                         NoneRequirement=noneRequirement}
                            let! draft=verifyCheckedTextCore path (Some context) conversion
                            do!
                                require (draft.Evidence.BitcodeSha256=image.Sha256 && not draft.Evidence.ClosedPointers && draft.ScalarResult.Bits=resultBits)
                                    "Writable checked prefix changed its exact observed module or scalar result."
                            let! extent=draft.Evidence.RuntimeExtent |> Option.bind instructions.TryFind
                                        |> need "Writable checked prefix lost its exact runtime snapshot extent."
                            let! snapshot=draft.Evidence.Allocation |> Option.bind instructions.TryFind
                                          |> need "Writable checked prefix lost its exact private snapshot allocation."
                            do!
                                require (extent.Opcode=31 && extent.Bits=64 && extent.Operands=[computed length] &&
                                         snapshot.Operands=[computed extent] && dominators[snapshot.Block].Contains copyExit)
                                    "Writable checked prefix snapshot does not follow its exact completed source copy/count."
                            do!
                                require (draft.Backedges.Length=2 && (draft.Backedges |> Set.ofList).Count=2)
                                    "Writable checked prefix lost its two exact copy/validator backedges."
                            let allBackedges=backedges |> Set.union(Set.ofList draft.Backedges)
                            do! require (allBackedges.Count=4) "Writable checked prefix reuses a source loop backedge."
                            do!
                                requireAcyclic
                                    (fun target -> predecessors target |> List.filter(fun source -> not(allBackedges.Contains(source,target))))
                                    "Writable checked prefix control contains a cycle outside its four source-owned loops." blockSet
                            return draft
                        })

                let positiveResult=checkedDraft |> Option.map _.ScalarResult |> Option.defaultValue length

                let merge value constant =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 44
                        && row.Bits = resultBits
                        && row.PhiIncoming.Length = 2
                        && Set.ofList (
                            List.map (fun (incoming: EnvironmentLLVM.PhiIncoming) -> incoming.Value) row.PhiIncoming
                        ) = Set.ofList[value
                                       EnvironmentLLVM.Integer(resultBits, constant)])
                    |> only "Writable prefix changed its scalar branch alternatives."

                let! zeroResult = merge (computed positiveResult) 12L
                let! mergedRes = merge (computed zeroResult) 11L

                let incoming value (row: EnvironmentLLVM.Instruction) =
                    result {
                        let! found =
                            row.PhiIncoming
                            |> List.filter (fun held -> held.Value = value)
                            |> only "Writable prefix branch lost its unique source predecessor."

                        return found.Predecessor
                    }

                let forwards source target =
                    result {
                        let walk (current, seen) =
                            if current = target then
                                Ok None
                            else
                                result {
                                    do!
                                        require
                                            (not (Set.contains current seen))
                                            "Writable prefix scalar continuation contains a cycle."

                                    let! next =
                                        blocks[current].Successors
                                        |> only "Writable prefix scalar continuation has an extra exit."

                                    do!
                                        require
                                            (rows
                                             |> List.filter (fun row -> row.Block = current)
                                             |> List.forall (fun row -> row.Opcode = 2))
                                            "Writable prefix scalar forwarding block contains an unaccounted instruction."

                                    return Some((), (next, Set.add current seen))
                                }

                        let! _ = unfoldList walk (source, Set.empty)
                        return ()
                    }

                match checkedDraft with
                | None ->
                    let! lengthIncoming = incoming (computed length) zeroResult
                    do!
                        require
                            (lengthIncoming = copyExit
                             && blocks[copyExit].Successors = [ zeroResult.Block ])
                            "Writable prefix Length bypasses its complete copy exit."
                | Some draft ->
                    let! predecessor=incoming (computed draft.ScalarResult) zeroResult
                    do!
                        require (dominators[draft.ScalarResult.Block].Contains copyExit)
                            "Writable checked prefix result bypasses its complete original prefix copy."
                    let! continuation=blocks[draft.ScalarResult.Block].Successors
                                      |> only "Writable checked prefix scalar has more than its source continuation."
                    do! forwards continuation predecessor
                    do!
                        require (blocks[predecessor].Successors=[zeroResult.Block])
                            "Writable checked prefix scalar bypasses its exact positive/zero merge."

                let! zeroIncoming12 = incoming (EnvironmentLLVM.Integer(resultBits, 12L)) zeroResult
                do! forwards zeroBlock.Successors[0] zeroIncoming12

                let! zeroIncoming12After = incoming (EnvironmentLLVM.Integer(resultBits, 12L)) zeroResult
                do!
                    require
                        (blocks[zeroIncoming12After].Successors = [
                            zeroResult.Block
                        ])
                        "Writable prefix zero result bypasses its source merge."

                let! negIncoming11 = incoming (EnvironmentLLVM.Integer(resultBits, 11L)) mergedRes
                do! forwards negativeBlock.Successors[0] negIncoming11

                let! negIncoming11After = incoming (EnvironmentLLVM.Integer(resultBits, 11L)) mergedRes
                do!
                    require
                        (blocks[negIncoming11After].Successors = [ mergedRes.Block ])
                        "Writable prefix negative result bypasses its source merge."

                let! remaining = incoming (computed zeroResult) mergedRes
                do! forwards blocks[zeroResult.Block].Successors.Head remaining

                do!
                    require
                        (blocks[remaining].Successors = [ mergedRes.Block ])
                        "Writable prefix positive/zero result bypasses its source merge."

                let! returned =
                    rows
                    |> List.filter (fun row -> row.Opcode = 1)
                    |> only "Writable prefix lost its unique scalar return."

                do!
                    require
                        (returned.Operands = [ computed mergedRes ]
                         && predecessors returned.Block = [ mergedRes.Block ]
                         && blocks[mergedRes.Block].Successors = [ returned.Block ])
                        "Writable prefix descriptor escaped instead of returning its complete scalar Length branch."

                if checkedDraft.IsSome then
                    for value,consumer in [positiveResult,zeroResult;zeroResult,mergedRes;mergedRes,returned] do
                        let uses=rows |> List.filter(fun row ->
                            row.Operands @ (row.PhiIncoming |> List.map _.Value) @ Option.toList row.CallTarget
                            |> List.exists(containsOperand(computed value)))
                        do! require (uses=[consumer]) "Writable checked prefix scalar escaped its exact source branch/return chain."

                let expectedMemory =
                    sourcePrefixMemory @ (checkedDraft |> Option.map _.Memory |> Option.defaultValue [])

                do!
                    require ((expectedMemory |> List.map _.Index |> Set.ofList).Count=expectedMemory.Length)
                        "Writable checked prefix owners overlap a physical memory operation."

                let actualMemory =
                    rows |> List.filter (fun row -> List.contains row.Opcode [ 26; 27; 28 ])

                do!
                    require
                        (actualMemory.Length = expectedMemory.Length
                         && Set.ofList (List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) actualMemory) = Set
                             .ofList (List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) expectedMemory))
                        "Writable prefix physical memory inventory contains an omitted, duplicated or unclaimed operation."

                for pointer, uses in pointerUses do
                    let! shared =
                        match checkedDraft with
                        | None -> Ok []
                        | Some draft ->
                            result {
                                let matches=draft.PointerUses |> List.filter(fun (root,_) -> root=computed pointer)
                                do!
                                    require (matches.Length<=1 && (matches.IsEmpty || pointer=destination))
                                        "Writable checked prefix owners overlap an unshared source pointer."
                                return matches |> List.collect snd
                            }
                    let completeUses=uses@shared
                    do!
                        require (checkedDraft.IsNone || (completeUses |> Set.ofList).Count=completeUses.Length)
                            "Writable checked prefix duplicates a shared pointer consumer."
                    for row in rows do
                        if
                            row.Operands
                            @ List.map (fun (incoming: EnvironmentLLVM.PhiIncoming) -> incoming.Value) row.PhiIncoming
                            @ Option.toList row.CallTarget
                            |> List.exists (containsOperand (computed pointer))
                        then
                            do!
                                require
                                    (List.contains row.Index completeUses)
                                    "Writable prefix pointer escaped its exact source stack scope and access inventory."

                let inventory = rows |> List.countBy _.Opcode |> Map.ofList

                let addressIndexCast
                    (address: EnvironmentLLVM.Instruction)
                    (source: EnvironmentLLVM.Instruction)
                    sourceBits
                    =
                    result {
                        do! require (source.Bits = sourceBits) "Writable prefix address changed its current source index width."

                        match address.Operands[1] with
                        | value when sourceBits = 64 && value = computed source -> return None
                        | EnvironmentLLVM.Computed id ->
                            let cast = instructions[id]

                            do!
                                require
                                    (sourceBits < 64
                                     && cast.Opcode = 31
                                     && cast.Bits = 64
                                     && cast.Operands = [ computed source ])
                                    "Writable prefix address lost its exact source index extension."

                            return Some cast
                        | _ -> return! Error "Writable prefix address lost its current physical index."
                    }

                let boundCasts =
                    readCasts @ writeCasts @ constructionLowerCasts @ constructionUpperCasts

                let distinctCasts opcode candidates =
                    candidates
                    |> List.filter (fun (row: EnvironmentLLVM.Instruction) -> row.Opcode = opcode)
                    |> List.map _.Index
                    |> Set.ofList
                    |> Set.count

                let truncations =
                    distinctCasts 30 ([ logical; observed; countValue; lengthCast; length ] @ boundCasts @
                                     (checkedDraft |> Option.map _.Adaptations |> Option.defaultValue []))

                let! fillIndexCast = addressIndexCast fillAddress current plan.CounterBits
                let! readIndexCast = addressIndexCast readAddress copyCurrent bits
                let! copyIndexCast = addressIndexCast copyAddress copyCurrent bits

                let addressCasts =
                    [
                        fillIndexCast
                        readIndexCast
                        copyIndexCast
                    ]
                    |> List.choose id

                let extensions = distinctCasts 31 (dynamicCount :: (addressCasts @ boundCasts @
                                                  (checkedDraft |> Option.map _.Adaptations |> Option.defaultValue [])))

                let expectedInventory =
                    if checkedDraft.IsSome then
                        Map.ofList[1,1;2,68;8,4;23,9;26,8;27,12;28,12;29,8;30,truncations;31,extensions
                                   39,1;40,1;42,54;44,16;45,10;46,24;53,4;54,15]
                    else Map.ofList[1,1;2,34;8,2;26,4;27,5;28,6;29,3;30,truncations;31,extensions
                                    39,1;40,1;42,12;44,7;45,6]

                do!
                    require
                        (inventory = expectedInventory)
                        "Writable prefix complete instruction inventory changed."

                let evidence =
                    {
                        CopySite = NodeId.value prefix.Copy.Site
                        AllocationSite = NodeId.value prefix.Allocation.Site
                        LengthSite = NodeId.value prefix.Length
                        Allocation = destination.Index
                        CountValue = countValue.Index
                        CountBits = countBits
                        RefinedCoverage = prefix.RefinedCoverage.Id
                        CountAdaptation =
                            if prefix.CountAdaptation.IsSome then
                                Some countValue.Index
                            else
                                None
                        IndexCell = copyCell.Index
                        Initialization = copyInitial.Index
                        LoopHeader = copyHeader.Index
                        LoopExit = copyExit
                        Read = read.Index
                        Copy = copy.Index
                        Increment = copyIncrement.Index
                        Length = length.Index
                        Coverage = prefix.Claims.Keys |> Seq.toList
                    }

                return
                    evidence,
                    Some
                        {
                            Hypothesis = profile.Hypothesis
                            Coverage = profile.Claims.Keys |> Seq.toList
                            LogicalBits = profile.LogicalBits
                            ObservedBits = profile.ObservedBits
                            LogicalAdaptation = logical.Index
                            ZeroAdaptation =
                                (if profile.ZeroAdaptation.IsSome then
                                     Some observed.Index
                                 else
                                     None)
                            NegativeComparison = negative.Index
                            ZeroComparison = zero.Index
                            NegativeBranch = negativeBranch.Index
                            ZeroBranch = zeroBranch.Index
                            PositiveEntry = positive
                            ByteResult = None
                            ZeroResult = zeroResult.Index
                            Result = mergedRes.Index
                        },
                    (checkedDraft |> Option.map(fun draft -> {draft.Evidence with ClosedPointers=true}))
            }

        let verifyProbe readSite readIndex expectedByte =
            result {
                let readAddress =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 29
                        && row.Operands = [ computed allocation; EnvironmentLLVM.Integer(64, readIndex) ]
                        && byteStorage row
                        && row.AddressSpace = Some 0u
                        && row.InBounds = Some true)

                let! readPointer =
                    match readAddress with
                    | [] -> Ok(computed allocation)
                    | [ row ] -> Ok(computed row)
                    | _ -> Error "Writable fresh-read byte address is duplicated."

                let! read =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 27
                        && row.Operands = [ readPointer ]
                        && row.Bits = 8
                        && row.Alignment = 1)
                    |> only "Writable linker input lost its original fresh byte read."

                do! require (dominates nativeCall read) "Writable fresh byte read is not after the completed native call."

                let! comparison =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 42
                        && row.Comparison = Some 32
                        && row.Operands = [ computed read; integer expectedByte ])
                    |> only "Writable fresh-read comparison changed its exact observed source byte."

                let branch = instructions[blocks[comparison.Block].Terminator]

                do!
                    require
                        (branch.BranchCondition = Some(computed comparison)
                         && blocks[branch.Block].Successors.Length = 2)
                        "Writable observed-byte comparison lost its actual controlling branch."

                let yes, no = blocks[branch.Block].Successors[0], blocks[branch.Block].Successors[1]

                let expectedResult: EnvironmentLLVM.PhiIncoming list =
                    [
                        {
                            Value = integer 0L
                            Predecessor = yes
                        }
                        {
                            Value = integer (if plan.Result.IsSome then 13L else 1L)
                            Predecessor = no
                        }
                    ]

                let! byteResult =
                    rows
                    |> List.filter (fun row -> row.Bits = 8 && Set.ofList row.PhiIncoming = Set.ofList expectedResult)
                    |> only "Writable result lost its exact observed-byte success/failure alternatives."

                do!
                    require
                        (blocks[yes].Successors = [ byteResult.Block ]
                         && blocks[no].Successors = [ byteResult.Block ])
                        "Writable observed-byte alternatives lost their exact result merge."

                let! finalRes, resultEvidence =
                    match plan.Result with
                    | None -> Ok(byteResult, None)
                    | Some profile ->
                        result {
                            let! logical, observed, negative, zero, negativeBlock, negativeBranch, zeroBlock, zeroBranch =
                                observeScalarResult profile

                            do! verifyRawResultConsumers logical observed []

                            do!
                                require
                                    (dominators[read.Block].Contains negativeBlock.Successors[1]
                                     && dominators[read.Block].Contains zeroBlock.Successors[1])
                                    "Writable fresh byte read is not confined to the original positive result arm."

                            let merge value constant reason =
                                rows
                                |> List.filter (fun row ->
                                    row.Opcode = 44
                                    && row.Bits = 8
                                    && row.PhiIncoming.Length = 2
                                    && (row.PhiIncoming |> List.map _.Value |> Set.ofList) = Set.ofList
                                        [ value; integer constant ])
                                |> only reason

                            let! zeroResult =
                                merge (computed byteResult) 12L "Writable result changed its exact zero/positive alternatives."

                            let! finalRes =
                                merge
                                    (computed zeroResult)
                                    11L
                                    "Writable result changed its exact negative/remaining alternatives."

                            let connects source predecessor target =
                                let rec loop current seen =
                                    result {
                                        do! require (not (Set.contains current seen)) "Writable result continuation contains a cycle."

                                        if current = predecessor then
                                            do!
                                                require
                                                    (blocks[current].Successors = [ target ])
                                                    "Writable result alternative bypasses its exact merge."
                                        else
                                            let! successor =
                                                blocks[current].Successors
                                                |> only "Writable result alternative changed its ordinary continuation."

                                            do!
                                                require
                                                    (successor <> target)
                                                    "Writable result alternative changed its original predecessor."

                                            do!
                                                require
                                                    (rows
                                                     |> List.filter (fun row -> row.Block = successor)
                                                     |> List.forall (fun row -> row.Opcode = 2))
                                                    "Writable result forwarding block contains an unaccounted instruction."

                                            return! loop successor (Set.add current seen)
                                    }

                                loop source Set.empty

                            let incoming value (merge: EnvironmentLLVM.Instruction) =
                                result {
                                    let! found =
                                        merge.PhiIncoming
                                        |> List.filter (fun row -> row.Value = value)
                                        |> only "Writable result lost its exact incoming value."

                                    return found.Predecessor
                                }

                            let! zeroPred12 = incoming (integer 12L) zeroResult
                            do! connects zeroBlock.Successors[0] zeroPred12 zeroResult.Block
                            let! zeroPredByte = incoming (computed byteResult) zeroResult
                            do! connects byteResult.Block zeroPredByte zeroResult.Block
                            let! resPred11 = incoming (integer 11L) finalRes
                            do! connects negativeBlock.Successors[0] resPred11 finalRes.Block
                            let! resPredZero = incoming (computed zeroResult) finalRes
                            do! connects zeroResult.Block resPredZero finalRes.Block

                            let! returnRow =
                                rows
                                |> List.filter (fun row -> row.Opcode = 1)
                                |> only "Writable result lost its unique return."
                            // The source activation returns the complete nested branch result.
                            let returnPredecessors = predecessors returnRow.Block

                            do!
                                require
                                    (returnPredecessors = [ finalRes.Block ]
                                     && blocks[finalRes.Block].Successors = [ returnRow.Block ])
                                    "Writable result bypasses its complete ordinary branch result."

                            return
                                finalRes,
                                Some
                                    {
                                        Hypothesis = profile.Hypothesis
                                        Coverage = profile.Claims.Keys |> Seq.toList
                                        LogicalBits = profile.LogicalBits
                                        ObservedBits = profile.ObservedBits
                                        LogicalAdaptation = logical.Index
                                        ZeroAdaptation =
                                            (if profile.ZeroAdaptation.IsSome then
                                                 Some observed.Index
                                             else
                                                 None)
                                        NegativeComparison = negative.Index
                                        ZeroComparison = zero.Index
                                        NegativeBranch = negativeBranch.Index
                                        ZeroBranch = zeroBranch.Index
                                        PositiveEntry = zeroBlock.Successors[1]
                                        ByteResult = Some byteResult.Index
                                        ZeroResult = zeroResult.Index
                                        Result = finalRes.Index
                                    }
                        }

                do!
                    require
                        ((rows |> List.filter (fun row -> row.Opcode = 1) |> List.map _.Operands) = [ [ computed finalRes ] ])
                        "Writable result does not return its original observed-byte branch."

                let expectedMemory = allocations @ loads @ [ initialization; fill; update; read ]

                let actualMemory =
                    rows |> List.filter (fun row -> List.contains row.Opcode [ 26; 27; 28 ])

                do!
                    require
                        (actualMemory.Length = expectedMemory.Length
                         && Set.ofList (List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) actualMemory) = Set
                             .ofList (List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) expectedMemory))
                        "Writable linker input contains an omitted or extra memory access."

                let! readGuard = helper "__clef_requirement_2"

                let! readGuardBranch =
                    rows
                    |> List.filter (fun row ->
                        row.Opcode = 2 && row.BranchCondition = Some(EnvironmentLLVM.Integer(1, -1L)))
                    |> only "Writable fresh read lost its original constant-index guard branch."

                let postCallBlock = blocks[readGuardBranch.Block]

                do!
                    require
                        (postCallBlock.Successors.Length = 2
                         && instructions[postCallBlock.Terminator].BranchCondition = Some(EnvironmentLLVM.Integer(1, -1L)))
                        "Writable fresh read lost its original constant-index guard branch."

                let expectedReadPredicate: EnvironmentLLVM.PhiIncoming list =
                    [
                        {
                            Value = EnvironmentLLVM.Integer(1, -1L)
                            Predecessor = postCallBlock.Successors[0]
                        }
                        {
                            Value = EnvironmentLLVM.Integer(1, 0L)
                            Predecessor = postCallBlock.Successors[1]
                        }
                    ]

                let! readPredicate =
                    rows
                    |> List.filter (fun row ->
                        row.Bits = 1 && Set.ofList row.PhiIncoming = Set.ofList expectedReadPredicate)
                    |> only "Writable fresh read lost its exact guarded index predicate."

                do!
                    require
                        (readGuard.Operands = [ computed readPredicate ]
                         && dominates readGuard read
                         && blocks[postCallBlock.Successors[0]].Successors = [ readPredicate.Block ]
                         && blocks[postCallBlock.Successors[1]].Successors = [ readPredicate.Block ])
                        "Writable fresh byte read bypasses its exact original requirement."

                let inventory = rows |> List.countBy _.Opcode |> Map.ofList

                do!
                    require
                        (inventory = Map.ofList
                            [
                                1, 1
                                2, (if plan.Result.IsSome then 23 else 15)
                                8, 1
                                26, 2
                                27, 3
                                28, 3
                                29, 1
                                if plan.Result.IsSome then
                                    30, (if plan.Result.Value.ZeroAdaptation.IsSome then 2 else 1)
                                31, 1
                                39, 1
                                40, 1
                                42, (if plan.Result.IsSome then 6 else 4)
                                44, (if plan.Result.IsSome then 5 else 3)
                                45, 4
                            ])
                        "Writable complete instruction inventory changed."

                let allowedAllocationUses =
                    [ fillAddress.Index; read.Index ]
                    @ List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) readAddress
                    @ (if addressChain.IsEmpty then
                           [ nativeCall.Index ]
                       else
                           [ addressChain.Head.Index ])

                let pointerUses =
                    [
                        allocation, allowedAllocationUses
                        cell,
                        ([ initialization.Index; update.Index ]
                         @ List.map (fun (row: EnvironmentLLVM.Instruction) -> row.Index) loads)
                        fillAddress, [ fill.Index ]
                    ]
                    @ (readAddress |> List.map (fun address -> address, [ read.Index ]))
                    @ (addressChain
                       |> List.mapi (fun index row ->
                           row,
                           [
                               if index + 1 < addressChain.Length then
                                   addressChain[index + 1].Index
                               else
                                   nativeCall.Index
                           ]))

                for pointer, consumers in pointerUses do
                    for row in rows do
                        if
                            row.Operands
                            @ List.map (fun (incoming: EnvironmentLLVM.PhiIncoming) -> incoming.Value) row.PhiIncoming
                            |> List.exists (containsOperand (computed pointer))
                        then
                            do!
                                require
                                    (List.contains row.Index consumers)
                                    "Writable pointer escaped its exact call/read/initialization inventory."

                return!
                    finish
                        (ProbeEvidence
                            {
                                ReadSite = NodeId.value readSite
                                ReadIndex = readIndex
                                ComparedByte = expectedByte
                                Read = read.Index
                                Comparison = comparison.Index
                            })
                        resultEvidence
                        None
            }

        do!
            require
                (dominators[nativeCall.Block].Contains exit)
                "Writable native call precedes complete source zero initialization."

        match plan.Caller with
        | WritableProbe(readSite, readIndex, expectedByte) ->
            return! verifyProbe readSite readIndex expectedByte
        | WritablePrefix prefix ->
            let! caller, resultEvidence, checkedEvidence = verifyPrefixSnapshot prefix
            return! finish (PrefixEvidence caller) resultEvidence checkedEvidence
    }
    |> Result.mapError (fun reason -> "Writable buffer lowered correspondence: " + reason)

/// A native entry slot is an initialized typed entry reference, not a copied
/// scalar closure. This account reads the existing source and typed inventory;
/// loading admission remains owned by BoundaryAdmission/Lowering.
type NativeEntryRead =
    {
        Site: NodeId
        Function: string
        Position: int
        Calls: int list
    }

type NativeEntryHelperCall =
    {
        Site: NodeId
        Caller: string
        Callee: string
        Position: int
    }

type private NativeEntrySlotPlan =
    private
        {
            Symbol: string
            Storage: ProgramStorageEntry
            Formation: NodeId
            Import: string
            Loading: BoundaryLoading
            Startup: string
            Entry: string
            InitializerOrdinal: int
            Store: int
            EntryCall: int
            Reads: NativeEntryRead list
            Helpers: NativeEntryHelperCall list
            Memory: MemRefOp list
        }

type NativeEntryPlan = private NativeEntryPlan of NativeEntrySlotPlan list

type NativeEntryLoweredRead =
    {
        Site: int
        Function: string
        Read: int
        Calls: int array
    }

type NativeEntryLoweredEvidence =
    {
        BitcodeSha256: string
        DataLayout: string
        Symbol: string
        Binding: int
        Formation: int
        Loading: string
        LoadingVersion: string
        LoadingSource: string
        Import: string
        Startup: string
        Store: int
        EntryCall: int
        Reads: NativeEntryLoweredRead array
        HelperCalls: NativeEntryHelperCall array
        ClosedStorage: bool
    }

let nativeEntryMemory (NativeEntryPlan plans) = plans |> List.collect _.Memory

let private prepareNativeEntrySlot (input: BackEndInput) (symbol, storage: ProgramStorageEntry) : Result<NativeEntrySlotPlan, RealizationError> =
    result {
        let! binding =
            match storage.Identity with
            | ProgramStorageIdentity.BindingSlot node -> Ok node
            | _ -> Error "Native entry artifact: slot is not a binding."

        let! formation =
            match storage.Shape with
            | ProgramStorageShape.NativeEntry node -> Ok node
            | _ -> Error "Native entry artifact: slot shape changed."

        let! catalog = input.Catalog |> need "Native entry lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let publication = graph.Emission

        let! startup =
            publication.Storage.Startup |> need "Native entry lacks its settled startup."

        let! entry =
            publication.Boundary.Entries.TryFind formation
            |> need "Native entry lacks its exact source formation."

        let! imported =
            publication.Boundary.Imports.TryFind entry.Import
            |> need "Native entry lacks its exact import."

        let! loading =
            publication.Boundary.Loading
            |> need "Native entry lacks its selected loading premise."

        do! require
                (entry.Loading = loading.Identity
                 && entry.Transport.Contains binding
                 && storage.SourceType = entry.SourceType)
                "Native entry source slot/formation/loading relation changed."

        let! initializer =
            startup.Initializers
            |> List.filter (fun row -> row.Binding = binding)
            |> only "Native entry requires its exact settled module initializer."

        do! require
                (initializer.Binding = binding
                 && initializer.Initializer = formation)
                "Native entry initializer differs from the exact source startup."

        let definitions =
            input.Operations
            |> List.choose (function
                | MLIROp.FuncOp(FuncDef(name, _, _, body, _))
                | MLIROp.NoUnwindFunction(FuncDef(name, _, _, body, _)) -> Some(name, body)
                | _ -> None)

        let body name =
            definitions
            |> List.filter (fst >> (=) name)
            |> only "Native entry lacks one exact function definition."
            |> Result.map snd

        let! entrySymbol =
            Alex.CodeGeneration.CallableSymbols.tryBinding graph startup.SourceLambda
            |> need "Native entry source entry lacks its callable symbol."

        let containing site =
            result {
                let! paths =
                    graph.SourceReadings.Contexts.TryFind site
                    |> need "Native entry occurrence lacks its current source context."
                let! resolved =
                    paths
                    |> mapList (fun path ->
                        path
                        |> List.tryPick (fun breadcrumb ->
                            Alex.CodeGeneration.CallableSymbols.tryBinding graph breadcrumb.Parent
                            |> Option.filter (fun name -> definitions |> List.exists (fun (symbol, _) -> symbol = name))
                            |> Option.map (fun name -> breadcrumb.Parent, name))
                        |> need "Native entry occurrence lacks its containing source callable.")
                return!
                    resolved
                    |> List.distinct
                    |> only "Native entry occurrence has conflicting source callable contexts."
            }

        let! start = body startup.Symbol
        let all = input.Operations |> List.collect (Catalog.flatten >> Seq.toList)

        let declared =
            all
            |> List.choose (function
                | MLIROp.NativeEntrySlotDecl(name, authority, original, signature) when authority.Identity = storage.Identity ->
                    Some(name, authority, original, signature)
                | _ -> None)

        let! name, authority, original, signature =
            declared |> only "Native entry typed declaration is omitted or duplicated."

        do! require
                (name = symbol && authority = storage && original = formation)
                "Native entry typed declaration differs from its source slot."

        let stores =
            all
            |> List.choose (function
                | MLIROp.NativeEntrySlotStore(identity, original, destination, value) when identity = storage.Identity ->
                    Some(identity, original, destination, value)
                | _ -> None)

        let! identity, original, destination, value =
            stores |> only "Native entry initialization store is omitted or duplicated."

        let entryValues =
            all
            |> List.choose (function
                | MLIROp.FuncOp(FuncConstant((V(node, _) as value), name, ty)) when
                    node = NodeId.value formation && name = imported.Symbol && ty = signature
                    ->
                    Some value
                | _ -> None)

        do! require
                (identity = storage.Identity
                 && original = formation
                 && value.Type = signature
                 && entryValues = [ value.SSA ])
                "Native entry initialization store differs from its original typed formation."

        let exactStore = MLIROp.NativeEntrySlotStore(identity, original, destination, value)

        let! storeRow =
            start
            |> List.indexed
            |> List.filter (snd >> (=) exactStore)
            |> only "Native entry initialization store is outside its source startup."
        let store = fst storeRow

        let! entryCall =
            start
            |> List.indexed
            |> List.choose (fun (index, op) ->
                match op with
                | MLIROp.FuncOp(FuncCall(_, name, [])) when name = entrySymbol -> Some index
                | _ -> None)
            |> only "Native entry startup lacks one source-entry call."

        do! require (store < entryCall) "Native entry is read before its startup initializer store."

        let! (reads: NativeEntryRead list) =
            definitions
            |> collectList (fun (name, operations) ->
                operations
                |> List.indexed
                |> chooseList (fun (position, op) ->
                    match op with
                    | MLIROp.NativeEntrySlotLoad(identity, original, _, loadRes) when identity = storage.Identity ->
                        result {
                            let! site =
                                match loadRes.SSA with
                                | V(site, _) -> Ok (NodeId site)
                                | _ -> Error "Native entry reload has no source occurrence."

                            let! _, containingName = containing site
                            do! require
                                    (identity = storage.Identity
                                     && original = formation
                                     && loadRes.Type = signature
                                     && entry.Transport.Contains site
                                     && containingName = name)
                                    "Native entry reload differs from its source slot/entry transport."

                            let calls =
                                operations
                                |> List.indexed
                                |> List.choose (fun (index, op) ->
                                    match op with
                                    | MLIROp.FuncOp(FuncCallIndirect(_, callee, _)) when callee = loadRes.SSA ->
                                        Some index
                                    | _ -> None)

                            do! require
                                    (not calls.IsEmpty && List.forall ((<) position) calls)
                                    "Native entry reload has no following exact indirect invocation."

                            return
                                Some
                                    {
                                        Site = site
                                        Function = name
                                        Position = position
                                        Calls = calls
                                    }
                        }
                    | _ -> Ok None))

        let helperNames =
            reads |> List.map _.Function |> List.filter ((<>) entrySymbol) |> List.distinct

        let! helpersUnsorted =
            helperNames
            |> collectList (fun helper ->
                result {
                    let! owners =
                        reads |> List.filter (fun read -> read.Function = helper)
                        |> mapList (fun read -> containing read.Site |> Result.map fst)
                    let! owner =
                        owners
                        |> List.distinct
                        |> only "Native entry helper lacks one source callable symbol."

                    let! definition =
                        catalog.Units
                        |> List.collect _.Definitions
                        |> List.filter (fun row ->
                            Alex.CodeGeneration.CallableSymbols.tryBinding graph row.Occurrence.Focus.Id = Some helper
                            && Alex.Correspondence.definitionSymbol row.Operation = Some helper)
                        |> only "Native entry helper lacks its exact source definition occurrence."

                    match definition.Operation with
                    | MLIROp.FuncOp(FuncDef(_, [], _, _, _))
                    | MLIROp.NoUnwindFunction(FuncDef(_, [], _, _, _)) -> ()
                    | _ -> return! Error "Native entry helper requires a closed ordinary unit invocation."

                    let sourceCalls =
                        publication.Callable.Calls.Values
                        |> Seq.filter (fun call -> call.Implementation = owner)
                        |> Seq.toList

                    do! require (not sourceCalls.IsEmpty) "Native entry helper is disconnected from source main."
                    let! entryBody = body entrySymbol

                    return!
                        sourceCalls
                        |> mapList (fun call ->
                            result {
                                let! _, callerName = containing call.Site
                                do! require
                                        (callerName = entrySymbol)
                                        "Native entry helper has a caller outside source main."

                                let! position =
                                    entryBody
                                    |> List.indexed
                                    |> List.choose (fun (index, op) ->
                                        match op with
                                        | MLIROp.FuncOp(FuncCall(results, name, [])) when
                                            name = helper
                                            && List.exists (fun (value: Val) -> value.SSA = Names.value call.Site 0) results
                                            ->
                                            Some index
                                        | _ -> None)
                                    |> only "Native entry helper call differs from its exact source invocation."

                                return
                                    {
                                        Site = call.Site
                                        Caller = entrySymbol
                                        Callee = helper
                                        Position = position
                                    }
                            })
                })
        let helpers = helpersUnsorted |> List.sortBy (fun call -> call.Caller, call.Position)

        do! require
                ((helpers |> List.map _.Site |> List.distinct |> List.length) = helpers.Length)
                "Native entry helper source invocation is duplicated."

        let observedHelperCalls =
            definitions
            |> List.collect (fun (name, operations) ->
                operations
                |> List.indexed
                |> List.choose (fun (index, op) ->
                    match op with
                    | MLIROp.FuncOp(FuncCall(_, callee, _)) when List.contains callee helperNames ->
                        Some(name, callee, index)
                    | _ -> None))

        do! require
                (List.sort observedHelperCalls =
                    (helpers
                     |> List.map (fun call -> call.Caller, call.Callee, call.Position)
                     |> List.sort))
                "Native entry helper invocation inventory is omitted, duplicated or disconnected."

        let uses =
            graph.SourceReadings.BindingUses
            |> Map.toList
            |> List.choose (fun (site, contract) -> if contract.Binding = binding then Some site else None)
            |> Set.ofList

        do! require
                (not reads.IsEmpty
                 && Set.ofList (List.map (fun (read: NativeEntryRead) -> read.Site) reads) = uses)
                "Native entry source read inventory is omitted, duplicated or changed."

        let typedLoads =
            all
            |> List.filter (function
                | MLIROp.NativeEntrySlotLoad(identity, _, _, _) -> identity = storage.Identity
                | _ -> false)

        do! require (typedLoads.Length = reads.Length) "Native entry has a reload outside the admitted source function."

        let memory =
            all
            |> List.choose (function
                | MLIROp.MemRefOp(GetGlobal(_, name, _) as op) when name = symbol -> Some op
                | _ -> None)

        do! require (memory.Length = reads.Length + 1) "Native entry address inventory differs from initializer/reloads."

        return
            {
                Symbol = symbol
                Storage = storage
                Formation = formation
                Import = imported.Symbol
                Loading = loading
                Startup = startup.Symbol
                Entry = entrySymbol
                InitializerOrdinal = initializer.Ordinal
                Store = store
                EntryCall = entryCall
                Reads = reads
                Helpers = helpers
                Memory = memory
            }
    }

let prepareNativeEntry (input: BackEndInput) : Result<NativeEntryPlan option, RealizationError> =
    result {
        do!
            input.Catalog
            |> iterOption (fun catalog ->
                let revision = Alex.Correspondence.graph catalog.Scope
                BoundaryAdmission.validateEntryArguments revision)
        let natives =
            input.WritableStorage
            |> List.filter (fun (_, entry) ->
                match entry.Shape with
                | ProgramStorageShape.NativeEntry _ -> true
                | _ -> false)

        match natives with
        | [] -> return None
        | _ ->
            do! require (natives = input.WritableStorage)
                    "Mixed native-entry and scalar environment storage requires a separate complete correspondence."
            let inventory = natives |> List.map (fun (_, entry) -> entry.Identity, entry) |> Map.ofList
            let! catalog = input.Catalog |> need "Native entry lacks its current source catalog."
            let graph = Alex.Correspondence.graph catalog.Scope
            do! require (inventory.Count = natives.Length
                         && (natives |> List.map fst |> List.distinct |> List.length) = natives.Length
                         && inventory = graph.Emission.Storage.ProgramStorage.Entries)
                    "Native entry source inventory is omitted, duplicated or changed."
            let! startup = graph.Emission.Storage.Startup |> need "Native entry lacks its settled startup."
            let! bindingList =
                inventory.Keys
                |> Seq.toList
                |> mapList (function
                    | ProgramStorageIdentity.BindingSlot node -> Ok node
                    | _ -> Error "Native entry artifact: slot is not a binding.")
            let bindings = Set.ofList bindingList
            do! require (startup.ValueBindings = bindings && startup.Initializers.Length = natives.Length
                         && (startup.Initializers |> List.map _.Ordinal |> List.sort) = [0 .. natives.Length - 1])
                    "Native entry startup initializer inventory is omitted, duplicated or changed."
            let! rawPlans = natives |> mapList (prepareNativeEntrySlot input)
            let plans = rawPlans |> List.sortBy _.InitializerOrdinal
            do! require ((plans |> List.map _.Store) = (plans |> List.map _.Store |> List.sort))
                    "Native entry typed initializer order differs from its source startup."
            let all = input.Operations |> List.collect (Catalog.flatten >> Seq.toList)
            let count predicate = all |> List.filter predicate |> List.length
            do! require (count (function MLIROp.NativeEntrySlotDecl _ -> true | _ -> false) = plans.Length
                         && count (function MLIROp.NativeEntrySlotStore _ -> true | _ -> false) = plans.Length
                         && count (function MLIROp.NativeEntrySlotLoad _ -> true | _ -> false) = (plans |> List.sumBy (fun plan -> plan.Reads.Length)))
                    "Native entry typed slot inventory is omitted, duplicated or unaccounted."
            return Some(NativeEntryPlan plans)
    }

/// This establishes structural correspondence of the actual linked bitcode.
/// The foreign function's address, behavior and loader guarantees remain assumptions.
let private verifyNativeEntrySlotBitcode path (plan: NativeEntrySlotPlan) : Result<NativeEntryLoweredEvidence, string> =
    result {
        let! image = EnvironmentLLVM.observe path

        let fn name =
            image.Functions
            |> List.filter (fun row -> row.Symbol = name)
            |> only "Native entry lowered function is absent or duplicated."

        let! pointer =
            image.PointerGlobals
            |> List.filter (fun row -> row.Symbol = plan.Symbol)
            |> only "Native entry lowered pointer global is absent or duplicated."

        do! require
                (pointer.Type.Kind = 12
                 && pointer.Alignment = plan.Storage.Alignment
                 && not pointer.Constant
                 && pointer.AddressSpace = 0u
                 && pointer.NullInitializer
                 && pointer.Linkage = 0
                 && pointer.Visibility = 1)
                "Native entry lowered pointer global type, initializer, alignment or linkage changed."

        let! startup = fn plan.Startup

        let all =
            image.Functions
            |> List.collect (fun fn -> fn.Instructions |> List.map (fun row -> fn.Symbol, row))

        let stores =
            all
            |> List.filter (fun (_, row) ->
                row.Opcode = 28
                && List.contains (EnvironmentLLVM.Global plan.Symbol) row.Operands)

        let! functionName, store =
            stores
            |> only "Native entry lowered initialization store is absent or duplicated."

        do! require
                (functionName = plan.Startup
                 && store.Block = 0
                 && store.Operands = [ EnvironmentLLVM.Global plan.Import; EnvironmentLLVM.Global plan.Symbol ]
                 && store.Alignment = plan.Storage.Alignment
                 && (store.MemoryType |> Option.exists (fun ty -> ty.Kind = 12)))
                "Native entry lowered initialization store changed its source entry or pointer slot."

        let! entry =
            startup.Instructions
            |> List.filter (fun row -> row.Opcode = 45 && row.Callee = Some plan.Entry)
            |> only "Native entry lowered startup lacks one source-entry call."

        do! require
                (entry.Block = 0 && store.Index < entry.Index)
                "Native entry lowered source entry precedes initialization."

        let! helperCalls =
            plan.Helpers
            |> List.groupBy _.Caller
            |> collectList (fun (caller, expected) ->
                result {
                    let expected = expected |> List.sortBy _.Position
                    let callees = plan.Helpers |> List.map _.Callee |> Set.ofList
                    let! callerFn = fn caller
                    let actual =
                        callerFn.Instructions
                        |> List.filter (fun row -> row.Opcode = 45 && (row.Callee |> Option.exists callees.Contains))
                        |> List.sortBy _.Index

                    do! require
                            (actual.Length = expected.Length
                             && List.forall (fun (row: EnvironmentLLVM.Instruction) -> row.Block = 0) actual
                             && (actual |> List.map _.Callee) = (expected |> List.map (fun call -> Some call.Callee)))
                            "Native entry lowered helper call inventory is omitted or changed."

                    return
                        List.zip expected actual
                        |> List.map (fun (source, actual) -> { source with Position = actual.Index })
                })

        let allHelperCalls =
            all
            |> List.filter (fun (_, instruction) ->
                instruction.Opcode = 45
                && (helperCalls |> List.exists (fun call -> instruction.Callee = Some call.Callee)))

        do! require (allHelperCalls.Length = helperCalls.Length) "Native entry lowered helper has an unaccounted caller."

        let! loads =
            plan.Reads
            |> List.groupBy _.Function
            |> collectList (fun (name, expected) ->
                result {
                    let! targetFn = fn name
                    let actual =
                        targetFn.Instructions
                        |> List.filter (fun row ->
                            row.Opcode = 27 && row.Operands = [ EnvironmentLLVM.Global plan.Symbol ])

                    do! require
                            (actual.Length = expected.Length)
                            "Native entry lowered reload inventory is omitted or duplicated."

                    return List.zip (expected |> List.sortBy _.Position) (actual |> List.sortBy _.Index)
                })

        let! reads =
            loads
            |> mapList (fun (source, load) ->
                result {
                    let! implementation = fn source.Function

                    do! require
                            (load.Alignment = plan.Storage.Alignment
                             && (load.MemoryType |> Option.exists (fun ty -> ty.Kind = 12)))
                            "Native entry lowered reload changed its pointer type or alignment."

                    let calls =
                        implementation.Instructions
                        |> List.filter (fun row ->
                            row.Opcode = 45 && row.CallTarget = Some(EnvironmentLLVM.Computed load.Index))

                    do! require
                            (calls.Length = source.Calls.Length
                             && (calls
                                 |> List.forall (fun row -> row.Block = load.Block && load.Index < row.Index)))
                            "Native entry lowered reload has a missing or changed following indirect invocation."

                    let consumers =
                        implementation.Instructions
                        |> List.filter (fun row -> row.Operands |> List.contains (EnvironmentLLVM.Computed load.Index))

                    do! require (consumers.IsEmpty) "Native entry lowered entry value escapes its exact indirect call targets."

                    return
                        {
                            Site = NodeId.value source.Site
                            Function = source.Function
                            Read = load.Index
                            Calls = calls |> List.map _.Index |> List.toArray
                        }
                })

        let allowed =
            Set.ofList (
                (plan.Startup, store.Index)
                :: (loads |> List.map (fun (source, row) -> source.Function, row.Index))
            )

        for name, instruction in all do
            if instruction.Operands |> List.contains (EnvironmentLLVM.Global plan.Symbol) then
                do! require
                        (allowed.Contains(name, instruction.Index))
                        "Native entry lowered slot address escapes the closed initialization/reload inventory."

        do! require
                (not (List.contains plan.Symbol image.GlobalReferences))
                "Native entry lowered slot address escapes through a global initializer."

        let! bindingId =
            match plan.Storage.Identity with
            | ProgramStorageIdentity.BindingSlot site -> Ok (NodeId.value site)
            | _ -> Error "Native entry binding changed"

        return
            {
                BitcodeSha256 = image.Sha256
                DataLayout = image.DataLayout
                Symbol = plan.Symbol
                Binding = bindingId
                Formation = NodeId.value plan.Formation
                Loading = plan.Loading.Contract.Identity
                LoadingVersion = plan.Loading.Contract.Version
                LoadingSource = plan.Loading.Contract.Source
                Import = plan.Import
                Startup = plan.Startup
                Store = store.Index
                EntryCall = entry.Index
                Reads = List.toArray reads
                HelperCalls = List.toArray helperCalls
                ClosedStorage = true
            }
    }
    |> Result.mapError (fun reason -> "Native entry lowered correspondence: " + reason)

let verifyNativeEntryBitcode path (NativeEntryPlan plans) : Result<NativeEntryLoweredEvidence array, string> =
    result {
        let! observations = plans |> mapList (verifyNativeEntrySlotBitcode path)
        do! require ((observations |> List.map _.Store) = (observations |> List.map _.Store |> List.sort))
                "Native entry lowered initializer order differs from its source startup."
        return List.toArray observations
    }
    |> Result.mapError (fun reason -> "Native entry family correspondence: " + reason)

/// Correspondence for source-owned nullable acquisition and explicit release.
/// This records the selected foreign hypothesis, not allocator/release truth.
type ResourceCallPlan = { Site: NodeId; Symbol: string; Arguments: Val list; Result: BoundaryScalar option; Position: int }
type ResourcePlan = private {
    Acquisition: NodeId
    Declaration: BoundaryResourceDeclaration
    Import: BoundaryImport
    Function: string
    NativeArguments: Val list
    Conversion: ObligationInfo
    Cleanup: ObligationInfo
    Model: ResourceConversionModel
    Releases: ResourceCallPlan list
}

type ResourceEvidence = {
    Acquisition: int; Declaration: int; Function: string; Symbol: string
    BitcodeSha256: string; DataLayout: string; NativeCall: int
    NullComparison: int; ReleaseSites: int array; Releases: int array
    Conversion: string; Cleanup: string
    TargetBytes: int; TargetAlignment: int; TargetPayloadOffset: int
}

let resourceClaims (plans: ResourcePlan list) =
    plans |> List.collect (fun plan -> [plan.Conversion; plan.Cleanup])

let prepareResources (input: BackEndInput) : Result<ResourcePlan list, RealizationError> =
    result {
        let! catalog = input.Catalog |> need "Resource artifact lacks its current source catalog."
        let graph = Alex.Correspondence.graph catalog.Scope
        let boundary = graph.Emission.Boundary
        let functions = catalog.Units |> List.collect _.Definitions |> List.choose (fun row ->
            match row.Operation with
            | FuncOp(FuncDef(symbol, _, _, body, _))
            | NoUnwindFunction(FuncDef(symbol, _, _, body, _)) -> Some(row.Occurrence.Focus.Id, symbol, OperationStructure.flatten body)
            | _ -> None)
        let citizen id =
            match graph.CurrentClaims.TryFind id with
            | Some current when List.contains current graph.Obligations ->
                match catalog.Proof |> Option.bind (fun proof -> proof.Source) with
                | Some receipt when List.contains current receipt.Obligations -> Ok current
                | _ -> Error "Resource artifact lacks its exact current source checker receipt."
            | _ -> Error "Resource artifact lacks its exact current obligation citizen."
        let occurrence site =
            functions |> List.collect (fun (owner, symbol, body) ->
                body |> List.mapi (fun position operation -> symbol, position, operation)
                |> List.choose (fun (symbol, position, operation) ->
                    match operation with ResourceCall(actual, arguments, result) when actual = site -> Some(owner, symbol, position, arguments, result) | _ -> None))
            |> only "Resource call has no unique original containing definition."
        return!
            boundary.Calls
            |> Map.toList
            |> chooseList (fun (site, call) ->
                match call.Resource with
                | Some(BoundaryResourceUse.AcquireNullable acquisition) ->
                    result {
                        let! evidence = boundary.ResourceEvidence |> need "Resource acquisition lacks its independent current source evidence."
                        do! require (Set.ofList evidence.Accesses = Set.ofSeq boundary.ResourceAccesses.Keys
                                     && evidence.Accesses.Length = boundary.ResourceAccesses.Count)
                                "Resource artifact access census differs from its independent source evidence."
                        let declaration = boundary.ResourceDeclarations[acquisition.Declaration]
                        let imported = boundary.Imports[call.Import]
                        let! conversion = citizen acquisition.Conversion
                        let! cleanup = citizen acquisition.Cleanup
                        let! model =
                            match conversion.Body with
                            | ObligationBody.ResourceConversion model -> Ok model
                            | _ -> Error "Resource conversion has a different current proof body."
                        let! cleanupModel =
                            match cleanup.Body with
                            | ObligationBody.ResourceCleanup model -> Ok model
                            | _ -> Error "Resource cleanup has a different current proof body."
                        do! require (model.Acquisition = site && model.Declaration = declaration.Identity && model.Import = imported.Identity
                                     && cleanupModel.Acquisition = site && cleanupModel.Declaration = declaration.Identity
                                     && cleanupModel.Conversion = acquisition.Conversion && cleanupModel.ConversionModel = model
                                     && cleanupModel.Release = declaration.Release)
                                "Resource artifact proof bodies differ from the original acquisition/declaration."
                        let! implementation, owner, _, arguments, resultOpt = occurrence site
                        let! declarationRow =
                            graph.Emission.Callable.Declarations.TryFind implementation
                            |> need "Resource original containing callable has no current source declaration."
                        let! rootOwner, rootImplementation, rootBody =
                            evidence.Roots |> List.filter (fun (_, implementation, body) ->
                                implementation = declarationRow.Implementation && body = declarationRow.Result)
                            |> only "Resource call has no exact original root tuple in the current independent evidence."
                        do! require ((cleanupModel.Points |> List.exists (fun point ->
                                        point.Label = cleanupModel.Entry && point.Site = rootBody
                                        && point.Context.IsEmpty && point.Port = EvaluationPort.Entry))
                                     && (cleanupModel.Relations |> List.exists (fun relation ->
                                         relation.Role = ResourceEvaluationRole.Root && relation.Sources = [rootOwner; rootImplementation]
                                         && relation.Target = rootBody)))
                                "Resource artifact model lost its original source root entry/relation."
                        do! require (call.Entry.IsNone && resultOpt.IsSome && imported.Binding = declaration.Acquisition)
                                "Resource acquisition lost its original direct converted result."
                        let! releasesUnsorted =
                            boundary.Calls
                            |> Map.toList
                            |> chooseList (fun (releaseSite, releaseCall) ->
                                match releaseCall.Resource with
                                | Some(BoundaryResourceUse.ReleaseOwned release) when release.Acquisition = site ->
                                    result {
                                        let! releaseOwner, caller, position, releaseArgs, releaseResult = occurrence releaseSite
                                        let imported = boundary.Imports[releaseCall.Import]
                                        let! expectedReleaseResult =
                                            match imported.Result with
                                            | None -> Ok None
                                            | Some(BoundaryScalar.Integer(32, true)) ->
                                                Names.resultOf Alex.Target.CPU graph [releaseOwner] releaseSite
                                                |> Result.map (fun ssa -> Some { SSA = ssa; Type = TInt(IntWidth 32) })
                                            | _ -> Error "Resource release has an unsupported native status type."
                                        let validReleaseResult = releaseCall.Result = imported.Result && releaseResult = expectedReleaseResult
                                        do! require (caller = owner && validReleaseResult && releaseCall.Entry.IsNone
                                                     && release.Declaration = declaration.Identity && release.Cleanup = acquisition.Cleanup
                                                     && imported.Binding = declaration.Release)
                                                "Resource release differs from its original local acquisition and cleanup."
                                        return Some { Site = releaseSite; Symbol = imported.Symbol; Arguments = releaseArgs; Result = imported.Result; Position = position }
                                    }
                                | _ -> Ok None)
                        let releases = releasesUnsorted |> List.sortBy _.Position
                        return
                            Some
                                { Acquisition = site; Declaration = declaration; Import = imported; Function = owner
                                  NativeArguments = arguments; Conversion = conversion; Cleanup = cleanup; Model = model; Releases = releases }
                    }
                | _ -> Ok None)
    }

/// Observe uses of an already identified acquisition. This grants no source or
/// release authority; callers supply the independently checked consumer indices.
let internal verifyResourceConsumers nativeIndex nullComparisonIndex releaseIndices (implementation: EnvironmentLLVM.Function) =
    let containsPointer operand =
        let step (pending, seen) =
            match pending with
            | [] -> None
            | value :: rest when Set.contains value seen -> Some(false, (rest, seen))
            | value :: rest ->
                let children =
                    match value with
                    | EnvironmentLLVM.Aggregate values -> values
                    | EnvironmentLLVM.Insert(previous, replacement, _) -> [previous; replacement]
                    | EnvironmentLLVM.Extract(aggregate, indices) -> EnvironmentLLVM.field indices aggregate |> Option.map List.singleton |> Option.defaultValue [aggregate]
                    | _ -> []
                Some((value = EnvironmentLLVM.Computed nativeIndex), (children @ rest, Set.add value seen))
        List.unfold step ([operand], Set.empty) |> List.exists id
    let escapes (instruction: EnvironmentLLVM.Instruction) =
        instruction.Operands |> List.exists containsPointer
        && instruction.Index <> nullComparisonIndex
        && instruction.Opcode <> 54 && instruction.Opcode <> 53
        && not (Set.contains instruction.Index releaseIndices)
    if implementation.Instructions |> List.exists escapes then
        Error "Resource lowered opaque pointer escapes its conversion/release inventory."
    else Ok()

let verifyResourceBitcode path (plans: ResourcePlan list) : Result<ResourceEvidence array, string> =
    result {
        let! carriers = plans |> mapList (fun plan -> Lowering.resourceCarrier plan.Model)
        let! image = EnvironmentLLVM.observeResourceCarriers carriers path
        let pointer (ty: EnvironmentLLVM.MemoryType) = ty.Kind = 12 && ty.Spelling = "ptr"
        let integer bits (ty: EnvironmentLLVM.MemoryType) = ty.Kind = 8 && ty.IntegerBits = Some bits
        let onlyCall (signature: EnvironmentLLVM.CallSignature -> bool) (row: EnvironmentLLVM.Instruction) =
            match row.CallSignature with
            | Some actual when actual.CallingConvention = 0u && not actual.Variadic && signature actual -> Ok ()
            | _ -> Error "Resource lowered call has a changed native parameter/result signature."
        let! evidence =
            plans
            |> mapListIndexed (fun ordinal plan ->
                result {
                    let carrier = carriers[ordinal]
                    let payloadIndex = carrier.PayloadIndex
                    let layout = image.RequestedResourceLayouts[ordinal]
                    do! require (layout.Elements.Length = carrier.Fields.Length
                                 && layout.Bytes = uint64 plan.Model.OptionBytes && layout.Alignment = uint32 plan.Model.OptionAlignment
                                 && layout.Offsets.Head = 0UL && layout.Offsets[payloadIndex] = uint64 plan.Model.PayloadOffset
                                 && integer plan.Model.TagBits layout.Elements.Head && pointer layout.Elements[payloadIndex])
                            "Resource backend carrier query differs from its source-settled extent, alignment or payload offset."
                    let! implementation =
                        image.Functions |> List.filter (fun row -> row.Symbol = plan.Function)
                        |> only "Resource lowered original containing function is absent."
                    let calls symbol = implementation.Instructions |> List.filter (fun row ->
                        row.Opcode = 45 && row.Callee = Some symbol && row.CallTarget = Some(EnvironmentLLVM.Global symbol))
                    let! native = calls plan.Import.Symbol |> only "Resource lowered acquisition is absent or duplicated."
                    let scalarType scalar =
                        match scalar with
                        | BoundaryScalar.Integer(bits, _) -> integer bits
                        | BoundaryScalar.Boolean -> integer 1
                        | _ -> fun _ -> false
                    do! onlyCall (fun signature -> pointer signature.Result && signature.Parameters.Length = plan.Import.Parameters.Length
                                                   && List.forall2 (fun (_, scalar) actual -> scalarType scalar actual) plan.Import.Parameters signature.Parameters) native
                    let nativeValue = EnvironmentLLVM.Computed native.Index
                    let! nullComparison =
                        implementation.Instructions |> List.filter (fun row ->
                            row.Opcode = 42 && row.Comparison = Some 33
                            && (row.Operands = [nativeValue; EnvironmentLLVM.NullPointer] || row.Operands = [EnvironmentLLVM.NullPointer; nativeValue]))
                        |> only "Resource lowered conversion lacks its exact native null comparison."
                    let instructions = implementation.Instructions |> List.map (fun row -> row.Index, row) |> Map.ofList
                    let rec pointerOrigin = function
                        | EnvironmentLLVM.Extract(aggregate, indices) -> EnvironmentLLVM.field indices aggregate |> Option.bind pointerOrigin
                        | EnvironmentLLVM.Computed index when index = native.Index -> Some index
                        | _ -> None
                    let rec integerValue nonnull visited operand =
                        match operand with
                        | EnvironmentLLVM.Integer(_, value) -> Some(bigint value)
                        | EnvironmentLLVM.Extract(aggregate, indices) -> EnvironmentLLVM.field indices aggregate |> Option.bind (integerValue nonnull visited)
                        | EnvironmentLLVM.Computed index when not (Set.contains index visited) ->
                            let visited = Set.add index visited
                            match instructions.TryFind index with
                            | Some _ when index = nullComparison.Index -> Some(if nonnull then 1I else 0I)
                            | Some { Opcode = 46; Operands = [condition; whenTrue; whenFalse] } ->
                                integerValue nonnull visited condition |> Option.bind (fun value -> integerValue nonnull visited (if value = 0I then whenFalse else whenTrue))
                            | Some { Opcode = 42; Comparison = Some predicate; Operands = [left; right] } ->
                                match integerValue nonnull visited left, integerValue nonnull visited right with
                                | Some left, Some right when predicate = 32 || predicate = 33 ->
                                    Some(if (left = right) = (predicate = 32) then 1I else 0I)
                                | _ -> None
                            | _ -> None
                        | _ -> None
                    let reachable nonnull target =
                        let blocks = implementation.ControlFlow |> List.map (fun block -> block.Index, block) |> Map.ofList
                        let step (pending, visited) =
                            match pending with
                            | [] -> None
                            | block :: rest when Set.contains block visited -> Some(false, (rest, visited))
                            | block :: rest ->
                                let row = blocks[block]
                                let terminator = instructions[row.Terminator]
                                let successors =
                                    match terminator.BranchCondition, row.Successors with
                                    | Some condition, [whenTrue; whenFalse] ->
                                        match integerValue nonnull Set.empty condition with
                                        | Some value -> [if value = 0I then whenFalse else whenTrue]
                                        | None -> row.Successors
                                    | _ -> row.Successors
                                Some((block = target), (successors @ rest, Set.add block visited))
                        List.unfold step ([0], Set.empty) |> List.exists id
                    let! actualReleases =
                        plan.Releases
                        |> List.groupBy _.Symbol
                        |> collectList (fun (symbol, expected) ->
                            result {
                                let actual = calls symbol
                                do! require (actual.Length = expected.Length) "Resource lowered release inventory omits or duplicates an original source call."
                                return!
                                    List.zip expected actual
                                    |> mapList (fun (source, row) ->
                                        result {
                                            let validSignatureResult (signature: EnvironmentLLVM.CallSignature) =
                                                match source.Result with
                                                | None -> signature.Result.Kind = 0
                                                | Some(BoundaryScalar.Integer(bits, _)) -> integer bits signature.Result
                                                | _ -> false
                                            do! onlyCall (fun signature -> validSignatureResult signature && signature.Parameters.Length = 1 && pointer signature.Parameters.Head) row
                                            do! require (row.Operands.Length = 1 && pointerOrigin row.Operands.Head = Some native.Index)
                                                    "Resource lowered release does not consume the exact acquired opaque pointer."
                                            do! require (not (reachable false row.Block)) "Resource lowered release remains reachable on the native-null alternative."
                                            return source, row
                                        })
                            })
                    // Include aggregates containing the pointer, not only extracted raw
                    // payloads. Transparent insertion/extraction does not authorize escape.
                    let releaseIndices = actualReleases |> List.map (snd >> _.Index) |> Set.ofList
                    do! verifyResourceConsumers native.Index nullComparison.Index releaseIndices implementation
                    return
                        { Acquisition = NodeId.value plan.Acquisition; Declaration = NodeId.value plan.Declaration.Identity
                          Function = plan.Function; Symbol = plan.Import.Symbol; BitcodeSha256 = image.Sha256; DataLayout = image.DataLayout
                          NativeCall = native.Index; NullComparison = nullComparison.Index
                          ReleaseSites = actualReleases |> List.map (fst >> _.Site >> NodeId.value) |> List.toArray
                          Releases = actualReleases |> List.map (snd >> _.Index) |> List.toArray
                          Conversion = plan.Conversion.Id; Cleanup = plan.Cleanup.Id
                          TargetBytes = int layout.Bytes; TargetAlignment = int layout.Alignment; TargetPayloadOffset = int layout.Offsets[payloadIndex] }
                })
        return List.toArray evidence
    }
    |> Result.mapError (fun reason -> "Resource lowered correspondence: " + reason)

type BoundaryBufferAbsenceArmEvidence = {
    Parameter: int
    CaseOrdinal: int
    Claim: string
    IsNull: bool
}

/// The artifact-boundary account of one shared-buffer region call: its region
/// role, placement, settled StructDescriptor extent/alignment, byte order and
/// the FS9220-FS9223 claims its view use cites.
type SharedBufferCallEvidence = {
    Role: string
    Placement: string
    ViewUse: int
    Size: int
    Alignment: int
    ByteOrder: string
    Obligations: string array
}

type BoundaryBufferCallEvidence = {
    Site: int
    Function: string
    Symbol: string
    NativeCall: int
    ReadOnlyBuffers: (int * string * string) array
    BorrowedResultView: string option
    CompanionExtentCall: int option
    CompanionReads: (int * int) array
    BufferAbsences: BoundaryBufferAbsenceArmEvidence array
    SharedBuffer: SharedBufferCallEvidence option
}

type BoundaryBufferEvidence = {
    BitcodeSha256: string
    DataLayout: string
    Calls: BoundaryBufferCallEvidence array
}

type private PlannedBoundaryBufferAbsence =
    | PlannedDirectAbsence of ordinal: int * caseOrdinal: int * claimId: string
    | PlannedConditionalAbsence of ordinal: int * whenTrueIsSome: bool * presentClaimId: string * absentClaimId: string

type private PlannedSharedBufferCall = {
    Evidence: SharedBufferCallEvidence
    ExpectsRelease: bool
    RegionOrdinals: int list
    ProjectionSites: NodeId list
    ReadProjections: (int * int) list
    WriteProjections: (int * int) list
}

type internal CompanionReadExpression =
    | ReadValue of int
    | ReadTag of int
    | ReadExtent of int
    | ReadConstant of int * int64
    | ReadChoice of CompanionReadExpression * CompanionReadExpression * CompanionReadExpression
    | ReadComparison of int * CompanionReadExpression * CompanionReadExpression
    | ReadConversion of int * int * CompanionReadExpression

type internal CompanionReadConsumer = {
    Expression: CompanionReadExpression
    Constant: int64
    Bits: int
    Ordinal: int
    Count: int
}

type internal CompanionReadPlan = {
    TagCount: int
    PayloadCount: int
    Reads: (int * int64) list
    Consumers: CompanionReadConsumer list
}

/// Retain source read identities through their explicit scalar forwarding to
/// a comparison consumer. Unknown consumers remain outside this profile.
let private companionReadConsumers (body: MLIROp list) optionValue (reads: (int * SSA) list) = result {
    let values = System.Collections.Generic.Dictionary<SSA, CompanionReadExpression>()
    for site, value in reads do values[value] <- ReadValue site
    let comparisons = ResizeArray<CompanionReadExpression option * int * int64>()
    let tagViews = System.Collections.Generic.HashSet<SSA>()
    let mutable nextTag = 0
    let value id = match values.TryGetValue id with true, expr -> Some expr | _ -> None
    let rec visits operations =
        for operation in operations do
            match operation with
            | MLIROp.MemRefOp(MemRefOp.ReinterpretCast(target, source, 0, 1, _, _)) when source = optionValue ->
                tagViews.Add target |> ignore
            | MLIROp.MemRefOp(MemRefOp.Load(target, source, _, TInt(IntWidth 8), _))
            | MLIROp.MemRefOp(MemRefOp.LoadAligned(target, source, _, TInt(IntWidth 8), _, _)) when tagViews.Contains source ->
                values[target] <- ReadTag nextTag
                nextTag <- nextTag + 1
            | MLIROp.ArithOp(ArithOp.ConstI(target, number, TInt(IntWidth bits))) when number >= bigint System.Int64.MinValue && number <= bigint System.Int64.MaxValue ->
                values[target] <- ReadConstant(bits, int64 number)
            | MLIROp.ArithOp(ArithOp.ExtUI(target, source, _, TInt(IntWidth bits))) ->
                value source |> Option.iter (fun expr -> values[target] <- ReadConversion(31, bits, expr))
            | MLIROp.ArithOp(ArithOp.ExtSI(target, source, _, TInt(IntWidth bits))) ->
                value source |> Option.iter (fun expr -> values[target] <- ReadConversion(32, bits, expr))
            | MLIROp.ArithOp(ArithOp.TruncI(target, source, _, TInt(IntWidth bits))) ->
                value source |> Option.iter (fun expr -> values[target] <- ReadConversion(30, bits, expr))
            | MLIROp.SCFOp(SCFOp.If(condition, yes, no, destination)) ->
                visits yes
                no |> Option.iter visits
                let yielded branch =
                    match List.tryLast branch with Some(MLIROp.SCFOp(SCFOp.Yield [source, _])) -> value source | _ -> None
                match destination, value condition, yielded yes, no |> Option.bind yielded with
                | Some(target, _), Some condition, Some first, Some second -> values[target] <- ReadChoice(condition, first, second)
                | _ -> ()
            | MLIROp.ArithOp(ArithOp.CmpI(target, ICmpPred.Eq, left, right, TInt(IntWidth bits))) ->
                match value left, value right with
                | Some left, Some right -> values[target] <- ReadComparison(32, left, right)
                | _ -> ()
                match value right with
                | Some(ReadConstant(_, number)) -> comparisons.Add(value left, bits, number)
                | _ -> ()
            | _ -> ()
    visits body
    let rec containsRead = function
        | ReadValue _ -> true
        | ReadChoice(condition, yes, no) -> List.exists containsRead [condition; yes; no]
        | ReadComparison(_, left, right) -> containsRead left || containsRead right
        | ReadConversion(_, _, inner) -> containsRead inner
        | ReadConstant _ | ReadTag _ | ReadExtent _ -> false
    let rec readIds = function
        | ReadValue site -> [site]
        | ReadChoice(condition, yes, no) -> List.collect readIds [condition; yes; no]
        | ReadComparison(_, left, right) -> readIds left @ readIds right
        | ReadConversion(_, _, inner) -> readIds inner
        | ReadConstant _ | ReadTag _ | ReadExtent _ -> []
    let consumers =
        comparisons |> Seq.groupBy (fun (_, bits, number) -> bits, number) |> Seq.collect (fun ((bits, number), group) ->
            let group = Seq.toList group
            group |> List.indexed |> List.choose (fun (ordinal, (expr, _, _)) ->
                expr |> Option.filter containsRead |> Option.map (fun expression ->
                    { Expression = expression; Constant = number; Bits = bits; Ordinal = ordinal; Count = group.Length }))) |> Seq.toList
    do! require (Set.ofList (reads |> List.map fst) = (consumers |> List.collect (fun consumer -> readIds consumer.Expression) |> Set.ofList))
            "Borrowed view reads require their exact supported scalar comparison consumers."
    return consumers
}

type private PlannedCompanionView = {
    Call: NodeId
    Arguments: int list
    PayloadOffset: int
    ContainerBytes: int
    Alignment: int
    Reads: CompanionReadPlan
    Invalidations: NodeId list
}

type private PlannedBoundaryBufferCall = {
    Site: NodeId
    Caller: string
    Import: BoundaryImport
    Position: int
    ReadOnlyBuffers: (int * string * string) list
    StagedCapacities: int list
    BorrowedResultView: string option
    HasNulTerminatedBorrowedView: bool
    CompanionExtent: PlannedCompanionView option
    BufferAbsences: PlannedBoundaryBufferAbsence list
    SharedBuffer: PlannedSharedBufferCall option
}

type BoundaryBufferPlan =
    private {
        Calls: PlannedBoundaryBufferCall list
        Claims: Map<string, ObligationInfo>
        TerminationClaims: Map<string, ObligationInfo * int * int>
        AbsenceClaims: (ObligationInfo * BufferAbsenceArgumentConversionModel) list
        SharedBufferClaims: Map<string, ObligationInfo>
        PlacementByteOrders: string list
        Memory: MemRefOp list
        Sites: Set<NodeId>
    }

let boundaryBufferClaims (plan: BoundaryBufferPlan) = plan.Claims
let boundaryBufferTerminationClaims (plan: BoundaryBufferPlan) = plan.TerminationClaims
let boundaryBufferAbsenceClaims (plan: BoundaryBufferPlan) = plan.AbsenceClaims
let boundaryBufferSharedClaims (plan: BoundaryBufferPlan) = plan.SharedBufferClaims
let boundaryBufferMemory (plan: BoundaryBufferPlan) = plan.Memory
let boundaryBufferSites (plan: BoundaryBufferPlan) = plan.Sites

let prepareBoundaryBuffers (input: BackEndInput) : Result<BoundaryBufferPlan option, RealizationError> =
    result {
        match input.Catalog with
        | None -> return None
        | Some catalog ->
            let graph = Alex.Correspondence.graph catalog.Scope
            let boundary = graph.Emission.Boundary
            let hasAbsenceCalls =
                boundary.Calls.Values
                |> Seq.exists (fun call -> call.Arguments |> List.exists (fun arg -> arg.BufferAbsence.IsSome))
            let borrowedHandleSites =
                boundary.Calls.Values |> Seq.choose (fun call ->
                    if call.Resource.IsNone && call.Entry.IsNone &&
                       (boundary.Imports.TryFind call.Import |> Option.exists (fun imported ->
                            BoundaryAbi.importCarriesNonSharedResourceHandle graph imported || not imported.FixedSentinels.IsEmpty))
                    then Some call.Site else None) |> Set.ofSeq
            if boundary.ReadOnlyBufferUses.IsEmpty && boundary.BorrowedResultViewUses.IsEmpty && not hasAbsenceCalls
               && boundary.SharedBufferPlacements.IsEmpty && boundary.SharedBufferViewUses.IsEmpty && borrowedHandleSites.IsEmpty then
                return None
            else
                let borrowedReadMemory = ResizeArray<MemRefOp>()
                let nullableHandleMemory = ResizeArray<MemRefOp>()
                let definitions =
                    catalog.Units
                    |> List.collect _.Definitions
                    |> List.choose (fun definition ->
                        match definition.Operation with
                        | MLIROp.FuncOp(FuncDef(callerSymbol, _, _, rawBody, _))
                        | MLIROp.NoUnwindFunction(FuncDef(callerSymbol, _, _, rawBody, _)) ->
                            Some(definition.Occurrence.Focus.Id, callerSymbol, OperationStructure.flatten rawBody)
                        | _ -> None)

                let claimByNode (citizen: NodeId) reason =
                    match graph.CurrentClaims.TryFind citizen with
                    | Some info when List.contains info graph.Obligations -> Ok info
                    | _ -> Error ("Environment artifact correspondence: " + reason)

                let claims = ResizeArray<string * ObligationInfo>()
                let terminationClaims = ResizeArray<string * (ObligationInfo * int * int)>()
                let absenceClaims = ResizeArray<ObligationInfo * BufferAbsenceArgumentConversionModel>()
                let plannedCalls = ResizeArray<PlannedBoundaryBufferCall>()

                let typedCalls =
                    definitions
                    |> List.collect (fun (_, callerSymbol, body) ->
                        body
                        |> List.indexed
                        |> List.choose (fun (position, op) ->
                            match op with
                            | MLIROp.BoundaryBufferCall(site, arguments, optionalEntries, bufferAbsences, results) ->
                                Some(callerSymbol, position, site, arguments, optionalEntries, bufferAbsences, results)
                            | _ -> None))

                let expectedSites =
                    Set.unionMany [
                        borrowedHandleSites
                        boundary.ReadOnlyBufferUses.Keys |> Seq.map fst |> Set.ofSeq
                        boundary.BorrowedResultViewUses.Keys |> Set.ofSeq
                        boundary.Calls.Values
                        |> Seq.choose (fun call ->
                            if call.Arguments |> List.exists (fun arg -> arg.BufferAbsence.IsSome) then Some call.Site
                            else None)
                        |> Set.ofSeq
                        boundary.SharedBufferViewUses.Values
                        |> Seq.collect (fun viewUse ->
                            viewUse.RegionAcquisitionCall :: Option.toList viewUse.RegionReleaseCall
                            @ viewUse.SyncCalls @ viewUse.ForeignUseCalls)
                        |> Set.ofSeq
                    ]

                let actualSites = typedCalls |> List.map (fun (_, _, site, _, _, _, _) -> site)
                do! require
                        (actualSites.Length = (Set.ofList actualSites).Count
                         && Set.ofList actualSites = expectedSites)
                        "Boundary buffer call inventory differs from its published source account."

                let candidateMemorySites = ResizeArray<NodeId>()

                let! sharedPlacementClaims =
                    if boundary.SharedBufferPlacements.IsEmpty && boundary.SharedBufferViewUses.IsEmpty then
                        Ok []
                    else
                        result {
                            do!
                                BoundaryAbi.sharedBufferIntegrityIn graph
                                |> Result.mapError (fun reason -> "Environment artifact correspondence: " + reason)
                            return!
                                boundary.SharedBufferPlacements.Values
                                |> Seq.toList
                                |> collectList (fun placement ->
                                    result {
                                        let referencingViews =
                                            boundary.SharedBufferViewUses.Values
                                            |> Seq.filter (fun v -> v.PlacementDeclaration = placement.Identity)
                                            |> Seq.toList
                                        let citedAcrossViews =
                                            referencingViews
                                            |> List.collect (fun v ->
                                                [ v.SpaceExtentObligation; v.ExtentObligation; v.LayoutObligation
                                                  v.LifetimeObligation; v.ExclusivityObligation ])
                                            |> Set.ofList
                                        do! require
                                                (placement.Obligations.Length >= 5
                                                 && (Set.ofList placement.Obligations).Count = placement.Obligations.Length
                                                 && (referencingViews.IsEmpty || citedAcrossViews = Set.ofList placement.Obligations))
                                                "Shared-buffer placement does not publish its five distinct FS9220-FS9223 claims."
                                        return!
                                            placement.Obligations
                                            |> collectList (fun citizen ->
                                                result {
                                                    let! info = claimByNode citizen "Shared-buffer placement lacks its current FS9220-FS9223 claim."
                                                    match info.Body with
                                                    | ObligationBody.SharedBufferPlacementObligation placementObligation ->
                                                        do!
                                                            Core.WitnessArtifacts.sharedBufferPlacementAnchor info placementObligation
                                                            |> Result.mapError (fun reason -> "Environment artifact correspondence: " + reason)
                                                        return [ info.Id, info ]
                                                    | _ ->
                                                        return! Error "Environment artifact correspondence: Shared-buffer claim has an unexpected obligation body."
                                                })
                                    })
                        }

                for callerSymbol, position, site, arguments, _, bufferAbsences, results in typedCalls do
                    let! call =
                        boundary.Calls.TryFind site
                        |> need "Boundary buffer call lacks its current source call."
                    let! imported =
                        boundary.Imports.TryFind call.Import
                        |> need "Boundary buffer call lacks its current source import."
                    let! isSharedCall, isSharedAcquisition = BoundaryAbi.validateSharedBufferCallAt graph call
                    let resultsMatch =
                        match call.Result, results with
                        | Some(BoundaryScalar.BorrowedBytes _), [ result ] ->
                            BoundaryAbi.matchesBorrowedResultViewAt graph site result.Type
                        | Some(BoundaryScalar.BorrowedBytes _), _ -> false
                        | _ when isSharedAcquisition ->
                            Ok (results |> List.map _.Type) = BoundaryAbi.tryResultsInRevision graph imported
                        | _ -> Ok (results |> List.map _.Type) = BoundaryAbi.resultsIn boundary imported
                    do! require
                            (call.Site = site
                             && call.Entry.IsNone
                             && call.Resource.IsNone
                             && call.Result = imported.Result
                             && arguments.Length = call.Arguments.Length
                             && (call.Arguments |> List.map (fun a -> a.Formal, a.Abi)) = imported.Parameters
                             && resultsMatch)
                            "Boundary buffer call changed its complete ordered signature."

                    // A borrowed optional handle owns only its ordinary union
                    // conversion. Its declaration does not invent acquisition
                    // lineage or a ResourceCleanup obligation.
                    for operand, actual in List.zip call.Arguments arguments do
                        match operand.Abi with
                        | BoundaryScalar.ResourceHandle(_, true) ->
                            let! construction =
                                catalog.Emissions |> List.filter (fun row ->
                                    row.Result = Alex.Traversal.TransferTypes.TRValue actual &&
                                    match row.Occurrence.Focus.Kind with SemanticKind.DUConstruct _ -> true | _ -> false)
                                |> only "Nullable borrowed handle lacks its exact ordinary construction occurrence."
                            do! Alex.Correspondence.validateOccurrence catalog.Scope construction.Occurrence
                            let source = construction.Occurrence.Focus
                            let! ordinal, payload =
                                match source.Kind with
                                | SemanticKind.DUConstruct("None", 0, None, _) -> Ok(0, None)
                                | SemanticKind.DUConstruct("Some", 1, Some value, _) -> Ok(1, Some value)
                                | _ -> Error "Nullable borrowed handle changed its canonical Option construction."
                            let! offset, bytes, alignment =
                                match graph.Emission.Numeric.OccurrenceRepresentations.TryFind source.Id with
                                | Some(Ok(ValueRepresentation.Union([("None", []); ("Some", [ValueRepresentation.Scalar(SettledSlot.CHandle(_, 64, 8))])], Some(offset, bytes, alignment))))
                                    when offset >= 1 && offset % 8 = 0 && offset + 8 <= bytes && alignment >= 8 -> Ok(offset, bytes, alignment)
                                | _ -> Error "Nullable borrowed handle lost its current source union placement."
                            do! require (actual.Type = TMemRefStatic(bytes, TInt(IntWidth 8)) &&
                                         graph.Emission.Numeric.OccurrenceRepresentations.TryFind operand.Actual = graph.Emission.Numeric.OccurrenceRepresentations.TryFind source.Id)
                                    "Nullable borrowed handle changed its actual union instance or representation."
                            let s = Names.value source.Id
                            let byte = TInt(IntWidth 8)
                            let tagShape = TMemRefStatic(1, byte)
                            let! allocation =
                                match graph.Codata.Escapes.TryFind source.Id with
                                | Some(EscapeKind.EscapesViaReturn | EscapeKind.EscapesViaClosure _ | EscapeKind.EscapesViaByRef) ->
                                    Ok(MemRefOp.AllocStatic(actual.SSA, actual.Type, None))
                                | Some EscapeKind.StackScoped -> Ok(MemRefOp.Alloca(actual.SSA, actual.Type, None))
                                | _ -> Error "Nullable borrowed handle construction lacks its source residence."
                            let! payloadMemory =
                                match payload with
                                | None -> Ok []
                                | Some id -> result {
                                    let! emitted = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = id)
                                                   |> only "Nullable borrowed handle payload lacks its exact occurrence."
                                    do! Alex.Correspondence.validateOccurrence catalog.Scope emitted.Occurrence
                                    let! value = match emitted.Result with Alex.Traversal.TransferTypes.TRValue value -> Ok value | _ -> Error "Nullable handle payload has no value."
                                    do! require (match value.Type with TOpaqueHandle(_, 64, 8) -> true | _ -> false)
                                            "Nullable borrowed handle payload changed its opaque carrier."
                                    let shape = TMemRefStatic(1, value.Type)
                                    return [MemRefOp.View(s 5, actual.SSA, s 4, actual.Type, shape)
                                            MemRefOp.StoreAligned(value.SSA, s 5, [s 6], value.Type, shape, 1)]
                                  }
                            let expected = allocation :: MemRefOp.ReinterpretCast(s 2, actual.SSA, 0, 1, actual.Type, tagShape)
                                           :: MemRefOp.StoreAligned(s 1, s 2, [s 3], byte, tagShape, 1) :: payloadMemory
                            let constants =
                                [MLIROp.ArithOp(ArithOp.ConstI(s 1, bigint ordinal, byte)); MLIROp.ArithOp(ArithOp.ConstI(s 3, 0I, TIndex))]
                                @ (if payload.IsSome then [MLIROp.ArithOp(ArithOp.ConstI(s 4, bigint offset, TIndex)); MLIROp.ArithOp(ArithOp.ConstI(s 6, 0I, TIndex))] else [])
                            let observed = construction.InlineOps |> List.choose (function MLIROp.MemRefOp operation -> Some operation | _ -> None)
                            do! require (construction.TopLevelOps.IsEmpty && observed = expected &&
                                         constants |> List.forall (fun op -> construction.InlineOps |> List.filter ((=) op) |> List.length = 1))
                                    "Nullable borrowed handle changed its exact tag, payload or allocation operations."
                            for operation in expected do
                                if not (nullableHandleMemory.Contains operation) then nullableHandleMemory.Add operation
                        | _ -> ()

                    let absenceOrdinals =
                        bufferAbsences |> List.map _.BufferOrdinal |> Set.ofList

                    let! plannedAbsences =
                        bufferAbsences
                        |> mapList (fun slot ->
                            result {
                                let! operand =
                                    List.tryItem slot.BufferOrdinal call.Arguments
                                    |> need "Boundary buffer absence slot ordinal is out of range."
                                match slot.Plan with
                                | BufferAbsenceSlotChoice.Direct arm ->
                                    let! selected =
                                        BoundaryAbi.bufferAbsenceConversionAt graph call slot.BufferOrdinal operand
                                    do! require
                                            (arm.CaseOrdinal = selected.CaseOrdinal
                                             && arm.Claim = selected.Obligation
                                             && (arm.CaseOrdinal = 0 && arm.Buffer.IsNone || arm.CaseOrdinal = 1 && arm.Buffer.IsSome))
                                            "Boundary buffer direct absence slot changed its case, claim or buffer presence."
                                    candidateMemorySites.Add selected.Construction
                                    selected.Payload |> Option.iter candidateMemorySites.Add
                                    selected.Transport |> List.iter candidateMemorySites.Add
                                    let! info = claimByNode selected.Obligation "Boundary buffer absence lacks its current required claim."
                                    match info.Body with
                                    | ObligationBody.BufferAbsenceArgumentConversion model ->
                                        claims.Add(info.Id, info)
                                        absenceClaims.Add(info, model)
                                        return PlannedDirectAbsence(slot.BufferOrdinal, arm.CaseOrdinal, info.Id)
                                    | _ -> return! Error "Environment artifact correspondence: Boundary buffer absence claim has an unexpected obligation body."
                                | BufferAbsenceSlotChoice.Conditional(actualSelection, _, whenTrue, whenFalse) ->
                                    let! selection, tagProjection, _, whenTrueIsSome, presentSelected, absentSelected =
                                        BoundaryAbi.bufferAbsenceConditionalAt graph call slot.BufferOrdinal operand
                                    let presentArm, absentArm =
                                        if whenTrueIsSome then whenTrue, whenFalse
                                        else whenFalse, whenTrue
                                    do! require
                                            (actualSelection = selection
                                             && presentArm.CaseOrdinal = 1
                                             && presentArm.Claim = presentSelected.Obligation
                                             && presentArm.Buffer.IsSome
                                             && absentArm.CaseOrdinal = 0
                                             && absentArm.Claim = absentSelected.Obligation
                                             && absentArm.Buffer.IsNone)
                                            "Boundary buffer conditional absence slot changed its selection, arm claims or buffers."
                                    candidateMemorySites.Add selection
                                    candidateMemorySites.Add tagProjection
                                    candidateMemorySites.Add presentSelected.Construction
                                    candidateMemorySites.Add absentSelected.Construction
                                    presentSelected.Payload |> Option.iter candidateMemorySites.Add
                                    presentSelected.Transport |> List.iter candidateMemorySites.Add
                                    absentSelected.Transport |> List.iter candidateMemorySites.Add
                                    let! presentInfo = claimByNode presentSelected.Obligation "Boundary buffer conditional present arm lacks its current required claim."
                                    let! absentInfo = claimByNode absentSelected.Obligation "Boundary buffer conditional absent arm lacks its current required claim."
                                    match presentInfo.Body, absentInfo.Body with
                                    | ObligationBody.BufferAbsenceArgumentConversion presentModel,
                                      ObligationBody.BufferAbsenceArgumentConversion absentModel ->
                                        claims.Add(presentInfo.Id, presentInfo)
                                        claims.Add(absentInfo.Id, absentInfo)
                                        absenceClaims.Add(presentInfo, presentModel)
                                        absenceClaims.Add(absentInfo, absentModel)
                                        return PlannedConditionalAbsence(slot.BufferOrdinal, whenTrueIsSome, presentInfo.Id, absentInfo.Id)
                                    | _ -> return! Error "Environment artifact correspondence: Boundary buffer conditional absence claim has an unexpected obligation body."
                            })

                    let stagedCaps = ResizeArray<int>()
                    let! roBuffers =
                        call.Arguments
                        |> List.mapi (fun ordinal operand -> ordinal, operand)
                        |> chooseList (fun (ordinal, operand) ->
                            match operand.Abi with
                            | BoundaryScalar.ReadOnlyBytes _ ->
                                let isAbsentZero =
                                    match operand.BufferAbsence with
                                    | Some(BoundaryBufferAbsenceChoice.Direct selected) when selected.CaseOrdinal = 0 -> true
                                    | _ -> false
                                if isAbsentZero then
                                    Ok None
                                else
                                    result {
                                        let! _, row = BoundaryAbi.readOnlyBufferUseAt graph call ordinal operand
                                        let! retInfo = claimByNode row.RetentionProof "Read-only buffer lacks its current retention claim."
                                        claims.Add(retInfo.Id, retInfo)
                                        do!
                                            row.AccessExclusivityProof
                                            |> iterOption (fun exId ->
                                                result {
                                                    let! exInfo = claimByNode exId "Read-only buffer lacks its current access exclusivity claim."
                                                    claims.Add(exInfo.Id, exInfo)
                                                })
                                        let! crossingId =
                                            match row.Crossing with
                                            | BoundaryReadOnlyBufferCrossing.ExplicitZeroCopy(_, _, _, extentCoverage) ->
                                                result {
                                                    let! extInfo = claimByNode extentCoverage "Read-only zero-copy buffer lacks its current extent coverage claim."
                                                    claims.Add(extInfo.Id, extInfo)
                                                    return extInfo.Id
                                                }
                                            | BoundaryReadOnlyBufferCrossing.StaticImageNulBorrowed(poolEntry, _, byteLength, terminationProof) ->
                                                result {
                                                    let! termInfo = claimByNode terminationProof "Read-only static NUL buffer lacks its current termination claim."
                                                    terminationClaims.Add(termInfo.Id, (termInfo, poolEntry, int byteLength))
                                                    return termInfo.Id
                                                }
                                            | BoundaryReadOnlyBufferCrossing.CallScopedNulStaged(stagingBuffer, capacity, byteLength, terminationProof) ->
                                                result {
                                                    do! require (capacity = int byteLength + 1) "Read-only staged NUL buffer capacity disagrees with byteLength + 1."
                                                    candidateMemorySites.Add stagingBuffer
                                                    stagedCaps.Add capacity
                                                    let! termInfo = claimByNode terminationProof "Read-only staged NUL buffer lacks its current termination claim."
                                                    claims.Add(termInfo.Id, termInfo)
                                                    return termInfo.Id
                                                }
                                        return Some(ordinal, retInfo.Id, crossingId)
                                    }
                            | _ ->
                                result {
                                    do! require (not (absenceOrdinals.Contains ordinal) || (match operand.Abi with BoundaryScalar.WritableBytes _ -> true | _ -> false))
                                            "Boundary buffer absence slot targets a non-buffer parameter."
                                    return None
                                })

                    let! companionExtent =
                        match boundary.BorrowedResultViewUses.TryFind site with
                        | Some view when view.CompanionCall.IsSome -> result {
                            let! declaration, _ = BoundaryAbi.borrowedResultViewAt graph call
                            let! companion = boundary.Calls.TryFind view.CompanionCall.Value |> need "Borrowed view lost its companion call."
                            let! _ = Lowering.companionExtentClaims graph companion
                            let! resultValue = results |> only "Borrowed view lost its exact option result."
                            let! offset, bytes, alignment = Lowering.borrowedResultOptionPlacement input call resultValue
                            let! reads =
                                graph.Emission.Memory.Operations.Values |> Seq.toList |> chooseList (function
                                    | MemoryWitnessOperation.ArrayAccess access when access.Value.IsNone && List.contains access.Site view.Reads -> result {
                                        do! require (access.Element = SettledSlot.Integer(8, Some "u8") ||
                                                     (match access.Element with SettledSlot.Integer(8, _) -> true | _ -> false))
                                                "Borrowed view read changed its byte element carrier."
                                        let! index =
                                            match access.Bounds.IndexCarrier.Range with
                                            | ValueRange.Bounded(lo, hi) when lo = hi && lo >= 0I && hi <= bigint System.Int64.MaxValue -> Ok(int64 lo)
                                            | _ -> Error "Borrowed view requires an exact source byte index in this artifact profile."
                                        return Some(NodeId.value access.Site, index, Names.value access.Site 1)
                                      }
                                    | _ -> Ok None)
                            do! require (not reads.IsEmpty) "Borrowed view has no source byte-read inventory."
                            let! body =
                                catalog.Units |> List.collect _.Definitions |> List.choose (fun definition ->
                                    match definition.Operation with
                                    | MLIROp.FuncOp(FuncDef(symbol, _, _, body, _)) | MLIROp.NoUnwindFunction(FuncDef(symbol, _, _, body, _)) when symbol = callerSymbol -> Some body
                                    | _ -> None) |> only "Borrowed view lost its original typed function."
                            let! consumers = companionReadConsumers body resultValue.SSA (reads |> List.map (fun (site, _, value) -> site, value))
                            match declaration.Contract.Extent with
                            | BAREWire.Descriptors.BorrowedExtent.CompanionCall(_, arguments) ->
                                return Some { Call = companion.Site; Arguments = Array.toList arguments; PayloadOffset = offset; ContainerBytes = bytes; Alignment = alignment
                                              Reads = { TagCount = 0; PayloadCount = 0; Reads = reads |> List.map (fun (site, index, _) -> site, index); Consumers = consumers }
                                              Invalidations = view.Invalidations }
                            | _ -> return! Error "Borrowed view companion differs from its declaration."
                          }
                        | _ -> Ok None
                    let borrowedReadStart = borrowedReadMemory.Count
                    let! borrowedView, hasNulTerminatedBorrowedView =
                        match call.Result with
                        | Some(BoundaryScalar.BorrowedBytes _) ->
                            result {
                                let! bvDecl, bvUse = BoundaryAbi.borrowedResultViewAt graph call
                                match bvDecl.Contract.Extent with
                                | BAREWire.Descriptors.BorrowedExtent.NulTerminated -> ()
                                | BAREWire.Descriptors.BorrowedExtent.CompanionCall _ ->
                                    let! companion =
                                        typedCalls |> List.filter (fun (_, _, site, _, _, _, _) -> Some site = bvUse.CompanionCall)
                                        |> only "Borrowed view lacks its unique source-selected companion extent call."
                                    let companionCaller, companionPosition, _, _, _, _, companionResults = companion
                                    do! require (companionCaller = callerSymbol && companionPosition > position && companionResults.Length = 1)
                                            "Borrowed view companion extent must follow its original call in the same source activation."
                                let! scopeInfo = claimByNode bvUse.ScopeProof "Borrowed result view lacks its current scope claim."
                                claims.Add(scopeInfo.Id, scopeInfo)
                                // Optional borrowed results keep the foreign scope
                                // receipt through their exact tag/payload subjects.
                                let rec recordedRead seen subject =
                                    if List.contains subject bvUse.Reads then true
                                    elif Set.contains subject seen then false
                                    else
                                        match graph.Nodes.TryFind subject with
                                        | Some { Kind = SemanticKind.TypeAnnotation(inner, _); Children = [child]; Type = ty; IsReachable = true } when inner = child ->
                                            match graph.Nodes.TryFind inner with
                                            | Some value when value.IsReachable && value.Type = ty -> recordedRead (Set.add subject seen) inner
                                            | _ -> false
                                        | _ -> false
                                for node in graph.Nodes.Values do
                                    let subject =
                                        match node.Kind with
                                        // A selected singleton forwards its body and does
                                        // not read this byte union. The body's own tag,
                                        // payload and view reads retain their own accounts.
                                        | SemanticKind.CaseElimination(subject, _ :: _ :: _) | SemanticKind.DUGetTag(subject, _)
                                        | SemanticKind.DUEliminate(subject, _, _, _) -> Some subject
                                        | _ -> None
                                    match subject with
                                    | Some subject when node.IsReachable && recordedRead Set.empty subject ->
                                        let matching = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = node.Id)
                                        if not matching.IsEmpty then
                                            let! emitted = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id = subject)
                                                           |> only "Borrowed union read has no unique subject occurrence."
                                            do! Alex.Correspondence.validateOccurrence catalog.Scope emitted.Occurrence
                                            let! actual = match emitted.Result with Alex.Traversal.TransferTypes.TRValue value -> Ok value | _ -> Error "Borrowed union read has no value subject."
                                            do! require (results = [actual]) "Borrowed union read changed its actual foreign result instance."
                                            let! reads = unionReadMemory input node.Id subject
                                            for read in reads do borrowedReadMemory.Add read
                                    | _ -> ()
                                return Some scopeInfo.Id, bvUse.CompanionCall.IsNone
                            }
                        | _ -> Ok (None, false)

                    let companionExtent = companionExtent |> Option.map (fun companion ->
                        let operations = borrowedReadMemory |> Seq.skip borrowedReadStart |> Seq.toList
                        let count ty = operations |> List.filter (function
                            | MemRefOp.Load(_, _, _, actual, _) | MemRefOp.LoadAligned(_, _, _, actual, _, _) -> actual = ty
                            | _ -> false) |> List.length
                        { companion with Reads = { companion.Reads with TagCount = count (TInt(IntWidth 8)); PayloadCount = count (TMemRef(TInt(IntWidth 8))) } })

                    let! sharedBuffer =
                        if not isSharedCall then Ok None
                        else
                            result {
                                let! viewUse =
                                    boundary.SharedBufferViewUses.Values
                                    |> Seq.filter (fun viewUse ->
                                        viewUse.RegionAcquisitionCall = site
                                        || viewUse.RegionReleaseCall = Some site
                                        || List.contains site viewUse.SyncCalls
                                        || List.contains site viewUse.ForeignUseCalls)
                                    |> Seq.toList
                                    |> only "Shared-buffer region call lacks its unique published view use."
                                let! placement =
                                    boundary.SharedBufferPlacements.TryFind viewUse.PlacementDeclaration
                                    |> need "Shared-buffer view use lacks its published placement."
                                let role =
                                    if viewUse.RegionAcquisitionCall = site then "acquisition"
                                    elif viewUse.RegionReleaseCall = Some site then "release"
                                    elif List.contains site viewUse.SyncCalls then "sync"
                                    else "foreign-use"
                                do! require ((role = "acquisition") = isSharedAcquisition && viewUse.Copies = 0)
                                        "Shared-buffer region call role or copy count differs from its view use."
                                let layout = placement.Placement.StructLayout.Layout
                                let byteOrder = placement.Placement.LayoutByteOrder
                                do! require (layout.Size > 0 && layout.Alignment > 0
                                             && placement.Placement.MeasuredElementSize = layout.Size
                                             && placement.Placement.LayoutAlignment = layout.Alignment
                                             && placement.Placement.SpaceDescriptor.RegionAlignment >= layout.Alignment
                                             && placement.Placement.SpaceOffset >= 0L
                                             && BAREWire.Platform.SharedBufferPlacement.byteOrderCode byteOrder <> 0L)
                                        "Shared-buffer placement lacks its settled StructDescriptor extent, alignment or byte order."
                                let! acqCaller, acqPosition, _, _, _, _, acqResults =
                                    typedCalls
                                    |> List.filter (fun (_, _, s, _, _, _, _) -> s = viewUse.RegionAcquisitionCall)
                                    |> only "Shared-buffer view use lacks its unique witnessed region acquisition call."
                                let! acqValue =
                                    acqResults
                                    |> only "Shared-buffer region acquisition call must produce one view value."
                                do! require (callerSymbol = acqCaller)
                                        "Shared-buffer region call occurs outside its acquisition caller function."
                                do! require (not isSharedAcquisition
                                             || (match results with
                                                 | [ result ] ->
                                                     match result.Type with
                                                     | TStruct(_, Some bytes) -> bytes.Size = layout.Size && bytes.Align = layout.Alignment
                                                     | _ -> false
                                                 | _ -> false))
                                        "Shared-buffer acquisition view extent or alignment differs from its placement StructDescriptor."
                                let cited =
                                    [ viewUse.SpaceExtentObligation; viewUse.ExtentObligation; viewUse.LayoutObligation
                                      viewUse.LifetimeObligation; viewUse.ExclusivityObligation ]
                                do! require ((Set.ofList cited).Count = 5 && Set.isSubset (Set.ofList cited) (Set.ofList placement.Obligations))
                                        "Shared-buffer view use does not cite the exact five FS9220-FS9223 claims of its placement."
                                let! infos =
                                    cited |> collectList (fun citizen ->
                                        result {
                                            let! info = claimByNode citizen "Shared-buffer view use lacks its current FS9220-FS9223 claim."
                                            match info.Body with
                                            | ObligationBody.SharedBufferPlacementObligation placementObligation ->
                                                do!
                                                    Core.WitnessArtifacts.sharedBufferPlacementAnchor info placementObligation
                                                    |> Result.mapError (fun reason -> "Environment artifact correspondence: " + reason)
                                                return [ info ]
                                            | _ -> return! Error "Environment artifact correspondence: Shared-buffer claim has an unexpected obligation body."
                                        })
                                let fieldBitsOf (fieldName: string) =
                                    let descrField = layout.Fields |> Array.tryFind (fun f -> f.Name = fieldName)
                                    let structFieldTy =
                                        match acqValue.Type with
                                        | TStruct(fields, _) -> fields |> List.tryFind (fun (n, _) -> n = fieldName) |> Option.map snd
                                        | _ -> None
                                    let tyBits =
                                        match structFieldTy with
                                        | Some(TInt(IntWidth bits)) when bits > 0 && bits % 8 = 0 -> Some bits
                                        | Some(TFloat F32) -> Some 32
                                        | Some(TFloat F64) -> Some 64
                                        | _ -> None
                                    match descrField, tyBits with
                                    | Some fDesc, Some bits when
                                        BAREWire.Platform.SharedBufferPlacement.viewElementWidth fDesc.Repr * 8 = bits
                                        && fDesc.Offset >= 0
                                        && fDesc.Offset + (bits / 8) <= layout.Size ->
                                        Ok(fDesc.Offset, bits)
                                    | _ ->
                                        Error "Environment artifact correspondence: Shared-buffer projection field lacks a settled StructDescriptor offset and bit width."
                                let! readProjections =
                                    viewUse.ViewProjections
                                    |> mapList (fun projection ->
                                        result {
                                            match graph.Nodes.TryFind projection with
                                            | Some { Kind = SemanticKind.FieldGet(structId, fieldName) } ->
                                                do!
                                                    BoundaryAbi.validateSharedBufferProjectionAt graph projection structId fieldName false
                                                    |> Result.mapError (fun reason -> "Environment artifact correspondence: " + reason)
                                                return! fieldBitsOf fieldName
                                            | _ ->
                                                return! Error "Environment artifact correspondence: Shared-buffer read projection is not a source FieldGet node."
                                        })
                                let! writeProjections =
                                    viewUse.WriteProjections
                                    |> mapList (fun projection ->
                                        result {
                                            match graph.Nodes.TryFind projection with
                                            | Some { Kind = SemanticKind.FieldSet(structId, fieldName, _) } ->
                                                do!
                                                    BoundaryAbi.validateSharedBufferProjectionAt graph projection structId fieldName true
                                                    |> Result.mapError (fun reason -> "Environment artifact correspondence: " + reason)
                                                return! fieldBitsOf fieldName
                                            | _ ->
                                                return! Error "Environment artifact correspondence: Shared-buffer write projection is not a source FieldSet node."
                                        })
                                let regionOrdinals =
                                    call.Arguments
                                    |> List.indexed
                                    |> List.choose (fun (ordinal, operand) ->
                                        match operand.Abi with
                                        | BoundaryScalar.ResourceHandle(declaration, false) when
                                            declaration = operand.Formal
                                            && BoundaryAbi.isSharedBufferFormalAt graph imported operand.Formal false -> Some ordinal
                                        | _ -> None)
                                do! require (isSharedAcquisition || not regionOrdinals.IsEmpty)
                                        "Shared-buffer consumer call lacks its region operand."
                                do! require (isSharedAcquisition
                                             || (position > acqPosition
                                                 && (regionOrdinals |> List.forall (fun ordinal -> List.tryItem ordinal arguments = Some acqValue))))
                                        "Shared-buffer consumer call does not consume its region acquisition value after acquisition."
                                do!
                                    match viewUse.RegionReleaseCall with
                                    | Some relSite when not isSharedAcquisition && role <> "release" ->
                                        typedCalls
                                        |> List.filter (fun (_, _, s, _, _, _, _) -> s = relSite)
                                        |> only "Shared-buffer view use lacks its unique witnessed region release call."
                                        |> Result.bind (fun (_, relPosition, _, _, _, _, _) ->
                                            require (position < relPosition)
                                                "Shared-buffer sync or foreign-use call occurs at or after region release.")
                                    | _ -> Ok ()
                                return
                                    Some { Evidence =
                                             { Role = role
                                               Placement = placement.Placement.Name
                                               ViewUse = NodeId.value viewUse.Site
                                               Size = layout.Size
                                               Alignment = layout.Alignment
                                               ByteOrder = byteOrder
                                               Obligations = infos |> List.map _.Id |> List.toArray }
                                           ExpectsRelease = viewUse.RegionReleaseCall.IsSome
                                           RegionOrdinals = regionOrdinals
                                           ProjectionSites = viewUse.ViewProjections @ viewUse.WriteProjections
                                           ReadProjections = readProjections
                                           WriteProjections = writeProjections }
                            }

                    plannedCalls.Add
                        { Site = site
                          Caller = callerSymbol
                          Import = imported
                          Position = position
                          ReadOnlyBuffers = roBuffers
                          StagedCapacities = List.ofSeq stagedCaps
                          BorrowedResultView = borrowedView
                          HasNulTerminatedBorrowedView = hasNulTerminatedBorrowedView
                          CompanionExtent = companionExtent
                          BufferAbsences = plannedAbsences
                          SharedBuffer = sharedBuffer }

                let poolOrigins =
                    graph.StaticStringPool
                    |> Option.map (fun p -> p.Entries |> List.collect _.NodeIds |> Set.ofList)
                    |> Option.defaultValue Set.empty

                let isOtherProfileSite (site: NodeId) =
                    if poolOrigins.Contains site then true
                    else
                        match graph.Emission.Memory.Operations.TryFind site with
                        | Some(MemoryWitnessOperation.LocalScalar _)
                        | Some(MemoryWitnessOperation.ArrayAllocation _)
                        | Some(MemoryWitnessOperation.ArrayLiteral _)
                        | Some(MemoryWitnessOperation.ArrayAccess _)
                        | Some(MemoryWitnessOperation.ArrayExtent _) -> true
                        | _ -> false

                let sharedProjectionSites =
                    plannedCalls
                    |> Seq.choose _.SharedBuffer
                    |> Seq.collect _.ProjectionSites
                    |> Seq.toList

                let candidateSites =
                    (Seq.toList candidateMemorySites @ sharedProjectionSites)
                    |> List.distinct
                    |> List.filter (not << isOtherProfileSite)
                    |> List.sort

                let ownedMemorySites =
                    candidateSites
                    |> List.filter graph.Emission.Memory.Operations.ContainsKey

                let! ownedMemory =
                    candidateSites
                    |> collectList (fun site ->
                        result {
                            let matching =
                                catalog.Emissions
                                |> List.filter (fun row -> row.Occurrence.Focus.Id = site)
                            for row in matching do
                                do! require (Alex.Correspondence.validateOccurrence catalog.Scope row.Occurrence |> Result.isOk)
                                        "Boundary buffer witness occurrence receipt has a stale or different scope/path."
                            return
                                matching
                                |> List.collect (fun row -> row.InlineOps @ row.TopLevelOps)
                                |> List.choose (function
                                    | MLIROp.MemRefOp m -> Some m
                                    | _ -> None)
                        })

                let placementByteOrders =
                    boundary.SharedBufferPlacements.Values
                    |> Seq.map _.Placement.LayoutByteOrder
                    |> Seq.toList

                return
                    Some
                        { Calls = List.ofSeq plannedCalls
                          Claims = Map.ofSeq claims
                          TerminationClaims = Map.ofSeq terminationClaims
                          AbsenceClaims = List.ofSeq absenceClaims
                          SharedBufferClaims = Map.ofList sharedPlacementClaims
                          PlacementByteOrders = placementByteOrders
                          Memory = ownedMemory @ List.ofSeq borrowedReadMemory @ List.ofSeq nullableHandleMemory
                          Sites = Set.ofList ownedMemorySites }
    }

type private RegionPointerDerivation =
    | NotFromRegion
    | RegionOffset of int64
    | InvalidRegionDerivation

/// Observe the exact native descriptor and Option tag authorized by a companion
/// view. Taint reaching an arbitrary store is not evidence of this conversion.
/// A guard's false edge must reach the real process termination effect or
/// remain in its diagnostic loop; bare unreachable does not establish safety.
let internal isNonReturningFalseGuard (fn: EnvironmentLLVM.Function) =
    let blocks = fn.ControlFlow |> List.map (fun row -> row.Index, row) |> Map.ofList
    let rows = fn.Instructions |> List.map (fun row -> row.Index, row) |> Map.ofList
    let asm, constraints, number, status = RequirementRealization.linuxFailureExit
    let terminates (block: EnvironmentLLVM.Block) =
        block.Instructions |> List.rev |> List.tryItem 1 |> Option.bind rows.TryFind
        |> Option.exists (fun row ->
            row.Opcode = 45 && row.CallTarget = Some(EnvironmentLLVM.InlineAssembly(asm, constraints, true, false, 0, false)) &&
            row.Operands = [EnvironmentLLVM.Integer(64, number); EnvironmentLLVM.Integer(64, status)] && row.Bits = 64 &&
            (row.CallSignature |> Option.exists (fun signature ->
                signature.CallingConvention = 0u && not signature.Variadic && signature.Result.IntegerBits = Some 64 &&
                signature.Parameters.Length = 2 && signature.Parameters |> List.forall (fun ty -> ty.IntegerBits = Some 64))))
    let rec noReturn seen block =
        if Set.contains block seen then true else
        match blocks.TryFind block with
        | Some block ->
            match rows.TryFind block.Terminator with
            | Some terminator when terminator.Opcode <> 1 ->
                (not block.Successors.IsEmpty || (terminator.Opcode = 7 && terminates block)) &&
                (block.Successors |> List.forall (noReturn (Set.add block.Index seen)))
            | _ -> false
        | None -> false
    match fn.Parameters, fn.ControlFlow |> List.tryHead with
    | [parameter], Some entry when parameter.IntegerBits = Some 1 && fn.Result.Kind = 0 && not fn.Variadic && fn.CallingConvention = 0u ->
        match rows.TryFind entry.Terminator, entry.Successors with
        | Some { BranchCondition = Some(EnvironmentLLVM.Parameter 0) }, [_; failed] -> noReturn Set.empty failed
        | _ -> false
    | _ -> false

let internal verifyCompanionView (fn: EnvironmentLLVM.Function) guardSymbols viewCall extentCall argumentOrdinals payloadOffset containerBytes alignment (readPlan: CompanionReadPlan) invalidations = result {
    let instructions = fn.Instructions |> List.map (fun row -> row.Index, row) |> Map.ofList
    let! before = instructions.TryFind viewCall |> need "Borrowed view lost its native call."
    let! after = instructions.TryFind extentCall |> need "Borrowed view lost its native companion."
    let! _, _, dominators = observedDominators fn
    let dominates (a: EnvironmentLLVM.Instruction) (b: EnvironmentLLVM.Instruction) =
        dominators[b.Block].Contains a.Block && (a.Block <> b.Block || a.Index < b.Index)
    do! require (dominates before after) "The native borrowed call does not dominate its companion extent."
    let expectedArguments = argumentOrdinals |> List.map (fun ordinal -> List.tryItem ordinal before.Operands)
    do! require (expectedArguments.Length = after.Operands.Length && expectedArguments = (after.Operands |> List.map Some))
            "Borrowed view companion changed its exact native owner or column operands."
    let pointer = EnvironmentLLVM.Computed before.Index
    let count = EnvironmentLLVM.Computed after.Index
    let exactCount = function
        | value when value = count && after.Bits = 64 -> true
        | EnvironmentLLVM.Computed index ->
            instructions.TryFind index |> Option.exists (fun row ->
                (row.Opcode = 31 || row.Opcode = 32) && row.Bits = 64 && row.Operands = [count]
                && after.Bits > 0 && after.Bits < 64 && dominates after row)
        | _ -> false
    let! payload = fn.Instructions |> List.filter (fun row ->
        row.Opcode = 28 && dominates after row &&
        match row.Operands with
        | [descriptor; _] ->
            EnvironmentLLVM.field [0] descriptor = Some pointer
            && EnvironmentLLVM.field [1] descriptor = Some pointer
            && EnvironmentLLVM.field [2] descriptor = Some(EnvironmentLLVM.Integer(64, 0L))
            && (EnvironmentLLVM.field [3; 0] descriptor |> Option.exists exactCount)
            && EnvironmentLLVM.field [4; 0] descriptor = Some(EnvironmentLLVM.Integer(64, 1L))
        | _ -> false) |> only "Borrowed view lost its exact pointer, extent, offset or stride descriptor store."
    let rec basePointer seen = function
        | EnvironmentLLVM.Computed index as value when not (Set.contains index seen) ->
            match instructions.TryFind index with
            | Some row when row.Opcode = 29 ->
                match row.Operands with
                | base' :: indices when not indices.IsEmpty && indices |> List.forall (function EnvironmentLLVM.Integer(_, 0L) -> true | _ -> false) ->
                    basePointer (Set.add index seen) base'
                | _ -> value
            | _ -> value
        | value -> value
    let! destination = payload.Operands |> List.tryItem 1 |> need "Borrowed view lost its payload destination."
    let! payloadAddress =
        match destination with
        | EnvironmentLLVM.Computed index -> instructions.TryFind index |> need "Borrowed view payload address is absent."
        | _ -> Error "Borrowed view payload address is not a native offset."
    let! container =
        match payloadAddress.Operands with
        | [container; EnvironmentLLVM.Integer(_, offset)] when payloadAddress.Opcode = 29 && offset = int64 payloadOffset
              && (payloadAddress.MemoryType |> Option.exists (fun ty -> ty.IntegerBits = Some 8)) -> Ok(basePointer Set.empty container)
        | _ -> Error "Borrowed view changed its exact source-selected payload offset."
    let! allocation =
        match container with
        | EnvironmentLLVM.Computed index -> instructions.TryFind index |> need "Borrowed view Option allocation is absent."
        | _ -> Error "Borrowed view Option is not its own native allocation."
    let allocationSize =
        match allocation.MemoryType, allocation.Operands with
        | Some ty, [EnvironmentLLVM.Integer(_, size)] when ty.IntegerBits = Some 8 -> size = int64 containerBytes
        | Some ty, [EnvironmentLLVM.Integer(_, 1L)] -> ty.Spelling = sprintf "[%d x i8]" containerBytes
        | _ -> false
    do! require (allocation.Opcode = 26 && allocation.Alignment = alignment && allocationSize && dominates allocation payload)
            "Borrowed view changed its exact source-selected Option allocation."
    let! tag =
        fn.Instructions |> List.filter (fun row ->
            row.Opcode = 28 && dominates after row && dominates row payload &&
            (row.MemoryType |> Option.exists (fun ty -> ty.IntegerBits = Some 8)) &&
            match row.Operands with [_; destination] -> basePointer Set.empty destination = container | _ -> false)
        |> only "Borrowed view lost its tag store on the same Option allocation."
    let! selected =
        match tag.Operands.Head with
        | EnvironmentLLVM.Computed index -> instructions.TryFind index |> need "Borrowed view tag selection is absent."
        | _ -> Error "Borrowed view tag is disconnected from its null comparison."
    let! condition =
        match selected.Opcode, selected.Operands with
        | 46, [condition; EnvironmentLLVM.Integer(8, 1L); EnvironmentLLVM.Integer(8, 0L)] -> Ok condition
        | 31, [condition] when selected.Bits = 8 -> Ok condition
        | _ -> Error "Borrowed view changed its null-to-None tag selection."
    let! comparison =
        match condition with
        | EnvironmentLLVM.Computed index -> instructions.TryFind index |> need "Borrowed view null comparison is absent."
        | _ -> Error "Borrowed view tag does not use its pointer comparison."
    do! require (comparison.Opcode = 42 && comparison.Comparison = Some 33
                 && comparison.Operands = [pointer; EnvironmentLLVM.NullPointer]
                 && dominates before comparison && dominates comparison selected && dominates selected tag)
            "Borrowed view changed its exact native null-to-None correspondence."
    let rec offsetFromContainer seen operand =
        if basePointer Set.empty operand = container then Some 0L else
        match operand with
        | EnvironmentLLVM.Computed index when not (Set.contains index seen) ->
            match instructions.TryFind index with
            | Some row when row.Opcode = 29 && (row.MemoryType |> Option.exists (fun ty -> ty.IntegerBits = Some 8)) ->
                match row.Operands with
                | [base'; EnvironmentLLVM.Integer(_, offset)] ->
                    offsetFromContainer (Set.add index seen) base' |> Option.map ((+) offset)
                | _ -> None
            | _ -> None
        | _ -> None
    let loads = fn.Instructions |> List.filter (fun row -> row.Opcode = 27 && (row.Operands |> List.exists (offsetFromContainer Set.empty >> Option.isSome)))
    let tagLoads = loads |> List.filter (fun row ->
        (row.Operands |> List.tryHead |> Option.bind (offsetFromContainer Set.empty)) = Some 0L
        && (row.MemoryType |> Option.exists (fun ty -> ty.IntegerBits = Some 8)))
    let payloadLoads = loads |> List.filter (fun row ->
        (row.Operands |> List.tryHead |> Option.bind (offsetFromContainer Set.empty)) = Some(int64 payloadOffset)
        && (row.MemoryType |> Option.exists (fun ty -> ty.Spelling = "{ ptr, ptr, i64, [1 x i64], [1 x i64] }")))
    do! require (tagLoads.Length = readPlan.TagCount && payloadLoads.Length = readPlan.PayloadCount &&
                 readPlan.TagCount > 0 && readPlan.PayloadCount > 0 && payloadOffset + 40 <= containerBytes &&
                 loads.Length = tagLoads.Length + payloadLoads.Length && (loads |> List.forall (dominates payload)))
            "Borrowed view descriptor is not the Option consumed by its lowered reads."
    let rec mentionsContainer seen operand =
        if offsetFromContainer Set.empty operand |> Option.isSome then true else
        match operand with
        | EnvironmentLLVM.Aggregate values | EnvironmentLLVM.Expression(_, values) -> values |> List.exists (mentionsContainer seen)
        | EnvironmentLLVM.Insert(previous, value, _) -> mentionsContainer seen previous || mentionsContainer seen value
        | EnvironmentLLVM.Extract(previous, _) -> mentionsContainer seen previous
        | EnvironmentLLVM.Computed index when not (Set.contains index seen) ->
            match instructions.TryFind index with
            | Some row when List.contains row.Opcode [29; 39; 40; 41; 44; 46] -> row.Operands |> List.exists (mentionsContainer (Set.add index seen))
            | _ -> false
        | _ -> false
    // This non-owning Option has exactly its construction writes. Reject later
    // clobbers and pointer escapes, including aliases through byte offsets.
    do! require (fn.Instructions |> List.forall (fun row ->
        let carriesContainer = row.Operands |> List.exists (mentionsContainer Set.empty)
        if not carriesContainer then true else
        match row.Opcode with
        | 29 -> offsetFromContainer Set.empty (EnvironmentLLVM.Computed row.Index) |> Option.isSome
        | 27 -> true
        | 28 -> row.Index = tag.Index || row.Index = payload.Index
        | _ -> false)) "Borrowed view Option has an unaccounted write or escape."
    let rec viewData seen = function
        | EnvironmentLLVM.Extract(EnvironmentLLVM.Computed index, [1]) when payloadLoads |> List.exists (fun row -> row.Index = index) -> Some 0L
        | EnvironmentLLVM.Computed index when not (Set.contains index seen) ->
            match instructions.TryFind index with
            | Some row when row.Opcode = 29 && (row.MemoryType |> Option.exists (fun ty -> ty.IntegerBits = Some 8)) ->
                match row.Operands with
                | [base'; EnvironmentLLVM.Integer(_, offset)] -> viewData (Set.add index seen) base' |> Option.map ((+) offset)
                | _ -> None
            | _ -> None
        | _ -> None
    let dataReads =
        fn.Instructions |> List.filter (fun row ->
            row.Opcode = 27 && (row.Operands |> List.exists (viewData Set.empty >> Option.isSome))) |> List.sortBy _.Index
    do! require (dataReads.Length = readPlan.Reads.Length) "Borrowed view changed its complete source byte-read census."
    let! readCorrespondence = List.zip readPlan.Reads dataReads |> mapList (fun ((site, index), row) -> result {
        do! require ((row.MemoryType |> Option.exists (fun ty -> ty.IntegerBits = Some 8)) &&
                     row.Operands.Length = 1 && viewData Set.empty row.Operands.Head = Some index && dominates payload row)
                "Borrowed view changed its source byte index, width or descriptor instance."
        return row.Index, site
      })
    let readSites = Map.ofList readCorrespondence
    let tagSites = tagLoads |> List.sortBy _.Index |> List.mapi (fun ordinal row -> row.Index, ordinal) |> Map.ofList
    let payloadSites = payloadLoads |> List.sortBy _.Index |> List.mapi (fun ordinal row -> row.Index, ordinal) |> Map.ofList
    let blocks = fn.ControlFlow |> List.map (fun block -> block.Index, block.Successors) |> Map.ofList
    let rec reachable seen source target =
        source = target ||
        (not (Set.contains source seen) &&
         (blocks.TryFind source |> Option.defaultValue [] |> List.exists (fun next -> reachable (Set.add source seen) next target)))
    for invalidation in invalidations do
        let! retirement = instructions.TryFind invalidation |> need "Borrowed view lost its native invalidation frontier."
        do! require (retirement.Opcode = 45 && (loads @ dataReads |> List.forall (fun read ->
            if read.Block = retirement.Block then read.Index < retirement.Index
            else not (reachable Set.empty retirement.Block read.Block))))
                "Borrowed view native read exceeds its source owner invalidation frontier."
    let rec expression seen = function
        | EnvironmentLLVM.Integer(bits, number) -> Some(ReadConstant(bits, number))
        | EnvironmentLLVM.Extract(EnvironmentLLVM.Computed index, [3; 0]) when payloadSites.ContainsKey index -> Some(ReadExtent payloadSites[index])
        | EnvironmentLLVM.Computed index when readSites.ContainsKey index -> Some(ReadValue readSites[index])
        | EnvironmentLLVM.Computed index when tagSites.ContainsKey index -> Some(ReadTag tagSites[index])
        | EnvironmentLLVM.Computed index when not (Set.contains index seen) ->
            let seen = Set.add index seen
            match instructions.TryFind index with
            | Some row when List.contains row.Opcode [30; 31; 32] && row.Operands.Length = 1 ->
                expression seen row.Operands.Head |> Option.map (fun inner -> ReadConversion(row.Opcode, row.Bits, inner))
            | Some row when row.Opcode = 42 && row.Operands.Length = 2 ->
                match row.Comparison, expression seen row.Operands[0], expression seen row.Operands[1] with
                | Some predicate, Some left, Some right -> Some(ReadComparison(predicate, left, right))
                | _ -> None
            | Some row when row.Opcode = 44 && row.PhiIncoming.Length = 2 ->
                let rec reaches seen block target =
                    if block = row.Block || Set.contains block seen then false
                    elif block = target then true
                    else blocks.TryFind block |> Option.defaultValue [] |> List.exists (fun next -> reaches (Set.add block seen) next target)
                let choices = fn.ControlFlow |> List.choose (fun branch ->
                    match branch.Successors, instructions.TryFind branch.Terminator with
                    | [yes; no], Some { BranchCondition = Some condition } when dominators[row.Block].Contains branch.Index ->
                        let arm first second = row.PhiIncoming |> List.filter (fun incoming -> reaches Set.empty first incoming.Predecessor && not (reaches Set.empty second incoming.Predecessor))
                        match arm yes no, arm no yes, expression seen condition with
                        | [first], [second], Some condition ->
                            match expression seen first.Value, expression seen second.Value with
                            | Some first, Some second -> Some(ReadChoice(condition, first, second))
                            | _ -> None
                        | _ -> None
                    | _ -> None)
                match choices with [choice] -> Some choice | _ -> None
            | _ -> None
        | _ -> None
    let rec simplify = function
        | ReadChoice(condition, yes, no) ->
            match simplify condition, simplify yes, simplify no with
            | ReadConstant(1, number), yes, no -> if number = 0L then no else yes
            | condition, ReadConstant(1, yes), ReadConstant(1, 0L) when yes <> 0L -> condition
            | condition, yes, no -> ReadChoice(condition, yes, no)
        | ReadComparison(predicate, left, right) -> ReadComparison(predicate, simplify left, simplify right)
        | ReadConversion(opcode, bits, inner) -> ReadConversion(opcode, bits, simplify inner)
        | value -> value
    let hasGuard predicate effect =
        fn.Instructions |> List.exists (fun guard ->
            guard.Opcode = 45 && dominates guard effect &&
            (guard.Callee |> Option.exists (fun symbol -> Set.contains symbol guardSymbols && guard.CallTarget = Some(EnvironmentLLVM.Global symbol))) &&
            (match guard.Operands with [condition] -> expression Set.empty condition |> Option.map simplify |> Option.exists predicate | _ -> false))
    for loaded in payloadLoads do
        do! require (hasGuard (function ReadComparison(32, ReadTag _, ReadConstant(8, 1L)) -> true | _ -> false) loaded)
                "Borrowed view payload bypasses its exact Some presence guard."
    for read in dataReads do
        let index = viewData Set.empty read.Operands.Head |> Option.get
        do! require (hasGuard (function
            | ReadComparison(34, ReadExtent ordinal, ReadConstant(64, bound)) when bound = index ->
                let loaded = payloadLoads |> List.sortBy _.Index |> List.item ordinal
                let rec usesLoad seen = function
                    | EnvironmentLLVM.Extract(EnvironmentLLVM.Computed id, [1]) -> id = loaded.Index
                    | EnvironmentLLVM.Computed id when not (Set.contains id seen) ->
                        instructions.TryFind id |> Option.exists (fun row -> row.Opcode = 29 && row.Operands |> List.exists (usesLoad (Set.add id seen)))
                    | _ -> false
                usesLoad Set.empty read.Operands.Head
            | _ -> false) read)
                "Borrowed view byte read bypasses its exact extent guard."
    let rec uses operand = function
        | actual when actual = operand -> true
        | EnvironmentLLVM.Aggregate values | EnvironmentLLVM.Expression(_, values) -> List.exists (uses operand) values
        | EnvironmentLLVM.Insert(previous, value, _) -> uses operand previous || uses operand value
        | EnvironmentLLVM.Extract(previous, _) -> uses operand previous
        | _ -> false
    let rec observable seen index =
        if Set.contains index seen then false else
        let seen = Set.add index seen
        fn.Instructions |> List.exists (fun row ->
            let values = row.Operands @ Option.toList row.BranchCondition @ (row.PhiIncoming |> List.map _.Value)
            List.exists (uses (EnvironmentLLVM.Computed index)) values &&
            (List.contains row.Opcode [1; 2; 28; 45] || observable seen row.Index))
    for consumer in readPlan.Consumers do
        let matching = fn.Instructions |> List.filter (fun row ->
            row.Opcode = 42 && row.Comparison = Some 32 &&
            List.tryItem 1 row.Operands = Some(EnvironmentLLVM.Integer(consumer.Bits, consumer.Constant))) |> List.sortBy _.Index
        do! require (matching.Length = consumer.Count && consumer.Ordinal >= 0 && consumer.Ordinal < matching.Length)
                "Borrowed view changed its complete source comparison-consumer census."
        let row = matching[consumer.Ordinal]
        do! require (expression Set.empty row.Operands.Head |> Option.map simplify = Some(simplify consumer.Expression) && observable Set.empty row.Index)
                "Borrowed view byte read is disconnected from its exact live source consumer."
    do! require (not readPlan.Consumers.IsEmpty) "Borrowed view has no source consumer correspondence."
    let rec carriesData seen operand =
        if operand = pointer then true else
        match operand with
        | EnvironmentLLVM.Computed index when payloadLoads |> List.exists (fun row -> row.Index = index) -> true
        | EnvironmentLLVM.Extract(EnvironmentLLVM.Computed index, fields) when payloadLoads |> List.exists (fun row -> row.Index = index) -> fields = [0] || fields = [1]
        | EnvironmentLLVM.Aggregate values | EnvironmentLLVM.Expression(_, values) -> List.exists (carriesData seen) values
        | EnvironmentLLVM.Insert(previous, value, _) -> carriesData seen previous || carriesData seen value
        | EnvironmentLLVM.Extract(previous, _) -> carriesData seen previous
        | EnvironmentLLVM.Computed index when not (Set.contains index seen) ->
            match instructions.TryFind index with
            | Some row when List.contains row.Opcode [29; 39; 40; 41; 44; 46] -> List.exists (carriesData (Set.add index seen)) row.Operands
            | _ -> false
        | _ -> false
    do! require (fn.Instructions |> List.forall (fun row ->
        let operands = row.Operands @ Option.toList row.CallTarget @ Option.toList row.BranchCondition @ (row.PhiIncoming |> List.map _.Value)
        if not (operands |> List.exists (carriesData Set.empty)) then true else
        match row.Opcode with
        | 28 -> row.Index = payload.Index
        | 27 -> readSites.ContainsKey row.Index
        | 29 -> viewData Set.empty (EnvironmentLLVM.Computed row.Index) |> Option.exists (fun index -> readPlan.Reads |> List.exists (snd >> (=) index))
        | 42 -> row.Index = comparison.Index
        | 53 | 54 -> true
        | _ -> false)) "Borrowed view data pointer has an unaccounted write, scaled address or escape."
    return readCorrespondence |> List.map (fun (native, source) -> source, native)
}

let internal boundaryNativeOperands (imported: BoundaryImport) operands = result {
    let! slots = BoundaryAbi.nativeSlots imported
    do! require (List.length operands = slots.Length) "Boundary buffer lowered call arity differs from its imported signature."
    for slot, operand in List.zip slots operands do
        match slot with
        | Choice1Of2 _ -> ()
        | Choice2Of2(_, value, abi) ->
            let! expected =
                match abi with
                | BoundaryFixedType.EntryPointer 64 ->
                    Ok(if value = 0 then EnvironmentLLVM.NullPointer else EnvironmentLLVM.Address(int64 value))
                | BoundaryFixedType.Integer(bits, signed) when bits > 0 && bits <= 64 ->
                    let number = bigint value
                    let minimum = if signed then -(1I <<< (bits - 1)) else 0I
                    let maximum = (1I <<< (if signed then bits - 1 else bits)) - 1I
                    if number < minimum || number > maximum then Error "Boundary buffer fixed integer exceeds its declared width."
                    else
                        let bitsValue = if number >= (1I <<< (bits - 1)) then number - (1I <<< bits) else number
                        Ok(EnvironmentLLVM.Integer(bits, int64 bitsValue))
                | _ -> Error "Boundary buffer fixed sentinel has no admitted native ABI width."
            do! require (operand = expected) "Boundary buffer changed its exact fixed native sentinel operand."
    return List.zip slots operands |> List.choose (function Choice1Of2 _, operand -> Some operand | Choice2Of2 _, _ -> None)
}

let verifyBoundaryBufferBitcode (path: string) (plan: BoundaryBufferPlan) : Result<BoundaryBufferEvidence, string> =
    result {
        let! image = EnvironmentLLVM.observe path
        let bigEndian =
            image.DataLayout.Split('-') |> Array.exists (fun part -> part = "E")
        let expectedByteOrderCode = if bigEndian then 2L else 1L
        for byteOrder in plan.PlacementByteOrders do
            do! require (BAREWire.Platform.SharedBufferPlacement.byteOrderCode byteOrder = expectedByteOrderCode)
                    "Shared-buffer placement byte order differs from the artifact data layout endianness."
        let pointer (ty: EnvironmentLLVM.MemoryType) = ty.Kind = 12
        let integer bits (ty: EnvironmentLLVM.MemoryType) = ty.Kind = 8 && ty.IntegerBits = Some bits
        let expectedParamType (_, scalar) (actual: EnvironmentLLVM.MemoryType) =
            match scalar with
            | BoundaryScalar.ReadOnlyBytes _
            | BoundaryScalar.WritableBytes _
            | BoundaryScalar.ResourceHandle _
            | BoundaryScalar.Entry _ -> pointer actual
            | BoundaryScalar.Integer(bits, _) -> integer bits actual
            | BoundaryScalar.Boolean -> integer 1 actual
            | BoundaryScalar.BorrowedBytes _ -> false
        let expectedResultType (planned: PlannedBoundaryBufferCall) (actual: EnvironmentLLVM.MemoryType) =
            match planned.SharedBuffer with
            | Some shared when shared.Evidence.Role = "acquisition" -> pointer actual
            | _ ->
                match planned.Import.Result with
                | None -> actual.Kind = 0
                | Some(BoundaryScalar.BorrowedBytes _ | BoundaryScalar.ResourceHandle _ | BoundaryScalar.Entry _) -> pointer actual
                | Some(BoundaryScalar.Integer(bits, _)) -> integer bits actual
                | Some BoundaryScalar.Boolean -> integer 1 actual
                | Some(BoundaryScalar.ReadOnlyBytes _ | BoundaryScalar.WritableBytes _) -> false

        let callsByGroup =
            plan.Calls
            |> List.groupBy (fun call -> call.Caller, call.Import.Symbol)

        let! resolvedPairs =
            callsByGroup
            |> collectList (fun ((caller, symbol), expectedGroup) ->
                result {
                    let! fn =
                        image.Functions
                        |> List.filter (fun row -> row.Symbol = caller)
                        |> only "Boundary buffer lowered caller function is absent."
                    let instructions = fn.Instructions |> List.map (fun row -> row.Index, row) |> Map.ofList
                    let actualCalls =
                        fn.Instructions
                        |> List.filter (fun row ->
                            row.Opcode = 45
                            && row.Callee = Some symbol
                            && row.CallTarget = Some(EnvironmentLLVM.Global symbol))
                        |> List.sortBy _.Index
                    let sortedExpected = expectedGroup |> List.sortBy _.Position
                    do! require (actualCalls.Length = sortedExpected.Length)
                            "Boundary buffer lowered receiving call count differs from its typed inventory."
                    return!
                        List.zip sortedExpected actualCalls
                        |> mapList (fun (planned, callRow) ->
                            result {
                                let! slots = BoundaryAbi.nativeSlots planned.Import
                                do! require (callRow.Operands.Length = slots.Length)
                                        "Boundary buffer lowered call arity differs from its imported signature."
                                let nativeType slot actual =
                                    match slot with
                                    | Choice1Of2(_, parameter) -> expectedParamType parameter actual
                                    | Choice2Of2(_, _, BoundaryFixedType.EntryPointer _) -> pointer actual
                                    | Choice2Of2(_, _, BoundaryFixedType.Integer(bits, _)) -> integer bits actual
                                match callRow.CallSignature with
                                | Some sigRow when
                                    sigRow.CallingConvention = 0u
                                    && not sigRow.Variadic
                                    && sigRow.Parameters.Length = slots.Length
                                    && List.forall2 nativeType slots sigRow.Parameters
                                    && expectedResultType planned sigRow.Result -> ()
                                | _ -> return! Error "Environment artifact correspondence: Boundary buffer lowered call changed its CDecl signature."

                                let! sourceOperands = boundaryNativeOperands planned.Import callRow.Operands
                                let callRow = { callRow with Operands = sourceOperands }

                                let! absenceEvidenceList =
                                    planned.BufferAbsences
                                    |> collectList (function
                                        | PlannedDirectAbsence(ordinal, caseOrdinal, claimId) ->
                                            result {
                                                let op = callRow.Operands[ordinal]
                                                if caseOrdinal = 0 then
                                                    do! require (op = EnvironmentLLVM.NullPointer)
                                                            "Boundary buffer absent direct operand is not a constant null pointer."
                                                    return [ { Parameter = ordinal; CaseOrdinal = 0; Claim = claimId; IsNull = true } ]
                                                else
                                                    do! require (op <> EnvironmentLLVM.NullPointer)
                                                            "Boundary buffer present direct operand is a constant null pointer."
                                                    return [ { Parameter = ordinal; CaseOrdinal = 1; Claim = claimId; IsNull = false } ]
                                            }
                                        | PlannedConditionalAbsence(ordinal, _, presentClaimId, absentClaimId) ->
                                            match callRow.Operands[ordinal] with
                                            | EnvironmentLLVM.Computed selectIdx ->
                                                match instructions.TryFind selectIdx with
                                                | Some { Opcode = 46; Operands = [_; presentOp; absentOp] } ->
                                                    result {
                                                        do! require (absentOp = EnvironmentLLVM.NullPointer && presentOp <> EnvironmentLLVM.NullPointer)
                                                                "Boundary buffer conditional select operands disagree with present/absent null correspondence."
                                                        return
                                                            [ { Parameter = ordinal; CaseOrdinal = 1; Claim = presentClaimId; IsNull = false }
                                                              { Parameter = ordinal; CaseOrdinal = 0; Claim = absentClaimId; IsNull = true } ]
                                                    }
                                                | _ -> Error "Environment artifact correspondence: Boundary buffer conditional operand is not an llvm.select instruction."
                                            | _ -> Error "Environment artifact correspondence: Boundary buffer conditional operand is not a computed select value.")
                                let absenceEvidence = List.toArray absenceEvidenceList

                                let conditionalOrdinals =
                                    planned.BufferAbsences
                                    |> List.choose (function PlannedConditionalAbsence(ord, _, _, _) -> Some ord | _ -> None)
                                    |> Set.ofList

                                for ordinal, _, _ in planned.ReadOnlyBuffers do
                                    if not (conditionalOrdinals.Contains ordinal) then
                                        do! require (callRow.Operands[ordinal] <> EnvironmentLLVM.NullPointer)
                                                "Boundary read-only buffer operand lowered to a constant null pointer."

                                let isByteOp (row: EnvironmentLLVM.Instruction) =
                                    row.Bits = 8
                                    || (row.MemoryType |> Option.exists (fun ty -> ty.Kind = 8 && ty.IntegerBits = Some 8))

                                for capacity in planned.StagedCapacities do
                                    let hasStagedAlloca =
                                        fn.Instructions
                                        |> List.exists (fun row ->
                                            row.Opcode = 26
                                            && row.Index < callRow.Index
                                            && (row.Operands = [ EnvironmentLLVM.Integer(64, int64 capacity) ]
                                                || (row.MemoryType |> Option.exists (fun ty -> ty.Spelling.Contains(sprintf "[%d x i8]" capacity)))))
                                    let hasTrailingNulStore =
                                        fn.Instructions
                                        |> List.exists (fun row ->
                                            row.Opcode = 28
                                            && row.Index < callRow.Index
                                            && isByteOp row
                                            && (row.Operands |> List.tryHead = Some(EnvironmentLLVM.Integer(8, 0L))))
                                    do! require (hasStagedAlloca && hasTrailingNulStore)
                                            "Boundary call-scoped NUL-staged buffer lacks its lowered capacity allocation or trailing NUL store."

                                if planned.HasNulTerminatedBorrowedView then
                                    let hasNullGuard =
                                        fn.Instructions
                                        |> List.exists (fun row ->
                                            row.Opcode = 42
                                            && row.Index > callRow.Index
                                            && List.contains (EnvironmentLLVM.Computed callRow.Index) row.Operands
                                            && List.contains EnvironmentLLVM.NullPointer row.Operands)
                                    let hasByteLoad =
                                        fn.Instructions
                                        |> List.exists (fun row ->
                                            row.Opcode = 27
                                            && row.Index > callRow.Index
                                            && isByteOp row)
                                    do! require (hasNullGuard && hasByteLoad)
                                            "Boundary borrowed result view lacks its lowered null guard or NUL-terminated byte scan load."

                                match planned.SharedBuffer with
                                | None -> ()
                                | Some shared ->
                                    // The placement's layout byte order must be the artifact's
                                    // data layout endianness (LLVM: `E` big -> 2L, otherwise little -> 1L).
                                    do! require (BAREWire.Platform.SharedBufferPlacement.byteOrderCode shared.Evidence.ByteOrder = expectedByteOrderCode)
                                            "Shared-buffer placement byte order differs from the artifact data layout endianness."
                                    for ordinal in shared.RegionOrdinals do
                                        do! require (List.tryItem ordinal callRow.Operands |> Option.exists ((<>) EnvironmentLLVM.NullPointer))
                                                "Shared-buffer region operand lowered to a constant null pointer."

                                let evidence =
                                    { Site = NodeId.value planned.Site
                                      Function = planned.Caller
                                      Symbol = planned.Import.Symbol
                                      NativeCall = callRow.Index
                                      ReadOnlyBuffers = List.toArray planned.ReadOnlyBuffers
                                      BorrowedResultView = planned.BorrowedResultView
                                      CompanionExtentCall = planned.CompanionExtent |> Option.map (fun companion -> NodeId.value companion.Call)
                                      CompanionReads = [||]
                                      BufferAbsences = absenceEvidence
                                      SharedBuffer = planned.SharedBuffer |> Option.map _.Evidence }
                                return evidence, planned.SharedBuffer |> Option.map (fun shared -> shared, callRow, fn, instructions)
                            })
                })

        let companionReads = System.Collections.Generic.Dictionary<int, (int * int) array>()
        for planned in plan.Calls do
            match planned.CompanionExtent with
            | None -> ()
            | Some companion ->
                do! require (image.TargetTriple = "x86_64-unknown-linux-gnu")
                        "Borrowed view guard termination requires the selected Linux x86-64 artifact profile."
                let! viewEvidence = resolvedPairs |> List.map fst |> List.filter (fun row -> row.Site = NodeId.value planned.Site) |> only "Borrowed result lost its observed native call."
                let! extentEvidence = resolvedPairs |> List.map fst |> List.filter (fun row -> row.Site = NodeId.value companion.Call) |> only "Borrowed result lost its observed companion call."
                do! require (viewEvidence.Function = extentEvidence.Function)
                        "Borrowed result and companion extent span native activations."
                let! fn = image.Functions |> List.filter (fun row -> row.Symbol = viewEvidence.Function) |> only "Borrowed result caller is absent."
                let! invalidations = companion.Invalidations |> mapList (fun site ->
                    resolvedPairs |> List.map fst |> List.filter (fun row -> row.Site = NodeId.value site && row.Function = viewEvidence.Function)
                    |> only "Borrowed result lost its exact native invalidation call." |> Result.map _.NativeCall)
                let guards = image.Functions |> List.filter isNonReturningFalseGuard |> List.map _.Symbol |> Set.ofList
                let! reads = verifyCompanionView fn guards viewEvidence.NativeCall extentEvidence.NativeCall companion.Arguments companion.PayloadOffset companion.ContainerBytes companion.Alignment companion.Reads invalidations
                companionReads[viewEvidence.Site] <- List.toArray reads

        let sharedResolvedGroups =
            resolvedPairs
            |> List.choose snd
            |> List.groupBy (fun (shared, _, _, _) -> shared.Evidence.ViewUse)

        for _, viewCalls in sharedResolvedGroups do
            let! acqShared, acqCallRow, acqFn, acqInstructions =
                viewCalls
                |> List.filter (fun (shared, _, _, _) -> shared.Evidence.Role = "acquisition")
                |> only "Shared-buffer view use lacks its unique lowered acquisition call."
            do! require (viewCalls |> List.forall (fun (_, _, fn, _) -> fn.Symbol = acqFn.Symbol))
                    "Shared-buffer region calls span multiple lowered functions."
            let releaseCalls =
                viewCalls
                |> List.choose (fun (shared, callRow, _, _) ->
                    if shared.Evidence.Role = "release" then Some callRow else None)
            let expectedReleaseCount = if acqShared.ExpectsRelease then 1 else 0
            do! require (releaseCalls.Length = expectedReleaseCount)
                    "Shared-buffer view use lowered release call count differs from its RegionReleaseCall account."
            let! _, _, dominators = observedDominators acqFn
            let blockMap = acqFn.ControlFlow |> List.map (fun b -> b.Index, b) |> Map.ofList
            let dominates (before: EnvironmentLLVM.Instruction) (after: EnvironmentLLVM.Instruction) =
                match dominators.TryFind after.Block with
                | Some domSet ->
                    domSet.Contains before.Block
                    && (before.Block <> after.Block || before.Index < after.Index)
                | None -> false
            let reachableFromSuccessors (startBlock: int) =
                let initial =
                    blockMap.TryFind startBlock
                    |> Option.map (fun b -> b.Successors)
                    |> Option.defaultValue []
                let rec bfs (visited: Set<int>) (queue: int list) =
                    match queue with
                    | [] -> visited
                    | blk :: rest when Set.contains blk visited -> bfs visited rest
                    | blk :: rest ->
                        let succs =
                            blockMap.TryFind blk
                            |> Option.map (fun b -> b.Successors)
                            |> Option.defaultValue []
                        bfs (Set.add blk visited) (rest @ succs)
                bfs Set.empty initial
            let precedesWithNoPostReleaseReachability (useRow: EnvironmentLLVM.Instruction) (relRow: EnvironmentLLVM.Instruction) =
                let postReleaseBlocks = reachableFromSuccessors relRow.Block
                not (postReleaseBlocks.Contains useRow.Block)
                && (useRow.Block <> relRow.Block || useRow.Index < relRow.Index)
            let matchesAcquisitionDescriptor (op: EnvironmentLLVM.Operand) =
                match op with
                | EnvironmentLLVM.Computed idx when idx = acqCallRow.Index -> true
                | EnvironmentLLVM.Extract(desc, [ 1 ]) ->
                    EnvironmentLLVM.field [ 0 ] desc = Some(EnvironmentLLVM.Computed acqCallRow.Index)
                    && EnvironmentLLVM.field [ 1 ] desc = Some(EnvironmentLLVM.Computed acqCallRow.Index)
                    && EnvironmentLLVM.field [ 2 ] desc = Some(EnvironmentLLVM.Integer(64, 0L))
                    && EnvironmentLLVM.field [ 3; 0 ] desc = Some(EnvironmentLLVM.Integer(64, int64 acqShared.Evidence.Size))
                    && EnvironmentLLVM.field [ 4; 0 ] desc = Some(EnvironmentLLVM.Integer(64, 1L))
                | _ -> false
            for consumerShared, consumerCallRow, _, _ in viewCalls do
                if consumerShared.Evidence.Role <> "acquisition" then
                    let beforeRelease =
                        if consumerShared.Evidence.Role = "release" then true
                        else releaseCalls |> List.forall (precedesWithNoPostReleaseReachability consumerCallRow)
                    do! require (dominates acqCallRow consumerCallRow && beforeRelease)
                            "Shared-buffer region call order in bitcode violates acquisition-before-use-before-release bracketing."
                    for ordinal in consumerShared.RegionOrdinals do
                        do! require (List.tryItem ordinal consumerCallRow.Operands |> Option.exists matchesAcquisitionDescriptor)
                                "Shared-buffer consumer call operand does not extract the aligned pointer of its acquisition descriptor."
            let accessBits (row: EnvironmentLLVM.Instruction) =
                match row.MemoryType with
                | Some { Kind = 8; IntegerBits = Some bits } when bits > 0 && bits % 8 = 0 && row.Bits = bits -> Some bits
                | Some { Kind = 2; Spelling = "float" } when row.Bits = 32 -> Some 32
                | Some { Kind = 3; Spelling = "double" } when row.Bits = 64 -> Some 64
                | _ -> None
            let rec classifyRegionPointer (visited: Set<int>) (op: EnvironmentLLVM.Operand) : RegionPointerDerivation =
                let resolved = EnvironmentLLVM.field [] op |> Option.defaultValue op
                if matchesAcquisitionDescriptor op || matchesAcquisitionDescriptor resolved then
                    RegionOffset 0L
                else
                    match resolved with
                    | EnvironmentLLVM.Computed idx when Set.contains idx visited ->
                        NotFromRegion
                    | EnvironmentLLVM.Computed idx ->
                        let visited' = Set.add idx visited
                        match acqInstructions.TryFind idx with
                        | Some gep when gep.Opcode = 29 ->
                            match gep.Operands with
                            | baseOp :: indices ->
                                match classifyRegionPointer visited' baseOp with
                                | NotFromRegion -> NotFromRegion
                                | InvalidRegionDerivation -> InvalidRegionDerivation
                                | RegionOffset baseOff ->
                                    let offsets =
                                        indices |> List.choose (function EnvironmentLLVM.Integer(_, value) -> Some value | _ -> None)
                                    let isByteGep =
                                        gep.AddressSpace = Some 0u
                                        && (gep.MemoryType |> Option.exists (integer 8))
                                    let validGepStep =
                                        offsets.Length = indices.Length
                                        && (match offsets with
                                            | [ _ ] when isByteGep -> true
                                            | _ -> List.forall ((=) 0L) offsets)
                                    if validGepStep then
                                        RegionOffset(baseOff + List.sum offsets)
                                    else
                                        InvalidRegionDerivation
                            | [] -> NotFromRegion
                        | Some loadRow when loadRow.Opcode = 27 ->
                            match loadRow.Operands with
                            | [ ptrOp ] ->
                                match classifyRegionPointer visited' ptrOp with
                                | InvalidRegionDerivation -> InvalidRegionDerivation
                                | RegionOffset _ when accessBits loadRow |> Option.isNone -> InvalidRegionDerivation
                                | RegionOffset _ | NotFromRegion -> NotFromRegion
                            | _ -> NotFromRegion
                        | Some otherRow when idx <> acqCallRow.Index ->
                            let touchesRegion childOp =
                                match classifyRegionPointer visited' childOp with
                                | RegionOffset _ | InvalidRegionDerivation -> true
                                | NotFromRegion -> false
                            if List.exists touchesRegion otherRow.Operands
                               || (otherRow.PhiIncoming |> List.exists (fun inc -> touchesRegion inc.Value)) then
                                InvalidRegionDerivation
                            else
                                NotFromRegion
                        | _ -> NotFromRegion
                    | EnvironmentLLVM.Extract(agg, _) ->
                        match classifyRegionPointer visited agg with
                        | RegionOffset _ | InvalidRegionDerivation -> InvalidRegionDerivation
                        | NotFromRegion -> NotFromRegion
                    | _ -> NotFromRegion
            let consumerCallIndices =
                viewCalls
                |> List.choose (fun (shared, row, _, _) ->
                    if shared.Evidence.Role <> "acquisition" then Some(row.Index, Set.ofList shared.RegionOrdinals)
                    else None)
                |> Map.ofList
            let hasInvalidRegionUse =
                acqFn.Instructions
                |> List.exists (fun row ->
                    if row.Index = acqCallRow.Index || row.Opcode = 53 || row.Opcode = 54 then false
                    elif row.Opcode = 29 then
                        classifyRegionPointer Set.empty (EnvironmentLLVM.Computed row.Index) = InvalidRegionDerivation
                    elif row.Opcode = 27 then
                        match row.Operands with
                        | [ ptrOp ] ->
                            match classifyRegionPointer Set.empty ptrOp with
                            | NotFromRegion -> false
                            | InvalidRegionDerivation -> true
                            | RegionOffset _ -> accessBits row |> Option.isNone
                        | _ -> true
                    elif row.Opcode = 28 then
                        match row.Operands with
                        | [ valOp; ptrOp ] ->
                            classifyRegionPointer Set.empty valOp <> NotFromRegion
                            || (match classifyRegionPointer Set.empty ptrOp with
                                | NotFromRegion -> false
                                | InvalidRegionDerivation -> true
                                | RegionOffset _ -> accessBits row |> Option.isNone)
                        | _ -> true
                    else
                        match consumerCallIndices.TryFind row.Index with
                        | Some allowedOrdinals ->
                            row.Operands
                            |> List.mapi (fun ord op -> ord, op)
                            |> List.exists (fun (ord, op) ->
                                not (allowedOrdinals.Contains ord)
                                && classifyRegionPointer Set.empty op <> NotFromRegion)
                        | None ->
                            (row.Operands |> List.exists (fun op -> classifyRegionPointer Set.empty op <> NotFromRegion))
                            || (row.PhiIncoming |> List.exists (fun inc -> classifyRegionPointer Set.empty inc.Value <> NotFromRegion)))
            do! require (not hasInvalidRegionUse)
                    "Shared-buffer lowered projection pointer derivation or instruction use is not a byte-addressed region field access."
            let projectionLoads =
                acqFn.Instructions
                |> List.choose (fun row ->
                    if row.Opcode = 27 then
                        match row.Operands, accessBits row with
                        | [ ptrOp ], Some bits ->
                            match classifyRegionPointer Set.empty ptrOp with
                            | RegionOffset off -> Some(row, off, bits)
                            | _ -> None
                        | _ -> None
                    else None)
            let projectionStores =
                acqFn.Instructions
                |> List.choose (fun row ->
                    if row.Opcode = 28 then
                        match row.Operands, accessBits row with
                        | [ _; ptrOp ], Some bits ->
                            match classifyRegionPointer Set.empty ptrOp with
                            | RegionOffset off -> Some(row, off, bits)
                            | _ -> None
                        | _ -> None
                    else None)
            let validProjectionAccess (row: EnvironmentLLVM.Instruction, byteOffset: int64, bits: int) =
                dominates acqCallRow row
                && (releaseCalls |> List.forall (precedesWithNoPostReleaseReachability row))
                && byteOffset >= 0L
                && byteOffset + int64 (bits / 8) <= int64 acqShared.Evidence.Size
            let observedReads = projectionLoads |> List.map (fun (_, off, bits) -> int off, bits) |> List.sort
            let observedWrites = projectionStores |> List.map (fun (_, off, bits) -> int off, bits) |> List.sort
            do! require
                    (observedReads = List.sort acqShared.ReadProjections
                     && observedWrites = List.sort acqShared.WriteProjections
                     && List.forall validProjectionAccess projectionLoads
                     && List.forall validProjectionAccess projectionStores)
                    "Shared-buffer lowered projection load or store count, ordering, width or field byte offset differs from its settled StructDescriptor account."

        let resolvedCalls =
            resolvedPairs |> List.map (fun (call, _) ->
                match companionReads.TryGetValue call.Site with
                | true, reads -> { call with CompanionReads = reads }
                | _ -> call) |> List.sortBy _.Site |> List.toArray

        return
            { BitcodeSha256 = image.Sha256
              DataLayout = image.DataLayout
              Calls = resolvedCalls }
    }
    |> Result.mapError (fun reason -> "Boundary buffer lowered correspondence: " + reason)
