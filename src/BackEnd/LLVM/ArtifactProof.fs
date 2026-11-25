/// The artifact clerk checks the current linked image against admitted source
/// claims. It does not author source semantics or infer a missing memory plan.
module BackEnd.LLVM.ArtifactProof

open System
open System.Diagnostics
open System.Globalization
open System.IO
open System.Security.Cryptography
open System.Text
open System.Threading
open System.Threading.Tasks
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline
open Core.Types.WitnessArtifacts

module Catalog = Core.WitnessArtifacts
module Names = Alex.Traversal.Values
module J = Core.JsonEncoding

type RealizationError = string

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
    member this.Using(resource: 'T when 'T :> IDisposable, body: 'T -> Result<'U, 'E>) =
        this.TryFinally((fun () -> body resource), (fun () -> if not (isNull (box resource)) then resource.Dispose()))
    member _.While(guard: unit -> bool, body: unit -> Result<unit, 'E>) =
        let mutable state = Ok ()
        while Result.isOk state && guard () do
            state <- body ()
        state
    member this.For(sequence: seq<'T>, body: 'T -> Result<unit, 'E>) =
        this.Using(sequence.GetEnumerator(), fun enumerator ->
            this.While((fun () -> enumerator.MoveNext()), (fun () -> body enumerator.Current)))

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

let private collectList (f: 'T -> Result<'U list, 'E>) (items: 'T list) : Result<'U list, 'E> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc |> List.concat)
        | head :: tail ->
            match f head with
            | Ok values -> loop (values :: acc) tail
            | Error err -> Error err
    loop [] items

let private foldList (f: 'State -> 'T -> Result<'State, 'E>) (initial: 'State) (items: 'T list) : Result<'State, 'E> =
    let rec loop state = function
        | [] -> Ok state
        | head :: tail ->
            match f state head with
            | Ok next -> loop next tail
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

let private require condition message : Result<unit, RealizationError> = if condition then Ok () else Error message
let private need (res: Result<'T, RealizationError>) : Result<'T, RealizationError> = res
let private only message : 'T list -> Result<'T, RealizationError> = function [value] -> Ok value | _ -> Error message
let private needOption message : 'T option -> Result<'T, RealizationError> = function Some value -> Ok value | None -> Error message
let private ioOp (f: unit -> 'T) : Result<'T, RealizationError> =
    try Ok (f ())
    with :? IOException | :? UnauthorizedAccessException | :? ArgumentException | :? NotSupportedException as ex -> Error ex.Message
let private sha (bytes: byte array) = SHA256.HashData bytes |> Convert.ToHexString
let private fileHash path = ioOp (fun () -> use stream = File.OpenRead path in SHA256.HashData stream |> Convert.ToHexString)
let private textHash (text: string) = Encoding.UTF8.GetBytes text |> sha
let private number (value: bigint) = value.ToString(CultureInfo.InvariantCulture)

/// Only a complete current catalog and both actual dispatch receipts can
/// construct this plan. Detached ELF facts cannot authorize native publication.
type WriteOrigin = { Site: NodeId; Origin: NodeId; Entry: int; Count: bigint; Extent: bigint; Anchor: string }
type private Claim =
    | Storage of int | View of int | Sentinel of int | Layout
    | UncountedTermination of int * int * bool
    | Borrow of WriteOrigin list
    | Environment of ObligationInfo
    | CallableCell of ObligationInfo
    | ProgramScalar of ObligationInfo
    | Snapshot of ObligationInfo

type Plan = private {
    Input: BackEndInput
    Source: SourceProofReceipt
    Mlir: MlirProofReceipt
    Pool: StaticStringPool option
    Claims: (ObligationInfo * Claim) list
    SolverClaims: ObligationInfo list
    /// Every literal whose storage row states no materialization: the omission
    /// relations the row states and the literal proofs that name the literal.
    Unmaterialized: (NodeId * OrdinaryOmission list * ObligationInfo list) list
    Writes: WriteOrigin list
    Environment: EnvironmentArtifacts.Plan option
    StackEnvironments: EnvironmentArtifacts.StackEnvironmentPlan option
    Async: EnvironmentArtifacts.AsyncPlan option
    Snapshot: EnvironmentArtifacts.SnapshotPlan option
    NativeEntry: EnvironmentArtifacts.NativeEntryPlan option
    ClosedCallbacks: EnvironmentArtifacts.ClosedCallbackPlan list
    OptionalAbsences: EnvironmentArtifacts.OptionalAbsencePlan list
    Resources: EnvironmentArtifacts.ResourcePlan list
    WritableBuffer: EnvironmentArtifacts.WritableBufferPlan option
    BoundaryBuffers: EnvironmentArtifacts.BoundaryBufferPlan option
    CheckedText: EnvironmentArtifacts.CheckedTextPlan option
    Arrays: ArrayStorageArtifacts.Plan
    Regions: EnvironmentArtifacts.RegionPlan option
    Locals: LocalScalarArtifacts.Cell list
}

let private checkedTextSource (plan:Plan) : Result<EnvironmentArtifacts.SnapshotSourceObject option, RealizationError> =
    match plan.CheckedText with
    | None -> Ok None
    | Some profile ->
        match EnvironmentArtifacts.checkedTextSources profile with
        | [] -> Ok None
        | [source] -> Ok (Some source)
        | _ -> Error "Checked-text ELF source accounting requires its exact immutable source-object inventory"

let private sourceExtentRole (plan:Plan) =
    if plan.CheckedText.IsSome then "source_checked_text_input"
    elif plan.Snapshot.IsSome then "source_snapshot_input"
    else "source_pool"

let private sameKeys (left: Map<_,_>) (right: Map<_,_>) = Set.ofSeq left.Keys = Set.ofSeq right.Keys

let private describeMemRefOp = function
    | MemRefOp.Load(r, m, _, _, _) -> sprintf "Load (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString m)
    | MemRefOp.Store(v, m, _, _, _) -> sprintf "Store (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString v) (Alex.Dialects.Core.Serialize.ssaToString m)
    | MemRefOp.LoadAligned(r, m, _, _, _, a) -> sprintf "LoadAligned (%s, %s, %d)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString m) a
    | MemRefOp.StoreAligned(v, m, _, _, _, a) -> sprintf "StoreAligned (%s, %s, %d)" (Alex.Dialects.Core.Serialize.ssaToString v) (Alex.Dialects.Core.Serialize.ssaToString m) a
    | MemRefOp.Copy(s, d, _, _) -> sprintf "Copy (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString s) (Alex.Dialects.Core.Serialize.ssaToString d)
    | MemRefOp.Alloca(r, _, _) -> sprintf "Alloca (%s)" (Alex.Dialects.Core.Serialize.ssaToString r)
    | MemRefOp.AllocaDynamic(r, c, _, a) -> sprintf "AllocaDynamic (%s, %s, %d)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString c) a
    | MemRefOp.Alloc(r, s, _, _) -> sprintf "Alloc (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString s)
    | MemRefOp.Dealloc(m, _) -> sprintf "Dealloc (%s)" (Alex.Dialects.Core.Serialize.ssaToString m)
    | MemRefOp.AllocStatic(r, _, _) -> sprintf "AllocStatic (%s)" (Alex.Dialects.Core.Serialize.ssaToString r)
    | MemRefOp.SubView(r, s, _, _) -> sprintf "SubView (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString s)
    | MemRefOp.SubViewSlice(r, s, _, _, _, _) -> sprintf "SubViewSlice (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString s)
    | MemRefOp.ExtractBasePtr(r, m, _) -> sprintf "ExtractBasePtr (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString m)
    | MemRefOp.ExtractStridedMetadata(b, _, _, _, s, _, _) -> sprintf "ExtractStridedMetadata (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString b) (Alex.Dialects.Core.Serialize.ssaToString s)
    | MemRefOp.GetGlobal(r, name, _) -> sprintf "GetGlobal (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString r) name
    | MemRefOp.Dim(r, m, _, _) -> sprintf "Dim (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString m)
    | MemRefOp.Cast(r, s, _, _) -> sprintf "Cast (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString s)
    | MemRefOp.ReinterpretCast(r, s, o, sz, _, _) -> sprintf "ReinterpretCast (%s, %s, %d, %d)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString s) o sz
    | MemRefOp.ReinterpretCastDynamic(r, s, o, _, _, _) -> sprintf "ReinterpretCastDynamic (%s, %s, %d)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString s) o
    | MemRefOp.View(r, s, _, _, _) -> sprintf "View (%s, %s)" (Alex.Dialects.Core.Serialize.ssaToString r) (Alex.Dialects.Core.Serialize.ssaToString s)

let private describeObligationBody = function
    | ObligationBody.Pending reasons -> sprintf "Pending [%s]" (String.concat "; " reasons)
    | ObligationBody.StorageReservation(length, size) -> sprintf "StorageReservation (%d, %d)" length size
    | ObligationBody.ViewContainment(view, length, size) -> sprintf "ViewContainment (%d, %d, %d)" view length size
    | ObligationBody.NulSentinel last -> sprintf "NulSentinel %d" last
    | ObligationBody.MaterializedNulSentinel (entry, offset, observedEntry, observedOffset, observed) ->
        sprintf "MaterializedNulSentinel (claimed %d:%d, observed %d:%d, #x%02x)" entry offset observedEntry observedOffset observed
    | ObligationBody.OmittedNulSentinel -> "OmittedNulSentinel"
    | ObligationBody.StaticStorageLayout _ -> "StaticStorageLayout"
    | ObligationBody.StringBorrowBound _ -> "StringBorrowBound"
    | ObligationBody.ProgramInitializationOrder _ -> "ProgramInitializationOrder"
    | ObligationBody.EnvironmentStorageReservation _ -> "EnvironmentStorageReservation"
    | ObligationBody.ContinuationLayout _ -> "ContinuationLayout"
    | ObligationBody.ConsecutiveLayout _ -> "ConsecutiveLayout"
    | ObligationBody.ConcatCopyBound _ -> "ConcatCopyBound"
    | ObligationBody.CapacityPositive _ -> "CapacityPositive"
    | ObligationBody.CapacityFits _ -> "CapacityFits"
    | ObligationBody.InputBufferBound _ -> "InputBufferBound"
    | ObligationBody.InputCopyBound _ -> "InputCopyBound"
    | ObligationBody.MappedElementSpan _ -> "MappedElementSpan"
    | ObligationBody.SpatialKernelPartition _ -> "SpatialKernelPartition"
    | ObligationBody.FiniteLoopTrip _ -> "FiniteLoopTrip"
    | ObligationBody.FiniteSequencePull _ -> "FiniteSequencePull"
    | ObligationBody.AdditiveLoopInvariant _ -> "AdditiveLoopInvariant"
    | ObligationBody.FiniteLinearRecurrence _ -> "FiniteLinearRecurrence"
    | ObligationBody.FiniteAdditiveEffects _ -> "FiniteAdditiveEffects"
    | ObligationBody.IntegerLiteralRange _ -> "IntegerLiteralRange"
    | ObligationBody.IntegerRepresentationCoverage _ -> "IntegerRepresentationCoverage"
    | ObligationBody.IntegerDivisorNonzero _ -> "IntegerDivisorNonzero"
    | ObligationBody.IntegerShiftCount _ -> "IntegerShiftCount"
    | ObligationBody.ApplicationDimensions _ -> "ApplicationDimensions"
    | ObligationBody.RealLiteralRange _ -> "RealLiteralRange"
    | ObligationBody.RealRepresentationCoverage _ -> "RealRepresentationCoverage"
    | ObligationBody.DimensionalRelation _ -> "DimensionalRelation"
    | ObligationBody.ForeignResultCoverage _ -> "ForeignResultCoverage"
    | ObligationBody.SnapshotBorrowBound _ -> "SnapshotBorrowBound"
    | ObligationBody.ResourceConversion _ -> "ResourceConversion"
    | ObligationBody.ResourceCleanup _ -> "ResourceCleanup"
    | ObligationBody.OptionalEntryArgumentConversion _ -> "OptionalEntryArgumentConversion"
    | ObligationBody.OptionalEntryAbsenceArgumentConversion _ -> "OptionalEntryAbsenceArgumentConversion"
    | ObligationBody.BufferAbsenceArgumentConversion _ -> "BufferAbsenceArgumentConversion"
    | ObligationBody.ZeroCopyBufferExtent _ -> "ZeroCopyBufferExtent"
    | ObligationBody.BufferRetentionDomination _ -> "BufferRetentionDomination"
    | ObligationBody.UncountedPathTermination _ -> "UncountedPathTermination"
    | ObligationBody.BorrowedResultViewScope _ -> "BorrowedResultViewScope"
    | ObligationBody.SharedBufferPlacementObligation _ -> "SharedBufferPlacementObligation"

/// Source UNSAT checks the finite plan only. Every such current claim must
/// retain its own typed callback row before any artifact can be produced.
let internal validateOptionalEntryConversionClaims (input: BackEndInput) (source: SourceProofReceipt)
        (rows: (NodeId * NodeId * string * EnvironmentArtifacts.ClosedCallbackCall) list)
        (absenceRows: (NodeId * NodeId * EnvironmentArtifacts.ClosedCallbackCall) list) : Result<unit, RealizationError> =
    result {
        let! catalog = input.Catalog |> needOption "Optional entry conversion claims lack catalog"
        let revision = Alex.Correspondence.graph catalog.Scope
        let typed (info: ObligationInfo) =
            match info.Body with
            | ObligationBody.OptionalEntryArgumentConversion _ | ObligationBody.OptionalEntryAbsenceArgumentConversion _ -> true
            | _ -> false
        let required = source.Obligations |> List.filter typed
        let current = revision.CurrentClaims.Values |> Seq.filter typed |> Seq.toList
        do! require (Core.WitnessArtifacts.sameRevision source.Revision revision
                     && List.sortBy (fun (info: ObligationInfo) -> info.Id) required = List.sortBy (fun (info: ObligationInfo) -> info.Id) current
                     && (required |> List.map _.Id |> Set.ofList).Count = required.Length)
                "Optional entry source-plan ledger differs from its exact current required citizens"
        let optionalRows = rows |> List.filter (fun (_, _, _, row) -> row.OptionalConversion.IsSome)
        let definitions = catalog.Units |> List.collect _.Definitions |> List.choose (fun definition ->
            match definition.Operation with
            | MLIROp.FuncOp(FuncDef(symbol, _, _, body, _))
            | MLIROp.NoUnwindFunction(FuncDef(symbol, _, _, body, _)) ->
                Some(symbol, OperationStructure.flatten body)
            | _ -> None)
        let sourceOutcomes (info: ObligationInfo) =
            result {
                let outcomes = source.Evidence.Outcomes |> List.filter (fun outcome -> outcome.Anchor = info.Id)
                let premises = source.Premises |> List.collect (fun evidence ->
                    evidence.Outcomes |> List.filter (fun outcome -> outcome.Anchor = info.Id) |> List.map (fun outcome -> evidence, outcome))
                do! require (match outcomes with [outcome] -> outcome.Verdict = "unsat" && outcome.Source = info.Source | _ -> false)
                        "Optional entry unique source-plan UNSAT outcome is absent"
                do! require (match premises with
                             | [evidence, outcome] -> outcome.Verdict = "sat" && outcome.Source = info.Source
                                                      && evidence.Invocation = source.Evidence.Invocation
                             | _ -> false) "Optional entry source-plan unique same-anchor SAT premise is absent"
            }
        let candidatesAt conditional site ordinal claim case =
            definitions |> List.collect (fun (caller, body) ->
                body |> List.indexed |> List.choose (fun (position, operation) ->
                    match operation with
                    | OptionalEntryCall(actualSite, arguments, slots, _)
                    | MLIROp.BoundaryBufferCall(actualSite, arguments, slots, _, _) when actualSite = site ->
                        match slots |> List.filter (fun slot -> slot.Ordinal = ordinal) with
                        | [slot] ->
                            match conditional, slot.Choice with
                            | false, OptionalEntrySlotChoice.Direct arm when
                                arm.Claim = claim && arm.CaseOrdinal = case && arm.Code.IsSome = (case = 1) ->
                                Some(caller, position, arguments.Length)
                            | true, OptionalEntrySlotChoice.Conditional(_, _, whenTrue, whenFalse) ->
                                let matching =
                                    [whenTrue; whenFalse]
                                    |> List.filter (fun arm ->
                                        arm.Claim = claim && arm.CaseOrdinal = case && arm.Code.IsSome = (case = 1))
                                if matching.Length = 1 then Some(caller, position, arguments.Length)
                                else None
                            | _ -> None
                        | _ -> None
                    | _ -> None))
        for info in required |> List.filter (fun info -> match info.Body with ObligationBody.OptionalEntryArgumentConversion _ -> true | _ -> false) do
            let at reason = sprintf "Optional entry conversion '%s' remains target-pending: %s" info.Id reason
            let! model = match info.Body with ObligationBody.OptionalEntryArgumentConversion model -> Ok model | _ -> Error "Not an optional plan"
            let! call = revision.Emission.Boundary.Calls.TryFind model.Call |> needOption (at "the original call is absent")
            let! operand = List.tryItem model.Parameter call.Arguments |> needOption (at "the original receiver ordinal is absent")
            let! isConditional, selected, claim, actualModel, pairedAbsenceClaim =
                match operand.OptionalEntry with
                | Some (BoundaryOptionalEntryChoice.Conditional _) ->
                    result {
                        let! _, _, _, _, (presentSelected, presentClaim, presentModel), (_, absentClaim, _, _) =
                            BoundaryAbi.optionalEntryConditionalAt revision call model.Parameter operand |> need
                        return true, presentSelected, presentClaim, presentModel, Some absentClaim
                    }
                | _ ->
                    result {
                        let! selected, claim, actualModel = BoundaryAbi.optionalEntryConversionAt revision call model.Parameter operand |> need
                        return false, selected, claim, actualModel, None
                    }
            do! require (claim = info && actualModel = model) (at "the current per-use source plan changed")
            do! sourceOutcomes info
            let! formation, invocation, symbol, row =
                optionalRows |> List.filter (fun (_, _, _, row) -> row.OptionalConversion |> Option.exists (fun (_, anchor) -> anchor = info.Id))
                |> only (at "there is not exactly one claim-bound Some callback row")
            let imported = revision.Emission.Boundary.Imports[call.Import]
            let! _, expectedSymbol, _ = Alex.Patterns.FunctionPointerPatterns.closedFunctionAddress revision model.Formation |> need
            let candidates = candidatesAt isConditional model.Call model.Parameter selected.Obligation model.SourceCase
            let! caller, position, arity = candidates |> only (at "the exact typed intent is absent or duplicated")
            do! require (formation = model.Formation && invocation = model.Invocation && symbol = expectedSymbol
                         && row.Site = model.Call && row.Caller = caller && row.Receiver = imported.Symbol
                         && row.Position = position && row.Parameter = model.Parameter && row.Arity = arity
                         && arity = call.Arguments.Length && row.OptionalConversion = Some(model.SourceCase, info.Id))
                    (at "the callback row changed its original call, position, ordinal, arity, case or retained code")
            do! require (rows |> List.forall (fun (_, _, _, row) ->
                row.Site <> model.Call || row.Parameter <> model.Parameter || row.OptionalConversion.IsSome))
                    (at "a plain callback row occupies the optional call site")
            match pairedAbsenceClaim with
            | None ->
                do! require (absenceRows |> List.forall (fun (_, _, row) ->
                    row.Site <> model.Call || row.Parameter <> model.Parameter)) (at "an absence row occupies a Some conversion")
            | Some absentClaim ->
                let! paired =
                    absenceRows |> List.filter (fun (_, _, other) ->
                        other.Site = model.Call && other.Parameter = model.Parameter)
                    |> only (at "conditional Some conversion lacks its paired absence row")
                let _, _, absentRow = paired
                do! require (absentRow.Caller = row.Caller && absentRow.Receiver = row.Receiver
                             && absentRow.Position = row.Position && absentRow.Arity = row.Arity
                             && absentRow.OptionalConversion = Some(0, absentClaim.Id))
                        (at "conditional Some conversion disagrees with its paired absence row")
        for info in required |> List.filter (fun info -> match info.Body with ObligationBody.OptionalEntryAbsenceArgumentConversion _ -> true | _ -> false) do
            let at reason = sprintf "Optional absence conversion '%s' remains target-pending: %s" info.Id reason
            let! model = match info.Body with ObligationBody.OptionalEntryAbsenceArgumentConversion model -> Ok model | _ -> Error "Not an absence plan"
            let! call = revision.Emission.Boundary.Calls.TryFind model.Call |> needOption (at "the original call is absent")
            let! operand = List.tryItem model.Parameter call.Arguments |> needOption (at "the original receiver ordinal is absent")
            let! isConditional, selected, claim, actualModel, account, pairedPresentClaim =
                match operand.OptionalEntry with
                | Some (BoundaryOptionalEntryChoice.Conditional _) ->
                    result {
                        let! _, _, _, _, (_, presentClaim, _), (absentSelected, absentClaim, absentModel, absence) =
                            BoundaryAbi.optionalEntryConditionalAt revision call model.Parameter operand |> need
                        return true, absentSelected, absentClaim, absentModel, absence, Some presentClaim
                    }
                | _ ->
                    result {
                        let! selected, claim, actualModel, account = BoundaryAbi.optionalEntryAbsenceConversionAt revision call model.Parameter operand |> need
                        return false, selected, claim, actualModel, account, None
                    }
            do! require (claim = info && actualModel = model) (at "the current per-use source plan changed")
            do! sourceOutcomes info
            let! absence, invocation, row = absenceRows |> List.filter (fun (_, _, row) -> row.OptionalConversion = Some(0, info.Id))
                                            |> only (at "there is not exactly one claim-bound absence row")
            let! caller, position, arity = candidatesAt isConditional model.Call model.Parameter selected.Obligation 0 |> only (at "the exact typed intent is absent or duplicated")
            do! require (absence = model.Absence && invocation = account.Invocation
                         && row.Site = model.Call && row.Caller = caller && row.Receiver = revision.Emission.Boundary.Imports[call.Import].Symbol
                         && row.Position = position && row.Parameter = model.Parameter && row.Arity = arity
                         && arity = call.Arguments.Length && row.OptionalConversion = Some(0, info.Id))
                    (at "the absence row changed its exact account, call, position, ordinal, arity or case")
            match pairedPresentClaim with
            | None ->
                do! require (rows |> List.forall (fun (_, _, _, row) -> row.Site <> model.Call || row.Parameter <> model.Parameter))
                        (at "a callback row occupies an absence conversion")
            | Some presentClaim ->
                let! paired =
                    optionalRows |> List.filter (fun (_, _, _, other) ->
                        other.Site = model.Call && other.Parameter = model.Parameter)
                    |> only (at "conditional absence conversion lacks its paired Some callback row")
                let _, _, _, presentRow = paired
                do! require (presentRow.Caller = row.Caller && presentRow.Receiver = row.Receiver
                             && presentRow.Position = row.Position && presentRow.Arity = row.Arity
                             && presentRow.OptionalConversion = Some(1, presentClaim.Id))
                        (at "conditional absence conversion disagrees with its paired Some callback row")
        for _, _, _, row in optionalRows do
            let _, anchor = row.OptionalConversion.Value
            do! require ((required |> List.filter (fun info -> info.Id = anchor && match info.Body with ObligationBody.OptionalEntryArgumentConversion _ -> true | _ -> false)).Length = 1)
                    "Optional callback row has no unique current required source-plan claim"
        for _, _, row in absenceRows do
            do! require (match row.OptionalConversion with
                         | Some(0, anchor) -> (required |> List.filter (fun info -> info.Id = anchor && match info.Body with ObligationBody.OptionalEntryAbsenceArgumentConversion _ -> true | _ -> false)).Length = 1
                         | _ -> false) "Optional absence row has no unique current required absence claim"
    }

/// The final census remains separate from, and follows, mandatory equality
/// with the fresh observation. Source-only UNSAT cannot fill an absent row.
let internal validateOptionalEntryObservedClaims (source: SourceProofReceipt)
        (typedRows: (NodeId * NodeId * string * EnvironmentArtifacts.ClosedCallbackCall) list)
        (freshCallbacks: EnvironmentArtifacts.ClosedCallbackEvidence list)
        (observedRows: EnvironmentArtifacts.ClosedCallbackEvidence list)
        (typedAbsences: (NodeId * NodeId * EnvironmentArtifacts.ClosedCallbackCall) list)
        (freshAbsences: EnvironmentArtifacts.OptionalAbsenceEvidence list)
        (observedAbsences: EnvironmentArtifacts.OptionalAbsenceEvidence list) : Result<unit, RealizationError> =
    result {
        let requiredOptional = source.Obligations |> List.filter (fun info ->
            match info.Body with ObligationBody.OptionalEntryArgumentConversion _ -> true | _ -> false)
        let! conditionalPairsList =
            requiredOptional
            |> chooseList (fun info ->
                match info.Body with
                | ObligationBody.OptionalEntryArgumentConversion model ->
                    match source.Revision.Emission.Boundary.Calls.TryFind model.Call
                          |> Option.bind (fun call ->
                              List.tryItem model.Parameter call.Arguments
                              |> Option.map (fun operand -> call, operand)) with
                    | Some(call, ({ OptionalEntry = Some(BoundaryOptionalEntryChoice.Conditional _) } as operand)) ->
                        result {
                            let! _, _, _, _, (_, presentClaim, _), (_, absentClaim, _, _) =
                                BoundaryAbi.optionalEntryConditionalAt source.Revision call model.Parameter operand |> need
                            return Some((model.Call, model.Parameter), (presentClaim.Id, absentClaim.Id))
                        }
                    | _ -> Ok None
                | _ -> Ok None)
        let conditionalPairs = Map.ofList conditionalPairsList
        for info in requiredOptional do
            let! formation, invocation, symbol, expected =
                typedRows |> List.filter (fun (_, _, _, row) -> row.OptionalConversion |> Option.exists (fun (_, anchor) -> anchor = info.Id))
                |> only "Optional entry target requirement lost its unique typed call row"
            let matches = observedRows |> List.collect (fun callback ->
                callback.Calls |> Array.toList |> List.choose (fun row ->
                    if row.OptionalConversion |> Option.exists (fun (_, anchor) -> anchor = info.Id) then Some(callback, row) else None))
            let! callback, actual = matches |> only (sprintf "Optional entry conversion '%s' remains target-pending: its exact observed callback row is absent or duplicated" info.Id)
            let! freshCallback, freshPosition =
                freshCallbacks |> List.collect (fun callback ->
                    callback.Calls |> Array.toList |> List.choose (fun row ->
                        if row.OptionalConversion |> Option.exists (fun (_, anchor) -> anchor = info.Id) then
                            Some(callback, row.Position)
                        else None))
                |> only "Optional entry conversion lost its unique fresh native position"
            do! require (callback.Formation = NodeId.value formation && callback.Invocation = NodeId.value invocation
                         && callback.Symbol = symbol && actual.Site = expected.Site && actual.Caller = expected.Caller
                         && actual.Receiver = expected.Receiver && actual.Parameter = expected.Parameter
                         && actual.Arity = expected.Arity && actual.OptionalConversion = expected.OptionalConversion
                         && actual.Position = freshPosition && callback.BitcodeSha256 = freshCallback.BitcodeSha256
                         && not (String.IsNullOrWhiteSpace callback.BitcodeSha256))
                    "Optional entry observed conversion changed its exact claim, call, ordinal, case or retained code"
            do! require (observedRows |> List.forall (fun callback -> callback.Calls |> Array.forall (fun row ->
                row.Site <> expected.Site || row.Parameter <> expected.Parameter || row.OptionalConversion.IsSome)))
                    "A plain observed callback row occupies an optional conversion call site"
            do! conditionalPairs.TryFind(expected.Site, expected.Parameter) |> iterOption (fun (presentId, absentId) ->
                result {
                    let! paired =
                        observedAbsences |> List.filter (fun absence ->
                            absence.Call.Site = expected.Site && absence.Call.Parameter = expected.Parameter)
                        |> only "Observed conditional Some conversion lacks its paired absence row"
                    do! require (presentId = info.Id
                                 && paired.Call.Caller = actual.Caller && paired.Call.Receiver = actual.Receiver
                                 && paired.Call.Position = actual.Position && paired.Call.Arity = actual.Arity
                                 && paired.Call.OptionalConversion = Some(0, absentId))
                            "Observed conditional Some conversion disagrees with its paired absence row"
                })
        for callback in observedRows do
            for row in callback.Calls do
                do! row.OptionalConversion |> iterOption (fun (_, anchor) ->
                    require ((requiredOptional |> List.filter (fun info -> info.Id = anchor)).Length = 1)
                        "Observed optional callback row has no unique current source-plan claim")
        let requiredAbsence = source.Obligations |> List.filter (fun info ->
            match info.Body with ObligationBody.OptionalEntryAbsenceArgumentConversion _ -> true | _ -> false)
        for info in requiredAbsence do
            let! absence, invocation, expected = typedAbsences |> List.filter (fun (_, _, row) -> row.OptionalConversion = Some(0, info.Id))
                                                 |> only "Optional absence target requirement lost its unique typed row"
            let! actual = observedAbsences |> List.filter (fun row -> row.Call.OptionalConversion = Some(0, info.Id))
                                           |> only (sprintf "Optional absence conversion '%s' remains target-pending: its exact observed row is absent or duplicated" info.Id)
            let! fresh = freshAbsences |> List.filter (fun row -> row.Call.OptionalConversion = Some(0, info.Id))
                                       |> only "Optional absence conversion lost its unique fresh native position"
            do! require (actual.Absence = NodeId.value absence && actual.Invocation = NodeId.value invocation
                         && actual.Call = {expected with Position = fresh.Call.Position}
                         && actual = fresh && not (String.IsNullOrWhiteSpace actual.BitcodeSha256))
                    "Optional absence observed conversion changed its exact account, claim, call, ordinal or case"
            match conditionalPairs.TryFind(expected.Site, expected.Parameter) with
            | None ->
                do! require (observedRows |> List.forall (fun callback -> callback.Calls |> Array.forall (fun row ->
                    row.Site <> expected.Site || row.Parameter <> expected.Parameter)))
                        "An observed callback row occupies an absence conversion call site"
            | Some(presentId, absentId) ->
                let! paired =
                    observedRows |> List.collect (fun callback -> callback.Calls |> Array.toList)
                    |> List.filter (fun row -> row.Site = expected.Site && row.Parameter = expected.Parameter)
                    |> only "Observed conditional absence conversion lacks its paired callback row"
                do! require (absentId = info.Id
                             && paired.Caller = actual.Call.Caller && paired.Receiver = actual.Call.Receiver
                             && paired.Position = actual.Call.Position && paired.Arity = actual.Call.Arity
                             && paired.OptionalConversion = Some(1, presentId))
                        "Observed conditional absence conversion disagrees with its paired callback row"
        for actual in observedAbsences do
            do! require (match actual.Call.OptionalConversion with
                         | Some(0, anchor) -> (requiredAbsence |> List.filter (fun info -> info.Id = anchor)).Length = 1
                         | _ -> false) "Observed absence row has no unique current absence source-plan claim"
        for _, _, _, row in typedRows do
            if not (conditionalPairs.ContainsKey(row.Site, row.Parameter)) then
                do! require (observedAbsences |> List.forall (fun absence -> absence.Call.Site <> row.Site || absence.Call.Parameter <> row.Parameter))
                        "An observed absence row occupies a Some conversion call site"
    }

let internal validateMemoryExtentCensus (operationSites: Set<NodeId>) (extentSites: Set<NodeId>)
        (usedCounts: Set<NodeId>) (memorySites: Set<NodeId>) (checkedText: bool) : Result<unit, RealizationError> =
    require (operationSites=Set.union usedCounts memorySites &&
             (if checkedText then Set.isSubset extentSites memorySites else extentSites=usedCounts))
        "Unsupported required artifact family: memory extents outside bounded writes"

/// Inventory checks read published aliases/formals and exact typed operations.
/// They do not follow source syntax to discover a replacement source meaning.
let internal admitSentinelClaim
    (entries: StaticStringEntry list)
    (storageOf: ObligationInfo -> Result<int option * NodeId list, RealizationError>)
    (info: ObligationInfo)
    : Result<int option * NodeId list, RealizationError> =
    result {
        match info.Body with
        | ObligationBody.NulSentinel _ ->
            return! Error "Legacy NulSentinel claim lacks checked storage coordinates"
        | ObligationBody.MaterializedNulSentinel (ordinal, relative, observedOrdinal, observedOffset, observed) ->
            let! entry, literals = storageOf info
            do! require (entry = Some ordinal && observedOrdinal = ordinal && ordinal >= 0 && ordinal < entries.Length)
                    "Sentinel claim differs from its current pool entry"
            do! require (relative = entries[ordinal].Length && observedOffset = relative && observed = 0uy)
                    "Sentinel claim differs from the checked terminator byte"
            return Some ordinal, literals
        | ObligationBody.OmittedNulSentinel ->
            let! entry, literals = storageOf info
            do! require entry.IsNone "An omitted sentinel has materialized occurrences"
            return None, literals
        | _ ->
            return! Error "Expected a literal sentinel claim"
    }

let prepare (input: BackEndInput) : Result<Plan,string> =
    result {
        do! WitnessedInput.validate input |> need
        let! catalog = input.Catalog |> needOption "Artifact proof lacks its current witness catalog"
        let! proof = catalog.Proof |> needOption "Artifact proof requires the current source and MLIR receipts, including an empty obligation inventory"
        do! Catalog.validateProof catalog.Scope proof |> need
        let! source = proof.Source |> needOption "Artifact proof has no current PSG receipt"
        let! mlir = proof.Mlir |> needOption "Artifact proof has no current MLIR discharge receipt"
        let graph = Alex.Correspondence.graph catalog.Scope
        let publication = graph.Emission
        let boundary, callable, memory, storage = publication.Boundary, publication.Callable, publication.Memory, publication.Storage
        do! require (catalog.Units |> List.forall (fun unit -> not unit.HasOpaqueTargetContent)) "Unsupported artifact family: opaque source target content"
        let! nativeEntry = EnvironmentArtifacts.prepareNativeEntry input
        let! closedCallbacks, optionalAbsences = EnvironmentArtifacts.prepareOptionalEntries input
        do! validateOptionalEntryConversionClaims input source (EnvironmentArtifacts.closedCallbackCalls closedCallbacks) (EnvironmentArtifacts.optionalAbsenceCalls optionalAbsences) |> need
        let! resources = EnvironmentArtifacts.prepareResources input
        let! writableBuffer = EnvironmentArtifacts.prepareWritableBuffer input
        let! boundaryBuffers = EnvironmentArtifacts.prepareBoundaryBuffers input
        let writableClaimKeys = writableBuffer |> Option.map (EnvironmentArtifacts.writableBufferClaims >> _.Keys >> Set.ofSeq) |> Option.defaultValue Set.empty
        let boundaryBufferClaimKeys = boundaryBuffers |> Option.map (EnvironmentArtifacts.boundaryBufferClaims >> _.Keys >> Set.ofSeq) |> Option.defaultValue Set.empty
        do! require (Set.isEmpty (Set.intersect writableClaimKeys boundaryBufferClaimKeys))
                "Writable buffer and boundary buffer plans cannot share consumed obligation claims"
        let! environment = EnvironmentArtifacts.prepare input
        let! asyncPlan = EnvironmentArtifacts.prepareAsync input
        let! stackEnvironments = EnvironmentArtifacts.prepareStackEnvironments input environment
        let! callableCells = EnvironmentArtifacts.prepareCallableCells input
        let! snapshot = EnvironmentArtifacts.prepareSnapshot input
        let! checkedText =
            match writableBuffer with
            | Some writable -> Ok (EnvironmentArtifacts.writableBufferCheckedText writable)
            | None -> EnvironmentArtifacts.prepareCheckedText input
        do! require (checkedText.IsNone || (snapshot.IsNone && environment.IsNone && stackEnvironments.IsNone && nativeEntry.IsNone && callableCells.IsEmpty
                     && optionalAbsences.IsEmpty && resources.IsEmpty && boundaryBuffers.IsNone
                     && (writableBuffer.IsNone || (writableBuffer |> Option.bind EnvironmentArtifacts.writableBufferCheckedText) = checkedText)
                     && boundary.IntrinsicWrites.IsEmpty))
                "Unsupported artifact family: checked text mixed with another memory profile"
        let! arrays =
            if snapshot.IsSome || checkedText.IsSome || writableBuffer.IsSome then Ok ArrayStorageArtifacts.empty
            else ArrayStorageArtifacts.prepare input
        let! regions = EnvironmentArtifacts.prepareRegions arrays.Sites asyncPlan stackEnvironments closedCallbacks input
        let! readOnlyViewSites, readOnlyViewMemory = ArrayStorageArtifacts.prepareReadOnlyViews input
        let snapshotSites = snapshot |> Option.map EnvironmentArtifacts.snapshotSites |> Option.defaultValue Set.empty
        let memorySites =
            [snapshotSites; arrays.Sites; readOnlyViewSites
             regions |> Option.map _.Sites |> Option.defaultValue Set.empty
             asyncPlan |> Option.map EnvironmentArtifacts.asyncSites |> Option.defaultValue Set.empty
             memory.Operations |> Map.toSeq |> Seq.choose (fun (site,operation) -> match operation with MemoryWitnessOperation.LocalScalar _ -> Some site | _ -> None) |> Set.ofSeq
             writableBuffer |> Option.map EnvironmentArtifacts.writableBufferSites |> Option.defaultValue Set.empty
             boundaryBuffers |> Option.map EnvironmentArtifacts.boundaryBufferSites |> Option.defaultValue Set.empty
             checkedText |> Option.map EnvironmentArtifacts.checkedTextSites |> Option.defaultValue Set.empty]
            |> Set.unionMany
        do! require (writableBuffer.IsNone || (snapshot.IsNone && environment.IsNone && nativeEntry.IsNone && callableCells.IsEmpty && optionalAbsences.IsEmpty && resources.IsEmpty))
                "Unsupported artifact family: writable borrow mixed with another memory profile"
        // Each writable entry is admitted by exactly the correspondence that owns it
        // (EnvironmentArtifacts.writableOwner); an unclaimed entry, or an owner whose
        // correspondence produced no plan, refuses the artifact.
        let cellEntries = EnvironmentArtifacts.callableCellEntries callableCells
        let! scalars = ScalarStorageArtifacts.prepareWithViews arrays.Views input
        let! locals =
            if snapshot.IsSome || checkedText.IsSome || writableBuffer.IsSome || environment.IsSome || nativeEntry.IsSome || not callableCells.IsEmpty then Ok []
            else LocalScalarArtifacts.prepare input
        let scalarClaims = scalars |> List.collect _.Claims
        let writableAdmitted (symbol, entry) =
            match EnvironmentArtifacts.writableOwner graph entry with
            | EnvironmentArtifacts.NativeEntryStorage -> nativeEntry.IsSome
            | EnvironmentArtifacts.ClosedEnvironment -> environment.IsSome
            | EnvironmentArtifacts.ProgramCallableCell -> List.contains (symbol, entry) cellEntries
            | EnvironmentArtifacts.Unclaimed -> scalars |> List.exists (fun plan -> plan.Symbol = symbol && plan.Entry = entry)
        let writableClaimed = input.WritableStorage |> List.forall writableAdmitted
        do! require writableClaimed "Unsupported artifact family: writable program storage"
        do! require (storage.Lazies.IsEmpty && storage.Sequences.IsEmpty && (storage.ProgramStorage.Entries.IsEmpty || (writableClaimed && not input.WritableStorage.IsEmpty)))
                "Unsupported artifact family: lazy, sequence or program allocation"
        for KeyValue(site, operation) in memory.Operations do
            let unsupported=
                match operation with
                | MemoryWitnessOperation.Region _ -> Some "source region storage and copy"
                | MemoryWitnessOperation.ReadOnlyArrayView _ -> Some "read-only array descriptor conversion"
                | MemoryWitnessOperation.BufferExtent _ -> None
                | MemoryWitnessOperation.LocalScalar _ -> None
                | MemoryWitnessOperation.ArrayExtent _ -> Some "array extent"
                | MemoryWitnessOperation.ArrayAccess _ -> Some "guarded array access"
                | MemoryWitnessOperation.ArrayLiteral _ -> Some "array residence and initialization"
                | MemoryWitnessOperation.ArrayAllocation _ -> Some "array allocation and initialization"
                | MemoryWitnessOperation.EmptySnapshot _ -> Some "checked-text empty snapshot correspondence"
                | MemoryWitnessOperation.Address _ -> Some "actual-place address"
                | MemoryWitnessOperation.StringView _ -> Some "constructed string snapshot and byte view"
                | MemoryWitnessOperation.Utf8Validation _ -> Some "checked-text validator snapshot correspondence"
                | MemoryWitnessOperation.SnapshotRetirement _ -> Some "checked-text snapshot retirement correspondence"
                | MemoryWitnessOperation.CheckedResultRetirement _ -> Some "returned checked-text exact caller retirement correspondence"
                | MemoryWitnessOperation.ConstructedValue _ -> Some "source-owned native constructed-value allocation correspondence"
            if not (memorySites.Contains site) then
                do! unsupported |> iterOption (fun family -> Error (sprintf "Unsupported required artifact memory operation at %d: %s" (NodeId.value site) family))
        do! Alex.Traversal.StaticStorageValidation.validate graph input.Operations |> need
        let pool = graph.StaticStringPool
        do! require (checkedText.IsNone || pool.IsNone) "Unsupported artifact family: checked text mixed with a static string pool"
        do! require (pool.IsNone || snapshot.IsNone) "Unsupported artifact family: simultaneous static pool and runtime snapshot"
        let entries = pool |> Option.map _.Entries |> Option.defaultValue []
        let origins = entries |> List.mapi (fun index entry -> entry.NodeIds |> List.map (fun node -> node,index)) |> List.concat
        do! require ((origins |> List.map fst |> Set.ofList).Count=origins.Length)
                "Static pool contains a duplicated source origin identity"
        let originEntries = Map.ofList origins
        let currentClaims = graph.CurrentClaims |> Map.filter (fun _ info -> List.contains info proof.Obligations)
        let infoAt id = currentClaims.TryFind id |> needOption "Published proof has no current claim at its required identity"
        let all = input.Operations |> List.collect (Catalog.flatten >> Seq.toList)
        let definitions = catalog.Units |> List.collect _.Definitions
        let expectedMemory = ResizeArray<MemRefOp>()
        for entry in entries do
            let pool=pool.Value
            let storageType=TMemRefStatic(pool.Size,TInt(IntWidth 8))
            let contentType=TMemRefStatic(entry.Length,TInt(IntWidth 8))
            let viewType=TMemRef(TInt(IntWidth 8))
            for origin in entry.NodeIds do
                let value ordinal=Names.value origin ordinal
                expectedMemory.Add(MemRefOp.GetGlobal(value 0,pool.Symbol,storageType))
                expectedMemory.Add(MemRefOp.View(value 1,value 0,value 3,storageType,contentType))
                expectedMemory.Add(MemRefOp.Cast(value 2,value 1,contentType,viewType))
        let mutable expectedDimensions : Map<NodeId,MemRefOp> = Map.empty
        let functions = definitions |> List.choose (fun row ->
            match row.Operation with
            | MLIROp.FuncOp(FuncDef(_,_,_,body,_))
            | MLIROp.NoUnwindFunction(FuncDef(_,_,_,body,_)) -> Some(row.Occurrence.Focus.Id,body |> List.collect (Catalog.flatten >> Seq.toList))
            | _ -> None)
        let scalarName owner id = Names.resultOf Alex.Target.TargetPlatform.CPU graph [owner] id |> need
        let bufferName owner id =
            result {
                let! target = callable.AliasTargets.TryFind id |> needOption "Artifact operand has no published alias endpoint"
                match callable.Arguments.TryFind owner |> Option.bind (Map.tryFind target) with
                | Some [ordinal] -> return Arg ordinal
                | Some _ -> return! Error "Unsupported artifact buffer formal components"
                | None when originEntries.ContainsKey target -> return Names.value target 2
                | None ->
                    match snapshot |> Option.bind (fun plan -> EnvironmentArtifacts.snapshotBuffer plan target) with
                    | Some buffer -> return buffer
                    | None ->
                        let owners=callable.Arguments |> Map.toList |> List.choose (fun (owner,arguments) -> if arguments.ContainsKey target then Some(NodeId.value owner) else None)
                        return! Error (sprintf "Unsupported artifact buffer operand %d (published target %d, definition owner %d, formal owners [%s]): no published local formal or static-pool origin"
                            (NodeId.value id) (NodeId.value target) (NodeId.value owner) (owners |> List.map string |> String.concat "; "))
            }
        let adaptation owner site operand expected (body: MLIROp list) =
            result {
                let! raw = scalarName owner operand
                match expected, Alex.Traversal.TransferTypes.meetFor graph site operand with
                | None,None -> return raw
                | Some expected,Some(actual,destination) when expected=actual ->
                    let fromType,toType = TInt(IntWidth actual.From),TInt(IntWidth actual.To)
                    let! operation =
                        match actual.Adapt with
                        | MeetKind.ExtendUnsigned -> Ok (ArithOp.ExtUI(destination,raw,fromType,toType))
                        | MeetKind.ExtendSigned -> Ok (ArithOp.ExtSI(destination,raw,fromType,toType))
                        | MeetKind.Truncate -> Ok (ArithOp.TruncI(destination,raw,fromType,toType))
                        | _ -> Error "Unsupported artifact write adaptation"
                    do! require (body |> List.filter ((=) (MLIROp.ArithOp operation)) |> List.length = 1)
                            "Artifact write lost its exact canonical source adaptation"
                    return destination
                | _ -> return! Error "Artifact write adaptation disagrees with source publication"
            }
        do! require (sameKeys boundary.IntrinsicWrites boundary.IntrinsicWriteProofs) "Artifact write proof inventory is incomplete"
        let writeOperands site =
            result {
                let call=boundary.IntrinsicWrites[site]
                let! declaration = boundary.IntrinsicWriteImports.TryFind call.Import |> needOption "Write has no published intrinsic import"
                let! view = boundary.ByteViews.TryFind call.Buffer |> needOption "Write has no published byte view"
                let! candidates = functions |> chooseList (fun (owner,body) ->
                    result {
                        let! expectedSsa = scalarName owner site
                        let matched =
                            body |> List.choose (function
                                | MLIROp.FuncOp(FuncCall(results,symbol,args)) when symbol=declaration.Symbol && (results |> List.exists (fun value -> value.SSA=expectedSsa)) -> Some(owner,body,results,args)
                                | _ -> None)
                        return Some matched
                    })
                let! owner,body,results,args = List.concat candidates |> only "Required write has no unique typed call occurrence"
                let! fd = adaptation owner site call.Fd call.FdAdaptation body
                let! count = adaptation owner site call.Count call.CountAdaptation body
                let! buffer = bufferName owner view.Source
                let! paramTypes = IntrinsicWriteAbi.parameters declaration |> need
                do! require (paramTypes.Length = 3) "Artifact write parameter count differs from the three source operands"
                let expected = List.zip [fd;buffer;count] paramTypes |> List.map (fun (ssa,ty) -> {SSA=ssa;Type=ty})
                let! expectedResultType = BoundaryAbi.scalarType declaration.Result |> need
                let! siteSsa = scalarName owner site
                do! require (args=expected && results=[{SSA=siteSsa;Type=expectedResultType}])
                        "Artifact write fd/buffer/count/result differ from the exact ordered source operands"
                let! _ = adaptation owner site site call.ResultAdaptation body
                let proofs = boundary.IntrinsicWriteProofs[site]
                do! require (proofs |> List.map _.Ordinal |> List.sort = [-1;0;1;2]) "Write proof ordinal inventory is incomplete"
                for row in proofs do
                    let! rowInfo = infoAt row.Obligation
                    do! require (rowInfo.Body=row.Body) "Write proof citizen differs from its published body"
                return declaration,view,owner,body,buffer
            }
        let! writes = boundary.IntrinsicWrites |> Map.toList |> collectList (fun (site,call) ->
            result {
                let! declaration,view,owner,body,buffer=writeOperands site
                if snapshot |> Option.exists (fun plan -> EnvironmentArtifacts.snapshotWrite plan=site) then return [] else
                let! pool = pool |> needOption "Required bounded write has no static string pool"
                let! extent = boundary.StringExtents.TryFind call.Count |> needOption "Write has no published string extent"
                do! require (view.ExtentSource=extent.ExtentSource && view.StaticOrigins=extent.StaticOrigins && not view.StaticOrigins.IsEmpty)
                        "Write buffer/count do not retain the same complete source origin domain"
                // The actual dimension operation must read that same descriptor.
                let! extentOperation = memory.Operations.TryFind call.Count |> needOption "Write count has no published memory extent"
                let! extentFact = match extentOperation with MemoryWitnessOperation.BufferExtent fact -> Ok fact | _ -> Error "Unsupported write count operation"
                let! extentSourceBuffer = bufferName owner extentFact.Source
                do! require (extentSourceBuffer=buffer) "Write count measures a different source descriptor"
                let dimensions = body |> List.choose (function
                    | MLIROp.MemRefOp(MemRefOp.Dim(result,source,index,ty)) when result=Names.value call.Count 1 -> Some(source,index,ty)
                    | _ -> None)
                do! require (dimensions=[buffer,Names.value call.Count 0,IntrinsicWriteAbi.bufferType declaration]) "Write count lost its actual descriptor dimension correspondence"
                let dimension=MemRefOp.Dim(Names.value call.Count 1,buffer,Names.value call.Count 0,IntrinsicWriteAbi.bufferType declaration)
                match expectedDimensions.TryFind call.Count with
                | Some previous -> do! require (previous=dimension) "Shared write count has conflicting descriptor correspondence"
                | None -> expectedDimensions<-expectedDimensions.Add(call.Count,dimension)
                let zero=MLIROp.IndexOp(IndexOp.IndexConst(Names.value call.Count 0,0L))
                let! resultType=Alex.CodeGeneration.TypeMapping.scalarCarrierType extentFact.Result |> need
                let! countSsa = scalarName owner call.Count
                let conversion=
                    if extentFact.IndexUnsigned then IndexOp.IndexCastU(countSsa,Names.value call.Count 1,TIndex,resultType)
                    else IndexOp.IndexCastS(countSsa,Names.value call.Count 1,TIndex,resultType)
                do! require (body |> List.filter ((=) zero) |> List.length = 1) "Write count lost its dimension ordinal"
                do! require (body |> List.filter ((=) (MLIROp.IndexOp conversion)) |> List.length = 1) "Write count lost its source-settled dimension conversion"
                let proofs = boundary.IntrinsicWriteProofs[site]
                let! borrow = proofs |> List.filter (fun row -> row.Ordinal=1) |> only "Write has no unique borrow proof"
                let! info = infoAt borrow.Obligation
                let! origins = view.StaticOrigins |> Map.toList |> mapList (fun (origin,length) ->
                    result {
                        let! entry = originEntries.TryFind origin |> needOption "Write origin has no admitted pool entry"
                        do! require (bigint pool.Entries[entry].Length=length) "Write origin extent differs from the admitted pool"
                        return {Site=site;Origin=origin;Entry=entry;Count=extent.StaticOrigins[origin];Extent=length;Anchor=info.Id}
                    })
                let body = origins |> List.map (fun origin -> origin.Count,origin.Extent,bigint pool.Entries[origin.Entry].StorageLength)
                do! require (borrow.Body=ObligationBody.StringBorrowBound body) "Write borrow proof omits or changes a source origin"
                return origins
            })
        let physicalCalls = all |> List.filter (function
            | MLIROp.FuncOp(FuncCall(_,symbol,_)) -> boundary.IntrinsicWriteImports.Values |> Seq.exists (fun import -> import.Symbol=symbol)
            | _ -> false)
        do! require (physicalCalls.Length=boundary.IntrinsicWrites.Count) "Artifact contains an unpaired or duplicated bounded write"
        let boundaryReadOnlyViews =
            if boundaryBuffers.IsNone then Set.empty else
            boundary.ReadOnlyBufferUses.Values
            |> Seq.choose (fun row ->
                if boundary.ByteViews.ContainsKey row.Buffer then Some row.Buffer else None)
            |> Set.ofSeq
        let usedViews = Set.union (boundary.IntrinsicWrites.Values |> Seq.map _.Buffer |> Set.ofSeq) boundaryReadOnlyViews
        do! require (usedViews=Set.ofSeq boundary.ByteViews.Keys) "Unsupported required artifact family: byte views used outside bounded writes"
        let usedCounts = boundary.IntrinsicWrites.Values |> Seq.map _.Count |> Set.ofSeq
        let poolCounts = boundary.StringExtents |> Map.toList |> List.filter (fun (site, _) -> not (usedCounts.Contains site) && not (memorySites.Contains site))
        for site, extent in poolCounts do
            let! pool = pool |> needOption "Standalone string extent has no source-owned pool"
            do! require (not extent.StaticOrigins.IsEmpty) "Standalone string extent lacks a finite source origin domain"
            for KeyValue(origin, length) in extent.StaticOrigins do
                let! entry = originEntries.TryFind origin |> needOption "Standalone extent origin is outside the source pool"
                do! require (bigint pool.Entries[entry].Length = length) "Standalone extent differs from its source pool entry"
            let! fact = match memory.Operations.TryFind site with
                        | Some(MemoryWitnessOperation.BufferExtent fact) -> Ok fact
                        | _ -> Error "Standalone extent lacks its source memory account"
            let! owner, body =
                functions |> List.filter (fun (_, body) ->
                    body |> List.exists (function
                        | MemRefOp(MemRefOp.Dim(result, _, _, _)) -> result = Names.value site 1
                        | _ -> false))
                |> only "Standalone extent has no unique typed occurrence"
            let! buffer = bufferName owner fact.Source
            let dimension = MemRefOp.Dim(Names.value site 1, buffer, Names.value site 0, TMemRef(TInt(IntWidth 8)))
            do! require (body |> List.filter ((=) (MemRefOp dimension)) |> List.length = 1) "Standalone extent measures a different descriptor"
            do! require (body |> List.filter ((=) (IndexOp(IndexOp.IndexConst(Names.value site 0, 0L)))) |> List.length = 1)
                    "Standalone extent dimension is not zero"
            let! resultType = Alex.CodeGeneration.TypeMapping.scalarCarrierType fact.Result |> need
            let! siteSsa = scalarName owner site
            let conversion =
                if fact.IndexUnsigned then IndexOp.IndexCastU(siteSsa, Names.value site 1, TIndex, resultType)
                else IndexOp.IndexCastS(siteSsa, Names.value site 1, TIndex, resultType)
            do! require (body |> List.filter ((=) (IndexOp conversion)) |> List.length = 1) "Standalone extent lost its source-settled conversion"
            expectedDimensions <- expectedDimensions.Add(site, dimension)
        let usedCounts = Set.union usedCounts (poolCounts |> List.map fst |> Set.ofList)
        do! validateMemoryExtentCensus (Set.union (Set.ofSeq memory.Operations.Keys) (Set.ofSeq memory.ArrayCopies.Keys)) (Set.ofSeq boundary.StringExtents.Keys)
                usedCounts memorySites checkedText.IsSome
        // An empty source claim inventory cannot authorize residual legacy
        // memory operations. Account for every typed memory instruction, even
        // when the graph has no pool, before permitting artifact extraction.
        for dimension in expectedDimensions.Values do expectedMemory.Add dimension
        environment |> Option.iter (EnvironmentArtifacts.memory >> List.iter expectedMemory.Add)
        stackEnvironments |> Option.iter (EnvironmentArtifacts.stackEnvironmentMemory >> List.iter expectedMemory.Add)
        asyncPlan |> Option.iter (EnvironmentArtifacts.asyncMemory >> List.iter expectedMemory.Add)
        nativeEntry |> Option.iter (EnvironmentArtifacts.nativeEntryMemory >> List.iter expectedMemory.Add)
        callableCells |> List.collect EnvironmentArtifacts.callableCellMemory |> List.iter expectedMemory.Add
        let! stackCallableCellMem = EnvironmentArtifacts.prepareStackCallableCellMemory input
        stackCallableCellMem |> List.iter expectedMemory.Add
        scalars |> List.collect _.Memory |> List.iter expectedMemory.Add
        arrays.Memory |> List.iter expectedMemory.Add
        readOnlyViewMemory |> List.iter expectedMemory.Add
        regions |> Option.iter (fun plan -> plan.Memory |> List.iter expectedMemory.Add)
        locals |> List.collect _.Memory |> List.iter expectedMemory.Add
        snapshot |> Option.iter (EnvironmentArtifacts.snapshotMemory >> List.iter expectedMemory.Add)
        writableBuffer |> Option.iter (EnvironmentArtifacts.writableBufferMemory >> List.iter expectedMemory.Add)
        checkedText |> Option.iter (EnvironmentArtifacts.checkedTextMemory >> List.iter expectedMemory.Add)
        ((closedCallbacks |> List.collect EnvironmentArtifacts.closedCallbackMemory)
         @ (optionalAbsences |> List.collect EnvironmentArtifacts.optionalAbsenceMemory))
        |> List.distinct
        |> List.iter expectedMemory.Add
        boundaryBuffers |> Option.iter (EnvironmentArtifacts.boundaryBufferMemory >> List.iter expectedMemory.Add)
        let actualMemory=all |> List.choose (function MLIROp.MemRefOp operation -> Some operation | _ -> None)
        let remaining=ResizeArray<MemRefOp>(expectedMemory)
        for operation in actualMemory do
            let index=remaining.IndexOf operation
            do! require (index>=0) (sprintf "Unsupported required artifact typed memory operation: %s" (describeMemRefOp operation))
            remaining.RemoveAt index
        do! require (remaining.Count=0) "Artifact memory instruction inventory omits a source-owned pool view or write extent"
        let! localSupportRows =
            memory.Operations.Values |> Seq.toList |> chooseList (function
                | MemoryWitnessOperation.LocalScalar row when not (locals |> List.exists (fun cell -> cell.Source.Site=row.Site)) ->
                    result {
                        let! allocOp = LocalScalarArtifacts.allocation row
                        return if expectedMemory.Contains allocOp then Some row else None
                    }
                | _ -> Ok None)
        let! localSupportClaims =
            localSupportRows |> collectList (fun row -> LocalScalarArtifacts.claims graph row |> Result.map fst)
        let emptyBuffers=all |> List.filter(function MLIROp.EmptyBuffer _ -> true | _ -> false)
        do! require (emptyBuffers=(checkedText |> Option.map EnvironmentArtifacts.checkedTextEmptyBuffers |> Option.defaultValue []))
                "Unsupported required artifact empty descriptor outside its exact checked-text plan"
        for operation in all do
            match operation with
            | MLIROp.MmioLoad(site, _, _, _) ->
                return! Error (sprintf "Unsupported required artifact memory or opaque target form: MmioLoad %d" (NodeId.value site))
            | MLIROp.MmioStore(site, _, _, _) ->
                return! Error (sprintf "Unsupported required artifact memory or opaque target form: MmioStore %d" (NodeId.value site))
            | MLIROp.GlobalString(name, _, _, _) ->
                return! Error (sprintf "Unsupported required artifact memory or opaque target form: GlobalString %s" name)
            | MLIROp.RawMLIR text ->
                return! Error (sprintf "Unsupported required artifact memory or opaque target form: RawMLIR %s" text)
            | MLIROp.GlobalArray _ when snapshot |> Option.exists (fun plan -> EnvironmentArtifacts.snapshotGlobal plan=Some operation) -> ()
            | MLIROp.GlobalArray _ when checkedText |> Option.exists (fun plan -> EnvironmentArtifacts.checkedTextGlobals plan |> List.contains operation) -> ()
            | MLIROp.GlobalArray(name, _, row) when arrays.Arrays |> List.exists (fun array -> array.Symbol = name && array.Source = row) -> ()
            | MLIROp.GlobalArray _ -> return! Error "Unsupported required artifact immutable array declaration"
            | MLIROp.GlobalMemref(symbol, _, Some authority) when writableClaimed && List.contains (symbol, authority) input.WritableStorage -> ()
            | MLIROp.GlobalMemref _ -> return! Error "Unsupported required artifact writable declaration"
            | _ -> ()
        // A literal proof reads the storage rows of the literals it names. The
        // compiler service writes each row where it lays out the pool: the entry
        // of the literal's bytes, or the omission relations under which no
        // demanded position reads it. No entry is looked for and no absence is a fact.
        let literalCitizens =
            currentClaims |> Map.toList
            |> List.filter (fun (_,info) ->
                match info.Body with
                | ObligationBody.StorageReservation _ | ObligationBody.ViewContainment _
                | ObligationBody.MaterializedNulSentinel _ | ObligationBody.OmittedNulSentinel -> true
                | _ -> false)
            |> List.groupBy (fun (_,info) -> info.Id) |> Map.ofList
        // The storage of a literal proof: the entry its materialized rows name, or
        // none when every literal it names states no materialization. Either way,
        // the literals it names.
        let storageOf (info: ObligationInfo) : Result<int option * NodeId list, RealizationError> =
            result {
                let at = sprintf "Literal proof '%s' (%s)" info.Id info.Source
                let! citizenPair = literalCitizens.TryFind info.Id |> Option.defaultValue [] |> only (at + " has no unique obligation citizen")
                let citizen = fst citizenPair
                let! literals =
                    match graph.ObligationSources.TryFind citizen |> Option.map List.concat with
                    | Some (_ :: _ as literals) -> Ok (List.distinct literals)
                    | _ -> Error (at + " names no literal")
                let! rows =
                    literals |> mapList (fun literal ->
                        match graph.LiteralStorage.TryFind literal with
                        | Some (LiteralStorage.Materialized entry) when entry<0 || entry>=entries.Length || not (List.contains literal entries[entry].NodeIds) ->
                            Error (sprintf "%s: the storage row of literal node %d names pool entry %d, which the pool does not have for that literal" at (NodeId.value literal) entry)
                        | Some (LiteralStorage.NotMaterialized (StoragePremise.Established [])) ->
                            Error (sprintf "%s: the storage row of literal node %d states neither a pool entry nor an omission" at (NodeId.value literal))
                        | Some (LiteralStorage.NotMaterialized (StoragePremise.Pending _)) ->
                            Error (sprintf "%s: the storage row of literal node %d states its omission premise as pending" at (NodeId.value literal))
                        | Some row -> Ok (literal,row)
                        | None -> Error (sprintf "%s: literal node %d has no storage row" at (NodeId.value literal)))
                match rows |> List.choose (function _,LiteralStorage.Materialized entry -> Some entry | _ -> None) |> List.distinct with
                | [entry] -> return Some entry,literals
                | [] -> return None,literals
                | named -> return! Error (sprintf "%s: its storage rows name pool entries [%s]" at (named |> List.map string |> String.concat "; "))
            }
        let! claims,solverClaims,named = (([],[],[]), proof.Obligations) ||> foldList (fun (claims,solver,named) info ->
            result {
                let add claim = (info,claim)::claims,solver,named
                let literal (claim: int -> Result<Claim, RealizationError>) =
                    result {
                        let! entry,literals = storageOf info
                        let named = (literals |> List.map (fun literal -> literal,info)) @ named
                        match entry with
                        | Some entry ->
                            let! built = claim entry
                            return (info,built)::claims,solver,named
                        | None -> return claims,solver,named
                    }
                if (match info.Body with ObligationBody.BorrowedResultViewScope _ -> true | _ -> false) then
                    let foreign = boundaryBuffers |> Option.exists (fun plan -> (EnvironmentArtifacts.boundaryBufferClaims plan).TryFind info.Id = Some info)
                    let suspended = asyncPlan |> Option.exists (fun plan -> (EnvironmentArtifacts.asyncClaims plan).TryFind info.Id = Some info)
                    do! require (foreign <> suspended) "Borrowed scope claim requires exactly one current foreign-view or async-retention account."
                    return claims,info::solver,named
                else
                if ArrayStorageArtifacts.objects arrays |> List.exists (fun array -> List.contains info array.Claims) then return claims,info::solver,named else
                if locals |> List.exists (fun cell -> List.contains info cell.Claims) then return claims,info::solver,named else
                if stackEnvironments |> Option.exists (fun plan -> (EnvironmentArtifacts.stackEnvironmentClaims plan).TryFind info.Id = Some info) then return claims,info::solver,named else
                if asyncPlan |> Option.exists (fun plan -> (EnvironmentArtifacts.asyncClaims plan).TryFind info.Id = Some info) then return claims,info::solver,named else
                if regions |> Option.exists (fun plan -> plan.Claims.TryFind info.Id=Some info) then return claims,info::solver,named else
                if List.contains info localSupportClaims then return claims,info::solver,named else
                if snapshot |> Option.exists (fun plan -> (EnvironmentArtifacts.snapshotClaims plan).TryFind info.Id=Some info) then return add(Snapshot info) else
                if writableBuffer |> Option.exists (fun plan -> (EnvironmentArtifacts.writableBufferClaims plan).TryFind info.Id=Some info) then
                    return claims,info::solver,named
                elif checkedText |> Option.exists (fun plan -> (EnvironmentArtifacts.checkedTextClaims plan).TryFind info.Id=Some info) then
                    return claims,info::solver,named
                else
                match info.Body with
                | ObligationBody.Pending _ ->
                    return! Error (sprintf "Required artifact obligation '%s' (%s) remains Pending; native emission and execution require discharge" info.Id info.Source)
                | ObligationBody.StorageReservation(length,size) ->
                    return! literal (fun entry ->
                        result {
                            do! require (entries[entry].Length=length && entries[entry].StorageLength=size) "Storage claim differs from pool"
                            return Storage entry
                        })
                | ObligationBody.ViewContainment(view,length,size) ->
                    return! literal (fun entry ->
                        result {
                            do! require (view=length && entries[entry].Length=length && entries[entry].StorageLength=size) "View claim differs from pool"
                            return View entry
                        })
                | ObligationBody.NulSentinel _
                | ObligationBody.MaterializedNulSentinel _
                | ObligationBody.OmittedNulSentinel ->
                    let! sentinelEntry, literals = admitSentinelClaim entries storageOf info
                    let named = (literals |> List.map (fun occurrence -> occurrence, info)) @ named
                    match sentinelEntry with
                    | Some ordinal -> return (info, Sentinel ordinal) :: claims, solver, named
                    | None -> return claims, solver, named
                | ObligationBody.StaticStorageLayout(slots,used,size,alignment,capacity,spaceAlignment,granularity) ->
                    let! pool=pool |> needOption "Required layout has no string pool"
                    do! require (slots=(pool.Entries |> List.map (fun entry -> entry.Offset,entry.StorageLength,1)) &&
                                 (used,size,alignment,capacity,spaceAlignment,granularity)=(pool.UsedSize,pool.Size,pool.Alignment,pool.Capacity,pool.SpaceAlignment,pool.Granularity)) "Layout claim differs from exact pool plan"
                    return add Layout
                | ObligationBody.StringBorrowBound _ ->
                    let origins=writes |> List.filter (fun origin -> origin.Anchor=info.Id)
                    do! require (not origins.IsEmpty) "Required borrow claim has no physical bounded write"
                    return add(Borrow origins)
                | ObligationBody.ProgramInitializationOrder _ when (EnvironmentArtifacts.callableCellClaims callableCells).TryFind info.Id = Some info ->
                    return add(CallableCell info)
                | ObligationBody.ProgramInitializationOrder _ when List.contains info scalarClaims ->
                    return add(ProgramScalar info)
                | ObligationBody.ProgramInitializationOrder _
                | ObligationBody.EnvironmentStorageReservation _
                | ObligationBody.ContinuationLayout _ ->
                    do! require (environment |> Option.exists (fun plan -> (EnvironmentArtifacts.claims plan).TryFind info.Id = Some info))
                            (sprintf "Unsupported required artifact environment obligation '%s' (%s): %s" info.Id info.Source (describeObligationBody info.Body))
                    return add(Environment info)
                | ObligationBody.ConsecutiveLayout _ | ObligationBody.ConcatCopyBound _
                | ObligationBody.CapacityPositive _ | ObligationBody.CapacityFits _ | ObligationBody.InputBufferBound _
                | ObligationBody.InputCopyBound _ | ObligationBody.MappedElementSpan _ | ObligationBody.SpatialKernelPartition _ ->
                    return! Error (sprintf "Unsupported required artifact obligation '%s' (%s): %s" info.Id info.Source (describeObligationBody info.Body))
                | ObligationBody.SharedBufferPlacementObligation placement ->
                    do! require (Core.WitnessArtifacts.sharedBufferPlacementAnchor info placement |> Result.isOk
                                 && boundaryBuffers |> Option.exists (fun plan -> (EnvironmentArtifacts.boundaryBufferSharedClaims plan).TryFind info.Id = Some info))
                            (sprintf "Shared-buffer placement claim '%s' (%s) has no exact current placement or region view-use account" info.Id info.Source)
                    return claims,info::solver,named
                | ObligationBody.FiniteLoopTrip _ | ObligationBody.FiniteSequencePull _
                | ObligationBody.AdditiveLoopInvariant _ | ObligationBody.FiniteLinearRecurrence _
                | ObligationBody.FiniteAdditiveEffects _ | ObligationBody.IntegerLiteralRange _ | ObligationBody.IntegerRepresentationCoverage _
                | ObligationBody.IntegerDivisorNonzero _ | ObligationBody.IntegerShiftCount _ | ObligationBody.ApplicationDimensions _
                | ObligationBody.RealLiteralRange _ | ObligationBody.RealRepresentationCoverage _ | ObligationBody.DimensionalRelation _
                | ObligationBody.ForeignResultCoverage _ | ObligationBody.SnapshotBorrowBound _ -> return claims,info::solver,named
                | ObligationBody.ResourceConversion _ | ObligationBody.ResourceCleanup _ ->
                    do! require (EnvironmentArtifacts.resourceClaims resources |> List.contains info)
                            "Resource solver claim has no exact original acquisition/conversion/cleanup account"
                    return claims,info::solver,named
                | ObligationBody.OptionalEntryArgumentConversion _ ->
                    do! require (EnvironmentArtifacts.closedCallbackCalls closedCallbacks |> List.exists (fun (_, _, _, row) ->
                        row.OptionalConversion |> Option.exists (fun (_, anchor) -> anchor = info.Id)))
                            "Optional entry source-plan anchor has no exact current typed callback conversion row"
                    return claims,info::solver,named
                | ObligationBody.OptionalEntryAbsenceArgumentConversion _ ->
                    do! require (EnvironmentArtifacts.optionalAbsenceCalls optionalAbsences |> List.exists (fun (_, _, row) ->
                        row.OptionalConversion = Some(0, info.Id)))
                            "Optional absence source-plan anchor has no exact current typed absence row"
                    return claims,info::solver,named
                | ObligationBody.BorrowedResultViewScope _ ->
                    return! Error "Borrowed scope claim bypassed its exclusive ownership dispatch."
                | ObligationBody.ZeroCopyBufferExtent _
                | ObligationBody.BufferRetentionDomination _
                | ObligationBody.BufferAbsenceArgumentConversion _ ->
                    do! require (boundaryBuffers |> Option.exists (fun plan -> (EnvironmentArtifacts.boundaryBufferClaims plan).TryFind info.Id = Some info))
                            (sprintf "Boundary buffer source-plan anchor '%s' (%s) has no exact current boundary buffer account" info.Id info.Source)
                    return claims,info::solver,named
                | ObligationBody.UncountedPathTermination model ->
                    match model.Mode with
                    | UncountedPathStagingMode.StaticImageZeroCopy entry ->
                        do! require (boundaryBuffers |> Option.exists (fun plan -> (EnvironmentArtifacts.boundaryBufferTerminationClaims plan).TryFind info.Id = Some(info, entry, int model.ByteLength)))
                                (sprintf "Uncounted static path termination anchor '%s' (%s) has no exact current boundary buffer account" info.Id info.Source)
                        let! pool = pool |> needOption "Uncounted static path termination claim requires a static string pool"
                        do! require (entry >= 0 && entry < pool.Entries.Length) "Uncounted static path termination pool entry is out of range"
                        let poolEntry = pool.Entries[entry]
                        let len = int model.ByteLength
                        do! require (model.RequiresTrailingNul
                                     && len >= 0
                                     && len < poolEntry.StorageLength
                                     && poolEntry.Offset >= 0
                                     && poolEntry.Offset + len < pool.Bytes.Length
                                     && pool.Bytes[poolEntry.Offset + len] = 0uy
                                     && (not model.RequiresNoInteriorNul
                                         || (pool.Bytes |> List.skip poolEntry.Offset |> List.take len |> List.forall ((<>) 0uy))))
                                "Uncounted static path termination pool entry lacks trailing NUL or contains interior NUL"
                        return add(UncountedTermination(entry, len, model.RequiresNoInteriorNul))
                    | UncountedPathStagingMode.CallScopedStaged _ ->
                        do! require (boundaryBuffers |> Option.exists (fun plan -> (EnvironmentArtifacts.boundaryBufferClaims plan).TryFind info.Id = Some info))
                                (sprintf "Uncounted staged path termination anchor '%s' (%s) has no exact current boundary buffer account" info.Id info.Source)
                        return claims,info::solver,named
            })
        // Every literal whose row states no materialization is accounted with its
        // premise and the literal proofs that name it, whether or not another
        // occurrence of the same text is materialized.
        let! unmaterialized =
            graph.LiteralStorage |> Map.toList |> chooseList (fun (literal,row) ->
                match row with
                | LiteralStorage.NotMaterialized (StoragePremise.Established omissions) ->
                    Ok (Some(literal,omissions,named |> List.filter (fst >> (=) literal) |> List.map snd |> List.rev))
                | LiteralStorage.NotMaterialized (StoragePremise.Pending _) ->
                    Error (sprintf "The storage row of literal node %d states its omission premise as pending" (NodeId.value literal))
                | LiteralStorage.Materialized _ -> Ok None)
        // Every literal whose row states materialization has the storage, view
        // and sentinel claims of the entry its row names.
        for KeyValue(literal,row) in graph.LiteralStorage do
            match row with
            | LiteralStorage.Materialized entry ->
                for expected in [Storage entry;View entry;Sentinel entry] do
                    do! require (claims |> List.exists (fun (_,claim) -> claim=expected))
                            (sprintf "Literal node %d is materialized in pool entry %d without its storage, view and sentinel claims" (NodeId.value literal) entry)
            | LiteralStorage.NotMaterialized _ -> ()
        match pool with
        | Some _ ->
            do! require (claims |> List.filter (fun (_,claim) -> claim=Layout) |> List.length = 1) "Static pool lacks exactly one required layout claim"
            for index in 0..entries.Length-1 do
                for expected in [Storage index;View index;Sentinel index] do
                    do! require (claims |> List.exists (fun (_,claim) -> claim=expected)) "Static pool entry lacks storage/view/sentinel claim coverage"
        | None -> do! require ((claims |> List.forall (function _, Environment _ | _, CallableCell _ | _, ProgramScalar _ | _, Snapshot _ -> true | _ -> false)) && writes.IsEmpty) "Required artifact claim has no admitted pool"
        for info in (EnvironmentArtifacts.callableCellClaims callableCells).Values do
            do! require (claims |> List.filter (fun (actual,claim) -> actual=info && claim=CallableCell info) |> List.length = 1)
                    "Callable cell lacks exactly one consumed current order claim"
        do! snapshot |> iterOption (fun snapshot ->
            result {
                do! require (all |> List.filter (function MLIROp.GlobalArray _ -> true | _ -> false) = (EnvironmentArtifacts.snapshotGlobal snapshot |> Option.toList))
                        "Runtime snapshot immutable global inventory is incomplete or duplicated"
                for info in (EnvironmentArtifacts.snapshotClaims snapshot).Values do
                    do! require (claims |> List.filter (fun (actual,claim) -> actual=info && claim=Snapshot info) |> List.length = 1)
                            "Runtime snapshot lacks exactly one consumed current source claim"
            })
        do! checkedText |> iterOption (fun plan ->
            result {
                do! require (all |> List.filter (function MLIROp.GlobalArray _ -> true | _ -> false) = EnvironmentArtifacts.checkedTextGlobals plan)
                        "Checked-text immutable global inventory is incomplete or duplicated"
                for info in (EnvironmentArtifacts.checkedTextClaims plan).Values do
                    do! require (solverClaims |> List.filter ((=) info) |> List.length = 1)
                            "Checked text lacks exactly one consumed current source memory claim"
            })
        for ownedClaims in (ArrayStorageArtifacts.objects arrays |> List.map _.Claims) @ (locals |> List.map _.Claims) do
            for info in ownedClaims do
                do! require (solverClaims |> List.filter ((=) info) |> List.length = 1)
                        "Array storage lacks exactly one consumed current source memory claim"
        do! stackEnvironments |> iterOption (fun stackEnv ->
            result {
                for info in (EnvironmentArtifacts.stackEnvironmentClaims stackEnv).Values do
                    do! require (solverClaims |> List.filter ((=) info) |> List.length = 1)
                            "Stack environment lacks exactly one consumed current source layout claim"
            })
        do! asyncPlan |> iterOption (fun plan ->
            result {
                for info in (EnvironmentArtifacts.asyncClaims plan).Values do
                    do! require (solverClaims |> List.filter ((=) info) |> List.length = 1)
                            "Async control lacks exactly one consumed current source claim"
            })
        do! regions |> iterOption (fun plan ->
            result {
                for info in plan.Claims.Values do
                    do! require (solverClaims |> List.filter ((=) info) |> List.length = 1)
                            "Region storage lacks exactly one consumed current source claim"
            })
        do! boundaryBuffers |> iterOption (fun bbPlan ->
            result {
                for info in (EnvironmentArtifacts.boundaryBufferClaims bbPlan).Values do
                    do! require (solverClaims |> List.filter ((=) info) |> List.length = 1)
                            "Boundary buffer lacks exactly one consumed current solver claim"
                for (info, _) in EnvironmentArtifacts.boundaryBufferAbsenceClaims bbPlan do
                    let outcomes = source.Evidence.Outcomes |> List.filter (fun outcome -> outcome.Anchor = info.Id)
                    let premises = source.Premises |> List.collect (fun evidence ->
                        evidence.Outcomes |> List.filter (fun outcome -> outcome.Anchor = info.Id) |> List.map (fun outcome -> evidence, outcome))
                    do! require (match outcomes with [outcome] -> outcome.Verdict = "unsat" && outcome.Source = info.Source | _ -> false)
                            "Boundary buffer absence unique source-plan UNSAT outcome is absent"
                    do! require (match premises with
                                 | [evidence, outcome] -> outcome.Verdict = "sat" && outcome.Source = info.Source
                                                          && evidence.Invocation = source.Evidence.Invocation
                                 | _ -> false)
                            "Boundary buffer absence source-plan unique same-anchor SAT premise is absent"
                for (info, entry, len) in (EnvironmentArtifacts.boundaryBufferTerminationClaims bbPlan).Values do
                    do! require (claims |> List.filter (fun (actual, claim) -> actual = info && (match claim with UncountedTermination(e, l, _) -> e = entry && l = len | _ -> false)) |> List.length = 1)
                            "Boundary buffer static path termination lacks exactly one consumed artifact claim"
                // FS9220-FS9223: each region claim retains its unique source UNSAT(H and not C),
                // its same-invocation SAT(H), and SAT(not C_i) for every BAREWire conjunct.
                for info in (EnvironmentArtifacts.boundaryBufferSharedClaims bbPlan).Values do
                    do! require (solverClaims |> List.filter ((=) info) |> List.length = 1)
                            "Shared-buffer region lacks exactly one consumed current solver claim"
                    let! placement =
                        match info.Body with
                        | ObligationBody.SharedBufferPlacementObligation placement -> Ok placement
                        | _ -> Error "Shared-buffer region claim has an unexpected obligation body"
                    let anchored (evidence: ProofStageEvidence) =
                        evidence.Outcomes |> List.filter (fun outcome -> outcome.Anchor = info.Id) |> List.map (fun outcome -> evidence, outcome)
                    let outcomes = source.Evidence.Outcomes |> List.filter (fun outcome -> outcome.Anchor = info.Id)
                    do! require (match outcomes with [outcome] -> outcome.Verdict = "unsat" && outcome.Source = info.Source | _ -> false)
                            (sprintf "Shared-buffer claim '%s' unique source UNSAT(H and not C) outcome is absent" info.Id)
                    let expectedPremiseHash = textHash (BAREWire.Platform.Obligations.smtLibPremises placement)
                    do! require (match source.Premises |> List.collect anchored with
                                 | [evidence, outcome] -> outcome.Verdict = "sat" && outcome.Source = info.Source
                                                          && evidence.Invocation = source.Evidence.Invocation
                                                          && evidence.QuerySha256 = expectedPremiseHash
                                 | _ -> false)
                            (sprintf "Shared-buffer claim '%s' unique same-invocation SAT(H) premise is absent" info.Id)
                    let clauses = source.NonVacuity |> List.collect anchored
                    let expectedClauses = BAREWire.Platform.Obligations.smtLibClauseNonVacuity placement |> Array.toList
                    do! require (clauses.Length = (BAREWire.Platform.Obligations.conclusionConjuncts placement).Length
                                 && clauses.Length = expectedClauses.Length
                                 && List.forall2 (fun (evidence: ProofStageEvidence, outcome: ProofOutcome) expectedClause ->
                                     let expectedHash = textHash expectedClause
                                     outcome.Verdict = "sat" && outcome.Source = info.Source
                                     && evidence.Invocation = source.Evidence.Invocation
                                     && evidence.QuerySha256 = expectedHash) clauses expectedClauses)
                            (sprintf "Shared-buffer claim '%s' lacks SAT(not C_i) for every conclusion conjunct" info.Id)
            })
        return {Input=input;Source=source;Mlir=mlir;Pool=pool;Claims=List.rev claims;SolverClaims=List.rev solverClaims
                Unmaterialized=unmaterialized;Writes=writes;Environment=environment;StackEnvironments=stackEnvironments;Async=asyncPlan;Snapshot=snapshot;NativeEntry=nativeEntry;ClosedCallbacks=closedCallbacks;OptionalAbsences=optionalAbsences;Resources=resources;WritableBuffer=writableBuffer;BoundaryBuffers=boundaryBuffers;CheckedText=checkedText;Arrays=arrays;Regions=regions;Locals=locals}
    }
    |> Result.mapError (fun reason -> "Artifact claim admission: " + reason)

/// The profile owns the complete source/typed claim selection. The solver fold
/// independently records consumption; Core retains their exact current census.
let internal checkedTextConsumption input =
    prepare input |> Result.map (fun plan ->
        match plan.CheckedText with
        | None -> [], []
        | Some profile ->
            let required = EnvironmentArtifacts.checkedTextClaims profile |> Map.toList |> List.map snd
            let anchors = required |> List.map _.Id |> Set.ofList
            required, plan.SolverClaims |> List.filter (fun info -> anchors.Contains info.Id))

/// Addresses use the selected format's coordinate system: ELF virtual addresses
/// or PE RVAs. Loader bias and permissions remain environmental assumptions.
type ObservedSection = { Name:string; Address:bigint; Offset:int; Bytes:byte list; Flags:uint64 }
type ObservedLoad = { Address:bigint; MemorySize:bigint; Offset:bigint; FileSize:bigint; Flags:uint64 }
type ObservedPool = { Symbol:string; Section:int; Address:bigint; Offset:int; Size:int }
type ObservedSymbolRow = { Name:string; Section:int; Value:bigint; Size:int; Binding:byte; Kind:byte; Visibility:byte; IsDynamic:bool }
type ObservedImage = { Sha256:string; Sections:ObservedSection list; Loads:ObservedLoad list; Pool:ObservedPool option; Needed:string list; Dynamic:ObservedSymbolRow list; Symbols:ObservedSymbolRow list }
type private SectionHeader = { Name:int; Kind:uint64; Flags:uint64; Address:bigint; Offset:int; Size:int; Link:int; EntrySize:int }

/// Direct bounded extraction; no old binary, textual disassembly or plugin is
/// involved. Exact object-symbol identity connects the pool to its linked bytes.
let private observeSections (extraSections: Set<string>) (extraSymbols: Set<string>) (path:string) (poolSymbol:string option) : Result<ObservedImage,string> =
    result {
        let! bytes = ioOp (fun () -> File.ReadAllBytes path)
        let bounds at count = require (at>=0 && count>=0 && at<=bytes.Length-count) "Truncated ELF artifact"
        let number at count =
            result {
                do! bounds at count
                let mutable value=0UL
                for i in 0..count-1 do value<-value ||| (uint64 bytes[at+i] <<< (8*i))
                return value
            }
        let index value =
            result {
                do! require (value<=uint64 Int32.MaxValue) "ELF exceeds bounded observer"
                return int value
            }
        do! bounds 0 64
        let! machine = number 18 2
        let! version = number 20 4
        let! elfType = number 16 2
        do! require (bytes[0..6]=[|127uy;69uy;76uy;70uy;2uy;1uy;1uy|] && machine=62UL && version=1UL && List.contains elfType [2UL;3UL])
                "Artifact proof requires a linked AMD64 ELF64 little-endian image"
        let! rawAt = number 40 8
        let! rawWidth = number 58 2
        let! rawCount = number 60 2
        let! rawNames = number 62 2
        let! at = index rawAt
        let! width = index rawWidth
        let! count = index rawCount
        let! names = index rawNames
        do! require (count>0 && width>=64 && count<=bytes.Length/width && names<count) "Unsupported ELF section table"
        do! bounds at (width*count)
        let! sectionsList =
            [0..count-1] |> mapList (fun ordinal ->
                result {
                    let pos=at+width*ordinal
                    let! nameIdx = number pos 4 |> Result.bind index
                    let! kind = number (pos+4) 4
                    let! flags = number (pos+8) 8
                    let! addrRaw = number (pos+16) 8
                    let! offset = number (pos+24) 8 |> Result.bind index
                    let! size = number (pos+32) 8 |> Result.bind index
                    let! link = number (pos+40) 4 |> Result.bind index
                    let! entrySize = number (pos+56) 8 |> Result.bind index
                    return {Name=nameIdx;Kind=kind;Flags=flags;Address=bigint addrRaw
                            Offset=offset;Size=size;Link=link;EntrySize=entrySize}
                })
        let sections = List.toArray sectionsList
        let name (table:SectionHeader) offset =
            result {
                do! bounds table.Offset table.Size
                do! require (table.Kind=3UL && offset>=0 && offset<table.Size) "Invalid ELF string table"
                let mutable last=offset
                while last<table.Size && bytes[table.Offset+last]<>0uy do last<-last+1
                do! require (last<table.Size) "Unterminated ELF name"
                return Encoding.UTF8.GetString(bytes,table.Offset+offset,last-offset)
            }
        let neededAcc = ResizeArray<string>()
        for table in sections do
            if table.Kind=6UL then
                let entrySize=if table.EntrySize>0 then table.EntrySize else 16
                do! require (entrySize>=16 && table.Size%entrySize=0 && table.Link<count) "Invalid ELF dynamic table"
                do! bounds table.Offset table.Size
                let mutable stop=false
                for ordinal in 0..table.Size/entrySize-1 do
                    if not stop then
                        let pos=table.Offset+ordinal*entrySize
                        let! tag=number pos 8
                        let! value=number (pos+8) 8
                        if tag=0UL then stop<-true
                        elif tag=1UL then
                            let! valIdx = index value
                            let! neededName = name sections[table.Link] valIdx
                            neededAcc.Add neededName
        let needed = Seq.toList neededAcc
        let readSymbolTable (expectedKind:uint64) (isDynamic:bool) =
            result {
                let rowsAcc = ResizeArray<ObservedSymbolRow>()
                for table in sections do
                    if table.Kind=expectedKind then
                        do! require (table.EntrySize>=24 && table.Size%table.EntrySize=0 && table.Link<count) "Invalid ELF symbol table"
                        do! bounds table.Offset table.Size
                        for ordinal in 0..table.Size/table.EntrySize-1 do
                            let pos=table.Offset+ordinal*table.EntrySize
                            let! symNameIdx = number pos 4 |> Result.bind index
                            let! symName=name sections[table.Link] symNameIdx
                            let! infoRaw = number (pos+4) 1
                            let! otherRaw = number (pos+5) 1
                            let info=byte infoRaw
                            let other=byte otherRaw
                            let! shndx=number (pos+6) 2 |> Result.bind index
                            let! valueRaw = number (pos+8) 8
                            let value=bigint valueRaw
                            let! size=number (pos+16) 8 |> Result.bind index
                            rowsAcc.Add {Name=symName;Section=shndx;Value=value;Size=size;Binding=info>>>4;Kind=info&&&0xFuy;Visibility=other&&&3uy;IsDynamic=isDynamic}
                return Seq.toList rowsAcc
            }
        let! dynamicSymbols=readSymbolTable 11UL true
        let! staticSymbols=readSymbolTable 2UL false
        let objectSymbol symbol =
            result {
                let matchesAcc = ResizeArray<int * bigint * int>()
                for row in staticSymbols @ dynamicSymbols do
                    if row.Name=symbol then
                        do! require (row.Binding=0uy && row.Kind=1uy && row.Visibility=0uy && not row.IsDynamic && row.Section>0 && row.Section<count)
                                "Pool symbol is not a defined local ELF object with default visibility"
                        matchesAcc.Add(row.Section,row.Value,row.Size)
                let matches = matchesAcc |> Seq.toList |> List.distinct
                let! section,address,size=matches |> only ("Expected exactly one linked pool symbol: "+symbol)
                let header=sections[section]
                let offset=address-header.Address
                do! require (header.Kind=1UL && header.Flags &&& 2UL<>0UL && size>0 && offset>=0I && offset+bigint size<=bigint header.Size) "Pool exceeds allocated file-backed section"
                return section,address,size,header.Offset+int offset,symbol
            }
        let! pool = poolSymbol |> mapOption objectSymbol
        let! extraObjects = extraSymbols |> Set.toList |> mapList objectSymbol
        let! programAt = number 32 8 |> Result.bind index
        let! programWidth = number 54 2 |> Result.bind index
        let! programCount = number 56 2 |> Result.bind index
        do! require (programCount>0 && programCount<>65535 && programWidth>=56 && programCount<=bytes.Length/programWidth) "Unsupported ELF program table"
        do! bounds programAt (programWidth*programCount)
        let loadsAcc = ResizeArray<ObservedLoad>()
        for ordinal in 0..programCount-1 do
            let pos=programAt+ordinal*programWidth
            let! pType = number pos 4
            if pType=1UL then
                let! fileOffset = number (pos+8) 8 |> Result.bind index
                let! fileSize = number (pos+32) 8 |> Result.bind index
                do! bounds fileOffset fileSize
                let! memSizeRaw = number (pos+40) 8
                let memorySize=bigint memSizeRaw
                do! require (bigint fileSize<=memorySize) "Invalid ELF LOAD file/memory extent"
                let! vaddrRaw = number (pos+16) 8
                let! pFlags = number (pos+4) 4
                loadsAcc.Add {Address=bigint vaddrRaw;MemorySize=memorySize;Offset=bigint fileOffset;FileSize=bigint fileSize;Flags=pFlags}
        let loads = Seq.toList loadsAcc
        do! require (not loads.IsEmpty) "ELF has no LOAD evidence"
        let! selected =
            sections |> Array.indexed |> Array.toList |> chooseList (fun (ordinal,header) ->
                result {
                    let! isExtra =
                        if header.Kind=1UL && header.Flags &&& 2UL<>0UL && header.Size>0 then
                            result {
                                let! secName = name sections[names] header.Name
                                return extraSections.Contains secName || (extraObjects |> List.exists(fun (section,_,_,_,_) -> section=ordinal))
                            }
                        else Ok false
                    let isPoolOrAlloc =
                        match pool with
                        | Some(section,_,_,_,_) -> ordinal=section
                        | None -> header.Kind=1UL && header.Flags &&& 2UL<>0UL && header.Size>0
                    if isExtra || isPoolOrAlloc then return Some (ordinal, header)
                    else return None
                })
        do! require (not selected.IsEmpty) "ELF has no nonempty allocated byte section to account for"
        let! observed = selected |> mapList (fun (_,header) ->
            result {
                do! require (header.Size<=1048576) "Artifact section exceeds the admitted one-MiB Rocq byte-accounting budget"
                do! bounds header.Offset header.Size
                do! require (loads |> List.exists (fun load ->
                    load.Address<=header.Address && header.Address+bigint header.Size<=load.Address+load.MemorySize &&
                    load.Offset+header.Address-load.Address=bigint header.Offset && header.Address-load.Address+bigint header.Size<=load.FileSize))
                        "Allocated section has no complete file-backed LOAD correspondence"
                let! secName = name sections[names] header.Name
                return {Name=secName;Address=header.Address;Offset=header.Offset;Bytes=bytes[header.Offset..header.Offset+header.Size-1] |> Array.toList;Flags=header.Flags}
            })
        let! pool =
            pool |> mapOption (fun (section,address,size,offset,symbol) ->
                result {
                    let! secIdx = selected |> List.tryFindIndex (fun (ordinal,_) -> ordinal=section) |> needOption "Observed pool section was not selected"
                    return {Symbol=symbol;Section=secIdx;Address=address;Offset=offset;Size=size}
                })
        return {Sha256=sha bytes;Sections=observed;Loads=loads;Pool=pool;Needed=needed;Dynamic=dynamicSymbols;Symbols=staticSymbols}
    }
    |> Result.mapError (fun reason -> "Artifact ELF extraction: "+reason)

let observe path poolSymbol = observeSections Set.empty Set.empty path poolSymbol

/// The linked immutable object is checked separately from the stack snapshot;
/// a stack address is not a source global's ELF address.
let verifyImmutableSourceObject (source: EnvironmentArtifacts.SnapshotSourceObject) (image: ObservedImage) : Result<unit, string> =
    result {
        let! actual=image.Pool |> needOption "Runtime snapshot has no actual immutable ELF source object"
        do! require (actual.Symbol=source.Symbol && actual.Size=source.Bytes.Length) "Runtime snapshot ELF source identity or extent differs"
        let section=image.Sections[actual.Section]
        let offset=int(actual.Address-section.Address)
        do! require (offset>=0 && offset<=section.Bytes.Length-actual.Size) "Runtime snapshot ELF source exceeds its section"
        do! require ((section.Bytes |> List.skip offset |> List.take actual.Size)=source.Bytes) "Runtime snapshot ELF initializer bytes differ"
        do! require (source.Alignment>0 && actual.Address % bigint source.Alignment=0I) "Runtime snapshot ELF source alignment differs"
        do! require (section.Flags &&& 5UL=0UL) "Runtime snapshot ELF source section is writable or executable"
        let overlapping=image.Loads |> List.filter (fun load -> load.Address<actual.Address+bigint actual.Size && actual.Address<load.Address+load.MemorySize)
        do! require (not overlapping.IsEmpty && overlapping |> List.forall (fun load -> load.Flags &&& 7UL=4UL)) "Runtime snapshot ELF source load is writable or executable"
    }
    |> Result.mapError (fun reason -> "Runtime snapshot ELF source: "+reason)

/// Literal arrays share the selected immutable space with the string pool.
/// Charge all overlapping LOAD pages, including foreign bytes, to that budget.
let private elfArrayObjects (arrays:ArrayStorageArtifacts.Array list) (pool:StaticStringPool option) (image:ObservedImage) = result {
    if arrays.IsEmpty then return None else
    let! pool=pool |> needOption "ELF literal arrays require their shared immutable pool account."
    let! actualPool=image.Pool |> needOption "ELF literal arrays lost the immutable pool object."
    do! require (pool.Granularity>0 && arrays |> List.forall(fun array -> array.Space=pool.DeclarationNode && array.Capacity=pool.Capacity))
            "ELF literal arrays differ from their shared immutable space or capacity."
    let! objects=arrays |> mapList(fun array -> result {
        let! symbol=image.Symbols |> List.filter(fun row -> row.Name=array.Symbol) |> only "ELF literal array lacks one exact symbol."
        do! require (symbol.Binding=0uy && symbol.Kind=1uy && symbol.Visibility=0uy && not symbol.IsDynamic && symbol.Section>0)
                "ELF literal array is not a defined local object."
        let! section,ordinal =
            image.Sections |> List.indexed |> List.choose(fun (ordinal,section) ->
                if section.Address<=symbol.Value && symbol.Value+bigint symbol.Size<=section.Address+bigint section.Bytes.Length then Some(section,ordinal) else None)
            |> only "ELF literal array lacks one complete selected section."
        let actual={Symbol=symbol.Name;Section=ordinal;Address=symbol.Value;Size=symbol.Size;Offset=section.Offset+int(symbol.Value-section.Address)}
        let source : EnvironmentArtifacts.SnapshotSourceObject = {Site=array.Source.Site;Symbol=array.Symbol;Bytes=array.Bytes;Alignment=array.Source.Alignment}
        do! verifyImmutableSourceObject source {image with Pool=Some actual}
        return array,actual
    })
    let page=bigint pool.Granularity
    let pages address size = address/page*page,(address+size+page-1I)/page*page
    let objectsWithPool=actualPool::(objects |> List.map snd)
    let loads=image.Loads |> List.filter(fun load ->
        let first,last=pages load.Address load.MemorySize
        load.MemorySize>0I && objectsWithPool |> List.exists(fun value ->
            let sourceFirst,sourceLast=pages value.Address (bigint value.Size)
            first<sourceLast && sourceFirst<last))
    do! require (loads |> List.forall(fun load -> load.Flags &&& 7UL=4UL))
            "ELF immutable objects share a mapped page with a writable or executable LOAD."
    let intervals=loads |> List.map(fun load -> pages load.Address load.MemorySize) |> List.sort
    let _,charged=intervals |> List.fold(fun (ending,total) (first,last) -> max ending last,total+max 0I (last-max ending first)) (0I,0I)
    do! require (charged<=bigint pool.Capacity) "ELF arrays and pool exceed their shared immutable page budget."
    return Some(objects,charged,pool.Capacity)
}

let private safeComment (text:string) = text.Replace("(*","( *").Replace("*)","* )").Replace("\r"," ").Replace("\n"," ")

let private extents sourceRole arrays (image: ObservedImage) (commitments: BAREWire.Platform.WritableCommitment list) ordinal : Result<(string * int * int) list, RealizationError> =
    result {
        let section = image.Sections[ordinal]
        let owned =
            [ match image.Pool with
              | Some pool when pool.Section = ordinal -> yield sourceRole, int(pool.Address - section.Address), pool.Size
              | _ -> ()
              for index, (array: ArrayStorageArtifacts.Array) in List.indexed arrays do
                  if section.Name = WindowsStorage.arraySection index then yield "source_immutable_" + array.Symbol, 0, array.Bytes.Length
                  for symbol in image.Symbols do
                      if symbol.Name=array.Symbol && section.Address<=symbol.Value && symbol.Value+bigint symbol.Size<=section.Address+bigint section.Bytes.Length then
                          yield "source_immutable_" + array.Symbol, int(symbol.Value-section.Address), symbol.Size
              for commitment in commitments do
                  if commitment.Section = section.Name then
                      for object in commitment.Objects do
                          yield "source_writable_" + object.Name, int(bigint object.Address - section.Address), int object.Length ]
            |> List.sortBy (fun (_, offset, _) -> offset)
        let! ranges, ending = (([], 0), owned) ||> foldList (fun (ranges, ending) (role, offset, size) ->
            result {
                do! require (offset >= ending && size > 0 && offset <= section.Bytes.Length - size) "Source ELF extents overlap or exceed selected section"
                let next = [ if offset > ending then yield "trusted_foreign", ending, offset - ending
                             yield role, offset, size ]
                return ranges @ next, offset + size
            })
        return ranges @ [if ending < section.Bytes.Length then yield "trusted_foreign", ending, section.Bytes.Length - ending]
    }

let render formatName (plan:Plan) (image:ObservedImage) (commitments: BAREWire.Platform.WritableCommitment list) (lowered: EnvironmentArtifacts.LoweredEvidence option) (snapshotLowered: EnvironmentArtifacts.SnapshotLoweredEvidence option) : Result<string * string list, RealizationError> =
    result {
        let! arrayEvidence=if formatName="ELF" then elfArrayObjects plan.Arrays.Arrays plan.Pool image else Ok None
        let text=StringBuilder()
        let line (value:string)=text.AppendLine(value) |> ignore
        let bytes values=values |> List.map string |> String.concat "; "
        let lemma name proposition proof = line(sprintf "Lemma %s : %s." name proposition);line(sprintf "Proof. %s Qed." proof)
        let decimal (value:bigint)=number value
        line ("(* Current " + formatName + " facts and source-linked storage claims.")
        line "   Foreign extents are byte-accounted, not source-proved."
        line ("   Trusted: " + formatName + " extraction, compiler/backend realization, Rocq/kernel/stdlib,")
        line "   loader load bias/permissions and the declared external runtime."
        line "   Arithmetic/dimensional solver claims remain solver scope; no instruction equivalence is asserted. *)"
        line(sprintf "(* invocation %O; %s SHA256 %s *)" plan.Source.Evidence.Invocation formatName image.Sha256)
        line "From Stdlib Require Import ZArith Lia List."
        line "Import ListNotations. Open Scope Z_scope."
        let mutable theoremNames=[]
        let prove name proposition proof=lemma name proposition proof;theoremNames<-name::theoremNames
        let! scalarPlans = ScalarStorageArtifacts.prepareWithViews plan.Arrays.Views plan.Input
        for ordinal, scalar in List.indexed scalarPlans do
            let! region, placed =
                commitments |> List.collect (fun region -> region.Objects |> Array.toList |> List.map (fun object -> region, object))
                |> List.filter (fun (_, object) -> object.Name = scalar.Symbol) |> only "Scalar storage has no unique actual object"
            let! section = image.Sections |> List.filter (fun section -> section.Name = region.Section) |> only "Scalar writable region has no selected section bytes"
            let prefix = sprintf "scalar_storage_%d" ordinal
            prove (prefix + "_extent") (sprintf "%d = %d /\\ %d <= %d /\\ %d + %d <= %d + %d"
                placed.Length scalar.Entry.Bytes region.Address placed.Address placed.Address placed.Length region.Address region.UsedSize) "lia."
            prove (prefix + "_alignment") (sprintf "Z.modulo %d %d = 0" placed.Address scalar.Entry.Alignment) "vm_compute; reflexivity."
            prove (prefix + "_permissions") (sprintf "Z.land %d 7 = 3" section.Flags) "vm_compute; reflexivity."
            prove (prefix + "_capacity") (sprintf "0 <= %d /\\ %d <= %d /\\ %d <= %d"
                region.UsedSize region.UsedSize region.AllocationSize region.AllocationSize scalar.Entry.Space.Capacity) "lia."
        for ordinal, (_, entries) in scalarPlans |> List.groupBy (fun scalar -> scalar.Entry.SpaceNode) |> List.indexed do
            let regions = entries |> List.collect (fun scalar ->
                commitments |> List.filter (fun region -> region.Objects |> Array.exists (fun object -> object.Name = scalar.Symbol))) |> List.distinct
            prove (sprintf "scalar_space_%d_aggregate" ordinal)
                (sprintf "%d <= %d" (regions |> List.sumBy _.AllocationSize) entries.Head.Entry.Space.Capacity) "lia."
        for ordinal, (_, claim) in List.indexed plan.Claims do
            match claim with
            | ProgramScalar info ->
                match info.Body with
                | ObligationBody.ProgramInitializationOrder(initializer, count, uses) ->
                    let clauses = sprintf "0 <= %d /\\ %d < %d" initializer initializer count ::
                                  (uses |> List.map (fun useOrdinal -> sprintf "%d < %d /\\ %d <= %d" initializer useOrdinal useOrdinal count))
                    prove (sprintf "claim_%d" ordinal) (String.concat " /\\ " clauses) "lia."
                | _ -> return! Error "Unexpected scalar source order claim"
            | _ -> ()
        for ordinal,section in List.indexed image.Sections do
            let prefix=sprintf "section_%d" ordinal
            line(sprintf "(* %s section %s; source-owned extents and explicitly marked foreign complements follow. *)" formatName (safeComment section.Name))
            line(sprintf "Definition %s_address : Z := %s." prefix (decimal section.Address))
            line(sprintf "Definition %s_size : Z := %d." prefix section.Bytes.Length)
            line(sprintf "Definition %s_bytes : list Z := [%s]." prefix (bytes section.Bytes))
            let! ranges = extents (sourceExtentRole plan) plan.Arrays.Arrays image commitments ordinal
            let names=ranges |> List.mapi (fun index (role,offset,size) ->
                let name=sprintf "%s_extent_%d" prefix index
                line(sprintf "(* %s *)" role)
                line(sprintf "Definition %s_address : Z := %s." name (decimal(section.Address+bigint offset)))
                line(sprintf "Definition %s_size : Z := %d." name size)
                line(sprintf "Definition %s_bytes : list Z := [%s]." name (section.Bytes |> List.skip offset |> List.take size |> bytes))
                prove (name+"_bytes_length") (sprintf "Z.of_nat (length %s_bytes) = %s_size" name name) "reflexivity."
                name)
            prove (prefix+"_bytes_accounted") (sprintf "%s_bytes = %s" prefix (names |> List.map (fun name -> name+"_bytes") |> String.concat " ++ ")) "reflexivity."
            let tiles=[yield sprintf "%s_address = %s_address" names.Head prefix
                       for index in 1..names.Length-1 do yield sprintf "%s_address = %s_address + %s_size" names[index] names[index-1] names[index-1]
                       yield sprintf "%s_address + %s_size = %s_address + %s_size" (List.last names) (List.last names) prefix prefix]
            prove (prefix+"_tiled") (String.concat " /\\ " tiles) "repeat split; reflexivity."
            let! load =
                image.Loads
                |> List.tryFind (fun load ->
                    load.Address<=section.Address && section.Address+bigint section.Bytes.Length<=load.Address+load.MemorySize &&
                    load.Offset+section.Address-load.Address=bigint section.Offset && section.Address-load.Address+bigint section.Bytes.Length<=load.FileSize)
                |> needOption "Allocated section has no complete file-backed LOAD correspondence"
            prove (prefix+"_file_backed_load")
                (sprintf "%s <= %s /\\ %s + %d <= %s + %s /\\ %s + %s - %s = %d /\\ %s - %s + %d <= %s"
                    (decimal load.Address) (decimal section.Address) (decimal section.Address) section.Bytes.Length (decimal load.Address) (decimal load.MemorySize)
                    (decimal load.Offset) (decimal section.Address) (decimal load.Address) section.Offset (decimal section.Address) (decimal load.Address) section.Bytes.Length (decimal load.FileSize)) "lia."
        match plan.Pool,image.Pool with
        | Some pool,Some actual ->
            do! require (actual.Symbol=pool.Symbol) "Observed pool symbol differs from source inventory"
            let section=image.Sections[actual.Section]
            let relative=int(actual.Address-section.Address)
            let actualBytes=section.Bytes |> List.skip relative |> List.take actual.Size
            line(sprintf "Definition pool_address : Z := %s." (decimal actual.Address))
            line(sprintf "Definition pool_size : Z := %d." actual.Size)
            line(sprintf "Definition pool_bytes : list Z := [%s]." (bytes actualBytes))
            let numeric name proposition=prove name proposition "cbv [pool_address pool_size]; lia."
            prove "pool_bytes_correspond" (sprintf "pool_bytes = [%s]" (bytes pool.Bytes)) "reflexivity."
            numeric "pool_extent_corresponds" (sprintf "pool_size = %d" pool.Size)
            numeric "pool_within_section" (sprintf "%s <= pool_address /\\ pool_address + pool_size <= %s + %d" (decimal section.Address) (decimal section.Address) section.Bytes.Length)
            prove "pool_alignment" (sprintf "Z.modulo pool_address %d = 0" pool.Alignment) "vm_compute; reflexivity."
            prove "section_readonly" (sprintf "Z.land %d 5 = 0" section.Flags) "vm_compute; reflexivity."
            let overlapping=image.Loads |> List.filter (fun load -> load.Address<actual.Address+bigint actual.Size && actual.Address<load.Address+load.MemorySize)
            do! require (not overlapping.IsEmpty) "Pool lacks LOAD permission evidence"
            for ordinal,load in List.indexed overlapping do
                prove (sprintf "pool_load_%d_readonly" ordinal) (sprintf "Z.land %d 7 = 4" load.Flags) "vm_compute; reflexivity."
            for ordinal,(info,claim) in List.indexed plan.Claims do
                let name=sprintf "claim_%d" ordinal
                line(sprintf "(* source anchor %s; %s *)" (safeComment info.Id) (safeComment info.Source))
                let storage index=pool.Entries[index]
                match claim with
                | Storage index ->
                    let entry=storage index
                    numeric name (sprintf "%d = %d + 1 /\\ 0 <= %d /\\ %d + %d <= pool_size" entry.StorageLength entry.Length entry.Offset entry.Offset entry.StorageLength)
                | View index ->
                    let entry=storage index
                    numeric name (sprintf "0 <= %d /\\ %d < %d /\\ %d + %d <= pool_size" entry.Length entry.Length entry.StorageLength entry.Offset entry.Length)
                | Sentinel index ->
                    let entry=storage index
                    prove name (sprintf "nth %d pool_bytes 1 = 0" (entry.Offset+entry.Length)) "reflexivity."
                | UncountedTermination(index, len, noInteriorNul) ->
                    let entry=storage index
                    let interiorClauses =
                        if noInteriorNul then
                            [ for k in 0 .. len - 1 -> sprintf "nth %d pool_bytes 1 <> 0" (entry.Offset + k) ]
                        else []
                    let baseClause = sprintf "0 <= %d /\\ %d < %d /\\ %d + %d < pool_size /\\ nth %d pool_bytes 1 = 0" len len entry.StorageLength entry.Offset len (entry.Offset+len)
                    prove name (String.concat " /\\ " (baseClause :: interiorClauses)) "cbv [pool_size pool_bytes nth]; repeat split; try lia; try reflexivity; discriminate."
                | Layout ->
                    let clauses=[yield sprintf "0 <= %d /\\ %d <= pool_size /\\ pool_size <= %d" pool.UsedSize pool.UsedSize pool.Capacity
                                 for entry in pool.Entries do yield sprintf "0 <= %d /\\ %d + %d <= %d" entry.Offset entry.Offset entry.StorageLength pool.UsedSize
                                 for i in 0..pool.Entries.Length-1 do
                                     for j in i+1..pool.Entries.Length-1 do
                                         let left,right=pool.Entries[i],pool.Entries[j]
                                         yield sprintf "(%d + %d <= %d \\/ %d + %d <= %d)" left.Offset left.StorageLength right.Offset right.Offset right.StorageLength left.Offset]
                    numeric name (String.concat " /\\ " clauses)
                    prove (name+"_space_alignment") (sprintf "Z.modulo pool_address %d = 0" pool.SpaceAlignment) "vm_compute; reflexivity."
                    prove (name+"_granularity") (sprintf "Z.modulo pool_size %d = 0" pool.Granularity) "vm_compute; reflexivity."
                | Borrow origins ->
                    let clauses=origins |> List.map (fun origin ->
                        let entry=storage origin.Entry
                        sprintf "(0 <= %s /\\ %s = %s /\\ %s = %d /\\ %s < %d /\\ pool_address <= pool_address + %d /\\ pool_address + %d + %s <= pool_address + pool_size)"
                            (decimal origin.Count) (decimal origin.Count) (decimal origin.Extent) (decimal origin.Extent) entry.Length (decimal origin.Count) entry.StorageLength entry.Offset entry.Offset (decimal origin.Count))
                    numeric name (String.concat " /\\ " clauses)
                | Environment _ | CallableCell _ | ProgramScalar _ | Snapshot _ -> ()
        | None,Some _ when plan.Snapshot.IsSome || plan.CheckedText.IsSome -> ()
        | None,None when plan.CheckedText.IsSome ->
            line "(* The checked empty input has no ELF storage commitment; its source claims and exact typed/lowered zero-read account remain required. *)"
        | None,None -> line "(* Complete admitted inventory contains no required source memory artifact claim. All accounted bytes are foreign to that empty inventory. *)"
        | _ -> return! Error "Source and observed pool inventories differ"
        match arrayEvidence with
        | None -> ()
        | Some(objects,charged,capacity) ->
            for ordinal,(array,actual) in List.indexed objects do
                let section=image.Sections[actual.Section]
                let prefix=sprintf "elf_array_%d" ordinal
                prove (prefix+"_bytes")
                    (sprintf "([%s] : list Z) = [%s]" (bytes array.Bytes) (section.Bytes |> List.skip(int(actual.Address-section.Address)) |> List.take actual.Size |> bytes)) "reflexivity."
                prove (prefix+"_alignment") (sprintf "Z.modulo %s %d = 0" (decimal actual.Address) array.Source.Alignment) "vm_compute; reflexivity."
                prove (prefix+"_readonly") (sprintf "Z.land %d 5 = 0" section.Flags) "vm_compute; reflexivity."
            prove "elf_arrays_shared_page_capacity" (sprintf "%s <= %d" (decimal charged) capacity) "lia."
        let! ctSource = checkedTextSource plan
        do! ctSource |> iterOption (fun source ->
            result {
                do! verifyImmutableSourceObject source image |> need
                let actual=image.Pool.Value
                let section=image.Sections[actual.Section]
                prove "checked_text_source_bytes"
                    (sprintf "[%s] = [%s]" (bytes source.Bytes)
                        (section.Bytes |> List.skip(int(actual.Address-section.Address)) |> List.take actual.Size |> bytes)) "reflexivity."
                prove "checked_text_source_alignment"
                    (sprintf "Z.modulo %s %d = 0" (decimal actual.Address) source.Alignment) "vm_compute; reflexivity."
                prove "checked_text_source_readonly" (sprintf "Z.land %d 5 = 0" section.Flags) "vm_compute; reflexivity."
                prove "checked_text_source_extent"
                    (sprintf "%s <= %s /\\ %s + %d <= %s + %d" (decimal section.Address) (decimal actual.Address)
                        (decimal actual.Address) actual.Size (decimal section.Address) section.Bytes.Length) "lia."
                for ordinal,load in List.indexed (image.Loads |> List.filter (fun load ->
                    load.Address<actual.Address+bigint actual.Size && actual.Address<load.Address+load.MemorySize)) do
                    prove (sprintf "checked_text_source_load_%d_readonly" ordinal)
                        (sprintf "Z.land %d 7 = 4" load.Flags) "vm_compute; reflexivity."
                line "(* Checked-text source bytes have exact ELF correspondence. The named runtime validator remains an explicit trusted primitive; UTF-8 validity supplies no memory bound or stack address. *)"
            })
        match plan.Environment, lowered with
        | Some environment, Some observed ->
            do! require observed.NoRelease "Lowered environment has no closed no-release evidence"
            let objects = EnvironmentArtifacts.objects environment
            let actual symbol = commitments |> List.collect (fun commitment -> commitment.Objects |> Array.toList |> List.filter (fun object -> object.Name = symbol) |> List.map (fun object -> commitment, object)) |> only "Environment has no unique actual ELF object"
            for ordinal, object in List.indexed objects do
                let! region, placed = actual object.Symbol
                let entry = object.Entry
                let name = sprintf "environment_%d" ordinal
                prove (name + "_extent") (sprintf "%d = %d /\\ %d <= %d /\\ %d + %d <= %d + %d" placed.Length entry.Bytes region.Address placed.Address placed.Address placed.Length region.Address region.UsedSize) "lia."
                prove (name + "_alignment") (sprintf "Z.modulo %d %d = 0" placed.Address entry.Alignment) "vm_compute; reflexivity."
                prove (name + "_program_region") (sprintf "0 <= %d /\\ %d <= %d /\\ %d <= %d" region.UsedSize region.UsedSize region.AllocationSize region.AllocationSize entry.Space.Capacity) "lia."
                prove (name + "_granularity") (sprintf "Z.modulo %d %d = 0 /\\ Z.modulo %d %d = 0" region.AllocationSize entry.Space.Granularity region.Address entry.Space.Alignment) "vm_compute; split; reflexivity."
                let! section = image.Sections |> List.filter (fun section -> section.Name = region.Section) |> only "Source writable region has no selected section bytes"
                prove (name + "_writable_section") (sprintf "Z.land %d 7 = 3" section.Flags) "vm_compute; reflexivity."
                let overlaps = image.Loads |> List.filter (fun load -> load.Address < bigint placed.Address + bigint placed.Length && bigint placed.Address < load.Address + load.MemorySize)
                do! require (not overlaps.IsEmpty) "Writable environment has no actual load mapping"
                for index, load in List.indexed overlaps do
                    prove (sprintf "%s_load_%d" name index) (sprintf "Z.land %d 7 = 6" load.Flags) "vm_compute; reflexivity."
            for i in 0 .. objects.Length - 1 do
                for j in i + 1 .. objects.Length - 1 do
                    let! _, left = actual objects[i].Symbol
                    let! _, right = actual objects[j].Symbol
                    prove (sprintf "environment_%d_%d_distinct" i j) (sprintf "%d + %d <= %d \\/ %d + %d <= %d" left.Address left.Length right.Address right.Address right.Length left.Address) "lia."
            for ordinal, (_, claim) in List.indexed plan.Claims do
                match claim with
                | Environment info ->
                    let name = sprintf "claim_%d" ordinal
                    let! clauses =
                        match info.Body with
                        | ObligationBody.ContinuationLayout(slots, extent, _) ->
                            result {
                                let slotClauses = [ for offset, bytes, _ in slots do yield sprintf "0 <= %d /\\ %d + %d <= %d" offset offset bytes extent ]
                                let! objClauses = objects |> mapList (fun object ->
                                    result {
                                        let! _, placed = actual object.Symbol
                                        return sprintf "%d = %d" extent placed.Length
                                    })
                                return slotClauses @ objClauses
                            }
                        | ObligationBody.EnvironmentStorageReservation _ ->
                            result {
                                let! object = objects |> List.filter (fun object -> object.Reservation = info) |> only "Reservation lost its actual object"
                                let! region, placed = actual object.Symbol
                                return [sprintf "%d = %d /\\ %d <= %d" placed.Length object.Entry.Bytes region.AllocationSize object.Entry.Space.Capacity]
                            }
                        | ObligationBody.ProgramInitializationOrder(initializer, count, uses) ->
                            Ok [yield sprintf "0 <= %d /\\ %d < %d" initializer initializer count
                                for phase in uses do yield sprintf "%d < %d /\\ %d <= %d" initializer phase phase count
                                for call in observed.Calls do
                                    if (EnvironmentArtifacts.calls environment |> List.tryFind (fun source -> NodeId.value source.Site = call.Site) |> Option.exists (fun source -> call.Function = source.Function)) &&
                                       (objects |> List.exists (fun object -> NodeId.value object.Call = call.Site)) then
                                        yield sprintf "%d < %d" call.Instruction observed.StartupEntry
                                yield sprintf "%d < %d" observed.FactoryStore observed.FactoryReturn]
                        | _ -> Error "Unexpected admitted environment artifact claim"
                    prove name (String.concat " /\\ " clauses) "lia."
                | _ -> ()
            line "(* Program residence/no release: source StaticLifetime and exact owned ELF globals; copied scalar fields retain no storage references. *)"
            line "(* Actual linker-input LLVM pointer uses are closed to checked constructors, descriptor returns and reads; factory result descriptors have no consumers. Loader/process lifetime and backend instruction semantics remain assumptions. *)"
        | None, None -> ()
        | _ -> return! Error "Required environment has no exact current linker-input evidence"
        match plan.Snapshot,snapshotLowered with
        | Some snapshot,Some(EnvironmentArtifacts.StaticSnapshotEvidence observed) ->
            let! source=EnvironmentArtifacts.snapshotSource snapshot |> needOption "Static snapshot lacks its immutable source object"
            let! identity=EnvironmentArtifacts.snapshotIdentity snapshot |> needOption "Static snapshot lacks its concrete identity"
            do! verifyImmutableSourceObject source image |> need
            do! require (observed.ClosedPointers && observed.Count=identity.Count && observed.Function=identity.Function &&
                         observed.SourceBytesSha256=sha(List.toArray source.Bytes)) "Runtime snapshot lacks exact current lowered source correspondence"
            let actual=image.Pool.Value
            let section=image.Sections[actual.Section]
            prove "snapshot_source_bytes" (sprintf "[%s] = [%s]" (bytes source.Bytes) (section.Bytes |> List.skip(int(actual.Address-section.Address)) |> List.take actual.Size |> bytes)) "reflexivity."
            prove "snapshot_source_alignment" (sprintf "Z.modulo %s %d = 0" (decimal actual.Address) source.Alignment) "vm_compute; reflexivity."
            prove "snapshot_source_readonly" (sprintf "Z.land %d 5 = 0" section.Flags) "vm_compute; reflexivity."
            prove "snapshot_source_extent" (sprintf "%s <= %s /\\ %s + %d <= %s + %d" (decimal section.Address) (decimal actual.Address) (decimal actual.Address) actual.Size (decimal section.Address) section.Bytes.Length) "lia."
            for ordinal,load in List.indexed (image.Loads |> List.filter (fun load -> load.Address<actual.Address+bigint actual.Size && actual.Address<load.Address+load.MemorySize)) do
                prove (sprintf "snapshot_source_load_%d_readonly" ordinal) (sprintf "Z.land %d 7 = 4" load.Flags) "vm_compute; reflexivity."
            prove "snapshot_count_extent" (sprintf "0 < %d /\\ %d = %d" identity.Count identity.Count source.Bytes.Length) "lia."
            prove "snapshot_copy_index_bounds" (sprintf "forall i : Z, 0 <= i /\\ i < %d -> 0 <= i /\\ i + 1 <= %d" identity.Count identity.Count) "intros; lia."
            prove "snapshot_observed_order" (sprintf "%d < %d /\\ %d < %d /\\ %d < %d" observed.Initialization observed.Read observed.Read observed.Copy observed.Copy observed.Increment) "lia."
            line "(* Immutable source bytes have exact ELF correspondence; stack storage has no assigned ELF address. *)"
        | Some snapshot,Some(EnvironmentArtifacts.DynamicSnapshotEvidence observed) ->
            let! source,view,copy,allocation,write,functionName,minimum,maximum =
                EnvironmentArtifacts.snapshotDynamicFacts snapshot |> needOption "Dynamic snapshot lacks its original source account"
            do! require (observed.ClosedPointers && observed.Source=NodeId.value source && observed.View=NodeId.value view &&
                         observed.CopySite=NodeId.value copy && observed.AllocationSite=NodeId.value allocation &&
                         observed.WriteSite=NodeId.value write && observed.Function=functionName &&
                         observed.Minimum=minimum && observed.Maximum=maximum)
                    "Dynamic snapshot lacks exact current lowered source correspondence"
            prove "snapshot_conditional_copy_bounds"
                (sprintf "forall n i : Z, %s <= n /\\ n <= %s /\\ 0 <= i /\\ i < n -> 0 <= i /\\ i + 1 <= n" (number minimum) (number maximum)) "intros; lia."
            line "(* Dynamic count is the observed formal-selected SSA, never its upper endpoint. Zero-fill, independent copy, loop exits and pointer closure are structural LLVM checks; conditional arithmetic is not execution equivalence. *)"
        | None,None -> ()
        | _ -> return! Error "Required runtime snapshot lacks exact current linker-input evidence"
        if plan.Snapshot.IsSome then
            for ordinal,(_,claim) in List.indexed plan.Claims do
                match claim with
                | Snapshot info ->
                    let! proposition=
                        match info.Body with
                        | ObligationBody.ContinuationLayout(slots,extent,alignment) ->
                            let power value =
                                [0..30] |> List.map (fun exponent -> sprintf "%d = %s" value (number(1I <<< exponent)))
                                |> String.concat " \\/ " |> sprintf "(%s)"
                            let rounded endpoint required =
                                let divisor=max 1 required
                                sprintf "((%d + %d - 1) / %d) * %d" endpoint divisor divisor divisor
                            let previous=0::(slots |> List.map (fun (offset,size,_) -> offset+size))
                            [ yield sprintf "0 <= %d /\\ 1 <= %d" extent alignment
                              yield power alignment
                              for ordinal,(offset,size,align) in List.indexed slots do
                                  let divisor=max 1 align
                                  yield sprintf "0 <= %d /\\ 0 < %d /\\ %d + %d <= %d /\\ %d <= %d" offset size offset size extent align alignment
                                  yield power align
                                  yield sprintf "Z.modulo %d %d = 0 /\\ Z.modulo %d %d = 0" offset divisor alignment divisor
                                  yield sprintf "%d = %s" offset (rounded previous[ordinal] align)
                              yield (sprintf "%d = 1" alignment :: (slots |> List.map (fun (_,_,required) -> sprintf "%d = %d" alignment required))) |> String.concat " \\/ " |> sprintf "(%s)"
                              yield sprintf "%d = %s" extent (rounded (List.last previous) alignment)
                              for ordinal,(left,size,_) in List.indexed slots do
                                  for right,otherSize,_ in List.skip (ordinal+1) slots do
                                      yield sprintf "(%d + %d <= %d \\/ %d + %d <= %d)" left size right right otherSize left ]
                            |> String.concat " /\\ "
                            |> Ok
                        | ObligationBody.CapacityFits(count,capacity) -> Ok (sprintf "%d <= %d" count capacity)
                        | ObligationBody.InputBufferBound(count,capacity) -> Ok (sprintf "%d <= %d" count capacity)
                        | _ -> Error "Unexpected admitted runtime snapshot claim"
                    prove (sprintf "claim_%d" ordinal) proposition "vm_compute; intuition congruence."
                | _ -> ()
            line "(* Snapshot geometry is finite arithmetic. Instruction ordinal inequalities do not prove instruction equivalence. *)"
        for name in List.rev theoremNames do line("Print Assumptions "+name+".")
        return text.ToString(),List.rev theoremNames
    }

let private run owner executable arguments =
    result {
        let request =
            { Composer.Hosting.ToolRequest.create executable arguments with
                Environment = Composer.Hosting.ProofTools.environment executable
                TimeoutMilliseconds = Some 30000 }
        let! output = Composer.Hosting.Tool.runSynchronously owner request |> need
        do! require (output.ExitCode=0) (sprintf "%s exited %d: %s%s" executable output.ExitCode output.StandardOutput output.StandardError)
        return output.StandardOutput,output.StandardError
    }

let private identify owner (executable:string) arguments =
    result {
        let! path = Composer.Hosting.ProofTools.resolve executable |> need
        let! path = ioOp (fun () ->
            let file=FileInfo path
            let target=file.ResolveLinkTarget true
            if isNull target then file.FullName else target.FullName)
        let! hash = fileHash path
        let! version,_=run owner path ["--version"]
        let! currentHash = fileHash path
        do! require (not(String.IsNullOrWhiteSpace version) && currentHash=hash) "Proof executable changed while identifying its version"
        return {Executable=path;Sha256=hash;Version=version.Trim();Arguments=arguments}
    }

type CheckedRocq = {
    Tool:ProofTool; SourcePath:string; ObjectPath:string; SourceSha256:string; ObjectSha256:string
    StandardOutput:string; StandardError:string
}

/// A generated file or an old .vo is never a successful checker result.
let checkWithOwner owner executable (directory:string) (proof:string) : Result<CheckedRocq,string> =
    result {
        do! require (not (String.IsNullOrWhiteSpace directory) && directory.IndexOf('\000') < 0) "Rocq artifact directory path is invalid"
        let! path, compiled = ioOp (fun () ->
            Directory.CreateDirectory directory |> ignore
            let path=Path.GetFullPath(Path.Combine(directory,"MemoryMap.v"))
            let compiled=Path.ChangeExtension(path,".vo")
            File.Delete compiled
            File.WriteAllText(path,proof,UTF8Encoding(false))
            path, compiled)
        let mutable succeeded = false
        let mutable cleanupResult = Ok ()
        let runResult =
            try
                result {
                    let! hash = fileHash path
                    let! tool=identify owner executable ["compile";path]
                    let! toolHashBefore = fileHash tool.Executable
                    do! require (toolHashBefore=tool.Sha256) "Rocq executable changed before checking"
                    let! output,errors=run owner tool.Executable tool.Arguments
                    do! ioOp (fun () ->
                        File.WriteAllText(Path.Combine(directory,"rocq.stdout"),output)
                        File.WriteAllText(Path.Combine(directory,"rocq.stderr"),errors))
                    let! toolHashAfter = fileHash tool.Executable
                    let! pathHashAfter = fileHash path
                    do! require (toolHashAfter=tool.Sha256 && pathHashAfter=hash) "Rocq executable or generated proof changed while checking"
                    let! existsAndNonEmpty = ioOp (fun () -> File.Exists compiled && FileInfo(compiled).Length>0L)
                    do! require existsAndNonEmpty "Rocq did not produce a fresh checked object"
                    let! objectHash = fileHash compiled
                    succeeded <- true
                    return {Tool=tool;SourcePath=path;ObjectPath=compiled;SourceSha256=hash;ObjectSha256=objectHash;StandardOutput=output;StandardError=errors}
                }
            finally
                if not succeeded then
                    cleanupResult <- ioOp (fun () -> File.Delete compiled)
        match runResult, cleanupResult with
        | Ok checkedRocq, Ok () -> return checkedRocq
        | Error err, Ok () -> return! Error err
        | Ok _, Error cleanupErr -> return! Error cleanupErr
        | Error err, Error cleanupErr -> return! Error (err + "; compiled object cleanup failed: " + cleanupErr)
    }
    |> Result.mapError (fun reason -> "Required Rocq artifact proof: "+reason)

type ArtifactClaimEvidence = { Anchor:string; Source:string; Theorem:string }
type ArtifactOriginEvidence = { Site:int; Origin:int; Entry:int; Count:string; Extent:string; Anchor:string }
/// One omission relation of ordinary demand, preserving whether its boundary is
/// a positioned call argument or an unentered binding initializer.
type OmissionEvidence = { Site:int; Origin:OrdinaryOmissionOrigin; Actual:int }
/// A literal whose storage row states that its storage was not materialized, the
/// premise the row states (the omission relations under which no demanded position
/// reads it) and the anchors of the literal proofs that name it. A proof has an
/// artifact claim only through a materialized literal of the same text.
type UnmaterializedLiteralEvidence = { Literal:int; Anchors:string array; Omissions:OmissionEvidence array }
type ForeignExtentEvidence = { Section:string; Role:string; Address:string; Size:int; BytesSha256:string }
type WritableEnvironmentEvidence = {
    Allocation: int; Binding: int; Symbol: string; Section: string; Address: int64
    Bytes: int; Alignment: int; Space: string; ReservationAnchor: string
}
type RuntimeSnapshotEvidence = {
    Source: int; Symbol: string; Address: string; BytesSha256: string; Alignment: int
    View: int; Allocation: int; Copy: int; IndexCell: int; Count: int64
    ConsumedAnchors: string array
}
/// A named runtime primitive is part of the trusted base, not a solver theorem.
/// The containing receipt binds these occurrences to the producer and artifact.
type TrustedUtf8ValidatorEvidence = {
    Site: int; Snapshot: int; Copy: int; Allocation: int option; Outcome: int
    Validator: string
}
type ArtifactReceipt = {
    Invocation:Guid
    Stage:string
    Scope:string
    ArtifactSha256:string
    PortableMlirSha256:string option
    RuntimeMlirSha256:string
    SourceQuerySha256:string
    MlirInputSha256:string
    MlirQuerySha256:string
    SourceEvidence:ProofStageEvidence
    SourcePremises:ProofStageEvidence list
    SourceNonVacuity:ProofStageEvidence list
    MlirEvidence:ProofStageEvidence
    MlirPremises:ProofStageEvidence list
    MlirNonVacuity:ProofStageEvidence list
    ComposerSha256:string
    CcsSha256:string
    Rocq:CheckedRocq
    Claims:ArtifactClaimEvidence array
    Origins:ArtifactOriginEvidence array
    SolverOnlyAnchors:string array
    UnmaterializedLiterals:UnmaterializedLiteralEvidence array
    ForeignExtents:ForeignExtentEvidence array
    Theorems:string array
    Assumptions:string array
    TrustedUtf8Validators: TrustedUtf8ValidatorEvidence array
    CheckedTexts: EnvironmentArtifacts.CheckedTextLoweredEvidence array
    WritableEnvironments: WritableEnvironmentEvidence array
    WritableRegions: BAREWire.Platform.WritableCommitment array
    LoweredEnvironments: EnvironmentArtifacts.LoweredEvidence array
    RuntimeSnapshots: RuntimeSnapshotEvidence array
    LoweredSnapshots: EnvironmentArtifacts.SnapshotLoweredEvidence array
    NativeEntries: EnvironmentArtifacts.NativeEntryLoweredEvidence array
    ClosedCallbacks: EnvironmentArtifacts.ClosedCallbackEvidence array
    OptionalAbsences: EnvironmentArtifacts.OptionalAbsenceEvidence array
    Resources: EnvironmentArtifacts.ResourceEvidence array
    WritableBuffers: EnvironmentArtifacts.WritableBufferEvidence array
    BoundaryBuffers: EnvironmentArtifacts.BoundaryBufferEvidence array
}

let encodeOmissionEvidence (value: OmissionEvidence) =
    let origin =
        match value.Origin with
        | OrdinaryOmissionOrigin.CallArgument ordinal ->
            J.object [ "Kind", J.text "CallArgument"; "Ordinal", J.integer ordinal ]
        | OrdinaryOmissionOrigin.BindingInitializer ->
            J.object [ "Kind", J.text "BindingInitializer" ]
    J.object [ "Site", J.integer value.Site; "Origin", origin; "Actual", J.integer value.Actual ]

/// The receipt preserves the same finite observation rechecked by the artifact stage.
let encodeWritableBufferEvidence (buffer: EnvironmentArtifacts.WritableBufferEvidence) =
    let caller =
        match buffer.Caller with
        | EnvironmentArtifacts.ProbeEvidence probe ->
            [
                "Profile", J.text "Probe"
                "ReadSite", J.integer probe.ReadSite
                "ReadIndex", J.int64 probe.ReadIndex
                "ComparedByte", J.int64 probe.ComparedByte
                "Read", J.integer probe.Read
                "Comparison", J.integer probe.Comparison
            ]
        | EnvironmentArtifacts.PrefixEvidence prefix ->
            [
                "Profile", J.text "Prefix"
                "Prefix",
                J.object
                    [
                        "CopySite", J.integer prefix.CopySite
                        "AllocationSite", J.integer prefix.AllocationSite
                        "LengthSite", J.integer prefix.LengthSite
                        "Allocation", J.integer prefix.Allocation
                        "IndexCell", J.integer prefix.IndexCell
                        "Initialization", J.integer prefix.Initialization
                        "LoopHeader", J.integer prefix.LoopHeader
                        "LoopExit", J.integer prefix.LoopExit
                        "Read", J.integer prefix.Read
                        "Copy", J.integer prefix.Copy
                        "Increment", J.integer prefix.Increment
                        "Length", J.integer prefix.Length
                        "Coverage", J.list J.text prefix.Coverage
                        "RefinedCoverage", J.text prefix.RefinedCoverage
                        "CountValue", J.integer prefix.CountValue
                        "CountBits", J.integer prefix.CountBits
                        "CountAdaptation", J.optional J.integer prefix.CountAdaptation
                    ]
            ]

    J.object (
        caller
        @ [
            "CallSite", J.integer buffer.CallSite
            "Declaration", J.integer buffer.Declaration
            "AllocationSite", J.integer buffer.AllocationSite
            "Function", J.text buffer.Function
            "Symbol", J.text buffer.Symbol
            "BitcodeSha256", J.text buffer.BitcodeSha256
            "DataLayout", J.text buffer.DataLayout
            "Capacity", J.integer (int buffer.Capacity)
            "Count", J.integer (int buffer.Count)
            "Allocation", J.integer buffer.Allocation
            "IndexCell", J.integer buffer.IndexCell
            "Initialization", J.integer buffer.Initialization
            "Fill", J.integer buffer.Fill
            "LoopHeader", J.integer buffer.LoopHeader
            "LoopExit", J.integer buffer.LoopExit
            "NativeCall", J.integer buffer.NativeCall
            "CountCoverage", J.text buffer.CountCoverage
            "StorageCoverage", J.text buffer.StorageCoverage
            "BufferParameter", J.integer buffer.BufferParameter
            "CountParameter", J.integer buffer.CountParameter
            "Fd",
            J.optional
                (fun (fd: EnvironmentArtifacts.WritableBufferScalarEvidence) ->
                    J.object
                        [
                            "Ordinal", J.integer fd.Ordinal
                            "Source", J.integer (NodeId.value fd.Source)
                            "LogicalBits", J.integer fd.LogicalBits
                            "AbiBits", J.integer fd.AbiBits
                            "Value", J.int64 fd.Value
                            "Adaptation",
                            J.optional
                                (fun (meet: Meet) ->
                                    J.object
                                        [
                                            "Consumer", J.integer (NodeId.value meet.Consumer)
                                            "Operand", J.integer (NodeId.value meet.Operand)
                                            "From", J.integer meet.From
                                            "To", J.integer meet.To
                                            "Kind", J.text (string meet.Adapt)
                                        ])
                                fd.Adaptation
                        ])
                buffer.Fd
            "Result",
            J.optional
                (fun (result: EnvironmentArtifacts.WritableBufferResultEvidence) ->
                    J.object
                        [
                            "Hypothesis",
                            J.object
                                [
                                    "Identity", J.text result.Hypothesis.Identity
                                    "Version", J.text result.Hypothesis.Version
                                    "Source", J.text result.Hypothesis.Source
                                ]
                            "Coverage", J.list J.text result.Coverage
                            "LogicalBits", J.integer result.LogicalBits
                            "ObservedBits", J.integer result.ObservedBits
                            "LogicalAdaptation", J.integer result.LogicalAdaptation
                            "ZeroAdaptation", J.optional J.integer result.ZeroAdaptation
                            "NegativeComparison", J.integer result.NegativeComparison
                            "ZeroComparison", J.integer result.ZeroComparison
                            "NegativeBranch", J.integer result.NegativeBranch
                            "ZeroBranch", J.integer result.ZeroBranch
                            "PositiveEntry", J.integer result.PositiveEntry
                            "ByteResult", J.optional J.integer result.ByteResult
                            "ZeroResult", J.integer result.ZeroResult
                            "Result", J.integer result.Result
                        ])
                buffer.Result
            "Hypothesis",
            J.object
                [
                    "Identity", J.text buffer.Hypothesis.Identity
                    "Version", J.text buffer.Hypothesis.Version
                    "Source", J.text buffer.Hypothesis.Source
                ]
            "ClosedPointers", J.boolean buffer.ClosedPointers
            "CheckerSha256", J.text buffer.CheckerSha256
            "ObserverLibrarySha256", J.text buffer.ObserverLibrarySha256
        ]
    )

let encodeReceipt (value: ArtifactReceipt) =
    let rocq (value: CheckedRocq) =
        J.object [ "Tool", Core.ProofEvidenceJson.tool value.Tool; "SourcePath", J.text value.SourcePath
                   "ObjectPath", J.text value.ObjectPath; "SourceSha256", J.text value.SourceSha256
                   "ObjectSha256", J.text value.ObjectSha256; "StandardOutput", J.text value.StandardOutput
                   "StandardError", J.text value.StandardError ]
    let claim (value: ArtifactClaimEvidence) =
        J.object [ "Anchor", J.text value.Anchor; "Source", J.text value.Source; "Theorem", J.text value.Theorem ]
    let origin (value: ArtifactOriginEvidence) =
        J.object [ "Site", J.integer value.Site; "Origin", J.integer value.Origin; "Entry", J.integer value.Entry
                   "Count", J.text value.Count; "Extent", J.text value.Extent; "Anchor", J.text value.Anchor ]
    let literal (value: UnmaterializedLiteralEvidence) =
        J.object [ "Literal", J.integer value.Literal; "Anchors", J.array J.text value.Anchors
                   "Omissions", J.array encodeOmissionEvidence value.Omissions ]
    let foreign (value: ForeignExtentEvidence) =
        J.object [ "Section", J.text value.Section; "Role", J.text value.Role; "Address", J.text value.Address
                   "Size", J.integer value.Size; "BytesSha256", J.text value.BytesSha256 ]
    let environment (value: WritableEnvironmentEvidence) =
        J.object [ "Allocation", J.integer value.Allocation; "Binding", J.integer value.Binding; "Symbol", J.text value.Symbol
                   "Section", J.text value.Section; "Address", J.int64 value.Address; "Bytes", J.integer value.Bytes
                   "Alignment", J.integer value.Alignment; "Space", J.text value.Space; "ReservationAnchor", J.text value.ReservationAnchor ]
    let call (value: EnvironmentArtifacts.LoweredCall) =
        J.object [ "Site", J.integer value.Site; "Function", J.text value.Function; "Instruction", J.integer value.Instruction
                   "Callee", J.text value.Callee; "Allocation", J.text value.Allocation; "Scalar", J.bigint value.Scalar ]
    let lowered (value: EnvironmentArtifacts.LoweredEvidence) =
        J.object [ "BitcodeSha256", J.text value.BitcodeSha256; "DataLayout", J.text value.DataLayout
                   "Calls", J.array call value.Calls; "FactoryStore", J.integer value.FactoryStore
                   "FactoryReturn", J.integer value.FactoryReturn; "ImplementationReads", J.array J.integer value.ImplementationReads
                   "StartupEntry", J.integer value.StartupEntry; "NoRelease", J.boolean value.NoRelease ]
    let snapshot (value: RuntimeSnapshotEvidence) =
        J.object [ "Source", J.integer value.Source; "Symbol", J.text value.Symbol; "Address", J.text value.Address
                   "BytesSha256", J.text value.BytesSha256; "Alignment", J.integer value.Alignment
                   "View", J.integer value.View; "Allocation", J.integer value.Allocation; "Copy", J.integer value.Copy
                   "IndexCell", J.integer value.IndexCell; "Count", J.int64 value.Count; "ConsumedAnchors", J.array J.text value.ConsumedAnchors ]
    let loweredSnapshot = function
      | EnvironmentArtifacts.StaticSnapshotEvidence value ->
        J.object [ "BitcodeSha256", J.text value.BitcodeSha256; "DataLayout", J.text value.DataLayout
                   "CheckerSha256", J.text value.CheckerSha256; "ObserverLibrarySha256", J.text value.ObserverLibrarySha256
                   "SourceBytesSha256", J.text value.SourceBytesSha256; "Function", J.text value.Function
                   "Allocation", J.integer value.Allocation; "IndexCell", J.integer value.IndexCell
                   "Initialization", J.integer value.Initialization; "LoopHeader", J.integer value.LoopHeader
                   "Read", J.integer value.Read; "Copy", J.integer value.Copy; "Increment", J.integer value.Increment
                   "LoopExit", J.integer value.LoopExit; "Write", J.integer value.Write
                   "Count", J.int64 value.Count; "ClosedPointers", J.boolean value.ClosedPointers ]
      | EnvironmentArtifacts.DynamicSnapshotEvidence value ->
        J.object [ "Profile", J.text "dynamic-zero-create"; "BitcodeSha256", J.text value.BitcodeSha256
                   "DataLayout", J.text value.DataLayout; "Function", J.text value.Function
                   "CheckerSha256", J.text value.CheckerSha256; "ObserverLibrarySha256", J.text value.ObserverLibrarySha256
                   "Source", J.integer value.Source; "View", J.integer value.View; "CopySite", J.integer value.CopySite
                   "AllocationSite", J.integer value.AllocationSite; "WriteSite", J.integer value.WriteSite
                   "Minimum", J.text (string value.Minimum); "Maximum", J.text (string value.Maximum)
                   "CountPhi", J.integer value.CountPhi; "TruePredecessor", J.integer value.TruePredecessor
                   "FalsePredecessor", J.integer value.FalsePredecessor; "TrueCount", J.int64 value.TrueCount; "FalseCount", J.int64 value.FalseCount
                   "SourceAllocation", J.integer value.SourceAllocation; "Allocation", J.integer value.Allocation
                   "FillIndexCell", J.integer value.FillIndexCell; "CopyIndexCell", J.integer value.CopyIndexCell
                   "FillInitialization", J.integer value.FillInitialization; "CopyInitialization", J.integer value.CopyInitialization
                   "FillHeader", J.integer value.FillHeader; "CopyHeader", J.integer value.CopyHeader
                   "Fill", J.integer value.Fill; "Read", J.integer value.Read; "Copy", J.integer value.Copy
                   "FillIncrement", J.integer value.FillIncrement; "CopyIncrement", J.integer value.CopyIncrement
                   "FillExit", J.integer value.FillExit; "CopyExit", J.integer value.CopyExit; "Write", J.integer value.Write
                   "ClosedPointers", J.boolean value.ClosedPointers ]
    let nativeEntry (value: EnvironmentArtifacts.NativeEntryLoweredEvidence) =
        J.object [ "BitcodeSha256",J.text value.BitcodeSha256; "DataLayout",J.text value.DataLayout
                   "Symbol",J.text value.Symbol; "Binding",J.integer value.Binding; "Formation",J.integer value.Formation
                   "Loading",J.text value.Loading; "LoadingVersion",J.text value.LoadingVersion; "LoadingSource",J.text value.LoadingSource
                   "Import",J.text value.Import; "Startup",J.text value.Startup; "Store",J.integer value.Store; "EntryCall",J.integer value.EntryCall
                   "ClosedStorage",J.boolean value.ClosedStorage
                   "HelperCalls",J.array (fun (call:EnvironmentArtifacts.NativeEntryHelperCall) -> J.object ["Site",J.integer(NodeId.value call.Site);"Caller",J.text call.Caller;"Callee",J.text call.Callee;"Instruction",J.integer call.Position]) value.HelperCalls
                   "Reads", J.array (fun (read:EnvironmentArtifacts.NativeEntryLoweredRead) ->
                       J.object ["Site",J.integer read.Site;"Function",J.text read.Function;"Read",J.integer read.Read;"Calls",J.array J.integer read.Calls]) value.Reads ]
    J.object [ "Invocation", J.guid value.Invocation; "Stage", J.text value.Stage; "Scope", J.text value.Scope
               "ArtifactSha256", J.text value.ArtifactSha256; "PortableMlirSha256", J.optional J.text value.PortableMlirSha256
               "RuntimeMlirSha256", J.text value.RuntimeMlirSha256; "SourceQuerySha256", J.text value.SourceQuerySha256
               "MlirInputSha256", J.text value.MlirInputSha256; "MlirQuerySha256", J.text value.MlirQuerySha256
               "SourceEvidence", Core.ProofEvidenceJson.stage value.SourceEvidence
               "SourcePremises", J.list Core.ProofEvidenceJson.stage value.SourcePremises
               "SourceNonVacuity", J.list Core.ProofEvidenceJson.stage value.SourceNonVacuity
               "MlirEvidence", Core.ProofEvidenceJson.stage value.MlirEvidence
               "MlirPremises", J.list Core.ProofEvidenceJson.stage value.MlirPremises
               "MlirNonVacuity", J.list Core.ProofEvidenceJson.stage value.MlirNonVacuity
               "ComposerSha256", J.text value.ComposerSha256; "CcsSha256", J.text value.CcsSha256; "Rocq", rocq value.Rocq
               "Claims", J.array claim value.Claims; "Origins", J.array origin value.Origins
               "SolverOnlyAnchors", J.array J.text value.SolverOnlyAnchors; "UnmaterializedLiterals", J.array literal value.UnmaterializedLiterals
               "ForeignExtents", J.array foreign value.ForeignExtents; "Theorems", J.array J.text value.Theorems
               "Assumptions", J.array J.text value.Assumptions
               "TrustedUtf8Validators", J.array (fun (validator: TrustedUtf8ValidatorEvidence) ->
                   J.object ["Site",J.integer validator.Site; "Snapshot",J.integer validator.Snapshot
                             "Copy",J.integer validator.Copy; "Allocation",J.optional J.integer validator.Allocation
                             "Outcome",J.integer validator.Outcome; "Validator",J.text validator.Validator]) value.TrustedUtf8Validators
               "CheckedTexts", J.array (fun (checkedText:EnvironmentArtifacts.CheckedTextLoweredEvidence) ->
                   J.object ["BitcodeSha256",J.text checkedText.BitcodeSha256;"DataLayout",J.text checkedText.DataLayout
                             "SourceBytesSha256",J.optional J.text checkedText.SourceBytesSha256;"Function",J.text checkedText.Function
                             "SourceOwner",J.integer checkedText.SourceOwner;"SourceValidator",J.integer checkedText.SourceValidator
                             "SourceSnapshot",J.integer checkedText.SourceSnapshot;"SourceRetirement",J.integer checkedText.SourceRetirement
                             "SourceSuccess",J.integer checkedText.SourceSuccess;"SourceFailure",J.integer checkedText.SourceFailure
                             "Count",J.optional J.int64 checkedText.Count;"RuntimeExtent",J.optional J.integer checkedText.RuntimeExtent
                             "OutcomeBytes",J.integer checkedText.OutcomeBytes
                             "OutcomeAlignment",J.integer checkedText.OutcomeAlignment;"Allocation",J.optional J.integer checkedText.Allocation
                             "IndexCell",J.optional J.integer checkedText.IndexCell;"CopyRead",J.optional J.integer checkedText.CopyRead
                             "CopyWrite",J.optional J.integer checkedText.CopyWrite;"ValidatorRead",J.optional J.integer checkedText.ValidatorRead
                             "PayloadStore",J.optional J.integer checkedText.PayloadStore;"PayloadRead",J.optional J.integer checkedText.PayloadRead
                             "OutcomeAllocations",J.list J.integer checkedText.OutcomeAllocations
                             "TagStores",J.list J.integer checkedText.TagStores;"TagReads",J.list J.integer checkedText.TagReads
                             "Returned",J.optional (fun (returned:EnvironmentArtifacts.CheckedTextReturnedEvidence) ->
                                 J.object ["SourceApplication",J.integer returned.SourceApplication
                                           "SourceActual",J.integer returned.SourceActual
                                           "SourceImplementation",J.integer returned.SourceImplementation
                                           "SourceCaller",J.integer returned.SourceCaller
                                           "SourceSomeUse",J.integer returned.SourceSomeUse
                                           "SourceNoneUse",J.integer returned.SourceNoneUse
                                           "SourceSomeBackingRetirement",J.integer returned.SourceSomeBackingRetirement
                                           "SourceSomeCarrierRetirement",J.integer returned.SourceSomeCarrierRetirement
                                           "SourceNoneCarrierRetirement",J.integer returned.SourceNoneCarrierRetirement
                                           "Caller",J.text returned.Caller;"Call",J.integer returned.Call
                                           "HelperReturn",J.integer returned.HelperReturn
                                           "SnapshotPhysicalBytes",J.int64 returned.SnapshotPhysicalBytes
                                           "CarrierPhysicalBytes",J.list J.int64 returned.CarrierPhysicalBytes
                                           "LogicalMaximumLiveBytes",J.int64 returned.LogicalMaximumLiveBytes
                                           "DeclaredCapacity",J.int64 returned.DeclaredCapacity
                                           "MaximumPhysicalRequestedBytes",J.int64 returned.MaximumPhysicalRequestedBytes
                                           "HelperFailureFree",J.optional J.integer returned.HelperFailureFree
                                           "SomeBackingFree",J.optional J.integer returned.SomeBackingFree
                                           "SomeCarrierFree",J.integer returned.SomeCarrierFree
                                           "NoneCarrierFree",J.integer returned.NoneCarrierFree]) checkedText.Returned
                             "ClosedPointers",J.boolean checkedText.ClosedPointers
                             "CheckerSha256",J.text checkedText.CheckerSha256;"ObserverLibrarySha256",J.text checkedText.ObserverLibrarySha256]) value.CheckedTexts
               "WritableEnvironments", J.array environment value.WritableEnvironments
               "WritableRegions", J.array StorageCommitment.encodeCommitment value.WritableRegions
               "LoweredEnvironments", J.array lowered value.LoweredEnvironments
               "RuntimeSnapshots", J.array snapshot value.RuntimeSnapshots; "LoweredSnapshots", J.array loweredSnapshot value.LoweredSnapshots
               "NativeEntries", J.array nativeEntry value.NativeEntries
               "WritableBuffers", J.array encodeWritableBufferEvidence value.WritableBuffers
               "BoundaryBuffers", J.array (fun (bb: EnvironmentArtifacts.BoundaryBufferEvidence) ->
                   J.object ["BitcodeSha256",J.text bb.BitcodeSha256;"DataLayout",J.text bb.DataLayout
                             "Calls",J.array (fun (call: EnvironmentArtifacts.BoundaryBufferCallEvidence) ->
                                 J.object ["Site",J.integer call.Site;"Function",J.text call.Function;"Symbol",J.text call.Symbol
                                           "NativeCall",J.integer call.NativeCall
                                           "ReadOnlyBuffers",J.array (fun (ordinal, retention, crossing) ->
                                               J.object ["Parameter",J.integer ordinal;"RetentionClaim",J.text retention;"CrossingClaim",J.text crossing]) call.ReadOnlyBuffers
                                           "BorrowedResultView",J.optional J.text call.BorrowedResultView
                                           "CompanionExtentCall",J.optional J.integer call.CompanionExtentCall
                                           "CompanionReads",J.array (fun (source, native) -> J.object ["Site",J.integer source;"NativeRead",J.integer native]) call.CompanionReads
                                           "BufferAbsences",J.array (fun (arm: EnvironmentArtifacts.BoundaryBufferAbsenceArmEvidence) ->
                                               J.object ["Parameter",J.integer arm.Parameter;"CaseOrdinal",J.integer arm.CaseOrdinal
                                                         "Claim",J.text arm.Claim;"IsNull",J.boolean arm.IsNull]) call.BufferAbsences
                                           "SharedBuffer",J.optional (fun (shared: EnvironmentArtifacts.SharedBufferCallEvidence) ->
                                               J.object ["Role",J.text shared.Role;"Placement",J.text shared.Placement
                                                         "ViewUse",J.integer shared.ViewUse;"Size",J.integer shared.Size
                                                         "Alignment",J.integer shared.Alignment;"ByteOrder",J.text shared.ByteOrder
                                                         "Obligations",J.array J.text shared.Obligations]) call.SharedBuffer]) bb.Calls]) value.BoundaryBuffers
               "OptionalAbsences", J.array (fun (absence: EnvironmentArtifacts.OptionalAbsenceEvidence) ->
                   J.object ["Absence",J.integer absence.Absence;"Invocation",J.integer absence.Invocation
                             "Import",J.integer absence.Import;"Formal",J.integer absence.Formal
                             "BitcodeSha256",J.text absence.BitcodeSha256;"DataLayout",J.text absence.DataLayout
                             "Hypothesis",J.object ["Identity",J.text absence.Hypothesis.Identity
                                                    "Version",J.text absence.Hypothesis.Version;"Source",J.text absence.Hypothesis.Source]
                             "Call",J.object ["Site",J.integer(NodeId.value absence.Call.Site)
                                              "Caller",J.text absence.Call.Caller;"Receiver",J.text absence.Call.Receiver
                                              "Instruction",J.integer absence.Call.Position;"Parameter",J.integer absence.Call.Parameter
                                              "Arity",J.integer absence.Call.Arity
                                              "OptionalConversion",J.optional (fun (case, anchor) ->
                                                  J.object ["CaseOrdinal",J.integer case;"Claim",J.text anchor]) absence.Call.OptionalConversion]]) value.OptionalAbsences
               "Resources", J.array (fun (resource: EnvironmentArtifacts.ResourceEvidence) ->
                   J.object ["Acquisition",J.integer resource.Acquisition;"Declaration",J.integer resource.Declaration
                             "Function",J.text resource.Function;"Symbol",J.text resource.Symbol
                             "BitcodeSha256",J.text resource.BitcodeSha256;"DataLayout",J.text resource.DataLayout
                             "NativeCall",J.integer resource.NativeCall;"NullComparison",J.integer resource.NullComparison
                             "ReleaseSites",J.array J.integer resource.ReleaseSites;"Releases",J.array J.integer resource.Releases
                             "Conversion",J.text resource.Conversion;"Cleanup",J.text resource.Cleanup
                             "TargetLayoutEvidence",J.text "exact selected-backend carrier queried against linked data layout; not surviving aggregate-storage observation"
                             "TargetBytes",J.integer resource.TargetBytes;"TargetAlignment",J.integer resource.TargetAlignment
                             "TargetPayloadOffset",J.integer resource.TargetPayloadOffset]) value.Resources
               "ClosedCallbacks", J.array (fun (callback: EnvironmentArtifacts.ClosedCallbackEvidence) ->
                   J.object ["Formation",J.integer callback.Formation;"Declaration",J.integer callback.Declaration
                             "Implementation",J.integer callback.Implementation;"Invocation",J.integer callback.Invocation
                             "Import",J.integer callback.Import;"Formal",J.integer callback.Formal;"Scope",J.integer callback.Scope
                             "Symbol",J.text callback.Symbol;"BitcodeSha256",J.text callback.BitcodeSha256;"DataLayout",J.text callback.DataLayout
                             "Parameters",J.array J.integer (List.toArray callback.Parameters)
                             "Results",J.array J.integer (callback.Result |> Option.toArray)
                             "Hypothesis",J.object ["Identity",J.text callback.Hypothesis.Identity;"Version",J.text callback.Hypothesis.Version;"Source",J.text callback.Hypothesis.Source]
                             "Extent",J.text callback.Extent
                             "Owner",J.optional J.integer callback.Owner
                             "Releases",J.array J.text callback.Releases
                             "ExitBinding",J.array J.integer (Option.toArray callback.ExitBinding)
                             "SuccessStatus",J.array J.integer (Option.toArray callback.SuccessStatus)
                             "Registrations",J.array (fun (registration: BoundaryCallbackRegistration) ->
                                 J.object ["Call",J.integer(NodeId.value registration.Call);"Parameter",J.integer registration.Parameter
                                           "Formation",J.integer(NodeId.value registration.Formation);"Invocation",J.integer(NodeId.value registration.Invocation)
                                           "Result",J.integer(NodeId.value registration.Result)
                                           "Context",J.list (NodeId.value >> J.integer) registration.Context
                                           "Participants",J.array (NodeId.value >> J.integer) (Set.toArray registration.Participants)]) callback.Registrations
                             "Calls",J.array (fun (call: EnvironmentArtifacts.ClosedCallbackCall) ->
                                 J.object ["Site",J.integer(NodeId.value call.Site);"Caller",J.text call.Caller;"Receiver",J.text call.Receiver
                                           "Instruction",J.integer call.Position;"Parameter",J.integer call.Parameter;"Arity",J.integer call.Arity
                                           "OptionalConversion",J.optional (fun (case, anchor) ->
                                               J.object ["CaseOrdinal",J.integer case;"Claim",J.text anchor]) call.OptionalConversion]) callback.Calls]) value.ClosedCallbacks ]

let private verifyWithLowered (windows: (BackEndContext * WindowsAbi.Entry * string * WindowsAbi.Evidence) option) owner executable directory (runtimeText:string) artifact (lowered: (string * EnvironmentArtifacts.LoweredEvidence) option) (snapshotLowered: (string * EnvironmentArtifacts.SnapshotLoweredEvidence) option) (nativeLowered: (string * EnvironmentArtifacts.NativeEntryLoweredEvidence array) option) (entryLowered: (string * (EnvironmentArtifacts.ClosedCallbackEvidence array * EnvironmentArtifacts.OptionalAbsenceEvidence array)) option) (resourceLowered: (string * EnvironmentArtifacts.ResourceEvidence array) option) (writableLowered: (string * EnvironmentArtifacts.WritableBufferEvidence) option) (boundaryLowered: (string * EnvironmentArtifacts.BoundaryBufferEvidence) option) (checkedTextLowered: (string * EnvironmentArtifacts.CheckedTextLoweredEvidence) option) (asyncLowered: (string * string) option) (regionLowered: (string * string) option) (plan:Plan) : Result<ArtifactReceipt,string> =
    result {
        let! _ = prepare plan.Input
        let checkLowered () =
            result {
                match plan.Regions,regionLowered with
                | Some regions,Some(path,previous) ->
                    let! _=WindowsStackStorage.observeSourceStacks plan.Input path
                    let! current=EnvironmentArtifacts.verifyRegionBitcode path regions
                    do! require (current=previous) "Region linker input changed after observation"
                | None,None -> ()
                | _ -> return! Error "Region storage lacks its current linker-input observation"
                match plan.Async,asyncLowered with
                | Some asyncPlan,Some(path,previous) when not ((EnvironmentArtifacts.asyncJoins asyncPlan).IsEmpty) ->
                    let! image=WindowsStackStorage.observeSourceStacks plan.Input path
                    do! require (image.Sha256=previous) "Async linker input changed after observation"
                    do! EnvironmentArtifacts.verifyAsyncScheduling asyncPlan image
                | _,None when plan.Async |> Option.forall(fun asyncPlan -> (EnvironmentArtifacts.asyncJoins asyncPlan).IsEmpty) -> ()
                | _ -> return! Error "Async orchestration lacks its current linker-input observation"
                do! windows |> iterOption (fun (context, entry, path, previous) ->
                    result {
                        do! Codegen.validateArchives context.NativeLink.Archives
                        let! admittedEntry = WindowsAbi.admit plan.Input context
                        do! require (admittedEntry = entry) "Windows source entry contract changed"
                        let! helpers = RequirementRealization.helpers (RequirementRealization.selectRuntime context WindowsLink.target) plan.Input
                        do! WindowsStackStorage.observeWithLocals plan.Input plan.Arrays plan.Locals path
                        let! observedWin = WindowsAbi.observeWithHelpers helpers path
                        do! require (observedWin = previous) "Windows source linker inputs changed"
                    })
                match plan.Environment, lowered with
                | Some environment, Some(path, previous) ->
                    let! actual = EnvironmentArtifacts.verifyBitcode path environment
                    do! require (actual = previous) "Environment linker input changed after its checked observation"
                | None, None -> ()
                | _ -> return! Error "Required environment claims lack current linker-input observation"
                match plan.Snapshot,snapshotLowered with
                | Some snapshot,Some(path,previous) ->
                    let! actual = EnvironmentArtifacts.verifySnapshotBitcode path snapshot
                    do! require (actual=previous) "Runtime snapshot linker input changed after its checked observation"
                | None,None -> ()
                | _ -> return! Error "Required runtime snapshot claims lack current linker-input observation"
                match plan.NativeEntry,nativeLowered with
                | Some entry,Some(path,previous) ->
                    let! actual = EnvironmentArtifacts.verifyNativeEntryBitcode path entry
                    do! require (actual = previous) "Native entry linker input changed after its checked observation"
                | None,None -> ()
                | _ -> return! Error "Native entry storage lacks current linker-input observation"
                let! freshCallbacks, freshAbsences =
                    match plan.ClosedCallbacks, plan.OptionalAbsences, entryLowered with
                    | [], [], None -> Ok ([], [])
                    | callbacks, absences, Some(path, previous) when not callbacks.IsEmpty || not absences.IsEmpty ->
                        result {
                            let! actual = EnvironmentArtifacts.verifyOptionalEntriesBitcode path callbacks absences
                            do! require (actual = previous) "Native entry linker input changed after its checked observation"
                            let callbacks, absences = actual
                            return Array.toList callbacks, Array.toList absences
                        }
                    | _ -> Error "Native entries lack current joint linker-input observation"
                let typedRows = EnvironmentArtifacts.closedCallbackCalls plan.ClosedCallbacks
                let observedRows = entryLowered |> Option.map (snd >> fst >> Array.toList) |> Option.defaultValue []
                let observedAbsences = entryLowered |> Option.map (snd >> snd >> Array.toList) |> Option.defaultValue []
                do! validateOptionalEntryObservedClaims plan.Source typedRows freshCallbacks observedRows
                        (EnvironmentArtifacts.optionalAbsenceCalls plan.OptionalAbsences) freshAbsences observedAbsences
                match plan.Resources,resourceLowered with
                | [],None -> ()
                | (_::_ as resources),Some(path,previous) ->
                    let! actual = EnvironmentArtifacts.verifyResourceBitcode path resources
                    do! require (actual = previous) "Resource linker input changed after its checked observation"
                | _ -> return! Error "Resource conversion/release lacks current linker-input observation"
                let! currentWritable =
                    match plan.WritableBuffer,writableLowered with
                    | None,None -> Ok None
                    | Some buffer,Some(path,previous) ->
                        result {
                            let! actual = EnvironmentArtifacts.verifyWritableBufferBitcode path buffer
                            do! require (actual = previous) "Writable buffer linker input changed after its checked observation"
                            return Some actual
                        }
                    | _ -> Error "Writable buffer lacks its current linker-input observation"
                match plan.BoundaryBuffers,boundaryLowered with
                | None,None -> ()
                | Some bbPlan,Some(path,previous) ->
                    let! actual = EnvironmentArtifacts.verifyBoundaryBufferBitcode path bbPlan
                    do! require (actual = previous) "Boundary buffer linker input changed after its checked observation"
                | _ -> return! Error "Boundary buffer lacks its current linker-input observation"
                match plan.CheckedText,checkedTextLowered with
                | None,None -> ()
                | Some checkedText,Some(path,previous) ->
                    let! actual =
                        match plan.WritableBuffer |> Option.bind EnvironmentArtifacts.writableBufferCheckedText with
                        | Some associated when associated=checkedText ->
                            currentWritable |> Option.bind _.CheckedText
                            |> needOption "Writable checked text lacks its current joint linker-input observation"
                        | Some _ -> Error "Writable checked text changed its associated source plan"
                        | None -> EnvironmentArtifacts.verifyCheckedTextBitcode path checkedText
                    do! require (actual=previous) "Checked-text linker input changed after its checked observation"
                | _ -> return! Error "Checked text lacks its current linker-input observation"
            }
        do! checkLowered ()
        let storageTarget = if windows.IsSome then WindowsLink.target else "x86_64-unknown-linux-gnu"
        let! plans = Codegen.storagePlan storageTarget plan.Input.WritableStorage
        let! commitments = Codegen.verifyStorage storageTarget artifact plans
        let sections = commitments |> List.map _.Section |> Set.ofList
        let! ctSrc = checkedTextSource plan
        let sourceSymbol =
            plan.Pool |> Option.map _.Symbol
            |> Option.orElseWith (fun () -> plan.Snapshot |> Option.bind EnvironmentArtifacts.snapshotSource |> Option.map _.Symbol)
            |> Option.orElseWith (fun () -> ctSrc |> Option.map _.Symbol)
        let! pe = windows |> mapOption (fun _ -> PeArtifact.observe artifact)
        let! image =
            match pe with
            | None -> observeSections sections (plan.Arrays.Arrays |> List.map _.Symbol |> Set.ofList) artifact sourceSymbol
            | Some pe ->
                result {
                    let! pool =
                        plan.Pool |> mapOption (fun source ->
                            result {
                                let! ordinal, section = WindowsStorage.pool pe source
                                return { Symbol = source.Symbol; Section = ordinal; Address = bigint section.Rva; Offset = section.Offset; Size = int section.VirtualSize }
                            })
                    let permissions (section: PeArtifact.Section) =
                        let writable = section.Characteristics &&& 0x80000000UL <> 0UL
                        let executable = section.Characteristics &&& 0x20000000UL <> 0UL
                        (2UL ||| (if writable then 1UL else 0UL) ||| (if executable then 4UL else 0UL)),
                        (4UL ||| (if writable then 2UL else 0UL) ||| (if executable then 1UL else 0UL))
                    return
                        { Sha256 = pe.Sha256; Pool = pool; Needed = []; Dynamic = []; Symbols = []
                          Sections = pe.Sections |> List.map (fun section ->
                              { Name = section.Name; Address = bigint section.Rva; Offset = section.Offset; Bytes = section.Bytes; Flags = fst (permissions section) })
                          Loads = pe.Sections |> List.map (fun section ->
                              { Address = bigint section.Rva; MemorySize = bigint(max section.VirtualSize (uint64 section.Bytes.Length))
                                Offset = bigint section.Offset; FileSize = bigint section.Bytes.Length; Flags = snd (permissions section) }) }
                }
        do! plan.Snapshot |> Option.bind EnvironmentArtifacts.snapshotSource |> iterOption (fun source -> verifyImmutableSourceObject source image)
        do! ctSrc |> iterOption (fun source -> verifyImmutableSourceObject source image)
        let! proof,theorems = render (if windows.IsSome then "PE" else "ELF") plan image commitments (lowered |> Option.map snd) (snapshotLowered |> Option.map snd)
        if asyncLowered.IsSome then
            do! require (List.contains "libmlir_async_runtime.so.22.1" image.Needed)
                    "Async ELF does not name the admitted MLIR async runtime ABI 22.1"
        let! proof,theorems =
            match pe, windows with
            | Some pe, Some(context, entry, _, _) ->
                result {
                    let! helpers = RequirementRealization.helpers (RequirementRealization.selectRuntime context WindowsLink.target) plan.Input
                    let expected = if helpers.IsEmpty then ["ExitProcess"] else ["ExitProcess";"GetStdHandle";"WriteFile"]
                    do! require (List.sort pe.Imports = expected) "Windows source artifact has unexpected imports"
                    let! extra, names = PeArtifact.proof pe
                    let range = sprintf "Lemma windows_exit_range : -2147483648 <= %s /\\ %s <= %s /\\ %s <= 2147483647. Proof. lia. Qed.\nPrint Assumptions windows_exit_range.\n"
                                    (number entry.Minimum) (number entry.Minimum) (number entry.Maximum) (number entry.Maximum)
                    let! arrayProof,arrayNames = WindowsArrayStorage.proof pe plan.Arrays.Arrays plan.Pool
                    let! stackProof,stackNames = WindowsStackStorage.proofWithLocals plan.Input plan.Arrays plan.Locals
                    let bounds = plan.Arrays.Bounds |> List.mapi (fun index (lower,upper,length) ->
                        let name = sprintf "array_access_%d_bounds" index
                        sprintf "Lemma %s : 0 <= %s /\\ %s <= %s /\\ %s < %d. Proof. lia. Qed.\nPrint Assumptions %s.\n" name (number lower) (number lower) (number upper) (number upper) length name,name)
                    return proof + extra + range + arrayProof + stackProof + (bounds |> List.map fst |> String.concat ""), theorems @ names @ ["windows_exit_range"] @ arrayNames @ stackNames @ (bounds |> List.map snd)
                }
            | _ -> Ok (proof,theorems)
        let! portableHash = ioOp (fun () ->
            Directory.CreateDirectory directory |> ignore
            let portable = match plan.Input.Text with Available text -> Some text | NeedsTargetRealization -> None
            Core.IntermediateSinks.writeOptional (Path.Combine(directory,"portable.mlir")) portable
            File.WriteAllText(Path.Combine(directory,"runtime.mlir"),runtimeText)
            File.WriteAllText(Path.Combine(directory,"source.smt2"),plan.Source.Query)
            File.WriteAllText(Path.Combine(directory,"obligations.mlir"),plan.Mlir.Text)
            File.WriteAllText(Path.Combine(directory,"lowered.smt2"),plan.Mlir.Query)
            lowered |> Option.iter (fun (path, _) -> File.Copy(path, Path.Combine(directory, "link-input.bc"), true))
            snapshotLowered |> Option.iter (fun (path, _) -> File.Copy(path, Path.Combine(directory, "link-input.bc"), true))
            nativeLowered |> Option.iter (fun (path, _) -> File.Copy(path, Path.Combine(directory, "link-input.bc"), true))
            entryLowered |> Option.iter (fun (path, _) -> File.Copy(path, Path.Combine(directory, "link-input.bc"), true))
            resourceLowered |> Option.iter (fun (path, _) -> File.Copy(path, Path.Combine(directory, "link-input.bc"), true))
            writableLowered |> Option.iter (fun (path, _) -> File.Copy(path, Path.Combine(directory, "link-input.bc"), true))
            boundaryLowered |> Option.iter (fun (path, _) -> File.Copy(path, Path.Combine(directory, "link-input.bc"), true))
            checkedTextLowered |> Option.iter (fun (path, _) -> File.Copy(path, Path.Combine(directory, "link-input.bc"), true))
            asyncLowered |> Option.iter (fun (path, hash) ->
                File.Copy(path, Path.Combine(directory, "link-input.bc"), true)
                File.WriteAllText(Path.Combine(directory, "async-link-input.sha256"), hash))
            regionLowered |> Option.iter (fun (path, hash) ->
                File.Copy(path, Path.Combine(directory, "link-input.bc"), true)
                File.WriteAllText(Path.Combine(directory, "region-link-input.sha256"), hash))
            portable |> Option.map textHash)
        do! windows |> iterOption (fun (context, entry, path, observed) ->
            result {
                do! ioOp (fun () -> File.Copy(path, Path.Combine(directory, "windows-link-inputs"), true))
                let! membersOpt = EnvironmentLLVM.LinkInputSet.members path
                let! members = membersOpt |> needOption "Windows link inputs lack members"
                for ordinal, (memberPath, _) in List.indexed members do
                    do! ioOp (fun () -> File.Copy(memberPath, Path.Combine(directory, sprintf "windows-input-%d.bc" ordinal), true))
                let! catalog = plan.Input.Catalog |> needOption "Windows link inputs lack catalog"
                let! loading = (Alex.Correspondence.graph catalog.Scope).Emission.Boundary.Loading |> needOption "Windows link inputs lack loading contract"
                let loadingContract = loading.Contract
                let metadata =
                    J.object [
                        "EntryAbi", J.text "no-arguments-register64-to-win32-status"
                        "Minimum", J.text (number entry.Minimum)
                        "Maximum", J.text (number entry.Maximum)
                        "LinkInputSha256", J.text observed.InputSha256
                        "SourceBitcodeSha256", J.text observed.SourceBitcodeSha256
                        "StartupBitcodeSha256", J.text observed.StartupBitcodeSha256
                        "ArtifactSha256", J.text image.Sha256
                        "Archives", J.list (fun archive ->
                            J.object [
                                "Library", J.text archive.Library
                                "Path", J.text archive.Path
                                "Sha256", J.text archive.Sha256
                            ]) context.NativeLink.Archives
                        "LoadingContract", J.object [
                            "Identity", J.text loadingContract.Identity
                            "Version", J.text loadingContract.Version
                            "Source", J.text loadingContract.Source
                            "Library", J.text loadingContract.Library
                            "Runtime", J.text loadingContract.Runtime
                            "Os", J.text loadingContract.Os
                            "Arch", J.text loadingContract.Arch
                            "LoadAt", J.text loadingContract.LoadAt
                            "LiveUntil", J.text loadingContract.LiveUntil
                            "Unloading", J.text loadingContract.Unloading
                            "ExportedLibrary", J.text loadingContract.ExportedLibrary
                        ]
                    ]
                do! ioOp (fun () ->
                    File.WriteAllText(Path.Combine(directory, "windows-entry.json"), J.serialize metadata)
                    File.WriteAllText(Path.Combine(directory, "windows-storage.json"), commitments |> J.list StorageCommitment.encodeCommitment |> J.pretty))
            })
        let! checkedProof = checkWithOwner owner executable directory proof
        let! currentArtifactHash = fileHash artifact
        do! require (currentArtifactHash=image.Sha256) "Linked artifact changed while Rocq checked its model"
        let! _ = prepare plan.Input
        do! checkLowered ()
        let! foreignNested =
            image.Sections |> mapListIndexed (fun ordinal section ->
                result {
                    let! allExtents = extents (sourceExtentRole plan) plan.Arrays.Arrays image commitments ordinal
                    let ranges = allExtents |> List.filter (fun (role, _, _) -> role = "trusted_foreign")
                    return ranges |> List.map (fun (role,offset,size) ->
                        {Section=section.Name;Role="trusted-foreign-"+role;Address=number(section.Address+bigint offset);Size=size
                         BytesSha256=section.Bytes |> List.skip offset |> List.take size |> List.toArray |> sha})
                })
        let foreign = List.concat foreignNested
        let baseScope =
            if regionLowered.IsSome then "Linux AMD64 ELF regions; current source memory and lifetime obligations, typed reservation and copy correspondence, complete source stack inventory, and observed mmap/munmap ABI, status guards, copy endpoints and release ordering; OS mapping behavior and native code generation remain trusted"
            elif asyncLowered.IsSome then "Linux AMD64 ELF async orchestration; current source/typed result allocation and delivery, complete source stack allocation inventory, and observed launch-before-join token correspondence; stock coroutine lowering and MLIR async runtime ABI 22.1 behavior remain hypotheses"
            elif not plan.Resources.IsEmpty then "Linux AMD64 ELF owned nullable resources; current source conversion/cleanup solver receipts and typed/linked pointer, null-branch and explicit-release correspondence; external resource behavior remains a versioned hypothesis, with complete selected-section byte accounting"
            elif not plan.ClosedCallbacks.IsEmpty then "Linux AMD64 ELF closed CDecl callbacks; structural source/typed/linker-input code identity, full signature and receiving-operand correspondence, with complete selected-section byte accounting; foreign activation and effects remain hypotheses"
            elif plan.NativeEntry.IsSome then "Linux AMD64 ELF immutable module imported-entry slots; structural source/typed/linked-LLVM initializer and reload correspondence, exact writable symbol/extent/capacity and complete selected-section byte accounting; foreign address and behavior remain trusted"
            elif plan.Snapshot.IsSome then "Linux AMD64 ELF immutable byte source, same-activation stack snapshot and bounded write; structural LLVM correspondence and finite Rocq bounds; complete selected-section accounting"
            elif plan.Environment.IsSome then "Linux AMD64 ELF static strings and closed scalar-copy program environments; current source/portable/LLVM/ELF correspondence and complete selected-section accounting"
            elif plan.StackEnvironments.IsSome then "Linux AMD64 ELF stack closure and cell environments; current source/portable MLIR correspondence, proof-anchor conservation and complete selected-section byte accounting"
            else "Linux AMD64 ELF static string pool and complete bounded-write origin correspondence; whole selected-section bytes accounted"
        let scope =
            if plan.StackEnvironments.IsSome
               && (not plan.Resources.IsEmpty || not plan.ClosedCallbacks.IsEmpty || plan.NativeEntry.IsSome || plan.Snapshot.IsSome || plan.Environment.IsSome) then
                baseScope + "; with stack closure and cell environments (current source/portable MLIR correspondence and proof-anchor conservation)"
            else baseScope
        let! writableEnvironments =
            match plan.Environment with
            | None -> Ok [||]
            | Some environment ->
                EnvironmentArtifacts.objects environment |> mapList (fun object ->
                    result {
                        let! region, actual = commitments |> List.collect (fun region -> region.Objects |> Array.toList |> List.filter (fun value -> value.Name = object.Symbol) |> List.map (fun value -> region, value)) |> only "Missing actual environment object"
                        return { Allocation=NodeId.value object.Allocation; Binding=NodeId.value object.Binding; Symbol=object.Symbol
                                 Section=region.Section; Address=actual.Address; Bytes=object.Entry.Bytes; Alignment=object.Entry.Alignment
                                 Space=object.Entry.Space.Name; ReservationAnchor=object.Reservation.Id }
                    }) |> Result.map List.toArray
        let! trustedUtf8Validators =
            result {
                let! catalog = plan.Input.Catalog |> needOption "Artifact trusted-validator receipt lacks catalog"
                let revision = Alex.Correspondence.graph catalog.Scope
                let! validators =
                    plan.Input.Operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList) |> chooseList (function
                        | Utf8Validate(site,_,_) ->
                            match revision.Emission.Memory.Operations.TryFind site with
                            | Some(MemoryWitnessOperation.Utf8Validation witness) ->
                                Ok (Some {Site=NodeId.value site;Snapshot=NodeId.value witness.Construction.Snapshot
                                          Copy=NodeId.value witness.Copy.Site
                                          Allocation=(match witness.Storage with MemoryCheckedSnapshotStorage.Allocated row -> Some(NodeId.value row.Site) | MemoryCheckedSnapshotStorage.Empty _ -> None)
                                          Outcome=NodeId.value witness.Construction.Decision;Validator=witness.Construction.Validator})
                            | _ -> Error "Artifact trusted-validator receipt lacks its current source witness"
                        | _ -> Ok None)
                return List.toArray validators
            }
        let! runtimeSnapshots =
            match plan.Snapshot with
            | None -> Ok [||]
            | Some snapshot ->
                match EnvironmentArtifacts.snapshotSource snapshot with
                | None -> Ok [||]
                | Some source ->
                    result {
                        let! identity = EnvironmentArtifacts.snapshotIdentity snapshot |> needOption "Static snapshot receipt lacks its concrete identity"
                        let! pool = image.Pool |> needOption "Static snapshot receipt lacks pool"
                        return
                            [|{Source=NodeId.value source.Site;Symbol=source.Symbol;Address=number pool.Address
                               BytesSha256=sha(List.toArray source.Bytes);Alignment=source.Alignment
                               View=NodeId.value identity.View;Allocation=NodeId.value identity.Allocation;Copy=NodeId.value identity.Copy
                               IndexCell=NodeId.value identity.IndexCell;Count=identity.Count
                               ConsumedAnchors=(EnvironmentArtifacts.snapshotClaims snapshot).Keys |> Seq.toArray}|]
                    }
        let! composerSha256 = fileHash typeof<BackEndInput>.Assembly.Location
        let! ccsSha256 = fileHash typeof<Clef.Compiler.PSGSaturation.SemanticGraph.Types.SemanticGraph>.Assembly.Location
        let mlirPremises =
            plan.Mlir.Probes |> List.choose (fun (_, evidence) -> if evidence.Stage = "mlir-premises" then Some evidence else None)
        let mlirNonVacuity =
            plan.Mlir.Probes |> List.choose (fun (_, evidence) -> if evidence.Stage = "mlir-nonvacuity" then Some evidence else None)
        do! require (mlirPremises.Length + mlirNonVacuity.Length = plan.Mlir.Probes.Length) "MLIR proof probes contain an unrecognized stage"
        let receipt =
            {Invocation=plan.Source.Evidence.Invocation;Stage="elf-rocq";Scope=scope
             ArtifactSha256=image.Sha256;PortableMlirSha256=portableHash;RuntimeMlirSha256=textHash runtimeText
             SourceQuerySha256=plan.Source.Evidence.QuerySha256;MlirInputSha256=plan.Mlir.Evidence.InputSha256;MlirQuerySha256=plan.Mlir.Evidence.QuerySha256
             SourceEvidence=plan.Source.Evidence;SourcePremises=plan.Source.Premises;SourceNonVacuity=plan.Source.NonVacuity
             MlirEvidence=plan.Mlir.Evidence;MlirPremises=mlirPremises;MlirNonVacuity=mlirNonVacuity
             ComposerSha256=composerSha256;CcsSha256=ccsSha256;Rocq=checkedProof
             Claims=plan.Claims |> List.mapi (fun ordinal (info,_) -> {Anchor=info.Id;Source=info.Source;Theorem=sprintf "claim_%d" ordinal}) |> List.toArray
             Origins=plan.Writes |> List.map (fun write -> {Site=NodeId.value write.Site;Origin=NodeId.value write.Origin;Entry=write.Entry;Count=number write.Count;Extent=number write.Extent;Anchor=write.Anchor}) |> List.toArray
             SolverOnlyAnchors=plan.SolverClaims |> List.map _.Id |> List.toArray
             UnmaterializedLiterals=
                plan.Unmaterialized |> List.map (fun (literal,omissions,proofs) ->
                    {Literal=NodeId.value literal;Anchors=proofs |> List.map _.Id |> List.toArray
                     Omissions=omissions |> List.map (fun omission ->
                        {Site=NodeId.value omission.Site;Origin=omission.Origin;Actual=NodeId.value omission.Actual}) |> List.toArray}) |> List.toArray
             ForeignExtents=List.toArray foreign;Theorems=List.toArray theorems
             WritableEnvironments=writableEnvironments
             WritableRegions=List.toArray commitments
             LoweredEnvironments=lowered |> Option.map (snd >> fun value -> [|value|]) |> Option.defaultValue [||]
             NativeEntries=nativeLowered |> Option.map snd |> Option.defaultValue [||]
             ClosedCallbacks=entryLowered |> Option.map (snd >> fst) |> Option.defaultValue [||]
             OptionalAbsences=entryLowered |> Option.map (snd >> snd) |> Option.defaultValue [||]
             Resources=resourceLowered |> Option.map snd |> Option.defaultValue [||]
             WritableBuffers=writableLowered |> Option.map (snd >> Array.singleton) |> Option.defaultValue [||]
             BoundaryBuffers=boundaryLowered |> Option.map (snd >> Array.singleton) |> Option.defaultValue [||]
             CheckedTexts=checkedTextLowered |> Option.map (snd >> Array.singleton) |> Option.defaultValue [||]
             TrustedUtf8Validators=trustedUtf8Validators
             RuntimeSnapshots=runtimeSnapshots
             LoweredSnapshots=snapshotLowered |> Option.map (snd >> fun value -> [|value|]) |> Option.defaultValue [||]
             Assumptions=[|"CCS source semantics and obligation encoding; source and MLIR cvc5 verdicts are solver-dependent"
                           "Async orchestration, when present, trusts stock LLVM coroutine conversion and MLIR async runtime ABI 22.1 token ownership, thread-pool scheduling, completion visibility and join behavior"
                           "Writable buffer native behavior remains the exact versioned external hypothesis; observed byte comparisons do not prove foreign output, termination or complete instruction equivalence"
                           "Resource null-conversion and completed release accounts retain source proof and linked pointer/branch correspondence; foreign acquisition/release behavior remains the versioned external hypothesis"
                           "Closed callback invocation metadata is an external execution hypothesis; scope/activation grants no foreign functionhood, argument values or invocation count"
                           "Optional entry absence acceptance remains the independent versioned receiving hypothesis; finite source-choice discharge and direct native-null correspondence prove no foreign behavior"
                           "Zero-payload callback record tokens, when present, have source/typed allocation and call-use correspondence only; lowering and allocator semantics remain trusted, with no allocation-elimination, nonnull or leak-freedom theorem"
                           "Shared-buffer region acquisition non-null/alignment return, backing extent and foreign-use behavior remain the versioned external region hypothesis; source FS9220-FS9223 solver receipts and lowered descriptor/projection/ordering correspondence prove no foreign kernel or library behavior"
                           "Clerical ELF/typed-operand extraction and compiler/backend lowering; no instruction-level semantic equivalence theorem"
                           "Environment no-release evidence covers the closed observed pointer inventory of owned static globals and copied scalar fields; foreign code and backend semantic correctness remain trusted"
                           "ELF loader mapping, load bias and permissions; declared Linux AMD64 syscall and external runtime behavior"
                           "Rocq kernel, selected executable and installed Stdlib; foreign extents are byte-accounted, not source-proved"
                           "Current graph-object publication identity; no accepted-source-revision or deeply frozen checker-cell claim"|]}
        let receipt =
            if plan.CheckedText |> Option.exists EnvironmentArtifacts.checkedTextReturned then
                {receipt with Scope="Linux AMD64 ELF returned checked byte snapshots and native value-option outcomes; current source/typed/pre-inlining linker-input call, descriptor, allocation, copy, scan-bound, scalar-before-release and complete branch retirement correspondence, named trusted RFC3629 validator and conditional allocator runtime, and complete selected-section byte accounting; no allocation-success or instruction-equivalence theorem or durable reuse"}
            elif plan.CheckedText.IsSome then
                {receipt with Scope="Linux AMD64 ELF local checked byte snapshots and native value-option outcomes; current source/typed/linker-input allocation, copy, independent scan-bound and tag/payload correspondence, named trusted RFC3629 validator, and complete selected-section byte accounting; no instruction-equivalence theorem or durable reuse"}
            elif not plan.OptionalAbsences.IsEmpty then
                let conditionalOptional =
                    let presentSites =
                        EnvironmentArtifacts.closedCallbackCalls plan.ClosedCallbacks
                        |> List.map (fun (_, _, _, call) -> call.Site, call.Parameter)
                        |> Set.ofList
                    EnvironmentArtifacts.optionalAbsenceCalls plan.OptionalAbsences
                    |> List.exists (fun (_, _, call) -> presentSites.Contains(call.Site, call.Parameter))
                if conditionalOptional then
                    {receipt with Scope="Linux AMD64 ELF conditional optional native entries; exact per-use source and MLIR receipts, paired closed-callback and independent absence promises, and tag-selected code-or-null receiving operands, with current linker-input correspondence and complete selected-section byte accounting; no foreign functionhood or durable reuse"}
                else
                    {receipt with Scope="Linux AMD64 ELF optional native entries; exact per-use source and MLIR receipts, independent absence promises and direct native-null receiving operands, with current linker-input correspondence and complete selected-section byte accounting; no foreign functionhood or durable reuse"}
            elif plan.Snapshot |> Option.bind EnvironmentArtifacts.snapshotDynamicFacts |> Option.isSome then
                {receipt with Scope="Linux AMD64 ELF dynamic zero-created source and independent same-activation byte snapshot; observed selected-count, initialization/copy/write control correspondence and conditional Rocq bounds, with complete selected-section byte accounting; no execution-equivalence theorem"}
            elif plan.WritableBuffer.IsSome then
                {receipt with Scope="Linux AMD64 ELF finite four-byte caller allocation and three-byte writable call; current source/typed receipts and structural allocation, zero-initialization, native address/count, declared signed result adaptations and ordinary branch paths where present, and fresh guarded read correspondence; no foreign-output, termination or instruction-equivalence theorem"}
            else receipt
        let receipt =
            if receipt.TrustedUtf8Validators.Length = 0 then receipt
            else
                let assumptions =
                    Array.append receipt.Assumptions
                        [|"RFC3629-v1 finite runtime byte-state validation is a trusted operational primitive over the exact private snapshot; it supplies no bounds, memory, solver certificate or Tier 3 completeness theorem"
                          if plan.CheckedText |> Option.exists EnvironmentArtifacts.checkedTextReturned then
                              "memref.alloc/dealloc, as realized by the selected lowering and libc malloc/free runtime, return a region valid for the requested positive size and alignment, or the run falls outside the guarantee; out-of-memory behaviour and allocation success are not modelled; logical source capacity does not include physical alignment over-allocation"
                          else
                              "Checked native outcomes consume source-issued local stack allocation and complete use/lifetime accounts; selected-backend allocation and lowering semantics remain trusted, with no escaping-value or heap permission"|]
                    |> fun assumptions ->
                        if plan.CheckedText |> Option.exists EnvironmentArtifacts.checkedTextEmpty then
                            Array.append assumptions [|"Canonical empty descriptor: null data fields with zero extent; never dereferenced, freed, compared or foreign-transported; not an absence value."|]
                        else assumptions
                {receipt with Assumptions=assumptions}
        let receipt =
            match windows with
            | None -> receipt
            | Some(_, _, _, observed) ->
                { receipt with Stage = "pe-rocq"
                               Scope = "Windows AMD64 Win32 scalar console entry, source-owned scalar and immutable-array descriptor slots, readonly integer arrays, bounded local mutable integer arrays, source-owned local Boolean/integer cells and for-loop counters, and static string pool; current source and MLIR solver receipts, typed access and initialization correspondence, finite index bounds or conditional runtime bounds guards, LLVM stack allocation inventory and source activation budgets, exact PE object extents, shared page budgets, array and pool bytes and complete section-byte accounting; bounded signed-32 exit status and separate startup ABI; no instruction-equivalence theorem"
                               Assumptions = [|
                                   "CCS source semantics, range analysis and obligation encoding; source and MLIR cvc5 verdicts remain solver-dependent"
                                   "Clerical PE/LLVM extraction and compiler/backend realization; no instruction-level equivalence theorem"
                                   "Windows PE loader mapping, relocation, import binding and permissions; the selected Kernel32 process-loading contract and ExitProcess behavior"
                                   "Rocq kernel, selected executable and installed Stdlib; foreign machine-code bytes are accounted, not source-proved"
                                   "Current graph-object publication identity; no durable source-revision claim"
                                   "Exact linker-input statement SHA256: " + observed.InputSha256 |] }
        do! ioOp (fun () -> File.WriteAllText(Path.Combine(directory,"artifact-receipt.json"), receipt |> encodeReceipt |> J.pretty))
        return receipt
    }
    |> Result.mapError (fun reason -> "Required artifact stage: " + reason)

let checkWith executable directory proof =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> checkWithOwner owner executable directory proof)

let verifyWith executable directory runtimeText artifact plan =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> verifyWithLowered None owner executable directory runtimeText artifact None None None None None None None None None None plan)

/// Link to a same-directory provisional file. The existing output remains
/// untouched until the exact fresh ELF and generated Rocq object are checked.
let private publishObservedWith executable (input:BackEndInput) runtimeText (context:BackEndContext) (produce:(string -> Result<unit,string>) -> string -> Result<unit,string>) =
    result {
        let target=context.TargetTripleOverride |> Option.bind (TargetProfiles.linuxAmd64Syscalls context)
        let windows = (TargetProfiles.windowsAmd64Console context).IsSome
        do! require (target.IsSome || windows) "Required artifact proof has no admitted profile for the selected target (supported: Linux AMD64 ELF and explicit Win32 AMD64 scalar PE)"
        let! plan = prepare input
        do! require (windows || (ArrayStorageArtifacts.objects plan.Arrays).IsEmpty || (target.IsSome && plan.Regions.IsSome)) "Immutable arrays require Windows or the admitted Linux region object observation"
        let asyncParallel=plan.Async |> Option.exists(fun asyncPlan -> not ((EnvironmentArtifacts.asyncJoins asyncPlan).IsEmpty))
        do! require (windows || plan.Locals.IsEmpty || (target.IsSome && (asyncParallel || plan.Regions.IsSome))) "Local scalar profile requires Windows or admitted Linux source stack observation"
        let! windowsEntry =
            if not windows then Ok None else
            result {
                do! require (plan.Writes.IsEmpty
                             && plan.Environment.IsNone && plan.Snapshot.IsNone && plan.NativeEntry.IsNone
                             && plan.ClosedCallbacks.IsEmpty && plan.OptionalAbsences.IsEmpty && plan.Resources.IsEmpty
                             && plan.WritableBuffer.IsNone && plan.BoundaryBuffers.IsNone && plan.CheckedText.IsNone && plan.StackEnvironments.IsNone)
                            "Windows PE source-owned storage and foreign contracts require separate artifact correspondence"
                do! require (input.WritableStorage |> List.forall (fun (_, entry) ->
                    match entry.Identity, entry.Shape with
                    | _, ProgramStorageShape.Scalar _ -> true
                    | ProgramStorageIdentity.BindingSlot binding, ProgramStorageShape.ValueView _ -> plan.Arrays.Views.ContainsKey binding
                    | _ -> false))
                        "Windows source storage currently requires scalar binding slots"
                let! admitted = WindowsAbi.admit input context
                return Some admitted
            }
        let mutable windowsLowered = None
        do! require (not (String.IsNullOrWhiteSpace context.OutputPath) && context.OutputPath.IndexOf('\000') < 0) "Artifact output path is invalid"
        let! output, directory = ioOp (fun () ->
            let output=Path.GetFullPath context.OutputPath
            let directory=Path.GetDirectoryName output
            output, directory)
        do! require (not (String.IsNullOrWhiteSpace directory)) "Artifact output path lacks a parent directory"
        do! ioOp (fun () -> Directory.CreateDirectory directory |> ignore)
        let invocation=Guid.NewGuid().ToString("N")
        let provisional=Path.Combine(directory,"."+Path.GetFileName(output)+"."+invocation+".provisional")
        let evidence=Path.Combine(directory,Path.GetFileName(output)+".proof-"+invocation)
        let mutable lowered = None
        let mutable snapshotLowered = None
        let mutable nativeLowered = None
        let mutable entryLowered = None
        let mutable resourceLowered = None
        let mutable writableLowered = None
        let mutable boundaryLowered = None
        let mutable checkedTextLowered = None
        let mutable asyncLowered = None
        let mutable regionLowered = None
        let mutable observed = false
        let observeBitcode path =
            if observed then Error "Artifact linker-input observation was invoked more than once" else
            result {
                observed <- true
                do! plan.Regions |> iterOption(fun regions -> result {
                    let! _=WindowsStackStorage.observeSourceStacks input path
                    let! hash=EnvironmentArtifacts.verifyRegionBitcode path regions
                    regionLowered <- Some(path,hash)
                })
                if asyncParallel then
                    let! image=WindowsStackStorage.observeSourceStacks input path
                    let! asyncPlan=plan.Async |> needOption "Async scheduling plan disappeared"
                    do! EnvironmentArtifacts.verifyAsyncScheduling asyncPlan image
                    asyncLowered <- Some(path,image.Sha256)
                do! windowsEntry |> iterOption (fun entry ->
                    result {
                        let! helpers = RequirementRealization.helpers (RequirementRealization.selectRuntime context WindowsLink.target) input
                        do! WindowsStackStorage.observeWithLocals input plan.Arrays plan.Locals path
                        let! obs = WindowsAbi.observeWithHelpers helpers path
                        windowsLowered <- Some(context, entry, path, obs)
                    })
                do! plan.Environment |> iterOption (fun environment ->
                    result {
                        let! v = EnvironmentArtifacts.verifyBitcode path environment
                        lowered <- Some(path, v)
                    })
                do! plan.Snapshot |> iterOption (fun snapshot ->
                    result {
                        let! v = EnvironmentArtifacts.verifySnapshotBitcode path snapshot
                        snapshotLowered <- Some(path, v)
                    })
                do! plan.NativeEntry |> iterOption (fun entry ->
                    result {
                        let! v = EnvironmentArtifacts.verifyNativeEntryBitcode path entry
                        nativeLowered <- Some(path, v)
                    })
                if not plan.ClosedCallbacks.IsEmpty || not plan.OptionalAbsences.IsEmpty then
                    let! v = EnvironmentArtifacts.verifyOptionalEntriesBitcode path plan.ClosedCallbacks plan.OptionalAbsences
                    entryLowered <- Some(path, v)
                if not plan.Resources.IsEmpty then
                    let! v = EnvironmentArtifacts.verifyResourceBitcode path plan.Resources
                    resourceLowered <- Some(path, v)
                do! plan.WritableBuffer |> iterOption (fun buffer ->
                    result {
                        let! v = EnvironmentArtifacts.verifyWritableBufferBitcode path buffer
                        writableLowered <- Some(path, v)
                    })
                do! plan.BoundaryBuffers |> iterOption (fun bbPlan ->
                    result {
                        let! v = EnvironmentArtifacts.verifyBoundaryBufferBitcode path bbPlan
                        boundaryLowered <- Some(path, v)
                    })
                do! plan.CheckedText |> iterOption (fun checkedText ->
                    result {
                        let! actual =
                            match plan.WritableBuffer |> Option.bind EnvironmentArtifacts.writableBufferCheckedText with
                            | Some associated when associated=checkedText ->
                                writableLowered |> Option.bind (snd >> _.CheckedText)
                                |> needOption "Writable checked text lacks its joint linker-input observation"
                            | Some _ -> Error "Writable checked text changed its associated source plan"
                            | None -> EnvironmentArtifacts.verifyCheckedTextBitcode path checkedText
                        checkedTextLowered <- Some(path,actual)
                    })
            }
        let mutable cleanupResult = Ok ()
        let runResult =
            try
                result {
                    do! produce observeBitcode provisional
                    do! require (not windows || windowsLowered.IsSome) "Windows artifact lacks its current startup/linker-input observation"
                    let! receipt = verifyWithLowered windowsLowered context.NativeTools executable evidence runtimeText provisional lowered snapshotLowered nativeLowered entryLowered resourceLowered writableLowered boundaryLowered checkedTextLowered asyncLowered regionLowered plan
                    let! currentProvisionalHash = fileHash provisional
                    do! require (currentProvisionalHash=receipt.ArtifactSha256) "Verified artifact changed before publication"
                    do! ioOp (fun () -> File.Move(provisional,output,true))
                    return NativeBinary output
                }
            finally
                cleanupResult <- ioOp (fun () -> File.Delete provisional)
        match runResult, cleanupResult with
        | Ok binary, Ok () -> return binary
        | Error err, Ok () -> return! Error err
        | Ok _, Error cleanupErr -> return! Error cleanupErr
        | Error err, Error cleanupErr -> return! Error (err + "; provisional cleanup failed: " + cleanupErr)
    }
    |> Result.mapError (fun reason -> "Native artifact publication refused: " + reason)

let publishWith executable input runtimeText context produce = publishObservedWith executable input runtimeText context (fun _ -> produce)
let publish input runtimeText context produce = publishWith "rocq" input runtimeText context produce
let publishObserved input runtimeText context produce = publishObservedWith "rocq" input runtimeText context produce
