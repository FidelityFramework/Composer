/// Validate the correspondence received from Alex before target realization.
module Core.WitnessArtifacts

open System
open System.Security.Cryptography
open System.Text
open System.IO
open System.Text.RegularExpressions
module J = Core.JsonEncoding
open Fidelity.PSG
open Alex.Correspondence
open Alex.Dialects.Core.Types
open Core.Types.WitnessArtifacts

// Composer #201 tracks replacement of the CLR weak tables and heap identity in proof binding.
// https://forge.spkez.dev/FidelityFramework/Composer/issues/201
type private WitnessRunLabel = { Id: Guid }
let private witnessRunLabels = Runtime.CompilerServices.ConditionalWeakTable<WitnessRun, WitnessRunLabel>()
type private RevisionPublicationLabel = { Id: Guid }
let private revisionPublicationLabels = Runtime.CompilerServices.ConditionalWeakTable<Revision, RevisionPublicationLabel>()

/// Serialized run labels are host bookkeeping; Alex compares the original run identity.
let witnessRunId scope =
    witnessRunLabels.GetValue(witnessRun scope, fun _ -> { Id = Guid.NewGuid() }).Id

let revisionPublicationId (revision: Revision) =
    revisionPublicationLabels.GetValue(revision, fun _ -> { Id = Guid.NewGuid() }).Id

let sameRevision (left: Revision) (right: Revision) =
    revisionPublicationId left = revisionPublicationId right && left = right

let sameSourceProofReceipt (left: SourceProofReceipt) (right: SourceProofReceipt) =
    sameRevision left.Revision right.Revision
    && left.Obligations = right.Obligations
    && left.Query = right.Query
    && left.Evidence = right.Evidence
    && left.Premises = right.Premises
    && left.NonVacuity = right.NonVacuity

/// Structural operation walking is only physical inventory validation; it does
/// not traverse or reconstruct any source computation.
let flatten operation = OperationStructure.flatten [operation] :> seq<_>

let private hash text = SHA256.HashData(Encoding.UTF8.GetBytes(text: string)) |> Convert.ToHexString

let private contentHash = function
    | Available text -> Some(hash text)
    | NeedsTargetRealization -> None

let internal solverObligations (obligations: ObligationInfo list) =
    obligations |> List.filter (fun ob -> ob.Body <> ObligationBody.OmittedNulSentinel)

let private expectedOutcomes obligations =
    solverObligations obligations |> List.map (fun ob -> { Anchor = ob.Id; Source = ob.Source; Verdict = "unsat" })

/// One physical query census for both dispatch and artifact readiness.
let validateQuery (obligations: ObligationInfo list) (query: string) =
    let withoutComments = Regex.Replace(query, @";[^\r\n]*", "")
    let ready, nondispatched = obligations |> List.partition (fun ob -> ObligationBody.hasSolverScope ob.Body)
    let pendingInQuery =
        nondispatched |> List.tryFind (fun ob ->
            Regex.IsMatch(withoutComments, @"(?<![^\s()])(?:\|" + Regex.Escape ob.Id + @"\||" + Regex.Escape ob.Id + @")(?=\s|\)|$)"))
    let checks = Regex.Matches(withoutComments, @"\(\s*check-sat\s*\)").Count
    let matches =
        ready |> List.map (fun ob ->
            let symbol = Regex.Escape ob.Id
            ob, Regex.Matches(withoutComments, @"\(\s*declare-(?:fun|const)\s+(?:\|" + symbol + @"\||" + symbol + @")(?=\s|\))"))
    match pendingInQuery, matches |> List.tryFind (fun (_, found) -> found.Count <> 1) with
    | Some ob, _ ->
        let disposition =
            match ob.Body with ObligationBody.OmittedNulSentinel -> "Omitted sentinel" | _ -> "Pending obligation"
        Error (sprintf "%s '%s' (%s) occurs in the solver query" disposition ob.Id ob.Source)
    | _, Some(ob, _) -> Error (sprintf "Proof query does not retain exactly one declaration of obligation '%s' (%s)" ob.Id ob.Source)
    | _ when checks <> ready.Length ->
        let anchors = ready |> List.map (fun ob -> sprintf "'%s' (%s)" ob.Id ob.Source) |> String.concat ", "
        Error (sprintf "Proof query contains %d checks for %d required obligations: %s" checks ready.Length anchors)
    | _ ->
        let positions = matches |> List.map (fun (_, found) -> found[0].Index)
        if positions <> List.sort positions then Error "Proof query changed the ordered obligation anchor inventory"
        else Ok ()

/// Pending remains Required and must retain its current citizen and exact
/// Constrains groups even though it contributes no solver query.
let validateSourceCensus (revision: Revision) =
    let pending = function ObligationBody.Pending _ -> true | _ -> false
    let obsolete = function ObligationBody.NulSentinel _ -> true | _ -> false
    let sentinel = function
        | ObligationBody.MaterializedNulSentinel _ | ObligationBody.OmittedNulSentinel -> true
        | _ -> false
    let required = revision.Obligations |> List.filter (fun ob -> pending ob.Body)
    let current = revision.CurrentClaims |> Map.toList |> List.filter (fun (_, ob) -> pending ob.Body)
    let legacy = revision.Obligations @ (revision.CurrentClaims.Values |> Seq.toList) |> List.tryFind (fun ob -> obsolete ob.Body)
    if legacy.IsSome then
        let obligation = legacy.Value
        Error (sprintf "Literal sentinel '%s' (%s) lacks a checked storage entry and offset" obligation.Id obligation.Source)
    elif (required |> List.sortBy _.Id) <> (current |> List.map snd |> List.sortBy _.Id) then
        Error "Pending obligation ledger differs from the exact current required claims"
    else
        let sentinelRequired = revision.Obligations |> List.filter (fun ob -> sentinel ob.Body)
        let sentinelClaims = revision.CurrentClaims.Values |> Seq.filter (fun ob -> sentinel ob.Body) |> Seq.toList
        let sourceIncidence =
            if not current.IsEmpty then Integrity.check revision
            elif not sentinelClaims.IsEmpty then Integrity.stored revision
            else []
        match sourceIncidence with
        | [] when (sentinelRequired |> List.sortBy _.Id) <> (sentinelClaims |> List.sortBy _.Id) ->
            Error "Literal sentinel ledger differs from the exact current required claims"
        | [] -> validateQuery revision.Obligations revision.ObligationQuery
        | violations ->
            let owner = if current.IsEmpty then "Literal sentinel" else "Pending obligation"
            let sentinelSource =
                violations |> List.tryPick (fun violation ->
                    if violation.Part <> "CurrentClaims.LiteralSentinel" then None
                    else
                        violation.Node |> Option.bind revision.CurrentClaims.TryFind
                        |> Option.map (fun obligation -> sprintf "'%s' (%s): " obligation.Id obligation.Source))
                |> Option.defaultValue ""
            Error (owner + " source incidence: " + sentinelSource + Integrity.describe violations)

let private pendingReadiness (revision: Revision) =
    match revision.Obligations |> List.tryFind (fun ob -> match ob.Body with ObligationBody.Pending _ -> true | _ -> false) with
    | Some ob -> Error (sprintf "Required obligation '%s' (%s) remains Pending; native emission and execution require discharge" ob.Id ob.Source)
    | None -> Ok ()

let validateSourceReadiness (revision: Revision) =
    if revision.Obligations @ (revision.CurrentClaims.Values |> Seq.toList)
       |> List.exists (fun ob ->
           match ob.Body with
           | ObligationBody.Pending _ | ObligationBody.NulSentinel _
           | ObligationBody.MaterializedNulSentinel _ | ObligationBody.OmittedNulSentinel -> true
           | _ -> false) then
        validateSourceCensus revision |> Result.bind (fun () -> pendingReadiness revision)
    else Ok ()

/// Canonical premise inventory shared by dispatch and receipt correspondence.
/// A shared-buffer claim is anchored by its BAREWire obligation identity; the
/// FS9220-FS9223 law and its SMT-LIB serializations are BAREWire's, never
/// restated here.
let internal sharedBufferPlacementAnchor (obligation: ObligationInfo) (placement: BAREWire.Platform.Obligation) =
    if obligation.Id = placement.Id && obligation.Kind = placement.Kind && obligation.Logic = placement.Logic then Ok ()
    else Error (sprintf "Shared-buffer obligation '%s' (%s) differs from its BAREWire placement obligation anchor" obligation.Id obligation.Source)

/// Per-conjunct SAT(not C_i) queries with the pinned participants that the
/// conclusion ignores (relevance), in BAREWire's conjunct order.
let private sharedBufferPlacementClauses (obligation: ObligationInfo) (placement: BAREWire.Platform.Obligation) =
    let conjuncts = BAREWire.Platform.Obligations.conclusionConjuncts placement
    let queries = BAREWire.Platform.Obligations.smtLibClauseNonVacuity placement
    if conjuncts.Length = 0 || conjuncts.Length <> queries.Length then
        Error (sprintf "Shared-buffer obligation '%s' (%s) has no per-conjunct non-vacuity inventory" obligation.Id obligation.Source)
    else
        let pinned =
            Regex.Matches(BAREWire.Platform.Obligations.smtLibPremises placement, @"\(\s*declare-const\s+([^\s()]+)\s+Int\s*\)")
            |> Seq.map (fun m -> m.Groups[1].Value)
            |> Seq.toList
        let symbols =
            conjuncts
            |> Array.collect (fun clause -> clause.Split([| ' '; '('; ')'; '\t'; '\r'; '\n' |], StringSplitOptions.RemoveEmptyEntries))
            |> Set.ofArray
        let missing = pinned |> List.filter (fun name -> not (symbols.Contains name))
        Ok (Array.mapi2 (fun index clause query -> obligation, index, clause, missing, query) conjuncts queries |> Array.toList)

/// Resource alternatives retain the original claim anchor; their ordered query
/// hashes distinguish null/non-null coverage without inventing new claims.
let conditionalPremisesWithOverride (overrideProjection: ObligationInfo -> ResourceProof.Projection option) (obligations: ObligationInfo list) =
    let queries (obligation: ObligationInfo) =
        let resource projection =
            projection
            |> Result.bind (fun projection ->
                match ResourceProof.anchoredPremisesQueries obligation.Id projection with
                | [nullQuery; nonNullQuery] -> Ok [nullQuery; nonNullQuery]
                | _ -> Error (sprintf "Resource obligation '%s' lacks both native alternative probes" obligation.Id))
        let singleResource kindLabel projection =
            projection
            |> Result.bind (fun projection ->
                match ResourceProof.anchoredPremisesQueries obligation.Id projection with
                | [query] -> Ok [query]
                | _ -> Error (sprintf "%s obligation '%s' lacks its satisfiable-domain probe" kindLabel obligation.Id))
        match overrideProjection obligation, obligation.Body with
        | _, ObligationBody.OmittedNulSentinel -> Ok []
        | None, ObligationBody.ForeignResultCoverage model ->
            ForeignResultCoverage.ofModel model
            |> Result.map (ForeignResultCoverage.anchoredPremisesQuery obligation.Id >> List.singleton)
        | Some projection, (ObligationBody.ResourceConversion _ | ObligationBody.ResourceCleanup _) ->
            Ok projection |> resource
        | Some projection, _ ->
            Ok projection |> singleResource "Conditional"
        | None, ObligationBody.SnapshotBorrowBound(count, snapshot, copy, allocation, minimum, maximum, elementBytes, allocationCapacity) ->
            SnapshotBorrowProof.ofBounds count snapshot copy allocation minimum maximum elementBytes allocationCapacity
            |> Result.bind (fun projection ->
                match ResourceProof.anchoredPremisesQueries obligation.Id projection with
                | [query] -> Ok [query]
                | _ -> Error (sprintf "Snapshot borrow obligation '%s' lacks its satisfiable-domain probe" obligation.Id))
        | None, ObligationBody.ResourceConversion model -> ResourceProof.ofConversion model |> resource
        | None, ObligationBody.ResourceCleanup model -> ResourceProof.ofCleanup model |> resource
        | None, ObligationBody.OptionalEntryArgumentConversion model ->
            OptionalEntryArgumentProof.project model
            |> Result.bind (fun projection ->
                match ResourceProof.anchoredPremisesQueries obligation.Id projection with
                | [query] -> Ok [query]
                | _ -> Error (sprintf "Optional entry obligation '%s' lacks its unique feasible Some probe" obligation.Id))
        | None, ObligationBody.OptionalEntryAbsenceArgumentConversion model ->
            OptionalEntryArgumentProof.projectAbsence model
            |> Result.bind (fun projection ->
                match ResourceProof.anchoredPremisesQueries obligation.Id projection with
                | [query] -> Ok [query]
                | _ -> Error (sprintf "Optional absence obligation '%s' lacks its unique feasible None probe" obligation.Id))
        | None, ObligationBody.BufferAbsenceArgumentConversion model ->
            BufferAbsenceArgumentProof.project model
            |> Result.bind (fun projection ->
                match ResourceProof.anchoredPremisesQueries obligation.Id projection with
                | [query] -> Ok [query]
                | _ -> Error (sprintf "Buffer absence obligation '%s' lacks its unique feasible None probe" obligation.Id))
        | None, ObligationBody.SharedBufferPlacementObligation placement ->
            // BAREWire owns the FS9220-FS9223 law and its SAT(H) serialization.
            sharedBufferPlacementAnchor obligation placement
            |> Result.map (fun () -> [ BAREWire.Platform.Obligations.smtLibPremises placement ])
        | None, ObligationBody.MaterializedNulSentinel (entry, offset, observedEntry, observedOffset, observedByte) ->
            if obligation.Logic = "QF_BV" then Ok [ObligationBody.sentinelPremisesQuery obligation.Id (entry, offset, observedEntry, observedOffset, observedByte)]
            else Error (sprintf "Literal sentinel '%s' requires the QF_BV fragment" obligation.Id)
        | None, _ -> Ok []
        |> Result.map (List.map (fun query -> obligation, query))
    obligations
    |> List.fold (fun state obligation ->
        state |> Result.bind (fun held -> queries obligation |> Result.map (fun rows -> rows :: held))) (Ok [])
    |> Result.map (List.rev >> List.concat)

let conditionalPremises (obligations: ObligationInfo list) =
    conditionalPremisesWithOverride (fun _ -> None) obligations

/// Canonical per-clause non-vacuity and structural relevance inventory
/// (SAT(not C_i) without premises for each conjunct C_i, plus participant
/// variable occurrence in C) shared by dispatch and receipt correspondence.
let conditionalNonVacuityClausesWithOverride (overrideProjection: ObligationInfo -> ResourceProof.Projection option) (obligations: ObligationInfo list) =
    let queries (obligation: ObligationInfo) =
        let resource projection =
            projection
            |> Result.map (fun projection ->
                let missing = ResourceProof.missingParticipantVariables projection
                ResourceProof.anchoredNonVacuityQueries obligation.Id projection
                |> List.map (fun (clauseIndex, clauseText, query) -> obligation, clauseIndex, clauseText, missing, query))
        match overrideProjection obligation, obligation.Body with
        | _, ObligationBody.OmittedNulSentinel -> Ok []
        | None, ObligationBody.ForeignResultCoverage model ->
            ForeignResultCoverage.ofModel model
            |> Result.map (fun projection ->
                let missing = ForeignResultCoverage.missingParticipantVariables projection
                ForeignResultCoverage.anchoredNonVacuityQueries obligation.Id projection
                |> List.map (fun (clauseIndex, clauseText, query) -> obligation, clauseIndex, clauseText, missing, query))
        | Some projection, _ ->
            Ok projection |> resource
        | None, ObligationBody.SnapshotBorrowBound(count, snapshot, copy, allocation, minimum, maximum, elementBytes, allocationCapacity) ->
            SnapshotBorrowProof.ofBounds count snapshot copy allocation minimum maximum elementBytes allocationCapacity |> resource
        | None, ObligationBody.ResourceConversion model -> ResourceProof.ofConversion model |> resource
        | None, ObligationBody.ResourceCleanup model -> ResourceProof.ofCleanup model |> resource
        | None, ObligationBody.OptionalEntryArgumentConversion model -> OptionalEntryArgumentProof.project model |> resource
        | None, ObligationBody.OptionalEntryAbsenceArgumentConversion model -> OptionalEntryArgumentProof.projectAbsence model |> resource
        | None, ObligationBody.BufferAbsenceArgumentConversion model -> BufferAbsenceArgumentProof.project model |> resource
        | None, ObligationBody.SharedBufferPlacementObligation placement ->
            sharedBufferPlacementAnchor obligation placement
            |> Result.bind (fun () -> sharedBufferPlacementClauses obligation placement)
        | None, ObligationBody.MaterializedNulSentinel (entry, offset, observedEntry, observedOffset, observedByte) ->
            if obligation.Logic = "QF_BV" then
                let observation = entry, offset, observedEntry, observedOffset, observedByte
                // Canonical clause probes for receipt correspondence. Structural
                // participant relevance is checked on the actual parsed emitted
                // SMT clauses in Core.ProofDispatch.sentinelProbes (PSG and MLIR).
                Ok (ObligationBody.sentinelClauseQueries obligation.Id observation
                    |> List.map (fun (index, clause, query) -> obligation, index, clause, [], query))
            else Error (sprintf "Literal sentinel '%s' requires the QF_BV fragment" obligation.Id)
        | None, _ -> Ok []
    obligations
    |> List.fold (fun state obligation ->
        state |> Result.bind (fun held -> queries obligation |> Result.map (fun rows -> rows :: held))) (Ok [])
    |> Result.map (List.rev >> List.concat)

let conditionalNonVacuityClauses (obligations: ObligationInfo list) =
    conditionalNonVacuityClausesWithOverride (fun _ -> None) obligations

let conditionalNonVacuity (obligations: ObligationInfo list) =
    conditionalNonVacuityClauses obligations
    |> Result.bind (fun rows ->
        match rows |> List.tryFind (fun (_, _, _, missing, _) -> not missing.IsEmpty) with
        | Some (ob, _, _, missing, _) ->
            Error (sprintf "obligation %s (%s) conclusion ignores participant variables: %s" ob.Id ob.Kind (String.concat ", " missing))
        | None ->
            Ok (rows |> List.map (fun (ob, _, _, _, query) -> ob, query)))

/// Exact current-source and physical-transcription correspondence. This checks
/// evidence identity; it does not decide an obligation or invoke a solver.
let private validateDischargedProof scope (proof: ProofEnvelope) =
    let fail message = Error ("Witness proof envelope: " + message)
    let current = (graph scope).Obligations
    let sourceQuery = (graph scope).ObligationQuery
    let sourceFailure =
        proof.Source
        |> Option.bind (fun receipt ->
            let premisesAgree =
                match conditionalPremises current with
                | Error _ -> false
                | Ok conditional ->
                    conditional.Length = receipt.Premises.Length
                    && List.forall2
                        (fun ((obligation: ObligationInfo), query) (evidence: ProofStageEvidence) ->
                            evidence.Invocation = receipt.Evidence.Invocation
                            && evidence.Stage = "psg-premises"
                            && evidence.InputSha256 = hash query
                            && evidence.QuerySha256 = hash query
                            && evidence.Tools = receipt.Evidence.Tools
                            && evidence.Outcomes =
                                [
                                    {
                                        Anchor = obligation.Id
                                        Source = obligation.Source
                                        Verdict = "sat"
                                    }
                                ])
                        conditional
                        receipt.Premises

            let nonVacuityAgree =
                match conditionalNonVacuity current with
                | Error _ -> false
                | Ok conditional ->
                    conditional.Length = receipt.NonVacuity.Length
                    && List.forall2
                        (fun ((obligation: ObligationInfo), query) (evidence: ProofStageEvidence) ->
                            evidence.Invocation = receipt.Evidence.Invocation
                            && evidence.Stage = "psg-nonvacuity"
                            && evidence.InputSha256 = hash query
                            && evidence.QuerySha256 = hash query
                            && evidence.Tools = receipt.Evidence.Tools
                            && evidence.Outcomes =
                                [
                                    {
                                        Anchor = obligation.Id
                                        Source = obligation.Source
                                        Verdict = "sat"
                                    }
                                ])
                        conditional
                        receipt.NonVacuity

            if
                not (sameRevision receipt.Revision (graph scope))
                || receipt.Obligations <> current
            then
                Some "PSG discharge belongs to a different graph snapshot or obligation inventory"
            elif not premisesAgree then
                Some "PSG conditional discharge lacks exact satisfiable-premise evidence"
            elif not nonVacuityAgree then
                Some "PSG conditional discharge lacks exact non-vacuity evidence"
            elif
                receipt.Query <> sourceQuery
                || receipt.Evidence.InputSha256 <> hash sourceQuery
                || receipt.Evidence.QuerySha256 <> hash sourceQuery
                || receipt.Evidence.Stage <> "psg"
                || receipt.Evidence.Invocation = Guid.Empty
                || receipt.Evidence.Outcomes <> expectedOutcomes current
            then
                Some "PSG discharge evidence differs from the exact required queries and outcomes"
            else
                None)

    let mlirFailure =
        proof.Mlir |> Option.bind (fun receipt ->
            let planned =
                current |> List.collect (fun obligation ->
                    match obligation.Body with
                    | ObligationBody.MaterializedNulSentinel (entry, offset, observedEntry, observedOffset, observed) ->
                        let observation = entry, offset, observedEntry, observedOffset, observed
                        (obligation, "mlir-premises", ObligationBody.sentinelPremisesQuery obligation.Id observation) ::
                        (ObligationBody.sentinelClauseQueries obligation.Id observation
                         |> List.map (fun (_, _, check) -> obligation, "mlir-nonvacuity", check))
                    | _ -> [])
            let probesAgree =
                planned.Length = receipt.Probes.Length &&
                List.forall2 (fun ((obligation: ObligationInfo), stage, expectedQuery) (check, evidence: ProofStageEvidence) ->
                    check = expectedQuery &&
                    evidence.Invocation = receipt.Evidence.Invocation &&
                    evidence.Stage = stage &&
                    evidence.InputSha256 = hash receipt.Query &&
                    evidence.QuerySha256 = hash check &&
                    evidence.Tools = (receipt.Evidence.Tools |> List.tryLast |> Option.toList) &&
                    evidence.Outcomes = [{Anchor = obligation.Id; Source = obligation.Source; Verdict = "sat"}])
                    planned receipt.Probes
            if not (sameScope scope receipt.Scope) || receipt.Operations <> proof.Operations || receipt.Text <> proof.Text then
                Some "MLIR discharge belongs to different witnessed operations or scope"
            elif not probesAgree then
                Some "MLIR literal sentinel lacks exact premise or clause evidence for this export"
            else
                match proof.Source with
                | Some source when sameSourceProofReceipt source receipt.Source
                                   && receipt.Evidence.Invocation = source.Evidence.Invocation
                                   && receipt.Evidence.Stage = "mlir"
                                   && receipt.Evidence.InputSha256 = hash proof.Text
                                   && receipt.Evidence.QuerySha256 = hash receipt.Query
                                   && receipt.Evidence.Outcomes = expectedOutcomes current -> None
                | _ -> Some "MLIR discharge is not paired with the exact PSG discharge" )
    if not (sameScope scope proof.Scope) then fail "different graph snapshot or witness run"
    elif proof.Obligations <> current then fail "missing, changed or reordered source obligation inventory"
    elif (current |> List.map _.Id |> Set.ofList).Count <> current.Length then fail "duplicate source obligation anchors"
    elif Ok proof.Operations <> Alex.Traversal.SMTTransfer.operations current then fail "typed SMT differs from the source obligation transcription"
    elif Ok proof.Text <> Alex.Traversal.SMTTransfer.transfer current then fail "SMT text differs from the exact typed obligation operations"
    elif sourceFailure.IsSome then fail sourceFailure.Value
    elif mlirFailure.IsSome then fail mlirFailure.Value
    else Ok ()

let validateProof scope (proof: ProofEnvelope) =
    validateSourceReadiness (graph scope)
    |> Result.bind (fun () -> validateDischargedProof scope proof)

/// Backend production admission requires a current source-stage receipt before
/// native realization. Fixture catalog construction alone does not grant it.
let validateRequiredProof (catalog: Catalog) =
    let required = (graph catalog.Scope).Obligations
    match validateSourceReadiness (graph catalog.Scope), catalog.Proof with
    | Error reason, _ -> Error reason
    | _, None when not required.IsEmpty -> Error "Required proof envelope is missing for the current source obligations"
    | _, None -> Ok ()
    | _, Some proof ->
        validateProof catalog.Scope proof
        |> Result.bind (fun () ->
            if not required.IsEmpty && proof.Source.IsNone then Error "Required PSG obligations have no current compilation solver discharge"
            else Ok ())

let private imports operations =
    operations |> List.choose (function
        | MLIROp.FuncOp(FuncDecl(name, arguments, results, visibility, byval)) ->
            Some { Symbol = name; Arguments = arguments; Results = results; Visibility = visibility; Byval = byval; Boundary = None; IntrinsicWrite = None }
        | MLIROp.FuncOp(BoundaryFuncDecl(declaration, parameters, results)) ->
            Some { Symbol = declaration.Symbol; Arguments = parameters
                   Results = results; Visibility = FuncVisibility.Private
                   Byval = []; Boundary = Some declaration; IntrinsicWrite = None }
        | MLIROp.FuncOp(IntrinsicWriteDecl declaration) ->
            match IntrinsicWriteAbi.parameters declaration, IntrinsicWriteAbi.results declaration with
            | Ok parameters, Ok results ->
                Some { Symbol = declaration.Symbol; Arguments = parameters
                       Results = results; Visibility = FuncVisibility.Private
                       Byval = []; Boundary = None; IntrinsicWrite = Some declaration }
            | _ -> None
        | _ -> None)

let private spatialModules operations =
    operations |> List.choose (function MLIROp.SpatialModule declaration -> Some declaration | _ -> None)

let private startup scope activation =
    match activation with
    | TargetModuleActivation -> None
    | CheckedProgramStartup ->
        (graph scope).Emission.Storage.Startup
        |> Option.map (fun plan -> plan.EntryLambda, plan.Symbol)

let private regionHash scope operations =
    match Alex.Generation.serialize (graph scope).Platform.Pointer (Some "main") operations with
    | Ok text -> contentHash text
    | Error _ -> None

/// Read only the source-issued FFI consumption census. The initial retained
/// cohort has no foreign/storage authority in scalar regions; Common owns it.
let private consumedClaims (catalog: Catalog) =
    let revision = graph catalog.Scope
    let uses = revision.Emission.Numeric.ForeignResultUses
    let writableUses = revision.Emission.Boundary.WritableBufferUses |> Map.toList |> List.map snd
    let readOnlyUses = revision.Emission.Boundary.ReadOnlyBufferUses |> Map.toList |> List.map snd
    let borrowedViewUses = revision.Emission.Boundary.BorrowedResultViewUses |> Map.toList |> List.map snd
    let optionalClaims =
        revision.Obligations |> List.choose (fun info ->
            match info.Body with
            | ObligationBody.OptionalEntryArgumentConversion model -> Some(info, model)
            | _ -> None)
    let currentOptionalClaims =
        revision.CurrentClaims |> Map.toList |> List.choose (fun (_, info) ->
            match info.Body with
            | ObligationBody.OptionalEntryArgumentConversion _ | ObligationBody.OptionalEntryAbsenceArgumentConversion _ -> Some info
            | _ -> None)
    let absenceClaims = revision.Obligations |> List.choose (fun info ->
        match info.Body with ObligationBody.OptionalEntryAbsenceArgumentConversion model -> Some(info, model) | _ -> None)
    let bufferAbsenceClaims =
        revision.Obligations |> List.choose (fun info ->
            match info.Body with
            | ObligationBody.BufferAbsenceArgumentConversion model -> Some(info, model)
            | _ -> None)
    let currentBufferAbsenceClaims =
        revision.CurrentClaims |> Map.toList |> List.choose (fun (_, info) ->
            match info.Body with
            | ObligationBody.BufferAbsenceArgumentConversion _ -> Some info
            | _ -> None)
    let sharedPlacements =
        revision.Emission.Boundary.SharedBufferPlacements
        |> Map.toList
        |> List.map snd
        |> List.sortBy (fun row -> NodeId.value row.Identity)
    let sharedViewUses =
        revision.Emission.Boundary.SharedBufferViewUses
        |> Map.toList
        |> List.map snd
    let sharedObligationClaims =
        revision.Obligations |> List.choose (fun info ->
            match info.Body with
            | ObligationBody.SharedBufferPlacementObligation ob -> Some(info, ob)
            | _ -> None)
    let currentSharedClaims =
        revision.CurrentClaims |> Map.toList |> List.choose (fun (citizen, info) ->
            match info.Body with
            | ObligationBody.SharedBufferPlacementObligation _ -> Some(citizen, info)
            | _ -> None)
    let issuedSharedCitizens =
        sharedPlacements
        |> List.collect _.Obligations
        |> List.distinct
    let sharedCallSites =
        sharedViewUses
        |> List.collect (fun viewUse ->
            viewUse.RegionAcquisitionCall :: Option.toList viewUse.RegionReleaseCall
            @ viewUse.SyncCalls @ viewUse.ForeignUseCalls)

    let pairs =
        uses
        |> List.collect (fun account -> account.Claims |> List.map (fun (role, citizen) -> account, role, citizen))

    let citizens = pairs |> List.map (fun (_, _, citizen) -> citizen)

    let current =
        revision.CurrentClaims
        |> Map.toList
        |> List.choose (fun (citizen, claim) ->
            match claim.Body with
            | ObligationBody.ForeignResultCoverage _ -> Some citizen
            | ObligationBody.IntegerRepresentationCoverage _ when
                pairs |> List.exists (fun (_, role, issued) ->
                    role = ForeignResultProofRole.AbiNarrowing && issued = citizen) -> Some citizen
            | _ -> None)

    let fail reason =
        Error("Witness foreign consumption: " + reason)

    let common =
        catalog.Regions
        |> List.filter (fun region -> region.Region.Flavor = WitnessRegionKind.Common)

    if
        citizens.Length <> (Set.ofList citizens).Count
        || Set.ofList citizens <> Set.ofList current
    then
        fail "missing, duplicate or extra source-issued foreign claim citizens"
    elif ((optionalClaims |> List.map fst) @ (absenceClaims |> List.map fst) |> List.sortBy (fun (info: ObligationInfo) -> info.Id))
         <> (currentOptionalClaims |> List.sortBy (fun (info: ObligationInfo) -> info.Id)) then
        fail "optional entry consumption differs from the exact current required claims"
    elif (bufferAbsenceClaims |> List.map fst |> List.sortBy (fun (info: ObligationInfo) -> info.Id))
         <> (currentBufferAbsenceClaims |> List.sortBy (fun (info: ObligationInfo) -> info.Id)) then
        fail "buffer absence consumption differs from the exact current required claims"
    elif (sharedObligationClaims |> List.map fst |> List.sortBy (fun (info: ObligationInfo) -> info.Id))
         <> (currentSharedClaims |> List.map snd |> List.sortBy (fun (info: ObligationInfo) -> info.Id))
         || Set.ofList issuedSharedCitizens <> (currentSharedClaims |> List.map fst |> Set.ofList) then
        fail "shared-buffer placement consumption differs from the exact current required claims"
    elif (not pairs.IsEmpty || not writableUses.IsEmpty || not readOnlyUses.IsEmpty || not borrowedViewUses.IsEmpty || not optionalClaims.IsEmpty || not absenceClaims.IsEmpty || not bufferAbsenceClaims.IsEmpty || not sharedPlacements.IsEmpty || not sharedViewUses.IsEmpty || not sharedObligationClaims.IsEmpty) && common.Length <> 1 then
        fail "foreign consumption requires exactly one current Common region"
    elif (not sharedPlacements.IsEmpty || not sharedViewUses.IsEmpty)
         && (BoundaryAbi.sharedBufferIntegrityIn revision |> Result.isError) then
        fail "shared-buffer placement consumption failed boundary integrity"
    elif
        not pairs.IsEmpty
        && (uses
            |> List.exists (fun account -> not (common.Head.Region.Members.Contains account.Application.Call)))
    then
        fail "foreign call is outside the supported Common region"
    elif writableUses |> List.exists (fun account -> not (common.Head.Region.Members.Contains account.Call)) then
        fail "writable call is outside the supported Common region"
    elif readOnlyUses |> List.exists (fun account -> not (common.Head.Region.Members.Contains account.Call)) then
        fail "read-only buffer call is outside the supported Common region"
    elif borrowedViewUses |> List.exists (fun account -> not (common.Head.Region.Members.Contains account.Call)) then
        fail "borrowed result view call is outside the supported Common region"
    elif optionalClaims |> List.exists (fun (_, model) -> not (common.Head.Region.Members.Contains model.Call)) then
        fail "optional entry call is outside the supported Common region"
    elif absenceClaims |> List.exists (fun (_, model) -> not (common.Head.Region.Members.Contains model.Call)) then
        fail "optional absence call is outside the supported Common region"
    elif bufferAbsenceClaims |> List.exists (fun (_, model) -> not (common.Head.Region.Members.Contains model.Call)) then
        fail "buffer absence call is outside the supported Common region"
    elif sharedCallSites |> List.exists (fun site -> not (common.Head.Region.Members.Contains site)) then
        fail "shared-buffer call is outside the supported Common region"
    else
        let projected =
            pairs
            |> List.fold
                (fun state (account, role, citizen) ->
                    state
                    |> Result.bind (fun held ->
                        match revision.CurrentClaims.TryFind citizen with
                        | Some info when List.contains info revision.Obligations ->
                            match info.Body with
                            | ObligationBody.ForeignResultCoverage model when
                                model.Application = account.Application && model.Role = role
                                ->
                                ForeignResultCoverage.ofModel model
                                |> Result.bind (fun projection ->
                                    match model.Application.Hypothesis, account.Participants with
                                    | None, _ -> fail "foreign consumption has no behavior hypothesis"
                                    | _, ParticipantEvidence.Pending _ -> fail "conditional consumption has pending source participants"
                                    | Some hypothesis, ParticipantEvidence.Established participants ->
                                        let destinationReusable =
                                            model.DestinationDeclaration.IsNone || model.DestinationIdentity.IsSome

                                        let row =
                                            {
                                                Identity = info.Id
                                                Premises = ForeignResultCoverage.smtLib projection.Premises
                                                Proposition = ForeignResultCoverage.smtLib projection.Conclusion
                                                HypothesisIdentity = Some hypothesis.Identity
                                                HypothesisVersion = Some hypothesis.Version
                                                HypothesisSource = Some hypothesis.Source
                                                Participants = participants
                                                AbiIdentity = model.AbiIdentity
                                                DestinationIdentity = model.DestinationIdentity
                                                Reusable =
                                                    info.Id.StartsWith("foreign_result_", StringComparison.Ordinal)
                                                    && model.AbiIdentity.IsSome
                                                    && destinationReusable
                                            }

                                        Ok(row :: held))
                            | ObligationBody.IntegerRepresentationCoverage(lower, upper, minimum, maximum) when
                                role = ForeignResultProofRole.AbiNarrowing
                                && account.Application.Hypothesis.IsNone ->
                                match account.Participants with
                                | ParticipantEvidence.Established participants when
                                    participants |> List.exists (fun row -> row.Role = ParticipantRole.ForeignResultAbi)
                                    && (revision.Emission.Numeric.Values.TryFind account.Application.Call
                                        |> Option.exists (fun carrier ->
                                            carrier.Obligations |> List.exists (fun proof ->
                                                revision.CurrentClaims.TryFind proof
                                                |> Option.exists (fun current -> current.Body = info.Body))))
                                    && revision.ObligationSources.TryFind citizen = Some [participants |> List.map _.Node] ->
                                    // The PSG integrity owner checks the exact ABI/carrier embedding.
                                    // Read its ground coverage claim; do not invent a result contract.
                                    Ok({
                                        Identity = info.Id
                                        Premises = "true"
                                        Proposition =
                                            ForeignResultCoverage.Predicate.And [
                                                ForeignResultCoverage.Predicate.LessOrEqual(
                                                    ForeignResultCoverage.Term.Constant minimum,
                                                    ForeignResultCoverage.Term.Constant lower)
                                                ForeignResultCoverage.Predicate.LessOrEqual(
                                                    ForeignResultCoverage.Term.Constant upper,
                                                    ForeignResultCoverage.Term.Constant maximum)
                                            ] |> ForeignResultCoverage.smtLib
                                        HypothesisIdentity = None
                                        HypothesisVersion = None
                                        HypothesisSource = None
                                        Participants = participants
                                        AbiIdentity = None
                                        DestinationIdentity = None
                                        // This carrier has no published durable premise identities yet.
                                        Reusable = false
                                    } :: held)
                                | _ -> fail "ABI ingress lacks its established source participants or current carrier claim"
                            | _ -> fail "claim differs from its exact invocation and proof role"
                        | _ -> fail "foreign use lacks its exact current required claim"))
                (Ok [])

        let writable =
            writableUses
            |> List.fold (fun state account ->
                state |> Result.bind (fun held ->
                    match revision.Emission.Boundary.WritableBufferDeclarations.TryFind account.Declaration with
                    | None -> fail "writable consumption has no exact current declaration"
                    | Some declaration ->
                        [account.CountCoverage; account.StorageCoverage]
                        |> List.fold (fun claims citizen ->
                            claims |> Result.bind (fun rows ->
                                match revision.CurrentClaims.TryFind citizen, revision.ObligationSources.TryFind citizen with
                                | Some info, Some [support] when List.contains info revision.Obligations
                                                               && not support.IsEmpty && support.Head = account.Call
                                                               && (Set.ofList support).Count = support.Length
                                                               && Set.isSubset (Set.ofList support) account.Participants ->
                                    match info.Body with
                                    | ObligationBody.IntegerRepresentationCoverage(lower, upper, minimum, maximum) ->
                                        let participants =
                                            support |> List.mapi (fun ordinal node ->
                                                { Node = node
                                                  Role = if ordinal = 0 then ParticipantRole.Site
                                                         elif node = account.ByteFormat then ParticipantRole.RepresentationDeclaration
                                                         else ParticipantRole.Construction
                                                  Ordinal = ordinal; Group = account.Call })
                                        let constant = ForeignResultCoverage.Term.Constant
                                        let atMost left right = ForeignResultCoverage.Predicate.LessOrEqual(constant left, constant right)
                                        let hypothesis = declaration.Contract.Hypothesis
                                        Ok({ Identity = info.Id
                                             Premises = "true"
                                             Proposition = ForeignResultCoverage.Predicate.And [atMost lower upper; atMost minimum lower; atMost upper maximum]
                                                           |> ForeignResultCoverage.smtLib
                                             HypothesisIdentity = Some hypothesis.Identity
                                             HypothesisVersion = Some hypothesis.Version
                                             HypothesisSource = Some hypothesis.Source
                                             Participants = participants
                                             AbiIdentity = None; DestinationIdentity = None
                                             // Source incidence is current; durable declaration incarnations are not published yet.
                                             Reusable = false } :: rows)
                                    | _ -> fail "writable consumption differs from its exact current coverage citizen"
                                | _ -> fail "writable consumption lost its exact required claim or ordered source support")) (Ok held))) (Ok [])

        let optional =
            optionalClaims |> List.fold (fun state ((info: ObligationInfo), (model: OptionalEntryArgumentConversionModel)) ->
                state |> Result.bind (fun held ->
                    let citizen = revision.CurrentClaims |> Map.toList |> List.tryFind (fun (_, current) -> current = info) |> Option.map fst
                    match revision.Emission.Boundary.Calls.TryFind model.Call,
                          revision.Emission.Boundary.CallbackInvocations.TryFind model.Invocation,
                          citizen |> Option.bind revision.CurrentClaims.TryFind,
                          citizen |> Option.bind revision.ObligationSources.TryFind with
                    | Some call, Some invocation, Some current, Some [support]
                        when current = info && not support.IsEmpty && support.Head = model.Call
                             && (Set.ofList support).Count = support.Length
                             && Set.isSubset (Set.ofList support) call.Participants ->
                        match List.tryItem model.Parameter call.Arguments with
                        | Some operand ->
                            let currentConversion =
                                match operand.OptionalEntry with
                                | Some (BoundaryOptionalEntryChoice.Conditional _) ->
                                    BoundaryAbi.optionalEntryConditionalAt revision call model.Parameter operand
                                    |> Result.map (fun (_, _, _, _, (_, selected, actualModel), _) -> selected, actualModel)
                                | _ ->
                                    BoundaryAbi.optionalEntryConversionAt revision call model.Parameter operand
                                    |> Result.map (fun (_, selected, actualModel) -> selected, actualModel)
                            currentConversion
                            |> Result.bind (fun (selected, actualModel) ->
                                if selected <> info || actualModel <> model then fail "optional entry consumption changed its current claim"
                                else
                                    OptionalEntryArgumentProof.project model
                                    |> Result.map (fun projection ->
                                        let hypothesis = invocation.Contract.Hypothesis
                                        { Identity = info.Id
                                          Premises = ResourceProof.smtLib projection.Premises
                                          Proposition = ResourceProof.smtLib projection.Conclusion
                                          HypothesisIdentity = Some hypothesis.Identity
                                          HypothesisVersion = Some hypothesis.Version
                                          HypothesisSource = Some hypothesis.Source
                                          Participants = support |> List.mapi (fun ordinal node ->
                                              { Node = node; Role = if ordinal = 0 then ParticipantRole.Site else ParticipantRole.Source
                                                Ordinal = ordinal; Group = model.Call })
                                          AbiIdentity = None; DestinationIdentity = None
                                          // Current per-use source and target checks confer no durable reuse authority.
                                          Reusable = false } :: held))
                        | None -> fail "optional entry consumption lost its exact argument ordinal"
                    | _ -> fail "optional entry consumption lost its exact current claim, invocation or source support")) (Ok [])

        let absent =
            absenceClaims |> List.fold (fun state ((info: ObligationInfo), (model: OptionalEntryAbsenceArgumentConversionModel)) ->
                state |> Result.bind (fun held ->
                    let citizen = revision.CurrentClaims |> Map.toList |> List.tryFind (fun (_, current) -> current = info) |> Option.map fst
                    match revision.Emission.Boundary.Calls.TryFind model.Call,
                          citizen |> Option.bind revision.ObligationSources.TryFind with
                    | Some call, Some [support] when not support.IsEmpty && support.Head = model.Call
                                                   && (Set.ofList support).Count = support.Length
                                                   && Set.isSubset (Set.ofList support) call.Participants ->
                        match List.tryItem model.Parameter call.Arguments with
                        | Some operand ->
                            let currentAbsence =
                                match operand.OptionalEntry with
                                | Some (BoundaryOptionalEntryChoice.Conditional _) ->
                                    BoundaryAbi.optionalEntryConditionalAt revision call model.Parameter operand
                                    |> Result.map (fun (_, _, _, _, _, (_, selected, actualModel, absence)) -> selected, actualModel, absence)
                                | _ ->
                                    BoundaryAbi.optionalEntryAbsenceConversionAt revision call model.Parameter operand
                                    |> Result.map (fun (_, selected, actualModel, absence) -> selected, actualModel, absence)
                            currentAbsence
                            |> Result.bind (fun (selected, actualModel, absence) ->
                                if selected <> info || actualModel <> model then fail "optional absence consumption changed its current claim"
                                else OptionalEntryArgumentProof.projectAbsence model |> Result.map (fun projection ->
                                    let hypothesis = absence.Contract.Hypothesis
                                    { Identity = info.Id
                                      Premises = ResourceProof.smtLib projection.Premises
                                      Proposition = ResourceProof.smtLib projection.Conclusion
                                      HypothesisIdentity = Some hypothesis.Identity
                                      HypothesisVersion = Some hypothesis.Version
                                      HypothesisSource = Some hypothesis.Source
                                      Participants = support |> List.mapi (fun ordinal node ->
                                          { Node = node; Role = if ordinal = 0 then ParticipantRole.Site else ParticipantRole.Source
                                            Ordinal = ordinal; Group = model.Call })
                                      AbiIdentity = None; DestinationIdentity = None; Reusable = false } :: held))
                        | None -> fail "optional absence consumption lost its exact argument ordinal"
                    | _ -> fail "optional absence consumption lost its exact current claim or ordered source support")) (Ok [])

        let readOnly =
            readOnlyUses
            |> List.fold (fun state account ->
                state |> Result.bind (fun held ->
                    match revision.Emission.Boundary.ReadOnlyBufferDeclarations.TryFind account.Declaration, account.Participants with
                    | None, _ -> fail "read-only buffer consumption has no exact current declaration"
                    | _, ParticipantEvidence.Pending _ -> fail "read-only buffer consumption has pending source participants"
                    | Some _, ParticipantEvidence.Established [] -> fail "read-only buffer consumption lacks established source participants"
                    | Some declaration, ParticipantEvidence.Established participants ->
                        let hypothesis = declaration.Contract.Hypothesis
                        let makeRow (info: ObligationInfo) proposition =
                            { Identity = info.Id
                              Premises = "true"
                              Proposition = proposition
                              HypothesisIdentity = Some hypothesis.Identity
                              HypothesisVersion = Some hypothesis.Version
                              HypothesisSource = Some hypothesis.Source
                              Participants = participants
                              AbiIdentity = None
                              DestinationIdentity = None
                              Reusable = false }
                        let consumeCitizen citizen project =
                            match revision.CurrentClaims.TryFind citizen, revision.ObligationSources.TryFind citizen with
                            | Some info, Some [support] when List.contains info revision.Obligations
                                                           && not support.IsEmpty
                                                           && List.contains account.Call support
                                                           && (Set.ofList support).Count = support.Length ->
                                project info |> Result.map (makeRow info)
                            | _ -> fail "read-only buffer consumption lost its exact required claim or source support"
                        let retentionResult =
                            consumeCitizen account.RetentionProof (fun info ->
                                match info.Body with
                                | ObligationBody.BufferRetentionDomination model
                                    when model.Call = account.Call && model.Declaration = account.Declaration
                                         && model.Buffer = account.Buffer && model.Residence = account.Residence ->
                                    Alex.Traversal.SMTTransfer.transfer [info]
                                | _ -> fail "read-only buffer retention claim differs from its per-use account")
                        let crossingResult =
                            match account.Crossing with
                            | BoundaryReadOnlyBufferCrossing.ExplicitZeroCopy(countParameter, countNode, extentCapacity, extentCoverage) ->
                                consumeCitizen extentCoverage (fun info ->
                                    match info.Body with
                                    | ObligationBody.ZeroCopyBufferExtent model
                                        when model.Call = account.Call && model.Declaration = account.Declaration
                                             && model.Parameter = account.Parameter && model.CountParameter = countParameter
                                             && model.Buffer = account.Buffer && model.Count = countNode
                                             && model.ExtentCapacity = extentCapacity ->
                                        Alex.Traversal.SMTTransfer.transfer [info]
                                    | _ -> fail "read-only buffer zero-copy extent claim differs from its per-use account")
                            | BoundaryReadOnlyBufferCrossing.StaticImageNulBorrowed(poolEntry, _, byteLength, terminationProof) ->
                                consumeCitizen terminationProof (fun info ->
                                    match info.Body with
                                    | ObligationBody.UncountedPathTermination model
                                        when model.Call = account.Call && model.Declaration = account.Declaration
                                             && model.Parameter = account.Parameter && model.Source = account.Buffer
                                             && model.Mode = UncountedPathStagingMode.StaticImageZeroCopy poolEntry
                                             && model.ByteLength = byteLength ->
                                        Alex.Traversal.SMTTransfer.transfer [info]
                                    | _ -> fail "read-only buffer static NUL-termination claim differs from its per-use account")
                            | BoundaryReadOnlyBufferCrossing.CallScopedNulStaged(stagingBuffer, capacity, byteLength, terminationProof) ->
                                consumeCitizen terminationProof (fun info ->
                                    match info.Body with
                                    | ObligationBody.UncountedPathTermination model
                                        when model.Call = account.Call && model.Declaration = account.Declaration
                                             && model.Parameter = account.Parameter && model.Source = account.Buffer
                                             && model.Mode = UncountedPathStagingMode.CallScopedStaged(stagingBuffer, capacity)
                                             && model.ByteLength = byteLength ->
                                        Alex.Traversal.SMTTransfer.transfer [info]
                                    | _ -> fail "read-only buffer staged NUL-termination claim differs from its per-use account")
                        let exclusivityResult =
                            match account.AccessExclusivityProof with
                            | None -> Ok []
                            | Some exclusivityCitizen ->
                                consumeCitizen exclusivityCitizen (fun info ->
                                    match info.Body with
                                    | ObligationBody.BufferRetentionDomination model
                                        when model.Call = account.Call && model.Declaration = account.Declaration
                                             && model.Buffer = account.Buffer ->
                                        Alex.Traversal.SMTTransfer.transfer [info]
                                    | _ -> fail "read-only buffer access exclusivity claim differs from its per-use account")
                                |> Result.map List.singleton
                        let elementCoverageMatches =
                            revision.CurrentClaims
                            |> Map.toList
                            |> List.choose (fun (citizen, info) ->
                                if info.Kind = "foreign-readonly-buffer-element-coverage" then
                                    match revision.ObligationSources.TryFind citizen with
                                    | Some [support] when List.contains account.Call support
                                                       && List.contains account.Declaration support
                                                       && List.contains account.Buffer support ->
                                        Some(citizen, info, support)
                                    | _ -> None
                                else None)
                        let elementCoverageResult =
                            match elementCoverageMatches with
                            | [] -> Ok []
                            | [_, info, support]
                                when List.contains info revision.Obligations
                                     && not support.IsEmpty
                                     && (Set.ofList support).Count = support.Length ->
                                match info.Body with
                                | ObligationBody.IntegerRepresentationCoverage(lower, upper, minimum, maximum) ->
                                    let constant = ForeignResultCoverage.Term.Constant
                                    let atMost left right = ForeignResultCoverage.Predicate.LessOrEqual(constant left, constant right)
                                    let proposition =
                                        ForeignResultCoverage.Predicate.And [atMost lower upper; atMost minimum lower; atMost upper maximum]
                                        |> ForeignResultCoverage.smtLib
                                    Ok [makeRow info proposition]
                                | _ -> fail "read-only buffer element-coverage claim differs from its declared element range"
                            | _ -> fail "read-only buffer consumption lost its exact element-coverage claim"
                        retentionResult
                        |> Result.bind (fun retRow ->
                            crossingResult |> Result.bind (fun crossRow ->
                                exclusivityResult |> Result.bind (fun exclRows ->
                                    elementCoverageResult |> Result.map (fun elemRows ->
                                        retRow :: crossRow :: exclRows @ elemRows @ held)))))) (Ok [])

        let borrowedViews =
            borrowedViewUses
            |> List.fold (fun state account ->
                state |> Result.bind (fun held ->
                    match revision.Emission.Boundary.BorrowedResultViewDeclarations.TryFind account.Declaration, account.Participants with
                    | None, _ -> fail "borrowed result view consumption has no exact current declaration"
                    | _, ParticipantEvidence.Pending _ -> fail "borrowed result view consumption has pending source participants"
                    | Some _, ParticipantEvidence.Established [] -> fail "borrowed result view consumption lacks established source participants"
                    | Some declaration, ParticipantEvidence.Established participants ->
                        match revision.CurrentClaims.TryFind account.ScopeProof, revision.ObligationSources.TryFind account.ScopeProof with
                        | Some info, Some [support] when List.contains info revision.Obligations
                                                       && not support.IsEmpty
                                                       && List.contains account.Call support
                                                       && (Set.ofList support).Count = support.Length ->
                            match info.Body with
                            | ObligationBody.BorrowedResultViewScope model
                                when model.Call = account.Call && model.Declaration = account.Declaration
                                     && model.Owner = account.Owner && model.View = account.View
                                     && model.CallOrder = account.CallOrder
                                     && model.InvalidationOrders = account.InvalidationOrders
                                     && model.ReadOrders = account.ReadOrders
                                     && model.NullToNoneBoundary = account.NullToNoneBoundary ->
                                let hypothesis = declaration.Contract.Hypothesis
                                match Alex.Traversal.SMTTransfer.transfer [info] with
                                | Ok proposition ->
                                    Ok({ Identity = info.Id
                                         Premises = "true"
                                         Proposition = proposition
                                         HypothesisIdentity = Some hypothesis.Identity
                                         HypothesisVersion = Some hypothesis.Version
                                         HypothesisSource = Some hypothesis.Source
                                         Participants = participants
                                         AbiIdentity = None
                                         DestinationIdentity = None
                                         Reusable = false } :: held)
                                | Error reason -> fail reason
                            | _ -> fail "borrowed result view scope claim differs from its per-use account"
                        | _ -> fail "borrowed result view consumption lost its exact required claim or source support")) (Ok [])

        let bufferAbsent =
            bufferAbsenceClaims |> List.fold (fun state ((info: ObligationInfo), (model: BufferAbsenceArgumentConversionModel)) ->
                state |> Result.bind (fun held ->
                    let citizen = revision.CurrentClaims |> Map.toList |> List.tryFind (fun (_, current) -> current = info) |> Option.map fst
                    match revision.Emission.Boundary.Calls.TryFind model.Call,
                          citizen |> Option.bind revision.ObligationSources.TryFind with
                    | Some call, Some [support] when not support.IsEmpty && support.Head = model.Call
                                                   && (Set.ofList support).Count = support.Length
                                                   && Set.isSubset (Set.ofList support) call.Participants ->
                        match List.tryItem model.Parameter call.Arguments with
                        | Some operand ->
                            let currentSelection =
                                match operand.BufferAbsence with
                                | Some (BoundaryBufferAbsenceChoice.Conditional _) ->
                                    BoundaryAbi.bufferAbsenceConditionalAt revision call model.Parameter operand
                                    |> Result.bind (fun (_, _, _, _, presentArm, absentArm) ->
                                        if model.SourceCase = presentArm.CaseOrdinal then Ok presentArm
                                        elif model.SourceCase = absentArm.CaseOrdinal then Ok absentArm
                                        else Error "buffer absence conditional arm case ordinal mismatch")
                                | _ ->
                                    BoundaryAbi.bufferAbsenceConversionAt revision call model.Parameter operand
                            match currentSelection, revision.Emission.Boundary.BufferAbsences.TryFind model.Absence with
                            | Ok selected, Some absence
                                when selected.Construction = model.Construction
                                     && selected.CaseOrdinal = model.SourceCase
                                     && selected.Absence = model.Absence
                                     && Some selected.Obligation = citizen ->
                                BufferAbsenceArgumentProof.project model |> Result.map (fun projection ->
                                    let hypothesis = absence.Contract.Hypothesis
                                    { Identity = info.Id
                                      Premises = ResourceProof.smtLib projection.Premises
                                      Proposition = ResourceProof.smtLib projection.Conclusion
                                      HypothesisIdentity = Some hypothesis.Identity
                                      HypothesisVersion = Some hypothesis.Version
                                      HypothesisSource = Some hypothesis.Source
                                      Participants = support |> List.mapi (fun ordinal node ->
                                          { Node = node; Role = if ordinal = 0 then ParticipantRole.Site else ParticipantRole.Source
                                            Ordinal = ordinal; Group = model.Call })
                                      AbiIdentity = None; DestinationIdentity = None; Reusable = false } :: held)
                            | _ -> fail "buffer absence consumption changed its current claim"
                        | None -> fail "buffer absence consumption lost its exact argument ordinal"
                    | _ -> fail "buffer absence consumption lost its exact current claim or ordered source support")) (Ok [])

        let sharedBuffer =
            issuedSharedCitizens
            |> List.fold (fun state citizen ->
                state |> Result.bind (fun held ->
                    let citingPlacements =
                        sharedPlacements
                        |> List.filter (fun row -> List.contains citizen row.Obligations)
                    let participantsResult =
                        citingPlacements
                        |> List.fold (fun pState row ->
                            pState |> Result.bind (fun acc ->
                                match row.Participants with
                                | ParticipantEvidence.Established ps when not ps.IsEmpty -> Ok(acc @ ps)
                                | ParticipantEvidence.Established _ -> fail "shared-buffer placement consumption lacks established source participants"
                                | ParticipantEvidence.Pending _ -> fail "shared-buffer placement consumption has pending source participants"))
                            (Ok [])
                        |> Result.map List.distinct
                    match participantsResult, revision.CurrentClaims.TryFind citizen, revision.ObligationSources.TryFind citizen with
                    | Error err, _, _ -> Error err
                    | Ok participants, Some info, Some supportGroups
                        when not citingPlacements.IsEmpty
                             && List.contains info revision.Obligations
                             && not supportGroups.IsEmpty ->
                        match info.Body with
                        | ObligationBody.SharedBufferPlacementObligation placementOb
                            when sharedBufferPlacementAnchor info placementOb |> Result.isOk ->
                            match Alex.Traversal.SMTTransfer.transfer [info] with
                            | Ok proposition ->
                                Ok({ Identity = info.Id
                                     Premises = BAREWire.Platform.Obligations.smtLibPremises placementOb
                                     Proposition = proposition
                                     HypothesisIdentity = None
                                     HypothesisVersion = None
                                     HypothesisSource = None
                                     Participants = participants
                                     AbiIdentity = None
                                     DestinationIdentity = None
                                     Reusable = false } :: held)
                            | Error reason -> fail reason
                        | _ -> fail "shared-buffer placement consumption differs from its BAREWire obligation body"
                    | _ -> fail "shared-buffer placement consumption lost its exact required claim or source support")) (Ok [])

        projected
        |> Result.bind (fun foreignRows -> writable |> Result.map (fun writableRows -> foreignRows @ writableRows))
        |> Result.bind (fun rows -> readOnly |> Result.map (fun readOnlyRows -> rows @ readOnlyRows))
        |> Result.bind (fun rows -> borrowedViews |> Result.map (fun borrowedViewRows -> rows @ borrowedViewRows))
        |> Result.bind (fun rows -> optional |> Result.map (fun optionalRows -> rows @ optionalRows))
        |> Result.bind (fun rows -> absent |> Result.map (fun absenceRows -> rows @ absenceRows))
        |> Result.bind (fun rows -> bufferAbsent |> Result.map (fun bufferAbsenceRows -> rows @ bufferAbsenceRows))
        |> Result.bind (fun rows -> sharedBuffer |> Result.map (fun sharedBufferRows -> rows @ sharedBufferRows))
        |> Result.bind (fun rows ->
            if (rows |> List.map _.Identity |> Set.ofList).Count <> rows.Length then
                fail "duplicate issued foreign claim identities"
            else
                let rows = rows |> List.sortBy _.Identity

                catalog.Regions
                |> List.map (fun region ->
                    region.Region.Identity,
                    (if region.Region.Flavor = WitnessRegionKind.Common then
                         rows
                     else
                         []))
                |> Map.ofList
                |> Ok)

let private encodeClaim (claim: ClaimConsumption) =
    J.object
        [
            "identity", J.text claim.Identity
            "premises", J.text claim.Premises
            "proposition", J.text claim.Proposition
            "hypothesisIdentity", J.optional J.text claim.HypothesisIdentity
            "hypothesisVersion", J.optional J.text claim.HypothesisVersion
            "hypothesisSource", J.optional J.text claim.HypothesisSource
            "participants", claim.Participants |> J.list (fun row ->
                J.object ["node", J.integer (NodeId.value row.Node); "role", J.text (string row.Role)
                          "ordinal", J.integer row.Ordinal; "group", J.integer (NodeId.value row.Group)])
            "abiIdentity", J.optional J.text claim.AbiIdentity
            "destinationIdentity", J.optional J.text claim.DestinationIdentity
            "reusable", J.boolean claim.Reusable
        ]

let internal withConsumedClaims (catalog: Catalog) =
    consumedClaims catalog
    |> Result.map (fun claims ->
        { catalog with
            Regions =
                catalog.Regions
                |> List.map (fun region ->
                    { region with
                        ConsumedClaims = claims[region.Region.Identity]
                    })
        })

/// Tool pins arrive at backend admission, after the existing fresh MLIR check.
/// This derives a key account; it grants no discharge or persistent authority.
let internal validateMemoryClaimSupport (revision: Revision) (commonMembers: Set<NodeId>) citizen
        (info: ObligationInfo) (groups: NodeId list list) =
    let returned =
        revision.Emission.Memory.Operations.Values |> Seq.choose(function
            | MemoryWitnessOperation.Utf8Validation row -> row.Construction.Returned
            | _ -> None) |> Seq.toList
    let uniqueCurrent =
        (returned |> List.groupBy _.Capacity |> List.forall(fun (_,rows) -> rows.Length=1)) &&
        (returned |> List.forall(fun life -> revision.CurrentClaims.ContainsKey life.Capacity))
    let ground =
        match info.Body with
        | ObligationBody.ContinuationLayout _ | ObligationBody.CapacityFits _
        | ObligationBody.IntegerRepresentationCoverage _ -> true
        | _ -> false
    let supported =
        if not uniqueCurrent || not ground || groups.IsEmpty || (groups |> List.exists List.isEmpty) then false
        else
            match returned |> List.filter(fun life -> life.Capacity=citizen) with
            | [] -> groups |> List.forall(fun nodes -> commonMembers.Contains nodes.Head)
            | [life] ->
                let applications = groups |> List.filter(fun nodes -> nodes.Head=life.Application)
                let identities =
                    [life.Application;life.Callee;life.Declaration;life.Implementation;life.Argument;life.Formal
                     life.Body;life.Caller;life.Actual;life.Elimination;life.SomeUse;life.NoneUse
                     life.SomeBackingRetirement;life.SomeCarrierRetirement;life.NoneCarrierRetirement
                     life.Platform;life.Space] @ life.Uses |> Set.ofList |> Set.remove life.Capacity
                let external = groups |> List.filter(fun nodes -> nodes.Head<>life.Application)
                let withinLifetime = external |> List.forall(List.forall identities.Contains)
                (match info.Body with ObligationBody.CapacityFits(maximum,_) -> maximum=life.MaximumLiveBytes | _ -> false) &&
                commonMembers.Contains life.Application && withinLifetime &&
                (match applications with
                 | [nodes] ->
                     let applicationWithinLifetime = nodes |> List.forall identities.Contains
                     applicationWithinLifetime &&
                     ([life.Platform;life.Space;life.SomeBackingRetirement;life.SomeCarrierRetirement;life.NoneCarrierRetirement]
                      |> List.forall(fun node -> List.contains node nodes))
                 | _ -> false)
            | _ -> false
    if supported then Ok ()
    else Error "Witness checked-text consumption: memory claim lost its exact current ground body or ordered source support"

let internal finalizeConsumedProofsWithMemoryClaims (required: ObligationInfo list)
        (consumed: ObligationInfo list) (catalog: Catalog) =
    let memoryClaims () =
        let fail reason = Error ("Witness checked-text consumption: " + reason)
        let ordered = List.sortBy (fun (info: ObligationInfo) -> info.Id)
        let revision = graph catalog.Scope
        let common = catalog.Regions |> List.filter (fun row -> row.Region.Flavor = WitnessRegionKind.Common)
        if required.Length <> (required |> List.map _.Id |> Set.ofList).Count || ordered required <> ordered consumed then
            fail "admitted memory claims differ from the complete consumed solver census"
        elif not required.IsEmpty && common.Length <> 1 then
            fail "memory consumption requires exactly one current Common region"
        else
            required |> List.fold (fun state info ->
                state |> Result.bind (fun rows ->
                    let current = revision.CurrentClaims |> Map.toList |> List.filter (fun (_, held) -> held.Id = info.Id)
                    match current with
                    | [citizen, held] when held = info && List.contains info revision.Obligations ->
                        match revision.ObligationSources.TryFind citizen with
                        | Some groups when validateMemoryClaimSupport revision common.Head.Region.Members citizen info groups |> Result.isOk ->
                            let participants = groups |> List.collect (fun nodes ->
                                nodes |> List.mapi (fun ordinal node ->
                                    { Node = node; Role = if ordinal = 0 then ParticipantRole.Site else ParticipantRole.Source
                                      Ordinal = ordinal; Group = nodes.Head }))
                            // These three source-issued arithmetic families are unconditional.
                            // Proposition retains the canonical typed verification projection,
                            // not a bare SMT term or a separately dispatched proof query.
                            match Alex.Traversal.SMTTransfer.transfer [info] with
                            | Ok proposition ->
                                Ok ({ Identity = info.Id; Premises = "true"
                                      Proposition = proposition
                                      HypothesisIdentity = None; HypothesisVersion = None; HypothesisSource = None
                                      Participants = participants; AbiIdentity = None; DestinationIdentity = None
                                      Reusable = false } :: rows)
                            | Error reason -> fail reason
                        | _ -> fail "memory claim lost its exact current ground body or ordered source support"
                    | _ -> fail "memory claim differs from its unique current required citizen")) (Ok [])
    consumedClaims catalog
    |> Result.bind (fun expected ->
        if
            catalog.Regions
            |> List.exists (fun region -> region.ConsumedClaims <> expected[region.Region.Identity])
        then
            Error "Witness foreign consumption: stored region claim account is missing, changed or extra"
        else
            memoryClaims () |> Result.bind (fun memory ->
                let expected = expected |> Map.map (fun identity claims ->
                    let region = catalog.Regions |> List.find (fun row -> row.Region.Identity = identity)
                    (if region.Region.Flavor = WitnessRegionKind.Common then claims @ memory else claims)
                    |> List.sortBy _.Identity)
                if expected |> Map.exists (fun _ claims -> claims.Length <> (claims |> List.map _.Identity |> Set.ofList).Count) then
                    Error "Witness checked-text consumption: duplicate retained claim identities"
                elif expected |> Map.exists (fun _ claims -> not claims.IsEmpty) then
                    match catalog.Proof with
                    | Some proof ->
                        validateProof catalog.Scope proof
                        |> Result.bind (fun () ->
                            match proof.Source, proof.Mlir with
                            | Some source, Some mlir when not source.Evidence.Tools.IsEmpty && not mlir.Evidence.Tools.IsEmpty ->
                                let tool (value: ProofTool) =
                                    J.object
                                        [
                                            "executable", J.text value.Executable
                                            "sha256", J.text value.Sha256
                                            "version", J.text value.Version
                                            "arguments", J.list J.text value.Arguments
                                        ]

                                let pins =
                                    J.object
                                        [
                                            "source", J.list tool source.Evidence.Tools
                                            "mlir", J.list tool mlir.Evidence.Tools
                                        ]

                                expected
                                |> Map.map (fun _ claims ->
                                    claims
                                    |> List.map (fun claim ->
                                        let validity =
                                            J.object [ "claim", encodeClaim claim; "tools", pins ] |> J.serialize |> hash

                                        { Claim = claim; Validity = validity }))
                                |> Ok
                            | _ ->
                                Error
                                    "Witness foreign consumption: current source and MLIR checker pins are required before object reuse")
                    | None -> Error "Witness foreign consumption: current proof receipts are required before object reuse"
                else
                    expected |> Map.map (fun _ _ -> []) |> Ok))

let finalizeConsumedProofs (catalog: Catalog) =
    finalizeConsumedProofsWithMemoryClaims [] [] catalog

let private validateRegions scope operations definitions (catalog: Catalog) =
    let regions = catalog.Regions
    if regions.IsEmpty then Ok ()
    else
        let revision = graph scope
        let expected = revision.Codata.WitnessSegmentation |> Option.map _.Regions |> Option.defaultValue []
        let current = regions |> List.map _.Region
        let expectedById = expected |> List.map (fun region -> region.Identity, region) |> Map.ofList
        let currentById = current |> List.map (fun region -> region.Identity, region) |> Map.ofList
        let consumption = consumedClaims catalog
        if expected.IsEmpty || expectedById <> currentById || currentById.Count <> current.Length then
            Error "region inventory differs from the complete current Baker segmentation"
        elif regions |> List.exists (fun region -> not (sameScope scope region.Scope)) then
            Error "region output belongs to a different current graph or witness run"
        elif (regions |> List.collect _.Operations) <> operations then
            Error "region operations do not exactly cover the assembled portable module"
        elif (regions |> List.collect _.Definitions |> List.map _.Operation) <> (definitions |> List.map _.Operation) then
            Error "region definitions do not exactly cover current definition correspondence"
        elif regions |> List.exists (fun region -> region.ContentHash <> regionHash scope region.Operations) then
            Error "region operation content changed after catalog construction"
        elif regions |> List.exists (fun region ->
            region.Definitions |> List.exists (fun definition ->
                validateOccurrence scope definition.Occurrence |> Result.isError ||
                not (region.Region.Members.Contains definition.Occurrence.Focus.Id))) then
            Error "region definition lacks a current occurrence in its published members"
        elif regions |> List.exists (fun region ->
            (region.Operations |> List.filter isOwnedOperation) <> (region.Definitions |> List.map _.Operation)) then
            Error "region has missing or changed definition ownership"
        else
            match consumption with
            | Error err -> Error err
            | Ok consumed ->
                if regions |> List.exists (fun region -> region.ConsumedClaims <> consumed[region.Region.Identity]) then
                    Error "region has missing, changed or extra consumed foreign claims"
                else Ok ()

let validate scope operations text writable (catalog: Catalog) =
    let fail message = Error ("Witness artifact catalog: " + message)
    if not (sameScope scope catalog.Scope) then fail "different graph snapshot or witness run"
    else
        match catalog.Units with
        | [unit] when unit.Id = "whole-module" && sameScope scope unit.Scope ->
            let definitions = operations |> List.filter isOwnedOperation
            let recorded = unit.Definitions |> List.map _.Operation
            let symbols = definitions |> List.choose definitionSymbol
            let occurrenceFailure =
                unit.Definitions |> List.tryPick (fun row ->
                    match validateOccurrence scope row.Occurrence with Error message -> Some message | Ok () -> None)
            let all = operations |> List.collect (flatten >> Seq.toList)
            let signatures =
                all |> List.choose (function
                    | MLIROp.FuncOp(FuncDef(name, args, results, _, _))
                    | MLIROp.NoUnwindFunction(FuncDef(name, args, results, _, _)) -> Some(name, (List.map snd args, results))
                    | MLIROp.FuncOp(FuncDecl(name, args, results, _, _)) -> Some(name, (args, results))
                    | MLIROp.FuncOp(BoundaryFuncDecl(declaration, parameters, results)) ->
                        Some(declaration.Symbol, (parameters, results))
                    | MLIROp.FuncOp(IntrinsicWriteDecl declaration) ->
                        match IntrinsicWriteAbi.parameters declaration, IntrinsicWriteAbi.results declaration with
                        | Ok parameters, Ok results -> Some(declaration.Symbol, (parameters, results))
                        | _ -> None
                    | _ -> None)
                |> List.groupBy fst
            let conflicting = signatures |> List.exists (fun (_, rows) -> rows |> List.map snd |> List.distinct |> List.length <> 1)
            let signatureMap = signatures |> List.map (fun (name, rows) -> name, snd rows.Head) |> Map.ofList
            let globalTypes =
                definitions |> List.choose (function
                    | MLIROp.GlobalMemref(name, ty, _) -> Some(name, ty)
                    | MLIROp.GlobalArray(name, ty, _) -> Some(name, ty)
                    | MLIROp.GlobalString(name, _, length, _) -> Some(name, TMemRefStatic(length, TInt(IntWidth 8)))
                    | MLIROp.GlobalBytePool(name, bytes, _, _) -> Some(name, TMemRefStatic(bytes.Length, TInt(IntWidth 8)))
                    | _ -> None) |> Map.ofList
            let referenceFailure =
                all |> List.tryPick (function
                    | MLIROp.FuncOp(FuncCall(results, name, args)) ->
                        if signatureMap.TryFind name = Some(List.map (fun (v: Val) -> v.Type) args, List.map (fun (v: Val) -> v.Type) results) then None
                        else Some (sprintf "unowned or mistyped function call '%s'" name)
                    | MLIROp.FuncOp(FuncConstant(_, name, ty)) ->
                        match signatureMap.TryFind name with
                        | Some(args, results) when ty = TFunc(args, results) -> None
                        | _ -> Some(sprintf "unowned or mistyped function address '%s'" name)
                    | MLIROp.MemRefOp(MemRefOp.GetGlobal(_, name, ty)) when globalTypes.TryFind name <> Some ty ->
                        Some(sprintf "unowned or mistyped global reference '%s'" name)
                    | _ -> None)
            let duplicateRecords = recorded |> List.distinct |> List.length <> recorded.Length
            let ownedWritable = definitions |> List.choose (function MLIROp.GlobalMemref(name, _, Some entry) -> Some(name, entry) | _ -> None)
            let unownedWritable = definitions |> List.exists (function MLIROp.GlobalMemref(_, _, None) -> true | _ -> false)
            let opaque = definitions |> List.exists (function MLIROp.RawMLIR _ -> true | _ -> false)
            let expectedStartup = startup scope catalog.Activation
            let boundaryFailure =
                let resources = operations |> List.choose (function MLIROp.ResourceImport declaration -> Some declaration | _ -> None)
                let retained = (unit.Imports |> List.choose _.Boundary) @ resources
                let writes = unit.Imports |> List.choose _.IntrinsicWrite
                let publication = (graph scope).Emission.Boundary
                let retainedMap = retained |> List.map (fun declaration -> declaration.Identity, declaration) |> Map.ofList
                let writeMap = writes |> List.map (fun declaration -> declaration.Identity, declaration) |> Map.ofList
                let allResources = all |> List.choose (function MLIROp.ResourceImport declaration -> Some declaration | _ -> None)
                let calls = all |> List.choose (function ResourceCall(site, _, _) -> Some site | _ -> None)
                let expectedCalls = publication.Calls |> Map.toList |> List.choose (fun (site, call) -> if call.Resource.IsSome then Some site else None) |> Set.ofList
                let writableSites = publication.WritableBufferUses.Keys |> Seq.map fst |> Set.ofSeq
                let writableCalls =
                    all |> List.choose (function
                        | WritableBufferCall(site, arguments, result) -> Some(site, arguments, [], [], Option.toList result)
                        | BoundaryBufferCall(site, arguments, optionalEntries, bufferAbsences, results) when writableSites.Contains site ->
                            Some(site, arguments, optionalEntries, bufferAbsences, results)
                        | _ -> None)
                let writableAgrees (site, arguments: Val list, optionalEntries: OptionalEntrySlot list, bufferAbsences: BufferAbsenceSlot list, results: Val list) =
                    match publication.Calls.TryFind site with
                    | Some call when call.Site = site && call.Entry.IsNone && call.Resource.IsNone ->
                        match publication.Imports.TryFind call.Import with
                        | Some imported ->
                            let parametersAgree =
                                if optionalEntries.IsEmpty && bufferAbsences.IsEmpty then
                                    BoundaryAbi.parametersIn publication imported = Ok (List.map (fun (value: Val) -> value.Type) arguments)
                                else
                                    call.Arguments.Length = arguments.Length
                                    && List.forall2 (fun (operand: BoundaryOperand) (value: Val) ->
                                        if operand.OptionalEntry.IsSome || operand.BufferAbsence.IsSome then
                                            Alex.CodeGeneration.TypeMapping.tryValueTypeAt (graph scope) operand.Actual = Ok value.Type
                                        else
                                            BoundaryAbi.tryScalarTypeIn publication Set.empty operand.Abi = Ok value.Type) call.Arguments arguments
                            let resultsAgree =
                                match call.Result with
                                | Some (BoundaryScalar.BorrowedBytes _) ->
                                    results.Length = 1 && BoundaryAbi.matchesBorrowedResultViewAt (graph scope) site results.Head.Type
                                | _ ->
                                    BoundaryAbi.resultsIn publication imported = Ok (List.map (fun (value: Val) -> value.Type) results)
                            parametersAgree
                            && call.Result = imported.Result
                            && resultsAgree
                            && call.Arguments.Length = arguments.Length
                            && (call.Arguments |> List.mapi (fun ordinal argument -> ordinal, argument)
                                |> List.forall (fun (ordinal, argument) ->
                                    match argument.Abi, argument.BufferAbsence with
                                    | BoundaryScalar.WritableBytes _, Some(BoundaryBufferAbsenceChoice.Direct selected) when selected.CaseOrdinal = 0 ->
                                        not (publication.WritableBufferUses.ContainsKey(site, ordinal))
                                    | BoundaryScalar.WritableBytes declaration, _ ->
                                        publication.WritableBufferUses.TryFind(site, ordinal)
                                        |> Option.exists (fun borrow -> borrow.Call = site && borrow.Parameter = ordinal
                                                                       && borrow.Declaration = declaration && borrow.Buffer = argument.Actual)
                                    | _ -> true))
                        | None -> false
                    | _ -> false
                let boundaryBufferCalls =
                    all |> List.choose (function
                        | BoundaryBufferCall(site, arguments, optionalEntries, bufferAbsences, results) ->
                            Some(site, arguments, optionalEntries, bufferAbsences, results)
                        | _ -> None)
                let expectedReadOnlyUses = publication.ReadOnlyBufferUses.Keys |> Set.ofSeq
                let actualReadOnlyUses =
                    boundaryBufferCalls
                    |> List.collect (fun (site, _, _, bufferAbsences, _) ->
                        match publication.Calls.TryFind site with
                        | Some call ->
                            call.Arguments
                            |> List.mapi (fun ordinal operand ->
                                let isDirectAbsent =
                                    bufferAbsences |> List.exists (fun slot ->
                                        slot.BufferOrdinal = ordinal
                                        && match slot.Plan with BufferAbsenceSlotChoice.Direct arm -> arm.CaseOrdinal = 0 | _ -> false)
                                match operand.Abi with
                                | BoundaryScalar.ReadOnlyBytes _ when not isDirectAbsent -> Some(site, ordinal)
                                | _ -> None)
                            |> List.choose id
                        | None -> [])
                let expectedBorrowedViewSites = publication.BorrowedResultViewUses.Keys |> Set.ofSeq
                let actualBorrowedViewSites =
                    boundaryBufferCalls
                    |> List.choose (fun (site, _, _, _, results) ->
                        let isBorrowedResult =
                            match publication.Calls.TryFind site |> Option.bind _.Result with
                            | Some (BoundaryScalar.BorrowedBytes _) -> true
                            | _ -> results |> List.exists (fun v -> BoundaryAbi.matchesBorrowedResultViewAt (graph scope) site v.Type)
                        if isBorrowedResult then Some site else None)
                let expectedBufferAbsenceSlots =
                    publication.Calls
                    |> Map.toList
                    |> List.collect (fun (site, call) ->
                        call.Arguments
                        |> List.mapi (fun ordinal operand ->
                            if operand.BufferAbsence.IsSome then Some(site, ordinal) else None)
                        |> List.choose id)
                    |> Set.ofList
                let actualBufferAbsenceSlots =
                    boundaryBufferCalls
                    |> List.collect (fun (site, _, _, bufferAbsences, _) ->
                        bufferAbsences |> List.map (fun slot -> site, slot.BufferOrdinal))
                let boundaryBufferCallAgrees (site, arguments: Val list, optionalEntries: OptionalEntrySlot list, bufferAbsences: BufferAbsenceSlot list, results: Val list) =
                    match publication.Calls.TryFind site with
                    | Some call when call.Site = site && call.Entry.IsNone && call.Resource.IsNone ->
                        match publication.Imports.TryFind call.Import with
                        | Some imported ->
                            let operandsAgree =
                                call.Arguments.Length = arguments.Length
                                && (call.Arguments |> List.map (fun actual -> actual.Formal, actual.Abi)) = imported.Parameters
                                && List.forall2 (fun (ordinal, (operand: BoundaryOperand)) (value: Val) ->
                                    if operand.OptionalEntry.IsSome then
                                        Alex.CodeGeneration.TypeMapping.tryValueTypeAt (graph scope) operand.Actual = Ok value.Type
                                        && (optionalEntries |> List.exists (fun slot -> slot.Ordinal = ordinal))
                                    elif operand.BufferAbsence.IsSome then
                                        let slotOk =
                                            match bufferAbsences |> List.tryFind (fun slot -> slot.BufferOrdinal = ordinal) with
                                            | Some { Plan = BufferAbsenceSlotChoice.Direct arm } ->
                                                match BoundaryAbi.bufferAbsenceConversionAt (graph scope) call ordinal operand with
                                                | Ok selected ->
                                                    arm.CaseOrdinal = selected.CaseOrdinal
                                                    && arm.Claim = selected.Obligation
                                                    && arm.Buffer.IsSome = selected.Payload.IsSome
                                                | Error _ -> false
                                            | Some { Plan = BufferAbsenceSlotChoice.Conditional(selection, _, whenTrueArm, whenFalseArm) } ->
                                                match BoundaryAbi.bufferAbsenceConditionalAt (graph scope) call ordinal operand with
                                                | Ok(expectedSelection, _, _, whenTrueIsSome, presentSelected, absentSelected) ->
                                                    let presentArm, absentArm =
                                                        if whenTrueIsSome then whenTrueArm, whenFalseArm
                                                        else whenFalseArm, whenTrueArm
                                                    selection = expectedSelection
                                                    && presentArm.CaseOrdinal = 1 && presentArm.Claim = presentSelected.Obligation && presentArm.Buffer.IsSome
                                                    && absentArm.CaseOrdinal = 0 && absentArm.Claim = absentSelected.Obligation && absentArm.Buffer.IsNone
                                                | Error _ -> false
                                            | None -> false
                                        Alex.CodeGeneration.TypeMapping.tryValueTypeAt (graph scope) operand.Actual = Ok value.Type
                                        && slotOk
                                    else
                                        match operand.Abi with
                                        | BoundaryScalar.ReadOnlyBytes _ ->
                                            BoundaryAbi.readOnlyBufferUseAt (graph scope) call ordinal operand |> Result.isOk
                                            && BoundaryAbi.tryScalarTypeIn publication Set.empty operand.Abi = Ok value.Type
                                        | BoundaryScalar.WritableBytes declaration ->
                                            publication.WritableBufferUses.TryFind(site, ordinal)
                                            |> Option.exists (fun borrow ->
                                                borrow.Call = site && borrow.Parameter = ordinal
                                                && borrow.Declaration = declaration && borrow.Buffer = operand.Actual)
                                            && BoundaryAbi.tryScalarTypeIn publication Set.empty operand.Abi = Ok value.Type
                                        | BoundaryScalar.Entry invocation ->
                                            BoundaryAbi.tryCallbackSignatureTypeAt (graph scope) invocation = Ok value.Type
                                        | BoundaryScalar.ResourceHandle(declaration, false) when
                                            declaration = operand.Formal
                                            && BoundaryAbi.isSharedBufferFormalAt (graph scope) imported operand.Formal false ->
                                            BoundaryAbi.sharedBufferFormalStructTypeAt (graph scope) imported operand.Formal false = Ok value.Type
                                        | BoundaryScalar.ResourceHandle _ ->
                                            Alex.CodeGeneration.TypeMapping.tryValueTypeAt (graph scope) operand.Actual = Ok value.Type
                                        | _ ->
                                            BoundaryAbi.tryScalarTypeIn publication Set.empty operand.Abi = Ok value.Type)
                                    (call.Arguments |> List.indexed)
                                    arguments
                            let resultsAgree =
                                match call.Result with
                                | Some (BoundaryScalar.BorrowedBytes _) ->
                                    BoundaryAbi.borrowedResultViewAt (graph scope) call |> Result.isOk
                                    && results.Length = 1
                                    && BoundaryAbi.matchesBorrowedResultViewAt (graph scope) site results.Head.Type
                                | _ when BoundaryAbi.isSharedBufferAcquisitionImport (graph scope) imported ->
                                    BoundaryAbi.tryResultsInRevision (graph scope) imported = Ok (List.map (fun (value: Val) -> value.Type) results)
                                | _ ->
                                    BoundaryAbi.resultsIn publication imported = Ok (List.map (fun (value: Val) -> value.Type) results)
                            operandsAgree && call.Result = imported.Result && resultsAgree
                        | None -> false
                    | _ -> false
                let expectedSharedBufferSites =
                    publication.SharedBufferViewUses.Values
                    |> Seq.collect (fun viewUse ->
                        viewUse.RegionAcquisitionCall :: Option.toList viewUse.RegionReleaseCall
                        @ viewUse.SyncCalls @ viewUse.ForeignUseCalls)
                    |> Set.ofSeq
                let actualSharedBufferSites =
                    boundaryBufferCalls
                    |> List.choose (fun (site, _, optionalEntries, bufferAbsences, _) ->
                        match publication.Calls.TryFind site with
                        | Some call ->
                            match BoundaryAbi.validateSharedBufferCallAt (graph scope) call with
                            | Ok(true, _) when optionalEntries.IsEmpty && bufferAbsences.IsEmpty -> Some site
                            | _ -> None
                        | None -> None)
                let accesses = all |> List.choose (function
                    | ResourceOptionTag(site, _, _) -> Some(site, BoundaryResourceAccessKind.OptionTag)
                    | ResourceOptionPayload(site, _, _) -> Some(site, BoundaryResourceAccessKind.OptionPayload)
                    | ResourceAlias(site, _) -> Some(site, BoundaryResourceAccessKind.ImmutableAlias)
                    | _ -> None)
                let expectedAccesses = publication.ResourceAccesses |> Map.toList |> List.map (fun (site, row) -> site, row.Kind) |> Set.ofList
                if (writableCalls |> List.map (fun (site, _, _, _, _) -> site) |> Set.ofList) <> writableSites
                   || writableCalls.Length <> writableSites.Count || not (List.forall writableAgrees writableCalls) then
                    Some "writable invocation inventory differs from its exact source-issued per-use account"
                elif Set.ofList actualReadOnlyUses <> expectedReadOnlyUses
                     || actualReadOnlyUses.Length <> expectedReadOnlyUses.Count then
                    Some "read-only buffer invocation inventory differs from its exact source-issued per-use account"
                elif Set.ofList actualBorrowedViewSites <> expectedBorrowedViewSites
                     || actualBorrowedViewSites.Length <> expectedBorrowedViewSites.Count then
                    Some "borrowed result view invocation inventory differs from its exact source-issued per-use account"
                elif Set.ofList actualBufferAbsenceSlots <> expectedBufferAbsenceSlots
                     || actualBufferAbsenceSlots.Length <> expectedBufferAbsenceSlots.Count
                     || not (List.forall boundaryBufferCallAgrees boundaryBufferCalls) then
                    Some "boundary buffer or absence invocation inventory differs from its exact source-issued per-use account"
                elif Set.ofList actualSharedBufferSites <> expectedSharedBufferSites
                     || actualSharedBufferSites.Length <> expectedSharedBufferSites.Count then
                    Some "shared-buffer region invocation inventory differs from its exact source-issued view-use account"
                elif Set.ofList calls <> expectedCalls || calls.Length <> expectedCalls.Count
                   || Set.ofList accesses <> expectedAccesses || accesses.Length <> expectedAccesses.Count then
                    Some "resource invocation or access inventory differs from its complete source-published account"
                elif retainedMap = publication.Imports && retained.Length = retainedMap.Count
                   && resources = allResources
                   && writeMap = publication.IntrinsicWriteImports && writes.Length = writeMap.Count then None
                else Some "boundary declaration differs from its source-published ABI"
            let startupOwners =
                match expectedStartup with
                | None -> 0
                | Some(node, symbol) ->
                    unit.Definitions |> List.filter (fun row -> row.Occurrence.Focus.Id = node && definitionSymbol row.Operation = Some symbol) |> List.length
            let memoryFailure =
                let arrays = definitions |> List.choose (function MLIROp.GlobalArray(_, ty, authority) -> Some(ty, authority) | _ -> None)
                let memory = (graph scope).Emission.Memory
                let expected = memory.Operations |> Map.toList |> List.choose (function
                    | site, MemoryWitnessOperation.ArrayLiteral ({ Residence = MemoryResidence.ImmutableProgram _ } as authority) -> Some(site, authority)
                    | _ -> None) |> Map.ofList
                let retained = arrays |> List.map (fun (_, authority) -> authority.Site, authority) |> Map.ofList
                if retained <> expected || retained.Count <> arrays.Length then
                    Some "immutable array inventory differs from its source-published storage identities"
                elif arrays |> List.exists (fun (ty, authority) ->
                    let expectedType = SettledScalar.tryType authority.Element |> Option.map (fun element -> TMemRefStatic(authority.Length, element))
                    expectedType <> Some ty || authority.Initializers.IsNone) then
                    Some "immutable array differs from its source-published initializer, representation or residence"
                else None
            let spatialFailure =
                let retained = spatialModules operations
                let hardware = retained |> List.choose (function SpatialModuleWitness.Hardware plan -> Some(plan.Site,plan) | _ -> None)
                let kernels = retained |> List.choose (function SpatialModuleWitness.Kernel plan -> Some(plan.Site,plan) | _ -> None)
                let occurrenceAgrees = unit.Definitions |> List.forall (fun row ->
                    match row.Operation with
                    | MLIROp.SpatialModule(SpatialModuleWitness.Hardware plan) -> row.Occurrence.Focus.Id=plan.Site
                    | MLIROp.SpatialModule(SpatialModuleWitness.Kernel plan) -> row.Occurrence.Focus.Id=plan.Site
                    | _ -> true)
                let publication = (graph scope).Emission.Spatial
                if unit.SpatialModules<>retained || not occurrenceAgrees ||
                   Map.ofList hardware<>publication.Hardware || Map.ofList kernels<>publication.Kernels ||
                   hardware.Length<>publication.Hardware.Count || kernels.Length<>publication.Kernels.Count then
                    Some "spatial module differs from its complete source-published plan or declaration occurrence"
                else None
            let proofFailure =
                catalog.Proof |> Option.bind (fun proof ->
                    match validateProof scope proof with Error reason -> Some reason | Ok () -> None)
            let regionFailure =
                match validateRegions scope operations unit.Definitions catalog with
                | Error reason -> Some reason
                | Ok () -> None
            if occurrenceFailure.IsSome then fail occurrenceFailure.Value
            elif regionFailure.IsSome then fail regionFailure.Value
            elif proofFailure.IsSome then fail proofFailure.Value
            elif boundaryFailure.IsSome then fail boundaryFailure.Value
            elif memoryFailure.IsSome then fail memoryFailure.Value
            elif spatialFailure.IsSome then fail spatialFailure.Value
            elif symbols.Length <> (Set.ofList symbols).Count then fail "duplicate symbol definition ownership"
            elif duplicateRecords || definitions.Length <> recorded.Length || definitions |> List.exists (fun op -> not (List.contains op recorded)) then
                fail "missing, duplicate or changed emitted definition correspondence"
            elif all |> List.filter isOwnedOperation |> List.length <> definitions.Length then fail "nested definition has no module-unit ownership"
            elif all |> List.choose (function MLIROp.FuncOp(FuncDecl _ | BoundaryFuncDecl _ | IntrinsicWriteDecl _) as op -> Some op | _ -> None) |> List.length <> (imports operations).Length then
                fail "nested external declaration has no module import ownership"
            elif conflicting then fail "conflicting typed import/definition signatures"
            elif unit.Imports <> imports operations ||
                 (let symbols =
                      (unit.Imports |> List.map _.Symbol)
                      @ (operations |> List.choose (function MLIROp.ResourceImport declaration -> Some declaration.Symbol | _ -> None))
                  symbols.Length <> (Set.ofList symbols).Count) then
                fail "missing, changed or duplicate typed import inventory"
            elif referenceFailure.IsSome then fail referenceFailure.Value
            elif unownedWritable || unit.WritableStorage <> writable || ownedWritable <> writable then fail "writable storage ownership differs from admitted source inventory"
            elif unit.Startup <> expectedStartup || (expectedStartup.IsSome && startupOwners <> 1) then
                fail "planned startup requires exactly one corresponding emitted definition"
            elif unit.HasOpaqueTargetContent <> opaque then fail "opaque target-content coverage differs"
            elif unit.Operations <> operations then fail "portable operations changed after catalog construction"
            elif unit.ContentHash <> contentHash text then fail "portable artifact content changed after catalog construction"
            else Ok ()
        | _ -> fail "current whole-graph witness run requires exactly one whole-module unit"

let private createCore proof scope activation definitions operations text writable =
    let unit =
        { Id = "whole-module"; Scope = scope; Definitions = definitions; Operations = operations
          Imports = imports operations; SpatialModules = spatialModules operations; WritableStorage = writable
          Startup = startup scope activation
          HasOpaqueTargetContent = operations |> List.exists (function MLIROp.RawMLIR _ -> true | _ -> false)
          ContentHash = contentHash text }
    let catalog = { Scope = scope; Emissions = []; Activation = activation; Units = [unit]; Regions = []; Proof = proof }
    validate scope operations text writable catalog |> Result.map (fun () -> catalog)

let create scope activation definitions operations text writable =
    createCore None scope activation definitions operations text writable

let createWithProof proof scope activation definitions operations text writable =
    createCore (Some proof) scope activation definitions operations text writable

/// Preserve fresh witness results at their actual checked occurrences. A
/// consumer requiring these rows must still check its typed operation incidence.
let withEmissions emissions (catalog: Catalog) =
    emissions
    |> List.fold (fun state (emission: WitnessEmission) ->
        state |> Result.bind (fun () -> validateOccurrence catalog.Scope emission.Occurrence)) (Ok ())
    |> Result.map (fun () -> { catalog with Emissions = emissions })

/// Attach the exact source-authored partition after the complete aggregate has
/// passed its existing ABI, storage, symbol, occurrence and proof checks.
let withRegions (regions: Alex.Traversal.SelectiveTraversal.RegionOutput list) operations text writable (catalog: Catalog) =
    let current =
        { catalog with
            Regions = regions |> List.map (fun region ->
                { Region = region.Region; Scope = catalog.Scope; Operations = region.Operations
                  Definitions = region.Definitions; Reused = region.Reused
                  ContentHash = regionHash catalog.Scope region.Operations; ConsumedClaims = [] }) }
    withConsumedClaims current |> Result.bind (fun current ->
        validate catalog.Scope operations text writable current |> Result.map (fun () -> current))

/// A diagnostic manifest of validated current correspondence. It is not a
/// persistent cache key or permission to reuse another generation's objects.
let write path (catalog: Catalog) =
    let units =
        catalog.Units |> List.map (fun unit ->
            J.object [ "id", J.text unit.Id; "contentSha256", J.optional J.text unit.ContentHash
                       "opaqueTargetContent", J.boolean unit.HasOpaqueTargetContent
                       "definitions", unit.Definitions |> J.list (fun row ->
                           J.object [ "symbol", J.text (definitionSymbol row.Operation |> Option.defaultValue "<opaque-target-unit>")
                                      "sourceNode", J.integer (NodeId.value row.Occurrence.Focus.Id)
                                      "traversalRoot", J.integer (NodeId.value row.Occurrence.Anchor)
                                      "path", row.Occurrence.Path |> J.list (fun frame ->
                                          J.object [ "parent", J.integer (NodeId.value frame.Parent); "port", J.text (string frame.Port)
                                                     "ordinal", J.integer frame.Ordinal; "extent", J.integer frame.Extent; "stamp", J.text frame.Stamp ]) ])
                       "resourceImports", unit.Operations |> List.choose (function ResourceImport declaration -> Some declaration | _ -> None)
                           |> J.list (fun declaration ->
                               J.object [ "symbol", J.text declaration.Symbol
                                          "sourceBoundary", J.integer (NodeId.value declaration.Identity)
                                          "library", J.text declaration.Library
                                          "parameters", declaration.Parameters |> J.list (snd >> string >> J.text)
                                          "result", declaration.Result |> J.optional (string >> J.text)
                                          "requiresTargetRealization", J.boolean true ])
                       "imports", unit.Imports |> J.list (fun row ->
                           J.object [ "symbol", J.text row.Symbol; "arguments", J.list (string >> J.text) row.Arguments
                                      "results", J.list (string >> J.text) row.Results
                                      "sourceBoundary", row.Boundary |> J.optional (fun declaration ->
                                          J.object [ "declaration", J.integer (NodeId.value declaration.Identity); "library", J.text declaration.Library
                                                     "convention", J.text (string declaration.CallingConvention)
                                                     "parameters", J.list (snd >> string >> J.text) declaration.Parameters
                                                     "result", J.optional (string >> J.text) declaration.Result ])
                                      "intrinsicWrite", row.IntrinsicWrite |> J.optional (fun declaration ->
                                          J.object [ "declaration", J.integer (NodeId.value declaration.Identity); "core", J.integer (NodeId.value declaration.Core)
                                                     "endpoint", J.integer (NodeId.value declaration.Endpoint); "surface", J.integer (NodeId.value declaration.Surface)
                                                     "syscallNumber", J.text (string declaration.SyscallNumber)
                                                     "returnContract", J.integer (NodeId.value declaration.ReturnContract)
                                                     "fd", J.text (string declaration.Fd); "count", J.text (string declaration.Count)
                                                     "result", J.text (string declaration.Result); "byteRepresentation", J.text declaration.ByteRepresentation.Name ]) ])
                       "writableSymbols", J.list (fst >> J.text) unit.WritableStorage
                       "startup", unit.Startup |> J.optional (fun (node, symbol) ->
                           J.object [ "node", J.integer (NodeId.value node); "symbol", J.text symbol ]) ])
    let proof =
        catalog.Proof |> J.optional (fun envelope ->
            J.object [ "obligations", envelope.Obligations |> J.list (fun ob ->
                           J.object [ "anchor", J.text ob.Id; "source", J.text ob.Source; "kind", J.text ob.Kind ])
                       "mlirSha256", J.text (hash envelope.Text)
                       "source", envelope.Source |> J.optional (fun value -> Core.ProofEvidenceJson.stage value.Evidence)
                       "premises", envelope.Source |> J.optional (fun value -> J.list Core.ProofEvidenceJson.stage value.Premises)
                       "nonVacuity", envelope.Source |> J.optional (fun value -> J.list Core.ProofEvidenceJson.stage value.NonVacuity)
                       "mlir", envelope.Mlir |> J.optional (fun value -> Core.ProofEvidenceJson.stage value.Evidence) ])
    let regions = catalog.Regions |> List.map (fun region ->
        J.object [ "identity", J.text region.Region.Identity; "flavor", J.text (string region.Region.Flavor)
                   "callableInterfaceDigest", J.text (CallableInterfaceDigest.value region.Region.CallableInterfaceDigest)
                   "semanticRealizationDigest", J.text (SemanticRealizationDigest.value region.Region.SemanticRealizationDigest)
                   "canonicalProofSupportDigest", J.text (CanonicalProofSupportDigest.value region.Region.CanonicalProofSupportDigest)
                   "dependencies", region.Region.Dependencies |> Set.toList |> J.list J.text
                   "members", region.Region.Members |> Set.toList |> J.list (NodeId.value >> J.integer)
                   "contentSha256", J.optional J.text region.ContentHash; "reusedWitness", J.boolean region.Reused
                   "consumedClaims", J.list encodeClaim region.ConsumedClaims
                   "definitions", region.Definitions |> List.choose (fun definition -> definitionSymbol definition.Operation) |> J.list J.text ])
    J.object [ "schema", J.integer 3; "witnessRun", J.guid (witnessRunId catalog.Scope); "semanticScope", J.text "whole-checked-graph"
               "activation", J.text (string catalog.Activation); "units", J.list id units; "regions", J.list id regions; "proof", proof ]
    |> J.pretty |> fun text -> File.WriteAllText(path, text)
