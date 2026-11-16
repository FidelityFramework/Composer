/// Fresh, bounded external proof checks for the current compile invocation.
/// Source and MLIR checks remain distinct solver-dependent stages. Neither
/// receipt substitutes for the generated-artifact Rocq check.
module Core.ProofDispatch

open System
open System.Diagnostics
open System.IO
open System.Security.Cryptography
open System.Text
open System.Threading
open System.Threading.Tasks
open Fidelity.PSG
open Core.Types.WitnessArtifacts

let private hash (text: string) = SHA256.HashData(Encoding.UTF8.GetBytes text) |> Convert.ToHexString

let private fileHash path =
    use stream = File.OpenRead path
    SHA256.HashData stream |> Convert.ToHexString

let private anchors (obligations: ObligationInfo list) =
    obligations |> List.map (fun ob -> sprintf "'%s' (%s)" ob.Id ob.Source) |> String.concat ", "

let private resolveTool name =
    let paths = Environment.GetEnvironmentVariable "PATH" |> Option.ofObj |> Option.defaultValue ""
    Composer.Hosting.HostPlatform.tryFindInDirectories (Composer.Hosting.HostPlatform.pathDirectories paths) name
    |> function
       | None -> Error (sprintf "Required proof tool '%s' was not found on PATH" name)
       | Some path ->
           let file = FileInfo path
           let target = file.ResolveLinkTarget true
           Ok (if isNull target then file.FullName else target.FullName)

/// stdin, stdout and stderr flow concurrently. One process has at most thirty
/// seconds before cancellation, including query input; cleanup then kills and
/// joins actual exit and all I/O rather than treating the deadline as a join.
let private run owner executable arguments input =
    try
        let request =
            { Composer.Hosting.ToolRequest.create executable arguments with
                StandardInput = Some input; TimeoutMilliseconds = Some 30000 }
        Composer.Hosting.Tool.runSynchronously owner request
        |> Result.bind (fun output ->
            if output.ExitCode <> 0 then
                Error (sprintf "Proof tool %s exited %d: %s%s" executable output.ExitCode output.StandardError output.StandardOutput)
            else Ok (output.StandardOutput, output.StandardError))
    with
    | :? OperationCanceledException -> Error (sprintf "Proof tool %s timed out after 30 seconds; process and I/O joined" executable)
    | error -> Error (sprintf "Proof tool %s failed: %s" executable error.Message)

let private identify owner name arguments =
    (if name = "mlir-translate" then
        Composer.Hosting.NativeToolchain.verify owner (Composer.Hosting.NativeToolchain.configuredOverride ()) [name]
        |> Result.map (fun receipt -> receipt.Tools.Head.Path)
     else resolveTool name)
    |> Result.bind (fun executable ->
        let before = fileHash executable
        run owner executable ["--version"] ""
        |> Result.bind (fun (version, _) ->
            if String.IsNullOrWhiteSpace version || fileHash executable <> before then
                Error (sprintf "Proof tool '%s' has no stable executable/version identity" name)
            else Ok { Executable = executable; Sha256 = before; Version = version.Trim(); Arguments = arguments }))

let private runIdentified owner (tool: ProofTool) input =
    if fileHash tool.Executable <> tool.Sha256 then Error (sprintf "Proof tool changed before execution: %s" tool.Executable)
    else
        run owner tool.Executable tool.Arguments input
        |> Result.bind (fun result ->
            if fileHash tool.Executable <> tool.Sha256 then Error (sprintf "Proof tool changed during execution: %s" tool.Executable)
            else Ok result)

let private write artifacts name (text: string) =
    match artifacts with
    | None -> ()
    | Some directory ->
        Directory.CreateDirectory directory |> ignore
        File.WriteAllText(Path.Combine(directory, name), text)

let private writeEvidence artifacts name (evidence: ProofStageEvidence) =
    write artifacts name (evidence |> Core.ProofEvidenceJson.stage |> Core.JsonEncoding.pretty)

/// Reject missing/duplicate/reordered query anchors and check commands before
/// dispatch. This validates physical correspondence, not the predicate itself.
let private validateQuery (obligations: ObligationInfo list) (query: string) =
    Core.WitnessArtifacts.validateQuery obligations query

let private outcomes expected stage (clauseInfo: (int * string) option) (obligations: ObligationInfo list) (stdout: string) =
    let verdicts = stdout.Split([|'\r'; '\n'|], StringSplitOptions.RemoveEmptyEntries) |> Array.map _.Trim() |> Array.toList
    if verdicts.Length <> obligations.Length then
        Error (sprintf "Proof solver returned %d outcomes for %d obligations (%s): %s" verdicts.Length obligations.Length (anchors obligations) stdout)
    else
        List.zip obligations verdicts
        |> List.tryPick (fun (ob, verdict) ->
            if verdict = expected then None
            elif expected = "sat" && verdict = "unsat" then
                match stage, clauseInfo with
                | "psg-nonvacuity", Some (clauseIndex, clauseText) ->
                    Some(sprintf "obligation %s (%s) clause %d is valid without premises: %s" ob.Id ob.Kind clauseIndex clauseText)
                | "psg-nonvacuity", None ->
                    Some(sprintf "Conditional conclusion for '%s' (%s) is vacuous (valid without premises)" ob.Id ob.Source)
                | _ ->
                    let kind =
                        match ob.Body with
                        | ObligationBody.ForeignResultCoverage _ -> "Foreign result"
                        | ObligationBody.SharedBufferPlacementObligation _ -> "Shared-buffer placement"
                        | _ -> "Resource alternative"
                    Some(sprintf "%s premises for '%s' (%s) are vacuous (unsatisfiable)" kind ob.Id ob.Source)
            else Some (sprintf "Required obligation '%s' (%s) was not discharged: %s" ob.Id ob.Source verdict))
        |> function
           | Some reason -> Error reason
           | None -> Ok (List.zip obligations verdicts |> List.map (fun (ob, verdict) -> { Anchor = ob.Id; Source = ob.Source; Verdict = verdict }))

let private solveWithClause expected clauseInfo owner invocation stage inputHash tools obligations query artifacts prefix =
    validateQuery obligations query
    |> Result.bind (fun () ->
        let check =
            if List.isEmpty obligations then Ok ([], "", "", tools)
            else
                identify owner "cvc5" ["--lang=smt2"; "--tlimit=25000"]
                |> Result.bind (fun solver ->
                    runIdentified owner solver query
                    |> Result.bind (fun (stdout, stderr) ->
                        write artifacts (prefix + ".stdout") stdout
                        write artifacts (prefix + ".stderr") stderr
                        outcomes expected stage clauseInfo obligations stdout |> Result.map (fun results -> results, stdout, stderr, tools @ [solver])))
        check
        |> Result.mapError (fun reason -> sprintf "%s proof stage (%s): %s" stage (anchors obligations) reason)
        |> Result.map (fun (results, stdout, stderr, checkedTools) ->
            let evidence =
                { Invocation = invocation; Stage = stage; InputSha256 = inputHash; QuerySha256 = hash query
                  Tools = checkedTools; Outcomes = results; StandardOutput = stdout; StandardError = stderr }
            writeEvidence artifacts (prefix + ".json") evidence
            evidence))

let private solve expected owner invocation stage inputHash tools obligations query artifacts prefix =
    solveWithClause expected None owner invocation stage inputHash tools obligations query artifacts prefix

/// Each canonical premise query has its own receipt. Resource claims retain
/// both native alternatives before any refutation can authorize realization.
let private dischargePremisesWithOverride overrideProjection owner invocation obligations artifacts =
    Core.WitnessArtifacts.conditionalPremisesWithOverride overrideProjection obligations
    |> Result.bind (fun queries ->
        queries
        |> List.mapi (fun index (obligation, query) -> index, obligation, query)
        |> List.fold
            (fun state (index, obligation, query) ->
                state
                |> Result.bind (fun held ->
                    let prefix = sprintf "06c_psg_premises_%d" index
                    write artifacts (prefix + ".smt2") query
                    solve "sat" owner invocation "psg-premises" (hash query) []
                        [ obligation ] query artifacts prefix
                    |> Result.map (fun evidence -> evidence :: held)))
            (Ok [])
        |> Result.map List.rev)

/// Each conditional obligation also requires every conjunct of its conclusion
/// to be falsifiable (SAT(not C_i) without premises) and every participant
/// variable bound in its premises to occur in its conclusion before refutation.
let private dischargeNonVacuityWithOverride overrideProjection owner invocation obligations artifacts =
    Core.WitnessArtifacts.conditionalNonVacuityClausesWithOverride overrideProjection obligations
    |> Result.bind (fun clauses ->
        let rec loop index held = function
            | [] -> Ok (List.rev held)
            | (obligation: ObligationInfo, clauseIndex: int, clauseText: string, missing: string list, query: string) :: rest ->
                let prefix = sprintf "06c_psg_nonvacuity_%d" index
                write artifacts (prefix + ".smt2") query
                match solveWithClause "sat" (Some (clauseIndex, clauseText)) owner invocation "psg-nonvacuity" (hash query) [] [ obligation ] query artifacts prefix with
                | Error reason -> Error reason
                | Ok evidence ->
                    let nextNeedsRelevance =
                        match rest with
                        | (nextOb, _, _, _, _) :: _ when nextOb.Id = obligation.Id -> false
                        | _ -> true
                    if nextNeedsRelevance && not missing.IsEmpty then
                        Error (sprintf "psg-nonvacuity proof stage (%s): obligation %s (%s) conclusion ignores participant variables: %s" (anchors [obligation]) obligation.Id obligation.Kind (String.concat ", " missing))
                    else
                        loop (index + 1) (evidence :: held) rest
        loop 0 [] clauses)

/// Called by core orchestration after publication and before Alex. This dispatches
/// the design-time query the revision carries; it performs no settlement.
let dischargeSourceWithProjectionOverride overrideProjection owner (revision: Revision) artifacts : Result<SourceProofReceipt, string> =
    try
        let obligations = revision.Obligations
        let query = revision.ObligationQuery
        match Core.WitnessArtifacts.validateSourceReadiness revision with
        | Error reason -> Error ("PSG proof dispatch failed: " + reason)
        | Ok () ->
            let invocation = Guid.NewGuid()
            write artifacts "06b_obligations.smt2" query
            if (obligations |> List.map _.Id |> Set.ofList).Count <> obligations.Length then Error "PSG proof stage has duplicate obligation anchors"
            else
                dischargePremisesWithOverride overrideProjection owner invocation obligations artifacts
                |> Result.bind (fun premises ->
                    dischargeNonVacuityWithOverride overrideProjection owner invocation obligations artifacts
                    |> Result.bind (fun nonVacuity ->
                        solve "unsat" owner invocation "psg" (hash query) [] obligations query artifacts "06c_psg_discharge"
                        |> Result.map (fun evidence -> SourceProofReceipt(revision, obligations, query, evidence, premises, nonVacuity))))
    with error -> Error ("PSG proof dispatch failed: " + error.Message)

let dischargeSourceWithOwner owner (revision: Revision) artifacts : Result<SourceProofReceipt, string> =
    dischargeSourceWithProjectionOverride (fun _ -> None) owner revision artifacts

/// One planned source check: its exact query, the obligation it decides, the
/// verdict it must return, and its cache lookup when the obligation has a region.
type private Planned = {
    Stage: string
    Obligation: ObligationInfo
    Query: string
    Expected: string
    Key: Core.ProofReuse.Key option
    mutable Lookup: Core.ProofReuse.Lookup
}

/// Per-region source proof with a persistent verdict cache (Composer #122).
/// Every premise, clause and discharge block is planned and looked up first.
/// A hit whose key (owning regions and support fingerprints, exact query,
/// solver executable and arguments) is unchanged is reused without starting
/// the solver; every other check runs fresh, in the same order and with the
/// same refusals as the uncached dispatch, and is stored once verified. The
/// returned receipt is the current invocation's and satisfies the same
/// validation as a wholly fresh one; the report says which verdicts were reused.
let dischargeSourceReusing (cache: Core.ProofReuse.Cache) overrideProjection owner (revision: Revision) artifacts
    : Result<SourceProofReceipt * Core.ProofReuse.Report, string> =
    try
        let obligations = revision.Obligations
        let query = revision.ObligationQuery
        match Core.WitnessArtifacts.validateSourceReadiness revision with
        | Error reason -> Error ("PSG proof dispatch failed: " + reason)
        | Ok () ->
        if (obligations |> List.map _.Id |> Set.ofList).Count <> obligations.Length then Error "PSG proof stage has duplicate obligation anchors"
        elif obligations.IsEmpty then
            // No obligation: no solver runs and there is nothing to reuse.
            dischargeSourceWithProjectionOverride overrideProjection owner revision artifacts
            |> Result.map (fun receipt ->
                receipt, { Reused = []; Fresh = []; Rejected = []; Unsupported = []; DischargeSplit = false })
        else
        let invocation = Guid.NewGuid()
        write artifacts "06b_obligations.smt2" query
        let arguments = ["--lang=smt2"; "--tlimit=25000"]
        resolveTool "cvc5"
        |> Result.bind (fun executable ->
        let executableSha = fileHash executable
        let supports = Core.ProofReuse.supports revision
        let plan stage expected (obligation: ObligationInfo) text =
            let key =
                supports.TryFind obligation.Id |> Option.map (fun support ->
                    { Stage = stage; Anchor = obligation.Id; Source = obligation.Source; Support = support
                      QuerySha256 = hash text; Executable = executable; ExecutableSha256 = executableSha
                      Arguments = arguments; Expected = expected } : Core.ProofReuse.Key)
            { Stage = stage; Obligation = obligation; Query = text; Expected = expected; Key = key
              Lookup = key |> Option.map cache.TryFind |> Option.defaultValue Core.ProofReuse.Miss }
        Core.WitnessArtifacts.conditionalPremisesWithOverride overrideProjection obligations
        |> Result.bind (fun premiseQueries ->
        Core.WitnessArtifacts.conditionalNonVacuityClausesWithOverride overrideProjection obligations
        |> Result.bind (fun clauseRows ->
        validateQuery obligations query
        |> Result.bind (fun () ->
        let split = Core.ProofReuse.blocks obligations query
        let premises = premiseQueries |> List.map (fun (ob, text) -> plan "psg-premises" "sat" ob text)
        let clauses = clauseRows |> List.map (fun (ob, _, _, _, text) -> plan "psg-nonvacuity" "sat" ob text)
        let discharge =
            match split with
            | Some pieces -> List.map2 (plan "psg" "unsat") obligations pieces
            | None -> []
        let planned = premises @ clauses @ discharge
        let rejected = System.Collections.Generic.List<string * string>()
        let rejectedKey (item: Planned) = item.Key |> Option.map Core.ProofReuse.name |> Option.defaultValue item.Obligation.Id
        for item in planned do
            match item.Lookup with
            | Core.ProofReuse.Rejected reason -> rejected.Add(rejectedKey item, reason)
            | _ -> ()
        let hits = planned |> List.choose (fun item -> match item.Lookup with Core.ProofReuse.Hit entry -> Some entry | _ -> None)
        let allReused = split.IsSome && hits.Length = planned.Length
        // The solver's identity: reused entries carry the version their
        // executable printed. Any fresh check identifies the executable now,
        // and only entries of that exact identity remain reusable.
        let solver =
            match hits |> List.map _.SolverVersion |> List.distinct with
            | [ version ] when allReused ->
                Ok { Executable = executable; Sha256 = executableSha; Version = version; Arguments = arguments }
            | _ ->
                identify owner "cvc5" arguments
                |> Result.bind (fun tool ->
                    if tool.Executable <> executable || tool.Sha256 <> executableSha then
                        Error (sprintf "Proof tool changed before execution: %s" tool.Executable)
                    else Ok tool)
        solver
        |> Result.bind (fun (tool: ProofTool) ->
            for item in planned do
                match item.Lookup with
                | Core.ProofReuse.Hit entry when entry.SolverVersion <> tool.Version ->
                    rejected.Add(rejectedKey item, sprintf "entry solver version '%s' differs from '%s'" entry.SolverVersion tool.Version)
                    item.Lookup <- Core.ProofReuse.Miss
                | _ -> ()
            let reused = System.Collections.Generic.List<Core.ProofReuse.Item>()
            let fresh = System.Collections.Generic.List<Core.ProofReuse.Item>()
            let record (target: System.Collections.Generic.List<Core.ProofReuse.Item>) (item: Planned) origin =
                target.Add { Stage = item.Stage; Anchor = item.Obligation.Id
                             Regions = item.Key |> Option.map (fun key -> key.Support.Regions |> List.map fst) |> Option.defaultValue []
                             Entry = item.Key |> Option.map Core.ProofReuse.name |> Option.defaultValue ""
                             Invocation = origin }
            // A store failure loses only future reuse, never this verified
            // verdict; it is reported with the refused entries.
            let store (item: Planned) stdout stderr =
                match item.Key with
                | None -> Ok ()
                | Some key ->
                    match cache.Store { Key = key; SolverVersion = tool.Version; StandardOutput = stdout; StandardError = stderr
                                        Invocation = invocation; Recorded = DateTimeOffset.UtcNow } with
                    | Ok () -> Ok ()
                    | Error reason ->
                        rejected.Add(Core.ProofReuse.name key, reason)
                        Ok ()
            let reusedEvidence (item: Planned) (entry: Core.ProofReuse.Entry) =
                { Invocation = invocation; Stage = item.Stage; InputSha256 = hash item.Query; QuerySha256 = hash item.Query
                  Tools = [ tool ]; Outcomes = [ { Anchor = item.Obligation.Id; Source = item.Obligation.Source; Verdict = item.Expected } ]
                  StandardOutput = entry.StandardOutput; StandardError = entry.StandardError }
            // One single-obligation check: reused, or run fresh with the
            // uncached dispatch's verdict checks and wording.
            let single clauseInfo prefix (item: Planned) =
                write artifacts (prefix + ".smt2") item.Query
                // The same anchor/command correspondence check as the uncached
                // dispatch, whether the verdict is reused or run.
                validateQuery [ item.Obligation ] item.Query
                |> Result.bind (fun () ->
                match item.Lookup with
                | Core.ProofReuse.Hit entry ->
                    let evidence = reusedEvidence item entry
                    write artifacts (prefix + ".stdout") evidence.StandardOutput
                    write artifacts (prefix + ".stderr") evidence.StandardError
                    writeEvidence artifacts (prefix + ".json") evidence
                    record reused item (Some entry.Invocation)
                    Ok evidence
                | _ ->
                    runIdentified owner tool item.Query
                    |> Result.bind (fun (stdout, stderr) ->
                        write artifacts (prefix + ".stdout") stdout
                        write artifacts (prefix + ".stderr") stderr
                        outcomes item.Expected item.Stage clauseInfo [ item.Obligation ] stdout
                        |> Result.map (fun results -> results, stdout, stderr))
                    |> Result.mapError (fun reason -> sprintf "%s proof stage (%s): %s" item.Stage (anchors [ item.Obligation ]) reason)
                    |> Result.bind (fun (results, stdout, stderr) ->
                        let evidence =
                            { Invocation = invocation; Stage = item.Stage; InputSha256 = hash item.Query; QuerySha256 = hash item.Query
                              Tools = [ tool ]; Outcomes = results; StandardOutput = stdout; StandardError = stderr }
                        writeEvidence artifacts (prefix + ".json") evidence
                        record fresh item None
                        store item stdout stderr |> Result.map (fun () -> evidence)))
            let sequence results =
                results |> List.fold (fun state next -> state |> Result.bind (fun held -> next () |> Result.map (fun value -> value :: held))) (Ok []) |> Result.map List.rev
            sequence (premises |> List.mapi (fun index item -> fun () -> single None (sprintf "06c_psg_premises_%d" index) item))
            |> Result.bind (fun premiseEvidence ->
                // Clause checks run in order; relevance is checked after the
                // last clause of each obligation, exactly as uncached.
                let rec clauseLoop index held = function
                    | [] -> Ok (List.rev held)
                    | ((item: Planned), (row: ObligationInfo * int * string * string list * string)) :: rest ->
                        let ob, clauseIndex, clauseText, missing, _ = row
                        match single (Some (clauseIndex, clauseText)) (sprintf "06c_psg_nonvacuity_%d" index) item with
                        | Error reason -> Error reason
                        | Ok evidence ->
                            let nextNeedsRelevance =
                                match rest with
                                | (next, _) :: _ when next.Obligation.Id = ob.Id -> false
                                | _ -> true
                            if nextNeedsRelevance && not missing.IsEmpty then
                                Error (sprintf "psg-nonvacuity proof stage (%s): obligation %s (%s) conclusion ignores participant variables: %s" (anchors [ob]) ob.Id ob.Kind (String.concat ", " missing))
                            else clauseLoop (index + 1) (evidence :: held) rest
                clauseLoop 0 [] (List.zip clauses clauseRows)
                |> Result.bind (fun nonVacuityEvidence ->
                    let dischargeEvidence =
                        match split with
                        | None ->
                            // The discharge query is not a sequence of independent
                            // blocks: it runs whole and nothing is reused.
                            runIdentified owner tool query
                            |> Result.bind (fun (stdout, stderr) ->
                                write artifacts "06c_psg_discharge.stdout" stdout
                                write artifacts "06c_psg_discharge.stderr" stderr
                                outcomes "unsat" "psg" None obligations stdout |> Result.map (fun results -> results, stdout, stderr))
                            |> Result.map (fun result ->
                                for ob in obligations do
                                    fresh.Add { Stage = "psg"; Anchor = ob.Id; Regions = []; Entry = ""; Invocation = None }
                                result)
                        | Some _ ->
                            let pending = discharge |> List.filter (fun item -> match item.Lookup with Core.ProofReuse.Hit _ -> false | _ -> true)
                            let dispatched =
                                if pending.IsEmpty then Ok ([], "", "")
                                else
                                    let partial = pending |> List.map _.Query |> String.concat "\n\n"
                                    if pending.Length < discharge.Length then write artifacts "06c_psg_discharge_dispatched.smt2" partial
                                    runIdentified owner tool partial
                                    |> Result.bind (fun (stdout, stderr) ->
                                        let lines = stdout.Split([|'\r'; '\n'|], StringSplitOptions.RemoveEmptyEntries) |> Array.map _.Trim() |> Array.toList
                                        if lines.Length <> pending.Length then
                                            Error (sprintf "Proof solver returned %d outcomes for %d obligations (%s): %s" lines.Length pending.Length (anchors (pending |> List.map _.Obligation)) stdout)
                                        else Ok (List.zip pending lines, stdout, stderr))
                            dispatched
                            |> Result.bind (fun (answered, rawStdout, stderr) ->
                                let answers = answered |> List.map (fun (item, line) -> item.Obligation.Id, line) |> Map.ofList
                                let lineOf (item: Planned) =
                                    match item.Lookup with
                                    | Core.ProofReuse.Hit entry -> entry.StandardOutput.Trim()
                                    | _ -> answers[item.Obligation.Id]
                                // Each block's verdict line exactly as the solver printed it.
                                let stdout =
                                    if pending.Length = discharge.Length then rawStdout
                                    else discharge |> List.map (fun item -> lineOf item + "\n") |> String.concat ""
                                write artifacts "06c_psg_discharge.stdout" stdout
                                write artifacts "06c_psg_discharge.stderr" stderr
                                outcomes "unsat" "psg" None obligations stdout
                                |> Result.bind (fun results ->
                                    discharge
                                    |> List.fold (fun state item ->
                                        state |> Result.bind (fun () ->
                                            match item.Lookup with
                                            | Core.ProofReuse.Hit entry ->
                                                record reused item (Some entry.Invocation)
                                                Ok ()
                                            | _ ->
                                                record fresh item None
                                                store item (answers[item.Obligation.Id] + "\n") "")) (Ok ())
                                    |> Result.map (fun () -> results, stdout, stderr)))
                    dischargeEvidence
                    |> Result.mapError (fun reason -> sprintf "psg proof stage (%s): %s" (anchors obligations) reason)
                    |> Result.map (fun (results, stdout, stderr) ->
                        let evidence =
                            { Invocation = invocation; Stage = "psg"; InputSha256 = hash query; QuerySha256 = hash query
                              Tools = [ tool ]; Outcomes = results; StandardOutput = stdout; StandardError = stderr }
                        writeEvidence artifacts "06c_psg_discharge.json" evidence
                        let report: Core.ProofReuse.Report =
                            { Reused = List.ofSeq reused; Fresh = List.ofSeq fresh; Rejected = List.ofSeq rejected
                              Unsupported = obligations |> List.filter (fun ob -> not (supports.ContainsKey ob.Id)) |> List.map _.Id
                              DischargeSplit = split.IsSome }
                        SourceProofReceipt(revision, obligations, query, evidence, premiseEvidence, nonVacuityEvidence), report))))))))
    with error -> Error ("PSG proof dispatch failed: " + error.Message)

/// Persist an already-discharged source proof receipt into a lowered
/// intermediates directory without minting a second invocation or authority.
let writeSourceArtifacts (receipt: SourceProofReceipt) artifacts : Result<unit, string> =
    Core.WitnessArtifacts.conditionalPremises receipt.Obligations
    |> Result.bind (fun queries ->
        Core.WitnessArtifacts.conditionalNonVacuity receipt.Obligations
        |> Result.bind (fun nonVacuityQueries ->
            if queries.Length <> receipt.Premises.Length then
                Error "Witness proof envelope: PSG conditional discharge lacks exact satisfiable-premise evidence"
            elif nonVacuityQueries.Length <> receipt.NonVacuity.Length then
                Error "Witness proof envelope: PSG conditional discharge lacks exact non-vacuity evidence"
            else
                write artifacts "06b_obligations.smt2" receipt.Query
                List.zip queries receipt.Premises
                |> List.iteri (fun index ((_, query), evidence) ->
                    let prefix = sprintf "06c_psg_premises_%d" index
                    write artifacts (prefix + ".smt2") query
                    write artifacts (prefix + ".stdout") evidence.StandardOutput
                    write artifacts (prefix + ".stderr") evidence.StandardError
                    writeEvidence artifacts (prefix + ".json") evidence)
                List.zip nonVacuityQueries receipt.NonVacuity
                |> List.iteri (fun index ((_, query), evidence) ->
                    let prefix = sprintf "06c_psg_nonvacuity_%d" index
                    write artifacts (prefix + ".smt2") query
                    write artifacts (prefix + ".stdout") evidence.StandardOutput
                    write artifacts (prefix + ".stderr") evidence.StandardError
                    writeEvidence artifacts (prefix + ".json") evidence)
                write artifacts "06c_psg_discharge.stdout" receipt.Evidence.StandardOutput
                write artifacts "06c_psg_discharge.stderr" receipt.Evidence.StandardError
                writeEvidence artifacts "06c_psg_discharge.json" receipt.Evidence
                Ok ()))

/// Verify that a lowered intermediates directory retains the exact source
/// premise and refutation receipts under the current invocation identity.
let validateSourceArtifacts (receipt: SourceProofReceipt) artifacts : Result<unit, string> =
    match artifacts with
    | None -> Ok ()
    | Some directory ->
        Core.WitnessArtifacts.conditionalPremises receipt.Obligations
        |> Result.bind (fun queries ->
            Core.WitnessArtifacts.conditionalNonVacuity receipt.Obligations
            |> Result.bind (fun nonVacuityQueries ->
                if queries.Length <> receipt.Premises.Length then
                    Error "Witness proof envelope: PSG conditional discharge lacks exact satisfiable-premise evidence"
                elif nonVacuityQueries.Length <> receipt.NonVacuity.Length then
                    Error "Witness proof envelope: PSG conditional discharge lacks exact non-vacuity evidence"
                else
                    let expectedJson evidence = evidence |> Core.ProofEvidenceJson.stage |> Core.JsonEncoding.pretty
                    let checkFile name expected mismatchReason =
                        let path = Path.Combine(directory, name)
                        if not (File.Exists path) then
                            Error (sprintf "PSG proof receipt '%s' is missing from '%s'" name directory)
                        elif File.ReadAllText path <> expected then
                            Error mismatchReason
                        else
                            Ok ()
                    let checkStage prefixBase index ((_, query), (evidence: ProofStageEvidence)) =
                        let prefix = sprintf "%s_%d" prefixBase index
                        let jsonName = prefix + ".json"
                        let smtName = prefix + ".smt2"
                        let stdoutName = prefix + ".stdout"
                        let stderrName = prefix + ".stderr"
                        let mismatch =
                            sprintf "PSG premise receipt '%s' in '%s' does not match invocation '%O'" jsonName directory receipt.Evidence.Invocation
                        if evidence.Invocation <> receipt.Evidence.Invocation then
                            Error mismatch
                        else
                            checkFile smtName query mismatch
                            |> Result.bind (fun () -> checkFile stdoutName evidence.StandardOutput mismatch)
                            |> Result.bind (fun () -> checkFile stderrName evidence.StandardError mismatch)
                            |> Result.bind (fun () -> checkFile jsonName (expectedJson evidence) mismatch)
                    let dischargeMismatch =
                        sprintf "PSG discharge receipt '06c_psg_discharge.json' in '%s' does not match invocation '%O'" directory receipt.Evidence.Invocation
                    checkFile "06b_obligations.smt2" receipt.Query dischargeMismatch
                    |> Result.bind (fun () ->
                        List.zip queries receipt.Premises
                        |> List.mapi (fun index pair -> index, pair)
                        |> List.fold (fun state (index, pair) -> state |> Result.bind (fun () -> checkStage "06c_psg_premises" index pair)) (Ok ()))
                    |> Result.bind (fun () ->
                        List.zip nonVacuityQueries receipt.NonVacuity
                        |> List.mapi (fun index pair -> index, pair)
                        |> List.fold (fun state (index, pair) -> state |> Result.bind (fun () -> checkStage "06c_psg_nonvacuity" index pair)) (Ok ()))
                    |> Result.bind (fun () -> checkFile "06c_psg_discharge.stdout" receipt.Evidence.StandardOutput dischargeMismatch)
                    |> Result.bind (fun () -> checkFile "06c_psg_discharge.stderr" receipt.Evidence.StandardError dischargeMismatch)
                    |> Result.bind (fun () -> checkFile "06c_psg_discharge.json" (expectedJson receipt.Evidence) dischargeMismatch)))

/// Called by common backend admission before any target realization. Every
/// invocation exports and solves the exact witnessed module again; no reuse.
let dischargeMlirWithOwner owner (proof: ProofEnvelope) artifacts : Result<MlirProofReceipt, string> =
    try
        Core.WitnessArtifacts.validateProof proof.Scope proof
        |> Result.bind (fun () ->
            match proof.Source with
            | None -> Error "MLIR proof dispatch requires the current invocation's PSG discharge receipt"
            | Some source ->
                write artifacts "09_obligations.mlir" proof.Text
                let exported =
                    if proof.Obligations.IsEmpty then Ok ("", [])
                    else
                        identify owner "mlir-translate" ["--export-smtlib"]
                        |> Result.bind (fun translator -> runIdentified owner translator proof.Text |> Result.map (fun (query, _) -> query, [translator]))
                exported
                |> Result.mapError (fun reason -> sprintf "MLIR proof export (%s): %s" (anchors proof.Obligations) reason)
                |> Result.bind (fun (query, translators) ->
                    write artifacts "09_obligations.smt2" query
                    solve "unsat" owner source.Evidence.Invocation "mlir" (hash proof.Text) translators proof.Obligations query artifacts "09_mlir_discharge"
                    |> Result.map (fun evidence -> MlirProofReceipt(proof.Scope, source, proof.Operations, proof.Text, query, evidence))))
    with error -> Error ("MLIR proof dispatch failed: " + error.Message)

let dischargeSourceWithOverride overrideProjection revision artifacts =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> dischargeSourceWithProjectionOverride overrideProjection owner revision artifacts)

let dischargeSource revision artifacts =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> dischargeSourceWithOwner owner revision artifacts)

let dischargeMlir proof artifacts =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> dischargeMlirWithOwner owner proof artifacts)
