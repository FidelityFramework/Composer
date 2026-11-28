/// Fresh, bounded external proof checks for the current compile invocation.
/// Source and MLIR checks remain distinct solver-dependent stages. Neither
/// receipt substitutes for the generated-artifact Rocq check.
module Core.ProofDispatch

open System
open System.IO
open System.Collections.Generic
open System.Security.Cryptography
open System.Text
open Fidelity.PSG
open Core.Observation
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

let private countChecks (input: string) =
    if String.IsNullOrEmpty input then 0
    else input.Split('\n') |> Array.filter (fun line -> line.Trim() = "(check-sat)") |> Array.length

let private solverSpawnAnchors input =
    let count = countChecks input
    if count > 0 then [sprintf "check-sat:%d" count] else []

let private solverSpawnKind arguments =
    if arguments = ["--version"] then SolverKind.Identification else SolverKind.Batch

/// A spawn is counted from the executable the host actually started, identified
/// through the tool manifest. If CLEF_TOOL_MANIFEST is configured and cannot be
/// read (missing, permission-denied, or I/O failure), a CaptureFailureEvent is
/// recorded rather than silently dropping identity or throwing past the child.
/// When CLEF_TOOL_MANIFEST is unset, no identity is invented for the executable.
let private solverToolIdentity (capture: Core.Observation.ObservationCapture option) (executable: string) : Core.Observation.ToolIdentity option =
    let manifestPath = Clef.Compiler.Utilities.HostTools.toolManifestPath ()
    if String.IsNullOrWhiteSpace manifestPath then None
    else
        let manifestResult =
            try Clef.Compiler.Utilities.HostTools.readToolManifestResult manifestPath
            with
            | :? OperationCanceledException -> reraise ()
            | ex -> Error ex.Message
        match manifestResult with
        | Error reason ->
            capture |> Option.iter (fun recorder ->
                recorder.Record (ObservationEvent.CaptureFailureEvent (sprintf "tool manifest unreadable: %s" reason)))
            None
        | Ok manifest ->
            match Clef.Compiler.Utilities.HostTools.resolveToolIdentity manifest executable with
            | Some resolved ->
                let digest =
                    try if File.Exists executable then Some (fileHash executable) else None
                    with
                    | :? OperationCanceledException -> reraise ()
                    | _ -> None
                Some { Name = resolved.Name; Executable = resolved.Executable; Sha256 = digest; Version = resolved.Version }
            | None -> None

let internal recordSolverSpawn (observer: Core.Observation.SolverSpawnObserver) stage executable arguments input =
    match observer.Capture with
    | None -> ()
    | Some recorder ->
        let identity = solverToolIdentity observer.Capture executable
        let manifestedSolver =
            match identity with
            | Some resolved -> String.Equals(resolved.Name, "cvc5", StringComparison.OrdinalIgnoreCase)
            | None -> false
        if observer.ContainsSolverPath executable || manifestedSolver then
            recorder.Record (ObservationEvent.SolverProcessStartedEvent {
                Phase = stage; Stage = stage; Kind = solverSpawnKind arguments;
                Anchors = solverSpawnAnchors input; ToolIdentity = identity })

/// stdin, stdout and stderr flow concurrently. One process has at most thirty
/// seconds before cancellation, including query input; cleanup then kills and
/// joins actual exit and all I/O rather than treating the deadline as a join.
let internal runStage
    (observer: Core.Observation.SolverSpawnObserver)
    (stage: string)
    (owner: Composer.Hosting.ToolOwner)
    (executable: string)
    (arguments: string list)
    (input: string)
    : Result<string * string, string> =
    try
        let request =
            { Composer.Hosting.ToolRequest.create executable arguments with
                StandardInput = Some input; TimeoutMilliseconds = Some 30000 }
        match owner.Start request with
        | Error reason -> Error reason
        | Ok child ->
            // The child process exists now, so the spawn is counted from the
            // process the host really launched rather than from an intent.
            // If observation throws (including caller/sink OperationCanceledException),
            // terminate and join the started child before propagating.
            try
                recordSolverSpawn observer stage executable arguments input
            with _ ->
                try child.Stop() |> Async.RunSynchronously |> ignore with _ -> ()
                reraise ()
            try
                child.Await()
                |> Async.RunSynchronously
                |> Result.bind (fun output ->
                    if output.ExitCode <> 0 then
                        Error (sprintf "Proof tool %s exited %d: %s%s" executable output.ExitCode output.StandardError output.StandardOutput)
                    else Ok (output.StandardOutput, output.StandardError))
            with
            | :? OperationCanceledException ->
                Error (sprintf "Proof tool %s timed out after 30 seconds; process and I/O joined" executable)
    with
    | :? OperationCanceledException -> reraise ()
    | error -> Error (sprintf "Proof tool %s failed: %s" executable error.Message)

let private solverArguments = ["--lang=smt2"; "--tlimit-per=25000"]

let private identifyFor stage owner name arguments (observer: Core.Observation.SolverSpawnObserver) =
    (if name = "mlir-translate" then
        Composer.Hosting.NativeToolchain.verify owner (Composer.Hosting.NativeToolchain.configuredOverride ()) [name]
        |> Result.map (fun receipt -> receipt.Tools.Head.Path)
     else resolveTool name)
    |> Result.bind (fun executable ->
        if name = "cvc5" then observer.AddSolverPath executable
        let before = fileHash executable
        runStage observer stage owner executable ["--version"] ""
        |> Result.bind (fun (version, _) ->
            if String.IsNullOrWhiteSpace version || fileHash executable <> before then
                Error (sprintf "Proof tool '%s' has no stable executable/version identity" name)
            else Ok { Executable = executable; Sha256 = before; Version = version.Trim(); Arguments = arguments }))

/// Reuse the verified `cvc5` identity established earlier in this compile
/// invocation only when it still matches the `cvc5` resolved on PATH, avoiding
/// a redundant `--version` spawn; `withVerifiedTool` still hashes the binary
/// before and after.
let private resolveMlirSolver owner (source: SourceProofReceipt) (observer: Core.Observation.SolverSpawnObserver) =
    match resolveTool "cvc5" with
    | Error _ -> identifyFor "mlir" owner "cvc5" solverArguments observer
    | Ok resolvedPath ->
        let reusable =
            source.Evidence.Tools
            |> List.tryFind (fun tool ->
                String.Equals(tool.Executable, resolvedPath, StringComparison.Ordinal)
                && not (String.IsNullOrWhiteSpace tool.Version)
                && not (String.IsNullOrWhiteSpace tool.Sha256)
                && tool.Arguments = solverArguments
                && File.Exists tool.Executable)
        match reusable with
        | Some tool -> observer.AddSolverPath tool.Executable; Ok tool
        | None -> identifyFor "mlir" owner "cvc5" solverArguments observer

/// One executable SHA-256 check before and one after `action`, however many
/// solver processes the action starts.
let private withTool (tool: ProofTool) action = Core.ProofBatch.withVerifiedTool fileHash tool.Executable tool.Sha256 action

let private runIdentified observer stage owner (tool: ProofTool) input =
    withTool tool (fun () -> runStage observer stage owner tool.Executable tool.Arguments input)

/// Framed, `(reset)`-isolated batch with no identity check: callers run it inside `withTool`.
let private runBatch observer stage owner (tool: ProofTool) queries =
    Core.ProofBatch.runBatchQueries (fun query -> runStage observer stage owner tool.Executable tool.Arguments query) queries

let private write artifacts name (text: string) =
    match artifacts with
    | None -> ()
    | Some directory ->
        Directory.CreateDirectory directory |> ignore
        File.WriteAllText(Path.Combine(directory, name), text)

let private writeEvidenceWithSeal retain (artifacts: string option) (name: string) (evidence: ProofStageEvidence) =
    artifacts |> Option.bind (fun directory ->
        let text = evidence |> Core.ProofEvidenceJson.stage |> Core.JsonEncoding.pretty
        if retain then
            let path = Path.Combine(directory, name)
            let bytes = Encoding.UTF8.GetBytes text
            Directory.CreateDirectory directory |> ignore
            File.WriteAllBytes(path, bytes)
            Some (path, SHA256.HashData bytes |> Convert.ToHexString)
        else
            write artifacts name text
            None)

let private writeEvidence artifacts name evidence = writeEvidenceWithSeal false artifacts name evidence |> ignore

/// Reject missing/duplicate/reordered query anchors and check commands before
/// dispatch. This validates physical correspondence, not the predicate itself.
let private validateQuery (obligations: ObligationInfo list) (query: string) = Core.WitnessArtifacts.validateQuery obligations query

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
                | ("psg-nonvacuity" | "mlir-nonvacuity"), Some (clauseIndex, clauseText) ->
                    Some(sprintf "obligation %s (%s) clause %d is valid without premises: %s" ob.Id ob.Kind clauseIndex clauseText)
                | ("psg-nonvacuity" | "mlir-nonvacuity"), None ->
                    Some(sprintf "Conditional conclusion for '%s' (%s) is vacuous (valid without premises)" ob.Id ob.Source)
                | _ ->
                    let kind =
                        match ob.Body with
                        | ObligationBody.ForeignResultCoverage _ -> "Foreign result"
                        | ObligationBody.SharedBufferPlacementObligation _ -> "Shared-buffer placement"
                        | ObligationBody.MaterializedNulSentinel _ -> "Literal sentinel"
                        | _ -> "Resource alternative"
                    Some(sprintf "%s premises for '%s' (%s) are vacuous (unsatisfiable)" kind ob.Id ob.Source)
            else Some (sprintf "Required obligation '%s' (%s) was not discharged: %s" ob.Id ob.Source verdict))
        |> function
           | Some reason -> Error reason
           | None -> Ok (List.zip obligations verdicts |> List.map (fun (ob, verdict) -> { Anchor = ob.Id; Source = ob.Source; Verdict = verdict }))

/// Ordered verdict lines of a batch, their newline-terminated concatenation and
/// the first non-empty stderr. The first failed query fails the whole batch.
let private collectBatchVerdicts (obligations: ObligationInfo list) (results: Result<string * string, string> list) =
    List.zip obligations results
    |> List.fold (fun state (obligation, result) ->
        let result = result |> Result.mapError (fun reason -> sprintf "Obligation %s: %s" (anchors [ obligation ]) reason)
        state |> Result.bind (fun (lines, errAcc) ->
            result |> Result.map (fun (out: string, err) -> out.Trim() :: lines, (if String.IsNullOrEmpty errAcc then err else errAcc)))) (Ok ([], ""))
    |> Result.map (fun (reversed, stderr) ->
        let lines = List.rev reversed
        lines, (lines |> List.map (fun line -> line + "\n") |> String.concat ""), stderr)

let private validateStageQueries (rows: (ObligationInfo * string) list) =
    rows |> List.fold (fun state (obligation, query) ->
        state |> Result.bind (fun () -> validateQuery [obligation] query)) (Ok ())

type internal MlirQueryScope = {
    Obligations: ObligationInfo list
    Query: string
}

/// Partition exported MLIR solver scopes against the ordered obligation
/// inventory. Returns `(true, scopes)` when every obligation has its own
/// independently reset scope, or `(false, scopes)` when one or more scopes
/// carry a legitimate shared-stack sequence of checks.
let internal mlirQueryScopes (obligations: ObligationInfo list) (query: string) : Result<bool * MlirQueryScope list, string> =
    let marker = "; solver scope "
    let lines = query.Split('\n')
    let headers =
        lines |> Array.indexed |> Array.choose (fun (index, line) ->
            if line.StartsWith(marker, StringComparison.Ordinal) then Some index else None)
    let commands (scope: string) =
        scope.Split('\n') |> Array.map _.Trim() |> Array.filter (fun line -> line <> "" && not (line.StartsWith ";"))
    let singleStack (rows: string[]) =
        match Array.tryFindIndex ((=) "(reset)") rows with
        | None -> true
        | Some index -> index = rows.Length - 1
    if headers.Length = 0 then
        if singleStack (commands query) then Ok (false, [ { Obligations = obligations; Query = query } ])
        else Error "MLIR solver resets have no corresponding exported scope inventory"
    elif headers[0] <> 0 then Error "MLIR solver scope inventory does not start at the beginning of the export"
    else
        let ends = Array.append (Array.skip 1 headers) [|lines.Length|]
        let scopes =
            Array.map2 (fun first past ->
                lines[first .. past - 1] |> String.concat "\n") headers ends
        let matchesHeader index first = lines[first].TrimEnd('\r') = marker + string index
        let independent (scope: string) =
            let rows = commands scope
            rows.Length >= 3 && rows[rows.Length - 2] = "(check-sat)" && Array.last rows = "(reset)"
            && singleStack rows
        if not (Array.mapi matchesHeader headers |> Array.forall id) then
            Error "MLIR solver scopes do not reassemble in the exported order"
        elif scopes.Length = 1 && singleStack (commands scopes[0]) then
            Ok (false, [ { Obligations = obligations; Query = scopes[0] } ])
        elif not (Array.forall independent scopes) then
            Error "MLIR solver scope boundaries do not match the independent obligation inventory"
        elif scopes.Length <> obligations.Length then
            // A physical solver stack may serve several typed claims. Validate
            // its ordered share of the inventory while preserving per-scope
            // boundaries so independent sentinel scopes still receive probes.
            let rec shared remainingCount remaining acc = function
                | [] when List.isEmpty remaining -> Ok (false, List.rev acc)
                | scope :: rest ->
                    let count = commands scope |> Array.filter ((=) "(check-sat)") |> Array.length
                    if count = 0 || count > remainingCount then
                        Error "MLIR solver scope check count does not match the obligation inventory"
                    else
                        let claims, tail = List.splitAt count remaining
                        validateQuery claims scope
                        |> Result.bind (fun () -> shared (remainingCount - count) tail ({ Obligations = claims; Query = scope } :: acc) rest)
                | [] -> Error "MLIR solver scope check count does not match the obligation inventory"
            shared obligations.Length obligations [] (Array.toList scopes)
        else
            let blocks = Array.toList scopes
            validateStageQueries (List.zip obligations blocks)
            |> Result.map (fun () -> true, List.map2 (fun ob block -> { Obligations = [ob]; Query = block }) obligations blocks)

/// Only the pinned exporter's complete, independently reset solver scopes can
/// run in parallel. A single solver stack may share declarations across checks.
let internal mlirQueryBlocks (obligations: ObligationInfo list) (query: string) =
    mlirQueryScopes obligations query
    |> Result.map (fun (independentPerObligation, scopes) ->
        if independentPerObligation then Some (scopes |> List.map _.Query) else None)

/// Build evidence in memory until every stage and the executable identity check succeed.
let private buildStageItemEvidence invocation (tool: ProofTool) stage expected clauseInfo (obligation: ObligationInfo) (query: string) result =
    result
    |> Result.bind (fun (stdout, stderr) ->
        outcomes expected stage clauseInfo [obligation] stdout
        |> Result.map (fun results ->
            { Invocation = invocation; Stage = stage; InputSha256 = hash query; QuerySha256 = hash query
              Tools = [tool]; Outcomes = results; StandardOutput = stdout; StandardError = stderr }))
    |> Result.mapError (fun reason -> sprintf "%s proof stage (%s): %s" stage (anchors [obligation]) reason)

let private hasSentinel (obligations: ObligationInfo list) =
    obligations |> List.exists (fun ob -> match ob.Body with ObligationBody.MaterializedNulSentinel _ -> true | _ -> false)

/// Read the same commands that are sent for refutation. Check structural
/// participant relevance over the actual parsed conclusion clauses before any
/// clause probe runs; a different clause still reaches the anti-vacuity guard,
/// but cannot admit a receipt.
let private sentinelProbeFor stage (obligation: ObligationInfo) (block: string) =
    match obligation.Body with
    | ObligationBody.MaterializedNulSentinel (entry, offset, observedEntry, observedOffset, observed) ->
        let observation = entry, offset, observedEntry, observedOffset, observed
        let declarations, premises, _ = ObligationBody.sentinelTerms obligation.Id observation
        let logic, anchor = "(set-logic QF_BV)", sprintf "(declare-const %s Bool)" obligation.Id
        let negation = sprintf "(not %s)" obligation.Id
        let refusal = sprintf "%s literal sentinel '%s' (%s) differs from its checked storage premise or refutation inventory" stage obligation.Id obligation.Source
        match ObligationBody.parseSentinelSmtBlock obligation.Id observation block with
        | Error _ -> Error refusal
        | Ok parsed ->
            let missing = ObligationBody.sentinelMissingVariables obligation.Id observation parsed.Clauses
            if not missing.IsEmpty then
                Error (sprintf "%s-nonvacuity proof stage (%s): obligation %s (%s) conclusion ignores participant variables: %s"
                           stage (anchors [obligation]) obligation.Id obligation.Kind (String.concat ", " missing))
            else
                let query assertion = String.concat "\n" ([logic; anchor] @ declarations @ assertion @ ["(check-sat)"; "(reset)"])
                let premise = obligation, stage + "-premises", None, query premises
                let probes = parsed.Clauses |> List.mapi (fun index clause ->
                    obligation, stage + "-nonvacuity", Some (index, clause),
                    query [sprintf "(assert (= %s %s))" obligation.Id clause; sprintf "(assert %s)" negation])
                Ok (premise :: probes, parsed.MatchesExpected)
    | _ -> Ok ([], true)

let private sentinelProbes stage (obligations: ObligationInfo list) blocks =
    List.zip obligations blocks
    |> List.fold (fun state (obligation, block) ->
        state |> Result.bind (fun held -> sentinelProbeFor stage obligation block |> Result.map (fun projected -> projected :: held))) (Ok [])
    |> Result.map List.rev

let private sentinelScopeProbes stage (scopes: MlirQueryScope list) =
    scopes
    |> List.fold (fun state scope ->
        state |> Result.bind (fun held ->
            match scope.Obligations with
            | [obligation] ->
                sentinelProbeFor stage obligation scope.Query
                |> Result.map (fun projected -> projected :: held)
            | _ -> Ok (([], true) :: held))) (Ok [])
    |> Result.map List.rev

let private collectScopeVerdicts (scopes: MlirQueryScope list) (results: Result<string list * string, string> list) =
    List.zip scopes results
    |> List.fold (fun state (scope, result) ->
        let result = result |> Result.mapError (fun reason -> sprintf "Obligation %s: %s" (anchors scope.Obligations) reason)
        state |> Result.bind (fun (linesRev, errAcc) ->
            result |> Result.map (fun (verdicts, err) ->
                let trimmed = verdicts |> List.map _.Trim()
                List.rev trimmed @ linesRev, (if String.IsNullOrEmpty errAcc then err else errAcc)))) (Ok ([], ""))
    |> Result.map (fun (reversed, stderr) ->
        let lines = List.rev reversed
        lines, (lines |> List.map (fun line -> line + "\n") |> String.concat ""), stderr)

/// Run deferred per-item steps in order, stopping at the first error.
let private runSteps (steps: (unit -> Result<'T, string>) list) =
    steps
    |> List.fold (fun state step -> state |> Result.bind (fun held -> step () |> Result.map (fun value -> value :: held))) (Ok [])
    |> Result.map List.rev

let private validateSourceSentinels verifyHash owner obligations query (observer: Core.Observation.SolverSpawnObserver) =
    if not (hasSentinel obligations) then Ok ()
    else
        Core.ProofReuse.blocks obligations query
        |> Option.map (sentinelProbes "psg" obligations)
        |> Option.defaultValue (Error "PSG literal sentinel checks require exact independent source scopes")
        |> Result.bind (fun projected ->
            let different = projected |> List.collect (fun (probes, matches) -> if matches then [] else probes)
            if different.IsEmpty then Ok ()
            else
                identifyFor "psg-sentinel-verify" owner "cvc5" solverArguments observer |> Result.bind (fun tool ->
                    Core.ProofBatch.withVerifiedTool verifyHash tool.Executable tool.Sha256 (fun () ->
                        let invocation = Guid.NewGuid()
                        runBatch observer "psg-sentinel-verify" owner tool (different |> List.map (fun (_, _, _, check) -> check))
                        |> Result.bind (fun answers ->
                            List.zip different answers
                            |> List.map (fun ((obligation, stage, clause, check), answer) () ->
                                buildStageItemEvidence invocation tool stage "sat" clause obligation check answer)
                            |> runSteps)
                        |> Result.bind (fun _ ->
                            let obligation, _, _, _ = List.head different
                            Error (sprintf "PSG literal sentinel '%s' (%s) differs from its checked storage clauses" obligation.Id obligation.Source)))))

/// Clause checks run in order. After the last clause of each obligation, every
/// participant variable bound in its premises must occur in its conclusion.
let private checkClauses (rows: (ObligationInfo * int * string * string list * string) list) (steps: (unit -> Result<ProofStageEvidence, string>) list) =
    let rec loop held = function
        | [] -> Ok (List.rev held)
        | (step, ((ob: ObligationInfo), _, _, (missing: string list), _)) :: rest ->
            match step () with
            | Error reason -> Error reason
            | Ok evidence ->
                match rest with
                | (_, ((nextOb: ObligationInfo), _, _, _, _)) :: _ when nextOb.Id = ob.Id -> loop (evidence :: held) rest
                | _ when not missing.IsEmpty ->
                    Error (sprintf "psg-nonvacuity proof stage (%s): obligation %s (%s) conclusion ignores participant variables: %s" (anchors [ob]) ob.Id ob.Kind (String.concat ", " missing))
                | _ -> loop (evidence :: held) rest
    loop [] (List.zip steps rows)

/// With `Some tool` the caller already brackets this run in `withVerifiedTool`;
/// with `None` the solver is identified and bracketed here.
let private solveWithTool verifyHash expected owner (solver: ProofTool option) invocation stage inputHash tools obligations query artifacts prefix (observer: Core.Observation.SolverSpawnObserver) =
    validateQuery obligations query
    |> Result.bind (fun () ->
        let check =
            if List.isEmpty obligations then Ok ([], "", "", tools)
            else
                (match solver with
                 | Some tool -> observer.AddSolverPath tool.Executable; Ok (tool, false)
                 | None -> identifyFor stage owner "cvc5" solverArguments observer |> Result.map (fun tool -> tool, true))
                |> Result.bind (fun (tool, bracket) ->
                    observer.AddSolverPath tool.Executable
                    let runQuery query = runStage observer stage owner tool.Executable tool.Arguments query
                    let execute () =
                        match stage with
                        | "mlir" ->
                            mlirQueryBlocks obligations query |> Result.bind (function
                                | Some blocks ->
                                    Core.ProofBatch.runBatchWithDiagnostics runQuery blocks
                                    |> Result.bind (fun (rows, stderr) ->
                                        collectBatchVerdicts obligations rows |> Result.map (fun (_, stdout, _) -> stdout, stderr))
                                | None -> runQuery query)
                        | "psg" ->
                            match Core.ProofReuse.blocks obligations query with
                            | Some blocks when not blocks.IsEmpty ->
                                Core.ProofBatch.runBatchQueries runQuery blocks
                                |> Result.bind (collectBatchVerdicts obligations)
                                |> Result.map (fun (_, stdout, stderr) -> stdout, stderr)
                            | _ -> runQuery query
                        | _ -> runQuery query
                    (if bracket then Core.ProofBatch.withVerifiedTool verifyHash tool.Executable tool.Sha256 execute else execute ())
                    |> Result.bind (fun (stdout, stderr) ->
                        write artifacts (prefix + ".stdout") stdout
                        write artifacts (prefix + ".stderr") stderr
                        outcomes expected stage None obligations stdout |> Result.map (fun results -> results, stdout, stderr, tools @ [tool])))
        check
        |> Result.mapError (fun reason -> sprintf "%s proof stage (%s): %s" stage (anchors obligations) reason)
        |> Result.map (fun (results, stdout, stderr, checkedTools) ->
            let evidence =
                { Invocation = invocation; Stage = stage; InputSha256 = inputHash; QuerySha256 = hash query
                  Tools = checkedTools; Outcomes = results; StandardOutput = stdout; StandardError = stderr }
            writeEvidence artifacts (prefix + ".json") evidence
            evidence))

let private singleScopeAnswer (answer: Result<string list * string, string>) =
    answer |> Result.map (fun (lines, err) ->
        (lines |> List.map (fun line -> line + "\n") |> String.concat ""), err)

/// The receipt's premise and non-vacuity checks in order, as (artifact prefix,
/// query, evidence), after checking that each stage has exact evidence.
let private receiptStagesWithProjection overrideProjection (receipt: SourceProofReceipt) =
    Core.WitnessArtifacts.conditionalPremisesWithOverride overrideProjection receipt.Obligations
    |> Result.bind (fun queries ->
        Core.WitnessArtifacts.conditionalNonVacuityClausesWithOverride overrideProjection receipt.Obligations
        |> Result.map (List.map (fun (obligation, _, _, _, query) -> obligation, query))
        |> Result.bind (fun nonVacuityQueries ->
            if queries.Length <> receipt.Premises.Length then
                Error "Witness proof envelope: PSG conditional discharge lacks exact satisfiable-premise evidence"
            elif nonVacuityQueries.Length <> receipt.NonVacuity.Length then
                Error "Witness proof envelope: PSG conditional discharge lacks exact non-vacuity evidence"
            else
                let stage prefixBase pairs = pairs |> List.mapi (fun index (query, evidence) -> sprintf "%s_%d" prefixBase index, query, evidence)
                Ok (stage "06c_psg_premises" (List.zip (List.map snd queries) receipt.Premises)
                    @ stage "06c_psg_nonvacuity" (List.zip (List.map snd nonVacuityQueries) receipt.NonVacuity))))

/// Persist an already-discharged source proof receipt into a lowered
/// intermediates directory without minting a second invocation or authority.
let private writeSourceArtifactsWithProjection retain overrideProjection dispatched (receipt: SourceProofReceipt) artifacts =
    receiptStagesWithProjection overrideProjection receipt
    |> Result.map (fun stages ->
        // Publish the aggregate receipt last. Its invocation and the per-item files
        // must agree before a reader admits the evidence.
        dispatched |> Option.iter (write artifacts "06c_psg_discharge_dispatched.smt2")
        write artifacts "06b_obligations.smt2" receipt.Query
        for prefix, query, (evidence: ProofStageEvidence) in stages do
            write artifacts (prefix + ".smt2") query
            write artifacts (prefix + ".stdout") evidence.StandardOutput
            write artifacts (prefix + ".stderr") evidence.StandardError
            writeEvidence artifacts (prefix + ".json") evidence
        write artifacts "06c_psg_discharge.stdout" receipt.Evidence.StandardOutput
        write artifacts "06c_psg_discharge.stderr" receipt.Evidence.StandardError
        writeEvidenceWithSeal retain artifacts "06c_psg_discharge.json" receipt.Evidence)

let writeSourceArtifacts receipt artifacts =
    writeSourceArtifactsWithProjection false (fun _ -> None) None receipt artifacts |> Result.map ignore

let private publishVerifiedWithSeal retain artifacts overrideProjection dispatched receipt =
    match artifacts with
    | None -> Ok (receipt, None)
    | Some _ ->
        writeSourceArtifactsWithProjection retain overrideProjection dispatched receipt artifacts
        |> Result.map (fun seal -> receipt, seal)

let private publishVerified artifacts overrideProjection dispatched receipt =
    publishVerifiedWithSeal false artifacts overrideProjection dispatched receipt |> Result.map fst

let private retainSourceRefusal artifacts invocation query result =
    result |> Result.mapError (fun reason ->
        write artifacts (sprintf "psg-refusal-%O.txt" invocation) (reason + "\n\n" + query)
        reason)

/// Called by core orchestration after publication and before Alex. This dispatches
/// the design-time query the revision carries; it performs no settlement.
let private dischargeSourceWithSeal retain verifyHash overrideProjection owner (revision: Revision) destination (observer: Core.Observation.SolverSpawnObserver) =
    try
        let inventory = revision.Obligations
        let obligations = Core.WitnessArtifacts.solverObligations inventory
        let query = revision.ObligationQuery
        match Core.WitnessArtifacts.validateSourceReadiness revision |> Result.bind (fun () -> validateSourceSentinels verifyHash owner obligations query observer) with
        | Error reason -> Error ("PSG proof dispatch failed: " + reason)
        | Ok () ->
            let invocation = Guid.NewGuid()
            let solved =
                if (inventory |> List.map _.Id |> Set.ofList).Count <> inventory.Length then Error "PSG proof stage has duplicate obligation anchors"
                elif List.isEmpty obligations then
                    solveWithTool verifyHash "unsat" owner None invocation "psg" (hash query) [] obligations query None "06c_psg_discharge" observer
                    |> Result.map (fun evidence -> SourceProofReceipt(revision, inventory, query, evidence, [], []))
                else
                    Core.WitnessArtifacts.conditionalPremisesWithOverride overrideProjection obligations
                    |> Result.bind (fun premiseQueries ->
                        Core.WitnessArtifacts.conditionalNonVacuityClausesWithOverride overrideProjection obligations
                        |> Result.bind (fun clauseRows ->
                            validateStageQueries premiseQueries
                            |> Result.bind (fun () -> validateStageQueries (clauseRows |> List.map (fun (ob, _, _, _, q) -> ob, q)))
                            |> Result.bind (fun () -> validateQuery obligations query)
                            |> Result.bind (fun () ->
                                let split = Core.ProofReuse.blocks obligations query
                                let dischargeScopes =
                                    match split with
                                    | Some blocks when not blocks.IsEmpty -> blocks |> List.map (fun block -> 1, block)
                                    | _ -> [ obligations.Length, query ]
                                let batchItems =
                                    (premiseQueries |> List.map (fun (_, q) -> 1, q))
                                    @ (clauseRows |> List.map (fun (_, _, _, _, q) -> 1, q))
                                    @ dischargeScopes
                                identifyFor "psg" owner "cvc5" solverArguments observer
                                |> Result.bind (fun tool ->
                                    observer.AddSolverPath tool.Executable
                                    // One executable SHA-256 check and one unified solver batch across all three source stages.
                                    Core.ProofBatch.withVerifiedTool verifyHash tool.Executable tool.Sha256 (fun () ->
                                        Core.ProofBatch.runBatchScopesWithDiagnostics (fun query -> runStage observer "psg" owner tool.Executable tool.Arguments query) batchItems
                                        |> Result.bind (fun (answers, _) ->
                                            let premiseAnswers, restAnswers = List.splitAt premiseQueries.Length answers
                                            let clauseAnswers, dischargeAnswers = List.splitAt clauseRows.Length restAnswers
                                            List.zip premiseQueries premiseAnswers
                                            |> List.map (fun ((obligation, premiseQuery), answer) () ->
                                                buildStageItemEvidence invocation tool "psg-premises" "sat" None obligation premiseQuery (singleScopeAnswer answer))
                                            |> runSteps
                                            |> Result.bind (fun premises ->
                                                List.zip clauseRows clauseAnswers
                                                |> List.map (fun ((obligation, clauseIndex, clauseText, _, clauseQuery), answer) () ->
                                                    buildStageItemEvidence invocation tool "psg-nonvacuity" "sat" (Some (clauseIndex, clauseText)) obligation clauseQuery (singleScopeAnswer answer))
                                                |> checkClauses clauseRows
                                                |> Result.bind (fun nonVacuity ->
                                                    let refutation =
                                                        match split with
                                                        | Some blocks when not blocks.IsEmpty ->
                                                            dischargeAnswers |> List.map singleScopeAnswer |> collectBatchVerdicts obligations
                                                            |> Result.map (fun (_, stdout, stderr) -> stdout, stderr)
                                                        | _ ->
                                                            match dischargeAnswers with
                                                            | [ Ok (lines, stderr) ] ->
                                                                Ok ((lines |> List.map (fun line -> line + "\n") |> String.concat ""), stderr)
                                                            | [ Error reason ] -> Error reason
                                                            | _ -> Error "PSG discharge returned unexpected scope count"
                                                    refutation
                                                    |> Result.bind (fun (stdout, stderr) ->
                                                        outcomes "unsat" "psg" None obligations stdout
                                                        |> Result.map (fun results ->
                                                            { Invocation = invocation; Stage = "psg"; InputSha256 = hash query; QuerySha256 = hash query
                                                              Tools = [tool]; Outcomes = results; StandardOutput = stdout; StandardError = stderr }))
                                                    |> Result.mapError (function
                                                        | Composer.Hosting.Tool.JoinedCancellation -> Composer.Hosting.Tool.JoinedCancellation
                                                        | reason -> sprintf "psg proof stage (%s): %s" (anchors obligations) reason)
                                                    |> Result.map (fun evidence ->
                                                        SourceProofReceipt(revision, inventory, query, evidence, premises, nonVacuity))))))))))
            solved
            |> Result.bind (publishVerifiedWithSeal retain destination overrideProjection None)
            |> retainSourceRefusal destination invocation query
    with error -> Error ("PSG proof dispatch failed: " + error.Message)


let internal dischargeSourceWithObservation verifyHash overrideProjection owner revision destination observer =
    dischargeSourceWithSeal false verifyHash overrideProjection owner revision destination observer |> Result.map fst

let internal dischargeSourceForInputsWithObservation retain owner revision destination observer =
    dischargeSourceWithSeal retain fileHash (fun _ -> None) owner revision destination observer

let internal dischargeSourceWithProjectionAndHash verifyHash overrideProjection owner revision destination =
    dischargeSourceWithObservation verifyHash overrideProjection owner revision destination (emptyObserver ())

let internal dischargeSourceForInputs retain owner revision destination =
    dischargeSourceForInputsWithObservation retain owner revision destination (emptyObserver ())

let dischargeSourceWithProjectionOverride overrideProjection owner revision artifacts =
    dischargeSourceWithProjectionAndHash fileHash overrideProjection owner revision artifacts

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
/// Source discharge that carries the compile's own observer: every solver launch
/// it starts is recorded, so the cap and the receipt see the same spawns.
let internal dischargeSourceReusingWithObservation verifyHash (cache: Core.ProofReuse.Cache) overrideProjection owner (observer: Core.Observation.SolverSpawnObserver) (revision: Revision) destination
    : Result<SourceProofReceipt * Core.ProofReuse.Report, string> =
    try
        let inventory = revision.Obligations
        let obligations = Core.WitnessArtifacts.solverObligations inventory
        let query = revision.ObligationQuery
        match Core.WitnessArtifacts.validateSourceReadiness revision |> Result.bind (fun () -> validateSourceSentinels verifyHash owner obligations query observer) with
        | Error reason -> Error ("PSG proof dispatch failed: " + reason)
        | Ok () ->
        if (inventory |> List.map _.Id |> Set.ofList).Count <> inventory.Length then Error "PSG proof stage has duplicate obligation anchors"
        elif obligations.IsEmpty then
            // No obligation: no solver runs and there is nothing to reuse.
            dischargeSourceWithProjectionAndHash verifyHash overrideProjection owner revision destination
            |> Result.map (fun receipt ->
                receipt, { Reused = []; Fresh = []; Rejected = []; Unsupported = []; DischargeSplit = false })
        else
        let invocation = Guid.NewGuid()
        let arguments = solverArguments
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
                identifyFor "psg-reusing" owner "cvc5" arguments observer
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
            let storeFresh (item: Planned) stdout stderr =
                match item.Key, item.Lookup with
                | Some _, Core.ProofReuse.Hit _ -> ()
                | None, _ -> ()
                | Some key, _ ->
                    match cache.Store { Key = key; SolverVersion = tool.Version; StandardOutput = stdout; StandardError = stderr
                                        Invocation = invocation; Recorded = DateTimeOffset.UtcNow } with
                    | Ok () -> ()
                    | Error reason -> rejected.Add(Core.ProofReuse.name key, reason)
            let reusedEvidence (item: Planned) (entry: Core.ProofReuse.Entry) =
                { Invocation = invocation; Stage = item.Stage; InputSha256 = hash item.Query; QuerySha256 = hash item.Query
                  Tools = [ tool ]; Outcomes = [ { Anchor = item.Obligation.Id; Source = item.Obligation.Source; Verdict = item.Expected } ]
                  StandardOutput = entry.StandardOutput; StandardError = entry.StandardError }
            let pendingPremises =
                premises |> List.indexed |> List.filter (fun (_, item) -> match item.Lookup with Core.ProofReuse.Hit _ -> false | _ -> true)
            let pendingClauses =
                clauses |> List.indexed |> List.filter (fun (_, item) -> match item.Lookup with Core.ProofReuse.Hit _ -> false | _ -> true)
            let pendingDischarge =
                discharge |> List.filter (fun item -> match item.Lookup with Core.ProofReuse.Hit _ -> false | _ -> true)
            let pendingDischargeScopes =
                match split with
                | Some _ -> pendingDischarge |> List.map (fun item -> 1, item.Query)
                | None -> [ obligations.Length, query ]
            let allPendingScopes =
                (pendingPremises |> List.map (fun (_, item) -> 1, item.Query))
                @ (pendingClauses |> List.map (fun (_, item) -> 1, item.Query))
                @ pendingDischargeScopes
            let buildStageSteps (items: (Planned * (int * string) option) list) (pending: (int * Planned) list) (stageAnswers: Result<string list * string, string> list) =
                let answers = List.zip (List.map fst pending) (List.map singleScopeAnswer stageAnswers) |> Map.ofList
                items |> List.mapi (fun index (item, clauseInfo) () ->
                    match item.Lookup with
                    | Core.ProofReuse.Hit entry ->
                        let evidence = reusedEvidence item entry
                        record reused item (Some entry.Invocation)
                        Ok evidence
                    | _ ->
                        buildStageItemEvidence invocation tool item.Stage item.Expected clauseInfo item.Obligation item.Query (Map.find index answers)
                        |> Result.map (fun evidence ->
                            record fresh item None
                            evidence))
            // Wholly reused: no solver process starts and no identity check is needed.
            // Otherwise one executable SHA-256 check and one unified solver batch across all stages.
            let guarded action =
                if split.IsSome && allPendingScopes.IsEmpty then action ()
                else Core.ProofBatch.withVerifiedTool verifyHash tool.Executable tool.Sha256 action
            validateStageQueries (premises |> List.map (fun item -> item.Obligation, item.Query))
            |> Result.bind (fun () -> validateStageQueries (clauses |> List.map (fun item -> item.Obligation, item.Query)))
            |> Result.bind (fun () ->
                guarded (fun () ->
                    Core.ProofBatch.runBatchScopesWithDiagnostics (fun query -> runStage observer "psg-reusing" owner tool.Executable tool.Arguments query) allPendingScopes
                    |> Result.bind (fun (answers, _) ->
                        let premiseAnswers, restAnswers = List.splitAt pendingPremises.Length answers
                        let clauseAnswers, dischargeAnswers = List.splitAt pendingClauses.Length restAnswers
                        buildStageSteps (premises |> List.map (fun item -> item, None)) pendingPremises premiseAnswers
                        |> runSteps
                        |> Result.bind (fun premiseEvidence ->
                            buildStageSteps
                                (List.zip clauses clauseRows |> List.map (fun (item, (_, clauseIndex, clauseText, _, _)) -> item, Some (clauseIndex, clauseText)))
                                pendingClauses
                                clauseAnswers
                            |> checkClauses clauseRows
                            |> Result.bind (fun nonVacuityEvidence ->
                                let dischargeEvidence =
                                    match split with
                                    | None ->
                                        // The discharge query is not a sequence of independent
                                        // blocks: it runs whole and nothing is reused.
                                        (match dischargeAnswers with
                                         | [ Ok (lines, stderr) ] ->
                                             Ok ((lines |> List.map (fun line -> line + "\n") |> String.concat ""), stderr)
                                         | [ Error reason ] -> Error reason
                                         | _ -> Error "PSG discharge returned unexpected scope count")
                                        |> Result.bind (fun (stdout, stderr) ->
                                            outcomes "unsat" "psg" None obligations stdout |> Result.map (fun results -> results, stdout, stderr))
                                        |> Result.map (fun result ->
                                            for ob in obligations do
                                                fresh.Add { Stage = "psg"; Anchor = ob.Id; Regions = []; Entry = ""; Invocation = None }
                                            result)
                                    | Some _ ->
                                        dischargeAnswers |> List.map singleScopeAnswer |> collectBatchVerdicts (pendingDischarge |> List.map _.Obligation)
                                        |> Result.bind (fun (lines, _, stderr) ->
                                            let answers = List.zip pendingDischarge lines |> List.map (fun (item, line) -> item.Obligation.Id, line) |> Map.ofList
                                            let lineOf (item: Planned) =
                                                match item.Lookup with
                                                | Core.ProofReuse.Hit entry -> entry.StandardOutput.Trim()
                                                | _ -> Map.find item.Obligation.Id answers
                                            // Each block's verdict line exactly as the solver printed it.
                                            let stdout = discharge |> List.map (fun item -> lineOf item + "\n") |> String.concat ""
                                            outcomes "unsat" "psg" None obligations stdout
                                            |> Result.map (fun results ->
                                                for item in discharge do
                                                    match item.Lookup with
                                                    | Core.ProofReuse.Hit entry -> record reused item (Some entry.Invocation)
                                                    | _ -> record fresh item None
                                                results, stdout, stderr))
                                dischargeEvidence
                                |> Result.mapError (function
                                    | Composer.Hosting.Tool.JoinedCancellation -> Composer.Hosting.Tool.JoinedCancellation
                                    | reason -> sprintf "psg proof stage (%s): %s" (anchors obligations) reason)
                                |> Result.map (fun (results, stdout, stderr) ->
                                    let evidence =
                                        { Invocation = invocation; Stage = "psg"; InputSha256 = hash query; QuerySha256 = hash query
                                          Tools = [ tool ]; Outcomes = results; StandardOutput = stdout; StandardError = stderr }
                                    SourceProofReceipt(revision, inventory, query, evidence, premiseEvidence, nonVacuityEvidence)))))))
            |> Result.bind (fun receipt ->
                let dispatched =
                    if pendingDischarge.IsEmpty || pendingDischarge.Length = discharge.Length then None
                    else Some (pendingDischarge |> List.map _.Query |> String.concat "\n\n")
                publishVerified destination overrideProjection dispatched receipt)
            |> Result.map (fun receipt ->
                // Only a fully verified invocation may publish verdicts to another session.
                let storeStage item (evidence: ProofStageEvidence) =
                    storeFresh item evidence.StandardOutput evidence.StandardError
                List.iter2 storeStage premises receipt.Premises
                List.iter2 storeStage clauses receipt.NonVacuity
                if split.IsSome then
                    List.iter2 (fun item outcome -> storeFresh item (outcome.Verdict + "\n") "") discharge receipt.Evidence.Outcomes
                let report: Core.ProofReuse.Report =
                    { Reused = List.ofSeq reused; Fresh = List.ofSeq fresh; Rejected = List.ofSeq rejected
                      Unsupported = obligations |> List.filter (fun ob -> not (supports.ContainsKey ob.Id)) |> List.map _.Id
                      DischargeSplit = split.IsSome }
                receipt, report))))))
        |> retainSourceRefusal destination invocation query
    with error -> Error ("PSG proof dispatch failed: " + error.Message)

/// The compile's own observer is carried into the reused-discharge path so every
/// solver launch it makes is counted. A caller with no budget capture supplies an
/// explicitly capture-free observer instead of a silently empty one.
/// Existing callers that do not carry a capture: the observer is passed
/// explicitly as the capture-free one, never omitted.
let internal dischargeSourceReusingWithHash verifyHash (cache: Core.ProofReuse.Cache) overrideProjection owner (revision: Revision) destination =
    dischargeSourceReusingWithObservation verifyHash cache overrideProjection owner (emptyObserver ()) revision destination

/// The orchestrator's entry point: the compile's observer is passed, so every
/// solver launch this discharge makes is counted in the same receipt.
let dischargeSourceReusingWithCapture cache overrideProjection owner (observer: Core.Observation.SolverSpawnObserver) revision artifacts =
    dischargeSourceReusingWithObservation fileHash cache overrideProjection owner observer revision artifacts

let dischargeSourceReusing cache overrideProjection owner revision artifacts =
    dischargeSourceReusingWithObservation fileHash cache overrideProjection owner (emptyObserver ()) revision artifacts

/// Verify that a lowered intermediates directory retains the exact source
/// premise and refutation receipts under the current invocation identity.
let validateSourceArtifacts (receipt: SourceProofReceipt) artifacts : Result<unit, string> =
    match artifacts with
    | None -> Ok ()
    | Some directory ->
        receiptStagesWithProjection (fun _ -> None) receipt
        |> Result.bind (fun stages ->
            let expectedJson evidence = evidence |> Core.ProofEvidenceJson.stage |> Core.JsonEncoding.pretty
            let checkFile name expected mismatchReason =
                let path = Path.Combine(directory, name)
                if not (File.Exists path) then Error (sprintf "PSG proof receipt '%s' is missing from '%s'" name directory)
                elif File.ReadAllText path <> expected then Error mismatchReason
                else Ok ()
            let checkStage (prefix: string, query, (evidence: ProofStageEvidence)) =
                let mismatch = sprintf "PSG premise receipt '%s.json' in '%s' does not match invocation '%O'" prefix directory receipt.Evidence.Invocation
                if evidence.Invocation <> receipt.Evidence.Invocation then Error mismatch
                else
                    checkFile (prefix + ".smt2") query mismatch
                    |> Result.bind (fun () -> checkFile (prefix + ".stdout") evidence.StandardOutput mismatch)
                    |> Result.bind (fun () -> checkFile (prefix + ".stderr") evidence.StandardError mismatch)
                    |> Result.bind (fun () -> checkFile (prefix + ".json") (expectedJson evidence) mismatch)
            let dischargeMismatch = sprintf "PSG discharge receipt '06c_psg_discharge.json' in '%s' does not match invocation '%O'" directory receipt.Evidence.Invocation
            checkFile "06b_obligations.smt2" receipt.Query dischargeMismatch
            |> Result.bind (fun () -> stages |> List.fold (fun state stage -> state |> Result.bind (fun () -> checkStage stage)) (Ok ()))
            |> Result.bind (fun () -> checkFile "06c_psg_discharge.stdout" receipt.Evidence.StandardOutput dischargeMismatch)
            |> Result.bind (fun () -> checkFile "06c_psg_discharge.stderr" receipt.Evidence.StandardError dischargeMismatch)
            |> Result.bind (fun () -> checkFile "06c_psg_discharge.json" (expectedJson receipt.Evidence) dischargeMismatch))

/// Called by common backend admission before any target realization. Every
/// invocation exports and solves the exact witnessed module again; no reuse.
/// MLIR discharge carrying the compile's own observer.
let internal dischargeMlirWithObservation verifyHash owner (observer: Core.Observation.SolverSpawnObserver) (proof: ProofEnvelope) artifacts : Result<MlirProofReceipt, string> =
    try
        Core.WitnessArtifacts.validateProof proof.Scope proof
        |> Result.bind (fun () ->
            match proof.Source with
            | None -> Error "MLIR proof dispatch requires the current invocation's PSG discharge receipt"
            | Some source ->
                let obligations = Core.WitnessArtifacts.solverObligations proof.Obligations
                write artifacts "09_obligations.mlir" proof.Text
                let exported =
                    if obligations.IsEmpty then Ok ("", [])
                    else
                        identifyFor "mlir-export" owner "mlir-translate" ["--export-smtlib"] observer
                        |> Result.bind (fun translator -> runIdentified observer "mlir-export" owner translator proof.Text |> Result.map (fun (query, _) -> query, [translator]))
                exported
                |> Result.mapError (fun reason -> sprintf "MLIR proof export (%s): %s" (anchors proof.Obligations) reason)
                |> Result.bind (fun (query, translators) ->
                    write artifacts "09_obligations.smt2" query
                    let invocation = source.Evidence.Invocation
                    let inputHash = hash proof.Text
                    if not (hasSentinel obligations) then
                        validateQuery proof.Obligations query
                        |> Result.mapError (fun reason -> sprintf "mlir proof stage (%s): %s" (anchors obligations) reason)
                        |> Result.bind (fun () ->
                            if obligations.IsEmpty then
                                solveWithTool verifyHash "unsat" owner None invocation "mlir" inputHash translators obligations query artifacts "09_mlir_discharge" observer
                            else
                                resolveMlirSolver owner source observer
                                |> Result.mapError (fun reason -> sprintf "mlir proof stage (%s): %s" (anchors obligations) reason)
                                |> Result.bind (fun tool ->
                                    Core.ProofBatch.withVerifiedTool verifyHash tool.Executable tool.Sha256 (fun () ->
                                        solveWithTool verifyHash "unsat" owner (Some tool) invocation "mlir" inputHash translators obligations query artifacts "09_mlir_discharge" observer)
                                    |> Result.mapError (fun reason ->
                                        if reason.StartsWith("mlir proof stage (", StringComparison.Ordinal) then reason
                                        else sprintf "mlir proof stage (%s): %s" (anchors obligations) reason)))
                        |> Result.map (fun evidence -> MlirProofReceipt(proof.Scope, source, proof.Operations, proof.Text, query, evidence))
                    else
                        validateQuery proof.Obligations query
                        |> Result.bind (fun () -> mlirQueryScopes obligations query)
                        |> Result.bind (fun (_, scopes) ->
                            if scopes |> List.exists (fun scope -> scope.Obligations.Length <> 1 && hasSentinel scope.Obligations) then
                                Error "MLIR literal sentinel checks require independently exported solver scopes"
                            else
                                sentinelScopeProbes "mlir" scopes |> Result.map (fun projected -> scopes, projected))
                        |> Result.bind (fun (scopes, projected) ->
                            let probes = projected |> List.collect fst
                            resolveMlirSolver owner source observer
                            |> Result.bind (fun tool ->
                                Core.ProofBatch.withVerifiedTool verifyHash tool.Executable tool.Sha256 (fun () ->
                                    let checks = probes |> List.map (fun (obligation, _, _, check) -> obligation, check)
                                    validateStageQueries checks
                                    |> Result.bind (fun () ->
                                        let batchItems =
                                            (checks |> List.map (fun (_, check) -> 1, check))
                                            @ (scopes |> List.map (fun scope -> scope.Obligations.Length, scope.Query))
                                        Core.ProofBatch.runBatchScopesWithDiagnostics (fun query -> runStage observer "mlir" owner tool.Executable tool.Arguments query) batchItems)
                                    |> Result.bind (fun (answers, stderr) ->
                                        let probeAnswers, refutations = List.splitAt probes.Length answers
                                        List.zip probes probeAnswers
                                        |> List.map (fun ((obligation, stage, clause, check), answer) () ->
                                            buildStageItemEvidence invocation tool stage "sat" clause obligation check (singleScopeAnswer answer)
                                            |> Result.map (fun receipt -> check, {receipt with InputSha256 = hash query}))
                                        |> runSteps
                                        |> Result.bind (fun verified ->
                                            match projected |> List.tryFind (snd >> not) with
                                            | Some ((obligation, _, _, _) :: _, _) ->
                                                Error (sprintf "MLIR literal sentinel '%s' (%s) differs from its checked storage clauses" obligation.Id obligation.Source)
                                            | _ ->
                                                collectScopeVerdicts scopes refutations
                                                |> Result.bind (fun (_, stdout, _) ->
                                                    outcomes "unsat" "mlir" None obligations stdout
                                                    |> Result.map (fun results ->
                                                        verified,
                                                        { Invocation = invocation; Stage = "mlir"; InputSha256 = inputHash; QuerySha256 = hash query
                                                          Tools = translators @ [tool]; Outcomes = results; StandardOutput = stdout; StandardError = stderr })))))))
                        |> Result.mapError (fun reason -> sprintf "mlir proof stage (%s): %s" (anchors obligations) reason)
                        |> Result.map (fun (verified, evidence) ->
                            for index, (check, receipt) in List.indexed verified do
                                let prefix = sprintf "09_%s_%d" receipt.Stage index
                                write artifacts (prefix + ".smt2") check
                                write artifacts (prefix + ".stdout") receipt.StandardOutput
                                write artifacts (prefix + ".stderr") receipt.StandardError
                                writeEvidence artifacts (prefix + ".json") receipt
                            write artifacts "09_mlir_discharge.stdout" evidence.StandardOutput
                            write artifacts "09_mlir_discharge.stderr" evidence.StandardError
                            writeEvidence artifacts "09_mlir_discharge.json" evidence
                            MlirProofReceipt(proof.Scope, source, proof.Operations, proof.Text, query, evidence, verified))))
    with error -> Error ("MLIR proof dispatch failed: " + error.Message)

let dischargeSourceWithOverride overrideProjection revision artifacts =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> dischargeSourceWithProjectionOverride overrideProjection owner revision artifacts)

let dischargeSource revision artifacts =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> dischargeSourceWithOwner owner revision artifacts)

/// Callers without a capture pass the capture-free observer explicitly.
let internal dischargeMlirWithHash verifyHash owner proof artifacts =
    dischargeMlirWithObservation verifyHash owner (emptyObserver ()) proof artifacts

let dischargeMlirWithObserver owner observer proof artifacts = dischargeMlirWithObservation fileHash owner observer proof artifacts

let dischargeMlirWithOwner owner proof artifacts =
    dischargeMlirWithObserver owner (emptyObserver ()) proof artifacts

let dischargeMlir proof artifacts =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> dischargeMlirWithOwner owner proof artifacts)
