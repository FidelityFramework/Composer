/// Composer #122 (D10): per-region source proof reuse, persisted across
/// sessions and process restarts in the project's differential cache.
module Alex.Tests.ProofReuseTests

open System
open System.IO
open System.Threading
open Xunit
open Core.CompilationOrchestrator
module J = Core.JsonEncoding

let private good result = Result.defaultWith failwith result
let private await (work: System.Threading.Tasks.Task<_>) = work.GetAwaiter().GetResult()

let private root () =
    let root = Environment.GetEnvironmentVariable("COMPOSER_INCREMENTAL_EVIDENCE") |> Option.ofObj |> Option.defaultValue (Path.GetTempPath())
    let directory = Path.Combine(root, "proof-reuse-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    directory

/// Two scalar callables, each selecting its own real literals, and an entry
/// point. Baker gives each callable its own region, and each literal carries
/// compiler-generated range and representation obligations.
let private source changeable =
    "module ProofReuseFixture\n\n"
    + "let stable (a: bool) = if a then 1.25 else 2.5\n"
    + "let changeable (a: bool) (b: bool) = " + changeable + "\n\n"
    + "[<EntryPoint>]\nlet main _ =\n"
    + "    let _ = stable true\n"
    + "    let _ = changeable true false\n"
    + "    0\n"

let private original = source "if a then 0.5 else 0.75"
/// The same literals at the same columns: every obligation and query is
/// unchanged, but Baker's support fingerprint for `changeable` is not.
let private edited = source "if b then 0.5 else 0.75"

let private comparisonSource =
    "module ProofReuseComparisonFixture\n\n"
    + "let stable () = 1.25 < 2.5\n"
    + "let changeable () = 0.5 < 0.75\n\n"
    + "[<EntryPoint>]\nlet main _ = if stable () && changeable () then 0 else 1\n"

let private platform =
    Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Linux_x86_64_Default/Fidelity.Platform.fidproj"))

/// A Linux console project with this source, in its own directory.
let private project directory (text: string) =
    Directory.CreateDirectory directory |> ignore
    let projectPath = Path.Combine(directory, "ProofReuse.fidproj")
    File.WriteAllText(projectPath,
        "[package]\nname = \"ProofReuse\"\nversion = \"0.1.0\"\n[compilation]\ntarget = \"cpu\"\n[dependencies]\n"
        + sprintf "platform = { path = \"%s\" }\n" (platform.Replace('\\', '/'))
        + "[build]\nsources = [\"ProofReuse.clef\"]\noutput = \"proof_reuse\"\noutput_kind = \"console\"\n")
    File.WriteAllText(Path.Combine(directory, "ProofReuse.clef"), text)
    projectPath

/// The published revision of this source, checked as the compiler checks a project.
let private revision directory text =
    let projectPath = project directory text
    Clef.Compiler.CheckExecution.synchronized (fun () ->
        let checkedProject = FrontEnd.ProjectLoader.load projectPath |> good
        let errors =
            checkedProject.CheckResult.Diagnostics |> List.filter (fun diagnostic ->
                Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
                    Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
        Assert.Empty errors
        Clef.Compiler.Project.ProjectChecker.publish checkedProject |> good)

[<Fact>]
let ``literal sentinel refuses a different zero byte and a vacuous emitted clause`` () =
    let directory = root ()
    try
        let source =
            "module SentinelControls\n\n[<EntryPoint>]\nlet main _ =\n"
            + "    Console.writeln \"first\"\n    Console.writeln \"second\"\n    0\n"
        let checkedRevision = revision (Path.Combine(directory, "project")) source
        let claim anchor = checkedRevision.Obligations |> List.find (fun obligation -> obligation.Id = anchor)
        let first = claim "sentinel_first"
        let second = claim "sentinel_second"
        let replaceBody body =
            let replace (obligation: Fidelity.PSG.ObligationInfo) =
                if obligation.Id = first.Id then { obligation with Body = body } else obligation
            { checkedRevision with
                Obligations = List.map replace checkedRevision.Obligations
                CurrentClaims = checkedRevision.CurrentClaims |> Map.map (fun _ -> replace) }
        let refusal changed (expected: string) =
            match Core.ProofDispatch.dischargeSource changed None with
            | Error reason ->
                Assert.Contains(first.Id, reason)
                Assert.Contains(first.Source, reason)
                Assert.Contains(expected, reason)
            | Ok _ -> failwithf "Expected sentinel refusal containing '%s'" expected
        let positive = Core.ProofDispatch.dischargeSource checkedRevision None |> good
        Assert.Contains(positive.Evidence.Outcomes, fun outcome -> outcome.Anchor = first.Id && outcome.Verdict = "unsat")
        refusal (replaceBody second.Body) "The named pool entry differs from the materialized literal occurrences."
        let entry, offset, observedEntry, observedOffset, observed =
            match first.Body with
            | Fidelity.PSG.ObligationBody.MaterializedNulSentinel (entry, offset, observedEntry, observedOffset, observed) ->
                entry, offset, observedEntry, observedOffset, observed
            | _ -> failwith "The first reached literal has no materialized sentinel."
        refusal (replaceBody (Fidelity.PSG.ObligationBody.MaterializedNulSentinel (entry, offset + 1, observedEntry, observedOffset, observed)))
            "The claimed offset does not name the terminator of the checked pool entry."
        refusal (replaceBody (Fidelity.PSG.ObligationBody.NulSentinel 0))
            (sprintf "Literal sentinel '%s' (%s) lacks a checked storage entry and offset" first.Id first.Source)
        let pool = Option.get checkedRevision.StaticStringPool
        let position = pool.Entries[observedEntry].Offset + observedOffset
        let bytes = pool.Bytes |> List.mapi (fun index value -> if index = position then 0x41uy else value)
        let changedPool = Some { pool with Bytes = bytes }
        refusal { checkedRevision with StaticStringPool = changedPool }
            "The claimed byte differs from the byte at the checked terminator offset."
        let _, originalPremises, clauses = Fidelity.PSG.ObligationBody.sentinelTerms first.Id (entry, offset, observedEntry, observedOffset, observed)
        let _, changedPremises, _ = Fidelity.PSG.ObligationBody.sentinelTerms first.Id (entry, offset, observedEntry, observedOffset, 0x41uy)
        let nonzeroQuery = checkedRevision.ObligationQuery.Replace(List.last originalPremises, List.last changedPremises, StringComparison.Ordinal)
        Assert.NotEqual<string>(checkedRevision.ObligationQuery, nonzeroQuery)
        let nonzero = replaceBody (Fidelity.PSG.ObligationBody.MaterializedNulSentinel (entry, offset, observedEntry, observedOffset, 0x41uy))
        refusal { nonzero with StaticStringPool = changedPool; ObligationQuery = nonzeroQuery }
            (sprintf "Required obligation '%s' (%s) was not discharged: sat" first.Id first.Source)
        let conclusion = "(and " + String.concat " " clauses + ")"
        let tautology = sprintf "(= %s_byte %s_byte)" first.Id first.Id
        let droppedCoordinates = checkedRevision.ObligationQuery.Replace(conclusion, tautology, StringComparison.Ordinal)
        Assert.NotEqual<string>(checkedRevision.ObligationQuery, droppedCoordinates)
        refusal { checkedRevision with ObligationQuery = droppedCoordinates }
            (sprintf "obligation %s (terminator-sentinel) conclusion ignores participant variables: %s_entry, %s_offset" first.Id first.Id first.Id)
        let constantWhole = checkedRevision.ObligationQuery.Replace(conclusion, "(= #x00 #x00)", StringComparison.Ordinal)
        Assert.NotEqual<string>(checkedRevision.ObligationQuery, constantWhole)
        refusal { checkedRevision with ObligationQuery = constantWhole }
            (sprintf "obligation %s (terminator-sentinel) conclusion ignores participant variables: %s_entry, %s_offset, %s_byte" first.Id first.Id first.Id first.Id)
        let constantByteOnly = "(and " + String.concat " " (List.take 2 clauses @ ["(= #x00 #x00)"]) + ")"
        let changedConstantByte = checkedRevision.ObligationQuery.Replace(conclusion, constantByteOnly, StringComparison.Ordinal)
        Assert.NotEqual<string>(checkedRevision.ObligationQuery, changedConstantByte)
        refusal { checkedRevision with ObligationQuery = changedConstantByte }
            (sprintf "obligation %s (terminator-sentinel) conclusion ignores participant variables: %s_byte" first.Id first.Id)
        let entryTautology = sprintf "(= %s_entry %s_entry)" first.Id first.Id
        let entryOnlyTautology = "(and " + String.concat " " (entryTautology :: List.tail clauses) + ")"
        let changedEntryClause = checkedRevision.ObligationQuery.Replace(conclusion, entryOnlyTautology, StringComparison.Ordinal)
        refusal { checkedRevision with ObligationQuery = changedEntryClause }
            (sprintf "obligation %s (terminator-sentinel) clause 0 is valid without premises: %s" first.Id entryTautology)
        let byteOnlyTautology = "(and " + String.concat " " (List.take 2 clauses @ [tautology]) + ")"
        let changedByteClause = checkedRevision.ObligationQuery.Replace(conclusion, byteOnlyTautology, StringComparison.Ordinal)
        refusal { checkedRevision with ObligationQuery = changedByteClause }
            (sprintf "obligation %s (terminator-sentinel) clause 2 is valid without premises: %s" first.Id tautology)
        let wrongByteClause = "(and " + String.concat " " (List.take 2 clauses @ [sprintf "(= %s_byte #x01)" first.Id]) + ")"
        let changedWrongClause = checkedRevision.ObligationQuery.Replace(conclusion, wrongByteClause, StringComparison.Ordinal)
        refusal { checkedRevision with ObligationQuery = changedWrongClause }
            (sprintf "PSG literal sentinel '%s' (%s) differs from its checked storage clauses" first.Id first.Source)
        let refutation = sprintf "(assert (not %s))" first.Id
        let unaccounted = checkedRevision.ObligationQuery.Replace(refutation, refutation + "\n\n  (assert false)", StringComparison.Ordinal)
        refusal { checkedRevision with ObligationQuery = unaccounted }
            "differs from its checked storage premise or refutation inventory"
    finally Directory.Delete(directory, true)

let private isMlirExport (request: Composer.Hosting.ToolRequest) =
    request.Arguments = Composer.Hosting.Arguments ["--export-smtlib"]

let private dispatchMlirWithMutatedExport
    (proof: Core.Types.WitnessArtifacts.ProofEnvelope)
    (artifacts: string option)
    (mutate: string -> string)
    : Result<Core.Types.WitnessArtifacts.MlirProofReceipt, string> * int =
    let mutable cvc5Checks = 0
    let result =
        Composer.Hosting.ManagedTools.withOwner (fun owner ->
            let start (request: Composer.Hosting.ToolRequest) =
                if isMlirExport request then
                    owner.Start request |> Result.map (fun child ->
                        Composer.Hosting.OwnedTool.create (fun () -> async {
                            let! outcome = child.Await()
                            return outcome |> Result.map (fun output ->
                                let mutated = mutate output.StandardOutput
                                Assert.NotEqual<string>(output.StandardOutput, mutated)
                                { output with StandardOutput = mutated }) }) child.Stop)
                else
                    match request.StandardInput with
                    | Some text when text.Contains("(check-sat)", StringComparison.Ordinal) ->
                        Interlocked.Increment(&cvc5Checks) |> ignore
                    | _ -> ()
                    owner.Start request
            Core.ProofDispatch.dischargeMlirWithOwner { owner with Start = start } proof artifacts)
    result, cvc5Checks

let private replaceLast (needle: string) (replacement: string) (text: string) =
    let first = text.IndexOf(needle, StringComparison.Ordinal)
    let last = text.LastIndexOf(needle, StringComparison.Ordinal)
    Assert.True(first >= 0 && last > first, sprintf "Expected premise and conclusion occurrences of '%s'" needle)
    text.Remove(last, needle.Length).Insert(last, replacement)

let private splitExportedScopes (exported: string) =
    let marker = "; solver scope "
    let lines = exported.Split('\n')
    let headers =
        lines |> Array.indexed |> Array.choose (fun (index, line) ->
            if line.StartsWith(marker, StringComparison.Ordinal) then Some index else None)
    Assert.NotEmpty headers
    let ends = Array.append (Array.skip 1 headers) [| lines.Length |]
    Array.map2 (fun first past -> lines[first .. past - 1] |> String.concat "\n") headers ends
    |> Array.toList

let private stripScopeFraming (scope: string) =
    scope.Split('\n')
    |> Array.filter (fun line ->
        let trimmed = line.Trim()
        not (trimmed.StartsWith("; solver scope ", StringComparison.Ordinal))
        && not (trimmed.StartsWith("(set-logic ", StringComparison.Ordinal))
        && trimmed <> "(reset)")
    |> String.concat "\n"

let private renumberScopes (scopes: string list) =
    scopes
    |> List.mapi (fun index scope ->
        let lines = scope.Split('\n')
        if lines.Length > 0 && lines[0].StartsWith("; solver scope ", StringComparison.Ordinal) then
            lines[0] <- sprintf "; solver scope %d" index
            String.concat "\n" lines
        else
            sprintf "; solver scope %d\n%s" index scope)
    |> String.concat "\n"

[<Fact>]
let ``MLIR literal sentinel guards distinguish reflexive constant wrong-clause and tampered probe receipts`` () =
    let directory = root ()
    try
        let source =
            "module MlirSentinelControls\n\n[<EntryPoint>]\nlet main _ =\n"
            + "    Console.writeln \"first\"\n    0\n"
        let rev = revision (Path.Combine(directory, "project")) source
        let sourceProof = Core.ProofDispatch.dischargeSource rev None |> good
        let input, _ = Fixtures.witness rev Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> good
        let proof = input.Catalog.Value.Proof.Value
        let first = proof.Obligations |> List.find (fun ob -> ob.Id = "sentinel_first")

        // Positive control (Console.writeln emits both "first" and "\n" -> 2 sentinels * 4 probes = 8)
        let mlirReceipt = Core.ProofDispatch.dischargeMlir proof None |> good
        Assert.Equal(8, mlirReceipt.Probes.Length)
        Core.WitnessArtifacts.validateProof proof.Scope { proof with Mlir = Some mlirReceipt } |> good

        let byteNeedle = sprintf "(= %s_byte #x00)" first.Id

        // 1. Reflexive MLIR sentinel (= anchor_byte anchor_byte) passes relevance and fails mlir-nonvacuity clause guard
        let reflexiveDir = Path.Combine(directory, "reflexive")
        let reflexiveResult, reflexiveCalls =
            dispatchMlirWithMutatedExport proof (Some reflexiveDir)
                (replaceLast byteNeedle (sprintf "(= %s_byte %s_byte)" first.Id first.Id))
        match reflexiveResult with
        | Error reason ->
            Assert.Contains("mlir-nonvacuity", reason)
            Assert.Contains(sprintf "obligation %s (terminator-sentinel) clause 2 is valid without premises: (= %s_byte %s_byte)" first.Id first.Id first.Id, reason)
            Assert.DoesNotContain("conclusion ignores participant variables", reason)
        | Ok _ -> failwith "Expected reflexive MLIR sentinel to fail mlir-nonvacuity"
        Assert.True(reflexiveCalls > 0)
        Assert.False(File.Exists(Path.Combine(reflexiveDir, "09_mlir_discharge.json")))

        // 2a. Constant MLIR sentinel byte clause (= #x00 #x00) fails participant-relevance BEFORE solver probes
        let constantByteDir = Path.Combine(directory, "constant-byte")
        let constantByteResult, constantByteCalls =
            dispatchMlirWithMutatedExport proof (Some constantByteDir)
                (replaceLast byteNeedle "(= #x00 #x00)")
        match constantByteResult with
        | Error reason ->
            Assert.Contains("mlir-nonvacuity", reason)
            Assert.Contains(sprintf "obligation %s (terminator-sentinel) conclusion ignores participant variables: %s_byte" first.Id first.Id, reason)
            Assert.DoesNotContain("is valid without premises", reason)
        | Ok _ -> failwith "Expected constant byte MLIR sentinel to fail participant relevance"
        Assert.Equal(0, constantByteCalls)
        Assert.False(File.Exists(Path.Combine(constantByteDir, "09_mlir_discharge.json")))

        // 2b. Constant whole-conclusion MLIR sentinel (= #x00 #x00) refuses all three ignored variables BEFORE solver probes
        let replaceWholeConclusion (exported: string) =
            let obligations = Core.WitnessArtifacts.solverObligations proof.Obligations
            let scopes = splitExportedScopes exported
            let index = obligations |> List.findIndex (fun ob -> ob.Id = first.Id)
            let scope = scopes[index]
            let asserts =
                System.Text.RegularExpressions.Regex.Matches(scope, @"(?m)^\(assert [^\r\n]*(?:\r?\n[ \t]+[^\r\n]*)*")
            Assert.Equal(5, asserts.Count)
            let definition = asserts[3]
            let mutatedScope =
                scope.Remove(definition.Index, definition.Length)
                    .Insert(definition.Index, sprintf "(assert (= %s (= #x00 #x00)))" first.Id)
            scopes |> List.mapi (fun i s -> if i = index then mutatedScope else s) |> String.concat "\n"
        let constantWholeResult, constantWholeCalls =
            dispatchMlirWithMutatedExport proof None replaceWholeConclusion
        match constantWholeResult with
        | Error reason ->
            Assert.Contains("mlir-nonvacuity", reason)
            Assert.Contains(sprintf "obligation %s (terminator-sentinel) conclusion ignores participant variables: %s_entry, %s_offset, %s_byte" first.Id first.Id first.Id first.Id, reason)
        | Ok _ -> failwith "Expected constant whole-conclusion MLIR sentinel to fail participant relevance"
        Assert.Equal(0, constantWholeCalls)

        // 3. Wrong-clause MLIR sentinel passes relevance and SAT(~C_i), then fails exact clause correspondence
        let wrongClauseResult, wrongClauseCalls =
            dispatchMlirWithMutatedExport proof None
                (replaceLast byteNeedle (sprintf "(= %s_byte #x01)" first.Id))
        match wrongClauseResult with
        | Error reason ->
            Assert.Contains(sprintf "MLIR literal sentinel '%s' (%s) differs from its checked storage clauses" first.Id first.Source, reason)
        | Ok _ -> failwith "Expected wrong-clause MLIR sentinel to fail exact storage-clause check"
        Assert.True(wrongClauseCalls > 0)

        // 4. Missing or tampered MLIR probe receipt refused by WitnessArtifacts.validateProof
        let expectedProbeRefusal = "MLIR literal sentinel lacks exact premise or clause evidence for this export"
        let withProbes probes =
            let tampered =
                Core.Types.WitnessArtifacts.MlirProofReceipt(
                    mlirReceipt.Scope, mlirReceipt.Source, mlirReceipt.Operations,
                    mlirReceipt.Text, mlirReceipt.Query, mlirReceipt.Evidence, probes)
            match Core.WitnessArtifacts.validateProof proof.Scope { proof with Mlir = Some tampered } with
            | Error reason -> Assert.Contains(expectedProbeRefusal, reason)
            | Ok () -> failwith "Expected tampered MLIR probe receipt to be refused"
        withProbes []
        withProbes (List.tail mlirReceipt.Probes)
        let firstQuery, firstEvidence = List.head mlirReceipt.Probes
        withProbes ((firstQuery, { firstEvidence with Outcomes = [{ Anchor = first.Id; Source = first.Source; Verdict = "unsat" }] }) :: List.tail mlirReceipt.Probes)
        withProbes ((firstQuery + "\n; tampered", firstEvidence) :: List.tail mlirReceipt.Probes)
        withProbes ((firstQuery, { firstEvidence with Invocation = Guid.NewGuid() }) :: List.tail mlirReceipt.Probes)
    finally Directory.Delete(directory, true)

[<Fact>]
let ``shared-stack MLIR export keeps non-sentinel claims flat while enforcing independent sentinel probes`` () =
    let directory = root ()
    try
        let source =
            "module SharedStackSentinel\n\n[<EntryPoint>]\nlet main _ =\n"
            + "    Console.writeln \"first\"\n    0\n"
        let rev = revision (Path.Combine(directory, "project")) source
        let sourceProof = Core.ProofDispatch.dischargeSource rev None |> good
        let input, _ = Fixtures.witness rev Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> good
        let proof = input.Catalog.Value.Proof.Value
        let obligations = Core.WitnessArtifacts.solverObligations proof.Obligations
        let isSentinel (ob: Fidelity.PSG.ObligationInfo) =
            match ob.Body with Fidelity.PSG.ObligationBody.MaterializedNulSentinel _ -> true | _ -> false
        let sentinelIndex = obligations |> List.findIndex isSentinel
        let first = obligations[sentinelIndex]
        let nonSentinelPair =
            [ 0 .. obligations.Length - 2 ]
            |> List.find (fun i -> not (isSentinel obligations[i]) && not (isSentinel obligations[i + 1]))

        let mergePair pairStart (exported: string) =
            let scopes = splitExportedScopes exported
            let merged =
                String.concat "\n" [
                    sprintf "; solver scope %d" pairStart
                    "(set-option :incremental true)"
                    "(set-logic ALL)"
                    "(push 1)"
                    stripScopeFraming scopes[pairStart]
                    "(pop 1)"
                    stripScopeFraming scopes[pairStart + 1]
                    "(reset)"
                ]
            let before = List.take pairStart scopes
            let after = List.skip (pairStart + 2) scopes
            renumberScopes (before @ [merged] @ after)

        // Positive control: shared-stack non-sentinel scope + independent sentinel scopes succeed in one batched cvc5 call
        let mutable observedSharedExport = ""
        let positiveResult, positiveCalls =
            dispatchMlirWithMutatedExport proof None (fun exported ->
                let shared = mergePair nonSentinelPair exported
                observedSharedExport <- shared
                shared)
        Assert.Equal(Ok None, Core.ProofDispatch.mlirQueryBlocks obligations observedSharedExport)
        let mlirReceipt = good positiveResult
        Assert.Equal(1, positiveCalls)
        Assert.Equal(8, mlirReceipt.Probes.Length)
        Assert.Equal(obligations.Length, mlirReceipt.Evidence.Outcomes.Length)
        Assert.All(mlirReceipt.Evidence.Outcomes, fun outcome -> Assert.Equal("unsat", outcome.Verdict))
        Core.WitnessArtifacts.validateProof proof.Scope { proof with Mlir = Some mlirReceipt } |> good

        // Fault-injection controls on the shared-stack export: sentinel guards remain fully active
        let byteNeedle = sprintf "(= %s_byte #x00)" first.Id
        let reflexiveResult, _ =
            dispatchMlirWithMutatedExport proof None (fun exported ->
                mergePair nonSentinelPair exported
                |> replaceLast byteNeedle (sprintf "(= %s_byte %s_byte)" first.Id first.Id))
        match reflexiveResult with
        | Error reason ->
            Assert.Contains("mlir-nonvacuity", reason)
            Assert.Contains(sprintf "clause 2 is valid without premises: (= %s_byte %s_byte)" first.Id first.Id, reason)
        | Ok _ -> failwith "Expected reflexive sentinel on shared-stack export to be refused"

        let constantResult, constantCalls =
            dispatchMlirWithMutatedExport proof None (fun exported ->
                mergePair nonSentinelPair exported
                |> replaceLast byteNeedle "(= #x00 #x00)")
        match constantResult with
        | Error reason ->
            Assert.Contains(sprintf "conclusion ignores participant variables: %s_byte" first.Id, reason)
        | Ok _ -> failwith "Expected constant sentinel on shared-stack export to fail participant relevance"
        Assert.Equal(0, constantCalls)

        // Exact-reason negative control: mixing the sentinel itself into an inseparable unreset scope fails closed
        let inseparableStart = if sentinelIndex > 0 then sentinelIndex - 1 else 0
        let inseparableResult, inseparableCalls =
            dispatchMlirWithMutatedExport proof None (mergePair inseparableStart)
        match inseparableResult with
        | Error reason ->
            Assert.Contains("MLIR literal sentinel checks require independently exported solver scopes", reason)
        | Ok _ -> failwith "Expected sentinel mixed into shared scope to be refused"
        Assert.Equal(0, inseparableCalls)
    finally Directory.Delete(directory, true)

[<Fact>]
let ``omitted literal sentinel occurring in source or MLIR solver query is refused`` () =
    let directory = root ()
    try
        let source =
            "module OmittedSentinelControl\n\n"
            + "let discard (value: int) = 0\n\n"
            + "[<EntryPoint>]\nlet main _ =\n"
            + "    if discard (Console.writeln \"never demanded\"; 0) = 0 then Console.writeln \"kept\"\n"
            + "    0\n"
        let rev = revision (Path.Combine(directory, "project")) source
        let omitted =
            rev.Obligations
            |> List.find (fun ob -> ob.Body = Fidelity.PSG.ObligationBody.OmittedNulSentinel)
        let expectedReason = sprintf "Omitted sentinel '%s' (%s) occurs in the solver query" omitted.Id omitted.Source

        // Positive control: omitted sentinel is absent from both source and MLIR solver outcomes
        let sourceProof = Core.ProofDispatch.dischargeSource rev None |> good
        Assert.DoesNotContain(sourceProof.Evidence.Outcomes, fun outcome -> outcome.Anchor = omitted.Id)
        let input, _ = Fixtures.witness rev Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> good
        let proof = input.Catalog.Value.Proof.Value
        let mlirProof = Core.ProofDispatch.dischargeMlir proof None |> good
        Assert.DoesNotContain(mlirProof.Evidence.Outcomes, fun outcome -> outcome.Anchor = omitted.Id)

        // Source-stage negative controls: omitted sentinel declaration or assertion in query is refused
        for injected in [ sprintf "\n(declare-const %s Bool)\n(check-sat)" omitted.Id
                          sprintf "\n(assert %s)" omitted.Id ] do
            let polluted = { rev with ObligationQuery = rev.ObligationQuery + injected }
            match Core.WitnessArtifacts.validateQuery polluted.Obligations polluted.ObligationQuery with
            | Error reason -> Assert.Equal(expectedReason, reason)
            | Ok () -> failwith "Expected validateQuery to refuse omitted sentinel in query"
            match Core.WitnessArtifacts.validateSourceCensus polluted with
            | Error reason -> Assert.Equal(expectedReason, reason)
            | Ok () -> failwith "Expected validateSourceCensus to refuse omitted sentinel in query"
            match Core.ProofDispatch.dischargeSource polluted None with
            | Error reason -> Assert.Contains(expectedReason, reason)
            | Ok _ -> failwith "Expected dischargeSource to refuse omitted sentinel in query"

        // MLIR-stage negative control: omitted sentinel leaking into exported MLIR SMT query is refused
        let mlirPolluted, mlirCalls =
            dispatchMlirWithMutatedExport proof None (fun exported ->
                exported + sprintf "\n(declare-const %s Bool)\n" omitted.Id)
        match mlirPolluted with
        | Error reason -> Assert.Contains(expectedReason, reason)
        | Ok _ -> failwith "Expected dischargeMlir to refuse omitted sentinel in exported SMT query"
        Assert.Equal(0, mlirCalls)
    finally Directory.Delete(directory, true)

[<Fact>]
let ``sentinel source discharge unifies into one cvc5 batch and MLIR reuses verified solver identity without redundant version exec`` () =
    let directory = root ()
    try
        let source =
            "module UnifiedBatchBudget\n\n[<EntryPoint>]\nlet main _ =\n"
            + "    Console.writeln \"budget\"\n    0\n"
        let rev = revision (Path.Combine(directory, "project")) source
        let countExecs action =
            let mutable versionCalls = 0
            let mutable batchCalls = 0
            let result =
                Composer.Hosting.ManagedTools.withOwner (fun owner ->
                    let start (request: Composer.Hosting.ToolRequest) =
                        if Path.GetFileName request.Executable = "cvc5" then
                            if request.Arguments = Composer.Hosting.Arguments ["--version"] then
                                Interlocked.Increment(&versionCalls) |> ignore
                            else
                                Interlocked.Increment(&batchCalls) |> ignore
                        owner.Start request
                    action { owner with Start = start })
            result, versionCalls, batchCalls

        // 1. Source discharge (uncached): 1 cvc5 --version + 1 unified cvc5 batch (NOT 3 separate batches)
        let sourceResult, srcVersions, srcBatches =
            countExecs (fun owner -> Core.ProofDispatch.dischargeSourceWithOwner owner rev None)
        let sourceProof = good sourceResult
        Assert.Equal(1, srcVersions)
        Assert.Equal(1, srcBatches)
        Assert.Equal(2, sourceProof.Premises.Length)
        Assert.Equal(6, sourceProof.NonVacuity.Length)
        Assert.NotEmpty sourceProof.Evidence.Outcomes

        // 2. Source discharge (reusing cache, cold miss): 1 cvc5 --version + 1 unified cvc5 batch
        let cachePath = Path.Combine(directory, "proof-cache")
        let reusingResult, reuseVersions, reuseBatches =
            countExecs (fun owner ->
                Core.ProofDispatch.dischargeSourceReusing (Core.ProofReuse.Cache.Open cachePath) (fun _ -> None) owner rev None)
        let _, _ = good reusingResult
        Assert.Equal(1, reuseVersions)
        Assert.Equal(1, reuseBatches)

        // 3. MLIR discharge reusing verified cvc5 SourceProofReceipt: 0 redundant --version + 1 unified cvc5 batch
        let input, _ = Fixtures.witness rev Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> good
        let proof = input.Catalog.Value.Proof.Value
        let mlirResult, mlirVersions, mlirBatches =
            countExecs (fun owner -> Core.ProofDispatch.dischargeMlirWithOwner owner proof None)
        let mlirProof = good mlirResult
        Assert.Equal(0, mlirVersions)
        Assert.Equal(1, mlirBatches)
        Assert.Equal(8, mlirProof.Probes.Length)
        Core.WitnessArtifacts.validateProof proof.Scope { proof with Mlir = Some mlirProof } |> good
    finally Directory.Delete(directory, true)

[<Fact>]
let ``MLIR discharge binds second chunk verdicts tool identity and ordered process diagnostics`` () =
    let directory = root ()
    try
        let lines = [ for i in 1..9 -> sprintf "    Console.writeln \"scope-%d\"" i ]
        let source = String.concat "\n" (["module ManyWitnessScopes"; ""; "[<EntryPoint>]"; "let main _ ="] @ lines @ ["    0"; ""])
        let rev = revision (Path.Combine(directory, "project")) source
        let sourceProof = Core.ProofDispatch.dischargeSource rev None |> good
        let input, _ = Fixtures.witness rev Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> good
        let proof = input.Catalog.Value.Proof.Value
        let boundary = Core.ProofBatch.batchChunkSize
        Assert.Equal(64, boundary)
        Assert.InRange(proof.Obligations.Length, boundary + 1, 2 * boundary)
        let probeCount = proof.Obligations |> List.sumBy (fun ob ->
            match ob.Body with Fidelity.PSG.ObligationBody.MaterializedNulSentinel _ -> 4 | _ -> 0)
        // 9 "scope-%d" literals + "\n" = 10 materialized sentinels * 4 probes each = 40 probes
        Assert.Equal(40, probeCount)
        let expectedCalls = 2
        let expectedDiagnostics = "scope 0\nscope 24\n"
        let run name rejectBoundary changeIdentity =
            let destination = Path.Combine(directory, name)
            Directory.CreateDirectory destination |> ignore
            let mutable calls = 0
            let result =
                Composer.Hosting.ManagedTools.withOwner (fun owner ->
                    let start (request: Composer.Hosting.ToolRequest) =
                        match request.StandardInput with
                        | Some text when text.Contains("(check-sat)") ->
                            let header = "; solver scope "
                            let scopes =
                                text.Split('\n') |> Array.choose (fun line ->
                                    if line.StartsWith(header, StringComparison.Ordinal) then Some (int (line.Substring(header.Length))) else None)
                            let checks = text.Split('\n') |> Array.filter (fun line -> line.Trim() = "(check-sat)")
                            Assert.InRange(checks.Length, 1, boundary)
                            Assert.InRange(scopes.Length, 1, checks.Length)
                            Assert.Contains("(echo ", text)
                            Interlocked.Increment(&calls) |> ignore
                            owner.Start request |> Result.map (fun child ->
                                Composer.Hosting.OwnedTool.create (fun () -> async {
                                    let! outcome = child.Await()
                                    return outcome |> Result.map (fun output ->
                                        let mutable index = 0
                                        let stdout =
                                            output.StandardOutput.Split('\n') |> Array.map (fun line ->
                                                if line.Trim() <> "unsat" then line
                                                else
                                                    let refuse = rejectBoundary && scopes[index] = boundary
                                                    index <- index + 1
                                                    if refuse then "sat" else line) |> String.concat "\n"
                                        Assert.Equal(scopes.Length, index)
                                        { output with StandardOutput = stdout; StandardError = sprintf "scope %d\n" scopes[0] }) }) child.Stop)
                        | _ -> owner.Start request
                    let observed = { owner with Start = start }
                    if changeIdentity then
                        let verify path =
                            use stream = File.OpenRead path
                            let digest = Security.Cryptography.SHA256.HashData stream |> Convert.ToHexString
                            if Volatile.Read(&calls) > 0 then "changed" else digest
                        Core.ProofDispatch.dischargeMlirWithHash verify observed proof (Some destination)
                    else Core.ProofDispatch.dischargeMlirWithOwner observed proof (Some destination))
            Assert.Equal(expectedCalls, calls)
            destination, result
        let accepted, success = run "accepted" false false
        let receipt = good success
        Assert.Equal(expectedDiagnostics, receipt.Evidence.StandardError)
        Assert.Equal(40, receipt.Probes.Length)
        Assert.Equal(expectedDiagnostics, File.ReadAllText(Path.Combine(accepted, "09_mlir_discharge.stderr")))
        Assert.True(File.Exists(Path.Combine(accepted, "09_mlir_discharge.json")))
        let anchors = proof.Obligations |> List.map (fun ob -> sprintf "'%s' (%s)" ob.Id ob.Source) |> String.concat ", "
        let refused name reject changed reason =
            let dest, result = run name reject changed
            match result with
            | Error actual -> Assert.Equal(sprintf "mlir proof stage (%s): %s" anchors reason, actual)
            | Ok _ -> failwith "MLIR proof unexpectedly accepted"
            Assert.False(File.Exists(Path.Combine(dest, "09_mlir_discharge.json")))
        let claim = proof.Obligations[boundary]
        refused "sat" true false (sprintf "Required obligation '%s' (%s) was not discharged: sat" claim.Id claim.Source)
        refused "changed" false true (sprintf "Proof tool changed during execution: %s" (List.last receipt.Evidence.Tools).Executable)
    finally Directory.Delete(directory, true)

/// A cvc5 that records every invocation's arguments before running the real solver.
let private recordingSolver directory =
    let real = Clef.Compiler.Utilities.HostTools.findSolver (Environment.GetEnvironmentVariable "PATH")
    if not (File.Exists real) then failwith "cvc5 is required; run dotnet fsi tools/Dev.fsx -- proof-tools first."
    let real = Path.GetFullPath real
    let bin = Path.Combine(directory, "solver-bin")
    Directory.CreateDirectory bin |> ignore
    let log = Path.Combine(directory, "solver-invocations.log")
    let fixture = Path.Combine(AppContext.BaseDirectory, "native-tool-fixture")
    for file in Directory.GetFiles fixture do File.Copy(file, Path.Combine(bin, Path.GetFileName file))
    let host = Composer.Hosting.HostPlatform.executableName "NativeToolFixture"
    let script = Path.Combine(bin, Composer.Hosting.HostPlatform.executableName "cvc5")
    File.Copy(Path.Combine(fixture, host), script)
    let config =
        Core.JsonEncoding.object [ "solver", Core.JsonEncoding.text real; "log", Core.JsonEncoding.text log ]
        |> Core.JsonEncoding.serialize
    File.WriteAllText(Path.Combine(bin, "solver-recording.json"), config)
    bin, log

/// Proof checks the solver ran (its identity probe, `--version`, is not a check).
let private checks log =
    if File.Exists log then File.ReadAllLines log |> Array.filter (fun line -> line <> "--version") |> Array.length else 0

let private withSolver bin action =
    let path = Environment.GetEnvironmentVariable "PATH"
    Environment.SetEnvironmentVariable("PATH", bin + string Path.PathSeparator + path)
    try action ()
    finally Environment.SetEnvironmentVariable("PATH", path)

let private discharge cachePath revision =
    // A new cache object reads only what is on disk: the same state a new
    // session or a restarted process opens.
    let cache = Core.ProofReuse.Cache.Open cachePath
    Composer.Hosting.ManagedTools.withOwner (fun owner ->
        Core.ProofDispatch.dischargeSourceReusing cache (fun _ -> None) owner revision None)
    |> good

/// The receipt is admitted exactly as a wholly fresh one: Alex witnesses with
/// it and the backend's proof envelope validation accepts it.
let private admitted (revision: Fidelity.PSG.Revision) receipt =
    let witnessed =
        Core.Witnessing.witnessSelective revision Core.Types.Dialects.CPU None (Some receipt) None
        |> Result.mapError _.Reason |> good
    Core.Types.Pipeline.WitnessedInput.validate witnessed.Outcome.Input |> good

let private keys (items: Core.ProofReuse.Item list) = items |> List.map (fun item -> item.Stage, item.Anchor) |> Set.ofList
let private describe (report: Core.ProofReuse.Report) = J.pretty (Core.ProofReuse.reportJson report)
let private scalarOwned (item: Core.ProofReuse.Item) = item.Regions |> List.exists (fun region -> region.StartsWith("callable:", StringComparison.Ordinal))
/// Common-owned checks carry no region: Baker's common fingerprint differs in every check.
let private commonOwned (item: Core.ProofReuse.Item) = item.Regions.IsEmpty && item.Entry = ""

/// Batched solver invocation bounds: all fresh checks across stages run in one
/// unified `(reset)`-isolated batch of chunks of at most `batchChunkSize` queries (<= 8 total).
let private batchChunkSize = Core.ProofBatch.batchChunkSize

let private batchedSpawnBounds (report: Core.ProofReuse.Report) =
    let totalFresh = report.Fresh.Length
    let minSpawns = if totalFresh = 0 then 0 else 1
    let maxSpawns = if totalFresh = 0 then 0 else (totalFresh + batchChunkSize - 1) / batchChunkSize
    let stageDetail =
        report.Fresh
        |> List.groupBy _.Stage
        |> List.map (fun (stage, items) -> sprintf "%s=%d" stage items.Length)
        |> String.concat ", "
    let detail = sprintf "total=%d(%s, <=%d)" totalFresh stageDetail maxSpawns
    minSpawns, maxSpawns, detail

let private assertBatchedSpawns (label: string) (report: Core.ProofReuse.Report) (actualDelta: int) =
    let minSpawns, maxSpawns, detail = batchedSpawnBounds report
    Assert.True(
        actualDelta >= minSpawns && actualDelta <= maxSpawns && actualDelta <= 8,
        sprintf "%s: expected batched solver spawns in [%d..%d] (<= 8; %s), observed %d" label minSpawns maxSpawns detail actualDelta)

/// Where Baker placed this revision's obligations, for failure messages.
let private layout (revision: Fidelity.PSG.Revision) =
    let regions =
        revision.Codata.WitnessSegmentation
        |> Option.map (fun segmentation -> segmentation.Regions |> List.map (fun region -> sprintf "%s (%A, %d members)" region.Identity region.Flavor region.Members.Count))
        |> Option.defaultValue []
    let owners = Core.ProofReuse.supports revision |> Map.toList |> List.map (fun (anchor, support) -> sprintf "%s -> %A" anchor (support.Regions |> List.map fst))
    let sources =
        revision.CurrentClaims |> Map.toList |> List.map (fun (node, info) ->
            sprintf "%s sources %A" info.Id (revision.ObligationSources.TryFind node |> Option.defaultValue [] |> List.concat))
    String.concat "\n" (regions @ owners @ sources)

[<Fact>]
let ``comparison regions with external support always dispatch their obligations fresh`` () =
    let directory = root ()
    let projectDirectory = Path.Combine(directory, "project")
    let cachePath = Path.Combine(directory, "proof-cache")
    let bin, log = recordingSolver directory
    withSolver bin (fun () ->
        let checkedRevision = revision projectDirectory comparisonSource
        let regions = checkedRevision.Codata.WitnessSegmentation.Value.Regions
        let scalar = regions |> List.filter (fun region -> region.Flavor = Fidelity.PSG.WitnessRegionKind.ScalarCallable)
        let hasComparison (region: Fidelity.PSG.WitnessRegion) =
            checkedRevision.Emission.Numeric.Operations.Values
            |> Seq.exists (fun operation -> region.Members.Contains operation.Site)
        let candidates =
            checkedRevision.CurrentClaims
            |> Map.toList
            |> List.choose (fun (node, info) ->
                let constrained = checkedRevision.ObligationSources.TryFind node |> Option.defaultValue [] |> List.concat
                let owners = scalar |> List.filter (fun region -> constrained |> List.forall region.Members.Contains)
                match owners with
                | [ owner ] when not constrained.IsEmpty && hasComparison owner -> Some info.Id
                | _ -> None)
            |> Set.ofList
        Assert.NotEmpty candidates
        let _, first = discharge cachePath checkedRevision
        let before = checks log
        let _, second = discharge cachePath checkedRevision
        for anchor in candidates do
            Assert.Contains(anchor, first.Unsupported)
            Assert.Contains(anchor, second.Unsupported)
            Assert.DoesNotContain(anchor, second.Reused |> List.map _.Anchor)
            Assert.Contains(anchor, second.Fresh |> List.map _.Anchor)
        assertBatchedSpawns "comparison external support" second (checks log - before))

[<Fact>]
let ``unchanged regions reuse verified source verdicts across restarts and a support change dispatches fresh`` () =
    let directory = root ()
    let projectDirectory = Path.Combine(directory, "project")
    let cachePath = Path.Combine(directory, "proof-cache")
    let bin, log = recordingSolver directory
    withSolver bin (fun () ->
        // First run: every check is fresh and stored.
        let first = revision projectDirectory original
        let supports = Core.ProofReuse.supports first
        Assert.True(supports |> Map.exists (fun _ support -> support.Regions |> List.exists (fun (region, _) -> region = "callable:ProofReuseFixture:changeable"))
                    && supports |> Map.exists (fun _ support -> support.Regions |> List.exists (fun (region, _) -> region = "callable:ProofReuseFixture:stable")),
                    "Expected obligations owned by both scalar callable regions:\n" + layout first)
        let before1 = checks log
        let receipt1, report1 = discharge cachePath first
        Assert.True(report1.DischargeSplit, describe report1)
        Assert.Empty report1.Reused
        Assert.Empty report1.Rejected
        Assert.Equal<Set<string>>(report1.Fresh |> List.filter commonOwned |> List.map _.Anchor |> Set.ofList, Set.ofList report1.Unsupported)
        assertBatchedSpawns "first run" report1 (checks log - before1)
        admitted first receipt1

        // A new cache object over the same directory (a new session, or a
        // restarted process). Unchanged scalar regions reuse every verdict;
        // common-owned verdicts run fresh, because Baker's common fingerprint
        // is never the same in another check.
        let again = revision projectDirectory original
        let before = checks log
        let receipt2, report2 = discharge cachePath again
        Assert.Empty report2.Rejected
        Assert.NotEmpty report2.Reused
        Assert.All(report2.Reused, fun item -> Assert.True(scalarOwned item, describe report2))
        Assert.All(report2.Fresh, fun item -> Assert.True(commonOwned item, describe report2))
        Assert.Equal<Set<string * string>>(keys (report1.Fresh |> List.filter scalarOwned), keys report2.Reused)
        assertBatchedSpawns "cached replay" report2 (checks log - before)
        // Every reused verdict is the verdict the first session established.
        let outcomes (receipt: Core.Types.WitnessArtifacts.SourceProofReceipt) =
            receipt.Evidence.Outcomes |> List.map (fun outcome -> outcome.Anchor, outcome) |> Map.ofList
        let first1, second2 = outcomes receipt1, outcomes receipt2
        for item in report2.Reused |> List.filter (fun item -> item.Stage = "psg") do
            Assert.True((first1.TryFind item.Anchor).IsSome)
            Assert.Equal(first1.TryFind item.Anchor, second2.TryFind item.Anchor)
        Assert.All(receipt2.Evidence.Outcomes, fun outcome -> Assert.Equal("unsat", outcome.Verdict))
        Assert.NotEqual(receipt1.Evidence.Invocation, receipt2.Evidence.Invocation)
        Assert.All(report2.Reused, fun item -> Assert.Equal(Some receipt1.Evidence.Invocation, item.Invocation))
        admitted again receipt2

        // Edit one callable. Its region's support changes, so its checks run
        // fresh; the other callable's verdicts are still reused.
        let changed = revision projectDirectory edited
        let changedSupports = Core.ProofReuse.supports changed
        let before3 = checks log
        let receipt3, report3 = discharge cachePath changed
        Assert.Empty report3.Rejected
        let regionsOf (items: Core.ProofReuse.Item list) = items |> List.collect _.Regions |> Set.ofList
        Assert.Contains("callable:ProofReuseFixture:stable", regionsOf report3.Reused)
        Assert.DoesNotContain("callable:ProofReuseFixture:changeable", regionsOf report3.Reused)
        Assert.Contains("callable:ProofReuseFixture:changeable", regionsOf report3.Fresh)
        for item in report3.Reused do
            // A reused verdict's owning region and support fingerprint are unchanged.
            Assert.Equal(supports.TryFind item.Anchor, changedSupports.TryFind item.Anchor)
        // The edited region's obligations are identical; only its support
        // changed, and that alone dispatched every one of their checks fresh.
        let moved =
            changedSupports |> Map.filter (fun _ support -> support.Regions |> List.exists (fun (region, _) -> region = "callable:ProofReuseFixture:changeable"))
        Assert.NotEmpty moved
        let obligation (revision: Fidelity.PSG.Revision) anchor = revision.Obligations |> List.tryFind (fun ob -> ob.Id = anchor)
        for KeyValue(anchor, support) in moved do
            Assert.Equal(obligation first anchor, obligation changed anchor)
            Assert.NotEqual(supports.TryFind anchor, Some support)
            Assert.Contains(anchor, report3.Fresh |> List.map _.Anchor)
            Assert.DoesNotContain(anchor, report3.Reused |> List.map _.Anchor)
        assertBatchedSpawns "edited callable" report3 (checks log - before3)
        admitted changed receipt3)

[<Fact>]
let ``line shifts and doc comments preserve canonical proof support digests`` () =
    let directory = root ()
    let projectDirectory = Path.Combine(directory, "project")
    let first = revision projectDirectory original
    let firstSupports = Core.ProofReuse.supports first
    Assert.NotEmpty firstSupports
    let shiftedSource =
        "module ProofReuseFixture\n\n"
        + "/// Shifted header doc comment that moves every callable SourceRange.\n"
        + "\n\n"
        + "/// Additional doc comment above stable.\n"
        + "let stable (a: bool) = if a then 1.25 else 2.5\n\n"
        + "/// Additional doc comment above changeable.\n"
        + "let changeable (a: bool) (b: bool) = if a then 0.5 else 0.75\n\n"
        + "[<EntryPoint>]\nlet main _ =\n"
        + "    let _ = stable true\n"
        + "    let _ = changeable true false\n"
        + "    0\n"
    let shifted = revision projectDirectory shiftedSource
    let shiftedSupports = Core.ProofReuse.supports shifted
    Assert.Equal<Map<string, Core.ProofReuse.Support>>(firstSupports, shiftedSupports)

[<Fact>]
let ``tampered or misfiled proof cache entries are refused, set aside and dispatched fresh`` () =
    let directory = root ()
    let projectDirectory = Path.Combine(directory, "project")
    let cachePath = Path.Combine(directory, "proof-cache")
    let bin, log = recordingSolver directory
    withSolver bin (fun () ->
        let _, seeded = discharge cachePath (revision projectDirectory original)
        let entries = Path.Combine(cachePath, "entries")
        let entryOf (item: Core.ProofReuse.Item) = Path.Combine(entries, item.Entry + ".json")
        let reusable = seeded.Fresh |> List.filter scalarOwned
        let discharges = reusable |> List.filter (fun item -> item.Stage = "psg")
        Assert.True(discharges.Length >= 2, describe seeded)
        let forged = discharges[0]
        let misfiled = discharges[1]
        let donor = reusable |> List.find (fun item -> item.Entry <> forged.Entry && item.Entry <> misfiled.Entry)
        // 1. A validly sealed entry copied under another key's name.
        File.Copy(entryOf donor, entryOf misfiled, true)
        // 2. A verdict edited in place: "unsat" becomes "sat" without the seal.
        let text = File.ReadAllText(entryOf forged)
        Assert.Contains("\"unsat\\n\"", text)
        File.WriteAllText(entryOf forged, text.Replace("\"unsat\\n\"", "\"sat\\n\""))
        let revised = revision projectDirectory original
        let before = checks log

        let receipt, report = discharge cachePath revised
        let refused = report.Rejected |> Map.ofList
        Assert.Equal(Some "entry seal does not match its content", refused.TryFind forged.Entry)
        Assert.Equal(Some "entry is stored under another key", refused.TryFind misfiled.Entry)
        Assert.Equal(2, report.Rejected.Length)
        // Both verdicts ran fresh and were re-established; nothing forged survived.
        Assert.Contains(("psg", forged.Anchor), keys report.Fresh)
        Assert.Contains(("psg", misfiled.Anchor), keys report.Fresh)
        assertBatchedSpawns "tampered cache recovery" report (checks log - before)
        Assert.All(receipt.Evidence.Outcomes, fun outcome -> Assert.Equal("unsat", outcome.Verdict))
        Assert.Equal(2, Directory.GetFiles(Path.Combine(cachePath, "rejected")).Length)

        // The re-established entries are reused by the next session.
        let _, healed = discharge cachePath (revision projectDirectory original)
        Assert.Empty healed.Rejected
        Assert.Equal<Set<string * string>>(keys reusable, keys healed.Reused)

        // A malformed cache key refuses every entry; the proof still runs fresh.
        File.WriteAllBytes(Path.Combine(cachePath, "cache.key"), [| 1uy; 2uy; 3uy |])
        let receipt, keyless = discharge cachePath (revision projectDirectory original)
        Assert.Empty keyless.Reused
        Assert.NotEmpty keyless.Rejected
        Assert.All(receipt.Evidence.Outcomes, fun outcome -> Assert.Equal("unsat", outcome.Verdict)))

/// A project session persists the cache in its differential directory; a new
/// session over that directory reuses it and still builds and runs natively.
[<Fact>]
let ``a new project session over the same directory reuses every unchanged source verdict`` () =
    let directory = root ()
    let projectPath = project (Path.Combine(directory, "project")) original
    let options =
        { ProjectPath = projectPath; OutputPath = None; ArtifactsDirectory = None
          TargetTriple = None; NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
          KeepIntermediates = false; PruneIntermediates = false; EmitMLIROnly = false; EmitLLVMOnly = false
          Verbose = false; ShowTiming = false; TreatWarningsAsErrors = false; Deploy = false }
    let sessionDirectory = Path.Combine(directory, "session")
    let build () =
        use session = new ProjectSession(options, sessionDirectory)
        session.BuildAsync(CancellationToken.None) |> await |> good |> ignore
        let run = session.RunCurrentAsync([], CancellationToken.None) |> await |> good
        Assert.Equal(0, run.ExitCode)
        session.ProofReuse |> Option.defaultWith (fun () -> failwith "The session reported no source proof run")
    let first = build ()
    Assert.Empty first.Reused
    Assert.NotEmpty first.Fresh
    let second = build ()
    Assert.Empty second.Rejected
    Assert.NotEmpty second.Reused
    Assert.Equal<Set<string * string>>(keys (first.Fresh |> List.filter scalarOwned), keys second.Reused)
    Assert.All(second.Fresh, fun item -> Assert.True(commonOwned item, describe second))
    let reports = Directory.GetFiles(Path.Combine(sessionDirectory, "checks"), "proof-reuse.json", SearchOption.AllDirectories)
    Assert.Equal(2, reports.Length)

/// Batched solver stdout framing: positive control, exact-reason negative
/// control for shifted output preserving total verdict count, and
/// fault-injection controls for reserved sentinel spoofing and trailing lines.
[<Fact>]
let ``framed batch verdict parser enforces strict per-query boundaries and rejects shifted output`` () =
    let validOutput =
        String.concat "\n" [
            "\"__fidelity_batch_begin_0__\""; "unsat"; "\"__fidelity_batch_end_0__\""
            "\"__fidelity_batch_begin_1__\""; "sat"; "\"__fidelity_batch_end_1__\""
        ]
    let parse = Core.ProofBatch.parseFramedChunkVerdicts "__fidelity_batch_" 2
    match parse validOutput with
    | Ok verdicts -> Assert.Equal<string[]>([| "unsat"; "sat" |], verdicts)
    | Error err -> failwithf "Expected valid framed output to parse, got error: %s" err

    // Exact-reason negative control: query 0 prints nothing while query 1 prints
    // two lines (total non-marker lines still equals 2, which positional pairing
    // would misattribute across queries).
    let shiftedOutput =
        String.concat "\n" [
            "\"__fidelity_batch_begin_0__\""; "\"__fidelity_batch_end_0__\""
            "\"__fidelity_batch_begin_1__\""; "sat"; "unsat"; "\"__fidelity_batch_end_1__\""
        ]
    match parse shiftedOutput with
    | Ok verdicts -> failwithf "Expected shifted framed output to be refused, got %A" verdicts
    | Error err -> Assert.Contains("query 0: expected a single verdict line before end marker", err)

    // Fault-injection negative control: extra trailing output after valid frames.
    match parse (validOutput + "\nunsat") with
    | Ok verdicts -> failwithf "Expected trailing output to be refused, got %A" verdicts
    | Error err -> Assert.Contains("trailing output", err)

    // Failing chunk isolation: attributes a reproducing per-item failure without
    // ever masking a non-reproducing batch failure as Ok.
    let attributed =
        Core.ProofBatch.isolateFailedChunk
            (fun q -> if q = "bad" then Error "syntax error in bad" else Ok ("unsat\n", ""))
            "batch exited 1"
            [| "good"; "bad" |]
        |> good
    Assert.Equal(Ok ("unsat\n", ""), attributed[0])
    Assert.Equal(Error "syntax error in bad", attributed[1])

    let unmasked =
        Core.ProofBatch.isolateFailedChunk
            (fun _ -> Ok ("unsat\n", ""))
            "batch process failed"
            [| "q0"; "q1" |]
    match unmasked with
    | Ok v -> failwithf "Expected non-reproducing batch failure to refuse the invocation, got %A" v
    | Error err -> Assert.Contains("batch process failed", err)

[<Theory>]
[<InlineData("sat\ngarbage", "expected end marker")>]
[<InlineData("sat\nunsat\n\"__fidelity_batch_end_0__\"", "expected end marker")>]
[<InlineData("\"__fidelity_batch_begin_1__\"\n\"__fidelity_batch_end_0__\"", "reserved framing sentinel appeared in verdict position")>]
let ``malformed final frame explains its exact refusal`` (body: string, expected: string) =
    let output = "\"__fidelity_batch_begin_0__\"\n" + body
    match Core.ProofBatch.parseFramedChunkVerdicts "__fidelity_batch_" 1 output with
    | Ok _ -> failwith "Expected malformed frame to be refused"
    | Error reason -> Assert.Contains("query 0: " + expected, reason)

[<Fact>]
let ``cancellation during isolation stops before the next query`` () =
    let started = ResizeArray<string>()
    let run query =
        started.Add query
        if query = "cancel" then Error Composer.Hosting.Tool.JoinedCancellation else Error "malformed response"
    let isolated = Core.ProofBatch.isolateFailedChunk run "aggregate framing failed" [| "bad"; "cancel"; "unstarted" |]
    match isolated with
    | Error reason -> Assert.Equal(Composer.Hosting.Tool.JoinedCancellation, reason)
    | Ok _ -> failwith "Expected cancellation to refuse the invocation"
    Assert.Equal<string list>(["bad"; "cancel"], List.ofSeq started)

[<Fact>]
let ``each chunk chooses a delimiter absent from every input including boundary comments`` () =
    let input index =
        let comment =
            if index = batchChunkSize - 1 || index = batchChunkSize then "; __fidelity_batch_ __fidelity_batch1_\n"
            else ""
        comment + "(set-logic QF_LIA)\n(check-sat)"
    let chunks = Array.init (batchChunkSize + 2) input |> Array.chunkBySize batchChunkSize
    for chunk in chunks do
        let prefix, framed = Core.ProofBatch.frameBatchQueries chunk
        Assert.False(String.IsNullOrEmpty prefix)
        Assert.All(chunk, fun query -> Assert.DoesNotContain(prefix, query))
        Assert.Contains(sprintf "(echo \"%sbegin_0__\")" prefix, framed)
        Assert.Contains(sprintf "(echo \"%send_%d__\")" prefix (chunk.Length - 1), framed)

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``refused source discharge publishes no reusable verdicts`` (changedSolver: bool) =
    let directory = root ()
    let cachePath = Path.Combine(directory, "proof-cache")
    let artifacts = Directory.CreateDirectory(Path.Combine(directory, "evidence")).FullName
    let bin, log = recordingSolver directory
    withSolver bin (fun () ->
        let checkedRevision = revision (Path.Combine(directory, "project")) original
        // The fixture's ordinary conditional obligations are common-owned. Inject a
        // valid projection at a real, locally supported claim to exercise a cacheable
        // premise and clause through the same dispatcher and real solver.
        let anchor = Core.ProofReuse.supports checkedRevision |> Map.toSeq |> Seq.head |> fst
        let nodes = checkedRevision.CurrentClaims |> Map.toArray |> Array.map fst
        let projection =
            Fidelity.PSG.SnapshotBorrowProof.ofBounds nodes[0] nodes[1] nodes[2] nodes[3] 0I 1I 1I 2I |> good
        let overrideProjection (obligation: Fidelity.PSG.ObligationInfo) =
            if obligation.Id = anchor then Some projection else None
        let accepted = Composer.Hosting.ManagedTools.withOwner (fun owner ->
            Core.ProofDispatch.dischargeSourceWithOwner owner checkedRevision (Some artifacts)) |> good
        Core.ProofDispatch.validateSourceArtifacts accepted (Some artifacts) |> good
        let digest path =
            use stream = File.OpenRead path
            System.Security.Cryptography.SHA256.HashData stream |> Convert.ToHexString
        let published () =
            Directory.GetFiles(artifacts, "06*") |> Array.map (fun path -> Path.GetFileName path, digest path) |> Map.ofArray
        let pieces = Core.ProofReuse.blocks checkedRevision.Obligations checkedRevision.ObligationQuery |> Option.get
        let bad, block = List.zip checkedRevision.Obligations pieces |> List.last
        let baseline = published ()
        let hashProbe () =
            let mutable count = 0
            fun path ->
                count <- count + 1
                if changedSolver && count = 2 then "changed-after-solving" else digest path
        let refused =
            Composer.Hosting.ManagedTools.withOwner (fun owner ->
                let start (request: Composer.Hosting.ToolRequest) =
                    match request.StandardInput with
                    | Some input when not changedSolver && input.Contains(block.Trim(), StringComparison.Ordinal) ->
                        // A real SAT verdict at the final stage after the eligible premise and clause.
                        owner.Start { request with StandardInput = Some (input.Replace(block.Trim(), "(set-logic ALL)\n(check-sat)")) }
                    | _ -> owner.Start request
                Core.ProofDispatch.dischargeSourceReusingWithHash (hashProbe ()) (Core.ProofReuse.Cache.Open cachePath)
                    overrideProjection { owner with Start = start } checkedRevision (Some artifacts))
        match refused with
        | Ok _ -> failwith "Expected proof discharge to refuse the failed invocation"
        | Error reason ->
            if changedSolver then Assert.Contains("Proof tool changed during execution", reason)
            else
                Assert.Contains(sprintf "Required obligation '%s'" bad.Id, reason)
                Assert.Contains("was not discharged: sat", reason)
            let diagnostic = Assert.Single(Directory.GetFiles(artifacts, "psg-refusal-*.txt"))
            Assert.Contains(reason, File.ReadAllText diagnostic)
        Assert.Equal<Map<string,string>>(baseline, published ())
        if changedSolver then
            let uncached = Composer.Hosting.ManagedTools.withOwner (fun owner ->
                Core.ProofDispatch.dischargeSourceWithProjectionAndHash (hashProbe ()) overrideProjection owner checkedRevision (Some artifacts))
            match uncached with
            | Ok _ -> failwith "Expected uncached dispatch to refuse the changed solver"
            | Error reason -> Assert.Contains("Proof tool changed during execution", reason)
            Assert.Equal<Map<string,string>>(baseline, published ())
            // Verified results still cannot enter the cache if publishing the receipt fails.
            let blocked = Directory.CreateDirectory(Path.Combine(directory, "blocked-output")).FullName
            Directory.CreateDirectory(Path.Combine(blocked, "06b_obligations.smt2")) |> ignore
            let failedPublication = Composer.Hosting.ManagedTools.withOwner (fun owner ->
                Core.ProofDispatch.dischargeSourceReusing (Core.ProofReuse.Cache.Open cachePath)
                    overrideProjection owner checkedRevision (Some blocked))
            match failedPublication with
            | Ok _ -> failwith "Expected the obstructed receipt output to refuse publication"
            | Error reason -> Assert.Contains("06b_obligations.smt2", reason)
            Assert.False(File.Exists(Path.Combine(blocked, "06c_psg_discharge.json")))
        let entries () = Directory.GetFiles(Path.Combine(cachePath, "entries"), "*.json")
        Assert.Empty(entries ())
        let before = checks log
        let _, retry =
            Composer.Hosting.ManagedTools.withOwner (fun owner ->
                Core.ProofDispatch.dischargeSourceReusing (Core.ProofReuse.Cache.Open cachePath)
                    overrideProjection owner checkedRevision None) |> good
        Assert.Empty retry.Reused
        for stage in [ "psg-premises"; "psg-nonvacuity"; "psg" ] do
            Assert.Contains(retry.Fresh, fun item -> item.Stage = stage && item.Anchor = anchor && item.Entry <> "")
        Assert.NotEmpty(entries ())
        assertBatchedSpawns "retry after refusal" retry (checks log - before))

[<Fact>]
let ``source dispatch refuses a contradictory premise and accepts independently passing neighbors after an aggregate deadline`` () =
    let directory = root ()
    let revision = revision (Path.Combine(directory, "project")) original
    let anchor = Core.ProofReuse.supports revision |> Map.toSeq |> Seq.head |> fst
    let nodes = revision.CurrentClaims |> Map.toArray |> Array.map fst
    let projection = Fidelity.PSG.SnapshotBorrowProof.ofBounds nodes[0] nodes[1] nodes[2] nodes[3] 0I 1I 1I 2I |> good
    let impossible =
        Fidelity.PSG.ResourceProof.Expr.LessOrEqual(Fidelity.PSG.ResourceProof.Expr.Integer 1I, Fidelity.PSG.ResourceProof.Expr.Integer 0I)
    let overrideProjection (ob: Fidelity.PSG.ObligationInfo) =
        if ob.Id = anchor then Some { projection with Premises = Fidelity.PSG.ResourceProof.Expr.And [projection.Premises; impossible] }
        else None
    let cachePath = Path.Combine(directory, "proof-cache")
    let discharge overrideProjection owner =
        Core.ProofDispatch.dischargeSourceReusing (Core.ProofReuse.Cache.Open cachePath) overrideProjection owner revision None
    match Composer.Hosting.ManagedTools.withOwner (discharge overrideProjection) with
    | Ok _ -> failwith "Expected contradictory premises to refuse the source proof"
    | Error reason ->
        Assert.Contains("psg-premises proof stage", reason)
        Assert.Contains(sprintf "premises for '%s'" anchor, reason)
        Assert.Contains("are vacuous (unsatisfiable)", reason)
    Assert.Empty(Directory.GetFiles(Path.Combine(cachePath, "entries"), "*.json"))
    let blocks = Core.ProofReuse.blocks revision.Obligations revision.ObligationQuery |> Option.get
    let first, last = blocks[0].Trim(), blocks[min (batchChunkSize - 1) (blocks.Length - 1)].Trim()
    Assert.NotEqual<string>(first, last)
    let mutable deadlines = 0
    let receipt, _ =
        Composer.Hosting.ManagedTools.withOwner (fun owner ->
            let start (request: Composer.Hosting.ToolRequest) =
                match request.StandardInput with
                | Some input when input.Contains(first, StringComparison.Ordinal) && input.Contains(last, StringComparison.Ordinal) ->
                    Interlocked.Increment(&deadlines) |> ignore
                    Ok (Composer.Hosting.OwnedTool.create (fun () -> async { return Error Composer.Hosting.Tool.JoinedDeadline }) (fun () -> async { return Ok () }))
                | _ -> owner.Start request
            discharge (fun _ -> None) { owner with Start = start }) |> good
    Assert.Equal(1, deadlines)
    Assert.Equal<string list>(revision.Obligations |> List.map _.Id, receipt.Evidence.Outcomes |> List.map _.Anchor)
    admitted revision receipt

[<Theory>]
[<InlineData("deadline")>]
[<InlineData("two")>]
[<InlineData("zero")>]
[<InlineData("cancel")>]
let ``split discharge attributes item faults and refuses cancellation for the invocation`` fault =
    let directory = root ()
    let checkedRevision = revision (Path.Combine(directory, "project")) original
    let pieces = Core.ProofReuse.blocks checkedRevision.Obligations checkedRevision.ObligationQuery |> Option.get
    let bad, block = List.zip checkedRevision.Obligations pieces |> List.last
    let cachePath = Path.Combine(directory, "cache")
    let mutable cancellations = 0
    let result =
        Composer.Hosting.ManagedTools.withOwner (fun owner ->
            let refused reason =
                Ok (Composer.Hosting.OwnedTool.create (fun () -> async { return Error reason }) (fun () -> async { return Ok () }))
            let start (request: Composer.Hosting.ToolRequest) =
                match request.StandardInput with
                | Some input when fault = "cancel" && input.Contains("(check-sat)", StringComparison.Ordinal) ->
                    Interlocked.Increment(&cancellations) |> ignore
                    refused Composer.Hosting.Tool.JoinedCancellation
                | Some input when fault = "two" && input.Contains(block.Trim(), StringComparison.Ordinal) ->
                    owner.Start { request with StandardInput = Some (input.Replace(block.Trim(), block.Trim() + "\n(echo \"extra-output\")")) }
                | Some input when fault = "zero" && input.Contains(block.Trim(), StringComparison.Ordinal) ->
                    owner.Start { request with StandardInput = Some (input.Replace(block.Trim(), "; deliberately emit no verdict")) }
                | Some input when input.Contains(block.Trim(), StringComparison.Ordinal) ->
                    refused Composer.Hosting.Tool.JoinedDeadline
                | _ -> owner.Start request
            Core.ProofDispatch.dischargeSourceReusing (Core.ProofReuse.Cache.Open cachePath) (fun _ -> None)
                { owner with Start = start } checkedRevision None)
    match result with
    | Ok _ -> failwith "Expected the injected failure to refuse source discharge"
    | Error reason when fault = "cancel" ->
        Assert.Equal(Composer.Hosting.Tool.JoinedCancellation, reason)
        Assert.Equal(1, cancellations)
        Assert.Empty(Directory.GetFiles(Path.Combine(cachePath, "entries"), "*.json"))
    | Error reason ->
        Assert.Contains(sprintf "Obligation '%s'" bad.Id, reason)
        let expected = match fault with "two" -> "expected end marker" | "zero" -> "expected a single verdict line" | _ -> Composer.Hosting.Tool.JoinedDeadline
        Assert.Contains(expected, reason)

let private actualCvc5 owner solver (input: string) =
    let request = { Composer.Hosting.ToolRequest.create solver [ "--lang=smt2"; "--tlimit-per=25000" ] with StandardInput = Some input; TimeoutMilliseconds = Some 30000 }
    Composer.Hosting.Tool.runSynchronously owner request
    |> Result.bind (fun output ->
        if output.ExitCode <> 0 then Error (sprintf "cvc5 exited %d: %s%s" output.ExitCode output.StandardError output.StandardOutput)
        else Ok (output.StandardOutput, output.StandardError))

[<Fact>]
let ``literal sentinel refutation distinguishes a changed address while the observed byte stays zero`` () =
    let requests =
        [3, 11; 5, 11; 3, 13]
        |> List.map (fun (entry, offset) ->
            let claim: Clef.Compiler.PSGSaturation.SemanticGraph.Types.ObligationInfo =
                { Id = "sentinel_checked_address"; Kind = "terminator-sentinel"; Logic = "QF_BV"
                  Statement = "The nominated byte is the observed terminator."; Source = "fixture"; Refs = []
                  Body = Clef.Compiler.PSGSaturation.SemanticGraph.Types.ObligationBody.MaterializedNulSentinel(entry, offset, 3, 11, 0uy) }
            Clef.Compiler.Nanopass.ObligationDischarge.smtLib [claim])
    let solver = Clef.Compiler.Utilities.HostTools.findSolver (Environment.GetEnvironmentVariable "PATH")
    Composer.Hosting.ManagedTools.withOwner (fun owner ->
        let verdicts = Core.ProofBatch.runBatchQueries (actualCvc5 owner solver) requests |> good |> List.map good
        Assert.Equal<string list>(["unsat"; "sat"; "sat"], verdicts |> List.map (fst >> _.Trim()))
        Ok ()) |> good

[<Theory>]
[<InlineData(2)>]
[<InlineData(64)>]
let ``duplicate query solves once and expands back to its original position`` distinct =
    let solver = Clef.Compiler.Utilities.HostTools.findSolver (Environment.GetEnvironmentVariable "PATH")
    let query i = sprintf "(set-logic QF_LIA)\n(assert (= %d 0))\n(check-sat)" i
    let first = query 0
    let queries = List.init distinct query @ [first]
    let mutable solvedFirst = 0
    Composer.Hosting.ManagedTools.withOwner (fun owner ->
        let solve (input: string) =
            Interlocked.Add(&solvedFirst, input.Split([|first|], StringSplitOptions.None).Length - 1) |> ignore
            actualCvc5 owner solver input
        let verdicts = Core.ProofBatch.runBatchQueries solve queries |> good
        Assert.Equal(1, solvedFirst)
        let expected = Ok ("sat\n", "") :: List.replicate (distinct - 1) (Ok ("unsat\n", "")) @ [Ok ("sat\n", "")]
        Assert.Equal<Result<string * string, string> list>(expected, verdicts)
        Ok ()) |> good

/// Real cvc5 batch execution. Positive control: `batchChunkSize + 2` distinct
/// queries run as two framed chunks in parallel; each query redeclares `x`, even
/// queries are unsat and odd queries sat, so a missing `(reset)` between adjacent
/// queries surfaces as a redeclaration error or a leaked unsat verdict. The runner
/// reports each chunk's query count in the stderr slot. Exact-reason negative
/// control: the executable hash matches before the batch and differs after it.
[<Fact>]
let ``real cvc5 batch isolates multi-chunk queries with reset and refuses a mid-batch executable change`` () =
    let solver = Clef.Compiler.Utilities.HostTools.findSolver (Environment.GetEnvironmentVariable "PATH")
    if not (File.Exists solver) then failwith "cvc5 is required; run dotnet fsi tools/Dev.fsx -- proof-tools first."
    let count = batchChunkSize + 2
    let queries =
        [ for i in 0 .. count - 1 ->
            if i % 2 = 0 then sprintf "(set-logic QF_LIA)\n(declare-const x Int)\n(assert (= x %d))\n(assert (= x %d))\n(check-sat)" i (i + 1)
            else sprintf "(set-logic QF_LIA)\n(declare-const x Int)\n(assert (= x %d))\n(check-sat)" i ]
    let marker = Path.Combine(root (), "executable-replaced")
    Composer.Hosting.ManagedTools.withOwner (fun owner ->
        let solveActual = actualCvc5 owner solver
        let solve input =
            solveActual input
            |> Result.map (fun (stdout, _) -> stdout, string (input.Split([| "(check-sat)" |], StringSplitOptions.None).Length - 1))
        let positive = Core.ProofBatch.runBatchIdentified (fun _ -> "expected") solve solver "expected" queries |> good
        Assert.Equal(count, positive.Length)
        positive |> List.iteri (fun i result ->
            let verdict = if i % 2 = 0 then "unsat\n" else "sat\n"
            let chunk = if i < batchChunkSize then string batchChunkSize else "2"
            Assert.Equal(Ok (verdict, chunk), result))
        let pair = List.take 2 queries
        let standalone = pair |> List.collect (fun query -> Core.ProofBatch.runBatchQueries solveActual [query] |> good)
        let commented = [pair[0]; "; __fidelity_batch_begin_0__ and __fidelity_batch1_\n" + pair[1]]
        Assert.Equal<Result<string * string, string> list>(standalone, Core.ProofBatch.runBatchQueries solveActual commented |> good)
        let withDeadline (input: string) =
            if input.Contains("__fidelity_batch_begin_1__", StringComparison.Ordinal) then Error Composer.Hosting.Tool.JoinedDeadline
            else solveActual input
        Assert.Equal<Result<string * string, string> list>(standalone, Core.ProofBatch.runBatchQueries withDeadline pair |> good)
        let slowSecond input =
            if (input: string).Contains(pair[1], StringComparison.Ordinal) then Error Composer.Hosting.Tool.JoinedDeadline
            else withDeadline input
        Assert.Equal<Result<string * string, string> list>(
            [ standalone[0]; Error Composer.Hosting.Tool.JoinedDeadline ], Core.ProofBatch.runBatchQueries slowSecond pair |> good)
        let refuseMalformed (input: string) =
            if input.Contains("__fidelity_batch_begin_1__", StringComparison.Ordinal) then Ok ("sat\n", "")
            else solveActual input
        match Core.ProofBatch.runBatchQueries refuseMalformed pair with
        | Error reason ->
            Assert.Contains("expected begin marker", reason)
            Assert.Contains("did not reproduce a single-item failure", reason)
        | Ok _ -> failwith "Untrustworthy batch framing must refuse the invocation"
        let calls = ResizeArray<string>()
        let cancel input = calls.Add input; Error Composer.Hosting.Tool.JoinedCancellation
        match Core.ProofBatch.runBatchQueries cancel pair with
        | Error reason -> Assert.Equal(Composer.Hosting.Tool.JoinedCancellation, reason)
        | Ok _ -> failwith "Cancellation must refuse the invocation"
        Assert.Single(calls) |> ignore
        // The runner creates the marker, so the post-batch hash differs from the pre-batch hash.
        let tampered =
            Core.ProofBatch.runBatchIdentified
                (fun _ -> if File.Exists marker then "mutated" else "expected")
                (fun input -> File.WriteAllText(marker, ""); solve input)
                solver "expected" (List.take 2 queries)
        Assert.True(File.Exists marker)
        match tampered with
        | Ok results -> failwithf "Expected a mid-batch executable change to fail closed, got %A" results
        | Error reason -> Assert.Contains("Proof tool changed during execution", reason)
        Ok ())
    |> good
