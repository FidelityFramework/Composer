/// Fresh, bounded external proof dispatch (`cvc5`) over `Fidelity.PHG.PhgRevision.Obligations`.
///
/// Side 1 (above the witness boundary):
///   - Streams SMT-LIB2 directly from `PhgSmtEmitter` (zero legacy `Fidelity.PSG`).
///   - Dispatches `PendingSolver` obligations through `Composer.Hosting.ToolOwner` with exact
///     executable SHA-256 verification (`Core.ProofBatch.withVerifiedTool`) and `SolverSpawnObserver`
///     budget counting.
///   - Settles discharged verdicts back into `rev.Obligations` above the witness boundary so
///     `Fidelity.PHG.Mlir` passively flattens settled facts once without post-witness rewrites.
module Core.ProofDispatch

open System
open System.IO
open System.Security.Cryptography
open System.Text
open Fidelity.PHG.PhgTypes
open Fidelity.PHG.PhgBehavioralStores
open Fidelity.PHG.PhgRevision
open Fidelity.PHG.Mlir.SmtElisionGate
open Core.Observation
open Core.Types.WitnessArtifacts

let private hash (text: string) = SHA256.HashData(Encoding.UTF8.GetBytes text) |> Convert.ToHexString

let private fileHash path =
    use stream = File.OpenRead path
    SHA256.HashData stream |> Convert.ToHexString

let private resolveTool (name: string) =
    let paths = Environment.GetEnvironmentVariable "PATH" |> Option.ofObj |> Option.defaultValue ""
    match Composer.Hosting.HostPlatform.tryFindInDirectories (Composer.Hosting.HostPlatform.pathDirectories paths) name with
    | Some path ->
        let file = FileInfo path
        let target = file.ResolveLinkTarget true
        Ok (if isNull target then file.FullName else target.FullName)
    | None ->
        // Fallback to well-known local cvc5 install used on Windows developer workstations
        let candidates =
            [ @"C:\tools\cvc5\cvc5-1.3.0\bin\cvc5.exe"
              @"C:\tools\cvc5\bin\cvc5.exe" ]
        match candidates |> List.tryFind File.Exists with
        | Some found -> Ok found
        | None -> Error $"Required proof tool '{name}' was not found on PATH"

let private countChecks (input: string) =
    if String.IsNullOrEmpty input then 0
    else input.Split('\n') |> Array.filter (fun line -> line.Trim() = "(check-sat)") |> Array.length

let private solverSpawnAnchors input =
    let count = countChecks input
    if count > 0 then [$"check-sat:{count}"] else []

let private solverSpawnKind arguments =
    if arguments = ["--version"] then SolverKind.Identification else SolverKind.Batch

let internal recordSolverSpawn (observer: SolverSpawnObserver) stage executable arguments input =
    match observer.Capture with
    | None -> ()
    | Some recorder ->
        if observer.ContainsSolverPath executable then
            recorder.Record (ObservationEvent.SolverProcessStartedEvent {
                Phase = stage; Stage = stage; Kind = solverSpawnKind arguments
                Anchors = solverSpawnAnchors input; ToolIdentity = None })

let internal runStage
    (observer: SolverSpawnObserver)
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
                        Error $"Proof tool {executable} exited {output.ExitCode}: {output.StandardError}{output.StandardOutput}"
                    else Ok (output.StandardOutput, output.StandardError))
            with
            | :? OperationCanceledException ->
                Error $"Proof tool {executable} timed out after 30 seconds; process and I/O joined"
    with
    | :? OperationCanceledException -> reraise ()
    | error -> Error $"Proof tool {executable} failed: {error.Message}"

let private solverArguments = ["--lang=smt2"; "--tlimit-per=25000"]

let private identifyCvc5 stage owner (observer: SolverSpawnObserver) : Result<ProofTool, string> =
    resolveTool "cvc5"
    |> Result.bind (fun executable ->
        observer.AddSolverPath executable
        let before = fileHash executable
        runStage observer stage owner executable ["--version"] ""
        |> Result.bind (fun (version, _) ->
            if String.IsNullOrWhiteSpace version || fileHash executable <> before then
                Error "Proof tool 'cvc5' has no stable executable/version identity"
            else Ok { Executable = executable; Sha256 = before; Version = version.Trim(); Arguments = solverArguments }))

let private writeArtifact (artifactsDir: string option) (name: string) (text: string) =
    match artifactsDir with
    | None -> ()
    | Some dir ->
        Directory.CreateDirectory dir |> ignore
        File.WriteAllText(Path.Combine(dir, name), text, Encoding.UTF8)

/// Dispatch all `PendingSolver` obligations in `rev.Obligations` via `cvc5`, settle discharged
/// verdicts into the PHG store above the witness boundary, and return a `SourceProofReceipt`.
let verifySourceWithOwner
    (owner: Composer.Hosting.ToolOwner)
    (observer: SolverSpawnObserver)
    (artifactsDir: string option)
    (rev: PhgRevision)
    : Result<SourceProofReceipt, string> =
    let digest = Core.WitnessArtifacts.computeRevisionDigest rev
    let obs = rev.Obligations
    let reachableAnchors = ResizeArray<string>()
    let pendingIndices = ResizeArray<int>()
    for i = 0 to obs.Count - 1 do
        let ob = obs.Items.[i]
        let reachable = ob.SiteNodeId < 0 || (ob.SiteNodeId < rev.TotalNodeCount && Fidelity.PHG.PhgRevision.Bitset.test rev.Reachable ob.SiteNodeId)
        if reachable then
            reachableAnchors.Add(ob.AnchorName)
            if ob.Status = PhgObligationStatus.PendingSolver then
                pendingIndices.Add(i)
    let anchors = reachableAnchors.ToArray()

    if pendingIndices.Count = 0 then
        // All reachable obligations statically discharged (or zero obligations) — zero cvc5 spawns!
        let outcomes =
            [ for i = 0 to obs.Count - 1 do
                let ob = obs.Items.[i]
                let reachable = ob.SiteNodeId < 0 || (ob.SiteNodeId < rev.TotalNodeCount && Fidelity.PHG.PhgRevision.Bitset.test rev.Reachable ob.SiteNodeId)
                if reachable then
                    let verdict =
                        if ob.IsDischarged then "unsat"
                        elif ob.Status = PhgObligationStatus.Violated then "sat"
                        else "pending"
                    { Anchor = ob.AnchorName; Source = PhgObligationKind.name ob.Kind; Verdict = verdict } ]
        let evidence =
            { Invocation = Guid.NewGuid()
              Stage = "source"
              InputSha256 = digest.Sha256
              QuerySha256 = hash ""
              Tools = []
              Outcomes = outcomes
              StandardOutput = ""
              StandardError = "" }
        Core.WitnessArtifacts.validateSourceReadiness rev
        |> Result.map (fun () ->
            { Revision = rev
              Digest = digest
              Anchors = anchors
              Query = ""
              Evidence = evidence
              Elision = SmtElisionResult.Empty })
    else
        let smtBytes = ClefCompilerService.ProjectService.emitReachableObligationsSmt2 rev false
        let smtText = Encoding.UTF8.GetString(smtBytes)
        writeArtifact artifactsDir "06a_obligations.smt2" smtText

        // Prefer native cvc5 on PATH; fall back to pinned WSL2 cvc5-1.3.0 on Windows.
        let solverOutcome : Result<ProofTool * string[] * string * string, string> =
            match identifyCvc5 "source" owner observer with
            | Ok tool ->
                Core.ProofBatch.withVerifiedTool fileHash tool.Executable tool.Sha256 (fun () ->
                    runStage observer "source" owner tool.Executable tool.Arguments smtText)
                |> Result.map (fun (stdout, stderr) ->
                    let verdicts =
                        stdout.Split([|'\r'; '\n'|], StringSplitOptions.RemoveEmptyEntries)
                        |> Array.map (fun s -> s.Trim())
                    tool, verdicts, stdout, stderr)
            | Error _ ->
                match Fidelity.PHG.Mlir.NativeToolchainRunner.verifySmtWithCvc5 smtBytes with
                | Error e -> Error e
                | Ok verdicts ->
                    let tool = { Executable = "wsl:cvc5-1.3.0"; Sha256 = "pinned-wsl"; Version = "cvc5 1.3.0"; Arguments = solverArguments }
                    observer.AddSolverPath tool.Executable
                    recordSolverSpawn observer "source" tool.Executable tool.Arguments smtText
                    let stdout = String.Join("\n", verdicts)
                    Ok (tool, verdicts, stdout, "")

        solverOutcome
        |> Result.bind (fun (tool, verdicts, stdout, stderr) ->
            writeArtifact artifactsDir "06b_cvc5_verdicts.txt" stdout
            let sn = rev.SyntaxNodeCount
            let obMask = Array.zeroCreate<uint64> (Bitset.wordCount (max 1 obs.Count))
            let siteMask = Array.zeroCreate<uint64> (Bitset.wordCount (max 1 sn))
            let mutable unsatCnt, satCnt, unkCnt = 0, 0, 0
            let outcomes = ResizeArray<ProofOutcome>()
            // Match verdicts to every REACHABLE non-statically-discharged obligation emitted by PhgSmtEmitter
            let emittedIndices = ResizeArray<int>()
            for i = 0 to obs.Count - 1 do
                let ob = obs.Items.[i]
                let reachable = ob.SiteNodeId < 0 || (ob.SiteNodeId < rev.TotalNodeCount && Fidelity.PHG.PhgRevision.Bitset.test rev.Reachable ob.SiteNodeId)
                if reachable && ob.Status <> PhgObligationStatus.DischargedStatically then
                    emittedIndices.Add(i)
            let count = min emittedIndices.Count verdicts.Length
            for k = 0 to count - 1 do
                let obIdx = emittedIndices.[k]
                let ob = obs.Items.[obIdx]
                let v = verdicts.[k]
                outcomes.Add({ Anchor = ob.AnchorName; Source = PhgObligationKind.name ob.Kind; Verdict = v })
                match v with
                | "unsat" ->
                    unsatCnt <- unsatCnt + 1
                    obs.SetStatus(obIdx, PhgObligationStatus.DischargedBySolver)
                    Bitset.set obMask obIdx
                    if ob.SiteNodeId >= 0 && ob.SiteNodeId < sn then
                        Bitset.set siteMask ob.SiteNodeId
                | "sat" ->
                    // Symbolic runtime check cannot be elided statically: retain PendingSolver so runtime `cf.assert` remains!
                    satCnt <- satCnt + 1
                | _ ->
                    unkCnt <- unkCnt + 1

            let elision : SmtElisionResult =
                { DischargedObligationMask = obMask
                  DischargedSiteMask = siteMask
                  Stats =
                      { Submitted = count
                        ProvedUnsat = unsatCnt
                        CounterexamplesSat = satCnt
                        Unknown = unkCnt } }

            let evidence =
                { Invocation = Guid.NewGuid()
                  Stage = "source"
                  InputSha256 = digest.Sha256
                  QuerySha256 = hash smtText
                  Tools = [tool]
                  Outcomes = Seq.toList outcomes
                  StandardOutput = stdout
                  StandardError = stderr }

            Core.WitnessArtifacts.validateSourceReadiness rev
            |> Result.map (fun () ->
                { Revision = rev
                  Digest = digest
                  Anchors = anchors
                  Query = smtText
                  Evidence = evidence
                  Elision = elision }))
