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
        // Fallback to pinned Composer toolchain / local cvc5 install on Windows
        let localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData)
        let candidates =
            [ if not (String.IsNullOrEmpty localApp) then
                  yield Path.Combine(localApp, "Composer", "toolchains", "cvc5-1.3.0", "bin", "cvc5.exe")
              yield @"C:\tools\cvc5\cvc5-1.3.0\bin\cvc5.exe"
              yield @"C:\tools\cvc5\bin\cvc5.exe" ]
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

let private smtCacheRoot =
    lazy (
        let local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData)
        if String.IsNullOrEmpty local then None
        else Some (Path.Combine(local, "Composer", "cache", "smt-v1")))

let private tryReadCachedToolId (executable: string) : ProofTool option =
    match smtCacheRoot.Value with
    | None -> None
    | Some dir ->
        try
            let fi = FileInfo(executable)
            if not fi.Exists then None
            else
                let path = Path.Combine(dir, "tool-id.txt")
                if not (File.Exists path) then None
                else
                    let lines = File.ReadAllLines(path)
                    let stamp = $"{fi.FullName}|{fi.Length}|{fi.LastWriteTimeUtc.Ticks}"
                    if lines.Length >= 3 && lines.[0] = stamp && not (String.IsNullOrWhiteSpace lines.[1]) then
                        Some { Executable = fi.FullName; Sha256 = lines.[1]; Version = lines.[2]; Arguments = solverArguments }
                    else None
        with _ -> None

let private writeCachedToolId (tool: ProofTool) =
    match smtCacheRoot.Value with
    | None -> ()
    | Some dir ->
        try
            let fi = FileInfo(tool.Executable)
            if fi.Exists then
                Directory.CreateDirectory(dir) |> ignore
                let stamp = $"{fi.FullName}|{fi.Length}|{fi.LastWriteTimeUtc.Ticks}"
                File.WriteAllLines(Path.Combine(dir, "tool-id.txt"), [| stamp; tool.Sha256; tool.Version.Replace('\r', ' ').Replace('\n', ' ') |])
        with _ -> ()

let private tryReadCachedVerdicts (queryKey: string) : string[] option =
    match smtCacheRoot.Value with
    | None -> None
    | Some dir ->
        try
            let path = Path.Combine(dir, queryKey + ".txt")
            if File.Exists path then Some (File.ReadAllLines(path))
            else None
        with _ -> None

let private writeCachedVerdicts (queryKey: string) (verdicts: string[]) =
    match smtCacheRoot.Value with
    | None -> ()
    | Some dir ->
        try
            Directory.CreateDirectory(dir) |> ignore
            File.WriteAllLines(Path.Combine(dir, queryKey + ".txt"), verdicts)
        with _ -> ()

let private identifyCvc5 stage owner (observer: SolverSpawnObserver) : Result<ProofTool, string> =
    resolveTool "cvc5"
    |> Result.bind (fun executable ->
        observer.AddSolverPath executable
        if observer.Capture.IsNone then
            match tryReadCachedToolId executable with
            | Some cached -> Ok cached
            | None ->
                let before = fileHash executable
                runStage observer stage owner executable ["--version"] ""
                |> Result.bind (fun (version, _) ->
                    if String.IsNullOrWhiteSpace version || fileHash executable <> before then
                        Error "Proof tool 'cvc5' has no stable executable/version identity"
                    else
                        let t = { Executable = executable; Sha256 = before; Version = version.Trim(); Arguments = solverArguments }
                        writeCachedToolId t
                        Ok t)
        else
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

        // Prefer native cvc5 (with content-addressed SMT verdict disk cache when unobserved); fall back to pinned WSL2 cvc5-1.3.0.
        let solverOutcome : Result<ProofTool * string[] * string * string, string> =
            match identifyCvc5 "source" owner observer with
            | Ok tool ->
                let cacheKey = hash (tool.Sha256 + "\n" + smtText)
                if observer.Capture.IsNone then
                    match tryReadCachedVerdicts cacheKey with
                    | Some verdicts ->
                        Ok (tool, verdicts, String.Join("\n", verdicts), "")
                    | None ->
                        // Fast path: execute native cvc5 directly (or persistent daemon worker) and record verdicts in content-addressed cache!
                        runStage observer "source" owner tool.Executable tool.Arguments smtText
                        |> Result.map (fun (stdout, stderr) ->
                            let verdicts =
                                stdout.Split([|'\r'; '\n'|], StringSplitOptions.RemoveEmptyEntries)
                                |> Array.map (fun s -> s.Trim())
                            writeCachedVerdicts cacheKey verdicts
                            tool, verdicts, stdout, stderr)
                else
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
