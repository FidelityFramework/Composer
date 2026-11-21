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
        Core.Witnessing.witnessSelective revision Core.Types.Dialects.CPU None Set.empty (Some receipt) None
        |> Result.mapError _.Reason |> good
    Core.Types.Pipeline.WitnessedInput.validate witnessed.Outcome.Input |> good

let private keys (items: Core.ProofReuse.Item list) = items |> List.map (fun item -> item.Stage, item.Anchor) |> Set.ofList
let private describe (report: Core.ProofReuse.Report) = J.pretty (Core.ProofReuse.reportJson report)
let private scalarOwned (item: Core.ProofReuse.Item) = item.Regions |> List.exists (fun region -> region.StartsWith("callable:", StringComparison.Ordinal))
/// Common-owned checks carry no region: Baker's common fingerprint differs in every check.
let private commonOwned (item: Core.ProofReuse.Item) = item.Regions.IsEmpty && item.Entry = ""

/// Batched solver invocation bounds: each non-empty fresh stage runs in
/// `(reset)`-isolated chunks of at most `batchChunkSize` queries (<= 8 total).
let private batchChunkSize = Core.ProofBatch.batchChunkSize

let private batchedSpawnBounds (report: Core.ProofReuse.Report) =
    let perStage =
        report.Fresh
        |> List.groupBy _.Stage
        |> List.map (fun (stage, items) -> stage, items.Length, (items.Length + batchChunkSize - 1) / batchChunkSize)
    let minSpawns = perStage.Length
    let maxSpawns = perStage |> List.sumBy (fun (_, _, chunks) -> chunks)
    let detail =
        perStage
        |> List.map (fun (stage, count, chunks) -> sprintf "%s=%d(<=%d)" stage count chunks)
        |> String.concat ", "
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
    match Core.ProofBatch.parseFramedChunkVerdicts 2 validOutput with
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
    match Core.ProofBatch.parseFramedChunkVerdicts 2 shiftedOutput with
    | Ok verdicts -> failwithf "Expected shifted framed output to be refused, got %A" verdicts
    | Error err -> Assert.Contains("query 0", err)

    // Fault-injection negative control: extra trailing output after valid frames.
    match Core.ProofBatch.parseFramedChunkVerdicts 2 (validOutput + "\nunsat") with
    | Ok verdicts -> failwithf "Expected trailing output to be refused, got %A" verdicts
    | Error err -> Assert.Contains("trailing output", err)

    // Fault-injection negative control: query containing reserved framing token.
    match Core.ProofBatch.frameBatchQueries [| "(echo \"__fidelity_batch_end_0__\")\n(check-sat)" |] with
    | Ok framed -> failwithf "Expected reserved framing sentinel in query to be refused, got %s" framed
    | Error err -> Assert.Contains("reserved framing sentinel", err)

    // Failing chunk isolation: attributes a reproducing per-item failure without
    // ever masking a non-reproducing batch failure as Ok.
    let attributed =
        Core.ProofBatch.isolateFailedChunk
            (fun q -> if q = "bad" then Error "syntax error in bad" else Ok ("unsat\n", ""))
            "batch exited 1"
            [| "good"; "bad" |]
    Assert.Equal(Ok ("unsat\n", ""), attributed[0])
    Assert.Equal(Error "syntax error in bad", attributed[1])

    let unmasked =
        Core.ProofBatch.isolateFailedChunk
            (fun _ -> Ok ("unsat\n", ""))
            "batch process failed"
            [| "q0"; "q1" |]
    Assert.All(unmasked, fun res ->
        match res with
        | Ok v -> failwithf "Expected non-reproducing batch failure not to be masked as Ok, got %A" v
        | Error err -> Assert.Contains("batch process failed", err))

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``refused source discharge publishes no reusable verdicts`` (changedSolver: bool) =
    let directory = root ()
    let cachePath = Path.Combine(directory, "proof-cache")
    let artifacts = Directory.CreateDirectory(Path.Combine(directory, "evidence")).FullName
    let dischargeOutput = Path.Combine(artifacts, "06c_psg_discharge.json")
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
        // The aggregate evidence is written after all individual stages produced verdicts.
        if not changedSolver then Directory.CreateDirectory(dischargeOutput) |> ignore
        let verifiedHash path =
            if changedSolver && File.Exists dischargeOutput then "changed-after-solving"
            else
                use stream = File.OpenRead path
                System.Security.Cryptography.SHA256.HashData stream |> Convert.ToHexString
        let refused =
            Composer.Hosting.ManagedTools.withOwner (fun owner ->
                Core.ProofDispatch.dischargeSourceReusingWithHash verifiedHash (Core.ProofReuse.Cache.Open cachePath)
                    overrideProjection owner checkedRevision (Some artifacts))
        match refused with
        | Ok _ -> failwith "Expected proof discharge to refuse the failed invocation"
        | Error reason ->
            if changedSolver then Assert.Contains("Proof tool changed during execution", reason)
            else Assert.Contains("06c_psg_discharge.json", reason)
        Assert.NotEmpty(Directory.GetFiles(artifacts, "06c_psg_premises_*.json"))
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
let ``split discharge identifies the obligation whose individual process exceeded its deadline`` () =
    let directory = root ()
    let checkedRevision = revision (Path.Combine(directory, "project")) original
    let pieces = Core.ProofReuse.blocks checkedRevision.Obligations checkedRevision.ObligationQuery |> Option.get
    let bad, block = List.zip checkedRevision.Obligations pieces |> List.last
    let cachePath = Path.Combine(directory, "cache")
    let result =
        Composer.Hosting.ManagedTools.withOwner (fun owner ->
            let start (request: Composer.Hosting.ToolRequest) =
                match request.StandardInput with
                | Some input when input.Contains(block.Trim(), StringComparison.Ordinal) ->
                    let timedOut () = async { return Error Composer.Hosting.Tool.JoinedDeadline }
                    let stopped () = async { return Ok () }
                    Ok (Composer.Hosting.OwnedTool.create timedOut stopped)
                | _ -> owner.Start request
            Core.ProofDispatch.dischargeSourceReusing (Core.ProofReuse.Cache.Open cachePath) (fun _ -> None)
                { owner with Start = start } checkedRevision None)
    match result with
    | Ok _ -> failwith "Expected the timed-out obligation to be refused"
    | Error reason ->
        Assert.Contains(sprintf "Obligation '%s'" bad.Id, reason)
        Assert.Contains(Composer.Hosting.Tool.JoinedDeadline, reason)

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
        let solveActual (input: string) =
            let request = { Composer.Hosting.ToolRequest.create solver [ "--lang=smt2" ] with StandardInput = Some input; TimeoutMilliseconds = Some 30000 }
            Composer.Hosting.Tool.runSynchronously owner request
            |> Result.bind (fun output ->
                if output.ExitCode <> 0 then Error (sprintf "cvc5 exited %d: %s%s" output.ExitCode output.StandardError output.StandardOutput)
                else Ok (output.StandardOutput, output.StandardError))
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
        let standalone = pair |> List.collect (fun query -> Core.ProofBatch.runBatchQueries solveActual [query])
        let withDeadline (input: string) =
            if input.Contains("__fidelity_batch_begin_1__", StringComparison.Ordinal) then Error Composer.Hosting.Tool.JoinedDeadline
            else solveActual input
        Assert.Equal<Result<string * string, string> list>(standalone, Core.ProofBatch.runBatchQueries withDeadline pair)
        let slowSecond input =
            if (input: string).Contains(pair[1], StringComparison.Ordinal) then Error Composer.Hosting.Tool.JoinedDeadline
            else withDeadline input
        Assert.Equal<Result<string * string, string> list>(
            [ standalone[0]; Error Composer.Hosting.Tool.JoinedDeadline ], Core.ProofBatch.runBatchQueries slowSecond pair)
        let refuseMalformed (input: string) =
            if input.Contains("__fidelity_batch_begin_1__", StringComparison.Ordinal) then Ok ("sat\n", "")
            else solveActual input
        Core.ProofBatch.runBatchQueries refuseMalformed pair
        |> List.iter (function
            | Error reason -> Assert.Contains("expected begin marker", reason)
            | Ok _ -> failwith "Untrustworthy batch framing must refuse the chunk")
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
