module Alex.Tests.IncrementalBuildTests

open System
open System.IO
open System.Text.Json
open System.Threading
open Xunit
open Core.Types.Pipeline
open Core.IncrementalBuild

let private good result = Result.defaultWith failwith result
let private await task = (task: System.Threading.Tasks.Task<_>).GetAwaiter().GetResult()
let private errors diagnostics =
    diagnostics |> List.filter (fun diagnostic ->
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)

let private context =
    { Timing = Core.Timing.silent(); OutputPath = "owned-by-generation"; IntermediatesDir = None
      TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64; TargetCpu = None
      PlatformOS = Some "linux"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
      DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = false; ExternLibraries = Set.empty
      NativeLink = NativeLinkOptions.Empty; EmbeddedTarget = None; XtensaTarget = None; Deploy = false }

let private source insertion includeFirst second =
    "module IncrementalFixture\n" + insertion +
    (if includeFirst then "let first () = true\n" else "") +
    "let second () = " + second + "\n[<EntryPoint>]\nlet main _ =\n    " +
    (if includeFirst then "if first () then (if second () then 0 else 1) else 2\n"
     else "if second () then 0 else 1\n")

let private request source =
    let checkedSource = MemoryWitnessTests.checkMemoryProgram source "incremental-fixture.clef"
    Assert.Empty(errors checkedSource.Diagnostics)
    let revision = Fixtures.publishWith checkedSource.Graph.Platform.Value checkedSource.Graph
    let proof = Core.ProofDispatch.dischargeSource revision None |> good
    { Revision = revision; SourceProof = proof; Target = Core.Types.Dialects.CPU; Libraries = Set.empty; Context = context }

let private objects accepted =
    use document = JsonDocument.Parse(File.ReadAllText accepted.ObjectManifest)
    document.RootElement.GetProperty("linkedObjects").EnumerateArray()
    |> Seq.map (fun row -> row.GetProperty("Identity").GetString(),
                           (row.GetProperty("ObjectPath").GetString(), row.GetProperty("ObjectSha256").GetString()))
    |> Map.ofSeq

[<Fact>]
let ``changed input at final acceptance withholds an otherwise completed native artifact`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-refused-inputs-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    let ticket = session.Reserve "input-change-during-backend"
    let mutable validations = 0
    let validate () =
        validations <- validations + 1
        if validations = 1 then Ok () else Error "test input receipt changed during backend work"
    match session.BuildValidatedAsync(ticket, request (source "" true "false"), validate, CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("input receipt changed", reason)
    | Ok _ -> failwith "Changed input obtained publication authority"
    Assert.Equal(2, validations)
    Assert.True session.Current.IsNone
    use manifest = JsonDocument.Parse(File.ReadAllText session.ManifestPath)
    Assert.Equal("failed", manifest.RootElement.GetProperty("status").GetString())
    Assert.Empty(Directory.GetFiles(directory, "accepted.json", SearchOption.AllDirectories))

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``retirement releases lease but a held native build cannot publish into its replacement`` failPersistence =
    let directory = Path.Combine(Path.GetTempPath(), "composer-retired-build-" + Guid.NewGuid().ToString("N"))
    let session = new Session(directory)
    let dispose () = (session :> IDisposable).Dispose()
    use entered = new ManualResetEventSlim(false)
    use released = new ManualResetEventSlim(false)
    let input = request (source "" true "false")
    let validate () =
        entered.Set()
        if released.Wait(TimeSpan.FromSeconds 60.) then Ok () else Error "Test did not release held validation"
    let pending = session.BuildValidatedAsync(session.Reserve "held-build", input, validate, CancellationToken.None)
    try
        Assert.True(entered.Wait(TimeSpan.FromSeconds 60.), "Build did not reach the validation barrier")
        if failPersistence then
            File.Delete session.ManifestPath
            Directory.CreateDirectory session.ManifestPath |> ignore
            Assert.ThrowsAny<IOException>(Action dispose) |> ignore
            Directory.Delete session.ManifestPath
        else dispose ()
        Assert.True session.Current.IsNone
        use replacement = new Session(directory)
        replacement.Reserve "replacement-owner" |> ignore
        let replacementStatus = File.ReadAllText replacement.ManifestPath
        released.Set()
        match pending.WaitAsync(TimeSpan.FromSeconds 90.) |> await with
        | Error reason -> Assert.Contains("superseded", reason)
        | Ok _ -> failwith "Retired build became current"
        Assert.True session.Current.IsNone
        Assert.NotEmpty(Directory.GetFiles(directory, "program", SearchOption.AllDirectories))
        Assert.Empty(Directory.GetFiles(directory, "accepted.json", SearchOption.AllDirectories))
        Assert.Equal(replacementStatus, File.ReadAllText replacement.ManifestPath)
    finally
        released.Set()
        try pending.WaitAsync(TimeSpan.FromSeconds 90.) |> await |> ignore with _ -> ()
        try dispose () with _ -> ()

[<Fact>]
let ``execution withdraws corrupted missing and changed-input current artifacts`` () =
    let directory = Path.Combine(Path.GetTempPath(), "composer-refused-run-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    let input = request (source "" true "true")
    let build label = session.BuildAsync(session.Reserve label, input, CancellationToken.None) |> await |> good
    let assertWithdrawn () =
        Assert.True session.Current.IsNone
        use manifest = JsonDocument.Parse(File.ReadAllText session.ManifestPath)
        Assert.Equal("failed", manifest.RootElement.GetProperty("status").GetString())
        Assert.Equal("", manifest.RootElement.GetProperty("artifact").GetString())
    build "changed-input-during-run" |> ignore
    let mutable checks = 0
    let validate _ =
        checks <- checks + 1
        if checks = 1 then Ok () else Error "input changed during execution"
    match session.RunValidatedAsync([], validate, CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("input changed", reason)
    | Ok _ -> failwith "Execution accepted changed inputs"
    Assert.Equal(2, checks)
    assertWithdrawn()
    let corrupted = build "corrupted-elf"
    File.AppendAllText(corrupted.ArtifactPath, "changed executable")
    Assert.True(session.RunCurrentAsync([], CancellationToken.None) |> await |> Result.isError)
    assertWithdrawn()
    let deleted = build "missing-elf"
    File.Delete deleted.ArtifactPath
    Assert.True(session.RunCurrentAsync([], CancellationToken.None) |> await |> Result.isError)
    assertWithdrawn()

[<Fact>]
let ``real source edits retain unaffected witnesses and native objects with fresh proof and current execution`` () =
    let evidence = Environment.GetEnvironmentVariable("COMPOSER_INCREMENTAL_EVIDENCE") |> Option.ofObj
    let directory = Path.Combine(Option.defaultValue (Path.GetTempPath()) evidence, "composer-incremental-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    evidence |> Option.iter (fun root -> File.WriteAllText(Path.Combine(root, "last-session.txt"), directory))
    let firstIdentity, secondIdentity = "callable:IncrementalFixture:first", "callable:IncrementalFixture:second"
    let build version (text: string) exitCode =
        let ticket = session.Reserve version
        Assert.True session.Current.IsNone
        File.WriteAllText(Path.Combine(directory, version + ".clef"), text)
        let result = session.BuildAsync(ticket, request text, CancellationToken.None) |> await |> good
        Assert.Equal(version, session.Current.Value.SourceVersion)
        let executed = session.RunCurrentAsync([], CancellationToken.None) |> await |> good
        Assert.Equal(exitCode, executed.ExitCode)
        Assert.Equal("", executed.StandardOutput)
        Assert.Equal("", executed.StandardError)
        Assert.Equal(result.Generation, executed.Generation)
        File.WriteAllText(Path.Combine(Path.GetDirectoryName result.ArtifactPath, "run.json"), JsonSerializer.Serialize executed)
        result
    let initialSource = source "" true "false"
    let cold = build "cold" initialSource 1
    Assert.Contains(firstIdentity, cold.CompiledObjects)
    Assert.Contains(secondIdentity, cold.CompiledObjects)
    Assert.Empty cold.Witnesses.Retained
    let coldObjects = objects cold
    let unchanged = build "unchanged" initialSource 1
    for identity in [firstIdentity; secondIdentity] do
        Assert.Contains(identity, unchanged.Witnesses.Retained)
        Assert.Equal(0, unchanged.Witnesses.WitnessedNodes[identity])
        Assert.Contains(identity, unchanged.ReusedObjects)
        Assert.Equal(coldObjects[identity], (objects unchanged)[identity])
    let edited = build "body-edit" (source "" true "true") 0
    Assert.Contains(firstIdentity, edited.Witnesses.Retained)
    Assert.Contains(firstIdentity, edited.ReusedObjects)
    Assert.Contains(secondIdentity, edited.Witnesses.Changed)
    Assert.Contains(secondIdentity, edited.CompiledObjects)
    Assert.Equal(coldObjects[firstIdentity], (objects edited)[firstIdentity])
    Assert.NotEqual(coldObjects[secondIdentity], (objects edited)[secondIdentity])
    let inserted = build "inserted-declaration" (source "let unused () = false\n" true "true") 0
    for identity in [firstIdentity; secondIdentity] do
        Assert.Contains(identity, inserted.Witnesses.Retained)
        Assert.Contains(identity, inserted.ReusedObjects)
        Assert.Equal((objects edited)[identity], (objects inserted)[identity])
    let deleted = build "deleted-function" (source "" false "true") 0
    Assert.Contains(firstIdentity, deleted.Witnesses.Retired)
    Assert.Contains(firstIdentity, deleted.RetiredObjects)
    Assert.False((objects deleted).ContainsKey firstIdentity)
    Assert.Contains(secondIdentity, deleted.ReusedObjects)

    let invalidTicket = session.Reserve "invalid-edit"
    let invalidSource = source "" false "missingName"
    File.WriteAllText(Path.Combine(directory, "invalid-edit.clef"), invalidSource)
    let invalid = MemoryWitnessTests.checkMemoryProgram invalidSource "incremental-fixture.clef"
    Assert.NotEmpty(errors invalid.Diagnostics)
    session.Reject(invalidTicket, "source check refused invalid edit") |> ignore
    Assert.True session.Current.IsNone
    match session.RunCurrentAsync([], CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("No accepted artifact", reason)
    | Ok _ -> failwith "Invalid edit executed an older artifact"
    Assert.True(File.Exists deleted.ArtifactPath)

    let staleRequest = request (source "" false "false")
    let staleTicket = session.Reserve "superseded-build"
    let pending = session.BuildAsync(staleTicket, staleRequest, CancellationToken.None)
    let latestTicket = session.Reserve "latest-edit"
    match pending |> await with
    | Error reason -> Assert.Contains("superseded", reason)
    | Ok _ -> failwith "Superseded build became current"
    Assert.True session.Current.IsNone
    use manifest = JsonDocument.Parse(File.ReadAllText session.ManifestPath)
    Assert.Equal("latest-edit", manifest.RootElement.GetProperty("sourceVersion").GetString())
    Assert.Equal("pending", manifest.RootElement.GetProperty("status").GetString())
    let final = session.BuildAsync(latestTicket, request (source "" false "true"), CancellationToken.None) |> await |> good
    Assert.Contains(secondIdentity, final.ReusedObjects)
    Assert.Equal((objects deleted)[secondIdentity], (objects final)[secondIdentity])
    Assert.Equal(0, (session.RunCurrentAsync([], CancellationToken.None) |> await |> good).ExitCode)

    let objectPath, _ = (objects final)[secondIdentity]
    File.AppendAllText(objectPath, "deliberate cached object corruption")
    let corruptTicket = session.Reserve "corrupted-prior-object"
    match session.BuildAsync(corruptTicket, request (source "" false "true"), CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("Retained object is missing or changed", reason)
    | Ok _ -> failwith "Corrupted retained object was accepted"
    Assert.True session.Current.IsNone
    Assert.Equal(final.ArtifactSha256, File.ReadAllBytes final.ArtifactPath |> System.Security.Cryptography.SHA256.HashData |> Convert.ToHexString)

[<Fact>]
let ``unchanged original program closures retain objects with combined bitcode and fresh environment proof`` () =
    let projectPath = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../samples/console/FidelityHelloWorld/04a_ProgramClosures/ProgramClosures.fidproj"))
    let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject projectPath |> good
    Assert.Empty(errors checkedProject.CheckResult.Diagnostics)
    let native = checkedProject.CheckResult.Graph
    let revision = Fixtures.publishWith native.Platform.Value native
    let evidence = Environment.GetEnvironmentVariable("COMPOSER_INCREMENTAL_EVIDENCE") |> Option.ofObj
    let directory = Path.Combine(Option.defaultValue (Path.GetTempPath()) evidence, "closures-session-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    evidence |> Option.iter (fun root -> File.WriteAllText(Path.Combine(root, "last-closures-session.txt"), directory))
    let build version =
        let ticket = session.Reserve version
        // This is the unchanged published revision gate: source and MLIR solver
        // receipts are fresh, while the program's semantic contracts are equal.
        let proof = Core.ProofDispatch.dischargeSource revision None |> good
        let request = { Revision = revision; SourceProof = proof; Target = Core.Types.Dialects.CPU; Libraries = Set.empty; Context = context }
        let accepted = session.BuildAsync(ticket, request, CancellationToken.None) |> await |> good
        let run = session.RunCurrentAsync([], CancellationToken.None) |> await |> good
        Assert.Equal(0, run.ExitCode)
        Assert.Equal("formed\nformed\nformed\nstart\nfirst\nsecond\nalias\nshared\n", run.StandardOutput)
        Assert.Equal("", run.StandardError)
        File.WriteAllText(Path.Combine(Path.GetDirectoryName accepted.ArtifactPath, "run.json"), JsonSerializer.Serialize run)
        let proofDirectory = Directory.GetDirectories(Path.GetDirectoryName accepted.ArtifactPath, "program.proof-*") |> Assert.Single
        use document = JsonDocument.Parse(File.ReadAllText(Path.Combine(proofDirectory, "artifact-receipt.json")))
        let receipt = document.RootElement
        Assert.Equal(3, receipt.GetProperty("WritableEnvironments").GetArrayLength())
        let lowered = receipt.GetProperty("LoweredEnvironments").EnumerateArray() |> Seq.toList |> Assert.Single
        Assert.Equal(7, lowered.GetProperty("Calls").GetArrayLength())
        Assert.True(File.Exists(Path.Combine(proofDirectory, "MemoryMap.vo")))
        accepted
    let cold = build "closures-cold"
    let retained = build "closures-unchanged"
    Assert.Empty retained.CompiledObjects
    Assert.Equal<Map<string, string * string>>(objects cold, objects retained)
    Assert.Equal(cold.CompiledObjects.Length, retained.ReusedObjects.Length)

// Proposed boundary gate. Not acceptance evidence until the complete native
// journey executes against the refined callable settlement implementation.
[<Fact>]
let ``Result branch authority rebuilds its whole scope and rejects another revisions proof receipt`` () =
    let branchRequest source =
        let tag : Clef.Compiler.NativeTypedTree.NativeTypes.NumericRepresentation =
            { Name = "int8"; Capability = "native"; Family = "int"; Bits = 8
              MinMagnitude = "-128"; MaxMagnitude = "127"; Boundary = "wrap" }
        let checkedSource =
            MemoryWitnessTests.checkMemoryProgramWithRepresentations [tag] source "branch-native.clef"
        Assert.Empty(errors checkedSource.Diagnostics)
        let revision = Fixtures.publishWith checkedSource.Graph.Platform.Value checkedSource.Graph
        let proof = Core.ProofDispatch.dischargeSource revision None |> good
        { Revision = revision; SourceProof = proof; Target = Core.Types.Dialects.CPU; Libraries = Set.empty; Context = context }
    let text ok =
        "module BranchAuthorityFixture\n" +
        "let first (value: bool) = value\n" +
        "let fallback (value: bool) = false\n" +
        "let input () : Result<bool -> bool, bool> = " + (if ok then "Ok first" else "Error false") + "\n" +
        "[<EntryPoint>]\nlet main _ = if Result.defaultValue fallback (input ()) true then 0 else 1\n"
    let initial = branchRequest (text true)
    let changed = branchRequest (text false)
    for input in [initial; changed] do
        let authority = input.Revision.Codata.CallableBranches
        Assert.Equal(Fidelity.PSG.CallableBranchScope.WholeRevision, authority.Scope)
        Assert.NotEmpty authority.Observations
        Assert.Equal(authority, input.Revision.Emission.Callable.Branches)
        let regions = input.Revision.Codata.WitnessSegmentation.Value.Regions
        Assert.Equal(Fidelity.PSG.WitnessRegionKind.Common, (Assert.Single regions).Flavor)
    Assert.NotEqual(initial.SourceProof.Evidence.Invocation, changed.SourceProof.Evidence.Invocation)
    let directory = Path.Combine(Path.GetTempPath(), "composer-result-branch-" + Guid.NewGuid().ToString("N"))
    use session = new Session(directory)
    let cold = session.BuildAsync(session.Reserve "branch-ok", initial, CancellationToken.None) |> await |> good
    let firstRun = session.RunCurrentAsync([], CancellationToken.None) |> await |> good
    Assert.Equal(0, firstRun.ExitCode)
    Assert.Equal("", firstRun.StandardError)
    let ticket = session.Reserve "branch-error"
    Assert.True session.Current.IsNone
    Assert.True(session.RunCurrentAsync([], CancellationToken.None) |> await |> Result.isError)
    let edited = session.BuildAsync(ticket, changed, CancellationToken.None) |> await |> good
    Assert.Empty edited.Witnesses.Retained
    Assert.Empty edited.ReusedObjects
    Assert.NotEmpty edited.CompiledObjects
    Assert.NotEqual<string>(cold.ArtifactSha256, edited.ArtifactSha256)
    let secondRun = session.RunCurrentAsync([], CancellationToken.None) |> await |> good
    Assert.Equal(1, secondRun.ExitCode)
    Assert.Equal("", secondRun.StandardError)
    let mismatched = { changed with SourceProof = initial.SourceProof }
    match session.BuildAsync(session.Reserve "stale-proof", mismatched, CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("another published revision", reason)
    | Ok _ -> failwith "A prior revision's proof receipt authorized the changed Result branch"
    Assert.True session.Current.IsNone
