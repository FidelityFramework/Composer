module Alex.Tests.ProjectSessionTests

open System
open System.IO
open System.Text.Json
open System.Threading
open Xunit
open Core.CompilationOrchestrator

let private good result = Result.defaultWith failwith result
let private await (work: System.Threading.Tasks.Task<_>) = work.GetAwaiter().GetResult()
let private fixture () =
    let root = Environment.GetEnvironmentVariable("COMPOSER_INCREMENTAL_EVIDENCE") |> Option.ofObj |> Option.defaultValue (Path.GetTempPath())
    let directory = Path.Combine(root, "project-session-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    let template = Path.GetFullPath(__SOURCE_DIRECTORY__ + "/../../samples/console/FidelityHelloWorld/04a_ProgramClosures/ProgramClosures.fidproj")
    let projectPath = Path.Combine(directory, "IncrementalFixture.fidproj")
    File.WriteAllText(projectPath, File.ReadAllText(template).Replace("ProgramClosures", "IncrementalFixture"))
    let sourcePath = Path.Combine(directory, "IncrementalFixture.clef")
    let text value = "module IncrementalFixture\nlet first () = true\nlet second () = " + value + "\n[<EntryPoint>]\nlet main _ = if first () then (if second () then 0 else 1) else 2\n"
    File.WriteAllText(sourcePath, text "false")
    let options =
        { ProjectPath = projectPath; OutputPath = None; ArtifactsDirectory = None
          TargetTriple = None; NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
          KeepIntermediates = false; PruneIntermediates = false; EmitMLIROnly = false; EmitLLVMOnly = false
          Verbose = false; ShowTiming = false; TreatWarningsAsErrors = false; Deploy = false }
    directory, sourcePath, text, options

[<Fact>]
let ``project receipts reject changed manifests and checker text even after disk restoration`` () =
    let directory, sourcePath, text, options = fixture ()
    let snapshot = Core.ProjectInputs.capture options.ProjectPath |> good
    let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject options.ProjectPath |> good
    Core.ProjectInputs.validateChecked snapshot checkedProject |> good
    File.WriteAllText(sourcePath, text "true")
    Assert.True(Core.ProjectInputs.validateCurrent snapshot |> Result.isError)
    File.WriteAllText(sourcePath, text "false")
    Core.ProjectInputs.validateCurrent snapshot |> good
    let mixedRead = { checkedProject with SourceFiles = checkedProject.SourceFiles |> List.map (fun (path, contents) -> if path = sourcePath then path, text "true" else path, contents) }
    Assert.True(Core.ProjectInputs.validateChecked snapshot mixedRead |> Result.isError)
    File.AppendAllText(options.ProjectPath, "\n# edited manifest\n")
    Assert.True(Core.ProjectInputs.validateCurrent snapshot |> Result.isError)
    let changed = Core.ProjectInputs.capture options.ProjectPath |> good
    Assert.NotEqual<string>(Core.ProjectInputs.identity snapshot, Core.ProjectInputs.identity changed)
    let receipt = Path.Combine(directory, "input-receipt.json")
    Core.ProjectInputs.write receipt snapshot
    use document = JsonDocument.Parse(File.ReadAllText receipt)
    let files = document.RootElement.GetProperty("files").EnumerateArray() |> Seq.map (fun row -> row.GetProperty("Path").GetString()) |> Seq.toList
    Assert.Contains(options.ProjectPath, files)
    Assert.Contains(sourcePath, files)
    Assert.Contains(files, fun path -> path.EndsWith("Fidelity.Platform.fidproj", StringComparison.Ordinal))

[<Fact>]
let ``project host checks fresh disk edits and never runs invalid or unannounced generations`` () =
    let directory, sourcePath, text, options = fixture ()
    use session = new ProjectSession(options, Path.Combine(directory, "session"))
    let cold = session.BuildAsync(CancellationToken.None) |> await |> good
    Assert.Equal(64, cold.SourceVersion.Length)
    Assert.Equal(1, (session.RunCurrentAsync([], CancellationToken.None) |> await |> good).ExitCode)
    let unchanged = session.BuildAsync(CancellationToken.None) |> await |> good
    Assert.Equal(cold.SourceVersion, unchanged.SourceVersion)
    Assert.Contains("callable:IncrementalFixture:first", unchanged.ReusedObjects)
    Assert.Contains("callable:IncrementalFixture:second", unchanged.ReusedObjects)
    Assert.Equal(0, unchanged.Witnesses.WitnessedNodes["callable:IncrementalFixture:first"])
    let edit = session.Reserve "bool-body-edit"
    Assert.True session.Current.IsNone
    File.WriteAllText(sourcePath, text "true")
    let edited = session.BuildAsync(edit, CancellationToken.None) |> await |> good
    Assert.NotEqual<string>(cold.SourceVersion, edited.SourceVersion)
    Assert.Contains("callable:IncrementalFixture:first", edited.ReusedObjects)
    Assert.Contains("callable:IncrementalFixture:second", edited.CompiledObjects)
    Assert.Equal(0, (session.RunCurrentAsync([], CancellationToken.None) |> await |> good).ExitCode)
    File.WriteAllText(sourcePath, text "false")
    match session.RunCurrentAsync([], CancellationToken.None) |> await with
    | Error reason -> Assert.Contains("changed", reason)
    | Ok _ -> failwith "Unannounced source edit ran the old artifact"
    Assert.True session.Current.IsNone
    let invalid = session.Reserve "invalid"
    File.WriteAllText(sourcePath, text "missingName")
    Assert.True(session.BuildAsync(invalid, CancellationToken.None) |> await |> Result.isError)
    Assert.True session.Current.IsNone
    File.WriteAllText(sourcePath, text "true")
    let superseded = session.Reserve "superseded-check"
    let latest = session.Reserve "latest-check"
    Assert.True(session.BuildAsync(superseded, CancellationToken.None) |> await |> Result.isError)
    Assert.True session.Current.IsNone
    let accepted = session.BuildAsync(latest, CancellationToken.None) |> await |> good
    Assert.Equal(edited.SourceVersion, accepted.SourceVersion)
    Assert.Equal(0, (session.RunCurrentAsync([], CancellationToken.None) |> await |> good).ExitCode)
    Assert.True(File.Exists(Path.Combine(directory, "session", "inputs", accepted.SourceVersion + ".json")))
