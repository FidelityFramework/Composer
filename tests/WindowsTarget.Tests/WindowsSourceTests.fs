module WindowsSourceTests

open System
open System.IO
open System.Text.Json
open System.Security.Cryptography
open Xunit
open Composer.Hosting
open BackEnd.LLVM
open Alex.Dialects.Core.Types

let private scalarMutationChecks project =
    let checkedProject = FrontEnd.ProjectLoader.load project |> Result.defaultWith failwith
    let revision = Core.Witnessing.publish checkedProject.CheckResult.Graph |> Result.defaultWith failwith
    let witnessed = Core.Witnessing.witness revision Core.Types.Dialects.CPU None (Set.singleton "kernel32") None
                    |> Result.mapError _.Reason |> Result.defaultWith failwith
    let input = witnessed.Input
    Assert.Equal(3, ScalarStorageArtifacts.prepare input |> List.length)
    let functions = input.Operations |> List.choose (function FuncOp(FuncDef(name, args, results, body, attrs)) -> Some(name, args, results, body, attrs) | _ -> None)
    for name, _, _, body, _ in functions do
        for position, operation in List.indexed body do
            match operation with
            | MemRefOp(MemRefOp.Store(_, pointer, indices, ty, slot)) ->
                let replace = MemRefOp(MemRefOp.Store(V(999999, 0), pointer, indices, ty, slot))
                let replacementValue = if ty = TInt(IntWidth 1) then 0I else 99I
                let changedBody = ArithOp(ArithOp.ConstI(V(999999, 0), replacementValue, ty)) :: (body |> List.mapi (fun index old -> if index = position then replace else old))
                let operations = input.Operations |> List.map (function
                    | FuncOp(FuncDef(symbol, args, results, _, attrs)) when symbol = name -> FuncOp(FuncDef(symbol, args, results, changedBody, attrs))
                    | other -> other)
                let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare {input with Operations = operations} |> ignore)
                Assert.Contains("source operand", error.Message)
            | _ -> ()
    let name, args, results, body, attrs = functions |> List.find (fun (name, _, _, _, _) -> name = "main")
    let stores = body |> List.indexed |> List.filter (fun (_, op) -> match op with MemRefOp(MemRefOp.Store _) -> true | _ -> false)
    Assert.Equal(3, stores.Length)
    let first, second = stores[0], stores[1]
    let swapped = body |> List.mapi (fun index op -> if index = fst first then snd second elif index = fst second then snd first else op)
    let altered newBody =
        let operations =
            input.Operations |> List.map (function
                | FuncOp(FuncDef(symbol, _, _, _, _)) when symbol = name -> FuncOp(FuncDef(name, args, results, newBody, attrs))
                | other -> other)
        {input with Operations = operations}
    let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare (altered swapped) |> ignore)
    Assert.Contains("startup order", error.Message)
    let readAt = body |> List.findIndex (function MemRefOp(MemRefOp.Load _) -> true | _ -> false)
    let readSequence = body |> List.skip (readAt - 2) |> List.take 3
    let moved = readSequence @ (body |> List.mapi (fun index op -> index, op) |> List.filter (fun (index, _) -> index < readAt - 2 || index > readAt) |> List.map snd)
    let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare (altered moved) |> ignore)
    Assert.Contains("precedes its initializer", error.Message)
    let dependencyStart = fst stores[1] + 1
    let dependencyCount = fst stores[2] - dependencyStart
    let dependency = body |> List.skip dependencyStart |> List.take dependencyCount
    Assert.Contains(dependency, fun operation -> match operation with SCFOp(SCFOp.If _) -> true | _ -> false)
    Assert.Contains(dependency, fun operation ->
        Core.WitnessArtifacts.flatten operation |> Seq.exists (function MemRefOp(MemRefOp.Load _) -> true | _ -> false))
    let beforeState = fst stores[0] + 1
    let reordered =
        (body |> List.take beforeState) @ dependency @
        (body |> List.skip beforeState |> List.take (dependencyStart - beforeState)) @
        (body |> List.skip (dependencyStart + dependencyCount))
    let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare (altered reordered) |> ignore)
    Assert.Contains("precedes its initializer", error.Message)
    let results, callee, arguments =
        body |> List.choose (function FuncOp(FuncCall(results, callee, arguments)) -> Some(results, callee, arguments) | _ -> None) |> List.exactlyOne
    let duplicate = FuncOp(FuncCall(results |> List.mapi (fun index value -> {value with SSA = V(999991, index)}),
                                   callee, arguments |> List.mapi (fun index value -> {value with SSA = Arg index})))
    let early = [ArithOp(ArithOp.ConstI(V(999990, 0), 1I, TInt(IntWidth 1)))
                 SCFOp(SCFOp.If(V(999990, 0), [duplicate; SCFOp(SCFOp.Yield [])], None, None))]
    let error = Assert.Throws<InvalidOperationException>(fun () -> ScalarStorageArtifacts.prepare (altered (early @ body)) |> ignore)
    Assert.Contains("exactly one direct source entry call", error.Message)

[<Fact>]
let ``Windows source publication retains solver Rocq and native ABI gates`` () =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive, "Supply COMPOSER_TEST_KERNEL32.")
    let profile = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Windows_x86_64_Console/Fidelity.Platform.fidproj"))
    Assert.True(File.Exists profile, "Install the matching Windows source platform checkout.")
    let scratch = Path.Combine(Path.GetTempPath(), "windows source proof " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        let localArchive = Path.Combine(scratch, "kernel32.lib")
        File.Copy(archive, localArchive)
        if not (OperatingSystem.IsWindows()) then
            File.SetUnixFileMode(localArchive, File.GetUnixFileMode(localArchive) ||| UnixFileMode.UserWrite)
        let source = Path.Combine(scratch, "Program.clef")
        let project = Path.Combine(scratch, "Program.fidproj")
        let output = Path.Combine(scratch, "program.exe")
        let quote (value: string) = JsonSerializer.Serialize value
        File.WriteAllText(project, sprintf """[package]
name="WindowsSource"
version="0.1.0"
[compilation]
target="cpu"
[dependencies]
platform={path=%s}
[build]
sources=["Program.clef"]
output_kind="console"
[link]
libraries=["kernel32"]
archives={kernel32=%s}
""" (quote profile) (quote localArchive))
        ManagedTools.withOwner (fun owner ->
            let compile environment =
                let request = ToolRequest.create "dotnet" [typeof<Codegen.LinkRequest>.Assembly.Location; "compile"; project; "-o"; output; "--artifacts-dir"; Path.Combine(scratch, "artifacts"); "--no-color"]
                Tool.runSynchronously owner { request with Environment = environment } |> Result.defaultWith failwith
            File.WriteAllText(source, "module WindowsSource\nlet main () = 37\n")
            let result = compile Map.empty
            Assert.True(result.ExitCode = 0, result.StandardOutput + result.StandardError)
            let image = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Equal<string list>(["ExitProcess"], image.Imports)
            let receipts = Directory.GetFiles(scratch, "artifact-receipt.json", SearchOption.AllDirectories)
            let receiptPath = Assert.Single receipts
            use receipt = JsonDocument.Parse(File.ReadAllText receiptPath)
            Assert.Equal("pe-rocq", receipt.RootElement.GetProperty("Stage").GetString())
            Assert.Equal(SHA256.HashData(File.ReadAllBytes output) |> Convert.ToHexString, receipt.RootElement.GetProperty("ArtifactSha256").GetString())
            Assert.Contains("windows_exit_range", File.ReadAllText receiptPath)
            Assert.DoesNotContain("Linux AMD64", File.ReadAllText receiptPath)
            Assert.True(File.Exists(Path.Combine(Path.GetDirectoryName receiptPath, "windows-entry.json")))
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
            let storageText = "module WindowsSource\nlet mutable choose = true\nlet mutable state = 37\nlet initial = if choose then state else 0\nlet main () =\n    state <- 41\n    if initial = 37 && state = 41 && \"retained pool\".Length = 13 then 37 else 1\n"
            File.WriteAllText(source, storageText)
            scalarMutationChecks project
            let storageResult = compile Map.empty
            Assert.True(storageResult.ExitCode = 0, storageResult.StandardOutput + storageResult.StandardError)
            let storageImage = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Contains(storageImage.Sections, fun section -> section.Name = ".cstr")
            Assert.Contains(storageImage.Sections, fun section -> section.Name.StartsWith(".cw"))
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
            let original = File.ReadAllBytes output
            let storageReceipt = Directory.GetFiles(scratch, "artifact-receipt.json", SearchOption.AllDirectories)
                                 |> Array.map File.ReadAllText |> Array.find (fun text -> text.Contains(storageImage.Sha256))
            Assert.Contains("pool_bytes_correspond", storageReceipt)
            Assert.Contains("scalar_storage_0_extent", storageReceipt)
            Assert.Contains("scalar_space_0_aggregate", storageReceipt)
            for body, expected in ["let main () = 2147483648", "signed 32-bit"; "[<EntryPoint>]\nlet main _ = 37", "no-argument"] do
                File.WriteAllText(source, "module WindowsSource\n" + body + "\n")
                let rejected = compile Map.empty
                Assert.NotEqual(0, rejected.ExitCode)
                Assert.Contains(expected, rejected.StandardOutput + rejected.StandardError)
                Assert.Equal<byte[]>(original, File.ReadAllBytes output)
            File.WriteAllText(source, storageText)
            let rejected = compile (Map.ofList ["COMPOSER_ROCQ", Path.Combine(scratch, "missing-rocq")])
            Assert.NotEqual(0, rejected.ExitCode)
            Assert.Equal<byte[]>(original, File.ReadAllBytes output)
            let wrapperDirectory = Path.Combine(scratch, "proof wrapper")
            Directory.CreateDirectory wrapperDirectory |> ignore
            for file in Directory.GetFiles(Path.Combine(AppContext.BaseDirectory, "native-tool-fixture")) do
                File.Copy(file, Path.Combine(wrapperDirectory, Path.GetFileName file))
            let wrapper = Path.Combine(wrapperDirectory, if OperatingSystem.IsWindows() then "NativeToolFixture.exe" else "NativeToolFixture")
            if not (OperatingSystem.IsWindows()) then
                File.SetUnixFileMode(wrapper, File.GetUnixFileMode(wrapper) ||| UnixFileMode.UserExecute)
            let rocq = ProofTools.resolve "rocq" |> Result.defaultWith failwith
            let log = Path.Combine(scratch, "rocq-arguments.log")
            File.WriteAllText(Path.Combine(wrapperDirectory, "solver-recording.json"),
                JsonSerializer.Serialize {| solver = rocq; log = log; tamperArchive = localArchive |})
            let environment = ProofTools.environment rocq |> Map.add "COMPOSER_ROCQ" wrapper
            let previousHash = SHA256.HashData(File.ReadAllBytes localArchive) |> Convert.ToHexString
            let rejected = compile environment
            Assert.NotEqual(0, rejected.ExitCode)
            Assert.True((rejected.StandardOutput + rejected.StandardError).Contains("archive", StringComparison.OrdinalIgnoreCase), rejected.StandardOutput + rejected.StandardError)
            Assert.NotEqual<string>(previousHash, SHA256.HashData(File.ReadAllBytes localArchive) |> Convert.ToHexString)
            Assert.Contains(".v", File.ReadAllText log)
            Assert.Equal<byte[]>(original, File.ReadAllBytes output))
    finally
        Directory.Delete(scratch, true)
