module WindowsSourceTests

open System
open System.IO
open System.Text.Json
open System.Security.Cryptography
open Xunit
open Composer.Hosting
open BackEnd.LLVM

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
            let original = File.ReadAllBytes output
            for body, expected in ["let main () = 2147483648", "signed 32-bit"; "[<EntryPoint>]\nlet main _ = 37", "no-argument"] do
                File.WriteAllText(source, "module WindowsSource\n" + body + "\n")
                let rejected = compile Map.empty
                Assert.NotEqual(0, rejected.ExitCode)
                Assert.Contains(expected, rejected.StandardOutput + rejected.StandardError)
                Assert.Equal<byte[]>(original, File.ReadAllBytes output)
            File.WriteAllText(source, "module WindowsSource\nlet main () = 37\n")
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
