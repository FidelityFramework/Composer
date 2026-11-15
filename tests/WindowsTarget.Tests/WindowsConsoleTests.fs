module WindowsConsoleTests

open System
open System.IO
open System.Security.Cryptography
open Xunit
open Composer.Hosting
open BackEnd.LLVM

let private consoleProgram =
    [ "module WindowsConsole"
      "let main () ="
      "    let ratio = 3.5 + 0.25"
      "    Console.write \"alpha:\""
      "    Console.writeln \"λ\""
      "    Console.error \"warn:\""
      "    Console.errorln \"ok\""
      "    if ratio > 3.7 then 37 else 1"
      "" ]
    |> String.concat "\n"

let private combinedProgram posLiteral =
    [ "module WindowsConsole"
      sprintf "let mutable position = %d" posLiteral
      "let main () ="
      "    let values = [| 11; 37; 19 |]"
      "    values.[position] <- 300"
      "    if values.[position] = 300 then"
      "        position <- -1"
      "        Console.writeln \"bounds-ok\""
      "        37"
      "    else 2"
      "" ]
    |> String.concat "\n"

let private fidprojText (quote: string -> string) profile localArchive =
    [ "[package]"
      "name=\"WindowsConsole\""
      "version=\"0.1.0\""
      "[compilation]"
      "target=\"cpu\""
      "[dependencies]"
      sprintf "platform={path=%s}" (quote profile)
      "[build]"
      "sources=[\"Program.clef\"]"
      "output_kind=\"console\""
      "[link]"
      "libraries=[\"kernel32\"]"
      sprintf "archives={kernel32=%s}" (quote localArchive)
      "" ]
    |> String.concat "\n"

[<Fact>]
let ``Windows console profile proves and executes Win32 WriteFile stdout stderr floats and runtime guards`` () =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive, "Supply COMPOSER_TEST_KERNEL32.")
    let profile = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Windows_x86_64_Console/Fidelity.Platform.fidproj"))
    Assert.True(File.Exists profile, "Install the matching Windows source platform checkout.")
    let scratch = Path.Combine(Path.GetTempPath(), "windows console proof " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        let localArchive = Path.Combine(scratch, "kernel32.lib")
        File.Copy(archive, localArchive)
        let source = Path.Combine(scratch, "Program.clef")
        let project = Path.Combine(scratch, "Program.fidproj")
        let output = Path.Combine(scratch, "program.exe")
        let quote (value: string) = Core.JsonEncoding.serialize (Core.JsonEncoding.text value)
        File.WriteAllText(project, fidprojText quote profile localArchive)
        ManagedTools.withOwner (fun owner ->
            let compile environment =
                let request = ToolRequest.create "dotnet" [typeof<Codegen.LinkRequest>.Assembly.Location; "compile"; project; "-o"; output; "--artifacts-dir"; Path.Combine(scratch, "artifacts"); "--no-color"]
                Tool.runSynchronously owner { request with Environment = environment } |> Result.defaultWith failwith
            File.WriteAllText(source, consoleProgram)
            let result = compile Map.empty
            Assert.True(result.ExitCode = 0, result.StandardOutput + result.StandardError)
            let image = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Equal<string list>(["ExitProcess"; "GetStdHandle"; "WriteFile"], List.sort image.Imports)
            let receiptPath =
                Directory.GetFiles(scratch, "artifact-receipt.json", SearchOption.AllDirectories)
                |> Array.find (fun path -> (File.ReadAllText path).Contains(image.Sha256))
            let receiptText = File.ReadAllText receiptPath
            let receipt = Core.JsonEncoding.parse receiptText
            Assert.Equal("pe-rocq", receipt |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            Assert.Contains("windows_exit_range", receiptText)
            Assert.Contains("pool_bytes_correspond", receiptText)
            Assert.Contains("claim_", receiptText)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
                Assert.Equal("alpha:λ\n", executed.StandardOutput.Replace("\r\n", "\n"))
                Assert.Equal("warn:ok\n", executed.StandardError.Replace("\r\n", "\n"))

            // Verify WindowsAbi refuses bitcode tampering on the realized write helper.
            let inputSet = Path.Combine(Path.GetDirectoryName receiptPath, "windows-link-inputs")
            let writeHelper =
                (EnvironmentLLVM.observe inputSet |> Result.defaultWith failwith).Functions
                |> List.map _.Symbol
                |> List.find (fun sym -> sym.StartsWith("__clef_sys_write_", StringComparison.Ordinal))
            Assert.True(Result.isOk (WindowsAbi.observeWithRuntime Set.empty (Set.singleton writeHelper) inputSet))
            Assert.True(Result.isError (WindowsAbi.observeWithRuntime Set.empty Set.empty inputSet))
            Assert.True(Result.isError (WindowsAbi.observeWithRuntime Set.empty (Set.ofList [writeHelper; "__clef_sys_write_missing"]) inputSet))

            // Combined Console.writeln + dynamic array bounds guard (shared GetStdHandle/WriteFile declarations).
            File.WriteAllText(source, combinedProgram 1)
            let combinedResult = compile Map.empty
            Assert.True(combinedResult.ExitCode = 0, combinedResult.StandardOutput + combinedResult.StandardError)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
                Assert.Equal("bounds-ok\n", executed.StandardOutput.Replace("\r\n", "\n"))
                Assert.Equal("", executed.StandardError)

            File.WriteAllText(source, combinedProgram 3)
            let oobResult = compile Map.empty
            Assert.True(oobResult.ExitCode = 0, oobResult.StandardOutput + oobResult.StandardError)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(1, executed.ExitCode)
                Assert.Contains("Array index out of bounds", executed.StandardError)

            // Refusal preserves existing executable bytes.
            let preserved = File.ReadAllBytes output
            File.WriteAllText(source, "module WindowsConsole\nlet main () =\n    Console.writeln \"bad\"\n    2147483648\n")
            let rejected = compile Map.empty
            Assert.NotEqual(0, rejected.ExitCode)
            Assert.Equal<byte[]>(preserved, File.ReadAllBytes output)
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(scratch, true)
