module WindowsStringTests

open System
open System.IO
open Xunit
open Composer.Hosting
open BackEnd.LLVM

let private staticSnapshotProgram =
    [ "module WindowsString"
      "let main () ="
      "    let input = [| 195; 169 |]"
      "    let text = String.fromBytes input"
      "    let _ = Sys.write 1 text.Bytes text.Length"
      "    37"
      "" ]
    |> String.concat "\n"

let private dynamicSnapshotProgram =
    [ "module WindowsString"
      "let emit flag ="
      "    let n = if flag then 2 else 3"
      "    let input = Array.zeroCreate n"
      "    let text = String.fromBytes input"
      "    Sys.write 1 text.Bytes text.Length"
      "let main () ="
      "    let first = emit true"
      "    let second = emit false"
      "    if first < 0 then 1 else if second < 0 then 1 else 37"
      "" ]
    |> String.concat "\n"

let private checkedTextProgram arrayLiteral =
    [ "module WindowsString"
      "let check () ="
      sprintf "    let bytes = %s" arrayLiteral
      "    let result = String.tryFromBytes bytes"
      "    match result with"
      "    | ValueSome text -> String.length text"
      "    | ValueNone -> 17"
      "let main () ="
      "    let n = check ()"
      "    if n >= 0 && n <= 100 then n else 99"
      "" ]
    |> String.concat "\n"

let private fidprojText (quote: string -> string) profile localArchive =
    [ "[package]"
      "name=\"WindowsString\""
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
let ``Windows console profile proves and executes runtime byte snapshots and checked UTF-8 text`` () =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive, "Supply COMPOSER_TEST_KERNEL32.")
    let profile = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Windows_x86_64_Console/Fidelity.Platform.fidproj"))
    Assert.True(File.Exists profile, "Install the matching Windows source platform checkout.")
    let scratch = Path.Combine(Path.GetTempPath(), "windows string proof " + Guid.NewGuid().ToString("N"))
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
            let compile () =
                let request = ToolRequest.create "dotnet" [typeof<Codegen.LinkRequest>.Assembly.Location; "compile"; project; "-o"; output; "--artifacts-dir"; Path.Combine(scratch, "artifacts"); "--no-color"]
                Tool.runSynchronously owner request |> Result.defaultWith failwith
            let receiptFor (image: PeArtifact.Image) =
                Directory.GetFiles(scratch, "artifact-receipt.json", SearchOption.AllDirectories)
                |> Array.map File.ReadAllText
                |> Array.find (fun text -> text.Contains(image.Sha256))

            // 1. Static runtime byte snapshot (UTF-8 "é")
            File.WriteAllText(source, staticSnapshotProgram)
            let staticResult = compile ()
            Assert.True(staticResult.ExitCode = 0, staticResult.StandardOutput + staticResult.StandardError)
            let staticImage = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Contains(staticImage.Sections, fun section -> section.Name = ".ca00000")
            Assert.Equal<string list>(["ExitProcess"; "GetStdHandle"; "WriteFile"], List.sort staticImage.Imports)
            let staticReceipt = receiptFor staticImage
            Assert.Equal("pe-rocq", Core.JsonEncoding.parse staticReceipt |> Core.JsonEncoding.field "Stage" |> Core.JsonEncoding.asText)
            Assert.Contains("snapshot_source_bytes", staticReceipt)
            Assert.Contains("snapshot_observed_order", staticReceipt)
            Assert.Contains("windows_immutable_source_capacity", staticReceipt)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
                Assert.Equal("\u00E9", executed.StandardOutput)
                Assert.Equal("", executed.StandardError)

            // 2. Dynamic zero-initialized byte snapshot (2 + 3 NUL bytes)
            File.WriteAllText(source, dynamicSnapshotProgram)
            let dynamicResult = compile ()
            Assert.True(dynamicResult.ExitCode = 0, dynamicResult.StandardOutput + dynamicResult.StandardError)
            let dynamicImage = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.DoesNotContain(dynamicImage.Sections, fun section -> section.Name.StartsWith(".ca", StringComparison.Ordinal))
            let dynamicReceipt = receiptFor dynamicImage
            Assert.Contains("snapshot_conditional_copy_bounds", dynamicReceipt)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, executed.ExitCode)
                Assert.Equal("\u0000\u0000\u0000\u0000\u0000", executed.StandardOutput)
                Assert.Equal("", executed.StandardError)

            // 3. Checked UTF-8 text: valid 2-byte sequence ("λ")
            File.WriteAllText(source, checkedTextProgram "[| 206; 187 |]")
            let validResult = compile ()
            Assert.True(validResult.ExitCode = 0, validResult.StandardOutput + validResult.StandardError)
            let validImage = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Contains(validImage.Sections, fun section -> section.Name = ".ca00000")
            Assert.Equal<string list>(["ExitProcess"; "GetStdHandle"; "WriteFile"], List.sort validImage.Imports)
            let validReceipt = receiptFor validImage
            Assert.Contains("checked_text_source_bytes", validReceipt)
            Assert.Contains("windows_immutable_source_capacity", validReceipt)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(2, executed.ExitCode)

            // 4. Checked UTF-8 text: invalid sequence -> ValueNone
            File.WriteAllText(source, checkedTextProgram "[| 255; 128 |]")
            let invalidResult = compile ()
            Assert.True(invalidResult.ExitCode = 0, invalidResult.StandardOutput + invalidResult.StandardError)
            let invalidImage = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Contains("checked_text_source_bytes", receiptFor invalidImage)
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(17, executed.ExitCode)

            // 5. Checked UTF-8 text: empty array -> ValueSome ""
            File.WriteAllText(source, checkedTextProgram "[||]")
            let emptyResult = compile ()
            Assert.True(emptyResult.ExitCode = 0, emptyResult.StandardOutput + emptyResult.StandardError)
            let emptyImage = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.DoesNotContain(emptyImage.Sections, fun section -> section.Name.StartsWith(".ca", StringComparison.Ordinal))
            if OperatingSystem.IsWindows() then
                let executed = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(0, executed.ExitCode)
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(scratch, true)
