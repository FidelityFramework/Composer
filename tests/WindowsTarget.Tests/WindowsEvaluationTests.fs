module WindowsEvaluationTests

open System
open System.IO
open Xunit
open Composer.Hosting
open BackEnd.LLVM

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``Windows array stores evaluate the RHS once before checking the destination`` failing =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive)
    let root = Path.Combine(Path.GetTempPath(),"windows evaluation " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory root |> ignore
    try
        let profile = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__,"../../../Fidelity.Platform/Profiles/Windows_x86_64_Console/Fidelity.Platform.fidproj"))
        let project, output = Path.Combine(root,"Program.fidproj"),Path.Combine(root,"program.exe")
        let quote (value:string) = Core.JsonEncoding.serialize (Core.JsonEncoding.text value)
        File.WriteAllText(project, "[package]\nname=\"Evaluation\"\n[compilation]\ntarget=\"cpu\"\n[dependencies]\nplatform={path="+quote profile+"}\n[build]\nsources=[\"Program.clef\"]\noutput_kind=\"console\"\n[link]\nlibraries=[\"kernel32\"]\narchives={kernel32="+quote archive+"}\n")
        let source =
            if failing then "module Program\nlet main () =\n    let values = [| 37 |]\n    values.[99] <- values.[98]\n    37\n"
            else "module Program\nlet mutable called = 0\nlet rhs () =\n    called <- called + 1\n    37\nlet main () =\n    let values = [| 0 |]\n    values.[0] <- rhs ()\n    if called = 1 && values.[0] = 37 then 37 else 1\n"
        File.WriteAllText(Path.Combine(root,"Program.clef"),source)
        ManagedTools.withOwner (fun owner ->
            let request = ToolRequest.create "dotnet" [typeof<Codegen.LinkRequest>.Assembly.Location;"compile";project;"-o";output;"--artifacts-dir";Path.Combine(root,"artifacts");"--no-color"]
            let result = Tool.runSynchronously owner request |> Result.defaultWith failwith
            Assert.True(result.ExitCode=0,result.StandardOutput+result.StandardError)
            let receipt = Directory.GetFiles(root,"artifact-receipt.json",SearchOption.AllDirectories) |> Assert.Single |> File.ReadAllText
            Assert.Contains("pe-rocq",receipt)
            if OperatingSystem.IsWindows() then
                let execution = Tool.runSynchronously owner (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal((if failing then 1 else 37),execution.ExitCode)
                if failing then
                    Assert.Contains("Program.clef:4:19",execution.StandardOutput+execution.StandardError)
                    Assert.DoesNotContain("Program.clef:4:4",execution.StandardOutput+execution.StandardError)
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(root,true)
