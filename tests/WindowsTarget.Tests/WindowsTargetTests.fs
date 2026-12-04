module WindowsTarget.Tests

open System
open System.Diagnostics
open System.IO
open Xunit
open Core.Types.Dialects
open Core.Types.Pipeline
open Core.CompilationOrchestrator
open BackEnd.LLVM

let private samplePath rel =
    Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Composer/samples/console/FidelityHelloWorld", rel))

let private runExe (exePath: string) : int * string =
    let psi = ProcessStartInfo(exePath)
    psi.UseShellExecute <- false
    psi.CreateNoWindow <- true
    psi.RedirectStandardOutput <- true
    psi.RedirectStandardError <- true
    use p = Process.Start(psi)
    let stdout = p.StandardOutput.ReadToEnd()
    p.WaitForExit(15000) |> ignore
    p.ExitCode, stdout

[<Fact>]
let ``WindowsLink rejects non-console modes, ELF options, and missing kernel32 archive`` () =
    match WindowsLink.arguments DeploymentMode.Freestanding (Set.singleton "kernel32") NativeLinkOptions.Empty None ["a.bc"] "out.exe" with
    | Error msg -> Assert.Contains("console runtime", msg)
    | Ok _ -> failwith "Expected non-console refusal"

    match WindowsLink.arguments DeploymentMode.Console (Set.singleton "kernel32") { NativeLinkOptions.Empty with Sysroot = Some "/sys" } None ["a.bc"] "out.exe" with
    | Error msg -> Assert.Contains("ELF runtime", msg)
    | Ok _ -> failwith "Expected ELF option refusal"

    match WindowsLink.arguments DeploymentMode.Console (Set.singleton "kernel32") NativeLinkOptions.Empty None ["a.bc"] "out.exe" with
    | Error msg -> Assert.Contains("kernel32", msg)
    | Ok _ -> failwith "Expected missing archive refusal"

[<Fact>]
let ``PeArtifact rejects truncated or non-PE files`` () =
    let tmp = Path.Combine(Path.GetTempPath(), "pe-reject-" + Guid.NewGuid().ToString("N") + ".exe")
    try
        File.WriteAllBytes(tmp, [| 0x7Fuy; byte 'E'; byte 'L'; byte 'F' |])
        match PeArtifact.observe tmp with
        | Error _ -> ()
        | Ok _ -> failwith "Expected PE refusal on ELF magic"
    finally
        if File.Exists tmp then File.Delete tmp

[<Fact>]
let ``Zero-CRT Windows PE compilation via PHG + LLVM-C + lld-link executes cleanly with zero llvm dialect in portable MLIR`` () =
    if OperatingSystem.IsWindows() then
        let scratch = Path.Combine(Path.GetTempPath(), "composer-win-tests-" + Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory scratch |> ignore
        try
            for rel, expectedLines in [
                "01_HelloWorldDirect/HelloWorld.fidproj", 1
                "04a_ProgramClosures/ProgramClosures.fidproj", 7
                "15d_SequenceAdditive/SequenceAdditive.fidproj", 8
            ] do
                let fp = samplePath rel
                if File.Exists fp then
                    let outDir = Path.Combine(scratch, Path.GetFileNameWithoutExtension fp)
                    let exeOut = Path.Combine(outDir, Path.GetFileNameWithoutExtension fp + ".exe")
                    let opts : CompilationOptions = {
                        ProjectPath = fp
                        OutputPath = Some exeOut
                        ArtifactsDirectory = Some outDir
                        TargetTriple = None
                        NativeLink = NativeLinkOptions.Empty
                        KeepIntermediates = true
                        PruneIntermediates = false
                        EmitMLIROnly = false
                        EmitLLVMOnly = false
                        Verbose = false
                        ShowTiming = false
                        TreatWarningsAsErrors = false
                        Deploy = false
                    }
                    let rc = compileProject opts
                    Assert.Equal(0, rc)
                    Assert.True(File.Exists exeOut, $"Expected native binary at {exeOut}")
                    let mlirPath = Path.Combine(outDir, "intermediates", "07_output.mlir")
                    let mlirText = File.ReadAllText mlirPath
                    Assert.DoesNotContain("llvm.", mlirText)
                    Assert.DoesNotContain("!llvm", mlirText)
                    let exeCode, stdout = runExe exeOut
                    Assert.Equal(0, exeCode)
                    let lines = stdout.Split([| '\r'; '\n' |], StringSplitOptions.RemoveEmptyEntries)
                    Assert.Equal(expectedLines, lines.Length)
        finally
            try Directory.Delete(scratch, true) with _ -> ()
