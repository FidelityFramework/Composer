module NativeSequenceTests

open System
open System.IO
open System.Security.Cryptography
module J = Core.JsonEncoding

type Evidence = {
    Passed: bool
    CompileExit: int
    VerifyExit: int
    NativeExit: int
    Failure: string
    ExpectedOutput: string
    ActualOutput: string
}

let private normalized (value: string) = value.Replace("\r\n", "\n")

let private matchesExpected sample (expected: string) (actual: string) =
    if sample <> "19_AsyncParallel" then actual=expected else
    let header="=== Async Parallel Test ===\n--- Running Parallel ---\n"
    let suffix="--- Results ---\n1\n4\n9\n16\n25\n"
    let traces=[1..5] |> List.map (sprintf "Computing %d") |> List.sort
    actual.StartsWith(header,StringComparison.Ordinal)
    && actual.EndsWith(suffix,StringComparison.Ordinal)
    && actual.Length>=header.Length+suffix.Length
    && (let middle=actual.Substring(header.Length,actual.Length-header.Length-suffix.Length)
        let lines=middle.Split('\n')
        lines.Length=6 && lines[5]="" && (lines |> Array.take 5 |> Array.toList |> List.sort)=traces)

[<EntryPoint>]
let main args =
    let compilerArgument, sampleName =
        match args with
        | [||] -> None, "15a_SequenceSemantics"
        | [|compiler|] when compiler <> "--sample" -> Some compiler, "15a_SequenceSemantics"
        | [|"--sample"; sample|] -> None, sample
        | [|compiler; "--sample"; sample|] -> Some compiler, sample
        | _ -> failwith "Usage: NativeSequences.Tests [Composer executable] [--sample 15a_SequenceSemantics|15b_SequenceElements|15c_SequenceTemplateBorrows|15d_SequenceAdditive|16_SeqOperations|16a_SequenceOperations|16b_SequenceCallbacks|16c_SequenceComposition|16d_SequenceCollect|16e_SequenceSearch|16f_SequenceOptions|16g_SequenceStartup|16h_SequenceApplications|17_BasicAsync|18_AsyncAwait|19_AsyncParallel|20_BasicRegion|21_RegionPassing|22_RegionEscape]"
    let sourceName, outputName =
        match sampleName with
        | "15a_SequenceSemantics" -> "SequenceSemantics", "sequence-semantics"
        | "15b_SequenceElements" -> "SequenceElements", "sequence-elements"
        | "15c_SequenceTemplateBorrows" -> "SequenceTemplateBorrows", "sequence-template-borrows"
        | "15d_SequenceAdditive" -> "SequenceAdditive", "sequence-additive"
        | "16_SeqOperations" -> "SeqOperations", "SeqOperations"
        | "16a_SequenceOperations" -> "SequenceOperations", "sequence-operations"
        | "16b_SequenceCallbacks" -> "SequenceCallbacks", "sequence-callbacks"
        | "16c_SequenceComposition" -> "SequenceComposition", "sequence-composition"
        | "16d_SequenceCollect" -> "SequenceCollect", "sequence-collect"
        | "16e_SequenceSearch" -> "SequenceSearch", "sequence-search"
        | "16f_SequenceOptions" -> "SequenceOptions", "sequence-options"
        | "16g_SequenceStartup" -> "SequenceStartup", "sequence-startup"
        | "16h_SequenceApplications" -> "SequenceApplications", "sequence-applications"
        | "17_BasicAsync" -> "BasicAsync", "basic-async"
        | "18_AsyncAwait" -> "AsyncAwait", "async-await"
        | "19_AsyncParallel" -> "AsyncParallel", "async-parallel"
        | "20_BasicRegion" -> "BasicRegion", "basic-region"
        | "21_RegionPassing" -> "RegionPassing", "region-passing"
        | "22_RegionEscape" -> "RegionEscape", "region-escape"
        | other -> failwithf "Unknown native sample: %s" other
    let root = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../.."))
    let compiler =
        compilerArgument |> Option.map Path.GetFullPath
        |> Option.defaultValue (Path.Combine(root, "src/bin/Debug/net10.0/Composer"))
    let sample = Path.Combine(root, "samples/console/FidelityHelloWorld", sampleName)
    let work = Path.Combine(root, "test-results/scratch", sampleName + "-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory work |> ignore
    File.Copy(Path.Combine(sample, sourceName + ".clef"), Path.Combine(work, sourceName + ".clef"))
    let additionalSources = if sampleName = "16g_SequenceStartup" then ["StartupFirst.clef"] else []
    for source in additionalSources do
        File.Copy(Path.Combine(sample, source), Path.Combine(work, source))
    File.Copy(Path.Combine(sample, "ExpectedOutput.txt"), Path.Combine(work, "ExpectedOutput.txt"))
    let project = File.ReadAllText(Path.Combine(sample, sourceName + ".fidproj"))
    let copiedProject =
        [ "../../../../../Fidelity.Platform/Environments/Linux/x86_64/Fidelity.Platform.CompilerSurface.fidproj"
          "../../../../../Fidelity.Platform/Profiles/Linux_x86_64_Default/Fidelity.Platform.fidproj" ]
        |> List.fold (fun (text: string) relative ->
            let absolute = Path.GetFullPath(Path.Combine(sample, relative))
            text.Replace(J.text relative |> J.serialize, J.text absolute |> J.serialize)) project
    let projectPath = Path.Combine(work, sourceName + ".fidproj")
    File.WriteAllText(projectPath, copiedProject)
    let expected = File.ReadAllText(Path.Combine(work, "ExpectedOutput.txt")) |> normalized
    let compilerFiles =
        compiler :: (["Composer.dll"; "ClefArena.dll"; "Fidelity.PHG.dll"; "ClefCompilerService.dll"; "Fidelity.PHG.Mlir.dll"]
                     |> List.map (fun name -> Path.Combine(Path.GetDirectoryName compiler, name)))
        |> List.distinct
        |> List.filter File.Exists
        |> List.map (fun path ->
            use stream = File.OpenRead path
            {| path = path; sha256 = Convert.ToHexString(SHA256.HashData stream) |})
    let mutable compileExit = -1
    let mutable verifyExit = -1
    let mutable nativeExit = -1
    let mutable actual = ""
    let mutable failure = ""
    try
        let compiled = Tests.Process.run compiler ["compile"; projectPath; "-k"; "--no-color"] 600000 (Some (Path.Combine(work, "compile.log")))
        compileExit <- compiled.ExitCode
        if compileExit <> 0 then failwithf "Native sample compilation failed (%d)" compileExit
        let layer = if ["20_BasicRegion";"21_RegionPassing";"22_RegionEscape"] |> List.contains sampleName then "07_output.runtime.mlir" else "07_output.mlir"
        let mlir = Path.Combine(work, "targets/intermediates", layer)
        if not (File.Exists mlir) then failwith "Successful compilation omitted retained MLIR"
        let verified = Tests.Process.run "mlir-opt" [mlir; "--verify-each"; "-o"; Path.Combine(work, "verified.mlir")] 60000 (Some (Path.Combine(work, "verify.log")))
        verifyExit <- verified.ExitCode
        if verifyExit <> 0 then failwithf "Stock MLIR verification failed (%d)" verifyExit
        let executable = Path.Combine(work, "targets", outputName)
        let executed = Tests.Process.run executable [] 10000 (Some (Path.Combine(work, "run.log")))
        nativeExit <- executed.ExitCode
        actual <- normalized executed.Output
        if nativeExit <> 0 then failwithf "Native sample failed at exit %d" nativeExit
        if not(matchesExpected sampleName expected actual) then failwith "Native output differs from its expected header, trace lines or results"
    with error -> failure <- error.Message
    let result = {
        Passed = failure = ""; CompileExit = compileExit; VerifyExit = verifyExit
        NativeExit = nativeExit; Failure = failure; ExpectedOutput = expected; ActualOutput = actual }
    File.WriteAllText(Path.Combine(work, "evidence.json"),
        J.object [ "compiler", compilerFiles |> J.list (fun file -> J.object [ "path", J.text file.path; "sha256", J.text file.sha256 ])
                   "sample", J.text sampleName
                   "outputPolicy", J.text (if sampleName="19_AsyncParallel" then "exact header and result suffix; exact permutation of five Computing lines" else "exact output")
                   "result", J.object [ "Passed", J.boolean result.Passed; "CompileExit", J.integer result.CompileExit
                                        "VerifyExit", J.integer result.VerifyExit; "NativeExit", J.integer result.NativeExit
                                        "Failure", J.text result.Failure; "ExpectedOutput", J.text result.ExpectedOutput
                                        "ActualOutput", J.text result.ActualOutput ] ] |> J.pretty)
    printfn "%s %s%s" (if result.Passed then "PASS" else "FAIL") sampleName (if result.Passed then "" else ": " + failure)
    printfn "Evidence: %s" work
    if result.Passed then 0 else 1
