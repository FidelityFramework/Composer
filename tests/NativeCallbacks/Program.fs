module NativeCallbackTests

open System
open System.IO
open System.Security.Cryptography
module J = Core.JsonEncoding

let cases = [
    "CallableArgumentComponents", "CallableArgumentComponents.clef", "callable-argument-components", ["func.call @CallableArgumentComponents.apply"; "func.call @CallableArgumentComponents.make"]
    "MixedDimensionSchemes", "MixedDimensionSchemes.clef", "mixed-dimension-schemes", ["arith.cmpf"]
    "NominalIdentity", "NominalIdentity.clef", "nominal-identity", ["arith.cmpf"]
    "ResultCases", "ResultCases.clef", "result-cases", ["arith.cmpi";"func.call_indirect"]
    "ResultElimination", "ResultElimination.clef", "result-elimination", ["scf.if";"func.call_indirect"]
    "LoopCaptures", "LoopCaptures.clef", "loop-captures", ["scf.while";"func.call_indirect"]
    "RangeLoops", "RangeLoops.clef", "range-loops", ["scf.while";"func.call @RangeLoops.first";"func.call @RangeLoops.last"]
    "ResultCallbacks", "ResultCallbacks.clef", "result-callbacks", ["scf.if";"func.call_indirect"]
    "CountedLoops", "CountedLoops.clef", "counted-loops", ["scf.while";"func.call @CountedLoops.startBound";"func.call @CountedLoops.finishBound"]
    "OptionFolds", "OptionFolds.clef", "option-folds", ["scf.if";"func.call_indirect"]
    "UnitExpressions", "UnitExpressions.clef", "unit-expressions", ["scf.if";"scf.while";"func.call @UnitExpressions.consumeUnit"]
    "OptionIteration", "OptionIteration.clef", "option-iteration", ["scf.if";"func.call_indirect"]
    "CallEffects", "CallEffects.clef", "call-effects", ["func.call_indirect";"scf.if"]
    "OptionAlternatives", "OptionAlternatives.clef", "option-alternatives", ["scf.if";"func.call_indirect"]
    "DirectCaptures", "DirectCaptures.clef", "direct-captures", ["func.call";"func.call_indirect";"scf.if"]
    "OptionDefaultWith", "OptionDefaultWith.clef", "option-default-with", ["scf.if";"func.call_indirect"]
    "OptionDefaults", "OptionDefaults.clef", "option-defaults", ["scf.if";"func.call_indirect"]
    "OptionPartials", "OptionPartials.clef", "option-partials", ["scf.if";"func.call_indirect"]
    "OptionFunctionPayloads", "OptionFunctionPayloads.clef", "option-function-payloads", ["scf.if";"func.call_indirect"]
    "OptionCallbacks", "OptionCallbacks.clef", "option-callbacks", ["scf.if";"func.call_indirect"]
    "OptionEvaluation", "OptionEvaluation.clef", "option-evaluation", ["scf.if";"func.call_indirect"]
    "GenericRecords", "GenericRecords.clef", "generic-records", ["func.call_indirect"]
    "NativeCallbacks", "Main.clef", "native-callbacks", ["func.constant @NativeCallbacks.add";"func.constant @NativeCallbacks.subtract";"func.call_indirect"]
    "CapturedBuffers", "CapturedBuffers.clef", "captured-buffers", ["func.call_indirect";"memref.dim"]
    "CapturedRecords", "CapturedRecords.clef", "captured-records", ["func.call_indirect";"memref.extract_aligned_pointer_as_index"]
    "FunctionSnapshots", "FunctionSnapshots.clef", "function-snapshots", ["func.call_indirect"]
    "FunctionFields", "FunctionFields.clef", "function-fields", ["func.call_indirect"]
    "ListenerEntry", "ListenerEntry.clef", "listener-entry", ["func.constant @__clef_callback_";" : (index, i32) -> ()";"func.call @ListenerEntry.onDone";"func.call_indirect"]
    "IgnoreValues", "IgnoreValues.clef", "ignore-values", ["func.call @IgnoreValues.numeric";"func.call @IgnoreValues.optional";"func.call @IgnoreValues.consumeUnit"]
]

let exactOutputs = Map.ofList ["MixedDimensionSchemes", ""; "NominalIdentity", ""; "CallableArgumentComponents", ""]

let companionSources = Map.ofList ["NominalIdentity", ["NominalIdentityLeft.clef"; "NominalIdentityRight.clef"]]

type CaseObservation = {
    Name: string
    Passed: bool
    Phase: string
    Compilation: string
    NativeExecution: string
    Directory: string
}

let run (args: string array) =
    let toolchain =
        let overrideDirectory = Environment.GetEnvironmentVariable "COMPOSER_NATIVE_TOOLCHAIN_DIR" |> Option.ofObj
        Composer.Hosting.ManagedTools.withOwner (fun owner ->
            let names = Composer.Hosting.NativeToolchain.manifest |> List.map _.Name
            Composer.Hosting.NativeToolchain.verify owner overrideDirectory names)
        |> Result.defaultWith failwith
    let mlirOpt = (toolchain.Tools |> List.find (fun tool -> tool.Name = "mlir-opt")).Path
    let source = __SOURCE_DIRECTORY__
    let root = Path.GetFullPath(Path.Combine(source,"../.."))
    let compiler = if args.Length > 0 then Path.GetFullPath args.[0] else Path.Combine(root,"src/bin/Debug/net10.0/Composer")
    let requested = args |> Array.skip (min 1 args.Length) |> Array.toList
    let selected =
        if requested.IsEmpty then cases
        else
            for name in requested do
                if not (cases |> List.exists (fun (candidate,_,_,_) -> candidate = name)) then
                    failwithf "Unknown native callback case: %s" name
            cases |> List.filter (fun (name,_,_,_) -> List.contains name requested)
    let platform = Path.GetFullPath(Path.Combine(root,"../Fidelity.Platform/Environments/Linux/x86_64"))
    let work = Path.Combine(root,"test-results","scratch","composer-callbacks-fsharp-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory work |> ignore
    printfn "Native callback evidence: %s" work
    let observations = ResizeArray<CaseObservation>()
    for name, file, executable, operations in selected do
        let directory = Path.Combine(work,name)
        Directory.CreateDirectory directory |> ignore
        let mutable phase = "setup"
        let mutable compilation = "not attempted"
        let mutable nativeExecution = "not attempted"
        try
            File.Copy(Path.Combine(source,file), Path.Combine(directory,file))
            for companion in companionSources.TryFind name |> Option.defaultValue [] do
                File.Copy(Path.Combine(source,companion), Path.Combine(directory,companion))
            let mutable project = File.ReadAllText(Path.Combine(source,name + ".fidproj"))
            for binding in ["Fidelity.Platform.CompilerSurface.fidproj";"Fidelity.Pthread.fidproj"] do
                project <- project.Replace("\"../../../Fidelity.Platform/Environments/Linux/x86_64/" + binding + "\"", J.text (Path.Combine(platform,binding)) |> J.serialize)
            let fidproj = Path.Combine(directory,name + ".fidproj")
            File.WriteAllText(fidproj,project)
            phase <- "compile"
            compilation <- "attempted"
            Tests.Process.requireSuccess compiler ["compile";fidproj;"-k";"--no-color"] 600000 (Some (Path.Combine(directory,"compile.log"))) |> ignore
            compilation <- "passed"
            phase <- "callback witness"
            let mlirPath = Path.Combine(directory,"targets/intermediates/10_output.mlir")
            let mlir = File.ReadAllText mlirPath
            for operation in operations do
                if not (mlir.Contains operation) then failwith ("Missing compiler-owned callback operation: " + operation)
            phase <- "MLIR verification"
            Tests.Process.requireSuccess mlirOpt [mlirPath;"--verify-each";"-o";Path.Combine(directory,"verified.mlir")] 60000 (Some (Path.Combine(directory,"verify.log"))) |> ignore
            phase <- "native launch or execution"
            nativeExecution <- "attempted"
            let output = Tests.Process.requireSuccess (Path.Combine(directory,"targets",executable)) [] 10000 (Some (Path.Combine(directory,"run.log")))
            phase <- "native output"
            exactOutputs.TryFind name |> Option.iter (fun expected ->
                if output <> expected then failwithf "%s output mismatch: expected %A, got %A" name expected output)
            nativeExecution <- "passed"
            observations.Add { Name = name; Passed = true; Phase = "complete"; Compilation = compilation; NativeExecution = nativeExecution; Directory = directory }
            printfn "PASS %s" name
        with error ->
            if compilation = "attempted" then compilation <- "failed"
            if nativeExecution = "attempted" then nativeExecution <- "failed"
            File.WriteAllText(Path.Combine(directory,"failure.txt"), error.ToString())
            observations.Add { Name = name; Passed = false; Phase = phase; Compilation = compilation; NativeExecution = nativeExecution; Directory = directory }
            eprintfn "FAIL %s during %s; native execution: %s. Evidence: %s" name phase nativeExecution directory
    let compilerFiles =
        compiler :: (["Composer.dll"; "ClefArena.dll"; "Fidelity.PHG.dll"; "ClefCompilerService.dll"; "Fidelity.PHG.Mlir.dll"]
                     |> List.map (fun name -> Path.Combine(Path.GetDirectoryName compiler, name)))
        |> List.distinct
        |> List.filter File.Exists
        |> List.map (fun path ->
            use stream = File.OpenRead path
            {| path = path; sha256 = Convert.ToHexString(SHA256.HashData stream) |})
    J.object [ "runner", J.text "F# / .NET"
               "toolchainManifestSha256", J.text toolchain.ManifestSha256
               "tools", toolchain.Tools |> J.list (fun tool -> J.object ["name", J.text tool.Name; "path", J.text tool.Path; "version", J.text tool.Version; "sha256", J.text tool.Sha256])
               "compiler", compilerFiles |> J.list (fun file -> J.object [ "path", J.text file.path; "sha256", J.text file.sha256 ])
               "cases", selected |> J.list (fun (name,_,_,_) -> J.text name)
               "outcomes", observations |> Seq.toList |> J.list (fun observation ->
                   J.object [ "name", J.text observation.Name; "passed", J.boolean observation.Passed
                              "phase", J.text observation.Phase; "compilation", J.text observation.Compilation
                              "nativeExecution", J.text observation.NativeExecution; "directory", J.text observation.Directory ])
               "passed", J.integer (observations |> Seq.filter _.Passed |> Seq.length)
               "mlirVerifier", J.text "mlir-opt --verify-each" ]
    |> J.pretty |> fun json -> File.WriteAllText(Path.Combine(work,"evidence.json"), json)
    printfn "%d/%d fresh hosted executables passed. Evidence: %s" (observations |> Seq.filter _.Passed |> Seq.length) observations.Count work
    if observations |> Seq.forall _.Passed then 0 else 1

[<EntryPoint>]
let main args =
    try run args
    with error ->
        eprintfn "Native callback runner setup/evidence failure: %s" (error.ToString())
        1
