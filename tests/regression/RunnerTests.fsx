#load "RunnerCore.fsx"

open System
open System.IO
open System.Threading
open RunnerCore

// Focused tests of the oracle harness. No Composer build or sample compilation.
let work = Path.Combine(Path.GetTempPath(), "composer-regression-runner-" + Guid.NewGuid().ToString("N"))
Directory.CreateDirectory work |> ignore
let check condition message = if not condition then failwith message
let fixture name (scenario: string) =
    let source = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../NativeToolFixture/bin/Debug/net10.0"))
    let directory = Path.Combine(work, name)
    Directory.CreateDirectory directory |> ignore
    for file in Directory.GetFiles source do
        File.Copy(file, Path.Combine(directory, Path.GetFileName file))
    File.WriteAllText(Path.Combine(directory, "scenario.txt"), scenario)
    Path.Combine(directory, if OperatingSystem.IsWindows() then "NativeToolFixture.exe" else "NativeToolFixture")

let sample = {
    Name = "oracle"; ProjectFile = "unused.fidproj"; BinaryName = "unused"
    StdinFile = None; ExpectedOutput = "expected\n"; TimeoutSeconds = 2; CompileTimeoutSeconds = 2
    Skip = false; SkipReason = None }
let config = { SamplesRoot = work; CompilerPath = "unused"; DefaultTimeoutSeconds = 2; PruneIntermediates = false }
Directory.CreateDirectory(Path.Combine(work, sample.Name)) |> ignore

let report result = {
    RunId = "harness-test"; ManifestPath = "unused"; CompilerPath = "unused"
    StartTime = DateTime.UtcNow; EndTime = DateTime.UtcNow; Results = [result] }

try
    let manifest = Path.Combine(work, "timeouts.toml")
    let manifestText compileTimeout =
        "[config]\nsamples_root = \".\"\ncompiler = \"unused\"\ndefault_timeout_seconds = 7\n"
        + "[[samples]]\nname = \"defaults\"\n"
        + "[[samples]]\nname = \"separate\"\ntimeout_seconds = 1\n" + compileTimeout + "\n"
    File.WriteAllText(manifest, manifestText "compile_timeout = 4")
    let _, deadlines = loadManifest manifest
    check (deadlines[0].TimeoutSeconds = 7 && deadlines[0].CompileTimeoutSeconds = 7) "Default deadlines were not inherited."
    check (deadlines[1].TimeoutSeconds = 1 && deadlines[1].CompileTimeoutSeconds = 4) "Compile-only deadline changed or was ignored."
    File.WriteAllText(manifest, manifestText "")
    let _, inherited = loadManifest manifest
    check (inherited[1].CompileTimeoutSeconds = 1) "A missing compile deadline must inherit the sample deadline."
    for invalid in ["0"; "-1"; "2147483647"; "\"slow\""] do
        File.WriteAllText(manifest, manifestText ("compile_timeout = " + invalid))
        let rejected =
            try loadManifest manifest |> ignore; false
            with ex -> ex.Message.Contains "Manifest compile_timeout"
        check rejected ("Invalid compile deadline was accepted: " + invalid)
    let slowCompiler = fixture "slow compiler" "slow-compiler"
    let bounded = { sample with TimeoutSeconds = 1; CompileTimeoutSeconds = 4 }
    let _, compiled, _ = compileSamplePhaseAsync { config with CompilerPath = slowCompiler } None bounded |> fun pending -> pending.GetAwaiter().GetResult()
    match compiled with
    | CompileSuccess _ -> ()
    | result -> failwithf "Compilation used the runtime deadline: %A" result
    let slowBinary = fixture "slow native" "slow"
    let timed = runBinaryPhase config (bounded, CompileSuccess 0L, Some slowBinary)
    match timed.RunResult with
    | Some (RunTimeout 1000) -> ()
    | result -> failwithf "Compile allowance leaked into the native deadline: %A" result
    printfn "PASS manifest compile and runtime deadlines are independent and bounded"

    let succeeds = fixture "matching output" "success"
    let successful = runBinaryPhase config (sample, CompileSuccess 0L, Some succeeds)
    check (didPass (report successful)) "Matching stdout with exit zero must pass."

    let fails = fixture "matching output but failure" "failure"
    let failure = runBinaryPhase config (sample, CompileSuccess 0L, Some fails)
    match failure.RunResult with
    | Some (RunFailed (7, "expected\n", "native failure\n", _)) -> ()
    | result -> failwithf "Nonzero native exit was not preserved: %A" result
    check (not (didPass (report failure))) "Matching output must not hide a native failure."
    printfn "PASS matching stdout requires a zero native exit"

    let invalid = Path.Combine(work, "invalid executable")
    File.WriteAllText(invalid, "not an executable")
    let launchFailure = runBinaryPhase config (sample, CompileSuccess 0L, Some invalid)
    match launchFailure.RunResult with
    | Some (RunFailed (-1, _, _, _)) -> ()
    | result -> failwithf "Launch failure was mislabeled: %A" result
    printfn "PASS launch failure is distinct from timeout"

    // Both pipes exceed their typical capacity. Neither stream can be read only
    // after waiting for exit, or only after the other stream reaches EOF.
    let writes = fixture "large streams" "large"
    match runProcess writes [] work None 5000 |> fst with
    | Completed (0, stdout, stderr) ->
        check (stdout = String.replicate 10000 "stdout0123456789\n") "Stdout was truncated."
        check (stderr = String.replicate 10000 "stderr0123456789\n") "Stderr was truncated."
    | result -> failwithf "Concurrent stream drainage failed: %A" result
    printfn "PASS both redirected streams drain concurrently"

    let marker = Path.Combine(work, "surviving descendant")
    let hangs = fixture "holds both pipes" "descendant"
    let timeout, elapsed = runProcess hangs [marker] work None 200
    match timeout with
    | Timeout 200 -> check (elapsed < 2000L) "Timeout did not bound the process run."
    | result -> failwithf "Expected timeout while both pipes remained open: %A" result
    // A surviving descendant would create the file after its sleep completes.
    Thread.Sleep 2200
    check (not (File.Exists marker)) "The timed-out process left a descendant running."
    printfn "PASS held-open stdout/stderr time out and descendants are terminated"

    let orphanMarker = Path.Combine(work, "orphan")
    let orphan = fixture "exited parent" "orphan"
    match runProcess orphan [orphanMarker] work None 1000 |> fst with
    | Timeout 1000 -> ()
    | result -> failwithf "Orphan holding inherited pipes escaped the deadline: %A" result
    check (File.Exists(orphanMarker + ".ready")) "Orphan fixture never started its descendant."
    Thread.Sleep 2200
    check (not (File.Exists orphanMarker)) "A descendant survived its exited parent and job cleanup."
    printfn "PASS descendants remain owned after their parent exits"

    let noInput = fixture "does not read stdin" "slow"
    let inputTimeout, inputElapsed = runProcess noInput [] work (Some (String.replicate 1048576 "x")) 200
    match inputTimeout with
    | Timeout 200 -> check (inputElapsed < 2000L) "Blocked stdin escaped the process deadline."
    | result -> failwithf "Expected timeout for blocked stdin: %A" result
    printfn "PASS blocked stdin shares the timeout"

    let argumentEcho = fixture "argument boundaries" "arguments"
    match runProcess argumentEcho ["path with spaces"; "$(literal)"] work None 2000 |> fst with
    | Completed (0, "2\npath with spaces\n$(literal)\n", "") -> ()
    | result -> failwithf "Process arguments lost their boundaries: %A" result
    printfn "PASS argument lists preserve spaces and literal shell syntax"

    let samples = [sample; { sample with Name = "another-oracle" }]
    check (selectSamples ["oracle"] samples = Ok samples) "Existing substring selection changed."
    for targets in [["missing"]; ["oracle"; "missing"]] do
        match selectSamples targets samples with
        | Error message -> check (message.Contains "missing") "Selection error lost the unmatched filter."
        | Ok selected -> failwithf "Unmatched filter selected an apparent passing run: %A" selected
    match selectSamples [] [] with
    | Error _ -> ()
    | Ok _ -> failwith "An empty manifest must not pass."
    printfn "PASS every requested sample filter must match"

    let runner = Path.Combine(__SOURCE_DIRECTORY__, "Runner.fsx")
    match runProcess "dotnet" ["fsi"; runner; "--"; "--sample"; "__missing_oracle__"] work None 20000 |> fst with
    | Completed (1, stdout, stderr) ->
        check (stderr.Contains "No manifest sample matches") "Runner failed for the wrong reason."
        check (not (stdout.Contains "Building compiler")) "An unmatched filter started a compiler build."
    | result -> failwithf "Runner did not propagate its failure as process exit 1: %A" result
    match runProcess "dotnet" ["fsi"; runner; "--"; "--help"] work None 20000 |> fst with
    | Completed (0, stdout, _) -> check (stdout.Contains "--sample") "Runner help was not executed."
    | result -> failwithf "Runner help did not exit successfully: %A" result
    printfn "PASS real CLI failure and success exit codes propagate"
    printfn "All regression harness tests passed."
finally
    Directory.Delete(work, true)
