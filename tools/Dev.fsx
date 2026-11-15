open System
open System.IO
open System.Diagnostics

let root = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, ".."))
let workspace = Directory.GetParent(root).FullName
let dependencies = [
    "clef", "src/Compiler/Clef.Compiler.Service.fsproj"
    "Alex", "src/Alex/Alex.fsproj"
    "Fidelity.PSG", "src/Fidelity.PSG/Fidelity.PSG.fsproj"
    "BAREWire", "src/BAREWire.fsproj"
    "Fidelity.Data", "src/Fidelity.Data/Fidelity.Data.fsproj"
    "Thuja", "src/Thuja/Thuja.fsproj"
]

let run executable arguments =
    let info = ProcessStartInfo(executable, WorkingDirectory = root, UseShellExecute = false)
    for argument in arguments do info.ArgumentList.Add argument
    use child = Process.Start info
    child.WaitForExit()
    if child.ExitCode <> 0 then failwithf "%s exited with %d" executable child.ExitCode

let check bootstrap =
    for name, project in dependencies do
        let directory = Path.Combine(workspace, name)
        if not (Directory.Exists directory) && bootstrap then
            run "git" ["clone"; "-c"; "core.longpaths=true"; "https://forge.spkez.dev/FidelityFramework/" + name + ".git"; directory]
        if not (File.Exists(Path.Combine(directory, project))) then
            failwithf "Missing %s. Run: dotnet fsi tools/Dev.fsx -- bootstrap" (Path.Combine(directory, project))
        printfn "Dependency: %s" name
        run "git" ["-C"; directory; "rev-parse"; "HEAD"]
    printfn "Managed dependencies present. Sample checking also needs Fidelity.Platform; native backends require their own tools and target inputs."

let build () =
    check false
    // Match explicit references in Composer/CCS/PSG even on newer SDK patches.
    run "dotnet" ["build"; "src/Composer.fsproj"; "--nologo"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"]

let test () =
    build ()
    run "dotnet" ["fsi"; "tests/Infrastructure/ProofToolDiscoveryTests.fsx"]
    run "dotnet" ["fsi"; "tests/Infrastructure/SysrootPackageTests.fsx"]
    let hostSuite =
        if OperatingSystem.IsWindows() then "tests/Platform/Windows/Suite.fsx"
        elif OperatingSystem.IsLinux() then "tests/Platform/Linux/Suite.fsx"
        else "tests/Infrastructure/HostToolingTests.fsx"
    run "dotnet" ["fsi"; hostSuite]
    run "dotnet" ["fsi"; "tests/Infrastructure/AieToolPathsTests.fsx"]
    run "dotnet" ["fsi"; "tests/Infrastructure/StorageResolverTests.fsx"]
    run "dotnet" ["fsi"; "tests/Infrastructure/NativeLibraryTests.fsx"]
    run "dotnet" ["fsi"; "tests/Infrastructure/NativeLibraryTests.fsx"; "--"; "--missing"]

let configureSolver () =
    let solverName = if OperatingSystem.IsWindows() then "cvc5.exe" else "cvc5"
    let installed =
        if OperatingSystem.IsWindows() then Path.Combine(Environment.GetFolderPath Environment.SpecialFolder.LocalApplicationData, "Clef", "toolchains", "cvc5-1.3.0", "bin")
        else Path.Combine(Environment.GetFolderPath Environment.SpecialFolder.UserProfile, ".local", "toolchains", "cvc5-1.3.0", "bin")
    // Only this driver and its children inherit the added installation directory.
    if File.Exists(Path.Combine(installed, solverName)) then
        Environment.SetEnvironmentVariable("PATH", Environment.GetEnvironmentVariable("PATH") + string Path.PathSeparator + installed)

let harness () =
    build ()
    for project in ["tests/NativeToolFixture/NativeToolFixture.fsproj"; "tests/Infrastructure/ProcessHost/ProcessHost.fsproj"] do
        run "dotnet" ["build"; project; "-p:FSharpCoreImplicitPackageVersion=10.1.401"]
    for script in ["RunnerTests.fsx"; "ParallelRunnerTests.fsx"] do
        run "dotnet" ["fsi"; "tests/regression/" + script]

let downstream () =
    build ()
    configureSolver ()
    run "dotnet" ["fsi"; "../clef/tests/HostTooling/Discovery.fsx"]
    if OperatingSystem.IsWindows() then
        run "dotnet" ["fsi"; "../clef/tests/HostTooling/Windows/Suite.fsx"]
    elif OperatingSystem.IsLinux() then
        run "dotnet" ["fsi"; "../clef/tests/HostTooling/Linux/Suite.fsx"]
    run "dotnet" ["test"; "../clef/tests/Clef.Compiler.Service.Tests/Clef.Compiler.Service.Tests.fsproj"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"; "--filter"; "FullyQualifiedName~SolverEnvironmentCases"]
    for project in ["../Alex/tests/Alex.Tests/Alex.Tests.fsproj"; "../Fidelity.PSG/tests/Fidelity.PSG.Tests/Fidelity.PSG.Tests.fsproj"] do
        run "dotnet" ["test"; project; "-p:FSharpCoreImplicitPackageVersion=10.1.401"]
    for project in ["../BAREWire/tests/BAREWire.Tests.fsproj"; "../Fidelity.Data/test/Fidelity.Data.Tests/Fidelity.Data.Tests.fsproj"] do
        run "dotnet" ["run"; "--project"; project; "-p:FSharpCoreImplicitPackageVersion=10.1.401"]
    run "dotnet" ["test"; "tests/Alex.Tests/Alex.Tests.fsproj"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"; "--filter"; "FullyQualifiedName~canceling a process|FullyQualifiedName~canceled process collection|FullyQualifiedName~output failure preserves|FullyQualifiedName~cvc5 deadline|FullyQualifiedName~host run labels|FullyQualifiedName~indexCastForRange|FullyQualifiedName~StaticStorageValidation"]

let compilerRegressions () =
    configureSolver ()
    let families =
        [ "MemoryAccessCases"; "ArrayConstructionCases"; "NumericPublicationCases"
          "NumericOperationCases"; "LogicalStringByteRangeCases"; "CapturedStringOriginCases"
          "EnvironmentFactoryResultsCases"; "StorageWitnessCases"
          "StringEncodingCases"; "SequenceOwnershipCases"; "SequenceEvaluationCases"; "ClosedCallbackTests"
          "ForeignReferenceTests"
          "IntrinsicWriteCases"
          "CallableApplicationTests"
          "DirectCaptureCarrierTests"
          "RequirementCases"; "Loop"; "CountedLoopCases"; "BoundaryEmissionCases"
          "Platform.Windows"; "ProgramInitialization"; "CallableDispatchCases" ]
    let selection = families |> List.map (fun name -> "FullyQualifiedName~" + name) |> String.concat "|"
    run "dotnet" ["test"; "../clef/tests/Clef.Compiler.Service.Tests/Clef.Compiler.Service.Tests.fsproj"
                  "-p:FSharpCoreImplicitPackageVersion=10.1.401"; "--filter"; selection; "--logger"; "trx"]

let linuxProofTests () =
    if not (OperatingSystem.IsLinux()) then failwith "linux-proof-tests requires a Linux host (use a separate WSL checkout on Windows)."
    configureSolver ()
    let families =
        [ "MemoryWitnessTests"; "WritableStorageTests"; "LiteralStorageArtifactTests"
          "LocalFiniteCellProofTests"; "ProgramInitializationOrderProofTests" ]
    let selection = families |> List.map (fun name -> "FullyQualifiedName~" + name) |> String.concat "|"
    run "dotnet" ["test"; "tests/Alex.Tests/Alex.Tests.fsproj"
                  "-p:FSharpCoreImplicitPackageVersion=10.1.401"; "--filter"; selection; "--logger"; "trx"]

try
    match fsi.CommandLineArgs |> Array.skip 1 |> Array.toList with
    | ["bootstrap"] -> check true
    | ["check"] -> check false
    | ["proof-tools"] -> run "dotnet" ["fsi"; "../clef/tools/InstallSolver.fsx"]
    | ["rocq-tools"; archive; extractor] -> run "dotnet" ["fsi"; "tools/InstallRocq.fsx"; "--"; archive; extractor]
    | ["windows-target-tests"; archive] ->
        configureSolver ()
        Environment.SetEnvironmentVariable("COMPOSER_TEST_KERNEL32", Path.GetFullPath archive)
        run "dotnet" ["test"; "tests/WindowsTarget.Tests/WindowsTarget.Tests.fsproj"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"]
    | ["rocq-tests"] -> run "dotnet" ["test"; "tests/RocqTooling.Tests/RocqTooling.Tests.fsproj"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"]
    | ["llvm-tools"; archive] -> run "dotnet" ["fsi"; "tools/InstallLlvm.fsx"; "--"; archive]
    | ["llvm-tests"] ->
        run "dotnet" ["fsi"; "tests/Infrastructure/LlvmToolingTests.fsx"]
        run "dotnet" ["test"; "tests/Alex.Tests/Alex.Tests.fsproj"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"; "--filter"; "FullyQualifiedName~LlvmHostStorageTests"]
    | ["llvm-library-build"; archive; directory] -> run "dotnet" ["fsi"; "tools/LlvmLibraryBuild.fsx"; "--"; archive; directory]
    | ["sysroot-export"; directory] -> run "dotnet" ["fsi"; "tools/LinuxSysroot.fsx"; "--"; "export"; directory]
    | ["target-tests"; directory] ->
        let directory = Path.GetFullPath directory
        run "dotnet" ["fsi"; "tools/LinuxSysroot.fsx"; "--"; "verify"; directory]
        run "dotnet" ["fsi"; "tests/Infrastructure/SysrootPackageTests.fsx"]
        Environment.SetEnvironmentVariable("COMPOSER_TEST_SYSROOT", directory)
        run "dotnet" ["test"; "tests/LinuxTarget.Tests/LinuxTarget.Tests.fsproj"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"]
    | ["mlir-tools"; archive] ->
        let installer = if OperatingSystem.IsLinux() then "tools/InstallLinuxMlir.fsx" else "tools/InstallMlir.fsx"
        run "dotnet" ["fsi"; installer; "--"; archive]
    | ["mlir-build"; directory] -> run "dotnet" ["fsi"; "tools/MlirBuild.fsx"; "--"; directory]
    | ["mlir-tests"] ->
        configureSolver ()
        run "dotnet" ["fsi"; "tests/Infrastructure/MlirPackageTests.fsx"]
        run "dotnet" ["fsi"; "tests/Infrastructure/MlirToolingTests.fsx"]
        run "dotnet" ["test"; "tests/Alex.Tests/Alex.Tests.fsproj"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"; "--filter"; "FullyQualifiedName~ProofReuse&FullyQualifiedName!~a new project session"]
    | ["harness"] -> harness ()
    | ["linux-boundary-tests"] ->
        if not (OperatingSystem.IsLinux()) then failwith "linux-boundary-tests executes Linux ELF fixtures; use the WSL checkout. Windows PE coverage is windows-target-tests."
        configureSolver ()
        run "dotnet" ["test"; "tests/Alex.Tests/Alex.Tests.fsproj"
                      "-p:FSharpCoreImplicitPackageVersion=10.1.401"; "--filter"; "FullyQualifiedName~EnvironmentArtifactTests"; "--logger"; "trx"]
    | ["alex-analysis"; toolingRoot] ->
        if not (OperatingSystem.IsLinux()) then failwith "alex-analysis requires Linux/WSL for the external leased analyzer."
        let script = Path.Combine(Path.GetFullPath toolingRoot, "tools", "Alex.Analyzers", "analyze-alex.sh")
        if not (File.Exists script) then failwithf "Missing Alex analyzer wrapper: %s" script
        Environment.SetEnvironmentVariable("ALEX_ANALYZER_PROJECT", Path.Combine(workspace, "Alex", "src", "Alex", "Alex.fsproj"))
        run "bash" [script]
    | ["compiler-regressions"] -> compilerRegressions ()
    | ["linux-proof-tests"] -> linuxProofTests ()
    | ["source-tools"] ->
        let directory = Path.Combine(workspace, "Fidelity.Platform")
        if not (Directory.Exists directory) then
            run "git" ["clone"; "-c"; "core.longpaths=true"; "https://forge.spkez.dev/FidelityFramework/Fidelity.Platform.git"; directory]
        run "git" ["-C"; directory; "rev-parse"; "HEAD"]
    | ["source-tests"] ->
        configureSolver ()
        run "dotnet" ["test"; "tests/Alex.Tests/Alex.Tests.fsproj"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"; "--filter"; "FullyQualifiedName~ProofReuse&FullyQualifiedName!~a new project session"]
    | ["downstream"] -> downstream ()
    | ["ccs-tests"] ->
        configureSolver ()
        run "dotnet" ["test"; "../clef/tests/Clef.Compiler.Service.Tests/Clef.Compiler.Service.Tests.fsproj"; "-p:FSharpCoreImplicitPackageVersion=10.1.401"; "--logger"; "trx"]
    | ["build"] -> build ()
    | ["test"] -> test ()
    | ["smoke"] ->
        test ()
        run "dotnet" ["src/bin/Debug/net10.0/Composer.dll"; "--help"]
        run "dotnet" ["src/bin/Debug/net10.0/Composer.dll"; "--version"]
        run "dotnet" ["src/bin/Debug/net10.0/Composer.dll"; "doctor"; "--host-only"]
    | [] | ["--help"] ->
        printfn "Usage: dotnet fsi tools/Dev.fsx -- bootstrap|check|build|test|smoke|proof-tools|source-tools|source-tests|downstream|ccs-tests|compiler-regressions|linux-proof-tests|linux-boundary-tests|harness"
        printfn "Alex combined analyzer (Linux/WSL): alex-analysis <Bozzetto-checkout> (requires its running lease service)"
        printfn "LLVM: llvm-tools <official-archive> | llvm-tests | llvm-library-build <source-archive> <directory>"
        printfn "Windows target: windows-target-tests <x64-kernel32.lib> (see tools/WINDOWS-TARGET.md)"
        printfn "Linux target: sysroot-export <new-directory> | target-tests <exported-sysroot>"
        printfn "Rocq: rocq-tools <official-Windows-installer> <7z-executable> | rocq-tests (see tools/ROCQ.md for WSL)"
        printfn "MLIR: mlir-build <directory> | mlir-tools <reviewed-zip> | mlir-tests"
        printfn "Run from the Composer root so global.json selects the supported SDK. Bootstrap clones missing siblings only; existing checkouts are never reset or updated."
    | _ -> failwith "Unknown command. Use --help."
with error ->
    eprintfn "Contributor tooling: %s" error.Message
    exit 1
