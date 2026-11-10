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
            run "git" ["clone"; "https://forge.spkez.dev/FidelityFramework/" + name + ".git"; directory]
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
    run "dotnet" ["fsi"; "tests/Infrastructure/HostToolingTests.fsx"]
    run "dotnet" ["fsi"; "tests/Infrastructure/StorageResolverTests.fsx"]
    run "dotnet" ["fsi"; "tests/Infrastructure/NativeLibraryTests.fsx"]
    run "dotnet" ["fsi"; "tests/Infrastructure/NativeLibraryTests.fsx"; "--"; "--missing"]

try
    match fsi.CommandLineArgs |> Array.skip 1 |> Array.toList with
    | ["bootstrap"] -> check true
    | ["check"] -> check false
    | ["build"] -> build ()
    | ["test"] -> test ()
    | ["smoke"] ->
        build ()
        test ()
        run "dotnet" ["src/bin/Debug/net10.0/Composer.dll"; "--help"]
        run "dotnet" ["src/bin/Debug/net10.0/Composer.dll"; "--version"]
        run "dotnet" ["src/bin/Debug/net10.0/Composer.dll"; "doctor"; "--host-only"]
    | [] | ["--help"] ->
        printfn "Usage: dotnet fsi tools/Dev.fsx -- bootstrap|check|build|test|smoke"
        printfn "Run from the Composer root so global.json selects the supported SDK. Bootstrap clones missing siblings only; existing checkouts are never reset or updated."
    | _ -> failwith "Unknown command. Use --help."
with error ->
    eprintfn "Contributor tooling: %s" error.Message
    exit 1
