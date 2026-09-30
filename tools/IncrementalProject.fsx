// Run after `dotnet build src/Composer.fsproj --no-restore` from Composer.
#I "../src/bin/Debug/net10.0"
#r "Fidelity.PSG.dll"
#r "Alex.dll"
#r "Clef.Compiler.Service.dll"
#r "Composer.dll"

open System
open System.Threading
open Core.CompilationOrchestrator

let arguments = fsi.CommandLineArgs |> Array.skip 1
if arguments.Length <> 2 then
    eprintfn "Usage: dotnet fsi tools/IncrementalProject.fsx PROJECT.fidproj SESSION_DIRECTORY"
    exit 2

let options =
    { ProjectPath = arguments[0]; OutputPath = None; ArtifactsDirectory = None
      TargetTriple = None; NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
      KeepIntermediates = false; PruneIntermediates = false; EmitMLIROnly = false; EmitLLVMOnly = false
      Verbose = false; ShowTiming = false; TreatWarningsAsErrors = false; Deploy = false }

let await (work: System.Threading.Tasks.Task<_>) = work.GetAwaiter().GetResult()
let main () =
    use session = new ProjectSession(options, arguments[1])
    let mutable pending = None
    let mutable running = true
    printfn "Commands: reserve (before editing), build, run, status, quit"
    while running do
        if not Console.IsInputRedirected then printf "project> "
        match Console.ReadLine() with
        | null | "quit" -> running <- false
        | "reserve" ->
            pending <- Some(session.Reserve("editor-change"))
            printfn "Reserved: the previous executable is no longer current. Apply the edit, then build."
        | "build" ->
            let ticket = pending |> Option.defaultWith (fun () -> session.Reserve("disk-build"))
            pending <- None
            match session.BuildAsync(ticket, CancellationToken.None) |> await with
            | Error reason -> eprintfn "Refused: %s" reason
            | Ok accepted ->
                printfn "Accepted generation %d; sources %s" accepted.Generation accepted.SourceVersion
                printfn "Witnesses changed=%d retained=%d retired=%d; objects compiled=%d reused=%d retired=%d"
                    accepted.Witnesses.Changed.Length accepted.Witnesses.Retained.Length accepted.Witnesses.Retired.Length
                    accepted.CompiledObjects.Length accepted.ReusedObjects.Length accepted.RetiredObjects.Length
                printfn "Artifact: %s\nObject manifest: %s" accepted.ArtifactPath accepted.ObjectManifest
        | "run" ->
            match session.RunCurrentAsync([], CancellationToken.None) |> await with
            | Error reason -> eprintfn "Refused: %s" reason
            | Ok executed ->
                Console.Out.Write executed.StandardOutput
                Console.Error.Write executed.StandardError
                printfn "[generation %d exit %d]" executed.Generation executed.ExitCode
        | "status" -> printfn "%s" (IO.File.ReadAllText session.ManifestPath)
        | command -> eprintfn "Unknown command: %s" command

main ()
