module PlatformCompositionTests

open System
open System.IO
open ClefCompilerService.CompilerTypes
open ClefCompilerService.FidprojLoader
open ClefCompilerService.ProjectService

let repos = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../.."))
let metadata = Path.Combine(repos, "BAREWire/src/BAREWire.PlatformMetadata.fidproj").Replace('\\', '/')
let fullBarewire = Path.Combine(repos, "BAREWire/src/BAREWire.fidproj").Replace('\\', '/')
let work = Path.Combine(Path.GetTempPath(), "composer-platform-composition-" + Guid.NewGuid().ToString("N"))

let require condition message = if not condition then failwith message

let write (relative: string) (text: string) =
    let path = Path.Combine(work, relative)
    Directory.CreateDirectory(Path.GetDirectoryName path) |> ignore
    File.WriteAllText(path, text)
    path.Replace('\\', '/')

let package name sources dependencies extra =
    let quoted = sources |> List.map (sprintf "\"%s\"") |> String.concat ", "
    let deps = dependencies |> List.map (fun (n, p: string) -> sprintf "%s = { path = \"%s\" }" n (p.Replace('\\', '/'))) |> String.concat "\n"
    sprintf "[package]\nname = \"%s\"\n[compilation]\ntarget = \"library\"\n[build]\noutput_kind = \"library\"\nsources = [%s]\n[dependencies]\n%s\n%s" name quoted deps extra

let resolve path =
    resolveProjectInputs path |> function Ok v -> v | Error e -> failwith e

let check path =
    checkProjectWithManifest path |> function Ok v -> v | Error e -> failwith e

let clean (project: ProjectCheckResult) =
    let projDir = Path.GetFullPath(project.Manifest.ProjectDirectory).Replace('\\', '/')
    let ownedErrors =
        [ for i = 0 to project.Check.DiagCount - 1 do
            let d = project.Check.Diagnostics.[i]
            let isOwned =
                d.FileIndex >= 0 && d.FileIndex < project.Check.FileNames.Length &&
                Path.GetFullPath(project.Check.FileNames.[d.FileIndex]).Replace('\\', '/').StartsWith(projDir, StringComparison.OrdinalIgnoreCase)
            if isOwned && d.Severity = CompilerSeverity.Error then
                yield sprintf "CCS%04d at node %d" d.Code d.NodeId ]
    require ownedErrors.IsEmpty (String.concat "\n" ownedErrors)

let tests = ResizeArray<string * (unit -> unit)>()
let test name body = tests.Add(name, body)

do
    test "diamond-source-and-link-identity" (fun () ->
        let shared = write "diamond/Shared.clef" "module Shared\nlet value = 1\n"
        let sharedProject = write "diamond/Shared.fidproj" (package "Shared" ["Shared.clef"] [] "[link]\nlibraries = [\"c\"]\n")
        let branch name =
            write ("diamond/" + name + ".clef") (sprintf "module %s\nlet value = Shared.value\n" name) |> ignore
            write ("diamond/" + name + ".fidproj") (package name [name + ".clef"] ["shared", sharedProject] "")
        let a, b = branch "A", branch "B"
        write "diamond/App.clef" "module App\nlet value = A.value + B.value\n" |> ignore
        let app = write "diamond/App.fidproj" (package "App" ["App.clef"] ["a", a; "b", b] "[link]\nlibraries = [\"c\", \"m\"]\n")
        let resolved = resolve app
        let normPaths = resolved.SourcePaths |> List.map (fun p -> p.Replace('\\', '/'))
        require (normPaths |> List.filter (fun p -> String.Equals(p, shared, StringComparison.OrdinalIgnoreCase)) |> List.length = 1) "Diamond compiled shared source twice"
        require (normPaths |> List.map Path.GetFileName = ["Shared.clef"; "A.clef"; "B.clef"; "App.clef"]) "Dependency order changed"
        require (resolved.LinkedLibraries = ["c"; "m"]) "Link identities changed"
        check app |> clean
        checkResolvedInputs resolved |> clean)

    test "normalized-overlapping-source-identity" (fun () ->
        write "overlap/Shared.clef" "module Shared\nlet value = 1\n" |> ignore
        let a = write "overlap/A.fidproj" (package "A" ["Shared.clef"] [] "")
        let b = write "overlap/B.fidproj" (package "B" ["./Shared.clef"] [] "")
        write "overlap/App.clef" "module App\nlet value = Shared.value\n" |> ignore
        let app = write "overlap/App.fidproj" (package "App" ["Shared.clef"; "App.clef"] ["a", a; "b", b] "")
        require ((resolve app).SourcePaths.Length = 2) "Normalized source paths were compiled more than once"
        check app |> clean)

    for name, child in ["self-cycle", false; "mutual-cycle", true] do
        test name (fun () ->
            let aPath = Path.Combine(work, name, "A.fidproj").Replace('\\', '/')
            let bPath = if child then Path.Combine(work, name, "B.fidproj").Replace('\\', '/') else aPath
            let a = write (name + "/A.fidproj") (package "A" [] ["b", bPath] "")
            if child then write (name + "/B.fidproj") (package "B" [] ["a", aPath] "") |> ignore
            match resolveProjectInputs a with
            | Error text -> require (text.Contains("Circular dependency", StringComparison.OrdinalIgnoreCase)) ("Expected circular dependency error, got: " + text)
            | Ok _ -> failwith "Project accepted a dependency cycle"
            match checkProjectWithManifest a with
            | Error text -> require (text.Contains("Circular dependency", StringComparison.OrdinalIgnoreCase)) "Project loader hid the dependency cycle"
            | Ok _ -> failwith "Project checked a cycle")

    if File.Exists metadata && File.Exists fullBarewire then
        for name, deps in ["barewire-metadata-first", ["a", metadata; "b", fullBarewire]; "barewire-full-first", ["a", fullBarewire; "b", metadata]] do
            test name (fun () ->
                write (name + "/Main.clef") "module App\nlet value = 1\n" |> ignore
                let app = write (name + "/App.fidproj") (package "App" ["Main.clef"] deps "")
                let sources = (resolve app).SourcePaths |> List.map (fun p -> p.Replace('\\', '/'))
                require (List.distinct sources = sources) "BAREWire source ownership duplicates declarations"
                require (sources |> List.filter (fun p -> p.EndsWith("/Platform/Description.fs", StringComparison.OrdinalIgnoreCase)) |> List.length = 1) "BAREWire description source lost its identity"
                check app |> clean)

    test "pooled-check-matches-fresh-check" (fun () ->
        write "pooled/Lib.clef" "module Lib\nlet add a b = a + b\n" |> ignore
        write "pooled/App.clef" "module App\n[<EntryPoint>]\nlet main _ = Lib.add 20 22\n" |> ignore
        let app = write "pooled/App.fidproj" (package "PooledApp" ["Lib.clef"; "App.clef"] [] "")
        let resolved = resolve app
        let fresh = checkResolvedInputs resolved
        let ws = ClefCompilerService.NativeTypeChecker.CompilerWorkspace(512)
        let pooled = checkResolvedInputsPooled ws resolved
        require (fresh.Check.Revision.TotalNodeCount = pooled.Check.Revision.TotalNodeCount) "Pooled node count diverged"
        require (fresh.Check.DiagCount = pooled.Check.DiagCount) "Pooled diag count diverged")

[<EntryPoint>]
let main _ =
    Directory.CreateDirectory work |> ignore
    try
        for name, body in tests do
            body ()
            printfn "PASS %s" name
        printfn "%d platform composition tests passed" tests.Count
        0
    finally
        try Directory.Delete(work, true) with _ -> ()
