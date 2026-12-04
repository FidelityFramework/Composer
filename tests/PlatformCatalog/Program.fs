module PlatformCatalogTests

open System
open System.IO
open ClefCompilerService.ProjectService

/// Resolve the real catalogue with ClefCompilerService's manifest and dependency loader.
/// Optional arguments add consumer manifests from sibling repositories.
[<EntryPoint>]
let main args =
    let platform = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform")).Replace('\\', '/')
    let manifests =
        Seq.append (Directory.EnumerateFiles(platform, "*.fidproj", SearchOption.AllDirectories)) args
        |> Seq.map (fun p -> Path.GetFullPath(p).Replace('\\', '/'))
        |> Seq.filter (fun path ->
            [ "/targets/"; "/obj/"; "/bin/"; "/worktrees/"; "/.git/"; "/.claude/"; "/.codex/" ]
            |> List.exists path.Contains |> not)
        |> Seq.distinct
        |> Seq.sort
        |> Seq.toList
    let failures = ResizeArray<string>()
    let mutable sourceCount = 0
    for manifest in manifests do
        match resolveProjectInputs manifest with
        | Error error -> failures.Add(sprintf "%s: %s" manifest error)
        | Ok resolved ->
            let normSources = resolved.SourcePaths |> List.map (fun s -> Path.GetFullPath(s).Replace('\\', '/'))
            sourceCount <- sourceCount + normSources.Length
            if normSources.Length <> (normSources |> List.distinct |> List.length) then
                failures.Add(sprintf "%s: repeated source declaration identity" manifest)
            for source in normSources do
                if not (File.Exists source) then failures.Add(sprintf "%s: missing source %s" manifest source)
                if source.StartsWith(platform + "/", StringComparison.OrdinalIgnoreCase) && Path.GetExtension source <> ".clef" then
                    failures.Add(sprintf "%s: platform production source is not Clef: %s" manifest source)
    if failures.Count > 0 then
        failures |> Seq.iter (eprintfn "%s")
        eprintfn "%d of %d catalogue/consumer manifests failed resolution" failures.Count manifests.Length
        1
    else
        printfn "%d catalogue/consumer manifests resolved; %d source references retain unique identities within each closure" manifests.Length sourceCount
        0
