/// Exact disk inputs surrounding a fresh project check. This is a freshness
/// receipt, never a source-semantic fingerprint or permission to reuse proof.
module Core.ProjectInputs

open System
open System.IO
open System.Text
open System.Security.Cryptography
open Clef.Compiler.Project
module J = Core.JsonEncoding

type FileReceipt = { Path: string; Sha256: string; TextSha256: string }
type Snapshot = private {
    Identity: string
    ProjectPath: string
    Files: FileReceipt list
    Sources: string list
    Options: FidprojOptions
    Archives: Core.Types.Pipeline.NativeArchiveInput list
}

let private hash (bytes: byte array) = SHA256.HashData bytes |> Convert.ToHexString
let private textHash (text: string) = Encoding.UTF8.GetBytes text |> hash
let private normalize (path: string) = Path.GetFullPath(path).Replace('\\', '/')
let private receipt path =
    let bytes = File.ReadAllBytes path
    use input = new MemoryStream(bytes, false)
    use reader = new StreamReader(input, Encoding.UTF8, true)
    { Path = path; Sha256 = hash bytes; TextSha256 = reader.ReadToEnd() |> textHash }

let identity snapshot = snapshot.Identity
let archives snapshot = snapshot.Archives
let dependencies snapshot =
    (snapshot.Files |> List.map _.Path) @ (snapshot.Archives |> List.map _.Path) |> List.distinct

/// An artifact-input observation, not a changed source claim. The expected
/// digest belongs to the checked snapshot; None records a missing/unreadable file.
type ArchiveChange = { Path: string; ExpectedSha256: string; ObservedSha256: string option }

/// Watch only explicitly selected files, including archives inside ignored
/// artifact directories. Events acquire bytes; timestamps grant no authority.
let internal watchArchives snapshot changed : Result<IDisposable, string> =
    let watchers = ResizeArray<FileSystemWatcher>()
    try
        for archive in snapshot.Archives do
            let observe () =
                let actual = try Some(File.ReadAllBytes archive.Path |> hash) with _ -> None
                if actual |> Option.forall (fun digest -> not (String.Equals(digest, archive.Sha256, StringComparison.OrdinalIgnoreCase))) then
                    changed { Path = archive.Path; ExpectedSha256 = archive.Sha256; ObservedSha256 = actual }
            let watcher = new FileSystemWatcher(Path.GetDirectoryName archive.Path, Path.GetFileName archive.Path)
            watchers.Add watcher
            watcher.NotifyFilter <- NotifyFilters.FileName ||| NotifyFilters.LastWrite ||| NotifyFilters.Size
            watcher.Changed.Add(fun _ -> observe ())
            watcher.Created.Add(fun _ -> observe ())
            watcher.Deleted.Add(fun _ -> observe ())
            watcher.Renamed.Add(fun _ -> observe ())
            watcher.Error.Add(fun _ -> observe ())
            watcher.EnableRaisingEvents <- true
            // Close the capture/subscription race using the same byte owner.
            observe ()
        Ok { new IDisposable with member _.Dispose() = for watcher in watchers do watcher.Dispose() }
    with ex ->
        let cleanupErrors = ResizeArray<string>()
        for watcher in watchers do
            try watcher.Dispose()
            with cleanupEx -> cleanupErrors.Add cleanupEx.Message
        let suffix = if cleanupErrors.Count = 0 then "" else "; watcher cleanup failed: " + String.concat "; " cleanupErrors
        Error ("Archive watcher initialization refused: " + ex.Message + suffix)

let capture projectPath =
    try
        let projectPath = normalize projectPath
        FidprojLoader.load projectPath
        |> Result.bind (fun options ->
            SourceResolver.getSourcesAndLibraries options
            |> Result.mapError SourceResolutionError.format
            |> Result.bind (fun resolved ->
                let rec manifests seen (options: FidprojOptions) : Result<Set<string>, string> =
                    let path = normalize options.ProjectPath

                    if Set.contains path seen then
                        Ok seen
                    else
                        let dependencies =
                            (options.Dependencies |> List.choose _.Path)
                            @ (options.AlloyPath |> Option.toList)
                            @ (options.PlatformPath |> Option.toList)
                            |> List.map normalize
                            |> List.distinct

                        let rec foldDeps state = function
                            | [] -> Ok state
                            | dependency :: rest ->
                                if Set.contains dependency state then
                                    foldDeps state rest
                                else
                                    FidprojLoader.load dependency
                                    |> Result.bind (manifests state)
                                    |> Result.bind (fun next -> foldDeps next rest)
                        foldDeps (Set.add path seen) dependencies

                manifests Set.empty options
                |> Result.bind (fun manifestSet ->
                    let sources = resolved.SourcePaths |> List.map normalize

                    let files =
                        Set.union (Set.ofList sources) manifestSet
                        |> Set.toList
                        |> List.map receipt

                    BackEnd.LLVM.Codegen.resolveArchives resolved.LinkedLibraries options.LinkedArchives
                    |> Result.map (fun archives ->
                        // Lengths frame arbitrary paths and lists without printer truncation.
                        let frame (values: string list) =
                            values
                            |> List.map (fun value -> string value.Length + ":" + value)
                            |> String.concat ""

                        let components =
                            [
                                "project-inputs-v1"
                                projectPath
                                frame sources
                                files |> List.map (fun file -> frame [ file.Path; file.Sha256 ]) |> frame
                            ]

                        let identity =
                            (if archives.IsEmpty then
                                 components
                             else
                                 "project-inputs-archives-v1" :: components
                                 @ [
                                     archives
                                     |> List.map (fun input -> frame [ input.Library; input.Path; input.Sha256 ])
                                     |> frame
                                 ])
                            |> frame
                            |> textHash

                        {
                            Identity = identity
                            ProjectPath = projectPath
                            Files = files
                            Sources = sources
                            Options =
                                { options with
                                    LinkedLibraries = resolved.LinkedLibraries
                                }
                            Archives = archives
                        }))))
        |> Result.mapError (fun msg -> "Project input snapshot refused: " + msg)
    with error ->
        Error("Project input snapshot refused: " + error.Message)

let validateCurrent snapshot =
    capture snapshot.ProjectPath
    |> Result.bind (fun actual ->
        if actual = snapshot then Ok ()
        else Error "Project sources, dependencies, or manifests changed during this build; reserve and build a new generation")

/// Check the contents the checker actually read, not just the files left on disk.
let validateChecked snapshot (project: ProjectCheckResult) =
    let observed = project.SourceFiles |> List.map (fun (path, text) -> normalize path, textHash text)
    let byPath = snapshot.Files |> List.map (fun file -> file.Path, file.TextSha256) |> Map.ofList
    let expected = snapshot.Sources |> List.map (fun path -> path, byPath[path])
    // Metadata can change and be restored while its parsed options happen to
    // compare equal. Validate the actual loader reads, not only today's disk.
    // A map alone would silently discard duplicate, contradictory receipts.
    let readInputs = project.InputFiles |> List.map (fun (path, text) -> normalize path, textHash text)
    let inputMap = Map.ofList readInputs
    if project.Options <> snapshot.Options || observed <> expected ||
       inputMap.Count <> readInputs.Length || inputMap <> byPath then
        Error "Fresh checker inputs disagree with the reserved source snapshot"
    else validateCurrent snapshot

let write path snapshot =
    let receipt (file: FileReceipt) =
        J.object [ "Path", J.text file.Path; "Sha256", J.text file.Sha256; "TextSha256", J.text file.TextSha256 ]
    let archive (input: Core.Types.Pipeline.NativeArchiveInput) =
        J.object ["Library",J.text input.Library;"Path",J.text input.Path;"Sha256",J.text input.Sha256]
    J.object [ "schema", J.integer 1; "sourceVersion", J.text snapshot.Identity; "project", J.text snapshot.ProjectPath
               "sourcesInCheckOrder", J.list J.text snapshot.Sources; "files", J.list receipt snapshot.Files
               "archives", J.list archive snapshot.Archives ]
    |> J.pretty |> fun text -> File.WriteAllText(path, text)
