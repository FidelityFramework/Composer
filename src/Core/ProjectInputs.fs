/// Exact inputs to the checked project and deterministic SHA-256 snapshot identity.
/// Uses `ClefCompilerService.ProjectService.resolveProjectInputs` directly (zero legacy CCS).
module Core.ProjectInputs

open System
open System.IO
open System.Text
open System.Security.Cryptography
open ClefCompilerService.FidprojLoader
open ClefCompilerService.ProjectService
module J = Core.JsonEncoding

type FileReceipt = { Path: string; Sha256: string; TextSha256: string }

type Snapshot = private {
    Identity: string
    ProjectPath: string
    Files: FileReceipt list
    Sources: string list
    Manifest: FidprojManifest
    Resolved: ResolvedProjectInputs
    Archives: Core.Types.Pipeline.NativeArchiveInput list
}

let private hash (bytes: byte array) = SHA256.HashData bytes |> Convert.ToHexString
let private textHash (text: string) = Encoding.UTF8.GetBytes text |> hash
let private normalize (path: string) = Path.GetFullPath(path).Replace('\\', '/')

let private receiptFromBytes (path: string) (bytes: byte[]) : FileReceipt =
    let rawHash = hash bytes
    let txtHash =
        if bytes.Length >= 3 && bytes.[0] = 0xEFuy && bytes.[1] = 0xBBuy && bytes.[2] = 0xBFuy then
            use input = new MemoryStream(bytes, false)
            use reader = new StreamReader(input, Encoding.UTF8, true)
            reader.ReadToEnd() |> textHash
        else
            rawHash
    { Path = path; Sha256 = rawHash; TextSha256 = txtHash }

let private receipt path =
    receiptFromBytes path (File.ReadAllBytes path)

let identity snapshot = snapshot.Identity
let archives snapshot = snapshot.Archives
let resolved snapshot = snapshot.Resolved
let dependencies snapshot =
    (snapshot.Files |> List.map _.Path) @ (snapshot.Archives |> List.map _.Path) |> List.distinct

type ArchiveChange = { Path: string; ExpectedSha256: string; ObservedSha256: string option }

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
            observe ()
        Ok { new IDisposable with member _.Dispose() = for watcher in watchers do watcher.Dispose() }
    with ex ->
        let cleanupErrors = ResizeArray<string>()
        for watcher in watchers do
            try watcher.Dispose()
            with cleanupEx -> cleanupErrors.Add cleanupEx.Message
        let suffix = if cleanupErrors.Count = 0 then "" else "; watcher cleanup failed: " + String.concat "; " cleanupErrors
        Error ("Archive watcher initialization refused: " + ex.Message + suffix)

let capture (projectPath: string) : Result<Snapshot, string> =
    try
        let projectPath = normalize projectPath
        resolveProjectInputs projectPath
        |> Result.bind (fun resolved ->
            let sources = resolved.SourcePaths |> List.map normalize
            let manifests = resolved.ManifestPaths |> List.map normalize
            let byPath = System.Collections.Generic.Dictionary<string, byte[]>(StringComparer.OrdinalIgnoreCase)
            for u in resolved.SourceUnits do
                byPath.[normalize u.FileName] <- u.Bytes
            let files =
                Set.union (Set.ofList sources) (Set.ofList manifests)
                |> Set.toList
                |> List.map (fun p ->
                    match byPath.TryGetValue(p) with
                    | true, bytes -> receiptFromBytes p bytes
                    | false, _ -> receipt p)
            BackEnd.LLVM.Codegen.resolveArchives resolved.LinkedLibraries resolved.LinkedArchives
            |> Result.map (fun archives ->
                let frame (values: string list) =
                    values
                    |> List.map (fun value -> string value.Length + ":" + value)
                    |> String.concat ""
                let parts =
                    [ "project=" + projectPath
                      "sources=" + frame sources
                      "files=" + frame (files |> List.map (fun f -> f.Path + ":" + f.Sha256))
                      "archives=" + frame (archives |> List.map (fun a -> a.Library + ":" + a.Path + ":" + a.Sha256)) ]
                { Identity = textHash (String.concat "\n" parts)
                  ProjectPath = projectPath
                  Files = files
                  Sources = sources
                  Manifest = resolved.Manifest
                  Resolved = resolved
                  Archives = archives }))
    with ex ->
        Error ("Project input capture failed: " + ex.Message)

let validateChecked (snapshot: Snapshot) (project: ProjectCheckResult) : Result<unit, string> =
    let currentSources = project.SourcePaths |> List.map normalize
    if currentSources <> snapshot.Sources then
        Error "Checked project source list differs from captured input snapshot"
    else
        Ok ()

let writeReceipt (path: string) (snapshot: Snapshot) =
    Directory.CreateDirectory(Path.GetDirectoryName path) |> ignore
    let payload =
        J.object [
            "schemaVersion", J.integer 2
            "identity", J.text snapshot.Identity
            "projectPath", J.text snapshot.ProjectPath
            "sources", J.list J.text snapshot.Sources
            "files", J.list (fun (f: FileReceipt) -> J.object [ "path", J.text f.Path; "sha256", J.text f.Sha256; "textSha256", J.text f.TextSha256 ]) snapshot.Files
            "archives", J.list (fun (a: Core.Types.Pipeline.NativeArchiveInput) -> J.object [ "library", J.text a.Library; "path", J.text a.Path; "sha256", J.text a.Sha256 ]) snapshot.Archives
        ]
        |> J.pretty
    File.WriteAllText(path, payload, Encoding.UTF8)
