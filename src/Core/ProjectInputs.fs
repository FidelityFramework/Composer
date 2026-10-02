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
}

let private hash (bytes: byte array) = SHA256.HashData bytes |> Convert.ToHexString
let private textHash (text: string) = Encoding.UTF8.GetBytes text |> hash
let private normalize (path: string) = Path.GetFullPath(path).Replace('\\', '/')
let private need result = Result.defaultWith failwith result
let private receipt path =
    let bytes = File.ReadAllBytes path
    use input = new MemoryStream(bytes, false)
    use reader = new StreamReader(input, Encoding.UTF8, true)
    { Path = path; Sha256 = hash bytes; TextSha256 = reader.ReadToEnd() |> textHash }

let identity snapshot = snapshot.Identity

let capture projectPath =
    try
        let projectPath = normalize projectPath
        let options = FidprojLoader.load projectPath |> need
        let resolved = SourceResolver.getSourcesAndLibraries options |> Result.mapError SourceResolutionError.format |> need
        let rec manifests seen (options: FidprojOptions) =
            let path = normalize options.ProjectPath
            if Set.contains path seen then seen
            else
                let dependencies =
                    (options.Dependencies |> List.choose _.Path) @
                    (options.AlloyPath |> Option.toList) @ (options.PlatformPath |> Option.toList)
                    |> List.map normalize |> List.distinct
                dependencies |> List.fold (fun state dependency ->
                    if Set.contains dependency state then state
                    else FidprojLoader.load dependency |> need |> manifests state) (Set.add path seen)
        let sources = resolved.SourcePaths |> List.map normalize
        let files = Set.union (Set.ofList sources) (manifests Set.empty options) |> Set.toList |> List.map receipt
        // Lengths frame arbitrary paths and lists without printer truncation.
        let frame (values: string list) =
            values |> List.map (fun value -> string value.Length + ":" + value) |> String.concat ""
        let identity =
            frame [ "project-inputs-v1"; projectPath; frame sources
                    files |> List.map (fun file -> frame [file.Path; file.Sha256]) |> frame ] |> textHash
        Ok { Identity = identity; ProjectPath = projectPath; Files = files; Sources = sources
             Options = { options with LinkedLibraries = resolved.LinkedLibraries } }
    with error -> Error ("Project input snapshot refused: " + error.Message)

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
    J.object [ "schema", J.integer 1; "sourceVersion", J.text snapshot.Identity; "project", J.text snapshot.ProjectPath
               "sourcesInCheckOrder", J.list J.text snapshot.Sources; "files", J.list receipt snapshot.Files ]
    |> J.pretty |> fun text -> File.WriteAllText(path, text)
