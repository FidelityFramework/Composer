#load "../../Fidelity.Data/src/Fidelity.Data/SpanScanner.fs"
#load "../../Fidelity.Data/src/Fidelity.Data/JsonTypes.fs"
#load "../../Fidelity.Data/src/Fidelity.Data/JsonParser.fs"
#load "../../Fidelity.Data/src/Fidelity.Data/JsonSerializer.fs"
#load "../../Fidelity.Data/src/Fidelity.Data/Json.fs"
#load "../src/Composer.Hosting/HostPlatform.fs"
#load "../src/Composer.Hosting/ProofTools.fs"

open System
open System.IO
open System.Diagnostics
open System.Security.Cryptography
open Fidelity.Data.JSON
open Composer.Hosting

let archiveSha256 = "88e0c12d25762ab64325dbfff209416820bb46e01b92a51fe7b60a914eb8be68"
let digest path =
    use stream = File.OpenRead path
    SHA256.HashData stream |> Convert.ToHexString |> _.ToLowerInvariant()

let run executable arguments environment =
    let info = ProcessStartInfo(executable, UseShellExecute = false)
    for argument in arguments do info.ArgumentList.Add argument
    for KeyValue(key, value) in environment do info.Environment[key] <- value
    use child = Process.Start info
    child.WaitForExit()
    if child.ExitCode <> 0 then failwithf "%s exited %d" executable child.ExitCode

type Receipt = { ArchiveSha256: string; Files: Map<string, string> }
let receiptName = "composer-rocq.json"

let private encodeReceipt (receipt: Receipt) =
    JsonValue.Object [
        "ArchiveSha256", JsonValue.String receipt.ArchiveSha256
        "Files", JsonValue.Object (receipt.Files |> Map.toList |> List.map (fun (k, v) -> k, JsonValue.String v))
    ]
    |> Json.serialize

let private decodeReceipt (text: string) : Receipt =
    match Json.parseOrFail text with
    | JsonValue.Object fields ->
        let findField name =
            fields |> List.rev |> List.tryPick (fun (k, v) -> if k = name then Some v else None)
            |> Option.defaultWith (fun () -> failwith ("Missing receipt field: " + name))
        let asString = function JsonValue.String s -> s | _ -> failwith "Expected JSON string in receipt."
        let filesMap =
            match findField "Files" with
            | JsonValue.Object entries -> entries |> List.map (fun (k, v) -> k, asString v) |> Map.ofList
            | _ -> failwith "Expected JSON object for Files in receipt."
        { ArchiveSha256 = findField "ArchiveSha256" |> asString
          Files = filesMap }
    | _ -> failwith "Expected JSON object for Rocq receipt."

let inventory root =
    Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories)
    |> Seq.filter (fun path -> Path.GetFileName path <> receiptName)
    |> Seq.map (fun path -> Path.GetRelativePath(root, path).Replace('\\', '/'), digest path)
    |> Map.ofSeq

let verify root =
    let receipt = File.ReadAllText(Path.Combine(root, receiptName)) |> decodeReceipt
    if receipt.ArchiveSha256 <> archiveSha256 || receipt.Files <> inventory root then
        failwith "Installed Rocq package differs from its receipt; use a new directory rather than overwriting it."
    if not (receipt.Files.ContainsKey "bin/rocq.exe") then failwith "Rocq executable is missing from receipt"

let probe root =
    let executable = Path.Combine(root, "bin", "rocq.exe")
    let environment = ProofTools.environment executable
    run executable ["--version"] environment
    let directory = Path.Combine(Path.GetTempPath(), "composer rocq setup " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let source = Path.Combine(directory, "Setup.v")
        File.WriteAllText(source, "From Stdlib Require Import ZArith Lia List.\nOpen Scope Z_scope.\nLemma bounds : forall n : Z, 0 <= n -> n < n + 1. Proof. intros; lia. Qed.\n")
        run executable ["compile"; source] environment
        if not (File.Exists(Path.ChangeExtension(source, ".vo"))) then failwith "Rocq produced no checked object"
    finally
        Directory.Delete(directory, true)

try
    if not (OperatingSystem.IsWindows()) || Runtime.InteropServices.RuntimeInformation.OSArchitecture <> Runtime.InteropServices.Architecture.X64 then
        failwith "This package is for Windows x64. Use opam and COMPOSER_ROCQ on Linux/WSL; see tools/ROCQ.md."
    let archive, extractor =
        match fsi.CommandLineArgs |> Array.skip 1 with
        | [|archive; extractor|] -> Path.GetFullPath archive, Path.GetFullPath extractor
        | _ -> failwith "Usage: dotnet fsi tools/InstallRocq.fsx -- <signed-2026.07.0-installer> <7z.exe>"
    if digest archive <> archiveSha256 then failwith "Official Rocq Platform installer SHA256 mismatch"
    let destination = Path.Combine(HostPlatform.toolchainRoots() |> List.head, "rocq-9.1.0")
    if Directory.Exists destination then
        verify destination
        probe destination
    else
        let stage = destination + ".staging-" + Guid.NewGuid().ToString("N")
        Directory.CreateDirectory stage |> ignore
        try
            run extractor ["x"; archive; "-o" + stage; "bin"; "lib"; "doc/rocq-runtime"; "doc/rocq-core"; "doc/rocq-stdlib"; "-y"; "-bso0"; "-bsp0"] Map.empty
            probe stage
            let receipt = { ArchiveSha256 = archiveSha256; Files = inventory stage }
            File.WriteAllText(Path.Combine(stage, receiptName), encodeReceipt receipt)
            Directory.Move(stage, destination)
        finally
            if Directory.Exists stage then Directory.Delete(stage, true)
        verify destination
        probe destination
    printfn "Verified Rocq package: %s" destination
with error ->
    eprintfn "Rocq setup: %s" error.Message
    exit 1
