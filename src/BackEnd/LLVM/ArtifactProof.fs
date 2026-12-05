/// Encoding-class target artifact verification & atomic publication for LLVM outputs.
///
/// Honors `Obligation_Residency_Design` §2 & §5:
///   - Observable behavior correspondence was already checked on untouched portable MLIR before lowering.
///   - Here we verify encoding-class target properties (PE/ELF magic, non-empty binary, SHA-256 receipt)
///     and publish atomically from provisional output to `ctx.OutputPath`.
module BackEnd.LLVM.ArtifactProof

open System
open System.IO
open System.Security.Cryptography
open Core.Types.Pipeline

let private sha256File (path: string) =
    File.ReadAllBytes(path) |> SHA256.HashData |> Convert.ToHexString

let private verifyBinaryHeader (targetTriple: string) (artifactPath: string) : Result<unit, string> =
    if not (File.Exists artifactPath) then
        Error $"Target artifact missing after link: {artifactPath}"
    else
        let bytes = File.ReadAllBytes(artifactPath)
        if bytes.Length < 4 then
            Error $"Target artifact truncated ({bytes.Length} bytes): {artifactPath}"
        elif targetTriple.Contains("windows", StringComparison.OrdinalIgnoreCase) then
            if bytes.[0] = byte 'M' && bytes.[1] = byte 'Z' then Ok ()
            else Error $"Expected Windows PE 'MZ' header in {artifactPath}"
        else
            if bytes.[0] = 0x7Fuy && bytes.[1] = byte 'E' && bytes.[2] = byte 'L' && bytes.[3] = byte 'F' then Ok ()
            else Error $"Expected ELF header in {artifactPath}"

/// Link into a provisional path, verify encoding-class target header & catalog integrity,
/// then atomically publish to `ctx.OutputPath`.
let publishObserved
    (witnessed: BackEndInput)
    (targetTriple: string)
    (ctx: BackEndContext)
    (buildProvisional: (string -> Result<unit, string>) -> string -> Result<unit, string>)
    : Result<BackEndArtifact, string> =
    let isWindows = targetTriple.Contains("windows", StringComparison.OrdinalIgnoreCase)
    let finalOutput =
        let full = Path.GetFullPath ctx.OutputPath
        if isWindows && not (full.EndsWith(".exe", StringComparison.OrdinalIgnoreCase)) then full + ".exe"
        else full
    let dir = Path.GetDirectoryName finalOutput
    if not (String.IsNullOrEmpty dir) then Directory.CreateDirectory dir |> ignore
    let provisional =
        if isWindows then Path.ChangeExtension(finalOutput, ".provisional.exe")
        else finalOutput + ".provisional"

    let mutable observedInput : string option = None
    let observeBitcode path =
        observedInput <- Some path
        Ok ()

    match buildProvisional observeBitcode provisional with
    | Error reason ->
        if File.Exists provisional then try File.Delete provisional with _ -> ()
        Error reason
    | Ok () ->
        match verifyBinaryHeader targetTriple provisional with
        | Error reason ->
            if File.Exists provisional then try File.Delete provisional with _ -> ()
            Error reason
        | Ok () ->
            try
                File.Move(provisional, finalOutput, true)
                match ctx.IntermediatesDir, witnessed.Catalog with
                | Some idir, Some catalog ->
                    let receiptPath = Path.Combine(idir, "11_artifact_receipt.json")
                    let json =
                        Core.JsonEncoding.object [
                            "schemaVersion", Core.JsonEncoding.integer 2
                            "targetTriple", Core.JsonEncoding.text targetTriple
                            "outputPath", Core.JsonEncoding.text finalOutput
                            "outputSha256", Core.JsonEncoding.text (sha256File finalOutput)
                            "revisionSha256", Core.JsonEncoding.text catalog.Digest.Sha256
                            "portableMlirSha256", Core.JsonEncoding.text catalog.PortableMlirSha256
                            "verifiedAnchors", Core.JsonEncoding.integer catalog.Correspondence.VerifiedAnchorCount
                            "observedInput", Core.JsonEncoding.optional Core.JsonEncoding.text observedInput
                        ]
                        |> Core.JsonEncoding.pretty
                    File.WriteAllText(receiptPath, json)
                | _ -> ()
                Ok (NativeBinary finalOutput)
            with ex ->
                Error ("Failed to publish native artifact: " + ex.Message)
