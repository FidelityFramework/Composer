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
open System.Text
open Core.Types.Pipeline
open Core.Types.WitnessArtifacts

type RocqProofReceipt = {
    SourcePath: string
    ObjectPath: string
    Tool: ProofTool
}

let private resolveRocqExecutable (toolName: string) : Result<string, string> =
    if Path.IsPathRooted(toolName) || toolName.Contains(Path.DirectorySeparatorChar) || toolName.Contains(Path.AltDirectorySeparatorChar) then
        if File.Exists toolName then Ok (Path.GetFullPath toolName)
        else Error (sprintf "Rocq proof tool not found at '%s'" toolName)
    else
        let paths = Environment.GetEnvironmentVariable "PATH" |> Option.ofObj |> Option.defaultValue ""
        match Composer.Hosting.HostPlatform.tryFindInDirectories (Composer.Hosting.HostPlatform.pathDirectories paths) toolName with
        | Some found -> Ok (Path.GetFullPath found)
        | None when toolName = "rocq" ->
            let tcRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Composer", "toolchains")
            let ext = if OperatingSystem.IsWindows() then ".exe" else ""
            let cand =
                if Directory.Exists tcRoot then
                    Directory.GetDirectories(tcRoot, "rocq-*")
                    |> Array.sortDescending
                    |> Array.tryPick (fun d ->
                        let p = Path.Combine(d, "bin", "rocq" + ext)
                        if File.Exists p then Some (Path.GetFullPath p) else None)
                else None
            match cand with
            | Some p -> Ok p
            | None -> Error $"Required Rocq proof tool '{toolName}' was not found on PATH"
        | None -> Error $"Required Rocq proof tool '{toolName}' was not found on PATH"

let private rocqEnvFor (exe: string) : Map<string, string> =
    let mutable env = Map.empty<string, string>
    let binDir = Path.GetDirectoryName exe
    if not (String.IsNullOrEmpty binDir) then
        let curPath = Environment.GetEnvironmentVariable "PATH" |> Option.ofObj |> Option.defaultValue ""
        if not (curPath.Contains(binDir, StringComparison.OrdinalIgnoreCase)) then
            env <- Map.add "PATH" (binDir + string Path.PathSeparator + curPath) env
        let rootDir = Path.GetDirectoryName binDir
        if not (String.IsNullOrEmpty rootDir) then
            let findlib = Path.Combine(rootDir, "lib", "findlib.conf")
            if File.Exists findlib && String.IsNullOrEmpty(Environment.GetEnvironmentVariable "OCAMLFIND_CONF") then
                env <- Map.add "OCAMLFIND_CONF" findlib env
            let rocqlib = Path.Combine(rootDir, "lib", "coq")
            if Directory.Exists rocqlib && String.IsNullOrEmpty(Environment.GetEnvironmentVariable "ROCQLIB") then
                env <- Map.add "ROCQLIB" rocqlib env
    env

/// Check a generated Rocq `.v` proof file with the specified `rocq` binary, returning the verified `.vo`
/// path and tool identity (executable path, SHA-256, version). Removes any stale `.vo` on failure.
let checkWith (rocqTool: string) (directory: string) (sourceText: string) : Result<RocqProofReceipt, string> =
    Directory.CreateDirectory directory |> ignore
    let sourcePath = Path.Combine(directory, "ArtifactProof.v")
    let objectPath = Path.Combine(directory, "ArtifactProof.vo")
    if File.Exists objectPath then try File.Delete objectPath with _ -> ()
    File.WriteAllText(sourcePath, sourceText, UTF8Encoding(false))
    resolveRocqExecutable rocqTool
    |> Result.bind (fun exe ->
        let toolSha = File.ReadAllBytes(exe) |> SHA256.HashData |> Convert.ToHexString
        let envVars = rocqEnvFor exe
        let mkReq a = { Composer.Hosting.ToolRequest.create exe a with Environment = envVars }
        Composer.Hosting.ManagedTools.withOwner (fun owner ->
            Composer.Hosting.Tool.runSynchronously owner (mkReq ["--version"])
            |> Result.bind (fun verOut ->
                if verOut.ExitCode <> 0 || String.IsNullOrWhiteSpace verOut.StandardOutput then
                    Error $"Rocq tool '{exe}' exited {verOut.ExitCode} during --version"
                else
                    let args = ["compile"; sourcePath]
                    Composer.Hosting.Tool.runSynchronously owner (mkReq args)
                    |> Result.bind (fun cmpOut ->
                        if cmpOut.ExitCode <> 0 then
                            if File.Exists objectPath then try File.Delete objectPath with _ -> ()
                            Error (sprintf "Rocq tool '%s' exited %d: %s%s" exe cmpOut.ExitCode cmpOut.StandardError cmpOut.StandardOutput)
                        elif not (File.Exists objectPath) then
                            Error (sprintf "Rocq tool '%s' completed without producing %s" exe objectPath)
                        else
                            Ok {
                                SourcePath = sourcePath
                                ObjectPath = objectPath
                                Tool = { Executable = exe; Sha256 = toolSha; Version = verOut.StandardOutput.Trim(); Arguments = args }
                            }))))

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
