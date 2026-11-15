/// LLVM IR -> target bitcode -> LLD code generation and format-specific linking.
/// Runtime objects are explicit link inputs, independent of any C compiler driver.
module BackEnd.LLVM.Codegen

open System
open System.IO
open System.Diagnostics
open System.Runtime.InteropServices
open System.Security.Cryptography
open Core.Types.Dialects
open Core.Types.Pipeline

/// The build host's triple, when its architecture and OS have an established
/// spelling. Used only to recognise that the selected target IS the host (so
/// host runtime files may be admitted); never a compilation default.
let private hostTriple () =
    let arch =
        match RuntimeInformation.ProcessArchitecture with
        | Architecture.X64 -> Some "x86_64"
        | Architecture.Arm64 -> Some "aarch64"
        | Architecture.X86 -> Some "i386"
        | Architecture.Arm -> Some "arm"
        | _ -> None
    arch |> Option.bind (fun arch ->
        if RuntimeInformation.IsOSPlatform(OSPlatform.Linux) then Some (arch + "-unknown-linux-gnu")
        elif RuntimeInformation.IsOSPlatform(OSPlatform.Windows) then Some (arch + "-pc-windows-gnu")
        elif RuntimeInformation.IsOSPlatform(OSPlatform.OSX) then Some (arch + "-apple-darwin")
        else None)

/// The build host's triple for host-native test harnesses. An unrecognised
/// host is an error, not a guessed spelling.
let getDefaultTarget() =
    hostTriple () |> Option.defaultWith (fun () ->
        failwithf "backend (LLVM) has no established triple for build host %O on %s"
            RuntimeInformation.ProcessArchitecture RuntimeInformation.OSDescription)

let private run owner tool (arguments: string list) =
    Composer.Hosting.Tool.runSynchronously owner (Composer.Hosting.ToolRequest.create tool arguments)
    |> Result.bind (fun output ->
        if output.ExitCode = 0 then Ok ()
        else Error (sprintf "%s failed (%d): %s%s" tool output.ExitCode output.StandardError output.StandardOutput))

/// Storage realization can rewrite bitcode through LLVM's C API. Generate the
/// summary after that rewrite, so it describes the exact retained link input.
/// LLD keys each ThinLTO cache entry by the module hash; a summary without the
/// hash still links but is never cached, so both are emitted together.
let private summarizeBitcode owner path =
    let summarized = path + ".summary.tmp"
    try
        run owner "opt" ["-passes=no-op-module"; "-module-summary"; "-module-hash"; path; "-o"; summarized]
        |> Result.map (fun () -> File.Move(summarized, path, true))
    finally
        if File.Exists summarized then File.Delete summarized

let private elfTarget (triple: string) =
    not (["windows"; "mingw"; "darwin"; "apple"; "wasm"] |> List.exists triple.Contains)

/// Inspect static archive members (`!<arch>\n`) and classify member formats:
/// "native-objects" (all ELF ET_REL), "llvm-bitcode" (all LLVM bitcode), or "mixed".
let inspectArchiveFormat (bytes: byte array) : Result<string, string> =
    if bytes.Length < 8 || System.Text.Encoding.ASCII.GetString(bytes, 0, 8) <> "!<arch>\n" then
        Error "not a regular static archive"
    else
        let rec loop offset hasElf hasBitcode =
            if offset = bytes.Length then
                match hasElf, hasBitcode with
                | true, false -> Ok "native-objects"
                | false, true -> Ok "llvm-bitcode"
                | true, true -> Ok "mixed"
                | false, false -> Error "archive contains no object or bitcode members"
            elif offset + 60 > bytes.Length then
                Error "truncated archive member header"
            elif bytes[offset + 58] <> 0x60uy || bytes[offset + 59] <> 0x0Auy then
                Error "invalid archive member header terminator"
            else
                let rawName = System.Text.Encoding.ASCII.GetString(bytes, offset, 16).TrimEnd(' ')
                let sizeText = System.Text.Encoding.ASCII.GetString(bytes, offset + 48, 10).Trim()
                match Int32.TryParse(sizeText, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture) with
                | false, _ -> Error "invalid archive member size"
                | true, size when size < 0 || offset + 60 + size > bytes.Length ->
                    Error "archive member exceeds archive bounds"
                | true, size ->
                    let nextOffset =
                        let rawNext = offset + 60 + size
                        if rawNext % 2 = 1 && rawNext < bytes.Length then rawNext + 1 else rawNext
                    let bodyOffset, bodySize, memberName =
                        if rawName.StartsWith("#1/", StringComparison.Ordinal) then
                            match Int32.TryParse(rawName.Substring(3), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture) with
                            | true, extLen when extLen >= 0 && extLen <= size ->
                                let extName = System.Text.Encoding.ASCII.GetString(bytes, offset + 60, extLen).TrimEnd('\000', ' ')
                                offset + 60 + extLen, size - extLen, extName
                            | _ -> offset + 60, -1, rawName
                        else
                            offset + 60, size, rawName
                    if bodySize < 0 then
                        Error "invalid BSD extended archive member name"
                    elif rawName = "/" || rawName = "//" || rawName = "/SYM64/" || memberName.StartsWith("__.SYMDEF", StringComparison.Ordinal) then
                        loop nextOffset hasElf hasBitcode
                    elif bodySize >= 18
                         && bytes[bodyOffset] = 0x7Fuy && bytes[bodyOffset + 1] = 0x45uy
                         && bytes[bodyOffset + 2] = 0x4Cuy && bytes[bodyOffset + 3] = 0x46uy
                         && bytes[bodyOffset + 16] = 1uy && bytes[bodyOffset + 17] = 0uy then
                        loop nextOffset true hasBitcode
                    elif bodySize >= 4
                         && ((bytes[bodyOffset] = 0x42uy && bytes[bodyOffset + 1] = 0x43uy && bytes[bodyOffset + 2] = 0xC0uy && bytes[bodyOffset + 3] = 0xDEuy)
                             || (bytes[bodyOffset] = 0xDEuy && bytes[bodyOffset + 1] = 0xC0uy && bytes[bodyOffset + 2] = 0x17uy && bytes[bodyOffset + 3] = 0x0Buy)) then
                        loop nextOffset hasElf true
                    else
                        Error (sprintf "unsupported archive member '%s' (expected ELF ET_REL or LLVM bitcode)" memberName)
        loop 8 false false

/// Exact declared paths only. Library search directories never select archives.
let resolveArchives (libraries: string list) (paths: Map<string, string>) : Result<NativeArchiveInput list, string> =
    try
        paths
        |> Map.toList
        |> List.map (fun (library, path) ->
            if not (List.contains library libraries) then
                failwithf "Archive '%s' has no declared library" library

            let path = Path.GetFullPath path
            let bytes = File.ReadAllBytes path

            if
                bytes.Length < 8
                || System.Text.Encoding.ASCII.GetString(bytes, 0, 8) <> "!<arch>\n"
            then
                failwithf "Explicit archive '%s' is not a regular static archive" library

            {
                Library = library
                Path = path
                Sha256 = SHA256.HashData bytes |> Convert.ToHexString
            })
        |> Ok
    with error ->
        Error("Explicit archive input refused: " + error.Message)

let validateArchives (archives: NativeArchiveInput list) =
    resolveArchives (archives |> List.map _.Library) (archives |> List.map (fun input -> input.Library, input.Path) |> Map.ofList)
    |> Result.bind (fun current ->
        if current = archives then
            Ok()
        else
            Error "Explicit archive inputs changed; reserve and build a new generation")

let private runArchiveLink owner linker arguments archives outputPath =
    try
        let directory = Path.GetFullPath(outputPath) + ".archive-inputs"

        let snapshots =
            archives
            |> List.mapi (fun ordinal input ->
                let bytes = File.ReadAllBytes input.Path

                if (SHA256.HashData bytes |> Convert.ToHexString) <> input.Sha256 then
                    failwith "Explicit archive changed before its link-input snapshot"

                Directory.CreateDirectory directory |> ignore
                let path = Path.Combine(directory, string ordinal + "-" + input.Sha256 + ".a")
                File.WriteAllBytes(path, bytes)
                input, path)

        let validateSnapshots () =
            snapshots
            |> List.iter (fun (input, path) ->
                if
                    (File.ReadAllBytes path |> SHA256.HashData |> Convert.ToHexString)
                    <> input.Sha256
                then
                    failwith "Explicit archive link-input snapshot changed")

        let arguments =
            arguments
            |> List.map (fun argument ->
                snapshots
                |> List.tryPick (fun (input, path) -> if argument = input.Path then Some path else None)
                |> Option.defaultValue argument)

        validateSnapshots ()
        let outcome = run owner linker arguments
        validateSnapshots ()
        validateArchives archives |> Result.bind (fun () -> outcome)
    with error ->
        Error("Explicit archive link input refused: " + error.Message)

/// Project source-owned immutable declarations without inferring storage facts.
let immutableStorage operations =
    operations |> List.choose (function
        | Alex.Dialects.Core.Types.MLIROp.GlobalArray(name, _, authority) -> Some(name, authority)
        | _ -> None)

/// One LLD flavor per object format, each with its own LTO cache spelling.
/// Target recipes live in their format modules; all use the same bitcode route.
let linkerFor (triple: string) =
    if triple.Contains "wasm" then "wasm-ld", (fun (directory: string) -> ["--thinlto-cache-dir=" + directory])
    elif ["darwin"; "apple"] |> List.exists triple.Contains then "ld64.lld", (fun directory -> ["-cache_path_lto"; directory])
    elif ["windows"; "mingw"] |> List.exists triple.Contains then "lld-link", (fun directory -> ["/lldltocache:" + directory])
    else "ld.lld", (fun directory -> ["--thinlto-cache-dir=" + directory])

/// Verify and serialize one LLVM module as target bitcode, realize its source
/// storage, then summarize it. TargetMachine supplies a missing DataLayout from
/// the selected triple; no optimization pipeline runs.
let realizeBitcode owner (llvmPath: string) targetTriple plans pool immutable : Result<string, string> =
    try
        let llvmPath = Path.GetFullPath llvmPath
        let declaredTarget =
            File.ReadLines llvmPath
            |> Seq.tryPick (fun line ->
                if line.TrimStart().StartsWith("target triple", StringComparison.Ordinal) then
                    line.Split('"') |> Array.tryItem 1
                else None)
        match declaredTarget with
        | Some target when target <> targetTriple ->
            failwithf "LLVM IR declares target %s, but the backend selected %s. Regenerate the IR for the selected target." target targetTriple
        | _ -> ()
        // Keep the bitcode beside retained LLVM IR for inspecting the exact LLD input.
        let bitcodePath = Path.ChangeExtension(llvmPath, ".bc")
        run owner "opt" ["-mtriple=" + targetTriple; "-passes=no-op-module"; llvmPath; "-o"; bitcodePath]
        |> Result.bind (fun () ->
            let sections = if targetTriple = WindowsLink.target then WindowsStorage.immutableSections pool immutable else Map.empty
            StorageCommitment.realizeBitcodeWithSectionPolicy sections owner bitcodePath plans pool immutable)
        |> Result.bind (fun () -> summarizeBitcode owner bitcodePath)
        |> Result.map (fun () -> bitcodePath)
    with error -> Error ("Bitcode realization failed: " + error.Message)

/// The single LLVM-family link: retained summary bitcode in, one artifact out.
type LinkRequest = {
    Bitcode: string list
    Output: string
    Target: string
    Mode: DeploymentMode
    Libraries: Set<string>
    Options: NativeLinkOptions
    Cpu: string option
    /// Project-bound ThinLTO cache. None for a one-shot link with no retained state.
    Cache: string option
    /// Where a multi-region link states its exact inputs for observation.
    InputSet: string
    StorageScript: string
}

/// The exact recipe, with the provisional output spelled `{output}` so the
/// recipe identity does not depend on a publication's temporary name.
type LinkRecipe = { Linker: string; Arguments: string list; Cache: string option; Observed: string }

/// Code generation happens only inside LLD (ledger BACKEND-ROUTE): no `llc`,
/// no Composer-managed objects, no `llvm-link`. Observation precedes the link
/// over the same input the linker receives: the single bitcode, or the stated
/// region set with its recipe (ledger COMBINED-MODULE-TOOL).
let storagePlan target storage =
    if target = WindowsLink.target then WindowsStorage.plan storage else StorageCommitment.plan target storage

let verifyStorage target path plans =
    if target = WindowsLink.target then WindowsStorage.verifyNative path plans else StorageCommitment.verifyNative path plans

let linkBitcode owner (observe: string -> Result<unit, string>) (request: LinkRequest) storage : Result<LinkRecipe, string> =
    try
        if not (elfTarget request.Target || request.Target = WindowsLink.target) then
            Error (sprintf "Target %s requires a separate LLD link profile; this backend admits ELF and Windows AMD64 MSVC console PE/COFF." request.Target)
        elif request.Bitcode.IsEmpty then Error "The LLVM link requires current bitcode inputs"
        else
            storagePlan request.Target storage
            |> Result.bind (fun plans ->
                let scriptResult =
                    if request.Target = WindowsLink.target || request.Options.LinkerScript.IsSome then
                        Ok request.Options.LinkerScript
                    else
                        StorageCommitment.linkerScript request.StorageScript plans
                scriptResult |> Result.map (fun linkerScript -> plans, { request.Options with LinkerScript = linkerScript }))
            |> Result.bind (fun (plans, options) ->
                let linker, cache = linkerFor request.Target
                let bitcode = request.Bitcode |> List.map Path.GetFullPath
                let output = Path.GetFullPath request.Output
                validateArchives options.Archives |> Result.defaultWith failwith
                let archiveLibraries = options.Archives |> List.map _.Library |> Set.ofList
                if not (Set.isSubset archiveLibraries request.Libraries) then
                    failwith "An explicit archive does not name a current declared link library"
                let arguments =
                    (if request.Target = WindowsLink.target then
                        WindowsLink.arguments request.Mode request.Libraries options request.Cpu bitcode output
                     else
                        let nativeLinux = RuntimeInformation.IsOSPlatform(OSPlatform.Linux) && hostTriple () = Some request.Target
                        ElfLink.arguments nativeLinux request.Target request.Mode request.Libraries options bitcode output
                        @ (request.Cpu |> Option.map (fun value -> ["--plugin-opt=mcpu=" + value]) |> Option.defaultValue []))
                    @ (request.Cache |> Option.map (Path.GetFullPath >> cache) |> Option.defaultValue [])
                let recipe = arguments |> List.map (fun argument ->
                    if argument = output then "{output}"
                    elif request.Target = WindowsLink.target && argument = "/out:" + output then "/out:{output}"
                    else argument)
                let observedResult =
                    match bitcode with
                    | [single] -> Ok single
                    | _ ->
                        EnvironmentLLVM.LinkInputSet.write request.InputSet linker recipe bitcode
                        |> Result.map (fun () -> Path.GetFullPath request.InputSet)
                observedResult
                |> Result.bind (fun observed ->
                    request.Cache |> Option.iter (Directory.CreateDirectory >> ignore)
                    observe observed
                    |> Result.bind (fun () -> runArchiveLink owner linker arguments options.Archives output)
                    |> Result.bind (fun () -> verifyStorage request.Target output plans)
                    |> Result.map (fun commitments ->
                        if not commitments.IsEmpty then
                            commitments |> Core.JsonEncoding.list StorageCommitment.encodeCommitment |> Core.JsonEncoding.serialize
                            |> fun json -> File.WriteAllText(Path.ChangeExtension(request.StorageScript, ".json"), json)
                        { Linker = linker; Arguments = recipe; Cache = request.Cache |> Option.map Path.GetFullPath; Observed = observed })))
    with error -> Error (sprintf "Native compilation failed: %s" error.Message)

/// Whole-program compilation is the same route with one realized module.
let compileToNativeWithOwnedSourceObserver owner
    (observeBitcode: string -> Result<unit, string>)
    (llvmPath: string)
    (outputPath: string)
    (targetTriple: string)
    (deploymentMode: DeploymentMode)
    (externLibraries: Set<string>)
    (linkOptions: NativeLinkOptions)
    (cpu: string option)
    (storage: (string * Fidelity.PSG.ProgramStorageEntry) list)
    (pool: Fidelity.PSG.StaticStringPool option)
    (immutable: (string * Fidelity.PSG.MemoryArrayLiteralWitness) list) : Result<unit, string> =
    if not (elfTarget targetTriple || targetTriple = WindowsLink.target) then
        Error (sprintf "Target %s requires a separate LLD link profile; this backend admits ELF and Windows AMD64 MSVC console PE/COFF." targetTriple)
    elif targetTriple = WindowsLink.target && (not storage.IsEmpty || pool.IsSome || not immutable.IsEmpty) then
        Error "Windows PE source-owned storage requires a separate artifact proof correspondence."
    else
    try
        let llvmPath = Path.GetFullPath llvmPath
        StorageCommitment.plan targetTriple storage
        |> Result.mapError (fun msg -> sprintf "Native compilation failed: %s" msg)
        |> Result.bind (fun plans ->
            realizeBitcode owner llvmPath targetTriple plans pool immutable
            |> Result.bind (fun bitcode ->
                linkBitcode owner observeBitcode
                    { Bitcode = [bitcode]; Output = outputPath; Target = targetTriple; Mode = deploymentMode
                      Libraries = externLibraries; Options = linkOptions; Cpu = cpu; Cache = None
                      InputSet = Path.ChangeExtension(llvmPath, ".link-inputs")
                      StorageScript = Path.ChangeExtension(llvmPath, ".storage.ld") } storage)
            |> Result.map ignore)
    with ex -> Error (sprintf "Native compilation failed: %s" ex.Message)

/// Existing isolated backend callers retain their interface. Production artifact
/// publication supplies its observer for the exact target-filled linker input.
let compileToNativeWithOwnedArtifactObserver owner observer llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu storage pool =
    compileToNativeWithOwnedSourceObserver owner observer llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu storage pool []

let compileToNativeWithArtifactObserver observer llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu storage pool =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> compileToNativeWithOwnedArtifactObserver owner observer llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu storage pool)

let compileToNativeWithArtifacts llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu storage pool =
    compileToNativeWithArtifactObserver (fun _ -> Ok ()) llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu storage pool

let compileToNativeWithStorage llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu storage =
    compileToNativeWithArtifacts llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu storage None

/// Components with no source-owned writable objects retain the same backend
/// entry point. Real compilation always supplies its checked inventory.
let compileToNative llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu =
    compileToNativeWithStorage llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu []
