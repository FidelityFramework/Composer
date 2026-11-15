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

type private ResultBuilder() =
    member _.Return(x: 'T) : Result<'T, string> = Ok x
    member _.ReturnFrom(m: Result<'T, string>) : Result<'T, string> = m
    member _.Bind(m: Result<'T, string>, f: 'T -> Result<'U, string>) : Result<'U, string> = Result.bind f m
    member _.Zero() : Result<unit, string> = Ok ()
    member _.Delay(f: unit -> Result<'T, string>) : unit -> Result<'T, string> = f
    member _.Run(f: unit -> Result<'T, string>) : Result<'T, string> = f ()
    member this.Combine(m: Result<unit, string>, f: unit -> Result<'T, string>) : Result<'T, string> = this.Bind(m, f)
    member _.While(guard: unit -> bool, body: unit -> Result<unit, string>) : Result<unit, string> =
        let mutable state = Ok ()
        while Result.isOk state && guard () do
            state <- body ()
        state
    member this.For(xs: seq<'T>, body: 'T -> Result<unit, string>) : Result<unit, string> =
        use e = xs.GetEnumerator()
        this.While((fun () -> e.MoveNext()), (fun () -> body e.Current))

let private result = ResultBuilder()
let private require condition reason : Result<unit, string> = if condition then Ok () else Error reason
let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs

let private ioOp (f: unit -> 'T) : Result<'T, string> =
    try Ok (f ())
    with
    | :? IOException | :? UnauthorizedAccessException | :? ArgumentException | :? NotSupportedException as ex -> Error ex.Message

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
let getDefaultTarget() : Result<string, string> =
    match hostTriple () with
    | Some triple -> Ok triple
    | None ->
        Error (sprintf "backend (LLVM) has no established triple for build host %O on %s"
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
let private summarizeBitcode owner path : Result<unit, string> =
    let summarized = path + ".summary.tmp"
    let outcome =
        run owner "opt" ["-passes=no-op-module"; "-module-summary"; "-module-hash"; path; "-o"; summarized]
        |> Result.bind (fun () ->
            ioOp (fun () -> File.Move(summarized, path, true))
            |> Result.mapError (fun msg -> "Bitcode realization failed: " + msg))
    let cleanup =
        ioOp (fun () -> File.Delete summarized)
        |> Result.mapError (fun msg -> "Bitcode realization failed: " + msg)
    match outcome, cleanup with
    | Error err1, Error err2 -> Error (err1 + "; " + err2)
    | Error err, Ok () -> Error err
    | Ok (), Error err -> Error err
    | Ok (), Ok () -> Ok ()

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
    paths
    |> Map.toList
    |> mapList (fun (library, path) ->
        result {
            do! require (List.contains library libraries) (sprintf "Archive '%s' has no declared library" library)
            let! path, bytes = ioOp (fun () ->
                let full = Path.GetFullPath path
                full, File.ReadAllBytes full)
            do! require (bytes.Length >= 8 && System.Text.Encoding.ASCII.GetString(bytes, 0, 8) = "!<arch>\n")
                    (sprintf "Explicit archive '%s' is not a regular static archive" library)
            return {
                Library = library
                Path = path
                Sha256 = SHA256.HashData bytes |> Convert.ToHexString
            }
        })
    |> Result.mapError (fun msg -> "Explicit archive input refused: " + msg)

let validateArchives (archives: NativeArchiveInput list) =
    resolveArchives (archives |> List.map _.Library) (archives |> List.map (fun input -> input.Library, input.Path) |> Map.ofList)
    |> Result.bind (fun current ->
        if current = archives then
            Ok()
        else
            Error "Explicit archive inputs changed; reserve and build a new generation")

let private runArchiveLink owner linker arguments archives outputPath : Result<unit, string> =
    let snapshotPrefix msg = "Explicit archive link input refused: " + msg
    result {
        let! directory = ioOp (fun () -> Path.GetFullPath(outputPath) + ".archive-inputs") |> Result.mapError snapshotPrefix
        let! snapshots =
            archives
            |> List.indexed
            |> mapList (fun (ordinal, input) ->
                result {
                    let! bytes = ioOp (fun () -> File.ReadAllBytes input.Path)
                    do! require ((SHA256.HashData bytes |> Convert.ToHexString) = input.Sha256)
                            "Explicit archive changed before its link-input snapshot"
                    let! path = ioOp (fun () ->
                        Directory.CreateDirectory directory |> ignore
                        let p = Path.Combine(directory, string ordinal + "-" + input.Sha256 + ".a")
                        File.WriteAllBytes(p, bytes)
                        p)
                    return input, path
                })
            |> Result.mapError snapshotPrefix

        let validateSnapshots () =
            result {
                for input, path in snapshots do
                    let! bytes = ioOp (fun () -> File.ReadAllBytes path)
                    do! require ((SHA256.HashData bytes |> Convert.ToHexString) = input.Sha256)
                            "Explicit archive link-input snapshot changed"
            }
            |> Result.mapError snapshotPrefix

        let arguments =
            arguments
            |> List.map (fun argument ->
                snapshots
                |> List.tryPick (fun (input, path) -> if argument = input.Path then Some path else None)
                |> Option.defaultValue argument)

        do! validateSnapshots ()
        let outcome = run owner linker arguments
        do! validateSnapshots ()
        do! validateArchives archives
        return! outcome
    }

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
    result {
        let! llvmPath, declaredTarget =
            ioOp (fun () ->
                let full = Path.GetFullPath llvmPath
                let declared =
                    File.ReadLines full
                    |> Seq.tryPick (fun line ->
                        if line.TrimStart().StartsWith("target triple", StringComparison.Ordinal) then
                            line.Split('"') |> Array.tryItem 1
                        else None)
                full, declared)
            |> Result.mapError (fun msg -> "Bitcode realization failed: " + msg)
        match declaredTarget with
        | Some target when target <> targetTriple ->
            return! Error (sprintf "Bitcode realization failed: LLVM IR declares target %s, but the backend selected %s. Regenerate the IR for the selected target." target targetTriple)
        | _ -> ()
        // Keep the bitcode beside retained LLVM IR for inspecting the exact LLD input.
        let! bitcodePath = ioOp (fun () -> Path.ChangeExtension(llvmPath, ".bc")) |> Result.mapError (fun msg -> "Bitcode realization failed: " + msg)
        do! run owner "opt" ["-mtriple=" + targetTriple; "-passes=no-op-module"; llvmPath; "-o"; bitcodePath]
        let isWindows = targetTriple = WindowsLink.target
        let sections = if isWindows then WindowsStorage.immutableSections pool immutable else Map.empty
        do! StorageCommitment.realizeBitcodeWithTargetPolicy isWindows sections owner bitcodePath plans pool immutable
        do! summarizeBitcode owner bitcodePath
        return bitcodePath
    }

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

let verifyStorageWithAllowedImports allowedImports target path plans =
    if target = WindowsLink.target then WindowsStorage.verifyNativeWithAllowedImports allowedImports path plans else StorageCommitment.verifyNative path plans

let verifyStorage target path plans =
    if target = WindowsLink.target then WindowsStorage.verifyNative path plans else StorageCommitment.verifyNative path plans

let private windowsBitcodeAllowedImports observed =
    let baseline = Set.ofList ["ExitProcess"; "GetStdHandle"; "WriteFile"]
    match EnvironmentLLVM.observe observed with
    | Error _ -> baseline
    | Ok img ->
        let defined =
            (img.Functions |> List.map _.Symbol)
            @ (img.ByteGlobals |> List.map _.Symbol)
            @ (img.PointerGlobals |> List.map _.Symbol)
            |> Set.ofList
        let rec operandGlobals = function
            | EnvironmentLLVM.Global s when s <> "" -> [s]
            | EnvironmentLLVM.Aggregate items
            | EnvironmentLLVM.Expression(_, items) -> items |> List.collect operandGlobals
            | EnvironmentLLVM.Insert(agg, v, _) -> operandGlobals agg @ operandGlobals v
            | EnvironmentLLVM.Extract(agg, _) -> operandGlobals agg
            | _ -> []
        let referenced =
            img.GlobalReferences
            @ (img.Functions |> List.collect (fun fn ->
                fn.Instructions |> List.collect (fun ins ->
                    (ins.Callee |> Option.toList)
                    @ (ins.CallTarget |> Option.toList |> List.collect operandGlobals)
                    @ (ins.Operands |> List.collect operandGlobals))))
            |> List.filter (fun s -> s <> "" && not (s.StartsWith("llvm.", StringComparison.Ordinal)) && not (defined.Contains s))
            |> Set.ofList
        Set.union baseline referenced

let linkBitcode owner (observe: string -> Result<unit, string>) (request: LinkRequest) storage : Result<LinkRecipe, string> =
    if not (elfTarget request.Target || request.Target = WindowsLink.target) then
        Error (sprintf "Target %s requires a separate LLD link profile; this backend admits ELF and Windows AMD64 MSVC console PE/COFF." request.Target)
    elif request.Bitcode.IsEmpty then Error "The LLVM link requires current bitcode inputs"
    else
        let prefix msg = sprintf "Native compilation failed: %s" msg
        result {
            let! plans = storagePlan request.Target storage
            let! linkerScript =
                if request.Target = WindowsLink.target || request.Options.LinkerScript.IsSome then
                    Ok request.Options.LinkerScript
                else
                    StorageCommitment.linkerScript request.StorageScript plans
            let options = { request.Options with LinkerScript = linkerScript }
            let linker, cache = linkerFor request.Target
            let! bitcode = request.Bitcode |> mapList (fun p -> ioOp (fun () -> Path.GetFullPath p)) |> Result.mapError prefix
            let! output = ioOp (fun () -> Path.GetFullPath request.Output) |> Result.mapError prefix
            do! validateArchives options.Archives |> Result.mapError prefix
            let archiveLibraries = options.Archives |> List.map _.Library |> Set.ofList
            do! require (Set.isSubset archiveLibraries request.Libraries)
                    (prefix "An explicit archive does not name a current declared link library")
            let! baseArguments =
                (if request.Target = WindowsLink.target then
                    WindowsLink.arguments request.Mode request.Libraries options request.Cpu bitcode output
                 else
                    let nativeLinux = RuntimeInformation.IsOSPlatform(OSPlatform.Linux) && hostTriple () = Some request.Target
                    ElfLink.arguments nativeLinux request.Target request.Mode request.Libraries options bitcode output
                    |> Result.map (fun args -> args @ (request.Cpu |> Option.map (fun value -> ["--plugin-opt=mcpu=" + value]) |> Option.defaultValue [])))
                |> Result.mapError prefix
            let! cacheArgs, resolvedCache =
                match request.Cache with
                | Some c ->
                    ioOp (fun () ->
                        let full = Path.GetFullPath c
                        cache full, Some full)
                    |> Result.mapError prefix
                | None -> Ok ([], None)
            let arguments = baseArguments @ cacheArgs
            let recipe = arguments |> List.map (fun argument ->
                if argument = output then "{output}"
                elif request.Target = WindowsLink.target && argument = "/out:" + output then "/out:{output}"
                else argument)
            let! observed =
                match bitcode with
                | [single] -> Ok single
                | _ ->
                    EnvironmentLLVM.LinkInputSet.write request.InputSet linker recipe bitcode
                    |> Result.bind (fun () -> ioOp (fun () -> Path.GetFullPath request.InputSet) |> Result.mapError prefix)
            match request.Cache with
            | Some c -> do! ioOp (fun () -> Directory.CreateDirectory c |> ignore) |> Result.mapError prefix
            | None -> ()
            do! observe observed
            do! runArchiveLink owner linker arguments options.Archives output
            let! commitments =
                if request.Target = WindowsLink.target then
                    verifyStorageWithAllowedImports (windowsBitcodeAllowedImports observed) request.Target output plans
                else
                    verifyStorage request.Target output plans
            if not commitments.IsEmpty then
                let json = commitments |> Core.JsonEncoding.list StorageCommitment.encodeCommitment |> Core.JsonEncoding.serialize
                do! ioOp (fun () -> File.WriteAllText(Path.ChangeExtension(request.StorageScript, ".json"), json)) |> Result.mapError prefix
            return { Linker = linker; Arguments = recipe; Cache = resolvedCache; Observed = observed }
        }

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
        result {
            let! llvmPath, inputSet, storageScript =
                ioOp (fun () ->
                    let full = Path.GetFullPath llvmPath
                    full, Path.ChangeExtension(full, ".link-inputs"), Path.ChangeExtension(full, ".storage.ld"))
                |> Result.mapError (fun msg -> sprintf "Native compilation failed: %s" msg)
            let! plans =
                StorageCommitment.plan targetTriple storage
                |> Result.mapError (fun msg -> sprintf "Native compilation failed: %s" msg)
            let! bitcode = realizeBitcode owner llvmPath targetTriple plans pool immutable
            let! _ =
                linkBitcode owner observeBitcode
                    { Bitcode = [bitcode]; Output = outputPath; Target = targetTriple; Mode = deploymentMode
                      Libraries = externLibraries; Options = linkOptions; Cpu = cpu; Cache = None
                      InputSet = inputSet
                      StorageScript = storageScript } storage
            return ()
        }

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
