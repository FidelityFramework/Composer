/// LLVM IR -> target bitcode -> LLD's LLVM code generation and ELF linking.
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

/// Resolve only the selected target's runtime. Native Linux has a convenience
/// profile for its installed libc; a cross runtime needs a sysroot or explicit inputs.
let private linkArguments target mode libraries (options: NativeLinkOptions) inputs output =
    validateArchives options.Archives |> Result.defaultWith failwith
    let archiveLibraries = options.Archives |> List.map _.Library |> Set.ofList
    if not (Set.isSubset archiveLibraries libraries) then
        failwith "An explicit archive does not name a current declared link library"
    let root = options.Sysroot |> Option.map Path.GetFullPath
    let onTarget (path: string) =
        match root with
        | Some basePath -> Path.Combine(basePath, path.TrimStart('/'))
        | None -> path
    let nativeLinux = RuntimeInformation.IsOSPlatform(OSPlatform.Linux) && hostTriple () = Some target
    let linux = target.Contains("linux")
    let multiarch =
        let i = target.IndexOf("linux", StringComparison.Ordinal)
        if i < 0 then target else target.Split('-')[0] + "-" + target.Substring(i)
    let runtimeDirectories =
        if linux && (nativeLinux || root.IsSome) then
            ["/usr/lib/" + multiarch; "/lib/" + multiarch; "/usr/lib64"; "/usr/lib"; "/lib64"; "/lib"]
            |> List.map onTarget |> List.filter Directory.Exists
        else []
    let directories = (options.LibraryPaths |> List.map Path.GetFullPath) @ runtimeDirectories |> List.distinct
    let findFile name = directories |> List.tryPick (fun directory ->
        let path = Path.Combine(directory, name)
        if File.Exists path then Some path else None)
    let needFile name =
        findFile name |> Option.defaultWith (fun () ->
            failwithf "Target runtime file %s is missing. Supply --sysroot or explicit --link-start-file/--link-end-file and --link-library-path inputs." name)
    let startFiles, endFiles, loader =
        match mode with
        | Console ->
            if not linux then failwith "Console startup discovery currently supports Linux ELF; provide another deployment mode for a bare-metal target."
            if not nativeLinux && root.IsNone && options.StartFiles.IsEmpty then
                failwith "A cross-target console link requires --sysroot or explicit startup objects; host runtime files are not used."
            let starts =
                if options.StartFiles.IsEmpty then [needFile "crt1.o"; needFile "crti.o"]
                else options.StartFiles |> List.map Path.GetFullPath
            let ends =
                if options.StartFiles.IsEmpty && options.EndFiles.IsEmpty then [needFile "crtn.o"]
                else options.EndFiles |> List.map Path.GetFullPath
            let loader =
                match options.DynamicLinker with
                | Some path -> path
                | None ->
                    let arch = target.Split('-')[0]
                    let name =
                        if target.Contains("musl") then "ld-musl-" + arch + ".so.1"
                        else
                            match arch with
                            | "x86_64" -> "ld-linux-x86-64.so.2"
                            | "aarch64" -> "ld-linux-aarch64.so.1"
                            | "i386" | "i686" -> "ld-linux.so.2"
                            | "riscv64" -> "ld-linux-riscv64-lp64d.so.1"
                            | "arm" | "armv7" when target.EndsWith("hf") -> "ld-linux-armhf.so.3"
                            | "arm" | "armv7" -> "ld-linux.so.3"
                            | _ -> failwith "Specify --dynamic-linker for this target runtime."
                    let path = needFile name
                    match root with
                    | Some basePath -> "/" + Path.GetRelativePath(basePath, path).Replace('\\', '/')
                    | None -> path
            starts, ends, Some loader
        | _ -> options.StartFiles |> List.map Path.GetFullPath, options.EndFiles |> List.map Path.GetFullPath, None
    for path in startFiles @ endFiles @ (options.LinkerScript |> Option.toList) do
        if not (File.Exists path) then failwithf "Target link input does not exist: %s" path
    let modeArguments =
        match mode with
        | Console -> ["--no-pie"; "--export-dynamic"; "--entry=_start"; "--dynamic-linker=" + loader.Value]
        | Freestanding | Embedded -> ["--static"; "--entry=_start"]
        | Library -> ["--shared"]
    let libraries = if mode = Console then Set.add "c" libraries else libraries
    ["--lto-O0"; "--lto-CGO0"; "--fatal-warnings"; "-o"; Path.GetFullPath output]
    @ (root |> Option.map (fun path -> "--sysroot=" + path) |> Option.toList)
    // No host-CPU default: the CPU is the declared core's CpuModel (passed by
    // the caller), and a core that declares none gets the triple's generic CPU.
    @ modeArguments
    @ (options.LinkerScript |> Option.map (fun path -> "--script=" + Path.GetFullPath path) |> Option.toList)
    @ (directories |> List.map (fun path -> "-L" + path))
    @ startFiles @ inputs
    @ (libraries |> Set.toList |> List.map (fun name ->
        match options.Archives |> List.tryFind (fun input -> input.Library = name) with
        | Some input -> input.Path
        | None -> "-l" + name))
    @ endFiles

/// Project source-owned immutable declarations without inferring storage facts.
let immutableStorage operations =
    operations |> List.choose (function
        | Alex.Dialects.Core.Types.MLIROp.GlobalArray(name, _, authority) -> Some(name, authority)
        | _ -> None)

/// One LLD flavor per object format, each with its own LTO cache spelling.
/// The direct backend admits ELF today; another format adds its startup and
/// library recipe to `linkArguments`, not a second route.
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
        |> Result.bind (fun () -> StorageCommitment.realizeBitcodeWithOwnedObjects owner bitcodePath plans pool immutable)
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
let linkBitcode owner (observe: string -> Result<unit, string>) (request: LinkRequest) storage : Result<LinkRecipe, string> =
    try
        if not (elfTarget request.Target) then
            Error (sprintf "The direct LLVM backend currently emits ELF. Target %s requires a separate LLD PE/COFF, Mach-O or Wasm link profile." request.Target)
        elif request.Bitcode.IsEmpty then Error "The LLVM link requires current bitcode inputs"
        else
            let plans = StorageCommitment.plan request.Target storage |> Result.defaultWith failwith
            let options =
                if request.Options.LinkerScript.IsSome then request.Options else
                { request.Options with LinkerScript = StorageCommitment.linkerScript request.StorageScript plans }
            let linker, cache = linkerFor request.Target
            let bitcode = request.Bitcode |> List.map Path.GetFullPath
            let output = Path.GetFullPath request.Output
            let arguments =
                linkArguments request.Target request.Mode request.Libraries options bitcode output
                @ (request.Cpu |> Option.map (fun value -> ["--plugin-opt=mcpu=" + value]) |> Option.defaultValue [])
                @ (request.Cache |> Option.map (Path.GetFullPath >> cache) |> Option.defaultValue [])
            let recipe = arguments |> List.map (fun argument -> if argument = output then "{output}" else argument)
            let observed =
                match bitcode with
                | [single] -> single
                | _ ->
                    EnvironmentLLVM.LinkInputSet.write request.InputSet linker recipe bitcode
                    Path.GetFullPath request.InputSet
            request.Cache |> Option.iter (Directory.CreateDirectory >> ignore)
            observe observed
            |> Result.bind (fun () -> runArchiveLink owner linker arguments options.Archives output)
            |> Result.bind (fun () -> StorageCommitment.verifyNative output plans)
            |> Result.map (fun commitments ->
                if not commitments.IsEmpty then
                    commitments |> Core.JsonEncoding.list StorageCommitment.encodeCommitment |> Core.JsonEncoding.serialize
                    |> fun json -> File.WriteAllText(Path.ChangeExtension(request.StorageScript, ".json"), json)
                { Linker = linker; Arguments = recipe; Cache = request.Cache |> Option.map Path.GetFullPath; Observed = observed })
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
    if not (elfTarget targetTriple) then
        Error (sprintf "The direct LLVM backend currently emits ELF. Target %s requires a separate LLD PE/COFF, Mach-O or Wasm link profile." targetTriple)
    else
    try
        let llvmPath = Path.GetFullPath llvmPath
        let plans = StorageCommitment.plan targetTriple storage |> Result.defaultWith failwith
        realizeBitcode owner llvmPath targetTriple plans pool immutable
        |> Result.bind (fun bitcode ->
            linkBitcode owner observeBitcode
                { Bitcode = [bitcode]; Output = outputPath; Target = targetTriple; Mode = deploymentMode
                  Libraries = externLibraries; Options = linkOptions; Cpu = cpu; Cache = None
                  InputSet = Path.ChangeExtension(llvmPath, ".link-inputs")
                  StorageScript = Path.ChangeExtension(llvmPath, ".storage.ld") } storage)
        |> Result.map ignore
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
