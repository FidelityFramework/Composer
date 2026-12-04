/// LLVM IR -> target bitcode / native object -> LLD / Windows PE & ELF linking.
/// Zero `Alex.MLIROp`, zero `Fidelity.PSG`, zero custom MLIR plugins.
module BackEnd.LLVM.Codegen

open System
open System.IO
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
        elif RuntimeInformation.IsOSPlatform(OSPlatform.Windows) then Some (arch + "-pc-windows-msvc")
        elif RuntimeInformation.IsOSPlatform(OSPlatform.OSX) then Some (arch + "-apple-darwin")
        else None)

let getDefaultTarget () : Result<string, string> =
    match hostTriple () with
    | Some triple -> Ok triple
    | None ->
        Error $"backend (LLVM) has no established triple for build host {RuntimeInformation.ProcessArchitecture} on {RuntimeInformation.OSDescription}"

let private resolveTool (tool: string) : string =
    let exeName = if OperatingSystem.IsWindows() then tool + ".exe" else tool
    let localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData)
    let toolchainCandidates =
        if String.IsNullOrEmpty localApp then []
        else
            [ Path.Combine(localApp, "Composer", "toolchains", "llvm-23.1.3", "bin", exeName)
              Path.Combine(localApp, "Composer", "toolchains", "mlir-22.1.8", "bin", exeName) ]
    match toolchainCandidates |> List.tryFind File.Exists with
    | Some found -> found
    | None ->
        let paths = Environment.GetEnvironmentVariable "PATH" |> Option.ofObj |> Option.defaultValue ""
        match Composer.Hosting.HostPlatform.tryFindInDirectories (Composer.Hosting.HostPlatform.pathDirectories paths) tool with
        | Some found -> found
        | None ->
            let candidates =
                [ Path.Combine(@"C:\tools\llvm-22\bin", exeName)
                  Path.Combine(@"C:\Program Files\LLVM\bin", exeName) ]
            candidates |> List.tryFind File.Exists |> Option.defaultValue tool

let private run owner tool (arguments: string list) =
    let resolved = resolveTool tool
    Composer.Hosting.Tool.runSynchronously owner (Composer.Hosting.ToolRequest.create resolved arguments)
    |> Result.bind (fun output ->
        if output.ExitCode = 0 then Ok ()
        else Error $"{tool} failed ({output.ExitCode}): {output.StandardError}{output.StandardOutput}")

let private summarizeBitcode owner path : Result<unit, string> =
    let summarized = path + ".summary.tmp"
    let outcome =
        run owner "opt" ["-passes=no-op-module"; "-module-summary"; "-module-hash"; path; "-o"; summarized]
        |> Result.bind (fun () ->
            ioOp (fun () -> File.Move(summarized, path, true))
            |> Result.mapError (fun msg -> "Bitcode realization failed: " + msg))
    let cleanup =
        ioOp (fun () -> if File.Exists summarized then File.Delete summarized)
        |> Result.mapError (fun msg -> "Bitcode realization failed: " + msg)
    match outcome, cleanup with
    | Error err1, Error err2 -> Error (err1 + "; " + err2)
    | Error err, Ok () -> Error err
    | Ok (), Error err -> Error err
    | Ok (), Ok () -> Ok ()

let private elfTarget (triple: string) =
    not (["windows"; "mingw"; "darwin"; "apple"; "wasm"] |> List.exists (fun s -> triple.Contains(s, StringComparison.OrdinalIgnoreCase)))

/// Inspect static archive members (`!<arch>\n`) and classify member formats:
/// "native-objects", "llvm-bitcode", or "mixed".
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
        if current = archives then Ok ()
        else Error "Explicit archive inputs changed; reserve and build a new generation")

let private runArchiveLink owner linker arguments archives outputPath : Result<unit, string> =
    if List.isEmpty archives then
        run owner linker arguments
    else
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

            let arguments =
                arguments
                |> List.map (fun argument ->
                    snapshots
                    |> List.tryPick (fun (input, path) -> if argument = input.Path then Some path else None)
                    |> Option.defaultValue argument)

            do! run owner linker arguments
            do! validateArchives archives
        }

let linkerFor (triple: string) =
    if triple.Contains("wasm", StringComparison.OrdinalIgnoreCase) then "wasm-ld", (fun (directory: string) -> ["--thinlto-cache-dir=" + directory])
    elif ["darwin"; "apple"] |> List.exists (fun s -> triple.Contains(s, StringComparison.OrdinalIgnoreCase)) then "ld64.lld", (fun directory -> ["-cache_path_lto"; directory])
    elif ["windows"; "mingw"] |> List.exists (fun s -> triple.Contains(s, StringComparison.OrdinalIgnoreCase)) then "lld-link", (fun directory -> ["/lldltocache:" + directory])
    else "ld.lld", (fun directory -> ["--thinlto-cache-dir=" + directory])

/// Verify and serialize one LLVM module as target bitcode.
let realizeBitcode owner (llvmPath: string) (targetTriple: string) : Result<string, string> =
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
            return! Error (sprintf "Bitcode realization failed: LLVM IR declares target %s, but the backend selected %s." target targetTriple)
        | _ -> ()
        let! bitcodePath = ioOp (fun () -> Path.ChangeExtension(llvmPath, ".bc")) |> Result.mapError (fun msg -> "Bitcode realization failed: " + msg)
        let! coroutines = ioOp (fun () -> File.ReadAllText(llvmPath).Contains("@llvm.coro."))
        let passes = if coroutines then "coro-early,cgscc(coro-split),coro-cleanup" else "no-op-module"
        do! run owner "opt" ["-mtriple=" + targetTriple; "-passes=" + passes; llvmPath; "-o"; bitcodePath]
        do! summarizeBitcode owner bitcodePath
        return bitcodePath
    }

type LinkRequest = {
    Bitcode: string list
    Output: string
    Target: string
    Mode: DeploymentMode
    Libraries: Set<string>
    Options: NativeLinkOptions
    Cpu: string option
    Cache: string option
}

type LinkRecipe = { Linker: string; Arguments: string list; Cache: string option; Observed: string }

let private findWindowsKernel32Lib () : string option =
    let kitsRoot = @"C:\Program Files (x86)\Windows Kits\10\Lib"
    if not (Directory.Exists kitsRoot) then None
    else
        Directory.GetDirectories(kitsRoot)
        |> Array.sortDescending
        |> Array.tryPick (fun verDir ->
            let p = Path.Combine(verDir, "um", "x64", "kernel32.Lib")
            if File.Exists p then Some p else None)

/// Direct zero-CRT Windows PE compilation directly from in-memory LLVM IR via in-process `LLVM-C.dll` + `lld-link.exe`.
let compileWindowsZeroCrtExeFromIr owner (irText: string) (outputPath: string) (usesStdout: bool) : Result<unit, string> =
    let fullOut =
        let p = Path.GetFullPath outputPath
        if p.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) then p else p + ".exe"
    Directory.CreateDirectory(Path.GetDirectoryName fullOut) |> ignore
    let objPath = Path.ChangeExtension(fullOut, ".obj")
    match Fidelity.PHG.Mlir.NativeToolchainRunner.discoverToolchain () with
    | Error e -> Error ("Windows native toolchain discovery failed: " + e)
    | Ok tools ->
        match Fidelity.PHG.Mlir.NativeToolchainRunner.emitWindowsObjectFile tools irText objPath with
        | Error e -> Error ("Windows object codegen failed: " + e)
        | Ok () ->
            let needsKernel32 =
                usesStdout
                || irText.Contains("GetStdHandle", StringComparison.Ordinal)
                || irText.Contains("GetSystemTimeAsFileTime", StringComparison.Ordinal)
                || irText.Contains("Sleep", StringComparison.Ordinal)
            let kernel32 =
                if needsKernel32 then
                    if not (String.IsNullOrWhiteSpace tools.Kernel32LibPath) && File.Exists tools.Kernel32LibPath then
                        [ tools.Kernel32LibPath ]
                    else
                        findWindowsKernel32Lib () |> Option.toList
                else []
            let args =
                [ "/subsystem:console"
                  "/entry:main"
                  "/nodefaultlib"
                  "/opt:lldlto=0"
                  "/opt:noref"
                  "/opt:noicf"
                  "/incremental:no"
                  "/stack:1048576,1048576"
                  "/out:" + fullOut
                  objPath ]
                @ kernel32
            let res = run owner tools.LldLinkPath args
            if File.Exists objPath then try File.Delete objPath with _ -> ()
            res

/// Direct zero-CRT Windows PE compilation via in-process `LLVM-C.dll` + `lld-link.exe`.
let compileWindowsZeroCrtExe (llvmPath: string) (outputPath: string) (usesStdout: bool) : Result<unit, string> =
    let irText = File.ReadAllText(llvmPath)
    Composer.Hosting.ManagedTools.withOwner (fun owner -> compileWindowsZeroCrtExeFromIr owner irText outputPath usesStdout)

let linkBitcode owner (observe: string -> Result<unit, string>) (request: LinkRequest) : Result<LinkRecipe, string> =
    if not (elfTarget request.Target || request.Target = WindowsLink.target) then
        Error (sprintf "Target %s requires a separate LLD link profile; this backend admits ELF and Windows AMD64 PE/COFF." request.Target)
    elif request.Bitcode.IsEmpty then Error "The LLVM link requires current bitcode inputs"
    else
        let prefix msg = sprintf "Native compilation failed: %s" msg
        result {
            let linker, cache = linkerFor request.Target
            let! bitcode = request.Bitcode |> mapList (fun p -> ioOp (fun () -> Path.GetFullPath p)) |> Result.mapError prefix
            let! output = ioOp (fun () -> Path.GetFullPath request.Output) |> Result.mapError prefix
            do! validateArchives request.Options.Archives |> Result.mapError prefix
            let archiveLibraries = request.Options.Archives |> List.map _.Library |> Set.ofList
            do! require (Set.isSubset archiveLibraries request.Libraries)
                    (prefix "An explicit archive does not name a current declared link library")
            let! baseArguments =
                (if request.Target = WindowsLink.target then
                    WindowsLink.arguments request.Mode request.Libraries request.Options request.Cpu bitcode output
                 else
                    let nativeLinux = RuntimeInformation.IsOSPlatform(OSPlatform.Linux) && hostTriple () = Some request.Target
                    ElfLink.arguments nativeLinux request.Target request.Mode request.Libraries request.Options bitcode output
                    |> Result.map (fun args -> args @ (request.Cpu |> Option.map (fun value -> ["--plugin-opt=mcpu=" + value]) |> Option.defaultValue [])))
                |> Result.mapError prefix
            let! cacheArgs, resolvedCache =
                match request.Cache with
                | Some c -> ioOp (fun () -> let full = Path.GetFullPath c in cache full, Some full) |> Result.mapError prefix
                | None -> Ok ([], None)
            let arguments = baseArguments @ cacheArgs
            let recipe = arguments |> List.map (fun argument ->
                if argument = output then "{output}"
                elif request.Target = WindowsLink.target && argument = "/out:" + output then "/out:{output}"
                else argument)
            let observed = bitcode.Head
            match request.Cache with
            | Some c -> do! ioOp (fun () -> Directory.CreateDirectory c |> ignore) |> Result.mapError prefix
            | None -> ()
            do! observe observed
            do! runArchiveLink owner linker arguments request.Options.Archives output
            return { Linker = linker; Arguments = recipe; Cache = resolvedCache; Observed = observed }
        }

let compileToNativeWithOwnedObserver owner
    (observeBitcode: string -> Result<unit, string>)
    (llvmPath: string)
    (outputPath: string)
    (targetTriple: string)
    (deploymentMode: DeploymentMode)
    (externLibraries: Set<string>)
    (linkOptions: NativeLinkOptions)
    (cpu: string option)
    (usesStdout: bool) : Result<unit, string> =
    let isWindowsTarget = targetTriple.Contains("windows", StringComparison.OrdinalIgnoreCase) || targetTriple.Contains("mingw", StringComparison.OrdinalIgnoreCase)
    if isWindowsTarget && OperatingSystem.IsWindows() && linkOptions = NativeLinkOptions.Empty && Set.isEmpty externLibraries then
        observeBitcode (Path.GetFullPath llvmPath)
        |> Result.bind (fun () -> compileWindowsZeroCrtExe llvmPath outputPath usesStdout)
    elif not (elfTarget targetTriple || targetTriple = WindowsLink.target) then
        Error (sprintf "Target %s requires a separate LLD link profile; this backend admits ELF and Windows AMD64 PE/COFF." targetTriple)
    else
        result {
            let! bitcode = realizeBitcode owner llvmPath targetTriple
            let! _ =
                linkBitcode owner observeBitcode
                    { Bitcode = [bitcode]; Output = outputPath; Target = targetTriple; Mode = deploymentMode
                      Libraries = externLibraries; Options = linkOptions; Cpu = cpu; Cache = None }
            return ()
        }

let compileToNative llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu =
    Composer.Hosting.ManagedTools.withOwner (fun owner ->
        compileToNativeWithOwnedObserver owner (fun _ -> Ok ()) llvmPath outputPath targetTriple deploymentMode externLibraries linkOptions cpu false)
