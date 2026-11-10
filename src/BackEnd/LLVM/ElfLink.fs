module BackEnd.LLVM.ElfLink

open System
open System.IO
open Core.Types.Dialects
open Core.Types.Pipeline

/// Resolve only the selected target's runtime. Native Linux has a convenience
/// profile for its installed libc; a cross runtime needs a sysroot or explicit inputs.
let arguments nativeLinux (target: string) mode libraries (options: NativeLinkOptions) inputs output =
    let root = options.Sysroot |> Option.map Path.GetFullPath
    let onTarget (path: string) =
        match root with
        | Some basePath -> Path.Combine(basePath, path.TrimStart('/'))
        | None -> path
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
