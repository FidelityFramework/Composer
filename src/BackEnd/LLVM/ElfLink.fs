module BackEnd.LLVM.ElfLink

open System
open System.IO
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

/// Resolve only the selected target's runtime. Native Linux has a convenience
/// profile for its installed libc; a cross runtime needs a sysroot or explicit inputs.
let arguments nativeLinux (target: string) mode libraries (options: NativeLinkOptions) inputs output : Result<string list, string> =
    result {
        let! root =
            match options.Sysroot with
            | Some path -> ioOp (fun () -> Some (Path.GetFullPath path))
            | None -> Ok None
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
        let! explicitDirs = options.LibraryPaths |> mapList (fun p -> ioOp (fun () -> Path.GetFullPath p))
        let directories = explicitDirs @ runtimeDirectories |> List.distinct
        let findFile name = directories |> List.tryPick (fun directory ->
            let path = Path.Combine(directory, name)
            if File.Exists path then Some path else None)
        let needFile name =
            match findFile name with
            | Some path -> Ok path
            | None ->
                Error (sprintf "Target runtime file %s is missing. Supply --sysroot or explicit --link-start-file/--link-end-file and --link-library-path inputs." name)
        let! startFiles, endFiles, modeArguments =
            match mode with
            | Console ->
                result {
                    do! require linux "Console startup discovery currently supports Linux ELF; provide another deployment mode for a bare-metal target."
                    do! require (nativeLinux || root.IsSome || not options.StartFiles.IsEmpty)
                            "A cross-target console link requires --sysroot or explicit startup objects; host runtime files are not used."
                    let! starts =
                        if options.StartFiles.IsEmpty then
                            result {
                                let! crt1 = needFile "crt1.o"
                                let! crti = needFile "crti.o"
                                return [crt1; crti]
                            }
                        else options.StartFiles |> mapList (fun p -> ioOp (fun () -> Path.GetFullPath p))
                    let! ends =
                        if options.StartFiles.IsEmpty && options.EndFiles.IsEmpty then
                            needFile "crtn.o" |> Result.map List.singleton
                        else options.EndFiles |> mapList (fun p -> ioOp (fun () -> Path.GetFullPath p))
                    let! loader =
                        match options.DynamicLinker with
                        | Some path -> Ok path
                        | None ->
                            result {
                                let arch = target.Split('-')[0]
                                let! name =
                                    if target.Contains("musl") then Ok ("ld-musl-" + arch + ".so.1")
                                    else
                                        match arch with
                                        | "x86_64" -> Ok "ld-linux-x86-64.so.2"
                                        | "aarch64" -> Ok "ld-linux-aarch64.so.1"
                                        | "i386" | "i686" -> Ok "ld-linux.so.2"
                                        | "riscv64" -> Ok "ld-linux-riscv64-lp64d.so.1"
                                        | "arm" | "armv7" when target.EndsWith("hf") -> Ok "ld-linux-armhf.so.3"
                                        | "arm" | "armv7" -> Ok "ld-linux.so.3"
                                        | _ -> Error "Specify --dynamic-linker for this target runtime."
                                let! path = needFile name
                                match root with
                                | Some basePath ->
                                    let! rel = ioOp (fun () -> "/" + Path.GetRelativePath(basePath, path).Replace('\\', '/'))
                                    return rel
                                | None -> return path
                            }
                    return starts, ends, ["--no-pie"; "--export-dynamic"; "--entry=_start"; "--dynamic-linker=" + loader]
                }
            | Freestanding | Embedded ->
                result {
                    let! starts = options.StartFiles |> mapList (fun p -> ioOp (fun () -> Path.GetFullPath p))
                    let! ends = options.EndFiles |> mapList (fun p -> ioOp (fun () -> Path.GetFullPath p))
                    return starts, ends, ["--static"; "--entry=_start"]
                }
            | Library ->
                result {
                    let! starts = options.StartFiles |> mapList (fun p -> ioOp (fun () -> Path.GetFullPath p))
                    let! ends = options.EndFiles |> mapList (fun p -> ioOp (fun () -> Path.GetFullPath p))
                    return starts, ends, ["--shared"]
                }
        for path in startFiles @ endFiles @ (options.LinkerScript |> Option.toList) do
            do! require (File.Exists path) (sprintf "Target link input does not exist: %s" path)
        let libraries = if mode = Console then Set.add "c" libraries else libraries
        let! fullOutput = ioOp (fun () -> Path.GetFullPath output)
        let! scriptArgs =
            match options.LinkerScript with
            | Some path -> ioOp (fun () -> ["--script=" + Path.GetFullPath path])
            | None -> Ok []
        return
            ["--lto-O0"; "--lto-CGO0"; "--fatal-warnings"; "-o"; fullOutput]
            @ (root |> Option.map (fun path -> "--sysroot=" + path) |> Option.toList)
            // No host-CPU default: the CPU is the declared core's CpuModel (passed by
            // the caller), and a core that declares none gets the triple's generic CPU.
            @ modeArguments
            @ scriptArgs
            @ (directories |> List.map (fun path -> "-L" + path))
            @ startFiles @ inputs
            @ (libraries |> Set.toList |> List.map (fun name ->
                match options.Archives |> List.tryFind (fun input -> input.Library = name) with
                | Some input -> input.Path
                | None -> "-l" + name))
            @ endFiles
    }
