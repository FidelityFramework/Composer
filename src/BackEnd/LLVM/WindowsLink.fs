module BackEnd.LLVM.WindowsLink

open System
open System.IO
open Core.Types.Dialects
open Core.Types.Pipeline

let target = "x86_64-pc-windows-msvc"

[<Literal>]
let committedStackBytes = 1048576L

let private ioOp (f: unit -> 'T) : Result<'T, string> =
    try Ok (f ())
    with
    | :? IOException | :? UnauthorizedAccessException | :? ArgumentException | :? NotSupportedException as ex -> Error ex.Message

let arguments mode libraries (options: NativeLinkOptions) (cpu: string option) inputs output : Result<string list, string> =
    if mode <> Console then Error "Windows PE currently supports only the explicit console runtime."
    elif options.Sysroot.IsSome || not options.LibraryPaths.IsEmpty || not options.StartFiles.IsEmpty
       || not options.EndFiles.IsEmpty || options.DynamicLinker.IsSome || options.LinkerScript.IsSome then
        Error "Windows PE requires explicit import archives; ELF runtime and library-search options are not supported."
    elif cpu.IsSome then Error "Windows PE CPU overrides are not yet admitted."
    else
        let declared = options.Archives |> List.map _.Library |> Set.ofList
        if declared <> libraries || not (Set.contains "kernel32" declared) then
            Error "Windows PE requires an explicit kernel32 archive and an exact archive for every declared library."
        else
            let stackFlag = sprintf "/stack:%d,%d" committedStackBytes committedStackBytes
            ioOp (fun () -> Path.GetFullPath output)
            |> Result.map (fun fullOutput ->
                ["/machine:x64"; "/subsystem:console"; "/entry:composer_entry"; "/nodefaultlib"; stackFlag; "/wx"
                 "/opt:lldlto=0"; "/opt:noref"; "/opt:noicf"; "/out:" + fullOutput]
                @ inputs @ (options.Archives |> List.map _.Path))
