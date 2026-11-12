module BackEnd.LLVM.WindowsLink

open System.IO
open Core.Types.Dialects
open Core.Types.Pipeline

let target = "x86_64-pc-windows-msvc"

let arguments mode libraries (options: NativeLinkOptions) (cpu: string option) inputs output =
    if mode <> Console then failwith "Windows PE currently supports only the explicit console runtime."
    if options.Sysroot.IsSome || not options.LibraryPaths.IsEmpty || not options.StartFiles.IsEmpty
       || not options.EndFiles.IsEmpty || options.DynamicLinker.IsSome || options.LinkerScript.IsSome then
        failwith "Windows PE requires explicit import archives; ELF runtime and library-search options are not supported."
    if cpu.IsSome then failwith "Windows PE CPU overrides are not yet admitted."
    let declared = options.Archives |> List.map _.Library |> Set.ofList
    if declared <> libraries || not (Set.contains "kernel32" declared) then
        failwith "Windows PE requires an explicit kernel32 archive and an exact archive for every declared library."
    ["/machine:x64"; "/subsystem:console"; "/entry:composer_entry"; "/nodefaultlib"; "/wx"
     "/opt:lldlto=0"; "/opt:noref"; "/opt:noicf"; "/out:" + Path.GetFullPath output]
    @ inputs @ (options.Archives |> List.map _.Path)
