#load "../src/Composer.Hosting/HostPlatform.fs"
#load "../src/Composer.Hosting/NativeToolSpecification.fs"
#load "../src/Composer.Hosting/NativeToolchain.Windows.fs"
#load "MlirPackage.fs"

open System
open System.IO
open Composer.Hosting

try
    match fsi.CommandLineArgs |> Array.skip 1 |> Array.toList with
    | [archive] when not (archive.StartsWith("-", StringComparison.Ordinal)) ->
        if not (OperatingSystem.IsWindows()) || Runtime.InteropServices.RuntimeInformation.OSArchitecture <> Runtime.InteropServices.Architecture.X64 then
            failwith "This MLIR package is for Windows x64. Linux keeps its separate reviewed manifest."
        if List.isEmpty WindowsNativeToolchain.manifest then failwith "No Windows MLIR package has been admitted."
        let destination = Path.Combine(HostPlatform.toolchainRoots () |> List.head, "mlir-22.1.8")
        MlirPackage.install (Path.GetFullPath archive) destination (WindowsNativeToolchain.manifest |> List.filter (fun tool -> tool.Directory = "mlir-22.1.8"))
        printfn "Verified Windows MLIR tools: %s" destination
    | [] | ["--help"] -> printfn "Usage: dotnet fsi tools/InstallMlir.fsx -- <reviewed-windows-mlir.zip>"
    | _ -> failwith "Expected a reviewed MLIR zip path."
with error ->
    eprintfn "%s" error.Message
    exit 1
