#load "../src/Composer.Hosting/HostPlatform.fs"
#load "../src/Composer.Hosting/NativeToolSpecification.fs"
#load "../src/Composer.Hosting/NativeToolchain.Linux.fs"

open System
open System.IO
open System.Diagnostics
open System.Security.Cryptography
open Composer.Hosting

let hash path =
    use stream = File.OpenRead path
    Convert.ToHexString(SHA256.HashData stream).ToLowerInvariant()

let specs = LinuxNativeToolchain.manifest |> List.filter (fun tool -> tool.Directory = "mlir-22.1.8")
let verify directory =
    for tool in specs do
        let path = Path.Combine(directory, "bin", tool.Name)
        if not (File.Exists path) || hash path <> tool.Sha256 then failwithf "MLIR checksum mismatch: %s" path

try
    match fsi.CommandLineArgs |> Array.skip 1 |> Array.toList with
    | [archive] when not (archive.StartsWith("-", StringComparison.Ordinal)) ->
        if not (OperatingSystem.IsLinux()) || Runtime.InteropServices.RuntimeInformation.OSArchitecture <> Runtime.InteropServices.Architecture.X64 then
            failwith "This MLIR package is for Linux x64."
        let archive = Path.GetFullPath archive
        if hash archive <> "df0e1ecf16caf3489a272a5eea4eec9b0d82878f6477fa309504f918a0006384" then
            failwith "Expected official LLVM-22.1.8-Linux-X64.tar.xz."
        let root = HostPlatform.toolchainRoots () |> List.head
        let destination = Path.Combine(root, "mlir-22.1.8")
        if Directory.Exists destination then verify destination
        else
            Directory.CreateDirectory root |> ignore
            let staging = Path.Combine(root, ".mlir-stage-" + Guid.NewGuid().ToString("N"))
            Directory.CreateDirectory staging |> ignore
            try
                let start = ProcessStartInfo("tar", UseShellExecute = false, CreateNoWindow = true)
                for arg in ["-xf"; archive; "-C"; staging; "--strip-components=1"] do start.ArgumentList.Add arg
                for tool in specs do start.ArgumentList.Add ("LLVM-22.1.8-Linux-X64/bin/" + tool.Name)
                use child = Process.Start start
                child.WaitForExit()
                if child.ExitCode <> 0 then failwithf "MLIR extraction failed (%d)." child.ExitCode
                verify staging
                Directory.Move(staging, destination)
            finally
                if Directory.Exists staging then Directory.Delete(staging, true)
        printfn "Verified Linux MLIR tools: %s" destination
    | [] | ["--help"] -> printfn "Usage: dotnet fsi tools/InstallLinuxMlir.fsx -- <LLVM-22.1.8-Linux-X64.tar.xz>"
    | _ -> failwith "Expected the official Linux MLIR archive."
with error ->
    eprintfn "%s" error.Message
    exit 1
