#load "../src/Composer.Hosting/HostPlatform.fs"
#load "../src/Composer.Hosting/NativeToolSpecification.fs"
#load "../src/Composer.Hosting/NativeToolchain.Windows.fs"

open System
open System.IO
open System.Diagnostics
open System.Security.Cryptography
open Composer.Hosting

let hash path =
    use stream = File.OpenRead path
    SHA256.HashData stream |> Convert.ToHexString |> fun value -> value.ToLowerInvariant()

let verify directory =
    let files =
        WindowsNativeToolchain.manifest
        |> List.filter (fun tool -> tool.Directory = "llvm-23.1.3")
        |> List.map (fun tool -> tool.Name + ".exe", tool.Sha256)
    for name, expected in ("LLVM-C.dll", "46a13915e925a41e18714c152896fe1ea2d4cee3a6def0865fddc6b5ac8a5d81") :: files do
        let path = Path.Combine(directory, "bin", name)
        if not (File.Exists path) || hash path <> expected then failwithf "LLVM checksum mismatch: %s" path

try
    match fsi.CommandLineArgs |> Array.skip 1 |> Array.toList with
    | [archive] when not (archive.StartsWith("-", StringComparison.Ordinal)) ->
        if not (OperatingSystem.IsWindows()) || Runtime.InteropServices.RuntimeInformation.OSArchitecture <> Runtime.InteropServices.Architecture.X64 then
            failwith "This LLVM package is for Windows x64."
        let archive = Path.GetFullPath archive
        if hash archive <> "9ee6a2192fbb30c776415af529927f76ca6b5d1d55699bb1315f9878e610b5b8" then
            failwith "Expected the official clang+llvm-23.1.3-x86_64-pc-windows-msvc.tar.xz archive."
        let root = HostPlatform.toolchainRoots () |> List.head
        let destination = Path.Combine(root, "llvm-23.1.3")
        if Directory.Exists destination then verify destination
        else
            Directory.CreateDirectory root |> ignore
            let staging = Path.Combine(root, ".llvm-stage-" + Guid.NewGuid().ToString("N"))
            Directory.CreateDirectory staging |> ignore
            try
                let start = ProcessStartInfo("tar")
                start.UseShellExecute <- false
                start.CreateNoWindow <- true
                for arg in ["-xf"; archive; "-C"; staging; "--strip-components=1"] do start.ArgumentList.Add arg
                for name in ["opt.exe"; "llvm-dis.exe"; "ld.lld.exe"; "lld-link.exe"; "LLVM-C.dll"] do
                    start.ArgumentList.Add ("clang+llvm-23.1.3-x86_64-pc-windows-msvc/bin/" + name)
                use child = Process.Start start
                child.WaitForExit()
                if child.ExitCode <> 0 then failwithf "LLVM extraction failed (%d)." child.ExitCode
                verify staging
                Directory.Move(staging, destination)
            finally
                if Directory.Exists staging then Directory.Delete(staging, true)
        printfn "Verified Windows LLVM tools and C API: %s" destination
    | [] | ["--help"] ->
        printfn "Usage: dotnet fsi tools/InstallLlvm.fsx -- <clang+llvm-23.1.3-x86_64-pc-windows-msvc.tar.xz>"
    | _ -> failwith "Expected the official LLVM archive path."
with error ->
    eprintfn "%s" error.Message
    exit 1
