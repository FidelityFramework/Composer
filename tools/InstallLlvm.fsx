#load "../src/Composer.Hosting/HostPlatform.fs"
#load "../src/Composer.Hosting/NativeToolSpecification.fs"
#load "../src/Composer.Hosting/NativeToolchain.Windows.fs"
#load "../src/Composer.Hosting/NativeToolchain.Linux.fs"

open System
open System.IO
open System.Diagnostics
open System.Security.Cryptography
open Composer.Hosting

let hash path =
    use stream = File.OpenRead path
    SHA256.HashData stream |> Convert.ToHexString |> fun value -> value.ToLowerInvariant()

let windows = OperatingSystem.IsWindows()
let specs = if windows then WindowsNativeToolchain.manifest else LinuxNativeToolchain.manifest
let files =
    specs |> List.filter (fun tool -> tool.Directory = "llvm-23.1.3")
    |> List.map (fun tool -> HostPlatform.executableName tool.Name, tool.Sha256)
    |> fun tools -> if windows then ("LLVM-C.dll", "46a13915e925a41e18714c152896fe1ea2d4cee3a6def0865fddc6b5ac8a5d81") :: tools else tools

let verify directory =
    for name, expected in files do
        let path = Path.Combine(directory, "bin", name)
        if not (File.Exists path) || hash path <> expected then failwithf "LLVM checksum mismatch: %s" path

try
    match fsi.CommandLineArgs |> Array.skip 1 |> Array.toList with
    | [archive] when not (archive.StartsWith("-", StringComparison.Ordinal)) ->
        if (not windows && not (OperatingSystem.IsLinux())) || Runtime.InteropServices.RuntimeInformation.OSArchitecture <> Runtime.InteropServices.Architecture.X64 then
            failwith "Reviewed LLVM packages support Windows/Linux x64."
        let archive = Path.GetFullPath archive
        let expected = if windows then "9ee6a2192fbb30c776415af529927f76ca6b5d1d55699bb1315f9878e610b5b8" else "14d2f701eb68fb799001bdea6231048f3990690fa2f406d563555ff8f744daba"
        if hash archive <> expected then failwith "Expected the official LLVM 23.1.3 archive for this host (Windows tar.xz or Linux tar.zst)."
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
                if not windows then
                    start.ArgumentList.Add "-I"
                    start.ArgumentList.Add "zstd --long=30"
                let prefix = if windows then "clang+llvm-23.1.3-x86_64-pc-windows-msvc" else "LLVM-23.1.3-Linux-X64"
                let names = (files |> List.map fst) @ (if windows then [] else ["lld"])
                for name in names do start.ArgumentList.Add (prefix + "/bin/" + name)
                use child = Process.Start start
                child.WaitForExit()
                if child.ExitCode <> 0 then failwithf "LLVM extraction failed (%d)." child.ExitCode
                verify staging
                Directory.Move(staging, destination)
            finally
                if Directory.Exists staging then Directory.Delete(staging, true)
        printfn "Verified LLVM host tools: %s" destination
    | [] | ["--help"] ->
        printfn "Usage: dotnet fsi tools/InstallLlvm.fsx -- <official-windows-tar.xz-or-linux-tar.zst>"
    | _ -> failwith "Expected the official LLVM archive path."
with error ->
    eprintfn "%s" error.Message
    exit 1
