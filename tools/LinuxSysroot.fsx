#load "../../Fidelity.Data/src/Fidelity.Data/SpanScanner.fs"
#load "../../Fidelity.Data/src/Fidelity.Data/JsonTypes.fs"
#load "../../Fidelity.Data/src/Fidelity.Data/JsonParser.fs"
#load "../../Fidelity.Data/src/Fidelity.Data/JsonSerializer.fs"
#load "../../Fidelity.Data/src/Fidelity.Data/Json.fs"
#load "SysrootPackage.fs"

open System
open System.IO
open System.Diagnostics

try
    match fsi.CommandLineArgs |> Array.skip 1 |> Array.toList with
    | ["export"; destination] ->
        if not (OperatingSystem.IsLinux()) || Runtime.InteropServices.RuntimeInformation.OSArchitecture <> Runtime.InteropServices.Architecture.X64 then
            failwith "Export this glibc x86-64 sysroot from Linux x64 (WSL is supported)."
        let start = ProcessStartInfo("dpkg-query", UseShellExecute = false, RedirectStandardOutput = true, CreateNoWindow = true)
        for arg in ["-W"; "libc6:amd64"; "libc6-dev:amd64"] do start.ArgumentList.Add arg
        use child = Process.Start start
        let packages = child.StandardOutput.ReadToEnd()
        child.WaitForExit()
        if child.ExitCode <> 0 then failwith "Install the target libc6 and libc6-dev packages before export."
        let provenance = File.ReadAllText "/etc/os-release" + "\n" + packages
        SysrootPackage.create "/" destination provenance
        printfn "Exported Linux target sysroot: %s" (Path.GetFullPath destination)
    | ["verify"; directory] ->
        SysrootPackage.verify directory
        printfn "Verified Linux target sysroot: %s" (Path.GetFullPath directory)
    | [] | ["--help"] -> printfn "Usage: dotnet fsi tools/LinuxSysroot.fsx -- export <new-directory> | verify <directory>"
    | _ -> failwith "Expected export or verify and a directory."
with error ->
    eprintfn "%s" error.Message
    exit 1
