#load "../../src/Composer.Hosting/HostPlatform.fs"
#load "../../src/Composer.Hosting/NativeLibraries.fs"
#load "../../src/Composer.Hosting/NativeToolSpecification.fs"
#load "../../src/Composer.Hosting/NativeToolchain.Linux.fs"
#load "../../src/Composer.Hosting/NativeToolchain.Windows.fs"
#load "../../src/Composer.Hosting/Tools.fs"

open System
open System.IO
open Composer.Hosting

let equal label expected actual =
    if expected <> actual then failwithf "%s: expected %A, got %A" label expected actual
let require label value = if not value then failwith label
let directory = Path.Combine(Path.GetTempPath(), "composer host checks " + Guid.NewGuid().ToString("N"))
Directory.CreateDirectory directory |> ignore
try
    let binary = Path.Combine(directory, HostPlatform.executableName "fixture")
    File.WriteAllText(binary, "fixture")
    equal "find a tool in a directory with spaces" (Some binary) (HostPlatform.tryFindInDirectories [directory] "fixture")
    equal "missing tool" None (HostPlatform.tryFindInDirectories [directory] "absent")
    equal "empty path" [] (HostPlatform.pathDirectories null)
    equal "path separator" [directory; "other"] (HostPlatform.pathDirectories (directory + string Path.PathSeparator + "other"))
    equal "explicit LLVM override stays exact" [Path.Combine(directory, "missing-library")]
        (NativeLibraries.llvmCandidates (Some(Path.Combine(directory, "missing-library"))))
    if OperatingSystem.IsWindows() then
        equal "Windows executable suffix" "opt.exe" (HostPlatform.executableName "opt")
        equal "no doubled suffix" "OPT.EXE" (HostPlatform.executableName "OPT.EXE")
        equal "route Windows executable spelling" "opt" (HostPlatform.toolName "OPT.EXE")
        require "Windows path equality" (HostPlatform.samePath binary (binary.ToUpperInvariant()))
        require "no Linux mount roots on Windows" (HostPlatform.toolchainRoots () |> List.forall (fun path -> not (path.Contains("/mnt/apps"))))
        require "Installed Windows LLVM C API is preferred"
            ((NativeLibraries.llvmCandidates None).Head = Path.Combine(HostPlatform.toolchainRoots () |> List.head, "llvm-23.1.3", "bin", "LLVM-C.dll"))
    let owner = ManagedTools.create()
    try
        let output = Tool.runSynchronously owner (ToolRequest.create "dotnet" ["--version"]) |> Result.defaultWith failwith
        equal "managed tool exit" 0 output.ExitCode
        require "managed tool output" (not (String.IsNullOrWhiteSpace output.StandardOutput))
        let bound = NativeToolchain.bind { ManifestSha256 = "test"; Tools = [] } ignore owner
        require "unverified optimizer refused" (Result.isError (bound.Start (ToolRequest.create "opt" [])))
        require "compiler driver refused" (Result.isError (bound.Start (ToolRequest.create "clang" [])))
        if OperatingSystem.IsWindows() then
            require "exe driver cannot bypass refusal" (Result.isError (bound.Start (ToolRequest.create "CLANG.EXE" [])))
            require "exe tool cannot bypass manifest" (Result.isError (bound.Start (ToolRequest.create "OPT.EXE" [])))
            let optimizer = NativeToolchain.manifest |> List.find (fun tool -> tool.Name = "opt")
            require "Windows has its own optimizer checksum" (optimizer.Sha256 <> (LinuxNativeToolchain.manifest |> List.find (fun tool -> tool.Name = "opt")).Sha256)
        let fixture = Path.Combine(directory, "argument fixture.fsx")
        File.WriteAllText(fixture, "printfn \"%s\" (fsi.CommandLineArgs |> Array.skip 1 |> String.concat \"|\")\neprintfn \"fixture stderr\"\nexit 23\n")
        let result = Tool.runSynchronously owner (ToolRequest.create "dotnet" ["fsi"; fixture; "--"; "a b"; "quoted \"value\""]) |> Result.defaultWith failwith
        equal "child exit code retained" 23 result.ExitCode
        equal "argument boundaries retained" "a b|quoted \"value\"" (result.StandardOutput.Trim())
        require "stderr drained" (result.StandardError.Contains "fixture stderr")
    finally
        owner.Seal()
        owner.RetireAsync() |> Async.RunSynchronously |> Result.defaultWith failwith
    printfn "Host tooling checks passed (%s)." System.Runtime.InteropServices.RuntimeInformation.OSDescription
finally
    Directory.Delete(directory, true)
