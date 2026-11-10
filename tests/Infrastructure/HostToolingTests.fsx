#load "../../src/Composer.Hosting/HostPlatform.fs"
#load "../../src/Composer.Hosting/NativeLibraries.fs"
#load "../../src/Composer.Hosting/NativeToolchain.Linux.fs"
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
    let owner = ManagedTools.create()
    try
        let output = Tool.runSynchronously owner (ToolRequest.create "dotnet" ["--version"]) |> Result.defaultWith failwith
        equal "managed tool exit" 0 output.ExitCode
        require "managed tool output" (not (String.IsNullOrWhiteSpace output.StandardOutput))
        let bound = NativeToolchain.bind { ManifestSha256 = "test"; Tools = [] } ignore owner
        require "unverified optimizer refused" (Result.isError (bound.Start (ToolRequest.create "opt" [])))
        require "compiler driver refused" (Result.isError (bound.Start (ToolRequest.create "clang" [])))
    finally
        owner.Seal()
        owner.RetireAsync() |> Async.RunSynchronously |> Result.defaultWith failwith
    printfn "Host tooling checks passed (%s)." System.Runtime.InteropServices.RuntimeInformation.OSDescription
finally
    Directory.Delete(directory, true)
