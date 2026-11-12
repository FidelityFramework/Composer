#load "../../../src/Composer.Hosting/HostPlatform.fs"
#load "../../../src/Composer.Hosting/NativeLibraries.fs"
#load "../../../src/Composer.Hosting/NativeToolSpecification.fs"
#load "../../../src/Composer.Hosting/NativeToolchain.Linux.fs"
#load "../../../src/Composer.Hosting/NativeToolchain.Windows.fs"
#load "../../../src/Composer.Hosting/Tools.fs"

open System
open System.IO
open System.Diagnostics
open Composer.Hosting

if not (OperatingSystem.IsWindows()) then failwith "Run this suite on Windows."
let require label value = if not value then failwith label
let directory = Path.Combine(Path.GetTempPath(), "composer Windows admission " + Guid.NewGuid().ToString("N"))
Directory.CreateDirectory directory |> ignore
let owner = ManagedTools.create()
try
    let mutable starts = 0
    let observed = { owner with Start = fun request -> starts <- starts + 1; owner.Start request }
    let bound = NativeToolchain.bind { ManifestSha256="mutation"; Tools=[] } ignore observed
    let failures = ResizeArray<string>()
    for name in ["opt"; "clang"] do
        let binary = Path.Combine(directory,name + ".exe")
        File.Copy(Path.Combine(Environment.SystemDirectory,"cmd.exe"),binary)
        for alias in [binary + "."; binary + " "; "\"" + binary + "\""] do
            let info = ProcessStartInfo(alias,UseShellExecute=false)
            for argument in ["/d";"/c";"exit 23"] do info.ArgumentList.Add argument
            use child = Process.Start info
            child.WaitForExit()
            require ("Windows must execute the alias: " + alias) (child.ExitCode=23)
            let result = Tool.runSynchronously bound (ToolRequest.create alias ["/d";"/c";"exit 23"])
            if Result.isOk result || starts<>0 then failures.Add alias
    require ("Native admission bypassed by: " + String.concat "; " failures) (failures.Count=0)
    for name in ["OPT.EXE";"CLANG.EXE"] do
        require "Canonical unverified tools remain refused" (bound.Start(ToolRequest.create name []) |> Result.isError)
    let binary = Path.Combine(directory,"opt.exe")
    let receipt: NativeToolchain.Receipt =
        { ManifestSha256="positive"; Tools=[{Name="opt";Path=binary;Version="fixture";Sha256=File.ReadAllBytes binary |> System.Security.Cryptography.SHA256.HashData |> Convert.ToHexString |> _.ToLowerInvariant()}] }
    let admitted = NativeToolchain.bind receipt ignore owner
    let result = Tool.runSynchronously admitted (ToolRequest.create "OPT.EXE" ["/d";"/c";"exit 23"]) |> Result.defaultWith failwith
    require "Canonical verified tool retains its receipt path" (result.ExitCode=23)
    printfn "Windows host admission checks passed."
finally
    owner.Seal()
    owner.RetireAsync() |> Async.RunSynchronously |> Result.defaultWith failwith
    Directory.Delete(directory,true)
