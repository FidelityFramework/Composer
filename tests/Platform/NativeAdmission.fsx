#load "../../src/Composer.Hosting/HostPlatform.fs"
#load "../../src/Composer.Hosting/NativeLibraries.fs"
#load "../../src/Composer.Hosting/NativeToolSpecification.fs"
#load "../../src/Composer.Hosting/NativeToolchain.Linux.fs"
#load "../../src/Composer.Hosting/NativeToolchain.Windows.fs"
#load "../../src/Composer.Hosting/Tools.fs"

open System
open System.IO
open System.Security.Cryptography
open Composer.Hosting

let require label value = if not value then failwith label
let directory = Path.Combine(Path.GetTempPath(), "composer admission mutation " + Guid.NewGuid().ToString("N"))
Directory.CreateDirectory directory |> ignore
try
    let path = Path.Combine(directory, HostPlatform.executableName "opt")
    File.WriteAllText(path, "original fixture")
    let hash () = File.ReadAllBytes path |> SHA256.HashData |> Convert.ToHexString |> _.ToLowerInvariant()
    let tool: NativeToolchain.VerifiedTool = {Name="opt";Path=path;Version="fixture";Sha256=hash()}
    let receipt: NativeToolchain.Receipt = {ManifestSha256="fixture";Tools=[tool]}
    let mutable starts = 0
    let mutable recorded = 0
    let mutable onAwait = ignore
    let rec owner: ToolOwner =
        { Start = fun _ ->
            starts <- starts + 1
            let child = OwnedTool.create
                            (fun () -> async { onAwait(); return Ok {ExitCode=0;StandardOutput="fixture";StandardError=""} })
                            (fun () -> async {return Ok ()})
            Ok child
          OpenScope = fun () -> Ok owner
          Seal = ignore
          RetireAsync = fun () -> async { return Ok () } }
    let failures = ResizeArray<string>()
    let check label condition = if not condition then failures.Add label
    let bound = NativeToolchain.bind receipt (fun _ -> recorded <- recorded + 1) owner
    let request = ToolRequest.create "opt" []
    check "unchanged tool is admitted" (Tool.runSynchronously bound request |> Result.isOk)
    check "unchanged tool is recorded" (starts=1 && recorded=1)
    starts <- 0
    recorded <- 0
    File.WriteAllText(path, "replacement fixture")
    check "replaced tool refused" (bound.Start request |> Result.isError)
    let scoped = bound.OpenScope() |> Result.defaultWith failwith
    check "scope retains replacement check" (scoped.Start request |> Result.isError)
    File.Delete path
    check "deleted tool refused" (bound.Start request |> Result.isError)
    check "changed tools never reach owner or receipt log" (starts=0 && recorded=0)
    File.WriteAllText(path, "original fixture")
    onAwait <- fun () -> File.WriteAllText(path, "changed during execution")
    recorded <- 0
    check "change during execution invalidates result" (Tool.runSynchronously bound request |> Result.isError)
    check "changed result is not recorded" (recorded=0)
    starts <- 0
    check "manifest mismatch refused" (NativeToolchain.verify owner (Some directory) ["opt"] |> Result.isError)
    check "manifest mismatch never runs version check" (starts=0)
    require (String.concat "; " failures) (failures.Count=0)
    printfn "Native admission mutation checks passed on %s." (if OperatingSystem.IsWindows() then "Windows" else "Linux")
finally
    Directory.Delete(directory,true)
