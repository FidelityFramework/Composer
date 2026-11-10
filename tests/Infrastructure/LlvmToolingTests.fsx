#load "../../src/Composer.Hosting/HostPlatform.fs"
#load "../../src/Composer.Hosting/NativeLibraries.fs"
#load "../../src/Composer.Hosting/NativeToolSpecification.fs"
#load "../../src/Composer.Hosting/NativeToolchain.Linux.fs"
#load "../../src/Composer.Hosting/NativeToolchain.Windows.fs"
#load "../../src/Composer.Hosting/Tools.fs"

open System
open System.IO
open Composer.Hosting

let require label value = if not value then failwith label
let owner = ManagedTools.create ()
let scratch = Path.Combine(Path.GetTempPath(), "llvm admission " + Guid.NewGuid().ToString("N"))
Directory.CreateDirectory scratch |> ignore
try
    let names = if OperatingSystem.IsWindows() then ["opt"; "llvm-dis"; "ld.lld"; "lld-link"] else ["opt"; "llvm-dis"; "ld.lld"]
    let receipt = NativeToolchain.verify owner None names |> Result.defaultWith failwith
    require "Explicit missing directory must not fall back" (NativeToolchain.verify owner (Some scratch) ["opt"] |> Result.isError)
    let optimizer = receipt.Tools |> List.find (fun tool -> tool.Name = "opt")
    let copied = Path.Combine(scratch, HostPlatform.executableName "opt")
    File.Copy(optimizer.Path, copied)
    use stream = new FileStream(copied, FileMode.Append, FileAccess.Write)
    stream.WriteByte 0uy
    stream.Dispose()
    match NativeToolchain.verify owner (Some scratch) ["opt"] with
    | Error message -> require "Altered optimizer rejected by checksum" (message.Contains "sha256 mismatch")
    | Ok _ -> failwith "Altered optimizer admitted"
    let bound = NativeToolchain.bind receipt ignore owner
    let run name args =
        let result = Tool.runSynchronously bound (ToolRequest.create name args) |> Result.defaultWith failwith
        require (name + ": " + result.StandardError) (result.ExitCode = 0)
        result
    let source = Path.Combine(scratch, "input module.ll")
    let bitcode = Path.Combine(scratch, "output module.bc")
    let summary = Path.Combine(scratch, "summary.bc")
    let restored = Path.Combine(scratch, "restored.ll")
    File.WriteAllText(source, "target triple = \"x86_64-unknown-linux-gnu\"\ndefine i32 @answer() { ret i32 42 }\n")
    run "opt" ["-passes=no-op-module"; source; "-o"; bitcode] |> ignore
    run "opt" ["-passes=no-op-module"; "-module-summary"; "-module-hash"; bitcode; "-o"; summary] |> ignore
    run "llvm-dis" [summary; "-o"; restored] |> ignore
    let text = File.ReadAllText restored
    require "Bitcode preserved function" (text.Contains "ret i32 42")
    require "ThinLTO summary present" (text.Contains "module:")
    let objectPath = Path.Combine(scratch, "partial.o")
    run "ld.lld" ["-r"; summary; "-o"; objectPath] |> ignore
    require "Direct LLD produced ELF relocatable object" ((File.ReadAllBytes objectPath |> Array.take 4) = [|127uy; 69uy; 76uy; 70uy|])
    require "Clang driver remains refused" (bound.Start (ToolRequest.create "clang" []) |> Result.isError)
    printfn "LLVM admission, tamper rejection, bitcode summary and direct LLD relocatable checks passed."
finally
    owner.Seal()
    owner.RetireAsync() |> Async.RunSynchronously |> Result.defaultWith failwith
    Directory.Delete(scratch, true)
