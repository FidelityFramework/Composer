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
if OperatingSystem.IsWindows() then
    require "Windows proof tool must have its own manifest"
        (NativeToolchain.manifest |> List.exists (fun tool -> tool.Name = "mlir-translate" && tool.Sha256 <> "d7b45c78ebde8830f3951f5f7845b9c584d33dcafebc93aafdc32ae53168fb65"))
let owner = ManagedTools.create ()
let scratch = Path.Combine(Path.GetTempPath(), "mlir admission " + Guid.NewGuid().ToString("N"))
Directory.CreateDirectory scratch |> ignore
try
    let missing = NativeToolchain.verify owner (Some scratch) ["mlir-translate"]
    require "Missing override must not fall back to an installed tool" (Result.isError missing)
    let receipt = NativeToolchain.verify owner None ["mlir-translate"] |> Result.defaultWith failwith
    let verified = receipt.Tools.Head
    let copied = Path.Combine(scratch, HostPlatform.executableName "mlir-translate")
    File.Copy(verified.Path, copied)
    use appended = new FileStream(copied, FileMode.Append, FileAccess.Write)
    appended.WriteByte 0uy
    appended.Dispose()
    match NativeToolchain.verify owner (Some scratch) ["mlir-translate"] with
    | Error error -> require "Tampered tool rejected by checksum" (error.Contains "sha256 mismatch")
    | Ok _ -> failwith "Tampered MLIR tool accepted"
    let bound = NativeToolchain.bind receipt ignore owner
    for name in ["opt"; "llvm-dis"; "ld.lld"; "lld-link"; "clang"] do
        require ("Unverified backend tool escaped: " + name)
            (Result.isError (bound.Start (ToolRequest.create name [])))
    let smt = "smt.solver () : () -> () { %false = smt.constant false smt.assert %false smt.check sat {} unknown {} unsat {} smt.yield }"
    let request = { ToolRequest.create "mlir-translate" ["--export-smtlib"] with StandardInput = Some smt }
    let output = Tool.runSynchronously bound request |> Result.defaultWith failwith
    require ("SMT export failed: " + output.StandardError) (output.ExitCode = 0)
    require "SMT export did not preserve the asserted false premise" (output.StandardOutput.Contains "false")
    require "SMT export omitted check-sat" (output.StandardOutput.Contains "check-sat")
    let solver =
        HostPlatform.tryFindInDirectories (HostPlatform.pathDirectories (Environment.GetEnvironmentVariable "PATH")) "cvc5"
        |> Option.defaultWith (fun () -> failwith "cvc5 is required; run this check through tools/Dev.fsx -- mlir-tests.")
    let solve query expected =
        let request = { ToolRequest.create solver ["--lang=smt2"] with StandardInput = Some query; TimeoutMilliseconds = Some 10000 }
        let result = Tool.runSynchronously owner request |> Result.defaultWith failwith
        require ("cvc5 failed: " + result.StandardError) (result.ExitCode = 0)
        require ("Unexpected cvc5 verdict: " + result.StandardOutput) (result.StandardOutput.Trim() = expected)
    solve output.StandardOutput "unsat"
    let positive = Tool.runSynchronously bound { request with StandardInput = Some(smt.Replace("false", "true")) } |> Result.defaultWith failwith
    require ("Positive SMT export failed: " + positive.StandardError) (positive.ExitCode = 0)
    solve positive.StandardOutput "sat"
    printfn "MLIR identity, tamper rejection, backend refusal, SMT export and cvc5 calibration checks passed."
finally
    owner.Seal()
    owner.RetireAsync() |> Async.RunSynchronously |> Result.defaultWith failwith
    Directory.Delete(scratch, true)
