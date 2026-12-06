#I "../../src/bin/Debug/net10.0"
#r "BAREWire.dll"
#r "Fidelity.PHG.dll"
#r "Composer.Hosting.dll"
#r "Composer.dll"

open System
open System.IO
open Composer.Hosting

let missing = Path.Combine(Path.GetTempPath(), "composer-missing-llvm-" + Guid.NewGuid().ToString("N"))
Environment.SetEnvironmentVariable("COMPOSER_LLVM_LIBRARY", missing)
let owner = ManagedTools.create()
try
    match NativeLibraries.registerLlvm typeof<Core.Types.Pipeline.BackEndContext>.Assembly with
    | Error message when message.Contains(missing, StringComparison.Ordinal) ->
        printfn "Storage entry point honors the LLVM override before its first native call."
    | result -> failwithf "Expected the explicit missing LLVM library, got %A" result
finally
    owner.Seal()
    owner.RetireAsync() |> Async.RunSynchronously |> Result.defaultWith failwith
