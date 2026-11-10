#I "../../src/bin/Debug/net10.0"
#r "BAREWire.dll"
#r "Fidelity.PSG.dll"
#r "Composer.Hosting.dll"
#r "Composer.dll"

open System
open System.IO
open Fidelity.PSG
open Composer.Hosting

let missing = Path.Combine(Path.GetTempPath(), "composer-missing-llvm-" + Guid.NewGuid().ToString("N"))
Environment.SetEnvironmentVariable("COMPOSER_LLVM_LIBRARY", missing)
let pool: StaticStringPool = {
    Symbol = "resolver_test"; Bytes = []; Alignment = 1; Size = 0; UsedSize = 0
    Entries = []; SpaceName = "test"; Capacity = 0L; SpaceAlignment = 1
    Granularity = 1; DeclarationNode = NodeId 0
}
let owner = ManagedTools.create()
try
    match BackEnd.LLVM.StorageCommitment.realizeBitcodeWithOwnedObjects owner "unused.bc" [] (Some pool) [] with
    | Error message when message.Contains(missing, StringComparison.Ordinal) ->
        printfn "Storage entry point honors the LLVM override before its first native call."
    | result -> failwithf "Expected the explicit missing LLVM library, got %A" result
finally
    owner.Seal()
    owner.RetireAsync() |> Async.RunSynchronously |> Result.defaultWith failwith
