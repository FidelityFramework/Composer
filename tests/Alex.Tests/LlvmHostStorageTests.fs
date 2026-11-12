module Alex.Tests.LlvmHostStorageTests

open Xunit

open System
open System.IO
open Fidelity.PSG
open Composer.Hosting

[<Fact>]
let ``installed LLVM C API realizes source storage through UTF-8 paths`` () =
    let owner = ManagedTools.create ()
    let scratch = Path.Combine(Path.GetTempPath(), "llvm storage caf\u00e9 " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        let receipt = NativeToolchain.verify owner None ["opt"; "llvm-dis"] |> Result.defaultWith failwith
        let bound = NativeToolchain.bind receipt ignore owner
        let run name args =
            let result = Tool.runSynchronously bound (ToolRequest.create name args) |> Result.defaultWith failwith
            if result.ExitCode <> 0 then failwith result.StandardError
        let source = Path.Combine(scratch, "pool.ll")
        let bitcode = Path.Combine(scratch, "pool.bc")
        let restored = Path.Combine(scratch, "restored.ll")
        File.WriteAllText(source, "target datalayout = \"e-p:64:64-i64:64-n8:16:32:64-S128\"\ntarget triple = \"x86_64-unknown-linux-gnu\"\n@storage_pool = private constant [1 x i8] c\"A\"\n")
        run "opt" ["-passes=no-op-module"; source; "-o"; bitcode]
        let pool: StaticStringPool = {
            Symbol = "storage_pool"; Bytes = [65uy]; Alignment = 1; Size = 1; UsedSize = 1
            Entries = []; SpaceName = "test"; Capacity = 1L; SpaceAlignment = 1
            Granularity = 1; DeclarationNode = NodeId 0
        }
        BackEnd.LLVM.StorageCommitment.realizeBitcodeWithOwnedObjects bound bitcode [] (Some pool) []
        |> Result.defaultWith failwith
        run "llvm-dis" [bitcode; "-o"; restored]
        let result = File.ReadAllText restored
        if not (result.Contains "@llvm.used") || not (result.Contains "@storage_pool = internal constant") then
            failwith "LLVM C API did not preserve and retain the source-owned pool."
        printfn "Composer LLVM C API version, UTF-8 paths, bitcode parse/write and source-owned storage retention passed."
    finally
        owner.Seal()
        owner.RetireAsync() |> Async.RunSynchronously |> Result.defaultWith failwith
        Directory.Delete(scratch, true)
