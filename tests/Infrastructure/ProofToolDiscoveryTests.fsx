#load "../../src/Composer.Hosting/HostPlatform.fs"
#load "../../src/Composer.Hosting/ProofTools.fs"

open System
open System.IO
open Composer.Hosting

let equal expected actual = if expected <> actual then failwithf "Expected %A, got %A" expected actual
let directory = Path.Combine(Path.GetTempPath(), "proof tools " + Guid.NewGuid().ToString("N"))
Directory.CreateDirectory directory |> ignore
try
    let binary = Path.Combine(directory, HostPlatform.executableName "rocq")
    File.WriteAllText(binary, "fixture")
    equal (Ok binary) (ProofTools.resolveIn None [directory] "rocq")
    equal (Ok binary) (ProofTools.resolveIn None [directory] (Path.GetFileName binary))
    equal (Ok binary) (ProofTools.resolveIn (Some "absent") [] binary)
    if Result.isOk (ProofTools.resolveIn (Some(Path.Combine(directory, "absent"))) [directory] "rocq") then
        failwith "Missing explicit override fell back to PATH"
    if Result.isOk (ProofTools.resolveIn None [] "rocq") then failwith "Missing tool was accepted"
    printfn "Proof tool discovery passed."
finally
    Directory.Delete(directory, true)
