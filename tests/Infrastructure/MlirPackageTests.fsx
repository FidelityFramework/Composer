#load "../../src/Composer.Hosting/NativeToolSpecification.fs"
#load "../../tools/MlirPackage.fs"

open System
open System.IO
open System.IO.Compression
open Composer.Hosting

let root = Path.Combine(Path.GetTempPath(), "mlir package " + Guid.NewGuid().ToString("N"))
Directory.CreateDirectory root |> ignore
let fixture = Path.Combine(root, "fixture")
File.WriteAllText(fixture, "approved tool fixture")
let manifest = [{ Name = "fixture"; Version = "test"; Sha256 = MlirPackage.hashFile fixture; Directory = "test" }]
let package path entryName =
    use zip = ZipFile.Open(path, ZipArchiveMode.Create)
    zip.CreateEntryFromFile(fixture, entryName) |> ignore
    zip.CreateEntryFromFile(fixture, "LICENSE.TXT") |> ignore
let rejected action =
    let mutable failed = false
    try action () with _ -> failed <- true
    if not failed then failwith "Invalid MLIR package was accepted"
try
    let zip = Path.Combine(root, "approved.zip")
    package zip "bin/fixture.exe"
    let destination = Path.Combine(root, "installed")
    MlirPackage.install zip destination manifest
    MlirPackage.verify destination manifest
    MlirPackage.install zip destination manifest
    File.AppendAllText(Path.Combine(destination, "bin", "fixture.exe"), "tampered")
    rejected (fun () -> MlirPackage.install zip destination manifest)
    let bad = Path.Combine(root, "bad.zip")
    File.AppendAllText(fixture, "tampered")
    package bad "bin/fixture.exe"
    let badDestination = Path.Combine(root, "bad-install")
    rejected (fun () -> MlirPackage.install bad badDestination manifest)
    if Directory.Exists badDestination then failwith "Invalid package was published"
    let traversal = Path.Combine(root, "traversal.zip")
    package traversal "../escaped.exe"
    rejected (fun () -> MlirPackage.install traversal badDestination manifest)
    if File.Exists(Path.Combine(root, "escaped.exe")) then failwith "Package escaped staging"
    if Directory.GetDirectories(root, ".mlir-staging-*").Length <> 0 then failwith "Failed installation left staging behind"
    printfn "MLIR package installation, idempotence, corruption and traversal checks passed."
finally
    Directory.Delete(root, true)
