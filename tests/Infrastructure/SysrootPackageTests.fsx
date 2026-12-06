#load "../../../Fidelity.Data/src/Fidelity.Data/SpanScanner.fs"
#load "../../../Fidelity.Data/src/Fidelity.Data/JsonTypes.fs"
#load "../../../Fidelity.Data/src/Fidelity.Data/JsonParser.fs"
#load "../../../Fidelity.Data/src/Fidelity.Data/JsonSerializer.fs"
#load "../../../Fidelity.Data/src/Fidelity.Data/Json.fs"
#load "../../tools/SysrootPackage.fs"

open System
open System.IO

let scratch = Path.Combine(Path.GetTempPath(), "sysroot package " + Guid.NewGuid().ToString("N"))
let source = Path.Combine(scratch, "source")
let output = Path.Combine(scratch, "snapshot")
let reject action =
    let mutable rejected = false
    try action () with _ -> rejected <- true
    if not rejected then failwith "Invalid sysroot accepted"
try
    for name in SysrootPackage.files do
        let path = Path.Combine(source, name)
        Directory.CreateDirectory(Path.GetDirectoryName path) |> ignore
        let bytes = Array.zeroCreate<byte> 64
        Array.blit [|127uy; 69uy; 76uy; 70uy; 2uy; 1uy|] 0 bytes 0 6
        bytes[18] <- 62uy
        File.WriteAllBytes(path, bytes)
    if OperatingSystem.IsLinux() then
        let link = Path.Combine(source, "lib64/ld-linux-x86-64.so.2")
        File.Delete link
        File.CreateSymbolicLink(link, "../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2") |> ignore
    SysrootPackage.create source output "fixture provenance"
    if FileInfo(Path.Combine(output, "lib64/ld-linux-x86-64.so.2")).LinkTarget <> null then failwith "Snapshot retained a symlink"
    SysrootPackage.verify output
    SysrootPackage.create source output "fixture provenance"
    let startup = Path.Combine(output, "usr/lib/x86_64-linux-gnu/crt1.o")
    File.AppendAllText(startup, "changed")
    reject (fun () -> SysrootPackage.verify output)
    reject (fun () -> SysrootPackage.create source output "fixture provenance")
    let input = Path.Combine(source, "usr/lib/x86_64-linux-gnu/crt1.o")
    File.WriteAllBytes(input, [|127uy; 69uy; 76uy; 70uy|])
    reject (fun () -> SysrootPackage.create source (Path.Combine(scratch, "bad")) "fixture")
    if Directory.Exists(Path.Combine(scratch, "bad")) then failwith "Invalid snapshot published"
    File.Delete input
    reject (fun () -> SysrootPackage.create source (Path.Combine(scratch, "missing")) "fixture")
    if Directory.GetDirectories(scratch, ".sysroot-stage-*").Length <> 0 then failwith "Staging left behind"
    printfn "Sysroot snapshot, corruption, missing inputs, architecture and staging checks passed."
finally
    if Directory.Exists scratch then Directory.Delete(scratch, true)
