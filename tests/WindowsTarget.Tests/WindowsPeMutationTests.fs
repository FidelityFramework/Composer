module WindowsPeMutationTests

open System
open System.IO
open Xunit
open Composer.Hosting
open BackEnd.LLVM

[<Fact>]
let ``PE admission rejects oversized images and loader writes into validated metadata`` () =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive)
    let root = Path.Combine(Path.GetTempPath(), "windows PE mutations " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory root |> ignore
    try
        ManagedTools.withOwner (fun owner ->
            let receipt = NativeToolchain.verify owner None ["opt";"lld-link"] |> Result.defaultWith failwith
            let bound = NativeToolchain.bind receipt ignore owner
            let run name arguments =
                let result = Tool.runSynchronously bound (ToolRequest.create name arguments) |> Result.defaultWith failwith
                Assert.True(result.ExitCode=0,result.StandardError)
            let source, bitcode, output = Path.Combine(root,"fixture.ll"), Path.Combine(root,"fixture.bc"), Path.Combine(root,"fixture.exe")
            let ir = """target triple = "x86_64-pc-windows-msvc"
@anchor = global ptr @composer_entry
declare dllimport void @ExitProcess(i32) noreturn
define void @composer_entry() noreturn {
 call void @ExitProcess(i32 37)
 unreachable
}
"""
            File.WriteAllText(source,ir)
            run "opt" ["-passes=no-op-module";source;"-o";bitcode]
            run "lld-link" ["/machine:x64";"/subsystem:console";"/entry:composer_entry";"/nodefaultlib";"/opt:noref";"/include:anchor";"/out:"+output;bitcode;archive]
            let image = PeArtifact.observe output |> Result.defaultWith failwith
            let bytes = File.ReadAllBytes output
            let u32 at = BitConverter.ToUInt32(bytes,at)
            let optional = int(u32 0x3c)+24
            let offset rva =
                let section = image.Sections |> List.find (fun section -> uint64 rva >= section.Rva && uint64 rva < section.Rva + uint64 section.Bytes.Length)
                section.Offset + int(uint64 rva-section.Rva)
            let directory index = u32(optional+112+index*8)
            let lookup = u32(offset(directory 1))
            let importName = uint32(BitConverter.ToUInt64(bytes,offset lookup))+2u
            let unwind = u32(offset(directory 3)+8)
            let relocAt = offset(directory 5)
            Assert.Contains(image.LoaderWrites, fun (rva,_) -> image.Sections |> List.exists (fun section -> section.Name=".data" && rva >= section.Rva && rva < section.Rva+section.VirtualSize))
            let relocation target (changed:byte[]) =
                BitConverter.GetBytes(target &&& 0xfffff000u).CopyTo(changed,relocAt)
                BitConverter.GetBytes(12u).CopyTo(changed,relocAt+4)
                BitConverter.GetBytes(uint16(0xa000u ||| (target &&& 0xfffu))).CopyTo(changed,relocAt+8)
                BitConverter.GetBytes(0us).CopyTo(changed,relocAt+10)
                BitConverter.GetBytes(12u).CopyTo(changed,optional+116+5*8)
            let failures = ResizeArray<string>()
            for label, mutate, expected in
                [ "oversized image", (fun (b:byte[]) -> BitConverter.GetBytes(0x80001000u).CopyTo(b,optional+56)), "image extent"
                  "relocated lookup", relocation lookup, "validated metadata"
                  "relocated import name", relocation importName, "validated metadata"
                  "relocated unwind", relocation unwind, "validated metadata" ] do
                let changed = Array.copy bytes
                mutate changed
                let path = Path.Combine(root,label+".exe")
                File.WriteAllBytes(path,changed)
                match PeArtifact.observe path with
                | Error reason -> Assert.Contains(expected,reason)
                | Ok _ -> failures.Add label
            Assert.True(failures.Count=0,"Admitted PE mutations: "+String.concat "; " failures)
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(root,true)
