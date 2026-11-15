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

[<Fact>]
let ``PE admission accepts multi-slot Win64 unwind frames and rejects malformed unwind operands`` () =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive)
    let root = Path.Combine(Path.GetTempPath(), "windows PE unwind " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory root |> ignore
    try
        ManagedTools.withOwner (fun owner ->
            let receipt = NativeToolchain.verify owner None ["opt"; "lld-link"] |> Result.defaultWith failwith
            let bound = NativeToolchain.bind receipt ignore owner
            let run name arguments =
                let result = Tool.runSynchronously bound (ToolRequest.create name arguments) |> Result.defaultWith failwith
                Assert.True(result.ExitCode = 0, result.StandardError)
            let source, bitcode, output = Path.Combine(root, "unwind.ll"), Path.Combine(root, "unwind.bc"), Path.Combine(root, "unwind.exe")
            let ir = """target triple = "x86_64-pc-windows-msvc"
declare dllimport void @ExitProcess(i32) noreturn

define i32 @medium_and_xmm() noinline uwtable "no-stack-arg-probe" {
  %buf = alloca [512 x i8], align 16
  store volatile i8 1, ptr %buf, align 1
  call void asm sideeffect "", "~{rbx},~{rsi},~{xmm6},~{xmm7}"()
  ret i32 20
}

define i32 @huge_and_fpreg(i64 %dynamicCount) noinline uwtable "no-stack-arg-probe" {
  %huge = alloca [530000 x i8], align 16
  %dyn = alloca i8, i64 %dynamicCount, align 16
  store volatile i8 2, ptr %huge, align 1
  store volatile i8 3, ptr %dyn, align 1
  ret i32 17
}

define void @composer_entry() noreturn {
  %a = call i32 @medium_and_xmm()
  %b = call i32 @huge_and_fpreg(i64 32)
  %code = add i32 %a, %b
  call void @ExitProcess(i32 %code)
  unreachable
}
"""
            File.WriteAllText(source, ir)
            run "opt" ["-passes=no-op-module"; source; "-o"; bitcode]
            run "lld-link" ["/machine:x64"; "/subsystem:console"; "/entry:composer_entry"; "/nodefaultlib"; "/out:" + output; bitcode; archive]
            let image = PeArtifact.observe output |> Result.defaultWith failwith
            Assert.Equal<string list>(["ExitProcess"], image.Imports)
            let bytes = File.ReadAllBytes output
            let u32 at = BitConverter.ToUInt32(bytes, at)
            let optional = int(u32 0x3c) + 24
            let offset rva =
                let section = image.Sections |> List.find (fun (s: PeArtifact.Section) -> uint64 rva >= s.Rva && uint64 rva < s.Rva + uint64 s.Bytes.Length)
                section.Offset + int(uint64 rva - section.Rva)
            let exceptionRva, exceptionSize = u32(optional + 112 + 3 * 8), u32(optional + 116 + 3 * 8)
            let exceptionAt = offset exceptionRva
            let unwindRecords =
                [ for idx in 0 .. int(exceptionSize / 12u) - 1 ->
                    let recAt = exceptionAt + idx * 12
                    offset (u32 (recAt + 8)) ]
            let richUnwindAt = unwindRecords |> List.find (fun at -> bytes[at + 2] >= 3uy)
            let refuse label mutate expected =
                let changed = Array.copy bytes
                mutate changed
                let path = Path.Combine(root, label + ".exe")
                File.WriteAllBytes(path, changed)
                match PeArtifact.observe path with
                | Error reason -> Assert.Contains(expected, reason)
                | Ok _ -> failwith ("Accepted malformed PE unwind: " + label)
            refuse "truncated-multi-slot" (fun b ->
                b[richUnwindAt + 2] <- 1uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x01uy) "unwind"
            refuse "truncated-alloc-large-3slot" (fun b ->
                b[richUnwindAt + 2] <- 2uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x11uy) "unwind"
            refuse "zero-alloc-large-3slot" (fun b ->
                b[richUnwindAt + 2] <- 3uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x11uy
                BitConverter.GetBytes(0u).CopyTo(b, richUnwindAt + 6)) "unwind"
            refuse "unaligned-alloc-large-3slot" (fun b ->
                b[richUnwindAt + 2] <- 3uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x11uy
                BitConverter.GetBytes(524292u).CopyTo(b, richUnwindAt + 6)) "unwind"
            refuse "oversized-alloc-large-3slot" (fun b ->
                b[richUnwindAt + 2] <- 3uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x11uy
                BitConverter.GetBytes(16777224u).CopyTo(b, richUnwindAt + 6)) "unwind"
            refuse "volatile-xmm0-save" (fun b ->
                b[richUnwindAt + 2] <- 2uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x08uy) "unwind"
            refuse "truncated-xmm-far" (fun b ->
                b[richUnwindAt + 2] <- 2uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x69uy) "unwind"
            refuse "unaligned-xmm-far" (fun b ->
                b[richUnwindAt + 2] <- 3uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x69uy
                BitConverter.GetBytes(24u).CopyTo(b, richUnwindAt + 6)) "unwind"
            refuse "volatile-rax-save-nonvol" (fun b ->
                b[richUnwindAt + 2] <- 2uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x04uy) "unwind"
            refuse "volatile-rsp-save-nonvol" (fun b ->
                b[richUnwindAt + 2] <- 2uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x44uy) "unwind"
            refuse "truncated-save-nonvol-far" (fun b ->
                b[richUnwindAt + 2] <- 2uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x35uy) "unwind"
            refuse "unaligned-save-nonvol-far" (fun b ->
                b[richUnwindAt + 2] <- 3uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x35uy
                BitConverter.GetBytes(12u).CopyTo(b, richUnwindAt + 6)) "unwind"
            refuse "invalid-alloc-large-info" (fun b ->
                b[richUnwindAt + 2] <- 2uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x21uy) "unwind"
            refuse "fpreg-without-frame-register" (fun b ->
                b[richUnwindAt + 2] <- 1uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x03uy) "unwind"
            refuse "frame-register-without-setfpreg" (fun b ->
                b[richUnwindAt + 2] <- 1uy
                b[richUnwindAt + 3] <- 5uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x50uy) "frame register lacks its set-frame"
            refuse "duplicate-setfpreg" (fun b ->
                b[richUnwindAt + 2] <- 2uy
                b[richUnwindAt + 3] <- 5uy
                b[richUnwindAt + 4] <- 4uy
                b[richUnwindAt + 5] <- 0x03uy
                b[richUnwindAt + 6] <- 2uy
                b[richUnwindAt + 7] <- 0x03uy) "frame-pointer operation"
            refuse "volatile-frame-register" (fun b ->
                b[richUnwindAt + 3] <- 4uy) "frame register"
            refuse "nonzero-frame-offset-without-register" (fun b ->
                b[richUnwindAt + 3] <- 0x10uy) "frame register"
            refuse "ascending-code-offset" (fun b ->
                b[richUnwindAt + 2] <- 2uy
                b[richUnwindAt + 3] <- 0uy
                b[richUnwindAt + 4] <- 2uy
                b[richUnwindAt + 5] <- 0x30uy
                b[richUnwindAt + 6] <- 4uy
                b[richUnwindAt + 7] <- 0x50uy) "operation order"
            let equalCodeOffset = Array.copy bytes
            equalCodeOffset[richUnwindAt + 2] <- 2uy
            equalCodeOffset[richUnwindAt + 3] <- 5uy
            equalCodeOffset[richUnwindAt + 4] <- 4uy
            equalCodeOffset[richUnwindAt + 5] <- 0x03uy
            equalCodeOffset[richUnwindAt + 6] <- 4uy
            equalCodeOffset[richUnwindAt + 7] <- 0x50uy
            let equalPath = Path.Combine(root, "equal-code-offset.exe")
            File.WriteAllBytes(equalPath, equalCodeOffset)
            PeArtifact.observe equalPath |> Result.defaultWith failwith |> ignore
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(root, true)
