module Alex.Tests.LinuxSysrootTests

open System
open System.IO
open Xunit
open Composer.Hosting
open Core.Types.Pipeline

type LinuxSysrootFactAttribute() =
    inherit FactAttribute()
    do
        let sysroot = Environment.GetEnvironmentVariable "COMPOSER_TEST_SYSROOT"
        if String.IsNullOrWhiteSpace sysroot then
            base.Skip <- "COMPOSER_TEST_SYSROOT is not set; run tools/Dev.fsx -- target-tests <exported-sysroot>."

[<Fact>]
let ``Linux ELF linking refuses missing explicit startup objects and empty sysroots without host fallback`` () =
    let scratch = Path.Combine(Path.GetTempPath(), "linux target negative " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        ManagedTools.withOwner (fun owner ->
            let receipt = NativeToolchain.verify owner None ["opt"; "ld.lld"] |> Result.defaultWith failwith
            let bound = NativeToolchain.bind receipt ignore owner
            let source = Path.Combine(scratch, "main.ll")
            File.WriteAllText(source, "target triple = \"x86_64-unknown-linux-gnu\"\ndeclare i32 @puts(ptr)\n@text = private constant [6 x i8] c\"hello\\00\"\ndefine i32 @main() { %v = call i32 @puts(ptr @text) ret i32 0 }\n")
            let build name options =
                let output = Path.Combine(scratch, name)
                BackEnd.LLVM.Codegen.compileToNativeWithOwnedObserver bound (fun _ -> Ok ())
                    source output "x86_64-unknown-linux-gnu" Core.Types.Dialects.Console Set.empty options None false
            match build "missing.elf" { NativeLinkOptions.Empty with Sysroot = Some scratch; StartFiles = [Path.Combine(scratch, "absent.o")]; DynamicLinker = Some "/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2" } with
            | Error message -> Assert.Contains("Target link input does not exist", message)
            | Ok () -> failwith "Missing explicit startup object accepted"
            match build "empty-root.elf" { NativeLinkOptions.Empty with Sysroot = Some scratch } with
            | Error message -> Assert.Contains("Target runtime file", message)
            | Ok () -> failwith "Empty sysroot fell back to host runtime"
            Ok ()) |> Result.defaultWith failwith
    finally Directory.Delete(scratch, true)

[<LinuxSysrootFact>]
let ``explicit Linux sysroot and startup objects link without host runtime discovery`` () =
    let sysroot = Environment.GetEnvironmentVariable "COMPOSER_TEST_SYSROOT"
    Assert.False(String.IsNullOrWhiteSpace sysroot, "Run tools/Dev.fsx -- target-tests <exported-sysroot>.")
    let scratch = Path.Combine(Path.GetTempPath(), "linux target " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        ManagedTools.withOwner (fun owner ->
            let receipt = NativeToolchain.verify owner None ["opt"; "ld.lld"] |> Result.defaultWith failwith
            let bound = NativeToolchain.bind receipt ignore owner
            let source = Path.Combine(scratch, "main.ll")
            File.WriteAllText(source, "target triple = \"x86_64-unknown-linux-gnu\"\ndeclare i32 @puts(ptr)\n@text = private constant [6 x i8] c\"hello\\00\"\ndefine i32 @main() { %v = call i32 @puts(ptr @text) ret i32 0 }\n")
            let build name options =
                let output = Path.Combine(scratch, name)
                let result = BackEnd.LLVM.Codegen.compileToNativeWithOwnedObserver bound (fun _ -> Ok ())
                                source output "x86_64-unknown-linux-gnu" Core.Types.Dialects.Console Set.empty options None false
                result, output
            let check (result, output) =
                result |> Result.defaultWith failwith
                let bytes = File.ReadAllBytes output
                Assert.Equal<byte[]>([|127uy; 69uy; 76uy; 70uy; 2uy; 1uy|], bytes[0..5])
                Assert.Equal(62us, BitConverter.ToUInt16(bytes, 18))
                let phoff = int (BitConverter.ToUInt64(bytes, 32))
                let stride = int (BitConverter.ToUInt16(bytes, 54))
                let count = int (BitConverter.ToUInt16(bytes, 56))
                let interpreter =
                    [0 .. count - 1] |> List.pick (fun index ->
                        let offset = phoff + index * stride
                        if BitConverter.ToUInt32(bytes, offset) <> 3u then None else
                        let start = int (BitConverter.ToUInt64(bytes, offset + 8))
                        let length = int (BitConverter.ToUInt64(bytes, offset + 32))
                        Some (Text.Encoding.UTF8.GetString(bytes, start, length - 1)))
                Assert.Equal("/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2", interpreter)
                Assert.DoesNotContain(sysroot, interpreter)
            let options = { NativeLinkOptions.Empty with Sysroot = Some sysroot }
            build "discovered.elf" options |> check
            let input name = Path.Combine(sysroot, "usr/lib/x86_64-linux-gnu", name)
            build "explicit.elf" { options with StartFiles = [input "crt1.o"; input "crti.o"]; EndFiles = [input "crtn.o"] } |> check
            match build "missing.elf" { options with StartFiles = [Path.Combine(scratch, "absent.o")] } |> fst with
            | Error message -> Assert.Contains("Target link input does not exist", message)
            | Ok () -> failwith "Missing explicit startup object accepted"
            match build "empty-root.elf" { options with Sysroot = Some scratch } |> fst with
            | Error message -> Assert.Contains("Target runtime file", message)
            | Ok () -> failwith "Empty sysroot fell back to host runtime"
            Ok ()) |> Result.defaultWith failwith
    finally Directory.Delete(scratch, true)
