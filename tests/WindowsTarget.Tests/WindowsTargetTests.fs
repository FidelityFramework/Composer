module WindowsTargetTests

open System
open System.IO
open Xunit
open Composer.Hosting
open Core.Types.Pipeline
open BackEnd.LLVM

[<Fact>]
let ``explicit Windows import archive links PE without CRT or host discovery`` () =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    Assert.False(String.IsNullOrWhiteSpace archive, "Supply COMPOSER_TEST_KERNEL32 with the x64 SDK kernel32.lib path.")
    let scratch = Path.Combine(Path.GetTempPath(), "windows target " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        ManagedTools.withOwner (fun owner ->
            let receipt = NativeToolchain.verify owner None ["opt"; "lld-link"] |> Result.defaultWith failwith
            let bound = NativeToolchain.bind receipt ignore owner
            let source = Path.Combine(scratch, "main.ll")
            File.WriteAllText(source, "target triple = \"x86_64-pc-windows-msvc\"\ndeclare dllimport void @ExitProcess(i32) noreturn\ndefine void @composer_entry() noreturn { call void @ExitProcess(i32 37) unreachable }\n")
            let archives = Codegen.resolveArchives ["kernel32"] (Map.ofList ["kernel32", archive]) |> Result.defaultWith failwith
            let output = Path.Combine(scratch, "program.exe")
            Codegen.compileToNativeWithOwnedSourceObserver bound (fun _ -> Ok ()) source output "x86_64-pc-windows-msvc" Core.Types.Dialects.Console
                (Set.singleton "kernel32") { NativeLinkOptions.Empty with Archives = archives } None [] None []
            |> Result.defaultWith failwith
            let bytes = File.ReadAllBytes output
            Assert.Equal<byte[]>([|77uy; 90uy|], bytes[0..1])
            let pe = BitConverter.ToInt32(bytes, 0x3c)
            Assert.Equal(0x4550u, BitConverter.ToUInt32(bytes, pe))
            Assert.Equal(0x8664us, BitConverter.ToUInt16(bytes, pe + 4))
            Assert.Equal(0x20bus, BitConverter.ToUInt16(bytes, pe + 24))
            if OperatingSystem.IsWindows() then
                let result = Tool.runSynchronously bound (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal(37, result.ExitCode)
            let runtimePath = Path.Combine(scratch, "runtime.ll")
            File.WriteAllText(runtimePath, WindowsRuntime.llvm)
            File.WriteAllText(source, """target triple = "x86_64-pc-windows-msvc"
@text = private constant [12 x i8] c"Hello Win32\0A"
declare i1 @composer_windows_stdout(ptr, i32)
define i32 @main() {
  %ok = call i1 @composer_windows_stdout(ptr @text, i32 12)
  %status = select i1 %ok, i32 37, i32 91
  ret i32 %status
}
            """)
            let bitcode path = Codegen.realizeBitcode bound path WindowsLink.target [] None [] |> Result.defaultWith failwith
            let inputs = [bitcode source; bitcode runtimePath]
            let request: Codegen.LinkRequest =
                { Bitcode = inputs; Output = output; Target = WindowsLink.target; Mode = Core.Types.Dialects.Console
                  Libraries = Set.singleton "kernel32"; Options = { NativeLinkOptions.Empty with Archives = archives }
                  Cpu = None; Cache = Some (Path.Combine(scratch, "lto cache"))
                  InputSet = Path.Combine(scratch, "inputs.json"); StorageScript = Path.Combine(scratch, "storage.ld") }
            let mutable observed = false
            let observer path =
                Assert.Equal(request.InputSet, path)
                Assert.True(File.Exists path)
                observed <- true
                Ok ()
            let recipe = Codegen.linkBitcode bound observer request [] |> Result.defaultWith failwith
            Assert.True observed
            Assert.Contains("/out:{output}", recipe.Arguments)
            Assert.DoesNotContain("/out:" + output, recipe.Arguments)
            Assert.Equal("lld-link", recipe.Linker)
            let image = Text.Encoding.ASCII.GetString(File.ReadAllBytes output)
            for name in ["KERNEL32.dll"; "ExitProcess"; "GetStdHandle"; "WriteFile"] do Assert.Contains(name, image)
            if OperatingSystem.IsWindows() then
                let result = Tool.runSynchronously bound (ToolRequest.create output []) |> Result.defaultWith failwith
                Assert.Equal("Hello Win32\n", result.StandardOutput)
                Assert.Equal(37, result.ExitCode)
            let before = File.ReadAllBytes output
            let refuse expected candidate =
                match Codegen.linkBitcode bound (fun _ -> failwith "Rejected recipe reached observer") candidate [] with
                | Error message -> Assert.Contains(expected, message)
                | Ok _ -> failwith "Unsupported Windows recipe accepted"
                Assert.Equal<byte[]>(before, File.ReadAllBytes output)
            refuse "explicit kernel32" { request with Options = NativeLinkOptions.Empty }
            refuse "ELF runtime" { request with Options = { request.Options with Sysroot = Some scratch } }
            refuse "only the explicit console" { request with Mode = Core.Types.Dialects.DeploymentMode.Library }
            refuse "CPU overrides" { request with Cpu = Some "native" }
            refuse "separate LLD" { request with Target = "x86_64-pc-windows-gnu" }
            let tampered = Path.Combine(scratch, "tampered.lib")
            File.WriteAllBytes(tampered, File.ReadAllBytes archive)
            let changed = { archives.Head with Path = tampered }
            use stream = new FileStream(tampered, FileMode.Append)
            stream.WriteByte 0uy
            stream.Dispose()
            refuse "changed" { request with Options = { request.Options with Archives = [changed] } })
    finally Directory.Delete(scratch, true)
