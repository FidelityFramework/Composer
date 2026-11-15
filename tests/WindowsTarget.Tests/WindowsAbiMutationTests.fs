module WindowsAbiMutationTests

open System
open System.IO
open Xunit
open Composer.Hosting
open BackEnd.LLVM

[<Fact>]
let ``Windows ABI refuses exceptional calls and altered startup signatures`` () =
    let directory = Path.Combine(Path.GetTempPath(), "windows ABI mutations " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        ManagedTools.withOwner (fun owner ->
            let receipt = NativeToolchain.verify owner None ["opt"] |> Result.defaultWith failwith
            let bound = NativeToolchain.bind receipt ignore owner
            let source, runtime, inputset = Path.Combine(directory,"main.ll"), Path.Combine(directory,"runtime.ll"), Path.Combine(directory,"inputs.txt")
            let observe (program:string) (startup:string) =
                File.WriteAllText(source,program)
                File.WriteAllText(runtime,startup)
                let bits path = Codegen.realizeBitcode bound path WindowsLink.target [] None [] |> Result.defaultWith failwith
                let inputs = [bits source;bits runtime]
                EnvironmentLLVM.LinkInputSet.write inputset "lld-link" ["/machine:x64";"/subsystem:console";"/entry:composer_entry";"/nodefaultlib";"/out:{output}"] inputs |> Result.defaultWith failwith
                WindowsAbi.observe inputset
            let good = "target triple = \"x86_64-pc-windows-msvc\"\ndefine i64 @main(i32 %u) { ret i64 37 }\n"
            observe good WindowsAbi.startupLlvm |> Result.defaultWith failwith |> ignore
            let invoke = """target triple = "x86_64-pc-windows-msvc"
declare void @ExitProcess(i32)
define i32 @personality(...) { ret i32 0 }
define i64 @main(i32 %u) personality ptr @personality {
  invoke void @ExitProcess(i32 0) to label %normal unwind label %exception
normal:
  ret i64 37
exception:
  %landing = landingpad { ptr, i32 } cleanup
  ret i64 37
}
"""
            let changedExit = WindowsAbi.startupLlvm.Replace("void @ExitProcess", "i64 @ExitProcess").Replace("  call i64 @ExitProcess", "  %ignored = call i64 @ExitProcess")
            let callbr = """target triple = "x86_64-pc-windows-msvc"
define i64 @main(i32 %u) {
  callbr void asm sideeffect "", "!i"() to label %normal [label %other]
normal:
  ret i64 37
other:
  ret i64 38
}
"""
            let failures = ResizeArray<string>()
            for label, program, startup, expected in
                [ "foreign invoke", invoke, WindowsAbi.startupLlvm, "unsupported call form"
                  "asm goto", callbr, WindowsAbi.startupLlvm, "unsupported call form"
                  "wrong ExitProcess result", good, changedExit, "call ABI differs" ] do
                match observe program startup with
                | Error reason -> Assert.Contains(expected, reason)
                | Ok _ -> failures.Add label
            Assert.True(failures.Count=0, "Admitted mutations: " + String.concat "; " failures)
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(directory,true)
