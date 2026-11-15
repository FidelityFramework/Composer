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

            let observeBoundary foreignImports indirectCalls (program: string) (startup: string) =
                File.WriteAllText(source, program)
                File.WriteAllText(runtime, startup)
                let bits path = Codegen.realizeBitcode bound path WindowsLink.target [] None [] |> Result.defaultWith failwith
                let inputs = [bits source; bits runtime]
                EnvironmentLLVM.LinkInputSet.write inputset "lld-link" ["/machine:x64";"/subsystem:console";"/entry:composer_entry";"/nodefaultlib";"/out:{output}"] inputs |> Result.defaultWith failwith
                WindowsAbi.observeWithBoundary Set.empty Set.empty foreignImports indirectCalls inputset

            let validForeignAndIndirect = """target triple = "x86_64-pc-windows-msvc"
declare dllimport i32 @GetCurrentProcessId()
define internal i64 @callee(i32 %x) {
  %ext = sext i32 %x to i64
  ret i64 %ext
}
define i64 @main(i32 %u) {
  %pid = call i32 @GetCurrentProcessId()
  %fp = select i1 true, ptr @callee, ptr @callee
  %res = call i64 %fp(i32 %pid)
  ret i64 %res
}
"""
            observeBoundary (Map.ofList ["GetCurrentProcessId", ([], "i32")]) (Map.ofList ["main", [(["i32"], "i64")]]) validForeignAndIndirect WindowsAbi.startupLlvm
            |> Result.defaultWith failwith
            |> ignore

            let tamperedForeignSig = """target triple = "x86_64-pc-windows-msvc"
declare dllimport i64 @GetCurrentProcessId()
define i64 @main(i32 %u) {
  %pid = call i64 @GetCurrentProcessId()
  ret i64 %pid
}
"""
            let indirectStartup = """target triple = "x86_64-pc-windows-msvc"
@_fltused = constant i32 0
@llvm.used = appending global [1 x ptr] [ptr @_fltused], section "llvm.metadata"
declare i64 @main(i32)
declare dllimport void @ExitProcess(i32) noreturn
define void @composer_entry() noreturn {
  %fp = select i1 true, ptr @main, ptr @main
  %status = call i64 %fp(i32 0)
  %exit = trunc i64 %status to i32
  call void @ExitProcess(i32 %exit)
  unreachable
}
"""
            for label, foreignMap, indirectMap, prog, start, expected in
                [ "undeclared foreign call", Map.empty, (Map.ofList ["main", [(["i32"], "i64")]]), validForeignAndIndirect, WindowsAbi.startupLlvm, "unsupported foreign call"
                  "mismatched foreign signature", (Map.ofList ["GetCurrentProcessId", ([], "i32")]), Map.empty, tamperedForeignSig, WindowsAbi.startupLlvm, "unsupported foreign call"
                  "unplanned indirect call", (Map.ofList ["GetCurrentProcessId", ([], "i32")]), Map.empty, validForeignAndIndirect, WindowsAbi.startupLlvm, "indirect call inventory differs"
                  "mismatched indirect signature", (Map.ofList ["GetCurrentProcessId", ([], "i32")]), (Map.ofList ["main", [(["i64"], "i64")]]), validForeignAndIndirect, WindowsAbi.startupLlvm, "indirect call inventory differs"
                  "indirect call in startup", Map.empty, Map.empty, good, indirectStartup, "startup" ] do
                match observeBoundary foreignMap indirectMap prog start with
                | Error reason -> Assert.Contains(expected, reason)
                | Ok _ -> failures.Add label

            let observeHelpers helpers writeHelpers (program: string) =
                File.WriteAllText(source, program)
                File.WriteAllText(runtime, WindowsAbi.startupLlvm)
                let bits path = Codegen.realizeBitcode bound path WindowsLink.target [] None [] |> Result.defaultWith failwith
                let inputs = [bits source; bits runtime]
                EnvironmentLLVM.LinkInputSet.write inputset "lld-link" ["/machine:x64";"/subsystem:console";"/entry:composer_entry";"/nodefaultlib";"/out:{output}"] inputs |> Result.defaultWith failwith
                WindowsAbi.observeWithBoundary helpers writeHelpers Map.empty Map.empty inputset

            let validReqHelper = """target triple = "x86_64-pc-windows-msvc"
@msg = internal constant [4 x i8] c"err\00"
declare dllimport ptr @GetStdHandle(i32)
declare dllimport i32 @WriteFile(ptr, ptr, i32, ptr, ptr)
declare dllimport void @ExitProcess(i32) noreturn
define internal void @__clef_req(i1 %ok) {
  %written = alloca i32, align 4
  br i1 %ok, label %done, label %fail
fail:
  %h = call ptr @GetStdHandle(i32 -12)
  %w = call i32 @WriteFile(ptr %h, ptr @msg, i32 3, ptr %written, ptr null)
  call void @ExitProcess(i32 1)
  unreachable
done:
  ret void
}
define i64 @main(i32 %u) {
  call void @__clef_req(i1 true)
  ret i64 0
}
"""
            observeHelpers (Set.singleton "__clef_req") Set.empty validReqHelper
            |> Result.defaultWith failwith
            |> ignore

            let twoAllocasReqHelper = validReqHelper.Replace("%written = alloca i32, align 4", "%written = alloca i32, align 4\n  %extra = alloca i32, align 4\n  store volatile i32 0, ptr %extra")
            let wideAllocaReqHelper = validReqHelper.Replace("%written = alloca i32, align 4", "%written = alloca [64 x i8], align 16")
            let badWriteHelper = """target triple = "x86_64-pc-windows-msvc"
declare dllimport ptr @GetStdHandle(i32)
declare dllimport i32 @WriteFile(ptr, ptr, i32, ptr, ptr)
define internal i64 @__clef_write(i64 %fd, ptr %buf, ptr %base, i64 %off, i64 %len, i64 %str, i64 %cnt) {
  %written = alloca i64, align 8
  %h = call ptr @GetStdHandle(i32 -11)
  %w = call i32 @WriteFile(ptr %h, ptr %base, i32 0, ptr %written, ptr null)
  %res = sext i32 %w to i64
  ret i64 %res
}
define i64 @main(i32 %u) {
  %r = call i64 @__clef_write(i64 1, ptr null, ptr null, i64 0, i64 0, i64 1, i64 0)
  ret i64 %r
}
"""
            for label, helpers, writeHelpers, prog, expected in
                [ "two allocas in requirement helper", Set.singleton "__clef_req", Set.empty, twoAllocasReqHelper, "requirement helper stack allocation differs"
                  "array alloca in requirement helper", Set.singleton "__clef_req", Set.empty, wideAllocaReqHelper, "requirement helper stack allocation differs"
                  "i64 alloca in intrinsic write helper", Set.empty, Set.singleton "__clef_write", badWriteHelper, "intrinsic write helper stack allocation differs" ] do
                match observeHelpers helpers writeHelpers prog with
                | Error reason -> Assert.Contains(expected, reason)
                | Ok _ -> failures.Add label
            Assert.True(failures.Count=0, "Admitted boundary mutations: " + String.concat "; " failures)
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(directory,true)

[<Fact>]
let ``Windows stack storage refuses unowned non-profile allocas dynamic allocas and guard-page or capacity overruns`` () =
    let directory = Path.Combine(Path.GetTempPath(), "windows stack storage mutations " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        ManagedTools.withOwner (fun owner ->
            let receipt = NativeToolchain.verify owner None ["opt"] |> Result.defaultWith failwith
            let bound = NativeToolchain.bind receipt ignore owner
            let source, runtime, inputset = Path.Combine(directory, "main.ll"), Path.Combine(directory, "runtime.ll"), Path.Combine(directory, "inputs.txt")
            let observeImage (program: string) =
                File.WriteAllText(source, program)
                File.WriteAllText(runtime, WindowsAbi.startupLlvm)
                let bits path = Codegen.realizeBitcode bound path WindowsLink.target [] None [] |> Result.defaultWith failwith
                EnvironmentLLVM.LinkInputSet.write inputset "lld-link" ["/machine:x64";"/subsystem:console";"/entry:composer_entry";"/nodefaultlib";"/out:{output}"] [bits source; bits runtime] |> Result.defaultWith failwith
                EnvironmentLLVM.observe inputset |> Result.defaultWith failwith

            let makeInput (extraMemOps: Alex.Dialects.Core.Types.MemRefOp list) : Core.Types.Pipeline.BackEndInput =
                let body = extraMemOps |> List.map Alex.Dialects.Core.Types.MemRefOp
                let fn =
                    Alex.Dialects.Core.Types.FuncOp(
                        Alex.Dialects.Core.Types.FuncDef(
                            "main",
                            [Alex.Dialects.Core.Types.V(1, 0), Alex.Dialects.Core.Types.TInt(Alex.Dialects.Core.Types.IntWidth 32)],
                            [Alex.Dialects.Core.Types.TInt(Alex.Dialects.Core.Types.IntWidth 64)],
                            body,
                            Alex.Dialects.Core.Types.Public))
                { Operations = [fn]
                  PointerBits = Ok 64
                  ModuleName = Some "test"
                  Text = Alex.Dialects.Core.Types.Available ""
                  WritableStorage = []
                  Catalog = None }

            let unownedInMainWhenProfileExcluded = """target triple = "x86_64-pc-windows-msvc"
define internal void @profile_fn() {
  %p = alloca [16 x i8], align 8
  store volatile i8 1, ptr %p
  ret void
}
define i64 @main(i32 %u) {
  %sneaky = alloca i64, align 8
  store volatile i64 7, ptr %sneaky
  call void @profile_fn()
  ret i64 0
}
"""
            let expectStackRefusal label = function
                | Error msg -> msg
                | Ok () -> failwith ("Expected Windows stack storage refusal: " + label)
            let imageUnowned = observeImage unownedInMainWhenProfileExcluded
            let msgUnowned =
                WindowsStackStorage.verifyCompleteWithCapacity
                    (Some 1024L)
                    (Some(Set.ofList ["composer_entry"; "profile_fn"]))
                    (makeInput [])
                    ArrayStorageArtifacts.empty
                    []
                    []
                    imageUnowned
                |> expectStackRefusal "unowned main alloca"
            Assert.Contains("complete local allocation inventory", msgUnowned)

            let oversize2048 =
                Alex.Dialects.Core.Types.Alloca(
                    Alex.Dialects.Core.Types.V(2, 0),
                    Alex.Dialects.Core.Types.TMemRefStatic(2048, Alex.Dialects.Core.Types.TInt(Alex.Dialects.Core.Types.IntWidth 8)),
                    Some 16)
            let image2048 =
                observeImage """target triple = "x86_64-pc-windows-msvc"
define i64 @main(i32 %u) {
  %buf = alloca [2048 x i8], align 16
  store volatile i8 1, ptr %buf
  ret i64 0
}
"""
            let msgCap =
                WindowsStackStorage.verifyCompleteWithCapacity
                    (Some 1024L)
                    (Some(Set.singleton "composer_entry"))
                    (makeInput [oversize2048])
                    ArrayStorageArtifacts.empty
                    []
                    [oversize2048]
                    image2048
                |> expectStackRefusal "oversize activation"
            Assert.Contains("complete activation budget", msgCap)

            let oversizeGuardPage =
                Alex.Dialects.Core.Types.Alloca(
                    Alex.Dialects.Core.Types.V(3, 0),
                    Alex.Dialects.Core.Types.TMemRefStatic(8192, Alex.Dialects.Core.Types.TInt(Alex.Dialects.Core.Types.IntWidth 8)),
                    Some 16)
            let image8192 =
                observeImage """target triple = "x86_64-pc-windows-msvc"
define i64 @main(i32 %u) {
  %buf = alloca [8192 x i8], align 16
  store volatile i8 1, ptr %buf
  ret i64 0
}
"""
            let msgGuard =
                WindowsStackStorage.verifyCompleteWithCapacity
                    (Some 16384L)
                    (Some(Set.singleton "composer_entry"))
                    (makeInput [oversizeGuardPage])
                    ArrayStorageArtifacts.empty
                    []
                    [oversizeGuardPage]
                    image8192
                |> expectStackRefusal "oversize guard page"
            Assert.Contains("guard-page/committed stack limit", msgGuard)

            let dynamicAlloca =
                Alex.Dialects.Core.Types.Alloca(
                    Alex.Dialects.Core.Types.V(4, 0),
                    Alex.Dialects.Core.Types.TMemRef(Alex.Dialects.Core.Types.TInt(Alex.Dialects.Core.Types.IntWidth 8)),
                    Some 8)
            let msgDynamic =
                WindowsStackStorage.verifyCompleteWithCapacity
                    (Some 1024L)
                    (Some(Set.singleton "composer_entry"))
                    (makeInput [dynamicAlloca])
                    ArrayStorageArtifacts.empty
                    []
                    [dynamicAlloca]
                    imageUnowned
                |> expectStackRefusal "dynamic alloca"
            Assert.Contains("unsupported dynamic or unranked stack allocation", msgDynamic)

            let scalarAlloca =
                Alex.Dialects.Core.Types.Alloca(
                    Alex.Dialects.Core.Types.V(5, 0),
                    Alex.Dialects.Core.Types.TMemRefScalar(Alex.Dialects.Core.Types.TIndex),
                    Some 8)
            let imageScalar =
                observeImage """target triple = "x86_64-pc-windows-msvc"
define i64 @main(i32 %u) {
  %slot = alloca i64, align 8
  store volatile i64 42, ptr %slot
  ret i64 0
}
"""
            WindowsStackStorage.verifyCompleteWithCapacity
                (Some 1024L)
                (Some(Set.singleton "composer_entry"))
                (makeInput [scalarAlloca])
                ArrayStorageArtifacts.empty
                []
                [scalarAlloca]
                imageScalar
            |> Result.defaultWith failwith
            let rocqScript, lemmaNames =
                WindowsStackStorage.proofWithCapacity
                    (Some 1024L)
                    (makeInput [scalarAlloca])
                    ArrayStorageArtifacts.empty
                    []
                    [scalarAlloca]
                |> Result.defaultWith failwith
            Assert.Contains("stack_combined_0_capacity", lemmaNames)
            Assert.Contains("16 <= 1024 /\\ 16 <= 4096 /\\ 1024 <= 1048576", rocqScript)
            Ok ()) |> Result.defaultWith failwith
    finally
        Directory.Delete(directory, true)
