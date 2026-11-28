module WindowsRequirementTests

open System
open System.IO
open Xunit
open Composer.Hosting
open Core.Types.Pipeline
open Alex.Dialects.Core.Types
open BackEnd.LLVM

[<Theory>]
[<InlineData(true)>]
[<InlineData(false)>]
let ``Windows requirement preserves success and writes exact failure bytes`` succeeds =
    let archive = Environment.GetEnvironmentVariable "COMPOSER_TEST_KERNEL32"
    let scratch = Path.Combine(Path.GetTempPath(),"windows requirement " + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        ManagedTools.withOwner (fun owner ->
            let receipt = NativeToolchain.verify owner None ["opt";"lld-link";"mlir-opt";"mlir-translate"] |> Result.defaultWith failwith
            let bound = NativeToolchain.bind receipt ignore owner
            let output = Path.Combine(scratch,"program.exe")
            let context: BackEndContext =
                { NativeTools = bound; Timing = Core.Timing.silent(); OutputPath = output; IntermediatesDir = None
                  SolverObserver = Core.Observation.emptyObserver ()
                  TargetTripleOverride = Some WindowsLink.target; TargetPointerBits = Some 64; TargetCpu = None
                  PlatformOS = Some "windows"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Win32; DeploymentMode = Core.Types.Dialects.Console
                  EmitIntermediateOnly = false; ExternLibraries = Set.singleton "kernel32"; NativeLink = NativeLinkOptions.Empty
                  EmbeddedTarget = None; XtensaTarget = None; Deploy = false }
            let message = "bounds: λ\u0000\"quoted\""
            let input: BackEndInput =
                { Operations = [FuncOp(FuncDef("main",[Arg 0,TInt(IntWidth 32)],[TInt(IntWidth 64)],
                    [ArithOp(ArithOp.ConstI(V(1,0),(if succeeds then 1I else 0I),TInt(IntWidth 1)))
                     Assert(V(1,0),message)
                     ArithOp(ArithOp.ConstI(V(2,0),37I,TInt(IntWidth 64)))
                     FuncOp(Return [{SSA = V(2,0);Type = TInt(IntWidth 64)}])],Public))]
                  PointerBits = Ok 64; ModuleName = Some "windows_requirement"; Text = NeedsTargetRealization; WritableStorage = []; Catalog = None }
            let runtime = RequirementRealization.selectRuntime context WindowsLink.target
            let realized = RequirementRealization.realize runtime input |> Result.defaultWith failwith
            let helpers = RequirementRealization.helpers runtime input |> Result.defaultWith failwith
            let mlir,llvm = Path.Combine(scratch,"source.mlir"),Path.Combine(scratch,"source.ll")
            File.WriteAllText(mlir,Lowering.renderRealizedModule realized.PointerBits (Some "windows_requirement") realized.Operations |> Result.defaultWith failwith)
            Lowering.lowerToLLVMWithOwner bound mlir llvm WindowsLink.target (Some 64) |> Result.defaultWith failwith
            let archives = Codegen.resolveArchives ["kernel32"] (Map.ofList ["kernel32",archive]) |> Result.defaultWith failwith
            WindowsAbi.compile bound (fun path ->
                Assert.True(WindowsAbi.observe path |> Result.isError,"Diagnostic imports require the current generated helper account")
                WindowsAbi.observeWithHelpers helpers path |> Result.map ignore)
                llvm output (Set.singleton "kernel32") {NativeLinkOptions.Empty with Archives = archives} None |> Result.defaultWith failwith
            PeArtifact.observe output |> Result.defaultWith failwith |> ignore
            if OperatingSystem.IsWindows() then
                let start = Diagnostics.ProcessStartInfo(output, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
                start.StandardErrorEncoding <- Text.Encoding.UTF8
                use process = Diagnostics.Process.Start start
                let error = process.StandardError.ReadToEndAsync()
                let output = process.StandardOutput.ReadToEndAsync()
                process.WaitForExit()
                Assert.Equal((if succeeds then 37 else 1),process.ExitCode)
                Assert.Equal((if succeeds then "" else message + "\n"),error.Result)
                Assert.Equal("",output.Result)
            Ok ()) |> Result.defaultWith failwith
    finally Directory.Delete(scratch,true)
