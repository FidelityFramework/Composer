module PhgWitness.Tests

open System
open System.IO
open System.Text
open Xunit
open Fidelity.PHG.PhgBehavioralStores
open ClefCompilerService.CompilerTypes
open ClefCompilerService.ProjectService
open Fidelity.PHG.Mlir.PhgMlirEmitter
open Fidelity.PHG.Mlir.SmtElisionGate
open Core.Types.Pipeline
open Core.CompilationOrchestrator

[<Fact>]
let ``ALEX004 rejects llvm dialect operations and types in portable witnessed MLIR`` () =
    let clean = Encoding.UTF8.GetBytes("module {\n  func.func @main() -> i32 {\n    %c = arith.constant 0 : i32\n    func.return %c : i32\n  }\n}\n")
    Assert.True(Result.isOk (verifyPortableMlirNoLlvmDialect (ReadOnlySpan<byte>(clean))))

    let withLlvmOp = Encoding.UTF8.GetBytes("module {\n  llvm.func @bad() -> i32\n}\n")
    match verifyPortableMlirNoLlvmDialect (ReadOnlySpan<byte>(withLlvmOp)) with
    | Error msg -> Assert.Contains("ALEX004", msg)
    | Ok () -> failwith "Expected ALEX004 refusal for llvm.func"

    let withLlvmType = Encoding.UTF8.GetBytes("module {\n  func.func @bad(%p: !llvm.ptr) -> i32\n}\n")
    match verifyPortableMlirNoLlvmDialect (ReadOnlySpan<byte>(withLlvmType)) with
    | Error msg -> Assert.Contains("ALEX004", msg)
    | Ok () -> failwith "Expected ALEX004 refusal for !llvm.ptr"

[<Fact>]
let ``Two-sided reachable obligation correspondence accepts matched bundle and rejects missing anchor`` () =
    let src = "module DivCheck\nlet safeDiv x = x / 2\nlet symDiv x y = x / y\n[<EntryPoint>]\nlet main _ = safeDiv 10 + symDiv 12 3\n"
    let check = parseAndCheckString src "DivCheck.clef"
    let mutable empty = SmtElisionResult.Empty
    let bundle = emitPortableMlirDetailed check PlatformProfile.Default64 &empty "DivCheck"
    match verifyObligationCorrespondence check.Revision bundle.PortableMlir bundle.ObligationsSmt2 with
    | Ok count -> Assert.True(count >= 1, $"Expected >= 1 verified reachable obligation anchor, got {count}")
    | Error e -> failwith $"Expected correspondence pass, got: {e}"

    let stripped = Encoding.UTF8.GetBytes("module {\n  func.func @main() -> i32 { %0 = arith.constant 0 : i32\n func.return %0 : i32 }\n}\n")
    match verifyObligationCorrespondence check.Revision stripped bundle.ObligationsSmt2 with
    | Error msg -> Assert.Contains("correspondence mismatch", msg)
    | Ok _ -> failwith "Expected correspondence refusal when clef.obligations anchors are stripped"

[<Fact>]
let ``Source readiness refuses statically Violated reachable obligations`` () =
    let src = "module ViolatedCheck\nlet f x = x / 2\n[<EntryPoint>]\nlet main _ = f 10\n"
    let check = parseAndCheckString src "ViolatedCheck.clef"
    let rev = check.Revision
    Assert.True(rev.Obligations.Count > 0)
    rev.Obligations.SetStatus(0, PhgObligationStatus.Violated)
    match Core.WitnessArtifacts.validateSourceReadiness rev with
    | Error msg -> Assert.Contains("statically violated", msg)
    | Ok () -> failwith "Expected Violated obligation refusal"

[<Fact>]
let ``WarmCompilationSession produces identical exit code and portable MLIR across repeated compilations`` () =
    let scratch = Path.Combine(Path.GetTempPath(), "phg-witness-session-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory scratch |> ignore
    try
        let mainClef = Path.Combine(scratch, "Main.clef")
        File.WriteAllText(mainClef, "module WarmTest\nlet square x = x * x\n[<EntryPoint>]\nlet main _ = square 6 - 36\n")
        let fidproj = Path.Combine(scratch, "WarmTest.fidproj")
        File.WriteAllText(fidproj, "[package]\nname = \"WarmTest\"\n[compilation]\ntarget = \"cpu\"\n[build]\nsources = [\"Main.clef\"]\noutput = \"warm-test\"\noutput_kind = \"console\"\n")

        let session = WarmCompilationSession()
        let out1 = Path.Combine(scratch, "out1.mlir")
        let out2 = Path.Combine(scratch, "out2.mlir")
        let mkOpts outPath : CompilationOptions = {
            ProjectPath = fidproj
            OutputPath = Some outPath
            ArtifactsDirectory = Some (Path.Combine(scratch, "targets"))
            TargetTriple = None
            NativeLink = NativeLinkOptions.Empty
            KeepIntermediates = false
            PruneIntermediates = false
            EmitMLIROnly = true
            EmitLLVMOnly = false
            Verbose = false
            ShowTiming = false
            TreatWarningsAsErrors = false
            Deploy = false
        }
        Assert.Equal(0, compileProjectWithSession (Some session) false None (mkOpts out1))
        Assert.Equal(0, compileProjectWithSession (Some session) false None (mkOpts out2))
        let b1 = File.ReadAllBytes out1
        let b2 = File.ReadAllBytes out2
        Assert.Equal<byte[]>(b1, b2)
        Assert.True(Result.isOk (verifyPortableMlirNoLlvmDialect (ReadOnlySpan<byte>(b1))))
    finally
        try Directory.Delete(scratch, true) with _ -> ()
