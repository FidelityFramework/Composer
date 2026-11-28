module Alex.Tests.BoundaryAbiTests

open System
open System.Diagnostics
open System.IO
open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Dialects.Core.Serialize
open Core.Types.Pipeline
module Published = Clef.Compiler.Baker.Ingredients.PublishedFactRows

let private context =
    { NativeTools = Composer.Hosting.ManagedTools.create(); Timing = Core.Timing.silent(); OutputPath = "unused"; IntermediatesDir = None
      SolverObserver = Core.Observation.emptyObserver ()
      TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64; TargetCpu = None
      PlatformOS = Some "linux"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
      DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = false
      ExternLibraries = Set.singleton "c"; NativeLink = NativeLinkOptions.Empty
      EmbeddedTarget = None; XtensaTarget = None; Deploy = false }

// Isolated backend contract fixture. Production correspondence is exercised by
// ForeignDeclarationTests using actual source publication and the catalog.
let private declaration scalar =
    { Identity = NodeId 1; Binding = NodeId 2; Scope = NodeId 3; Library = "c"; Symbol = "external"
      CallingConvention = "CDecl"; FixedSentinels = []; DeclarationPath = [NodeId 2; NodeId 1]
      Parameters = [NodeId 4, scalar]; Result = Some scalar
      Participants = Set.empty; SourceTypes = Map.empty; DeclarationFacts = Map.empty }

let private input operations =
    { Operations = operations; PointerBits = Ok 64; ModuleName = Some "boundary_abi"
      Text = Available(moduleToString (Ok 64) "boundary_abi" operations |> Result.defaultWith failwith); WritableStorage = []; Catalog = None }

let private checkedInput declaration =
    let imported = Published.mapBoundaryImport declaration
    input [MLIROp.FuncOp(BoundaryFuncDecl(imported, BoundaryAbi.parameters imported |> Result.defaultWith failwith, BoundaryAbi.results imported |> Result.defaultWith failwith))]
let private good value = Result.defaultWith failwith value

[<Theory>]
[<InlineData(0)>]
[<InlineData(1)>]
let ``fixed sentinel ABI slots retain their native ordinal and exact pointer value`` ordinal =
    let imported =
        { Published.mapBoundaryImport (declaration (BoundaryScalar.Integer(32, true))) with
            FixedSentinels = [ordinal, "SQLITE_STATIC", 0, Fidelity.PSG.BoundaryFixedType.EntryPointer 64] }
    let ordinary = BackEnd.LLVM.EnvironmentLLVM.Integer(32, 7L)
    let pointer = BackEnd.LLVM.EnvironmentLLVM.NullPointer
    let operands = if ordinal = 0 then [pointer; ordinary] else [ordinary; pointer]
    let verify = BackEnd.LLVM.EnvironmentArtifacts.boundaryNativeOperands imported
    Assert.Equal<BackEnd.LLVM.EnvironmentLLVM.Operand list>([ordinary], verify operands |> good)
    Assert.True(verify [ordinary] |> Result.isError)
    Assert.True(verify (operands |> List.mapi (fun i value -> if i = ordinal then BackEnd.LLVM.EnvironmentLLVM.Address 1L else value)) |> Result.isError)
    Assert.True(BoundaryAbi.nativeSlots { imported with FixedSentinels = imported.FixedSentinels @ imported.FixedSentinels } |> Result.isError)
    Assert.True(BoundaryAbi.nativeSlots { imported with FixedSentinels = [2, "bad", 0, Fidelity.PSG.BoundaryFixedType.EntryPointer 64] } |> Result.isError)

[<Fact>]
let ``fixed sentinel ABI distinguishes pointer and narrow integer constants`` () =
    let imported = Published.mapBoundaryImport (declaration (BoundaryScalar.Integer(32, true)))
    let verify abi value operand =
        BackEnd.LLVM.EnvironmentArtifacts.boundaryNativeOperands
            { imported with FixedSentinels = [1, "fixed", value, abi] }
            [BackEnd.LLVM.EnvironmentLLVM.Integer(32, 7L); operand]
    verify (Fidelity.PSG.BoundaryFixedType.EntryPointer 64) -1 (BackEnd.LLVM.EnvironmentLLVM.Address -1L) |> good |> ignore
    verify (Fidelity.PSG.BoundaryFixedType.Integer(8, false)) 255 (BackEnd.LLVM.EnvironmentLLVM.Integer(8, -1L)) |> good |> ignore
    Assert.True(verify (Fidelity.PSG.BoundaryFixedType.EntryPointer 64) 0 (BackEnd.LLVM.EnvironmentLLVM.Integer(64, 0L)) |> Result.isError)
    Assert.True(verify (Fidelity.PSG.BoundaryFixedType.Integer(8, true)) 255 (BackEnd.LLVM.EnvironmentLLVM.Integer(8, -1L)) |> Result.isError)

// Shared source fixture is issued by the compiler and witnessed through the
// fresh differential route. Its Common region owns these two proof citizens.
let private writableFixture () = EnvironmentArtifactTests.writableFixtureInput.Value

[<Fact>]
let ``writable boundary consumes both exact descriptor claims without durable reuse`` () =
    let revision, original = writableFixture ()
    let catalog = original.Catalog.Value
    let useRow = Assert.Single revision.Emission.Boundary.WritableBufferUses.Values
    let declaration = revision.Emission.Boundary.WritableBufferDeclarations[useRow.Declaration]
    let consumed = catalog.Regions |> List.collect _.ConsumedClaims
    let citizens = [useRow.CountCoverage; useRow.StorageCoverage]
    Assert.Equal(2, consumed.Length)
    Assert.Equal<Set<string>>(
        citizens |> List.map (fun citizen -> revision.CurrentClaims[citizen].Id) |> Set.ofList,
        consumed |> List.map _.Identity |> Set.ofList)
    for citizen in citizens do
        let issued = revision.CurrentClaims[citizen]
        let claim = consumed |> List.find (fun row -> row.Identity = issued.Id)
        Assert.Equal(Some declaration.Contract.Hypothesis.Identity, claim.HypothesisIdentity)
        Assert.Equal(Some declaration.Contract.Hypothesis.Version, claim.HypothesisVersion)
        Assert.Equal(Some declaration.Contract.Hypothesis.Source, claim.HypothesisSource)
        Assert.False claim.Reusable
        Assert.Equal<Fidelity.PSG.NodeId list>(
            Assert.Single revision.ObligationSources[citizen], claim.Participants |> List.map _.Node)
    Core.WitnessArtifacts.finalizeConsumedProofs catalog |> good |> ignore
    BackEnd.LLVM.BoundaryAdmission.validate original context |> good

[<Theory>]
[<InlineData("claim")>]
[<InlineData("ordered-support")>]
let ``writable consumption refuses a withdrawn current claim or changed ordered source support`` defect =
    let revision, original = writableFixture ()
    let catalog = original.Catalog.Value
    let useRow = Assert.Single revision.Emission.Boundary.WritableBufferUses.Values
    let changed =
        if defect = "claim" then { revision with CurrentClaims = revision.CurrentClaims.Remove useRow.CountCoverage }
        else
            let sources = Assert.Single revision.ObligationSources[useRow.CountCoverage]
            Assert.Equal(useRow.Call, sources.Head)
            { revision with ObligationSources = revision.ObligationSources.Add(useRow.CountCoverage, [useRow.Declaration :: sources.Tail]) }
    // Invoke the consumption owner directly, before any public-preflight or
    // proof-scope mismatch can mask the exact required-claim/support check.
    let scope = Alex.Correspondence.beginWholeGraphWitness changed
    match Core.WitnessArtifacts.finalizeConsumedProofs { catalog with Scope = scope } with
    | Error reason -> Assert.Contains("writable consumption lost its exact required claim or ordered source support", reason)
    | Ok _ -> failwith "Withdrawn writable evidence retained consumption authority"

[<Fact>]
let ``writable selected renderer requires the current proof envelope`` () =
    let _, original = writableFixture ()
    let catalog = original.Catalog.Value
    let unproved = { original with Catalog = Some { catalog with Proof = None } }
    match BackEnd.LLVM.Lowering.renderTargetModule context unproved unproved.Operations with
    | Error reason -> Assert.Equal("LLVM target realization: Required proof envelope is missing for the current source obligations", reason)
    | Ok text -> failwithf "Writable pointer realization proceeded without a checker receipt: %s" text

[<Theory>]
[<InlineData("buffer")>]
[<InlineData("count")>]
[<InlineData("missing")>]
[<InlineData("duplicate")>]
let ``writable typed arguments and call census remain bound to the original catalog`` defect =
    let _, original = writableFixture ()
    let catalog = original.Catalog.Value
    let rec rewrite operations =
        operations |> List.collect (function
            | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
                [MLIROp.FuncOp(FuncDef(name, parameters, results, rewrite body, visibility))]
            | MLIROp.NoUnwindFunction(FuncDef(name, parameters, results, body, visibility)) ->
                [MLIROp.NoUnwindFunction(FuncDef(name, parameters, results, rewrite body, visibility))]
            | WritableBufferCall(site, arguments, result) as operation ->
                match defect with
                | "missing" -> []
                | "duplicate" -> [operation; operation]
                | _ ->
                    let ordinal = if defect = "buffer" then 0 else 1
                    [WritableBufferCall(site, (arguments |> List.mapi (fun index value ->
                        if index = ordinal then { value with SSA = V(999999, ordinal) } else value)), result)]
            | operation -> [operation])
    let operations = rewrite original.Operations
    Assert.NotEqual<MLIROp list>(original.Operations, operations)
    // The retained catalog supplies the witnessed correspondence. The renderer
    // is not asked to reconstruct a source operand from an arbitrary SSA name.
    match Core.WitnessArtifacts.validate catalog.Scope operations original.Text original.WritableStorage catalog with
    | Error reason -> Assert.Contains("region operations do not exactly cover the assembled portable module", reason)
    | Ok () -> failwithf "Changed writable %s operations retained their original correspondence" defect

[<Theory>]
[<InlineData(1, false)>]
[<InlineData(8, true)>]
[<InlineData(8, false)>]
[<InlineData(16, true)>]
[<InlineData(16, false)>]
[<InlineData(24, true)>]
[<InlineData(128, false)>]
let ``ABI carriers without target realization are refused without width substitution`` bits signed =
    let scalar = if bits = 1 then BoundaryScalar.Boolean else BoundaryScalar.Integer(bits, signed)
    let original = declaration scalar
    for candidate in [original; { original with Parameters = []; Result = Some scalar }; { original with Result = None }] do
        match BackEnd.LLVM.BoundaryAdmission.validate (checkedInput candidate) context with
        | Error message -> Assert.Contains("requires ABI realization", message)
        | Ok () -> failwith "An unsupported scalar crossed the target ABI"

[<Theory>]
[<InlineData("x86_64-pc-windows-gnu")>]
[<InlineData("aarch64-unknown-linux-gnu")>]
[<InlineData("x86_64-unknown-linux-gnux32")>]
let ``scalar boundary admission belongs to the selected target ABI`` triple =
    let original = checkedInput (declaration (BoundaryScalar.Integer(32, true)))
    match BackEnd.LLVM.BoundaryAdmission.validate original { context with TargetTripleOverride = Some triple } with
    | Error message -> Assert.Contains("no admitted C ABI realization", message)
    | Ok () -> failwith "A different target acquired the AMD64 C ABI"

[<Fact>]
let ``C ABI availability is independent of owned or hosted startup`` () =
    let original = checkedInput (declaration (BoundaryScalar.Integer(32, true)))
    for deployment in [Core.Types.Dialects.DeploymentMode.Console; Core.Types.Dialects.DeploymentMode.Freestanding; Core.Types.Dialects.DeploymentMode.Library] do
        BackEnd.LLVM.BoundaryAdmission.validate original { context with DeploymentMode = deployment } |> good
    for runtime in [None; Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Bare] do
        match BackEnd.LLVM.BoundaryAdmission.validate original { context with RuntimeModel = runtime } with
        | Error message -> Assert.Contains("no admitted C ABI realization", message)
        | Ok () -> failwith "Startup supplied an undeclared C runtime"

[<Fact>]
let ``target lowering cannot reinterpret the witnessed pointer dimension`` () =
    let original = checkedInput (declaration (BoundaryScalar.Integer(32, true)))
    for pointer in [Ok 32; Error "undeclared"] do
        match BackEnd.LLVM.BoundaryAdmission.validate { original with PointerBits = pointer } context with
        | Error message -> Assert.Contains("witnessed pointer dimension disagrees", message)
        | Ok () -> failwith "Target selection replaced the witnessed pointer dimension"

let private isCCompiler (program: string) =
    let name = Path.GetFileName(program).ToLowerInvariant()
    System.Text.RegularExpressions.Regex.IsMatch(name, @"(^|-)(clang\+\+|clang|gcc|g\+\+|cc|c\+\+)(-[0-9]+(\.[0-9]+)*)?$")

let private isIndependentCCompilation (arguments: string list) =
    let arguments =
        match arguments with
        | target :: rest when target.StartsWith("--target=", StringComparison.Ordinal) && target.Length > 9 -> rest
        | _ -> arguments
    let fileWithExtension extensions (path: string) =
        not (path.StartsWith("-") || path.StartsWith("@"))
        && List.contains (Path.GetExtension(path).ToLowerInvariant()) extensions
    match arguments with
    | ["-c"; source; "-o"; output] ->
        fileWithExtension [".c"; ".cc"; ".cpp"; ".cxx"] source
        && fileWithExtension [".o"] output
    | _ -> false

let private run program (arguments: string list) =
    if isCCompiler program && not (isIndependentCCompilation arguments) then
        failwith "C compiler drivers may only compile an independent C or C++ source to an object"
    let start = ProcessStartInfo(program, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
    for argument in arguments do start.ArgumentList.Add argument
    use child = new Process(StartInfo = start)
    Assert.True(child.Start())
    let stdout, stderr = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
    if not (child.WaitForExit 30000) then
        child.Kill(true)
        failwith $"{program} timed out"
    let output, errors = stdout.GetAwaiter().GetResult(), stderr.GetAwaiter().GetResult()
    Assert.True(child.ExitCode = 0, $"{program} exited {child.ExitCode}: {output}\n{errors}")

[<Theory>]
[<InlineData("clang", "generated.ll")>]
[<InlineData("clang", "generated.bc")>]
[<InlineData("clang", "generated.o")>]
[<InlineData("clang++", "generated.ll")>]
[<InlineData("/usr/bin/clang-18", "generated.ll")>]
[<InlineData("/no/such/path/clang++-18", "generated.o")>]
[<InlineData("cc", "generated.o")>]
[<InlineData("gcc-12", "generated.o")>]
[<InlineData("x86_64-linux-gnu-g++-12", "generated.o")>]
let ``C compiler drivers cannot link generated code in this fixture`` program input =
    let error = Assert.Throws<Exception>(fun () -> run program [input; "-o"; "generated-output"])
    Assert.Equal("C compiler drivers may only compile an independent C or C++ source to an object", error.Message)

[<Theory>]
[<InlineData("generated.ll")>]
[<InlineData("generated.bc")>]
[<InlineData("-")>]
[<InlineData("@arguments.rsp")>]
let ``C compiler drivers cannot disguise generated input as a C compilation`` input =
    let error = Assert.Throws<Exception>(fun () -> run "clang" ["-c"; input; "-o"; "output.o"])
    Assert.Equal("C compiler drivers may only compile an independent C or C++ source to an object", error.Message)

[<Fact>]
let ``C compilation cannot include additional link inputs or response files`` () =
    for arguments in
        [["-c"; "foreign.c"; "-o"; "foreign.o"; "generated.bc"]
         ["-c"; "foreign.c"; "-o"; "foreign.o"; "@arguments.rsp"]
         ["-c"; "foreign.c"; "-o"; "executable"]] do
        let error = Assert.Throws<Exception>(fun () -> run "clang" arguments)
        Assert.Equal("C compiler drivers may only compile an independent C or C++ source to an object", error.Message)

[<Fact>]
let ``independent C and C++ object compilation is admitted`` () =
    Assert.True(isIndependentCCompilation ["-c"; "foreign.c"; "-o"; "foreign.o"])
    Assert.True(isIndependentCCompilation ["--target=x86_64-unknown-linux-gnu"; "-c"; "foreign.cpp"; "-o"; "foreign.o"])

[<Fact>]
let ``admitted signed and unsigned 32 and 64 bit carriers interoperate with C in both directions`` () =
    let contracts = ["s32", 32, true; "u32", 32, false; "s64", 64, true; "u64", 64, false]
    let operations = contracts |> List.collect (fun (suffix, bits, signed) ->
        let scalar = BoundaryScalar.Integer(bits, signed)
        let declaration = { declaration scalar with Symbol = "external_" + suffix; Parameters = [NodeId 4, scalar; NodeId 5, scalar] }
        let ty = BoundaryAbi.scalarType (Published.mapBoundaryScalar scalar) |> good
        let declaration = Published.mapBoundaryImport declaration
        let result = { SSA = V(20, 0); Type = ty }
        [ MLIROp.FuncOp(BoundaryFuncDecl(declaration, BoundaryAbi.parameters declaration |> good, BoundaryAbi.results declaration |> good))
          MLIROp.FuncOp(FuncDef("invoke_" + suffix, [Arg 0, ty; Arg 1, ty], [ty],
              [MLIROp.FuncOp(FuncCall([result], declaration.Symbol, [{ SSA = Arg 0; Type = ty }; { SSA = Arg 1; Type = ty }]))
               MLIROp.FuncOp(Return [result])], FuncVisibility.Public)) ])
    let witnessed = input operations
    BackEnd.LLVM.BoundaryAdmission.validate witnessed context |> good
    let directory = Path.Combine(Path.GetTempPath(), "clef-boundary-abi-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let mlir, llvm, c, executable = Path.Combine(directory, "input.mlir"), Path.Combine(directory, "output.ll"), Path.Combine(directory, "foreign.c"), Path.Combine(directory, "check")
        let foreignObject = Path.Combine(directory, "foreign.o")
        let foreignArchive = Path.Combine(directory, "libboundary_fixture.a")
        File.WriteAllText(mlir, Alex.Tests.Fixtures.requirePortableText witnessed.Text)
        BackEnd.LLVM.Lowering.lowerToLLVM mlir llvm context.TargetTripleOverride.Value (Some 64) |> good
        File.WriteAllText(c, """
#include <stdint.h>
int32_t external_s32(int32_t x, int32_t y) { return x - y; }
uint32_t external_u32(uint32_t x, uint32_t y) { return x - y; }
int64_t external_s64(int64_t x, int64_t y) { return x - y; }
uint64_t external_u64(uint64_t x, uint64_t y) { return x - y; }
extern int32_t invoke_s32(int32_t, int32_t);
extern uint32_t invoke_u32(uint32_t, uint32_t);
extern int64_t invoke_s64(int64_t, int64_t);
extern uint64_t invoke_u64(uint64_t, uint64_t);
int main(void) {
  if (invoke_s32(-200, 3) != -203) return 1;
  if (invoke_u32(UINT32_C(4000000000), 3) != UINT32_C(3999999997)) return 2;
  if (invoke_s64(-INT64_C(1099511627776), 7) != -INT64_C(1099511627783)) return 3;
  if (invoke_u64(UINT64_C(18000000000000000000), 7) != UINT64_C(17999999999999999993)) return 4;
  return 0;
}
        """)
        // Compile the independent C side only. Composer's generated LLVM takes
        // its normal opt-to-LLD route, including the explicit archive input.
        run "clang" ["--target=" + context.TargetTripleOverride.Value; "-c"; c; "-o"; foreignObject]
        run "llvm-ar" ["rcs"; foreignArchive; foreignObject]
        let libraries = Set.ofList ["boundary_fixture"; "c"]
        let archives = BackEnd.LLVM.Codegen.resolveArchives (Set.toList libraries) (Map.ofList ["boundary_fixture", foreignArchive]) |> good
        let linkOptions = { NativeLinkOptions.Empty with Archives = archives }
        BackEnd.LLVM.Codegen.compileToNative llvm executable context.TargetTripleOverride.Value
            context.DeploymentMode libraries linkOptions None |> good |> ignore
        run executable []
    finally
        Directory.Delete(directory, true)
