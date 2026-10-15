module Alex.Tests.EnvironmentArtifactTests

open System
open System.IO
open System.Diagnostics
open Fidelity.Data.JSON
module J = Core.JsonEncoding
module Snapshot = BackEnd.LLVM.EnvironmentArtifacts
open Xunit
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

let private good = function Ok value -> value | Error reason -> failwith reason

let private projectPath = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../samples/console/FidelityHelloWorld/04a_ProgramClosures/ProgramClosures.fidproj"))

let private witnessed project =
    let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject project |> good
    let native = checkedProject.CheckResult.Graph
    let revision = Fixtures.publish native
    let source = Core.ProofDispatch.dischargeSource revision None |> good
    let original, _ = Fixtures.witness revision Core.Types.Dialects.CPU None Set.empty (Some source) |> good
    let catalog = original.Catalog.Value
    let proof = catalog.Proof.Value
    let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
    revision, { original with Catalog = Some { catalog with Proof = Some { proof with Mlir = Some mlir } } }

let private sample = lazy (witnessed projectPath)

let private snapshotInput = lazy (
    let source = "module RuntimeSnapshotArtifact\n[<EntryPoint>]\nlet main _ =\n    let input = [| 195; 169 |]\n    let text = String.fromBytes input\n    let _ = Sys.write 1 text.Bytes text.Length\n    0\n"
    let checkedSource = MemoryWitnessTests.checkMemoryWriteProgram source "snapshot-artifact.clef"
    let errors = checkedSource.Diagnostics |> List.filter (fun diagnostic ->
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.Empty errors
    let revision = Fixtures.publish checkedSource.Graph
    let sourceProof = Core.ProofDispatch.dischargeSource revision None |> good
    let input, _ = Fixtures.witness revision Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> good
    let catalog = input.Catalog.Value
    let proof = catalog.Proof.Value
    let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
    { input with Catalog = Some { catalog with Proof = Some { proof with Mlir = Some mlir } } })

[<Fact>]
let ``runtime snapshot artifact retains complete source and typed memory accounts`` () =
    let input = snapshotInput.Value
    let plan = Snapshot.prepareSnapshot input |> Option.get
    Assert.Equal(2L, (Snapshot.snapshotIdentity plan).Count)
    Assert.Equal<byte list>([0xC3uy; 0xA9uy], (Snapshot.snapshotSource plan).Bytes)
    Assert.Equal(5, (Snapshot.snapshotClaims plan).Count)
    Assert.True((Snapshot.snapshotSites plan).Count > 5)
    Assert.True((Snapshot.snapshotMemory plan).Length > 10)
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

[<Fact>]
let ``scalar program environments have production artifact correspondence`` () =
    let graph, input = sample.Value
    match BackEnd.LLVM.ArtifactProof.prepare input with
    | Ok _ -> ()
    | Error reason ->
        failwithf "%s\nLayouts: %A\nInstances: %A\nReservations: %A" reason graph.Codata.EnvironmentLayouts graph.Emission.Callable.ProgramInstances
            graph.Emission.Storage.EnvironmentReservations

let private altered (input: BackEndInput) change =
    let catalog = input.Catalog.Value
    let rec rewrite operation =
        match operation with
        | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
            change (MLIROp.FuncOp(FuncDef(name, parameters, results, List.map rewrite body, visibility)))
        | other -> change other
    let operations = List.map rewrite input.Operations
    let definitions = catalog.Units |> List.collect _.Definitions |> List.map (fun row -> { row with Operation = rewrite row.Operation })
    let text = Alex.Dialects.Core.Serialize.moduleToString input.PointerBits input.ModuleName.Value operations
    let catalog = Core.WitnessArtifacts.createWithProof catalog.Proof.Value catalog.Scope catalog.Activation definitions operations (Available text) input.WritableStorage |> good
    { input with Operations = operations; Text = Available text; Catalog = Some catalog }

[<Theory>]
[<InlineData("allocation", "memory inventory is incomplete")>]
[<InlineData("global", "immutable array inventory differs")>]
let ``runtime snapshot artifact refuses incomplete or changed typed memory`` (defect, reason) =
    let input = snapshotInput.Value
    let mutable reached = false
    let refusal = Assert.ThrowsAny<System.Exception>(fun () ->
      let changed = altered input (function
        | MLIROp.MemRefOp(MemRefOp.AllocaDynamic _) when defect = "allocation" ->
            reached <- true
            MLIROp.ArithOp(ArithOp.ConstI(Alex.Traversal.Values.undefined, 0L, TInt(IntWidth 8)))
        | MLIROp.GlobalArray(symbol, shape, literal) when defect = "global" ->
            reached <- true
            let values = literal.Initializers.Value |> List.map (function
                | NativeLiteral.Int(195L, kind) -> NativeLiteral.Int(194L, kind)
                | value -> value)
            MLIROp.GlobalArray(symbol, shape, {literal with Initializers = Some values})
        | operation -> operation)
      Snapshot.prepareSnapshot changed |> ignore)
    Assert.True reached
    Assert.Contains(reason, refusal.Message)

[<Theory>]
[<InlineData("allocation")>]
[<InlineData("store")>]
[<InlineData("offset")>]
[<InlineData("startup")>]
let ``same carrier substitutions do not retain environment artifact authority`` defect =
    let _, original = sample.Value
    let symbols = original.WritableStorage |> List.map fst
    Assert.True(symbols.Length >= 2)
    let mutable changed = false
    let input = altered original (fun operation ->
        match operation with
        | MLIROp.FuncOp(FuncDef("main", parameters, results, body, visibility)) when defect = "startup" ->
            let calls = body |> List.indexed |> List.filter (fun (_, operation) -> match operation with MLIROp.FuncOp(FuncCall(_, name, _)) -> name.EndsWith(".make", StringComparison.Ordinal) | _ -> false)
            Assert.True(calls.Length >= 2)
            let left, right = fst calls[0], fst calls[1]
            changed <- true
            let altered = body |> List.mapi (fun index operation -> if index = left then body[right] elif index = right then body[left] else operation)
            MLIROp.FuncOp(FuncDef("main", parameters, results, altered, visibility))
        | MLIROp.MemRefOp(MemRefOp.GetGlobal(result, symbol, ty)) when defect = "allocation" && symbol = symbols[0] ->
            changed <- true
            MLIROp.MemRefOp(MemRefOp.GetGlobal(result, symbols[1], ty))
        | MLIROp.MemRefOp(MemRefOp.StoreAligned(Arg _, target, indices, ty, storage, alignment)) when defect = "store" ->
            changed <- true
            MLIROp.MemRefOp(MemRefOp.StoreAligned(V(-1, 0), target, indices, ty, storage, alignment))
        | MLIROp.ArithOp(ArithOp.ConstI((V(_, lane) as result), 0L, TIndex)) when defect = "offset" && lane = 4016 ->
            changed <- true
            MLIROp.ArithOp(ArithOp.ConstI(result, 1L, TIndex))
        | other -> other)
    Assert.True(changed, "The mutation did not reach the current source-owned environment")
    match BackEnd.LLVM.ArtifactProof.prepare input with
    | Error reason -> Assert.Contains("Environment artifact correspondence", reason)
    | Ok _ -> failwith "A substituted environment operand retained artifact authority"

let private run executable arguments =
    let start = ProcessStartInfo(executable, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
    for argument in arguments do start.ArgumentList.Add argument
    use child = new Process(StartInfo = start)
    Assert.True(child.Start())
    let output, errors = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
    let exited = child.WaitForExit 20000
    if not exited then child.Kill true
    Assert.True(exited, "The current artifact/tool did not terminate")
    let stdout, stderr = output.GetAwaiter().GetResult(), errors.GetAwaiter().GetResult()
    Assert.True(child.ExitCode = 0, sprintf "%s exited %d: %s" executable child.ExitCode stderr)
    stdout

// Only intermediate LLVM is produced here. Native publication/execution belongs
// to the controller's current-artifact session gate.
let private snapshotLowered = lazy (
    let input = snapshotInput.Value
    let plan = Snapshot.prepareSnapshot input |> Option.get
    let directory = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../artifacts/snapshot-artifact", Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory directory |> ignore
    let context: BackEndContext =
        { NativeTools = Composer.Hosting.ManagedTools.create(); Timing = Core.Timing.silent(); OutputPath = Path.Combine(directory, "unused"); IntermediatesDir = Some directory
          TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64; TargetCpu = None
          PlatformOS = Some "linux"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
          DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = true
          ExternLibraries = Set.empty; NativeLink = NativeLinkOptions.Empty
          EmbeddedTarget = None; XtensaTarget = None; Deploy = false }
    BackEnd.LLVM.Pipeline.backend.Compile input context |> good |> ignore
    let llvm = Directory.GetFiles(directory, "*.ll") |> Assert.Single
    let bitcode = Path.Combine(directory, "actual.bc")
    run "opt" ["-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; llvm; "-o"; bitcode] |> ignore
    let evidence = Snapshot.verifySnapshotBitcode bitcode plan |> good
    input, plan, directory, File.ReadAllText llvm, evidence)

[<Fact>]
let ``runtime snapshot artifact checks actual LLVM copy completion and byte source`` () =
    let _, plan, _, _, evidence = snapshotLowered.Value
    Assert.Equal((Snapshot.snapshotIdentity plan).Count, evidence.Count)
    Assert.True evidence.ClosedPointers
    Assert.True(evidence.Initialization < evidence.Read && evidence.Read < evidence.Copy && evidence.Copy < evidence.Increment)
    Assert.NotEmpty evidence.CheckerSha256
    Assert.NotEmpty evidence.ObserverLibrarySha256

[<Fact>]
let ``runtime snapshot rendered actual ordinal facts pass Rocq`` () =
    let input, snapshot, directory, _, evidence = snapshotLowered.Value
    let plan = BackEnd.LLVM.ArtifactProof.prepare input |> good
    let source = Snapshot.snapshotSource snapshot
    // Only the ordinal evidence is actual lowered LLVM here. This synthetic
    // section exercises rendering; it does not establish linked ELF admission.
    let image:BackEnd.LLVM.ArtifactProof.ObservedImage =
        { Sha256 = "synthetic-render-control"
          Sections = [{ Name = ".rodata"; Address = 4096I; Offset = 0; Bytes = source.Bytes; Flags = 2UL }]
          Loads = [{ Address = 4096I; MemorySize = bigint source.Bytes.Length; Offset = 0I; FileSize = bigint source.Bytes.Length; Flags = 4UL }]
          Pool = Some { Symbol = source.Symbol; Section = 0; Address = 4096I; Offset = 0; Size = source.Bytes.Length } }
    let renderer = typeof<BackEnd.LLVM.ArtifactProof.Plan>.Assembly.GetType("BackEnd.LLVM.ArtifactProof").GetMethod(
        "render", System.Reflection.BindingFlags.Static ||| System.Reflection.BindingFlags.NonPublic)
    Assert.NotNull renderer
    let proof, _ = renderer.Invoke(null, [| box plan; box image; box ([]:BAREWire.Platform.WritableCommitment list);
                                          box (None:Snapshot.LoweredEvidence option); box (Some evidence) |]) :?> (string * string list)
    BackEnd.LLVM.ArtifactProof.checkWith "rocq" (Path.Combine(directory, "actual-ordinal-render")) proof |> good |> ignore

[<Fact>]
let ``runtime snapshot immutable source retains its exact local object identity`` () =
    let input, plan, directory, llvm, _ = snapshotLowered.Value
    let source = Path.Combine(directory, "retained.ll")
    let target = Path.Combine(directory, "retained.o")
    File.WriteAllText(source, llvm)
    let inventory = BackEnd.LLVM.Codegen.immutableStorage input.Operations
    Assert.Single inventory |> ignore
    Composer.Hosting.ManagedTools.withOwner (fun owner ->
        BackEnd.LLVM.Codegen.compileToObjectWithImmutable owner source target "x86_64-unknown-linux-gnu" None [] None inventory)
    |> good |> ignore
    let symbols = run "readelf" ["--wide"; "--symbols"; target]
    Assert.Contains((Snapshot.snapshotSource plan).Symbol, symbols)
    let objectRow = symbols.Split('\n') |> Array.filter (fun row -> row.Contains((Snapshot.snapshotSource plan).Symbol) && row.Contains(" OBJECT ")) |> Assert.Single
    Assert.Contains("OBJECT  LOCAL  DEFAULT", objectRow)
    let observed = BackEnd.LLVM.EnvironmentLLVM.observe (Path.ChangeExtension(source, ".bc")) |> good
    let actual = observed.ByteGlobals |> List.filter (fun row -> row.Symbol = (Snapshot.snapshotSource plan).Symbol) |> Assert.Single
    Assert.Equal<byte list>((Snapshot.snapshotSource plan).Bytes, actual.Bytes)
    Assert.True actual.Constant
    Assert.Equal((Snapshot.snapshotSource plan).Alignment, actual.Alignment)

[<Theory>]
[<InlineData("missing", "absent from target bitcode")>]
[<InlineData("extent", "extent differs")>]
[<InlineData("writable", "became writable")>]
[<InlineData("nonlocal", "nonlocal linkage")>]
[<InlineData("existing-used", "joint inventory")>]
let ``runtime snapshot retention refuses changed actual immutable declarations`` (defect, reason) =
    let input, plan, directory, llvm, _ = snapshotLowered.Value
    let inventory = BackEnd.LLVM.Codegen.immutableStorage input.Operations
    let symbol = (Snapshot.snapshotSource plan).Symbol
    let changed =
        match defect with
        | "missing" -> llvm.Replace("@" + symbol, "@unowned_source")
        | "extent" -> llvm.Replace("[2 x i8] c\"\\C3\\A9\"", "[3 x i8] c\"\\C3\\A9\\00\"")
        | "writable" -> llvm.Replace("@" + symbol + " = private constant", "@" + symbol + " = private global")
        | "nonlocal" -> llvm.Replace("@" + symbol + " = private constant", "@" + symbol + " = constant")
        | "existing-used" -> llvm + "\n@llvm.used = appending global [1 x ptr] [ptr @" + symbol + "], section \"llvm.metadata\"\n"
        | other -> failwithf "Unknown retention change: %s" other
    Assert.NotEqual<string>(llvm, changed)
    let source = Path.Combine(directory, "retention-" + defect + ".ll")
    let target = Path.ChangeExtension(source, ".o")
    File.WriteAllText(source, changed)
    let result = Composer.Hosting.ManagedTools.withOwner (fun owner ->
        BackEnd.LLVM.Codegen.compileToObjectWithImmutable owner source target "x86_64-unknown-linux-gnu" None [] None inventory)
    match result with
    | Error refusal -> Assert.Contains(reason, refusal)
    | Ok _ -> failwith "Changed immutable declaration acquired source-object retention authority."

[<Theory>]
[<InlineData("bytes", "source global bytes")>]
[<InlineData("allocation", "allocation count")>]
[<InlineData("initialization", "zero index initialization")>]
[<InlineData("guard", "index/count loop guard")>]
[<InlineData("increment", "unit index increment")>]
[<InlineData("write-pointer", "write pointer")>]
[<InlineData("write-count", "write pointer")>]
[<InlineData("copy", "copied byte store")>]
[<InlineData("extra-memory", "zero index initialization")>]
[<InlineData("order", "native write can occur before complete loop exit")>]
let ``runtime snapshot artifact refuses altered actual LLVM memory and bounds`` (defect, reason) =
    let _, plan, directory, original, _ = snapshotLowered.Value
    let regex expression = System.Text.RegularExpressions.Regex(expression)
    let allocation = (regex @"(%\d+) = alloca i8, i64 2, align 1").Match(original).Groups[1].Value
    let cell = (regex @"(%\d+) = alloca i8, i64 1, align 1").Match(original).Groups[1].Value
    Assert.NotEmpty allocation
    Assert.NotEmpty cell
    let changed =
        match defect with
        | "bytes" -> original.Replace(@"\C3\A9", @"\C2\A9")
        | "allocation" -> original.Replace("alloca i8, i64 2, align 1", "alloca i8, i64 3, align 1")
        | "initialization" -> original.Replace("store i8 0, ptr " + cell, "store i8 1, ptr " + cell)
        | "guard" -> (regex "icmp ult i8").Replace(original, "icmp ule i8", 1)
        | "increment" -> (regex @"add i8 (%\d+), 1").Replace(original, "add i8 $1, 2", 1)
        | "write-pointer" -> original.Replace("ptr " + allocation + ", ptr " + allocation, "ptr " + cell + ", ptr " + cell)
        | "write-count" -> original.Replace("i64 0, i64 2, i64 1, i64 2)", "i64 0, i64 2, i64 1, i64 1)")
        | "copy" -> (regex @"store i8 %\d+, (ptr %\d+, align 1)").Replace(original, "store i8 0, $1", 1)
        | "extra-memory" -> original.Replace("store i8 0, ptr " + cell + ", align 1", "store i8 0, ptr " + cell + ", align 1\n  store i8 0, ptr " + cell + ", align 1")
        | "order" ->
            let write = (regex @"(?m)^  %\d+ = call i64 @__clef_sys_write_[^\r\n]+").Match(original)
            Assert.True write.Success
            let call = (regex @"%\d+ =").Replace(write.Value, "%early_write =", 1)
            let without = original.Remove(write.Index, write.Length)
            let initialization = without.IndexOf("store i8 0, ptr " + cell, StringComparison.Ordinal)
            Assert.True(initialization >= 0)
            without.Substring(0, initialization) +
                (regex @"(?m)^  br label %(\d+)").Replace(without.Substring(initialization), call + "\n$0", 1)
        | other -> failwithf "Unknown LLVM snapshot mutation: %s" other
    Assert.NotEqual<string>(original, changed)
    let source = Path.Combine(directory, "changed-" + defect + ".ll")
    let bitcode = Path.ChangeExtension(source, ".bc")
    File.WriteAllText(source, changed)
    run "opt" ["-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; source; "-o"; bitcode] |> ignore
    match Snapshot.verifySnapshotBitcode bitcode plan with
    | Error refusal -> Assert.Contains(reason, refusal)
    | Ok _ -> failwith "Changed actual linker input retained the previous snapshot authority."

let private compile input directory =
    Directory.CreateDirectory directory |> ignore
    let output = Path.Combine(directory, "program")
    let context: BackEndContext =
        { NativeTools = Composer.Hosting.ManagedTools.create(); Timing = Core.Timing.silent(); OutputPath = output; IntermediatesDir = Some directory
          TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64; TargetCpu = None
          PlatformOS = Some "linux"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
          DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = false
          ExternLibraries = Set.empty; NativeLink = NativeLinkOptions.Empty
          EmbeddedTarget = None; XtensaTarget = None; Deploy = false }
    BackEnd.LLVM.Pipeline.backend.Compile input context |> good |> ignore
    let proof = Directory.GetDirectories(directory, "program.proof-*") |> Assert.Single
    output, proof

let private linked = lazy (
    let graph, input = sample.Value
    let directory = Path.Combine(Path.GetTempPath(), "composer-environment-artifact-" + Guid.NewGuid().ToString("N"))
    let output, proof = compile input directory
    graph, input, output, proof)

[<Fact>]
let ``fresh scalar environments execute with current LLVM ELF and Rocq evidence`` () =
    let graph, input, program, evidence = linked.Value
    Assert.Equal("formed\nformed\nformed\nstart\nfirst\nsecond\nalias\nshared\n", run program [])
    let document = J.parse(File.ReadAllText(Path.Combine(evidence, "artifact-receipt.json")))
    let receipt = document
    let objects = (receipt |> J.field "WritableEnvironments" |> J.asArray) |> Seq.toList
    Assert.Equal(input.WritableStorage.Length, objects.Length)
    Assert.Equal(objects.Length, objects |> List.map (fun object -> (object |> J.field "Address" |> J.asInt64)) |> List.distinct |> List.length)
    let lowered = (receipt |> J.field "LoweredEnvironments" |> J.asArray) |> Seq.toList |> Assert.Single
    Assert.True((lowered |> J.field "NoRelease" |> J.asBoolean))
    Assert.Equal(7, (lowered |> J.field "Calls" |> J.asArray |> List.length))
    Assert.True(File.Exists(Path.Combine(evidence, "link-input.bc")))
    Assert.True(File.Exists(Path.Combine(evidence, "MemoryMap.vo")))
    let checkedAnchors = (receipt |> J.field "Claims" |> J.asArray) |> Seq.map (fun item -> (item |> J.field "Anchor" |> J.asText)) |> Set.ofSeq
    let solverOnly = (receipt |> J.field "SolverOnlyAnchors" |> J.asArray) |> Seq.map J.asText |> Set.ofSeq
    for info in graph.Obligations do
        match info.Body with
        | ObligationBody.ProgramInitializationOrder _ | ObligationBody.EnvironmentStorageReservation _ | ObligationBody.ContinuationLayout _ ->
            Assert.Contains(info.Id, checkedAnchors)
            Assert.DoesNotContain(info.Id, solverOnly)
        | _ -> ()

[<Theory>]
[<InlineData("allocation")>]
[<InlineData("scalar")>]
[<InlineData("store-pointer")>]
[<InlineData("call-pointer")>]
[<InlineData("global-escape")>]
[<InlineData("return-escape")>]
let ``actual lowered operand substitutions retract environment proof`` defect =
    let _, input, _, evidence = linked.Value
    let plan = BackEnd.LLVM.EnvironmentArtifacts.prepare input |> Option.defaultWith (fun () -> failwith "No environment plan")
    let objects = BackEnd.LLVM.EnvironmentArtifacts.objects plan
    let expected = BackEnd.LLVM.EnvironmentArtifacts.calls plan |> List.find (fun call -> call.Object = objects.Head.Symbol)
    let directory = Path.Combine(Path.GetTempPath(), "composer-environment-mutation-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let source, changed = Path.Combine(directory, "changed.ll"), Path.Combine(directory, "changed.bc")
        run "llvm-dis" [Path.Combine(evidence, "link-input.bc"); "-o"; source] |> ignore
        let lines = File.ReadAllLines source
        let mutable applied = false
        let lines = lines |> Array.map (fun line ->
            if not applied && defect = "return-escape" && line.Contains(" call ") && line.Contains("ptr @" + objects.Head.Symbol) then
                applied <- true
                let returned = line.TrimStart().Split(' ')[0]
                line + sprintf "\n  %%environment_return = extractvalue { ptr, { ptr, ptr, i64, [1 x i64], [1 x i64] } } %s, 1, 1\n  call void @free(ptr %%environment_return)" returned
            elif not applied && (defect = "allocation" || defect = "scalar") && line.Contains(" call ") && line.Contains("ptr @" + objects.Head.Symbol) then
                applied <- true
                if defect = "allocation" then line.Replace("ptr @" + objects.Head.Symbol, "ptr @" + objects[1].Symbol)
                else line.Replace(sprintf "i%d %d)" expected.Bits expected.Scalar, sprintf "i%d %d)" expected.Bits (expected.Scalar + 1L))
            elif not applied && defect = "store-pointer" && line.TrimStart().StartsWith("store i", StringComparison.Ordinal) then
                applied <- true
                line.Replace("ptr %1", "ptr %0")
            elif not applied && defect = "call-pointer" && line.TrimStart().StartsWith("store i", StringComparison.Ordinal) then
                applied <- true
                line + "\n  call void %1()"
            else line)
        let lines =
            if defect = "global-escape" then
                applied <- true
                Array.append lines [|"@environment_escape = private global ptr @" + objects.Head.Symbol|]
            elif defect = "return-escape" then Array.append lines [|"declare void @free(ptr)"|]
            else lines
        Assert.True applied
        let original = File.ReadAllText source
        File.WriteAllLines(source, lines)
        Assert.NotEqual<string>(original, File.ReadAllText source)
        run "opt" ["-passes=no-op-module"; source; "-o"; changed] |> ignore
        match BackEnd.LLVM.EnvironmentArtifacts.verifyBitcode changed plan with
        | Error reason -> Assert.Contains("Environment", reason)
        | Ok _ -> failwith "A well-typed substituted linker input retained source authority"
    finally Directory.Delete(directory, true)

[<Theory>]
[<InlineData("bool")>]
[<InlineData("changed-seed")>]
let ``additional settled scalar copies keep distinct instances and source constants`` kind =
    let directory = Path.Combine(Path.GetTempPath(), "composer-environment-scalar-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    try
        let source =
            if kind = "bool" then """module ProgramClosures
let make (offset: bool) (unused: bool) =
    Console.writeln "formed"
    fun (value: bool) -> if offset then value else false
let first = make true (Console.writeln "FAIL unused argument"; false)
let second = make false false
let alias = first
let unused = make false false
[<EntryPoint>]
let main _ =
    Console.writeln "start"
    if first true then Console.writeln "first" else Console.writeln "FAIL first"
    if second true then Console.writeln "FAIL second" else Console.writeln "second"
    if alias true then Console.writeln "alias" else Console.writeln "FAIL alias"
    if first false then Console.writeln "FAIL shared" else Console.writeln "shared"
    0
"""
            else
                File.ReadAllText(Path.Combine(Path.GetDirectoryName projectPath, "ProgramClosures.clef"))
                    .Replace("make 3<m>", "make 8<m>")
                    .Replace("first 1<m> = 4<m>", "first 1<m> = 9<m>")
                    .Replace("alias 3<m> = 6<m>", "alias 3<m> = 11<m>")
                    .Replace("first 5<m> = 8<m>", "first 5<m> = 13<m>")
        let project = Path.Combine(directory, "ProgramClosures.fidproj")
        File.WriteAllText(project, File.ReadAllText projectPath)
        File.WriteAllText(Path.Combine(directory, "ProgramClosures.clef"), source)
        let graph, input = witnessed project
        BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore
        let plan = BackEnd.LLVM.EnvironmentArtifacts.prepare input |> Option.get
        if kind = "bool" then
            let slot = (BackEnd.LLVM.EnvironmentArtifacts.layout plan).Slots |> Assert.Single
            Assert.Equal(CaptureSlotKind.Scalar SettledSlot.Bool, slot.Holds)
            Assert.Equal(Some 1, slot.Field.Size)
            Assert.True(BackEnd.LLVM.EnvironmentArtifacts.calls plan |> List.forall (fun call -> call.Bits = 1))
        else
            let _, original, _, evidence = linked.Value
            let previous = BackEnd.LLVM.EnvironmentArtifacts.prepare original |> Option.get
            Assert.Equal<NodeId list>(BackEnd.LLVM.EnvironmentArtifacts.objects previous |> List.map _.Allocation,
                                      BackEnd.LLVM.EnvironmentArtifacts.objects plan |> List.map _.Allocation)
            match BackEnd.LLVM.EnvironmentArtifacts.verifyBitcode (Path.Combine(evidence, "link-input.bc")) plan with
            | Error reason -> Assert.Contains("scalar actual", reason)
            | Ok _ -> failwith "The previous captured scalar retained authority after the source seed changed"
        let program, evidence = compile input directory
        Assert.Equal("formed\nformed\nformed\nstart\nfirst\nsecond\nalias\nshared\n", run program [])
        let receipt = J.parse(File.ReadAllText(Path.Combine(evidence, "artifact-receipt.json")))
        let objects = (receipt |> J.field "WritableEnvironments" |> J.asArray) |> Seq.toList
        Assert.Equal(3, objects.Length)
        Assert.Equal(3, objects |> List.map (fun object -> (object |> J.field "Address" |> J.asInt64)) |> List.distinct |> List.length)
    finally Directory.Delete(directory, true)
