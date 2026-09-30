module Alex.Tests.EnvironmentArtifactTests

open System
open System.IO
open System.Diagnostics
open System.Text.Json
open Xunit
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline

let private good = function Ok value -> value | Error reason -> failwith reason

let private projectPath = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../samples/console/FidelityHelloWorld/04a_ProgramClosures/ProgramClosures.fidproj"))

let private witnessed project =
    let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject project |> good
    let native = checkedProject.CheckResult.Graph
    let revision = Fixtures.publishWith native.Platform.Value native
    let source = Core.ProofDispatch.dischargeSource revision None |> good
    let original, _ = Fixtures.witness revision Core.Types.Dialects.CPU None Set.empty (Some source) |> good
    let catalog = original.Catalog.Value
    let proof = catalog.Proof.Value
    let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
    revision, { original with Catalog = Some { catalog with Proof = Some { proof with Mlir = Some mlir } } }

let private sample = lazy (witnessed projectPath)

[<Fact>]
let ``scalar program environments have production artifact correspondence`` () =
    let graph, input = sample.Value
    match BackEnd.LLVM.ArtifactProof.prepare input with
    | Ok _ -> ()
    | Error reason ->
        failwithf "%s\nLayouts: %A\nInstances: %A\nReservations: %A" reason graph.Codata.EnvironmentLayouts graph.Emission.Callable.ProgramInstances
            (graph.Edges |> List.choose (fun edge -> match edge.Role with EdgeRole.EnvironmentReservation rows -> Some(edge.Target, rows) | _ -> None))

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
    let catalog = Core.WitnessArtifacts.createWithProof catalog.Proof.Value catalog.Scope catalog.Activation definitions operations text input.WritableStorage |> good
    { input with Operations = operations; Text = text; Catalog = Some catalog }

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

let private compile input directory =
    Directory.CreateDirectory directory |> ignore
    let output = Path.Combine(directory, "program")
    let context: BackEndContext =
        { Timing = Core.Timing.silent(); OutputPath = output; IntermediatesDir = Some directory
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
    use document = JsonDocument.Parse(File.ReadAllText(Path.Combine(evidence, "artifact-receipt.json")))
    let receipt = document.RootElement
    let objects = receipt.GetProperty("WritableEnvironments").EnumerateArray() |> Seq.toList
    Assert.Equal(input.WritableStorage.Length, objects.Length)
    Assert.Equal(objects.Length, objects |> List.map (fun object -> object.GetProperty("Address").GetInt64()) |> List.distinct |> List.length)
    let lowered = receipt.GetProperty("LoweredEnvironments").EnumerateArray() |> Seq.toList |> Assert.Single
    Assert.True(lowered.GetProperty("NoRelease").GetBoolean())
    Assert.Equal(7, lowered.GetProperty("Calls").GetArrayLength())
    Assert.True(File.Exists(Path.Combine(evidence, "link-input.bc")))
    Assert.True(File.Exists(Path.Combine(evidence, "MemoryMap.vo")))
    let checkedAnchors = receipt.GetProperty("Claims").EnumerateArray() |> Seq.map (fun item -> item.GetProperty("Anchor").GetString()) |> Set.ofSeq
    let solverOnly = receipt.GetProperty("SolverOnlyAnchors").EnumerateArray() |> Seq.map _.GetString() |> Set.ofSeq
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
        use receipt = JsonDocument.Parse(File.ReadAllText(Path.Combine(evidence, "artifact-receipt.json")))
        let objects = receipt.RootElement.GetProperty("WritableEnvironments").EnumerateArray() |> Seq.toList
        Assert.Equal(3, objects.Length)
        Assert.Equal(3, objects |> List.map (fun object -> object.GetProperty("Address").GetInt64()) |> List.distinct |> List.length)
    finally Directory.Delete(directory, true)
