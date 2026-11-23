module Alex.Tests.WitnessArtifactTests

open System
open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Clef.Compiler.PSGSaturation.SemanticGraph.NodeBuilder
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Traversal.ScopeContext
open Core.Types.WitnessArtifacts
open Core.Types.Pipeline
open Alex.Tests.Fixtures
open Alex.Correspondence
module Catalog = Core.WitnessArtifacts
module Zipper = Alex.Traversal.PSGZipper
module Published = Clef.Compiler.Baker.Ingredients.PublishedFactRows

let private definition name body = MLIROp.FuncOp(FuncDef(name, [], [], body @ [MLIROp.FuncOp(Return [])], FuncVisibility.Private))
let private good result = Result.defaultWith failwith result
let private text ops = Alex.Generation.serialize (Ok 64) (Some "catalog") ops |> good

[<Fact>]
let ``deferred portable files and layers remove only their owned prior artifacts`` () =
    let directory = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "portable-layer-" + Guid.NewGuid().ToString("N"))
    System.IO.Directory.CreateDirectory directory |> ignore
    try
        let unrelated = System.IO.Path.Combine(directory,"unrelated.txt")
        System.IO.File.WriteAllText(unrelated,"keep")
        for name in ["output.mlir";"portable.mlir"] do
            let path = System.IO.Path.Combine(directory,name)
            Core.IntermediateSinks.writeOptional path (Some "portable")
            Assert.Equal("portable",System.IO.File.ReadAllText path)
            Core.IntermediateSinks.writeOptional path None
            Assert.False(System.IO.File.Exists path)
        for name in ["07_output.mlir";"10_output.mlir"] do
            let written = Core.IntermediateSinks.startOptional directory name (fun () -> Some "portable") |> Core.IntermediateSinks.await
            Assert.True(written.IsNone)
            Assert.Equal("portable",System.IO.File.ReadAllText(System.IO.Path.Combine(directory,name)))
            let removed = Core.IntermediateSinks.startOptional directory name (fun () -> None) |> Core.IntermediateSinks.await
            Assert.True(removed.IsNone)
            Assert.False(System.IO.File.Exists(System.IO.Path.Combine(directory,name)))
        Assert.Equal("keep",System.IO.File.ReadAllText unrelated)
    finally System.IO.Directory.Delete(directory,true)

[<Fact>]
let ``portable container framing preserves exact text without demanding an unused pointer width`` () =
    let operations =
        [ FuncOp(FuncDef("framed", [Arg 0,TInt(IntWidth 1)], [],
            [SCFOp(If(Arg 0,[FuncOp(Return [])],Some[FuncOp(Return [])],None))],FuncVisibility.Private)) ]
    let expected = "module @framing {\n  func.func @framed(%arg0: i1) -> () {\n    scf.if %arg0 {\n      func.return\n    } else {\n      func.return\n    }\n}\n}"
    Assert.Equal(Result.Ok(Available expected), Alex.Generation.serialize (Result.Error "unused pointer width") (Some "framing") operations)
    Assert.Equal(expected, BackEnd.LLVM.Lowering.renderRealizedModule (Result.Error "unused pointer width") (Some "framing") operations |> good)

[<Fact>]
let ``low level target formatter refuses unresolved MMIO instead of granting source authority`` () =
    match BackEnd.LLVM.Lowering.renderRealizedModule (Ok 64) None [MmioLoad(Fidelity.PSG.NodeId 1,V(1,0),Arg 0,8)] with
    | Result.Error reason -> Assert.Contains("Unresolved MMIO intent requires its current source access account",reason)
    | Result.Ok _ -> failwith "A low-level formatter realized unaccounted source MMIO"
let private refused (part: string) (result: Result<'a, string>) =
    match result with
    | Result.Error message -> Assert.Contains(part, message)
    | Result.Ok _ -> failwith "Expected exact correspondence to be refused"

/// This Boolean/unit catalog component explicitly selects its physical context.
/// It makes no integer offer, runtime claim or program-storage declaration.
let private componentPlatform: PlatformContext =
    { PlatformId = "witness-catalog-component"; Dimensions = Map.ofList ["Pointer", 64; "Register", 64]
      Representations = Map.empty; EndpointReturns = Map.empty; PlatformLibraryPath = None
      PlatformLoading = None; PlatformDescription = None; PlatformArchitecture = None; PlatformOS = None
      PlatformSourcePaths = Set.empty; Predicates = Map.empty; FreestandingStartup = None
      SubstrateKind = None; RuntimeModel = None; AvailableMemorySpaces = []
      DefaultMemorySpace = None; ClockFrequencyMhz = None; NsPerWeightUnit = None ; ProjectMemoryPolicy = None}

/// The source graph as built, before its source projection is prepared.
let private unprepared () =
    let builder = NodeBuilder()
    let first = builder.Create(SemanticKind.Literal(NativeLiteral.Bool true), Types.boolType, dummyRange)
    let sibling = builder.Create(SemanticKind.Literal(NativeLiteral.Bool false), Types.boolType, dummyRange)
    let root = builder.Create(SemanticKind.Sequential [first.Id; sibling.Id], Types.boolType, dummyRange)
    builder.BuildWithPlatform([], componentPlatform), root.Id

/// The prepared source, and a witness context over the revision published from it
/// with the change given applied.
let private fixtureOver (change: Fidelity.PSG.Revision -> Fidelity.PSG.Revision) =
    let raw, root = unprepared ()
    let source = settleDataComponent raw
    let graph = publish source |> change
    let position = Zipper.create graph (psg root) |> require "Missing fixture root" |> Zipper.down 0 |> require "Missing child"
    let accumulator = MLIRAccumulator.empty ()
    accumulator.WitnessScope <- Some (beginWholeGraphWitness graph)
    let rootScope = ref (ScopeContext.root ())
    let visited = ref Set.empty
    let context: WitnessContext =
        { Graph = graph; Zipper = position; Accumulator = accumulator; RootAccumulator = accumulator
          Coeffects = coeffects graph 64; ScopeContext = rootScope; RootScopeContext = rootScope
          GlobalVisited = visited; TraversalVisited = visited }
    source, context

let private fixtureParts () = fixtureOver id

let private fixture () = fixtureParts () |> snd

[<Fact>]
let ``host run labels are stable without becoming witness identity authority`` () =
    let context = fixture ()
    let graph = context.Graph
    let scope = beginWholeGraphWitness graph
    let label = Catalog.witnessRunId scope
    Assert.NotEqual(Guid.Empty, label)
    Assert.Equal(label, Catalog.witnessRunId scope)
    let sameRun = WholeCheckedGraph(witnessRun scope, graph)
    Assert.Equal(label, Catalog.witnessRunId sameRun)
    Assert.True(sameScope scope sameRun)
    let next = beginWholeGraphWitness graph
    Assert.NotEqual(label, Catalog.witnessRunId next)
    Assert.False(sameScope scope next)
    let copiedNodes = graph.Nodes |> Map.toList |> Map.ofList
    let equalValue = WholeCheckedGraph(witnessRun scope, { graph with Nodes = copiedNodes })
    Assert.True(sameScope scope equalValue)
    let focus = context.Zipper.Focus
    let sibling =
        context.Zipper |> Zipper.up |> require "Missing fixture sequence"
        |> Zipper.down 1 |> require "Missing false sibling"
    Assert.NotEqual(focus.Kind, sibling.Focus.Kind)
    let changedFocus = { focus with Kind = sibling.Focus.Kind }
    let changedGraph = { graph with Nodes = graph.Nodes.Add(focus.Id, changedFocus) }
    Assert.Empty(Fidelity.PSG.Integrity.check changedGraph)
    let forged = WholeCheckedGraph(witnessRun scope, changedGraph)
    Assert.Equal(label, Catalog.witnessRunId forged)
    Assert.False(sameScope scope forged)

let private recorded ctx operations =
    EmissionCorrespondence.record ctx operations
    Assert.Empty ctx.Accumulator.Errors
    let scope = ctx.Accumulator.WitnessScope |> require "Missing witness scope"
    let rows = ctx.Accumulator.EmittedDefinitions
    let catalog = Catalog.create scope CheckedProgramStartup rows operations (text operations) [] |> good
    scope, rows, catalog

[<Fact>]
let ``selective region catalog requires exact current contract operations and occurrence`` () =
    let _, ctx = fixtureOver (fun graph ->
        let common : Fidelity.PSG.WitnessRegion =
            { Identity = "common"; Flavor = Fidelity.PSG.WitnessRegionKind.Common
              Root = None; Anchor = None; Path = []; Members = graph.Nodes.Keys |> Set.ofSeq
              OwnerSupport = Fidelity.PSG.SupportKey.WholeOwningAnalysisRegion "fixture-owner"
              Supports = Set.empty
              CallableInterfaceDigest = Fidelity.PSG.CallableInterfaceDigest "fixture-region"
              SemanticRealizationDigest = Fidelity.PSG.SemanticRealizationDigest "fixture-region"
              CanonicalProofSupportDigest = Fidelity.PSG.CanonicalProofSupportDigest "fixture-region"
              ProofSupportCoverage = Fidelity.PSG.ProofSupportCoverage.Unclassified("common", Set.empty)
              Dependencies = Set.empty }
        { graph with Codata = { graph.Codata with WitnessSegmentation = Some { Version = 1; Regions = [common] } } })
    let operations = [definition "body" []]
    let scope, rows, catalog = recorded ctx operations
    let region : Alex.Traversal.SelectiveTraversal.RegionOutput =
        { Region = ctx.Graph.Codata.WitnessSegmentation.Value.Regions.Head
          Operations = operations; Definitions = rows; Emissions = []; Reused = false }
    let current = Catalog.withRegions [region] operations (text operations) [] catalog |> good
    Assert.Single current.Regions |> ignore
    let manifestPath = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "witness-catalog-" + Guid.NewGuid().ToString("N") + ".json")
    try
        Catalog.write manifestPath current
        let document = Core.JsonEncoding.parse (System.IO.File.ReadAllText manifestPath)
        let entry = document |> Core.JsonEncoding.field "regions" |> Core.JsonEncoding.asArray |> Assert.Single
        Assert.Equal("fixture-region", entry |> Core.JsonEncoding.field "callableInterfaceDigest" |> Core.JsonEncoding.asText)
        Assert.Equal("fixture-region", entry |> Core.JsonEncoding.field "semanticRealizationDigest" |> Core.JsonEncoding.asText)
        Assert.Equal("fixture-region", entry |> Core.JsonEncoding.field "canonicalProofSupportDigest" |> Core.JsonEncoding.asText)
    finally
        if System.IO.File.Exists manifestPath then System.IO.File.Delete manifestPath
    let changedContract = { region with Region = { region.Region with SemanticRealizationDigest = Fidelity.PSG.SemanticRealizationDigest "stale" } }
    Catalog.withRegions [changedContract] operations (text operations) [] catalog |> refused "current Baker segmentation"
    let changedContent = { current with Regions = [{ current.Regions.Head with ContentHash = Some "stale" }] }
    Catalog.validate scope operations (text operations) [] changedContent |> refused "region operation content changed"
    let staleScope = beginWholeGraphWitness ctx.Graph
    let staleRows = rows |> List.map (fun row -> { row with Occurrence = { row.Occurrence with Scope = staleScope } })
    Catalog.withRegions [{ region with Definitions = staleRows }] operations (text operations) [] catalog
    |> refused "region definition lacks a current occurrence"

[<Fact>]
let ``actual witness occurrence accompanies explicit module import inventory`` () =
    let ctx = fixture ()
    let external = MLIROp.FuncOp(FuncDecl("foreign", [], [], FuncVisibility.Private, []))
    let op = definition "body" [MLIROp.FuncOp(FuncCall([], "foreign", []))]
    EmissionCorrespondence.record ctx [op]
    let scope = ctx.Accumulator.WitnessScope.Value
    let operations = [external; op]
    let rows = ctx.Accumulator.EmittedDefinitions
    let catalog = Catalog.create scope CheckedProgramStartup rows operations (text operations) [] |> good
    Assert.Equal("foreign", (Assert.Single catalog.Units.Head.Imports).Symbol)
    let row = Assert.Single catalog.Units.Head.Definitions
    Assert.Same(ctx.Zipper.Focus, row.Occurrence.Focus)
    Assert.Equal(ctx.Zipper.Path.Head.Parent, row.Occurrence.Anchor)
    Assert.Equal<Fidelity.PSG.OccurrenceBreadcrumb>(ctx.Zipper.Path, row.Occurrence.Path)

[<Theory>]
[<InlineData(0)>]
[<InlineData(1)>]
[<InlineData(2)>]
let ``missing duplicate or changed definition ownership is refused`` mutation =
    let ctx = fixture ()
    let operations = [definition "body" []]
    let scope, rows, catalog = recorded ctx operations
    let changed =
        match mutation with
        | 0 -> []
        | 1 -> rows @ rows
        | _ -> [{ rows.Head with Operation = definition "different" [] }]
    let catalog = { catalog with Units = [{ catalog.Units.Head with Definitions = changed }] }
    Catalog.validate scope operations (text operations) [] catalog |> refused "definition correspondence"

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``same numeric ids do not authorize stale graph or mixed generation occurrences`` changedGraph =
    let source, ctx = fixtureParts ()
    let operations = [definition "body" []]
    let scope, _, catalog = recorded ctx operations
    // A changed graph is another revision, published from its own source snapshot.
    let graph = if changedGraph then { source with DeclarationRoots = [] } |> publish else ctx.Graph
    let foreignScope = beginWholeGraphWitness graph
    let row = catalog.Units.Head.Definitions.Head
    let foreign = { row with Occurrence = { row.Occurrence with Scope = foreignScope } }
    let changed = { catalog with Units = [{ catalog.Units.Head with Definitions = [foreign] }] }
    Catalog.validate scope operations (text operations) [] changed |> refused "different checked graph snapshot or witness run"

[<Theory>]
[<InlineData(0)>]
[<InlineData(1)>]
[<InlineData(2)>]
let ``shared occurrence rejects truncated path wrong ordinal or copied focus`` mutation =
    let ctx = fixture ()
    let operations = [definition "body" []]
    let scope, _, catalog = recorded ctx operations
    let row = catalog.Units.Head.Definitions.Head
    let occurrence =
        match mutation with
        | 0 -> { row.Occurrence with Path = [] }
        | 1 ->
            { row.Occurrence with Path = [{ row.Occurrence.Path.Head with Ordinal = 1 }] }
        | _ -> { row.Occurrence with Focus = { row.Occurrence.Focus with IsReachable = not row.Occurrence.Focus.IsReachable } }
    let changed = { catalog with Units = [{ catalog.Units.Head with Definitions = [{ row with Occurrence = occurrence }] }] }
    Catalog.validate scope operations (text operations) [] changed |> refused "actual current PSG focus and Huet path"

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``global reference needs actual data owner and exact view type`` useFunction =
    let ctx = fixture ()
    let owner = if useFunction then definition "data" [] else MLIROp.GlobalBytePool("data", [1uy; 0uy], 1, [])
    let read = MLIROp.MemRefOp(MemRefOp.GetGlobal(V(100, 0), "data", TMemRefStatic(1, TInt(IntWidth 8))))
    let operations = [owner; definition "read" [read]]
    EmissionCorrespondence.record ctx operations
    Catalog.create ctx.Accumulator.WitnessScope.Value CheckedProgramStartup ctx.Accumulator.EmittedDefinitions operations (text operations) []
    |> refused "mistyped global reference"

[<Fact>]
let ``identical duplicate typed imports are refused as duplicate inventory`` () =
    let ctx = fixture ()
    let declared = MLIROp.FuncOp(FuncDecl("foreign", [], [], FuncVisibility.Private, []))
    let operations = [declared; declared; definition "body" []]
    EmissionCorrespondence.record ctx operations
    Catalog.create ctx.Accumulator.WitnessScope.Value CheckedProgramStartup ctx.Accumulator.EmittedDefinitions operations (text operations) []
    |> refused "duplicate typed import inventory"

[<Theory>]
[<InlineData(0)>]
[<InlineData(1)>]
[<InlineData(2)>]
[<InlineData(3)>]
let ``catalog rejects duplicate imports with conflicting byval or visibility`` mutation =
    let descriptor = TMemRefStatic(2, TInt(IntWidth 32))
    let actual = { ParamIndex = 0; SizeBytes = 8; AlignBytes = 4 }
    let altered =
        match mutation with
        | 0 -> { actual with SizeBytes = 16 }
        | 1 -> { actual with AlignBytes = 8 }
        | 2 -> { actual with ParamIndex = 1 }
        | _ -> actual
    let first = MLIROp.FuncOp(FuncDecl("foreign_record", [descriptor; descriptor], [], FuncVisibility.Private, [actual]))
    let second =
        MLIROp.FuncOp(FuncDecl("foreign_record", [descriptor; descriptor], [],
            (if mutation = 3 then FuncVisibility.Public else FuncVisibility.Private), [altered]))
    let ctx = fixture ()
    let operations = [first; second; definition "body" []]
    EmissionCorrespondence.record ctx operations
    Catalog.create ctx.Accumulator.WitnessScope.Value CheckedProgramStartup ctx.Accumulator.EmittedDefinitions operations (Available "physical inventory") []
    |> refused "duplicate typed import inventory"

[<Fact>]
let ``one explicit module declaration serves repeated calls without a repair pass`` () =
    let ctx = fixture ()
    let declaration = MLIROp.FuncOp(FuncDecl("foreign", [], [], FuncVisibility.Private, []))
    let call = MLIROp.FuncOp(FuncCall([], "foreign", []))
    let operations = [declaration; definition "body" [call; call]]
    let _, _, catalog = recorded ctx operations
    Assert.Equal("foreign", (Assert.Single catalog.Units.Head.Imports).Symbol)

[<Fact>]
let ``a nested import is rejected rather than hoisted`` () =
    let ctx = fixture ()
    let declaration = MLIROp.FuncOp(FuncDecl("foreign", [], [], FuncVisibility.Private, []))
    let operations = [definition "body" [declaration]]
    EmissionCorrespondence.record ctx operations
    Catalog.create ctx.Accumulator.WitnessScope.Value CheckedProgramStartup ctx.Accumulator.EmittedDefinitions operations (text operations) []
    |> refused "nested external declaration"

[<Fact>]
let ``planned startup cannot disappear from the emitted unit`` () =
    // The startup plan is the one the compiler service settles for a complete program.
    let checkedProgram = checkProgram 64 "module PlannedStartup\n[<EntryPoint>]\nlet main _ = 0\n" "planned-startup.clef"
    let plan = Clef.Compiler.PSGSaturation.SemanticGraph.ProgramInitialization.read checkedProgram |> require "Missing fixture startup"
    let graph = publish checkedProgram
    let scope = beginWholeGraphWitness graph
    let operation = definition plan.Symbol []
    let zipper = Zipper.create graph (psg plan.EntryLambda) |> require "Missing source startup occurrence"
    let occurrence = { Scope = scope; Focus = zipper.Focus
                       Anchor = zipper.Path |> List.tryLast |> Option.map _.Parent |> Option.defaultValue zipper.Focus.Id
                       Path = zipper.Path }
    let row = { Operation = operation; Occurrence = occurrence }
    Catalog.create scope CheckedProgramStartup [row] [operation] (text [operation]) [] |> good |> ignore
    Catalog.create scope CheckedProgramStartup [] [] (text []) [] |> refused "planned startup"

[<Fact>]
let ``backend entry rejects missing catalog changed text and changed content`` () =
    let ctx = fixture ()
    let operations = [definition "body" []]
    let _, _, catalog = recorded ctx operations
    let input: BackEndInput =
        { Operations = operations; PointerBits = Ok 64; ModuleName = Some "catalog"
          Text = text operations; WritableStorage = []; Catalog = Some catalog }
    WitnessedInput.validate input |> good
    WitnessedInput.validate { input with Catalog = None } |> refused "requires a current source"
    WitnessedInput.validate { input with Text = Available "changed portable text" } |> refused "portable text differs"
    let changed = [definition "replacement" []]
    WitnessedInput.validate { input with Operations = changed; Text = text changed } |> refused "definition correspondence"

[<Fact>]
let ``typed constant content preserves decimal text and invalidates stale correspondence`` () =
    // Typed catalog/text control only: this fixture does not claim integer source admission.
    let operations value = [definition "body" [MLIROp.ArithOp(ArithOp.ConstI(Arg 7, value, TInt(IntWidth 64)))]]
    let original = operations 42I
    let portable = text original
    let rendered = match portable with Available value -> value | _ -> failwith "Expected portable constant text"
    let line = rendered.Split('\n') |> Array.filter (fun line -> line.Contains("arith.constant")) |> Assert.Single
    Assert.Equal("%arg7 = arith.constant 42 : i64", line.Trim())
    let _, _, catalog = recorded (fixture ()) original
    let input: BackEndInput =
        { Operations = original; PointerBits = Ok 64; ModuleName = Some "catalog"
          Text = portable; WritableStorage = []; Catalog = Some catalog }
    WitnessedInput.validate input |> good
    let changed = operations 43I
    WitnessedInput.validate { input with Operations = changed; Text = text changed }
    |> refused "definition correspondence"
    let _, _, current = recorded (fixture ()) changed
    let rebound = { input with Operations = changed; Text = text changed; Catalog = Some current }
    WitnessedInput.validate rebound |> good
    Assert.NotEqual(catalog.Units.Head.ContentHash, current.Units.Head.ContentHash)
    WitnessedInput.validate { rebound with Text = portable } |> refused "portable text differs"

[<Theory>]
[<InlineData(32, "2147483648", "-2147483648", false)>]
[<InlineData(32, "4294967292", "-4", false)>]
[<InlineData(32, "4294967295", "-1", false)>]
[<InlineData(32, "-2147483648", "-2147483648", false)>]
[<InlineData(32, "-4", "-4", false)>]
[<InlineData(64, "9223372036854775808", "-9223372036854775808", false)>]
[<InlineData(64, "18446744073709551612", "-4", false)>]
[<InlineData(64, "18446744073709551615", "-1", false)>]
[<InlineData(64, "-9223372036854775808", "-9223372036854775808", false)>]
[<InlineData(64, "-4", "-4", false)>]
[<InlineData(64, "18446744073709551615", "-1", true)>]
let ``target index spelling preserves exact source and native declared bits`` width (decimal: string) expected integer =
    let value = bigint.Parse(decimal, Globalization.CultureInfo.InvariantCulture)
    let ty = if integer then TInt(IntWidth 64) else TIndex
    let result = { SSA = V(0, 0); Type = ty }
    // Every index leaf is nested in a real function frame, including the high-64 controls.
    let operations = [FuncOp(FuncDef("constant", [], [ty],
                                [ArithOp(ConstI(result.SSA, value, ty)); FuncOp(Return [result])], FuncVisibility.Public))]
    let portable = Alex.Dialects.Core.Serialize.moduleToString (Ok width) "constant" operations |> good
    let sourceBefore = operations
    Assert.Contains("arith.constant " + decimal + " : ", portable)
    let target = BackEnd.LLVM.Lowering.renderRealizedModule (Ok width) (Some "constant") operations |> good
    Assert.Equal<MLIROp list>(sourceBefore, operations)
    Assert.Equal(Result.Ok portable, Alex.Dialects.Core.Serialize.moduleToString (Ok width) "constant" operations)
    let directory = System.IO.Path.GetFullPath(System.IO.Path.Combine(__SOURCE_DIRECTORY__, "../../artifacts", "target-index-" + Guid.NewGuid().ToString("N")))
    System.IO.Directory.CreateDirectory directory |> ignore
    let mlir, llvm = System.IO.Path.Combine(directory, "input.mlir"), System.IO.Path.Combine(directory, "output.ll")
    System.IO.File.WriteAllText(mlir, target)
    let triple = if width = 32 then "thumbv8m.main-none-eabi" else "x86_64-unknown-linux-gnu"
    BackEnd.LLVM.Lowering.lowerToLLVM mlir llvm triple (Some width) |> good
    Assert.Contains(sprintf "ret i%d %s" (if integer then 64 else width) expected, System.IO.File.ReadAllText llvm)

[<Theory>]
[<InlineData(32, "4294967296", "declared signed/unsigned range")>]
[<InlineData(32, "-2147483649", "declared signed/unsigned range")>]
[<InlineData(64, "18446744073709551616", "declared signed/unsigned range")>]
[<InlineData(64, "-9223372036854775809", "declared signed/unsigned range")>]
[<InlineData(128, "9223372036854775808", "no physical signed 64-bit index representative")>]
[<InlineData(0, "0", "settled positive pointer width")>]
[<InlineData(-1, "0", "settled positive pointer width")>]
let ``target index spelling refuses range or physical width before tools`` width (decimal: string) reason =
    let operation = ArithOp(ConstI(Arg 7, bigint.Parse(decimal, Globalization.CultureInfo.InvariantCulture), TIndex))
    let result = BackEnd.LLVM.Lowering.renderRealizedModule (Ok width) None [operation]
    result |> refused reason
    result |> refused (sprintf "%%arg7 at width %d" width)

[<Fact>]
let ``target index spelling refuses unsettled width before tools`` () =
    BackEnd.LLVM.Lowering.renderRealizedModule (Result.Error "missing source width") None [ArithOp(ConstI(Arg 7, 0I, TIndex))]
    |> refused "%arg7 at width unsettled: requires a settled positive pointer width: missing source width"

let private indexCatalogInput operations =
    let _, _, catalog = recorded (fixture ()) operations
    { Operations = operations; PointerBits = Ok 64; ModuleName = Some "catalog"
      Text = text operations; WritableStorage = []; Catalog = Some catalog }

[<Fact>]
let ``target index spelling demands matching width only at an index leaf`` () =
    let operations = [definition "body" [ArithOp(ConstI(Arg 7, 42I, TIndex))]]
    let input = indexCatalogInput operations
    for targetWidth in [Some 32; None] do
        BackEnd.LLVM.Lowering.renderTargetModule { unrealizedBackendContext with TargetPointerBits = targetWidth } input operations
        |> refused "%arg7 at width 64: target pointer width"
    BackEnd.LLVM.Lowering.renderTargetModule { unrealizedBackendContext with TargetPointerBits = Some 64 } input operations |> good |> ignore
    let portableOperations = [definition "body" []]
    let portableInput = indexCatalogInput portableOperations
    for targetWidth in [Some 32; None] do
        let rendered = BackEnd.LLVM.Lowering.renderTargetModule { unrealizedBackendContext with TargetPointerBits = targetWidth } portableInput portableOperations |> good
        Assert.Equal(portableInput.Text, Available rendered)

[<Fact>]
let ``target index spelling preserves catalog and validates source before rendering`` () =
    let operations value = [definition "body" [ArithOp(ConstI(Arg 7, value, TIndex))]]
    let input = indexCatalogInput (operations ((1I <<< 64) - 4I))
    let catalog = input.Catalog.Value
    let contentHash = catalog.Units.Head.ContentHash
    let before = input.Text
    let context = { unrealizedBackendContext with TargetPointerBits = Some 64 }
    let target = BackEnd.LLVM.Lowering.renderTargetModule context input input.Operations |> good
    Assert.Contains("arith.constant -4 : index", target)
    Assert.Equal(before, text input.Operations)
    Assert.Equal(contentHash, input.Catalog.Value.Units.Head.ContentHash)
    Assert.Same(catalog, input.Catalog.Value)
    WitnessedInput.validate input |> good
    let changed = operations 43I
    let mismatched = { context with TargetPointerBits = Some 32 }
    BackEnd.LLVM.Lowering.renderTargetModule mismatched { input with Operations = changed; Text = text changed } changed
    |> refused "definition correspondence"
    BackEnd.LLVM.Lowering.renderTargetModule mismatched { input with Text = Available "stale portable text" } input.Operations
    |> refused "portable text differs"

[<Theory>]
[<InlineData("another-contract-version")>]
[<InlineData("absent-node")>]
let ``unpublished physical catalog cannot enter production or trigger serialization`` defect =
    // The compiler service publishes no revision from a graph with no publication.
    let raw, _ = unprepared ()
    tryPublish raw |> refused "Source emission admission"
    // A backend is given a catalog over a revision that no publication produced.
    let _, ctx =
        fixtureOver (fun revision ->
            if defect = "absent-node" then
                // Remove the distinct demanded sibling, keeping the recorded
                // focus and its source-authored root/path available. The backend
                // must diagnose the missing body before invoking serialization.
                let absent =
                    revision.Nodes |> Map.toList |> List.choose (fun (id, node) ->
                        match node.Kind with
                        | Fidelity.PSG.SemanticKind.Literal(Fidelity.PSG.NativeLiteral.Bool false) -> Some id
                        | _ -> None)
                    |> Assert.Single
                { revision with Nodes = revision.Nodes.Remove absent }
            else { revision with Header = { revision.Header with Schema = revision.Header.Schema + 1 } })
    let operations = [definition "body" []]
    let _, _, catalog = recorded ctx operations
    // Serializing this unimplemented aggregate ABI would throw. The backend entry
    // must refuse the revision before serialization starts.
    let unsupported = MLIROp.FuncOp(FuncDecl("foreign", [], [], FuncVisibility.Private,
                                           [{ ParamIndex = 0; SizeBytes = 8; AlignBytes = 8 }]))
    let input: BackEndInput =
        { Operations = [unsupported]; PointerBits = Ok 64; ModuleName = Some "catalog"
          Text = text operations; WritableStorage = []; Catalog = Some catalog }
    let mutable called = false
    let implementation (_: BackEndInput) (_: BackEndContext) : Result<BackEndArtifact, string> = called <- true; Ok (IntermediateOnly "sentinel")
    let expected = if defect = "absent-node" then "is named and is not held by the revision" else "The revision conforms to contract version"
    let outcome = WitnessedInput.compile implementation input unrealizedBackendContext
    outcome |> refused "The revision is not well formed."
    outcome |> refused expected
    Assert.False called

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``erasing boundary tags cannot authorize a stale or unpublished source catalog`` invalidate =
    let source = """module BackendAdmission
type Signedness = Signed | Unsigned
type TypeRef = Integer of Signedness * int | Void
type PassBy = Value | Reference
type CallConv = | CDecl
type Transfer = | Borrowed
type ParameterInfo = { Name: string; Type: TypeRef; PassBy: PassBy }
type FunctionDescriptor = { CName: string; Parameters: ParameterInfo array; ReturnType: TypeRef; CallingConvention: CallConv; OwnershipTransfer: Transfer }
type ResultRole = | ReturnValue
type ResultBound = Constant of int | Argument of int
type ExternalExecutionHypothesis = { Identity: string; Version: string; Source: string }
type ResultRangeDescriptor = { Binding: string; Role: ResultRole; Lower: ResultBound; Upper: ResultBound; Hypothesis: ExternalExecutionHypothesis }
[<FidelityExtern("c", "observe")>]
let observe (value: int) : int = NativeDefault.zeroed ()
let observeDescriptor: Expr<FunctionDescriptor> = <@ {
    CName = "observe"
    Parameters = [| { Name="value"; Type=Integer(Signed,32); PassBy=Value } |]
    ReturnType=Integer(Signed,32); CallingConvention=CDecl; OwnershipTransfer=Borrowed } @>
// Explicit test-stated external behavior; these bounds are not inferred from the ABI.
let resultContract: Expr<ResultRangeDescriptor> = <@ { Binding = "BackendAdmission.observe"; Role = ReturnValue; Lower = Constant (-2147483648); Upper = Constant 2147483647; Hypothesis = { Identity = "BackendAdmission.observe.fixture-result"; Version = "1"; Source = "fixture:WitnessArtifactTests" } } @>
[<EntryPoint>]
let main _ = observe (-11)
"""
    let original = checkScalarProgram source "backend-admission.clef"
    let publication = Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.tryBoundary original |> good
    let declaration = Assert.Single publication.Imports.Values |> Published.mapBoundaryImport
    let operation = MLIROp.FuncOp(BoundaryFuncDecl(declaration, BoundaryAbi.parameters declaration |> good, BoundaryAbi.results declaration |> good))
    let revision = publish original
    let scope = beginWholeGraphWitness revision
    // The source declares obligations, so a catalog enters a backend with their proof.
    let originalCatalog = Catalog.createWithProof (proofEnvelope scope) scope
                              TargetModuleActivation [] [operation] (text [operation]) [] |> good
    let input: BackEndInput =
        { Operations = [operation]; PointerBits = Ok 64; ModuleName = Some "catalog"
          Text = text [operation]; WritableStorage = []; Catalog = Some originalCatalog }
    WitnessedInput.validate input |> good
    let changed =
        if invalidate then Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.invalidate original
        else { original with DeclarationRoots = [] }
    let erased = MLIROp.FuncOp(FuncDecl(declaration.Symbol, BoundaryAbi.parameters declaration |> good,
                                       BoundaryAbi.results declaration |> good, FuncVisibility.Private, []))
    Assert.Equal(input.Text, text [erased])
    // The compiler service publishes no revision once source authority is lost.
    tryPublish changed |> refused "Source emission admission"
    // A backend is given the erased declaration under the catalog of the published
    // revision. The text is the same, and the declaration the revision publishes is
    // no longer the one the catalog holds.
    let mutable called = false
    let implementation (_: BackEndInput) (_: BackEndContext) : Result<BackEndArtifact, string> = called <- true; Ok (IntermediateOnly "sentinel")
    WitnessedInput.compile implementation { input with Operations = [erased] } unrealizedBackendContext
    |> refused "missing, changed or duplicate typed import inventory"
    Assert.False called
    // No catalog can be formed over the published revision with the erased declaration.
    Catalog.createWithProof (proofEnvelope scope) scope TargetModuleActivation [] [erased] input.Text []
    |> refused "boundary declaration differs from its source-published ABI"
    WitnessedInput.validate input |> good
