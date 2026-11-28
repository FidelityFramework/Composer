module Alex.Tests.RequirementTests

open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Clef.Compiler.PSGSaturation.SemanticGraph.NodeBuilder
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Traversal.ScopeContext
open Alex.Tests.Fixtures
module Zipper = Alex.Traversal.PSGZipper

// The component's physical target is explicit. Its bool/unit participants need
// no source integer representation offer or runtime/storage declaration.
let private platform : PlatformContext =
    { PlatformId = "requirement-component"; Dimensions = Map.ofList ["Pointer", 64; "Register", 64]
      Representations = Map.empty; EndpointReturns = Map.empty
      PlatformLibraryPath = None; PlatformLoading = None; PlatformDescription = None; PlatformArchitecture = None; PlatformOS = None
      PlatformSourcePaths = Set.empty; Predicates = Map.empty; FreestandingStartup = None
      SubstrateKind = None; RuntimeModel = None; AvailableMemorySpaces = []; DefaultMemorySpace = None
      ClockFrequencyMhz = None; NsPerWeightUnit = None ; ProjectMemoryPolicy = None}

let fixture () =
    let builder = NodeBuilder()
    let condition = builder.Create(SemanticKind.PatternBinding "condition", Types.boolType, dummyRange)
    let body = builder.Create(SemanticKind.Literal NativeLiteral.Unit, Types.unitType, dummyRange)
    let required = builder.Create(SemanticKind.Require(condition.Id, "Pattern match failed"), Types.unitType, dummyRange)
    let frontier = builder.Create(SemanticKind.Sequential [required.Id; body.Id], Types.unitType, dummyRange)
    let root = builder.Create(SemanticKind.Sequential [frontier.Id], Types.unitType, dummyRange)
    let raw = builder.BuildWithPlatform([], platform)
    let row =
        { Sources = [required.Id; condition.Id; body.Id]; Target = frontier.Id
          Class = EdgeClass.Provenance; Role = EdgeRole.MatchRequirement; Ordinal = 1 }
    ({ raw with Edges = row :: raw.Edges } |> settleDataComponent), root.Id, frontier.Id, required.Id, condition.Id

let private context graph root frontier site condition conditionType =
    let position = Zipper.create graph root |> require "Missing root" |> atChild frontier |> atChild site
    let accumulator = MLIRAccumulator.empty ()
    MLIRAccumulator.bindNode condition (Arg 0) conditionType accumulator
    let scope = ref (ScopeContext.root ())
    let visited = ref Set.empty
    { Coeffects = coeffects graph 64; Accumulator = accumulator; RootAccumulator = accumulator
      ScopeContext = scope; RootScopeContext = scope; Graph = graph; Zipper = position
      GlobalVisited = visited; TraversalVisited = visited }

[<Fact>]
let ``ordered source requirement retains its diagnostic through backend realization and stock lowering`` () =
    let source, root, frontier, site, condition = fixture ()
    let ctx = context (publish source) (psg root) (psg frontier) (psg site) (psg condition) (TInt(IntWidth 1))
    let output = Alex.Witnesses.RequirementWitness.nanopass.Witness ctx ctx.Zipper.Focus
    match output.Result with TRValue _ -> () | other -> failwithf "Requirement lost its unit result: %A" other
    let check = output.InlineOps |> List.choose (function MLIROp.Assert(condition, diagnostic) -> Some(condition, diagnostic) | _ -> None) |> Assert.Single
    Assert.Equal((Arg 0, "Pattern match failed"), check)
    Assert.Empty output.TopLevelOps
    let declaration =
        MLIROp.FuncOp(FuncOp.FuncDef("requirement", [Arg 0, TInt(IntWidth 1)], [],
            output.InlineOps @ [MLIROp.FuncOp(FuncOp.Return [])], FuncVisibility.Private))
    let text = Alex.Dialects.Core.Serialize.moduleToString (Ok 64) "requirement_component" [declaration] |> Result.defaultWith failwith
    let verified = Alex.Tests.Fixtures.mlirOpt ["--verify-each"] text
    Assert.Contains("cf.assert %arg0", verified)
    let triple = "x86_64-unknown-linux-gnu"
    let backendContext: Core.Types.Pipeline.BackEndContext =
        { NativeTools = Composer.Hosting.ManagedTools.create(); Timing = Core.Timing.silent(); OutputPath = "unused"; IntermediatesDir = None; TargetTripleOverride = Some triple
          SolverObserver = Core.Observation.emptyObserver ()
          TargetPointerBits = Some 64; TargetCpu = None; PlatformOS = Some "linux"
          RuntimeModel = Some RuntimeModel.Libc; DeploymentMode = Core.Types.Dialects.Console
          EmitIntermediateOnly = false; ExternLibraries = Set.empty
          NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
          EmbeddedTarget = None; XtensaTarget = None; Deploy = false }
    let witnessed: Core.Types.Pipeline.BackEndInput =
        { Operations = [declaration]; PointerBits = Ok 64; ModuleName = Some "requirement_component"; Text = Available text; WritableStorage = []; Catalog = None }
    let realized =
        BackEnd.LLVM.RequirementRealization.realize
            (BackEnd.LLVM.RequirementRealization.selectRuntime backendContext triple) witnessed
        |> Result.defaultWith failwith
    let lowered =
        Alex.Tests.Fixtures.mlirOpt
            ["--verify-each"; "--pass-pipeline=builtin.module(convert-cf-to-llvm,convert-arith-to-llvm,convert-func-to-llvm,reconcile-unrealized-casts)"] (BackEnd.LLVM.Lowering.renderRealizedModule realized.PointerBits realized.ModuleName realized.Operations |> Result.defaultWith failwith)
    Assert.Contains("llvm.unreachable", lowered)
    Assert.Contains("Pattern match failed", lowered)
