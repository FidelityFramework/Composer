module Alex.Tests.ProgramValuePatternTests

open Xunit
open Clef.Compiler.NativeService
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.Patterns.MemRefPatterns
open Alex.Tests.Fixtures
module Startup = Clef.Compiler.PSGSaturation.SemanticGraph.ProgramInitialization
module Zipper = Alex.Traversal.PSGZipper

/// A component observes exact source-authored paths, including every declared
/// alternative of a shared identity. Observation never writes these accounts.
let private positions (graph: Fidelity.PSG.Revision) identity =
    let paths = graph.SourceReadings.Contexts.TryFind identity |> require "Missing published program occurrence contexts"
    Assert.NotEmpty paths
    paths |> List.map (fun path ->
        Zipper.createAt graph identity path |> require "Published program occurrence account was refused")

let private references (graph: Fidelity.PSG.Revision) binding =
    let uses = graph.SourceReadings.BindingUses |> Map.toList |> List.filter (fun (_, account) -> account.Binding = binding)
    Assert.NotEmpty uses
    uses |> List.collect (fun (identity, _) -> positions graph identity)

let private fixture () =
    let file = System.IO.Path.GetFullPath "program-value-pattern.clef"
    let integer: NumericRepresentation =
        { Name = "signed64"; Capability = "native"; Family = "int"; Bits = 64
          MinMagnitude = "-9223372036854775808"; MaxMagnitude = "9223372036854775807"; Boundary = "wrap" }
    let context: PlatformContext = {
        PlatformId = "program-value-pattern"; Dimensions = Map.ofList ["Pointer", 64; "Register", 64]
        Representations = Map.ofList [integer.Name, integer]; EndpointReturns = Map.empty; PlatformLibraryPath = None
        PlatformLoading = None; PlatformDescription = Some "ProgramValuePattern.description"; PlatformArchitecture = None; PlatformOS = None
        PlatformSourcePaths = Set.singleton file; Predicates = Map.empty; FreestandingStartup = None
        SubstrateKind = None; RuntimeModel = None; AvailableMemorySpaces = []
        DefaultMemorySpace = None; ClockFrequencyMhz = None; NsPerWeightUnit = None ; ProjectMemoryPolicy = None}
    let source = """module ProgramValuePattern
 type WidthDeclaration = { Name: string; Bits: int }
 type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }
 type TargetCore = { Widths: WidthDeclaration array; Representations: Representation array }
 type MemorySpace = { Name: string; Kind: string; Capacity: int; Alignment: int; Granularity: int; Growth: string; Access: string; Base: int option }
 type ProgramLifetimeSpaces = { Immutable: string; Mutable: string option }
 type PlatformDescription = { Id: string; Core: TargetCore option; Spaces: MemorySpace array; ProgramLifetime: ProgramLifetimeSpaces option }
 let image = { Name = "image"; Kind = "rodata"; Capacity = 1024; Alignment = 16; Granularity = 16; Growth = "fixed"; Access = "r"; Base = None }
 let state = { Name = "state"; Kind = "data"; Capacity = 1024; Alignment = 16; Granularity = 16; Growth = "fixed"; Access = "rw"; Base = None }
 let core = { Widths = [| { Name = "Pointer"; Bits = 64 }; { Name = "Register"; Bits = 64 } |]; Representations = [| { Name = "signed64"; Capability = "native"; Family = "int"; Bits = 64; MinMagnitude = "-9223372036854775808"; MaxMagnitude = "9223372036854775807"; Boundary = "wrap" } |] }
 let description = { Id = "program-value-pattern"; Core = Some core; Spaces = [| image; state |]; ProgramLifetime = Some { Immutable = "image"; Mutable = Some "state" } }
 let mutable flag = true
 [<EntryPoint>]
 let main _ = if flag then 0 else 1
"""
    let input = match parseStringWithDefaults source file with ParseSuccess input -> input | ParseError errors -> failwithf "Fixture parse failed: %A" errors
    let result = checkParsedInputsWithPlatform [input] (Some context)
    let errors = result.Diagnostics |> List.filter (fun diagnostic -> Diagnostic.effectiveSeverity diagnostic = NativeDiagnosticSeverity.Error)
    Assert.Empty errors
    let plan = Startup.read result.Graph |> require "Fixture startup was not settled"
    let binding = plan.ValueBindings |> Seq.filter (fun id ->
        match result.Graph.Nodes[id].Kind with SemanticKind.Binding("flag", true, _, _) -> true | _ -> false) |> Assert.Single
    Assert.True((Startup.tryValueAuthority result.Graph binding).IsSome)
    result.Graph, binding

/// The text with which the compiler service refuses a graph whose program values
/// lost the relation that settles their storage.
let private inventoryRefusal = "Writable program inventory does not retain its current source authority."

/// The text with which publication refuses a graph that was changed after its settlement.
let private changedAdmission =
    "Source emission admission: The current graph differs from its source witness projection input"

/// The revision after the given change to the startup relation of its program values.
/// The compiler service settles the slot authorities and the writable inventory from
/// that relation, so the revision holds neither.
let private withoutValueAuthority
        (change: Fidelity.PSG.Hyperedge -> Fidelity.PSG.Hyperedge option)
        (revision: Fidelity.PSG.Revision) : Fidelity.PSG.Revision =
    let storage = revision.Emission.Storage
    { revision with
        Edges =
            revision.Edges |> List.choose (fun edge ->
                if edge.Role = Fidelity.PSG.EdgeRole.ProgramValue then change edge else Some edge)
        Emission =
            { revision.Emission with
                Storage = { storage with SlotAuthorities = Set.empty; ProgramStorage = Fidelity.PSG.Empty.programStorage } } }

[<Fact>]
let ``program slot initialization consumes the declared writable authority`` () =
    let source, binding = fixture ()
    let graph, binding = publish source, psg binding
    for focus in positions graph binding do
        let accumulator = MLIRAccumulator.empty ()
        let ty = TInt(IntWidth 1)
        let ops =
            match matchAt (pGlobalSlotInit binding "program_slot" (Arg 0) ty) focus 64 accumulator with
            | Result.Ok ((ops, TRValue _), _) -> ops
            | result -> failwithf "Program slot initialization failed: %A" result
        let globals = MLIRAccumulator.drainPendingStaticGlobals accumulator
        Assert.Single globals |> ignore
        let zero = V(-2, 0)
        let resultType = TInt(IntWidth 32)
        let body = ops @ [MLIROp.ArithOp(ArithOp.ConstI(zero, 0I, resultType)); MLIROp.FuncOp(FuncOp.Return([{ SSA = zero; Type = resultType }]))]
        let functionOp = MLIROp.FuncOp(FuncOp.FuncDef("initialize_program_slot", [Arg 0, ty], [resultType], body, FuncVisibility.Public))
        let source = Alex.Dialects.Core.Serialize.moduleToString (Ok 64) "program_slot_component" (globals @ [functionOp]) |> Result.defaultWith failwith
        let verified = Alex.Tests.Fixtures.mlirOpt ["--verify-each"] source
        Assert.Contains("memref.global", verified)
        Assert.Contains("memref.store", verified)

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``missing or mismatched authority preserves slot intent and emits no storage`` malformed =
    let source, binding = fixture ()
    let edges = source.Edges |> List.choose (fun edge ->
        if edge.Role <> EdgeRole.ProgramValue then Some edge
        elif malformed then Some { edge with Sources = edge.Sources |> List.rev }
        else None)
    let graph = { source with Edges = edges }
    Assert.True(Startup.isSlotBinding graph binding)
    // The compiler service publishes no revision from the changed graph.
    Assert.Contains(changedAdmission, publicationRefusal graph)
    graph |> refusePublication inventoryRefusal |> ignore
    // Alex is given the published revision with the same change to the relation.
    let binding = psg binding
    let graph =
        publish source
        |> withoutValueAuthority (fun edge -> if malformed then Some { edge with Sources = List.rev edge.Sources } else None)
    for focus in positions graph binding do
        let accumulator = MLIRAccumulator.empty ()
        match matchAt (pGlobalSlotInit binding "program_slot" (Arg 0) (TInt(IntWidth 1))) focus 64 accumulator with
        | Result.Error message ->
            Assert.Contains(sprintf "Program value %d lacks its settled startup and writable-space authority" (psgValue binding), message)
        | result -> failwithf "Expected a missing authority boundary: %A" result
        Assert.Empty(MLIRAccumulator.drainPendingStaticGlobals accumulator)
        Assert.Empty accumulator.AllOps
        Assert.Empty accumulator.NodeAssoc

let private programCallables () =
    let file = System.IO.Path.GetFullPath "program-callable-pattern.clef"
    let integer: NumericRepresentation =
        { Name = "signed64"; Capability = "native"; Family = "int"; Bits = 64
          MinMagnitude = "-9223372036854775808"; MaxMagnitude = "9223372036854775807"; Boundary = "wrap" }
    let octet: NumericRepresentation =
        { Name = "uint8"; Capability = "native"; Family = "uint"; Bits = 8
          MinMagnitude = "0"; MaxMagnitude = "255"; Boundary = "wrap" }
    let platform: PlatformContext =
        { PlatformId = "program-callable-pattern"; Dimensions = Map.ofList ["Pointer", 64; "Register", 64]
          Representations = Map.ofList [integer.Name, integer; octet.Name, octet]; EndpointReturns = Map.empty
          PlatformLibraryPath = None; PlatformLoading = None; PlatformDescription = Some "ProgramCallablePattern.description"
          PlatformArchitecture = None; PlatformOS = None; PlatformSourcePaths = Set.singleton file
          Predicates = Map.empty; FreestandingStartup = None; SubstrateKind = None; RuntimeModel = None
          AvailableMemorySpaces = []; DefaultMemorySpace = None; ClockFrequencyMhz = None; NsPerWeightUnit = None; ProjectMemoryPolicy = None }
    let source = """module ProgramCallablePattern
type WidthDeclaration = { Name: string; Bits: int }
type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }
type TargetCore = { Widths: WidthDeclaration array; Representations: Representation array }
type MemorySpace = { Name: string; Kind: string; Capacity: int; Alignment: int; Granularity: int; Growth: string; Access: string; Base: int option }
type ProgramLifetimeSpaces = { Immutable: string; Mutable: string option }
type PlatformDescription = { Id: string; Core: TargetCore option; Spaces: MemorySpace array; ProgramLifetime: ProgramLifetimeSpaces option }
let image = { Name = "image"; Kind = "rodata"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = "fixed"; Access = "r"; Base = None }
let state = { Name = "state"; Kind = "data"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = "fixed"; Access = "rw"; Base = None }
let core = { Widths = [| { Name = "Pointer"; Bits = 64 }; { Name = "Register"; Bits = 64 } |]; Representations = [| { Name = "signed64"; Capability = "native"; Family = "int"; Bits = 64; MinMagnitude = "-9223372036854775808"; MaxMagnitude = "9223372036854775807"; Boundary = "wrap" }; { Name = "uint8"; Capability = "native"; Family = "uint"; Bits = 8; MinMagnitude = "0"; MaxMagnitude = "255"; Boundary = "wrap" } |] }
let description = { Id = "program-callable-pattern"; Core = Some core; Spaces = [| image; state |]; ProgramLifetime = Some { Immutable = "image"; Mutable = Some "state" } }
[<Measure>] type m
let make (offset: int<m>) = fun (value: int<m>) -> value + offset
let first = make 3<m>
let second = make 4<m>
let alias = first
[<EntryPoint>]
let main _ =
    ignore (first 1<m>)
    ignore (second 2<m>)
    ignore (alias 3<m>)
    0
"""
    let input = match parseStringWithDefaults source file with ParseSuccess input -> input | ParseError errors -> failwithf "%A" errors
    let result = checkParsedInputsWithPlatform [input] (Some platform)
    Assert.Empty(result.Diagnostics |> List.filter (fun diagnostic -> Diagnostic.effectiveSeverity diagnostic = NativeDiagnosticSeverity.Error))
    result.Graph

let private callableContext graph position accumulator =
    let scope = ref (Alex.Traversal.ScopeContext.ScopeContext.root ())
    let visited = ref Set.empty
    { Coeffects = coeffects graph 64; Accumulator = accumulator; RootAccumulator = accumulator
      ScopeContext = scope; RootScopeContext = scope; Graph = graph
      Zipper = position
      GlobalVisited = visited; TraversalVisited = visited }

[<Fact>]
let ``program callable references retain distinct measured instances through passive witnesses`` () =
    let graph = programCallables ()
    let source name = graph.Nodes.Values |> Seq.filter (fun node ->
        node.IsReachable && match node.Kind with SemanticKind.Binding(actual, false, _, _) -> actual = name | _ -> false) |> Assert.Single
    let instances = ["first"; "second"; "alias"] |> List.map (fun name ->
        let binding = source name
        let instance = Clef.Compiler.Nanopass.ClosureEnvironmentSettlement.programInstance graph binding.Id |> require "Missing settled program instance"
        binding, instance)
    Assert.Equal((snd instances[0]).Carrier.Implementation, (snd instances[1]).Carrier.Implementation)
    Assert.NotEqual((snd instances[0]).Allocation, (snd instances[1]).Allocation)
    Assert.Equal((snd instances[0]).Allocation, (snd instances[2]).Allocation)
    // Published once: every reference is witnessed in this revision.
    let revision = publish graph
    for binding, instance in instances do
        for reference in references revision (psg binding.Id) do
            let accumulator = MLIRAccumulator.empty ()
            let ctx = callableContext revision reference accumulator
            let output = Alex.Witnesses.VarRefWitness.nanopass.Witness ctx ctx.Zipper.Focus
            let callable =
                match output.Result with TRCallable value -> value | other -> failwithf "Expected program callable: %A; %A" other output.InlineOps
            Assert.Equal(reference.Focus.Id, (Alex.Traversal.CallableOperands.carrier callable).Occurrence)
            match output.InlineOps with
            | [MLIROp.MemRefOp(MemRefOp.GetGlobal(_, name, _)); MLIROp.FuncOp _] ->
                Assert.Equal(Alex.Patterns.MemoryPatterns.staticValueName (psg instance.Allocation.Value), name)
            | operations -> failwithf "Expected descriptor access and function value: %A" operations
            Assert.Empty output.TopLevelOps
            Assert.Empty(MLIRAccumulator.drainPendingStaticGlobals accumulator)
            Assert.Empty ctx.TraversalVisited.Value

[<Theory>]
[<InlineData("startup")>]
[<InlineData("destination")>]
[<InlineData("foreign-occurrence")>]
[<InlineData("foreign-graph")>]
let ``program callable witness retracts with its exact source authority`` defect =
    let original = programCallables ()
    let binding = original.Nodes.Values |> Seq.filter (fun node ->
        node.IsReachable && match node.Kind with SemanticKind.Binding("first", false, _, _) -> true | _ -> false) |> Assert.Single
    let graph =
        match defect with
        | "startup" -> { original with Edges = original.Edges |> List.filter (fun edge -> edge.Role <> EdgeRole.ProgramValue) }
        | "destination" -> { original with Edges = original.Edges |> List.filter (fun edge -> edge.Role <> EdgeRole.EnvironmentResultCall) }
        | _ -> original
    let retracted = defect = "startup" || defect = "destination"
    let published = publish original
    let revision =
        if retracted then
            // The compiler service publishes no revision from the changed graph.
            Assert.Contains(changedAdmission, publicationRefusal graph)
            graph |> refusePublication inventoryRefusal |> ignore
            // Alex is given the published revision with the same relation withdrawn. The
            // compiler service settles the program instances and the writable inventory
            // from that relation, and the slot authorities from the startup relation.
            let withdrawn = if defect = "startup" then Fidelity.PSG.EdgeRole.ProgramValue else Fidelity.PSG.EdgeRole.EnvironmentResultCall
            let callable, storage = published.Emission.Callable, published.Emission.Storage
            { published with
                Edges = published.Edges |> List.filter (fun edge -> edge.Role <> withdrawn)
                Emission =
                    { published.Emission with
                        Callable = { callable with ProgramInstances = Map.empty }
                        Storage =
                            { storage with
                                SlotAuthorities = (if defect = "startup" then Set.empty else storage.SlotAuthorities)
                                ProgramStorage = Fidelity.PSG.Empty.programStorage } } }
        // A foreign occurrence and a foreign graph are read against the published revision.
        else published
    let foreignRevision =
        if defect = "foreign-graph" then
            // Both source graphs are independently admitted. This reaches the
            // graph-occurrence guard without first invalidating proof support.
            let other = programCallables () |> publish
            Assert.NotSame(revision, other)
            Some other
        else None
    for reference in references revision (psg binding.Id) do
        let accumulator = MLIRAccumulator.empty ()
        let current = callableContext revision reference accumulator
        let ctx = match foreignRevision with Some other -> {current with Graph = other} | None -> current
        let observed = if defect = "foreign-occurrence" then positions revision (psg binding.Id) else [ctx.Zipper]
        for position in observed do
            match matchAt (Alex.Patterns.CallablePatterns.pProgramCallableReference ctx (psg binding.Id)) position 64 accumulator with
            | Result.Error reason ->
                if retracted then
                    Assert.Contains("Program callable lacks its source-published initialized instance and static storage authority.", reason)
                elif defect = "foreign-graph" then
                    Assert.Contains("Program callable evidence must belong to the current graph occurrence.", reason)
            | result -> failwithf "Expected stale or foreign source authority rejection: %A" result
            Assert.Empty accumulator.AllOps
            Assert.Empty(MLIRAccumulator.drainPendingStaticGlobals accumulator)
            Assert.Empty accumulator.NodeAssoc
            Assert.Empty accumulator.CallableAssoc

[<Fact>]
let ``writable declaration correspondence retains exact source identity and type`` () =
    let source, binding = fixture ()
    let graph, binding = publish source, psg binding
    for focus in positions graph binding do
        let accumulator = MLIRAccumulator.empty ()
        let ty = TInt(IntWidth 1)
        let ops =
            match matchAt (pGlobalSlotInit binding "owned_slot" (Arg 0) ty) focus 64 accumulator with
            | Ok((ops, _), _) -> ops
            | result -> failwithf "Expected source-owned slot: %A" result
        let declaration = MLIRAccumulator.drainPendingStaticGlobals accumulator |> Assert.Single
        let arch = (coeffects graph 64).Platform.TargetArch
        let validate operations = Alex.Traversal.StaticStorageValidation.validateWritable arch graph operations
        let entry =
            match declaration with
            | MLIROp.GlobalMemref(_, _, Some entry) -> entry
            | other -> failwithf "Expected exact storage authority: %A" other
        Assert.Equal(Fidelity.PSG.ProgramStorageIdentity.BindingSlot binding, entry.Identity)
        match validate (declaration :: ops) with
        | Ok [name, held] -> Assert.Equal("owned_slot", name); Assert.Equal(entry, held)
        | other -> failwithf "Expected complete inventory correspondence: %A" other
        let variants = [
            ops
            declaration :: declaration :: ops
            MLIROp.GlobalMemref("owned_slot", TMemRefStatic(1, ty), None) :: ops
            MLIROp.GlobalMemref("owned_slot", TMemRefStatic(2, ty), Some entry) :: ops
            MLIROp.GlobalMemref("owned_slot", TMemRefStatic(1, ty), Some { entry with Bytes = entry.Bytes + 1 }) :: ops
            [declaration]
        ]
        for changed in variants do
            match validate changed with
            | Result.Error _ -> ()
            | Ok _ -> failwith "A missing, duplicate, stale or differently typed writable declaration was admitted"
        let staleEdges = source.Edges |> List.filter (fun edge -> edge.Role <> EdgeRole.ProgramValue)
        // The compiler service publishes no revision once the startup relation is removed.
        let changed = { source with Edges = staleEdges }
        Assert.Contains(changedAdmission, publicationRefusal changed)
        changed |> refusePublication inventoryRefusal |> ignore
        // Alex is given the published revision with the same relation withdrawn.
        let stale = graph |> withoutValueAuthority (fun _ -> None)
        match Alex.Traversal.StaticStorageValidation.validateWritable arch stale (declaration :: ops) with
        | Result.Error reason ->
            Assert.Contains("writable declaration carries a stale or foreign inventory entry: owned_slot", reason)
        | Ok _ -> failwith "Removed startup/storage authority retained native permission"

[<Fact>]
let ``writable declaration deduplication rejects conflicting identity and type`` () =
    let source, binding = fixture ()
    let graph = publish source
    let entry = graph.Codata.ProgramStorage.Entries[Fidelity.PSG.ProgramStorageIdentity.BindingSlot (psg binding)]
    let accumulator = MLIRAccumulator.empty ()
    let ty = TMemRefStatic(1, TInt(IntWidth 1))
    MLIRAccumulator.tryEmitGlobalMemref "one" ty (Some entry) accumulator
    MLIRAccumulator.tryEmitGlobalMemref "one" ty (Some entry) accumulator
    Assert.Single(MLIRAccumulator.drainPendingStaticGlobals accumulator) |> ignore
    Assert.Empty accumulator.Errors
    // Alex records a conflicting declaration as a diagnostic. It keeps the first
    // declaration under the name and queues no other.
    let conflict =
        "Baker program storage did not settle one identity for writable global 'one': " +
        "it is declared with conflicting type or source storage identity"
    MLIRAccumulator.tryEmitGlobalMemref "one" (TMemRefStatic(2, TInt(IntWidth 1))) (Some entry) accumulator
    Assert.Equal(conflict, (Assert.Single accumulator.Errors).Message)
    MLIRAccumulator.tryEmitGlobalMemref "one" ty None accumulator
    Assert.Equal<string list>([conflict; conflict], accumulator.Errors |> List.map _.Message)
    Assert.Empty(MLIRAccumulator.drainPendingStaticGlobals accumulator)
    let name, kept = Assert.Single(Map.toList accumulator.EmittedStaticGlobals)
    Assert.Equal("one", name)
    Assert.Equal((ty, Some entry), kept)
