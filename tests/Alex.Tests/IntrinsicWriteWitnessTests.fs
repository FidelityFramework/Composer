module Alex.Tests.IntrinsicWriteWitnessTests

open System.IO
open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes

module Publication = Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission
module Catalog = Core.WitnessArtifacts
module Published = Clef.Compiler.Baker.Ingredients.PublishedFactRows

// Exercise the actual platform declarations, Console implementation and sample.
// The fixture cannot manufacture borrowing or intrinsic ABI authority.
let private sample = lazy (
    let path = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../samples/console/FidelityHelloWorld/01_HelloWorldDirect/HelloWorld.fidproj"))
    let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject path |> Result.defaultWith failwith
    let errors = checkedProject.CheckResult.Diagnostics |> List.filter (fun diagnostic ->
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.Empty errors
    let graph = checkedProject.CheckResult.Graph
    let boundary = Publication.tryBoundary graph |> Result.defaultWith failwith |> Published.mapBoundaryEmissionProjection
    // Published once: the proof, the witnessing and every Pattern receive this revision.
    let revision = Fixtures.publish graph
    let sourceProof = Core.ProofDispatch.dischargeSource revision None |> Result.defaultWith failwith
    let witnessed, _ = Fixtures.witness revision Core.Types.Dialects.CPU None Set.empty (Some sourceProof) |> Result.defaultWith failwith
    revision, boundary, witnessed)

[<Fact>]
let ``Hello World witnesses source byte views and explicit ordered intrinsic operands`` () =
    let _, boundary, witnessed = sample.Value
    Assert.NotEmpty boundary.ByteViews
    Assert.NotEmpty boundary.IntrinsicWrites
    Core.Types.Pipeline.WitnessedInput.validate witnessed |> Result.defaultWith failwith
    let imports = witnessed.Operations |> List.choose (function MLIROp.FuncOp(IntrinsicWriteDecl declaration) -> Some declaration | _ -> None)
    Assert.Equal<Fidelity.PSG.IntrinsicWriteImport list>(boundary.IntrinsicWriteImports.Values |> Seq.toList, imports |> List.sortBy _.Identity)
    let calls = witnessed.Operations |> List.collect (Catalog.flatten >> Seq.toList) |> List.choose (function
        | MLIROp.FuncOp(FuncCall(results, symbol, args)) when imports |> List.exists (fun declaration -> declaration.Symbol = symbol) -> Some(results, symbol, args)
        | _ -> None)
    Assert.Equal(boundary.IntrinsicWrites.Count, calls.Length)
    for results, symbol, args in calls do
        let declaration = imports |> List.find (fun declaration -> declaration.Symbol = symbol)
        Assert.Equal<MLIRType list>(IntrinsicWriteAbi.parameters declaration |> Result.defaultWith failwith, args |> List.map _.Type)
        Assert.Equal<MLIRType list>(IntrinsicWriteAbi.results declaration |> Result.defaultWith failwith, results |> List.map _.Type)
    Alex.Tests.Fixtures.mlirOpt ["--verify-each"] (Alex.Tests.Fixtures.requirePortableText witnessed.Text) |> ignore

[<Fact>]
let ``intrinsic Pattern preserves distinct actuals and their canonical source meets in operand order`` () =
    let graph, boundary, _ = sample.Value
    Assert.NotEmpty boundary.IntrinsicWrites
    for KeyValue(site, call) in boundary.IntrinsicWrites do
        Assert.Equal(3, Set.ofList [call.Fd; call.Buffer; call.Count] |> Set.count)
        let declaration = boundary.IntrinsicWriteImports[call.Import]
        let position = Alex.Traversal.PSGZipper.create graph site |> Option.defaultWith (fun () -> failwith "Missing intrinsic write")
        let accumulator = MLIRAccumulator.empty ()
        let seed actual supplied abi =
            let ty =
                match meetFor graph site actual with
                | Some(meet, _) -> TInt(IntWidth meet.From)
                | None -> BoundaryAbi.scalarType abi |> Result.defaultWith failwith
            MLIRAccumulator.bindNode actual supplied ty accumulator
            { SSA = supplied; Type = ty }
        let fd = seed call.Fd (Arg 11) declaration.Fd
        let buffer = { SSA = Arg 17; Type = IntrinsicWriteAbi.bufferType declaration }
        MLIRAccumulator.bindNode call.Buffer buffer.SSA buffer.Type accumulator
        let count = seed call.Count (Arg 23) declaration.Count
        let expected actual original =
            match meetFor graph site actual with
            | Some(meet, canonical) -> { SSA = canonical; Type = TInt(IntWidth meet.To) }
            | None -> original
        let operations, result =
            match Fixtures.matchAt Alex.Patterns.PlatformPatterns.pIntrinsicWrite position 64 accumulator with
            | Ok ((operations, result), _) -> operations, result
            | Result.Error reason -> failwith reason
        let results, symbol, arguments =
            operations |> List.choose (function
                | MLIROp.FuncOp(FuncCall(results, symbol, arguments)) -> Some(results, symbol, arguments)
                | _ -> None) |> Assert.Single
        Assert.Equal(declaration.Symbol, symbol)
        Assert.Equal<Val list>([expected call.Fd fd; buffer; expected call.Count count], arguments)
        let rawResult = Assert.Single results
        let conversions =
            operations |> List.choose (function
                | MLIROp.ArithOp(ArithOp.ExtSI(destination, source, fromType, toType))
                | MLIROp.ArithOp(ArithOp.ExtUI(destination, source, fromType, toType))
                | MLIROp.ArithOp(ArithOp.TruncI(destination, source, fromType, toType)) ->
                    Some(destination, source, fromType, toType)
                | _ -> None)
        let expectedConversions =
            [call.Fd, fd; call.Count, count; site, rawResult]
            |> List.choose (fun (actual, original) ->
                meetFor graph site actual |> Option.map (fun (meet, canonical) ->
                    canonical, original.SSA, TInt(IntWidth meet.From), TInt(IntWidth meet.To)))
        Assert.Equal<(SSA * SSA * MLIRType * MLIRType) list>(expectedConversions, conversions)
        Assert.Equal(1 + expectedConversions.Length, operations.Length)
        match result with
        | TRValue value -> Assert.Equal<Val>(expected site rawResult, value)
        | other -> failwithf "Intrinsic write lost its source-settled result: %A" other

[<Fact>]
let ``byte borrowing Pattern aliases the actual source descriptor without operations`` () =
    let graph, boundary, _ = sample.Value
    Assert.NotEmpty boundary.ByteViews
    for view in boundary.ByteViews.Values do
        let position = Alex.Traversal.PSGZipper.create graph view.Site |> Option.defaultWith (fun () -> failwith "Missing byte view")
        let accumulator = MLIRAccumulator.empty ()
        let supplied = { SSA = Arg 37; Type = TMemRef(TInt(IntWidth view.Representation.Bits)) }
        MLIRAccumulator.bindNode view.Source supplied.SSA supplied.Type accumulator
        match Fixtures.matchAt Alex.Patterns.PlatformPatterns.pPublishedByteView position 64 accumulator with
        | Ok ((operations, TRValue value), _) ->
            Assert.Empty operations
            Assert.Equal<Val>(supplied, value)
        | Ok ((_, result), _) -> failwithf "Byte borrowing lost its descriptor value: %A" result
        | Result.Error reason -> failwith reason

[<Fact>]
let ``catalog rejects erased or changed intrinsic authority despite identical portable spelling`` () =
    let _, _, witnessed = sample.Value
    let catalog = witnessed.Catalog.Value
    for erase in [false; true] do
        let operations = witnessed.Operations |> List.map (function
            | MLIROp.FuncOp(IntrinsicWriteDecl declaration) ->
                if erase then MLIROp.FuncOp(FuncDecl(declaration.Symbol, IntrinsicWriteAbi.parameters declaration |> Result.defaultWith failwith,
                                                     IntrinsicWriteAbi.results declaration |> Result.defaultWith failwith, FuncVisibility.Private, []))
                else
                    let changedTarget =
                        match declaration.Target with
                        | Fidelity.PSG.IntrinsicWriteEndpoint.SyscallNumber n -> Fidelity.PSG.IntrinsicWriteEndpoint.SyscallNumber(n + 1I)
                        | Fidelity.PSG.IntrinsicWriteEndpoint.HostApiSymbol s -> Fidelity.PSG.IntrinsicWriteEndpoint.HostApiSymbol(s + "_changed")
                    MLIROp.FuncOp(IntrinsicWriteDecl { declaration with Target = changedTarget })
            | other -> other)
        let text =
            match witnessed.ModuleName with
            | Some name -> Alex.Dialects.Core.Serialize.moduleToString witnessed.PointerBits name operations |> Result.defaultWith failwith
            | None -> sprintf "module {\n%s\n}" (Alex.Dialects.Core.Serialize.opsToString witnessed.PointerBits operations "  " |> Result.defaultWith failwith)
        Assert.Equal(witnessed.Text, Available text)
        match Catalog.create catalog.Scope catalog.Activation catalog.Units.Head.Definitions operations (Available text) witnessed.WritableStorage with
        | Result.Error reason -> Assert.Contains("source-published ABI", reason)
        | Ok _ -> failwith "Identical portable spelling erased intrinsic authority"

[<Fact>]
let ``byte borrowing witness refuses a different physical carrier`` () =
    let graph, boundary, _ = sample.Value
    let view = boundary.ByteViews.Values |> Seq.head
    let position = Alex.Traversal.PSGZipper.create graph view.Site |> Option.defaultWith (fun () -> failwith "Missing byte view")
    let accumulator = MLIRAccumulator.empty ()
    MLIRAccumulator.bindNode view.Source (Arg 0) (TMemRef(TInt(IntWidth (view.Representation.Bits + 1)))) accumulator
    match Fixtures.matchAt Alex.Patterns.PlatformPatterns.pPublishedByteView position 64 accumulator with
    | Result.Error reason -> Assert.Contains("carrier disagrees", reason)
    | Ok _ -> failwith "Byte borrowing witness accepted an unsettled carrier"

[<Fact>]
let ``backend without intrinsic realization refuses before invoking its implementation`` () =
    let _, _, witnessed = sample.Value
    let mutable called = false
    let implementation _ _ = called <- true; Ok (Core.Types.Pipeline.IntermediateOnly "sentinel")
    match Core.Types.Pipeline.WitnessedInput.compile implementation witnessed Fixtures.unrealizedBackendContext with
    | Result.Error reason -> Assert.Contains("no boundary ABI realization", reason)
    | Ok _ -> failwith "Backend admitted an intrinsic without a realization"
    Assert.False called

module private MovedFactoryFixture =
    let declaration = """module FactoryAuthority
 type WidthDeclaration = { Name: string; Bits: int }
 type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }
 type TargetCore = { Arch: string; Os: string; Runtime: string; Triple: string; Widths: WidthDeclaration array; Representations: Representation array }
 type MemorySpace = { Name: string; Kind: string; Capacity: int; Alignment: int; Granularity: int; Growth: string; Access: string; Base: int option }
 type ProgramLifetimeSpaces = { Immutable: string; Mutable: string option }
 type Contract = { Floor: int; AtMost: string }
 type Endpoint = { Name: string; Location: string; Address: string; Contracts: Contract array }
 type BoundarySurface = { Endpoints: Endpoint array }
 type PlatformDescription = { Id: string; Core: TargetCore option; Spaces: MemorySpace array; ProgramLifetime: ProgramLifetimeSpaces option; Surfaces: BoundarySurface array }
 let image = { Name = "image"; Kind = "rodata"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = "fixed"; Access = "r"; Base = None }
 let state = { Name = "state"; Kind = "data"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = "fixed"; Access = "rw"; Base = None }
 let write = { Name = "write"; Location = "syscall-number"; Address = "1"; Contracts = [| { Floor = -4095; AtMost = "count" } |] }
 let description = { Id = "factory-test"
                     Core = Some { Arch = "x86_64"; Os = "linux"; Runtime = "freestanding"; Triple = "x86_64-unknown-linux-gnu"; Widths = [| { Name = "Pointer"; Bits = 64 }; { Name = "Register"; Bits = 64 } |]; Representations = [| REPRESENTATIONS |] }
                     Spaces = [| image; state |]; ProgramLifetime = Some { Immutable = "image"; Mutable = Some "state" }; Surfaces = [| { Endpoints = [| write |] } |] }
"""
    let representations : NumericRepresentation list =
        [ "uint8", "uint", 8, "0", "255"
          "int32", "int", 32, "-2147483648", "2147483647"
          "uint32", "uint", 32, "0", "4294967295"
          "int64", "int", 64, "-9223372036854775808", "9223372036854775807"
          "uint64", "uint", 64, "0", "18446744073709551615" ]
        |> List.map (fun (name, family, bits, low, high) ->
            { Name = name; Capability = "native"; Family = family; Bits = bits; MinMagnitude = low; MaxMagnitude = high; Boundary = "wrap" })
    let platform : PlatformContext =
        { PlatformId = "factory-test"; Dimensions = Map.ofList ["Pointer",64; "Register",64]
          Representations = representations |> List.map (fun representation -> representation.Name, representation) |> Map.ofList
          EndpointReturns = Map.empty; PlatformLibraryPath = None; PlatformLoading = None; PlatformDescription = Some "FactoryAuthority.description"
          PlatformArchitecture = None; PlatformOS = None; PlatformSourcePaths = Set.singleton (Path.GetFullPath "factory-authority.clef")
          Predicates = Map.empty; FreestandingStartup = None; SubstrateKind = None; RuntimeModel = None
          AvailableMemorySpaces = []; DefaultMemorySpace = None; ClockFrequencyMhz = None; NsPerWeightUnit = None; ProjectMemoryPolicy = None }
    let source = """module MovedFactory
let write (s: string) =
    let _ = Sys.write 1 s.Bytes s.Length
    ()
let make (offset: int) (unused: int) =
    fun (value: int) -> value + offset
let msg = "hello"
let first = make 3 (write msg; 0)
[<EntryPoint>]
let main _ =
    write msg
    if first 1 = 4 then 0 else 1
"""
    // The shared program fixture has no endpoint declaration. This fixture supplies
    // the source authority to the same complete compiler-service entry point.
    let check () =
        let parse text path =
            match Clef.Compiler.NativeService.parseStringWithDefaults text path with
            | Clef.Compiler.NativeService.ParseSuccess input -> input
            | Clef.Compiler.NativeService.ParseError errors -> failwithf "%A" errors
        let offered = representations |> List.map (fun representation ->
            sprintf "{ Name = %A; Capability = %A; Family = %A; Bits = %d; MinMagnitude = %A; MaxMagnitude = %A; Boundary = %A }"
                representation.Name representation.Capability representation.Family representation.Bits representation.MinMagnitude representation.MaxMagnitude representation.Boundary) |> String.concat "; "
        Clef.Compiler.NativeService.checkParsedInputsWithPlatform
            [parse (declaration.Replace("\n ", "\n").Replace("REPRESENTATIONS", offered)) "factory-authority.clef"; parse source "moved-factory.clef"] (Some platform)

[<Fact>]
let ``Published factory borrow premises name the moved invocation`` () =
    let result = MovedFactoryFixture.check ()
    let errors = result.Diagnostics |> List.filter (fun diagnostic ->
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.Empty errors
    let native = result.Graph
    let sourceBoundary = Publication.tryBoundary native |> Result.defaultWith failwith
    let dispatch : ProofDispatchPlan =
        native.Codata.Value.ProofDispatch
        |> Option.defaultWith (fun () -> failwith "The checked source lacks its prepared proof dispatch")
    let revision = Fixtures.publish native
    Assert.Empty(Fidelity.PSG.Integrity.check revision)
    let boundary = revision.Emission.Boundary
    let views = boundary.ByteViews.Values |> Seq.toList
    Assert.NotEmpty views
    let sourceViews =
        native.Edges |> List.choose (fun edge ->
            match edge.Role with EdgeRole.StringByteView view -> Some(view.Site, view) | _ -> None)
        |> Map.ofList
    let expectedViews =
        sourceViews |> Map.toSeq |> Seq.map (fun (id, view) -> Fixtures.psg id, Published.mapBoundaryByteView view) |> Map.ofSeq
    Assert.Equal<Map<Fidelity.PSG.NodeId, Fidelity.PSG.BoundaryByteView>>(expectedViews, boundary.ByteViews)
    let expectedClaims =
        dispatch.Required |> List.map (fun (id, info) -> Fixtures.psg id, Published.mapObligationInfo info) |> Map.ofList
    let expectedGroups =
        dispatch.SourceGroups |> Map.toSeq
        |> Seq.map (fun (id, groups) -> Fixtures.psg id, groups |> List.map (List.map Fixtures.psg)) |> Map.ofSeq
    Assert.Equal<Map<Fidelity.PSG.NodeId, Fidelity.PSG.ObligationInfo>>(expectedClaims, revision.CurrentClaims)
    Assert.Equal<Map<Fidelity.PSG.NodeId, Fidelity.PSG.NodeId list list>>(expectedGroups, revision.ObligationSources)
    for view in views do
        let participants = match view.Participants with Fidelity.PSG.ParticipantEvidence.Established participants -> participants | _ -> failwith "Published a pending borrow"
        let sourceView = sourceViews[Fixtures.sourceId view.Site]
        let sourceParticipants =
            match sourceView.Participants with
            | ParticipantEvidence.Established participants -> participants
            | _ -> failwith "The native borrow has no established current premises"
        Assert.Equal<Fidelity.PSG.Participant list>(sourceParticipants |> List.map Published.mapParticipant, participants)
        let history =
            native.Edges |> List.choose (fun edge ->
                match edge.Role with EdgeRole.StringBorrowHistory history when history.Site = sourceView.Site -> Some history | _ -> None)
            |> Assert.Single
        let omissions = participants |> List.filter (fun participant -> participant.Role = Fidelity.PSG.ParticipantRole.OmissionSite)
        Assert.NotEmpty omissions
        for omission in omissions do
            Assert.True(match revision.Nodes[omission.Node].Kind with Fidelity.PSG.SemanticKind.Application _ -> true | _ -> false)
            let sourceSite = Fixtures.sourceId omission.Node
            Assert.Contains(native.Edges, fun edge -> edge.Role = EdgeRole.OrdinaryUnusedActual && edge.Target = sourceSite && edge.Ordinal = omission.Ordinal)
            let retired =
                history.Early.Derived |> List.filter (fun participant ->
                    participant.Role = ParticipantRole.OmissionSite && participant.Group = Fixtures.sourceId omission.Group)
                |> Assert.Single
            Assert.NotEqual(retired.Node, sourceSite)
            Assert.True(match native.Nodes[retired.Node].Kind with SemanticKind.Sequential values -> List.contains sourceSite values | _ -> false)
            let originalActual =
                history.Early.Derived |> List.filter (fun participant ->
                    participant.Role = ParticipantRole.OmittedActual && participant.Group = retired.Node && participant.Ordinal = retired.Ordinal)
                |> Assert.Single
            let currentActual =
                sourceParticipants |> List.filter (fun participant ->
                    participant.Role = ParticipantRole.OmittedActual && participant.Group = sourceSite && participant.Ordinal = omission.Ordinal)
                |> Assert.Single
            Assert.Equal(originalActual.Node, currentActual.Node)
            let resultCall =
                native.Edges |> List.filter (fun edge -> edge.Class = EdgeClass.Provenance && edge.Role = EdgeRole.EnvironmentResultCall && edge.Target = sourceSite)
                |> Assert.Single
            let factory, destinationFormal, destination =
                match resultCall.Sources with
                | [factory; _constructor; formal; _allocation; destination] -> factory, formal, destination
                | sources -> failwithf "Factory rewrite lost its exact result-call correspondence: %A" sources
            let parameters =
                match native.Nodes[factory].Kind with
                | SemanticKind.Lambda(parameters, _, _, _, _) -> parameters
                | kind -> failwithf "Factory result correspondence lost its implementation: %A" kind
            let insertedOrdinal =
                parameters |> List.mapi (fun ordinal (_, _, formal) -> ordinal, formal)
                |> List.choose (fun (ordinal, formal) -> if formal = destinationFormal then Some ordinal else None)
                |> Assert.Single
            let invocation = native.Nodes[sourceSite]
            let arguments =
                match invocation.Kind with SemanticKind.Application(_, arguments) -> arguments | kind -> failwithf "Missing moved application: %A" kind
            // The retained source recipe inserts its destination at this exact
            // formal position. Old/current omission ordinals name the same
            // actual on either side of that insertion, not equal positions.
            Assert.Equal(destination, arguments[insertedOrdinal])
            Assert.Equal(currentActual.Node, arguments[omission.Ordinal])
            let originalArguments =
                arguments |> List.mapi (fun ordinal actual -> ordinal, actual)
                |> List.choose (fun (ordinal, actual) -> if ordinal = insertedOrdinal then None else Some actual)
            Assert.Equal(originalActual.Node, originalArguments[retired.Ordinal])
            let remappedOrdinal = if retired.Ordinal >= insertedOrdinal then retired.Ordinal + 1 else retired.Ordinal
            Assert.Equal(remappedOrdinal, omission.Ordinal)
            Assert.Equal(Some(MetadataValue.String "Closure.factoryResult"), invocation.Metadata.TryFind ElaborationMetadata.For)
            Assert.Equal(Some(MetadataValue.Int(NodeId.value retired.Node)), invocation.Metadata.TryFind ElaborationMetadata.Id)
            Assert.DoesNotContain(participants, fun participant ->
                participant.Role = Fidelity.PSG.ParticipantRole.OmissionSite && participant.Node = Fixtures.psg retired.Node)
        let sourceCall =
            sourceBoundary.IntrinsicWrites.Values |> Seq.filter (fun call -> call.Buffer = sourceView.Site) |> Assert.Single
        let currentProofs = boundary.IntrinsicWriteProofs[Fixtures.psg sourceCall.Site]
        Assert.Equal<Fidelity.PSG.IntrinsicWriteProof list>(sourceBoundary.IntrinsicWriteProofs[sourceCall.Site] |> List.map Published.mapIntrinsicWriteProof, currentProofs)
        Assert.NotEmpty currentProofs
        for proof in currentProofs do
            let claim = revision.CurrentClaims[proof.Obligation]
            Assert.Equal<Fidelity.PSG.ObligationBody>(proof.Body, claim.Body)
            Assert.Contains(claim, revision.Obligations)
            Assert.False(revision.Nodes.ContainsKey proof.Obligation)
            Assert.Equal<Fidelity.PSG.NodeId list list>([proof.Site :: Set.toList proof.Participants], revision.ObligationSources[proof.Obligation])
            for omission in omissions do
                Assert.Contains(omission.Node, proof.Participants)
