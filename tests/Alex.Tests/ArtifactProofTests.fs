module Alex.Tests.ArtifactProofTests

open System
open System.IO
open System.Text
open System.Security.Cryptography
open Fidelity.Data.JSON
module J = Core.JsonEncoding
open Xunit
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Core.Types.Pipeline
open BackEnd.LLVM.ArtifactProof

let private good = function Ok value -> value | Error reason -> failwith reason
let private directOptional = function
    | Fidelity.PSG.BoundaryOptionalEntryChoice.Direct entry -> entry
    | Fidelity.PSG.BoundaryOptionalEntryChoice.Conditional _ -> failwith "Expected a direct optional-entry account."
let private temporary name =
    let directory=Path.Combine(Path.GetTempPath(),"composer-artifact-"+name+"-"+Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory directory |> ignore
    directory

[<Theory>]
[<InlineData(true)>]
[<InlineData(false)>]
let ``artifact receipt projection retains conditional premise evidence or ordinary empty account`` conditional =
    // This is a projection-only receipt, granting no solver or artifact authority.
    let tool: Core.Types.WitnessArtifacts.ProofTool =
        {
            Executable = "projection-only"
            Sha256 = "tool-hash"
            Version = "test"
            Arguments = [ "--test" ]
        }

    let evidence: Core.Types.WitnessArtifacts.ProofStageEvidence =
        {
            Invocation = Guid.NewGuid()
            Stage = "psg"
            InputSha256 = "source-input"
            QuerySha256 = "source-query"
            Tools = [ tool ]
            Outcomes =
                [
                    {
                        Anchor = "foreign-claim"
                        Source = "test.clef:1:1"
                        Verdict = "unsat"
                    }
                ]
            StandardOutput = "unsat\n"
            StandardError = ""
        }

    let premise =
        { evidence with
            Stage = "psg-premises"
            InputSha256 = "premise-query"
            QuerySha256 = "premise-query"
            Outcomes =
                [
                    {
                        Anchor = "foreign-claim"
                        Source = "test.clef:1:1"
                        Verdict = "sat"
                    }
                ]
            StandardOutput = "sat\n"
        }

    let premises = if conditional then [ premise ] else []
    let sourceNonVacuity = if conditional then [ { premise with Stage = "psg-nonvacuity" } ] else []
    let mlirPremises = if conditional then [ { premise with Stage = "mlir-premises" } ] else []
    let mlirNonVacuity = if conditional then [ { premise with Stage = "mlir-nonvacuity" } ] else []

    let receipt: ArtifactReceipt =
        {
            Invocation = evidence.Invocation
            Stage = "projection-only"
            Scope = "no artifact admission"
            ArtifactSha256 = "artifact"
            PortableMlirSha256 = Some "portable"
            RuntimeMlirSha256 = "runtime"
            SourceQuerySha256 = evidence.QuerySha256
            MlirInputSha256 = "mlir-input"
            MlirQuerySha256 = "mlir-query"
            SourceEvidence = evidence
            SourcePremises = premises
            SourceNonVacuity = sourceNonVacuity
            MlirEvidence = { evidence with Stage = "mlir" }
            MlirPremises = mlirPremises
            MlirNonVacuity = mlirNonVacuity
            ComposerSha256 = "composer"
            CcsSha256 = "ccs"
            Rocq =
                {
                    Tool = tool
                    SourcePath = "none"
                    ObjectPath = "none"
                    SourceSha256 = "none"
                    ObjectSha256 = "none"
                    StandardOutput = ""
                    StandardError = ""
                }
            Claims = [||]
            Origins = [||]
            SolverOnlyAnchors = [||]
            Resources = [||]
            WritableBuffers = [||]
            BoundaryBuffers = [||]
            UnmaterializedLiterals = [||]
            ForeignExtents = [||]
            Theorems = [||]
            Assumptions = [||]
            TrustedUtf8Validators =
                if conditional then
                    [|{Site=2;Snapshot=3;Copy=4;Allocation=Some 5;Outcome=6;Validator="RFC3629-v1"}|]
                else [||]
            CheckedTexts = [||]
            WritableEnvironments = [||]
            WritableRegions = [||]
            LoweredEnvironments = [||]
            RuntimeSnapshots = [||]
            LoweredSnapshots = [||]
            ClosedCallbacks = [||]
            OptionalAbsences = [||]
            NativeEntries =
                if conditional then
                    let first: BackEnd.LLVM.EnvironmentArtifacts.NativeEntryLoweredEvidence =
                        {
                            BitcodeSha256 = "projection-only"
                            DataLayout = "projection-only"
                            Symbol = "slot"
                            Binding = 1
                            Formation = 2
                            Loading = "loader"
                            LoadingVersion = "v1"
                            LoadingSource = "test"
                            Import = "foreign"
                            Startup = "wrapper"
                            Store = 0
                            EntryCall = 1
                            Reads = [||]
                            ClosedStorage = true
                            HelperCalls =
                                [|
                                    {
                                        Site = Fidelity.PSG.NodeId 3
                                        Caller = "main"
                                        Callee = "helper"
                                        Position = 4
                                    }
                                |]
                        }
                    [| first; { first with Symbol = "second_slot"; Binding = 5; Formation = 6; HelperCalls = [||] } |]
                else
                    [||]
        }

    let encoded = encodeReceipt receipt
    let native = encoded |> J.field "NativeEntries" |> J.asArray
    Assert.Equal("null", encodeReceipt {receipt with PortableMlirSha256=None}
                            |> J.field "PortableMlirSha256" |> J.pretty)

    if conditional then
        Assert.Equal(2, native.Length)
        Assert.Equal<string list>([ "slot"; "second_slot" ], native |> List.map (J.field "Symbol" >> J.asText))
        let helper =
            native
            |> List.head
            |> J.field "HelperCalls"
            |> J.asArray
            |> List.exactlyOne

        Assert.Equal("main", helper |> J.field "Caller" |> J.asText)
        Assert.Equal("helper", helper |> J.field "Callee" |> J.asText)
        Assert.Equal(J.integer 4 |> J.pretty, helper |> J.field "Instruction" |> J.pretty)
    else
        Assert.Empty native

    for fieldName, expectedList in
        [ "SourcePremises", premises
          "SourceNonVacuity", sourceNonVacuity
          "MlirPremises", mlirPremises
          "MlirNonVacuity", mlirNonVacuity ] do
        let rows = encoded |> J.field fieldName |> J.asArray
        Assert.Equal(expectedList.Length, rows.Length)

        for expected, actual in List.zip expectedList rows do
            Assert.Equal(Core.ProofEvidenceJson.stage expected |> J.pretty, actual |> J.pretty)

    let validators = encoded |> J.field "TrustedUtf8Validators" |> J.asArray
    if conditional then
        let validator = Assert.Single validators
        Assert.Equal("RFC3629-v1", validator |> J.field "Validator" |> J.asText)
        for field, value in ["Site",2;"Snapshot",3;"Copy",4;"Allocation",5;"Outcome",6] do
            Assert.Equal(J.integer value |> J.pretty, validator |> J.field field |> J.pretty)
    else Assert.Empty validators

    Assert.Equal(
        "unsat",
        encoded
        |> J.field "SourceEvidence"
        |> J.field "Outcomes"
        |> J.asArray
        |> List.head
        |> J.field "Verdict"
        |> J.asText
    )

let private context output =
    {NativeTools=Composer.Hosting.ManagedTools.create();SolverObserver=Core.Observation.emptyObserver ();Timing=Core.Timing.silent();OutputPath=output;IntermediatesDir=None
     TargetTripleOverride=Some "x86_64-unknown-linux-gnu";TargetPointerBits=Some 64;TargetCpu=None
     PlatformOS=Some "linux";RuntimeModel=Some RuntimeModel.Libc;DeploymentMode=Core.Types.Dialects.Console
     EmitIntermediateOnly=false;ExternLibraries=Set.empty;NativeLink=NativeLinkOptions.Empty
     EmbeddedTarget=None;XtensaTarget=None;Deploy=false}

// Typed loading-admission fixtures only: structural publication, solver and
// native artifact acceptance are separate gates owned by their components.
let private loadingFixture () =
    let id value = Fidelity.PSG.NodeId value

    let contract: BAREWire.Platform.ProcessLinkContract =
        {
            Identity = "test.libc"
            Version = "v1"
            Source = "test platform declaration"
            Library = "c"
            Runtime = "libc"
            Os = "linux"
            Arch = "x86_64"
            LoadAt = "ProcessStartup"
            LiveUntil = "ProcessTermination"
            Unloading = "Forbidden"
            ExportedLibrary = "Forbidden"
        }

    let loading: Fidelity.PSG.BoundaryLoading =
        {
            Identity = id 10
            Binding = id 11
            Selector = "Test.libcProcessLink"
            Contract = contract
            Platform = id 12
            Core = id 13
            DeclarationFacts = Map.empty
            Participants = Set.empty
        }

    let imported: Fidelity.PSG.BoundaryImport =
        {
            Identity = id 2
            Binding = id 3
            Scope = id 4
            Library = "c"
            Symbol = "labs"
            CallingConvention = "CDecl"
            FixedSentinels = []; DeclarationPath = []
            Parameters = [ id 8, Fidelity.PSG.BoundaryScalar.Integer(64, true) ]
            Result = Some(Fidelity.PSG.BoundaryScalar.Integer(64, true))
            Participants = Set.empty
            SourceTypes = Map.empty
            DeclarationFacts = Map.empty
        }

    let entry: Fidelity.PSG.BoundaryEntry =
        {
            Formation = id 1
            Operand = id 3
            Import = id 2
            Declaration = id 3
            Loading = id 10
            SourceType =
                Fidelity.PSG.TypeIdentity.Application(
                    {
                        Declaration = { Module = [ "Test" ]; Name = "Entry" }
                        Parameters = []
                        NativeKind = None
                    },
                    []
                )
            Transport = Set.ofList [ id 1; id 6 ]
            Participants = Set.empty
        }

    let call: Fidelity.PSG.BoundaryCall =
        {
            Site = id 5
            Import = id 2
            Callee = id 6
            Entry = Some(id 1)
            Arguments = []
            ErasedUnitArguments = []
            Result = imported.Result
            ResultAdaptation = None
            Resource = None
            Participants = Set.empty
            SourceTypes = Map.empty
        }

    { (Fidelity.PSG.Revision.empty "loading-unit").Emission.Boundary with
        Loading = Some loading
        Imports = Map.ofList [ imported.Identity, imported ]
        Entries = Map.ofList [ entry.Formation, entry ]
        Calls = Map.ofList [ call.Site, call ]
    }

// Stipulated typed storage projection only; source publication and proof
// discharge are separate gates. This exercises the actual target owner.
let private entryStorageInput () =
    let id value = Fidelity.PSG.NodeId value
    let boundary = loadingFixture ()
    let entry = boundary.Entries[id 1]

    let storage: Fidelity.PSG.ProgramStorageEntry =
        {
            Identity = Fidelity.PSG.ProgramStorageIdentity.BindingSlot(id 6)
            SourceType = entry.SourceType
            Shape = Fidelity.PSG.ProgramStorageShape.NativeEntry entry.Formation
            Bytes = 8
            Alignment = 8
            SpaceNode = id 12
            Space =
                {
                    Name = "program"
                    Kind = "ram"
                    Capacity = 4096L
                    Alignment = 8
                    Granularity = 8
                    Growth = "fixed"
                    Access = "rw"
                    Base = None
                    Notes = ""
                    MapKind = ""
                    Since = ""
                    Until = ""
                }
            Participants = Set.ofList [ id 1; id 6; id 12 ]
        }

    let signature = TFunc([ TInt(IntWidth 64) ], [ TInt(IntWidth 64) ])
    let container = TMemRefStatic(8, TInt(IntWidth 8))
    let address = { SSA = V(30, 0); Type = container }
    let value = { SSA = V(1, 0); Type = signature }
    let loaded = { SSA = V(6, 0); Type = signature }

    let operations =
        [
            MLIROp.GlobalMemref("entrySlot", container, Some storage)
            MLIROp.NativeEntrySlotDecl("entrySlot", storage, id 1, signature)
            MLIROp.FuncOp(BoundaryFuncDecl(boundary.Imports[id 2], [TInt(IntWidth 64)], [TInt(IntWidth 64)]))
            MLIROp.FuncOp(
                FuncDef(
                    "initialize",
                    [],
                    [],
                    [
                        MLIROp.FuncOp(FuncConstant(value.SSA, "labs", signature))
                        MLIROp.MemRefOp(GetGlobal(address.SSA, "entrySlot", container))
                        MLIROp.NativeEntrySlotStore(storage.Identity, id 1, address, value)
                        MLIROp.FuncOp(Return [])
                    ],
                    FuncVisibility.Private
                )
            )
            MLIROp.FuncOp(
                FuncDef(
                    "invoke",
                    [],
                    [ TInt(IntWidth 64) ],
                    [
                        MLIROp.MemRefOp(GetGlobal(address.SSA, "entrySlot", container))
                        MLIROp.NativeEntrySlotLoad(storage.Identity, id 1, address, loaded)
                        MLIROp.ArithOp(ConstI(V(32, 0), 5I, TInt(IntWidth 64)))
                        MLIROp.FuncOp(
                            FuncCallIndirect(
                                [
                                    {
                                        SSA = V(33, 0)
                                        Type = TInt(IntWidth 64)
                                    }
                                ],
                                loaded.SSA,
                                [
                                    {
                                        SSA = V(32, 0)
                                        Type = TInt(IntWidth 64)
                                    }
                                ]
                            )
                        )
                        MLIROp.FuncOp(
                            Return
                                [
                                    {
                                        SSA = V(33, 0)
                                        Type = TInt(IntWidth 64)
                                    }
                                ]
                        )
                    ],
                    FuncVisibility.Public
                )
            )
        ]

    let empty = Fidelity.PSG.Revision.empty "entry-storage-unit"

    let program =
        { empty.Emission.Storage.ProgramStorage with
            Entries = Map.ofList [ storage.Identity, storage ]
        }

    let slots =
        { empty.Emission.Storage with
            SlotAuthorities = Set.singleton (id 6)
            ProgramStorage = program
        }

    let emission =
        { empty.Emission with
            Boundary = boundary
            Storage = slots
        }

    let revision = { empty with Emission = emission }

    let catalog: Core.Types.WitnessArtifacts.Catalog =
        {
            Scope = Alex.Correspondence.beginWholeGraphWitness revision
            RunLabel = Guid.NewGuid()
            Emissions = []
            Activation = Core.Types.WitnessArtifacts.CheckedProgramStartup
            Units = []
            Regions = []
            Proof = None
        }

    {
        Operations = operations
        PointerBits = Ok 64
        ModuleName = None
        Text = Available ""
        WritableStorage = [ "entrySlot", storage ]
        Catalog = Some catalog
    }

[<Fact>]
let ``native entry slot target preserves typed value through stock pointer lowering`` () =
    let realized =
        BackEnd.LLVM.Lowering.realizeEntryStorage (context "unused") (entryStorageInput ())
        |> good

    Assert.Contains("llvm.store", (Alex.Tests.Fixtures.renderBackendText realized))
    Assert.Contains("llvm.load", (Alex.Tests.Fixtures.renderBackendText realized))
    Assert.Contains("builtin.unrealized_conversion_cast", (Alex.Tests.Fixtures.renderBackendText realized))
    Assert.DoesNotContain("__clef_native_entry_slot_", (Alex.Tests.Fixtures.renderBackendText realized))
    Assert.DoesNotContain("memref<", (Alex.Tests.Fixtures.renderBackendText realized))
    let directory = temporary "entry-storage"

    let source, output =
        Path.Combine(directory, "target.mlir"), Path.Combine(directory, "target.ll")

    File.WriteAllText(source, (Alex.Tests.Fixtures.renderBackendText realized))

    BackEnd.LLVM.Lowering.lowerToLLVM source output "x86_64-unknown-linux-gnu" (Some 64)
    |> good

    let llvm = File.ReadAllText output
    Assert.Contains("store ptr @labs", llvm)
    Assert.Contains("load ptr", llvm)
    Assert.DoesNotContain("inttoptr", llvm)
    Assert.DoesNotContain("ptrtoint", llvm)

[<Theory>]
[<InlineData("withdrawal", "source inventory and typed slot declarations disagree")>]
[<InlineData("initializer", "exactly one source initializer store")>]
[<InlineData("entry", "a reload lost its exact slot, entry transport or native signature")>]
[<InlineData("signature", "typed storage signature differs")>]
[<InlineData("escape", "escaped compiler storage placeholder")>]
[<InlineData("solver", "native storage placeholder occurs inside a solver container")>]
let ``native entry slot target refuses incomplete or escaped typed account`` defect reason =
    let input = entryStorageInput ()

    let rec change operation =
        match operation, defect with
        | MLIROp.NativeEntrySlotDecl _, "withdrawal"
        | MLIROp.NativeEntrySlotStore _, "withdrawal"
        | MLIROp.NativeEntrySlotLoad _, "withdrawal"
        | MLIROp.NativeEntrySlotStore _, "initializer" -> []
        | MLIROp.NativeEntrySlotLoad(identity, _, source, result), "entry" ->
            [ MLIROp.NativeEntrySlotLoad(identity, Fidelity.PSG.NodeId 99, source, result) ]
        | MLIROp.NativeEntrySlotDecl(name, storage, entry, _), "signature" ->
            [ MLIROp.NativeEntrySlotDecl(name, storage, entry, TFunc([], [])) ]
        | MLIROp.FuncOp(FuncDef(name, args, results, body, visibility)), _ ->
            [
                MLIROp.FuncOp(FuncDef(name, args, results, List.collect change body, visibility))
            ]
        | _ -> [ operation ]

    let operations = input.Operations |> List.collect change

    let operations =
        if defect = "escape" then
            MLIROp.FuncOp(FuncCall([], "__clef_native_entry_slot_store_6", []))
            :: operations
        else
            operations

    let input =
        if defect = "solver" then
            { input with
                Operations = [ MLIROp.SMTOp(SMTSolver operations) ]
                WritableStorage = []
            }
        else
            { input with Operations = operations }

    match BackEnd.LLVM.Lowering.realizeEntryStorage (context "unused") input with
    | Error actual -> Assert.Contains(reason, actual)
    | Ok _ -> failwithf "Incomplete target entry storage was admitted: %s" defect

let private checkLoading boundary ctx =
    let owner =
        typeof<BackEndInput>.Assembly.GetType("BackEnd.LLVM.BoundaryAdmission", true)

    let check =
        owner.GetMethod(
            "validateLoading",
            System.Reflection.BindingFlags.Static
            ||| System.Reflection.BindingFlags.NonPublic
            ||| System.Reflection.BindingFlags.Public
        )

    Assert.NotNull check
    check.Invoke(null, [| box boundary; box ctx |]) :?> Result<unit, string>

[<Fact>]
let ``boundary entry loading matches Console libc and admits formation without invoke`` () =
    let boundary = loadingFixture ()
    checkLoading boundary (context "unused") |> good
    checkLoading { boundary with Calls = Map.empty } (context "unused") |> good

    checkLoading
        { boundary with
            Entries = Map.empty
            Calls = Map.empty
            Loading = None
        }
        (context "unused")
    |> good

[<Theory>]
[<InlineData("loading", "source loading account is absent")>]
[<InlineData("provenance", "incomplete identity, version, source or selector")>]
[<InlineData("library", "custom import library differs")>]
[<InlineData("policy", "load, residence, unloading or exported-library policy")>]
[<InlineData("mode", "not a process executable")>]
[<InlineData("target", "actual target/runtime")>]
[<InlineData("formation", "formation/loading/transport account")>]
[<InlineData("import", "exact declared import")>]
[<InlineData("entry", "entry/import/callee transport account")>]
[<InlineData("callee", "entry/import/callee transport account")>]
let ``boundary entry loading refuses withdrawn or incompatible current account`` variant reason =
    let boundary = loadingFixture ()
    let loading = boundary.Loading.Value
    let entry = boundary.Entries[Fidelity.PSG.NodeId 1]

    let boundary, ctx =
        match variant with
        | "loading" -> { boundary with Loading = None }, context "unused"
        | "provenance" ->
            { boundary with
                Loading =
                    Some
                        { loading with
                            Contract = { loading.Contract with Version = "" }
                        }
            },
            context "unused"
        | "library" ->
            { boundary with
                Loading =
                    Some
                        { loading with
                            Contract =
                                { loading.Contract with
                                    Library = "other"
                                }
                        }
            },
            context "unused"
        | "policy" ->
            { boundary with
                Loading =
                    Some
                        { loading with
                            Contract =
                                { loading.Contract with
                                    Unloading = "Allowed"
                                }
                        }
            },
            context "unused"
        | "mode" ->
            boundary,
            { context "unused" with
                DeploymentMode = Core.Types.Dialects.DeploymentMode.Library
            }
        | "target" ->
            boundary,
            { context "unused" with
                PlatformOS = Some "other"
            }
        | "formation" ->
            { boundary with
                Entries =
                    boundary.Entries.Add(
                        entry.Formation,
                        { entry with
                            Loading = Fidelity.PSG.NodeId 99
                        }
                    )
            },
            context "unused"
        | "import" ->
            { boundary with
                Entries =
                    boundary.Entries.Add(
                        entry.Formation,
                        { entry with
                            Declaration = Fidelity.PSG.NodeId 99
                        }
                    )
            },
            context "unused"
        | "entry" -> { boundary with Entries = Map.empty }, context "unused"
        | _ ->
            { boundary with
                Entries =
                    boundary.Entries.Add(
                        entry.Formation,
                        { entry with
                            Transport = Set.singleton entry.Formation
                        }
                    )
            },
            context "unused"

    match checkLoading boundary ctx with
    | Error message -> Assert.Contains(reason, message)
    | Ok() -> failwithf "Incompatible loading account was admitted: %s" variant

let private customArchive library : Core.Types.Pipeline.NativeArchiveInput =
    // Loading admission consumes a stipulated receipt; Codegen owns byte validation.
    {
        Library = library
        Path = System.IO.Path.GetFullPath(__SOURCE_DIRECTORY__ + "/../../artifacts/libcall_twice.a")
        Sha256 = "fixture-explicit-archive-digest"
    }

[<Fact>]
let ``custom scalar library loading requires its exact declaration and actual link library`` () =
    let original = loadingFixture ()
    let library = "call_twice"
    let loading = original.Loading.Value

    let boundary =
        { original with
            Loading =
                Some
                    { loading with
                        Contract =
                            { loading.Contract with
                                Library = library
                            }
                    }
            Imports =
                original.Imports
                |> Map.map (fun _ imported -> { imported with Library = library })
            Entries = Map.empty
            Calls = Map.empty
        }

    checkLoading
        boundary
        { context "unused" with
            ExternLibraries = Set.singleton library
            NativeLink =
                { Core.Types.Pipeline.NativeLinkOptions.Empty with
                    Archives = [ customArchive library ]
                }
        }
    |> good

[<Theory>]
[<InlineData("loading", "source loading account is absent")>]
[<InlineData("declared-library", "custom import library differs")>]
[<InlineData("linked-library", "custom import library differs")>]
[<InlineData("archive", "no exact explicitly selected static archive input")>]
[<InlineData("archive-library", "explicit archive differs")>]
let ``custom scalar library loading refuses missing or mismatched declaration and link inputs`` variant reason =
    let original = loadingFixture ()
    let library = "call_twice"
    let loading = original.Loading.Value

    let boundary =
        { original with
            Loading =
                Some
                    { loading with
                        Contract =
                            { loading.Contract with
                                Library = library
                            }
                    }
            Imports =
                original.Imports
                |> Map.map (fun _ imported -> { imported with Library = library })
            Entries = Map.empty
            Calls = Map.empty
        }

    let boundary, libraries =
        match variant with
        | "loading" -> { boundary with Loading = None }, Set.singleton library
        | "declared-library" ->
            { boundary with
                Loading =
                    Some
                        { loading with
                            Contract =
                                { loading.Contract with
                                    Library = "other_library"
                                }
                        }
            },
            Set.singleton library
        | "linked-library" -> boundary, Set.empty
        | _ -> boundary, Set.singleton library

    let archives =
        match variant with
        | "archive" -> []
        | "archive-library" -> [ customArchive "other_library" ]
        | _ -> [ customArchive library ]

    match
        checkLoading
            boundary
            { context "unused" with
                ExternLibraries = libraries
                NativeLink =
                    { Core.Types.Pipeline.NativeLinkOptions.Empty with
                        Archives = archives
                    }
            }
    with
    | Error actual -> Assert.Contains(reason, actual)
    | Ok() -> failwithf "Custom library loading bypassed exact declaration/link correspondence: %s" variant

let private loadingInput boundary catalogPresent =
    let revision =
        { Fidelity.PSG.Revision.empty "loading-admission-only" with
            Emission =
                { (Fidelity.PSG.Revision.empty "loading-admission-only").Emission with
                    Boundary = boundary
                }
        }

    let catalog: Core.Types.WitnessArtifacts.Catalog =
        {
            Scope = Alex.Correspondence.beginWholeGraphWitness revision
            RunLabel = Guid.NewGuid()
            Emissions = []
            Activation = Core.Types.WitnessArtifacts.CheckedProgramStartup
            Units = []
            Regions = []
            Proof = None
        }

    let imported = boundary.Imports[Fidelity.PSG.NodeId 2]

    {
        Operations =
            (boundary.Imports.Values
             |> Seq.map (fun imported -> MLIROp.FuncOp(BoundaryFuncDecl(imported, BoundaryAbi.parameters imported |> good, BoundaryAbi.results imported |> good)))
             |> Seq.toList)
            @ [
                MLIROp.FuncOp(
                    FuncConstant(V(1, 0), imported.Symbol, TFunc([ TInt(IntWidth 64) ], [ TInt(IntWidth 64) ]))
                )
            ]
        PointerBits = Ok 64
        ModuleName = None
        Text = Available ""
        WritableStorage = []
        Catalog = if catalogPresent then Some catalog else None
    }

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``boundary entry production admission refuses imported constant without source entry`` catalogPresent =
    let boundary =
        { loadingFixture () with
            Entries = Map.empty
            Calls = Map.empty
        }

    match BackEnd.LLVM.BoundaryAdmission.validate (loadingInput boundary catalogPresent) (context "unused") with
    | Error reason ->
        Assert.Contains(
            (if catalogPresent then
                 "source-issued entry account"
             else
                 "current source catalog"),
            reason
        )
    | Ok() -> failwith "An imported native constant bypassed source entry/loading admission"

[<Fact>]
let ``boundary entry production admission requires the exact imported identity`` () =
    let boundary = loadingFixture ()

    BackEnd.LLVM.BoundaryAdmission.validate (loadingInput boundary true) (context "unused")
    |> good

    let imported = boundary.Imports[Fidelity.PSG.NodeId 2]

    let other =
        { imported with
            Identity = Fidelity.PSG.NodeId 14
            Binding = Fidelity.PSG.NodeId 15
            Symbol = "other"
        }

    let entry = boundary.Entries[Fidelity.PSG.NodeId 1]

    let unrelated =
        { boundary with
            Imports = boundary.Imports.Add(other.Identity, other)
            Entries =
                Map.ofList
                    [
                        entry.Formation,
                        { entry with
                            Import = other.Identity
                            Declaration = other.Binding
                        }
                    ]
            Calls = Map.empty
        }

    match BackEnd.LLVM.BoundaryAdmission.validate (loadingInput unrelated true) (context "unused") with
    | Error reason -> Assert.Contains("source-issued entry account for its exact import", reason)
    | Ok() -> failwith "An unrelated source entry masked the emitted import's missing account"

let private witness graph =
    // Published once: the source proof and the witnessing receive this revision.
    let revision=Fixtures.publish graph
    let source=Core.ProofDispatch.dischargeSource revision None |> good
    let input,_=Fixtures.witness revision Core.Types.Dialects.CPU None Set.empty (Some source) |> good
    let catalog=input.Catalog.Value
    let proof=catalog.Proof.Value
    let mlir=Core.ProofDispatch.dischargeMlir proof None |> good
    {input with Catalog=Some {catalog with Proof=Some {proof with Mlir=Some mlir}}}

let private sample=lazy (
    let sample=Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__,"../../samples/console/FidelityHelloWorld/01_HelloWorldDirect/HelloWorld.fidproj"))
    let directory=temporary "portable-hello-source"
    let platform=Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__,"../../../Fidelity.Platform/Profiles/Linux_x86_64_Default/Fidelity.Platform.fidproj"))
    let source=Path.Combine(Path.GetDirectoryName sample,"HelloWorld.fs")
    File.Copy(source,Path.Combine(directory,"HelloWorld.fs"))
    let path=Path.Combine(directory,"HelloWorld.fidproj")
    File.WriteAllText(path,File.ReadAllText(sample).Replace("/home/hhh/repos/Fidelity.Platform/Profiles/Linux_x86_64_Default/Fidelity.Platform.fidproj",platform.Replace('\\','/')))
    let checkedProject=Clef.Compiler.Project.ProjectChecker.checkProject path |> good
    let graph=checkedProject.CheckResult.Graph
    graph,witness graph)

let private checkProgram body =
    let source="module ArtifactFixture\n[<EntryPoint>]\nlet main _ =\n"+body
    let checkedSource=MemoryWitnessTests.checkMemoryProgram source "artifact-source.clef"
    let errors=checkedSource.Diagnostics |> List.filter (fun diagnostic ->
        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.Empty errors
    checkedSource.Graph,witness checkedSource.Graph

let private scalar=lazy(checkProgram "    7\n")

let private checkedText = lazy (
    checkProgram
        "    let bytes = [| 65; 0; 66 |]\n    let result = String.tryFromBytes bytes\n    match result with\n    | ValueSome text -> String.length text\n    | ValueNone -> 0\n")

let private checkedTextConsumption = lazy (
    let _, witnessed = checkedText.Value
    let revision = Alex.Correspondence.graph witnessed.Catalog.Value.Scope
    let source = witnessed.Catalog.Value.Proof.Value.Source.Value
    let selected = Core.Witnessing.witnessSelective revision Core.Types.Dialects.CPU None (Some source) None
                   |> Result.mapError _.Reason |> good
    let input = selected.Outcome.Input
    let catalog = input.Catalog.Value
    let proof = catalog.Proof.Value
    let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
    { input with Catalog = Some { catalog with Proof = Some { proof with Mlir = Some mlir } } })

[<Fact>]
let ``checked text retains every admitted memory claim in current region validity`` () =
    let input = checkedTextConsumption.Value
    let required, consumed = BackEnd.LLVM.ArtifactProof.checkedTextConsumption input |> good
    let expected = BackEnd.LLVM.EnvironmentArtifacts.prepareCheckedText input |> good |> Option.get
                   |> BackEnd.LLVM.EnvironmentArtifacts.checkedTextClaims
    Assert.Equal(10, expected.Count)
    Assert.Equal<Fidelity.PSG.ObligationInfo list>(expected.Values |> Seq.toList, required)
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let proofs = Core.WitnessArtifacts.finalizeConsumedProofsWithMemoryClaims required consumed catalog |> good
    let rows = proofs.Values |> Seq.collect id |> Seq.toList
    Assert.Equal<string list>(required |> List.map _.Id |> List.sort, rows |> List.map _.Claim.Identity |> List.sort)
    for row in rows do
        Assert.False(row.Claim.Reusable)
        Assert.Equal("true", row.Claim.Premises)
        Assert.Equal(Alex.Traversal.SMTTransfer.transfer [expected[row.Claim.Identity]] |> good, row.Claim.Proposition)
        let citizen = revision.CurrentClaims |> Map.toList |> List.filter (fun (_, info) -> info = expected[row.Claim.Identity]) |> Assert.Single |> fst
        Assert.Equal<Fidelity.PSG.NodeId list>(
            revision.ObligationSources[citizen] |> List.collect id, row.Claim.Participants |> List.map _.Node)
        Assert.Equal(64, row.Validity.Length)
    Assert.Equal<Map<string, Core.Types.WitnessArtifacts.ProofConsumption list>>(
        proofs, Core.WitnessArtifacts.finalizeConsumedProofsWithMemoryClaims required consumed catalog |> good)

[<Theory>]
[<InlineData("missing", "admitted memory claims differ from the complete consumed solver census")>]
[<InlineData("stale", "memory claim differs from its unique current required citizen")>]
[<InlineData("support", "memory claim lost its exact current ground body or ordered source support")>]
[<InlineData("stored", "stored region claim account is missing, changed or extra")>]
[<InlineData("outcome", "PSG discharge evidence differs from the exact required queries and outcomes")>]
let ``checked text refuses missing or stale memory consumption attribution`` defect expected =
    let input = checkedTextConsumption.Value
    let required, consumed = BackEnd.LLVM.ArtifactProof.checkedTextConsumption input |> good
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let first = List.head required
    let current = revision.CurrentClaims |> Map.toList |> List.filter (fun (_, info) -> info = first) |> Assert.Single |> fst
    let required, consumed, catalog =
        match defect with
        | "missing" -> required, List.tail consumed, catalog
        | "stale" ->
            let replace info = if info = first then { info with Source = info.Source + "-stale" } else info
            List.map replace required, List.map replace consumed, catalog
        | "support" ->
            let changed = { revision with ObligationSources = revision.ObligationSources.Remove current }
            let scope = Alex.Correspondence.beginWholeGraphWitness changed
            required, consumed, { catalog with Scope = scope }
        | "stored" ->
            let retained = Core.WitnessArtifacts.finalizeConsumedProofsWithMemoryClaims required consumed catalog |> good
            let regions = catalog.Regions |> List.map (fun region ->
                { region with ConsumedClaims = retained[region.Region.Identity] |> List.map _.Claim })
            required, consumed, { catalog with Regions = regions }
        | _ ->
            let proof = catalog.Proof.Value
            let source = proof.Source.Value
            let outcomes = source.Evidence.Outcomes |> List.map (fun outcome ->
                if outcome.Anchor = first.Id then { outcome with Verdict = "sat" } else outcome)
            let source = Core.Types.WitnessArtifacts.SourceProofReceipt(
                source.Revision, source.Obligations, source.Query, { source.Evidence with Outcomes = outcomes }, source.Premises, source.NonVacuity)
            required, consumed, { catalog with Proof = Some { proof with Source = Some source } }
    match Core.WitnessArtifacts.finalizeConsumedProofsWithMemoryClaims required consumed catalog with
    | Error reason -> Assert.Contains(expected, reason)
    | Ok _ -> failwith "Incomplete or stale checked-text memory attribution was accepted"

[<Fact>]
let ``checked text preserves its native outcome and defers its exact snapshot validator`` () =
    let _, input = checkedText.Value
    let revision = Alex.Correspondence.graph input.Catalog.Value.Scope
    Assert.Empty(Fidelity.PSG.Integrity.check revision)
    let validation =
        revision.Emission.Memory.Operations.Values
        |> Seq.choose (function Fidelity.PSG.MemoryWitnessOperation.Utf8Validation value -> Some value | _ -> None)
        |> Assert.Single
    let operations = OperationStructure.flatten input.Operations
    Assert.Single(operations |> List.filter (function Utf8Validate(site,_,_) -> site=validation.Site | _ -> false)) |> ignore
    Assert.Single(operations |> List.filter (function Utf8SnapshotRetire(site,_) -> site=validation.Construction.Retirement | _ -> false)) |> ignore
    Assert.Equal(NeedsTargetRealization,input.Text)
    let text=BackEnd.LLVM.Lowering.renderTargetModule (context "unused") input input.Operations |> good
    Assert.Contains("scf.for",text)
    Assert.Contains("memref.dim",text)
    let typ=revision.Emission.Numeric.SourceTypes[validation.Construction.Owner]
    match revision.Emission.Numeric.Layouts[typ] with
    | Fidelity.PSG.SettledLayout.Union(cases,Some offset,Some size,Some alignment) ->
        Assert.Equal(2,cases.Length)
        Assert.True(offset>0 && size>offset && alignment>0)
        for site in [validation.Construction.Success;validation.Construction.Failure] do
            let emission = input.Catalog.Value.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id=site) |> Assert.Single
            let result =
                match emission.Result with
                | Alex.Traversal.TransferTypes.TRValue value -> value
                | other -> failwithf "Checked native case lost its actual witnessed result: %A" other
            let expected=MemRefOp(Alloca(result.SSA,TMemRefStatic(size,TInt(IntWidth 8)),Some alignment))
            Assert.Contains(expected,emission.InlineOps)
            Assert.True(List.contains expected operations,"Each native case must consume its exact source-issued stack size and alignment")
    | other -> failwithf "Native checked-text outcome lacks its held union layout: %A" other

[<Theory>]
[<InlineData("validator", "exact current validator and retirement operations")>]
[<InlineData("retirement", "exact current validator and retirement operations")>]
[<InlineData("snapshot", "exact private snapshot and validator contract")>]
[<InlineData("decision", "exact validation outcome")>]
[<InlineData("success-storage", "exact source-authorized checked native-case storage")>]
[<InlineData("failure-storage", "exact source-authorized checked native-case storage")>]
let ``checked text refuses withdrawn or rebound published construction evidence`` defect expected =
    let _, input = checkedText.Value
    let revision=Alex.Correspondence.graph input.Catalog.Value.Scope
    let operations=revision.Emission.Memory.Operations
    let validation=
        operations.Values |> Seq.choose (function Fidelity.PSG.MemoryWitnessOperation.Utf8Validation value -> Some value | _ -> None)
        |> Assert.Single
    let construction=validation.Construction
    let altered=
        match defect with
        | "validator" -> operations.Remove validation.Site
        | "retirement" -> operations.Remove construction.Retirement
        | "success-storage" -> operations.Remove construction.Success
        | "failure-storage" -> operations.Remove construction.Failure
        | other ->
            let construction=
                if other="snapshot" then {construction with Snapshot=construction.Input}
                else {construction with Decision=construction.Owner}
            operations.Add(validation.Site,Fidelity.PSG.MemoryWitnessOperation.Utf8Validation {validation with Construction=construction})
    let changed={revision with Emission={revision.Emission with Memory={revision.Emission.Memory with Operations=altered}}}
    let failures=Fidelity.PSG.Integrity.check changed
    Assert.NotEmpty failures
    Assert.Contains(expected,Fidelity.PSG.Integrity.describe failures)

[<Theory>]
[<InlineData("missing", "Checked text requires one exact current witness occurrence receipt.")>]
[<InlineData("duplicate", "Checked text requires one exact current witness occurrence receipt.")>]
[<InlineData("run", "Checked text witness occurrence receipt has a stale or different scope/path.")>]
[<InlineData("path", "Checked text witness occurrence receipt has a stale or different scope/path.")>]
[<InlineData("result", "Checked text witness occurrence has no assigned value result.")>]
[<InlineData("type", "Checked text outcome occurrence has a different assigned type.")>]
let ``checked text requires its exact current physical occurrence result`` defect expected =
    let _, input = checkedText.Value
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let validation =
        revision.Emission.Memory.Operations.Values
        |> Seq.choose (function Fidelity.PSG.MemoryWitnessOperation.Utf8Validation row -> Some row | _ -> None)
        |> Assert.Single
    let site = validation.Construction.Success
    let receipt = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id=site) |> Assert.Single
    let altered =
        match defect with
        | "run" -> {receipt with Occurrence={receipt.Occurrence with Scope=Alex.Correspondence.beginWholeGraphWitness { revision with DeclarationRoots = [] }}}
        | "path" -> {receipt with Occurrence={receipt.Occurrence with Path=[]}}
        | "result" -> {receipt with Result=Alex.Traversal.TransferTypes.TRVoid}
        | "type" ->
            match receipt.Result with
            | Alex.Traversal.TransferTypes.TRValue value ->
                {receipt with Result=Alex.Traversal.TransferTypes.TRValue {value with Type=TIndex}}
            | other -> failwithf "Checked constructor has no actual value: %A" other
        | _ -> receipt
    let remaining = catalog.Emissions |> List.filter (fun row -> row.Occurrence.Focus.Id<>site)
    let rows =
        match defect with
        | "missing" -> remaining
        | "duplicate" -> receipt::receipt::remaining
        | _ -> altered::remaining
    let changed = {input with Catalog=Some {catalog with Emissions=rows}}
    match BackEnd.LLVM.EnvironmentArtifacts.prepareCheckedText changed with
    | Error msg -> Assert.Contains(expected, msg)
    | Ok _ -> failwith "Expected prepareCheckedText to fail"

let private withCheckedTextLowering name input action =
    let plan = BackEnd.LLVM.EnvironmentArtifacts.prepareCheckedText input |> good |> Option.defaultWith(fun () -> failwith "Missing checked-text plan")
    let directory=Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__,"../../artifacts/ffi-utf8-20261016",name,Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory directory |> ignore
    try
        let mlir,llvm = Path.Combine(directory,"input.mlir"),Path.Combine(directory,"input.ll")
        BackEnd.LLVM.Lowering.renderTargetModule (context "unused") input input.Operations |> good
        |> fun text -> File.WriteAllText(mlir,text)
        BackEnd.LLVM.Lowering.lowerToLLVM mlir llvm "x86_64-unknown-linux-gnu" (Some 64) |> good
        let assemble (name: string) (text: string) =
            let source,bitcode=Path.Combine(directory,name+".ll"),Path.Combine(directory,name+".bc")
            File.WriteAllText(source,text)
            Composer.Hosting.ManagedTools.withOwner(fun owner ->
                let result=Composer.Hosting.Tool.runSynchronously owner
                               (Composer.Hosting.ToolRequest.create "opt" ["-mtriple=x86_64-unknown-linux-gnu";"-passes=no-op-module";source;"-o";bitcode]) |> good
                Assert.Equal(0,result.ExitCode)
                Ok ()) |> good
            bitcode
        let text=File.ReadAllText llvm
        action plan text assemble
    finally Directory.Delete(directory,true)

let private withOneByteCheckedText value action =
    let _,input = checkProgram (sprintf "    let bytes = [| %d |]\n    let result = String.tryFromBytes bytes\n    match result with\n    | ValueSome text -> 7\n    | ValueNone -> 17\n" value)
    withCheckedTextLowering "single-byte-tests" input action

// Permission is read from an actual project by its existing source owner. The
// fixture never constructs the private path/hash/policy permission tuple.
let private withReturnedCheckedText bytes action =
    let runtime=Path.GetDirectoryName(System.Reflection.Assembly.GetExecutingAssembly().Location)
    for assembly in [typeof<Fidelity.PSG.Revision>.Assembly;typeof<PlatformContext>.Assembly;typeof<MLIROp>.Assembly;typeof<BackEndInput>.Assembly] do
        Assert.Equal(Path.Combine(runtime,assembly.GetName().Name+".dll"),assembly.Location)
        printfn "RETURNED_LOADED %s %s" (File.ReadAllBytes assembly.Location |> SHA256.HashData |> Convert.ToHexString) assembly.Location
    let directory=Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__,"../../artifacts/ffi-utf8-20261016/returned-consumer/tests",Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory directory |> ignore
    let platform="""module CheckedAuthority
type WidthDeclaration = { Name: string; Bits: int }
type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }
type TargetCore = { Arch: string; Os: string; Runtime: string; Triple: string; Widths: WidthDeclaration array; Representations: Representation array }
type MemorySpace = { Name: string; Kind: string; Capacity: int; Alignment: int; Granularity: int; Growth: string; Access: string; Base: int option }
type ProgramLifetimeSpaces = { Immutable: string; Mutable: string option }
type PlatformDescription = { Id: string; Core: TargetCore option; Spaces: MemorySpace array; ProgramLifetime: ProgramLifetimeSpaces option }
let rodata = { Name="rodata"; Kind="rodata"; Capacity=4096; Alignment=16; Granularity=16; Growth="fixed"; Access="r"; Base=None }
let stack = { Name="stack"; Kind="stack"; Capacity=4096; Alignment=16; Granularity=16; Growth="down"; Access="rw"; Base=None }
let heap = { Name="checked-heap"; Kind="heap"; Capacity=4096; Alignment=16; Granularity=16; Growth="dynamic"; Access="rw"; Base=None }
let description = { Id="checked-return-test"
                    Core=Some { Arch="x86_64"; Os="linux"; Runtime="libc"; Triple="x86_64-unknown-linux-gnu"; Widths=[| { Name="Pointer"; Bits=64 }; { Name="Register"; Bits=64 } |]; Representations=[| { Name="octet"; Capability="native"; Family="uint"; Bits=8; MinMagnitude="0"; MaxMagnitude="255"; Boundary="wrap" }; { Name="signed32"; Capability="native"; Family="int"; Bits=32; MinMagnitude="-2147483648"; MaxMagnitude="2147483647"; Boundary="wrap" }; { Name="signed64"; Capability="native"; Family="int"; Bits=64; MinMagnitude="-9223372036854775808"; MaxMagnitude="9223372036854775807"; Boundary="wrap" }; { Name="unsigned32"; Capability="native"; Family="uint"; Bits=32; MinMagnitude="0"; MaxMagnitude="4294967295"; Boundary="wrap" }; { Name="unsigned64"; Capability="native"; Family="uint"; Bits=64; MinMagnitude="0"; MaxMagnitude="18446744073709551615"; Boundary="wrap" } |] }
                    Spaces=[| rodata; stack; heap |]; ProgramLifetime=Some { Immutable="rodata"; Mutable=None } }
"""
    let project="""[package]
name="ReturnedCheckedText"
version="0.1.0"
[compilation]
target="cpu"
memory_model="standard"
[build]
output_kind="console"
sources=["Platform.clef", "Main.clef"]
[platform]
description="CheckedAuthority.description"
runtime_model="libc"
os="linux"
arch="x86_64"
[link]
libraries=["c"]
"""
    try
        File.WriteAllText(Path.Combine(directory,"Platform.clef"),platform)
        File.WriteAllText(Path.Combine(directory,"Main.clef"),sprintf "module ReturnedCheckedText\nlet checked () = String.tryFromBytes [| %s |]\n[<EntryPoint>]\nlet main _ =\n    match checked () with\n    | ValueSome text -> String.length text\n    | ValueNone -> 17\n" bytes)
        let path=Path.Combine(directory,"ReturnedCheckedText.fidproj")
        File.WriteAllText(path,project)
        let checkedProject=Clef.Compiler.Project.ProjectChecker.checkProject path |> good
        Assert.False(Clef.Compiler.NativeService.hasErrors checkedProject.CheckResult,sprintf "%A" checkedProject.CheckResult.Diagnostics)
        let input=witness checkedProject.CheckResult.Graph
        withCheckedTextLowering "returned-consumer/lowering" input (fun plan text assemble -> action input plan text assemble)
    finally Directory.Delete(directory,true)

let private returnedConsumptionInput (original:BackEndInput) =
    let source=original.Catalog.Value.Proof.Value.Source.Value
    let selected=Core.Witnessing.witnessSelective source.Revision Core.Types.Dialects.CPU None (Some source) None
                 |> Result.mapError _.Reason |> good
    let input=selected.Outcome.Input
    let catalog=input.Catalog.Value
    let proof=catalog.Proof.Value
    let mlir=Core.ProofDispatch.dischargeMlir proof None |> good
    {input with Catalog=Some {catalog with Proof=Some {proof with Mlir=Some mlir}}}

let private returnedMemoryConsumption = lazy (
    withReturnedCheckedText "65; 0; 66" (fun original _ _ _ -> returnedConsumptionInput original))

let private assertReturnedCompilation (input:BackEndInput) (expectedCount:int option) =
    let catalog=input.Catalog.Value
    let revision=Alex.Correspondence.graph catalog.Scope
    let life=revision.Emission.Memory.Operations.Values |> Seq.choose(function
        | Fidelity.PSG.MemoryWitnessOperation.Utf8Validation row -> row.Construction.Returned
        | _ -> None) |> Assert.Single
    let info=revision.CurrentClaims[life.Capacity]
    let groups=revision.ObligationSources[life.Capacity]
    let common=catalog.Regions |> List.filter(fun row -> row.Region.Flavor=Fidelity.PSG.WitnessRegionKind.Common) |> Assert.Single
    Assert.Contains(groups,fun nodes -> not(common.Region.Members.Contains nodes.Head))
    Assert.Single(groups |> List.filter(fun nodes -> nodes.Head=life.Application)) |> ignore
    let required,consumed=BackEnd.LLVM.ArtifactProof.checkedTextConsumption input |> good
    expectedCount |> Option.iter(fun count -> Assert.Equal(count,required.Length))
    let plan=BackEnd.LLVM.EnvironmentArtifacts.prepareCheckedText input |> good |> Option.get
    Assert.Equal<Set<string>>(BackEnd.LLVM.EnvironmentArtifacts.checkedTextClaims plan |> Map.keys |> Set.ofSeq, required |> List.map _.Id |> Set.ofList)
    let directory=Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__,"../../artifacts/ffi-utf8-20261016/returned-consumer/selective",Guid.NewGuid().ToString("N")))
    Directory.CreateDirectory directory |> ignore
    let output=Path.Combine(directory,"returned")
    let ctx={(context output) with IntermediatesDir=Some(Path.Combine(directory,"regions"));ExternLibraries=Set.singleton "c"}
    let compiled=BackEnd.LLVM.DifferentialRegions.compile None (Path.Combine(directory,"lto-cache")) input ctx |> good
    match compiled.Artifact with
    | NativeBinary path -> Assert.Equal(output,path);Assert.True(File.Exists path)
    | other -> failwithf "Returned fixture did not compile to a verified artifact: %A" other
    let object=compiled.Regions |> List.filter(fun row -> row.Identity=common.Region.Identity) |> Assert.Single
    Assert.Equal(required.Length,object.Proofs.Length)
    let finalized=Core.WitnessArtifacts.finalizeConsumedProofsWithMemoryClaims required consumed catalog |> good
    Assert.Equal<Core.Types.WitnessArtifacts.ProofConsumption list>(finalized[common.Region.Identity],object.Proofs)
    let combined=object.Proofs |> List.filter(fun row -> row.Claim.Identity=info.Id) |> Assert.Single
    Assert.False(combined.Claim.Reusable)
    Assert.Matches("^[A-Fa-f0-9]{64}$",combined.Validity)
    let expected=groups |> List.collect(fun nodes -> nodes |> List.mapi(fun ordinal node ->
        node,(if ordinal=0 then Fidelity.PSG.ParticipantRole.Site else Fidelity.PSG.ParticipantRole.Source),ordinal,nodes.Head))
    let actual=combined.Claim.Participants |> List.map(fun row -> row.Node,row.Role,row.Ordinal,row.Group)
    Assert.Equal<(Fidelity.PSG.NodeId*Fidelity.PSG.ParticipantRole*int*Fidelity.PSG.NodeId) list>(expected,actual)
    let evidence=Directory.GetDirectories(directory,"returned.proof-*") |> Assert.Single
    Assert.True(File.Exists(Path.Combine(evidence,"MemoryMap.vo")))
    let receipt=J.parse(File.ReadAllText(Path.Combine(evidence,"artifact-receipt.json")))
    for stage in ["SourceEvidence";"MlirEvidence"] do
        let outcomes=receipt |> J.field stage |> J.field "Outcomes" |> J.asArray
        for claim in required do
            let outcome=outcomes |> List.filter(fun row -> (row |> J.field "Anchor" |> J.asText)=claim.Id) |> Assert.Single
            Assert.Equal("unsat",outcome |> J.field "Verdict" |> J.asText)
    printfn "RETURNED_SELECTIVE_EVIDENCE %s %s %s" directory compiled.ManifestPath info.Id
    receipt

[<Fact>]
let ``returned checked text selective compilation retains all current memory claims and external support`` () =
    assertReturnedCompilation returnedMemoryConsumption.Value (Some 11) |> ignore

[<Fact>]
let ``returned empty checked text compiles with canonical no backing and refuses physical escapes`` () =
    withReturnedCheckedText "" (fun original plan text assemble ->
        Assert.True(BackEnd.LLVM.EnvironmentArtifacts.checkedTextEmpty plan)
        let bitcode=assemble "empty-normal" text
        let revision=Alex.Correspondence.graph original.Catalog.Value.Scope
        let validation=revision.Emission.Memory.Operations.Values |> Seq.choose(function
            | Fidelity.PSG.MemoryWitnessOperation.Utf8Validation row -> Some row
            | _ -> None) |> Assert.Single
        let capture=Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__,"../../artifacts/ffi-utf8-20261016/returned-consumer/empty-return-followup/current-evidence"))
        Directory.CreateDirectory capture |> ignore
        File.WriteAllText(Path.Combine(capture,"input.ll"),text)
        File.Copy(bitcode,Path.Combine(capture,"input.bc"),true)
        let project=validation.Construction.Returned.Value.Policy.ProjectPath
        for file in [Path.GetFileName project;"Main.clef";"Platform.clef"] do
            File.Copy(Path.Combine(Path.GetDirectoryName project,file),Path.Combine(capture,file),true)
        File.WriteAllText(Path.Combine(capture,"captured-source-project-path.txt"),project)
        printfn "RETURNED_EMPTY_CAPTURE %s" capture
        let normal=BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode bitcode plan |> good
        let returned=normal.Returned.Value
        Assert.Equal(Some 0L,normal.Count)
        Assert.True(normal.Allocation.IsNone)
        Assert.Equal(0L,returned.SnapshotPhysicalBytes)
        Assert.True(returned.HelperFailureFree.IsNone && returned.SomeBackingFree.IsNone)
        Assert.Equal(48L,returned.LogicalMaximumLiveBytes)
        Assert.Equal<int64 list>([56L;56L],returned.CarrierPhysicalBytes)
        let literal=revision.Emission.Memory.Operations.Values |> Seq.choose(function
            | Fidelity.PSG.MemoryWitnessOperation.ArrayLiteral row -> Some row
            | _ -> None) |> Assert.Single
        let sourceAnchors=[literal.Site;validation.Construction.Success;validation.Construction.Failure]
                          |> List.collect(fun site -> revision.Nodes[site].ObligationAnchors) |> Set.ofList
        let sourceClaims=revision.CurrentClaims.Values |> Seq.filter(fun claim ->
            sourceAnchors.Contains claim.Id && match claim.Body with
                                               | Fidelity.PSG.ObligationBody.CapacityFits _ | Fidelity.PSG.ObligationBody.ContinuationLayout _ -> true
                                               | _ -> false) |> Seq.map _.Id |> Set.ofSeq
        let sourceClaims=sourceClaims.Add(revision.CurrentClaims[validation.Construction.Returned.Value.Capacity].Id)
        Assert.Equal<Set<string>>(sourceClaims,BackEnd.LLVM.EnvironmentArtifacts.checkedTextClaims plan |> Map.keys |> Set.ofSeq)
        printfn "RETURNED_EMPTY_REQUIRED_CLAIMS %A" sourceClaims
        let empty=
            match validation.Storage with
            | Fidelity.PSG.MemoryCheckedSnapshotStorage.Empty row -> row
            | _ -> failwith "Missing current empty storage"
        let operation=BackEnd.LLVM.EnvironmentArtifacts.checkedTextEmptyBuffers plan |> Assert.Single
        let count=revision.Emission.Numeric.Values[empty.Count]
        let otherDeclaration=revision.Emission.Numeric.Values.Values |> Seq.choose _.Declaration
                             |> Seq.filter((<>) empty.Declaration) |> Seq.head
        let controlledInput changed=
            let catalog=original.Catalog.Value
            {original with Catalog=Some {catalog with Scope=Alex.Correspondence.beginWholeGraphWitness changed}}
        let target=context "unused"
        let expected=BackEnd.LLVM.Lowering.emptyBufferRenderer target original operation |> good
        // Pure renderer controls over the captured published fields, not a
        // discharged/re-published forged graph or native-admission result.
        let differentCount={revision with Emission={revision.Emission with Numeric={revision.Emission.Numeric with Values=revision.Emission.Numeric.Values.Add(empty.Count,{count with Declaration=Some otherDeclaration})}}}
        Assert.Equal(expected,BackEnd.LLVM.Lowering.emptyBufferRenderer target (controlledInput differentCount) operation |> good)
        printfn "RETURNED_EMPTY_RENDER_CONTROL count-declaration-different ADMITTED"
        let view=
            match revision.Emission.Memory.Operations[validation.Construction.Text] with
            | Fidelity.PSG.MemoryWitnessOperation.StringView row -> row
            | _ -> failwith "Missing current checked view"
        let differentView={revision with Emission={revision.Emission with Memory={revision.Emission.Memory with Operations=revision.Emission.Memory.Operations.Add(view.Site,Fidelity.PSG.MemoryWitnessOperation.StringView {view with Declaration=otherDeclaration})}}}
        match BackEnd.LLVM.Lowering.emptyBufferRenderer target (controlledInput differentView) operation with
        | Error errorMsg ->
            Assert.Equal("LLVM empty checked snapshot: intent lacks its exact current zero-count source storage witness",errorMsg)
            printfn "RETURNED_EMPTY_RENDER_CONTROL view-declaration-different REFUSED %s" errorMsg
        | Ok _ -> failwith "Expected emptyBufferRenderer to reject mismatched view declaration"
        let input=returnedConsumptionInput original
        let receipt=assertReturnedCompilation input None
        let assumptions=receipt |> J.field "Assumptions" |> J.asArray |> List.map J.asText
        Assert.Contains("Canonical empty descriptor: null data fields with zero extent; never dereferenced, freed, compared or foreign-transported; not an absence value.",assumptions)
        let matches (pattern:string) (source:string)=System.Text.RegularExpressions.Regex.Matches(source,pattern) |> Seq.cast<System.Text.RegularExpressions.Match> |> Seq.toList
        let helper=matches ("(?m)^define [^\\n]*@"+System.Text.RegularExpressions.Regex.Escape(normal.Function)+"\\([^\\n]*\\) \\{(?<body>[\\s\\S]*?)^}") text |> Assert.Single |> fun row -> row.Groups["body"]
        let renamed=System.Text.RegularExpressions.Regex.Replace(helper.Value,@"%([0-9]+)","%empty_source_$1") |> fun body -> System.Text.RegularExpressions.Regex.Replace(body,@"(?m)^([0-9]+):","empty_source_$1:")
        let renamedText=text.Replace(helper.Value,renamed)
        BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode (assemble "empty-renamed" renamedText) plan |> good |> ignore
        let returnLine=matches @"(?m)^  ret [^\n]*\r?\n" renamed |> Assert.Single
        let insert instruction=renamedText.Replace(returnLine.Value,instruction+returnLine.Value)
        let stride=matches @"\[1 x i64\] \[i64 1\]" renamedText |> Assert.Single
        let bound=matches @"icmp slt i64 (?<index>%[A-Za-z0-9._]+), 0" renamedText |> Assert.Single
        let seed=matches @"(?m)^  %[A-Za-z0-9._]+ = phi i64[^\n]*\[ 0, %[A-Za-z0-9._]+ \][^\n]*" renamedText |> Assert.Single
        let mutants=[
            "unrelated-null",insert "  %empty_unrelated = icmp eq ptr null, null\n","empty descriptor acquired an unrelated null operand or escape"
            "backing-free",insert "  call void @free(ptr null)\n","empty returned helper acquired a backing release"
            "stride",renamedText.Remove(stride.Index,stride.Length).Insert(stride.Index,"[1 x i64] [i64 2]"),"Some payload is not its exact copied snapshot descriptor"
            "scan-bound",renamedText.Remove(bound.Index,bound.Length).Insert(bound.Index,bound.Value.Replace("icmp slt","icmp sle")),"validator guard no longer bounds its exact snapshot extent"
            "zero-seed",renamedText.Remove(seed.Index,seed.Length).Insert(seed.Index,seed.Value.Replace("[ 0,","[ 1,")),"validator lost its exact zero-based scan cursor" ]
        for defect,changed,reason in mutants do
            let result=BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode (assemble ("empty-"+defect) changed) plan
            match result with
            | Error error -> Assert.Contains(reason,error);printfn "RETURNED_EMPTY_REFUSAL %s %s" defect error
            | Ok _ -> failwithf "Returned empty physical mutation accepted: %s" defect
        let catalog=original.Catalog.Value
        let empty=BackEnd.LLVM.EnvironmentArtifacts.checkedTextEmptyBuffers plan |> Assert.Single
        let emissions=catalog.Emissions |> List.map(fun row -> {row with InlineOps=row.InlineOps |> List.filter((<>) empty);TopLevelOps=row.TopLevelOps |> List.filter((<>) empty)})
        let changed={original with Catalog=Some {catalog with Emissions=emissions}}
        match BackEnd.LLVM.EnvironmentArtifacts.prepareCheckedText changed with
        | Error msg -> Assert.EndsWith("Checked text empty snapshot lost its unique current neutral descriptor intent.", msg)
        | Ok _ -> failwith "Expected prepareCheckedText to fail")

[<Theory>]
[<InlineData("local-static")>]
[<InlineData("missing-application")>]
[<InlineData("unrelated-support")>]
[<InlineData("application-unrelated-support")>]
[<InlineData("outside-common")>]
[<InlineData("different-capacity")>]
let ``returned checked text consumption refuses source support outside its exact published lifetime`` defect =
    let input=returnedMemoryConsumption.Value
    let catalog=input.Catalog.Value
    let revision=Alex.Correspondence.graph catalog.Scope
    let construction =
        revision.Emission.Memory.Operations.Values
        |> Seq.choose(function
            | Fidelity.PSG.MemoryWitnessOperation.Utf8Validation row -> Some row.Construction
            | _ -> None)
        |> Assert.Single
    let life=construction.Returned.Value
    let common=catalog.Regions |> List.filter(fun row -> row.Region.Flavor=Fidelity.PSG.WitnessRegionKind.Common) |> Assert.Single
    let info=revision.CurrentClaims[life.Capacity]
    let groups=revision.ObligationSources[life.Capacity]
    let required,_=BackEnd.LLVM.ArtifactProof.checkedTextConsumption input |> good
    let otherCitizen,other =
        revision.CurrentClaims
        |> Map.toList
        |> List.filter(fun (citizen,claim) ->
            citizen<>life.Capacity && List.contains claim required &&
            (match claim.Body with Fidelity.PSG.ObligationBody.CapacityFits _ -> true | _ -> false))
        |> List.head
    let revision,members,citizen,claim,support=
        match defect with
        | "local-static" -> revision,common.Region.Members,otherCitizen,other,revision.ObligationSources[otherCitizen]@[[life.Space]]
        | "missing-application" -> revision,common.Region.Members,life.Capacity,info,(groups |> List.filter(fun nodes -> nodes.Head<>life.Application))
        | "unrelated-support" | "application-unrelated-support" ->
            Assert.True(common.Region.Members.Contains construction.Input)
            Assert.DoesNotContain<Fidelity.PSG.NodeId>(construction.Input,List.concat groups)
            let support =
                if defect="unrelated-support" then groups@[[construction.Input]]
                else groups |> List.map(fun nodes -> if nodes.Head=life.Application then nodes@[construction.Input] else nodes)
            revision,common.Region.Members,life.Capacity,info,support
        | "outside-common" -> revision,common.Region.Members.Remove life.Application,life.Capacity,info,groups
        | _ ->
            let wrong={other with Body=info.Body}
            {revision with CurrentClaims=revision.CurrentClaims.Add(otherCitizen,wrong)},common.Region.Members,otherCitizen,wrong,groups
    // Pure support gate over the one shared current capture. No fabricated
    // graph discharge, target permission or native artifact is introduced.
    match Core.WitnessArtifacts.validateMemoryClaimSupport revision members citizen claim support with
    | Error reason -> Assert.Equal("Witness checked-text consumption: memory claim lost its exact current ground body or ordered source support",reason)
    | Ok () -> failwithf "Returned support tamper accepted: %s" defect

[<Fact>]
let ``returned capacity support retains current identities but never its own citizen`` () =
    let input=returnedMemoryConsumption.Value
    let catalog=input.Catalog.Value
    let revision=Alex.Correspondence.graph catalog.Scope
    let validation=revision.Emission.Memory.Operations.Values |> Seq.choose(function
        | Fidelity.PSG.MemoryWitnessOperation.Utf8Validation row -> Some row
        | _ -> None) |> Assert.Single
    let life=validation.Construction.Returned.Value
    let common=catalog.Regions |> List.filter(fun row -> row.Region.Flavor=Fidelity.PSG.WitnessRegionKind.Common) |> Assert.Single
    let info=revision.CurrentClaims[life.Capacity]
    let groups=revision.ObligationSources[life.Capacity]
    let check current support=
        Core.WitnessArtifacts.validateMemoryClaimSupport current common.Region.Members life.Capacity info support
    check revision groups |> good |> ignore
    Assert.DoesNotContain<Fidelity.PSG.NodeId>(life.Capacity,List.concat groups)
    Assert.NotEmpty life.Uses
    // Existing published aliases remain valid support after the union.
    let aliases=life.Uses |> List.filter((<>) life.Application)
    Assert.NotEmpty aliases
    check revision (groups@[aliases]) |> good |> ignore
    let reject current support=
        match check current support with
        | Error reason -> Assert.Equal("Witness checked-text consumption: memory claim lost its exact current ground body or ordered source support",reason)
        | Ok () -> failwith "Returned capacity accepted its own citizen or lost required current support"
    let changedLife={life with Uses=life.Uses@[life.Capacity]}
    let changedValidation={validation with Construction={validation.Construction with Returned=Some changedLife}}
    let changed={revision with Emission={revision.Emission with Memory={revision.Emission.Memory with Operations=revision.Emission.Memory.Operations.Add(validation.Site,Fidelity.PSG.MemoryWitnessOperation.Utf8Validation changedValidation)}}}
    // Pure receipt-reader controls: no forged graph is published/discharged.
    reject changed (groups@[[life.Capacity]])
    reject changed (groups |> List.map(fun nodes -> if nodes.Head=life.Application then nodes@[life.Capacity] else nodes))
    for required in [life.Platform;life.Space;life.SomeBackingRetirement;life.SomeCarrierRetirement;life.NoneCarrierRetirement] do
        reject revision (groups |> List.map(List.filter((<>) required)))

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``returned checked text artifact admission separates claims and exact memory extents`` unsupported =
    withReturnedCheckedText "65; 0; 66" (fun input checkedText _ _ ->
        BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore
        if unsupported then
            let revision=Alex.Correspondence.graph input.Catalog.Value.Scope
            let memory=revision.Emission.Memory
            let extent=memory.Operations.Values |> Seq.choose(function
                | Fidelity.PSG.MemoryWitnessOperation.BufferExtent row -> Some row
                | _ -> None) |> Assert.Single
            let lifetime=memory.Operations.Values |> Seq.choose(function
                | Fidelity.PSG.MemoryWitnessOperation.Utf8Validation row -> row.Construction.Returned
                | _ -> None) |> Assert.Single
            let sites=BackEnd.LLVM.EnvironmentArtifacts.checkedTextSites checkedText
            Assert.False(sites.Contains lifetime.NoneUse)
            // Controlled census input only: never publish this extra row or
            // manufacture a proof/current revision for the altered map.
            let extra=Fidelity.PSG.MemoryWitnessOperation.BufferExtent {extent with Site=lifetime.NoneUse}
            let operations=memory.Operations.Add(lifetime.NoneUse,extra)
            match BackEnd.LLVM.ArtifactProof.validateMemoryExtentCensus (Set.ofSeq operations.Keys)
                      (Set.ofSeq revision.Emission.Boundary.StringExtents.Keys) Set.empty sites true with
            | Error msg -> Assert.Equal("Unsupported required artifact family: memory extents outside bounded writes", msg)
            | Ok () -> failwith "Expected validateMemoryExtentCensus to fail")

[<Theory>]
[<InlineData("65; 0; 66")>]
[<InlineData("0")>]
[<InlineData("128")>]
let ``returned checked text composes exact helper descriptors and ordered caller retirement`` bytes =
    withReturnedCheckedText bytes (fun _ plan text assemble ->
        let evidence=BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode (assemble "normal" text) plan |> good
        let returned=evidence.Returned |> Option.defaultWith(fun () -> failwith "Missing returned descriptor and cleanup evidence")
        Assert.NotEqual<string>(evidence.Function,returned.Caller)
        Assert.Equal(2,returned.CarrierPhysicalBytes.Length)
        Assert.True(returned.MaximumPhysicalRequestedBytes<=returned.DeclaredCapacity)
        Assert.Equal(Option.get evidence.Count+int64 evidence.OutcomeBytes,returned.LogicalMaximumLiveBytes))

[<Theory>]
[<InlineData("missing")>]
[<InlineData("different-descriptor")>]
let ``returned checked text refuses withdrawn or rebound caller carrier cleanup`` defect =
    withReturnedCheckedText "65; 0; 66" (fun input _ _ _ ->
        let catalog=input.Catalog.Value
        let revision=Alex.Correspondence.graph catalog.Scope
        let construction=
            revision.Emission.Memory.Operations.Values
            |> Seq.choose(function Fidelity.PSG.MemoryWitnessOperation.Utf8Validation row -> Some row.Construction | _ -> None)
            |> Assert.Single
        let lifetime=construction.Returned.Value
        let cleanup=catalog.Emissions |> List.filter(fun row -> row.Occurrence.Focus.Id=lifetime.SomeCarrierRetirement) |> Assert.Single
        let backing=revision.Emission.Memory.Operations[lifetime.SomeUse]
        let value=
            match backing with
            | Fidelity.PSG.MemoryWitnessOperation.BufferExtent row -> row.Source
            | _ -> failwith "Returned scalar source is not its exact payload length"
        let backingValue=
            let row=catalog.Emissions |> List.filter(fun row -> row.Occurrence.Focus.Id=value) |> Assert.Single
            match row.Result with
            | Alex.Traversal.TransferTypes.TRValue value -> value
            | _ -> failwith "Missing exact payload descriptor"
        let changed=
            if defect="missing" then {cleanup with InlineOps=[];TopLevelOps=[]}
            else
                let rebound=function
                    | MLIROp.MemRefOp(MemRefOp.Dealloc _) -> MLIROp.MemRefOp(MemRefOp.Dealloc(backingValue.SSA,backingValue.Type))
                    | operation -> operation
                {cleanup with InlineOps=List.map rebound cleanup.InlineOps;TopLevelOps=List.map rebound cleanup.TopLevelOps}
        let emissions=catalog.Emissions |> List.map(fun row -> if row.Occurrence.Focus.Id=lifetime.SomeCarrierRetirement then changed else row)
        let altered={input with Catalog=Some {catalog with Emissions=emissions}}
        match BackEnd.LLVM.EnvironmentArtifacts.prepareCheckedText altered with
        | Error msg -> Assert.Contains("Checked text returned cleanup lost its exact assigned descriptor.", msg)
        | Ok _ -> failwith "Expected prepareCheckedText to fail")

[<Theory>]
[<InlineData("helper-free", "returned helper lost its unique failure snapshot free")>]
[<InlineData("backing-free", "returned caller changed its complete free inventory")>]
[<InlineData("early-carrier", "cleanup does not follow scalar extraction")>]
[<InlineData("late-scalar", "cleanup does not follow scalar extraction")>]
[<InlineData("aligned-carrier", "lost its exact allocated carrier frees")>]
[<InlineData("none-backing", "returned helper lost its unique snapshot descriptor store")>]
[<InlineData("none-early-free", "carrier use does not precede its arm retirement")>]
let ``returned checked text refuses compiled descriptor and retirement mutations`` defect expected =
    withReturnedCheckedText "65; 0; 66" (fun _ plan text assemble ->
        let normal=BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode (assemble "normal" text) plan |> good
        let returned=normal.Returned.Value
        let matches pattern text=System.Text.RegularExpressions.Regex.Matches(text,pattern) |> Seq.cast<System.Text.RegularExpressions.Match> |> Seq.toList
        let body symbol=
            matches ("(?m)^define [^\\n]*@"+System.Text.RegularExpressions.Regex.Escape(symbol)+"\\([^\\n]*\\) \\{(?<body>[\\s\\S]*?)^}") text |> Assert.Single
            |> fun found -> found.Groups["body"]
        let helper,caller=body normal.Function,body returned.Caller
        // Numbered LLVM locals cannot move across one another. Name the
        // actual caller values and labels before changing instruction order.
        let callerText=
            if defect="early-carrier" || defect="late-scalar" || defect="none-early-free" then
                System.Text.RegularExpressions.Regex.Replace(caller.Value,@"%([0-9]+)","%retirement_source_$1")
                |> fun text -> System.Text.RegularExpressions.Regex.Replace(text,@"(?m)^([0-9]+):","retirement_source_$1:")
            else caller.Value
        if callerText<>caller.Value then
            BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode
                (assemble "renamed-control" (text.Replace(caller.Value,callerText))) plan |> good |> ignore
        let freePattern="(?m)^  call void @free\\(ptr (?<pointer>%[A-Za-z0-9._]+)\\)\\r?\\n"
        let helperFree=matches freePattern helper.Value |> Assert.Single
        let callerFrees=matches freePattern callerText
        Assert.Equal(3,callerFrees.Length)
        let roles=["backing",returned.SomeBackingFree.Value;"some-carrier",returned.SomeCarrierFree;"none-carrier",returned.NoneCarrierFree] |> List.sortBy snd
        let frees=List.zip (List.map fst roles) callerFrees |> Map.ofList
        let definition operand source=
            matches ("(?m)^  "+System.Text.RegularExpressions.Regex.Escape(operand)+" = [^\\n]*\\r?\\n") source |> Assert.Single
        let field aggregate index name=
            sprintf "  %s = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s, %s\n" name aggregate index
        let operand (row:System.Text.RegularExpressions.Match)=row.Groups["pointer"].Value
        let aggregate (row:System.Text.RegularExpressions.Match)=
            matches @" (?<aggregate>%[A-Za-z0-9._]+), 0\r?\n$" row.Value |> Assert.Single |> fun found -> found.Groups["aggregate"].Value
        let carrier=frees["some-carrier"]
        let backing=frees["backing"]
        let carrierDefinition=definition (operand carrier) callerText
        let backingDefinition=definition (operand backing) callerText
        let payload=aggregate backingDefinition
        let payloadDefinition=definition payload callerText
        let scalar=matches ("(?m)^  %[A-Za-z0-9._]+ = extractvalue [^\\n]* "+System.Text.RegularExpressions.Regex.Escape(payload)+", 3, 0\\r?\\n") callerText |> Assert.Single
        let replace (source:string) (row:System.Text.RegularExpressions.Match) replacement=source.Remove(row.Index,row.Length).Insert(row.Index,replacement)
        let changedHelper,changedCaller=
            match defect with
            | "helper-free" -> replace helper.Value helperFree "",callerText
            | "backing-free" -> helper.Value,replace callerText backing ""
            | "early-carrier" ->
                let moved=carrierDefinition.Value+carrier.Value
                let removed=callerText |> fun source -> replace source carrier "" |> fun source -> replace source carrierDefinition ""
                helper.Value,removed.Insert(payloadDefinition.Index,moved)
            | "late-scalar" ->
                let removed=replace callerText scalar ""
                let insertion=backing.Index+backing.Length-scalar.Length
                helper.Value,removed.Insert(insertion,scalar.Value)
            | "none-early-free" ->
                let tagRead=matches @"(?m)^  (?<value>%[A-Za-z0-9._]+) = load i8, ptr %[A-Za-z0-9._]+, align 1\r?\n" callerText |> List.last
                let noneTest=matches ("(?m)^  %[A-Za-z0-9._]+ = icmp eq i8 "+System.Text.RegularExpressions.Regex.Escape(tagRead.Groups["value"].Value)+", 0\\r?\\n") callerText |> Assert.Single
                // This path already failed the Some test. Keep its None
                // guard true while moving the actual tag read past retirement.
                let constantTest=noneTest.Value.Replace("i8 "+tagRead.Groups["value"].Value+", 0","i8 0, 0")
                let safe=replace callerText noneTest constantTest
                BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode
                    (assemble "none-constant-control" (text.Replace(caller.Value,safe))) plan |> good |> ignore
                let removed=replace safe tagRead ""
                let none=matches freePattern removed |> List.filter(fun row -> operand row=operand frees["none-carrier"]) |> Assert.Single
                helper.Value,removed.Insert(none.Index+none.Length,tagRead.Value)
            | "aligned-carrier" ->
                helper.Value,replace callerText carrierDefinition (System.Text.RegularExpressions.Regex.Replace(carrierDefinition.Value,", 0(\\r?\\n)$",", 1$1"))
            | "none-backing" ->
                // Transport the already retired snapshot through the None
                // descriptor, rather than recalling a callee SSA in the caller.
                let stored=matches @"(?m)^  store \{ ptr, ptr, i64, \[1 x i64\], \[1 x i64\] } (?<snapshot>%[A-Za-z0-9._]+), ptr %[A-Za-z0-9._]+, align 1\r?\n" helper.Value |> Assert.Single
                let noneTag=matches @"(?m)^  store i8 0, ptr (?<pointer>%[A-Za-z0-9._]+), align 1\r?\n" helper.Value |> List.filter(fun row -> row.Index>helperFree.Index) |> Assert.Single
                let prefix="%retirement_mutant_"+Guid.NewGuid().ToString("N")
                let helperAddress=prefix+"_helper"
                let addedHelper=sprintf "  %s = getelementptr i8, ptr %s, i32 8\n  store { ptr, ptr, i64, [1 x i64], [1 x i64] } %s, ptr %s, align 1\n" helperAddress (operand noneTag) stored.Groups["snapshot"].Value helperAddress
                let none=frees["none-carrier"]
                let call=definition (operand none) callerText |> aggregate
                let aligned,address,descriptor,allocated=prefix+"_aligned",prefix+"_address",prefix+"_descriptor",prefix+"_allocated"
                let addedCaller=field call "1" aligned+sprintf "  %s = getelementptr i8, ptr %s, i32 8\n  %s = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %s, align 1\n" address aligned descriptor address+field descriptor "0" allocated+sprintf "  call void @free(ptr %s)\n" allocated
                helper.Value.Insert(noneTag.Index+noneTag.Length,addedHelper),callerText.Insert(none.Index,addedCaller)
            | _ -> failwith "Unknown retirement mutation"
        let changed=text.Replace(helper.Value,changedHelper).Replace(caller.Value,changedCaller)
        Assert.NotEqual<string>(text,changed)
        match BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode (assemble defect changed) plan with
        | Error reason -> Assert.Contains(expected,reason)
        | Ok _ -> failwithf "Compiled retirement mutation was accepted: %s" defect)

[<Theory>]
[<InlineData(65)>]
[<InlineData(0)>]
[<InlineData(128)>]
let ``one byte checked text distinguishes private snapshot allocation from cursor`` value =
    withOneByteCheckedText value (fun plan text assemble ->
        let evidence=BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode (assemble "normal" text) plan |> good
        Assert.True(evidence.Allocation.IsSome && evidence.IndexCell.IsSome)
        Assert.NotEqual(evidence.Allocation,evidence.IndexCell))

// Regex helpers for the mutation theory below: one unique row, or stop.
let private regexEscape (value: string) = System.Text.RegularExpressions.Regex.Escape value
let private oneRow (text: string) pattern =
    System.Text.RegularExpressions.Regex.Matches(text, pattern, System.Text.RegularExpressions.RegexOptions.Multiline)
    |> Seq.cast<System.Text.RegularExpressions.Match> |> Seq.toList |> Assert.Single

// Locate the copy in the lowered text from the published source symbol by data
// flow: address on @symbol -> load -> store -> destination base, and address
// index -> zext -> cursor load -> cell. No allocation shape is assumed. Each
// step must be unique or the test stops here, before any verdict.
let private checkedTextCopyRows plan (text: string) =
    let symbol = (BackEnd.LLVM.EnvironmentArtifacts.checkedTextSources plan |> List.exactlyOne).Symbol
    let sourceAddress = oneRow text (@"^\s*(%[A-Za-z0-9._]+) = getelementptr(?: inbounds)?(?: nuw)? i8, ptr @" + regexEscape symbol + @", i64 (%[A-Za-z0-9._]+)$")
    let read = oneRow text (@"^\s*(%[A-Za-z0-9._]+) = load i8, ptr " + regexEscape (sourceAddress.Groups[1].Value) + @", align 1$")
    let copied = oneRow text (@"^\s*store i8 " + regexEscape (read.Groups[1].Value) + @", ptr (%[A-Za-z0-9._]+), align 1$")
    let destination = oneRow text (@"^\s*" + regexEscape (copied.Groups[1].Value) + @" = getelementptr(?: inbounds)?(?: nuw)? i8, ptr (%[A-Za-z0-9._]+), i64 %[A-Za-z0-9._]+$")
    let cursor = oneRow text (@"^\s*" + regexEscape (sourceAddress.Groups[2].Value) + @" = zext i8 (%[A-Za-z0-9._]+) to i64$")
    let cell = oneRow text (@"^\s*" + regexEscape (cursor.Groups[1].Value) + @" = load i8, ptr (%[A-Za-z0-9._]+), align 1$")
    symbol, sourceAddress, copied, destination.Groups[1].Value, cursor.Groups[1].Value, cell.Groups[1].Value

// Three mutations of the accepted lowering. The unmutated artifact is verified
// first, the mutation must change the text, the mutant must still assemble, and
// the unchanged verifier must refuse it with the specific message.
[<Theory>]
[<InlineData("wrong-byte", "Checked text linker input changed source bytes, mutability or alignment.")>]
[<InlineData("wrong-source", "Checked text copy lost its exact source byte address.")>]
[<InlineData("update-before-store", "Checked text copy changed its initialization/read/write/progress order.")>]
let ``one byte checked text refuses a wrong source byte, a wrong source object and a reordered copy`` defect expected =
    withOneByteCheckedText 128 (fun plan text assemble ->
        BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode (assemble "normal" text) plan |> good |> ignore
        let symbol, sourceAddress, copied, snapshot, cursor, cell = checkedTextCopyRows plan text
        let replaceRow (row: System.Text.RegularExpressions.Match) (replacement: string) =
            text.Remove(row.Index, row.Length).Insert(row.Index, replacement)
        let changed =
            match defect with
            | "wrong-byte" ->
                // The declared global carries another byte; the plan's bytes are unchanged.
                let declaration = oneRow text (@"^@" + regexEscape symbol + @" = private constant \[1 x i8\] c""[^""]*""")
                replaceRow declaration ("@" + symbol + @" = private constant [1 x i8] c""\7F""")
            | "wrong-source" ->
                // The copy reads through the snapshot instead of the source object.
                replaceRow sourceAddress (sourceAddress.Value.Replace("@" + symbol, snapshot))
            | _ ->
                // The cursor update is moved above the snapshot store.
                let increment = oneRow text (@"^\s*(%[A-Za-z0-9._]+) = add i8 " + regexEscape cursor + @", 1$")
                let update = oneRow text (@"^\s*store i8 " + regexEscape (increment.Groups[1].Value) + @", ptr " + regexEscape cell + @", align 1$")
                Assert.True(copied.Index < increment.Index && increment.Index < update.Index)
                let block = text.Substring(increment.Index, update.Index + update.Length - increment.Index) + "\n"
                text.Remove(increment.Index, block.Length).Insert(copied.Index, block)
        Assert.NotEqual<string>(text, changed)
        match BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode (assemble defect changed) plan with
        | Error reason -> Assert.Equal("Checked text lowered correspondence: Environment artifact correspondence: " + expected, reason)
        | Ok _ -> failwithf "%s was accepted" defect)

[<Fact>]
let ``one byte checked text refuses copying into its cursor instead of its snapshot`` () =
    withOneByteCheckedText 128 (fun plan text assemble ->
        let matches pattern=System.Text.RegularExpressions.Regex.Matches(text,pattern) |> Seq.cast<System.Text.RegularExpressions.Match> |> Seq.toList
        let allocations=matches @"(?m)^\s*(%[A-Za-z0-9._]+) = alloca i8, i64 1, align 1$"
        let cursor=(matches @"(?m)^\s*store i8 0, ptr (%[A-Za-z0-9._]+), align 1$")
                   |> List.filter(fun row -> allocations |> List.exists(fun allocation -> allocation.Groups[1].Value=row.Groups[1].Value)) |> Assert.Single
        let cell=cursor.Groups[1].Value
        let allocation=allocations |> List.filter(fun row -> row.Groups[1].Value<>cell) |> Assert.Single
        let snapshot=allocation.Groups[1].Value
        let destinations=(matches (@"(?m)^(\s*(%[A-Za-z0-9._]+) = getelementptr inbounds nuw i8, ptr )"+System.Text.RegularExpressions.Regex.Escape(snapshot) + @"(, i64 %[A-Za-z0-9._]+)$"))
                         |> List.filter(fun row -> System.Text.RegularExpressions.Regex.IsMatch(text,@"(?m)^\s*store i8 %[A-Za-z0-9._]+, ptr "+System.Text.RegularExpressions.Regex.Escape(row.Groups[2].Value) + @", align 1$"))
        let destination=destinations |> Assert.Single
        let changed=text.Remove(destination.Index,destination.Length).Insert(destination.Index,destination.Groups[1].Value+cell+destination.Groups[3].Value)
        match BackEnd.LLVM.EnvironmentArtifacts.verifyCheckedTextBitcode (assemble "cursor-destination" changed) plan with
        | Error reason -> Assert.Equal("Checked text lowered correspondence: Environment artifact correspondence: Checked text copy lost its matching private destination byte address.",reason)
        | Ok _ -> failwith "A copy into the cursor was accepted as the private snapshot")

/// The source owner's exact receiving declarations and Some/None construction
/// are checked through Composer's existing platform fixture, then published.
/// No optional native operation or source fact is manufactured here.
let private publishedOptionalProgramWith transform absence alias present applications =
    let source = """module ReceivingCallback
type Signedness = Signed | Unsigned
type TypeRef = Integer of Signedness * int | Void | Entry of string
type PassBy = | Value
type CallConv = | CDecl
type Transfer = | Undeclared
type ParameterInfo = { Name: string; Type: TypeRef; PassBy: PassBy }
type FunctionDescriptor = { CName: string; Parameters: ParameterInfo array; ReturnType: TypeRef; CallingConvention: CallConv; OwnershipTransfer: Transfer }
type EntrySignature = { Parameters: ParameterInfo array; ReturnType: TypeRef; CallingConvention: CallConv }
type ExternalExecutionHypothesis = { Identity: string; Version: string; Source: string }
type ScopedCallbackDescriptor = { Binding: string; Parameter: string }
type CallbackInvocationContract = { Binding: string; Parameter: int; Signature: EntrySignature; Hypothesis: ExternalExecutionHypothesis; Scope: string }
[<FidelityExtern("c", "consume_callback")>]
let private receive (callback: option<FnPtr<int -> int>>) : unit = NativeDefault.zeroed ()
let receiveDescriptor: Expr<FunctionDescriptor> = <@ { CName = "consume_callback"; Parameters = [| { Name = "callback"; Type = Entry "ReceivingCallback.invocation"; PassBy = Value } |]; ReturnType = Void; CallingConvention = CDecl; OwnershipTransfer = Undeclared } @>
let scope: Expr<ScopedCallbackDescriptor> = <@ { Binding = "ReceivingCallback.receive"; Parameter = "callback" } @>
let invocation: Expr<CallbackInvocationContract> = <@ { Binding = "ReceivingCallback.receive"; Parameter = 0; Signature = { Parameters = [| { Name = "arg0"; Type = Integer (Signed, 64); PassBy = Value } |]; ReturnType = Integer (Signed, 64); CallingConvention = CDecl }; Hypothesis = { Identity = "receiving-test"; Version = "v1"; Source = "declared-source-fixture" }; Scope = "ReceivingCallback.scope" } @>
let callback (_unused: int) = 7
[<EntryPoint>]
let main _ =
    receive (OPTIONAL_ACTUAL)
    0
"""
    let source =
        match applications with
        | Some body -> source.Replace("    receive (OPTIONAL_ACTUAL)\n    0", body)
        | None -> source
    let source = source.Replace("OPTIONAL_ACTUAL", if present then "Some (FnPtr.ofFunction callback)" else "None")
    let source =
        if alias then source.Replace("    receive (None)", "    let entry: option<FnPtr<int -> int>> = None\n    receive entry")
        else source
    let source, additional =
        if absence then
            let contract = "let absence: Expr<BAREWire.Descriptors.CallbackAbsenceContract> = <@ { BAREWire.Descriptors.CallbackAbsenceContract.Binding = \"ReceivingCallback.receive\"; Parameter = 0; Hypothesis = { BAREWire.Descriptors.ExternalExecutionHypothesis.Identity = \"receiving-absence\"; Version = \"v1\"; Source = \"declared-absence-fixture\" } } @>\n"
            let units = ["Hardware/Descriptors.fs"; "Descriptors/Bindings.fs"] |> List.map (fun relative ->
                let file = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../BAREWire/src", relative))
                File.ReadAllText file, file)
            source.Replace("let callback (_unused: int) = 7", contract + "let callback (_unused: int) = 7"), units
        else source, []
    let checkedSource = MemoryWitnessTests.checkMemoryWriteProgramWithSources additional (transform source) "receiving-callback.clef"
    if absence then
        Assert.False(Clef.Compiler.NativeService.hasErrors checkedSource, sprintf "%A" checkedSource.Diagnostics)
    else
        let errors = checkedSource.Diagnostics |> List.filter (fun diagnostic ->
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
                Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
        Assert.Empty errors
    let revision = Fixtures.publish checkedSource.Graph
    Assert.Empty(Fidelity.PSG.Integrity.check revision)
    Assert.Empty revision.Edges
    revision

let private publishedOptionalProgram absence alias present applications =
    publishedOptionalProgramWith id absence alias present applications

let private publishedOptionalFixtureWith absence alias present =
    let revision = publishedOptionalProgram absence alias present None
    let call, operand, account =
        revision.Emission.Boundary.Calls.Values
        |> Seq.collect (fun call -> call.Arguments |> List.choose (fun operand -> operand.OptionalEntry |> Option.map (fun account -> call, operand, directOptional account)))
        |> Assert.Single
    Assert.Equal((if present then 1 else 0), account.CaseOrdinal)
    let selection = revision.CurrentClaims[account.Obligation]
    Assert.Contains(selection, revision.Obligations)
    if present then
        match selection.Body with
        | Fidelity.PSG.ObligationBody.OptionalEntryArgumentConversion model ->
            Assert.Equal(call.Site, model.Call)
            Assert.Equal(account.Formation.Value, model.Formation)
            Assert.Contains(selection.Id, revision.ObligationQuery)
        | other -> failwithf "Some did not retain its finite source-plan claim: %A" other
    elif absence then
        match selection.Body with
        | Fidelity.PSG.ObligationBody.OptionalEntryAbsenceArgumentConversion model ->
            Assert.Equal(call.Site, model.Call)
            Assert.Equal(0, model.SourceCase)
            Assert.True(account.Payload.IsNone && account.Formation.IsNone)
            Assert.Equal(model.Absence, revision.Emission.Boundary.CallbackAbsences[model.Absence].Quote)
            Assert.Contains(selection.Id, revision.ObligationQuery)
        | other -> failwithf "None did not retain its finite absence source-plan claim: %A" other
    else
        Assert.DoesNotContain(selection.Id, revision.ObligationQuery)
    let ready = revision.Obligations |> List.filter (fun info -> match info.Body with Fidelity.PSG.ObligationBody.Pending _ -> false | _ -> true)
    Assert.NotEmpty ready
    for info in ready do Assert.Contains(info.Id, revision.ObligationQuery)
    revision, call, operand, account, ready

let private publishedOptionalFixture present = publishedOptionalFixtureWith false false present

let private absentOptional = lazy (publishedOptionalFixture false)
let private presentOptional = lazy (publishedOptionalFixture true)
let private pendingCensusFixture present = if present then presentOptional.Value else absentOptional.Value

[<Fact>]
let ``Pending census retains full ledger and exact nonPending solver partition`` () =
    for present in [false] do
        let revision, _, _, _, _ = pendingCensusFixture present
        Core.WitnessArtifacts.validateSourceCensus revision |> good
        match Core.WitnessArtifacts.validateSourceReadiness revision with
        | Error reason -> Assert.Contains("remains Pending; native emission and execution require discharge", reason)
        | Ok () -> failwith "A complete Pending ledger became executable."

[<Fact>]
let ``Pending census ignores analytical edges while published source groups retain authority`` () =
    for present in [false] do
        let revision, call, _, account, _ = pendingCensusFixture present
        let group = revision.ObligationSources[account.Obligation] |> List.exactlyOne
        let edge: Fidelity.PSG.Hyperedge =
            {Sources = group; Target = account.Obligation; Class = Fidelity.PSG.EdgeClass.Obligation
             Role = Fidelity.PSG.EdgeRole.Constrains; Ordinal = 0}
        let withEdges = {revision with Edges = [edge]}
        Assert.Equal(Core.WitnessArtifacts.validateSourceCensus revision, Core.WitnessArtifacts.validateSourceCensus withEdges)
        Assert.Equal(Core.WitnessArtifacts.validateSourceReadiness revision, Core.WitnessArtifacts.validateSourceReadiness withEdges)
        Assert.Contains(call.Site, group)

[<Theory>]
[<InlineData("ledger", "Pending obligation ledger")>]
[<InlineData("current", "Pending obligation ledger")>]
[<InlineData("sources", "OptionalEntry.Obligation")>]
[<InlineData("reorder", "OptionalEntry.Obligation")>]
[<InlineData("add", "OptionalEntry.Obligation")>]
[<InlineData("substitute", "OptionalEntry.Obligation")>]
[<InlineData("pending-declaration", "occurs in the solver query")>]
[<InlineData("pending-assertion", "occurs in the solver query")>]
[<InlineData("ready", "exactly one declaration of obligation")>]
let ``Pending census refuses ledger source group and query partition withdrawal`` defect reason =
    for present in [false] do
        let revision, _, _, account, ready = pendingCensusFixture present
        let citizen = account.Obligation
        let pending = revision.CurrentClaims[citizen]
        let group = revision.ObligationSources[citizen] |> List.exactlyOne
        Assert.True(group.Length > 1)
        let sources nodes = {revision with ObligationSources = revision.ObligationSources.Add(citizen, [nodes])}
        let changed =
            match defect with
            | "ledger" -> {revision with Obligations = revision.Obligations |> List.filter ((<>) pending)}
            | "current" -> {revision with CurrentClaims = revision.CurrentClaims.Remove citizen}
            | "sources" -> {revision with ObligationSources = revision.ObligationSources.Remove citizen}
            | "reorder" -> sources (List.rev group)
            | "add" ->
                let extra = revision.Nodes.Keys |> Seq.find (fun node -> not (List.contains node group))
                sources (group @ [extra])
            | "substitute" -> sources (group.Tail.Head :: group.Tail)
            | "pending-declaration" -> {revision with ObligationQuery = revision.ObligationQuery + "\n(declare-fun " + pending.Id + " () Bool)"}
            | "pending-assertion" -> {revision with ObligationQuery = revision.ObligationQuery + "\n(assert " + pending.Id + ")"}
            | "ready" ->
                let symbol = System.Text.RegularExpressions.Regex.Escape ready.Head.Id
                let pattern = @"\(\s*declare-(?:fun|const)\s+(?:\|" + symbol + @"\||" + symbol + @")(?=\s|\))[^\r\n]*\r?\n?"
                let query = System.Text.RegularExpressions.Regex(pattern).Replace(revision.ObligationQuery, "", 1)
                Assert.NotEqual<string>(revision.ObligationQuery, query)
                {revision with ObligationQuery = query}
            | _ -> failwith "Unknown Pending census control"
        for result in [Core.WitnessArtifacts.validateSourceCensus changed; Core.WitnessArtifacts.validateSourceReadiness changed] do
            match result with
            | Error actual -> Assert.Contains(reason, actual)
            | Ok () -> failwith "An incomplete Pending partition retained readiness."

[<Fact>]
let ``Pending query census refuses a required anchor when only its longer prefixed anchor is declared`` () =
    let revision, _, _, _, ready = pendingCensusFixture false
    let declared = ready.Head
    Assert.True(declared.Id.Length > 1)
    let prefix = declared.Id.Substring(0, 1)
    Assert.DoesNotContain(ready, fun info -> info.Id = prefix)
    let requested = {declared with Id = prefix}
    match Core.WitnessArtifacts.validateQuery [requested] revision.ObligationQuery with
    | Error reason -> Assert.Contains("exactly one declaration of obligation '" + prefix + "'", reason)
    | Ok () -> failwith "A longer query anchor discharged a distinct prefix obligation."

[<Fact>]
let ``Pending blocks generic discharge and artifact readiness before receipts or native consumers`` () =
    let _, input = scalar.Value
    for present in [false] do
        let revision, _, _, _, _ = pendingCensusFixture present
        let scope = Alex.Correspondence.beginWholeGraphWitness revision
        let catalog = {input.Catalog.Value with Scope = scope; Proof = None}
        let proof = {input.Catalog.Value.Proof.Value with Scope = scope; Obligations = revision.Obligations}
        let results =
            [Core.ProofDispatch.dischargeSource revision None |> Result.map ignore
             Core.WitnessArtifacts.validateRequiredProof catalog
             Core.WitnessArtifacts.validateProof scope proof]
        for result in results do
            match result with
            | Error reason -> Assert.Contains("remains Pending; native emission and execution require discharge", reason)
            | Ok () -> failwith "Pending became vacuously discharged before native consumers."

let private witnessOptional revision =
    let source = Core.ProofDispatch.dischargeSource revision None |> good
    let selected =
        Core.Witnessing.witnessSelective revision Core.Types.Dialects.CPU None (Some source) None
        |> Result.mapError (fun refusal -> refusal.Reason) |> good
    let input = selected.Outcome.Input
    let catalog = input.Catalog.Value
    let proof = catalog.Proof.Value
    let mlir = Core.ProofDispatch.dischargeMlir proof None |> good
    {input with Catalog = Some {catalog with Proof = Some {proof with Mlir = Some mlir}}}, source

let private witnessedOptionalSome = lazy (
    let revision, _, _, _, _ = pendingCensusFixture true
    witnessOptional revision)

let private witnessedOptionalNone = lazy (
    let revision, _, _, _, _ = publishedOptionalFixtureWith true false false
    witnessOptional revision)

let private callOptionalLlvmIr =
    String.concat "\n" [
        "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\""
        "target triple = \"x86_64-unknown-linux-gnu\""
        ""
        "define i32 @call_optional(ptr %callback) nounwind {"
        "entry:"
        "  %has_callback = icmp ne ptr %callback, null"
        "  br i1 %has_callback, label %invoke, label %done"
        ""
        "invoke:"
        "  call void %callback()"
        "  br label %done"
        ""
        "done:"
        "  %res = select i1 %has_callback, i32 1, i32 0"
        "  ret i32 %res"
        "}"
        ""
    ]

let private returnedOptionalFixtures =
    [false; true] |> List.map (fun present -> present, lazy (
        // The loader owns policy. Use an actual selected project, retaining the
        // accepted descriptors/authority; a record literal cannot grant Ready.
        let shape = if present then "Some" else "None"
        let root = Path.Combine(Fixtures.scratchRoot, "optional-entry-retirement-20261016")
        let directory = Path.Combine(root, "target", shape, Guid.NewGuid().ToString("N"))
        Directory.CreateDirectory directory |> ignore
        let emptyToolDir = Path.Combine(directory, "empty-toolchain")
        Directory.CreateDirectory emptyToolDir |> ignore
        match
            Fixtures.buildManifestArchiveWithOverride
                (Some emptyToolDir)
                (Path.Combine(directory, "refused-native"))
                "libcall_optional.a"
                "optional.o"
                [ "call_optional" ]
                callOptionalLlvmIr
        with
        | Error reason -> Assert.Equal("Toolchain tool missing: opt", reason)
        | Ok _ -> failwith "Manifest archive builder accepted a missing toolchain binary"
        let archiveReceipt =
            Fixtures.buildManifestArchive
                (Path.Combine(directory, "native"))
                "libcall_optional.a"
                "optional.o"
                [ "call_optional" ]
                callOptionalLlvmIr
        Assert.True(File.Exists archiveReceipt.ReceiptPath)
        Assert.Equal(Composer.Hosting.NativeToolchain.identity, archiveReceipt.ManifestSha256)
        Assert.Equal<string list>([ "opt"; "ld.lld" ], archiveReceipt.Tools |> List.map _.Name)
        let sourceLabel = archiveReceipt.SourcePath.Replace('\\', '/')
        let writeAuthorityPath = Path.Combine(directory, "write-authority.clef")
        let loadingAuthorityPath = Path.Combine(directory, "loading-authority.clef")
        let typesPath = Path.Combine(directory, "Types.clef")
        let bindingsPath = Path.Combine(directory, "OptionalNative.clef")
        let main = Path.Combine(directory, "Main.clef")
        File.WriteAllText(writeAuthorityPath, Fixtures.writeAuthoritySource)
        File.WriteAllText(
            loadingAuthorityPath,
            String.concat "\n" [
                "module OptionalNativeLoading"
                ""
                "type ProcessLinkContract ="
                "  { Identity: string"
                "    Version: string"
                "    Source: string"
                "    Library: string"
                "    Runtime: string"
                "    Os: string"
                "    Arch: string"
                "    LoadAt: string"
                "    LiveUntil: string"
                "    Unloading: string"
                "    ExportedLibrary: string }"
                ""
                "let contract: ProcessLinkContract ="
                "  { Identity = \"optional-callback-process-image\""
                "    Version = \"optional-entry-fixture-v1\""
                sprintf "    Source = \"%s\"" sourceLabel
                "    Library = \"call_optional\""
                "    Runtime = \"libc\""
                "    Os = \"linux\""
                "    Arch = \"x86_64\""
                "    LoadAt = \"ProcessStartup\""
                "    LiveUntil = \"ProcessTermination\""
                "    Unloading = \"Forbidden\""
                "    ExportedLibrary = \"Forbidden\" }"
                ""
            ]
        )
        File.WriteAllText(
            typesPath,
            "module Fidelity.OptionalNative.Types\n\n// Generated by Farscape — Shared type definitions\n"
        )
        let optionalNativeLines =
            [
                "module Fidelity.OptionalNative"
                ""
                "open Fidelity.OptionalNative.Types"
                "open BAREWire.Descriptors"
                ""
                "type Callback_Fidelity_002E_OptionalNative_003A__003A_OptionalCallbackEntry = {"
                "    Invoke: FnPtr<unit -> unit>"
                "}"
                ""
                "let Callback_Fidelity_002E_OptionalNative_003A__003A_OptionalCallbackEntryDescriptor : Expr<CallbackDescriptor> ="
                "    <@"
                "        { Record = \"Callback_Fidelity_002E_OptionalNative_003A__003A_OptionalCallbackEntry\""
                "          Field = \"Invoke\""
                "          Signature ="
                "            { CName = \"Fidelity.OptionalNative::OptionalCallback\""
                "              Parameters = [||]"
                "              ReturnType = Void"
                "              CallingConvention = CDecl"
                "              OwnershipTransfer = Undeclared } }"
                "    @>"
                ""
                "[<FidelityExtern(\"call_optional\", \"call_optional\")>]"
                "let call_optional (callback: option<FnPtr<unit -> unit>>) : int ="
                "    NativeDefault.zeroed ()"
                ""
                "let call_optionalDescriptor : Expr<FunctionDescriptor> ="
                "    <@"
                "        { CName = \"call_optional\""
                "          Parameters ="
                "            [|"
                "              { Name = \"callback\"; Type = Entry \"Fidelity.OptionalNative.call_optionalCallback0InvocationContract\"; PassBy = Value }"
                "            |]"
                "          ReturnType = Integer (Signed, 32)"
                "          CallingConvention = CDecl"
                "          OwnershipTransfer = Undeclared }"
                "    @>"
                ""
                "let call_optionalCallback0Scope : Expr<ScopedCallbackDescriptor> ="
                "    <@"
                "        { BAREWire.Descriptors.ScopedCallbackDescriptor.Binding = \"Fidelity.OptionalNative.call_optional\""
                "          Parameter = \"callback\" }"
                "    @>"
                ""
                "let call_optionalCallback0InvocationContract : Expr<CallbackInvocationContract> ="
                "    <@"
                "        { Binding = \"Fidelity.OptionalNative.call_optional\""
                "          Parameter = 0"
                "          Signature ="
                "            { Parameters = [||]"
                "              ReturnType = Void"
                "              CallingConvention = CDecl }"
                "          Hypothesis ="
                "            { Identity = \"fixture.call_optional.callback\""
                "              Version = \"optional-entry-fixture-v1\""
                sprintf "              Source = \"%s\" }" sourceLabel
                "          Scope = \"Fidelity.OptionalNative.call_optionalCallback0Scope\" }"
                "    @>"
            ]
            @ (if not present then
                   [
                       ""
                       "let call_optionalCallback0AbsenceContract : Expr<CallbackAbsenceContract> ="
                       "    <@"
                       "        { BAREWire.Descriptors.CallbackAbsenceContract.Binding = \"Fidelity.OptionalNative.call_optional\""
                       "          Parameter = 0"
                       "          Hypothesis ="
                       "            { Identity = \"fixture.call_optional.absence\""
                       "              Version = \"optional-absence-fixture-v1\""
                       sprintf "              Source = \"%s\" } }" sourceLabel
                       "    @>"
                   ]
               else
                   [])
            @ [ "" ]
        File.WriteAllText(bindingsPath, String.concat "\n" optionalNativeLines)
        let source =
            if present then
                String.concat "\n" [
                    "module OptionalForwardSome"
                    ""
                    "let callback () = ()"
                    ""
                    "let choose () = Some (FnPtr.ofFunction callback)"
                    ""
                    "[<EntryPoint>]"
                    "let main _ ="
                    "    let selected = choose ()"
                    "    let result = Fidelity.OptionalNative.call_optional selected"
                    "    if result = 1 then 0 else 41"
                    ""
                ]
            else
                String.concat "\n" [
                    "module OptionalForwardNone"
                    ""
                    "let choose () : option<FnPtr<unit -> unit>> = None"
                    ""
                    "[<EntryPoint>]"
                    "let main _ ="
                    "    let selected = choose ()"
                    "    let result = Fidelity.OptionalNative.call_optional selected"
                    "    if result = 0 then 0 else 42"
                    ""
                ]
        File.WriteAllText(main, source)
        let project = Path.Combine(directory, shape + ".fidproj")
        let bareWirePath = Fixtures.bareWireBindingMetadataProjectPath.Replace('\\', '/')
        let archiveNormalized = archiveReceipt.ArchivePath.Replace('\\', '/')
        File.WriteAllText(
            project,
            String.concat "\n" [
                "[package]"
                sprintf "name = \"OptionalForward%s\"" shape
                "version = \"0.1.0\""
                "[compilation]"
                "target = \"cpu\""
                "memory_model = \"standard\""
                "[build]"
                "output_kind = \"console\""
                sprintf "output = \"optional-retirement-%s\"" shape
                "sources = [\"write-authority.clef\", \"loading-authority.clef\", \"Types.clef\", \"OptionalNative.clef\", \"Main.clef\"]"
                "[platform]"
                "description = \"WriteAuthority.description\""
                "loading = \"OptionalNativeLoading.contract\""
                "runtime_model = \"libc\""
                "os = \"linux\""
                "arch = \"x86_64\""
                "[link]"
                "libraries = [\"c\", \"call_optional\"]"
                sprintf "archives = { call_optional = \"%s\" }" archiveNormalized
                "[dependencies]"
                sprintf "BAREWire = { path = \"%s\" }" bareWirePath
                ""
            ]
        )
        let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject project |> good
        Assert.False(Clef.Compiler.NativeService.hasErrors checkedProject.CheckResult, sprintf "%A" checkedProject.CheckResult.Diagnostics)
        let revision = Fixtures.publish checkedProject.CheckResult.Graph
        Assert.Empty(Fidelity.PSG.Integrity.check revision)
        witnessOptional revision)) |> Map.ofList

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional result retains its source lifetime exact helper join and complete memory`` present =
    let input, source = returnedOptionalFixtures[present].Value
    let revision = Alex.Correspondence.graph input.Catalog.Value.Scope
    let selected = revision.Emission.Boundary.Calls.Values |> Seq.collect (fun call ->
        call.Arguments |> List.choose _.OptionalEntry) |> Assert.Single |> directOptional
    Assert.Equal(Some Fidelity.PSG.EscapeKind.EscapesViaReturn, revision.Codata.Escapes.TryFind selected.Construction)
    let callbacks, absences = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries input |> good
    Assert.Equal((if present then 1 else 0), callbacks.Length)
    Assert.Equal((if present then 0 else 1), absences.Length)
    let memory = (callbacks |> List.collect BackEnd.LLVM.EnvironmentArtifacts.closedCallbackMemory)
                 @ (absences |> List.collect BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceMemory) |> List.distinct
    let actual = input.Operations |> OperationStructure.flatten |> List.choose (function MLIROp.MemRefOp operation -> Some operation | _ -> None)
    Assert.Equal<MemRefOp list>(List.sort actual, List.sort memory)
    Assert.Equal(4, memory.Length)
    let instance, instanceType = memory |> List.choose (function MemRefOp.Dealloc(instance, ty) -> Some(instance, ty) | _ -> None) |> Assert.Single
    let operations = input.Operations |> OperationStructure.flatten
    let receiver, token =
        operations |> List.choose (function
            | (OptionalEntryCall(_, [token], _, _) as operation) -> Some(operation, token)
            | _ -> None) |> Assert.Single
    Assert.Equal(token.SSA, instance)
    Assert.Equal(token.Type, instanceType)
    Assert.Equal((operations |> List.findIndex ((=) receiver)) + 1,
                 operations |> List.findIndex ((=) (MLIROp.MemRefOp(MemRefOp.Dealloc(instance, instanceType)))))
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source
        (BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls callbacks)
        (BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls absences) |> good
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

    if present then
        let code = input.Operations |> OperationStructure.flatten |> List.choose (function
            | OptionalEntryCall(_, _, [{Choice = OptionalEntrySlotChoice.Direct arm}], _) -> arm.Code
            | _ -> None) |> Assert.Single
        for wrongSlot in [true; false] do
            let rec alter operation =
                match operation with
                | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
                    MLIROp.FuncOp(FuncDef(name, parameters, results, List.map alter body, visibility))
                | MLIROp.NoUnwindFunction(FuncDef(name, parameters, results, body, visibility)) ->
                    MLIROp.NoUnwindFunction(FuncDef(name, parameters, results, List.map alter body, visibility))
                | OptionalEntryCall(site, arguments, slots, results) when wrongSlot ->
                    OptionalEntryCall(
                        site,
                        arguments,
                        slots |> List.map (fun slot ->
                            match slot.Choice with
                            | OptionalEntrySlotChoice.Direct arm ->
                                { slot with Choice = OptionalEntrySlotChoice.Direct { arm with Code = Some { code with SSA = V(-904, 0) } } }
                            | _ -> slot),
                        results)
                | MLIROp.FuncOp(FuncConstant(ssa, symbol, signature)) when not wrongSlot && ssa = code.SSA ->
                    MLIROp.FuncOp(FuncConstant(ssa, symbol + "_lookalike", signature))
                | operation -> operation
            let catalog = input.Catalog.Value
            let units = catalog.Units |> List.map (fun unit ->
                let definitions = unit.Definitions |> List.map (fun definition -> {definition with Operation = alter definition.Operation})
                {unit with Definitions = definitions})
            let changed =
                {input with
                    Operations = List.map alter input.Operations
                    Catalog = Some {catalog with Units = units}}
            let expectedSub = if wrongSlot then "changed its exact caller-local closed code." else "lost its exact caller-local closed code constant."
            match BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries changed with
            | Error msg -> Assert.Contains(expectedSub, msg)
            | Ok _ -> failwith "Expected prepareOptionalEntries to fail"
            match BackEnd.LLVM.ArtifactProof.prepare changed with
            | Error msg ->
                Assert.True(msg.Contains(expectedSub, StringComparison.Ordinal) || msg.Contains("Witness artifact catalog:", StringComparison.Ordinal), msg)
            | Ok _ -> failwith "A substituted caller-local callback code acquired an artifact plan."

[<Theory>]
[<InlineData("missing-escape", "requires its exact returned DU construction and EscapesViaReturn fact.")>]
[<InlineData("stack-escape", "requires its exact returned DU construction and EscapesViaReturn fact.")>]
[<InlineData("closure-escape", "requires its exact returned DU construction and EscapesViaReturn fact.")>]
[<InlineData("static-escape", "requires its exact returned DU construction and EscapesViaReturn fact.")>]
[<InlineData("byref-escape", "requires its exact returned DU construction and EscapesViaReturn fact.")>]
[<InlineData("union-case", "Emission.Callable.Aggregates.I6: The ordered dependency incidence or its published source/claim evidence is stale.")>]
[<InlineData("no-result", "differs from its row in Codata.CallableAggregateDependencies.")>]
[<InlineData("missing-account", "differs from its row in Codata.CallableAggregateDependencies.")>]
[<InlineData("representation", "has no row in Emission.Numeric.OccurrenceRepresentations.")>]
[<InlineData("original-ssa", "changed its exact caller result SSA.")>]
[<InlineData("helper-return", "lost its exact terminal helper Return.")>]
[<InlineData("retarget", "requires one static helper callsite.")>]
[<InlineData("twice", "requires one static helper callsite.")>]
[<InlineData("intervening", "has an intervening operation or repeated receiving use.")>]
[<InlineData("dealloc", "lost its unique caller cleanup after the exact receiver.")>]
[<InlineData("helper-dealloc", "token has an extra or unsupported typed use, redefinition or escape.")>]
[<InlineData("store", "token has an extra or unsupported typed use, redefinition or escape.")>]
[<InlineData("onward-return", "token has an extra or unsupported typed use, redefinition or escape.")>]
let ``optional result refuses missing lifetime substituted activation and extra token uses`` defect (reason: string) =
    let input, _ = returnedOptionalFixtures[false].Value
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let operand, selected = revision.Emission.Boundary.Calls.Values |> Seq.collect (fun call ->
        call.Arguments |> List.choose (fun operand -> operand.OptionalEntry |> Option.map (fun selected -> operand, directOptional selected))) |> Assert.Single
    let result = revision.Codata.CallableAggregateDependencies[operand.Actual]
    let resultRow = result.Values |> List.filter (fun row -> row.Operation = Fidelity.PSG.CallableAggregateOperation.Result) |> Assert.Single
    let helper = resultRow.Participants |> List.filter (fun part -> part.Role = Fidelity.PSG.ParticipantRole.Callee) |> Assert.Single |> _.Node
    let heldSymbol = result.Symbols |> List.filter (fst >> (=) helper) |> Assert.Single |> snd
    Assert.Equal(Some heldSymbol, revision.Emission.Callable.Symbols.TryFind helper)
    let symbol = Alex.CodeGeneration.CallableSymbols.tryBinding revision helper |> Option.get
    let callerResult =
        input.Operations |> OperationStructure.flatten
        |> List.choose (function
            | MLIROp.FuncOp(FuncCall([value], name, [])) when name = symbol -> Some value
            | _ -> None)
        |> Assert.Single
    let caller =
        catalog.Units |> List.collect _.Definitions
        |> List.choose (fun definition ->
            match definition.Operation with
            | MLIROp.FuncOp(FuncDef(_, _, _, operations, _)) when operations |> OperationStructure.flatten |> List.exists (function OptionalEntryCall _ -> true | _ -> false) ->
                Some definition.Occurrence.Focus.Id
            | _ -> None)
        |> Assert.Single
    let changed =
        let escapes = revision.Codata.Escapes
        match defect with
        | "missing-escape" -> {revision with Codata = {revision.Codata with Escapes = escapes.Remove selected.Construction}}
        | "stack-escape" -> {revision with Codata = {revision.Codata with Escapes = escapes.Add(selected.Construction, Fidelity.PSG.EscapeKind.StackScoped)}}
        | "closure-escape" -> {revision with Codata = {revision.Codata with Escapes = escapes.Add(selected.Construction, Fidelity.PSG.EscapeKind.EscapesViaClosure helper)}}
        | "static-escape" -> {revision with Codata = {revision.Codata with Escapes = escapes.Add(selected.Construction, Fidelity.PSG.EscapeKind.StaticLifetime)}}
        | "byref-escape" -> {revision with Codata = {revision.Codata with Escapes = escapes.Add(selected.Construction, Fidelity.PSG.EscapeKind.EscapesViaByRef)}}
        | "union-case" ->
            let node = revision.Nodes[selected.Construction]
            let kind = match node.Kind with
                       | Fidelity.PSG.SemanticKind.DUConstruct(name, ordinal, payload, _) -> Fidelity.PSG.SemanticKind.UnionCase(name, ordinal, payload)
                       | _ -> failwith "Fixture lost its actual DUConstruct"
            {revision with Nodes = revision.Nodes.Add(node.Id, {node with Kind = kind})}
        | "no-result" ->
            let dependencies = revision.Codata.CallableAggregateDependencies |> Map.map (fun _ account ->
                {account with Values = account.Values |> List.filter (fun row -> row.Operation <> Fidelity.PSG.CallableAggregateOperation.Result)})
            {revision with Codata = {revision.Codata with CallableAggregateDependencies = dependencies}}
        | "missing-account" ->
            {revision with Codata = {revision.Codata with CallableAggregateDependencies = Map.empty}}
        | "representation" ->
            let numeric = revision.Emission.Numeric
            {revision with Emission = {revision.Emission with Numeric = {numeric with OccurrenceRepresentations = numeric.OccurrenceRepresentations.Remove resultRow.Occurrence}}}
        | _ -> revision
    let rec transform operation =
        let body operations = List.collect transform operations
        match operation with
        | MLIROp.FuncOp(FuncDef(name, arguments, results, operations, visibility)) ->
            let operations =
                if name = symbol && defect = "onward-return" then operations
                elif name = symbol && defect = "helper-return" then operations |> List.map (function
                    | MLIROp.FuncOp(Return _) -> MLIROp.FuncOp(Return [{callerResult with SSA = V(-903, 0)}])
                    | operation -> operation)
                elif name = symbol && defect = "helper-dealloc" then operations |> List.collect (function
                    | MLIROp.FuncOp(Return [value]) as returned ->
                        [MLIROp.MemRefOp(MemRefOp.Dealloc(value.SSA, value.Type)); returned]
                    | operation -> [operation])
                else body operations
            [MLIROp.FuncOp(FuncDef(name, arguments, results, operations, visibility))]
        | MLIROp.NoUnwindFunction(FuncDef(name, arguments, results, operations, visibility)) ->
            [MLIROp.NoUnwindFunction(FuncDef(name, arguments, results, (if name = symbol && defect = "onward-return" then operations else body operations), visibility))]
        | MLIROp.FuncOp(FuncCall(_, name, _)) when name = symbol && defect = "retarget" ->
            [MLIROp.FuncOp(FuncCall([callerResult], name + "_lookalike", []))]
        | OptionalEntryCall(site, arguments, slots, results) when defect = "original-ssa" ->
            let original = Alex.Traversal.Values.resultOf Alex.Target.CPU revision [caller] selected.Construction |> good
            [OptionalEntryCall(site, arguments |> List.map (fun value -> {value with SSA = original}), slots, results)]
        | MLIROp.MemRefOp(MemRefOp.Dealloc(instance, _)) when defect = "store" && instance = callerResult.SSA ->
            [operation; MLIROp.MemRefOp(MemRefOp.StoreAligned(V(-902, 0), callerResult.SSA, [V(-902, 1)], TInt(IntWidth 8), callerResult.Type, 1))]
        | OptionalEntryCall _ ->
            let extra =
                match defect with
                | "intervening" -> [MLIROp.ArithOp(ArithOp.ConstI(V(-902, 0), 0I, TInt(IntWidth 8)))]
                | "dealloc" -> [MLIROp.MemRefOp(MemRefOp.Dealloc(callerResult.SSA, callerResult.Type))]
                | "twice" -> [MLIROp.FuncOp(FuncCall([{callerResult with SSA = V(-903, 0)}], symbol, []))]
                | _ -> []
            if defect = "intervening" then extra @ [operation] else [operation] @ extra
        | MLIROp.FuncOp(Return _) when defect = "onward-return" && operation <> MLIROp.FuncOp(Return [callerResult]) ->
            [MLIROp.FuncOp(Return [callerResult])]
        | _ -> [operation]
    let operations = input.Operations |> List.collect transform
    if defect = "helper-dealloc" then
        operations |> OperationStructure.flatten |> List.filter (function MLIROp.MemRefOp(MemRefOp.Dealloc _) -> true | _ -> false)
        |> List.length |> fun count -> Assert.Equal(2, count)
    let definitions =
        catalog.Units |> List.map (fun unit ->
            let definitions = unit.Definitions |> List.map (fun definition ->
                {definition with Operation = transform definition.Operation |> List.exactlyOne})
            {unit with Definitions = definitions})
    let changedInput =
        {input with
            Operations = operations
            Catalog = Some {catalog with Scope = Alex.Correspondence.beginWholeGraphWitness changed; Units = definitions}}
    let errorMsg =
        match BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries changedInput with
        | Error msg -> msg
        | Ok _ -> failwith "Expected prepareOptionalEntries to fail"
    if List.contains defect ["union-case"; "no-result"; "missing-account"; "representation"] then
        // These source-copy/incidence controls refuse in the public currentness
        // reader before the new Result guard; they are defense in depth.
        Assert.StartsWith("Optional native-entry absence conversion has stale published source facts:", errorMsg)
    Assert.True(errorMsg.Contains(reason, System.StringComparison.Ordinal), errorMsg)
    // A finite source plan remains target-pending: this refusal creates no
    // artifact/observed receipt and never discharges the native receiving use.
    match BackEnd.LLVM.ArtifactProof.prepare changedInput with
    | Error msg ->
        Assert.True(msg.Contains(reason, System.StringComparison.Ordinal) || msg.Contains("Witness artifact catalog:", System.StringComparison.Ordinal) || msg.Contains("Witness proof envelope:", System.StringComparison.Ordinal), msg)
    | Ok _ -> failwith "A refused optional result acquired a native artifact plan."

[<Theory>]
[<InlineData("missing")>]
[<InlineData("wrong-instance")>]
[<InlineData("early")>]
let ``optional result retirement refuses a missing wrong or early caller cleanup`` defect =
    let input, _ = returnedOptionalFixtures[false].Value
    let release = input.Operations |> OperationStructure.flatten |> List.choose (function
        | MLIROp.MemRefOp(MemRefOp.Dealloc(instance, ty)) -> Some(instance, ty)
        | _ -> None) |> Assert.Single
    let original = MLIROp.MemRefOp(MemRefOp.Dealloc release)
    let rec transform operation =
        let body operations = operations |> List.collect transform
        match operation with
        | MLIROp.FuncOp(FuncDef(name, parameters, results, operations, visibility)) ->
            [MLIROp.FuncOp(FuncDef(name, parameters, results, body operations, visibility))]
        | MLIROp.NoUnwindFunction(FuncDef(name, parameters, results, operations, visibility)) ->
            [MLIROp.NoUnwindFunction(FuncDef(name, parameters, results, body operations, visibility))]
        | operation when operation = original ->
            if defect = "wrong-instance" then [MLIROp.MemRefOp(MemRefOp.Dealloc(V(-905, 0), snd release))] else []
        | OptionalEntryCall _ when defect = "early" -> [original; operation]
        | _ -> [operation]
    let catalog = input.Catalog.Value
    let units = catalog.Units |> List.map (fun unit ->
        let definitions = unit.Definitions |> List.map (fun definition ->
            {definition with Operation = transform definition.Operation |> List.exactlyOne})
        {unit with Definitions = definitions})
    let changed = {input with Operations = input.Operations |> List.collect transform; Catalog = Some {catalog with Units = units}}
    let errorMsg =
        match BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries changed with
        | Error msg -> msg
        | Ok _ -> failwith "Expected prepareOptionalEntries to fail"
    let reason = if defect = "early" then "has an intervening operation or repeated receiving use."
                 else "lost its unique caller cleanup after the exact receiver."
    Assert.True(errorMsg.Contains(reason, StringComparison.Ordinal), errorMsg)
    match BackEnd.LLVM.ArtifactProof.prepare changed with
    | Error msg ->
        Assert.True(msg.Contains(reason, StringComparison.Ordinal) || msg.Contains("Witness artifact catalog:", StringComparison.Ordinal), msg)
    | Ok _ -> failwith "A missing, substituted or early cleanup acquired artifact authority."

[<Theory>]
[<InlineData("valid")>]
[<InlineData("missing")>]
[<InlineData("wrong-instance")>]
[<InlineData("wrong-field")>]
[<InlineData("early")>]
[<InlineData("double")>]
[<InlineData("extra-malloc")>]
let ``optional result retirement observes exact lowered allocation instance free and order`` defect =
    let input, _ = returnedOptionalFixtures[false].Value
    let revision = Alex.Correspondence.graph input.Catalog.Value.Scope
    let callbacks, absences = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries input |> good
    let _, _, receiving = BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls absences |> Assert.Single
    let selected = revision.Emission.Boundary.Calls.Values |> Seq.collect (fun call ->
        call.Arguments |> List.filter (fun operand -> operand.OptionalEntry.IsSome)) |> Assert.Single
    let account = revision.Codata.CallableAggregateDependencies[selected.Actual]
    let result = account.Values |> List.filter (fun row -> row.Operation = Fidelity.PSG.CallableAggregateOperation.Result) |> Assert.Single
    let helper = result.Participants |> List.filter (fun part -> part.Role = Fidelity.PSG.ParticipantRole.Callee) |> Assert.Single |> _.Node
    let helperSymbol = Alex.CodeGeneration.CallableSymbols.tryBinding revision helper |> Option.get
    let ty kind bits : BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = kind; IntegerBits = bits; Spelling = string kind}
    let pointer, integer, voidType, descriptor = ty 12 None, ty 8 (Some 64), ty 0 None, ty 10 None
    let abi parameters result : BackEnd.LLVM.EnvironmentLLVM.CallSignature =
        {Parameters = parameters; Result = result; CallingConvention = 0u; Variadic = false}
    let instruction index opcode operands callee signature : BackEnd.LLVM.EnvironmentLLVM.Instruction =
        {Index = index; Block = 0; Opcode = opcode; Bits = 0; Alignment = (if opcode = 28 then 1 else 0)
         Operands = operands; Callee = callee; CallTarget = callee |> Option.map BackEnd.LLVM.EnvironmentLLVM.Global
         BranchCondition = None; PhiIncoming = []; MemoryType = None; AddressSpace = None; InBounds = None
         Comparison = None; CallSignature = signature}
    let call index name operands signature = instruction index 45 operands (Some name) (Some signature)
    let malloc = call 0 "malloc" [BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L)] (abi [integer] pointer)
    let allocated = BackEnd.LLVM.EnvironmentLLVM.Computed malloc.Index
    let fields = [[0], allocated; [1], allocated; [2], BackEnd.LLVM.EnvironmentLLVM.Integer(64, 0L)
                  [3; 0], BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L); [4; 0], BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L)]
    let returned = fields |> List.fold (fun previous (indices, value) -> BackEnd.LLVM.EnvironmentLLVM.Insert(previous, value, indices)) BackEnd.LLVM.EnvironmentLLVM.Unknown
    let helperBody = [malloc]
                     @ (fields |> List.mapi (fun i (_, value) -> instruction (i + 1) 54 [value] None None))
                     @ [instruction 6 28 [BackEnd.LLVM.EnvironmentLLVM.Integer(8, 0L); allocated] None None
                        instruction 7 1 [returned] None None]
    let helperCall = call 0 helperSymbol [] (abi [] descriptor)
    let receiver = call 1 receiving.Receiver [BackEnd.LLVM.EnvironmentLLVM.NullPointer] (abi [pointer] (ty 8 (Some 32)))
    let instance = BackEnd.LLVM.EnvironmentLLVM.Computed helperCall.Index
    let field = BackEnd.LLVM.EnvironmentLLVM.Extract(instance, [0])
    let release = call 3 "free" [field] (abi [pointer] voidType)
    let callerBody =
        match defect with
        | "missing" -> [helperCall; receiver]
        | "wrong-instance" -> [helperCall; receiver; instruction 2 53 [instance] None None
                               {release with Operands = [BackEnd.LLVM.EnvironmentLLVM.NullPointer]}]
        | "wrong-field" -> [helperCall; receiver; instruction 2 53 [instance] None None
                            {release with Operands = [BackEnd.LLVM.EnvironmentLLVM.Extract(instance, [1])]}]
        | "early" -> [helperCall; {release with Index = 1}; {receiver with Index = 2}]
        | "double" -> [helperCall; receiver; instruction 2 53 [instance] None None; release; {release with Index = 4}]
        | "extra-malloc" -> [helperCall; receiver; instruction 2 53 [instance] None None; release; {malloc with Index = 4}]
        | _ -> [helperCall; receiver; instruction 2 53 [instance] None None; release]
    let fn symbol result instructions : BackEnd.LLVM.EnvironmentLLVM.Function =
        {Symbol = symbol; ParameterCount = 0; Blocks = 1; Instructions = instructions; ControlFlow = []
         Parameters = []; Result = result; CallingConvention = 0u; Variadic = false}
    let image : BackEnd.LLVM.EnvironmentLLVM.Image =
        {Sha256 = "retirement-component-image"; TargetTriple = "x86_64-unknown-linux-gnu"; DataLayout = "e-p:64:64"; GlobalReferences = []; ByteGlobals = []; PointerGlobals = []
         StructureLayouts = []; RequestedResourceLayouts = []
         // Unrelated function memory is outside this protected two-body profile.
         Functions = [fn helperSymbol descriptor helperBody; fn receiving.Caller voidType callerBody
                      fn "unrelated-memory" pointer [malloc; instruction 1 1 [allocated] None None]]}
    if defect = "valid" then
        let _, evidence = BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalEntriesImage image callbacks absences |> good
        Assert.Single evidence |> ignore
    else
        let errorMsg =
            match BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalEntriesImage image callbacks absences with
            | Error msg -> msg
            | Ok _ -> failwith "Expected verifyOptionalEntriesImage to fail"
        let reason = match defect with
                     | "wrong-instance" | "wrong-field" -> "frees a different returned instance or descriptor field."
                     | "early" -> "does not free its instance after the exact receiving call."
                     | "extra-malloc" -> "has a missing, duplicate or unaccounted lowered allocation."
                     | _ -> "lost its unique caller free."
        Assert.Contains(reason, errorMsg)

let private mixedOptionalFixtures =
    [false, false; true, false; false, true]
    |> List.map (fun ((reverse, aliases) as shape) ->
        shape, lazy (
            let values = if reverse then ["absent"; "present"] else ["present"; "absent"]
            let values = if aliases then values @ values |> List.map (fun value -> value + "Alias") else values
            let body =
                "    let present = Some (FnPtr.ofFunction callback)\n    let absent: option<FnPtr<int -> int>> = None\n"
                + (if aliases then "    let presentAlias = present\n    let absentAlias = absent\n" else "")
                + (values |> List.map (fun value -> "    receive " + value + "\n") |> String.concat "")
                + "    0"
            publishedOptionalProgram true false true (Some body) |> witnessOptional))
    |> Map.ofList

let private sharedOptionalSomeFixtures =
    [false; true] |> List.map (fun alias -> alias, lazy (
        let pair (source: string) =
            let lines = source.Split('\n')
            let scope = lines |> Array.find (fun line -> line.StartsWith("let scope:"))
            let invocation = lines |> Array.find (fun line -> line.StartsWith("let invocation:"))
            let second =
                scope.Replace("let scope:", "let scope2:").Replace("Parameter = \"callback\"", "Parameter = \"other\"") + "\n"
                + invocation.Replace("let invocation:", "let invocation2:").Replace("Parameter = 0", "Parameter = 1")
                    .Replace("ReceivingCallback.scope\"", "ReceivingCallback.scope2\"")
                    .Replace("Identity = \"receiving-test\"", "Identity = \"receiving-second-test\"")
                    .Replace("Version = \"v1\"", "Version = \"second-v1\"")
                    .Replace("Source = \"declared-source-fixture\"", "Source = \"declared-second-fixture\"")
            source.Replace("(callback: option<FnPtr<int -> int>>) : unit", "(callback: option<FnPtr<int -> int>>) (other: option<FnPtr<int -> int>>) : unit")
                .Replace("Entry \"ReceivingCallback.invocation\"; PassBy = Value } |]", "Entry \"ReceivingCallback.invocation\"; PassBy = Value }; { Name = \"other\"; Type = Entry \"ReceivingCallback.invocation2\"; PassBy = Value } |]")
                .Replace("let callback (_unused: int) = 7", second + "\nlet callback (_unused: int) = 7")
        let body =
            "    let present = Some (FnPtr.ofFunction callback)\n"
            + (if alias then "    let selected = present\n    receive selected selected\n" else "    receive present present\n")
            + "    0"
        publishedOptionalProgramWith pair false false true (Some body) |> witnessOptional)) |> Map.ofList

[<Theory>]
[<InlineData(true, false)>]
[<InlineData(true, true)>]
[<InlineData(false, false)>]
[<InlineData(false, true)>]
let ``optional entry parser refuses source code presence or case inconsistent with its body`` present flipCase =
    let revision, call, operand, selected, _ = publishedOptionalFixtureWith true false present
    let selected =
        if flipCase then {selected with CaseOrdinal = if present then 0 else 1}
        elif present then {selected with Payload = None; Formation = None}
        else {selected with Payload = Some(Fidelity.PSG.NodeId(-1)); Formation = Some(Fidelity.PSG.NodeId(-1))}
    let changedOperand = {operand with OptionalEntry = Some (Fidelity.PSG.BoundaryOptionalEntryChoice.Direct selected)}
    let changedCall = {call with Arguments = call.Arguments |> List.map (fun value -> if value = operand then changedOperand else value)}
    let boundary = {revision.Emission.Boundary with Calls = revision.Emission.Boundary.Calls.Add(call.Site, changedCall)}
    let revision = {revision with Emission = {revision.Emission with Boundary = boundary}}
    let accumulator = Alex.Traversal.TransferTypes.MLIRAccumulator.empty ()
    let position = Alex.Traversal.PSGZipper.create revision call.Site |> Option.defaultWith (fun () -> failwith "Missing real boundary site")
    let coeffects: Alex.Traversal.TransferTypes.TransferCoeffects =
        { Platform = {TargetArch = {Register = Ok 64; Pointer = Ok 64}}
          TargetPlatform = Alex.Target.CPU }
    match Alex.XParsec.PSGCombinators.tryMatchWithDiagnostics
              Alex.Patterns.PlatformPatterns.pBoundaryCall revision revision.Nodes[call.Site] position coeffects accumulator with
    | Error reason ->
        Assert.Contains((if selected.CaseOrdinal = 0 then "absence conversion lacks its exact current source account"
                         else "requires target-pathway authority"), reason)
    | Ok _ -> failwith "An inconsistent source case or code presence acquired portable call intent."
    Assert.Empty accumulator.AllOps
    Assert.Null(Alex.Traversal.TransferTypes.MLIRAccumulator.recallNode operand.Actual accumulator)
    Assert.Null(Alex.Traversal.TransferTypes.MLIRAccumulator.recallNode call.Site accumulator)

[<Fact>]
let ``optional Some aggregate commitment retains its original published construction`` () =
    let revision, _, _, account, _ = pendingCensusFixture true
    let construction = revision.Nodes[account.Construction]
    match construction.Kind with
    | Fidelity.PSG.SemanticKind.DUConstruct(_, 1, Some payload, _)
    | Fidelity.PSG.SemanticKind.UnionCase(_, 1, Some payload) -> Assert.Equal(account.Payload.Value, payload)
    | other -> failwithf "The source Some construction was replaced: %A" other
    let rows =
        Alex.Patterns.CallableAggregatePatterns.validateOperation revision construction.Id construction.Kind
        |> Result.mapError (fun diagnostic -> diagnostic.Message) |> good
    Assert.NotEmpty rows
    let input, _ = witnessedOptionalSome.Value
    let (Fidelity.PSG.NodeId constructionId) = construction.Id
    let all = input.Operations |> OperationStructure.flatten
    let actual = all |> List.choose (function OptionalEntryCall(_, [actual], _, _) -> Some actual | _ -> None) |> Assert.Single
    match actual.SSA with V(node, _) -> Assert.Equal(constructionId, node) | _ -> failwith "Some lost its construction SSA."
    let bytes =
        match revision.Emission.Numeric.OccurrenceRepresentations[construction.Id] with
        | Ok(Fidelity.PSG.ValueRepresentation.Union(_, Some(_, bytes, _))) -> bytes
        | _ -> failwith "Some lost its published union layout."
    Assert.Contains(MemRefOp(MemRefOp.AllocStatic(actual.SSA, TMemRefStatic(bytes, TInt(IntWidth 8)), None)), all)
    Assert.Contains(ArithOp(ArithOp.ConstI(V(constructionId, 1), 1I, TInt(IntWidth 8))), all)

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional Some aggregate commitment refuses an unaccounted or wrong case native union`` wrongCase =
    let revision, call, operand, account, _ = pendingCensusFixture true
    let changedOperand =
        {operand with OptionalEntry = if wrongCase then Some (Fidelity.PSG.BoundaryOptionalEntryChoice.Direct {account with CaseOrdinal = 0}) else None}
    let changedCall = {call with Arguments = call.Arguments |> List.map (fun current -> if current = operand then changedOperand else current)}
    let boundary = {revision.Emission.Boundary with Calls = revision.Emission.Boundary.Calls.Add(call.Site, changedCall)}
    let revision = {revision with Emission = {revision.Emission with Boundary = boundary}}
    let construction = revision.Nodes[account.Construction]
    match Alex.Patterns.CallableAggregatePatterns.validateOperation revision construction.Id construction.Kind with
    | Error diagnostic -> Assert.Contains("other union transport is not admitted", diagnostic.Message)
    | Ok _ -> failwith "An arbitrary native callable union acquired an optional construction witness."

[<Fact>]
let ``optional Some consumed proof retains the exact source law support and external invocation`` () =
    let input, _ = witnessedOptionalSome.Value
    let catalog = input.Catalog.Value
    let revision, _, _, account, _ = pendingCensusFixture true
    let model =
        match revision.CurrentClaims[account.Obligation].Body with
        | Fidelity.PSG.ObligationBody.OptionalEntryArgumentConversion model -> model
        | _ -> failwith "The Some source claim was not refined."
    let projection = Fidelity.PSG.OptionalEntryArgumentProof.project model |> good
    let identity = revision.CurrentClaims[account.Obligation].Id
    let claim = catalog.Regions |> List.collect _.ConsumedClaims |> List.filter (fun row -> row.Identity = identity) |> Assert.Single
    Assert.Equal(Fidelity.PSG.ResourceProof.smtLib projection.Premises, claim.Premises)
    Assert.Equal(Fidelity.PSG.ResourceProof.smtLib projection.Conclusion, claim.Proposition)
    Assert.Equal<Fidelity.PSG.NodeId list>(List.exactlyOne revision.ObligationSources[account.Obligation], claim.Participants |> List.map _.Node)
    Assert.Equal<Fidelity.PSG.ParticipantRole list>(
        Fidelity.PSG.ParticipantRole.Site :: List.replicate (claim.Participants.Length - 1) Fidelity.PSG.ParticipantRole.Source,
        claim.Participants |> List.map _.Role)
    Assert.Equal(Some revision.Emission.Boundary.CallbackInvocations[model.Invocation].Contract.Hypothesis.Identity, claim.HypothesisIdentity)
    Assert.False claim.Reusable
    let current = Core.WitnessArtifacts.finalizeConsumedProofs catalog |> good
    let consumed = current |> Map.toList |> List.collect snd |> List.filter (fun row -> row.Claim.Identity = identity) |> Assert.Single
    Assert.NotEmpty consumed.Validity

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional Some consumed proof refuses changed premise or ordered source support`` support =
    let input, _ = witnessedOptionalSome.Value
    let catalog = input.Catalog.Value
    let revision, _, _, account, _ = pendingCensusFixture true
    let identity = revision.CurrentClaims[account.Obligation].Id
    let regions =
        catalog.Regions |> List.map (fun region ->
            let claims =
                region.ConsumedClaims |> List.map (fun claim ->
                    if claim.Identity <> identity then claim
                    elif support then {claim with Participants = List.rev claim.Participants}
                    else {claim with Premises = "true"})
            {region with ConsumedClaims = claims})
    match Core.WitnessArtifacts.finalizeConsumedProofs {catalog with Regions = regions} with
    | Error reason -> Assert.Contains("stored region claim account is missing, changed or extra", reason)
    | Ok _ -> failwith "A changed optional proof footprint retained currentness with identical code operations."

[<Fact>]
let ``optional Some source plan requires its exact callback row after SAT and UNSAT`` () =
    let input, source = witnessedOptionalSome.Value
    let callbacks = BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks input |> good
    let rows = BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls callbacks
    Assert.Single rows |> ignore
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source rows [] |> good
    match BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source [] [] with
    | Error reason -> Assert.Contains("remains target-pending", reason)
    | Ok () -> failwith "Source-only UNSAT fulfilled a native optional conversion."
    Assert.Contains(input.Operations |> OperationStructure.flatten, function OptionalEntryCall _ -> true | _ -> false)
    Assert.Equal(NeedsTargetRealization, input.Text)

[<Fact>]
let ``optional Some full artifact preparation retains every tag token memory operation`` () =
    let input, _ = witnessedOptionalSome.Value
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore
    let plans = BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks input |> good
    let expected = plans |> List.collect BackEnd.LLVM.EnvironmentArtifacts.closedCallbackMemory
    let actual = input.Operations |> OperationStructure.flatten |> List.choose (function MLIROp.MemRefOp operation -> Some operation | _ -> None)
    Assert.Equal<MemRefOp list>(actual, expected)
    Assert.Equal(3, expected.Length)

[<Theory>]
[<InlineData("allocation", "exact allocation, tag, view, offset, extent or aligned store")>]
[<InlineData("tag", "exact allocation, tag, view, offset, extent or aligned store")>]
[<InlineData("duplicate", "exact allocation, tag, view, offset, extent or aligned store")>]
[<InlineData("escape", "extra or unsupported typed use, redefinition or escape")>]
let ``optional Some tag token account refuses changed allocation tag or extra use`` defect reason =
    let input, _ = witnessedOptionalSome.Value
    let catalog = input.Catalog.Value
    let revision, _, _, account, _ = pendingCensusFixture true
    let (Fidelity.PSG.NodeId construction) = account.Construction
    let rewrite = function
        | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
            let body =
                body |> List.map (function
                    | MLIROp.MemRefOp(MemRefOp.AllocStatic((V(node, _) as value), _, alignment)) when node = construction && defect = "allocation" ->
                        MLIROp.MemRefOp(MemRefOp.AllocStatic(value, TMemRefStatic(2, TInt(IntWidth 8)), alignment))
                    | MLIROp.ArithOp(ArithOp.ConstI(V(node, 1), value, ty)) when value = 1I && node = construction && defect = "tag" ->
                        MLIROp.ArithOp(ArithOp.ConstI(V(node, 1), 0I, ty))
                    | operation -> operation)
            let body = body |> List.collect (function
                | (MLIROp.MemRefOp(MemRefOp.StoreAligned(V(node, 1), _, _, _, _, _)) as operation)
                    when node = construction && defect = "duplicate" -> [operation; operation]
                | operation -> [operation])
            let token = body |> List.choose (function
                | MLIROp.OptionalEntryCall(_, [actual], _, _) -> Some actual
                | _ -> None)
            let body =
                if defect = "escape" && not token.IsEmpty then body @ [MLIROp.FuncOp(FuncCall([], "unaccounted-token-use", token))]
                else body
            MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility))
        | operation -> operation
    let units = catalog.Units |> List.map (fun unit ->
        {unit with Definitions = unit.Definitions |> List.map (fun definition -> {definition with Operation = rewrite definition.Operation})})
    let changed = {input with Operations = List.map rewrite input.Operations; Catalog = Some {catalog with Units = units}}
    match BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks changed with
    | Error msg -> Assert.Contains(reason, msg)
    | Ok _ -> failwith "Expected prepareClosedCallbacks to fail"

[<Theory>]
[<InlineData("plain", "remains target-pending")>]
[<InlineData("claim", "remains target-pending")>]
[<InlineData("site", "original call, position, ordinal")>]
[<InlineData("ordinal", "original call, position, ordinal")>]
[<InlineData("position", "original call, position, ordinal")>]
[<InlineData("caller", "original call, position, ordinal")>]
[<InlineData("receiver", "original call, position, ordinal")>]
[<InlineData("arity", "original call, position, ordinal")>]
[<InlineData("duplicate", "remains target-pending")>]
[<InlineData("extra-plain", "plain callback row")>]
[<InlineData("extra-claim", "no unique current required source-plan claim")>]
[<InlineData("sat", "unique same-anchor SAT premise")>]
[<InlineData("sat-invocation", "unique same-anchor SAT premise")>]
[<InlineData("unsat", "unique source-plan UNSAT outcome")>]
let ``optional Some artifact census refuses detached or incomplete conversion binding`` defect reason =
    let input, normal = witnessedOptionalSome.Value
    let rows = BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks input |> good |> BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls
    let formation, invocation, symbol, row = Assert.Single rows
    let changed =
        match defect with
        | "plain" -> {row with OptionalConversion = None}
        | "claim" -> {row with OptionalConversion = Some(1, "different-claim")}
        | "site" -> {row with Site = Fidelity.PSG.NodeId(-1)}
        | "ordinal" -> {row with Parameter = row.Parameter + 1}
        | "position" -> {row with Position = row.Position + 1}
        | "caller" -> {row with Caller = "different-caller"}
        | "receiver" -> {row with Receiver = "different-receiver"}
        | "arity" -> {row with Arity = row.Arity + 1}
        | _ -> row
    let rows =
        match defect with
        | "duplicate" -> rows @ rows
        | "extra-plain" -> rows @ [formation, invocation, symbol, {row with OptionalConversion = None}]
        | "extra-claim" -> rows @ [formation, invocation, symbol, {row with OptionalConversion = Some(1, "unissued-claim")}]
        | _ -> [formation, invocation, symbol, changed]
    let evidence = if defect = "unsat" then {normal.Evidence with Outcomes = []} else normal.Evidence
    let premises =
        if defect = "sat" then []
        elif defect = "sat-invocation" then normal.Premises |> List.map (fun premise -> {premise with Invocation = Guid.NewGuid()})
        else normal.Premises
    let source =
        Core.Types.WitnessArtifacts.SourceProofReceipt(normal.Revision, normal.Obligations, normal.Query,
            evidence, premises)
    match BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source rows [] with
    | Error actual -> Assert.Contains(reason, actual)
    | Ok () -> failwith "An incomplete optional conversion binding retained target authority."

let private optionalTargetContext () : Core.Types.Pipeline.BackEndContext =
    { NativeTools = Composer.Hosting.ManagedTools.create (); Timing = Core.Timing.silent ()
      SolverObserver = Core.Observation.emptyObserver ()
      OutputPath = "unused-optional-Some-control"; IntermediatesDir = None
      TargetTripleOverride = Some "x86_64-unknown-linux-gnu"; TargetPointerBits = Some 64
      TargetCpu = None; PlatformOS = Some "linux"; RuntimeModel = Some Clef.Compiler.NativeTypedTree.NativeTypes.RuntimeModel.Libc
      DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = true
      ExternLibraries = Set.empty; NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
      EmbeddedTarget = None; XtensaTarget = None; Deploy = false }

[<Fact>]
let ``optional Some renderer retains the source Option and materializes only its canonical code`` () =
    let input, _ = witnessedOptionalSome.Value
    let operation =
        input.Operations |> OperationStructure.flatten |> List.choose (function
            | OptionalEntryCall(_, arguments, slots, _) -> Some(arguments, slots)
            | _ -> None) |> Assert.Single
    let arguments, slots = operation
    let slot = Assert.Single slots
    let directArm = match slot.Choice with OptionalEntrySlotChoice.Direct arm -> arm | other -> failwithf "Expected direct choice: %A" other
    Assert.NotEqual(arguments[slot.Ordinal].Type, directArm.Code.Value.Type)
    let text = BackEnd.LLVM.Lowering.renderTargetModule (optionalTargetContext ()) input input.Operations |> good
    Assert.Contains("builtin.unrealized_conversion_cast", text)
    Assert.Contains("llvm.call @consume_callback", text)
    Assert.DoesNotContain("llvm.mlir.zero", text)
    Assert.Equal(NeedsTargetRealization, input.Text)

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional Some renderer refuses a shifted ordinal or flipped case intent`` case =
    let input, _ = witnessedOptionalSome.Value
    let changed =
        input.Operations |> OperationStructure.flatten |> List.choose (function
            | OptionalEntryCall(site, arguments, slots, results) ->
                Some(OptionalEntryCall(site, arguments, slots |> List.map (fun slot ->
                    if case then
                        match slot.Choice with
                        | OptionalEntrySlotChoice.Direct arm -> { slot with Choice = OptionalEntrySlotChoice.Direct { arm with CaseOrdinal = 0 } }
                        | _ -> slot
                    else { slot with Ordinal = slot.Ordinal + 1 }), results))
            | _ -> None)
    match BackEnd.LLVM.Lowering.renderTargetModule (optionalTargetContext ()) input changed with
    | Error reason -> Assert.Contains("intent differs from its original witnessed operation", reason)
    | Ok _ -> failwith "A changed optional slot acquired target realization."

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional Some renderer checks code presence against the current case and body`` flipCase =
    let input, _ = witnessedOptionalSome.Value
    let operations = input.Operations |> OperationStructure.flatten |> List.choose (function
        | OptionalEntryCall(site, arguments, slots, results) ->
            Some(OptionalEntryCall(site, arguments, slots |> List.map (fun slot ->
                match slot.Choice with
                | OptionalEntrySlotChoice.Direct arm ->
                    let changedArm = if flipCase then { arm with CaseOrdinal = 0 } else { arm with Code = None }
                    { slot with Choice = OptionalEntrySlotChoice.Direct changedArm }
                | _ -> slot), results))
        | _ -> None)
    let operation = Assert.Single operations
    // Isolate the production leaf guard. Full target admission also compares
    // against the original witnessed catalog before invoking this same leaf.
    let changed = {input with Operations = [operation]}
    match BackEnd.LLVM.Lowering.optionalEntryRenderer (optionalTargetContext ()) changed operation with
    | Error errorMsg ->
        Assert.Contains((if flipCase then "exact case, citizen" else "code presence differs"), errorMsg)
    | Ok _ -> failwith "Expected optionalEntryRenderer to reject modified arm"

// A bounded observer projection, not emitted native code or execution evidence.
// The real source/typed fixture above supplies the canonical plan and identities.
let private optionalCallbackImage () =
    let input, _ = witnessedOptionalSome.Value
    let plans = BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks input |> good
    let _, _, symbol, call = BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls plans |> Assert.Single
    let integer: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 8; IntegerBits = Some 64; Spelling = "i64"}
    let pointer: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 12; IntegerBits = None; Spelling = "ptr"}
    let voidType: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 0; IntegerBits = None; Spelling = "void"}
    let receiving: BackEnd.LLVM.EnvironmentLLVM.Instruction =
        { Index = 4; Block = 0; Opcode = 45; Bits = 0; Alignment = 0
          Operands = [BackEnd.LLVM.EnvironmentLLVM.Global symbol]; Callee = Some call.Receiver
          CallTarget = Some(BackEnd.LLVM.EnvironmentLLVM.Global call.Receiver)
          BranchCondition = None; PhiIncoming = []; MemoryType = None; AddressSpace = None
          InBounds = None; Comparison = None
          CallSignature = Some {Parameters = [pointer]; Result = voidType; CallingConvention = 0u; Variadic = false} }
    let functionAt name (parameters: BackEnd.LLVM.EnvironmentLLVM.MemoryType list) result instructions : BackEnd.LLVM.EnvironmentLLVM.Function =
        { Symbol = name; ParameterCount = parameters.Length; Parameters = parameters; Result = result
          CallingConvention = 0u; Variadic = false; Blocks = 1; Instructions = instructions; ControlFlow = [] }
    let image: BackEnd.LLVM.EnvironmentLLVM.Image =
        { Sha256 = "component-observer-image"; TargetTriple = "x86_64-unknown-linux-gnu"; DataLayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
          Functions = [functionAt symbol [integer] integer []; functionAt call.Caller [] voidType [receiving]]
          GlobalReferences = []; ByteGlobals = []; PointerGlobals = []; StructureLayouts = []; RequestedResourceLayouts = [] }
    plans, image, receiving, symbol

[<Fact>]
let ``optional Some observer binds the direct retained symbol and conversion anchor`` () =
    let plans, image, _, _ = optionalCallbackImage ()
    let actual = BackEnd.LLVM.EnvironmentArtifacts.verifyClosedCallbackImage image plans |> good |> Assert.Single
    let row = Assert.Single actual.Calls
    Assert.True(row.OptionalConversion.IsSome)
    Assert.Equal(4, row.Position)

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional Some final observed census refuses stripped conversion metadata`` strip =
    let _, source = witnessedOptionalSome.Value
    let plans, image, _, _ = optionalCallbackImage ()
    let typed = BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls plans
    let fresh = BackEnd.LLVM.EnvironmentArtifacts.verifyClosedCallbackImage image plans |> good |> Array.toList
    let observed =
        if strip then fresh |> List.map (fun callback ->
            {callback with Calls = callback.Calls |> Array.map (fun row -> {row with OptionalConversion = None})})
        else fresh
    // The full artifact path first requires fresh=previous. This isolates the
    // same subsequent census as a second defense; no native artifact is made.
    match BackEnd.LLVM.ArtifactProof.validateOptionalEntryObservedClaims source typed fresh observed [] [] [] with
    | Error reason when strip -> Assert.Contains("remains target-pending", reason)
    | Ok () when not strip -> ()
    | Error reason -> failwith reason
    | Ok () -> failwith "Stripped observed conversion metadata retained target discharge."

[<Theory>]
[<InlineData(39)>]
[<InlineData(40)>]
[<InlineData(46)>]
[<InlineData(44)>]
[<InlineData(27)>]
let ``optional Some observer refuses computed code instead of the direct retained symbol`` opcode =
    let plans, image, call, symbol = optionalCallbackImage ()
    let changed = {call with Operands = [BackEnd.LLVM.EnvironmentLLVM.Expression(opcode, [BackEnd.LLVM.EnvironmentLLVM.Global symbol])]}
    let functions =
        image.Functions |> List.map (fun fn ->
            if fn.Instructions.IsEmpty then fn else {fn with Instructions = [changed]})
    let image = {image with Functions = functions}
    match BackEnd.LLVM.EnvironmentArtifacts.verifyClosedCallbackImage image plans with
    | Error msg -> Assert.Contains("receiving operand changed its original code identity or ordinal", msg)
    | Ok _ -> failwith "Expected verifyClosedCallbackImage to fail"

[<Fact>]
let ``optional Some observer refuses an extra native code address use`` () =
    let plans, image, call, symbol = optionalCallbackImage ()
    let extra = {call with Index = 3; Opcode = 39; Callee = None; CallTarget = None; CallSignature = None
                           Operands = [BackEnd.LLVM.EnvironmentLLVM.Global symbol]}
    let functions =
        image.Functions |> List.map (fun fn ->
            if fn.Instructions.IsEmpty then fn else {fn with Instructions = [extra; call]})
    let image = {image with Functions = functions}
    match BackEnd.LLVM.EnvironmentArtifacts.verifyClosedCallbackImage image plans with
    | Error msg -> Assert.Contains("code address has an unaccounted lowered use", msg)
    | Ok _ -> failwith "Expected verifyClosedCallbackImage to fail"

[<Fact>]
let ``optional None source plan retains neutral Option intent and independent consumed promise`` () =
    let input, source = witnessedOptionalNone.Value
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    Assert.Empty(Fidelity.PSG.Integrity.check revision)
    let info, model =
        revision.Obligations |> List.choose (fun info ->
            match info.Body with Fidelity.PSG.ObligationBody.OptionalEntryAbsenceArgumentConversion model -> Some(info, model) | _ -> None) |> Assert.Single
    let account = revision.Emission.Boundary.CallbackAbsences[model.Absence]
    let actual, slot =
        input.Operations |> OperationStructure.flatten |> List.choose (function
            | OptionalEntryCall(_, [actual], [slot], _) -> Some(actual, slot)
            | _ -> None) |> Assert.Single
    let directArm = match slot.Choice with OptionalEntrySlotChoice.Direct arm -> arm | other -> failwithf "Expected direct choice: %A" other
    Assert.Equal(0, directArm.CaseOrdinal)
    Assert.True(directArm.Code.IsNone)
    Assert.Equal(NeedsTargetRealization, input.Text)
    Assert.Equal(Alex.CodeGeneration.TypeMapping.valueTypeAt revision model.Actual |> good, actual.Type)
    let text = BackEnd.LLVM.Lowering.renderTargetModule (optionalTargetContext ()) input input.Operations |> good
    Assert.Contains("llvm.mlir.zero : !llvm.ptr", text)
    let nativeCall = text.Split('\n') |> Array.find (fun line -> line.Contains("llvm.call @consume_callback"))
    Assert.DoesNotContain(Alex.Dialects.Core.Serialize.ssaToString actual.SSA, nativeCall)
    let claim = catalog.Regions |> List.collect _.ConsumedClaims |> List.filter (fun row -> row.Identity = info.Id) |> Assert.Single
    let projection = Fidelity.PSG.OptionalEntryArgumentProof.projectAbsence model |> good
    Assert.Equal(Fidelity.PSG.ResourceProof.smtLib projection.Premises, claim.Premises)
    Assert.Equal(Fidelity.PSG.ResourceProof.smtLib projection.Conclusion, claim.Proposition)
    Assert.Equal(Some account.Contract.Hypothesis.Identity, claim.HypothesisIdentity)
    Assert.NotEqual(Some revision.Emission.Boundary.CallbackInvocations[account.Invocation].Contract.Hypothesis.Identity, claim.HypothesisIdentity)
    let citizen = revision.CurrentClaims |> Map.toList |> List.find (fun (_, current) -> current = info) |> fst
    Assert.Equal<Fidelity.PSG.NodeId list>(List.exactlyOne revision.ObligationSources[citizen], claim.Participants |> List.map _.Node)
    Assert.False claim.Reusable
    let plans = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalAbsences input |> good
    let rows = BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls plans
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source [] rows |> good

[<Fact>]
let ``optional None full artifact preparation retains every tag token memory operation`` () =
    let input, _ = witnessedOptionalNone.Value
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore
    let expected = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalAbsences input |> good |> List.collect BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceMemory
    let actual = input.Operations |> OperationStructure.flatten |> List.choose (function MLIROp.MemRefOp operation -> Some operation | _ -> None)
    Assert.Equal<MemRefOp list>(actual, expected)
    Assert.Equal(3, expected.Length)

[<Theory>]
[<InlineData("tag", "exact allocation, tag, view, offset, extent or aligned store")>]
[<InlineData("duplicate", "exact allocation, tag, view, offset, extent or aligned store")>]
[<InlineData("escape", "extra or unsupported typed use, redefinition or escape")>]
[<InlineData("native-token", "exact unique original typed intent")>]
let ``optional None tag token account refuses a changed tag duplicate store or escape`` defect reason =
    let input, _ = witnessedOptionalNone.Value
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let model =
        revision.Obligations |> List.choose (fun info ->
            match info.Body with Fidelity.PSG.ObligationBody.OptionalEntryAbsenceArgumentConversion model -> Some model | _ -> None) |> Assert.Single
    let (Fidelity.PSG.NodeId construction) = model.Construction
    let receiver = revision.Emission.Boundary.Imports[revision.Emission.Boundary.Calls[model.Call].Import].Symbol
    let rewrite = function
        | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
            let tokens = body |> List.choose (function OptionalEntryCall(_, [actual], _, _) -> Some actual | _ -> None)
            let body = body |> List.collect (function
                | MLIROp.ArithOp(ArithOp.ConstI(V(node, 1), value, ty)) when value = 0I && node = construction && defect = "tag" ->
                    [MLIROp.ArithOp(ArithOp.ConstI(V(node, 1), 1I, ty))]
                | (MLIROp.MemRefOp(MemRefOp.StoreAligned(V(node, 1), _, _, _, _, _)) as operation)
                    when node = construction && defect = "duplicate" -> [operation; operation]
                | MLIROp.OptionalEntryCall(site, arguments, _, results) when site = model.Call && defect = "native-token" ->
                    [MLIROp.FuncOp(FuncCall(results, receiver, arguments))]
                | operation -> [operation])
            let body = if defect = "escape" && not tokens.IsEmpty then body @ [MLIROp.FuncOp(FuncCall([], "unaccounted-absence-token-use", tokens))] else body
            MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility))
        | operation -> operation
    let units = catalog.Units |> List.map (fun unit ->
        {unit with Definitions = unit.Definitions |> List.map (fun definition -> {definition with Operation = rewrite definition.Operation})})
    let changed = {input with Operations = List.map rewrite input.Operations; Catalog = Some {catalog with Units = units}}
    Assert.NotEqual<MLIROp list>(input.Operations, changed.Operations)
    match BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalAbsences changed with
    | Error msg -> Assert.Contains(reason, msg)
    | Ok _ -> failwith "Expected prepareOptionalAbsences to fail"

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional None renderer refuses code or a flipped case on its absence body`` flipCase =
    let input, _ = witnessedOptionalNone.Value
    let some, _ = witnessedOptionalSome.Value
    let code = some.Operations |> OperationStructure.flatten |> List.choose (function OptionalEntryCall(_, _, [{Choice = OptionalEntrySlotChoice.Direct arm}], _) -> arm.Code | _ -> None) |> Assert.Single
    let operation =
        input.Operations |> OperationStructure.flatten |> List.choose (function
            | OptionalEntryCall(site, arguments, slots, results) ->
                Some(OptionalEntryCall(site, arguments, slots |> List.map (fun slot ->
                    match slot.Choice with
                    | OptionalEntrySlotChoice.Direct arm ->
                        let changedArm = if flipCase then { arm with CaseOrdinal = 1 } else { arm with Code = Some code }
                        { slot with Choice = OptionalEntrySlotChoice.Direct changedArm }
                    | _ -> slot), results))
            | _ -> None) |> Assert.Single
    let changed = {input with Operations = [operation]}
    match BackEnd.LLVM.Lowering.optionalEntryRenderer (optionalTargetContext ()) changed operation with
    | Error errorMsg ->
        Assert.Contains((if flipCase then "exact case, citizen" else "code presence differs"), errorMsg)
    | Ok _ -> failwith "Expected optionalEntryRenderer to reject modified absence arm"

[<Theory>]
[<InlineData("missing", "claim-bound absence row")>]
[<InlineData("duplicate", "claim-bound absence row")>]
[<InlineData("claim", "claim-bound absence row")>]
[<InlineData("case", "claim-bound absence row")>]
[<InlineData("ordinal", "exact account, call")>]
[<InlineData("site", "exact account, call")>]
[<InlineData("position", "exact account, call")>]
[<InlineData("callback", "claim-bound absence row")>]
[<InlineData("sat", "unique same-anchor SAT premise")>]
let ``optional None artifact census refuses incomplete or cross-kind conversion binding`` defect reason =
    let input, normal = witnessedOptionalNone.Value
    let quote, invocation, row = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalAbsences input |> good |> BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls |> Assert.Single
    let changed =
        match defect with
        | "claim" -> {row with OptionalConversion = Some(0, "wrong-anchor")}
        | "case" -> {row with OptionalConversion = Some(1, snd row.OptionalConversion.Value)}
        | "ordinal" -> {row with Parameter = row.Parameter + 1}
        | "site" -> {row with Site = Fidelity.PSG.NodeId(-1)}
        | "position" -> {row with Position = row.Position + 1}
        | _ -> row
    let absences =
        match defect with
        | "missing" | "callback" -> []
        | "duplicate" -> [quote, invocation, row; quote, invocation, row]
        | _ -> [quote, invocation, changed]
    let callbacks =
        if defect = "callback" then
            let some, _ = witnessedOptionalSome.Value
            BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks some |> good |> BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls
            |> List.map (fun (formation, invocation, symbol, callback) -> formation, invocation, symbol, {callback with OptionalConversion = Some(1, snd row.OptionalConversion.Value)})
        else []
    let source = Core.Types.WitnessArtifacts.SourceProofReceipt(normal.Revision, normal.Obligations, normal.Query,
        normal.Evidence, if defect = "sat" then [] else normal.Premises)
    match BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source callbacks absences with
    | Error actual -> Assert.Contains(reason, actual)
    | Ok () -> failwith "An incomplete or cross-kind absence conversion acquired target authority."

[<Fact>]
let ``optional Some artifact census refuses an absence row carrying its anchor`` () =
    let some, source = witnessedOptionalSome.Value
    let someRow = BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks some |> good |> BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls |> Assert.Single
    let _, _, _, expected = someRow
    let none, _ = witnessedOptionalNone.Value
    let quote, invocation, absent = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalAbsences none |> good |> BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls |> Assert.Single
    let substituted = {absent with Site = expected.Site; Parameter = expected.Parameter
                                   OptionalConversion = Some(0, snd expected.OptionalConversion.Value)}
    match BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims some source [] [quote, invocation, substituted] with
    | Error reason -> Assert.Contains("claim-bound Some callback row", reason)
    | Ok () -> failwith "An absence row fulfilled a Some source claim."

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional None reader refuses withdrawn or stale absence quote facts`` withdraw =
    let input, _ = witnessedOptionalNone.Value
    let revision = Alex.Correspondence.graph input.Catalog.Value.Scope
    let model =
        revision.Obligations |> List.choose (fun info ->
            match info.Body with Fidelity.PSG.ObligationBody.OptionalEntryAbsenceArgumentConversion model -> Some model | _ -> None) |> Assert.Single
    let boundary = revision.Emission.Boundary
    let account = boundary.CallbackAbsences[model.Absence]
    let accounts =
        if withdraw then boundary.CallbackAbsences.Remove model.Absence
        else boundary.CallbackAbsences.Add(model.Absence,
            {account with Contract = {account.Contract with Hypothesis = {account.Contract.Hypothesis with Version = "stale-version"}}})
    let changed = {revision with Emission = {revision.Emission with Boundary = {boundary with CallbackAbsences = accounts}}}
    let call = boundary.Calls[model.Call]
    match BoundaryAbi.optionalEntryAbsenceConversionAt changed call model.Parameter call.Arguments[model.Parameter] with
    | Error reason -> Assert.Contains((if withdraw then "exact current source account" else "stale published source facts"), reason)
    | Ok _ -> failwith "A withdrawn or stale absence account retained conversion authority."

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional None census refuses a detached source receipt or withdrawn current claims`` detached =
    let input, normal = witnessedOptionalNone.Value
    let rows = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalAbsences input |> good |> BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls
    // Value-equal structural copy of the same Revision passes without CLR heap-identity dependency
    let equalRevision = { normal.Revision with Edges = normal.Revision.Edges }
    Assert.NotSame(normal.Revision, equalRevision)
    let equalSource =
        Core.Types.WitnessArtifacts.SourceProofReceipt(
            equalRevision, normal.Obligations, normal.Query, normal.Evidence, normal.Premises)
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input equalSource [] rows |> good
    // A genuinely different checked Revision (detached) or withdrawn obligations refuses
    let detachedRevision = { normal.Revision with DeclarationRoots = [] }
    Assert.NotEqual<Fidelity.PSG.Revision>(normal.Revision, detachedRevision)
    let source =
        Core.Types.WitnessArtifacts.SourceProofReceipt(
            (if detached then detachedRevision else normal.Revision),
            (if detached then normal.Obligations else []), normal.Query, normal.Evidence, normal.Premises)
    match BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source [] rows with
    | Error reason -> Assert.Contains("source-plan ledger differs from its exact current required citizens", reason)
    | Ok () -> failwith "A detached source receipt or withdrawn claim census retained target authority."

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional None consumed proof refuses changed premise or ordered source support`` support =
    let input, _ = witnessedOptionalNone.Value
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let identity =
        revision.Obligations |> List.choose (fun info ->
            match info.Body with Fidelity.PSG.ObligationBody.OptionalEntryAbsenceArgumentConversion _ -> Some info.Id | _ -> None) |> Assert.Single
    let regions =
        catalog.Regions |> List.map (fun region ->
            let claims =
                region.ConsumedClaims |> List.map (fun claim ->
                    if claim.Identity <> identity then claim
                    elif support then {claim with Participants = List.rev claim.Participants}
                    else {claim with Premises = "true"})
            {region with ConsumedClaims = claims})
    match Core.WitnessArtifacts.finalizeConsumedProofs {catalog with Regions = regions} with
    | Error reason -> Assert.Contains("stored region claim account is missing, changed or extra", reason)
    | Ok _ -> failwith "A changed absence claim retained currentness with identical code operations."

// Projection-only LLVM observations use the real published source and typed
// absence plan. They certify no emitted artifact or foreign execution.
let private optionalAbsenceImage () =
    let input, _ = witnessedOptionalNone.Value
    let plans = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalAbsences input |> good
    let _, _, call = BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls plans |> Assert.Single
    let pointer: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 12; IntegerBits = None; Spelling = "ptr"}
    let voidType: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 0; IntegerBits = None; Spelling = "void"}
    let receiving: BackEnd.LLVM.EnvironmentLLVM.Instruction =
        { Index = 4; Block = 0; Opcode = 45; Bits = 0; Alignment = 0
          Operands = [BackEnd.LLVM.EnvironmentLLVM.NullPointer]; Callee = Some call.Receiver
          CallTarget = Some(BackEnd.LLVM.EnvironmentLLVM.Global call.Receiver)
          BranchCondition = None; PhiIncoming = []; MemoryType = None; AddressSpace = None
          InBounds = None; Comparison = None
          CallSignature = Some {Parameters = [pointer]; Result = voidType; CallingConvention = 0u; Variadic = false} }
    let fn: BackEnd.LLVM.EnvironmentLLVM.Function =
        { Symbol = call.Caller; ParameterCount = 0; Parameters = []; Result = voidType
          CallingConvention = 0u; Variadic = false; Blocks = 1; Instructions = [receiving]; ControlFlow = [] }
    let image: BackEnd.LLVM.EnvironmentLLVM.Image =
        { Sha256 = "absence-observer-projection"; TargetTriple = "x86_64-unknown-linux-gnu"; DataLayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
          Functions = [fn]; GlobalReferences = []; ByteGlobals = []; PointerGlobals = []; StructureLayouts = []; RequestedResourceLayouts = [] }
    plans, image, receiving

[<Fact>]
let ``optional None observer binds direct null at the exact foreign ordinal`` () =
    let plans, image, _ = optionalAbsenceImage ()
    let observed = BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalAbsenceImage image plans |> good |> Assert.Single
    Assert.Equal(4, observed.Call.Position)
    Assert.True(observed.Call.OptionalConversion.IsSome)

[<Theory>]
[<InlineData(40)>]
[<InlineData(46)>]
[<InlineData(44)>]
[<InlineData(27)>]
let ``optional None observer refuses computed null instead of direct absence`` opcode =
    let plans, image, call = optionalAbsenceImage ()
    let computed = BackEnd.LLVM.EnvironmentLLVM.Expression(opcode, [BackEnd.LLVM.EnvironmentLLVM.Integer(64, 0L)])
    let changed = {image with Functions = image.Functions |> List.map (fun fn -> {fn with Instructions = [{call with Operands = [computed]}]}) }
    match BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalAbsenceImage changed plans with
    | Error msg -> Assert.Contains("not direct null at its exact receiving ordinal", msg)
    | Ok _ -> failwith "Expected verifyOptionalAbsenceImage to fail"

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``optional None final observed census refuses stripped conversion metadata`` strip =
    let _, source = witnessedOptionalNone.Value
    let plans, image, _ = optionalAbsenceImage ()
    let typed = BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls plans
    let fresh = BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalAbsenceImage image plans |> good |> Array.toList
    let observed = if strip then fresh |> List.map (fun row -> {row with Call = {row.Call with OptionalConversion = None}}) else fresh
    match BackEnd.LLVM.ArtifactProof.validateOptionalEntryObservedClaims source [] [] [] typed fresh observed with
    | Error reason when strip -> Assert.Contains("remains target-pending", reason)
    | Ok () when not strip -> ()
    | Error reason -> failwith reason
    | Ok () -> failwith "Stripped observed absence metadata retained target authority."

// Projection-only observations below use genuine mixed source/typed plans.
// They establish neither emitted bitcode nor native execution.
let private mixedOptionalImage reverse aliases =
    let input, source = mixedOptionalFixtures[(reverse, aliases)].Value
    let callbacks, absences = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries input |> good
    let callbackRows = BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls callbacks
    let _, _, symbol, first = List.head callbackRows
    let expected =
        (callbackRows |> List.map (fun (_, _, symbol, call) -> call, BackEnd.LLVM.EnvironmentLLVM.Global symbol))
        @ (BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls absences |> List.map (fun (_, _, call) -> call, BackEnd.LLVM.EnvironmentLLVM.NullPointer))
        |> List.sortBy (fst >> _.Position)
    let integer: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 8; IntegerBits = Some 64; Spelling = "i64"}
    let pointer: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 12; IntegerBits = None; Spelling = "ptr"}
    let voidType: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 0; IntegerBits = None; Spelling = "void"}
    let calls: BackEnd.LLVM.EnvironmentLLVM.Instruction list = expected |> List.mapi (fun index (call, operand) ->
        { Index = 4 + index; Block = 0; Opcode = 45; Bits = 0; Alignment = 0
          Operands = [operand]; Callee = Some call.Receiver; CallTarget = Some(BackEnd.LLVM.EnvironmentLLVM.Global call.Receiver)
          BranchCondition = None; PhiIncoming = []; MemoryType = None; AddressSpace = None; InBounds = None; Comparison = None
          CallSignature = Some {Parameters = [pointer]; Result = voidType; CallingConvention = 0u; Variadic = false} })
    let fn name parameters result instructions: BackEnd.LLVM.EnvironmentLLVM.Function =
        { Symbol = name; ParameterCount = List.length parameters; Parameters = parameters; Result = result
          CallingConvention = 0u; Variadic = false; Blocks = 1; Instructions = instructions; ControlFlow = [] }
    let image: BackEnd.LLVM.EnvironmentLLVM.Image =
        { Sha256 = "mixed-observer-projection"; TargetTriple = "x86_64-unknown-linux-gnu"; DataLayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
          Functions = [fn symbol [integer] integer []; fn first.Caller [] voidType calls]
          GlobalReferences = []; ByteGlobals = []; PointerGlobals = []; StructureLayouts = []; RequestedResourceLayouts = [] }
    input, source, callbacks, absences, image, expected

[<Theory>]
[<InlineData(false, false)>]
[<InlineData(true, false)>]
[<InlineData(false, true)>]
let ``mixed optional source plans share one complete token and receiving inventory`` reverse aliases =
    let input, source, callbacks, absences, image, expected = mixedOptionalImage reverse aliases
    let count = if aliases then 4 else 2
    let typedCallbacks = BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls callbacks
    let typedAbsences = BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls absences
    Assert.Equal(count, expected.Length)
    Assert.Equal(count / 2, typedCallbacks.Length)
    Assert.Equal(count / 2, typedAbsences.Length)
    Assert.Equal(1, expected |> List.map (fst >> _.Caller) |> Set.ofList |> Set.count)
    Assert.Equal(1, expected |> List.map (fst >> _.Receiver) |> Set.ofList |> Set.count)
    let revision = Alex.Correspondence.graph input.Catalog.Value.Scope
    let constructions = revision.Emission.Boundary.Calls.Values |> Seq.collect (fun call -> call.Arguments |> List.choose _.OptionalEntry) |> Seq.map (directOptional >> _.Construction) |> Set.ofSeq
    Assert.Equal(2, constructions.Count)
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore
    let memory = (callbacks |> List.collect BackEnd.LLVM.EnvironmentArtifacts.closedCallbackMemory)
                 @ (absences |> List.collect BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceMemory) |> List.distinct
    let actual = input.Operations |> OperationStructure.flatten |> List.choose (function MLIROp.MemRefOp operation -> Some operation | _ -> None)
    Assert.Equal<MemRefOp list>(List.sort actual, List.sort memory)
    Assert.Equal(6, memory.Length)
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source typedCallbacks typedAbsences |> good
    let observedCallbacks, observedAbsences = BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalEntriesImage image callbacks absences |> good
    Assert.Equal(count, observedCallbacks |> Array.sumBy (fun row -> row.Calls.Length) |> (+) observedAbsences.Length)
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryObservedClaims source typedCallbacks
        (Array.toList observedCallbacks) (Array.toList observedCallbacks) typedAbsences
        (Array.toList observedAbsences) (Array.toList observedAbsences) |> good

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``shared optional Some retains each ordinal activation with one formation and token`` alias =
    let nodeValue (Fidelity.PSG.NodeId value) = value
    let input, source = sharedOptionalSomeFixtures[alias].Value
    let revision = Alex.Correspondence.graph input.Catalog.Value.Scope
    let models = revision.Obligations |> List.choose (fun claim ->
        match claim.Body with
        | Fidelity.PSG.ObligationBody.OptionalEntryArgumentConversion model -> Some(claim, model)
        | _ -> None) |> List.sortBy (snd >> _.Parameter)
    Assert.Equal(2, models.Length)
    Assert.Equal<int list>([0; 1], models |> List.map (snd >> _.Parameter))
    Assert.Single(models |> List.map (snd >> _.Formation) |> List.distinct) |> ignore
    Assert.Single(models |> List.map (snd >> _.Construction) |> List.distinct) |> ignore
    Assert.Equal(2, models |> List.map (snd >> _.Invocation) |> List.distinct |> List.length)
    let callbacks, absences = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries input |> good
    Assert.Empty absences
    let typed = BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls callbacks
    Assert.Equal(2, typed.Length)
    Assert.Single(typed |> List.map (fun (_, _, _, call) -> call.Site, call.Position) |> List.distinct) |> ignore
    let _, _, symbol, first = typed.Head
    input.Operations |> OperationStructure.flatten |> List.filter (function
        | MLIROp.FuncOp(FuncDef(name, _, _, _, _)) -> name = symbol
        | _ -> false) |> Assert.Single |> ignore
    input.Operations |> OperationStructure.flatten |> List.filter (function
        | MLIROp.OptionalEntryCall(site, _, _, _) -> site = first.Site
        | _ -> false) |> Assert.Single |> ignore
    let integer: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 8; IntegerBits = Some 64; Spelling = "i64"}
    let pointer: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 12; IntegerBits = None; Spelling = "ptr"}
    let voidType: BackEnd.LLVM.EnvironmentLLVM.MemoryType = {Kind = 0; IntegerBits = None; Spelling = "void"}
    let receiving: BackEnd.LLVM.EnvironmentLLVM.Instruction =
        { Index = 4; Block = 0; Opcode = 45; Bits = 0; Alignment = 0
          Operands = [BackEnd.LLVM.EnvironmentLLVM.Global symbol; BackEnd.LLVM.EnvironmentLLVM.Global symbol]
          Callee = Some first.Receiver; CallTarget = Some(BackEnd.LLVM.EnvironmentLLVM.Global first.Receiver)
          BranchCondition = None; PhiIncoming = []; MemoryType = None; AddressSpace = None; InBounds = None; Comparison = None
          CallSignature = Some {Parameters = [pointer; pointer]; Result = voidType; CallingConvention = 0u; Variadic = false} }
    let fn name parameters result instructions: BackEnd.LLVM.EnvironmentLLVM.Function =
        { Symbol = name; ParameterCount = List.length parameters; Parameters = parameters; Result = result
          CallingConvention = 0u; Variadic = false; Blocks = 1; Instructions = instructions; ControlFlow = [] }
    let image: BackEnd.LLVM.EnvironmentLLVM.Image =
        { Sha256 = "shared-optional-observer-projection"; TargetTriple = "x86_64-unknown-linux-gnu"; DataLayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
          Functions = [fn symbol [integer] integer []; fn first.Caller [] voidType [receiving]]
          GlobalReferences = []; ByteGlobals = []; PointerGlobals = []; StructureLayouts = []; RequestedResourceLayouts = [] }
    let observed, absent = BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalEntriesImage image callbacks absences |> good
    Assert.Empty absent
    Assert.Equal(2, observed.Length)
    for claim, model in models do
        let invocation = revision.Emission.Boundary.CallbackInvocations[model.Invocation]
        let evidence = observed |> Array.filter (fun row -> row.Invocation = nodeValue model.Invocation) |> Assert.Single
        let call = Assert.Single evidence.Calls
        Assert.Equal(model.Parameter, call.Parameter)
        Assert.Equal(Some(1, claim.Id), call.OptionalConversion)
        Assert.Equal(nodeValue invocation.Import, evidence.Import)
        Assert.Equal(nodeValue invocation.Formal, evidence.Formal)
        Assert.Equal(nodeValue invocation.Scope, evidence.Scope)
        Assert.Equal(invocation.Contract.Hypothesis, evidence.Hypothesis)
        let consumed = input.Catalog.Value.Regions |> List.collect _.ConsumedClaims |> List.filter (fun row -> row.Identity = claim.Id) |> Assert.Single
        Assert.Equal(Some invocation.Contract.Hypothesis.Identity, consumed.HypothesisIdentity)
        Assert.False consumed.Reusable
    Assert.Equal(2, observed |> Array.map _.Hypothesis |> Array.distinct |> Array.length)
    let memory = callbacks |> List.collect BackEnd.LLVM.EnvironmentArtifacts.closedCallbackMemory |> List.distinct
    Assert.Equal(3, memory.Length)
    let actual = input.Operations |> OperationStructure.flatten |> List.choose (function MLIROp.MemRefOp operation -> Some operation | _ -> None)
    Assert.Equal<MemRefOp list>(List.sort actual, List.sort memory)
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source typed [] |> good
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryObservedClaims source typed (Array.toList observed) (Array.toList observed) [] [] [] |> good
    // A clean representative permutation changes no citizen or invocation use.
    let formation = (snd models.Head).Formation
    let entry = revision.Emission.Boundary.ClosedEntries[formation]
    let other = models |> List.map (snd >> _.Invocation) |> List.find ((<>) entry.Invocation)
    let boundary = {revision.Emission.Boundary with ClosedEntries = revision.Emission.Boundary.ClosedEntries.Add(formation, {entry with Invocation = other})}
    let swapped = {revision with Emission = {revision.Emission with Boundary = boundary}}
    Assert.Empty(Fidelity.PSG.Integrity.check swapped)
    Assert.Equal<Map<Fidelity.PSG.NodeId, Fidelity.PSG.ObligationInfo>>(revision.CurrentClaims, swapped.CurrentClaims)
    let alternate, _ = witnessOptional swapped
    Assert.Equal<MLIROp list>(input.Operations, alternate.Operations)
    let alternateCallbacks, alternateAbsences = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries alternate |> good
    let alternateObserved, _ = BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalEntriesImage image alternateCallbacks alternateAbsences |> good
    Assert.Equal<BackEnd.LLVM.EnvironmentArtifacts.ClosedCallbackEvidence list>(
        observed |> Array.toList |> List.sortBy _.Invocation,
        alternateObserved |> Array.toList |> List.sortBy _.Invocation)
    Assert.Equal<MemRefOp list>(memory, alternateCallbacks |> List.collect BackEnd.LLVM.EnvironmentArtifacts.closedCallbackMemory |> List.distinct)
    BackEnd.LLVM.ArtifactProof.prepare alternate |> good |> ignore

[<Theory>]
[<InlineData("invocation", "Optional native-entry boundary conversion requires target-pathway authority; this consumer does not admit it.")>]
[<InlineData("abi", "Environment artifact correspondence: Shared optional callback invocation disagrees with its common native ABI or extent.")>]
[<InlineData("extent", "Environment artifact correspondence: Optional callback changed its exact per-use invocation, import or ordinal.")>]
let ``shared optional Some refuses borrowed invocation incompatible ABI or retirement context`` defect reason =
    let input, _ = sharedOptionalSomeFixtures[false].Value
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let claims = revision.CurrentClaims |> Map.toList |> List.choose (fun (id, claim) ->
        match claim.Body with
        | Fidelity.PSG.ObligationBody.OptionalEntryArgumentConversion model -> Some(id, claim, model)
        | _ -> None) |> List.sortBy (fun (_, _, model) -> model.Parameter)
    let _, _, first = claims[0]
    let id, claim, second = claims[1]
    let changed =
        if defect = "invocation" then
            let claim = {claim with Body = Fidelity.PSG.ObligationBody.OptionalEntryArgumentConversion {second with Invocation = first.Invocation}}
            {revision with CurrentClaims = revision.CurrentClaims.Add(id, claim)
                           Obligations = revision.Obligations |> List.map (fun old -> if old.Id = claim.Id then claim else old)}
        else
            let invocation = revision.Emission.Boundary.CallbackInvocations[second.Invocation]
            let invocation =
                if defect = "abi" then {invocation with Signature = {invocation.Signature with Parameters = [Fidelity.PSG.BoundaryScalar.Integer(32, true)]}}
                else {invocation with Extent = Fidelity.PSG.BoundaryCallbackExtent.ProcessExit(None, 0)}
            let boundary = {revision.Emission.Boundary with CallbackInvocations = revision.Emission.Boundary.CallbackInvocations.Add(second.Invocation, invocation)}
            {revision with Emission = {revision.Emission with Boundary = boundary}}
    let changed = {input with Catalog = Some {catalog with Scope = Alex.Correspondence.beginWholeGraphWitness changed}}
    match BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries changed with
    | Error msg -> Assert.Equal(reason, msg)
    | Ok _ -> failwith "Expected prepareOptionalEntries to fail"
    Assert.Equal<MLIROp list>(input.Operations, changed.Operations)
    Assert.Equal(input.Text, changed.Text)

[<Theory>]
[<InlineData("swap", "Closed callback lowered receiving operand changed its original code identity or ordinal.")>]
[<InlineData("missing", "Native entry complete receiving-call inventory changed.")>]
[<InlineData("extra", "Native entry complete receiving-call inventory changed.")>]
let ``mixed optional observer refuses swapped missing or extra receiving calls`` defect reason =
    let _, _, callbacks, absences, image, _ = mixedOptionalImage false false
    let functions = image.Functions |> List.map (fun fn ->
        if fn.Instructions.IsEmpty then fn else
        let first, second = fn.Instructions[0], fn.Instructions[1]
        let calls =
            match defect with
            | "swap" -> [{first with Operands = second.Operands}; {second with Operands = first.Operands}]
            | "missing" -> [first]
            | "extra" -> [first; second; {second with Index = second.Index + 1}]
            | _ -> failwith "Unknown mixed inventory control"
        {fn with Instructions = calls})
    match BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalEntriesImage {image with Functions = functions} callbacks absences with
    | Error msg -> Assert.Equal("Environment artifact correspondence: " + reason, msg)
    | Ok _ -> failwith "Expected verifyOptionalEntriesImage to fail"

[<Theory>]
[<InlineData("collision", "Native entry typed receiving-call ordinals are duplicated.")>]
[<InlineData("ordinal", "Native entry typed receiving-call ordinal is out of range.")>]
[<InlineData("arity", "Native entry typed receiving-call signatures disagree.")>]
[<InlineData("signature", "Native entry typed receiving-call signatures disagree.")>]
let ``mixed optional shared observer refuses cross-kind ordinal and signature disagreement`` defect reason =
    let input, _, _, _, image, expected = mixedOptionalImage false false
    let revision = Alex.Correspondence.graph input.Catalog.Value.Scope
    let first, code = expected[0]
    let absent, nullValue = expected[1]
    let imported = revision.Emission.Boundary.Imports[revision.Emission.Boundary.Calls[first.Site].Import]
    let parameters, results = BoundaryAbi.parametersIn revision.Emission.Boundary imported |> good, BoundaryAbi.results imported |> good
    let absent =
        match defect with
        | "collision" -> {absent with Site = first.Site; Position = first.Position}
        | "ordinal" -> {absent with Parameter = 1}
        | "arity" -> {absent with Arity = absent.Arity + 1}
        | _ -> absent
    let rows = [first, parameters, results, code
                absent, (if defect = "signature" then [TInt(IntWidth 32)] else parameters), results, nullValue]
    let image =
        if defect <> "collision" then image
        else {image with Functions = image.Functions |> List.map (fun fn -> {fn with Instructions = fn.Instructions |> List.truncate 1})}
    // Isolate the same production matcher without constructing private plans.
    match BackEnd.LLVM.EnvironmentArtifacts.receivingCalls image rows with
    | Error msg -> Assert.Equal("Environment artifact correspondence: " + reason, msg)
    | Ok _ -> failwith "Expected receivingCalls to fail"

[<Theory>]
[<InlineData("duplicate", "Optional absence token changed its exact allocation, tag, view, offset, extent or aligned store.")>]
[<InlineData("escape", "Optional absence token has an extra or unsupported typed use, redefinition or escape.")>]
[<InlineData("cross-load", "Optional callback token has an extra or unsupported typed use, redefinition or escape.")>]
let ``mixed optional shared token inventory refuses duplicate store escape or cross-kind load`` defect reason =
    let input, _, _, _, _, _ = mixedOptionalImage false false
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let model =
        revision.Obligations |> List.choose (fun info ->
            match info.Body with Fidelity.PSG.ObligationBody.OptionalEntryAbsenceArgumentConversion model -> Some model | _ -> None) |> List.exactlyOne
    let (Fidelity.PSG.NodeId construction) = model.Construction
    let tag, view, index = V(construction, 1), V(construction, 2), V(construction, 3)
    let rewrite = function
        | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
            let tokens = body |> List.choose (function OptionalEntryCall(_, arguments, [{Ordinal = ord; Choice = OptionalEntrySlotChoice.Direct {CaseOrdinal = 0}}], _) -> Some arguments[ord] | _ -> None)
            let body = body |> List.collect (function
                | (MLIROp.MemRefOp(MemRefOp.StoreAligned(actual, _, _, _, _, _)) as operation) when actual = tag && defect = "duplicate" -> [operation; operation]
                | operation -> [operation])
            let body =
                if tokens.IsEmpty then body
                elif defect = "escape" then body @ [MLIROp.FuncOp(FuncCall([], "unaccounted-mixed-token-use", tokens))]
                elif defect = "cross-load" then body @ [MLIROp.MemRefOp(MemRefOp.LoadAligned(V(construction, 99), view, [index], TInt(IntWidth 8), TMemRefStatic(1, TInt(IntWidth 8)), 1))]
                else body
            MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility))
        | operation -> operation
    let units = catalog.Units |> List.map (fun unit ->
        {unit with Definitions = unit.Definitions |> List.map (fun definition -> {definition with Operation = rewrite definition.Operation})})
    let changed = {input with Operations = List.map rewrite input.Operations; Catalog = Some {catalog with Units = units}}
    Assert.NotEqual<MLIROp list>(input.Operations, changed.Operations)
    match BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries changed with
    | Error msg -> Assert.Equal("Environment artifact correspondence: " + reason, msg)
    | Ok _ -> failwith "Expected prepareOptionalEntries to fail"

// These are typed conditional-proof fixtures. The real source owner's
// publication/incidence controls are separate; no foreign code is executed.
let private conditionalModel
    lower
    upper
    arguments
    resultRange
    destination
    abiRange
    : Fidelity.PSG.ForeignResultCoverageModel =
    {
        Application =
            {
                Declaration = Fidelity.PSG.NodeId 1
                Call = Fidelity.PSG.NodeId 2
                Context = []
                Hypothesis =
                    Some
                        {
                            Quote = Fidelity.PSG.NodeId 3
                            Declaration = Fidelity.PSG.NodeId 1
                            Identity = "posix.read"
                            Version = "fixture-v1"
                            Source = "pilot:read"
                            Lower = lower
                            Upper = upper
                        }
                Arguments =
                    arguments
                    |> List.map (fun (index, range) ->
                        {
                            Fidelity.PSG.ForeignResultArgument.Index = index
                            Node = Fidelity.PSG.NodeId(10 + index)
                            Enclosure = range
                        })
            }
        Role = Fidelity.PSG.ForeignResultProofRole.LogicalCoverage
        ResultRange = resultRange
        Destination = destination
        DestinationDeclaration = None
        Abi = Some(Fidelity.PSG.NodeId 4)
        AbiRange = abiRange
        AbiIdentity = None
        DestinationIdentity = None
    }

let private conditionalRevision model =
    let graph, _ = scalar.Value
    let original = Fixtures.publish graph

    let obligation: Fidelity.PSG.ObligationInfo =
        {
            Id = "foreign_read_result"
            Kind = "foreign-result-coverage"
            Logic = "QF_LIA"
            Statement = "External read result fits its inferred range and destination"
            Source = "conditional-proof.clef:7:3"
            Refs = []
            Body = Fidelity.PSG.ObligationBody.ForeignResultCoverage model
        }

    let projection = Fidelity.PSG.ForeignResultCoverage.ofModel model |> good

    let query =
        [ "(set-logic QF_LIA)"; sprintf "(declare-fun %s () Bool)" obligation.Id ]
        @ Fidelity.PSG.ForeignResultCoverage.refutation obligation.Id projection
        @ [ "(check-sat)" ]
        |> String.concat "\n"

    { original with
        Obligations = [ obligation ]
        ObligationQuery = query
    }

[<Theory>]
[<InlineData("read")>]
[<InlineData("constant-pointer")>]
let ``conditional foreign proof records satisfiable premises separately`` shape =
    let bounded (lower: int) (upper: int) =
        Fidelity.PSG.ValueRange.Bounded(bigint lower, bigint upper)

    let constant (value: int) =
        Fidelity.PSG.ForeignResultBound.Constant(bigint value)

    let model =
        if shape = "read" then
            conditionalModel
                (constant -1)
                (Fidelity.PSG.ForeignResultBound.Argument 2)
                [ 0, Fidelity.PSG.ValueRange.Unbounded; 2, bounded 0 16 ]
                (bounded -1 16)
                (bounded -1 16)
                (bounded -128 127)
        else
            conditionalModel
                (constant 3)
                (constant 3)
                [ 0, Fidelity.PSG.ValueRange.Unbounded ]
                (bounded 3 3)
                (bounded 0 16)
                (bounded -128 127)

    let revision = conditionalRevision model
    let receipt = Core.ProofDispatch.dischargeSource revision None |> good
    let premises = Assert.Single receipt.Premises
    Assert.Equal("sat", (Assert.Single premises.Outcomes).Verdict)
    Assert.Equal("unsat", (Assert.Single receipt.Evidence.Outcomes).Verdict)
    Assert.Equal(receipt.Evidence.Invocation, premises.Invocation)
    Assert.Equal<Core.Types.WitnessArtifacts.ProofTool list>(receipt.Evidence.Tools, premises.Tools)
    let text = Alex.Traversal.SMTTransfer.transfer revision.Obligations |> good
    Assert.Contains("foreign_result", text)
    Assert.DoesNotContain("foreign_arg_0", text)
    let scope = Alex.Correspondence.beginWholeGraphWitness revision

    let proof: Core.Types.WitnessArtifacts.ProofEnvelope =
        {
            Scope = scope
            Source = Some receipt
            Obligations = revision.Obligations
            Operations = Alex.Traversal.SMTTransfer.operations revision.Obligations |> good
            Text = text
            Mlir = None
        }

    let lowered = Core.ProofDispatch.dischargeMlir proof None |> good
    Assert.Equal("unsat", (Assert.Single lowered.Evidence.Outcomes).Verdict)
    // The conditional receipt's separate SAT account cannot be withdrawn
    // while the identical UNSAT conclusion is retained.
    let incomplete =
        Core.Types.WitnessArtifacts.SourceProofReceipt(
            revision,
            receipt.Obligations,
            receipt.Query,
            receipt.Evidence,
            []
        )

    match Core.WitnessArtifacts.validateProof scope { proof with Source = Some incomplete } with
    | Error reason -> Assert.Contains("exact satisfiable-premise evidence", reason)
    | Ok _ -> failwith "An UNSAT conclusion hid missing premise-satisfiability evidence"

// Projection-only finite models exercise the dispatcher and receipt boundary;
// these fixtures do not claim source incidence or foreign execution authority.
let private snapshotBorrowObligation minimum maximum : Fidelity.PSG.ObligationInfo =
    let capacity = max 0I maximum
    { Id = "snapshot_borrow_claim"; Kind = "snapshot-borrow-bound"; Logic = "QF_LIA"
      Statement = "Stipulated same-activation snapshot count domain"; Source = "snapshot-projection.clef:1:1"; Refs = []
      Body = Fidelity.PSG.ObligationBody.SnapshotBorrowBound(Fidelity.PSG.NodeId 101, Fidelity.PSG.NodeId 102,
                  Fidelity.PSG.NodeId 103, Fidelity.PSG.NodeId 104, minimum, maximum, 1I, capacity) }

[<Theory>]
[<InlineData("0", "8")>]
[<InlineData("5", "17")>]
[<InlineData("1180591620717411303424", "1180591620717411303440")>]
let ``snapshot borrow projection retains one symbolic count and exact bigint bounds`` (minimum: string) (maximum: string) =
    let minimum, maximum = bigint.Parse minimum, bigint.Parse maximum
    let obligation = snapshotBorrowObligation minimum maximum
    let operations = Alex.Traversal.SMTTransfer.operations [obligation] |> good |> OperationStructure.flatten
    let counts = operations |> List.choose (function MLIROp.SMTOp(SMTDeclareFun(_, name, SMTInt)) -> Some name | _ -> None)
    Assert.Equal<string list>(["snapshot_allocation_capacity"; "snapshot_copy_extent"; "snapshot_count"], counts)
    let constants = operations |> List.choose (function MLIROp.SMTOp(SMTBigIntConstant(_, value)) -> Some value | _ -> None)
    Assert.Contains(minimum, constants)
    Assert.Contains(maximum, constants)
    Assert.All(constants, fun value -> Assert.True(value = 0I || value = 1I || value = minimum || value = maximum))
    let changedIds =
        { obligation with
            Body = Fidelity.PSG.ObligationBody.SnapshotBorrowBound(
                Fidelity.PSG.NodeId 201, Fidelity.PSG.NodeId 202, Fidelity.PSG.NodeId 203, Fidelity.PSG.NodeId 204, minimum, maximum, 1I, max 0I maximum) }
    Assert.Equal(Alex.Traversal.SMTTransfer.transfer [obligation], Alex.Traversal.SMTTransfer.transfer [changedIds])
    let queries = Core.WitnessArtifacts.conditionalPremises [obligation] |> good
    let held, query = Assert.Single queries
    Assert.Equal(obligation, held)
    Assert.Contains("snapshot_count", query)

[<Theory>]
[<InlineData("-1", "8")>]
[<InlineData("8", "7")>]
let ``snapshot borrow projection refuses negative or empty count domains`` (minimum: string) (maximum: string) =
    let minimum, maximum = bigint.Parse minimum, bigint.Parse maximum
    let obligation = snapshotBorrowObligation minimum maximum
    let reason =
        match Fidelity.PSG.SnapshotBorrowProof.ofBounds (Fidelity.PSG.NodeId 101) (Fidelity.PSG.NodeId 102) (Fidelity.PSG.NodeId 103) (Fidelity.PSG.NodeId 104) minimum maximum 1I (max 0I maximum) with
        | Error reason -> reason
        | Ok _ -> failwith "An invalid snapshot count domain was projected"
    match Alex.Traversal.SMTTransfer.operations [obligation] with
    | Error actual -> Assert.Contains(reason, actual)
    | Ok _ -> failwith "An invalid snapshot count domain was transferred"
    match Core.WitnessArtifacts.conditionalPremises [obligation] with
    | Error actual -> Assert.Equal(reason, actual)
    | Ok _ -> failwith "An invalid snapshot count domain supplied premise evidence"

let private resourceConversionModel () : Fidelity.PSG.ResourceConversionModel =
    let constructor name : Fidelity.PSG.ConstructorIdentity =
        { Declaration = { Module = ["ResourceProjectionTest"]; Name = name }
          Parameters = []; NativeKind = None }
    { Acquisition = Fidelity.PSG.NodeId 1; Declaration = Fidelity.PSG.NodeId 2
      Import = Fidelity.PSG.NodeId 3; Core = Fidelity.PSG.NodeId 4
      OptionType = Fidelity.PSG.TypeIdentity.Application(constructor "OptionHandle", [])
      HandleType = Fidelity.PSG.TypeIdentity.Application(constructor "Handle", [])
      PointerBits = 64; SelectedPointerBits = 64; HandleBytes = 8; HandleAlignment = 8
      TagBits = 8; TagBytes = 1; NoneCase = 0; SomeCase = 1; CaseCount = 2
      PayloadOffset = 8; OptionBytes = 16; OptionAlignment = 8
      Arms =
        [ { NativeNonNull = false; CaseOrdinal = 0; PayloadOrigin = None }
          { NativeNonNull = true; CaseOrdinal = 1; PayloadOrigin = Some(Fidelity.PSG.NodeId 1) } ] }

let private resourceConversionRevision model =
    let obligation: Fidelity.PSG.ObligationInfo =
        { Id = "resource_conversion_claim"; Kind = "foreign-resource-nullable-conversion"
          Logic = "QF_LIA"; Statement = "Stipulated finite conversion model"
          Source = "resource-projection.clef:1:1"; Refs = []
          Body = Fidelity.PSG.ObligationBody.ResourceConversion model }
    let projection = Fidelity.PSG.ResourceProof.ofConversion model |> good
    let query =
        [ "(set-logic QF_LIA)"; sprintf "(declare-fun %s () Bool)" obligation.Id ]
        @ Fidelity.PSG.ResourceProof.refutation obligation.Id projection
        @ [ "(check-sat)" ]
        |> String.concat "\n"
    { Fidelity.PSG.Revision.empty "resource-projection" with
        Obligations = [obligation]; ObligationQuery = query }

[<Fact>]
let ``resource conversion dispatch retains both satisfiable native alternatives`` () =
    let revision = resourceConversionRevision (resourceConversionModel ())
    let queries = Core.WitnessArtifacts.conditionalPremises revision.Obligations |> good
    Assert.Equal(2, queries.Length)
    Assert.Equal((fst queries[0]).Id, (fst queries[1]).Id)
    Assert.NotEqual<string>(snd queries[0], snd queries[1])
    let receipt = Core.ProofDispatch.dischargeSource revision None |> good
    Assert.Equal(2, receipt.Premises.Length)
    Assert.NotEqual<string>(receipt.Premises[0].QuerySha256, receipt.Premises[1].QuerySha256)
    for premise in receipt.Premises do
        Assert.Equal("sat", (Assert.Single premise.Outcomes).Verdict)
        Assert.Equal(revision.Obligations.Head.Id, (Assert.Single premise.Outcomes).Anchor)
        Assert.Equal(receipt.Evidence.Invocation, premise.Invocation)
    Assert.Equal("unsat", (Assert.Single receipt.Evidence.Outcomes).Verdict)
    let proof: Core.Types.WitnessArtifacts.ProofEnvelope =
        { Scope = Alex.Correspondence.beginWholeGraphWitness revision; Source = Some receipt
          Obligations = revision.Obligations
          Operations = Alex.Traversal.SMTTransfer.operations revision.Obligations |> good
          Text = Alex.Traversal.SMTTransfer.transfer revision.Obligations |> good; Mlir = None }
    let lowered = Core.ProofDispatch.dischargeMlir proof None |> good
    Assert.Equal("unsat", (Assert.Single lowered.Evidence.Outcomes).Verdict)

[<Theory>]
[<InlineData("missing")>]
[<InlineData("reordered")>]
[<InlineData("duplicate")>]
[<InlineData("query")>]
[<InlineData("invocation")>]
[<InlineData("tool")>]
let ``resource conversion receipt refuses missing changed or reordered alternative evidence`` defect =
    let revision = resourceConversionRevision (resourceConversionModel ())
    let receipt = Core.ProofDispatch.dischargeSource revision None |> good
    let first, second = receipt.Premises[0], receipt.Premises[1]
    let premises =
        match defect with
        | "missing" -> [first]
        | "reordered" -> [second; first]
        | "duplicate" -> [first; first]
        | "query" -> [first; {second with QuerySha256 = first.QuerySha256}]
        | "tool" ->
            [first; {second with Tools = second.Tools |> List.map (fun tool -> {tool with Version = tool.Version + "-changed"})}]
        | _ -> [first; {second with Invocation = Guid.NewGuid()}]
    let altered =
        Core.Types.WitnessArtifacts.SourceProofReceipt(
            revision, receipt.Obligations, receipt.Query, receipt.Evidence, premises)
    let scope = Alex.Correspondence.beginWholeGraphWitness revision
    let proof: Core.Types.WitnessArtifacts.ProofEnvelope =
        { Scope = scope; Source = Some altered; Obligations = revision.Obligations
          Operations = Alex.Traversal.SMTTransfer.operations revision.Obligations |> good
          Text = Alex.Traversal.SMTTransfer.transfer revision.Obligations |> good; Mlir = None }
    match Core.WitnessArtifacts.validateProof scope proof with
    | Error reason -> Assert.Contains("exact satisfiable-premise evidence", reason)
    | Ok _ -> failwith "An incomplete alternative account acquired discharge authority"

[<Theory>]
[<InlineData("arm")>]
[<InlineData("origin")>]
[<InlineData("overlap")>]
let ``resource conversion dispatch refuses defective arm origin or representation`` defect =
    let model = resourceConversionModel ()
    let changed =
        match defect with
        | "arm" -> {model with Arms = [model.Arms.Head]}
        | "origin" ->
            {model with Arms = [model.Arms.Head; {model.Arms[1] with PayloadOrigin = Some(Fidelity.PSG.NodeId 99)}]}
        | _ -> {model with PayloadOffset = 0}
    match Core.ProofDispatch.dischargeSource (resourceConversionRevision changed) None with
    | Error reason -> Assert.Contains("was not discharged: sat", reason)
    | Ok _ -> failwith "A malformed conversion acquired discharge authority"

[<Theory>]
[<InlineData("result")>]
[<InlineData("destination")>]
[<InlineData("zero")>]
[<InlineData("partial-tuple")>]
[<InlineData("abi-partial-tuple")>]
[<InlineData("vacuous")>]
[<InlineData("abi-vacuous")>]
[<InlineData("empty-vacuous")>]
let ``conditional foreign proof refuses counterexamples and vacuity`` defect =
    let bounded (lower: int) (upper: int) =
        Fidelity.PSG.ValueRange.Bounded(bigint lower, bigint upper)

    let constant (value: int) =
        Fidelity.PSG.ForeignResultBound.Constant(bigint value)

    let model =
        match defect with
        | "result" -> conditionalModel (constant -1) (constant 16) [] (bounded 0 16) (bounded -1 16) (bounded -128 127)
        | "destination" ->
            conditionalModel (constant -1) (constant 16) [] (bounded -1 16) (bounded 0 16) (bounded -128 127)
        | "zero" -> conditionalModel (constant 0) (constant 16) [] (bounded 0 16) (bounded 1 16) (bounded -128 127)
        | "partial-tuple" ->
            conditionalModel
                (constant 1)
                (Fidelity.PSG.ForeignResultBound.Argument 2)
                [ 2, bounded 0 2 ]
                (bounded 1 2)
                (bounded 1 2)
                (bounded -128 127)
        | "abi-vacuous" ->
            conditionalModel (constant 300) (constant 300) [] (bounded 300 300) (bounded 0 1000) (bounded 0 255)
        | "empty-vacuous" ->
            conditionalModel
                (constant 2)
                (constant 1)
                []
                Fidelity.PSG.ValueRange.Empty
                Fidelity.PSG.ValueRange.Empty
                (bounded -128 127)
        | "abi-partial-tuple" ->
            conditionalModel
                (Fidelity.PSG.ForeignResultBound.Argument 2)
                (constant 300)
                [ 2, bounded 0 300 ]
                (bounded 0 300)
                (bounded 0 1000)
                (bounded 0 255)
        | _ -> conditionalModel (constant 2) (constant 1) [] (bounded 0 16) (bounded 0 16) (bounded -128 127)

    match Core.ProofDispatch.dischargeSource (conditionalRevision model) None with
    | Ok _ -> failwith "A conditional counterexample or vacuous setup acquired a discharge"
    | Error reason ->
        if defect.EndsWith("vacuous") then
            Assert.Contains("vacuous (unsatisfiable)", reason)
        else
            Assert.Contains("was not discharged: sat", reason)

[<Theory>]
[<InlineData("hypothesis")>]
[<InlineData("argument")>]
[<InlineData("abi")>]
[<InlineData("abi-node")>]
let ``conditional foreign projection leaves missing authority unavailable`` missing =
    let bounded = Fidelity.PSG.ValueRange.Bounded(0I, 16I)

    let original =
        conditionalModel
            (Fidelity.PSG.ForeignResultBound.Constant 0I)
            (Fidelity.PSG.ForeignResultBound.Argument 2)
            [ 2, bounded ]
            bounded
            bounded
            bounded

    let model =
        match missing with
        | "hypothesis" ->
            { original with
                Application =
                    { original.Application with
                        Hypothesis = None
                    }
            }
        | "argument" ->
            { original with
                Application =
                    { original.Application with
                        Arguments = []
                    }
            }
        | "abi-node" -> { original with Abi = None }
        | _ ->
            { original with
                AbiRange = Fidelity.PSG.ValueRange.Unbounded
            }

    match Fidelity.PSG.ForeignResultCoverage.ofModel model with
    | Error reason ->
        Assert.True(
            reason.Contains("missing")
            || reason.Contains("absent")
            || reason.Contains("no established")
            || reason.Contains("no actual ABI"),
            reason
        )
    | Ok _ -> failwith "Missing foreign proof authority received a mathematical default"

// This component fixture stipulates source-authored consumption and regions.
// It exercises the production account/key owners, not native cache execution.
let private consumptionFixture prefix version transform =
    let graph, _ = scalar.Value
    let original = Fixtures.publish graph
    let call = original.Nodes |> Map.toList |> List.head |> fst
    let range = Fidelity.PSG.ValueRange.Bounded(-1I, 16I)

    let model =
        conditionalModel
            (Fidelity.PSG.ForeignResultBound.Constant -1I)
            (Fidelity.PSG.ForeignResultBound.Constant 16I)
            []
            range
            range
            (Fidelity.PSG.ValueRange.Bounded(-128I, 127I))

    let application =
        { model.Application with
            Call = call
            Hypothesis =
                model.Application.Hypothesis
                |> Option.map (fun hypothesis -> { hypothesis with Version = version })
        }

    let roles =
        [
            Fidelity.PSG.ForeignResultProofRole.LogicalCoverage, Fidelity.PSG.NodeId 100001
            Fidelity.PSG.ForeignResultProofRole.AbiNarrowing, Fidelity.PSG.NodeId 100002
        ]

    let claims =
        roles
        |> List.map (fun (role, citizen) ->
            let model =
                { model with
                    Application = application
                    Role = role
                    AbiIdentity = Some "source:abi:incarnation-1"
                    DestinationDeclaration =
                        if role = Fidelity.PSG.ForeignResultProofRole.AbiNarrowing then
                            Some call
                        else
                            None
                    DestinationIdentity =
                        if role = Fidelity.PSG.ForeignResultProofRole.AbiNarrowing then
                            Some "source:destination:incarnation-1"
                        else
                            None
                }
                |> transform

            let info: Fidelity.PSG.ObligationInfo =
                {
                    Id = prefix + string role
                    Kind = "foreign-result-coverage"
                    Logic = "QF_LIA"
                    Statement = "Stipulated conditional account"
                    Source = "component.clef:7:3"
                    Refs = []
                    Body = Fidelity.PSG.ObligationBody.ForeignResultCoverage model
                }

            citizen, info)

    let obligations = List.map snd claims

    let query =
        (obligations
           |> List.collect (fun info ->
               let model =
                   match info.Body with
                   | Fidelity.PSG.ObligationBody.ForeignResultCoverage model -> model
                   | _ -> failwith "Wrong fixture body"

               let projection = Fidelity.PSG.ForeignResultCoverage.ofModel model |> good

               [ "(reset)"; "(set-logic QF_LIA)"; sprintf "(declare-fun %s () Bool)" info.Id ]
               @ Fidelity.PSG.ForeignResultCoverage.refutation info.Id projection
               @ [ "(check-sat)" ])
           |> String.concat "\n")

    let account: Fidelity.PSG.ForeignResultUse =
        {
            Application =
                (match (List.head claims |> snd).Body with
                 | Fidelity.PSG.ObligationBody.ForeignResultCoverage model -> model.Application
                 | _ -> failwith "Wrong fixture")
            Participants = Fidelity.PSG.ParticipantEvidence.Established []
            Claims = roles
        }

    let revision =
        { original with
            CurrentClaims = Map.ofList claims
            Obligations = obligations
            ObligationQuery = query
            Emission =
                { original.Emission with
                    Numeric =
                        { original.Emission.Numeric with
                            ForeignResultUses = [ account ]
                        }
                }
        }

    let source = Core.ProofDispatch.dischargeSource revision None |> good
    let scope = Alex.Correspondence.beginWholeGraphWitness revision

    let proof: Core.Types.WitnessArtifacts.ProofEnvelope =
        {
            Scope = scope
            Source = Some source
            Obligations = obligations
            Operations = Alex.Traversal.SMTTransfer.operations obligations |> good
            Text = Alex.Traversal.SMTTransfer.transfer obligations |> good
            Mlir = None
        }

    let mlir = Core.ProofDispatch.dischargeMlir proof None |> good

    let region flavor identity members : Fidelity.PSG.WitnessRegion =
        {
            Identity = identity
            Flavor = flavor
            Root = None
            Anchor = None
            Path = []
            Members = members
            Supports = Set.empty
            OwnerSupport = Fidelity.PSG.SupportKey.WholeOwningAnalysisRegion "component"
            CallableInterfaceDigest = Fidelity.PSG.CallableInterfaceDigest "fixed-interface"
            SemanticRealizationDigest = Fidelity.PSG.SemanticRealizationDigest "fixed-source"
            CanonicalProofSupportDigest = Fidelity.PSG.CanonicalProofSupportDigest "fixed-proof"
            ProofSupportCoverage = Fidelity.PSG.ProofSupportCoverage.Unclassified("fixture", Set.empty)
            Dependencies = Set.empty
        }

    let unit region : Core.Types.WitnessArtifacts.RegionUnit =
        {
            Region = region
            Scope = scope
            Operations = []
            Definitions = []
            ContentHash = Some "fixed-operations"
            Reused = false
            ConsumedClaims = []
        }

    let catalog: Core.Types.WitnessArtifacts.Catalog =
        {
            Scope = scope
            RunLabel = Guid.NewGuid()
            Emissions = []
            Activation = Core.Types.WitnessArtifacts.TargetModuleActivation
            Units = []
            Regions =
                [
                    unit (region Fidelity.PSG.WitnessRegionKind.Common "common" (Set.singleton call))
                    unit (region Fidelity.PSG.WitnessRegionKind.ScalarCallable "scalar" Set.empty)
                ]
            Proof = Some { proof with Mlir = Some mlir }
        }

    Core.WitnessArtifacts.withConsumedClaims catalog |> good

let private consumption =
    lazy (consumptionFixture "foreign_result_component_" "profile-1" id)

let private objectReceipt key proofs : BackEnd.LLVM.DifferentialRegions.BitcodeReceipt =
    {
        Identity = "component"
        Key = key
        CallableInterfaceDigest = "fixed-interface"
        SemanticRealizationDigest = "fixed-source"
        TargetMlirSha256 = "fixed-target"
        BitcodePath = "unused"
        BitcodeSha256 = "unused"
        Reused = false
        Proofs = proofs
        Cache = []
    }

[<Theory>]
[<InlineData("same")>]
[<InlineData("hypothesis")>]
[<InlineData("checker")>]
let ``foreign consumed proof changes only its region reuse key`` change =
    let original = consumption.Value

    let changed =
        if change = "hypothesis" then
            consumptionFixture "foreign_result_component_" "profile-2" id
        elif change = "checker" then
            // Stipulated pin replacement tests key binding, not a new solver run.
            let proof = original.Proof.Value
            let source = proof.Source.Value

            let pins tools =
                tools
                |> List.map (fun (tool: Core.Types.WitnessArtifacts.ProofTool) ->
                    { tool with
                        Sha256 = String.replicate 64 "A"
                    })

            let source =
                Core.Types.WitnessArtifacts.SourceProofReceipt(
                    source.Revision,
                    source.Obligations,
                    source.Query,
                    { source.Evidence with
                        Tools = pins source.Evidence.Tools
                    },
                    source.Premises
                    |> List.map (fun evidence ->
                        { evidence with
                            Tools = pins evidence.Tools
                        }),
                    source.NonVacuity
                    |> List.map (fun evidence ->
                        { evidence with
                            Tools = pins evidence.Tools
                        })
                )

            let mlir = proof.Mlir.Value

            let mlir =
                Core.Types.WitnessArtifacts.MlirProofReceipt(
                    mlir.Scope,
                    source,
                    mlir.Operations,
                    mlir.Text,
                    mlir.Query,
                    { mlir.Evidence with
                        Tools = pins mlir.Evidence.Tools
                    }
                )

            { original with
                Proof =
                    Some
                        { proof with
                            Source = Some source
                            Mlir = Some mlir
                        }
            }
        else
            original

    let prior = Core.WitnessArtifacts.finalizeConsumedProofs original |> good
    let current = Core.WitnessArtifacts.finalizeConsumedProofs changed |> good

    for region in original.Regions do
        let oldKey =
            BackEnd.LLVM.DifferentialRegions.bitcodeKey
                "fixed-recipe"
                region
                "fixed-portable"
                prior[region.Region.Identity]

        let newKey =
            BackEnd.LLVM.DifferentialRegions.bitcodeKey
                "fixed-recipe"
                region
                "fixed-portable"
                current[region.Region.Identity]

        let retained =
            BackEnd.LLVM.DifferentialRegions.canReuse
                newKey
                current[region.Region.Identity]
                (objectReceipt oldKey prior[region.Region.Identity])

        Assert.Equal(change = "same" || region.Region.Identity = "scalar", retained)

[<Theory>]
[<InlineData("omitted")>]
[<InlineData("extra")>]
[<InlineData("outside")>]
let ``foreign consumed proof admission refuses incomplete region accounts`` defect =
    let original = consumption.Value

    let changed =
        { original with
            Regions =
                original.Regions
                |> List.map (fun region ->
                    if region.Region.Identity <> "common" then
                        region
                    else
                        match defect with
                        | "omitted" -> { region with ConsumedClaims = [] }
                        | "extra" ->
                            { region with
                                ConsumedClaims = List.head region.ConsumedClaims :: region.ConsumedClaims
                            }
                        | _ ->
                            { region with
                                Region =
                                    { region.Region with
                                        Members = Set.empty
                                    }
                            })
        }

    match Core.WitnessArtifacts.finalizeConsumedProofs changed with
    | Error reason ->
        Assert.Contains(
            (if defect = "outside" then
                 "outside the supported Common"
             else
                 "stored region claim account"),
            reason
        )
    | Ok _ -> failwith "A missing, extra or misplaced foreign consumption acquired reuse authority"

[<Theory>]
[<InlineData("abi")>]
[<InlineData("destination")>]
[<InlineData("transient")>]
let ``foreign proof without premise incarnation permits fresh check but no object reuse`` missing =
    let prefix =
        if missing = "transient" then
            "transient_foreign_result_component_"
        else
            "foreign_result_component_"

    let catalog =
        consumptionFixture prefix "profile-1" (fun model ->
            if missing = "abi" then
                { model with AbiIdentity = None }
            elif missing = "destination" then
                { model with
                    DestinationIdentity = None
                }
            else
                model)

    let proofs = Core.WitnessArtifacts.finalizeConsumedProofs catalog |> good

    let common =
        catalog.Regions |> List.find (fun region -> region.Region.Identity = "common")

    let key =
        BackEnd.LLVM.DifferentialRegions.bitcodeKey "fixed-recipe" common "fixed-portable" proofs["common"]

    Assert.False(BackEnd.LLVM.DifferentialRegions.canReuse key proofs["common"] (objectReceipt key proofs["common"]))

[<Fact>]
let ``deferred portable content has no reusable object key even when previous key is absent`` () =
    // Key policy only: no solver, source-admission or execution authority.
    let region = consumption.Value.Regions.Head
    let present = { region with ContentHash = Some "portable-content" }
    let key = BackEnd.LLVM.DifferentialRegions.bitcodeKey "recipe" present "target-content" []
    Assert.True(key.IsSome)
    Assert.True(BackEnd.LLVM.DifferentialRegions.canReuse key [] (objectReceipt key []))
    let deferred = { region with ContentHash = None }
    let absent = BackEnd.LLVM.DifferentialRegions.bitcodeKey "recipe" deferred "target-content" []
    Assert.True(absent.IsNone)
    Assert.False(BackEnd.LLVM.DifferentialRegions.canReuse absent [] (objectReceipt absent []))

[<Fact>]
let ``foreign source role census refuses withdrawn issued consumption`` () =
    let original = consumption.Value
    let revision = Alex.Correspondence.graph original.Scope
    let account = List.head revision.Emission.Numeric.ForeignResultUses

    let revision =
        { revision with
            Emission =
                { revision.Emission with
                    Numeric =
                        { revision.Emission.Numeric with
                            ForeignResultUses =
                                [
                                    { account with
                                        Claims = List.tail account.Claims
                                    }
                                ]
                        }
                }
        }

    let scope = Alex.Correspondence.beginWholeGraphWitness revision

    let changed =
        { original with
            Scope = scope
            Regions = original.Regions |> List.map (fun region -> { region with Scope = scope })
            Proof = None
        }

    match Core.WitnessArtifacts.withConsumedClaims changed with
    | Error reason -> Assert.Contains("missing, duplicate or extra source-issued foreign claim citizens", reason)
    | Ok _ -> failwith "A source-issued role vanished from the region consumption census"

// Every artifact used below is produced by this current compiler invocation.
let private linked=lazy (
    let graph,input=sample.Value
    let directory=temporary "fresh"
    let output=Path.Combine(directory,"hello")
    let ctx=context output
    let result=BackEnd.LLVM.Pipeline.backend.Compile input ctx
    let artifact=
        match result with
        | Ok artifact -> artifact
        | Error reason ->
            let publication=Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.tryRead graph |> good
            let operands=publication.Boundary.IntrinsicWrites.Values |> Seq.map (fun call ->
                let view=publication.Boundary.ByteViews[call.Buffer]
                let target=publication.Callable.AliasTargets[view.Source]
                let owners=publication.Callable.Arguments |> Map.toList |> List.choose (fun (owner,arguments) -> if arguments.ContainsKey target then Some(owner,arguments[target]) else None)
                call.Site,view.Source,target,owners) |> Seq.toList
            let definitions=input.Catalog.Value.Units |> List.collect _.Definitions |> List.choose (fun row ->
                match row.Operation with MLIROp.FuncOp(FuncDef(name,_,_,_,_)) -> Some(name,row.Occurrence.Focus.Id) | _ -> None)
            failwithf "%s\nPublished write operands: %A\nDefinition occurrences: %A" reason operands definitions
    match artifact with
    | NativeBinary path -> Assert.Equal(output,path)
    | other -> failwithf "Expected checked native artifact: %A" other
    let runtime=BackEnd.LLVM.IntrinsicWriteRealization.realize ctx input |> good
    let runtime=BackEnd.LLVM.RequirementRealization.realize (BackEnd.LLVM.RequirementRealization.selectRuntime ctx ctx.TargetTripleOverride.Value) runtime |> good
    let evidence=Directory.GetDirectories(directory,"hello.proof-*") |> Assert.Single
    graph,input,output,(BackEnd.LLVM.Lowering.renderTargetModule (context output) input runtime.Operations |> good),evidence)

[<Fact>]
let ``native publication requires fresh source MLIR and actual ELF Rocq evidence`` () =
    let graph,input,binary,_,directory=linked.Value
    use program=new System.Diagnostics.Process()
    program.StartInfo<-System.Diagnostics.ProcessStartInfo(binary,UseShellExecute=false,RedirectStandardOutput=true,RedirectStandardError=true)
    Assert.True(program.Start(),"The freshly verified F01 artifact did not start")
    let output,errors=program.StandardOutput.ReadToEndAsync(),program.StandardError.ReadToEndAsync()
    let exited=program.WaitForExit 5000
    if not exited then
        program.Kill true
        program.WaitForExit 5000 |> ignore
    Assert.True(exited,"The freshly verified F01 artifact did not terminate")
    Assert.True(System.Threading.Tasks.Task.WhenAll([|output :> System.Threading.Tasks.Task;errors :> System.Threading.Tasks.Task|]).Wait 5000,
                "The freshly verified F01 artifact did not close its output")
    Assert.Equal(0,program.ExitCode)
    Assert.Equal("Hello, World!\n",output.Result)
    Assert.Equal("",errors.Result)
    Assert.True(File.Exists(Path.Combine(directory,"MemoryMap.vo")))
    let evidence = J.parse(File.ReadAllText(Path.Combine(directory,"artifact-receipt.json")))
    let root=evidence
    Assert.Equal("elf-rocq",(root |> J.field "Stage" |> J.asText))
    Assert.Equal(input.Catalog.Value.Proof.Value.Source.Value.Evidence.Invocation,(root |> J.field "Invocation" |> J.asGuid))
    let checkEvidenceWith (expectedVerdict: string) (expected:Core.Types.WitnessArtifacts.ProofStageEvidence) (actual:JsonValue) =
        Assert.Equal(expected.Invocation,(actual |> J.field "Invocation" |> J.asGuid))
        Assert.Equal(expected.Stage,(actual |> J.field "Stage" |> J.asText))
        Assert.Equal(expected.InputSha256,(actual |> J.field "InputSha256" |> J.asText))
        Assert.Equal(expected.QuerySha256,(actual |> J.field "QuerySha256" |> J.asText))
        Assert.Equal(expected.StandardOutput,(actual |> J.field "StandardOutput" |> J.asText))
        Assert.Equal(expected.StandardError,(actual |> J.field "StandardError" |> J.asText))
        let tools=(actual |> J.field "Tools" |> J.asArray) |> Seq.toList
        Assert.NotEmpty tools
        Assert.Equal(expected.Tools.Length,tools.Length)
        for tool,row in List.zip expected.Tools tools do
            Assert.Equal(tool.Executable,(row |> J.field "Executable" |> J.asText))
            Assert.Equal(tool.Sha256,(row |> J.field "Sha256" |> J.asText))
            Assert.Equal(tool.Version,(row |> J.field "Version" |> J.asText))
            Assert.True(tool.Arguments=((row |> J.field "Arguments" |> J.asArray) |> Seq.map J.asText |> Seq.toList))
        let outcomes=(actual |> J.field "Outcomes" |> J.asArray) |> Seq.toList
        Assert.NotEmpty outcomes
        Assert.Equal(expected.Outcomes.Length,outcomes.Length)
        for outcome,row in List.zip expected.Outcomes outcomes do
            Assert.Equal(outcome.Anchor,(row |> J.field "Anchor" |> J.asText))
            Assert.Equal(outcome.Source,(row |> J.field "Source" |> J.asText))
            Assert.Equal(expectedVerdict,(row |> J.field "Verdict" |> J.asText))
    let checkStageList (expectedVerdict: string) (expectedRows: Core.Types.WitnessArtifacts.ProofStageEvidence list) (fieldName: string) =
        let actualRows = root |> J.field fieldName |> J.asArray
        Assert.NotEmpty actualRows
        Assert.Equal(expectedRows.Length, actualRows.Length)
        for expected, actual in List.zip expectedRows actualRows do
            checkEvidenceWith expectedVerdict expected actual
    let sourceReceipt = input.Catalog.Value.Proof.Value.Source.Value
    let mlirReceipt = input.Catalog.Value.Proof.Value.Mlir.Value
    checkEvidenceWith "unsat" sourceReceipt.Evidence (root |> J.field "SourceEvidence")
    checkStageList "sat" sourceReceipt.Premises "SourcePremises"
    checkStageList "sat" sourceReceipt.NonVacuity "SourceNonVacuity"
    checkEvidenceWith "unsat" mlirReceipt.Evidence (root |> J.field "MlirEvidence")
    checkStageList "sat" (mlirReceipt.Probes |> List.choose (fun (_, ev) -> if ev.Stage = "mlir-premises" then Some ev else None)) "MlirPremises"
    checkStageList "sat" (mlirReceipt.Probes |> List.choose (fun (_, ev) -> if ev.Stage = "mlir-nonvacuity" then Some ev else None)) "MlirNonVacuity"
    Assert.Equal(SHA256.HashData(File.ReadAllBytes binary) |> Convert.ToHexString,(root |> J.field "ArtifactSha256" |> J.asText))
    Assert.True((root |> J.field "Claims" |> J.asArray |> List.length)>0)
    let boundary=Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.tryBoundary graph |> good
    let expected=boundary.IntrinsicWrites.Values |> Seq.sumBy (fun call -> boundary.ByteViews[call.Buffer].StaticOrigins.Count)
    Assert.Equal(expected,(root |> J.field "Origins" |> J.asArray |> List.length))
    Assert.True((root |> J.field "ForeignExtents" |> J.asArray |> List.length)>0)
    let proof=File.ReadAllText(Path.Combine(directory,"MemoryMap.v"))
    Assert.Contains("_bytes_accounted",proof)
    Assert.Contains("_tiled",proof)
    Assert.Contains("trusted_foreign",proof)
    Assert.Empty(Directory.GetFiles(Path.GetDirectoryName binary,"*.provisional"))

[<Theory>]
[<InlineData("source")>]
[<InlineData("mlir")>]
[<InlineData("catalog")>]
let ``artifact admission refuses missing prior stage receipts`` missing =
    let _,original=sample.Value
    let catalog=original.Catalog.Value
    let proof=catalog.Proof.Value
    let input=
        match missing with
        | "source" -> {original with Catalog=Some {catalog with Proof=Some {proof with Source=None}}}
        | "mlir" -> {original with Catalog=Some {catalog with Proof=Some {proof with Mlir=None}}}
        | _ -> {original with Catalog=None}
    match prepare input with
    | Error reason -> Assert.True(reason.Contains("receipt") || reason.Contains("PSG") || reason.Contains("catalog") || reason.Contains("discharge"),reason)
    | Ok _ -> failwith "An absent checked stage acquired artifact authority"

[<Fact>]
let ``equal source query from a different checked revision cannot authorize the artifact while a value-equal revision remains valid`` () =
    let graph,input=sample.Value
    let catalog=input.Catalog.Value
    let proof=catalog.Proof.Value
    let revision=Alex.Correspondence.graph catalog.Scope
    // Value-equal structural copy: no CLR heap-identity dependency in sameRevision,
    // but pairing a fresh invocation's source receipt against an older MLIR receipt is refused distinctly.
    let equalRevision=Fixtures.publish {graph with Nodes=graph.Nodes}
    Assert.NotSame(revision,equalRevision)
    Assert.True(Core.WitnessArtifacts.sameRevision revision equalRevision)
    let equalSource=Core.ProofDispatch.dischargeSource equalRevision None |> good
    Assert.Equal(proof.Source.Value.Query,equalSource.Query)
    Assert.NotEqual(proof.Source.Value.Evidence.Invocation,equalSource.Evidence.Invocation)
    Core.WitnessArtifacts.validateProof catalog.Scope {proof with Source=Some equalSource; Mlir=None} |> good
    let unpaired={input with Catalog=Some {catalog with Proof=Some {proof with Source=Some equalSource}}}
    match prepare unpaired with
    | Error reason -> Assert.Contains("MLIR discharge is not paired with the exact PSG discharge",reason)
    | Ok _ -> failwith "Unpaired fresh invocation source receipt authorized an older MLIR receipt"
    // Truly changed checked revision with the exact same SMT query is refused as a different graph snapshot.
    let changedRevision={revision with DeclarationRoots=[]}
    Assert.NotEqual<Fidelity.PSG.Revision>(revision,changedRevision)
    Assert.False(Core.WitnessArtifacts.sameRevision revision changedRevision)
    let other=Core.ProofDispatch.dischargeSource changedRevision None |> good
    Assert.Equal(proof.Source.Value.Query,other.Query)
    let changed={input with Catalog=Some {catalog with Proof=Some {proof with Source=Some other}}}
    match prepare changed with
    | Error reason -> Assert.Contains("different graph snapshot",reason)
    | Ok _ -> failwith "Equal query text authorized a different checked revision"

[<Theory>]
[<InlineData("argument")>]
[<InlineData("dimension")>]
[<InlineData("conversion")>]
let ``write operand dimension and conversion tampering fails production artifact admission`` defect =
    let graph,original=sample.Value
    let catalog=original.Catalog.Value
    let boundary=Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.tryBoundary graph |> good
    let counts=boundary.IntrinsicWrites.Values |> Seq.map _.Count |> Set.ofSeq
    let imports=catalog.Units.Head.Imports |> List.choose _.IntrinsicWrite |> List.map _.Symbol |> Set.ofList
    let mutable changed=false
    let rec change operation =
        match operation with
        | MLIROp.FuncOp(FuncDef(symbol,args,results,body,visibility)) -> MLIROp.FuncOp(FuncDef(symbol,args,results,List.map change body,visibility))
        | MLIROp.FuncOp(FuncCall(results,symbol,[fd;buffer;count])) when defect="argument" && imports.Contains symbol ->
            Assert.Equal(fd.Type,count.Type)
            changed<-true
            MLIROp.FuncOp(FuncCall(results,symbol,[fd;buffer;fd]))
        | MLIROp.IndexOp(IndexOp.IndexConst((V(id,0) as result),0L)) when defect="dimension" && counts.Contains(NodeId id) ->
            changed<-true
            MLIROp.IndexOp(IndexOp.IndexConst(result,1L))
        | MLIROp.IndexOp(IndexOp.IndexCastU((V(id,_) as result),_,TIndex,ty))
        | MLIROp.IndexOp(IndexOp.IndexCastS((V(id,_) as result),_,TIndex,ty)) when defect="conversion" && counts.Contains(NodeId id) ->
            changed<-true
            MLIROp.ArithOp(ArithOp.ConstI(result,1I,ty))
        | _ -> operation
    let operations=List.map change original.Operations
    Assert.True changed
    let definitions=catalog.Units.Head.Definitions |> List.map (fun row -> {row with Operation=change row.Operation})
    let text=Alex.Dialects.Core.Serialize.moduleToString original.PointerBits original.ModuleName.Value operations |> good
    let altered=Core.WitnessArtifacts.createWithProof catalog.Proof.Value catalog.Scope catalog.Activation definitions operations (Available text) original.WritableStorage |> good
    let input={original with Operations=operations;Text=Available text;Catalog=Some altered}
    match prepare input with
    | Error reason -> Assert.Contains((if defect="argument" then "ordered source operands" else "dimension"),reason)
    | Ok _ -> failwith "A same-width count replacement retained artifact authority"

[<Theory>]
[<InlineData("byte")>]
[<InlineData("sentinel")>]
[<InlineData("symbol")>]
[<InlineData("load-write")>]
let ``fresh linked artifact tampering cannot retain checked source storage claims`` defect =
    let graph,input,binary,runtime,_=linked.Value
    let directory=temporary defect
    try
        let output=Path.Combine(directory,"altered")
        File.Copy(binary,output)
        let pool=graph.StaticStringPool.Value
        let observed=observe output (Some pool.Symbol) |> good
        let object=observed.Pool.Value
        let bytes=File.ReadAllBytes output
        match defect with
        | "byte" -> bytes[object.Offset]<-bytes[object.Offset] ^^^ 1uy
        | "sentinel" -> bytes[object.Offset+pool.Entries.Head.Offset+pool.Entries.Head.Length]<-1uy
        | "symbol" ->
            let expected=Encoding.UTF8.GetBytes(pool.Symbol+"\000")
            let position=[0..bytes.Length-expected.Length] |> List.find (fun at -> bytes.AsSpan(at,expected.Length).SequenceEqual(expected.AsSpan()))
            bytes[position]<-byte 'X'
        | _ ->
            let programAt=int(BitConverter.ToUInt64(bytes,32))
            let width,count=int(BitConverter.ToUInt16(bytes,54)),int(BitConverter.ToUInt16(bytes,56))
            let at=[0..count-1] |> List.map (fun i -> programAt+width*i) |> List.find (fun at ->
                BitConverter.ToUInt32(bytes,at)=1u && bigint(BitConverter.ToUInt64(bytes,at+16))<=object.Address &&
                object.Address<bigint(BitConverter.ToUInt64(bytes,at+16))+bigint(BitConverter.ToUInt64(bytes,at+40)))
            bytes[at+4]<-bytes[at+4] ||| 2uy
        File.WriteAllBytes(output,bytes)
        match verifyWith "rocq" (Path.Combine(directory,"proof")) runtime output (prepare input |> good) with
        | Error reason -> Assert.Contains((if defect="symbol" then "pool symbol" else "Rocq"),reason)
        | Ok _ -> failwith "Altered ELF retained the original source claim"
    finally Directory.Delete(directory,true)

[<Fact>]
let ``linked artifact sentinel admission refuses wrong pool entry adjacent-zero offset omitted materialization legacy NulSentinel and ELF byte flip`` () =
    // 1. Direct defense-in-depth checks on ArtifactProof.admitSentinelClaim (independent of upstream census gates)
    let helloNode = Fidelity.PSG.NodeId 101
    let worldNode = Fidelity.PSG.NodeId 102
    let omittedNode = Fidelity.PSG.NodeId 103
    let poolEntries : Fidelity.PSG.StaticStringEntry list =
        [ { Content = "Hello"; Offset = 0; Length = 5; StorageLength = 6; NodeIds = [helloNode] }
          { Content = "World"; Offset = 6; Length = 5; StorageLength = 6; NodeIds = [worldNode] } ]
    let makeClaim id body : Fidelity.PSG.ObligationInfo =
        { Id = id; Kind = "terminator-sentinel"; Logic = "QF_BV"
          Statement = "Literal terminator sentinel"; Source = "artifact-sentinel.clef:1:1"; Refs = []
          Body = body }
    let expectAdmitRefusal (expected: string) storageOf claim =
        match BackEnd.LLVM.ArtifactProof.admitSentinelClaim poolEntries storageOf claim with
        | Error reason -> Assert.Equal(expected, reason)
        | Ok value -> failwithf "Expected admitSentinelClaim refusal '%s', got Ok %A" expected value

    // Positive controls
    let validMaterialized = makeClaim "sentinel_Hello" (Fidelity.PSG.ObligationBody.MaterializedNulSentinel(0, 5, 0, 5, 0uy))
    Assert.Equal(Ok (Some 0, [helloNode]), BackEnd.LLVM.ArtifactProof.admitSentinelClaim poolEntries (fun _ -> Ok (Some 0, [helloNode])) validMaterialized)
    let validOmitted = makeClaim "sentinel_omitted" Fidelity.PSG.ObligationBody.OmittedNulSentinel
    Assert.Equal(Ok (None, [omittedNode]), BackEnd.LLVM.ArtifactProof.admitSentinelClaim poolEntries (fun _ -> Ok (None, [omittedNode])) validOmitted)

    // Exact-reason negative controls on ArtifactProof.admitSentinelClaim
    expectAdmitRefusal "Sentinel claim differs from its current pool entry"
        (fun _ -> Ok (Some 0, [helloNode]))
        (makeClaim "sentinel_Hello" (Fidelity.PSG.ObligationBody.MaterializedNulSentinel(1, 5, 1, 5, 0uy)))
    expectAdmitRefusal "Sentinel claim differs from its current pool entry"
        (fun _ -> Ok (Some 0, [helloNode]))
        (makeClaim "sentinel_Hello" (Fidelity.PSG.ObligationBody.MaterializedNulSentinel(0, 5, 1, 5, 0uy)))
    // Adjacent-zero offset+1 (Hello\0\0): byte at offset 6 is 0uy, yet relative offset 6 <> entry.Length (5)
    expectAdmitRefusal "Sentinel claim differs from the checked terminator byte"
        (fun _ -> Ok (Some 0, [helloNode]))
        (makeClaim "sentinel_Hello" (Fidelity.PSG.ObligationBody.MaterializedNulSentinel(0, 6, 0, 6, 0uy)))
    expectAdmitRefusal "Sentinel claim differs from the checked terminator byte"
        (fun _ -> Ok (Some 0, [helloNode]))
        (makeClaim "sentinel_Hello" (Fidelity.PSG.ObligationBody.MaterializedNulSentinel(0, 5, 0, 6, 0uy)))
    expectAdmitRefusal "Sentinel claim differs from the checked terminator byte"
        (fun _ -> Ok (Some 0, [helloNode]))
        (makeClaim "sentinel_Hello" (Fidelity.PSG.ObligationBody.MaterializedNulSentinel(0, 5, 0, 5, 0x41uy)))
    expectAdmitRefusal "An omitted sentinel has materialized occurrences"
        (fun _ -> Ok (Some 0, [helloNode]))
        validOmitted
    expectAdmitRefusal "Legacy NulSentinel claim lacks checked storage coordinates"
        (fun _ -> Ok (Some 0, [helloNode]))
        (makeClaim "sentinel_legacy" (Fidelity.PSG.ObligationBody.NulSentinel 0))

    // 2. Real compiled & linked ELF positive + adjacent-zero Hello\0\0 + end-to-end prepare & ELF byte-flip controls
    let directory = temporary "artifact-sentinel-controls"
    try
        let platformPath = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Profiles/Linux_x86_64_Default/Fidelity.Platform.fidproj"))
        let projectDir = Path.Combine(directory, "project")
        Directory.CreateDirectory projectDir |> ignore
        let clefSource =
            "module ArtifactSentinelFixture\n\n[<EntryPoint>]\nlet main _ =\n"
            + "    Console.write \"first\"\n    Console.write \"Hello\"\n    0\n"
        File.WriteAllText(Path.Combine(projectDir, "ArtifactSentinelFixture.clef"), clefSource)
        let fidprojPath = Path.Combine(projectDir, "ArtifactSentinelFixture.fidproj")
        File.WriteAllText(fidprojPath,
            "[package]\nname = \"ArtifactSentinelFixture\"\nversion = \"0.1.0\"\n[compilation]\ntarget = \"cpu\"\n[dependencies]\n"
            + sprintf "platform = { path = \"%s\" }\n" (platformPath.Replace('\\', '/'))
            + "[build]\nsources = [\"ArtifactSentinelFixture.clef\"]\noutput = \"artifact_sentinel\"\noutput_kind = \"console\"\n")
        let checkedProject =
            Clef.Compiler.CheckExecution.synchronized (fun () -> FrontEnd.ProjectLoader.load fidprojPath |> good)
        let errors = checkedProject.CheckResult.Diagnostics |> List.filter (fun diagnostic ->
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
                Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
        Assert.Empty errors
        let witnessed = witness checkedProject.CheckResult.Graph
        let catalog = witnessed.Catalog.Value
        let revision = Alex.Correspondence.graph catalog.Scope
        let pool = revision.StaticStringPool.Value
        let sentinelFor text =
            revision.Obligations
            |> List.find (fun ob ->
                match ob.Body with
                | Fidelity.PSG.ObligationBody.MaterializedNulSentinel (ordinal, _, _, _, _) ->
                    ordinal >= 0 && ordinal < pool.Entries.Length && pool.Entries[ordinal].Content = text
                | _ -> false)
        let helloClaim = sentinelFor "Hello"
        let firstClaim = sentinelFor "first"
        let helloOrdinal, helloRelative, helloObsOrdinal, helloObsOffset, _ =
            match helloClaim.Body with
            | Fidelity.PSG.ObligationBody.MaterializedNulSentinel (e, o, oe, oo, b) -> e, o, oe, oo, b
            | other -> failwithf "Expected MaterializedNulSentinel for sentinel_Hello, got %A" other
        let helloEntry = pool.Entries[helloOrdinal]
        // Confirm real Hello\0\0 adjacent zero byte at offset + 1 in the aligned static string pool
        Assert.True(helloEntry.Offset + helloEntry.Length + 1 < pool.Bytes.Length)
        Assert.Equal(0uy, pool.Bytes[helloEntry.Offset + helloEntry.Length])
        Assert.Equal(0uy, pool.Bytes[helloEntry.Offset + helloEntry.Length + 1])

        // End-to-end prepare refusals for legacy NulSentinel, wrong pool entry, adjacent-zero offset+1, and materialized omission
        let prepareWithBody body =
            let replace (ob: Fidelity.PSG.ObligationInfo) = if ob.Id = helloClaim.Id then { ob with Body = body } else ob
            let changedRev =
                { revision with
                    Obligations = List.map replace revision.Obligations
                    CurrentClaims = revision.CurrentClaims |> Map.map (fun _ -> replace) }
            let changedScope = Alex.Correspondence.beginWholeGraphWitness changedRev
            let changedProof = catalog.Proof |> Option.map (fun p -> { p with Scope = changedScope; Obligations = changedRev.Obligations })
            let changedInput = { witnessed with Catalog = Some { catalog with Scope = changedScope; Proof = changedProof } }
            prepare changedInput
        match prepareWithBody (Fidelity.PSG.ObligationBody.NulSentinel 0) with
        | Error reason -> Assert.Contains("Legacy NulSentinel claim lacks checked storage entry, offset, and observed byte.", reason)
        | Ok _ -> failwith "Expected prepare to refuse legacy NulSentinel 0"
        match prepareWithBody firstClaim.Body with
        | Error reason -> Assert.Contains("The named pool entry differs from the materialized literal occurrences.", reason)
        | Ok _ -> failwith "Expected prepare to refuse wrong pool entry"
        match prepareWithBody (Fidelity.PSG.ObligationBody.MaterializedNulSentinel(helloOrdinal, helloRelative + 1, helloObsOrdinal, helloObsOffset + 1, 0uy)) with
        | Error reason -> Assert.Contains("The claimed offset does not name the terminator of the checked pool entry.", reason)
        | Ok _ -> failwith "Expected prepare to refuse adjacent-zero offset + 1"
        match prepareWithBody Fidelity.PSG.ObligationBody.OmittedNulSentinel with
        | Error reason -> Assert.Contains("An omitted sentinel names text with materialized storage.", reason)
        | Ok _ -> failwith "Expected prepare to refuse OmittedNulSentinel for a materialized literal"

        // Compile and link a real ELF binary, then verify positive control and terminator byte-flip fault control
        let binaryPath = Path.Combine(directory, "artifact_sentinel")
        let ctx = context binaryPath
        match BackEnd.LLVM.Pipeline.backend.Compile witnessed ctx |> good with
        | NativeBinary linkedBinary ->
            let runtimeWritten = BackEnd.LLVM.IntrinsicWriteRealization.realize ctx witnessed |> good
            let runtimeRealized = BackEnd.LLVM.RequirementRealization.realize (BackEnd.LLVM.RequirementRealization.selectRuntime ctx ctx.TargetTripleOverride.Value) runtimeWritten |> good
            let runtimeText = BackEnd.LLVM.Lowering.renderTargetModule ctx witnessed runtimeRealized.Operations |> good
            let plan = prepare witnessed |> good
            // Positive ELF Rocq verification + self-contained terminal receipt proof-stage verification
            let positiveProofDir = Path.Combine(directory, "positive-proof")
            verifyWith "rocq" positiveProofDir runtimeText linkedBinary plan |> good |> ignore
            let terminalReceipt = J.parse (File.ReadAllText(Path.Combine(positiveProofDir, "artifact-receipt.json")))
            let countVerdicts fieldName expectedStage expectedVerdict =
                terminalReceipt
                |> J.field fieldName
                |> J.asArray
                |> List.sumBy (fun stage ->
                    Assert.Equal(expectedStage, stage |> J.field "Stage" |> J.asText)
                    Assert.NotEmpty(stage |> J.field "Tools" |> J.asArray)
                    let outs = stage |> J.field "Outcomes" |> J.asArray
                    Assert.NotEmpty outs
                    for row in outs do Assert.Equal(expectedVerdict, row |> J.field "Verdict" |> J.asText)
                    outs.Length)
            Assert.Equal(2, countVerdicts "SourcePremises" "psg-premises" "sat")
            Assert.Equal(6, countVerdicts "SourceNonVacuity" "psg-nonvacuity" "sat")
            Assert.Equal(2, countVerdicts "MlirPremises" "mlir-premises" "sat")
            Assert.Equal(6, countVerdicts "MlirNonVacuity" "mlir-nonvacuity" "sat")
            let sourceOutcomes = terminalReceipt |> J.field "SourceEvidence" |> J.field "Outcomes" |> J.asArray
            let mlirOutcomes = terminalReceipt |> J.field "MlirEvidence" |> J.field "Outcomes" |> J.asArray
            Assert.Equal(catalog.Proof.Value.Source.Value.Evidence.Outcomes.Length, sourceOutcomes.Length)
            Assert.Equal(catalog.Proof.Value.Mlir.Value.Evidence.Outcomes.Length, mlirOutcomes.Length)
            Assert.True(sourceOutcomes.Length >= 2)
            for expectedAnchor in [ firstClaim.Id; helloClaim.Id ] do
                Assert.Contains(sourceOutcomes, fun row -> (row |> J.field "Anchor" |> J.asText) = expectedAnchor && (row |> J.field "Verdict" |> J.asText) = "unsat")
                Assert.Contains(mlirOutcomes, fun row -> (row |> J.field "Anchor" |> J.asText) = expectedAnchor && (row |> J.field "Verdict" |> J.asText) = "unsat")
            for row in sourceOutcomes @ mlirOutcomes do Assert.Equal("unsat", row |> J.field "Verdict" |> J.asText)
            // Fault-injection control: flip only the Hello terminator byte while leaving the adjacent offset+1 zero byte intact
            let flippedPath = Path.Combine(directory, "artifact_sentinel_flipped")
            File.Copy(linkedBinary, flippedPath)
            let observed = observe flippedPath (Some pool.Symbol) |> good
            let poolObj = observed.Pool.Value
            let elfBytes = File.ReadAllBytes flippedPath
            let terminatorIndex = poolObj.Offset + helloEntry.Offset + helloEntry.Length
            Assert.Equal(0uy, elfBytes[terminatorIndex])
            Assert.Equal(0uy, elfBytes[terminatorIndex + 1])
            elfBytes[terminatorIndex] <- 1uy
            File.WriteAllBytes(flippedPath, elfBytes)
            match verifyWith "rocq" (Path.Combine(directory, "flipped-proof")) runtimeText flippedPath plan with
            | Error reason -> Assert.Contains("Rocq", reason)
            | Ok _ -> failwith "Expected ELF terminator byte flip to be refused by Rocq artifact proof"
        | other -> failwithf "Expected NativeBinary, got %A" other
    finally Directory.Delete(directory, true)

[<Fact>]
let ``Windows backend support does not bypass source artifact proof admission`` () =
    let _, input = scalar.Value
    let directory = temporary "windows-proof-gate"
    try
        let output = Path.Combine(directory, "program.exe")
        File.WriteAllText(output, "previous owner output")
        let selected = { context output with TargetTripleOverride = Some "x86_64-pc-windows-msvc"; PlatformOS = Some "windows" }
        let mutable produced = false
        let produce _ = produced <- true; Ok ()
        match publishWith "rocq" input "" selected produce with
        | Error reason -> Assert.Contains("no admitted profile", reason)
        | Ok _ -> failwith "Windows source artifact published without a PE proof profile"
        Assert.False produced
        Assert.Equal("previous owner output", File.ReadAllText output)
    finally Directory.Delete(directory, true)

[<Fact>]
let ``missing Rocq refuses publication and preserves an existing output`` () =
    let _,input,binary,runtime,_=linked.Value
    let directory=temporary "missing-checker"
    try
        let output=Path.Combine(directory,"program")
        File.WriteAllText(output,"previous owner output")
        let mutable linkedPath=""
        let produce provisional=linkedPath<-provisional;File.Copy(binary,provisional);Ok ()
        match publishWith (Path.Combine(directory,"absent-rocq")) input runtime (context output) produce with
        | Error reason -> Assert.Contains("proof",reason)
        | Ok _ -> failwith "A missing checker published a native binary"
        Assert.NotEqual<string>("",linkedPath)
        Assert.Equal(directory,Path.GetDirectoryName linkedPath)
        Assert.False(File.Exists linkedPath)
        Assert.Equal("previous owner output",File.ReadAllText output)
    finally Directory.Delete(directory,true)

[<Theory>]
[<InlineData("allocation")>]
[<InlineData("load")>]
[<InlineData("store")>]
let ``empty source memory inventory does not authorize residual typed memory instructions`` defect =
    let graph,original=scalar.Value
    Assert.True graph.StaticStringPool.IsNone
    let obligations = original.Catalog.Value.Proof.Value.Obligations
    Assert.True(obligations |> List.exists (fun info ->
        match info.Body with
        | Fidelity.PSG.ObligationBody.IntegerLiteralRange _
        | Fidelity.PSG.ObligationBody.IntegerRepresentationCoverage _ -> true
        | _ -> false), "The scalar source must exercise ordinary numeric solver-only admission")
    Assert.False(obligations |> List.exists (fun info ->
        match info.Body with
        | Fidelity.PSG.ObligationBody.ResourceConversion _
        | Fidelity.PSG.ObligationBody.ResourceCleanup _ -> true
        | _ -> false), "Ordinary numeric admission must not require a resource claim")
    prepare original |> good |> ignore
    let catalog=original.Catalog.Value
    let row=catalog.Units.Head.Definitions |> List.find (fun row ->
        match row.Operation with MLIROp.FuncOp(FuncDef _) -> true | _ -> false)
    let buffer=Alex.Traversal.Values.value row.Occurrence.Focus.Id 41
    let result=Alex.Traversal.Values.value row.Occurrence.Focus.Id 42
    let index=Alex.Traversal.Values.value row.Occurrence.Focus.Id 43
    let element=TInt(IntWidth 8)
    let memory=TMemRefStatic(1,element)
    let operation=
        match defect with
        | "allocation" -> MemRefOp.Alloca(buffer,memory,None)
        | "load" -> MemRefOp.Load(result,buffer,[index],element,memory)
        | _ -> MemRefOp.Store(result,buffer,[index],element,memory)
    let changed=
        match row.Operation with
        | MLIROp.FuncOp(FuncDef(name,args,results,body,visibility)) ->
            MLIROp.FuncOp(FuncDef(name,args,results,MLIROp.MemRefOp operation::body,visibility))
        | _ -> failwith "Fixture has no witnessed function definition"
    let replace operation=if operation=row.Operation then changed else operation
    let operations=List.map replace original.Operations
    let definitions=catalog.Units.Head.Definitions |> List.map (fun row -> {row with Operation=replace row.Operation})
    let text=Alex.Dialects.Core.Serialize.moduleToString original.PointerBits original.ModuleName.Value operations |> good
    let altered=Core.WitnessArtifacts.createWithProof catalog.Proof.Value catalog.Scope catalog.Activation definitions operations (Available text) original.WritableStorage |> good
    let input={original with Operations=operations;Text=Available text;Catalog=Some altered}
    WitnessedInput.validate input |> good
    match prepare input with
    | Error reason -> Assert.Contains("Unsupported required artifact typed memory operation",reason)
    | Ok _ -> failwith "Residual memory acquired authority from an empty source claim inventory"

[<Fact>]
let ``no pool still checks actual ELF sections while required array storage refuses explicitly`` () =
    let graph,input=scalar.Value
    Assert.True graph.StaticStringPool.IsNone
    let directory=temporary "no-pool"
    try
        BackEnd.LLVM.Pipeline.backend.Compile input (context(Path.Combine(directory,"scalar"))) |> good |> ignore
        let evidence=Directory.GetDirectories(directory,"scalar.proof-*") |> Assert.Single
        let receipt = J.parse(File.ReadAllText(Path.Combine(evidence,"artifact-receipt.json")))
        Assert.Equal(0,(receipt |> J.field "Claims" |> J.asArray |> List.length))
        Assert.True((receipt |> J.field "ForeignExtents" |> J.asArray |> List.length)>0)
        Assert.True(File.Exists(Path.Combine(evidence,"MemoryMap.vo")))
    finally Directory.Delete(directory,true)

    // Standalone immutable array without Linux region observation (`plan.Regions = None`) refuses fail-closed
    let _,array=checkProgram "    let values = [| 7; 11 |]\n    values.[1]\n"
    prepare array |> good |> ignore
    let arrayPlan = BackEnd.LLVM.ArrayStorageArtifacts.prepare array |> good
    Assert.NotEmpty(arrayPlan.Arrays)
    Assert.NotEmpty(BackEnd.LLVM.ArrayStorageArtifacts.objects arrayPlan)
    Assert.True((BackEnd.LLVM.EnvironmentArtifacts.prepareRegions arrayPlan.Sites None None [] array |> good).IsNone)
    let directory = temporary "array-elf-refusal"
    try
        match BackEnd.LLVM.Pipeline.backend.Compile array (context(Path.Combine(directory,"array"))) with
        | Error reason ->
            Assert.Equal("Native artifact publication refused: Immutable arrays require Windows or the admitted Linux region object observation", reason)
        | Ok _ -> failwith "Array storage acquired an unsupported ELF proof"
        Assert.False(File.Exists(Path.Combine(directory,"array")))
    finally Directory.Delete(directory,true)

    // Reconcile the admitted Linux region-array observation (ArtifactProof.fs:2679):
    // same Linux_x86_64_Default target and identical `[| 7; 11 |]` immutable array WITH Region succeeds on ELF
    // and enforces ELF `.rodata` initializer byte fidelity; withdrawing ONLY Region refuses with exact diagnostic.
    let regionDir = temporary "array-elf-region-reconcile"
    try
        let platformPath =
            Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Environments/Linux/x86_64/Fidelity.Platform.CompilerSurface.fidproj"))
        let loadLinuxProject (name: string) (source: string) =
            let projectDir = Path.Combine(regionDir, name)
            Directory.CreateDirectory projectDir |> ignore
            let clefFile = name + ".clef"
            File.WriteAllText(Path.Combine(projectDir, clefFile), source)
            let fidprojPath = Path.Combine(projectDir, name + ".fidproj")
            File.WriteAllText(
                fidprojPath,
                "[package]\nname = \"" + name + "\"\nversion = \"0.1.0\"\n[compilation]\ntarget = \"cpu\"\nmemory_model = \"standard\"\n[dependencies]\n"
                + sprintf "platform = { path = \"%s\" }\n" (platformPath.Replace('\\', '/'))
                + "[build]\nsources = [\"" + clefFile + "\"]\noutput = \"" + name + "\"\noutput_kind = \"console\"\n")
            let checkedProject =
                Clef.Compiler.CheckExecution.synchronized (fun () -> FrontEnd.ProjectLoader.load fidprojPath |> good)
            let errors =
                checkedProject.CheckResult.Diagnostics
                |> List.filter (fun diagnostic ->
                    Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
                        Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
            Assert.True(errors.IsEmpty, errors |> List.map (fun d -> d.Code + ": " + d.Message) |> String.concat "; ")
            let witnessed = witness checkedProject.CheckResult.Graph
            let rev = Alex.Correspondence.graph witnessed.Catalog.Value.Scope
            Assert.Empty(Fidelity.PSG.Integrity.check rev)
            rev, witnessed

        let regRev, regInput =
            loadLinuxProject "RegionArrayPositive" """module RegionArrayPositive
[<EntryPoint>]
let main _ =
    Console.write "ok"
    let region = Region.create 1
    let slot = Region.alloc<int> region 1
    slot.[0] <- 1
    let values = [| 7; 11 |]
    let answer = values.[1] + slot.[0]
    Region.release region
    answer
"""
        let regPrepared = prepare regInput |> good
        let regArrayPlan = BackEnd.LLVM.ArrayStorageArtifacts.prepare regInput |> good
        Assert.NotEmpty(regArrayPlan.Arrays)
        Assert.NotEmpty(BackEnd.LLVM.ArrayStorageArtifacts.objects regArrayPlan)
        Assert.True((BackEnd.LLVM.EnvironmentArtifacts.prepareRegions regArrayPlan.Sites None None [] regInput |> good).IsSome)
        let regOutDir = Path.Combine(regionDir, "out-pos")
        Directory.CreateDirectory regOutDir |> ignore
        let regExe = Path.Combine(regOutDir, "region-array")
        BackEnd.LLVM.Pipeline.backend.Compile regInput (context regExe) |> good |> ignore
        Assert.True(File.Exists regExe)
        let regEvidence = Directory.GetDirectories(regOutDir, "region-array.proof-*") |> Assert.Single
        Assert.True(File.Exists(Path.Combine(regEvidence, "artifact-receipt.json")))
        Assert.True(File.Exists(Path.Combine(regEvidence, "MemoryMap.vo")))

        // Fault-injection negative on the positive region-array ELF: flipping 1 byte of the immutable array in `.rodata` refuses
        let regPool = regRev.StaticStringPool.Value
        let regImage = observe regExe (Some regPool.Symbol) |> good
        render "ELF" regPrepared regImage [] None None |> good |> ignore
        let regArr = regArrayPlan.Arrays |> List.head
        let regSym = regImage.Symbols |> List.filter (fun s -> s.Name = regArr.Symbol) |> Assert.Single
        let secIndex =
            regImage.Sections
            |> List.findIndex (fun sec ->
                sec.Address <= regSym.Value && regSym.Value + bigint regSym.Size <= sec.Address + bigint sec.Bytes.Length)
        let targetSec = regImage.Sections[secIndex]
        let relOffset = int (regSym.Value - targetSec.Address)
        let flippedBytes =
            targetSec.Bytes
            |> List.mapi (fun i b -> if i = relOffset then b ^^^ 1uy else b)
        let flippedImage =
            { regImage with
                Sections =
                    regImage.Sections
                    |> List.mapi (fun i s -> if i = secIndex then { s with Bytes = flippedBytes } else s) }
        match render "ELF" regPrepared flippedImage [] None None with
        | Error flipErr ->
            Assert.Equal("Runtime snapshot ELF source: Runtime snapshot ELF initializer bytes differ", flipErr)
        | Ok _ -> failwith "Expected ELF array observation to reject flipped .rodata initializer byte"

        // Single-fact negative on the same Linux_x86_64_Default target: withdrawing ONLY Region refuses with exact diagnostic
        let _, noRegInput =
            loadLinuxProject "RegionArrayNoRegion" """module RegionArrayNoRegion
[<EntryPoint>]
let main _ =
    Console.write "ok"
    let values = [| 7; 11 |]
    values.[1]
"""
        prepare noRegInput |> good |> ignore
        let noRegArrayPlan = BackEnd.LLVM.ArrayStorageArtifacts.prepare noRegInput |> good
        Assert.NotEmpty(noRegArrayPlan.Arrays)
        Assert.NotEmpty(BackEnd.LLVM.ArrayStorageArtifacts.objects noRegArrayPlan)
        Assert.True((BackEnd.LLVM.EnvironmentArtifacts.prepareRegions noRegArrayPlan.Sites None None [] noRegInput |> good).IsNone)
        let noRegOutDir = Path.Combine(regionDir, "out-neg")
        Directory.CreateDirectory noRegOutDir |> ignore
        let noRegExe = Path.Combine(noRegOutDir, "no-region-array")
        match BackEnd.LLVM.Pipeline.backend.Compile noRegInput (context noRegExe) with
        | Error reason ->
            Assert.Equal("Native artifact publication refused: Immutable arrays require Windows or the admitted Linux region object observation", reason)
        | Ok _ -> failwith "Non-region Linux immutable array acquired an unsupported ELF proof"
        Assert.False(File.Exists noRegExe)
    finally Directory.Delete(regionDir, true)

[<Fact>]
let ``runtime snapshot immutable ELF source keeps exact bytes and readonly residence`` () =
    let source:BackEnd.LLVM.EnvironmentArtifacts.SnapshotSourceObject=
        {Site=Fidelity.PSG.NodeId 125;Symbol="runtime_bytes";Bytes=[195uy;169uy];Alignment=2}
    let image:ObservedImage=
        {Sha256="current-artifact";Sections=[{Name=".rodata";Address=4096I;Offset=0;Bytes=source.Bytes;Flags=2UL}]
         Loads=[{Address=4096I;MemorySize=2I;Offset=0I;FileSize=2I;Flags=4UL}]
         Pool=Some{Symbol=source.Symbol;Section=0;Address=4096I;Offset=0;Size=2}
         Needed=[];Dynamic=[];Symbols=[]}
    verifyImmutableSourceObject source image |> good

[<Theory>]
[<InlineData("bytes", "initializer bytes")>]
[<InlineData("extent", "identity or extent")>]
[<InlineData("symbol", "identity or extent")>]
[<InlineData("alignment", "alignment")>]
[<InlineData("section-write", "section is writable or executable")>]
[<InlineData("section-exec", "section is writable or executable")>]
[<InlineData("load-write", "load is writable or executable")>]
[<InlineData("missing", "no actual immutable ELF source object")>]
let ``runtime snapshot refuses changed immutable ELF source account`` defect expected =
    let source:BackEnd.LLVM.EnvironmentArtifacts.SnapshotSourceObject=
        {Site=Fidelity.PSG.NodeId 125;Symbol="runtime_bytes";Bytes=[195uy;169uy];Alignment=2}
    let section:ObservedSection={Name=".rodata";Address=4096I;Offset=0;Bytes=source.Bytes;Flags=2UL}
    let load:ObservedLoad={Address=4096I;MemorySize=2I;Offset=0I;FileSize=2I;Flags=4UL}
    let placed:ObservedPool={Symbol=source.Symbol;Section=0;Address=4096I;Offset=0;Size=2}
    let image:ObservedImage=
        {Sha256="current-artifact"
         Sections=[match defect with "bytes" -> {section with Bytes=[195uy;168uy]} | "section-write" -> {section with Flags=3UL} | "section-exec" -> {section with Flags=6UL} | "alignment" -> {section with Address=4097I} | _ -> section]
         Loads=[match defect with "load-write" -> {load with Flags=6UL} | "alignment" -> {load with Address=4097I} | _ -> load]
         Pool=match defect with "missing" -> None | "symbol" -> Some{placed with Symbol="other"} | "extent" -> Some{placed with Size=1} | "alignment" -> Some{placed with Address=4097I} | _ -> Some placed
         Needed=[];Dynamic=[];Symbols=[]}
    match verifyImmutableSourceObject source image with
    | Error reason -> Assert.Contains(expected,reason)
    | Ok () -> failwith "Changed source ELF account acquired runtime snapshot authority"

let private snapshotBorrowRevisionWithProjection (count: Fidelity.PSG.NodeId) (snapshot: Fidelity.PSG.NodeId) (copy: Fidelity.PSG.NodeId) (allocation: Fidelity.PSG.NodeId) minimum maximum elementBytes allocationCapacity (customProjection: Fidelity.PSG.ResourceProof.Projection option) =
    let obligation: Fidelity.PSG.ObligationInfo =
        { Id = "snapshot_borrow_claim"; Kind = "snapshot-borrow-bound"; Logic = "QF_LIA"
          Statement = "source-checked snapshot/copy/allocation count correspondence; SMT establishes the finite nonnegative count domain"
          Source = "snapshot-projection.clef:1:1"; Refs = []
          Body = Fidelity.PSG.ObligationBody.SnapshotBorrowBound(count, snapshot, copy, allocation, minimum, maximum, elementBytes, allocationCapacity) }
    let projection =
        match customProjection with
        | Some proj -> proj
        | None -> Fidelity.PSG.SnapshotBorrowProof.ofBounds count snapshot copy allocation minimum maximum elementBytes allocationCapacity |> good
    let query =
        [ "(set-logic QF_LIA)"; sprintf "(declare-fun %s () Bool)" obligation.Id ]
        @ Fidelity.PSG.ResourceProof.refutation obligation.Id projection
        @ [ "(check-sat)" ]
        |> String.concat "\n"
    { Fidelity.PSG.Revision.empty "snapshot-projection" with
        Obligations = [obligation]; ObligationQuery = query }

let private snapshotBorrowRevision (count: Fidelity.PSG.NodeId) (snapshot: Fidelity.PSG.NodeId) (copy: Fidelity.PSG.NodeId) (allocation: Fidelity.PSG.NodeId) minimum maximum elementBytes allocationCapacity =
    snapshotBorrowRevisionWithProjection count snapshot copy allocation minimum maximum elementBytes allocationCapacity None

[<Fact>]
let ``snapshot borrow obligation passes for valid snapshot and fails when copy extent exceeds allocation capacity`` () =
    let validRevision =
        snapshotBorrowRevision (Fidelity.PSG.NodeId 101) (Fidelity.PSG.NodeId 102) (Fidelity.PSG.NodeId 103) (Fidelity.PSG.NodeId 104) 2I 3I 1I 3I
    let receipt = Core.ProofDispatch.dischargeSource validRevision None |> good
    let premise = Assert.Single receipt.Premises
    Assert.Equal("psg-premises", premise.Stage)
    Assert.Equal("sat", (Assert.Single premise.Outcomes).Verdict)
    Assert.Equal(2, receipt.NonVacuity.Length)
    for nonVacuity in receipt.NonVacuity do
        Assert.Equal("psg-nonvacuity", nonVacuity.Stage)
        Assert.Equal("sat", (Assert.Single nonVacuity.Outcomes).Verdict)
    Assert.Equal("psg", receipt.Evidence.Stage)
    Assert.Equal("unsat", (Assert.Single receipt.Evidence.Outcomes).Verdict)
    let proof: Core.Types.WitnessArtifacts.ProofEnvelope =
        { Scope = Alex.Correspondence.beginWholeGraphWitness validRevision; Source = Some receipt
          Obligations = validRevision.Obligations
          Operations = Alex.Traversal.SMTTransfer.operations validRevision.Obligations |> good
          Text = Alex.Traversal.SMTTransfer.transfer validRevision.Obligations |> good; Mlir = None }
    let lowered = Core.ProofDispatch.dischargeMlir proof None |> good
    Assert.Equal("unsat", (Assert.Single lowered.Evidence.Outcomes).Verdict)

    // Fixture whose copy extent (up to 5 bytes) exceeds allocation capacity (3 bytes):
    let exceedingRevision =
        snapshotBorrowRevision (Fidelity.PSG.NodeId 101) (Fidelity.PSG.NodeId 102) (Fidelity.PSG.NodeId 103) (Fidelity.PSG.NodeId 104) 2I 5I 1I 3I
    match Core.ProofDispatch.dischargeSource exceedingRevision None with
    | Ok _ -> failwith "A snapshot borrow whose copy extent exceeds allocation capacity was discharged"
    | Error reason ->
        Assert.Equal(
            "psg proof stage ('snapshot_borrow_claim' (snapshot-projection.clef:1:1)): Required obligation 'snapshot_borrow_claim' (snapshot-projection.clef:1:1) was not discharged: sat",
            reason)

    // End-to-end oversized-copy fixture from Clef source where the allocation witness's capacity (2 bytes) disagrees with the copy extent ([2..3] bytes):
    let dynamicSource = "module DynamicSnapshotWrite\nlet emit flag =\n    let n = if flag then 2 else 3\n    let input = Array.zeroCreate n\n    let text = String.fromBytes input\n    let result = Sys.write 1 text.Bytes text.Length\n    result\n[<EntryPoint>]\nlet main _ =\n    let first = emit true\n    let second = emit false\n    if first < 0 then 1 else if second < 0 then 1 else 0\n"
    let checkedSource = MemoryWitnessTests.checkMemoryWriteProgram dynamicSource "oversized-snapshot.clef"
    let graph = checkedSource.Graph
    let domain =
        graph.Edges
        |> List.choose (fun edge ->
            match edge.Role with
            | Clef.Compiler.PSGSaturation.SemanticGraph.Types.EdgeRole.BoundaryDomain domain -> Some domain
            | _ -> None)
        |> Assert.Single
    let allocation = Assert.Single domain.StringBorrowAllocations
    let undersizedAllocation =
        { allocation with
            MinimumCount = 2I
            MaximumCount = 2I }
    let memoryDomain =
        graph.Edges
        |> List.choose (fun edge ->
            match edge.Role with
            | Clef.Compiler.PSGSaturation.SemanticGraph.Types.EdgeRole.MemoryDomain value -> Some value
            | _ -> None)
        |> Assert.Single
    let revisedMemoryDomain =
        { memoryDomain with
            Operations =
                memoryDomain.Operations
                |> List.map (fun (site, op) ->
                    if site = allocation.Site then
                        site, Clef.Compiler.PSGSaturation.SemanticGraph.Types.MemoryWitnessOperation.ArrayAllocation undersizedAllocation
                    else
                        site, op) }
    let edgesWithUndersizedAllocation =
        graph.Edges
        |> List.map (fun edge ->
            match edge.Role with
            | Clef.Compiler.PSGSaturation.SemanticGraph.Types.EdgeRole.MemoryDomain _ ->
                { edge with
                    Role = Clef.Compiler.PSGSaturation.SemanticGraph.Types.EdgeRole.MemoryDomain revisedMemoryDomain }
            | Clef.Compiler.PSGSaturation.SemanticGraph.Types.EdgeRole.MemoryOperation(
                Clef.Compiler.PSGSaturation.SemanticGraph.Types.MemoryWitnessOperation.ArrayAllocation fact)
                when fact.Site = allocation.Site ->
                { edge with
                    Role =
                        Clef.Compiler.PSGSaturation.SemanticGraph.Types.EdgeRole.MemoryOperation(
                            Clef.Compiler.PSGSaturation.SemanticGraph.Types.MemoryWitnessOperation.ArrayAllocation undersizedAllocation) }
            | _ -> edge)
    let oversizedGraph =
        { graph with Edges = edgesWithUndersizedAllocation }
        |> Clef.Compiler.Nanopass.BoundarySettlement.normalize
        |> Fixtures.prepareSource
    let oversizedRevision = Fixtures.publish oversizedGraph
    Assert.Empty(Fidelity.PSG.Integrity.check oversizedRevision)
    match Core.ProofDispatch.dischargeSource oversizedRevision None with
    | Ok _ -> failwith "An end-to-end oversized copy fixture whose copy extent exceeds independent allocation capacity was discharged"
    | Error reason ->
        Assert.Contains("was not discharged: sat", reason)

[<Fact>]
let ``per-clause non-vacuity guard and relevance check refuse tautological clause and ignored participant variables with exact reasons`` () =
    let baseProjection =
        Fidelity.PSG.SnapshotBorrowProof.ofBounds (Fidelity.PSG.NodeId 101) (Fidelity.PSG.NodeId 102) (Fidelity.PSG.NodeId 103) (Fidelity.PSG.NodeId 104) 2I 3I 1I 3I
        |> good
    let countVar = Fidelity.PSG.ResourceProof.Expr.Variable "snapshot_count"
    let copyExtentVar = Fidelity.PSG.ResourceProof.Expr.Variable "snapshot_copy_extent"
    let capacityVar = Fidelity.PSG.ResourceProof.Expr.Variable "snapshot_allocation_capacity"
    let zero = Fidelity.PSG.ResourceProof.Expr.Integer 0I

    // 1. Injected negative fixture: a tautological clause next to a real one
    let tautologicalClauseProjection =
        { baseProjection with
            Conclusion =
                Fidelity.PSG.ResourceProof.Expr.And
                    [ Fidelity.PSG.ResourceProof.Expr.LessOrEqual(zero, countVar)
                      Fidelity.PSG.ResourceProof.Expr.LessOrEqual(countVar, countVar)
                      Fidelity.PSG.ResourceProof.Expr.LessOrEqual(copyExtentVar, capacityVar) ] }
    let tautologicalRevision =
        snapshotBorrowRevisionWithProjection (Fidelity.PSG.NodeId 101) (Fidelity.PSG.NodeId 102) (Fidelity.PSG.NodeId 103) (Fidelity.PSG.NodeId 104) 2I 3I 1I 3I (Some tautologicalClauseProjection)
    match Core.ProofDispatch.dischargeSourceWithOverride (fun ob -> if ob.Id = "snapshot_borrow_claim" then Some tautologicalClauseProjection else None) tautologicalRevision None with
    | Ok _ -> failwith "An injected tautological clause next to a real one was discharged without failing the per-clause non-vacuity guard"
    | Error reason ->
        Assert.Equal(
            "psg-nonvacuity proof stage ('snapshot_borrow_claim' (snapshot-projection.clef:1:1)): obligation snapshot_borrow_claim (snapshot-borrow-bound) clause 1 is valid without premises: (<= snapshot_count snapshot_count)",
            reason)

    // 2. Injected negative fixture: a conclusion (or projection) that ignores its published participant variables
    let ignoredParticipantsProjection =
        { baseProjection with
            Conclusion = Fidelity.PSG.ResourceProof.Expr.LessOrEqual(zero, countVar) }
    let ignoredParticipantsRevision =
        snapshotBorrowRevisionWithProjection (Fidelity.PSG.NodeId 101) (Fidelity.PSG.NodeId 102) (Fidelity.PSG.NodeId 103) (Fidelity.PSG.NodeId 104) 2I 3I 1I 3I (Some ignoredParticipantsProjection)
    match Core.ProofDispatch.dischargeSourceWithOverride (fun ob -> if ob.Id = "snapshot_borrow_claim" then Some ignoredParticipantsProjection else None) ignoredParticipantsRevision None with
    | Ok _ -> failwith "An injected conclusion ignoring participant variables was discharged without failing the relevance check"
    | Error reason ->
        Assert.Equal(
            "psg-nonvacuity proof stage ('snapshot_borrow_claim' (snapshot-projection.clef:1:1)): obligation snapshot_borrow_claim (snapshot-borrow-bound) conclusion ignores participant variables: snapshot_allocation_capacity, snapshot_copy_extent",
            reason)

    // 3. Positive fixture: an honest obligation that uses a helper variable in a premise passes
    let snapshotBorrowBody =
        Fidelity.PSG.ObligationBody.SnapshotBorrowBound(
            Fidelity.PSG.NodeId 101,
            Fidelity.PSG.NodeId 102,
            Fidelity.PSG.NodeId 103,
            Fidelity.PSG.NodeId 104,
            2I, 3I, 1I, 3I)
    Assert.Equal<(string * string) list>(
        [ "count", "snapshot_count"
          "snapshot", "snapshot_copy_extent"
          "copy", "snapshot_copy_extent"
          "allocation", "snapshot_allocation_capacity"
          "minimum", "snapshot_count"
          "maximum", "snapshot_count" ],
        Fidelity.PSG.ObligationBody.participantRoles snapshotBorrowBody)
    let helperVar = Fidelity.PSG.ResourceProof.Expr.Variable "snapshot_helper"
    let helperProjection =
        { baseProjection with
            Declarations = baseProjection.Declarations @ [ "snapshot_helper", Fidelity.PSG.ResourceProof.Sort.Integer ]
            Premises =
                Fidelity.PSG.ResourceProof.Expr.And
                    [ baseProjection.Premises
                      Fidelity.PSG.ResourceProof.Expr.Equal(helperVar, countVar)
                      Fidelity.PSG.ResourceProof.Expr.LessOrEqual(zero, helperVar) ] }
    Assert.Contains("snapshot_helper", Fidelity.PSG.ResourceProof.freeVariables helperProjection.Premises)
    Assert.DoesNotContain("snapshot_helper", Fidelity.PSG.ResourceProof.freeVariables helperProjection.Conclusion)
    let helperRevision =
        snapshotBorrowRevisionWithProjection (Fidelity.PSG.NodeId 101) (Fidelity.PSG.NodeId 102) (Fidelity.PSG.NodeId 103) (Fidelity.PSG.NodeId 104) 2I 3I 1I 3I (Some helperProjection)
    let helperReceipt =
        Core.ProofDispatch.dischargeSourceWithOverride (fun ob -> if ob.Id = "snapshot_borrow_claim" then Some helperProjection else None) helperRevision None
        |> good
    Assert.Equal(2, helperReceipt.NonVacuity.Length)
    for nv in helperReceipt.NonVacuity do
        Assert.Equal("psg-nonvacuity", nv.Stage)
        Assert.Equal("sat", (Assert.Single nv.Outcomes).Verdict)
    Assert.Equal<string list>(
        [ "snapshot_allocation_capacity"; "snapshot_copy_extent"; "snapshot_count" ],
        Fidelity.PSG.ResourceProof.participantVariables helperProjection)
    Assert.Empty(Fidelity.PSG.ResourceProof.missingParticipantVariables helperProjection)
    let droppedFromPremisesAndConclusionProjection =
        { baseProjection with
            Premises = Fidelity.PSG.ResourceProof.Expr.LessOrEqual(zero, countVar)
            Conclusion = Fidelity.PSG.ResourceProof.Expr.LessOrEqual(zero, countVar) }
    Assert.Equal<string list>(
        [ "snapshot_allocation_capacity"; "snapshot_copy_extent" ],
        Fidelity.PSG.ResourceProof.missingParticipantVariables droppedFromPremisesAndConclusionProjection)

    // 4. Conversion correspondence and structural unit-alignment settlement
    let makeConversionRevision id (model: Fidelity.PSG.ResourceConversionModel) (projection: Fidelity.PSG.ResourceProof.Projection) =
        let obligation: Fidelity.PSG.ObligationInfo =
            { Id = id; Kind = "resource-conversion"; Logic = "QF_LIA"
              Statement = "finite resource conversion correspondence"
              Source = "resource-conversion.clef:1:1"; Refs = []
              Body = Fidelity.PSG.ObligationBody.ResourceConversion model }
        let query =
            [ "(set-logic QF_LIA)"; sprintf "(declare-fun %s () Bool)" obligation.Id ]
            @ Fidelity.PSG.ResourceProof.refutation obligation.Id projection
            @ [ "(check-sat)" ]
            |> String.concat "\n"
        { Fidelity.PSG.Revision.empty "resource-conversion" with
            Obligations = [obligation]; ObligationQuery = query }

    let validConversionModel : Fidelity.PSG.ResourceConversionModel =
        { Declaration = Fidelity.PSG.NodeId 10
          Acquisition = Fidelity.PSG.NodeId 11
          Import = Fidelity.PSG.NodeId 12
          OptionType = Fidelity.PSG.TypeIdentity.Error "test_option"
          HandleType = Fidelity.PSG.TypeIdentity.Error "test_handle"
          Core = Fidelity.PSG.NodeId 13
          PointerBits = 64
          SelectedPointerBits = 64
          HandleBytes = 8
          HandleAlignment = 8
          OptionBytes = 16
          OptionAlignment = 8
          PayloadOffset = 8
          TagBits = 32
          TagBytes = 4
          CaseCount = 2
          NoneCase = 0
          SomeCase = 1
          Arms =
              [ { NativeNonNull = false; CaseOrdinal = 0; PayloadOrigin = None }
                { NativeNonNull = true; CaseOrdinal = 1; PayloadOrigin = Some(Fidelity.PSG.NodeId 11) } ] }
    let unitAlignedConversionModel =
        { validConversionModel with
            HandleAlignment = 1
            OptionAlignment = 1
            PayloadOffset = 4
            OptionBytes = 12 }
    let unitAlignedConversionProjection =
        Fidelity.PSG.ResourceProof.ofConversion unitAlignedConversionModel |> good
    Assert.Empty(Fidelity.PSG.ResourceProof.missingParticipantVariables unitAlignedConversionProjection)
    let unitAlignedRevision =
        makeConversionRevision "resource_unit_alignment" unitAlignedConversionModel unitAlignedConversionProjection
    let unitAlignedReceipt =
        Core.ProofDispatch.dischargeSource unitAlignedRevision None |> good
    Assert.Equal(7, unitAlignedReceipt.NonVacuity.Length)
    Assert.DoesNotContain(
        Fidelity.PSG.ResourceProof.anchoredNonVacuityQueries "resource_unit_alignment" unitAlignedConversionProjection,
        fun (_, text, _) -> text.Contains "(mod resource_payload_offset")
    for nv in unitAlignedReceipt.NonVacuity do
        Assert.Equal("psg-nonvacuity", nv.Stage)
        Assert.Equal("sat", (Assert.Single nv.Outcomes).Verdict)
    Assert.Equal("unsat", (Assert.Single unitAlignedReceipt.Evidence.Outcomes).Verdict)

    let vacuousUnitAlignmentProjection =
        { unitAlignedConversionProjection with
            Conclusion =
                Fidelity.PSG.ResourceProof.Expr.And(
                    Fidelity.PSG.ResourceProof.conjuncts unitAlignedConversionProjection.Conclusion
                    @ [ Fidelity.PSG.ResourceProof.Expr.Equal(
                            Fidelity.PSG.ResourceProof.Expr.Modulo(
                                Fidelity.PSG.ResourceProof.Expr.Variable "resource_payload_offset",
                                Fidelity.PSG.ResourceProof.Expr.Integer 1I),
                            Fidelity.PSG.ResourceProof.Expr.Integer 0I) ]) }
    let vacuousUnitRevision =
        makeConversionRevision "resource_unit_alignment" unitAlignedConversionModel vacuousUnitAlignmentProjection
    match Core.ProofDispatch.dischargeSourceWithOverride (fun ob -> if ob.Id = "resource_unit_alignment" then Some vacuousUnitAlignmentProjection else None) vacuousUnitRevision None with
    | Ok _ -> failwith "Unit-alignment tautological clause (= (mod resource_payload_offset 1) 0) was discharged at build time"
    | Error reason ->
        Assert.Equal(
            "psg-nonvacuity proof stage ('resource_unit_alignment' (resource-conversion.clef:1:1)): obligation resource_unit_alignment (resource-conversion) clause 7 is valid without premises: (= (mod resource_payload_offset 1) 0)",
            reason)

    let misalignedConversionModel =
        { validConversionModel with
            PayloadOffset = 4 }
    let misalignedConversionProjection =
        Fidelity.PSG.ResourceProof.ofConversion misalignedConversionModel |> good
    Assert.Empty(Fidelity.PSG.ResourceProof.missingParticipantVariables misalignedConversionProjection)
    let misalignedConversionRevision =
        makeConversionRevision "resource_misaligned_claim" misalignedConversionModel misalignedConversionProjection
    match Core.ProofDispatch.dischargeSource misalignedConversionRevision None with
    | Ok _ -> failwith "A conversion model with misaligned PayloadOffset (4 mod 8 <> 0) was discharged at build time"
    | Error reason ->
        Assert.Contains("psg proof stage ('resource_misaligned_claim' (resource-conversion.clef:1:1)): Required obligation 'resource_misaligned_claim' (resource-conversion.clef:1:1) was not discharged: sat", reason)

    let validConversionProjection =
        Fidelity.PSG.ResourceProof.ofConversion validConversionModel |> good
    Assert.Empty(Fidelity.PSG.ResourceProof.missingParticipantVariables validConversionProjection)
    let validConversionRevision =
        makeConversionRevision "resource_aligned_8" validConversionModel validConversionProjection
    let validConversionReceipt =
        Core.ProofDispatch.dischargeSource validConversionRevision None |> good
    Assert.Equal(8, validConversionReceipt.NonVacuity.Length)
    let _, clause7Text, _ =
        (Fidelity.PSG.ResourceProof.anchoredNonVacuityQueries "resource_aligned_8" validConversionProjection)[7]
    Assert.Equal("(= (mod resource_payload_offset 8) 0)", clause7Text)
    for nv in validConversionReceipt.NonVacuity do
        Assert.Equal("psg-nonvacuity", nv.Stage)
        Assert.Equal("sat", (Assert.Single nv.Outcomes).Verdict)
    Assert.Equal("unsat", (Assert.Single validConversionReceipt.Evidence.Outcomes).Verdict)

    let mismatchedConversionModel =
        { validConversionModel with
            Arms =
                [ { NativeNonNull = false; CaseOrdinal = 0; PayloadOrigin = None }
                  { NativeNonNull = true; CaseOrdinal = 0; PayloadOrigin = Some(Fidelity.PSG.NodeId 11) } ] }
    let mismatchedConversionProjection =
        Fidelity.PSG.ResourceProof.ofConversion mismatchedConversionModel |> good
    let mismatchedConversionRevision =
        makeConversionRevision "resource_conversion_claim" mismatchedConversionModel mismatchedConversionProjection
    match Core.ProofDispatch.dischargeSource mismatchedConversionRevision None with
    | Ok _ -> failwith "A conversion model whose arm table disagrees with SomeCase was discharged at build time"
    | Error reason ->
        Assert.Contains("psg proof stage ('resource_conversion_claim' (resource-conversion.clef:1:1)): Required obligation 'resource_conversion_claim' (resource-conversion.clef:1:1) was not discharged: sat", reason)

    // 4b. Resource cleanup with a Release point: excludes Release sites from origin variables and discharges non-vacuously at build time;
    // restoring the release origin variable is caught by the relevance check's own message.
    let makeCleanupModel (convModel: Fidelity.PSG.ResourceConversionModel) : Fidelity.PSG.ResourceCleanupModel =
        { Acquisition = Fidelity.PSG.NodeId 11
          Declaration = Fidelity.PSG.NodeId 10
          Release = Fidelity.PSG.NodeId 14
          Conversion = Fidelity.PSG.NodeId 15
          ConversionModel = convModel
          Entry = 0
          Points =
              [ { Label = 0; Site = Fidelity.PSG.NodeId 19; Context = []; Port = Fidelity.PSG.EvaluationPort.Entry; Event = None }
                { Label = 1; Site = Fidelity.PSG.NodeId 19; Context = []; Port = Fidelity.PSG.EvaluationPort.OperandEntry 0; Event = None }
                { Label = 2; Site = Fidelity.PSG.NodeId 11; Context = [0]; Port = Fidelity.PSG.EvaluationPort.Entry; Event = None }
                { Label = 3; Site = Fidelity.PSG.NodeId 11; Context = [0]; Port = Fidelity.PSG.EvaluationPort.Exit; Event = Some Fidelity.PSG.ResourceFlowEvent.Acquisition }
                { Label = 4; Site = Fidelity.PSG.NodeId 19; Context = []; Port = Fidelity.PSG.EvaluationPort.OperandExit 0; Event = None }
                { Label = 5; Site = Fidelity.PSG.NodeId 19; Context = []; Port = Fidelity.PSG.EvaluationPort.OperandEntry 1; Event = None }
                { Label = 6; Site = Fidelity.PSG.NodeId 20; Context = [1]; Port = Fidelity.PSG.EvaluationPort.Entry; Event = None }
                { Label = 7; Site = Fidelity.PSG.NodeId 20; Context = [1]; Port = Fidelity.PSG.EvaluationPort.Exit; Event = Some(Fidelity.PSG.ResourceFlowEvent.Release(Fidelity.PSG.NodeId 11, Fidelity.PSG.NodeId 14)) }
                { Label = 8; Site = Fidelity.PSG.NodeId 19; Context = []; Port = Fidelity.PSG.EvaluationPort.OperandExit 1; Event = None }
                { Label = 9; Site = Fidelity.PSG.NodeId 19; Context = []; Port = Fidelity.PSG.EvaluationPort.Exit; Event = None } ]
          Relations =
              [ { Role = Fidelity.PSG.ResourceEvaluationRole.Root; Ordinal = 0; Sources = [Fidelity.PSG.NodeId 19]; Target = Fidelity.PSG.NodeId 19 }
                { Role = Fidelity.PSG.ResourceEvaluationRole.Operand Fidelity.PSG.EvaluationAccess.Value; Ordinal = 0; Sources = [Fidelity.PSG.NodeId 19; Fidelity.PSG.NodeId 11]; Target = Fidelity.PSG.NodeId 19 }
                { Role = Fidelity.PSG.ResourceEvaluationRole.Flow(Fidelity.PSG.EvaluationPort.Entry, Fidelity.PSG.EvaluationPort.OperandEntry 0, Fidelity.PSG.EvaluationTransfer.Continue); Ordinal = 0; Sources = [Fidelity.PSG.NodeId 19]; Target = Fidelity.PSG.NodeId 19 }
                { Role = Fidelity.PSG.ResourceEvaluationRole.Flow(Fidelity.PSG.EvaluationPort.Entry, Fidelity.PSG.EvaluationPort.Exit, Fidelity.PSG.EvaluationTransfer.Continue); Ordinal = 0; Sources = [Fidelity.PSG.NodeId 11]; Target = Fidelity.PSG.NodeId 11 }
                { Role = Fidelity.PSG.ResourceEvaluationRole.Flow(Fidelity.PSG.EvaluationPort.OperandExit 0, Fidelity.PSG.EvaluationPort.Exit, Fidelity.PSG.EvaluationTransfer.WhenCase 0); Ordinal = 1; Sources = [Fidelity.PSG.NodeId 19]; Target = Fidelity.PSG.NodeId 19 }
                { Role = Fidelity.PSG.ResourceEvaluationRole.Flow(Fidelity.PSG.EvaluationPort.OperandExit 0, Fidelity.PSG.EvaluationPort.OperandEntry 1, Fidelity.PSG.EvaluationTransfer.WhenCase 1); Ordinal = 2; Sources = [Fidelity.PSG.NodeId 19]; Target = Fidelity.PSG.NodeId 19 }
                { Role = Fidelity.PSG.ResourceEvaluationRole.Operand Fidelity.PSG.EvaluationAccess.Value; Ordinal = 1; Sources = [Fidelity.PSG.NodeId 19; Fidelity.PSG.NodeId 20]; Target = Fidelity.PSG.NodeId 19 }
                { Role = Fidelity.PSG.ResourceEvaluationRole.Flow(Fidelity.PSG.EvaluationPort.Entry, Fidelity.PSG.EvaluationPort.Exit, Fidelity.PSG.EvaluationTransfer.Continue); Ordinal = 0; Sources = [Fidelity.PSG.NodeId 20]; Target = Fidelity.PSG.NodeId 20 }
                { Role = Fidelity.PSG.ResourceEvaluationRole.Flow(Fidelity.PSG.EvaluationPort.OperandExit 1, Fidelity.PSG.EvaluationPort.Exit, Fidelity.PSG.EvaluationTransfer.Continue); Ordinal = 3; Sources = [Fidelity.PSG.NodeId 19]; Target = Fidelity.PSG.NodeId 19 } ]
          Edges =
              [ { From = 0; To = 1; Relation = 2; Connection = Fidelity.PSG.ResourceFlowConnection.Local; Transfer = Fidelity.PSG.EvaluationTransfer.Continue }
                { From = 1; To = 2; Relation = 1; Connection = Fidelity.PSG.ResourceFlowConnection.OperandEntry; Transfer = Fidelity.PSG.EvaluationTransfer.Continue }
                { From = 2; To = 3; Relation = 3; Connection = Fidelity.PSG.ResourceFlowConnection.Local; Transfer = Fidelity.PSG.EvaluationTransfer.Continue }
                { From = 3; To = 4; Relation = 1; Connection = Fidelity.PSG.ResourceFlowConnection.OperandExit; Transfer = Fidelity.PSG.EvaluationTransfer.Continue }
                { From = 4; To = 9; Relation = 4; Connection = Fidelity.PSG.ResourceFlowConnection.Local; Transfer = Fidelity.PSG.EvaluationTransfer.WhenCase 0 }
                { From = 4; To = 5; Relation = 5; Connection = Fidelity.PSG.ResourceFlowConnection.Local; Transfer = Fidelity.PSG.EvaluationTransfer.WhenCase 1 }
                { From = 5; To = 6; Relation = 6; Connection = Fidelity.PSG.ResourceFlowConnection.OperandEntry; Transfer = Fidelity.PSG.EvaluationTransfer.Continue }
                { From = 6; To = 7; Relation = 7; Connection = Fidelity.PSG.ResourceFlowConnection.Local; Transfer = Fidelity.PSG.EvaluationTransfer.Continue }
                { From = 7; To = 8; Relation = 6; Connection = Fidelity.PSG.ResourceFlowConnection.OperandExit; Transfer = Fidelity.PSG.EvaluationTransfer.Continue }
                { From = 8; To = 9; Relation = 8; Connection = Fidelity.PSG.ResourceFlowConnection.Local; Transfer = Fidelity.PSG.EvaluationTransfer.Continue } ]
          Cases =
              [ { Site = Fidelity.PSG.NodeId 19
                  Subject = Fidelity.PSG.NodeId 11
                  Domain = [0; 1]
                  Arms =
                      [ { Ordinal = Some 0; Body = Fidelity.PSG.NodeId 21; BooleanResult = None }
                        { Ordinal = Some 1; Body = Fidelity.PSG.NodeId 20; BooleanResult = None } ] } ]
          LiteralGuards = []
          Exits = [9] }
    let makeCleanupRevision id (model: Fidelity.PSG.ResourceCleanupModel) (projection: Fidelity.PSG.ResourceProof.Projection) =
        let obligation: Fidelity.PSG.ObligationInfo =
            { Id = id; Kind = "resource-cleanup"; Logic = "QF_LIA"
              Statement = "finite resource cleanup lineage and release safety"
              Source = "resource-cleanup.clef:1:1"; Refs = []
              Body = Fidelity.PSG.ObligationBody.ResourceCleanup model }
        let query =
            [ "(set-logic QF_LIA)"; sprintf "(declare-fun %s () Bool)" obligation.Id ]
            @ Fidelity.PSG.ResourceProof.refutation obligation.Id projection
            @ [ "(check-sat)" ]
            |> String.concat "\n"
        { Fidelity.PSG.Revision.empty "resource-cleanup" with
            Obligations = [obligation]; ObligationQuery = query }
    let cleanupUnitModel = makeCleanupModel unitAlignedConversionModel
    let cleanupUnitProjection = Fidelity.PSG.ResourceProof.ofCleanup cleanupUnitModel |> good
    let cleanupUnitRevision = makeCleanupRevision "resource_cleanup_claim" cleanupUnitModel cleanupUnitProjection
    let cleanupUnitReceipt = Core.ProofDispatch.dischargeSource cleanupUnitRevision None |> good
    Assert.Empty(Fidelity.PSG.ResourceProof.missingParticipantVariables cleanupUnitProjection)
    Assert.DoesNotContain("resource_origin_20", Fidelity.PSG.ResourceProof.participantVariables cleanupUnitProjection)
    Assert.Equal(2, cleanupUnitReceipt.Premises.Length)
    for p in cleanupUnitReceipt.Premises do
        Assert.Equal("psg-premises", p.Stage)
        Assert.Equal("sat", (Assert.Single p.Outcomes).Verdict)
    Assert.Equal(28, cleanupUnitReceipt.NonVacuity.Length)
    for nv in cleanupUnitReceipt.NonVacuity do
        Assert.Equal("psg-nonvacuity", nv.Stage)
        Assert.Equal("sat", (Assert.Single nv.Outcomes).Verdict)
    Assert.Equal("unsat", (Assert.Single cleanupUnitReceipt.Evidence.Outcomes).Verdict)

    let restoredReleaseOriginProjection =
        { cleanupUnitProjection with
            Declarations = cleanupUnitProjection.Declarations @ [ "resource_origin_20", Fidelity.PSG.ResourceProof.Sort.Integer ]
            ParticipantRoles = cleanupUnitProjection.ParticipantRoles @ [ "origin_20", "resource_origin_20" ]
            Conclusion =
                Fidelity.PSG.ResourceProof.Expr.And(
                    Fidelity.PSG.ResourceProof.conjuncts cleanupUnitProjection.Conclusion
                    @ [ Fidelity.PSG.ResourceProof.Expr.Implies(
                            Fidelity.PSG.ResourceProof.Expr.Variable "resource_nonnull",
                            Fidelity.PSG.ResourceProof.Expr.Equal(
                                Fidelity.PSG.ResourceProof.Expr.Variable "resource_origin_20",
                                Fidelity.PSG.ResourceProof.Expr.Integer 11I)) ]) }
    let restoredReleaseOriginRevision = makeCleanupRevision "resource_cleanup_claim" cleanupUnitModel restoredReleaseOriginProjection
    match Core.ProofDispatch.dischargeSourceWithOverride (fun ob -> if ob.Id = "resource_cleanup_claim" then Some restoredReleaseOriginProjection else None) restoredReleaseOriginRevision None with
    | Ok _ -> failwith "Cleanup projection with restored unconstrained release origin variable was discharged at build time"
    | Error reason ->
        Assert.Equal(
            "psg-nonvacuity proof stage ('resource_cleanup_claim' (resource-cleanup.clef:1:1)): obligation resource_cleanup_claim (resource-cleanup) conclusion ignores participant variables: resource_origin_20",
            reason)

    let cleanupAlign8Model = makeCleanupModel validConversionModel
    let cleanupAlign8Projection = Fidelity.PSG.ResourceProof.ofCleanup cleanupAlign8Model |> good
    let cleanupAlign8Revision = makeCleanupRevision "resource_cleanup_align8_claim" cleanupAlign8Model cleanupAlign8Projection
    let cleanupAlign8Receipt = Core.ProofDispatch.dischargeSource cleanupAlign8Revision None |> good
    Assert.Empty(Fidelity.PSG.ResourceProof.missingParticipantVariables cleanupAlign8Projection)
    Assert.DoesNotContain("resource_origin_20", Fidelity.PSG.ResourceProof.participantVariables cleanupAlign8Projection)
    Assert.Equal(2, cleanupAlign8Receipt.Premises.Length)
    for p in cleanupAlign8Receipt.Premises do
        Assert.Equal("psg-premises", p.Stage)
        Assert.Equal("sat", (Assert.Single p.Outcomes).Verdict)
    Assert.Equal(29, cleanupAlign8Receipt.NonVacuity.Length)
    for nv in cleanupAlign8Receipt.NonVacuity do
        Assert.Equal("psg-nonvacuity", nv.Stage)
        Assert.Equal("sat", (Assert.Single nv.Outcomes).Verdict)
    Assert.Contains(
        Fidelity.PSG.ResourceProof.anchoredNonVacuityQueries "resource_cleanup_align8_claim" cleanupAlign8Projection,
        fun (_, text, _) -> text = "(= (mod resource_payload_offset 8) 0)")
    Assert.Equal("unsat", (Assert.Single cleanupAlign8Receipt.Evidence.Outcomes).Verdict)

    let restoredAlign8ReleaseOriginProjection =
        { cleanupAlign8Projection with
            Declarations = cleanupAlign8Projection.Declarations @ [ "resource_origin_20", Fidelity.PSG.ResourceProof.Sort.Integer ]
            ParticipantRoles = cleanupAlign8Projection.ParticipantRoles @ [ "origin_20", "resource_origin_20" ]
            Conclusion =
                Fidelity.PSG.ResourceProof.Expr.And(
                    Fidelity.PSG.ResourceProof.conjuncts cleanupAlign8Projection.Conclusion
                    @ [ Fidelity.PSG.ResourceProof.Expr.Implies(
                            Fidelity.PSG.ResourceProof.Expr.Variable "resource_nonnull",
                            Fidelity.PSG.ResourceProof.Expr.Equal(
                                Fidelity.PSG.ResourceProof.Expr.Variable "resource_origin_20",
                                Fidelity.PSG.ResourceProof.Expr.Integer 11I)) ]) }
    let restoredAlign8ReleaseOriginRevision =
        makeCleanupRevision "resource_cleanup_align8_claim" cleanupAlign8Model restoredAlign8ReleaseOriginProjection
    match Core.ProofDispatch.dischargeSourceWithOverride (fun ob -> if ob.Id = "resource_cleanup_align8_claim" then Some restoredAlign8ReleaseOriginProjection else None) restoredAlign8ReleaseOriginRevision None with
    | Ok _ -> failwith "Alignment-8 cleanup projection with restored release origin was discharged at build time"
    | Error reason ->
        Assert.Equal(
            "psg-nonvacuity proof stage ('resource_cleanup_align8_claim' (resource-cleanup.clef:1:1)): obligation resource_cleanup_align8_claim (resource-cleanup) conclusion ignores participant variables: resource_origin_20",
            reason)

    let misalignedCleanupAlign8Model = makeCleanupModel misalignedConversionModel
    let misalignedCleanupAlign8Projection = Fidelity.PSG.ResourceProof.ofCleanup misalignedCleanupAlign8Model |> good
    let misalignedCleanupAlign8Revision =
        makeCleanupRevision "resource_cleanup_misaligned_claim" misalignedCleanupAlign8Model misalignedCleanupAlign8Projection
    match Core.ProofDispatch.dischargeSource misalignedCleanupAlign8Revision None with
    | Ok _ -> failwith "Alignment-8 cleanup with a misaligned payload was discharged at build time"
    | Error reason ->
        Assert.Contains("psg proof stage ('resource_cleanup_misaligned_claim' (resource-cleanup.clef:1:1)): Required obligation 'resource_cleanup_misaligned_claim' (resource-cleanup.clef:1:1) was not discharged: sat", reason)

    // Also verify that WitnessArtifacts.validateProof refuses a SourceProofReceipt missing non-vacuity evidence:
    let validRevision =
        snapshotBorrowRevision (Fidelity.PSG.NodeId 101) (Fidelity.PSG.NodeId 102) (Fidelity.PSG.NodeId 103) (Fidelity.PSG.NodeId 104) 2I 3I 1I 3I
    let receipt = Core.ProofDispatch.dischargeSource validRevision None |> good
    let missingNonVacuity =
        Core.Types.WitnessArtifacts.SourceProofReceipt(
            validRevision, receipt.Obligations, receipt.Query, receipt.Evidence, receipt.Premises, [receipt.NonVacuity.Head])
    let scope = Alex.Correspondence.beginWholeGraphWitness validRevision
    let envelope: Core.Types.WitnessArtifacts.ProofEnvelope =
        { Scope = scope; Source = Some missingNonVacuity; Obligations = validRevision.Obligations
          Operations = Alex.Traversal.SMTTransfer.operations validRevision.Obligations |> good
          Text = Alex.Traversal.SMTTransfer.transfer validRevision.Obligations |> good; Mlir = None }
    Assert.Equal(
        Error "Witness proof envelope: PSG conditional discharge lacks exact non-vacuity evidence",
        Core.WitnessArtifacts.validateProof scope envelope)

    // 5. Foreign-result totality and coverage over symbolic hypotheses: per-clause guard over all Conclusion clauses at build time
    let codexConstModel =
        conditionalModel
            (Fidelity.PSG.ForeignResultBound.Constant 0I)
            (Fidelity.PSG.ForeignResultBound.Constant 1I)
            []
            (Fidelity.PSG.ValueRange.Bounded(0I, 10I))
            (Fidelity.PSG.ValueRange.Bounded(0I, 10I))
            (Fidelity.PSG.ValueRange.Bounded(0I, 10I))
    let codexConstRevision = conditionalRevision codexConstModel
    let codexConstReceipt = Core.ProofDispatch.dischargeSource codexConstRevision None |> good
    Assert.Single codexConstReceipt.Premises |> ignore
    Assert.Equal("sat", (Assert.Single (Assert.Single codexConstReceipt.Premises).Outcomes).Verdict)
    Assert.Equal(7, codexConstReceipt.NonVacuity.Length)
    for nv in codexConstReceipt.NonVacuity do
        Assert.Equal("psg-nonvacuity", nv.Stage)
        Assert.Equal("sat", (Assert.Single nv.Outcomes).Verdict)
    Assert.Equal("unsat", (Assert.Single codexConstReceipt.Evidence.Outcomes).Verdict)
    let codexConstScope = Alex.Correspondence.beginWholeGraphWitness codexConstRevision
    let codexConstEnvelope: Core.Types.WitnessArtifacts.ProofEnvelope =
        { Scope = codexConstScope
          Source = Some codexConstReceipt
          Obligations = codexConstRevision.Obligations
          Operations = Alex.Traversal.SMTTransfer.operations codexConstRevision.Obligations |> good
          Text = Alex.Traversal.SMTTransfer.transfer codexConstRevision.Obligations |> good
          Mlir = None }
    let codexConstLowered = Core.ProofDispatch.dischargeMlir codexConstEnvelope None |> good
    Assert.Equal("unsat", (Assert.Single codexConstLowered.Evidence.Outcomes).Verdict)
    let missingTotalityNonVacuity =
        Core.Types.WitnessArtifacts.SourceProofReceipt(
            codexConstRevision,
            codexConstReceipt.Obligations,
            codexConstReceipt.Query,
            codexConstReceipt.Evidence,
            codexConstReceipt.Premises,
            codexConstReceipt.NonVacuity |> List.skip 3)
    Assert.Equal(
        Error "Witness proof envelope: PSG conditional discharge lacks exact non-vacuity evidence",
        Core.WitnessArtifacts.validateProof codexConstScope { codexConstEnvelope with Source = Some missingTotalityNonVacuity; Mlir = Some codexConstLowered })

    let narrowDestModel =
        conditionalModel
            (Fidelity.PSG.ForeignResultBound.Constant 0I)
            (Fidelity.PSG.ForeignResultBound.Constant 10I)
            []
            (Fidelity.PSG.ValueRange.Bounded(0I, 10I))
            (Fidelity.PSG.ValueRange.Bounded(0I, 5I))
            (Fidelity.PSG.ValueRange.Bounded(0I, 10I))
    match Core.ProofDispatch.dischargeSource (conditionalRevision narrowDestModel) None with
    | Ok _ -> failwith "A foreign result coverage model exceeding destination bounds was discharged at build time"
    | Error reason ->
        Assert.Contains("psg proof stage ('foreign_read_result' (conditional-proof.clef:7:3)): Required obligation 'foreign_read_result' (conditional-proof.clef:7:3) was not discharged: sat", reason)

    let partialTupleModel =
        conditionalModel
            (Fidelity.PSG.ForeignResultBound.Constant 1I)
            (Fidelity.PSG.ForeignResultBound.Argument 0)
            [ 0, Fidelity.PSG.ValueRange.Bounded(0I, 2I) ]
            (Fidelity.PSG.ValueRange.Bounded(1I, 2I))
            (Fidelity.PSG.ValueRange.Bounded(1I, 2I))
            (Fidelity.PSG.ValueRange.Bounded(0I, 10I))
    match Core.ProofDispatch.dischargeSource (conditionalRevision partialTupleModel) None with
    | Ok _ -> failwith "A foreign result coverage model with partial-tuple totality failure was discharged at build time"
    | Error reason ->
        Assert.Contains("psg proof stage ('foreign_read_result' (conditional-proof.clef:7:3)): Required obligation 'foreign_read_result' (conditional-proof.clef:7:3) was not discharged: sat", reason)

let private witnessedConditionalOptionalFixtures =
    [ false; true ]
    |> List.map (fun reverse ->
        reverse,
        lazy (
            let armExpr =
                if reverse then
                    "if present then None else Some (FnPtr.ofFunction callback)"
                else
                    "if present then Some (FnPtr.ofFunction callback) else None"
            let body =
                "    let run (present: bool) =\n"
                + "        receive (" + armExpr + ")\n"
                + "    run true\n"
                + "    run false\n"
                + "    0"
            publishedOptionalProgram true false true (Some body) |> witnessOptional))
    |> Map.ofList

[<Theory>]
[<InlineData(false)>]
[<InlineData(true)>]
let ``conditional optional callback witnesses paired arms realizes llvm select and prepares paired artifact plans`` reverse =
    let input, source = witnessedConditionalOptionalFixtures[reverse].Value
    Assert.Equal(NeedsTargetRealization, input.Text)
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let _, _, choice =
        revision.Emission.Boundary.Calls.Values
        |> Seq.collect (fun call -> call.Arguments |> List.choose (fun operand -> operand.OptionalEntry |> Option.map (fun account -> call, operand, account)))
        |> Assert.Single
    let selection, presentSourceArm, absentSourceArm =
        match choice with
        | Fidelity.PSG.BoundaryOptionalEntryChoice.Conditional(sel, _, whenTrueArm, whenFalseArm) ->
            if not reverse then sel, whenTrueArm, whenFalseArm else sel, whenFalseArm, whenTrueArm
        | Fidelity.PSG.BoundaryOptionalEntryChoice.Direct _ -> failwith "Expected a conditional optional-entry account."
    Assert.Equal(1, presentSourceArm.CaseOrdinal)
    Assert.Equal(0, absentSourceArm.CaseOrdinal)
    let presentIdentity = revision.CurrentClaims[presentSourceArm.Obligation].Id
    let absentIdentity = revision.CurrentClaims[absentSourceArm.Obligation].Id
    let consumed = Core.WitnessArtifacts.finalizeConsumedProofs catalog |> good |> Map.toList |> List.collect snd
    let presentConsumed = consumed |> List.filter (fun row -> row.Claim.Identity = presentIdentity) |> Assert.Single
    let absentConsumed = consumed |> List.filter (fun row -> row.Claim.Identity = absentIdentity) |> Assert.Single
    Assert.False presentConsumed.Claim.Reusable
    Assert.False absentConsumed.Claim.Reusable
    Assert.Equal(Some "receiving-test", presentConsumed.Claim.HypothesisIdentity)
    Assert.Equal(Some "receiving-absence", absentConsumed.Claim.HypothesisIdentity)
    let slot =
        input.Operations
        |> OperationStructure.flatten
        |> List.choose (function OptionalEntryCall(_, _, [slot], _) -> Some slot | _ -> None)
        |> Assert.Single
    match slot.Choice with
    | OptionalEntrySlotChoice.Conditional(actualSelection, _, whenTrue, whenFalse) ->
        Assert.Equal(selection, actualSelection)
        let presentArm, absentArm = if not reverse then whenTrue, whenFalse else whenFalse, whenTrue
        Assert.Equal(1, presentArm.CaseOrdinal)
        Assert.Equal(0, absentArm.CaseOrdinal)
        Assert.True presentArm.Code.IsSome
        Assert.True absentArm.Code.IsNone
    | OptionalEntrySlotChoice.Direct _ -> failwith "Expected conditional witnessed slot."
    let targetText = BackEnd.LLVM.Lowering.renderTargetModule (optionalTargetContext ()) input input.Operations |> good
    Assert.Contains("builtin.unrealized_conversion_cast", targetText)
    Assert.Contains("llvm.mlir.zero : !llvm.ptr", targetText)
    Assert.Contains("arith.constant 1 :", targetText)
    Assert.Contains("arith.cmpi eq,", targetText)
    Assert.Contains("llvm.select", targetText)
    Assert.Contains("llvm.call @consume_callback", targetText)
    let callbacks, absences = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries input |> good
    Assert.Single callbacks |> ignore
    Assert.Single absences |> ignore
    let memory =
        (callbacks |> List.collect BackEnd.LLVM.EnvironmentArtifacts.closedCallbackMemory)
        @ (absences |> List.collect BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceMemory)
        |> List.distinct
    let actualMemory =
        input.Operations
        |> OperationStructure.flatten
        |> List.choose (function MLIROp.MemRefOp op -> Some op | _ -> None)
    Assert.Equal(8, memory.Length)
    Assert.Equal<MemRefOp list>(List.sort actualMemory, List.sort memory)
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims
        input
        source
        (BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls callbacks)
        (BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls absences)
    |> good
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

[<Theory>]
[<InlineData("present-case", "the optional slot changed its exact case, citizen, Option operand or canonical closed code")>]
[<InlineData("absent-case", "the optional slot changed its exact case, citizen, Option operand or canonical closed code")>]
[<InlineData("present-no-code", "the optional slot code presence differs from its exact case and source-plan body")>]
[<InlineData("absent-with-code", "the optional slot code presence differs from its exact case and source-plan body")>]
[<InlineData("flipped-direction", "the optional slot changed its exact case, citizen, Option operand or canonical closed code")>]
[<InlineData("altered-selection", "the conditional optional slot changed its exact selection or tag carrier")>]
let ``conditional optional renderer fault injection refuses altered arm case code or direction`` defect expectedReason =
    let input, _ = witnessedConditionalOptionalFixtures[false].Value
    let operation =
        input.Operations
        |> OperationStructure.flatten
        |> List.choose (function
            | OptionalEntryCall(site, arguments, slots, results) ->
                let slots =
                    slots
                    |> List.map (fun slot ->
                        match slot.Choice with
                        | OptionalEntrySlotChoice.Conditional(actualSelection, tag, whenTrue, whenFalse) ->
                            let altered =
                                match defect with
                                | "present-case" ->
                                    OptionalEntrySlotChoice.Conditional(actualSelection, tag, { whenTrue with CaseOrdinal = 0 }, whenFalse)
                                | "absent-case" ->
                                    OptionalEntrySlotChoice.Conditional(actualSelection, tag, whenTrue, { whenFalse with CaseOrdinal = 1 })
                                | "present-no-code" ->
                                    OptionalEntrySlotChoice.Conditional(actualSelection, tag, { whenTrue with Code = None }, whenFalse)
                                | "absent-with-code" ->
                                    OptionalEntrySlotChoice.Conditional(actualSelection, tag, whenTrue, { whenFalse with Code = whenTrue.Code })
                                | "flipped-direction" ->
                                    OptionalEntrySlotChoice.Conditional(actualSelection, tag, whenFalse, whenTrue)
                                | "altered-selection" ->
                                    OptionalEntrySlotChoice.Conditional(Fidelity.PSG.NodeId 999999, tag, whenTrue, whenFalse)
                                | _ -> failwith "Unknown conditional renderer negative control"
                            { slot with Choice = altered }
                        | _ -> slot)
                Some(OptionalEntryCall(site, arguments, slots, results))
            | _ -> None)
        |> Assert.Single
    let changed = { input with Operations = [ operation ] }
    match BackEnd.LLVM.Lowering.optionalEntryRenderer (optionalTargetContext ()) changed operation with
    | Error errorMsg ->
        Assert.Contains(expectedReason, errorMsg)
    | Ok _ -> failwith "Expected optionalEntryRenderer to reject altered conditional optional operation"

[<Theory>]
[<InlineData("flip-some-tag", "Optional callback token changed its exact allocation, tag, view, offset, extent, aligned store or branch yield.")>]
[<InlineData("flip-none-tag", "Optional absence token changed its exact allocation, tag, view, offset, extent, aligned store or branch yield.")>]
[<InlineData("duplicate-tag-load", "Conditional optional-entry tag read changed its exact cast, zero index, aligned load or width adaptation.")>]
[<InlineData("escape-selected", "token has an extra or unsupported typed use, redefinition or escape.")>]
[<InlineData("wrong-code-symbol", "Conditional optional-entry callback lost its exact caller-local closed code constant.")>]
let ``conditional optional preparation fault injection refuses altered branch tag duplicate read or escaped token`` defect expectedReason =
    let input, _ = witnessedConditionalOptionalFixtures[false].Value
    let catalog = input.Catalog.Value
    let revision = Alex.Correspondence.graph catalog.Scope
    let tagProjection, someArm, noneArm =
        revision.Emission.Boundary.Calls.Values
        |> Seq.collect (fun call ->
            call.Arguments
            |> List.choose (fun op ->
                match op.OptionalEntry with
                | Some (Fidelity.PSG.BoundaryOptionalEntryChoice.Conditional(_, tagProj, wt, wf)) -> Some(tagProj, wt, wf)
                | _ -> None))
        |> Assert.Single
    let (Fidelity.PSG.NodeId someConstruction) = someArm.Construction
    let (Fidelity.PSG.NodeId noneConstruction) = noneArm.Construction
    let (Fidelity.PSG.NodeId tagNode) = tagProjection
    let appendEscape body =
        let selectedToken =
            body
            |> List.choose (function OptionalEntryCall(_, [actual], _, _) -> Some actual | _ -> None)
        if defect = "escape-selected" && not selectedToken.IsEmpty then
            body @ [ MLIROp.FuncOp(FuncCall([], "unaccounted-conditional-token-use", selectedToken)) ]
        else
            body
    let rec rewriteOp operation =
        match operation with
        | MLIROp.FuncOp(FuncDef(name, parameters, results, body, visibility)) ->
            [ MLIROp.FuncOp(FuncDef(name, parameters, results, body |> List.collect rewriteBody |> appendEscape, visibility)) ]
        | MLIROp.NoUnwindFunction(FuncDef(name, parameters, results, body, visibility)) ->
            [ MLIROp.NoUnwindFunction(FuncDef(name, parameters, results, body |> List.collect rewriteBody |> appendEscape, visibility)) ]
        | other -> [ other ]
    and rewriteBody operation =
        match operation with
        | MLIROp.SCFOp(SCFOp.If(pred, thenOps, Some elseOps, resTy)) ->
            let alterBranch targetNode newVal ops =
                ops
                |> List.map (function
                    | MLIROp.ArithOp(ArithOp.ConstI(V(node, 1), _, ty)) when node = targetNode ->
                        MLIROp.ArithOp(ArithOp.ConstI(V(node, 1), newVal, ty))
                    | op -> op)
            let thenOps = if defect = "flip-some-tag" then alterBranch someConstruction 0I thenOps else thenOps
            let elseOps = if defect = "flip-none-tag" then alterBranch noneConstruction 1I elseOps else elseOps
            [ MLIROp.SCFOp(SCFOp.If(pred, thenOps, Some elseOps, resTy)) ]
        | MLIROp.MemRefOp(MemRefOp.LoadAligned(V(node, _), _, _, _, _, _)) as loadOp
            when node = tagNode && defect = "duplicate-tag-load" ->
            [ loadOp; loadOp ]
        | MLIROp.FuncOp(FuncConstant(ssa, symbol, sigTy)) when defect = "wrong-code-symbol" ->
            [ MLIROp.FuncOp(FuncConstant(ssa, symbol + "_lookalike", sigTy)) ]
        | other -> rewriteOp other
    let units =
        catalog.Units
        |> List.map (fun u ->
            { u with
                Definitions =
                    u.Definitions
                    |> List.map (fun d -> { d with Operation = rewriteOp d.Operation |> List.exactlyOne }) })
    let changed =
        { input with
            Operations = input.Operations |> List.collect rewriteOp
            Catalog = Some { catalog with Units = units } }
    match BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries changed with
    | Error msg -> Assert.Contains(expectedReason, msg)
    | Ok _ -> failwith "Expected prepareOptionalEntries to fail"
    match BackEnd.LLVM.ArtifactProof.prepare changed with
    | Error msg ->
        Assert.True(msg.Contains(expectedReason, StringComparison.Ordinal) || msg.Contains("Witness artifact catalog:", StringComparison.Ordinal), msg)
    | Ok _ -> failwithf "Conditional negative control '%s' acquired an artifact plan." defect

let private conditionalOptionalComponentImage () =
    let input, source = witnessedConditionalOptionalFixtures[false].Value
    let callbacks, absences = BackEnd.LLVM.EnvironmentArtifacts.prepareOptionalEntries input |> good
    let _, _, symbol, call = BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls callbacks |> Assert.Single
    let byteTy: BackEnd.LLVM.EnvironmentLLVM.MemoryType = { Kind = 8; IntegerBits = Some 8; Spelling = "i8" }
    let int64Ty: BackEnd.LLVM.EnvironmentLLVM.MemoryType = { Kind = 8; IntegerBits = Some 64; Spelling = "i64" }
    let boolTy: BackEnd.LLVM.EnvironmentLLVM.MemoryType = { Kind = 8; IntegerBits = Some 1; Spelling = "i1" }
    let ptrTy: BackEnd.LLVM.EnvironmentLLVM.MemoryType = { Kind = 12; IntegerBits = None; Spelling = "ptr" }
    let voidTy: BackEnd.LLVM.EnvironmentLLVM.MemoryType = { Kind = 0; IntegerBits = None; Spelling = "void" }
    let mallocSig: BackEnd.LLVM.EnvironmentLLVM.CallSignature =
        { Parameters = [ int64Ty ]; Result = ptrTy; CallingConvention = 0u; Variadic = false }
    let mkInstBlock block index opcode bits alignment operands callee callTarget comparison callSig : BackEnd.LLVM.EnvironmentLLVM.Instruction =
        { Index = index
          Block = block
          Opcode = opcode
          Bits = bits
          Alignment = alignment
          Operands = operands
          Callee = callee
          CallTarget = callTarget
          BranchCondition = None
          PhiIncoming = []
          MemoryType = if opcode = 26 || opcode = 27 || opcode = 28 then Some byteTy else None
          AddressSpace = if opcode = 26 || opcode = 27 || opcode = 28 then Some 0u else None
          InBounds = None
          Comparison = comparison
          CallSignature = callSig }
    let mkInst index opcode bits alignment operands callee callTarget comparison callSig =
        mkInstBlock 3 index opcode bits alignment operands callee callTarget comparison callSig
    let mkMemrefDescriptor ptrOp =
        BackEnd.LLVM.EnvironmentLLVM.Insert(
            BackEnd.LLVM.EnvironmentLLVM.Insert(
                BackEnd.LLVM.EnvironmentLLVM.Insert(
                    BackEnd.LLVM.EnvironmentLLVM.Insert(
                        BackEnd.LLVM.EnvironmentLLVM.Insert(BackEnd.LLVM.EnvironmentLLVM.Unknown, ptrOp, [ 0 ]),
                        ptrOp,
                        [ 1 ]),
                    BackEnd.LLVM.EnvironmentLLVM.Integer(64, 0L),
                    [ 2 ]),
                BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L),
                [ 3; 0 ]),
            BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L),
            [ 4; 0 ])
    let br0 =
        { mkInstBlock 0 0 2 0 0 [] None None None None with
            BranchCondition = Some(BackEnd.LLVM.EnvironmentLLVM.Parameter 0) }
    let mallocSome =
        mkInstBlock 1 1 45 0 0 [ BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L) ] (Some "malloc") (Some(BackEnd.LLVM.EnvironmentLLVM.Global "malloc")) None (Some mallocSig)
    let storeSome =
        mkInstBlock 1 2 28 8 1 [ BackEnd.LLVM.EnvironmentLLVM.Integer(8, 1L); BackEnd.LLVM.EnvironmentLLVM.Computed 1 ] None None None None
    let br1 = mkInstBlock 1 3 2 0 0 [] None None None None
    let mallocNone =
        mkInstBlock 2 4 45 0 0 [ BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L) ] (Some "malloc") (Some(BackEnd.LLVM.EnvironmentLLVM.Global "malloc")) None (Some mallocSig)
    let storeNone =
        mkInstBlock 2 5 28 8 1 [ BackEnd.LLVM.EnvironmentLLVM.Integer(8, 0L); BackEnd.LLVM.EnvironmentLLVM.Computed 4 ] None None None None
    let br2 = mkInstBlock 2 6 2 0 0 [] None None None None
    let phiInst =
        { mkInst 7 44 0 0 [] None None None None with
            PhiIncoming =
                [ { Value = mkMemrefDescriptor (BackEnd.LLVM.EnvironmentLLVM.Computed 1); Predecessor = 1 }
                  { Value = mkMemrefDescriptor (BackEnd.LLVM.EnvironmentLLVM.Computed 4); Predecessor = 2 } ] }
    let loadInst = mkInst 9 27 8 1 [ BackEnd.LLVM.EnvironmentLLVM.Extract(BackEnd.LLVM.EnvironmentLLVM.Computed 7, [ 1 ]) ] None None None None
    let zextInst = mkInst 10 31 64 0 [ BackEnd.LLVM.EnvironmentLLVM.Computed 9 ] None None None None
    let icmpInst =
        mkInst
            11
            42
            1
            0
            [ BackEnd.LLVM.EnvironmentLLVM.Computed 10; BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L) ]
            None
            None
            (Some 32)
            None
    let selectInst =
        mkInst
            12
            46
            0
            0
            [ BackEnd.LLVM.EnvironmentLLVM.Computed 11
              BackEnd.LLVM.EnvironmentLLVM.Global symbol
              BackEnd.LLVM.EnvironmentLLVM.NullPointer ]
            None
            None
            None
            None
    let callSig: BackEnd.LLVM.EnvironmentLLVM.CallSignature =
        { Parameters = [ ptrTy ]; Result = voidTy; CallingConvention = 0u; Variadic = false }
    let recvInst =
        mkInst
            13
            45
            0
            0
            [ BackEnd.LLVM.EnvironmentLLVM.Computed 12 ]
            (Some call.Receiver)
            (Some(BackEnd.LLVM.EnvironmentLLVM.Global call.Receiver))
            None
            (Some callSig)
    let retInst = mkInst 14 1 0 0 [] None None None None
    let prefixInsts = [ br0; mallocSome; storeSome; br1; mallocNone; storeNone; br2; phiInst ]
    let mkFn name (parameters: BackEnd.LLVM.EnvironmentLLVM.MemoryType list) result (instructions: BackEnd.LLVM.EnvironmentLLVM.Instruction list) : BackEnd.LLVM.EnvironmentLLVM.Function =
        let controlFlow =
            instructions
            |> List.groupBy _.Block
            |> List.sortBy fst
            |> List.map (fun (blockId, blockRows) ->
                let ordered = blockRows |> List.sortBy _.Index
                let successors =
                    match blockId with
                    | 0 -> [ 1; 2 ]
                    | 1 | 2 -> [ 3 ]
                    | _ -> []
                { Index = blockId
                  Instructions = ordered |> List.map _.Index
                  Terminator = (List.last ordered).Index
                  Successors = successors } : BackEnd.LLVM.EnvironmentLLVM.Block)
        { Symbol = name
          ParameterCount = parameters.Length
          Parameters = parameters
          Result = result
          CallingConvention = 0u
          Variadic = false
          Blocks = max 1 controlFlow.Length
          Instructions = instructions
          ControlFlow = controlFlow }
    let imageWith callerInsts : BackEnd.LLVM.EnvironmentLLVM.Image =
        { Sha256 = "conditional-optional-component-image"
          TargetTriple = "x86_64-unknown-linux-gnu"
          DataLayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
          Functions = [ mkFn symbol [ int64Ty ] int64Ty []; mkFn call.Caller [ boolTy ] voidTy callerInsts ]
          GlobalReferences = []
          ByteGlobals = []
          PointerGlobals = []
          StructureLayouts = []
          RequestedResourceLayouts = [] }
    input, source, callbacks, absences, symbol, call, boolTy, ptrTy, voidTy, mkInst, prefixInsts, loadInst, zextInst, icmpInst, selectInst, recvInst, retInst, imageWith

[<Fact>]
let ``conditional optional census fault injection refuses unpaired or mismatched conversion and observed rows`` () =
    let input, source, callbacks, absences, _, _, _, _, _, _, prefixInsts, loadInst, zextInst, icmpInst, selectInst, recvInst, retInst, imageWith =
        conditionalOptionalComponentImage ()
    let cbRows = BackEnd.LLVM.EnvironmentArtifacts.closedCallbackCalls callbacks
    let absRows = BackEnd.LLVM.EnvironmentArtifacts.optionalAbsenceCalls absences
    match BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source cbRows [] with
    | Error reason -> Assert.Contains("remains target-pending", reason)
    | Ok () -> failwith "Conditional optional conversion census accepted missing absence row."
    match BackEnd.LLVM.ArtifactProof.validateOptionalEntryConversionClaims input source [] absRows with
    | Error reason -> Assert.Contains("remains target-pending", reason)
    | Ok () -> failwith "Conditional optional conversion census accepted missing callback row."
    let cbObserved, absObserved =
        BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalEntriesImage
            (imageWith (prefixInsts @ [ loadInst; zextInst; icmpInst; selectInst; recvInst; retInst ]))
            callbacks
            absences
        |> good
    let cbObsList = Array.toList cbObserved
    let absObsList = Array.toList absObserved
    BackEnd.LLVM.ArtifactProof.validateOptionalEntryObservedClaims
        source
        cbRows
        cbObsList
        cbObsList
        absRows
        absObsList
        absObsList
    |> good
    match
        BackEnd.LLVM.ArtifactProof.validateOptionalEntryObservedClaims
            source
            cbRows
            cbObsList
            []
            absRows
            absObsList
            absObsList
    with
    | Error reason -> Assert.Contains("remains target-pending", reason)
    | Ok () -> failwith "Conditional optional observed census accepted missing callback evidence."
    match
        BackEnd.LLVM.ArtifactProof.validateOptionalEntryObservedClaims
            source
            cbRows
            cbObsList
            cbObsList
            absRows
            absObsList
            []
    with
    | Error reason -> Assert.Contains("Observed conditional Some conversion lacks its paired absence row", reason)
    | Ok () -> failwith "Conditional optional observed census accepted missing absence evidence."
    let shiftedAbs =
        absObsList
        |> List.map (fun ev -> { ev with Call = { ev.Call with Position = ev.Call.Position + 1 } })
    match
        BackEnd.LLVM.ArtifactProof.validateOptionalEntryObservedClaims
            source
            cbRows
            cbObsList
            cbObsList
            absRows
            shiftedAbs
            shiftedAbs
    with
    | Error reason -> Assert.Contains("Observed conditional Some conversion disagrees with its paired absence row", reason)
    | Ok () -> failwith "Conditional optional observed census accepted split call positions."

[<Theory>]
[<InlineData("valid", "")>]
[<InlineData("valid-folded-icmp", "")>]
[<InlineData("direct-global", "Conditional optional-entry operand is not a lowered select instruction.")>]
[<InlineData("direct-null", "Conditional optional-entry operand is not a lowered select instruction.")>]
[<InlineData("swapped-select-arms", "Conditional optional-entry lowered select changed its condition, retained code symbol or null arm.")>]
[<InlineData("wrong-icmp-predicate", "Conditional optional-entry lowered tag comparison is not an i1 equality check against tag 1.")>]
[<InlineData("wrong-icmp-constant", "Conditional optional-entry lowered tag comparison does not compare against constant 1.")>]
[<InlineData("wrong-load-width", "Conditional optional-entry lowered tag load changed its byte width or alignment.")>]
[<InlineData("wrong-zext-opcode", "Conditional optional-entry lowered tag adaptation is not an unsigned extension from i8.")>]
[<InlineData("missing-tag-store", "Conditional optional-entry branch lacks a unique tag store for its token allocation.")>]
[<InlineData("duplicate-branch-tag", "Conditional optional-entry branch tag stores do not witness distinct Some (1) and None (0) cases.")>]
[<InlineData("redirected-load-slot", "Conditional optional-entry lowered tag load is not bound to conditional token phi storage.")>]
[<InlineData("redirected-load-offset", "Conditional optional-entry lowered tag load reads an offset or foreign pointer.")>]
[<InlineData("memset-tag-overwrite", "Conditional optional-entry branch token allocation has an unaccounted write, conversion or escape.")>]
[<InlineData("store-tag-pointer-escape", "Conditional optional-entry branch token allocation has an unaccounted write, conversion or escape.")>]
[<InlineData("ptrtoint-tag-escape", "Conditional optional-entry lowered tag phi has an unaccounted write, conversion or escape.")>]
[<InlineData("extra-select-use", "Conditional optional-entry lowered select result has an unaccounted use.")>]
[<InlineData("extra-code-use", "Closed callback code address has an unaccounted lowered use.")>]
let ``conditional optional bitcode observer verifies lowered select and refuses lowered fault injections`` defect expectedReason =
    let _, _, callbacks, absences, symbol, call, _, ptrTy, voidTy, mkInst, prefixInsts, loadInst, zextInst, icmpInst, selectInst, recvInst, retInst, imageWith =
        conditionalOptionalComponentImage ()
    let callerInsts =
        match defect with
        | "valid" -> prefixInsts @ [ loadInst; zextInst; icmpInst; selectInst; recvInst; retInst ]
        | "valid-folded-icmp" ->
            let directIcmp =
                { icmpInst with
                    Operands = [ BackEnd.LLVM.EnvironmentLLVM.Computed 9; BackEnd.LLVM.EnvironmentLLVM.Integer(8, 1L) ] }
            prefixInsts @ [ loadInst; directIcmp; selectInst; recvInst; retInst ]
        | "direct-global" ->
            prefixInsts @ [ loadInst; zextInst; icmpInst; selectInst; { recvInst with Operands = [ BackEnd.LLVM.EnvironmentLLVM.Global symbol ] }; retInst ]
        | "direct-null" ->
            prefixInsts @ [ loadInst; zextInst; icmpInst; selectInst; { recvInst with Operands = [ BackEnd.LLVM.EnvironmentLLVM.NullPointer ] }; retInst ]
        | "swapped-select-arms" ->
            let swapped =
                { selectInst with
                    Operands =
                        [ BackEnd.LLVM.EnvironmentLLVM.Computed 11
                          BackEnd.LLVM.EnvironmentLLVM.NullPointer
                          BackEnd.LLVM.EnvironmentLLVM.Global symbol ] }
            prefixInsts @ [ loadInst; zextInst; icmpInst; swapped; recvInst; retInst ]
        | "wrong-icmp-predicate" ->
            prefixInsts @ [ loadInst; zextInst; { icmpInst with Comparison = Some 33 }; selectInst; recvInst; retInst ]
        | "wrong-icmp-constant" ->
            let wrongConst =
                { icmpInst with
                    Operands = [ BackEnd.LLVM.EnvironmentLLVM.Computed 10; BackEnd.LLVM.EnvironmentLLVM.Integer(64, 0L) ] }
            prefixInsts @ [ loadInst; zextInst; wrongConst; selectInst; recvInst; retInst ]
        | "wrong-load-width" ->
            prefixInsts @ [ { loadInst with Bits = 32 }; zextInst; icmpInst; selectInst; recvInst; retInst ]
        | "wrong-zext-opcode" ->
            prefixInsts @ [ loadInst; { zextInst with Opcode = 32 }; icmpInst; selectInst; recvInst; retInst ]
        | "missing-tag-store" ->
            let withoutStore = prefixInsts |> List.filter (fun row -> row.Index <> 2)
            withoutStore @ [ loadInst; zextInst; icmpInst; selectInst; recvInst; retInst ]
        | "duplicate-branch-tag" ->
            let overwrittenPrefix =
                prefixInsts
                |> List.map (fun row ->
                    if row.Index = 2 then
                        { row with Operands = [ BackEnd.LLVM.EnvironmentLLVM.Integer(8, 0L); BackEnd.LLVM.EnvironmentLLVM.Computed 1 ] }
                    else
                        row)
            overwrittenPrefix @ [ loadInst; zextInst; icmpInst; selectInst; recvInst; retInst ]
        | "redirected-load-slot" ->
            let unrelatedAlloca = mkInst 8 26 0 1 [ BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L) ] None None None None
            let redirectedLoad = { loadInst with Operands = [ BackEnd.LLVM.EnvironmentLLVM.Computed 8 ] }
            prefixInsts @ [ unrelatedAlloca; redirectedLoad; zextInst; icmpInst; selectInst; recvInst; retInst ]
        | "redirected-load-offset" ->
            let offsetGep =
                mkInst
                    8
                    29
                    0
                    0
                    [ BackEnd.LLVM.EnvironmentLLVM.Extract(BackEnd.LLVM.EnvironmentLLVM.Computed 7, [ 1 ])
                      BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L) ]
                    None
                    None
                    None
                    None
            let redirectedLoad = { loadInst with Operands = [ BackEnd.LLVM.EnvironmentLLVM.Computed 8 ] }
            prefixInsts @ [ offsetGep; redirectedLoad; zextInst; icmpInst; selectInst; recvInst; retInst ]
        | "memset-tag-overwrite" ->
            let prefixWithLateBr =
                prefixInsts |> List.map (fun row -> if row.Index = 3 then { row with Index = 20 } else row)
            let memsetCall =
                { mkInst
                    8
                    45
                    0
                    0
                    [ BackEnd.LLVM.EnvironmentLLVM.Computed 1
                      BackEnd.LLVM.EnvironmentLLVM.Integer(8, 0L)
                      BackEnd.LLVM.EnvironmentLLVM.Integer(64, 1L)
                      BackEnd.LLVM.EnvironmentLLVM.Integer(1, 0L) ]
                    (Some "llvm.memset.p0.i64")
                    (Some(BackEnd.LLVM.EnvironmentLLVM.Global "llvm.memset.p0.i64"))
                    None
                    None with
                    Block = 1 }
            prefixWithLateBr @ [ memsetCall; loadInst; zextInst; icmpInst; selectInst; recvInst; retInst ]
        | "store-tag-pointer-escape" ->
            let prefixWithLateBr =
                prefixInsts |> List.map (fun row -> if row.Index = 3 then { row with Index = 20 } else row)
            let escapeStore =
                { mkInst
                    8
                    28
                    64
                    8
                    [ BackEnd.LLVM.EnvironmentLLVM.Computed 1; BackEnd.LLVM.EnvironmentLLVM.Global "escape_slot" ]
                    None
                    None
                    None
                    None with
                    Block = 1 }
            prefixWithLateBr @ [ escapeStore; loadInst; zextInst; icmpInst; selectInst; recvInst; retInst ]
        | "ptrtoint-tag-escape" ->
            let escapeCast =
                mkInst
                    8
                    39
                    64
                    0
                    [ BackEnd.LLVM.EnvironmentLLVM.Extract(BackEnd.LLVM.EnvironmentLLVM.Computed 7, [ 1 ]) ]
                    None
                    None
                    None
                    None
            prefixInsts @ [ escapeCast; loadInst; zextInst; icmpInst; selectInst; recvInst; retInst ]
        | "extra-select-use" ->
            let extra =
                mkInst
                    15
                    42
                    1
                    0
                    [ BackEnd.LLVM.EnvironmentLLVM.Computed 12; BackEnd.LLVM.EnvironmentLLVM.NullPointer ]
                    None
                    None
                    (Some 32)
                    None
            prefixInsts @ [ loadInst; zextInst; icmpInst; selectInst; recvInst; extra; retInst ]
        | "extra-code-use" ->
            let extraSig: BackEnd.LLVM.EnvironmentLLVM.CallSignature =
                { Parameters = [ ptrTy ]; Result = voidTy; CallingConvention = 0u; Variadic = false }
            let extra =
                mkInst
                    15
                    45
                    0
                    0
                    [ BackEnd.LLVM.EnvironmentLLVM.Global symbol ]
                    (Some "unaccounted_sink")
                    (Some(BackEnd.LLVM.EnvironmentLLVM.Global "unaccounted_sink"))
                    None
                    (Some extraSig)
            prefixInsts @ [ loadInst; zextInst; icmpInst; selectInst; recvInst; extra; retInst ]
        | _ -> failwith "Unknown conditional bitcode observer control"
    let image = imageWith callerInsts
    if defect.StartsWith("valid", StringComparison.Ordinal) then
        let cbEv, absEv = BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalEntriesImage image callbacks absences |> good
        let cbSingle = Assert.Single cbEv
        let absSingle = Assert.Single absEv
        let expectedPos = (callerInsts |> List.find (fun row -> row.Opcode = 45 && row.Callee = Some call.Receiver)).Index
        Assert.Equal(expectedPos, (Assert.Single cbSingle.Calls).Position)
        Assert.Equal(expectedPos, absSingle.Call.Position)
    else
        match BackEnd.LLVM.EnvironmentArtifacts.verifyOptionalEntriesImage image callbacks absences with
        | Error msg -> Assert.Contains(expectedReason, msg)
        | Ok _ -> failwith "Expected verifyOptionalEntriesImage to fail"

[<Fact>]
let ``conditional optional callback compiles links proves ELF receipt and executes forward reversed and single-eval predicates`` () =
    let directory = temporary "conditional-optional-e2e"
    try
        let runtimeObservationLlvmIr =
            String.concat "\n" [
                "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\""
                "target triple = \"x86_64-unknown-linux-gnu\""
                ""
                "@predicate_evals = internal global i64 0, align 8"
                "@callback_invocations = internal global i64 0, align 8"
                ""
                "define i64 @step_predicate(i64 %flag) nounwind {"
                "entry:"
                "  %prev = load i64, ptr @predicate_evals, align 8"
                "  %next = add nsw i64 %prev, 1"
                "  store i64 %next, ptr @predicate_evals, align 8"
                "  ret i64 %flag"
                "}"
                ""
                "define i64 @read_predicate_evals() nounwind {"
                "entry:"
                "  %cur = load i64, ptr @predicate_evals, align 8"
                "  ret i64 %cur"
                "}"
                ""
                "define i64 @read_callback_invocations() nounwind {"
                "entry:"
                "  %cur = load i64, ptr @callback_invocations, align 8"
                "  ret i64 %cur"
                "}"
                ""
                "define i32 @call_optional(ptr %callback) nounwind {"
                "entry:"
                "  %has_callback = icmp ne ptr %callback, null"
                "  br i1 %has_callback, label %invoke, label %done"
                ""
                "invoke:"
                "  %prev = load i64, ptr @callback_invocations, align 8"
                "  %next = add nsw i64 %prev, 1"
                "  store i64 %next, ptr @callback_invocations, align 8"
                "  call void %callback()"
                "  br label %done"
                ""
                "done:"
                "  %res = select i1 %has_callback, i32 1, i32 0"
                "  ret i32 %res"
                "}"
                ""
                "define i32 @call_optional_reverse(ptr %callback) nounwind {"
                "entry:"
                "  %has_callback = icmp ne ptr %callback, null"
                "  br i1 %has_callback, label %invoke, label %done"
                ""
                "invoke:"
                "  %prev = load i64, ptr @callback_invocations, align 8"
                "  %next = add nsw i64 %prev, 1"
                "  store i64 %next, ptr @callback_invocations, align 8"
                "  %ignored = call i64 %callback(i64 0)"
                "  br label %done"
                ""
                "done:"
                "  %res = select i1 %has_callback, i32 1, i32 0"
                "  ret i32 %res"
                "}"
                ""
            ]
        let archiveReceipt =
            Fixtures.buildManifestArchive
                (Path.Combine(directory, "native"))
                "libcall_optional.a"
                "optional.o"
                [ "call_optional"; "call_optional_reverse"; "step_predicate"; "read_predicate_evals"; "read_callback_invocations" ]
                runtimeObservationLlvmIr
        let sourceLabel = archiveReceipt.SourcePath.Replace('\\', '/')
        let writeAuthorityPath = Path.Combine(directory, "write-authority.clef")
        let loadingAuthorityPath = Path.Combine(directory, "loading-authority.clef")
        let typesPath = Path.Combine(directory, "Types.clef")
        let bindingsPath = Path.Combine(directory, "OptionalNative.clef")
        let mainPath = Path.Combine(directory, "Main.clef")
        File.WriteAllText(writeAuthorityPath, Fixtures.writeAuthoritySource)
        File.WriteAllText(
            loadingAuthorityPath,
            String.concat "\n" [
                "module OptionalNativeLoading"
                ""
                "type ProcessLinkContract ="
                "  { Identity: string"
                "    Version: string"
                "    Source: string"
                "    Library: string"
                "    Runtime: string"
                "    Os: string"
                "    Arch: string"
                "    LoadAt: string"
                "    LiveUntil: string"
                "    Unloading: string"
                "    ExportedLibrary: string }"
                ""
                "let contract: ProcessLinkContract ="
                "  { Identity = \"optional-callback-conditional-image\""
                "    Version = \"optional-conditional-fixture-v1\""
                sprintf "    Source = \"%s\"" sourceLabel
                "    Library = \"call_optional\""
                "    Runtime = \"libc\""
                "    Os = \"linux\""
                "    Arch = \"x86_64\""
                "    LoadAt = \"ProcessStartup\""
                "    LiveUntil = \"ProcessTermination\""
                "    Unloading = \"Forbidden\""
                "    ExportedLibrary = \"Forbidden\" }"
                ""
            ])
        File.WriteAllText(
            typesPath,
            "module Fidelity.OptionalNative.Types\n\n// Generated by Farscape - Shared type definitions\n")
        File.WriteAllText(
            bindingsPath,
            String.concat "\n" [
                "module Fidelity.OptionalNative"
                ""
                "open Fidelity.OptionalNative.Types"
                "open BAREWire.Descriptors"
                ""
                "type Callback_Fidelity_002E_OptionalNative_003A__003A_OptionalCallbackEntry = {"
                "    Invoke: FnPtr<unit -> unit>"
                "}"
                ""
                "let Callback_Fidelity_002E_OptionalNative_003A__003A_OptionalCallbackEntryDescriptor : Expr<CallbackDescriptor> ="
                "    <@"
                "        { Record = \"Callback_Fidelity_002E_OptionalNative_003A__003A_OptionalCallbackEntry\""
                "          Field = \"Invoke\""
                "          Signature ="
                "            { CName = \"Fidelity.OptionalNative::OptionalCallback\""
                "              Parameters = [||]"
                "              ReturnType = Void"
                "              CallingConvention = CDecl"
                "              OwnershipTransfer = Undeclared } }"
                "    @>"
                ""
                "[<FidelityExtern(\"call_optional\", \"step_predicate\")>]"
                "let step_predicate (flag: int) : int ="
                "    NativeDefault.zeroed ()"
                ""
                "let step_predicateDescriptor : Expr<FunctionDescriptor> ="
                "    <@"
                "        { CName = \"step_predicate\""
                "          Parameters ="
                "            [|"
                "              { Name = \"flag\"; Type = Integer (Signed, 64); PassBy = Value }"
                "            |]"
                "          ReturnType = Integer (Signed, 64)"
                "          CallingConvention = CDecl"
                "          OwnershipTransfer = Undeclared }"
                "    @>"
                ""
                "[<FidelityExtern(\"call_optional\", \"read_predicate_evals\")>]"
                "let read_predicate_evals () : int ="
                "    NativeDefault.zeroed ()"
                ""
                "let read_predicate_evalsDescriptor : Expr<FunctionDescriptor> ="
                "    <@"
                "        { CName = \"read_predicate_evals\""
                "          Parameters = [||]"
                "          ReturnType = Integer (Signed, 64)"
                "          CallingConvention = CDecl"
                "          OwnershipTransfer = Undeclared }"
                "    @>"
                ""
                "[<FidelityExtern(\"call_optional\", \"read_callback_invocations\")>]"
                "let read_callback_invocations () : int ="
                "    NativeDefault.zeroed ()"
                ""
                "let read_callback_invocationsDescriptor : Expr<FunctionDescriptor> ="
                "    <@"
                "        { CName = \"read_callback_invocations\""
                "          Parameters = [||]"
                "          ReturnType = Integer (Signed, 64)"
                "          CallingConvention = CDecl"
                "          OwnershipTransfer = Undeclared }"
                "    @>"
                ""
                "[<FidelityExtern(\"call_optional\", \"call_optional\")>]"
                "let call_optional (callback: option<FnPtr<unit -> unit>>) : int ="
                "    NativeDefault.zeroed ()"
                ""
                "let call_optionalDescriptor : Expr<FunctionDescriptor> ="
                "    <@"
                "        { CName = \"call_optional\""
                "          Parameters ="
                "            [|"
                "              { Name = \"callback\"; Type = Entry \"Fidelity.OptionalNative.call_optionalCallback0InvocationContract\"; PassBy = Value }"
                "            |]"
                "          ReturnType = Integer (Signed, 32)"
                "          CallingConvention = CDecl"
                "          OwnershipTransfer = Undeclared }"
                "    @>"
                ""
                "let call_optionalCallback0Scope : Expr<ScopedCallbackDescriptor> ="
                "    <@"
                "        { BAREWire.Descriptors.ScopedCallbackDescriptor.Binding = \"Fidelity.OptionalNative.call_optional\""
                "          Parameter = \"callback\" }"
                "    @>"
                ""
                "let call_optionalCallback0InvocationContract : Expr<CallbackInvocationContract> ="
                "    <@"
                "        { Binding = \"Fidelity.OptionalNative.call_optional\""
                "          Parameter = 0"
                "          Signature ="
                "            { Parameters = [||]"
                "              ReturnType = Void"
                "              CallingConvention = CDecl }"
                "          Hypothesis ="
                "            { Identity = \"fixture.call_optional.callback\""
                "              Version = \"optional-conditional-fixture-v1\""
                sprintf "              Source = \"%s\" }" sourceLabel
                "          Scope = \"Fidelity.OptionalNative.call_optionalCallback0Scope\" }"
                "    @>"
                ""
                "let call_optionalCallback0AbsenceContract : Expr<CallbackAbsenceContract> ="
                "    <@"
                "        { BAREWire.Descriptors.CallbackAbsenceContract.Binding = \"Fidelity.OptionalNative.call_optional\""
                "          Parameter = 0"
                "          Hypothesis ="
                "            { Identity = \"fixture.call_optional.absence\""
                "              Version = \"optional-conditional-fixture-v1\""
                sprintf "              Source = \"%s\" } }" sourceLabel
                "    @>"
                ""
                "type Callback_Fidelity_002E_OptionalNative_003A__003A_OptionalReverseCallbackEntry = {"
                "    Invoke: FnPtr<int -> int>"
                "}"
                ""
                "let Callback_Fidelity_002E_OptionalNative_003A__003A_OptionalReverseCallbackEntryDescriptor : Expr<CallbackDescriptor> ="
                "    <@"
                "        { Record = \"Callback_Fidelity_002E_OptionalNative_003A__003A_OptionalReverseCallbackEntry\""
                "          Field = \"Invoke\""
                "          Signature ="
                "            { CName = \"Fidelity.OptionalNative::OptionalReverseCallback\""
                "              Parameters = [| { Name = \"arg0\"; Type = Integer (Signed, 64); PassBy = Value } |]"
                "              ReturnType = Integer (Signed, 64)"
                "              CallingConvention = CDecl"
                "              OwnershipTransfer = Undeclared } }"
                "    @>"
                ""
                "[<FidelityExtern(\"call_optional\", \"call_optional_reverse\")>]"
                "let call_optional_reverse (callback: option<FnPtr<int -> int>>) : int ="
                "    NativeDefault.zeroed ()"
                ""
                "let call_optional_reverseDescriptor : Expr<FunctionDescriptor> ="
                "    <@"
                "        { CName = \"call_optional_reverse\""
                "          Parameters ="
                "            [|"
                "              { Name = \"callback\"; Type = Entry \"Fidelity.OptionalNative.call_optional_reverseCallback0InvocationContract\"; PassBy = Value }"
                "            |]"
                "          ReturnType = Integer (Signed, 32)"
                "          CallingConvention = CDecl"
                "          OwnershipTransfer = Undeclared }"
                "    @>"
                ""
                "let call_optional_reverseCallback0Scope : Expr<ScopedCallbackDescriptor> ="
                "    <@"
                "        { BAREWire.Descriptors.ScopedCallbackDescriptor.Binding = \"Fidelity.OptionalNative.call_optional_reverse\""
                "          Parameter = \"callback\" }"
                "    @>"
                ""
                "let call_optional_reverseCallback0InvocationContract : Expr<CallbackInvocationContract> ="
                "    <@"
                "        { Binding = \"Fidelity.OptionalNative.call_optional_reverse\""
                "          Parameter = 0"
                "          Signature ="
                "            { Parameters = [| { Name = \"arg0\"; Type = Integer (Signed, 64); PassBy = Value } |]"
                "              ReturnType = Integer (Signed, 64)"
                "              CallingConvention = CDecl }"
                "          Hypothesis ="
                "            { Identity = \"fixture.call_optional_reverse.callback\""
                "              Version = \"optional-conditional-fixture-v1\""
                sprintf "              Source = \"%s\" }" sourceLabel
                "          Scope = \"Fidelity.OptionalNative.call_optional_reverseCallback0Scope\" }"
                "    @>"
                ""
                "let call_optional_reverseCallback0AbsenceContract : Expr<CallbackAbsenceContract> ="
                "    <@"
                "        { BAREWire.Descriptors.CallbackAbsenceContract.Binding = \"Fidelity.OptionalNative.call_optional_reverse\""
                "          Parameter = 0"
                "          Hypothesis ="
                "            { Identity = \"fixture.call_optional_reverse.absence\""
                "              Version = \"optional-conditional-fixture-v1\""
                sprintf "              Source = \"%s\" } }" sourceLabel
                "    @>"
                ""
            ])
        File.WriteAllText(
            mainPath,
            String.concat "\n" [
                "module ConditionalOptionalRuntime"
                ""
                "let callbackForward () = ()"
                "let callbackReverse (_x: int) = 7"
                ""
                "let runForward (present: bool) : int ="
                "    Fidelity.OptionalNative.call_optional ("
                "        if present then"
                "            Some (FnPtr.ofFunction callbackForward)"
                "        else"
                "            None)"
                ""
                "let runReverse (present: bool) : int ="
                "    Fidelity.OptionalNative.call_optional_reverse ("
                "        if present then"
                "            None"
                "        else"
                "            Some (FnPtr.ofFunction callbackReverse))"
                ""
                "[<EntryPoint>]"
                "let main _ ="
                "    let f1 = runForward (Fidelity.OptionalNative.step_predicate 1 > 0)"
                "    let e1 = Fidelity.OptionalNative.read_predicate_evals ()"
                "    let c1 = Fidelity.OptionalNative.read_callback_invocations ()"
                "    let f0 = runForward (Fidelity.OptionalNative.step_predicate 0 > 0)"
                "    let e2 = Fidelity.OptionalNative.read_predicate_evals ()"
                "    let c2 = Fidelity.OptionalNative.read_callback_invocations ()"
                "    let r1 = runReverse (Fidelity.OptionalNative.step_predicate 1 > 0)"
                "    let e3 = Fidelity.OptionalNative.read_predicate_evals ()"
                "    let c3 = Fidelity.OptionalNative.read_callback_invocations ()"
                "    let r0 = runReverse (Fidelity.OptionalNative.step_predicate 0 > 0)"
                "    let e4 = Fidelity.OptionalNative.read_predicate_evals ()"
                "    let c4 = Fidelity.OptionalNative.read_callback_invocations ()"
                "    if f1 <> 1 then 51"
                "    elif e1 <> 1 || c1 <> 1 then 52"
                "    elif f0 <> 0 then 53"
                "    elif e2 <> 2 || c2 <> 1 then 54"
                "    elif r1 <> 0 then 55"
                "    elif e3 <> 3 || c3 <> 1 then 56"
                "    elif r0 <> 1 then 57"
                "    elif e4 <> 4 || c4 <> 2 then 58"
                "    else 0"
                ""
            ])
        let projectPath = Path.Combine(directory, "ConditionalOptionalRuntime.fidproj")
        let bareWirePath = Fixtures.bareWireBindingMetadataProjectPath.Replace('\\', '/')
        let archiveNormalized = archiveReceipt.ArchivePath.Replace('\\', '/')
        File.WriteAllText(
            projectPath,
            String.concat "\n" [
                "[package]"
                "name = \"ConditionalOptionalRuntime\""
                "version = \"0.1.0\""
                "[compilation]"
                "target = \"cpu\""
                "memory_model = \"standard\""
                "[build]"
                "output_kind = \"console\""
                "output = \"conditional-optional-runtime\""
                "sources = [\"write-authority.clef\", \"loading-authority.clef\", \"Types.clef\", \"OptionalNative.clef\", \"Main.clef\"]"
                "[platform]"
                "description = \"WriteAuthority.description\""
                "loading = \"OptionalNativeLoading.contract\""
                "runtime_model = \"libc\""
                "os = \"linux\""
                "arch = \"x86_64\""
                "[link]"
                "libraries = [\"c\", \"call_optional\"]"
                sprintf "archives = { call_optional = \"%s\" }" archiveNormalized
                "[dependencies]"
                sprintf "BAREWire = { path = \"%s\" }" bareWirePath
                ""
            ])
        let checkedProject = Clef.Compiler.Project.ProjectChecker.checkProject projectPath |> good
        Assert.False(Clef.Compiler.NativeService.hasErrors checkedProject.CheckResult, sprintf "%A" checkedProject.CheckResult.Diagnostics)
        let revision = Fixtures.publish checkedProject.CheckResult.Graph
        Assert.Empty(Fidelity.PSG.Integrity.check revision)
        let input, _ = witnessOptional revision
        let outputPath = Path.Combine(directory, "conditional-optional-runtime")
        let archives =
            BackEnd.LLVM.Codegen.resolveArchives
                [ "c"; "call_optional" ]
                (Map.ofList [ "call_optional", archiveReceipt.ArchivePath ])
            |> good
        let compileCtx =
            { context outputPath with
                ExternLibraries = Set.ofList [ "c"; "call_optional" ]
                NativeLink = { NativeLinkOptions.Empty with Archives = archives } }
        match BackEnd.LLVM.Pipeline.backend.Compile input compileCtx with
        | Ok(NativeBinary binaryPath) -> Assert.Equal(outputPath, binaryPath)
        | other -> failwithf "Expected NativeBinary artifact, got: %A" other
        let evidenceDir = Directory.GetDirectories(directory, "conditional-optional-runtime.proof-*") |> Assert.Single
        let receipt = J.parse (File.ReadAllText(Path.Combine(evidenceDir, "artifact-receipt.json")))
        Assert.Contains("conditional optional native entries", receipt |> J.field "Scope" |> J.asText)
        Assert.Equal(2, receipt |> J.field "ClosedCallbacks" |> J.asArray |> List.length)
        Assert.Equal(2, receipt |> J.field "OptionalAbsences" |> J.asArray |> List.length)
        Assert.True(File.Exists(Path.Combine(evidenceDir, "MemoryMap.vo")))
        let startInfo =
            System.Diagnostics.ProcessStartInfo(
                outputPath,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true)
        use proc = new System.Diagnostics.Process(StartInfo = startInfo)
        Assert.True(proc.Start(), "Failed to start compiled conditional optional binary")
        Assert.True(proc.WaitForExit(15000), "Compiled conditional optional binary timed out")
        Assert.Equal(0, proc.ExitCode)
    finally
        if Directory.Exists directory then Directory.Delete(directory, true)

// =============================================================================
// Vertical Thread 1 Tests:
// Part A (Farscape#213): recordToken closed-callback record token scoping
// Part B (Composer#181 / Farscape#211): BoundaryBufferCall & Schema 53 admission
// Part C (Farscape#204): Archive member-format inspector & ELF DT_NEEDED/.dynsym
// =============================================================================

let private buildArMember (name: string) (payload: byte array) : byte array =
    let header = Array.create 60 (byte ' ')
    let writeField offset maxLen (text: string) =
        let ascii = Encoding.ASCII.GetBytes text
        Array.Copy(ascii, 0, header, offset, min maxLen ascii.Length)
    writeField 0 16 name
    writeField 16 12 "0"
    writeField 28 6 "0"
    writeField 34 6 "0"
    writeField 40 8 "100644"
    writeField 48 10 (string payload.Length)
    header[58] <- 0x60uy
    header[59] <- 0x0Auy
    let pad = if payload.Length % 2 = 1 then [| byte '\n' |] else [||]
    Array.concat [ header; payload; pad ]

let private buildElfRelMember () : byte array =
    let bytes = Array.zeroCreate<byte> 64
    bytes[0] <- 0x7Fuy
    bytes[1] <- byte 'E'
    bytes[2] <- byte 'L'
    bytes[3] <- byte 'F'
    bytes[4] <- 2uy // ELFCLASS64
    bytes[5] <- 1uy // ELFDATA2LSB
    bytes[6] <- 1uy // EV_CURRENT
    bytes[16] <- 1uy // ET_REL (little-endian 1us)
    bytes[17] <- 0uy
    bytes

let private buildBitcodeMember (wrapper: bool) : byte array =
    let bytes = Array.zeroCreate<byte> 16
    if wrapper then
        bytes[0] <- 0xDEuy
        bytes[1] <- 0xC0uy
        bytes[2] <- 0x17uy
        bytes[3] <- 0x0Buy
    else
        bytes[0] <- byte 'B'
        bytes[1] <- byte 'C'
        bytes[2] <- 0xC0uy
        bytes[3] <- 0xDEuy
    bytes

[<Fact>]
let ``archive member format inspector classifies native-objects llvm-bitcode mixed and refuses malformed archives`` () =
    let archMagic = Encoding.ASCII.GetBytes "!<arch>\n"
    let symtabMember = buildArMember "/" [| 0uy; 0uy; 0uy; 0uy |]
    let elfMember = buildArMember "obj.o/" (buildElfRelMember ())
    let bcMember = buildArMember "mod.bc/" (buildBitcodeMember false)
    let wrapperBcMember = buildArMember "#1/8" (Array.append (Encoding.ASCII.GetBytes "long.bc\000") (buildBitcodeMember true))

    let nativeArchive = Array.concat [ archMagic; symtabMember; elfMember ]
    Assert.Equal(Ok "native-objects", BackEnd.LLVM.Codegen.inspectArchiveFormat nativeArchive)

    let bitcodeArchive = Array.concat [ archMagic; symtabMember; bcMember; wrapperBcMember ]
    Assert.Equal(Ok "llvm-bitcode", BackEnd.LLVM.Codegen.inspectArchiveFormat bitcodeArchive)

    let mixedArchive = Array.concat [ archMagic; elfMember; bcMember ]
    Assert.Equal(Ok "mixed", BackEnd.LLVM.Codegen.inspectArchiveFormat mixedArchive)

    let emptyArchive = Array.concat [ archMagic; symtabMember ]
    match BackEnd.LLVM.Codegen.inspectArchiveFormat emptyArchive with
    | Error reason -> Assert.Contains("contains no object or bitcode members", reason)
    | Ok other -> failwithf "Empty archive was classified as %s" other

    let unknownMemberArchive = Array.concat [ archMagic; buildArMember "bad.o/" [| 1uy; 2uy; 3uy; 4uy; 5uy; 6uy; 7uy; 8uy |] ]
    match BackEnd.LLVM.Codegen.inspectArchiveFormat unknownMemberArchive with
    | Error reason -> Assert.Contains("unsupported archive member", reason)
    | Ok other -> failwithf "Unknown member archive was classified as %s" other

    match BackEnd.LLVM.Codegen.inspectArchiveFormat (Encoding.ASCII.GetBytes "not-an-archive") with
    | Error reason -> Assert.Contains("not a regular static archive", reason)
    | Ok other -> failwithf "Non-archive bytes were classified as %s" other

[<Fact>]
let ``ELF observer extracts DT_NEEDED dynamic symbols and static symbols while refusing malformed dynamic tables`` () =
    let directory = temporary "elf-dynamic-observer"
    try
        // Build a synthetic valid AMD64 ELF64 image with .shstrtab, .text (allocated LOAD), .dynstr, .dynamic, .dynsym, and .symtab
        let shstrtab = Encoding.UTF8.GetBytes "\000.shstrtab\000.text\000.dynstr\000.dynamic\000.dynsym\000.symtab\000"
        let dynstr = Encoding.UTF8.GetBytes "\000libc.so.6\000libm.so.6\000puts\000local_helper\000"
        let textBytes = [| 0xC3uy; 0x90uy |]
        let writeU16 (buf: byte array) at (v: uint16) =
            buf[at] <- byte (v &&& 0xFFus)
            buf[at + 1] <- byte (v >>> 8)
        let writeU32 (buf: byte array) at (v: uint32) =
            for i in 0 .. 3 do buf[at + i] <- byte ((v >>> (8 * i)) &&& 0xFFu)
        let writeU64 (buf: byte array) at (v: uint64) =
            for i in 0 .. 7 do buf[at + i] <- byte ((v >>> (8 * i)) &&& 0xFFUL)

        // Dynamic table: DT_NEEDED(1) -> "libc.so.6" (offset 1), DT_NEEDED(1) -> "libm.so.6" (offset 11), DT_NULL(0)
        let dynamicBytes = Array.zeroCreate<byte> (3 * 16)
        writeU64 dynamicBytes 0 1UL
        writeU64 dynamicBytes 8 1UL
        writeU64 dynamicBytes 16 1UL
        writeU64 dynamicBytes 24 11UL
        writeU64 dynamicBytes 32 0UL
        writeU64 dynamicBytes 40 0UL

        // .dynsym: 2 entries (null + "puts" at offset 21, STB_GLOBAL=1, STT_FUNC=2 -> info = 0x12)
        let dynsymBytes = Array.zeroCreate<byte> (2 * 24)
        writeU32 dynsymBytes 24 21u
        dynsymBytes[28] <- 0x12uy
        dynsymBytes[29] <- 0uy
        writeU16 dynsymBytes 30 0us
        writeU64 dynsymBytes 32 0UL
        writeU64 dynsymBytes 40 0UL

        // .symtab: 2 entries (null + "local_helper" at offset 26, STB_LOCAL=0, STT_FUNC=2 -> info = 0x02, section 2)
        let symtabBytes = Array.zeroCreate<byte> (2 * 24)
        writeU32 symtabBytes 24 26u
        symtabBytes[28] <- 0x02uy
        symtabBytes[29] <- 0uy
        writeU16 symtabBytes 30 2us
        writeU64 symtabBytes 32 0x1000UL
        writeU64 symtabBytes 40 2UL

        // Layout:
        // 0..63: ELF64 header
        // 64..119: 1 Program Header (56 bytes)
        // 120..121: .text (2 bytes)
        // 128..177: .shstrtab
        // 184..222: .dynstr
        // 224..271: .dynamic (48 bytes)
        // 272..319: .dynsym (48 bytes)
        // 320..367: .symtab (48 bytes)
        // 368..368 + 7*64 - 1: 7 Section Headers
        let shoff = 368
        let totalSize = shoff + 7 * 64
        let elf = Array.zeroCreate<byte> totalSize
        elf[0] <- 0x7Fuy; elf[1] <- byte 'E'; elf[2] <- byte 'L'; elf[3] <- byte 'F'
        elf[4] <- 2uy; elf[5] <- 1uy; elf[6] <- 1uy
        writeU16 elf 16 3us // ET_DYN
        writeU16 elf 18 62us // EM_X86_64
        writeU32 elf 20 1u
        writeU64 elf 32 64UL // e_phoff
        writeU64 elf 40 (uint64 shoff) // e_shoff
        writeU16 elf 54 56us // e_phentsize
        writeU16 elf 56 1us // e_phnum
        writeU16 elf 58 64us // e_shentsize
        writeU16 elf 60 7us // e_shnum
        writeU16 elf 62 1us // e_shstrndx

        // Program header 0: PT_LOAD (1) covering .text at file offset 120, vaddr 0x1000, size 2
        writeU32 elf 64 1u // PT_LOAD
        writeU32 elf 68 5u // PF_R | PF_X
        writeU64 elf 72 120UL // p_offset
        writeU64 elf 80 0x1000UL // p_vaddr
        writeU64 elf 88 0x1000UL // p_paddr
        writeU64 elf 96 2UL // p_filesz
        writeU64 elf 104 2UL // p_memsz
        writeU64 elf 112 4096UL // p_align

        Array.Copy(textBytes, 0, elf, 120, textBytes.Length)
        Array.Copy(shstrtab, 0, elf, 128, shstrtab.Length)
        Array.Copy(dynstr, 0, elf, 184, dynstr.Length)
        Array.Copy(dynamicBytes, 0, elf, 224, dynamicBytes.Length)
        Array.Copy(dynsymBytes, 0, elf, 272, dynsymBytes.Length)
        Array.Copy(symtabBytes, 0, elf, 320, symtabBytes.Length)

        let writeShdr idx nameOff kind flags addr offset size link entsize =
            let at = shoff + idx * 64
            writeU32 elf at (uint32 nameOff)
            writeU32 elf (at + 4) (uint32 kind)
            writeU64 elf (at + 8) flags
            writeU64 elf (at + 16) addr
            writeU64 elf (at + 24) (uint64 offset)
            writeU64 elf (at + 32) (uint64 size)
            writeU32 elf (at + 40) (uint32 link)
            writeU64 elf (at + 56) (uint64 entsize)

        // 0: SHT_NULL
        // 1: .shstrtab (nameOff=1, SHT_STRTAB=3)
        writeShdr 1 1 3 0UL 0UL 128 shstrtab.Length 0 0
        // 2: .text (nameOff=11, SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6)
        writeShdr 2 11 1 6UL 0x1000UL 120 textBytes.Length 0 0
        // 3: .dynstr (nameOff=17, SHT_STRTAB=3)
        writeShdr 3 17 3 0UL 0UL 184 dynstr.Length 0 0
        // 4: .dynamic (nameOff=25, SHT_DYNAMIC=6, link=3, entsize=16)
        writeShdr 4 25 6 0UL 0UL 224 dynamicBytes.Length 3 16
        // 5: .dynsym (nameOff=34, SHT_DYNSYM=11, link=3, entsize=24)
        writeShdr 5 34 11 0UL 0UL 272 dynsymBytes.Length 3 24
        // 6: .symtab (nameOff=42, SHT_SYMTAB=2, link=3, entsize=24)
        writeShdr 6 42 2 0UL 0UL 320 symtabBytes.Length 3 24

        let elfPath = Path.Combine(directory, "sample.elf")
        File.WriteAllBytes(elfPath, elf)
        let observed = observe elfPath None |> good
        Assert.Equal<string list>([ "libc.so.6"; "libm.so.6" ], observed.Needed)
        let putsSym = observed.Dynamic |> List.filter (fun row -> row.Name = "puts") |> Assert.Single
        Assert.True putsSym.IsDynamic
        Assert.Equal(1uy, putsSym.Binding)
        Assert.Equal(2uy, putsSym.Kind)
        let helperSym = observed.Symbols |> List.filter (fun row -> row.Name = "local_helper") |> Assert.Single
        Assert.False helperSym.IsDynamic
        Assert.Equal(0uy, helperSym.Binding)
        Assert.Equal(2uy, helperSym.Kind)
        Assert.Equal(4096I, helperSym.Value)

        // Negative control: corrupt .dynamic sh_entsize to 8 (< 16)
        let badElf = Array.copy elf
        writeU64 badElf (shoff + 4 * 64 + 56) 8UL
        let badPath = Path.Combine(directory, "bad.elf")
        File.WriteAllBytes(badPath, badElf)
        match observe badPath None with
        | Error reason -> Assert.Contains("Invalid ELF dynamic table", reason)
        | Ok _ -> failwith "Malformed SHT_DYNAMIC table was accepted"
    finally
        if Directory.Exists directory then Directory.Delete(directory, true)

[<Fact>]
let ``closed callback recordToken admits two closed callback record constructions in one caller with comparisons and refuses extra uses`` () =
    let source = """module TwoClosedCallbacksRecordToken
type Signedness = Signed | Unsigned
type TypeRef = Integer of Signedness * int | Void | Entry of string
type PassBy = | Value
type CallConv = | CDecl
type Transfer = | Undeclared
type ParameterInfo = { Name: string; Type: TypeRef; PassBy: PassBy }
type FunctionDescriptor = { CName: string; Parameters: ParameterInfo array; ReturnType: TypeRef; CallingConvention: CallConv; OwnershipTransfer: Transfer }
type CallbackDescriptor = { Record: string; Field: string; Signature: FunctionDescriptor }
type EntrySignature = { Parameters: ParameterInfo array; ReturnType: TypeRef; CallingConvention: CallConv }
type ExternalExecutionHypothesis = { Identity: string; Version: string; Source: string }
type ScopedCallbackDescriptor = { Binding: string; Parameter: string }
type CallbackInvocationContract = { Binding: string; Parameter: int; Signature: EntrySignature; Hypothesis: ExternalExecutionHypothesis; Scope: string }
type CbEntry1 = { Invoke1: FnPtr<int -> int> }
type CbEntry2 = { Invoke2: FnPtr<int -> int> }
let CbEntry1Descriptor: Expr<CallbackDescriptor> =
    <@ { CallbackDescriptor.Record = "CbEntry1"
         Field = "Invoke1"
         Signature =
           { FunctionDescriptor.CName = "TwoClosedCallbacksRecordToken::CbEntry1"
             Parameters = [| { ParameterInfo.Name = "arg0"; Type = Integer (Signed, 64); PassBy = Value } |]
             ReturnType = Integer (Signed, 64)
             CallingConvention = CDecl
             OwnershipTransfer = Undeclared } } @>
let CbEntry2Descriptor: Expr<CallbackDescriptor> =
    <@ { CallbackDescriptor.Record = "CbEntry2"
         Field = "Invoke2"
         Signature =
           { FunctionDescriptor.CName = "TwoClosedCallbacksRecordToken::CbEntry2"
             Parameters = [| { ParameterInfo.Name = "arg0"; Type = Integer (Signed, 64); PassBy = Value } |]
             ReturnType = Integer (Signed, 64)
             CallingConvention = CDecl
             OwnershipTransfer = Undeclared } } @>
[<FidelityExtern("c", "consume_callback_1")>]
let private raw_receive1 (callback: FnPtr<int -> int>) : unit = NativeDefault.zeroed ()
let raw_receive1Descriptor: Expr<FunctionDescriptor> =
    <@ { FunctionDescriptor.CName = "consume_callback_1"
         Parameters = [| { ParameterInfo.Name = "callback"; Type = Entry "TwoClosedCallbacksRecordToken.invocation1"; PassBy = Value } |]
         ReturnType = Void
         CallingConvention = CDecl
         OwnershipTransfer = Undeclared } @>
let scope1: Expr<ScopedCallbackDescriptor> =
    <@ { ScopedCallbackDescriptor.Binding = "TwoClosedCallbacksRecordToken.raw_receive1"; Parameter = "callback" } @>
let invocation1: Expr<CallbackInvocationContract> =
    <@ { CallbackInvocationContract.Binding = "TwoClosedCallbacksRecordToken.raw_receive1"
         Parameter = 0
         Signature =
           { EntrySignature.Parameters = [| { ParameterInfo.Name = "arg0"; Type = Integer (Signed, 64); PassBy = Value } |]
             ReturnType = Integer (Signed, 64)
             CallingConvention = CDecl }
         Hypothesis = { ExternalExecutionHypothesis.Identity = "receiving-test-1"; Version = "v1"; Source = "declared-source-fixture" }
         Scope = "TwoClosedCallbacksRecordToken.scope1" } @>
[<FidelityExtern("c", "consume_callback_2")>]
let private raw_receive2 (callback: FnPtr<int -> int>) : unit = NativeDefault.zeroed ()
let raw_receive2Descriptor: Expr<FunctionDescriptor> =
    <@ { FunctionDescriptor.CName = "consume_callback_2"
         Parameters = [| { ParameterInfo.Name = "callback"; Type = Entry "TwoClosedCallbacksRecordToken.invocation2"; PassBy = Value } |]
         ReturnType = Void
         CallingConvention = CDecl
         OwnershipTransfer = Undeclared } @>
let scope2: Expr<ScopedCallbackDescriptor> =
    <@ { ScopedCallbackDescriptor.Binding = "TwoClosedCallbacksRecordToken.raw_receive2"; Parameter = "callback" } @>
let invocation2: Expr<CallbackInvocationContract> =
    <@ { CallbackInvocationContract.Binding = "TwoClosedCallbacksRecordToken.raw_receive2"
         Parameter = 0
         Signature =
           { EntrySignature.Parameters = [| { ParameterInfo.Name = "arg0"; Type = Integer (Signed, 64); PassBy = Value } |]
             ReturnType = Integer (Signed, 64)
             CallingConvention = CDecl }
         Hypothesis = { ExternalExecutionHypothesis.Identity = "receiving-test-2"; Version = "v1"; Source = "declared-source-fixture" }
         Scope = "TwoClosedCallbacksRecordToken.scope2" } @>
let receive1 (cb: CbEntry1) : unit = raw_receive1 cb.Invoke1
let receive2 (cb: CbEntry2) : unit = raw_receive2 cb.Invoke2
let callback1 (x: int) = x + 1
let callback2 (x: int) = x + 2
[<EntryPoint>]
let main _ =
    receive1 { Invoke1 = FnPtr.ofFunction callback1 }
    receive2 { Invoke2 = FnPtr.ofFunction callback2 }
    let flag = 1
    if flag = 1 then 0 else 1
"""
    let checkedSource = MemoryWitnessTests.checkMemoryWriteProgramWithSources [] source "two-closed-callbacks.clef"
    let errors =
        checkedSource.Diagnostics
        |> List.filter (fun diagnostic ->
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity diagnostic =
                Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.Empty errors
    let revision = Fixtures.publish checkedSource.Graph
    Assert.Empty(Fidelity.PSG.Integrity.check revision)
    let input, _ = witnessOptional revision
    let callbacks = BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks input |> good
    Assert.Equal(2, callbacks.Length)
    let memOps = callbacks |> List.collect BackEnd.LLVM.EnvironmentArtifacts.closedCallbackMemory
    Assert.Equal(2, memOps.Length)
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore

    // Exact-message negative test (#416 B1): extra use of the first record token SSA in the caller is refused
    let firstToken =
        input.Operations
        |> OperationStructure.flatten
        |> List.choose (function
            | MLIROp.MemRefOp(MemRefOp.AllocStatic(ssa, (TMemRefStatic(0, TInt(IntWidth 8)) as ty), _)) -> Some { SSA = ssa; Type = ty }
            | _ -> None)
        |> List.head
    let rec injectExtraUse op =
        match op with
        | MLIROp.FuncOp(FuncDef(name, ps, rs, body, vis)) ->
            let hasToken = body |> List.exists (function MLIROp.MemRefOp(MemRefOp.AllocStatic(ssa, _, _)) -> ssa = firstToken.SSA | _ -> false)
            let body' = if hasToken then body @ [ MLIROp.FuncOp(FuncCall([], "unaccounted-record-token-use", [ firstToken ])) ] else List.map injectExtraUse body
            MLIROp.FuncOp(FuncDef(name, ps, rs, body', vis))
        | MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, body, vis)) ->
            let hasToken = body |> List.exists (function MLIROp.MemRefOp(MemRefOp.AllocStatic(ssa, _, _)) -> ssa = firstToken.SSA | _ -> false)
            let body' = if hasToken then body @ [ MLIROp.FuncOp(FuncCall([], "unaccounted-record-token-use", [ firstToken ])) ] else List.map injectExtraUse body
            MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, body', vis))
        | other -> other
    let catalog = input.Catalog.Value
    let units =
        catalog.Units
        |> List.map (fun u ->
            { u with Definitions = u.Definitions |> List.map (fun d -> { d with Operation = injectExtraUse d.Operation }) })
    let extraUseInput =
        { input with
            Operations = List.map injectExtraUse input.Operations
            Catalog = Some { catalog with Units = units } }
    match BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks extraUseInput with
    | Error msg -> Assert.Equal("Environment artifact correspondence: Closed callback record token has an extra or unsupported typed use or escape.", msg)
    | Ok _ -> failwith "Expected prepareClosedCallbacks to fail"

[<Fact>]
let ``boundaryBufferRenderer and prepareBoundaryBuffers admit ReadOnlyBytes BorrowedBytes and BufferAbsence while refusing mismatched claims`` () =
    let descriptorsSource = """module BAREWire.Descriptors
type Signedness = Signed | Unsigned
type TypeRef = Integer of Signedness * int | Float of int | Pointer of int | Bool | Void | Named of string | Entry of string
type PassBy = Value | Reference | ReadOnlyReference
type ParameterInfo = { Name: string; Type: TypeRef; PassBy: PassBy }
type CallConv = CDecl | StdCall | FastCall | ThisCall | VectorCall
type FunctionDescriptor = { CName: string; Parameters: ParameterInfo array; ReturnType: TypeRef; CallingConvention: CallConv }
type ExternalExecutionHypothesis = { Identity: string; Version: string; Source: string }
type OwnerReleaseTarget = { Binding: string; Parameter: int }
type RetentionRelease = Redefinition of int array | OwnerRelease of OwnerReleaseTarget
type BufferRetention = DuringCall | UntilRelease of RetentionRelease array
type ReadOnlyBufferExtent = ExplicitCount of int | FixedBytes of int | NulTerminated
type BorrowedContent = RawBytes | Utf8Text
type ReadOnlyBufferDescriptor = { Binding: string; Parameter: int; Extent: ReadOnlyBufferExtent; Content: BorrowedContent; Retention: BufferRetention; Hypothesis: ExternalExecutionHypothesis }
type BorrowedExtent = NulTerminated | CompanionCall of string * int array
type BorrowInvalidation = AnyOwnerCall | OwnerCall of OwnerReleaseTarget
type BorrowedResultViewDescriptor = { Binding: string; Owner: int; Content: BorrowedContent; Extent: BorrowedExtent; InvalidatedBy: BorrowInvalidation array; Hypothesis: ExternalExecutionHypothesis }
type BufferAbsenceContract = { Binding: string; Parameter: int; Hypothesis: ExternalExecutionHypothesis }
"""
    let programSource = """module BoundaryBufferFixture
open BAREWire.Descriptors

[<FidelityExtern("c", "inspect_buffer")>]
let inspect_buffer (buf: string) (n: int) (optBuf: string option) : string option = failwith "extern"

let inspect_bufferDescriptor =
    <@
        { CName = "inspect_buffer"
          Parameters =
            [| { Name = "buf"; Type = Pointer 64; PassBy = Value }
               { Name = "n"; Type = Integer(Signed, 64); PassBy = Value }
               { Name = "optBuf"; Type = Pointer 64; PassBy = Value } |]
          ReturnType = Pointer 64
          CallingConvention = CDecl }
    @>

let inspectReadOnly0 =
    <@
        { Binding = "BoundaryBufferFixture.inspect_buffer"
          Parameter = 0
          Extent = ExplicitCount 1
          Content = Utf8Text
          Retention = DuringCall
          Hypothesis = { Identity = "fixture.inspect.readonly0"; Version = "v1"; Source = "boundary-buffer.clef" } }
    @>

let inspectReadOnly2 =
    <@
        { Binding = "BoundaryBufferFixture.inspect_buffer"
          Parameter = 2
          Extent = ExplicitCount 1
          Content = Utf8Text
          Retention = DuringCall
          Hypothesis = { Identity = "fixture.inspect.readonly2"; Version = "v1"; Source = "boundary-buffer.clef" } }
    @>

let inspectAbsence2 =
    <@
        { Binding = "BoundaryBufferFixture.inspect_buffer"
          Parameter = 2
          Hypothesis = { Identity = "fixture.inspect.absence2"; Version = "v1"; Source = "boundary-buffer.clef" } }
    @>

let inspectBorrowedView =
    <@
        { Binding = "BoundaryBufferFixture.inspect_buffer"
          Owner = 1
          Content = Utf8Text
          Extent = NulTerminated
          InvalidatedBy = [| AnyOwnerCall |]
          Hypothesis = { Identity = "fixture.inspect.borrowed"; Version = "v1"; Source = "boundary-buffer.clef" } }
    @>

[<FidelityExtern("c", "touch_module")>]
let touch_module (x: int) : int = failwith "extern"

let touch_moduleDescriptor =
    <@
        { CName = "touch_module"
          Parameters = [| { Name = "x"; Type = Integer(Signed, 64); PassBy = Value } |]
          ReturnType = Integer(Signed, 64)
          CallingConvention = CDecl }
    @>

[<EntryPoint>]
let main _ =
    let n = 5
    let _ = inspect_buffer "hello" n (Some "world")
    touch_module n
"""
    let checkedSource =
        MemoryWitnessTests.checkMemoryWriteProgramWithSources
            [ descriptorsSource, "descriptors.clef" ]
            programSource
            "boundary-buffer.clef"
    let errors =
        checkedSource.Diagnostics
        |> List.filter (fun d ->
            Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity d =
                Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    Assert.True(errors.IsEmpty, errors |> List.map (fun d -> d.Code + ": " + d.Message) |> String.concat "; ")
    let revision = Fixtures.publish checkedSource.Graph
    Assert.Empty(Fidelity.PSG.Integrity.check revision)
    let input, _ = witnessOptional revision
    let catalog = input.Catalog.Value
    BackEnd.LLVM.ArtifactProof.prepare input |> good |> ignore
    let bbPlan = BackEnd.LLVM.EnvironmentArtifacts.prepareBoundaryBuffers input |> good |> Option.get
    let claims = BackEnd.LLVM.EnvironmentArtifacts.boundaryBufferClaims bbPlan
    let absClaims = BackEnd.LLVM.EnvironmentArtifacts.boundaryBufferAbsenceClaims bbPlan
    Assert.NotEmpty(claims)
    Assert.NotEmpty(absClaims)

    let rec collectOps op =
        match op with
        | MLIROp.FuncOp(FuncDef(_, _, _, body, _))
        | MLIROp.NoUnwindFunction(FuncDef(_, _, _, body, _))
        | MLIROp.Block(_, body)
        | MLIROp.Region body -> op :: (body |> List.collect collectOps)
        | MLIROp.SCFOp(SCFOp.If(_, t, e, _)) -> op :: ((t @ Option.defaultValue [] e) |> List.collect collectOps)
        | MLIROp.SCFOp(SCFOp.While(b, a)) -> op :: ((b @ a) |> List.collect collectOps)
        | MLIROp.SCFOp(SCFOp.For(_, _, _, _, b)) -> op :: (b |> List.collect collectOps)
        | _ -> [ op ]
    let allOps = input.Operations |> List.collect collectOps
    let declOp =
        allOps
        |> List.find (function
            | MLIROp.FuncOp(BoundaryFuncDecl(imp, _, _)) when imp.Symbol = "inspect_buffer" -> true
            | _ -> false)
    let bbCallOp =
        allOps
        |> List.find (function
            | MLIROp.BoundaryBufferCall _ -> true
            | _ -> false)
    let targetFuncName =
        input.Operations
        |> List.choose (function
            | MLIROp.FuncOp(FuncDef(name, _, _, body, _))
            | MLIROp.NoUnwindFunction(FuncDef(name, _, _, body, _))
                when body |> List.collect collectOps |> List.exists (function MLIROp.BoundaryBufferCall _ -> true | _ -> false) ->
                Some name
            | _ -> None)
        |> List.head

    let target = context "unused"
    BackEnd.LLVM.BoundaryAdmission.validate input target |> good
    let renderedDecl = BackEnd.LLVM.Lowering.boundaryBufferRenderer target input declOp |> good
    let renderedCall = BackEnd.LLVM.Lowering.boundaryBufferRenderer target input bbCallOp |> good
    Assert.Contains("llvm.func @inspect_buffer(!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr", renderedDecl)
    Assert.Contains("llvm.call @inspect_buffer", renderedCall)
    Assert.Contains("llvm.icmp \"ne\"", renderedCall)
    Assert.Contains("scf.if", renderedCall)
    Assert.Contains("scf.while", renderedCall)
    Assert.Contains("builtin.unrealized_conversion_cast", renderedCall)

    let renderedModule = BackEnd.LLVM.Lowering.renderTargetModule target input input.Operations |> good
    let tmpDir = Path.Combine(Path.GetTempPath(), "composer-bb-test-" + Guid.NewGuid().ToString("N"))
    Directory.CreateDirectory(tmpDir) |> ignore
    try
        let mlirPath = Path.Combine(tmpDir, "module.mlir")
        let llPath = Path.Combine(tmpDir, "lowered.ll")
        let bcPath = Path.Combine(tmpDir, "lowered.bc")
        File.WriteAllText(mlirPath, renderedModule)
        BackEnd.LLVM.Lowering.lowerToLLVM mlirPath llPath "x86_64-unknown-linux-gnu" (Some 64) |> good
        let runTool tool args =
            let psi =
                System.Diagnostics.ProcessStartInfo(
                    tool,
                    String.concat " " args,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true)
            use p = System.Diagnostics.Process.Start(psi)
            let err = p.StandardError.ReadToEnd()
            p.WaitForExit()
            if p.ExitCode <> 0 then failwithf "%s failed (%d): %s" tool p.ExitCode err
        runTool "opt" [ "-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; llPath; "-o"; bcPath ]
        let bbEvidence = BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode bcPath bbPlan |> good
        let callEv = Assert.Single bbEvidence.Calls
        Assert.Equal("inspect_buffer", callEv.Symbol)
        let bvUse = revision.Emission.Boundary.BorrowedResultViewUses |> Map.toList |> List.head |> snd
        let bvScopeOb = revision.CurrentClaims[bvUse.ScopeProof]
        Assert.Equal(Some bvScopeOb.Id, callEv.BorrowedResultView)
        Assert.Equal(2, callEv.ReadOnlyBuffers.Length)
        let absEv = Assert.Single callEv.BufferAbsences
        Assert.Equal(1, absEv.CaseOrdinal)
        Assert.False(absEv.IsNull)

        // Negative control on bitcode: stripping the null-pointer icmp causes verifyBoundaryBufferBitcode to refuse
        let llText = File.ReadAllText(llPath)
        let mutatedLlText = System.Text.RegularExpressions.Regex.Replace(llText, @"icmp ne ptr %[^,]+, null", "icmp ne i64 1, 0")
        let badLlPath = Path.Combine(tmpDir, "bad.ll")
        let badBcPath = Path.Combine(tmpDir, "bad.bc")
        File.WriteAllText(badLlPath, mutatedLlText)
        runTool "opt" [ "-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; badLlPath; "-o"; badBcPath ]
        match BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode badBcPath bbPlan with
        | Error msg -> Assert.Contains("Boundary borrowed result view lacks its lowered null guard or NUL-terminated byte scan load.", msg)
        | Ok _ -> failwith "Expected verifyBoundaryBufferBitcode to reject missing null guard"
    finally
        if Directory.Exists(tmpDir) then Directory.Delete(tmpDir, true)

    // Negative control: injecting an unwitnessed MemRefOp.Alloca into targetFuncName is rejected by ArtifactProof.prepare
    let forgedAlloca = MLIROp.MemRefOp(MemRefOp.Alloca(V(500099, 0), TMemRefStatic(8, TInt(IntWidth 8)), None))
    let rec injectForgedAlloca op =
        match op with
        | MLIROp.FuncOp(FuncDef(name, ps, rs, body, vis)) when name = targetFuncName ->
            MLIROp.FuncOp(FuncDef(name, ps, rs, forgedAlloca :: body, vis))
        | MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, body, vis)) when name = targetFuncName ->
            MLIROp.NoUnwindFunction(FuncDef(name, ps, rs, forgedAlloca :: body, vis))
        | other -> other
    let forgedOps = input.Operations |> List.map injectForgedAlloca
    let forgedUnits =
        catalog.Units
        |> List.map (fun u ->
            { u with
                Operations = u.Operations |> List.map injectForgedAlloca
                Definitions = u.Definitions |> List.map (fun d -> { d with Operation = injectForgedAlloca d.Operation }) })
    let forgedRegions =
        catalog.Regions
        |> List.map (fun r ->
            { r with
                Operations = r.Operations |> List.map injectForgedAlloca
                Definitions = r.Definitions |> List.map (fun d -> { d with Operation = injectForgedAlloca d.Operation }) })
    let forgedCatalog = { catalog with Units = forgedUnits; Regions = forgedRegions }
    let forgedInput = { input with Operations = forgedOps; Catalog = Some forgedCatalog }
    match BackEnd.LLVM.ArtifactProof.prepare forgedInput with
    | Error msg -> Assert.Contains("Unsupported required artifact typed memory operation", msg)
    | Ok _ -> failwith "Expected ArtifactProof.prepare to reject unwitnessed MemRefOp.Alloca"

    // Positive (with target-native bitcode evidence + .ll payload-offset fault injection),
    // single-fault argument forgery, exact-reason placement-only negatives, and extent-bound negative
    // on an otherwise valid checked CompanionCall using production Linux_x86_64_Default & BAREWire.Descriptors (Composer #200)
    let compDir = temporary "companion-borrowed-reconcile"
    try
        let platformPath =
            Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../../Fidelity.Platform/Environments/Linux/x86_64/Fidelity.Platform.CompilerSurface.fidproj"))
        let compProjectDir = Path.Combine(compDir, "project")
        Directory.CreateDirectory compProjectDir |> ignore
        let companionProgramSource = """module CompanionBorrowedFixture
open BAREWire.Descriptors

[<FidelityExtern("c", "get_col_bytes")>]
let get_col_bytes (buf: string) (n: int) : int = NativeDefault.zeroed ()

let get_col_bytesDescriptor: Expr<FunctionDescriptor> =
    <@
        { CName = "get_col_bytes"
          Parameters =
            [| { Name = "buf"; Type = Pointer 64; PassBy = Value }
               { Name = "n"; Type = Integer(Signed, 64); PassBy = Value } |]
          ReturnType = Integer(Signed, 32)
          CallingConvention = CDecl
          OwnershipTransfer = Undeclared }
    @>

let get_col_bytesReadOnly0: Expr<ReadOnlyBufferDescriptor> =
    <@
        { Binding = "CompanionBorrowedFixture.get_col_bytes"
          Parameter = 0
          Extent = ExplicitCount 1
          Content = Utf8Text
          Retention = DuringCall
          Hypothesis = { Identity = "fixture.companion.bytes.ro0"; Version = "v1"; Source = "companion-borrowed.clef" } }
    @>

let get_col_bytesRange: Expr<ResultRangeDescriptor> =
    <@
        { Binding = "CompanionBorrowedFixture.get_col_bytes"
          Role = ResultRole.ReturnValue
          Hypothesis = { Identity = "fixture.companion.bytes"; Version = "v1"; Source = "companion-borrowed.clef" }
          Lower = Constant 0
          Upper = Constant 65536 }
    @>

[<FidelityExtern("c", "get_col_text")>]
let get_col_text (buf: string) (n: int) : option<ReadOnlyView<int>> = NativeDefault.zeroed ()

let get_col_textDescriptor: Expr<FunctionDescriptor> =
    <@
        { CName = "get_col_text"
          Parameters =
            [| { Name = "buf"; Type = Pointer 64; PassBy = Value }
               { Name = "n"; Type = Integer(Signed, 64); PassBy = Value } |]
          ReturnType = Pointer 64
          CallingConvention = CDecl
          OwnershipTransfer = Borrowed }
    @>

let get_col_textReadOnly0: Expr<ReadOnlyBufferDescriptor> =
    <@
        { Binding = "CompanionBorrowedFixture.get_col_text"
          Parameter = 0
          Extent = ExplicitCount 1
          Content = Utf8Text
          Retention = DuringCall
          Hypothesis = { Identity = "fixture.companion.text.ro0"; Version = "v1"; Source = "companion-borrowed.clef" } }
    @>

[<FidelityExtern("c", "step_owner_c")>]
let step_owner (buf: string) (n: int) : int = NativeDefault.zeroed ()

let step_ownerDescriptor: Expr<FunctionDescriptor> =
    <@
        { CName = "step_owner_c"
          Parameters =
            [| { Name = "buf"; Type = Pointer 64; PassBy = Value }
               { Name = "n"; Type = Integer(Signed, 64); PassBy = Value } |]
          ReturnType = Integer(Signed, 64)
          CallingConvention = CDecl
          OwnershipTransfer = Undeclared }
    @>

let step_ownerReadOnly0: Expr<ReadOnlyBufferDescriptor> =
    <@
        { Binding = "CompanionBorrowedFixture.step_owner"
          Parameter = 0
          Extent = ExplicitCount 1
          Content = Utf8Text
          Retention = DuringCall
          Hypothesis = { Identity = "fixture.companion.step.ro0"; Version = "v1"; Source = "companion-borrowed.clef" } }
    @>

let get_col_textBorrowedView: Expr<BorrowedResultViewDescriptor> =
    <@
        { Binding = "CompanionBorrowedFixture.get_col_text"
          Owner = 1
          Content = RawBytes
          Extent = CompanionCall("CompanionBorrowedFixture.get_col_bytes", [| 0; 1 |])
          InvalidatedBy = [| OwnerCall { Binding = "CompanionBorrowedFixture.step_owner"; Parameter = 1 } |]
          Hypothesis = { Identity = "fixture.companion.borrowed"; Version = "v1"; Source = "companion-borrowed.clef" } }
    @>

[<EntryPoint>]
let main _ =
    let region = Region.create 1
    let slot = Region.alloc<int> region 1
    slot.[0] <- 1
    let buf = "hello"
    let n = 5
    let view = get_col_text buf n
    let count = get_col_bytes buf n
    let matched =
        match view with
        | None -> 0
        | Some bytes -> if count > 0 && ReadOnlyView.get bytes 0 = 65 then 1 else 0
    let _ = step_owner buf n
    Region.release region
    matched
"""
        File.WriteAllText(Path.Combine(compProjectDir, "CompanionBorrowedFixture.clef"), companionProgramSource)
        let compFidproj = Path.Combine(compProjectDir, "CompanionBorrowedFixture.fidproj")
        File.WriteAllText(
            compFidproj,
            "[package]\nname = \"CompanionBorrowedFixture\"\nversion = \"0.1.0\"\n[compilation]\ntarget = \"cpu\"\nmemory_model = \"standard\"\n[dependencies]\n"
            + sprintf "platform = { path = \"%s\" }\n" (platformPath.Replace('\\', '/'))
            + "[build]\nsources = [\"CompanionBorrowedFixture.clef\"]\noutput = \"companion_borrowed\"\noutput_kind = \"console\"\n")
        let compCheckedProject =
            Clef.Compiler.CheckExecution.synchronized (fun () -> FrontEnd.ProjectLoader.load compFidproj |> good)
        let compErrors =
            compCheckedProject.CheckResult.Diagnostics
            |> List.filter (fun d ->
                Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity d =
                    Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
        Assert.True(compErrors.IsEmpty, compErrors |> List.map (fun d -> d.Code + ": " + d.Message) |> String.concat "; ")
        let compInput = witness compCheckedProject.CheckResult.Graph
        let compCatalog = compInput.Catalog.Value
        let compRevision = Alex.Correspondence.graph compCatalog.Scope
        Assert.Empty(Fidelity.PSG.Integrity.check compRevision)
        BackEnd.LLVM.BoundaryAdmission.validate compInput target |> good
        BackEnd.LLVM.ArtifactProof.prepare compInput |> good |> ignore
        let compPlan = BackEnd.LLVM.EnvironmentArtifacts.prepareBoundaryBuffers compInput |> good |> Option.get

        // Exact participant, extent, invalidation frontier, and scope claim evidence
        let compBorrowedSite, compBvUse = compRevision.Emission.Boundary.BorrowedResultViewUses |> Map.toList |> Assert.Single
        let compExtentSite = compBvUse.CompanionCall |> Option.get
        Assert.NotEqual(compBorrowedSite, compExtentSite)
        let compBorrowedBoundaryCall = compRevision.Emission.Boundary.Calls[compBorrowedSite]
        let compExtentBoundaryCall = compRevision.Emission.Boundary.Calls[compExtentSite]
        Assert.Equal<Fidelity.PSG.NodeId list>(compExtentBoundaryCall.Arguments |> List.map _.Actual, compBvUse.CompanionArguments)
        let resolveBinding (id: Fidelity.PSG.NodeId) =
            match compRevision.Nodes[id].Kind with
            | Fidelity.PSG.SemanticKind.VarRef(_, Some defId) -> defId
            | _ -> id
        Assert.Equal<Fidelity.PSG.NodeId list>(
            compBorrowedBoundaryCall.Arguments |> List.map (fun a -> resolveBinding a.Actual),
            compBvUse.CompanionArguments |> List.map resolveBinding)
        let compReadSite =
            compBvUse.Reads
            |> List.filter (fun site ->
                match compRevision.Emission.Memory.Operations.TryFind site with
                | Some(Fidelity.PSG.MemoryWitnessOperation.ArrayAccess access) -> access.Value.IsNone
                | _ -> false)
            |> Assert.Single
        let compStepSite =
            compRevision.Emission.Boundary.Calls
            |> Map.toList
            |> List.pick (fun (site, call) ->
                if compRevision.Emission.Boundary.Imports[call.Import].Symbol = "step_owner_c" then Some site else None)
        Assert.Equal<Fidelity.PSG.NodeId list>([ compStepSite ], compBvUse.Invalidations)
        let compScopeOb = compRevision.CurrentClaims[compBvUse.ScopeProof]
        Assert.True((BackEnd.LLVM.EnvironmentArtifacts.boundaryBufferClaims compPlan).ContainsKey compScopeOb.Id)
        Assert.NotEmpty(BackEnd.LLVM.EnvironmentArtifacts.boundaryBufferMemory compPlan)

        let compAllOps = compInput.Operations |> List.collect collectOps
        let compBorrowedCallOp =
            compAllOps
            |> List.find (function MLIROp.BoundaryBufferCall(site, _, _, _, _) -> site = compBorrowedSite | _ -> false)
        let compExtentCallOp =
            compAllOps
            |> List.find (function MLIROp.BoundaryBufferCall(site, _, _, _, _) -> site = compExtentSite | _ -> false)

        // Positive control (MLIR rendering): borrowed call emits foreign ptr call only; companion call forms the bounded option view with settled offset/alignment
        let renderedCompBorrowed = BackEnd.LLVM.Lowering.boundaryBufferRenderer target compInput compBorrowedCallOp |> good
        Assert.Contains("llvm.call @get_col_text", renderedCompBorrowed)
        Assert.DoesNotContain("scf.while", renderedCompBorrowed)
        let renderedCompExtent = BackEnd.LLVM.Lowering.boundaryBufferRenderer target compInput compExtentCallOp |> good
        Assert.Contains("llvm.call @get_col_bytes", renderedCompExtent)
        Assert.Contains("arith.extsi", renderedCompExtent)
        let compPrefix = sprintf "%%__clef_borrowed_%d" (Fixtures.psgValue compBorrowedSite)
        Assert.Contains("memref.alloca() {alignment = 8 : i64}", renderedCompExtent)
        Assert.Contains(sprintf "%s_pay_off = arith.constant 8 : i64" compPrefix, renderedCompExtent)
        Assert.Contains(sprintf "%s_pay_ptr = llvm.getelementptr %s_u_ptr[%s_pay_off] : (!llvm.ptr, i64) -> !llvm.ptr, i8" compPrefix compPrefix compPrefix, renderedCompExtent)
        Assert.Contains("llvm.icmp \"ne\"", renderedCompExtent)
        Assert.Contains("llvm.select", renderedCompExtent)
        Assert.Contains("llvm.store", renderedCompExtent)

        // Positive control (target-native LLVM bitcode through production RequirementRealization + renderTargetModule + lowerToLLVM + opt)
        // + real .ll payload-offset fault-injection negative
        let compRealized =
            BackEnd.LLVM.IntrinsicWriteRealization.realize target compInput
            |> Result.bind (BackEnd.LLVM.Lowering.realizeEntryStorage target)
            |> Result.bind (BackEnd.LLVM.RequirementRealization.realize (BackEnd.LLVM.RequirementRealization.selectRuntime target "x86_64-unknown-linux-gnu"))
            |> good
        let compRenderedModule = BackEnd.LLVM.Lowering.renderTargetModule target compInput compRealized.Operations |> good
        let compMlirPath = Path.Combine(compDir, "companion.mlir")
        let compLlPath = Path.Combine(compDir, "companion.ll")
        let compBcPath = Path.Combine(compDir, "companion.bc")
        File.WriteAllText(compMlirPath, compRenderedModule)
        BackEnd.LLVM.Lowering.lowerToLLVM compMlirPath compLlPath "x86_64-unknown-linux-gnu" (Some 64) |> good
        let runOpt args =
            let psi =
                System.Diagnostics.ProcessStartInfo(
                    "opt",
                    String.concat " " args,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true)
            use p = System.Diagnostics.Process.Start(psi)
            let err = p.StandardError.ReadToEnd()
            p.WaitForExit()
            if p.ExitCode <> 0 then failwithf "opt failed (%d): %s" p.ExitCode err
        runOpt [ "-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; compLlPath; "-o"; compBcPath ]
        let compEvidence = BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode compBcPath compPlan |> good
        let compCallEv =
            compEvidence.Calls
            |> Array.filter (fun c -> c.Symbol = "get_col_text")
            |> Assert.Single
        Assert.Equal(Some compScopeOb.Id, compCallEv.BorrowedResultView)
        Assert.Equal(Some (Fixtures.psgValue compExtentSite), compCallEv.CompanionExtentCall)
        let compObservedReadSite, _ = Assert.Single compCallEv.CompanionReads
        Assert.Equal(Fixtures.psgValue compReadSite, compObservedReadSite)

        // Fault-injection negative on lowered LLVM IR: shifting ONLY the borrowed option payload-store GEP from 8 to 16 is refused by verifyBoundaryBufferBitcode
        let compLlText = File.ReadAllText(compLlPath)
        let payloadStoreMatch =
            System.Text.RegularExpressions.Regex.Match(
                compLlText,
                @"store \{ ptr, ptr, i64, \[1 x i64\], \[1 x i64\] \} [^,]+, ptr (%[A-Za-z0-9_.]+)")
        Assert.True(payloadStoreMatch.Success, "Expected lowered LLVM IR to contain borrowed view descriptor store")
        let payloadPtrSsa = payloadStoreMatch.Groups[1].Value
        let mutatedCompLlText =
            System.Text.RegularExpressions.Regex.Replace(
                compLlText,
                System.Text.RegularExpressions.Regex.Escape(payloadPtrSsa)
                + @"(\s*=\s*getelementptr(?:\s+[a-z]+)*\s+i8,\s*ptr\s+%[A-Za-z0-9_.]+,\s*i(?:32|64)\s+)8\b",
                payloadPtrSsa + "${1}16")
        Assert.NotEqual<string>(compLlText, mutatedCompLlText)
        let badCompLlPath = Path.Combine(compDir, "companion-bad-offset.ll")
        let badCompBcPath = Path.Combine(compDir, "companion-bad-offset.bc")
        File.WriteAllText(badCompLlPath, mutatedCompLlText)
        runOpt [ "-mtriple=x86_64-unknown-linux-gnu"; "-passes=no-op-module"; badCompLlPath; "-o"; badCompBcPath ]
        match BackEnd.LLVM.EnvironmentArtifacts.verifyBoundaryBufferBitcode badCompBcPath compPlan with
        | Error offsetErr ->
            Assert.Equal("Boundary buffer lowered correspondence: Borrowed view changed its exact source-selected payload offset.", offsetErr)
        | Ok _ -> failwith "Expected verifyBoundaryBufferBitcode to reject companion view with mutated payload offset"

        // Single-fault companion forgery on the valid checked companion: reversing ONLY CompanionArguments fails Types.fs:1025
        let compBadArgsBoundary =
            { compRevision.Emission.Boundary with
                BorrowedResultViewUses =
                    compRevision.Emission.Boundary.BorrowedResultViewUses.Add(
                        compBorrowedSite,
                        { compBvUse with CompanionArguments = List.rev compBvUse.CompanionArguments }) }
        let compBadArgsRev = { compRevision with Emission = { compRevision.Emission with Boundary = compBadArgsBoundary } }
        let compBadArgsInput =
            { compInput with
                Catalog = Some { compCatalog with Scope = Alex.Correspondence.beginWholeGraphWitness compBadArgsRev } }
        match BackEnd.LLVM.Lowering.boundaryBufferRenderer target compBadArgsInput compBorrowedCallOp with
        | Error argsErr ->
            Assert.Equal(
                sprintf "LLVM boundary buffer realization: Borrowed result view at boundary call %d lacks its exact non-owning declaration, invalidation frontier, or scope claim." (Fixtures.psgValue compBorrowedSite),
                argsErr)
        | Ok _ -> failwith "Expected boundaryBufferRenderer to reject companion view with reversed companion arguments"

        // Exact-reason placement-only negative (1): corrupt ONLY the owning union layout to a single-case union
        let compBorrowedTypeId = compRevision.Emission.Numeric.SourceTypes[compBorrowedSite]
        let assertPlacementRefusal (badLayout: Fidelity.PSG.SettledLayout) label =
            let compBadLayouts = compRevision.Emission.Numeric.Layouts.Add(compBorrowedTypeId, badLayout)
            let compBadPlacementRev =
                { compRevision with
                    Emission =
                        { compRevision.Emission with
                            Numeric = { compRevision.Emission.Numeric with Layouts = compBadLayouts } } }
            let compBadPlacementInput =
                { compInput with
                    Catalog = Some { compCatalog with Scope = Alex.Correspondence.beginWholeGraphWitness compBadPlacementRev } }
            match BackEnd.LLVM.Lowering.boundaryBufferRenderer target compBadPlacementInput compExtentCallOp with
            | Error placementErr ->
                Assert.Equal("LLVM borrowed option storage: the static option carrier lacks its settled two-case union layout", placementErr)
            | Ok _ -> failwithf "Expected boundaryBufferRenderer to reject companion view with %s" label
            match BackEnd.LLVM.EnvironmentArtifacts.prepareBoundaryBuffers compBadPlacementInput with
            | Error prepPlacementErr ->
                Assert.Equal(
                    "LLVM borrowed option storage: the static option carrier lacks its settled two-case union layout",
                    prepPlacementErr)
            | Ok _ -> failwithf "Expected prepareBoundaryBuffers to reject companion view with %s" label
        assertPlacementRefusal
            (Fidelity.PSG.SettledLayout.Union([ ("None", None) ], Some 8, Some 48, Some 8))
            "single-case union layout"
        // Exact-reason placement-only negative (2): well-formed two-case union layout whose payload offset disagrees with the published occurrence representation
        assertPlacementRefusal
            (Fidelity.PSG.SettledLayout.Union([ ("None", None); ("Some", Some(Fidelity.PSG.SettledSlot.Pointer 5)) ], Some 16, Some 48, Some 8))
            "mismatched two-case union payload offset"

        // Exact-reason extent-bound negative on the valid checked companion: withdrawing ONLY ResultHypotheses fails companionExtentClaims
        let compNoHypRev =
            { compRevision with
                Emission =
                    { compRevision.Emission with
                        Boundary = { compRevision.Emission.Boundary with ResultHypotheses = [] } } }
        let compNoHypInput =
            { compInput with
                Catalog = Some { compCatalog with Scope = Alex.Correspondence.beginWholeGraphWitness compNoHypRev } }
        match BackEnd.LLVM.Lowering.boundaryBufferRenderer target compNoHypInput compExtentCallOp with
        | Error hypErr ->
            Assert.Equal("LLVM companion extent: the current source result hypothesis is absent", hypErr)
        | Ok _ -> failwith "Expected boundaryBufferRenderer to reject companion view lacking its source result hypothesis"
        match BackEnd.LLVM.EnvironmentArtifacts.prepareBoundaryBuffers compNoHypInput with
        | Error prepHypErr ->
            Assert.Equal(
                "LLVM companion extent: the current source result hypothesis is absent",
                prepHypErr)
        | Ok _ -> failwith "Expected prepareBoundaryBuffers to reject companion view lacking its source result hypothesis"
    finally
        if Directory.Exists(compDir) then Directory.Delete(compDir, true)

    // Negative control: corrupting the settled union layout in Numeric.Layouts on the Schema 53 NulTerminated fixture is refused fail-closed in boundaryBufferRenderer
    let boundary = revision.Emission.Boundary
    let callSiteId, bvUse = boundary.BorrowedResultViewUses |> Map.toList |> List.head
    let siteTypeId = revision.Emission.Numeric.SourceTypes[callSiteId]
    let badLayouts = revision.Emission.Numeric.Layouts.Add(siteTypeId, Fidelity.PSG.SettledLayout.Union([ ("None", None) ], Some 8, Some 48, Some 8))
    let badLayoutRev =
        { revision with
            Emission =
                { revision.Emission with
                    Numeric = { revision.Emission.Numeric with Layouts = badLayouts } } }
    let badLayoutInput =
        { input with
            Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness badLayoutRev } }
    match BackEnd.LLVM.Lowering.boundaryBufferRenderer target badLayoutInput bbCallOp with
    | Error layoutErr ->
        Assert.Equal("LLVM borrowed option storage: the static option carrier lacks its settled two-case union layout", layoutErr)
    | Ok _ -> failwith "Expected boundaryBufferRenderer to reject corrupted union layout"

    // Negative control: withdrawing the borrowed result view's ScopeProof from CurrentClaims causes prepareBoundaryBuffers to fail
    let missingClaimRev = { revision with CurrentClaims = revision.CurrentClaims.Remove bvUse.ScopeProof }
    let missingClaimInput =
        { input with
            Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness missingClaimRev } }
    match BackEnd.LLVM.EnvironmentArtifacts.prepareBoundaryBuffers missingClaimInput with
    | Error msg -> Assert.Contains("Borrowed result view at boundary call", msg)
    | Ok _ -> failwith "Expected prepareBoundaryBuffers to fail"

[<Fact>]
let ``BoundaryAdmission and Lowering admit status-returning resource releases borrowed resource handles and callback counted arrays while refusing invalid signatures`` () =
    let input0, _ = witnessedOptionalSome.Force()
    match input0.Catalog with
    | None -> Assert.Fail("Expected Catalog on witnessedOptionalSome")
    | Some catalog ->
        let revision0 = Alex.Correspondence.graph catalog.Scope
        let boundary = { revision0.Emission.Boundary with Loading = (loadingFixture ()).Loading }
        let handleTypeId =
            Fidelity.PSG.TypeIdentity.Application(
                { Declaration = { Module = [ "Test" ]; Name = "CHandle" }
                  Parameters = []
                  NativeKind = None },
                [])
        let handleRep = Fidelity.PSG.ValueRepresentation.Scalar(Fidelity.PSG.SettledSlot.CHandle(handleTypeId, 64, 8))
        let numeric =
            { revision0.Emission.Numeric with
                TypeRepresentations = revision0.Emission.Numeric.TypeRepresentations.Add(handleTypeId, Ok handleRep) }
        let revision = { revision0 with Emission = { revision0.Emission with Boundary = boundary; Numeric = numeric } }
        let input = { input0 with Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness revision } }
        let target = optionalTargetContext ()

        // 1. Positive control: closedCallbacks coexist with checkedText in ArtifactProof.prepare and BoundaryAdmission.validate
        BackEnd.LLVM.BoundaryAdmission.validate input target |> good
        BackEnd.LLVM.ArtifactProof.prepare input0 |> good |> ignore
        let coexistSource = """module ClosedCallbackCheckedTextCoexistence
type Signedness = Signed | Unsigned
type TypeRef = Integer of Signedness * int | Void | Entry of string
type PassBy = | Value
type CallConv = | CDecl
type Transfer = | Undeclared
type ParameterInfo = { Name: string; Type: TypeRef; PassBy: PassBy }
type FunctionDescriptor = { CName: string; Parameters: ParameterInfo array; ReturnType: TypeRef; CallingConvention: CallConv; OwnershipTransfer: Transfer }
type CallbackDescriptor = { Record: string; Field: string; Signature: FunctionDescriptor }
type EntrySignature = { Parameters: ParameterInfo array; ReturnType: TypeRef; CallingConvention: CallConv }
type ExternalExecutionHypothesis = { Identity: string; Version: string; Source: string }
type ScopedCallbackDescriptor = { Binding: string; Parameter: string }
type CallbackInvocationContract = { Binding: string; Parameter: int; Signature: EntrySignature; Hypothesis: ExternalExecutionHypothesis; Scope: string }
type CbEntry1 = { Invoke1: FnPtr<int -> int> }
let CbEntry1Descriptor: Expr<CallbackDescriptor> =
    <@ { CallbackDescriptor.Record = "CbEntry1"
         Field = "Invoke1"
         Signature =
           { FunctionDescriptor.CName = "ClosedCallbackCheckedTextCoexistence::CbEntry1"
             Parameters = [| { ParameterInfo.Name = "arg0"; Type = Integer (Signed, 64); PassBy = Value } |]
             ReturnType = Integer (Signed, 64)
             CallingConvention = CDecl
             OwnershipTransfer = Undeclared } } @>
[<FidelityExtern("c", "consume_callback_1")>]
let private raw_receive1 (callback: FnPtr<int -> int>) : unit = NativeDefault.zeroed ()
let raw_receive1Descriptor: Expr<FunctionDescriptor> =
    <@ { FunctionDescriptor.CName = "consume_callback_1"
         Parameters = [| { ParameterInfo.Name = "callback"; Type = Entry "ClosedCallbackCheckedTextCoexistence.invocation1"; PassBy = Value } |]
         ReturnType = Void
         CallingConvention = CDecl
         OwnershipTransfer = Undeclared } @>
let scope1: Expr<ScopedCallbackDescriptor> =
    <@ { ScopedCallbackDescriptor.Binding = "ClosedCallbackCheckedTextCoexistence.raw_receive1"; Parameter = "callback" } @>
let invocation1: Expr<CallbackInvocationContract> =
    <@ { CallbackInvocationContract.Binding = "ClosedCallbackCheckedTextCoexistence.raw_receive1"
         Parameter = 0
         Signature =
           { EntrySignature.Parameters = [| { ParameterInfo.Name = "arg0"; Type = Integer (Signed, 64); PassBy = Value } |]
             ReturnType = Integer (Signed, 64)
             CallingConvention = CDecl }
         Hypothesis = { ExternalExecutionHypothesis.Identity = "coexist-receiving-1"; Version = "v1"; Source = "declared-source-fixture" }
         Scope = "ClosedCallbackCheckedTextCoexistence.scope1" } @>
let receive1 (cb: CbEntry1) : unit = raw_receive1 cb.Invoke1
let callback1 (x: int) = x + 1
[<EntryPoint>]
let main _ =
    receive1 { Invoke1 = FnPtr.ofFunction callback1 }
    let bytes = [| 65; 0; 66 |]
    match String.tryFromBytes bytes with
    | ValueSome text -> String.length text
    | ValueNone -> 0
"""
        let coexistChecked = MemoryWitnessTests.checkMemoryWriteProgramWithSources [] coexistSource "coexist-cb-text.clef"
        let coexistErrors =
            coexistChecked.Diagnostics
            |> List.filter (fun d ->
                Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.Diagnostic.effectiveSeverity d =
                    Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
        Assert.Empty coexistErrors
        let coexistRev = Fixtures.publish coexistChecked.Graph
        Assert.Empty(Fidelity.PSG.Integrity.check coexistRev)
        let coexistInput, _ = witnessOptional coexistRev
        Assert.Single(BackEnd.LLVM.EnvironmentArtifacts.prepareClosedCallbacks coexistInput |> good) |> ignore
        Assert.True((BackEnd.LLVM.EnvironmentArtifacts.prepareCheckedText coexistInput |> good).IsSome)
        BackEnd.LLVM.ArtifactProof.prepare coexistInput |> good |> ignore

        let optionTypeId =
            Fidelity.PSG.TypeIdentity.Application(
                { Declaration = { Module = [ "Test" ]; Name = "OptionHandle" }
                  Parameters = []
                  NativeKind = None },
                [])
        let resDeclId = Fidelity.PSG.NodeId 910001
        let acqBindingId = Fidelity.PSG.NodeId 910002
        let relBindingId = Fidelity.PSG.NodeId 910003
        let relFormalId = Fidelity.PSG.NodeId 910004
        let resDecl : Fidelity.PSG.BoundaryResourceDeclaration =
            { Identity = resDeclId
              Acquisition = acqBindingId
              AcquisitionBody = acqBindingId
              AcquisitionDescriptor = acqBindingId
              Release = relBindingId
              ReleaseBody = relBindingId
              ReleaseDescriptor = relBindingId
              ReleaseFormal = relFormalId
              ReleaseOrdinal = 0
              PointerBits = 64
              AcquisitionType = optionTypeId
              ResultType = optionTypeId
              HandleType = handleTypeId
              Contract =
                { Resource = BAREWire.Descriptors.ResourceProtocol.OwnedNullableReturn { Binding = "Test.fclose"; Parameter = 0 }
                  Hypothesis = { Identity = "test-res"; Version = "v1"; Source = "unit-test" } }
              DeclarationFacts = Map.empty
              Participants = Set.empty }

        // 2. Callback invocation with CountedEntryArrays (ReadOnlyBytes) and ResourceHandle parameter
        let invId, inv = boundary.CallbackInvocations |> Map.toList |> List.head
        let countedDeclId = Fidelity.PSG.NodeId 920001
        let countedEntry : Fidelity.PSG.BoundaryCountedEntryArray =
            { Identity = countedDeclId
              Import = inv.Import
              Parameter = inv.Contract.Parameter
              Invocation = invId
              Contract =
                { Binding = inv.Contract.Binding
                  Parameter = inv.Contract.Parameter
                  Argument = 0
                  CountArgument = 1
                  Element = BAREWire.Descriptors.CountedElement.Text }
              DeclarationFacts = Map.empty
              Participants = Fidelity.PSG.ParticipantEvidence.Established [] }
        let cbWithCounted =
            { inv with
                Signature =
                    { inv.Signature with
                        Parameters =
                            [ Fidelity.PSG.BoundaryScalar.ReadOnlyBytes countedDeclId
                              Fidelity.PSG.BoundaryScalar.Integer(64, false) ] } }
        let cbBoundary =
            { boundary with
                ResourceDeclarations = boundary.ResourceDeclarations.Add(resDeclId, resDecl)
                CallbackInvocations = boundary.CallbackInvocations.Add(invId, cbWithCounted)
                CountedEntryArrays = boundary.CountedEntryArrays.Add(countedDeclId, countedEntry) }
        let updateDeclOps b =
            let resultsOf (d: Fidelity.PSG.BoundaryImport) =
                match d.Result with
                | None -> []
                | Some s -> [ BoundaryAbi.tryScalarTypeIn b Set.empty s |> good ]
            input.Operations
            |> List.map (function
                | MLIROp.FuncOp(BoundaryFuncDecl(decl, _, _)) ->
                    MLIROp.FuncOp(BoundaryFuncDecl(decl, BoundaryAbi.tryParametersIn b decl |> good, resultsOf decl))
                | op -> op)
        let cbRev =
            { revision with
                Emission =
                    { revision.Emission with
                        Boundary = cbBoundary } }
        let cbInput =
            { input with
                Operations = updateDeclOps cbBoundary
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness cbRev } }
        BackEnd.LLVM.BoundaryAdmission.validate cbInput target |> good

        // Also test ResourceImport carrying an Entry parameter whose callback has ResourceHandle + ReadOnlyBytes
        let cbWithCountedAndHandle =
            { inv with
                Signature =
                    { inv.Signature with
                        Parameters =
                            [ Fidelity.PSG.BoundaryScalar.ReadOnlyBytes countedDeclId
                              Fidelity.PSG.BoundaryScalar.Integer(64, false)
                              Fidelity.PSG.BoundaryScalar.ResourceHandle(resDeclId, false) ] } }
        let cbHandleBoundary =
            { cbBoundary with
                CallbackInvocations = cbBoundary.CallbackInvocations.Add(invId, cbWithCountedAndHandle) }
        let cbHandleOps =
            input.Operations
            |> List.map (function
                | MLIROp.FuncOp(BoundaryFuncDecl(decl, _, _)) when decl.Identity = inv.Import ->
                    MLIROp.ResourceImport decl
                | op -> op)
        let cbHandleRev = { revision with Emission = { revision.Emission with Boundary = cbHandleBoundary } }
        let cbHandleInput =
            { input with
                Operations = cbHandleOps
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness cbHandleRev } }
        BackEnd.LLVM.BoundaryAdmission.validate cbHandleInput target |> good

        // Also test callback borrowed handle parameter (ResourceHandle(inv.Formal, false)) backed by callbackHandleRepAt
        let cbImp = cbBoundary.Imports[inv.Import]
        let fnPtrCtor : Fidelity.PSG.ConstructorIdentity =
            { Declaration = { Module = [ "FSharp"; "Core" ]; Name = "FnPtr" }
              Parameters = []
              NativeKind = Some Fidelity.PSG.NTUKind.NTUfnptr }
        let int64TypeId =
            Fidelity.PSG.TypeIdentity.Application(
                { Declaration = { Module = [ "FSharp"; "Core" ]; Name = "int64" }
                  Parameters = []
                  NativeKind = Some(Fidelity.PSG.NTUKind.NTUint(Fidelity.PSG.NTUWidth.Fixed 64)) },
                [])
        let cbFnType =
            Fidelity.PSG.TypeIdentity.Application(
                fnPtrCtor,
                [ Fidelity.PSG.TypeIdentity.Function(
                    Fidelity.PSG.TypeIdentity.Tuple(false, [ int64TypeId; int64TypeId; handleTypeId ]),
                    int64TypeId) ])
        let cbImpFact : Fidelity.PSG.BoundaryDeclarationFact =
            { Form = "Parameter"
              Text = []
              Numbers = []
              References = []
              Children = []
              Parent = None
              SourceType = cbFnType }
        let cbImpWithFormalRep =
            { cbImp with
                DeclarationFacts = cbImp.DeclarationFacts.Add(inv.Formal, cbImpFact)
                SourceTypes = cbImp.SourceTypes.Add(inv.Formal, cbFnType) }
        let cbWithBorrowedFormal =
            { inv with
                Signature =
                    { inv.Signature with
                        Parameters =
                            [ Fidelity.PSG.BoundaryScalar.ReadOnlyBytes countedDeclId
                              Fidelity.PSG.BoundaryScalar.Integer(64, false)
                              Fidelity.PSG.BoundaryScalar.ResourceHandle(inv.Formal, false) ] } }
        let cbFormalBoundary =
            { cbBoundary with
                Imports = cbBoundary.Imports.Add(inv.Import, cbImpWithFormalRep)
                CallbackInvocations = cbBoundary.CallbackInvocations.Add(invId, cbWithBorrowedFormal) }
        let cbFormalOps =
            input.Operations
            |> List.map (function
                | MLIROp.FuncOp(BoundaryFuncDecl(decl, _, _)) when decl.Identity = inv.Import ->
                    MLIROp.ResourceImport cbImpWithFormalRep
                | op -> op)
        let cbFormalRev = { revision with Emission = { revision.Emission with Boundary = cbFormalBoundary } }
        let cbFormalInput =
            { input with
                Operations = cbFormalOps
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness cbFormalRev } }
        BackEnd.LLVM.BoundaryAdmission.validate cbFormalInput target |> good

        // Negative control: mismatched CountedEntryArrays Argument ordinal is refused by BoundaryAdmission.validate
        let badCountedEntry = { countedEntry with Contract = { countedEntry.Contract with Argument = 2 } }
        let badCbBoundary = { cbHandleBoundary with CountedEntryArrays = cbHandleBoundary.CountedEntryArrays.Add(countedDeclId, badCountedEntry) }
        let badCbRev = { cbHandleRev with Emission = { cbHandleRev.Emission with Boundary = badCbBoundary } }
        let badCbInput =
            { input with
                Operations = cbHandleOps
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness badCbRev } }
        match BackEnd.LLVM.BoundaryAdmission.validate badCbInput target with
        | Error msg -> Assert.Contains("no exact current borrowed resource handle or carrier declaration", msg)
        | Ok () -> Assert.Fail("Expected BoundaryAdmission.validate to reject mismatched CountedEntryArray argument ordinal")

        // 3. Signed 32-bit status release (fclose shape) in BoundaryAdmission.validate and Lowering.renderResourceOperation (ResourceImport + adapted ResourceCall)
        let baseImport = boundary.Imports |> Map.toList |> List.head |> snd
        let fopenImportId = Fidelity.PSG.NodeId 910006
        let fopenImport : Fidelity.PSG.BoundaryImport =
            { baseImport with
                Identity = fopenImportId
                Binding = acqBindingId
                Symbol = "fopen"
                Parameters = []
                Result = Some(Fidelity.PSG.BoundaryScalar.ResourceHandle(resDeclId, true)) }
        let fcloseImportId = Fidelity.PSG.NodeId 910005
        let fcloseImport : Fidelity.PSG.BoundaryImport =
            { baseImport with
                Identity = fcloseImportId
                Binding = relBindingId
                Symbol = "fclose"
                Parameters = [ relFormalId, Fidelity.PSG.BoundaryScalar.ResourceHandle(resDeclId, false) ]
                Result = Some(Fidelity.PSG.BoundaryScalar.Integer(32, true)) }
        let fcloseOp = MLIROp.ResourceImport fcloseImport
        let acqSite = Fidelity.PSG.NodeId 910010
        let releaseSite = Fidelity.PSG.NodeId 910011
        let handleNodeId = Fidelity.PSG.NodeId 910012
        let convCitizenId = Fidelity.PSG.NodeId 910013
        let cleanupCitizenId = Fidelity.PSG.NodeId 910014
        let fcloseEvidence : Fidelity.PSG.BoundaryResourceEvidence =
            { Platform = Fidelity.PSG.NodeId 910090
              Core = Fidelity.PSG.NodeId 910091
              Premises = Map.empty
              Roots = []
              Relations = []
              Accesses = [ handleNodeId ] }
        let convModel : Fidelity.PSG.ResourceConversionModel =
            { Acquisition = acqSite
              Declaration = resDeclId
              Import = fopenImportId
              Core = fcloseEvidence.Core
              OptionType = optionTypeId
              HandleType = handleTypeId
              PointerBits = 64
              SelectedPointerBits = 64
              HandleBytes = 8
              HandleAlignment = 8
              TagBits = 8
              TagBytes = 1
              NoneCase = 0
              SomeCase = 1
              CaseCount = 2
              PayloadOffset = 8
              OptionBytes = 16
              OptionAlignment = 8
              Arms =
                [ { NativeNonNull = false; CaseOrdinal = 0; PayloadOrigin = None }
                  { NativeNonNull = true; CaseOrdinal = 1; PayloadOrigin = Some acqSite } ] }
        let cleanupModel : Fidelity.PSG.ResourceCleanupModel =
            { Acquisition = acqSite
              Declaration = resDeclId
              Release = relBindingId
              Conversion = convCitizenId
              ConversionModel = convModel
              Entry = 0
              Points =
                [ { Label = 0
                    Site = releaseSite
                    Context = []
                    Port = Fidelity.PSG.EvaluationPort.Exit
                    Event = Some(Fidelity.PSG.ResourceFlowEvent.Release(handleNodeId, relBindingId)) } ]
              Relations = []
              Edges = []
              Cases = []
              LiteralGuards = []
              Exits = [ 0 ] }
        let convOb : Fidelity.PSG.ObligationInfo =
            { Id = "test_fclose_conv"
              Kind = "resource-conversion"
              Logic = "QF_LIA"
              Statement = "test conversion"
              Source = "test.clef:1:1"
              Refs = []
              Body = Fidelity.PSG.ObligationBody.ResourceConversion convModel }
        let cleanupOb : Fidelity.PSG.ObligationInfo =
            { Id = "test_fclose_cleanup"
              Kind = "resource-cleanup"
              Logic = "QF_LIA"
              Statement = "test cleanup"
              Source = "test.clef:1:1"
              Refs = []
              Body = Fidelity.PSG.ObligationBody.ResourceCleanup cleanupModel }
        let acqCall : Fidelity.PSG.BoundaryCall =
            { Site = acqSite
              Import = fopenImportId
              Callee = acqBindingId
              Entry = None
              Arguments = []
              ErasedUnitArguments = []
              Result = fopenImport.Result
              ResultAdaptation = None
              Resource =
                Some(
                    Fidelity.PSG.BoundaryResourceUse.AcquireNullable
                        { Declaration = resDeclId
                          Tag = Fidelity.PSG.SettledSlot.Integer(8, None)
                          NoneCase = 0
                          SomeCase = 1
                          Conversion = convCitizenId
                          Cleanup = cleanupCitizenId })
              Participants = Set.empty
              SourceTypes = Map.empty }
        let releaseCall : Fidelity.PSG.BoundaryCall =
            { Site = releaseSite
              Import = fcloseImportId
              Callee = relBindingId
              Entry = None
              Arguments =
                [ { Actual = handleNodeId
                    Formal = relFormalId
                    Abi = Fidelity.PSG.BoundaryScalar.ResourceHandle(resDeclId, false)
                    Adaptation = None
                    OptionalEntry = None
                    BufferAbsence = None } ]
              ErasedUnitArguments = []
              Result = fcloseImport.Result
              ResultAdaptation =
                Some
                    { Consumer = releaseSite
                      Operand = releaseSite
                      From = 32
                      To = 64
                      Adapt = Fidelity.PSG.MeetKind.ExtendSigned }
              Resource =
                Some(
                    Fidelity.PSG.BoundaryResourceUse.ReleaseOwned
                        { Declaration = resDeclId
                          Acquisition = acqSite
                          Cleanup = cleanupCitizenId })
              Participants = Set.empty
              SourceTypes = Map.empty }
        let accessRow : Fidelity.PSG.BoundaryResourceAccess =
            { Site = handleNodeId
              Source = handleNodeId
              Acquisition = acqSite
              Declaration = resDeclId
              Kind = Fidelity.PSG.BoundaryResourceAccessKind.ImmutableAlias
              Selection = []
              Cleanup = cleanupCitizenId
              Participants = Set.empty }
        let optionRep =
            Fidelity.PSG.ValueRepresentation.Union(
                [ "None", []; "Some", [ handleRep ] ],
                Some(8, 16, 8))
        let fcloseNumeric =
            { numeric with
                OccurrenceRepresentations =
                    numeric.OccurrenceRepresentations
                        .Add(handleNodeId, Ok handleRep)
                        .Add(acqSite, Ok optionRep) }
        let fcloseBoundary =
            { boundary with
                ResourceEvidence = Some fcloseEvidence
                ResourceDeclarations = boundary.ResourceDeclarations.Add(resDeclId, resDecl)
                ResourceAccesses = Map.ofList [ handleNodeId, accessRow ]
                Imports =
                    boundary.Imports
                        .Add(fopenImportId, fopenImport)
                        .Add(fcloseImportId, fcloseImport)
                Calls =
                    boundary.Calls
                        .Add(acqSite, acqCall)
                        .Add(releaseSite, releaseCall) }
        let fcloseObligations = convOb :: cleanupOb :: revision.Obligations
        let fcloseRev =
            { revision with
                CurrentClaims =
                    revision.CurrentClaims
                        .Add(convCitizenId, convOb)
                        .Add(cleanupCitizenId, cleanupOb)
                Obligations = fcloseObligations
                Emission =
                    { revision.Emission with
                        Boundary = fcloseBoundary
                        Numeric = fcloseNumeric } }
        let fcloseCallOp =
            MLIROp.ResourceCall(
                releaseSite,
                [ { SSA = V(910020, 0); Type = TOpaqueHandle(handleTypeId, 64, 8) } ],
                Some { SSA = V(910021, 0); Type = TInt(IntWidth 32) })
        let fcloseProof =
            catalog.Proof
            |> Option.map (fun p ->
                let src =
                    p.Source
                    |> Option.map (fun s ->
                        Core.Types.WitnessArtifacts.SourceProofReceipt(
                            fcloseRev,
                            fcloseObligations,
                            s.Query,
                            s.Evidence,
                            s.Premises,
                            s.NonVacuity))
                { p with Source = src; Obligations = fcloseObligations })
        let fcloseInput =
            { input with
                Operations = fcloseOp :: fcloseCallOp :: input.Operations
                Catalog =
                    Some
                        { catalog with
                            Scope = Alex.Correspondence.beginWholeGraphWitness fcloseRev
                            Proof = fcloseProof } }
        BackEnd.LLVM.BoundaryAdmission.validate fcloseInput target |> good
        let renderedFcloseDecl = BackEnd.LLVM.Lowering.renderResourceOperation target fcloseInput fcloseOp |> good
        Assert.Contains("llvm.func @fclose(!llvm.ptr) -> i32", renderedFcloseDecl)
        let renderedFcloseCall = BackEnd.LLVM.Lowering.renderResourceOperation target fcloseInput fcloseCallOp |> good
        Assert.Contains("llvm.call @fclose(", renderedFcloseCall)
        Assert.Contains(") : (!llvm.ptr) -> i32", renderedFcloseCall)

        // Negative control: 64-bit integer release return is refused by BoundaryAdmission.validate
        let badFcloseImport = { fcloseImport with Result = Some(Fidelity.PSG.BoundaryScalar.Integer(64, true)) }
        let badFcloseOp = MLIROp.ResourceImport badFcloseImport
        let badFcloseBoundary = { fcloseBoundary with Imports = fcloseBoundary.Imports.Add(fcloseImportId, badFcloseImport) }
        let badFcloseRev = { fcloseRev with Emission = { fcloseRev.Emission with Boundary = badFcloseBoundary } }
        let badFcloseInput =
            { input with
                Operations = badFcloseOp :: input.Operations
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness badFcloseRev } }
        match BackEnd.LLVM.BoundaryAdmission.validate badFcloseInput target with
        | Error msg -> Assert.Contains("the native signature differs from the exact acquisition/unary-void release profile", msg)
        | Ok () -> Assert.Fail("Expected BoundaryAdmission.validate to reject 64-bit integer release return")

        // 4. Non-lifecycle borrowed resource handle import (fgets/readdir/sqlite3_errmsg shape) and directional carrier checks
        let handleFormalId = Fidelity.PSG.NodeId 930001
        let handleImportId = Fidelity.PSG.NodeId 930002
        let handleBindingId = Fidelity.PSG.NodeId 930003
        let borrowedHandleImport : Fidelity.PSG.BoundaryImport =
            { baseImport with
                Identity = handleImportId
                Binding = handleBindingId
                Symbol = "use_borrowed_handle"
                Parameters = [ handleFormalId, Fidelity.PSG.BoundaryScalar.ResourceHandle(resDeclId, false) ]
                Result = Some(Fidelity.PSG.BoundaryScalar.Integer(32, true)) }
        let bhBoundary =
            { boundary with
                ResourceDeclarations = boundary.ResourceDeclarations.Add(resDeclId, resDecl)
                Imports = boundary.Imports.Add(handleImportId, borrowedHandleImport) }
        let bhRev = { revision with Emission = { revision.Emission with Boundary = bhBoundary } }
        let bhOp = MLIROp.ResourceImport borrowedHandleImport
        let bhInput =
            { input with
                Operations = bhOp :: input.Operations
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness bhRev } }
        BackEnd.LLVM.BoundaryAdmission.validate bhInput target |> good
        let renderedBhDecl = BackEnd.LLVM.Lowering.boundaryBufferRenderer target bhInput bhOp |> good
        Assert.Contains("llvm.func @use_borrowed_handle(!llvm.ptr) -> i32", renderedBhDecl)

        // Negative control 4a: returning a ResourceHandle from a non-lifecycle import is refused by BoundaryAdmission.validate
        let badBhImport = { borrowedHandleImport with Result = Some(Fidelity.PSG.BoundaryScalar.ResourceHandle(resDeclId, true)) }
        let badBhOp = MLIROp.ResourceImport badBhImport
        let badBhBoundary = { bhBoundary with Imports = bhBoundary.Imports.Add(handleImportId, badBhImport) }
        let badBhRev = { bhRev with Emission = { bhRev.Emission with Boundary = badBhBoundary } }
        let badBhInput =
            { input with
                Operations = badBhOp :: input.Operations
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness badBhRev } }
        match BackEnd.LLVM.BoundaryAdmission.validate badBhInput target with
        | Error msg -> Assert.Contains("the native signature has no exact current borrowed resource handle or carrier declaration", msg)
        | Ok () -> Assert.Fail("Expected BoundaryAdmission.validate to reject ResourceHandle return on non-lifecycle import")

        // Negative control 4b: BorrowedBytes in Parameters or ReadOnlyBytes in Result is refused by BoundaryAdmission.validate
        let bvDeclId = Fidelity.PSG.NodeId 940001
        let roDeclId = Fidelity.PSG.NodeId 940002
        let bvDecl : Fidelity.PSG.BoundaryBorrowedResultViewDeclaration =
            { Identity = bvDeclId
              Declaration = handleBindingId
              Body = handleBindingId
              Formals = [ handleFormalId ]
              Descriptor = bvDeclId
              OwnerParameter = 0
              OwnerFormal = handleFormalId
              Contract =
                { Binding = "Test.use_borrowed_handle"
                  Owner = 0
                  Content = BAREWire.Descriptors.BorrowedContent.Utf8Text
                  Extent = BAREWire.Descriptors.BorrowedExtent.NulTerminated
                  InvalidatedBy = [| BAREWire.Descriptors.BorrowInvalidation.AnyOwnerCall |]
                  Hypothesis = { Identity = "test-bv"; Version = "v1"; Source = "unit-test" } }
              DeclarationFacts = Map.empty
              Participants = Fidelity.PSG.ParticipantEvidence.Established [] }
        let roDecl : Fidelity.PSG.BoundaryReadOnlyBufferDeclaration =
            { Identity = roDeclId
              Declaration = handleBindingId
              Body = handleBindingId
              Formals = [ handleFormalId ]
              Descriptor = roDeclId
              Parameter = 0
              CountParameter = None
              BufferFormal = handleFormalId
              CountFormal = None
              Contract =
                { Binding = "Test.use_borrowed_handle"
                  Parameter = 0
                  Extent = BAREWire.Descriptors.ReadOnlyBufferExtent.UncountedNulTerminated
                  Content = BAREWire.Descriptors.BorrowedContent.Utf8Text
                  Retention = BAREWire.Descriptors.BufferRetention.DuringCall
                  Hypothesis = { Identity = "test-ro"; Version = "v1"; Source = "unit-test" } }
              DeclarationFacts = Map.empty
              Participants = Fidelity.PSG.ParticipantEvidence.Established [] }
        let dirBoundary =
            { bhBoundary with
                BorrowedResultViewDeclarations = bhBoundary.BorrowedResultViewDeclarations.Add(bvDeclId, bvDecl)
                ReadOnlyBufferDeclarations = bhBoundary.ReadOnlyBufferDeclarations.Add(roDeclId, roDecl) }

        // Positive control: ReadOnlyBytes (NulTerminated) in Parameters + BorrowedBytes in Result is admitted
        let goodDirImport =
            { borrowedHandleImport with
                Parameters = [ handleFormalId, Fidelity.PSG.BoundaryScalar.ReadOnlyBytes roDeclId ]
                Result = Some(Fidelity.PSG.BoundaryScalar.BorrowedBytes bvDeclId) }
        let goodDirBoundary = { dirBoundary with Imports = dirBoundary.Imports.Add(handleImportId, goodDirImport) }
        let goodDirDeclOp = MLIROp.FuncOp(BoundaryFuncDecl(goodDirImport, [ TMemRef(TInt(IntWidth 8)) ], [ TMemRef(TInt(IntWidth 8)) ]))
        let goodDirRev = { bhRev with Emission = { bhRev.Emission with Boundary = goodDirBoundary } }
        let goodDirInput =
            { input with
                Operations = goodDirDeclOp :: input.Operations
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness goodDirRev } }
        BackEnd.LLVM.BoundaryAdmission.validate goodDirInput target |> good

        // Negative control: BorrowedBytes in Parameters is rejected
        let badParamImport =
            { borrowedHandleImport with
                Parameters = [ handleFormalId, Fidelity.PSG.BoundaryScalar.BorrowedBytes bvDeclId ]
                Result = Some(Fidelity.PSG.BoundaryScalar.Integer(32, true)) }
        let badParamBoundary = { dirBoundary with Imports = dirBoundary.Imports.Add(handleImportId, badParamImport) }
        let badParamDeclOp = MLIROp.FuncOp(BoundaryFuncDecl(badParamImport, [ TMemRef(TInt(IntWidth 8)) ], [ TInt(IntWidth 32) ]))
        let badParamRev = { bhRev with Emission = { bhRev.Emission with Boundary = badParamBoundary } }
        let badParamInput =
            { input with
                Operations = badParamDeclOp :: input.Operations
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness badParamRev } }
        match BackEnd.LLVM.BoundaryAdmission.validate badParamInput target with
        | Error msg -> Assert.Contains("requires ABI realization for BorrowedBytes", msg)
        | Ok () -> Assert.Fail("Expected BoundaryAdmission.validate to reject BorrowedBytes parameter")

        // Negative control: ReadOnlyBytes in Result is rejected
        let badResultImport =
            { borrowedHandleImport with
                Parameters = [ handleFormalId, Fidelity.PSG.BoundaryScalar.ReadOnlyBytes roDeclId ]
                Result = Some(Fidelity.PSG.BoundaryScalar.ReadOnlyBytes roDeclId) }
        let badResultBoundary = { dirBoundary with Imports = dirBoundary.Imports.Add(handleImportId, badResultImport) }
        let badResultDeclOp = MLIROp.FuncOp(BoundaryFuncDecl(badResultImport, [ TMemRef(TInt(IntWidth 8)) ], [ TMemRef(TInt(IntWidth 8)) ]))
        let badResultRev = { bhRev with Emission = { bhRev.Emission with Boundary = badResultBoundary } }
        let badResultInput =
            { input with
                Operations = badResultDeclOp :: input.Operations
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness badResultRev } }
        match BackEnd.LLVM.BoundaryAdmission.validate badResultInput target with
        | Error msg -> Assert.Contains("requires ABI realization for ReadOnlyBytes", msg)
        | Ok () -> Assert.Fail("Expected BoundaryAdmission.validate to reject ReadOnlyBytes return")

        // Negative control: ReadOnlyBytes belonging to a different Declaration binding is rejected
        let wrongOwnerRoDecl = { roDecl with Declaration = Fidelity.PSG.NodeId 999999 }
        let wrongOwnerBoundary =
            { goodDirBoundary with
                ReadOnlyBufferDeclarations = goodDirBoundary.ReadOnlyBufferDeclarations.Add(roDeclId, wrongOwnerRoDecl) }
        let wrongOwnerRev = { bhRev with Emission = { bhRev.Emission with Boundary = wrongOwnerBoundary } }
        let wrongOwnerInput =
            { input with
                Operations = goodDirDeclOp :: input.Operations
                Catalog = Some { catalog with Scope = Alex.Correspondence.beginWholeGraphWitness wrongOwnerRev } }
        match BackEnd.LLVM.BoundaryAdmission.validate wrongOwnerInput target with
        | Error msg -> Assert.Contains("requires ABI realization for ReadOnlyBytes", msg)
        | Ok () -> Assert.Fail("Expected BoundaryAdmission.validate to reject ReadOnlyBytes with mismatched Declaration binding")
