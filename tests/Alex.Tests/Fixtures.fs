module Alex.Tests.Fixtures

open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
open Alex.Dialects.Core.Types
open Alex.Traversal.TransferTypes
open Alex.XParsec.PSGCombinators
module Zipper = Alex.Traversal.PSGZipper

let require label = Option.defaultWith (fun () -> failwith label)

/// A portable-text assertion; deferred source intent is never empty text.
let requirePortableText = function
    | Available text -> text
    | NeedsTargetRealization -> failwith "This component expected portable text, but its intent requires target realization."

/// Low-level target formatter only; this grants no catalog or execution proof.
let renderBackendText (input: Core.Types.Pipeline.BackEndInput) =
    BackEnd.LLVM.Lowering.renderRealizedModule input.PointerBits input.ModuleName input.Operations
    |> Result.defaultWith failwith

/// Runs the real tool over text serialized from Alex operations. A missing tool
/// fails the test. These are component gates, not language or native-run oracles.
let mlirOpt (arguments: string list) (input: string) : string =
    let start = System.Diagnostics.ProcessStartInfo("mlir-opt", UseShellExecute = false,
                                                   RedirectStandardInput = true,
                                                   RedirectStandardOutput = true,
                                                   RedirectStandardError = true)
    for argument in arguments do start.ArgumentList.Add argument
    use child = new System.Diagnostics.Process(StartInfo = start)
    if not (child.Start()) then failwith "Cannot start mlir-opt"
    let stdout, stderr = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
    child.StandardInput.Write(input: string)
    child.StandardInput.Close()
    if not (child.WaitForExit 20000) then
        child.Kill(true)
        child.WaitForExit()
        failwith "mlir-opt component verification timed out"
    let output, errors = stdout.GetAwaiter().GetResult(), stderr.GetAwaiter().GetResult()
    Xunit.Assert.True(child.ExitCode = 0, $"mlir-opt exited {child.ExitCode}:\n{errors}\nInput:\n{input}")
    output

/// A backend component with no target realization authority.
let unrealizedBackendContext : Core.Types.Pipeline.BackEndContext =
    { NativeTools = Composer.Hosting.ManagedTools.create(); Timing = Core.Timing.silent(); OutputPath = "unused"; IntermediatesDir = None
      TargetTripleOverride = None; TargetPointerBits = None; PlatformStackCapacity = None; TargetCpu = None
      PlatformOS = None; RuntimeModel = None
      DeploymentMode = Core.Types.Dialects.Console; EmitIntermediateOnly = false
      ExternLibraries = Set.empty; NativeLink = Core.Types.Pipeline.NativeLinkOptions.Empty
      EmbeddedTarget = None; XtensaTarget = None; Deploy = false }

/// Source edits invalidate the publication before any new zipper is created.
/// All semantic premises remain present for source revalidation or refusal.
let unpublished (graph: SemanticGraph) =
    Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.invalidate graph

/// Read the source owners' current facts, without settling any replacement.
/// Baker Saturation Architecture §3 assigns renewal to each owning fold;
/// publication must preserve exact proof support or report its withdrawal.
/// Callers must use the returned graph when constructing their zipper/context.
let prepareSource (graph: SemanticGraph) =
    match graph |> unpublished |> Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.prepare with
    | Result.Ok prepared -> prepared
    | Result.Error failures ->
        failures |> List.map (fun failure -> sprintf "%A: %s" failure.Occurrence failure.Reason)
        |> String.concat "\n" |> failwith

let private settleComponentObligations graph =
    graph
        |> Clef.Compiler.Nanopass.MemorySettlement.normalize
        |> Clef.Compiler.Nanopass.SpatialSettlement.normalize
        |> Clef.Compiler.Nanopass.BoundarySettlement.normalize

/// Initial settlement for explicitly constructed scalar component graphs.
/// A held callable contract is not repaired by this data-only fixture path.
let settleDataComponent (graph: SemanticGraph) =
    let facts = graph.Codata.Value
    if not facts.CallableContracts.IsEmpty || not facts.CallableCarriers.IsEmpty then
        failwith "The data component fixture cannot renew callable owners."
    graph
    |> unpublished
    |> Clef.Compiler.Nanopass.NumericSettlement.normalize
    |> settleComponentObligations
    |> prepareSource

/// Explicit receiving-contract ownership for hand-built callable components.
/// The caller supplies and checks its carrier/flow/layout facts. As in
/// NativeService's final forward fold, numeric ownership precedes the contract
/// recipe and later obligation owners. This is initial settlement only: held
/// receiving contracts must go through their current owners or prepareSource.
/// No failed publication triggers repair.
let settleCallableComponent (graph: SemanticGraph) =
    if not graph.Codata.Value.CallableContracts.IsEmpty then
        failwith "The callable component fixture cannot replay numeric settlement for held receiving contracts."
    let graph = graph |> unpublished |> Clef.Compiler.Nanopass.NumericSettlement.normalize
    let facts = graph.Codata.Value
    let contracts, carriers =
        Clef.Compiler.Baker.Recipes.CallableContractRecipes.settle
            graph facts.EnvironmentLayouts facts.CallableContracts facts.CallableCarriers
    let storage =
        Clef.Compiler.Baker.Ingredients.CallableContracts.refreshStorage carriers facts.MutableCallableStorage
    let facts =
        { facts with
            CallableContracts = contracts
            CallableCarriers = carriers
            MutableCallableStorage = storage }
    { graph with Codata = lazy facts }
    |> settleComponentObligations
    |> prepareSource

/// The published identity of a source node.
let psg (id: NodeId) : Fidelity.PSG.NodeId =
    Clef.Compiler.Baker.Ingredients.PublishedFactRows.nodeId id

/// The number of a published identity, for diagnostics and expected text.
let psgValue (Fidelity.PSG.NodeId value) = value

/// The source identity a published identity was published from.
let sourceId (Fidelity.PSG.NodeId value) : NodeId = NodeId value

/// Publish the source's already settled target and facts as the one revision
/// Alex and the backend receive. No caller supplies another physical target.
let publish (graph: SemanticGraph) : Fidelity.PSG.Revision =
    match Core.Witnessing.publish graph with
    | Result.Ok revision -> revision
    | Result.Error reason -> failwith reason

/// Publication under the platform the source itself selected, as its result.
let tryPublish (graph: SemanticGraph) : Result<Fidelity.PSG.Revision, string> =
    Core.Witnessing.publish graph

/// Admission happens at publication. A graph that is unpublished, or changed
/// after its source projection, is refused there; this returns the refusal text.
/// A graph that publication admits fails the test.
let publicationRefusal (graph: SemanticGraph) : string =
    match Core.Witnessing.publish graph with
    | Result.Ok _ -> failwith "Publication admitted a graph the test requires it to refuse"
    | Result.Error reason -> reason

/// Witness one published revision through Composer's hand-off to Alex.
/// Intermediate layers are written by independent sinks: every layer started
/// by this witnessing is awaited here, and a layer that failed fails the test,
/// before the caller reads any intermediate file or the refusal.
let witness (revision: Fidelity.PSG.Revision) targetPlatform intermediatesDir linkedLibraries sourceProof
    : Result<Core.Types.Pipeline.BackEndInput * Set<string>, string> =
    match Core.Witnessing.witness revision targetPlatform intermediatesDir linkedLibraries sourceProof with
    | Result.Ok outcome ->
        Xunit.Assert.Empty(Core.IntermediateSinks.awaitAll outcome.Layers)
        Result.Ok (outcome.Input, outcome.Links)
    | Result.Error refusal ->
        Xunit.Assert.Empty(Core.IntermediateSinks.awaitAll refusal.Layers)
        Result.Error refusal.Reason

/// The revision with the layout contract of every lazy value withdrawn. Each lazy
/// value and its occurrence remain, so a reader still knows the node as a lazy value.
let withoutLazyContracts (revision: Fidelity.PSG.Revision) : Fidelity.PSG.Revision =
    let storage = revision.Emission.Storage
    { revision with Emission = { revision.Emission with Storage = { storage with Lazies = Map.empty } } }

/// What Alex answers at its entry to a revision that it must refuse.
let entryRefusal (revision: Fidelity.PSG.Revision) : Alex.Generation.Refusal =
    match Alex.Generation.generate { Revision = revision; Target = Alex.Target.CPU; LinkedLibraries = Set.empty } with
    | Result.Error refusal -> refusal
    | Result.Ok _ -> failwith "Alex witnessed a revision that it must refuse"

/// The proof a catalog carries into a backend: the obligations of the revision its
/// scope holds, their transcription, and their discharge by the solver in this run.
let proofEnvelope (scope: Alex.Correspondence.SemanticScope) : Core.Types.WitnessArtifacts.ProofEnvelope =
    let held = Alex.Correspondence.graph scope
    { Scope = scope
      Source = Some (Core.ProofDispatch.dischargeSource held None |> Result.defaultWith failwith)
      Obligations = held.Obligations
      Operations = Alex.Traversal.SMTTransfer.operations held.Obligations |> Result.defaultWith failwith
      Text = Alex.Traversal.SMTTransfer.transfer held.Obligations |> Result.defaultWith failwith
      Mlir = None }

/// Check a complete program with explicit source-declared scalar platform
/// authority. NativeService already settles and publishes every witness domain;
/// preserve those exact contracts and proof identities instead of replaying owners.
/// No host defaults or empty projection stand in for source settlement.
let checkScalarProgram source path =
    let representation: NumericRepresentation =
        { Name="int32"; Capability="native"; Family="int"; Bits=32
          MinMagnitude="-2147483648"; MaxMagnitude="2147483647"; Boundary="wrap" }
    let unsignedRepresentation: NumericRepresentation =
        { Name="uint32"; Capability="native"; Family="uint"; Bits=32
          MinMagnitude="0"; MaxMagnitude="4294967295"; Boundary="wrap" }
    let narrowRepresentation: NumericRepresentation =
        { Name="int8"; Capability="native"; Family="int"; Bits=8
          MinMagnitude="-128"; MaxMagnitude="127"; Boundary="wrap" }
    let authority = """module PublishedAuthority
type WidthDeclaration = { Name: string; Bits: int }
type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }
type TargetCore = { Runtime: string; Widths: WidthDeclaration array; Representations: Representation array }
type PlatformDescription = { Id: string; Core: TargetCore option }
let description = {
    Id = "published-boundary-witness"
    Core = Some {
        Runtime = "libc"
        Widths = [| { Name="Pointer"; Bits=64 }; { Name="Register"; Bits=32 } |]
        Representations = [|
            { Name="int8"; Capability="native"; Family="int"; Bits=8; MinMagnitude="-128"; MaxMagnitude="127"; Boundary="wrap" }
            { Name="int32"; Capability="native"; Family="int"; Bits=32; MinMagnitude="-2147483648"; MaxMagnitude="2147483647"; Boundary="wrap" }
            { Name="uint32"; Capability="native"; Family="uint"; Bits=32; MinMagnitude="0"; MaxMagnitude="4294967295"; Boundary="wrap" } |] } }
"""
    let platform: PlatformContext =
        { PlatformId="published-boundary-witness"; Dimensions=Map.ofList ["Pointer",64; "Register",32]
          Representations=Map.ofList [representation.Name, representation; unsignedRepresentation.Name, unsignedRepresentation; narrowRepresentation.Name, narrowRepresentation]; EndpointReturns=Map.empty
          PlatformLibraryPath=None; PlatformLoading = None; PlatformDescription =Some "PublishedAuthority.description"; PlatformArchitecture=None; PlatformOS=None
          PlatformSourcePaths=Set.singleton (System.IO.Path.GetFullPath "published-authority.clef"); Predicates=Map.empty; FreestandingStartup=None; SubstrateKind=None
          RuntimeModel=Some RuntimeModel.Libc; AvailableMemorySpaces=[]; DefaultMemorySpace=None
          ClockFrequencyMhz=None; NsPerWeightUnit=None ; ProjectMemoryPolicy = None}
    let parse source path =
        match Clef.Compiler.NativeService.parseStringWithDefaults source path with
        | Clef.Compiler.NativeService.ParseSuccess input -> input
        | Clef.Compiler.NativeService.ParseError errors -> failwithf "Scalar program did not parse: %A" errors
    let result = Clef.Compiler.NativeService.checkParsedInputsWithPlatform [parse authority "published-authority.clef"; parse source path] (Some platform)
    let errors = result.Diagnostics |> List.filter (fun diagnostic ->
        diagnostic.Severity = Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    if not errors.IsEmpty then failwithf "Source did not admit scalar program: %A" errors
    result.Graph

/// Check a complete program through the pipeline a compilation uses, under a platform
/// description that offers every native integer representation. The graph is returned
/// as the compiler service settled it. No step of the pipeline is run again here.
/// With program spaces the description also declares an immutable and a writable space
/// for the values that live as long as the program.
let private checkComplete (programSpaces: bool) (registerBits: int) (source: string) (path: string) : SemanticGraph =
    let offered =
        [ "int8", "int", 8, "-128", "127"
          "uint8", "uint", 8, "0", "255"
          "int32", "int", 32, "-2147483648", "2147483647"
          "uint32", "uint", 32, "0", "4294967295"
          "int64", "int", 64, "-9223372036854775808", "9223372036854775807"
          "uint64", "uint", 64, "0", "18446744073709551615" ]
    let declared =
        offered
        |> List.map (fun (name, family, bits, low, high) ->
            sprintf "            { Name=\"%s\"; Capability=\"native\"; Family=\"%s\"; Bits=%d; MinMagnitude=\"%s\"; MaxMagnitude=\"%s\"; Boundary=\"wrap\" }" name family bits low high)
        |> String.concat "\n"
    let authority =
        "module PublishedAuthority\n" +
        "type WidthDeclaration = { Name: string; Bits: int }\n" +
        "type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }\n" +
        "type TargetCore = { Runtime: string; Widths: WidthDeclaration array; Representations: Representation array }\n" +
        (if programSpaces then
            "type MemorySpace = { Name: string; Kind: string; Capacity: int; Alignment: int; Granularity: int; Growth: string; Access: string; Base: int option }\n" +
            "type ProgramLifetimeSpaces = { Immutable: string; Mutable: string option }\n" +
            "type PlatformDescription = { Id: string; Core: TargetCore option; Spaces: MemorySpace array; ProgramLifetime: ProgramLifetimeSpaces option }\n" +
            "let image = { Name = \"image\"; Kind = \"rodata\"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = \"fixed\"; Access = \"r\"; Base = None }\n" +
            "let state = { Name = \"state\"; Kind = \"data\"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = \"fixed\"; Access = \"rw\"; Base = None }\n"
         else
            "type PlatformDescription = { Id: string; Core: TargetCore option }\n") +
        "let description = {\n    Id = \"complete-witness\"\n    Core = Some {\n        Runtime = \"libc\"\n" +
        sprintf "        Widths = [| { Name=\"Pointer\"; Bits=64 }; { Name=\"Register\"; Bits=%d } |]\n" registerBits +
        "        Representations = [|\n" + declared + " |] }" +
        (if programSpaces then
            "\n    Spaces = [| image; state |]\n    ProgramLifetime = Some { Immutable = \"image\"; Mutable = Some \"state\" }"
         else "") +
        " }\n"
    let representations =
        offered
        |> List.map (fun (name, family, bits, low, high) ->
            name, ({ Name=name; Capability="native"; Family=family; Bits=bits; MinMagnitude=low; MaxMagnitude=high; Boundary="wrap" }: NumericRepresentation))
        |> Map.ofList
    let platform: PlatformContext =
        { PlatformId="complete-witness"; Dimensions=Map.ofList ["Pointer",64; "Register",registerBits]
          Representations=representations; EndpointReturns=Map.empty
          PlatformLibraryPath=None; PlatformLoading = None; PlatformDescription =Some "PublishedAuthority.description"; PlatformArchitecture=None; PlatformOS=None
          PlatformSourcePaths=Set.singleton (System.IO.Path.GetFullPath "published-authority.clef"); Predicates=Map.empty; FreestandingStartup=None; SubstrateKind=None
          RuntimeModel=Some RuntimeModel.Libc; AvailableMemorySpaces=[]; DefaultMemorySpace=None
          ClockFrequencyMhz=None; NsPerWeightUnit=None ; ProjectMemoryPolicy = None}
    let parse source path =
        match Clef.Compiler.NativeService.parseStringWithDefaults source path with
        | Clef.Compiler.NativeService.ParseSuccess input -> input
        | Clef.Compiler.NativeService.ParseError errors -> failwithf "Program did not parse: %A" errors
    let result = Clef.Compiler.NativeService.checkParsedInputsWithPlatform [parse authority "published-authority.clef"; parse source path] (Some platform)
    let errors = result.Diagnostics |> List.filter (fun diagnostic ->
        diagnostic.Severity = Clef.Compiler.PSGSaturation.SemanticGraph.Diagnostics.NativeDiagnosticSeverity.Error)
    if not errors.IsEmpty then failwithf "Source did not admit the program: %A" errors
    result.Graph

/// Check a complete program under a description that declares no program space.
let checkProgram (registerBits: int) (source: string) (path: string) : SemanticGraph =
    checkComplete false registerBits source path

/// Check a complete program under a description that declares the program spaces. A
/// program that initializes a value at module level requires the writable space.
let checkProgramWithSpaces (registerBits: int) (source: string) (path: string) : SemanticGraph =
    checkComplete true registerBits source path

/// Complete the demand owner's source step after a deliberate fixture edit,
/// then publish every domain. This never repairs other owners' proof relations.
let settleDemand (graph: SemanticGraph) =
    graph |> unpublished |> Clef.Compiler.Nanopass.OrdinaryDemand.normalize |> prepareSource

/// Retraction tests must establish the actual source refusal before exercising
/// passive consumers with the unpublished graph. No empty authority is supplied.
let refusePublication (reasonFragment: string) (graph: SemanticGraph) =
    let graph = graph |> unpublished |> Clef.Compiler.Nanopass.OrdinaryDemand.normalize
    match Clef.Compiler.PSGSaturation.SemanticGraph.WitnessEmission.prepare graph with
    | Result.Ok _ -> failwith "An invalid component fixture was accepted by source publication"
    | Result.Error failures ->
        if not (failures |> List.exists (fun failure -> failure.Reason.Contains(reasonFragment, System.StringComparison.OrdinalIgnoreCase))) then
            failwithf "Expected source refusal containing '%s', got %A" reasonFragment failures
        graph

let coeffects (_revision: Fidelity.PSG.Revision) pointerBits : TransferCoeffects =
    { Platform =
        { TargetArch = { Register = Ok pointerBits; Pointer = Ok pointerBits }
          LinkedLibraries = Set.empty }
      TargetPlatform = Alex.Target.CPU }

let atChild childId (position: Zipper.PSGZipper) =
    let index = position.Focus.Children |> List.findIndex ((=) childId)
    Zipper.down index position |> require "Fixture child is missing"

let matchAt parser (position: Zipper.PSGZipper) pointerBits operands =
    tryMatchWithDiagnostics parser position.Graph position.Focus position
        (coeffects position.Graph pointerBits) operands

let scratchRoot =
    System.IO.Path.GetFullPath(
        System.IO.Path.Combine(
            __SOURCE_DIRECTORY__,
            "../../test-results/scratch"
        )
    )

let defaultPlatformProjectPath =
    System.IO.Path.GetFullPath(
        System.IO.Path.Combine(
            __SOURCE_DIRECTORY__,
            "../../../Fidelity.Platform/Profiles/Linux_x86_64_Default/Fidelity.Platform.fidproj"
        )
    )

let bareWireBindingMetadataProjectPath =
    System.IO.Path.GetFullPath(
        System.IO.Path.Combine(
            __SOURCE_DIRECTORY__,
            "../../../BAREWire/src/BAREWire.BindingMetadata.fidproj"
        )
    )

let rewritePlatformProject (text: string) =
    let platform = defaultPlatformProjectPath.Replace('\\', '/')
    text.Split('\n')
    |> Array.map (fun line ->
        if line.TrimStart().StartsWith("platform =", System.StringComparison.Ordinal) then
            sprintf "platform = { path = \"%s\" }" platform
        else
            line)
    |> String.concat "\n"

type ManifestArchiveReceipt = {
    ManifestSha256: string
    Tools: Composer.Hosting.NativeToolchain.VerifiedTool list
    Commands: string list
    SourcePath: string
    SourceSha256: string
    BitcodePath: string
    BitcodeSha256: string
    ObjectPath: string
    ObjectSha256: string
    ArchivePath: string
    ArchiveSha256: string
    ReceiptPath: string
}

let private sha256Hex (bytes: byte array) =
    System.Security.Cryptography.SHA256.HashData bytes |> System.Convert.ToHexString

let private packDeterministicArchive (memberName: string) (exportedSymbols: string list) (memberBytes: byte array) : byte array =
    let encodeAscii (text: string) = System.Text.Encoding.ASCII.GetBytes text
    let writeBigEndianUInt32 (value: int) =
        [| byte ((value >>> 24) &&& 0xFF)
           byte ((value >>> 16) &&& 0xFF)
           byte ((value >>> 8) &&& 0xFF)
           byte (value &&& 0xFF) |]
    let arHeader (name: string) (size: int) =
        let text =
            name.PadRight(16)
            + "0".PadRight(12)
            + "0".PadRight(6)
            + "0".PadRight(6)
            + "644".PadRight(8)
            + size.ToString(System.Globalization.CultureInfo.InvariantCulture).PadRight(10)
            + "`\n"
        encodeAscii text
    let symbolNames =
        exportedSymbols
        |> List.collect (fun sym -> (encodeAscii sym |> Array.toList) @ [ 0uy ])
        |> List.toArray
    let symtabBodyLength = 4 + (4 * exportedSymbols.Length) + symbolNames.Length
    let symtabPaddedLength = symtabBodyLength + (symtabBodyLength % 2)
    let firstMemberOffset = 8 + 60 + symtabPaddedLength
    let symtabBody =
        [| yield! writeBigEndianUInt32 exportedSymbols.Length
           for _ in exportedSymbols do
               yield! writeBigEndianUInt32 firstMemberOffset
           yield! symbolNames
           if symtabBodyLength % 2 = 1 then
               yield byte '\n' |]
    [| yield! encodeAscii "!<arch>\n"
       yield! arHeader "/" symtabBodyLength
       yield! symtabBody
       yield! arHeader (memberName + "/") memberBytes.Length
       yield! memberBytes
       if memberBytes.Length % 2 = 1 then
           yield byte '\n' |]

/// Build a static archive from LLVM IR source in the repository using only tools
/// verified against Composer's toolchain manifest (#127), and record a JSON receipt
/// with tool identities, commands, and input/output SHA-256 digests.
let buildManifestArchiveWithOverride
    (overrideDirectory: string option)
    (directory: string)
    (archiveName: string)
    (memberName: string)
    (exportedSymbols: string list)
    (llvmIr: string)
    : Result<ManifestArchiveReceipt, string> =
    System.IO.Directory.CreateDirectory directory |> ignore
    Composer.Hosting.ManagedTools.withOwner (fun rawOwner ->
        let effectiveOverride =
            match overrideDirectory with
            | Some _ -> overrideDirectory
            | None -> Composer.Hosting.NativeToolchain.configuredOverride ()
        match Composer.Hosting.NativeToolchain.verify rawOwner effectiveOverride [ "opt"; "ld.lld" ] with
        | Result.Error reason -> Result.Error reason
        | Result.Ok toolchain ->
            let launched = ResizeArray<Composer.Hosting.NativeToolchain.VerifiedTool>()
            let owner = Composer.Hosting.NativeToolchain.bind toolchain launched.Add rawOwner
            let stem = System.IO.Path.GetFileNameWithoutExtension memberName
            let sourcePath = System.IO.Path.Combine(directory, stem + ".ll")
            let bitcodePath = System.IO.Path.Combine(directory, stem + ".bc")
            let objectPath = System.IO.Path.Combine(directory, memberName)
            let archivePath = System.IO.Path.Combine(directory, archiveName)
            let receiptPath = System.IO.Path.Combine(directory, System.IO.Path.GetFileNameWithoutExtension archiveName + ".build-receipt.json")
            System.IO.File.WriteAllText(sourcePath, llvmIr)
            let optArgs = [ "-passes=no-op-module"; "-module-summary"; "-module-hash"; sourcePath; "-o"; bitcodePath ]
            let lldArgs = [ "-r"; "--lto-O0"; "--lto-CGO0"; bitcodePath; "-o"; objectPath ]
            let runStep tool args =
                Composer.Hosting.Tool.runSynchronously owner (Composer.Hosting.ToolRequest.create tool args)
                |> Result.bind (fun output ->
                    if output.ExitCode = 0 then Result.Ok ()
                    else Result.Error (sprintf "%s exited %d: %s%s" tool output.ExitCode output.StandardError output.StandardOutput))
            match runStep "opt" optArgs |> Result.bind (fun () -> runStep "ld.lld" lldArgs) with
            | Result.Error reason -> Result.Error reason
            | Result.Ok () ->
                let sourceBytes = System.IO.File.ReadAllBytes sourcePath
                let bitcodeBytes = System.IO.File.ReadAllBytes bitcodePath
                let objectBytes = System.IO.File.ReadAllBytes objectPath
                let archiveBytes = packDeterministicArchive memberName exportedSymbols objectBytes
                System.IO.File.WriteAllBytes(archivePath, archiveBytes)
                let sourceSha256 = sha256Hex sourceBytes
                let bitcodeSha256 = sha256Hex bitcodeBytes
                let objectSha256 = sha256Hex objectBytes
                let archiveSha256 = sha256Hex archiveBytes
                let commands =
                    [ String.concat " " ("opt" :: optArgs)
                      String.concat " " ("ld.lld" :: lldArgs) ]
                let J = Core.JsonEncoding.object
                let json =
                    Core.JsonEncoding.object [
                        "manifestSha256", Core.JsonEncoding.text toolchain.ManifestSha256
                        "tools", Core.JsonEncoding.list (fun (t: Composer.Hosting.NativeToolchain.VerifiedTool) ->
                            J [ "name", Core.JsonEncoding.text t.Name
                                "path", Core.JsonEncoding.text t.Path
                                "version", Core.JsonEncoding.text t.Version
                                "sha256", Core.JsonEncoding.text t.Sha256 ]) toolchain.Tools
                        "commands", Core.JsonEncoding.list Core.JsonEncoding.text commands
                        "sourcePath", Core.JsonEncoding.text sourcePath
                        "sourceSha256", Core.JsonEncoding.text sourceSha256
                        "bitcodePath", Core.JsonEncoding.text bitcodePath
                        "bitcodeSha256", Core.JsonEncoding.text bitcodeSha256
                        "objectPath", Core.JsonEncoding.text objectPath
                        "objectSha256", Core.JsonEncoding.text objectSha256
                        "archivePath", Core.JsonEncoding.text archivePath
                        "archiveSha256", Core.JsonEncoding.text archiveSha256
                    ]
                    |> Core.JsonEncoding.pretty
                System.IO.File.WriteAllText(receiptPath, json)
                Result.Ok {
                    ManifestSha256 = toolchain.ManifestSha256
                    Tools = toolchain.Tools
                    Commands = commands
                    SourcePath = sourcePath
                    SourceSha256 = sourceSha256
                    BitcodePath = bitcodePath
                    BitcodeSha256 = bitcodeSha256
                    ObjectPath = objectPath
                    ObjectSha256 = objectSha256
                    ArchivePath = archivePath
                    ArchiveSha256 = archiveSha256
                    ReceiptPath = receiptPath
                })

let buildManifestArchive directory archiveName memberName exportedSymbols llvmIr =
    match buildManifestArchiveWithOverride None directory archiveName memberName exportedSymbols llvmIr with
    | Result.Ok receipt -> receipt
    | Result.Error reason -> failwithf "Manifest archive fixture build failed: %s" reason

let writeAuthoritySource =
    String.concat "\n" [
        "module WriteAuthority"
        "type WidthDeclaration = { Name: string; Bits: int }"
        "type Representation = { Name: string; Capability: string; Family: string; Bits: int; MinMagnitude: string; MaxMagnitude: string; Boundary: string }"
        "type TargetCore = { Arch: string; Os: string; Runtime: string; Triple: string; Widths: WidthDeclaration array; Representations: Representation array }"
        "type MemorySpace = { Name: string; Kind: string; Capacity: int; Alignment: int; Granularity: int; Growth: string; Access: string; Base: int option }"
        "type ProgramLifetimeSpaces = { Immutable: string; Mutable: string option }"
        "type Contract = { Floor: int; AtMost: string }"
        "type Endpoint = { Name: string; Location: string; Address: string; Contracts: Contract array }"
        "type BoundarySurface = { Endpoints: Endpoint array }"
        "type PlatformDescription = { Id: string; Core: TargetCore option; Spaces: MemorySpace array; ProgramLifetime: ProgramLifetimeSpaces option; Surfaces: BoundarySurface array }"
        "let data = { Name = \"data\"; Kind = \"data\"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = \"fixed\"; Access = \"rw\"; Base = None }"
        "let stack = { Name = \"stack\"; Kind = \"stack\"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = \"down\"; Access = \"rw\"; Base = None }"
        "let rodata = { Name = \"rodata\"; Kind = \"rodata\"; Capacity = 4096; Alignment = 16; Granularity = 16; Growth = \"fixed\"; Access = \"r\"; Base = None }"
        "let write = { Name = \"write\"; Location = \"syscall-number\"; Address = \"1\"; Contracts = [| { Floor = -4095; AtMost = \"count\" } |] }"
        "let description = { Id = \"intrinsic-write-test\""
        "                    Core = Some { Arch = \"x86_64\"; Os = \"linux\"; Runtime = \"libc\"; Triple = \"x86_64-unknown-linux-gnu\"; Widths = [| { Name = \"Pointer\"; Bits = 64 }; { Name = \"Register\"; Bits = 64 } |]; Representations = [| { Name = \"octet\"; Capability = \"native\"; Family = \"uint\"; Bits = 8; MinMagnitude = \"0\"; MaxMagnitude = \"255\"; Boundary = \"wrap\" }; { Name = \"signed32\"; Capability = \"native\"; Family = \"int\"; Bits = 32; MinMagnitude = \"-2147483648\"; MaxMagnitude = \"2147483647\"; Boundary = \"wrap\" }; { Name = \"signed64\"; Capability = \"native\"; Family = \"int\"; Bits = 64; MinMagnitude = \"-9223372036854775808\"; MaxMagnitude = \"9223372036854775807\"; Boundary = \"wrap\" }; { Name = \"unsigned32\"; Capability = \"native\"; Family = \"uint\"; Bits = 32; MinMagnitude = \"0\"; MaxMagnitude = \"4294967295\"; Boundary = \"wrap\" }; { Name = \"unsigned64\"; Capability = \"native\"; Family = \"uint\"; Bits = 64; MinMagnitude = \"0\"; MaxMagnitude = \"18446744073709551615\"; Boundary = \"wrap\" } |] }"
        "                    Spaces = [| rodata; data; stack |]; ProgramLifetime = Some { Immutable = \"rodata\"; Mutable = Some \"data\" }; Surfaces = [| { Endpoints = [| write |] } |] }"
        ""
    ]
