/// Native object reuse follows Baker's domains and Alex's exact typed output.
/// Each accepted object retains its realized bitcode and complete tool recipe.
module BackEnd.LLVM.IncrementalRegions

open System
open System.IO
open System.Globalization
open System.Security.Cryptography
open System.Text
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline
open Core.Types.WitnessArtifacts
module J = Core.JsonEncoding

type ObjectReceipt = {
    Identity: string
    Key: string option
    SourceFingerprint: string
    TargetMlirSha256: string
    ObjectPath: string
    ObjectSha256: string
    BitcodePath: string
    BitcodeSha256: string
    Reused: bool
    Proofs: ProofConsumption list
}

[<NoEquality; NoComparison>]
type State = private { Objects: Map<string, ObjectReceipt> }

type Outcome = {
    Artifact: BackEndArtifact
    State: State
    Objects: ObjectReceipt list
    Compiled: string list
    Reused: string list
    Retired: string list
    ManifestPath: string
}

let private hash bytes = SHA256.HashData(bytes: byte array) |> Convert.ToHexString
let private textHash (value: string) = Encoding.UTF8.GetBytes value |> hash
let private fileHash path = File.ReadAllBytes path |> hash
let private encodeStrings values =
    values |> List.map (fun (value: string) -> value.Length.ToString(CultureInfo.InvariantCulture) + ":" + value) |> String.concat ""
let private optional render value = value |> Option.map render |> Option.toList |> encodeStrings
let private need result = Result.defaultWith failwith result
let private require condition reason = if not condition then failwith reason

/// The current recipe and code remain independent of unrelated claims. Only
/// proofs this source region consumed enter its retained-object key.
let internal objectKey recipe (region: RegionUnit) targetHash (proofs: ProofConsumption list) =
    let consumed =
        proofs
        |> List.map (fun proof -> encodeStrings [ proof.Claim.Identity; proof.Validity ])
        |> encodeStrings

    region.ContentHash |> Option.map (fun contentHash -> textHash (
        encodeStrings
            [
                recipe
                region.Region.Identity
                region.Region.Fingerprint
                contentHash
                targetHash
                consumed
            ]
    ))

let internal canReuse key (proofs: ProofConsumption list) (previous: ObjectReceipt) =
    Option.isSome key && previous.Key = key && List.forall (fun proof -> proof.Claim.Reusable) proofs

let private tools () =
    let paths = Environment.GetEnvironmentVariable("PATH") |> Option.ofObj |> Option.defaultValue "" |> _.Split(Path.PathSeparator)
    ["mlir-opt"; "mlir-translate"; "opt"; "llc"; "llvm-link"; "ld.lld"]
    |> List.map (fun name ->
        let executable = paths |> Array.map (fun directory -> Path.Combine(directory, name)) |> Array.tryFind File.Exists
                         |> Option.defaultWith (fun () -> failwith ("Required region tool missing: " + name))
        name, Path.GetFullPath executable, fileHash executable)

let private definitionDeclaration = function
    | MLIROp.FuncOp(FuncDef(name, arguments, results, _, _))
    | MLIROp.NoUnwindFunction(FuncDef(name, arguments, results, _, _)) ->
        Some(name, MLIROp.FuncOp(FuncDecl(name, List.map snd arguments, results, FuncVisibility.Private, [])))
    | _ -> None

let private declaration = function
    | MLIROp.FuncOp(FuncDecl(name, _, _, _, _)) as operation -> Some(name, operation)
    | MLIROp.FuncOp(BoundaryFuncDecl(row, _, _)) as operation -> Some(row.Symbol, operation)
    | MLIROp.FuncOp(IntrinsicWriteDecl row) as operation -> Some(row.Symbol, operation)
    | operation -> definitionDeclaration operation

/// Physical definition ownership survives target realization by exact symbol.
/// New backend helpers and all shared storage stay with the common domain.
let private partition (input: BackEndInput) (realized: BackEndInput) (regions: RegionUnit list) =
    let common = regions |> List.filter (fun region -> region.Region.Flavor = WitnessRegionKind.Common) |> List.exactlyOne
    let owners = regions |> List.collect (fun region ->
        region.Definitions |> List.choose (fun definition ->
            Alex.Correspondence.definitionSymbol definition.Operation |> Option.map (fun symbol -> symbol, region.Region.Identity))) |> Map.ofList
    let declarations = input.Operations |> List.choose declaration |> Map.ofList
    let owner operation =
        Alex.Correspondence.definitionSymbol operation |> Option.bind owners.TryFind |> Option.defaultValue common.Region.Identity
    regions |> List.map (fun region ->
        let operations = realized.Operations |> List.filter (fun operation -> owner operation = region.Region.Identity)
        let references =
            operations |> List.collect (Core.WitnessArtifacts.flatten >> Seq.toList)
            |> List.choose (function
                | MLIROp.FuncOp(FuncCall(_, name, _)) | MLIROp.FuncOp(FuncConstant(_, name, _)) -> Some name
                | _ -> None)
            |> Set.ofList
        let imports = references |> Set.toList |> List.choose (fun symbol ->
            let otherOwner = owners.TryFind symbol |> Option.exists ((<>) region.Region.Identity)
            let needsDeclaration =
                if region.Region.Flavor = WitnessRegionKind.Common then otherOwner
                else owners.TryFind symbol <> Some region.Region.Identity
            if not needsDeclaration then None else
            match declarations.TryFind symbol with
            | Some declaration -> Some declaration
            | None -> failwith (sprintf "Region '%s' lacks an exact typed import for '%s'" region.Region.Identity symbol))
        region, imports @ operations)

let private intact (row: ObjectReceipt) =
    require (File.Exists row.ObjectPath && fileHash row.ObjectPath = row.ObjectSha256) ("Retained object is missing or changed: " + row.Identity)
    require (File.Exists row.BitcodePath && fileHash row.BitcodePath = row.BitcodeSha256) ("Retained bitcode is missing or changed: " + row.Identity)

let private implementation (prior: State option) (input: BackEndInput) (context: BackEndContext) =
    try
        require (not context.EmitIntermediateOnly) "Selective object build requires native output"
        let target = context.TargetTripleOverride |> Option.defaultWith (fun () -> failwith "Selective object build requires a declared target triple")
        let catalog = input.Catalog |> Option.defaultWith (fun () -> failwith "Selective object build requires a current catalog")
        require (not catalog.Regions.IsEmpty) "Selective object build requires Baker's complete current region catalog"
        let revision = Alex.Correspondence.graph catalog.Scope
        let requiredMemory, consumedMemory = ArtifactProof.checkedTextConsumption input |> need
        let proofConsumptions = Core.WitnessArtifacts.finalizeConsumedProofsWithMemoryClaims requiredMemory consumedMemory catalog |> need
        let toolIdentities = tools ()
        let implementationIdentities =
            [typeof<BackEndInput>.Assembly; typeof<Alex.Generation.Request>.Assembly; typeof<Revision>.Assembly]
            |> List.map (fun assembly -> assembly.GetName().Name, fileHash assembly.Location)
        let link = context.NativeLink
        let recipe = encodeStrings [
            "region-objects-v1"; target; optional (fun (bits: int) -> bits.ToString(CultureInfo.InvariantCulture)) context.TargetPointerBits; optional id context.TargetCpu
            optional id context.PlatformOS; optional string context.RuntimeModel; string context.DeploymentMode
            optional id link.Sysroot; encodeStrings link.LibraryPaths; encodeStrings link.StartFiles; encodeStrings link.EndFiles
            optional id link.DynamicLinker; optional id link.LinkerScript; context.ExternLibraries |> Set.toList |> encodeStrings
            link.Archives |> List.map (fun input -> encodeStrings [input.Library;input.Path;input.Sha256]) |> encodeStrings
            toolIdentities |> List.map (fun (name, path, digest) -> encodeStrings [name; path; digest]) |> encodeStrings
            implementationIdentities |> List.map (fun (name, digest) -> encodeStrings [name; digest]) |> encodeStrings ]
        let directory =
            context.IntermediatesDir |> Option.defaultValue (Path.Combine(Path.GetDirectoryName(Path.GetFullPath context.OutputPath), "regions-" + Guid.NewGuid().ToString("N")))
        Directory.CreateDirectory directory |> ignore
        let realized =
            IntrinsicWriteRealization.realize context input
            |> Result.bind (Lowering.realizeEntryStorage context)
            |> Result.bind (RequirementRealization.realize (RequirementRealization.selectRuntime context target)) |> need
        let objects = partition input realized catalog.Regions |> List.map (fun (region, operations) ->
            let text = Lowering.renderTargetModule context input operations |> need
            let targetHash = textHash text
            let proofs = proofConsumptions[region.Region.Identity]
            let key = objectKey recipe region targetHash proofs
            match prior |> Option.bind (fun state -> state.Objects.TryFind region.Region.Identity) with
            | Some previous when canReuse key proofs previous ->
                intact previous
                { previous with Reused = true }
            | _ ->
                let unitDirectory = Path.Combine(directory, "region-" + textHash region.Region.Identity)
                Directory.CreateDirectory unitDirectory |> ignore
                let mlir = Path.Combine(unitDirectory, "module.mlir")
                let llvm = Path.Combine(unitDirectory, "module.ll")
                File.WriteAllText(mlir, text)
                Lowering.lowerToLLVMWithOwner context.NativeTools mlir llvm target context.TargetPointerBits |> need
                let storage, pool =
                    if region.Region.Flavor = WitnessRegionKind.Common then input.WritableStorage, revision.StaticStringPool else [], None
                let files = Codegen.compileToObjectWithImmutable context.NativeTools llvm (Path.Combine(unitDirectory, "module.o")) target context.TargetCpu storage pool (Codegen.immutableStorage operations) |> need
                { Identity = region.Region.Identity; Key = key; SourceFingerprint = region.Region.Fingerprint
                  TargetMlirSha256 = targetHash; ObjectPath = files.ObjectPath; ObjectSha256 = fileHash files.ObjectPath
                  BitcodePath = files.BitcodePath; BitcodeSha256 = fileHash files.BitcodePath; Reused = false; Proofs = proofs })
        let combined = Path.Combine(directory, "current-regions.bc")
        Codegen.combineBitcode context.NativeTools (objects |> List.map _.BitcodePath) combined |> need
        let combinedHash = fileHash combined
        let manifest = Path.Combine(directory, "region-object-manifest.json")
        let produce observe output =
            try
                List.iter intact objects
                require (fileHash combined = combinedHash) "Combined current bitcode changed before linking"
                observe combined |> need
                Codegen.linkObjects context.NativeTools (objects |> List.map _.ObjectPath) output target context.DeploymentMode context.ExternLibraries context.NativeLink input.WritableStorage |> need
                List.iter intact objects
                require (fileHash combined = combinedHash) "Combined current bitcode changed during linking"
                require (tools () = toolIdentities) "Region tool identities changed during realization"
                Ok ()
            with error -> Error error.Message
        let targetText = Lowering.renderTargetModule context input realized.Operations |> need
        let artifact = ArtifactProof.publishObserved input targetText context produce |> need
        List.iter intact objects
        let outputPath = match artifact with NativeBinary path -> path | _ -> failwith "Selective object backend did not return a native artifact"
        let currentIds = objects |> List.map _.Identity |> Set.ofList
        let retired = prior |> Option.map (fun state -> Set.difference (state.Objects.Keys |> Set.ofSeq) currentIds |> Set.toList) |> Option.defaultValue []
        let object (value: ObjectReceipt) =
            J.object [ "Identity", J.text value.Identity; "Key", J.optional J.text value.Key; "SourceFingerprint", J.text value.SourceFingerprint
                       "TargetMlirSha256", J.text value.TargetMlirSha256; "ObjectPath", J.text value.ObjectPath; "ObjectSha256", J.text value.ObjectSha256
                       "BitcodePath", J.text value.BitcodePath; "BitcodeSha256", J.text value.BitcodeSha256; "Reused", J.boolean value.Reused
                       "ConsumedProofs", value.Proofs |> J.list (fun proof ->
                           J.object ["Identity", J.text proof.Claim.Identity; "Validity", J.text proof.Validity
                                     "HypothesisIdentity", J.optional J.text proof.Claim.HypothesisIdentity; "HypothesisVersion", J.optional J.text proof.Claim.HypothesisVersion
                                     "HypothesisSource", J.optional J.text proof.Claim.HypothesisSource
                                     "Participants", proof.Claim.Participants |> J.list (fun row ->
                                         J.object ["Node", J.integer (NodeId.value row.Node); "Role", J.text (string row.Role)
                                                   "Ordinal", J.integer row.Ordinal; "Group", J.integer (NodeId.value row.Group)])
                                     "AbiIdentity", J.optional J.text proof.Claim.AbiIdentity
                                     "DestinationIdentity", J.optional J.text proof.Claim.DestinationIdentity; "Reusable", J.boolean proof.Claim.Reusable]) ]
        let tool (name, path, hash) = J.object [ "Item1", J.text name; "Item2", J.text path; "Item3", J.text hash ]
        J.object [ "schema", J.integer 1; "recipe", J.text recipe; "toolIdentities", J.list tool toolIdentities
                   "currentWitness", J.guid (Alex.Correspondence.witnessRun catalog.Scope)
                   "combinedBitcode", J.text combined; "combinedBitcodeSha256", J.text combinedHash
                   "linkedObjects", J.list object objects; "retired", J.list J.text retired
                   "artifact", J.text outputPath; "artifactSha256", J.text (fileHash outputPath)
                   "assumption", J.text "Exact region bitcode-to-object llc invocation and content identities; LLVM lowering/code generation trusted as in the full backend; no instruction equivalence theorem" ]
        |> J.pretty |> fun json -> File.WriteAllText(manifest, json)
        Ok { Artifact = artifact; State = { Objects = objects |> List.map (fun row -> row.Identity, row) |> Map.ofList }
             Objects = objects; Compiled = objects |> List.filter (fun row -> not row.Reused) |> List.map _.Identity
             Reused = objects |> List.filter _.Reused |> List.map _.Identity; Retired = retired; ManifestPath = manifest }
    with error -> Error ("Selective native compilation refused: " + error.Message)

/// Fresh whole-current source/MLIR/native proof admission surrounds every link,
/// including links that retain every eligible scalar native object.
let compile prior input context =
    WitnessedInput.compileWithBoundary BoundaryAdmission.validate (implementation prior) input context
