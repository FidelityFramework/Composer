/// Differential realization follows Baker's regions and Alex's exact typed output.
/// Each region retains its realized summary bitcode. One LLD link over the
/// region set, with a project-bound ThinLTO cache, is the only code generator
/// (ledger BACKEND-ROUTE, DIFFERENTIAL-EVERY-TARGET): no `llc`, no
/// Composer-managed objects and no `llvm-link`.
module BackEnd.LLVM.DifferentialRegions

open System
open System.IO
open System.Globalization
open System.Security.Cryptography
open System.Text
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Core.Types.Pipeline
open Core.Types.WitnessArtifacts
open Composer.Hosting
module J = Core.JsonEncoding

/// One LTO cache entry: LLD's generated code for one region module.
type CacheEntry = { Name: string; Sha256: string; Created: bool }

type BitcodeReceipt = {
    Identity: string
    Key: string option
    CallableInterfaceDigest: string
    SemanticRealizationDigest: string
    TargetMlirSha256: string
    BitcodePath: string
    BitcodeSha256: string
    /// The retained bitcode was linked without lowering or `opt`, and LLD took
    /// its code from the cache: no cache entry for this region was created.
    Reused: bool
    Proofs: ProofConsumption list
    /// Cache entries whose definitions belong to this region.
    Cache: CacheEntry list
}

[<NoEquality; NoComparison>]
type State = private { Regions: Map<string, BitcodeReceipt> }

type Outcome = {
    Artifact: BackEndArtifact
    State: State
    Regions: BitcodeReceipt list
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
/// proofs this source region consumed enter its retained-bitcode key.
let internal bitcodeKey recipe (region: RegionUnit) targetHash (proofs: ProofConsumption list) =
    let consumed =
        proofs
        |> List.map (fun proof -> encodeStrings [ proof.Claim.Identity; proof.Validity ])
        |> encodeStrings

    region.ContentHash |> Option.map (fun contentHash -> textHash (
        encodeStrings
            [
                recipe
                region.Region.Identity
                CallableInterfaceDigest.value region.Region.CallableInterfaceDigest
                SemanticRealizationDigest.value region.Region.SemanticRealizationDigest
                contentHash
                targetHash
                consumed
            ]
    ))

let internal canReuse key (proofs: ProofConsumption list) (previous: BitcodeReceipt) =
    Option.isSome key && previous.Key = key && List.forall (fun proof -> proof.Claim.Reusable) proofs

/// The tools this route runs, and no others: MLIR lowering, `opt` and the
/// target format's LLD flavor.
let tools triple = ["mlir-opt"; "mlir-translate"; "opt"; fst (Codegen.linkerFor triple)]

/// Every tool is checked against the toolchain manifest before any step runs
/// (ledger TOOLCHAIN-MANIFEST).
let verifiedTools owner triple =
    NativeToolchain.verify owner (NativeToolchain.configuredOverride ()) (tools triple)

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
        region, operations, imports @ operations)

let private intact (row: BitcodeReceipt) =
    require (File.Exists row.BitcodePath && fileHash row.BitcodePath = row.BitcodeSha256) ("Retained bitcode is missing or changed: " + row.Identity)

/// Defined symbol names in one relocatable ELF cache entry. ThinLTO promotion
/// appends `.llvm.<hash>` to an exported local; the source name precedes it.
let internal definedSymbols (path: string) : Set<string> =
    let bytes = File.ReadAllBytes path
    if bytes.Length < 52 || bytes[0..3] <> [| 0x7Fuy; 0x45uy; 0x4Cuy; 0x46uy |] then failwith ("LTO cache entry is not an ELF object: " + path)
    let is64 = match bytes[4] with 1uy -> false | 2uy -> true | _ -> failwith "Unsupported ELF class in an LTO cache entry"
    let little = match bytes[5] with 1uy -> true | 2uy -> false | _ -> failwith "Unsupported ELF byte order in an LTO cache entry"
    let read (offset: int64) count =
        if offset < 0L || offset > int64 bytes.Length - int64 count then failwith "Truncated LTO cache entry"
        let mutable value = 0UL
        for index in 0 .. count - 1 do
            let shift = (if little then index else count - index - 1) * 8
            value <- value ||| (uint64 bytes[int offset + index] <<< shift)
        if value > uint64 Int32.MaxValue then failwith "LTO cache entry value exceeds the bounded observer"
        int64 value
    let word offset = read offset (if is64 then 8 else 4)
    let tableOffset, entrySize, count = word (if is64 then 40L else 32L), read (if is64 then 58L else 46L) 2, read (if is64 then 60L else 48L) 2
    let section index =
        let at = tableOffset + index * entrySize
        {| Kind = read (at + 4L) 4; Offset = word (at + (if is64 then 24L else 16L)); Size = word (at + (if is64 then 32L else 20L))
           Link = read (at + (if is64 then 40L else 24L)) 4; Entry = word (at + (if is64 then 56L else 36L)) |}
    let name (strings: {| Kind: int64; Offset: int64; Size: int64; Link: int64; Entry: int64 |}) offset =
        if offset >= strings.Size then failwith "ELF symbol name lies outside its string table"
        let start = strings.Offset + offset
        let mutable ending = start
        while ending < strings.Offset + strings.Size && bytes[int ending] <> 0uy do ending <- ending + 1L
        if ending = strings.Offset + strings.Size then failwith "Unterminated ELF symbol name"
        let text = Encoding.UTF8.GetString(bytes, int start, int (ending - start))
        match text.IndexOf(".llvm.", StringComparison.Ordinal) with
        | index when index > 0 -> text.Substring(0, index)
        | _ -> text
    [ for index in 0L .. count - 1L do
        let table = section index
        if table.Kind = 2L then
            if table.Entry <= 0L || table.Size % table.Entry <> 0L || table.Link >= count then failwith "Malformed ELF symbol table in an LTO cache entry"
            let strings = section table.Link
            for ordinal in 1L .. table.Size / table.Entry - 1L do
                let at = table.Offset + ordinal * table.Entry
                let kind = read (at + (if is64 then 4L else 12L)) 1 &&& 15L
                let index = read (at + (if is64 then 6L else 14L)) 2
                if index <> 0L && (kind = 1L || kind = 2L) then yield name strings (read at 4) ]
    |> Set.ofList

/// LLD writes and prunes only `llvmcache-*` files; the timestamp is not an entry.
let private snapshot directory =
    if not (Directory.Exists directory) then Map.empty else
    Directory.GetFiles(directory, "llvmcache-*")
    |> Array.filter (fun path -> Path.GetFileName path <> "llvmcache.timestamp")
    |> Array.map (fun path -> Path.GetFileName path, fileHash path) |> Map.ofArray

/// A project-bound cache carries one stable identity across generations.
let private cacheIdentity directory =
    Directory.CreateDirectory directory |> ignore
    let path = Path.Combine(directory, "composer-cache-identity")
    if not (File.Exists path) then File.WriteAllText(path, Guid.NewGuid().ToString("N"))
    File.ReadAllText(path).Trim()

let private implementation (prior: State option) (cache: string) (input: BackEndInput) (context: BackEndContext) =
    try
        require (not context.EmitIntermediateOnly) "Differential build requires native output"
        let target = context.TargetTripleOverride |> Option.defaultWith (fun () -> failwith "Differential build requires a declared target triple")
        let catalog = input.Catalog |> Option.defaultWith (fun () -> failwith "Differential build requires a current catalog")
        require (not catalog.Regions.IsEmpty) "Differential build requires Baker's complete current region catalog"
        let revision = Alex.Correspondence.graph catalog.Scope
        let requiredMemory, consumedMemory = ArtifactProof.checkedTextConsumption input |> need
        let proofConsumptions = Core.WitnessArtifacts.finalizeConsumedProofsWithMemoryClaims requiredMemory consumedMemory catalog |> need
        let toolchain = verifiedTools context.NativeTools target |> need
        let launches = System.Collections.Concurrent.ConcurrentDictionary<string, string>()
        let owner = NativeToolchain.bind toolchain (fun tool -> launches[tool.Name] <- tool.Path) context.NativeTools
        let context = { context with NativeTools = owner }
        let implementationIdentities =
            [typeof<BackEndInput>.Assembly; typeof<Alex.Generation.Request>.Assembly; typeof<Revision>.Assembly]
            |> List.map (fun assembly -> assembly.GetName().Name, fileHash assembly.Location)
        let link = context.NativeLink
        let recipe = encodeStrings [
            "region-bitcode-v1"; target; optional (fun (bits: int) -> bits.ToString(CultureInfo.InvariantCulture)) context.TargetPointerBits; optional id context.TargetCpu
            optional id context.PlatformOS; optional string context.RuntimeModel; string context.DeploymentMode
            optional id link.Sysroot; encodeStrings link.LibraryPaths; encodeStrings link.StartFiles; encodeStrings link.EndFiles
            optional id link.DynamicLinker; optional id link.LinkerScript; context.ExternLibraries |> Set.toList |> encodeStrings
            link.Archives |> List.map (fun input -> encodeStrings [input.Library;input.Path;input.Sha256]) |> encodeStrings
            toolchain.ManifestSha256
            toolchain.Tools |> List.map (fun tool -> encodeStrings [tool.Name; tool.Path; tool.Sha256]) |> encodeStrings
            implementationIdentities |> List.map (fun (name, digest) -> encodeStrings [name; digest]) |> encodeStrings ]
        let directory =
            context.IntermediatesDir |> Option.defaultValue (Path.Combine(Path.GetDirectoryName(Path.GetFullPath context.OutputPath), "regions-" + Guid.NewGuid().ToString("N")))
        Directory.CreateDirectory directory |> ignore
        let cache = Path.GetFullPath cache
        let cacheId = cacheIdentity cache
        let realized =
            IntrinsicWriteRealization.realize context input
            |> Result.bind (Lowering.realizeEntryStorage context)
            |> Result.bind (RequirementRealization.realize (RequirementRealization.selectRuntime context target)) |> need
        let units = partition input realized catalog.Regions |> List.map (fun (region, owned, operations) ->
            let text = Lowering.renderTargetModule context input operations |> need
            let targetHash = textHash text
            let proofs = proofConsumptions[region.Region.Identity]
            let key = bitcodeKey recipe region targetHash proofs
            let defined = owned |> List.choose Alex.Correspondence.definitionSymbol |> Set.ofList
            match prior |> Option.bind (fun state -> state.Regions.TryFind region.Region.Identity) with
            | Some previous when canReuse key proofs previous ->
                intact previous
                defined, true, previous
            | _ ->
                let unitDirectory = Path.Combine(directory, "region-" + textHash region.Region.Identity)
                Directory.CreateDirectory unitDirectory |> ignore
                let mlir = Path.Combine(unitDirectory, "module.mlir")
                let llvm = Path.Combine(unitDirectory, "module.ll")
                File.WriteAllText(mlir, text)
                Lowering.lowerToLLVMWithOwner owner mlir llvm target context.TargetPointerBits |> need
                let storage, pool =
                    if region.Region.Flavor = WitnessRegionKind.Common then input.WritableStorage, revision.StaticStringPool else [], None
                let plans = StorageCommitment.plan target storage |> need
                let bitcode = Codegen.realizeBitcode owner llvm target plans pool (Codegen.immutableStorage operations) |> need
                defined, false,
                { Identity = region.Region.Identity; Key = key
                  CallableInterfaceDigest = CallableInterfaceDigest.value region.Region.CallableInterfaceDigest
                  SemanticRealizationDigest = SemanticRealizationDigest.value region.Region.SemanticRealizationDigest
                  TargetMlirSha256 = targetHash; BitcodePath = bitcode; BitcodeSha256 = fileHash bitcode
                  Reused = false; Proofs = proofs; Cache = [] })
        let rows = units |> List.map (fun (_, _, row) -> row)
        let manifest = Path.Combine(directory, "region-bitcode-manifest.json")
        let mutable linked = None
        let produce observe output =
            try
                List.iter intact rows
                let before = snapshot cache
                let linkRecipe =
                    Codegen.linkBitcode owner observe
                        { Bitcode = rows |> List.map _.BitcodePath; Output = output; Target = target; Mode = context.DeploymentMode
                          Libraries = context.ExternLibraries; Options = context.NativeLink; Cpu = context.TargetCpu; Cache = Some cache
                          InputSet = Path.Combine(directory, "current-regions.link-inputs")
                          StorageScript = Path.Combine(directory, "current-regions.storage.ld") } input.WritableStorage |> need
                List.iter intact rows
                require ((verifiedTools context.NativeTools target |> need) = toolchain) "Region tool identities changed during realization"
                linked <- Some(linkRecipe, before, snapshot cache)
                Ok ()
            with error -> Error error.Message
        let targetText = Lowering.renderTargetModule context input realized.Operations |> need
        let artifact = ArtifactProof.publishObserved input targetText context produce |> need
        List.iter intact rows
        let linkRecipe, before, after = linked |> Option.defaultWith (fun () -> failwith "Artifact publication returned without its region link")
        // Attribute each cache entry to the one region whose definitions it holds.
        let entries = after |> Map.map (fun name _ -> definedSymbols (Path.Combine(cache, name)))
        let owners name =
            units |> List.filter (fun (defined, _, _) -> not (Set.intersect defined entries[name]).IsEmpty)
            |> List.map (fun (_, _, row) -> row.Identity)
        let created = after |> Map.filter (fun name digest -> before.TryFind name <> Some digest) |> Map.keys |> Set.ofSeq
        let unattributed = after |> Map.keys |> Seq.filter (fun name -> (owners name).Length <> 1) |> Set.ofSeq
        let attributed identity = after |> Map.filter (fun name _ -> owners name = [identity])
        let regions = units |> List.map (fun (_, retained, row) ->
            let mine = attributed row.Identity
            let fresh = mine |> Map.filter (fun name _ -> created.Contains name)
            let entries =
                if not fresh.IsEmpty then fresh |> Map.toList |> List.map (fun (name, digest) -> { Name = name; Sha256 = digest; Created = true })
                else
                    // Identical bitcode has an identical module hash and cache key,
                    // so the prior receipt's surviving entry is the one LLD read.
                    let previous =
                        prior |> Option.bind (fun state -> state.Regions.TryFind row.Identity)
                        |> Option.filter (fun previous -> previous.BitcodeSha256 = row.BitcodeSha256 && not previous.Cache.IsEmpty)
                        |> Option.map _.Cache |> Option.defaultValue []
                    if not previous.IsEmpty && previous |> List.forall (fun entry -> mine.TryFind entry.Name = Some entry.Sha256) then
                        previous |> List.map (fun entry -> { entry with Created = false })
                    else mine |> Map.toList |> List.map (fun (name, digest) -> { Name = name; Sha256 = digest; Created = false })
            { row with Reused = retained && fresh.IsEmpty && not entries.IsEmpty; Cache = entries })
        let outputPath = match artifact with NativeBinary path -> path | _ -> failwith "Differential backend did not return a native artifact"
        let currentIds = regions |> List.map _.Identity |> Set.ofList
        let retired = prior |> Option.map (fun state -> Set.difference (state.Regions.Keys |> Set.ofSeq) currentIds |> Set.toList) |> Option.defaultValue []
        let entry (value: CacheEntry) = J.object [ "Name", J.text value.Name; "Sha256", J.text value.Sha256; "Created", J.boolean value.Created ]
        let listing (entries: Map<string, string>) = entries |> Map.toList |> J.list (fun (name, digest) -> J.object [ "Name", J.text name; "Sha256", J.text digest ])
        let region (value: BitcodeReceipt) =
            J.object [ "Identity", J.text value.Identity; "Key", J.optional J.text value.Key
                       "CallableInterfaceDigest", J.text value.CallableInterfaceDigest
                       "SemanticRealizationDigest", J.text value.SemanticRealizationDigest
                       "TargetMlirSha256", J.text value.TargetMlirSha256
                       "BitcodePath", J.text value.BitcodePath; "BitcodeSha256", J.text value.BitcodeSha256; "Reused", J.boolean value.Reused
                       "CacheEntries", J.list entry value.Cache
                       "ConsumedProofs", value.Proofs |> J.list (fun proof ->
                           J.object ["Identity", J.text proof.Claim.Identity; "Validity", J.text proof.Validity
                                     "HypothesisIdentity", J.optional J.text proof.Claim.HypothesisIdentity; "HypothesisVersion", J.optional J.text proof.Claim.HypothesisVersion
                                     "HypothesisSource", J.optional J.text proof.Claim.HypothesisSource
                                     "Participants", proof.Claim.Participants |> J.list (fun row ->
                                         J.object ["Node", J.integer (NodeId.value row.Node); "Role", J.text (string row.Role)
                                                   "Ordinal", J.integer row.Ordinal; "Group", J.integer (NodeId.value row.Group)])
                                     "AbiIdentity", J.optional J.text proof.Claim.AbiIdentity
                                     "DestinationIdentity", J.optional J.text proof.Claim.DestinationIdentity; "Reusable", J.boolean proof.Claim.Reusable]) ]
        let tool (value: NativeToolchain.VerifiedTool) =
            J.object [ "Name", J.text value.Name; "Path", J.text value.Path; "Version", J.text value.Version; "Sha256", J.text value.Sha256 ]
        J.object [ "schema", J.integer 2; "recipe", J.text recipe
                   "toolchain", J.object [ "ManifestSha256", J.text toolchain.ManifestSha256; "Tools", J.list tool toolchain.Tools ]
                   "launched", launches |> Seq.sortBy _.Key |> Seq.toList |> J.list (fun pair -> J.object [ "Name", J.text pair.Key; "Path", J.text pair.Value ])
                   "currentWitness", J.guid (Core.WitnessArtifacts.witnessRunId catalog.Scope)
                   "link", J.object [ "Linker", J.text linkRecipe.Linker; "Arguments", J.list J.text linkRecipe.Arguments
                                      "Observed", J.text linkRecipe.Observed; "ObservedSha256", J.text (fileHash linkRecipe.Observed) ]
                   "cache", J.object [ "Directory", J.text cache; "Identity", J.text cacheId
                                       "Before", listing before; "After", listing after
                                       "Created", created |> Set.toList |> J.list J.text
                                       "Unattributed", unattributed |> Set.toList |> J.list J.text ]
                   "regions", J.list region regions; "retired", J.list J.text retired
                   "artifact", J.text outputPath; "artifactSha256", J.text (fileHash outputPath)
                   "assumption", J.text "Exact region bitcode set, linker recipe and content identities; code generation by LLD's ThinLTO backend at --lto-O0, trusted as in the whole-program route; no instruction equivalence theorem" ]
        |> J.pretty |> fun json -> File.WriteAllText(manifest, json)
        Ok { Artifact = artifact; State = { Regions = regions |> List.map (fun row -> row.Identity, row) |> Map.ofList }
             Regions = regions; Compiled = regions |> List.filter (fun row -> not row.Reused) |> List.map _.Identity
             Reused = regions |> List.filter _.Reused |> List.map _.Identity; Retired = retired; ManifestPath = manifest }
    with error -> Error ("Differential native compilation refused: " + error.Message)

/// Fresh whole-current source/MLIR/native proof admission surrounds every link,
/// including links that retain every eligible region's bitcode. `cache` is the
/// project-bound LTO cache directory that survives between generations.
let compile prior cache input context =
    WitnessedInput.compileWithBoundary BoundaryAdmission.validate (implementation prior cache) input context
