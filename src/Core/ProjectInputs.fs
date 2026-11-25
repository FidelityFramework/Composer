/// Exact inputs to the checked project and, when retained, the attribution
/// published with the source discharge from that same check.
module Core.ProjectInputs

open System
open System.IO
open System.Text
open System.Security.Cryptography
open Clef.Compiler.Project
module J = Core.JsonEncoding

type FileReceipt = { Path: string; Sha256: string; TextSha256: string }
type Snapshot = private {
    Identity: string
    ProjectPath: string
    Files: FileReceipt list
    Sources: string list
    Membership: SourceResolver.SourceMembership
    Options: FidprojOptions
    Archives: Core.Types.Pipeline.NativeArchiveInput list
}

let private hash (bytes: byte array) = SHA256.HashData bytes |> Convert.ToHexString
let private textHash (text: string) = Encoding.UTF8.GetBytes text |> hash
let private normalize (path: string) = Path.GetFullPath(path).Replace('\\', '/')
let private receipt path =
    let bytes = File.ReadAllBytes path
    use input = new MemoryStream(bytes, false)
    use reader = new StreamReader(input, Encoding.UTF8, true)
    { Path = path; Sha256 = hash bytes; TextSha256 = reader.ReadToEnd() |> textHash }

let identity snapshot = snapshot.Identity
let archives snapshot = snapshot.Archives
let dependencies snapshot =
    (snapshot.Files |> List.map _.Path) @ (snapshot.Archives |> List.map _.Path) |> List.distinct

/// An artifact-input observation, not a changed source claim. The expected
/// digest belongs to the checked snapshot; None records a missing/unreadable file.
type ArchiveChange = { Path: string; ExpectedSha256: string; ObservedSha256: string option }

/// Watch only explicitly selected files, including archives inside ignored
/// artifact directories. Events acquire bytes; timestamps grant no authority.
let internal watchArchives snapshot changed : Result<IDisposable, string> =
    let watchers = ResizeArray<FileSystemWatcher>()
    try
        for archive in snapshot.Archives do
            let observe () =
                let actual = try Some(File.ReadAllBytes archive.Path |> hash) with _ -> None
                if actual |> Option.forall (fun digest -> not (String.Equals(digest, archive.Sha256, StringComparison.OrdinalIgnoreCase))) then
                    changed { Path = archive.Path; ExpectedSha256 = archive.Sha256; ObservedSha256 = actual }
            let watcher = new FileSystemWatcher(Path.GetDirectoryName archive.Path, Path.GetFileName archive.Path)
            watchers.Add watcher
            watcher.NotifyFilter <- NotifyFilters.FileName ||| NotifyFilters.LastWrite ||| NotifyFilters.Size
            watcher.Changed.Add(fun _ -> observe ())
            watcher.Created.Add(fun _ -> observe ())
            watcher.Deleted.Add(fun _ -> observe ())
            watcher.Renamed.Add(fun _ -> observe ())
            watcher.Error.Add(fun _ -> observe ())
            watcher.EnableRaisingEvents <- true
            // Close the capture/subscription race using the same byte owner.
            observe ()
        Ok { new IDisposable with member _.Dispose() = for watcher in watchers do watcher.Dispose() }
    with ex ->
        let cleanupErrors = ResizeArray<string>()
        for watcher in watchers do
            try watcher.Dispose()
            with cleanupEx -> cleanupErrors.Add cleanupEx.Message
        let suffix = if cleanupErrors.Count = 0 then "" else "; watcher cleanup failed: " + String.concat "; " cleanupErrors
        Error ("Archive watcher initialization refused: " + ex.Message + suffix)

let capture projectPath =
    try
        let projectPath = normalize projectPath
        FidprojLoader.load projectPath
        |> Result.bind (fun options ->
            SourceResolver.getSourcesAndLibraries options
            |> Result.mapError SourceResolutionError.format
            |> Result.bind (fun resolved ->
                let rec manifests seen (options: FidprojOptions) : Result<Set<string>, string> =
                    let path = normalize options.ProjectPath

                    if Set.contains path seen then
                        Ok seen
                    else
                        let dependencies =
                            (options.Dependencies |> List.choose _.Path)
                            @ (options.AlloyPath |> Option.toList)
                            @ (options.PlatformPath |> Option.toList)
                            |> List.map normalize
                            |> List.distinct

                        let rec foldDeps state = function
                            | [] -> Ok state
                            | dependency :: rest ->
                                if Set.contains dependency state then
                                    foldDeps state rest
                                else
                                    FidprojLoader.load dependency
                                    |> Result.bind (manifests state)
                                    |> Result.bind (fun next -> foldDeps next rest)
                        foldDeps (Set.add path seen) dependencies

                manifests Set.empty options
                |> Result.bind (fun manifestSet ->
                    let sources = resolved.SourcePaths |> List.map normalize

                    let files =
                        Set.union (Set.ofList sources) manifestSet
                        |> Set.toList
                        |> List.map receipt

                    BackEnd.LLVM.Codegen.resolveArchives resolved.LinkedLibraries options.LinkedArchives
                    |> Result.map (fun archives ->
                        // Lengths frame arbitrary paths and lists without printer truncation.
                        let frame (values: string list) =
                            values
                            |> List.map (fun value -> string value.Length + ":" + value)
                            |> String.concat ""

                        let components =
                            [
                                "project-inputs-v1"
                                projectPath
                                frame sources
                                files |> List.map (fun file -> frame [ file.Path; file.Sha256 ]) |> frame
                            ]

                        let identity =
                            (if archives.IsEmpty then
                                 components
                             else
                                 "project-inputs-archives-v1" :: components
                                 @ [
                                     archives
                                     |> List.map (fun input -> frame [ input.Library; input.Path; input.Sha256 ])
                                     |> frame
                                 ])
                            |> frame
                            |> textHash

                        {
                            Identity = identity
                            ProjectPath = projectPath
                            Files = files
                            Sources = sources
                            Membership =
                                { Direct = resolved.Membership.Direct |> List.map normalize |> List.distinct
                                  Dependencies = resolved.Membership.Dependencies |> List.map normalize |> List.distinct }
                            Options =
                                { options with
                                    LinkedLibraries = resolved.LinkedLibraries
                                }
                            Archives = archives
                        }))))
        |> Result.mapError (fun msg -> "Project input snapshot refused: " + msg)
    with error ->
        Error("Project input snapshot refused: " + error.Message)

let validateCurrent snapshot =
    capture snapshot.ProjectPath
    |> Result.bind (fun actual ->
        if actual = snapshot then Ok ()
        else Error "Project sources, dependencies, or manifests changed during this build; reserve and build a new generation")

/// Check the contents the checker actually read, not just the files left on disk.
let validateChecked snapshot (project: ProjectCheckResult) =
    let observed = project.SourceFiles |> List.map (fun (path, text) -> normalize path, textHash text)
    let byPath = snapshot.Files |> List.map (fun file -> file.Path, file.TextSha256) |> Map.ofList
    let expected = snapshot.Sources |> List.map (fun path -> path, byPath[path])
    // Metadata can change and be restored while its parsed options happen to
    // compare equal. Validate the actual loader reads, not only today's disk.
    // A map alone would silently discard duplicate, contradictory receipts.
    let readInputs = project.InputFiles |> List.map (fun (path, text) -> normalize path, textHash text)
    let inputMap = Map.ofList readInputs
    if project.Options <> snapshot.Options || observed <> expected ||
       inputMap.Count <> readInputs.Length || inputMap <> byPath then
        Error "Fresh checker inputs disagree with the reserved source snapshot"
    else validateCurrent snapshot

// Receipt provenance is drawn from the compatible checked project and the actual discharge.
let internal sharedBufferOrigins (snapshot: Snapshot) (project: ProjectCheckResult)
        (selection: (string * Clef.Compiler.PSGSaturation.SemanticGraph.PlatformResolution.DeclaredPlatform) option)
        (proof: Core.Types.WitnessArtifacts.SourceProofReceipt) dischargeSha256 =
    let revision = proof.Revision
    let graph = project.CheckResult.Graph
    let inputs = Set.ofList snapshot.Sources
    let nodeNumber (Fidelity.PSG.NodeId value) = value
    let publishedId = Clef.Compiler.Baker.Ingredients.PublishedFactRows.nodeId
    let rangeAt id =
        let number = nodeNumber id
        match graph.Nodes.TryFind (Clef.Compiler.NativeTypedTree.NativeTypes.NodeId number) with
        | Some node when publishedId node.Id = id &&
                         not (String.IsNullOrWhiteSpace node.Range.File) && inputs.Contains(normalize node.Range.File) ->
            let range = node.Range
            Ok (J.object [
                "node", J.integer number; "path", J.text (normalize range.File)
                "start", J.list J.integer [range.Start.Line; range.Start.Column]
                "end", J.list J.integer [range.End.Line; range.End.Column] ])
        | _ -> Error (sprintf "Proof participant %d has no location in the checked source inputs" number)
    let collect read items =
        List.fold (fun state item ->
            state |> Result.bind (fun previous -> read item |> Result.map (fun value -> value :: previous))) (Ok []) items
        |> Result.map List.rev
    let currentByAnchor =
        revision.CurrentClaims |> Map.toList |> List.groupBy (fun (_, claim) -> claim.Id) |> Map.ofList
    let dischargedAnchors = proof.Obligations |> List.map _.Id |> Set.ofList
    let correspondenceError =
        if dischargedAnchors.Count <> proof.Obligations.Length then
            Some "Source proof contains duplicate discharged anchors"
        else
            match currentByAnchor |> Map.tryPick (fun anchor rows -> if rows.Length <> 1 then Some anchor else None) with
            | Some anchor -> Some (sprintf "Multiple current claim targets share discharged anchor '%s'" anchor)
            | None ->
                match proof.Obligations |> List.tryPick (fun discharged ->
                    match currentByAnchor.TryFind discharged.Id with
                    | None -> Some (sprintf "Discharged obligation '%s' has no current claim target" discharged.Id)
                    | Some [_, claim] when claim <> discharged ->
                        Some (sprintf "Current claim differs from discharged obligation '%s'" discharged.Id)
                    | _ -> None) with
                | Some reason -> Some reason
                | None ->
                    currentByAnchor |> Map.tryPick (fun anchor _ ->
                        if dischargedAnchors.Contains anchor then None
                        else Some (sprintf "Current claim '%s' has no discharged obligation" anchor))
    let claims =
        proof.Obligations |> List.choose (fun discharged ->
            match discharged.Body, currentByAnchor.TryFind discharged.Id with
            | Fidelity.PSG.ObligationBody.SharedBufferPlacementObligation placement, Some [target, _] ->
                Some (target, discharged, placement)
            | _ -> None)
    let placements = revision.Emission.Boundary.SharedBufferPlacements |> Map.toList
    let byTarget =
        placements |> List.collect (fun (key, row) -> row.Obligations |> List.map (fun target -> target, (key, row)))
        |> List.groupBy fst |> List.map (fun (target, rows) -> target, List.map snd rows) |> Map.ofList
    let claimTargets = claims |> List.map (fun (target, _, _) -> target) |> Set.ofList
    let proofFields selected origins participants =
        [ "selectedPlatform", J.optional id selected
          "sharedBufferOrigins", J.list id origins
          "sourceParticipants", J.list id participants
          "sourceProofInvocation", J.text (proof.Evidence.Invocation.ToString("D"))
          "sourceQuerySha256", J.text proof.Evidence.QuerySha256
          "sourceDischargeSha256", J.text dischargeSha256 ]
    let expectedOutcomes =
        proof.Obligations
        |> List.filter (fun obligation -> obligation.Body <> Fidelity.PSG.ObligationBody.OmittedNulSentinel)
        |> List.map (fun row -> row.Id, row.Source, "unsat")
    let outcomes = proof.Evidence.Outcomes |> List.map (fun row -> row.Anchor, row.Source, row.Verdict)
    match correspondenceError with
    | Some reason -> Error reason
    | None when expectedOutcomes <> outcomes -> Error "Ordered source-proof outcomes disagree with discharged obligations"
    | None when claimTargets <> (byTarget |> Map.keys |> Set.ofSeq) ->
        Error "Shared-buffer proof targets disagree with the published placement accounts"
    | None when claims.IsEmpty -> Ok (proofFields None [] [])
    | None ->
        let held =
            if graph.Codata.IsValueCreated then
                let facts = graph.Codata.Value
                Option.map2 (fun frozen dispatch -> frozen, dispatch) facts.WitnessPublishedRows facts.ProofDispatch
            else None
        match selection, held with
        | None, _ -> Error "Shared-buffer proof attribution requires an explicitly selected, checked platform description"
        | _, None -> Error "Shared-buffer proof attribution requires the checked graph's frozen publication"
        | Some (export, platform), Some (frozen, dispatch) ->
            let group target =
                match revision.CurrentClaims.TryFind target, revision.ObligationSources.TryFind target with
                | Some claim, Some [nodes] when not nodes.IsEmpty ->
                    let checkedTarget = Clef.Compiler.NativeTypedTree.NativeTypes.NodeId (nodeNumber target)
                    let original = dispatch.SourceGroups.TryFind checkedTarget
                    let checkedGroups = original |> Option.map (List.map (List.map publishedId))
                    if publishedId checkedTarget <> target ||
                       frozen.CurrentClaims.TryFind target <> Some claim ||
                       checkedGroups <> Some [nodes] then
                        Error (sprintf "Proof target '%s' differs from its checked publication" claim.Id)
                    else Ok nodes
                | _ -> Error (sprintf "Proof target %d requires exactly one nonempty published source group" (nodeNumber target))
            let sourceRoles (row: Fidelity.PSG.BoundarySharedBufferPlacementDeclaration) =
                [row.Identity; row.Declaration; row.SpaceDescriptorNode; row.StructDescriptorNode; row.ViewDescriptorNode] |> List.distinct
            let placement (key, (row: Fidelity.PSG.BoundarySharedBufferPlacementDeclaration)) =
                let name = row.Placement.Name
                let extents = row.Obligations |> List.choose (fun target ->
                    match revision.CurrentClaims.TryFind target with
                    | Some claim ->
                        match claim.Body with
                        | Fidelity.PSG.ObligationBody.SharedBufferPlacementObligation duty
                            when duty.Form.Kind = BAREWire.Platform.FormKind.SharedBufferExtent -> Some (target, claim, duty)
                        | _ -> None
                    | None -> None)
                let selected = platform.Spaces |> List.filter (fun space ->
                    publishedId space.Node = row.SpaceNode || space.Name = row.Space.Name)
                match extents, selected with
                | [target, claim, duty], [space] when publishedId space.Node = row.SpaceNode && space.Name = row.Space.Name &&
                                                       row.Placement.SpaceDescriptor.Space = space.Name &&
                                                       claim.Source = platform.Id + ":" + name && duty.Source = claim.Source ->
                    Core.WitnessArtifacts.sharedBufferPlacementAnchor claim duty |> Result.bind (fun () ->
                        group target |> Result.bind (fun nodes ->
                            let roles = sourceRoles row
                            if List.truncate roles.Length nodes <> roles || not (List.contains row.SpaceNode nodes) ||
                               (byTarget[target] |> List.map (fun (_, owner) -> owner.Identity)) <> [row.Identity] then
                                Error (sprintf "Placement '%s' extent does not bind its own declaration, roles and physical space" name)
                            else
                                rangeAt row.Declaration |> Result.bind (fun declaration ->
                                    rangeAt row.SpaceNode |> Result.map (fun spaceLocation ->
                                        let json = J.object [
                                            "name", J.text name; "declaration", declaration; "space", J.text space.Name
                                            "spaceDeclaration", spaceLocation; "extentTarget", J.integer (nodeNumber target)
                                            "extentSources", J.list (nodeNumber >> J.integer) nodes ]
                                        key, (nodes, json)))))
                | _ -> Error (sprintf "Placement '%s' requires its own discharged extent and one selected physical space" name)
            let encodeTarget local (target, (claim: Fidelity.PSG.ObligationInfo), (duty: BAREWire.Platform.Obligation)) =
                let owners = byTarget[target]
                let grouped = duty.Form.Kind = BAREWire.Platform.FormKind.SharedBufferSpaceExtent
                let names = owners |> List.map (fun (_, row) -> row.Placement.Name)
                let physicalSpaces = owners |> List.map (fun (_, row) -> row.SpaceNode, row.Space.Name) |> List.distinct
                let distinctOwners = owners |> List.map (fun (_, row) -> row.Identity) |> List.distinct
                let invalid reason = Error (sprintf "Shared-buffer proof target '%s': %s" claim.Id reason)
                let ordered =
                    if distinctOwners.Length <> owners.Length || (List.distinct names).Length <> owners.Length then
                        invalid "duplicate placement owner"
                    elif grouped then
                        let named = Array.toList duty.Form.Names
                        match physicalSpaces with
                        | [_, space] when List.sort named = List.sort names ->
                            let namedOwners = List.zip names owners |> Map.ofList
                            Ok (space, named |> List.map (fun name -> Map.find name namedOwners))
                        | _ -> invalid "grouped placement names or physical spaces disagree"
                    else
                        match owners with
                        | [_, row] when List.contains duty.Form.Kind
                                            [BAREWire.Platform.FormKind.SharedBufferExtent; BAREWire.Platform.FormKind.SharedBufferLayout
                                             BAREWire.Platform.FormKind.SharedBufferLifetime; BAREWire.Platform.FormKind.SharedBufferExclusivity] ->
                            Ok (row.Placement.Name, owners)
                        | _ -> invalid "unsupported or ambiguous placement-local form"
                Core.WitnessArtifacts.sharedBufferPlacementAnchor claim duty |> Result.bind (fun () ->
                    ordered |> Result.bind (fun (subject, orderedOwners) ->
                        if duty.Source <> claim.Source || claim.Source <> platform.Id + ":" + subject then
                            invalid "source disagrees with the selected description and subject"
                        else
                            group target |> Result.bind (fun raw ->
                                let accounts = orderedOwners |> List.map (fun (key, _) -> Map.find key local)
                                let corroborated = accounts |> List.collect fst |> List.distinct
                                if corroborated <> raw then invalid "published edge disagrees with its ordered per-placement extents"
                                else
                                    Ok (raw, J.object [
                                        "target", J.integer (nodeNumber target); "anchor", J.text claim.Id
                                        "source", J.text claim.Source; "form", J.text duty.Form.Kind
                                        "placements", J.list snd accounts; "sourceGroups", J.list (J.list (nodeNumber >> J.integer)) [raw] ]))))
            collect placement placements |> Result.bind (fun local ->
                collect (encodeTarget (Map.ofList local)) claims |> Result.bind (fun rows ->
                    let participants = rows |> List.collect fst |> List.distinct
                    collect rangeAt participants |> Result.bind (fun located ->
                        rangeAt (publishedId platform.Node) |> Result.map (fun declaration ->
                            let selected = J.object ["export", J.text export; "declaredId", J.text platform.Id; "declaration", declaration]
                            proofFields (Some selected) (List.map snd rows) located))))

let private writeFields path snapshot schema extra =
    let receipt (file: FileReceipt) =
        J.object [ "Path", J.text file.Path; "Sha256", J.text file.Sha256; "TextSha256", J.text file.TextSha256 ]
    let archive (input: Core.Types.Pipeline.NativeArchiveInput) =
        J.object ["Library",J.text input.Library;"Path",J.text input.Path;"Sha256",J.text input.Sha256]
    J.object ([ "schema", J.integer schema; "sourceVersion", J.text snapshot.Identity; "project", J.text snapshot.ProjectPath
                "sourcesInCheckOrder", J.list J.text snapshot.Sources; "files", J.list receipt snapshot.Files
                "archives", J.list archive snapshot.Archives ] @ extra)
    |> J.pretty |> fun text -> File.WriteAllText(path, text)

let write path snapshot = writeFields path snapshot 1 []

let internal writeWithProof path snapshot project selected proof (dischargePath, digest) =
    if List.distinct (snapshot.Membership.Dependencies @ snapshot.Membership.Direct) <> snapshot.Sources then
        Error "Resolved source membership does not match the ordered checked sources"
    else
        sharedBufferOrigins snapshot project selected proof digest |> Result.bind (fun fields ->
            if not (File.Exists dischargePath) || hash (File.ReadAllBytes dischargePath) <> digest then
                Error "Current published source discharge bytes differ from the proof writer's receipt"
            else
                let membership =
                    [ "directSources", J.list J.text snapshot.Membership.Direct
                      "dependencySources", J.list J.text snapshot.Membership.Dependencies ]
                writeFields path snapshot 2 (membership @ fields)
                Ok ())
