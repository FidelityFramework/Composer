namespace Clef.Compiler.Editor

open System
open System.IO
open System.Security.Cryptography
open System.Text
open System.Threading
open System.Threading.Tasks
open ClefArena.SyntaxKinds
open Fidelity.PHG.PhgTypes
open Fidelity.PHG.PhgTypeStore
open Fidelity.PHG.PhgBehavioralStores
open Fidelity.PHG.PhgRevision
open ClefCompilerService.CompilerTypes
open ClefCompilerService.ProjectService

module private Projection =
    let path (value: string) = Path.GetFullPath(value).Replace('\\', '/')
    let hash (bytes: byte array) = Convert.ToHexStringLower(SHA256.HashData bytes)

    let compilerIdentity =
        lazy (
            let loc = typeof<PhgRevision>.Assembly.Location
            if String.IsNullOrEmpty loc || not (File.Exists loc) then "phg-in-memory"
            else loc |> File.ReadAllBytes |> hash)

    let inputFiles (projectPath: string) : string list =
        match resolveProjectInputs projectPath with
        | Error _ -> [ path projectPath ]
        | Ok resolved ->
            (resolved.ManifestPaths @ resolved.SourcePaths)
            |> List.map path
            |> List.distinct
            |> List.sort

    let private byteOffsetToLineCol0 (src: byte[]) (offset: int) : int * int =
        let limit = min offset src.Length
        let mutable line = 0
        let mutable col = 0
        let mutable i = 0
        while i < limit do
            if src.[i] = '\n'B then
                line <- line + 1
                col <- 0
            else
                col <- col + 1
            i <- i + 1
        line, col

    let private nodeSpan (check: CheckResult) (globalNodeId: int) : SourceSpan option =
        let rev = check.Revision
        if globalNodeId < 0 || globalNodeId >= rev.SyntaxNodeCount then None
        else
            let f = int rev.NodeFile.[globalNodeId]
            if f < 0 || f >= check.FileArenas.Length || f >= check.FileNames.Length then None
            else
                let arena = check.FileArenas.[f]
                let localId = rev.SyntaxOrigin.[globalNodeId]
                if localId < 0 || localId >= arena.NodeCount then None
                else
                    let tok = arena.Nodes.[localId].Token
                    if tok < 0 || tok >= arena.TokenCount then None
                    else
                        let t = arena.Tokens.[tok]
                        let s = t.Start
                        let l = max 1 t.Length
                        let sl, sc = byteOffsetToLineCol0 arena.Source s
                        let el, ec = byteOffsetToLineCol0 arena.Source (s + l)
                        Some { FilePath = path check.FileNames.[f]; StartLine = sl; StartCharacter = sc; EndLine = el; EndCharacter = ec }

    let private nodeName (check: CheckResult) (globalNodeId: int) : string option =
        let rev = check.Revision
        if globalNodeId < 0 || globalNodeId >= rev.SyntaxNodeCount then None
        else
            let f = int rev.NodeFile.[globalNodeId]
            if f < 0 || f >= check.FileArenas.Length then None
            else
                let arena = check.FileArenas.[f]
                let localId = rev.SyntaxOrigin.[globalNodeId]
                if localId < 0 || localId >= arena.NodeCount then None
                else
                    let tok = arena.Nodes.[localId].Token
                    if tok < 0 || tok >= arena.TokenCount then None
                    else
                        let t = arena.Tokens.[tok]
                        let s = t.Start
                        let l = t.Length
                        if l > 0 && s >= 0 && s + l <= arena.Source.Length then
                            Some (Encoding.UTF8.GetString(arena.Source, s, l))
                        else None

    let private kindName (kind: byte) : string =
        match kind with
        | NodeKind.Binding -> "Binding"
        | NodeKind.PatNamed | NodeKind.PatLongIdent -> "PatternBinding"
        | NodeKind.ExprIdent | NodeKind.ExprLongIdent -> "VarRef"
        | NodeKind.ExprApp -> "Application"
        | NodeKind.ExprLambda -> "Lambda"
        | NodeKind.ExprIf -> "IfThenElse"
        | NodeKind.ExprMatch -> "Match"
        | NodeKind.ExprLetOrUse -> "LetOrUse"
        | NodeKind.ExprRecord -> "Record"
        | NodeKind.ExprLazy -> "Lazy"
        | NodeKind.ExprCompExpr -> "ComputationExpr"
        | NodeKind.ExprConst -> "Literal"
        | _ -> sprintf "NodeKind_%d" (int kind)

    let rec private formatPhgType (ts: PhgTypeStore) (depth: int) (tyId: int) : string =
        if depth > 6 || tyId < 0 || tyId >= ts.Count then "unknown"
        else
            let r = ts.Find(tyId)
            match ts.Kinds.[r] with
            | PhgTypeKind.Unit -> "unit"
            | PhgTypeKind.Bool -> "bool"
            | PhgTypeKind.Int8 -> "int8"
            | PhgTypeKind.UInt8 -> "uint8"
            | PhgTypeKind.Int16 -> "int16"
            | PhgTypeKind.UInt16 -> "uint16"
            | PhgTypeKind.Int32 -> "int32"
            | PhgTypeKind.UInt32 -> "uint32"
            | PhgTypeKind.Int64 -> "int64"
            | PhgTypeKind.UInt64 -> "uint64"
            | PhgTypeKind.Int -> "int"
            | PhgTypeKind.UInt -> "uint"
            | PhgTypeKind.NativeInt -> "nativeint"
            | PhgTypeKind.UNativeInt -> "unativeint"
            | PhgTypeKind.Float32 -> "float32"
            | PhgTypeKind.Float64 -> "float"
            | PhgTypeKind.Decimal -> "decimal"
            | PhgTypeKind.Char -> "char"
            | PhgTypeKind.String -> "string"
            | PhgTypeKind.ByteArray -> "byte[]"
            | PhgTypeKind.Fun ->
                sprintf "%s -> %s" (formatPhgType ts (depth + 1) ts.Data0.[r]) (formatPhgType ts (depth + 1) ts.Data1.[r])
            | PhgTypeKind.Option -> sprintf "%s option" (formatPhgType ts (depth + 1) ts.Data0.[r])
            | PhgTypeKind.Result ->
                sprintf "Result<%s, %s>" (formatPhgType ts (depth + 1) ts.Data0.[r]) (formatPhgType ts (depth + 1) ts.Data1.[r])
            | PhgTypeKind.Array -> sprintf "%s[]" (formatPhgType ts (depth + 1) ts.Data0.[r])
            | PhgTypeKind.List -> sprintf "%s list" (formatPhgType ts (depth + 1) ts.Data0.[r])
            | PhgTypeKind.Seq -> sprintf "seq<%s>" (formatPhgType ts (depth + 1) ts.Data0.[r])
            | PhgTypeKind.Tuple -> "tuple"
            | PhgTypeKind.Record -> "record"
            | PhgTypeKind.Union -> "union"
            | PhgTypeKind.Measure -> formatPhgType ts (depth + 1) ts.Data0.[r]
            | PhgTypeKind.TypeVar -> sprintf "'a%d" r
            | PhgTypeKind.Error -> "<error>"
            | _ -> "unknown"

    let private valueRangeText (rev: PhgRevision) (g: int) : string option =
        if g >= 0 && g < rev.TotalNodeCount && Bitset.test rev.RangeValid g then
            let lo = rev.RangeMin.[g]
            let hi = rev.RangeMax.[g]
            Some (sprintf "[%d..%d]" lo hi)
        else None

    let private makeNodeView (check: CheckResult) (g: int) : NodeView =
        let rev = check.Revision
        { NodeId = g
          Name = nodeName check g
          Kind = if g >= 0 && g < rev.NodeKind.Length then kindName rev.NodeKind.[g] else "Unknown"
          Type = if g >= 0 && g < rev.NodeType.Length then formatPhgType rev.Types 0 rev.NodeType.[g] else "unknown"
          Range = nodeSpan check g
          IsReachable = g >= 0 && g < rev.TotalNodeCount && Bitset.test rev.Reachable g
          ValueRange = valueRangeText rev g }

    let private diagnosticView (check: CheckResult) (d: CompilerDiag) : DiagnosticView =
        let sev =
            match d.Severity with
            | CompilerSeverity.Error -> "Error"
            | CompilerSeverity.Warning -> "Warning"
            | _ -> "Info"
        let isReachable = d.NodeId >= 0 && d.NodeId < check.Revision.TotalNodeCount && Bitset.test check.Revision.Reachable d.NodeId
        { Severity = sev
          EffectiveSeverity = sev
          Code = sprintf "CCS%04d" d.Code
          Message = sprintf "Compiler diagnostic CCS%04d" d.Code
          Range = nodeSpan check d.NodeId
          RelatedNodeIds = if d.NodeId >= 0 then [ d.NodeId ] else []
          Reachability = if isReachable then "Reachable" else "Unreachable"
          IsUnnecessary = false }

    let private obligationSmtSingle (ob: PhgObligation) : string =
        let store = PhgObligationStore(4)
        store.Add(ob.SiteNodeId, ob.Kind, ob.Status, ob.LoBound, ob.HiBound, ob.AuxBits) |> ignore
        let bytes = PhgSmtEmitter.emitSmt2Bytes store true
        Encoding.UTF8.GetString(bytes)

    let freeze (revision: int64) (projectPath: string) (resolved: ResolvedProjectInputs) (check: CheckResult) : EditorSnapshot * Map<string, HoverView list> =
        let rev = check.Revision
        let obs = rev.Obligations
        let anchorsBySite = System.Collections.Generic.Dictionary<int, ResizeArray<string>>()
        let obligations =
            [ for i = 0 to obs.Count - 1 do
                let ob = obs.Items.[i]
                let anchor = ob.AnchorName
                match anchorsBySite.TryGetValue(ob.SiteNodeId) with
                | true, list -> list.Add(anchor)
                | false, _ ->
                    let list = ResizeArray<string>()
                    list.Add(anchor)
                    anchorsBySite.[ob.SiteNodeId] <- list
                let smt = obligationSmtSingle ob
                let qHash = smt |> Encoding.UTF8.GetBytes |> hash
                let premise = if ob.SiteNodeId >= 0 && ob.SiteNodeId < rev.SyntaxNodeCount then [ makeNodeView check ob.SiteNodeId ] else []
                yield {
                    Id = anchor
                    NodeId = ob.SiteNodeId
                    Kind = PhgObligationKind.name ob.Kind
                    Logic = "QF_LIA"
                    Statement = sprintf "%s [%d..%d]" (PhgObligationKind.name ob.Kind) ob.LoBound ob.HiBound
                    Source = sprintf "node %d" ob.SiteNodeId
                    Refs = []
                    Range = nodeSpan check ob.SiteNodeId
                    Premises = premise
                    SmtLib = Some smt
                    QueryHash = Some qHash
                    MissingPremises = []
                    PremisesSmtLib = None
                    Role = Some "phg-obligation"
                    TrustedBase = []
                    Obligation = ob
                } ]

        let hovers = ResizeArray<HoverView>()
        for g = 0 to rev.SyntaxNodeCount - 1 do
            let nk = rev.NodeKind.[g]
            if nk = NodeKind.Binding || nk = NodeKind.ExprIdent || nk = NodeKind.ExprLongIdent || nk = NodeKind.PatNamed || nk = NodeKind.PatLongIdent then
                match nodeSpan check g with
                | None -> ()
                | Some range ->
                    let nv = makeNodeView check g
                    let defId = if g < rev.RefTarget.Length then rev.RefTarget.[g] else -1
                    let defSpan = if defId >= 0 && defId < rev.SyntaxNodeCount then nodeSpan check defId else None
                    let obIds =
                        match anchorsBySite.TryGetValue(g) with
                        | true, list -> Seq.toList list
                        | false, _ -> []
                    hovers.Add({
                        NodeId = nv.NodeId
                        Name = nv.Name
                        Kind = nv.Kind
                        Type = nv.Type
                        Range = range
                        Definition = defSpan
                        IsReachable = nv.IsReachable
                        ValueRange = nv.ValueRange
                        SelectedRepresentation = None
                        ObligationIds = obIds
                    })

        let sources =
            [ for i = 0 to check.FileNames.Length - 1 do
                let file = path check.FileNames.[i]
                let content = Encoding.UTF8.GetString(check.FileArenas.[i].Source)
                yield { FilePath = file; Content = content } ]

        let diags = [ for i = 0 to check.DiagCount - 1 do yield diagnosticView check check.Diagnostics.[i] ]
        let snapshot = {
            Revision = revision
            ProjectPath = projectPath
            CompilerIdentity = compilerIdentity.Value
            Sources = sources
            InputFiles = (resolved.ManifestPaths @ resolved.SourcePaths) |> List.map path |> List.distinct |> List.sort
            Diagnostics = diags
            ParseFailures = []
            Obligations = obligations
            ProgramInitialization = None
            ProgramInitializationPending = []
            Failure = None
        }
        let hoverMap =
            hovers
            |> Seq.toList
            |> List.groupBy (fun v -> v.Range.FilePath)
            |> Map.ofList
        snapshot, hoverMap

/// Serialized editor read service backed directly by `ClefCompilerService.ProjectService` + `Fidelity.PHG`.
type EditorSession(projectPath: string) =
    let projectPath = Projection.path projectPath
    let stateGate = obj()
    let mutable revision = 0L
    let mutable closed = false
    let mutable current : (EditorSnapshot * Map<string, HoverView list>) option = None

    let nextRevision () =
        lock stateGate (fun () ->
            if closed then Error "The editor session is closed."
            else
                current <- None
                revision <- revision + 1L
                Ok revision)

    member _.Revision = lock stateGate (fun () -> revision)
    member _.Current = lock stateGate (fun () -> current |> Option.map fst)
    member _.DrainDiagnostics() : Fidelity.FSharp.Incremental.Hosting.HostDiagnostic list = []
    member _.Invalidate() : Result<int64, string> = nextRevision ()

    member _.CheckAsync(volatileContent: Map<string, string>) : Task<EditorSnapshot option> =
        match nextRevision () with
        | Error reason ->
            let failureSnapshot = {
                Revision = lock stateGate (fun () -> revision)
                ProjectPath = projectPath
                CompilerIdentity = Projection.compilerIdentity.Value
                Sources = []
                InputFiles = Projection.inputFiles projectPath
                Diagnostics = []
                ParseFailures = []
                Obligations = []
                ProgramInitialization = None
                ProgramInitializationPending = []
                Failure = Some reason
            }
            Task.FromResult<EditorSnapshot option>(Some failureSnapshot)
        | Ok requested ->
            let overrides =
                volatileContent
                |> Map.toList
                |> List.map (fun (file, text) -> Projection.path file, text)
                |> Map.ofList
            Task.Run<EditorSnapshot option>(Func<EditorSnapshot option>(fun () ->
                let snapshot, index =
                    match resolveProjectInputs projectPath with
                    | Error reason ->
                        { Revision = requested
                          ProjectPath = projectPath
                          CompilerIdentity = Projection.compilerIdentity.Value
                          Sources = []
                          InputFiles = Projection.inputFiles projectPath
                          Diagnostics = []
                          ParseFailures = []
                          Obligations = []
                          ProgramInitialization = None
                          ProgramInitializationPending = []
                          Failure = Some reason }, Map.empty
                    | Ok resolved ->
                        let units =
                            resolved.SourceUnits
                            |> Array.map (fun u ->
                                let norm = Projection.path u.FileName
                                match Map.tryFind norm overrides with
                                | Some text -> SourceUnit(u.FileName, Encoding.UTF8.GetBytes(text), u.IsSignature, u.Ownership)
                                | None -> u)
                        let check = checkFiles units (Some resolved.Platform)
                        Projection.freeze requested projectPath resolved check
                lock stateGate (fun () ->
                    if closed || requested <> revision then None
                    else
                        current <- Some (snapshot, index)
                        Some snapshot)))

    member _.CloseAsync() : Task<unit> =
        lock stateGate (fun () ->
            if not closed then
                closed <- true
                current <- None
                revision <- revision + 1L)
        Task.FromResult ()

    member _.TryHover(expectedRevision: int64, filePath: string, line: int, character: int) : HoverView option =
        let file = Projection.path filePath
        lock stateGate (fun () ->
            match current with
            | Some (snapshot, index) when snapshot.Revision = expectedRevision ->
                index
                |> Map.tryFind file
                |> Option.bind (fun candidates ->
                    candidates
                    |> List.filter (fun view ->
                        let r = view.Range
                        (line, character) >= (r.StartLine, r.StartCharacter)
                        && (line, character) < (r.EndLine, r.EndCharacter))
                    |> List.sortBy (fun view ->
                        let r = view.Range
                        r.EndLine - r.StartLine, r.EndCharacter - r.StartCharacter,
                        (match view.Kind with "VarRef" -> 0 | "Binding" | "PatternBinding" -> 1 | _ -> 2), view.NodeId)
                    |> List.tryHead
                    |> Option.filter (fun view -> view.Kind <> "Error"))
            | _ -> None)
