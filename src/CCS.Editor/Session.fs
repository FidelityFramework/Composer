namespace Clef.Compiler.Editor

open System
open System.Collections.Concurrent
open System.Collections.Generic
open System.IO
open System.Security.Cryptography
open System.Text
open System.Threading
open System.Threading.Tasks
open ClefArena.SyntaxKinds
open ClefArena.IncrementalArena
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

    let private offsetToLineCol0 (arena: inref<ClefArena.SyntaxKinds.ParseArena>) (offset: int) : int * int =
        let struct (line1, col1) = arena.LineCol(offset)
        max 0 (line1 - 1), max 0 (col1 - 1)

    let private nodeSpan (normalizedNames: string[]) (check: CheckResult) (globalNodeId: int) : SourceSpan option =
        let rev = check.Revision
        if globalNodeId < 0 || globalNodeId >= rev.SyntaxNodeCount then None
        else
            let f = int rev.NodeFile.[globalNodeId]
            if f < 0 || f >= check.FileArenas.Length || f >= normalizedNames.Length then None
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
                        let sl, sc = offsetToLineCol0 &arena s
                        let el, ec = offsetToLineCol0 &arena (s + l)
                        Some { FilePath = normalizedNames.[f]; StartLine = sl; StartCharacter = sc; EndLine = el; EndCharacter = ec }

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

    let private makeNodeView (normalizedNames: string[]) (check: CheckResult) (g: int) : NodeView =
        let rev = check.Revision
        { NodeId = g
          Name = nodeName check g
          Kind = if g >= 0 && g < rev.NodeKind.Length then kindName rev.NodeKind.[g] else "Unknown"
          Type = if g >= 0 && g < rev.NodeType.Length then formatPhgType rev.Types 0 rev.NodeType.[g] else "unknown"
          Range = nodeSpan normalizedNames check g
          IsReachable = g >= 0 && g < rev.TotalNodeCount && Bitset.test rev.Reachable g
          ValueRange = valueRangeText rev g }

    let private diagnosticView (normalizedNames: string[]) (check: CheckResult) (d: CompilerDiag) : DiagnosticView =
        let sev =
            match d.Severity with
            | CompilerSeverity.Error -> "Error"
            | CompilerSeverity.Warning -> "Warning"
            | _ -> "Info"
        let isReachable = d.NodeId >= 0 && d.NodeId < check.Revision.TotalNodeCount && Bitset.test check.Revision.Reachable d.NodeId
        let codeStr = "CCS" + d.Code.ToString("D4")
        { Severity = sev
          EffectiveSeverity = sev
          Code = codeStr
          Message = "Compiler diagnostic " + codeStr
          Range = nodeSpan normalizedNames check d.NodeId
          RelatedNodeIds = if d.NodeId >= 0 then [ d.NodeId ] else []
          Reachability = if isReachable then "Reachable" else "Unreachable"
          IsUnnecessary = false }

    let private smtMemo = ConcurrentDictionary<struct (byte * byte * int64 * int64 * int), struct (string * string)>()

    let private obligationSmtCached (ob: PhgObligation) : struct (string * string) =
        let key = struct (ob.Kind, ob.Status, ob.LoBound, ob.HiBound, ob.AuxBits)
        match smtMemo.TryGetValue(key) with
        | true, hit -> hit
        | false, _ ->
            let store = PhgObligationStore(4)
            store.Add(ob.SiteNodeId, ob.Kind, ob.Status, ob.LoBound, ob.HiBound, ob.AuxBits) |> ignore
            let bytes = PhgSmtEmitter.emitSmt2Bytes store true
            let smt = Encoding.UTF8.GetString(bytes)
            let qHash = hash bytes
            let res = struct (smt, qHash)
            smtMemo.[key] <- res
            res

    let fileStamp (filePath: string) : struct (int64 * int64) =
        try
            let info = FileInfo(filePath)
            if info.Exists then struct (info.LastWriteTimeUtc.Ticks, info.Length)
            else struct (-1L, -1L)
        with _ -> struct (-1L, -1L)

    let computeMinimalTextEdit (oldBytes: byte[]) (newBytes: byte[]) : TextEdit option =
        let oldLen = oldBytes.Length
        let newLen = newBytes.Length
        let minLen = min oldLen newLen
        let mutable prefix = 0
        while prefix < minLen && oldBytes.[prefix] = newBytes.[prefix] do
            prefix <- prefix + 1
        if prefix = oldLen && prefix = newLen then None
        else
            let mutable suffix = 0
            let maxSuffix = min (oldLen - prefix) (newLen - prefix)
            while suffix < maxSuffix && oldBytes.[oldLen - 1 - suffix] = newBytes.[newLen - 1 - suffix] do
                suffix <- suffix + 1
            let editOldLen = oldLen - prefix - suffix
            let editNewLen = newLen - prefix - suffix
            let inserted =
                if editNewLen = 0 then Array.empty
                else
                    let buf = GC.AllocateUninitializedArray<byte> editNewLen
                    Buffer.BlockCopy(newBytes, prefix, buf, 0, editNewLen)
                    buf
            Some (TextEdit(prefix, editOldLen, inserted))

    let freeze (revision: int64) (projectPath: string) (inputFilesCached: string list) (sourceTexts: string[]) (normalizedNames: string[]) (firstDirtyFile: int) (cachedHovers: HoverView list[]) (cachedObs: ResizeArray<ObligationView>) (cachedDiags: ResizeArray<DiagnosticView>) (check: CheckResult) : EditorSnapshot * Map<string, HoverView list> =
        let rev = check.Revision
        let obs = rev.Obligations
        let mutable firstDirtyNodeBase = 0
        for f = 0 to min firstDirtyFile check.FileArenas.Length - 1 do
            firstDirtyNodeBase <- firstDirtyNodeBase + check.FileArenas.[f].NodeCount

        let anchorsBySite = Dictionary<int, ResizeArray<string>>()
        let mutable obIdx = 0
        let nextCachedObs = ResizeArray<ObligationView>(obs.Count)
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
                let view =
                    if ob.SiteNodeId >= 0 && ob.SiteNodeId < firstDirtyNodeBase && obIdx < cachedObs.Count && cachedObs.[obIdx].NodeId = ob.SiteNodeId && cachedObs.[obIdx].Id = anchor then
                        let v = cachedObs.[obIdx]
                        obIdx <- obIdx + 1
                        v
                    else
                        let struct (smt, qHash) = obligationSmtCached ob
                        let premise = if ob.SiteNodeId >= 0 && ob.SiteNodeId < rev.SyntaxNodeCount then [ makeNodeView normalizedNames check ob.SiteNodeId ] else []
                        { Id = anchor
                          NodeId = ob.SiteNodeId
                          Kind = PhgObligationKind.name ob.Kind
                          Logic = "QF_LIA"
                          Statement = $"{PhgObligationKind.name ob.Kind} [{ob.LoBound}..{ob.HiBound}]"
                          Source = $"node {ob.SiteNodeId}"
                          Refs = []
                          Range = nodeSpan normalizedNames check ob.SiteNodeId
                          Premises = premise
                          SmtLib = Some smt
                          QueryHash = Some qHash
                          MissingPremises = []
                          PremisesSmtLib = None
                          Role = Some "phg-obligation"
                          TrustedBase = []
                          Obligation = ob }
                nextCachedObs.Add(view)
                yield view ]
        cachedObs.Clear()
        cachedObs.AddRange(nextCachedObs)

        let fileCount = check.FileArenas.Length
        let mutable hoverMap = Map.empty
        let mutable nodeCursor = 0
        for f = 0 to fileCount - 1 do
            let fNodeCount = check.FileArenas.[f].NodeCount
            let fileEnd = nodeCursor + fNodeCount
            if f < firstDirtyFile && f < cachedHovers.Length && not (isNull (box cachedHovers.[f])) then
                let reused = cachedHovers.[f]
                if not reused.IsEmpty then
                    hoverMap <- Map.add normalizedNames.[f] reused hoverMap
            else
                let bucket = ResizeArray<HoverView>()
                for g = nodeCursor to min (fileEnd - 1) (rev.SyntaxNodeCount - 1) do
                    let nk = rev.NodeKind.[g]
                    if nk = NodeKind.Binding || nk = NodeKind.ExprIdent || nk = NodeKind.ExprLongIdent || nk = NodeKind.PatNamed || nk = NodeKind.PatLongIdent then
                        match nodeSpan normalizedNames check g with
                        | None -> ()
                        | Some range ->
                            let nv = makeNodeView normalizedNames check g
                            let defId = if g < rev.RefTarget.Length then rev.RefTarget.[g] else -1
                            let defSpan = if defId >= 0 && defId < rev.SyntaxNodeCount then nodeSpan normalizedNames check defId else None
                            let obIds =
                                match anchorsBySite.TryGetValue(g) with
                                | true, list -> Seq.toList list
                                | false, _ -> []
                            bucket.Add({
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
                let list = Seq.toList bucket
                if f < cachedHovers.Length then cachedHovers.[f] <- list
                if not list.IsEmpty then
                    hoverMap <- Map.add normalizedNames.[f] list hoverMap
            nodeCursor <- fileEnd

        let sources =
            [ for i = 0 to check.FileNames.Length - 1 do
                yield { FilePath = normalizedNames.[i]; Content = sourceTexts.[i] } ]

        let nextCachedDiags = ResizeArray<DiagnosticView>(check.DiagCount)
        let mutable diagIdx = 0
        let diags =
            [ for i = 0 to check.DiagCount - 1 do
                let d = check.Diagnostics.[i]
                let view =
                    if d.FileIndex < firstDirtyFile && diagIdx < cachedDiags.Count && cachedDiags.[diagIdx].RelatedNodeIds = (if d.NodeId >= 0 then [ d.NodeId ] else []) then
                        let v = cachedDiags.[diagIdx]
                        diagIdx <- diagIdx + 1
                        v
                    else
                        diagnosticView normalizedNames check d
                nextCachedDiags.Add(view)
                yield view ]
        cachedDiags.Clear()
        cachedDiags.AddRange(nextCachedDiags)
        let snapshot = {
            Revision = revision
            ProjectPath = projectPath
            CompilerIdentity = compilerIdentity.Value
            Sources = sources
            InputFiles = inputFilesCached
            Diagnostics = diags
            ParseFailures = []
            Obligations = obligations
            ProgramInitialization = None
            ProgramInitializationPending = []
            Failure = None
        }
        snapshot, hoverMap

/// Serialized incremental editor read service backed directly by `ClefCompilerService.ProjectService.ClefWorkspace` + `Fidelity.PHG`.
type EditorSession(projectPath: string) =
    let projectPath = Projection.path projectPath
    let stateGate = obj()
    let checkGate = obj()
    let workspace = ClefWorkspace(8192)
    let mutable revision = 0L
    let mutable closed = false
    let mutable current : (EditorSnapshot * Map<string, HoverView list>) option = None

    // Incremental workspace cache (protected by `checkGate`)
    let mutable cachedResolved : ResolvedProjectInputs option = None
    let mutable cachedInputFiles : string list = []
    let mutable manifestStamps : (string * struct (int64 * int64))[] = Array.empty
    let mutable diskStamps : struct (int64 * int64)[] = Array.empty
    let mutable diskBytes : byte[][] = Array.empty
    let mutable diskTexts : string[] = Array.empty
    let mutable activeBytes : byte[][] = Array.empty
    let mutable activeTexts : string[] = Array.empty
    let mutable normalizedNames : string[] = Array.empty
    let mutable cachedHovers : HoverView list[] = Array.empty
    let cachedObs = ResizeArray<ObligationView>()
    let cachedDiags = ResizeArray<DiagnosticView>()

    let manifestsUnchanged () =
        cachedResolved.IsSome &&
        manifestStamps.Length > 0 &&
        (let mutable ok = true
         let mutable i = 0
         while i < manifestStamps.Length && ok do
             let p, stamp = manifestStamps.[i]
             if Projection.fileStamp p <> stamp then ok <- false
             i <- i + 1
         ok)

    let runIncrementalCheck (requested: int64) (overrides: Map<string, string>) : EditorSnapshot * Map<string, HoverView list> =
        lock checkGate (fun () ->
            if not (manifestsUnchanged ()) then
                match resolveProjectInputs projectPath with
                | Error reason ->
                    cachedResolved <- None
                    manifestStamps <- Array.empty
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
                    let n = resolved.SourceUnits.Length
                    let normNames = Array.init n (fun i -> Projection.path resolved.SourceUnits.[i].FileName)
                    let dStamps = Array.init n (fun i -> Projection.fileStamp resolved.SourceUnits.[i].FileName)
                    let dBytes = Array.init n (fun i -> resolved.SourceUnits.[i].Bytes)
                    let dTexts = Array.init n (fun i -> Encoding.UTF8.GetString(dBytes.[i]))
                    let aBytes = Array.zeroCreate<byte[]> n
                    let aTexts = Array.zeroCreate<string> n
                    let units =
                        Array.init n (fun i ->
                            let u = resolved.SourceUnits.[i]
                            match Map.tryFind normNames.[i] overrides with
                            | Some text ->
                                let b = Encoding.UTF8.GetBytes(text)
                                aBytes.[i] <- b
                                aTexts.[i] <- text
                                SourceUnit(u.FileName, b, u.IsSignature, u.Ownership)
                            | None ->
                                aBytes.[i] <- dBytes.[i]
                                aTexts.[i] <- dTexts.[i]
                                u)
                    let check = workspace.OpenFiles(units, resolved.Platform)
                    cachedResolved <- Some resolved
                    cachedInputFiles <- (resolved.ManifestPaths @ resolved.SourcePaths) |> List.map Projection.path |> List.distinct |> List.sort
                    manifestStamps <- resolved.ManifestPaths |> List.map (fun p -> p, Projection.fileStamp p) |> List.toArray
                    diskStamps <- dStamps
                    diskBytes <- dBytes
                    diskTexts <- dTexts
                    activeBytes <- aBytes
                    activeTexts <- aTexts
                    normalizedNames <- normNames
                    cachedHovers <- Array.zeroCreate<HoverView list> n
                    cachedObs.Clear()
                    cachedDiags.Clear()
                    Projection.freeze requested projectPath cachedInputFiles activeTexts normalizedNames 0 cachedHovers cachedObs cachedDiags check
            else
                let resolved = cachedResolved.Value
                let n = resolved.SourceUnits.Length
                let mutable latestCheck : CheckResult option = workspace.LastResult
                let mutable firstDirty = n
                for i = 0 to n - 1 do
                    let norm = normalizedNames.[i]
                    let targetBytes, targetText =
                        match Map.tryFind norm overrides with
                        | Some text ->
                            if Object.ReferenceEquals(text, activeTexts.[i]) || text = activeTexts.[i] then
                                activeBytes.[i], activeTexts.[i]
                            else
                                Encoding.UTF8.GetBytes(text), text
                        | None ->
                            if overrides.IsEmpty then
                                let curStamp = Projection.fileStamp resolved.SourceUnits.[i].FileName
                                if curStamp <> diskStamps.[i] then
                                    let fresh = File.ReadAllBytes(resolved.SourceUnits.[i].FileName)
                                    diskStamps.[i] <- curStamp
                                    diskBytes.[i] <- fresh
                                    diskTexts.[i] <- Encoding.UTF8.GetString(fresh)
                            diskBytes.[i], diskTexts.[i]
                    if not (Object.ReferenceEquals(activeBytes.[i], targetBytes)) then
                        match Projection.computeMinimalTextEdit activeBytes.[i] targetBytes with
                        | None ->
                            activeBytes.[i] <- targetBytes
                            activeTexts.[i] <- targetText
                        | Some edit ->
                            let struct (nextCheck, _delta) = workspace.ApplyEdit(i, edit)
                            activeBytes.[i] <- targetBytes
                            activeTexts.[i] <- targetText
                            latestCheck <- Some nextCheck
                            if i < firstDirty then firstDirty <- i
                let check =
                    match latestCheck with
                    | Some c -> c
                    | None -> workspace.OpenFiles(resolved.SourceUnits, resolved.Platform)
                Projection.freeze requested projectPath cachedInputFiles activeTexts normalizedNames firstDirty cachedHovers cachedObs cachedDiags check)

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
                let snapshot, index = runIncrementalCheck requested overrides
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
