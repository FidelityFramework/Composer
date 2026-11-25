/// Zone B host batch execution of SMT-LIB queries for `Core.ProofDispatch`.
/// `frameBatchQueries` and `parseFramedChunkVerdicts` are pure: they wrap each
/// query in `(echo ...)` begin/end markers separated by `(reset)` and parse the
/// solver output back into exactly one verdict line per query. `runBatchQueries`
/// deduplicates queries and runs them in chunks of at most `batchChunkSize`
/// through a caller-supplied process runner, with bounded parallelism and
/// fail-closed, non-masking per-item isolation of a failed chunk.
/// `withVerifiedTool` checks the solver executable's SHA-256 once before and
/// once after an action; `runBatchIdentified` combines the two for one batch.
module internal Core.ProofBatch

let [<Literal>] batchChunkSize = 64

let private batchMarkerPrefix = "__fidelity_batch_"
let private batchBeginMarker prefix index = sprintf "%sbegin_%d__" prefix index
let private batchEndMarker prefix index = sprintf "%send_%d__" prefix index
let private expectedEchoLine marker = sprintf "\"%s\"" marker

let frameBatchQueries (chunk: string[]) =
    let rec choosePrefix index =
        let prefix = if index = 0 then batchMarkerPrefix else sprintf "__fidelity_batch%d_" index
        if chunk |> Array.exists (fun q -> q.Contains prefix) then choosePrefix (index + 1)
        else prefix
    let prefix = choosePrefix 0
    let framed =
        chunk |> Array.mapi (fun i q ->
            sprintf "(echo \"%s\")\n%s\n(echo \"%s\")" (batchBeginMarker prefix i) q (batchEndMarker prefix i))
        |> String.concat "\n(reset)\n\n"
    prefix, framed

let parseFramedChunkVerdictGroups prefix (expectedCounts: int[]) (stdout: string) : Result<string[][], string> =
    if expectedCounts |> Array.exists (fun count -> count < 1) then
        Error "Batch framing violation: expected positive verdict count per framed query"
    else
        let lines =
            stdout.Split([|'\r'; '\n'|])
            |> Array.filter (fun line -> line.Length > 0)
            |> Array.map _.Trim()
        let rec parse index cursor acc =
            if index = expectedCounts.Length then
                if cursor = lines.Length then Ok (acc |> List.rev |> List.toArray)
                else
                    Error (sprintf "Batch framing violation: %d unexpected trailing output line(s) after %d framed queries" (lines.Length - cursor) expectedCounts.Length)
            else
                let beginLine = expectedEchoLine (batchBeginMarker prefix index)
                let endLine = expectedEchoLine (batchEndMarker prefix index)
                let expected = expectedCounts[index]
                if cursor >= lines.Length || lines[cursor] <> beginLine then
                    let observed = if cursor < lines.Length then lines[cursor] else "<eof>"
                    Error (sprintf "Batch framing violation at query %d: expected begin marker %s, observed %s" index beginLine observed)
                else
                    let rec readVerdicts remaining pos held =
                        if remaining = 0 then
                            if pos >= lines.Length || lines[pos] <> endLine then
                                let observed = if pos < lines.Length then lines[pos] else "<eof>"
                                if expected = 1 then
                                    Error (sprintf "Batch framing violation at query %d: expected end marker %s after single verdict line, observed %s" index endLine observed)
                                else
                                    Error (sprintf "Batch framing violation at query %d: expected end marker %s after %d verdict lines, observed %s" index endLine expected observed)
                            else
                                Ok (held |> List.rev |> List.toArray, pos + 1)
                        elif pos >= lines.Length || lines[pos] = endLine then
                            if expected = 1 then
                                Error (sprintf "Batch framing violation at query %d: expected a single verdict line before end marker %s" index endLine)
                            else
                                Error (sprintf "Batch framing violation at query %d: expected %d verdict lines before end marker %s" index expected endLine)
                        elif lines[pos].Contains(prefix: string) then
                            Error (sprintf "Batch framing violation at query %d: reserved framing sentinel appeared in verdict position: %s" index lines[pos])
                        else
                            readVerdicts (remaining - 1) (pos + 1) (lines[pos] :: held)
                    match readVerdicts expected (cursor + 1) [] with
                    | Error reason -> Error reason
                    | Ok (verdicts, nextCursor) -> parse (index + 1) nextCursor (verdicts :: acc)
        parse 0 0 []

let parseFramedChunkVerdicts prefix (expectedCount: int) (stdout: string) : Result<string[], string> =
    if expectedCount < 0 then
        Error (sprintf "Batch framing violation: negative expected query count %d" expectedCount)
    else
        parseFramedChunkVerdictGroups prefix (Array.create expectedCount 1) stdout
        |> Result.map (Array.map Array.exactlyOne)

let private isolateFailedItems
    (runSingle: 'Item -> Result<'Value, string>)
    (batchReason: string)
    (chunk: 'Item[])
    : Result<Result<'Value, string>[], string> =
    if chunk.Length <= 1 then Ok (Array.create chunk.Length (Error batchReason))
    else
        let rec isolate index held =
            if index = chunk.Length then
                if held |> List.exists Result.isError then Ok (held |> List.rev |> List.toArray)
                else Error (sprintf "Batch execution failed (%s); individual re-runs did not reproduce a single-item failure" batchReason)
            else
                match runSingle chunk[index] with
                | Error Composer.Hosting.Tool.JoinedCancellation -> Error Composer.Hosting.Tool.JoinedCancellation
                | item -> isolate (index + 1) (item :: held)
        isolate 0 []

/// Isolate a failing multi-query chunk per item for exact obligation error
/// attribution without ever masking the original batch failure: if individual
/// re-runs fail to reproduce any item error, every item fails closed with the
/// original `batchReason`.
let isolateFailedChunk
    (runSingle: string -> Result<string * string, string>)
    (batchReason: string)
    (chunk: string[])
    : Result<Result<string * string, string>[], string> =
    isolateFailedItems runSingle batchReason chunk

/// Verify the executable SHA-256 once before and once after `action`. A change
/// at either point fails closed; the action's own error is returned unchanged.
let withVerifiedTool
    (fileHash: string -> string)
    (executable: string)
    (expectedSha256: string)
    (action: unit -> Result<'T, string>)
    : Result<'T, string> =
    if fileHash executable <> expectedSha256 then
        Error (sprintf "Proof tool changed before execution: %s" executable)
    else
        action ()
        |> Result.bind (fun value ->
            if fileHash executable <> expectedSha256 then
                Error (sprintf "Proof tool changed during execution: %s" executable)
            else Ok value)

let private chunkScopes (unique: (int * string)[]) : (int * (int * string)[])[] =
    let rec loop index chunkStart chunkCount currentRev chunksRev =
        if index = unique.Length then
            let chunks =
                if List.isEmpty currentRev then chunksRev
                else (chunkStart, currentRev |> List.rev |> List.toArray) :: chunksRev
            chunks |> List.rev |> List.toArray
        else
            let count, _ as item = unique[index]
            if not (List.isEmpty currentRev) && chunkCount + count > batchChunkSize then
                loop (index + 1) index count [item] ((chunkStart, currentRev |> List.rev |> List.toArray) :: chunksRev)
            else
                loop (index + 1) chunkStart (chunkCount + count) (item :: currentRev) chunksRev
    if unique.Length = 0 then [||]
    else loop 0 0 0 [] []

/// Execute validated SMT-LIB scopes (each carrying its exact expected verdict
/// count, 1 for single checks or N for a shared-stack non-sentinel scope) in
/// bounded, `(reset)`-isolated, `(echo ...)`-framed chunks.
let runBatchScopesWithDiagnostics
    (run: string -> Result<string * string, string>)
    (queries: (int * string) list)
    : Result<Result<string list * string, string> list * string, string> =
    if List.isEmpty queries then Ok ([], "")
    else
        let uniqueRev, _, mappingRev =
            queries
            |> List.fold (fun (uniqueAcc, indexByQuery: Map<int * string, int>, mapAcc) item ->
                match indexByQuery.TryFind item with
                | Some idx -> uniqueAcc, indexByQuery, idx :: mapAcc
                | None ->
                    let idx = indexByQuery.Count
                    item :: uniqueAcc, indexByQuery.Add(item, idx), idx :: mapAcc) ([], Map.empty, [])
        let unique = uniqueRev |> List.rev |> List.toArray
        let mapping = List.rev mappingRev
        let chunks = chunkScopes unique
        let framed (chunk: (int * string)[]) =
            let prefix, combined = frameBatchQueries (Array.map snd chunk)
            run combined
            |> Result.bind (fun (stdout, stderr) ->
                parseFramedChunkVerdictGroups prefix (Array.map fst chunk) stdout
                |> Result.map (fun groups -> Array.map (fun lines -> Array.toList lines, stderr) groups, stderr))
        let runSingle item = framed [|item|] |> Result.map (fst >> Array.exactlyOne)
        let runChunk (offset, chunk: (int * string)[]) =
            let completed rows = Choice1Of2 (offset, rows)
            match framed chunk with
            | Ok (verdicts, stderr) -> Ok (Array.map Ok verdicts, stderr) |> completed
            | Error Composer.Hosting.Tool.JoinedCancellation -> Error Composer.Hosting.Tool.JoinedCancellation |> completed
            | Error Composer.Hosting.Tool.JoinedDeadline when chunk.Length > 1 ->
                let half = chunk.Length / 2
                Choice2Of2 [| offset, chunk[..half - 1]; offset + half, chunk[half..] |]
            | Error reason ->
                isolateFailedItems runSingle reason chunk
                |> Result.map (fun rows -> rows, (rows |> Array.choose Result.toOption |> Array.map snd |> String.concat ""))
                |> completed
        let rec resolve groups =
            let attempts =
                match groups with
                | [| only |] -> [| runChunk only |]
                | _ -> Composer.Hosting.Tool.runIndependent 4 runChunk groups
            let completed = attempts |> Array.choose (function Choice1Of2 rows -> Some rows | _ -> None)
            let smaller = attempts |> Array.collect (function Choice2Of2 halves -> halves | _ -> [||])
            let refused = completed |> Array.choose (fun (_, result) -> match result with Error reason -> Some reason | Ok _ -> None)
            if Array.contains Composer.Hosting.Tool.JoinedCancellation refused then Error Composer.Hosting.Tool.JoinedCancellation
            elif refused.Length > 0 then Error refused[0]
            else
                let rows = completed |> Array.choose (function offset, Ok values -> Some (offset, values) | _ -> None)
                if smaller.Length = 0 then Ok rows else resolve smaller |> Result.map (Array.append rows)
        resolve chunks |> Result.map (fun groups ->
            let ordered = groups |> Array.sortBy fst |> Array.map snd
            let flat = ordered |> Array.collect fst
            mapping |> List.map (fun idx -> flat[idx]), ordered |> Array.map snd |> String.concat "")

/// Execute validated single-check SMT-LIB queries in bounded, `(reset)`-isolated,
/// `(echo ...)`-framed chunks. Deduplicates identical queries in first-seen
/// order, fails closed on framing violations, and never masks a failing chunk
/// behind succeeding per-item re-runs. Performs no executable identity check:
/// the caller brackets it with `withVerifiedTool`.
let runBatchWithDiagnostics
    (run: string -> Result<string * string, string>)
    (queries: string list)
    : Result<Result<string * string, string> list * string, string> =
    runBatchScopesWithDiagnostics run (queries |> List.map (fun query -> 1, query))
    |> Result.map (fun (rows, stderr) ->
        rows |> List.map (Result.map (fun (lines, err) -> List.exactlyOne lines + "\n", err)), stderr)

let runBatchQueries run queries = runBatchWithDiagnostics run queries |> Result.map fst

/// One batch against one already-identified solver binary: `runBatchQueries`
/// bracketed by a single `withVerifiedTool` check. An empty batch runs nothing.
let runBatchIdentified
    (fileHash: string -> string)
    (run: string -> Result<string * string, string>)
    (executable: string)
    (expectedSha256: string)
    (queries: string list)
    : Result<Result<string * string, string> list, string> =
    if List.isEmpty queries then Ok []
    else withVerifiedTool fileHash executable expectedSha256 (fun () -> runBatchQueries run queries)
