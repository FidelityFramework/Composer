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

let parseFramedChunkVerdicts prefix (expectedCount: int) (stdout: string) : Result<string[], string> =
    if expectedCount < 0 then
        Error (sprintf "Batch framing violation: negative expected query count %d" expectedCount)
    else
        let lines =
            stdout.Split([|'\r'; '\n'|])
            |> Array.filter (fun line -> line.Length > 0)
            |> Array.map _.Trim()
        let rec parse index cursor acc =
            if index = expectedCount then
                if cursor = lines.Length then Ok (acc |> List.rev |> List.toArray)
                else
                    Error (sprintf "Batch framing violation: %d unexpected trailing output line(s) after %d framed queries" (lines.Length - cursor) expectedCount)
            else
                let beginLine = expectedEchoLine (batchBeginMarker prefix index)
                let endLine = expectedEchoLine (batchEndMarker prefix index)
                if cursor >= lines.Length || lines[cursor] <> beginLine then
                    let observed = if cursor < lines.Length then lines[cursor] else "<eof>"
                    Error (sprintf "Batch framing violation at query %d: expected begin marker %s, observed %s" index beginLine observed)
                elif cursor + 1 >= lines.Length || lines[cursor + 1] = endLine then
                    Error (sprintf "Batch framing violation at query %d: expected a single verdict line before end marker %s" index endLine)
                elif lines[cursor + 1].Contains(prefix: string) then
                    Error (sprintf "Batch framing violation at query %d: reserved framing sentinel appeared in verdict position: %s" index lines[cursor + 1])
                elif cursor + 2 >= lines.Length || lines[cursor + 2] <> endLine then
                    let observed = if cursor + 2 < lines.Length then lines[cursor + 2] else "<eof>"
                    Error (sprintf "Batch framing violation at query %d: expected end marker %s after single verdict line, observed %s" index endLine observed)
                else
                    parse (index + 1) (cursor + 3) (lines[cursor + 1] :: acc)
        parse 0 0 []

/// Isolate a failing multi-query chunk per item for exact obligation error
/// attribution without ever masking the original batch failure: if individual
/// re-runs fail to reproduce any item error, every item fails closed with the
/// original `batchReason`.
let isolateFailedChunk
    (runSingle: string -> Result<string * string, string>)
    (batchReason: string)
    (chunk: string[])
    : Result<Result<string * string, string>[], string> =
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

/// Execute validated single-check SMT-LIB queries in bounded, `(reset)`-isolated,
/// `(echo ...)`-framed chunks. Deduplicates identical queries in first-seen
/// order, fails closed on framing violations, and never masks a failing chunk
/// behind succeeding per-item re-runs. Performs no executable identity check:
/// the caller brackets it with `withVerifiedTool`.
let runBatchWithDiagnostics
    (run: string -> Result<string * string, string>)
    (queries: string list)
    : Result<Result<string * string, string> list * string, string> =
    if List.isEmpty queries then Ok ([], "")
    else
        let uniqueRev, _, mappingRev =
            queries
            |> List.fold (fun (uniqueAcc, indexByQuery: Map<string, int>, mapAcc) q ->
                match indexByQuery.TryFind q with
                | Some idx -> uniqueAcc, indexByQuery, idx :: mapAcc
                | None ->
                    let idx = indexByQuery.Count
                    q :: uniqueAcc, indexByQuery.Add(q, idx), idx :: mapAcc) ([], Map.empty, [])
        let unique = uniqueRev |> List.rev |> List.toArray
        let mapping = List.rev mappingRev
        let chunks =
            [| for start in 0 .. batchChunkSize .. unique.Length - 1 do
                   let len = min batchChunkSize (unique.Length - start)
                   yield start, unique[start .. start + len - 1] |]
        let framed (chunk: string[]) =
            let prefix, combined = frameBatchQueries chunk
            run combined
            |> Result.bind (fun (stdout, stderr) ->
                parseFramedChunkVerdicts prefix chunk.Length stdout
                |> Result.map (fun lines -> Array.map (fun line -> line + "\n", stderr) lines, stderr))
        let runSingle query = framed [|query|] |> Result.map (fst >> Array.exactlyOne)
        let runChunk (offset, chunk: string[]) =
            let completed rows = Choice1Of2 (offset, rows)
            match framed chunk with
            | Ok (verdicts, stderr) -> Ok (Array.map Ok verdicts, stderr) |> completed
            | Error Composer.Hosting.Tool.JoinedCancellation -> Error Composer.Hosting.Tool.JoinedCancellation |> completed
            | Error Composer.Hosting.Tool.JoinedDeadline when chunk.Length > 1 ->
                let half = chunk.Length / 2
                Choice2Of2 [| offset, chunk[..half - 1]; offset + half, chunk[half..] |]
            | Error reason ->
                isolateFailedChunk runSingle reason chunk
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
