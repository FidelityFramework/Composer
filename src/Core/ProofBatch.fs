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

open System

let [<Literal>] batchChunkSize = 64
let maxBatchParallelism = min 4 (max 1 Environment.ProcessorCount)

let private batchMarkerPrefix = "__fidelity_batch_"
let private batchBeginMarker index = sprintf "%sbegin_%d__" batchMarkerPrefix index
let private batchEndMarker index = sprintf "%send_%d__" batchMarkerPrefix index
let private expectedEchoLine marker = sprintf "\"%s\"" marker

let frameBatchQueries (chunk: string[]) : Result<string, string> =
    if chunk |> Array.exists (fun q -> q.Contains(batchMarkerPrefix, StringComparison.Ordinal)) then
        Error "Batch framing violation: SMT query contains reserved framing sentinel token"
    else
        chunk
        |> Array.mapi (fun i q ->
            sprintf "(echo \"%s\")\n%s\n(echo \"%s\")" (batchBeginMarker i) q (batchEndMarker i))
        |> String.concat "\n(reset)\n\n"
        |> Ok

let parseFramedChunkVerdicts (expectedCount: int) (stdout: string) : Result<string[], string> =
    if expectedCount < 0 then
        Error (sprintf "Batch framing violation: negative expected query count %d" expectedCount)
    else
        let lines =
            stdout.Split([|'\r'; '\n'|], StringSplitOptions.RemoveEmptyEntries)
            |> Array.map _.Trim()
        let rec parse index cursor acc =
            if index = expectedCount then
                if cursor = lines.Length then Ok (acc |> List.rev |> List.toArray)
                else
                    Error (sprintf "Batch framing violation: %d unexpected trailing output line(s) after %d framed queries" (lines.Length - cursor) expectedCount)
            else
                let beginLine = expectedEchoLine (batchBeginMarker index)
                let endLine = expectedEchoLine (batchEndMarker index)
                if cursor >= lines.Length || lines[cursor] <> beginLine then
                    let observed = if cursor < lines.Length then lines[cursor] else "<eof>"
                    Error (sprintf "Batch framing violation at query %d: expected begin marker %s, observed %s" index beginLine observed)
                elif cursor + 1 >= lines.Length || lines[cursor + 1] = endLine then
                    Error (sprintf "Batch framing violation at query %d: expected a single verdict line before end marker %s" index endLine)
                elif lines[cursor + 1].Contains(batchMarkerPrefix, StringComparison.Ordinal) then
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
    : Result<string * string, string>[] =
    if chunk.Length <= 1 then
        Array.create chunk.Length (Error batchReason)
    else
        let isolated = chunk |> Array.map runSingle
        if isolated |> Array.exists Result.isError then
            isolated
        else
            let nonMasked =
                sprintf "Batch execution failed (%s); individual re-runs did not reproduce a single-item failure" batchReason
            Array.create chunk.Length (Error nonMasked)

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
let runBatchQueries
    (run: string -> Result<string * string, string>)
    (queries: string list)
    : Result<string * string, string> list =
    if List.isEmpty queries then []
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
        let runChunk (offset, chunk: string[]) =
            let completed results = Choice1Of2 (offset, results)
            let refuse reason = Array.create chunk.Length (Error reason) |> completed
            match frameBatchQueries chunk with
            | Error reason -> refuse reason
            | Ok combined ->
                match run combined with
                | Ok (stdout, stderr) ->
                    match parseFramedChunkVerdicts chunk.Length stdout with
                    | Ok verdicts -> verdicts |> Array.map (fun line -> Ok (line + "\n", stderr)) |> completed
                    | Error reason -> refuse reason
                | Error Composer.Hosting.Tool.JoinedDeadline when chunk.Length > 1 ->
                    // A process deadline says nothing about an individual check. Re-solve smaller
                    // independent groups under the same limits until the slow item is isolated.
                    let half = chunk.Length / 2
                    Choice2Of2 [| offset, chunk[..half - 1]; offset + half, chunk[half..] |]
                | Error Composer.Hosting.Tool.JoinedCancellation -> refuse Composer.Hosting.Tool.JoinedCancellation
                | Error reason -> isolateFailedChunk run reason chunk |> completed
        let rec resolve groups =
            let attempts =
                match groups with
                | [| only |] -> [| runChunk only |]
                | _ ->
                    groups
                    |> Array.map (fun group -> async { return runChunk group })
                    |> fun work -> Async.Parallel(work, maxDegreeOfParallelism = maxBatchParallelism)
                    |> Async.RunSynchronously
            let completed = attempts |> Array.choose (function Choice1Of2 rows -> Some rows | _ -> None)
            let smaller = attempts |> Array.collect (function Choice2Of2 halves -> halves | _ -> [||])
            if smaller.Length = 0 then completed else Array.append completed (resolve smaller)
        let flat = chunks |> resolve |> Array.sortBy fst |> Array.collect snd
        mapping |> List.map (fun idx -> flat[idx])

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
    else withVerifiedTool fileHash executable expectedSha256 (fun () -> Ok (runBatchQueries run queries))
