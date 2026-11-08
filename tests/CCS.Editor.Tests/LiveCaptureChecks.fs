module LiveCaptureChecks

// Bounded compiled stdio client for the actual Lattice server.
open System
open System.IO
open System.Diagnostics
open System.Text
open System.Threading
open Fidelity.Data.JSON
open Clef.Compiler.Editor
module J = Core.JsonEncoding

// Measure the real server from an unsaved edit through its last source verdict.
let sampleLatency project (sources: SourceFile list) (sample: SourceFile) expectedCount =
    let server = Path.GetFullPath(Path.Combine(__SOURCE_DIRECTORY__, "../../src/Lattice.Server/bin/Debug/net10.0/Lattice.Server.dll"))
    let options = ProcessStartInfo(Environment.ProcessPath, UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true)
    options.ArgumentList.Add server
    options.ArgumentList.Add "--project"
    options.ArgumentList.Add(Path.GetFullPath project)
    use child = new Process(StartInfo = options)
    if not (child.Start()) then failwith "Could not start Lattice for sample latency."
    let stderr = child.StandardError.ReadToEndAsync()
    let input, output = child.StandardInput.BaseStream, child.StandardOutput.BaseStream
    let send value =
        let body = J.serialize value |> Encoding.UTF8.GetBytes
        let header = Encoding.ASCII.GetBytes(sprintf "Content-Length: %d\r\n\r\n" body.Length)
        input.Write header
        input.Write body
        input.Flush()
    let field = J.field
    let uri = Uri(Path.GetFullPath sample.FilePath).AbsoluteUri
    let optional name = function
        | JsonValue.Object fields -> fields |> List.tryPick (fun (key, value) -> if key = name then Some value else None)
        | _ -> None
    let mutable changes = 0
    let mutable diagnosticVersion = 0
    use timeout = new CancellationTokenSource(TimeSpan.FromMinutes 3.)
    let receive () =
        let header = StringBuilder()
        let one = Array.zeroCreate<byte> 1
        while not (header.ToString().EndsWith("\r\n\r\n", StringComparison.Ordinal)) do
            output.ReadExactlyAsync(one.AsMemory(), timeout.Token).AsTask().GetAwaiter().GetResult()
            header.Append(char one[0]) |> ignore
            if header.Length > 8192 then failwith "Oversized sample LSP header."
        let length = header.ToString().Split("\r\n", StringSplitOptions.RemoveEmptyEntries) |> Array.pick (fun line ->
            if line.StartsWith("Content-Length:", StringComparison.OrdinalIgnoreCase) then Some(Int32.Parse(line.Substring(15).Trim())) else None)
        if length < 0 || length > 16 * 1024 * 1024 then failwith "Invalid sample LSP frame length."
        let body = Array.zeroCreate<byte> length
        output.ReadExactlyAsync(body.AsMemory(), timeout.Token).AsTask().GetAwaiter().GetResult()
        let message = Encoding.UTF8.GetString body |> J.parse
        if optional "method" message = Some(J.text "clef/proofsChanged") then changes <- changes + 1
        if optional "method" message = Some(J.text "textDocument/publishDiagnostics") then
            let payload = field "params" message
            if field "uri" payload = J.text uri then
                optional "version" payload |> Option.iter (fun version -> diagnosticVersion <- J.asInt32 version)
        message
    let notify methodName parameters =
        send (J.object ["jsonrpc", J.text "2.0"; "method", J.text methodName
                        if parameters <> JsonValue.Null then "params", parameters])
    let mutable requestId = 0
    let rec requestWithRetries retries methodName parameters =
        requestId <- requestId + 1
        send (J.object ["jsonrpc", J.text "2.0"; "id", J.integer requestId; "method", J.text methodName
                        if parameters <> JsonValue.Null then "params", parameters])
        let mutable reply = None
        while reply.IsNone do
            let message = receive ()
            if optional "id" message = Some(J.integer requestId) then reply <- Some message
        match optional "error" reply.Value with
        | Some error when retries > 0 && methodName = "clef/proofs" && (field "code" error |> J.asInt32) = -32801 ->
            timeout.Token.ThrowIfCancellationRequested()
            requestWithRetries (retries - 1) methodName parameters
        | Some error -> failwithf "Sample LSP request failed: %s" (J.serialize error)
        | None -> field "result" reply.Value
    let request methodName parameters = requestWithRetries 30 methodName parameters
    let document fileUri version = J.object ["uri", J.text fileUri; "version", J.integer version]
    let change version text =
        notify "textDocument/didChange" (J.object ["textDocument", document uri version; "contentChanges", J.list id [J.object ["text", J.text text]]])
    let verdicts version =
        while diagnosticVersion <> version do receive () |> ignore
        let mutable settled = None
        while settled.IsNone do
            let before = changes
            let rows =
                sources |> List.collect (fun source ->
                    let sourceUri = Uri(Path.GetFullPath source.FilePath).AbsoluteUri
                    let sourceVersion = if sourceUri = uri then version else 1
                    let response = request "clef/proofs" (J.object ["textDocument", document sourceUri sourceVersion])
                    field "obligations" response |> J.asArray)
                |> List.map (fun row -> field "id" row, row) |> Map.ofList |> Map.toList |> List.map snd
            if rows.Length = expectedCount && rows |> List.forall (fun row -> field "status" row |> field "state" |> J.asText = "proved") then
                settled <- Some rows
            elif before = changes then
                while before = changes do receive () |> ignore
        settled.Value
    try
        request "initialize" (J.object ["rootUri", J.text (Uri(Path.GetDirectoryName(Path.GetFullPath project)).AbsoluteUri); "capabilities", J.object []]) |> ignore
        notify "initialized" (J.object [])
        for source in sources do
            let sourceUri = Uri(Path.GetFullPath source.FilePath).AbsoluteUri
            notify "textDocument/didOpen" (J.object ["textDocument", J.object ["uri", J.text sourceUri; "languageId", J.text "clef"; "version", J.integer 1; "text", J.text source.Content]])
        let cold = Stopwatch.StartNew()
        change 2 (sample.Content + "\n")
        let first = verdicts 2
        cold.Stop()
        let cached = Stopwatch.StartNew()
        change 3 (sample.Content + "\n\n")
        let second = verdicts 3
        cached.Stop()
        let hashes rows = rows |> List.map (fun row -> field "id" row, field "queryHash" row) |> Map.ofList
        if hashes first <> hashes second then failwith "Sample cache measurement changed proof query identities."
        printfn "HelloDimensionsProof edit-to-verdict: cold %.1f ms; cached %.1f ms; %d proved obligations" cold.Elapsed.TotalMilliseconds cached.Elapsed.TotalMilliseconds first.Length
        request "shutdown" JsonValue.Null |> ignore
        notify "exit" JsonValue.Null
        child.StandardInput.Close()
        if not (child.WaitForExit 5000) || child.ExitCode <> 0 then failwith "Sample Lattice did not shut down cleanly."
    finally
        if not child.HasExited then child.Kill(true)
        child.WaitForExit()
        let errors = stderr.GetAwaiter().GetResult()
        if not (String.IsNullOrWhiteSpace errors) then eprintfn "%s" errors

let run (serverPath: string) (evidenceRoot: string) =
    let server, root = Path.GetFullPath serverPath, Path.GetFullPath evidenceRoot
    if not (File.Exists server) || Directory.Exists root then failwith "Require a built server and a new evidence directory."
    Directory.CreateDirectory root |> ignore
    let source = """module Capture
[<Measure>] type m
[<Measure>] type s
[<EntryPoint>]
let main _ =
    let offset = 7<m>
    let make () = fun (value: int<m>) -> offset + value
    let shift = make ()
    let answer = shift 3<m>
    if answer = 10<m> then 0 else 1
"""
    let file = Path.Combine(root, "Capture.clef")
    let project = Path.Combine(root, "Capture.fidproj")
    File.WriteAllText(file, source)
    File.WriteAllText(project, "[package]\nname = \"live-capture-check\"\n[compilation]\ntarget = \"cpu\"\n[build]\nsources = [\"Capture.clef\"]\noutput_kind = \"console\"\n")
    let uri = Uri(file).AbsoluteUri
    let options = ProcessStartInfo("dotnet", UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true)
    let solver = Path.Combine(root, "cvc5")
    let selectedSolver = ProofReceipts.solver ()
    let solverTarget =
        if Path.IsPathRooted selectedSolver then selectedSolver
        else Environment.GetEnvironmentVariable("PATH").Split(Path.PathSeparator) |> Array.map (fun directory -> Path.Combine(directory, selectedSolver)) |> Array.find File.Exists |> Path.GetFullPath
    File.CreateSymbolicLink(solver, solverTarget) |> ignore
    options.Environment["CLEF_CVC5"] <- solver
    options.ArgumentList.Add server
    options.ArgumentList.Add "--project"
    options.ArgumentList.Add project
    use child = new Process(StartInfo = options)
    if not (child.Start()) then failwith "Could not start Lattice."
    let stderr = child.StandardError.ReadToEndAsync()
    let input, output = child.StandardInput.BaseStream, child.StandardOutput.BaseStream
    use transcript = new StreamWriter(Path.Combine(root, "protocol.jsonl"))
    let trace direction text =
        transcript.WriteLine(J.serialize (J.object ["direction", J.text direction; "message", J.text text]))
        transcript.Flush()
    let send value =
        let text = J.serialize value
        trace "send" text
        let body = Encoding.UTF8.GetBytes text
        let header = Encoding.ASCII.GetBytes(sprintf "Content-Length: %d\r\n\r\n" body.Length)
        input.Write header
        input.Write body
        input.Flush()
    let mutable proofChanges = 0
    let publications = ResizeArray<JsonValue>()
    let receive (token: CancellationToken) =
        let header = StringBuilder()
        let one = Array.zeroCreate<byte> 1
        while not (header.ToString().EndsWith("\r\n\r\n", StringComparison.Ordinal)) do
            output.ReadExactlyAsync(one.AsMemory(), token).AsTask().GetAwaiter().GetResult()
            header.Append(char one[0]) |> ignore
            if header.Length > 8192 then failwith "Oversized LSP header."
        let length =
            header.ToString().Split("\r\n", StringSplitOptions.RemoveEmptyEntries)
            |> Array.pick (fun line ->
                if line.StartsWith("Content-Length:", StringComparison.OrdinalIgnoreCase) then Some (Int32.Parse(line.Substring(15).Trim())) else None)
        if length < 0 || length > 16 * 1024 * 1024 then failwith "Invalid LSP frame length."
        let body = Array.zeroCreate<byte> length
        output.ReadExactlyAsync(body.AsMemory(), token).AsTask().GetAwaiter().GetResult()
        let text = Encoding.UTF8.GetString body
        trace "receive" text
        let message = J.parse text
        match message with
        | JsonValue.Object fields when fields |> List.exists (fun (name, value) -> name = "method" && value = J.text "clef/proofsChanged") ->
            proofChanges <- proofChanges + 1
        | JsonValue.Object fields when fields |> List.exists (fun (name, value) -> name = "method" && value = J.text "textDocument/publishDiagnostics") ->
            publications.Add message
        | _ -> ()
        message
    let optional name = function
        | JsonValue.Object fields -> fields |> List.rev |> List.tryPick (fun (key, value) -> if key = name then Some value else None)
        | _ -> None
    let property = J.field
    // Deliberately start beyond double's integer precision on the real wire.
    let mutable requestId = 9007199254740992L
    let request methodName parameters =
        requestId <- requestId + 1L
        send (J.object ["jsonrpc", J.text "2.0"; "id", J.int64 requestId; "method", J.text methodName
                        match parameters with Some value -> "params", value | None -> ()])
        use timeout = new CancellationTokenSource(TimeSpan.FromSeconds 30.0)
        let mutable reply = None
        while reply.IsNone do
            let message = receive timeout.Token
            if optional "id" message = Some (J.int64 requestId) then reply <- Some message
        reply.Value
    let result reply =
        match optional "error" reply with
        | Some error -> failwithf "LSP request failed: %s" (J.serialize error)
        | None -> property "result" reply
    let notify methodName parameters =
        send (J.object ["jsonrpc", J.text "2.0"; "method", J.text methodName
                        match parameters with Some value -> "params", value | None -> ()])
    let check condition message = if not condition then failwith message
    let diagnostics version =
        use timeout = new CancellationTokenSource(TimeSpan.FromSeconds 30.0)
        let mutable found = None
        while found.IsNone do
            let message = receive timeout.Token
            if optional "method" message = Some (J.text "textDocument/publishDiagnostics") then
                let payload = property "params" message
                if (property "uri" payload |> J.asText) = uri && optional "version" payload = Some (J.integer version) then
                    found <- Some (property "diagnostics" payload |> J.asArray |> List.toArray)
        found.Value
    let document version = J.object ["uri", J.text uri; "version", J.integer version]
    let position line character =
        Some (J.object ["textDocument", J.object ["uri", J.text uri]
                        "position", J.object ["line", J.integer line; "character", J.integer character]])
    let proofs version = request "clef/proofs" (Some (J.object ["textDocument", document version]))
    let settledProofs version =
        use timeout = new CancellationTokenSource(TimeSpan.FromSeconds 30.)
        let mutable finished = None
        while finished.IsNone do
            let before = proofChanges
            let response = proofs version |> result
            let rows = property "obligations" response |> J.asArray
            let waiting = rows |> List.exists (fun row ->
                property "queryHash" row <> JsonValue.Null &&
                (property "status" row |> property "state" |> J.asText) = "not-dispatched")
            if not waiting then finished <- Some response
            elif before = proofChanges then
                while before = proofChanges do receive timeout.Token |> ignore
        finished.Value
    let change version source =
        notify "textDocument/didChange" (Some (J.object ["textDocument", document version;
                                                       "contentChanges", J.list id [J.object ["text", J.text source]]]))
    let hasErrors items = items |> Array.exists (fun item -> (property "severity" item |> J.asInt32) = 1)
    try
        request "initialize" (Some (J.object ["rootUri", J.text (Uri(root).AbsoluteUri); "capabilities", J.object []])) |> result |> ignore
        notify "initialized" (Some (J.object []))
        notify "textDocument/didOpen" (Some (J.object ["textDocument", J.object ["uri", J.text uri; "languageId", J.text "clef"; "version", J.integer 1; "text", J.text source]]))
        let initialDiagnostics = diagnostics 1
        check (initialDiagnostics |> hasErrors |> not) "Initial source has effective errors."
        let isPending (items: JsonValue array) = items |> Array.exists (fun diagnostic ->
            (property "severity" diagnostic |> J.asInt32) = 3 &&
            (property "source" diagnostic |> J.asText) = "CCS" &&
            not (String.IsNullOrWhiteSpace(property "code" diagnostic |> J.asText)) &&
            not (String.IsNullOrWhiteSpace(property "message" diagnostic |> J.asText)))
        if not (isPending initialDiagnostics) then
            check (diagnostics 1 |> isPending) "The pending publication lost its proof diagnostic and blocker."
        let lines = source.Split('\n')
        let captureColumn = lines[6].IndexOf("offset", StringComparison.Ordinal)
        let hover () = request "textDocument/hover" (position 6 captureColumn) |> result
        let firstHover = hover ()
        check ((property "contents" firstHover |> property "value" |> J.asText).StartsWith("offset: int<m>", StringComparison.Ordinal)) "Capture hover lost source name/type."
        let definition = request "textDocument/definition" (position 6 captureColumn) |> result
        check ((property "uri" definition |> J.asText) = uri) "Capture navigates outside its source."
        let start = property "range" definition |> property "start"
        check ((property "line" start |> J.asInt32) = 5 && (property "character" start |> J.asInt32) = lines[5].IndexOf("offset", StringComparison.Ordinal)) "Capture navigates to an internal formal instead of the exact declaration."
        let firstProofs = settledProofs 1
        let compilerIdentity = property "compilerIdentity" firstProofs |> J.asText
        check (compilerIdentity.Length = 64) "Missing compiler identity."
        let rows response = property "obligations" response |> J.asArray
        let publishedFor version =
            publications |> Seq.choose (fun message ->
                let payload = property "params" message
                if optional "version" payload = Some(J.integer version) && property "uri" payload = J.text uri then
                    Some(property "diagnostics" payload |> J.asArray)
                else None) |> Seq.toList
        let matchesRow severity row diagnostic =
            property "severity" diagnostic = J.integer severity &&
            property "code" diagnostic = property "id" row &&
            property "message" diagnostic = (property "status" row |> property "detail")
        let pendingRows = rows firstProofs |> List.filter (fun row -> property "status" row |> property "state" |> J.asText = "pending")
        check (pendingRows |> List.exists (fun row -> publishedFor 1 |> List.exists (List.exists (matchesRow 3 row))))
            "Live pending diagnostic did not carry the obligation ID and exact blocker."
        let proved = rows firstProofs |> List.filter (fun row -> (property "status" row |> property "state" |> J.asText) = "proved")
        check (not proved.IsEmpty) "The cache control had no proved receipt."
        File.Delete solver
        printfn "PASS live capture source hover and exact definition on revision 1"
        let broken = source.Replace("shift 3<m>", "shift 3<s>")
        change 2 broken
        let errors = diagnostics 2
        check (errors |> Array.exists (fun error ->
            (property "code" error |> J.asText) = "CCS8040" && (property "severity" error |> J.asInt32) = 1 &&
            (property "range" error |> property "start" |> property "line" |> J.asInt32) = 8)) "Unsaved dimensional edit did not produce its located compiler error."
        let obsolete = proofs 1
        check ((property "error" obsolete |> property "code" |> J.asInt32) = -32801) "Obsolete document version was accepted."
        printfn "PASS unsaved dimensional error and rejection of obsolete revision 1"
        change 3 source
        check (diagnostics 3 |> hasErrors |> not) "Repair did not clear effective errors."
        check (hover () = firstHover) "Repair changed the source capture hover."
        check ((request "textDocument/definition" (position 6 captureColumn) |> result) = definition) "Repair changed the source declaration identity."
        let repaired = settledProofs 3
        check ((property "compilerIdentity" repaired |> J.asText) = compilerIdentity) "Compiler changed during gate."
        check ((property "checkGeneration" repaired |> J.asText) <> (property "checkGeneration" firstProofs |> J.asText)) "Repair reused the obsolete generation."
        let repairedRows = rows repaired |> List.map (fun row -> property "id" row, row) |> Map.ofList
        let reused = proved |> List.filter (fun row ->
            match Map.tryFind (property "id" row) repairedRows with
            | Some current -> property "queryHash" current = property "queryHash" row &&
                              (property "status" current |> property "state" |> J.asText) = "proved"
            | None -> false)
        check (not reused.IsEmpty) "An unchanged proved query was not reused after the solver was removed."
        let oldHashes = rows repaired |> List.map (property "queryHash") |> Set.ofList
        change 4 (source.Replace("shift 3<m>", "shift 4<m>"))
        diagnostics 4 |> ignore
        let changed = settledProofs 4
        check (rows changed |> List.exists (fun row ->
            let hash = property "queryHash" row
            hash <> JsonValue.Null && not (Set.contains hash oldHashes) &&
            (property "status" row |> property "state" |> J.asText) = "unavailable"))
            "A changed query did not consult the now-unavailable solver."
        // Force a solver counterexample for a fresh query, then repair to the
        // previously proved source. This controls the solver outcome, while
        // exercising the actual LSP publication and generation withdrawal.
        File.WriteAllText(solver, "#!/bin/sh\nprintf 'sat\\n'\n")
        File.SetUnixFileMode(solver, UnixFileMode.UserRead ||| UnixFileMode.UserWrite ||| UnixFileMode.UserExecute)
        change 5 (source.Replace("shift 3<m>", "shift 5<m>"))
        diagnostics 5 |> ignore
        let refused = settledProofs 5
        let failures = rows refused |> List.filter (fun row ->
            List.contains (property "status" row |> property "state" |> J.asText) ["refuted"; "vacuous"; "counterexample"])
        check (not failures.IsEmpty) "Controlled solver did not produce a proof refusal."
        use publicationTimeout = new CancellationTokenSource(TimeSpan.FromSeconds 30.)
        while not (failures |> List.exists (fun row -> publishedFor 5 |> List.exists (List.exists (matchesRow 1 row)))) do
            receive publicationTimeout.Token |> ignore
        let failedRow = failures |> List.find (fun row -> publishedFor 5 |> List.exists (List.exists (matchesRow 1 row)))
        change 6 source
        let repairedDiagnostics = diagnostics 6
        check (repairedDiagnostics |> Array.forall (fun diagnostic -> property "code" diagnostic <> property "id" failedRow))
            "The repaired generation retained the previous proof refusal."
        printfn "PASS live pending and controlled proof refusal diagnostics carry obligation IDs and exact reasons; repair withdraws refusal"
        check (File.ReadAllText file = source) "Unsaved edits changed disk source."
        printfn "PASS live repair, fresh generation, stable compiler identity and unchanged disk source"
        request "shutdown" None |> result |> ignore
        notify "exit" None
        child.StandardInput.Close()
        check (child.WaitForExit(5000)) "Lattice did not exit after shutdown."
        check (child.ExitCode = 0) "Lattice exited unsuccessfully."
        File.WriteAllText(Path.Combine(root, "evidence.json"), J.serialize (J.object [
            "CompilerIdentity", J.text compilerIdentity; "Server", J.text server; "Versions", J.list J.integer [1; 2; 3]
            "ExactSourceHoverAndDefinition", J.boolean true; "LocatedError", J.text "CCS8040"; "ObsoleteVersionError", J.integer -32801
            "UnsavedRepair", J.boolean true; "CleanShutdown", J.boolean true; "ExactLargeRequestIds", J.boolean true]))
    finally
        if not child.HasExited then child.Kill(true)
        child.WaitForExit()
        File.WriteAllText(Path.Combine(root, "server.stderr.log"), stderr.GetAwaiter().GetResult())
