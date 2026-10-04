module LiveCaptureChecks

// Bounded compiled stdio client for the actual Lattice server.
open System
open System.IO
open System.Diagnostics
open System.Text
open System.Threading
open Fidelity.Data.JSON
module J = Core.JsonEncoding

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
    File.WriteAllText(project, "[package]\nname = \"live-capture-check\"\n[compilation]\ntarget = \"library\"\n[build]\nsources = [\"Capture.clef\"]\noutput_kind = \"library\"\n")
    let uri = Uri(file).AbsoluteUri
    let options = ProcessStartInfo("dotnet", UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true)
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
        J.parse text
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
    let change version source =
        notify "textDocument/didChange" (Some (J.object ["textDocument", document version;
                                                       "contentChanges", J.list id [J.object ["text", J.text source]]]))
    let hasErrors items = items |> Array.exists (fun item -> (property "severity" item |> J.asInt32) = 1)
    try
        request "initialize" (Some (J.object ["rootUri", J.text (Uri(root).AbsoluteUri); "capabilities", J.object []])) |> result |> ignore
        notify "initialized" (Some (J.object []))
        notify "textDocument/didOpen" (Some (J.object ["textDocument", J.object ["uri", J.text uri; "languageId", J.text "clef"; "version", J.integer 1; "text", J.text source]]))
        check (diagnostics 1 |> hasErrors |> not) "Initial source has effective errors."
        let lines = source.Split('\n')
        let captureColumn = lines[6].IndexOf("offset", StringComparison.Ordinal)
        let hover () = request "textDocument/hover" (position 6 captureColumn) |> result
        let firstHover = hover ()
        check ((property "contents" firstHover |> property "value" |> J.asText).StartsWith("offset: int<m>", StringComparison.Ordinal)) "Capture hover lost source name/type."
        let definition = request "textDocument/definition" (position 6 captureColumn) |> result
        check ((property "uri" definition |> J.asText) = uri) "Capture navigates outside its source."
        let start = property "range" definition |> property "start"
        check ((property "line" start |> J.asInt32) = 5 && (property "character" start |> J.asInt32) = lines[5].IndexOf("offset", StringComparison.Ordinal)) "Capture navigates to an internal formal instead of the exact declaration."
        let firstProofs = proofs 1 |> result
        let compilerIdentity = property "compilerIdentity" firstProofs |> J.asText
        check (compilerIdentity.Length = 64) "Missing compiler identity."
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
        let repaired = proofs 3 |> result
        check ((property "compilerIdentity" repaired |> J.asText) = compilerIdentity) "Compiler changed during gate."
        check ((property "checkGeneration" repaired |> J.asText) <> (property "checkGeneration" firstProofs |> J.asText)) "Repair reused the obsolete generation."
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
