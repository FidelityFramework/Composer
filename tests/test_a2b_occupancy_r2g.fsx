open System
open System.Diagnostics
open System.IO
open System.Text.Json
open System.Text.RegularExpressions

let compiler = fsi.CommandLineArgs |> Array.tryItem 1 |> Option.defaultValue "clef"
let work = Directory.CreateTempSubdirectory("a2b-")
let run file args =
    let info = ProcessStartInfo(file, UseShellExecute=false, RedirectStandardOutput=true, RedirectStandardError=true)
    for arg in args do info.ArgumentList.Add arg
    use child = Process.Start info
    let stdout = child.StandardOutput.ReadToEndAsync()
    let stderr = child.StandardError.ReadToEndAsync()
    child.WaitForExit()
    child.ExitCode, stdout.Result + "\n" + stderr.Result

let prop (name:string) (item:JsonElement) = item.GetProperty name
let number name item = (prop name item).GetInt32()
let check id suffix =
    let label = sprintf "O%02d%s" id suffix
    let path = Path.Combine(__SOURCE_DIRECTORY__, "a2b_occupancy", label + ".clef")
    let native = List.contains id [7;8;9;10;17;20;26]
    let common = ["compile"; path; "--no-cache"; "--jobs"; "1"; "--cache-dir";work.FullName]
    let rc, output = run compiler (common @ ["--check-only";"--analysis";"--shadow-kernel";"--verify-form";"--verify-freeze";"--diag-format";"json"])
    let lines = output.Split('\n') |> Array.filter (fun s -> s.StartsWith "{")
    if lines.Length <> 1 then failwithf "exit %d, missing analysis JSON\n%s" rc output
    use doc = JsonDocument.Parse lines.[0]
    let root = doc.RootElement
    let summary = prop "summary" root
    let codes = [for d in (prop "diagnostics" root).EnumerateArray() do (prop "code" d).GetString()]
    let require test message = if not test then failwith message
    require (number "satCount" (prop "proofTables" summary) = 0) "saturation"
    match id with
    | 11 | 12 | 13 | 14 | 15 | 16 | 18 | 19 | 27 | 28 | 29 | 34 | 41 | 42 | 43 | 44 | 47 | 49 | 50 | 54 | 56 | 58 | 60 | 61 ->
        let code, category =
            match id with
            | 34 -> "CCS8482", "PreconditionRefuted"
            | 27 -> "CCS8482", "ContractRefuted"
            | 28 | 29 | 41 | 42 | 43 | 44 | 47 | 49 | 50 | 54 | 56 | 58 | 60 | 61 -> "CCS8483", "ContractUnsettled"
            | 14 | 18 -> "CCS8489", "TypeInvariantInvalidTarget"
            | 13 | 16 | 19 -> "CCS8483", "ArrayBoundsUnsettled"
            | 12 -> "CCS8350", "ArrayIndexBounds"
            | _ -> "CCS8482", "TypeInvariantRefuted"
        let categories = [for d in (prop "diagnostics" root).EnumerateArray() do (prop "category" d).GetString()]
        require (rc = 1 && codes = [code] && categories = [category])
            (sprintf "expected %s %s, exit %d diagnostics %A %A" code category rc codes categories)
        code
    | _ ->
        require (rc = 0 && (prop "ok" root).GetBoolean()) (sprintf "exit %d diagnostics %A" rc codes)
        for pattern in [@"shadow-kernel: OK .*diffs=0\b"; @"uncoveredObs=0 uncoveredCts=0 uncoveredDecls=0 rejectedCerts=0 emittedDiffs=0\b"; @"form-kernel: .*impure=0 cycles=0 vac=0 diffs=0\b"; @"freeze-barrier: stage=verification OK"] do
            require (Regex.IsMatch(output, pattern)) ("missing " + pattern)
        let ct = prop "contracts" summary
        require (number "proved" ct = number "total" ct) "unproved contract"
        let telemetry = root |> prop "saturation" |> prop "kernelTelemetry"
        let total = number "ArrBounds" (prop "obligationsByKind" telemetry)
        let pending = number "ArrBounds" (prop "pendingByKind" telemetry)
        if native then
            let exe = Path.Combine(work.FullName, label + (if OperatingSystem.IsWindows() then ".exe" else ""))
            let build, log = run compiler (common @ ["-o";exe])
            require (build = 0) log
            let result, _ = run exe []
            require (result = 0) (sprintf "native exit %d" result)
            "native"
        else
            let wanted = if id <= 3 && suffix = "" then 24 elif id <= 4 then 12 elif id = 5 || id = 32 then 2 elif id >= 41 && id <> 59 then 4 else 3
            require (total = wanted && pending = 0) (sprintf "ArrBounds total=%d pending=%d" total pending)
            sprintf "%d/%d" total total

let fixture path = Path.Combine(__SOURCE_DIRECTORY__, path)
let build name path args =
    let exe = Path.Combine(work.FullName, name + (if OperatingSystem.IsWindows() then ".exe" else ""))
    let rc, log = run compiler ["compile"; fixture path; "--jobs"; "1"; "--no-cache"; "-o"; exe]
    if rc <> 0 then failwith log
    let result, output = run exe args
    if result <> 0 then failwithf "%s exit %d %s" name result output
    output.Split([|'\n';'\r'|], StringSplitOptions.RemoveEmptyEntries) |> Set.ofArray

let live = lazy (build "owners" "a2b_occupancy/LiveOwners.fidproj" [])
let suffix = lazy (
    build "suffix" "a2b_occupancy/Suffix.fidproj"
        [fixture "a2b_occupancy/RevisionA.fidproj"; fixture "a2b_occupancy/RevisionB.fidproj"])
let replay = lazy (build "replay" "semantic_distillation/Replay.fidproj" [])
let edits sources =
    let info = ProcessStartInfo(compiler, "lsp", UseShellExecute=false, RedirectStandardInput=true, RedirectStandardOutput=true)
    use child = Process.Start info
    let send message =
        let bytes = JsonSerializer.SerializeToUtf8Bytes(message, JsonSerializerOptions(Encoder=Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping))
        let head = Text.Encoding.ASCII.GetBytes(sprintf "Content-Length: %d\r\n\r\n" bytes.Length)
        child.StandardInput.BaseStream.Write head
        child.StandardInput.BaseStream.Write bytes
        child.StandardInput.BaseStream.Flush()
    let input = child.StandardOutput.BaseStream
    use limit = new Threading.CancellationTokenSource(TimeSpan.FromMinutes 2.)
    use timer = limit.Token.Register(fun () -> if not child.HasExited then child.Kill(true))
    let rec receive pick =
        let mutable header = ""
        while not (header.EndsWith "\r\n\r\n") do
            let b = input.ReadByte()
            if b < 0 then failwith "LSP closed before diagnostics"
            header <- header + string (char b)
        let body = Array.zeroCreate<byte> (int (Regex.Match(header, @"(?i)Content-Length:\s*(\d+)").Groups.[1].Value))
        input.ReadExactly body
        use doc = JsonDocument.Parse(ReadOnlyMemory body)
        match pick doc.RootElement with
        | Some result -> result
        | None -> receive pick
    let uri = Uri(Path.Combine(work.FullName, "revision.clef")).AbsoluteUri
    try
        send {| jsonrpc="2.0"; id=1; method="initialize"; ``params``={| capabilities={||} |} |}
        receive (fun msg -> if fst (msg.TryGetProperty "id") then Some () else None)
        send {| jsonrpc="2.0"; method="initialized"; ``params``={||} |}
        sources |> List.mapi (fun i (text:string) ->
            let version = i + 1
            if i = 0 then
                send {| jsonrpc="2.0"; method="textDocument/didOpen"; ``params``={| textDocument={|uri=uri; languageId="clef"; version=version; text=text|} |} |}
            else
                send {| jsonrpc="2.0"; method="textDocument/didChange"; ``params``={| textDocument={|uri=uri; version=version|}; contentChanges=[|{|text=text|}|] |} |}
            receive (fun msg ->
                match msg.TryGetProperty "method" with
                | true, m when m.GetString() = "textDocument/publishDiagnostics" && (msg |> prop "params" |> prop "uri").GetString() = uri ->
                    Some [for item in (msg |> prop "params" |> prop "diagnostics").EnumerateArray() -> item.GetRawText()]
                | _ -> None))
    finally
        if not child.HasExited then child.Kill(true)
        child.WaitForExit()

let revisions = lazy (
    let a = "module Revision\ntype Pair = { A: int; B: int }\nlet add (p: Pair) : int = p.A + p.B\n[<EntryPoint>]\nlet main (_a: string array) : int = add { A = 1; B = 2 }\n"
    let b = "module Revision\nlet f (x: int) : int =\n    require (x > 0 && x < 100)\n    ensure fun r -> r > 100\n    x + 1\n"
    let broken = a + "let abandoned (x: int) : int =\n    let v = x + 3\n    v +\n"
    let fresh = [a;b;broken] |> List.map (fun s -> edits [s] |> List.exactlyOne)
    let series = edits [a;b;a;broken;a]
    if not fresh.[0].IsEmpty || fresh.[1].IsEmpty || fresh.[2].IsEmpty then failwithf "LSP controls %A" fresh
    series, fresh)

let cache () =
    let args = ["compile";fixture "a2b_occupancy/O38.clef";"--check-only";"--analysis";"--timings";"--cache-dir";work.FullName]
    let standing () =
        let rc, log = run compiler args
        let result = Regex.Match(log, @"obligations: [^|]+[|] contracts: \d+/\d+ proved")
        if rc <> 0 || not result.Success || not (log.Contains "sat: 0") then failwith log
        result.Value, log
    let cold, first = standing ()
    // Retain function proofs but force the checker through replay.
    for path in Directory.GetFiles(work.FullName, "*.cac") do File.Delete path
    let warm, next = standing ()
    if cold <> warm || not (first.Contains "hits=0 ") || not (Regex.IsMatch(next, @"hits=[1-9]\d*\s+misses=")) then failwith (first + next)
    let rc, shards = run "dotnet" ["fsi";"--nologo";"--exec";fixture "check_semantic_distillation_shards.fsx";"--";compiler]
    if rc <> 0 || not (shards.Contains "PASS shard projections 13/13") then failwith shards
    "cache + shards"

let test id =
    match id with
    | 36 | 37 ->
        let series, fresh = revisions.Value
        let start, mid = if id = 36 then 0, 1 else 2, 2
        if series.[start..start+2] <> [fresh.[0];fresh.[mid];fresh.[0]] then failwithf "revision mismatch %A" series
        if not (suffix.Value.Contains(sprintf "O%d" id)) then failwith "missing native suffix check"
        "LSP + native suffix"
    | 38 -> cache ()
    | 39 | 40 ->
        if not (replay.Value.Contains "PASS Replay 44/44") then failwith "certificate replay incomplete"
        "replay"
    | 21 | 22 | 23 | 24 | 25 | 30 | 31 | 32 | 33 | 34 | 35 | 51 | 52 | 53 | 55 ->
        let results = live.Value
        if not (results.Contains(sprintf "O%d" id)) then failwith "native assertion"
        if id = 32 || id = 34 then "native + " + check id "" else "native"
    | _ ->
        let result = check id ""
        if id = 3 then result + " isolated " + check id "_isolated" else result

let mutable passed = 0
try
    for id in 1..61 do
        try
            printfn "PASS O%02d %s" id (test id)
            passed <- passed + 1
        with ex -> printfn "FAIL O%02d %s" id ex.Message
finally
    work.Delete(true)
printfn "A2b occupancy %d/61" passed
if passed <> 61 then exit 1
