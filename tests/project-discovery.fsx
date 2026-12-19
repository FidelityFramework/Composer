#load "PlacementChecks.fsx"

open System
open System.Diagnostics
open System.IO
open System.Text
open System.Text.Json
open System.Text.RegularExpressions
open System.Threading
open PlacementChecks
open PhgSaturation

let path rel = Path.Combine(work,rel)
let write file (s:string) =
    let target = path file
    Directory.CreateDirectory(Path.GetDirectoryName target) |> ignore
    File.WriteAllText(target,s)
let project dir name kind deps =
    write $"{dir}/{name}.fidproj" $"[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n[platform]\nword_size = 64\n[build]\noutput_kind = \"{kind}\"\nsources = [\"{name}.clef\"]\n{deps}"
let app dependency =
    project "App" "App" "executable" $"[dependencies]\nLib = {{ path = \"{dependency}\" }}\n"
let source = "module App\nopen Lib\n[<EntryPoint>]\nlet main (args: string array) : int = two ()\n"
let lsp () =
    let psi = ProcessStartInfo("clef","lsp",WorkingDirectory=work, UseShellExecute=false, RedirectStandardInput=true,RedirectStandardOutput=true,RedirectStandardError=true)
    use child = Process.Start psi
    let errors = child.StandardError.ReadToEndAsync()
    use timeout = new CancellationTokenSource(TimeSpan.FromSeconds 25.)
    let send (msg:string) =
        let bytes = Encoding.UTF8.GetBytes msg
        let stream = child.StandardInput.BaseStream
        stream.Write(Encoding.ASCII.GetBytes $"Content-Length: {bytes.Length}\r\n\r\n")
        stream.Write bytes
        stream.Flush()
    let receive () =
        let stream = child.StandardOutput.BaseStream
        let one = Array.zeroCreate<byte> 1
        let mutable header = ""
        while not (header.EndsWith "\r\n\r\n") do
            stream.ReadExactlyAsync(one.AsMemory(),timeout.Token).AsTask().GetAwaiter().GetResult()
            header <- header + string (char one.[0])
        let payload = Array.zeroCreate<byte> (int (Regex.Match(header,@"Content-Length: (\d+)").Groups.[1].Value))
        stream.ReadExactlyAsync(payload.AsMemory(),timeout.Token).AsTask().GetAwaiter().GetResult()
        Encoding.UTF8.GetString payload
    let uri p = JsonSerializer.Serialize(Uri(path p).AbsoluteUri)
    let options = JsonSerializerOptions(Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping)
    let root, file, body = uri "", uri "App/App.clef", JsonSerializer.Serialize(source, options)
    try
        send $$"""{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"processId":null,"rootUri":{{root}},"capabilities":{} } }"""
        send """{"jsonrpc":"2.0","method":"initialized","params":{}}"""
        send """{"jsonrpc":"2.0","id":2,"method":"clef/workspaceStatus","params":{}}"""
        send $$"""{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":{{file}},"languageId":"clef","version":1,"text":{{body}} } } }"""
        let mutable status, diagnostics, messages = "", "", ""
        while status = "" || diagnostics = "" do
            let msg = receive ()
            if msg.Contains "window/logMessage" then messages <- messages + msg
            if msg.Contains "\"id\":2" then status <- msg
            if msg.Contains "textDocument/publishDiagnostics" && msg.Contains "App.clef" then diagnostics <- msg
        send """{"jsonrpc":"2.0","id":3,"method":"shutdown","params":null}"""
        send """{"jsonrpc":"2.0","method":"exit","params":null}"""
        child.StandardInput.Close()
        if not (child.WaitForExit 10000) then failwith "lsp shutdown timed out"
        status, diagnostics, messages + errors.Result
    finally
        if not child.HasExited then child.Kill(true)
let check () = invoke work ["check"; "App/App.fidproj"; "--no-cache"]
try
    project "Lib" "Lib" "library" ""
    write "Lib/Lib.clef" "module Lib\nlet two () : int = 2\n"
    write "App/App.clef" source
    for skip in ["node_modules";".git";".clef";"obj";"bin"] do
        project skip "Ignored.Tests" "executable" ""
    for dependency in ["../Lib/Lib.fidproj";"../Lib"] do
        app dependency
        test ("109 CLI " + dependency) (fun () ->
            let rc, stdout, stderr = check ()
            require (rc = 0 && (stdout+stderr).Contains "check: OK") (stdout+stderr))
        let result = lazy (lsp ())
        test ("108 workspace " + dependency) (fun () ->
            let status, _, err = result.Value
            let projects = Regex.Matches(status,"\"fidprojPath\":").Count
            require (projects = 2 && status.Contains "Lib.fidproj" && status.Contains "App.fidproj") (status+err))
        test ("109 editor " + dependency) (fun () ->
            let _, diagnostics, err = result.Value
            require (diagnostics.Contains "\"diagnostics\":[]") (diagnostics+err))
    app "../Missing"
    test "109 missing dependency CLI" (fun () ->
        let rc, stdout, stderr = check ()
        require (rc <> 0 && (stdout+stderr).Contains "Missing") (stdout+stderr))
    test "109 missing dependency editor" (fun () ->
        let status, diagnostics, err = lsp ()
        require (err.Contains "window/logMessage" && err.Contains "Missing" && err.Contains "App.fidproj") (err+diagnostics))
    let testProj dir name =
        project dir name "executable" ""
        write $"{dir}/{name}.clef" "module Test\n[<EntryPoint>]\nlet main (args: string array) : int = 0\n"
    testProj "tests/Deep.Tests" "Deep.Tests"
    testProj "tests/Space Tests" "Space.Tests"
    testProj "a/b/c/d/e" "Excluded.Tests"
    test "108 nested test discovery" (fun () ->
        let rc, stdout, stderr = invoke work ["test";".";"--no-cache"]
        let output = stdout + stderr
        require (rc = 0 && output.Contains "[PASS] Deep.Tests" && output.Contains "[PASS] Space.Tests" && not (output.Contains "Ignored.Tests" || output.Contains "Excluded.Tests")) output)
finally
    Directory.Delete(work,true)
if failures > 0 then failwithf "%d discovery checks failed" failures
