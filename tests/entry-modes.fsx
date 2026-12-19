#load "PlacementChecks.fsx"

open System
open System.IO
open System.Diagnostics
open System.Text.Json
open PhgSaturation
open PlacementChecks

let write file (text: string) = File.WriteAllText(Path.Combine(work, file), text)
let moduleFile body = write "Probe.clef" $"module Probe\n{body}\n"
let entry = "[<EntryPoint>]\nlet start (args: string array) : int = args.Length"
let project kind files =
    let names = files |> List.map (sprintf "\"%s\"") |> String.concat ", "
    write "Probe.fidproj" $"[package]\nname = \"Probe\"\nversion = \"1.0.0\"\n[build]\noutput_kind = \"{kind}\"\nsources = [{names}]\n"

let verify file args expected =
    let rc, stdout, stderr = invoke work (["compile"; file; "--check-only"; "--diag-format"; "json"; "--analysis"] @ args)
    use doc = JsonDocument.Parse stdout
    let errors =
        [ for d in (field "diagnostics" doc.RootElement).EnumerateArray() do
            if label "severity" d = "error" then yield label "code" d ]
    require (rc = (if List.isEmpty expected then 0 else 1) && errors = expected) $"expected {expected}, got {errors} exit {rc} {stderr}"

let run file args expected =
    let c = ProcessStartInfo(file, WorkingDirectory = work, UseShellExecute = false, RedirectStandardOutput = true)
    for arg in args do c.ArgumentList.Add arg
    use p = Process.Start c
    let text = p.StandardOutput.ReadToEnd().Replace("\r", "")
    p.WaitForExit()
    require (p.ExitCode = 0 && text = expected) $"process {p.ExitCode}, output {text}"

try
    let ordinary = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../clef/tests/loop_placement/EntryModes.clef"))
    for name, body in [
        "duplicate", entry + "\n[<EntryPoint>]\nlet other (args: string array) : int = 0"
        "wrong result", "[<EntryPoint>]\nlet main (args: int) : string = \"x\""
        "nested", "module Inner =\n    [<EntryPoint>]\n    let main (args: string array) : int = 0"
        "hosted unit", "[<EntryPoint>]\nlet main () : int = 0"
        "trailing declaration", entry + "\nlet after = 1" ] do
        test ("156 " + name) (fun () ->
            moduleFile body
            verify "Probe.clef" ["--no-cache"] ["CLEF6010"])
    test "156 valid explicit" (fun () ->
        moduleFile entry
        verify "Probe.clef" ["--no-cache"] [])
    test "156 JSIR conflict" (fun () ->
        moduleFile entry
        verify "Probe.clef" ["--no-cache"; "--target"; "jsir"] ["CLEF6011"])
    test "156 final file" (fun () ->
        moduleFile entry
        write "End.clef" "module EndFile\nlet x = 2\n"
        project "executable" ["Probe.clef"; "End.clef"]
        verify "Probe.fidproj" ["--no-cache"] ["CLEF6010"])
    test "156 library after warm executable" (fun () ->
        moduleFile entry
        project "executable" ["Probe.clef"]
        let warm () = invoke work ["compile"; "Probe.fidproj"; "--check-only"]
        let rc, stdout, stderr = warm ()
        require (rc = 0) (stdout + stderr)
        project "library" ["Probe.clef"]
        let rc, stdout, stderr = warm ()
        require (rc = 1 && (stdout + stderr).Contains "CLEF6011") "cached executable result reused in library mode"
        verify "Probe.fidproj" [] ["CLEF6011"]
        verify "Probe.fidproj" ["--no-cache"] ["CLEF6011"])
    test "156 library has no process wrapper" (fun () ->
        write "Probe.clef" ordinary
        project "library" ["Probe.clef"]
        let rc, stdout, stderr = invoke work ["compile"; "Probe.fidproj"; "--emit-ir"; "--no-cache"; "-o"; "lib.mlir"]
        require (rc = 0) (stdout + stderr)
        let ir = File.ReadAllText(Path.Combine(work, "lib.mlir"))
        require (ir.Contains "func.func @clef_main(" && not (ir.Contains "func.func @main(")) "library entry wrapper")
    test "156 header required before final file" (fun () ->
        write "First.clef" "let n = 1\n"
        moduleFile entry
        project "executable" ["First.clef"; "Probe.clef"]
        verify "Probe.fidproj" ["--no-cache"] ["CLEF6010"])
    test "156 library header required" (fun () ->
        write "Probe.clef" "let n = 1\n"
        project "library" ["Probe.clef"]
        verify "Probe.fidproj" ["--no-cache"] ["CLEF6010"])
    for name, code, output in [
        "anonymous startup", "do Console.writeln \"hi\"", "hi\n"
        "ordinary main", ordinary, "hello\n"
        "no startup", "module Probe\nlet main () : int = 53", "" ] do
        test ("156 " + name) (fun () ->
            write "Probe.clef" (code + "\n")
            build ["--emit-ir"] "startup.mlir" |> ignore
            let ir = File.ReadAllText(Path.Combine(work, "startup.mlir"))
            require (ir.Contains "func.func @main(" && not (ir.Contains "func.call @clef_main(")) "missing or incorrect implicit entry"
            build [] "startup.exe" |> ignore
            run (Path.Combine(work, "startup.exe")) [] output)
    for explicit in [false; true] do
        for demand in [false; true] do
            test $"156 startup explicit={explicit} demand={demand}" (fun () ->
                write "First.clef" "module First\ndo Console.writeln \"first\"\nlet message () : string = \"used\"\n"
                let expr = if demand then "(message ())" else "\"last\""
                let finish = if explicit then "\n[<EntryPoint>]\nlet start (args: string array) : int = 0" else ""
                moduleFile $"do Console.writeln {expr}{finish}"
                project "executable" ["First.clef"; "Probe.clef"]
                let file = Path.Combine(work, "startup.exe")
                let rc, stdout, stderr = invoke work ["compile"; "Probe.fidproj"; "--no-cache"; "-o"; file]
                require (rc = 0) (stdout + stderr)
                run file [] (if demand then "first\nused\n" else "last\n"))
    test "156 JSIR host invokes main" (fun () ->
        write "Probe.clef" ordinary
        build ["--target"; "jsir"] "host.mjs" |> ignore
        let js = File.ReadAllText(Path.Combine(work, "host.mjs"))
        require (not (js.Contains "__clef_run_entry(main)")) "JSIR invoked a process entry"
        write "invoke.mjs" "import {main} from './host.mjs'; const m = await import('./host.mjs'); if(Object.keys(m).some(k=>k.includes('$startup$'))) throw Error('exposed startup'); console.log(main(0));"
        run "node" ["invoke.mjs"] "hello\n53\n")
finally
    Directory.Delete(work, true)
if failures > 0 then failwithf "%d failures" failures
