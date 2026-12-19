#load "../../clef-lang-spec/tests/phg-saturation/Gates.fs"

open System
open System.IO
open System.Diagnostics
open System.Text.Json
open System.Text.RegularExpressions
open PhgSaturation

let work = Directory.CreateTempSubdirectory("clef-loops-").FullName
let mutable failures = 0
let test name run =
    try
        run ()
        printfn "PASS %s" name
    with ex ->
        failures <- failures + 1
        eprintfn "FAIL %s %s" name ex.Message

let build args file =
    let rc, stdout, stderr = invoke work (["compile"; "Probe.clef"; "--no-cache"; "-o"; file] @ args)
    require (rc = 0) (stdout + stderr)
    stdout + stderr

let checkWithProofs verify (program: string) inspect =
    let result, _ = compile work program
    require (result.Accepted && result.Violated = 0 && result.Contracts = result.Proved) $"check failed {result}"
    verify result
    let report = build ["--emit-ir"; "--analysis"] "probe.mlir"
    let ir = File.ReadAllText(Path.Combine(work, "probe.mlir"))
    require (not (ir.Contains "unrealized_conversion_cast")) "unresolved MLIR cast"
    let fn name =
        let m = Regex.Match(ir, $@"(?ms)^  func.func @clef_{name}\(.*?^  }}")
        require m.Success $"missing function {name}"
        m.Value
    inspect report fn
    build [] "probe.exe" |> ignore
    use child = Process.Start(ProcessStartInfo(Path.Combine(work, "probe.exe"), UseShellExecute = false))
    child.WaitForExit()
    require (child.ExitCode = 0) $"unexpected native exit {child.ExitCode}"
    let js = program.Replace("[<EntryPoint>]", "").Replace("let main (args: string array)", "let run ()")
    File.WriteAllText(Path.Combine(work, "Probe.clef"), js)
    build ["--target"; "jsir"; "--emit-ir"] "probe.jsir" |> ignore
    require (File.ReadAllText(Path.Combine(work, "probe.jsir")).Contains "jsir.program") "missing JSIR"

let checkProgram (program: string) inspect =
    checkWithProofs (fun result -> if not (program.Contains "Array.exists") then accepted 0 0 result) program inspect

let check body main inspect =
    checkProgram $"module Probe\n{body}\n[<EntryPoint>]\nlet main (args: string array) : int =\n    {main}\n" inspect
