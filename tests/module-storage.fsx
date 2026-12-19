#load "PlacementChecks.fsx"

open System.IO
open System.Diagnostics
open PlacementChecks
open PhgSaturation

let reject name body line codes =
    test name (fun () ->
        let result, _ = compile work $"module Probe\n{body}\n"
        require (not result.Accepted && result.Errors |> List.exists (fun (code, at) -> at = line && List.contains code codes)) $"unexpected diagnostics {result}")

let runBoth program =
    checkProgram program (fun _ _ -> ())
    build ["--target"; "jsir"] "probe.mjs" |> ignore
    File.WriteAllText(Path.Combine(work, "check.mjs"), "import {run} from './probe.mjs'; process.exitCode = run(0);")
    let config = ProcessStartInfo("node", "check.mjs", WorkingDirectory = work, UseShellExecute = false)
    use node = Process.Start config
    node.WaitForExit()
    require (node.ExitCode = 0) $"unexpected JS exit {node.ExitCode}"

try
    let fixture = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../clef/tests/loop_placement/ModuleStorage.clef"))
    test "145 initial value" (fun () ->
        runBoth "module Probe\nlet mutable count = 1\n[<EntryPoint>]\nlet main (args: string array) : int = if count = 1 then 0 else 1")
    test "145 shared lazy module storage" (fun () -> runBoth fixture)
    test "145 static program lifetime" (fun () ->
        checkProgram fixture (fun _ fn ->
            for name in ["count"; "starts"; "total"] do
                let ir = fn name
                require (ir.Contains "memref.get_global @__clef_memo_val_" && not (ir.Contains "memref.alloc") && not (ir.Contains "@__phg_box_i64ref")) $"non-static module cell {name}"))
    test "145 static storage on a heap-free target" (fun () ->
        File.WriteAllText(Path.Combine(work, "Probe.clef"), "module Probe\nlet mutable count = 1\n[<EntryPoint>]\nlet main () : int =\n    count <- count + 1\n    count")
        build ["--target"; "mcu"; "--emit-ir"; "--analysis"] "mcu.mlir" |> ignore
        let ir = File.ReadAllText(Path.Combine(work, "mcu.mlir"))
        require (ir.Contains "memref.global \"private\" @__clef_memo_val_" && not (ir.Contains "memref.alloc(")) "MCU counter requires heap storage")
    test "145 first write forces initializer once" (fun () ->
        runBoth """module Probe
let mutable hits = 0
let init () : int =
    hits <- hits + 1
    1
let mutable cell = init ()
[<EntryPoint>]
let main (args: string array) : int =
    cell <- 3
    cell <- 4
    if hits = 1 && cell = 4 then 0 else 1""")
    test "145 immutable snapshot survives call" (fun () ->
        let body = "module Probe\nlet mutable count = 1\nlet tick () : unit = count <- count + 1\nlet good () : int =\n    let before = count\n    let saved = before\n    tick ()\n    prove (before = saved)\n    count"
        let result, _ = compile work body
        require (result.Accepted && result.Contracts = 1 && result.Proved = 1) $"unproved snapshot {result}")
    test "145 captured module variable" (fun () ->
        runBoth """module Probe
let mutable name : string = "before"
let set (x: string) : unit = name <- x
[<EntryPoint>]
let main (args: string array) : int =
    let f = fun (x: string) -> set x
    f "after"
    if name = "after" then 0 else 1""")
    reject "145 mutable function" "let mutable f (x: int) : int = x + 1" 2 ["CCS0010"]
    reject "145 incompatible store" "let mutable count = 1\nlet set () : unit = count <- true" 3 ["CLEF3049"]
    reject "145 immutable store" "let count = 1\nlet set () : unit = count <- 2" 3 ["CLEF4029"]
    reject "145 private store" "module A =\n    let private mutable count = 1\nlet set () : unit = A.count <- 2" 4 ["CLEF6002"]
    reject "145 stale read across call" "let mutable count = 1\nlet tick () : unit = count <- count + 1\nlet bad () : int =\n    let before = count\n    tick ()\n    prove (before = count)\n    count" 7 ["CCS8482"; "CCS8483"]
finally
    Directory.Delete(work, true)
if failures > 0 then failwithf "%d failures" failures
