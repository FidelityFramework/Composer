#load "PlacementChecks.fsx"

open System.IO
open PhgSaturation
open PlacementChecks

let prelude = """module Probe
let reset (a: Arena) : unit = Arena.reset a
let relay (a: Arena) : unit = reset a
let observe (a: Arena) : int = Arena.remaining a
let second (a: Arena) (b: Arena) : unit = reset b
let apply (f: Arena -> unit) (a: Arena) : unit = f a
let maybe (a: Arena) (n: int) : unit =
    if n > 0 then Arena.reset a
let spend (a: Arena) : unit =
    let _ = Arena.tryAlloc a 1
    ()
let demo (x: int) : int =
    require (x >= 0)
    """

let checkCase name body (diagnostic: string) =
    test name (fun () ->
        let source = prelude + (body: string).Replace(";", "\n    ")
        File.WriteAllText(Path.Combine(work, "Probe.clef"), source)
        let ir = Path.Combine(work, name + ".mlir")
        let rc, stdout, stderr = invoke work ["compile"; "Probe.clef"; "--emit-ir"; "--analysis"; "--no-cache"; "-o"; ir]
        let report = stdout + stderr
        if diagnostic = "" then
            require (rc = 0 && File.Exists ir && report.Contains "sat: 0") report
        else
            require (rc <> 0 && not (File.Exists ir) && report.Contains diagnostic) report)

let stale = "error[CLEF7027]"
let capacity = "[ArenaCapacityUnsettled]"
let setup = "let a = Arena.create 2;let v : View<int> = Arena.alloc a 1;"
let next = ";let u : View<int> = Arena.alloc a 1;u.[0]"

try
    // @spec-test: rule.arena.reset-invalidates-views@0223, rule.saturation.dependencies@0239
    for name, call in [
        "direct", "Arena.reset a"
        "helper", "reset a"
        "transitive", "relay a"
        "alias", "let b = a;reset b"
        "conditional", "maybe a x"
        "callback", "apply reset a"
        "second", "let b = Arena.create 1;second b a"
        "loop", "for i = 1 to x do reset a"
    ] do checkCase name (setup + call + ";v.[0]") stale
    checkCase "observer" (setup + "let _ = observe a;v.[0]") ""
    checkCase "independent" (setup + "let b = Arena.create 1;second a b;v.[0]") ""
    checkCase "noReclaim" (setup + "spend a;v.[0]") ""
    // @spec-test: rule.arena.alloc-capacity-required@0223, rule.arena.floor-sentinel@0223
    checkCase "readOnly" (setup + "let _ = observe a" + next) ""
    checkCase "afterReset" (setup + "relay a" + next.Replace("alloc a 1", "alloc a 2")) ""
    checkCase "possibleReset" (setup + "maybe a x" + next.Replace("alloc a 1", "alloc a 2")) capacity
    checkCase "fallible" (setup + "spend a" + next) capacity
    checkCase "reserved" (setup.Replace("create 2", "createWithFloor 2 1") + "relay a" + next.Replace("alloc a 1", "alloc a 2")) capacity
finally
    Directory.Delete(work, true)
if failures <> 0 then failwithf "%d cursor cases failed" failures
