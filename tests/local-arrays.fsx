#load "PlacementChecks.fsx"

open System.IO
open System.Text.RegularExpressions
open PlacementChecks
open PhgSaturation

let fixture file = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../clef/tests/loop_placement", file))
let source = fixture "LocalArrays.clef"
let releases (body: string) =
    let allocated = Regex.Matches(body, @"(%v\d+) = memref\.alloc\(")
    let released = Regex.Matches(body, @"memref\.dealloc (%v\d+) ")
    let ids (matches: MatchCollection) = matches |> Seq.map (fun m -> m.Groups.[1].Value) |> Seq.sort |> Seq.toList
    require (ids allocated = ids released) $"owned buffers {ids allocated} released {ids released}"

try
    for name in ["alias"; "chain"; "mutableArray"; "large"] do
        test $"143 {name}" (fun () ->
            checkProgram source (fun _ fn ->
                let f = fn name
                releases f
                if name = "large" then require (f.Contains "memref.alloc(") "expected dynamic size"
                else require (f.Contains "memref.alloca() : memref<4xi64>") "expected four stack slots"))
    test "143 escaping owners" (fun () ->
        checkProgram source (fun _ fn ->
            for name in ["escape"; "escapeMutable"] do
                let f = fn name
                require (f.Contains "memref.alloc(" && not (f.Contains "memref.dealloc") &&
                         not (f.Contains "memref.alloca() : memref<4xi64>")) name))
    test "143 reassigned owner and escaping alias" (fun () ->
        check """let pick (n: int) : int array =
    let mutable t : int array = Array.create 4 (n + 300)
    let u = t
    t <- Array.create 4 (n + 400)
    if n > 5 then u else t"""
            "let a = pick 6\n    let b = pick 1\n    if a.Length > 0 && b.Length > 0 && a.[0] = 306 && b.[0] = 401 then 0 else 1"
            (fun _ fn ->
                let f = fn "pick"
                require (not (f.Contains "memref.alloca() : memref<4xi64>") && not (f.Contains "memref.dealloc")) f))
    for name, size, body, expected in [
        "index", "4", "t.[1]", 301
        "folded", "(2 + 2)", "t.[1]", 301
        "view", "4", "let v = View.ofArray t\n    v.[1]", 301
        "iteration", "4", "let mutable s = 0\n    for e in t do s <- s + e\n    s", 1204
        "pair", "4", "match x, x with | a, b -> a + b", 2
    ] do
        test $"143 {name}" (fun () ->
            let alloc = if name = "pair" then "" else $"let t : int array = Array.create {size} (x + 300)\n    "
            check $"let f (x: int) : int =\n    {alloc}{body}" $"if f 1 = {expected} then 0 else 1" (fun _ fn -> releases (fn "f")))
    test "143 pattern" (fun () ->
        checkWithProofs (fun r ->
            require (r.Obligations = 3 && r.Discharged >= 2 && r.Pending <= 1) $"pattern obligations {r}")
            """module Probe
let f (x: int) : int =
    let t : int array = Array.create 4 (x + 300)
    match t with | [a; b; c; d] -> b | _ -> 0
[<EntryPoint>]
let main (args: string array) : int =
    if f 1 = 301 then 0 else 1""" (fun _ fn -> releases (fn "f")))
    test "143 branch owner" (fun () ->
        check """let f (x: int) : int =
    let t : int array = if x > 0 then Array.create 4 (x + 300) else Array.create 4 (x + 400)
    if t.Length = 4 then t.[1] else 0""" "if f 1 = 301 && f 0 = 400 then 0 else 1" (fun _ fn ->
            let f = fn "f"
            require (Regex.Matches(f, "memref.dealloc").Count = 1 || not (f.Contains "memref.alloc(")) "branch owner leaked"))
    for name in ["mapped"; "filtered"; "copied"] do
        test $"099 {name} buffers" (fun () ->
            checkProgram (fixture "ArrayCallbacks.clef") (fun _ fn -> releases (fn name)))
    test "099 captured array descriptor" (fun () ->
        checkProgram (fixture "ArrayCallbacks.clef") (fun _ fn ->
            let f = fn "copied"
            require (not (f.Contains "@__phg_box_ref(") || f.Contains "@__phg_free_box_ref(") "descriptor retained"))
    test "143 refuted allocation contract" (fun () ->
        let result, _ = compile work (source.Replace("require (n >= 2)", "require (n >= 65537)"))
        require (not result.Accepted && result.Errors |> List.exists (fun (code, _) -> code = "CCS8482" || code = "CCS8483")) $"expected rejection {result}")
finally
    Directory.Delete(work, true)
if failures > 0 then failwithf "%d failures" failures
