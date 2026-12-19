#load "PlacementChecks.fsx"

open System.IO
open System.Text.Json
open PlacementChecks
open PhgSaturation

let reject name body expected =
    test name (fun () ->
        let file = Path.Combine(work, "Probe.clef")
        File.WriteAllText(file, $"module Probe\n{body}\n")
        let rc, stdout, stderr = invoke work ["compile"; "Probe.clef"; "--check-only"; "--no-cache"; "--analysis"; "--diag-format"; "json"]
        use doc = JsonDocument.Parse stdout
        let ds = (field "diagnostics" doc.RootElement).EnumerateArray() |> Seq.toList
        let sites = ds |> List.map (fun d -> label "code" d, number "line" d, number "col" d)
        require (rc = 1 && List.sort sites = List.sort expected) $"got {sites} exit {rc} {stderr}")

try
    let fixture = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../clef/tests/loop_placement/ModuleScope.clef"))
    test "144 147 148 149 150 valid module" (fun () -> checkProgram fixture (fun _ _ -> ()))
    test "147 quoted names" (fun () ->
        check "let ``of`` (``signature``: int) : int = ``signature`` + 1" "if ``of`` 41 = 42 then 0 else 1" (fun _ _ -> ()))
    test "149 file-qualified import" (fun () ->
        check "module Outer =\n    let value = 42\nopen Probe.Outer" "if value = 42 then 0 else 1" (fun _ _ -> ()))
    reject "144 private is a modifier" "let private secret = 41\nlet answer () : int = private 1" [("CCS0039",3,23)]
    reject "144 private scope" "module A =\n    let private secret = 41\nlet answer () : int = A.secret" [("CLEF6002",4,25)]
    reject "147 both reserved names" "let if = 1\nlet f (match: int) : int = 2" ["CCS0010",2,5; "CCS0010",3,8]
    reject "147 local" "let f () : int =\n    let if = 1\n    0" [("CCS0010",3,9)]
    reject "147 lambda" "let f () : int =\n    let g = fun (match: int) -> 3\n    g 4" [("CCS0010",3,18)]
    reject "147 tuple" "let f () : int =\n    let (x, if) = (1, 2)\n    x" [("CCS0010",3,13)]
    reject "147 contextual position" "let f (private: int) : int = 1" [("CCS0010",2,8)]
    for word in ["try"; "break"; "continue"; "finally"; "tailcall"] do
        reject $"147 reserved {word}" $"let {word} = 42" [("CLEF2005",2,5)]
    for word in ["null"; "struct"; "not struct"; "banana split 42"; "unmanaged"] do
        reject $"148 {word}" $"let f<'T when 'T : {word}> (x: 'T) : 'T = x" [("CCS0010",2,20)]
    reject "149 missing module" "open Nope.Missing" [("CLEF4050",2,6)]
    reject "149 wrong parent" "module A =\n    let x = 1\nopen Nope.A" [("CLEF4050",4,6)]
    reject "149 nested" "module X =\n    open Absent\n    let x = 1" [("CLEF4050",3,10)]
    reject "150 forward value" "let a : int = b + 1\nlet b : int = a + 1" [("CLEF4050",2,15)]
    reject "150 self reference" "let rec x : int = x + 1" [("CLEF4050",2,19)]
finally
    Directory.Delete(work, true)
if failures > 0 then failwithf "%d failures" failures
