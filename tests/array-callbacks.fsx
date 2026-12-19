#load "PlacementChecks.fsx"

open System.IO
open System.Text.Json
open PlacementChecks
open PhgSaturation

let source = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../clef/tests/loop_placement/ArrayCallbacks.clef"))
let wide = source.Replace("let expected = 800", "a.[0] <- 400\n    let expected = 1000")

let widths bits program =
    checkProgram program (fun _ fn ->
        for name in ["sumIn"; "comp"; "mapped"; "filtered"; "has"; "limit"; "copied"; "dynamic"] do
            let signature = (fn name).Split('\n').[0]
            require (signature.Contains $"memref<?xi{bits}>)" || signature.Contains $"(%%v0: memref<?xi{bits}>, %%v1: i64)") signature
        require ((fn "totalOf").Contains "(%v0: memref<?xi64>)") "result truncated")

try
    for prefix in [""; "let identity (x: int) : int = x\n"] do
        test $"098 declaration order (prefix length {prefix.Length})" (fun () ->
            check (prefix + "let has (buf: int array) : bool = Array.exists (fun b -> b = 10) buf")
                "let a : int array = Array.create 100 65\n    if has a then 1 else 0"
                (fun _ fn -> require ((fn "has").Contains "(%v0: memref<?xi8>)") "isolated scan stayed wide"))
    test "098 narrow reads" (fun () -> widths 8 source)
    test "098 wide write" (fun () -> widths 64 wide)
    test "099 direct callbacks" (fun () ->
        checkProgram source (fun _ fn ->
            for name in ["has"; "limit"; "copied"; "mapped"; "filtered"] do
                let f = fn name
                require (f.Contains "func.call @clef___lam_" && not (f.Contains "func.call @__clef_apply_")) name
            require ((fn "dynamic").Contains "func.call @__clef_apply_") "lost dynamic dispatch"
            require (not ((fn "has").Contains "memref.alloc")) "captureless allocation"
            require (not ((fn "limit").Contains "memref.alloc(")) "escaping immediate environment"))
    test "099 early exit" (fun () ->
        checkProgram source (fun _ fn ->
            for name in ["has"; "limit"; "dynamic"] do
                let f = fn name
                require (f.Contains "scf.while" && f.Contains "scf.condition" && not (f.Contains "scf.for")) name))
    test "099 named predicate" (fun () ->
        check """let positive (x: int) : bool = x > 0
let any (a: int array) : bool = Array.exists positive a"""
            "let a : int array = Array.create 5 1\n    if any a then 0 else 1"
            (fun _ fn ->
                let f = fn "any"
                require (f.Contains "func.call @clef_positive(" && not (f.Contains "memref.alloc")) f))
    test "099 mutable capture stops at first hit" (fun () ->
        check """let count (a: int array) : int =
    let mutable calls = 0
    let hit = Array.exists (fun x ->
        calls <- calls + 1
        x = 3) a
    if hit then calls else -calls"""
            "let a : int array = [ 2; 3; 3; 4 ]\n    let b : int array = [ 0; 1 ]\n    if count a = 2 && count b = -2 then 0 else 1"
            (fun _ fn -> require (not ((fn "count").Contains "memref.alloc(")) "heap-backed mutable capture"))
    test "098 captured wide store" (fun () ->
        check """let set (a: int array) : bool =
    Array.exists (fun x ->
        if a.Length > 0 then a.[0] <- 400
        x = 200) a""" "let a : int array = Array.create 4 200\n    if set a && a.[0] = 400 then 0 else 1"
            (fun _ fn -> require ((fn "set").Contains "(%v0: memref<?xi64>)") "captured wide write narrowed"))
    test "098 unchecked index rejected" (fun () ->
        let invalid = source.Replace("if i >= 0 && i < a.Length then a.[i] else 0", "a.[i + 1]")
        File.WriteAllText(Path.Combine(work, "Probe.clef"), invalid)
        let rc, stdout, _ = invoke work ["compile"; "Probe.clef"; "--no-cache"; "--emit-ir"; "--diag-format"; "json"; "-o"; "invalid.mlir"]
        use doc = JsonDocument.Parse stdout
        let errors = field "diagnostics" doc.RootElement
        require (rc = 1 && not (File.Exists(Path.Combine(work, "invalid.mlir"))) &&
                 errors.GetArrayLength() = 1 && label "code" errors.[0] = "CCS8481") stdout)
finally
    Directory.Delete(work, true)
if failures > 0 then failwithf "%d failures" failures
