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

let checkProgram (program: string) inspect =
    let result, _ = compile work program
    require (result.Accepted && result.Violated = 0 && result.Contracts = result.Proved) $"check failed {result}"
    if not (program.Contains "Array.exists") then accepted 0 0 result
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

let check body main inspect =
    checkProgram $"module Probe\n{body}\n[<EntryPoint>]\nlet main (args: string array) : int =\n    {main}\n" inspect

/// @spec-test: rule.pattern.variable.binds@0061, rule.placement.general-four-point-lattice@0225
let unionReturn boxed direct =
    let payload, ctor, pat =
        if boxed then "int * int * int", "A (n, n, n)", "A (k, _, _)"
        else "int", "A n", "A k"
    let expr = if direct then $"match {ctor}" else $"let d = {ctor}\n    match d"
    let body = $"""type D =
    | A of {payload}
    | B
let viaMatch (n: int) : D =
    {expr} with
    | B -> B
    | o -> o
let direct (n: int) : D = {ctor}
let read (d: D) : int =
    match d with
    | {pat} -> k
    | B -> -1
let local (n: int) : int =
    let d = {ctor}
    match d with
    | {pat} -> k
    | B -> -1
let rec sum (n: int) : int =
    let a : int array = Array.create 8 n
    if n = 0 then a.[0] else a.[n &&& 7] + sum (n - 1)"""
    check body "let x = viaMatch 7\n    let y = direct 9\n    let c = sum 20\n    if read x = 7 && read y = 9 && c = 210 && local 5 = 5 then 0 else 1" (fun _ fn ->
        if boxed then
            let slot = "memref.alloca() : memref<4xi64>"
            require (not ((fn "viaMatch").Contains slot)) "escaping payload uses a stack slot"
            require ((fn "local").Contains slot) "destructured local lost stack placement"
        else require ((fn "viaMatch").Contains "func.return" && (fn "viaMatch").Contains "vector<2xi64>") "expected by-value return")

/// @spec-test: rule.memory.deterministic-region-lifecycle@0222, rule.while.is-conditional@0041, rule.for.range.demand@0041
let loop name pre (head: string) expr expected =
    let body = $"""{pre}
let f (n: int) : int =
    let mutable s = 0
    {head}
        s <- s + ({expr})
    s"""
    let body =
        if head.StartsWith "for" then body
        else body.Replace("\n    s", "\n        i <- i + 1\n    s")
    test name (fun () ->
        check body $"if f 10000000 = {expected} then 0 else 1" (fun _ fn ->
            let f = fn "f"
            let region = f.Substring(f.IndexOf("scf.", StringComparison.Ordinal))
            let slot = region.IndexOf("memref.alloca()", StringComparison.Ordinal)
            let scope = region.IndexOf("memref.alloca_scope ", StringComparison.Ordinal)
            require (slot < 0 || (scope >= 0 && scope < slot)) "unscoped loop allocation"))

/// @spec-test: rule.saturation.projection@0239, rule.for.range.demand@0041
let viewWrites () =
    check """let fill (v: View<int>) (n: int) (k: int) : unit =
    let mutable i = 0
    while i < n do
        v.[k] <- v.[k] + i
        i <- i + 1
    for j in 0 .. n - 1 do
        v.[k] <- v.[k] + j""" "let a : int array = Array.zeroCreate 8\n    fill (View.ofArray a) 5 3\n    if a.[3] = 20 then 0 else 1" (fun report fn ->
        require (not ((fn "fill").Contains "vector.")) "unexpected vector operations"
        require (report.Contains "loops: 0 simd4, 2 scalar") report)

/// @spec-test: rule.saturation.projection@0239, rule.while.is-conditional@0041
let scan decl rhs vector =
    check $"""{decl}
let scan (buf: int array) (n: int) : int =
    require (0 <= n && n <= buf.Length)
    let mutable p = 0
    while p < n && buf.[p] <> {rhs} do p <- p + 1
    p""" "let a : int array = Array.create 83 65\n    a.[73] <- 10\n    if scan a 83 = 73 && scan a 17 = 17 && scan a 0 = 0 then 0 else 1" (fun report fn ->
        let ir = fn "scan"
        require (ir.Contains "vector.load" = vector) report
        require (report.Contains (if vector then "loops: 1 simd4, 0 scalar" else "loops: 0 simd4, 1 scalar")) report
        if vector then require (not (ir.Contains "arith.constant -1 : i64")) "invalid scan operand")

let unboundedScan () =
    let program = """module Probe
let nl = 10
let scan (buf: int array) (n: int) : int =
    let mutable p = 0
    while p < n && buf.[p] <> nl do p <- p + 1
    p
[<EntryPoint>]
let main (args: string array) : int =
    scan (Array.create 8 65) 8"""
    File.WriteAllText(Path.Combine(work, "Probe.clef"), program)
    let rc, stdout, stderr = invoke work ["compile"; "Probe.clef"; "--no-cache"; "--emit-ir"; "--diag-format"; "json"; "-o"; "invalid.mlir"]
    require (rc = 1 && not (File.Exists(Path.Combine(work, "invalid.mlir")))) (stdout + stderr)
    use doc = JsonDocument.Parse stdout
    let errors = field "diagnostics" doc.RootElement
    require (errors.GetArrayLength() = 1 && label "code" errors.[0] = "CCS8483" &&
             label "category" errors.[0] = "ArrayBoundsUnsettled" && number "line" errors.[0] = 5) stdout

try
    let tailSource = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../clef/tests/loop_placement/SelfTail.clef"))
    test "130 refuted postcondition" (fun () ->
        let invalid = tailSource.Replace("ensure fun r -> r = 0", "ensure fun r -> r > 0")
        let line = invalid.Split('\n') |> Array.findIndex (fun s -> s.Contains "ensure fun r -> r > 0")
        let result, _ = compile work invalid
        require (result.Refuted = 1 && result.Errors = [("CCS8482", line + 1)]) $"incorrect rejection {result}")
    test "130 self-tail calls" (fun () ->
        checkProgram tailSource (fun _ fn ->
            for name in ["sumTo"; "swap"; "alternate"; "withProof"; "countdown"; "mixed"] do
                let body = fn name
                require (not (body.Contains $"func.call @clef_{name}(")) $"recursive call remains in {name}"
                require (body.Contains "cf.br ^tail" || body.Contains "scf.while") $"missing back edge in {name}"
            require ((fn "nonTail").Contains "func.call @clef_nonTail(") "non-tail call lost its continuation"))
    test "combined placement and scan" (fun () ->
        let path = Path.Combine(__SOURCE_DIRECTORY__, "../../clef/tests/loop_placement/LoopPlacement.clef")
        checkProgram (File.ReadAllText path) (fun report fn ->
            require (report.Contains "loops: 1 simd4, 1 scalar") report
            require ((fn "scan").Contains "vector.load" && (fn "count").Contains "memref.alloca_scope") "missing lowering"
            require (not ((fn "relay").Contains "memref.alloca() : memref<4xi64>")) "escaping packet"))
    test "124 by value" (fun () -> unionReturn false false)
    test "124 boxed let" (fun () -> unionReturn true false)
    test "124 boxed expression" (fun () -> unionReturn true true)
    let head = "let mutable i = 0\n    while i < n do"
    let apply = "let inc (x: int) : int = x + 1\nlet apply (f: int -> int) (x: int) : int = f x"
    let guarded = "match i with | 0 -> 1 | k when k % 2 = 0 -> 1 | _ -> 2"
    loop "129 if control" "" head "if i % 2 = 0 then 1 else 2" "15000000"
    loop "129 bool" "" head "match i % 2 = 0 with | true -> 1 | false -> 2" "15000000"
    let deep = String.replicate 40 "0 + (" + guarded + String.replicate 40 ")"
    loop "129 nested expression" "" head deep "15000000"
    loop "129 guarded while" "" head guarded "15000000"
    loop "129 guarded for" "" "for i in 0 .. n - 1 do" guarded "15000000"
    loop "129 condition" "" "let mutable i = 0\n    while (match i < n with | true -> true | false -> false) do" "1" "10000000"
    loop "129 option" "" head "match Some i with | Some 0 -> 1 | Some k -> k | None -> 0" "49999995000001"
    loop "129 named" apply head "apply inc i" "50000005000000"
    loop "129 capture" apply head "apply (fun x -> x + i) i" "99999990000000"
    loop "129 exists" "" ("let a : int array = Array.create 1 4\n    " + head) "if Array.exists (fun x -> x = i) a then 1 else 0" "1"
    test "096 view writes" viewWrites
    test "096 nested SIMD" (fun () ->
        check """let nested (a: int array) : int =
    require (a.Length >= 4)
    let mutable s = 0
    for i in 0 .. 1 do
        for j in 0 .. 1 do
            s <- s + Simd.matchEq4 a 0 j
    s""" "let a : int array = Array.create 4 1\n    if nested a = 30 then 0 else 1" (fun report fn ->
            require ((fn "nested").Contains "vector<") "missing SIMD operation"
            require (report.Contains "loops: 1 simd4, 1 scalar") report))
    test "142 literal" (fun () -> scan "" "10" true)
    test "142 module" (fun () -> scan "let nl = 10" "nl" true)
    test "142 literal binding" (fun () -> scan "let literal nl = 10" "nl" true)
    test "142 computed value" (fun () -> scan "let nl = 5 + 5" "nl" false)
    test "142 unbounded rejection" unboundedScan
finally
    Directory.Delete(work, true)
if failures > 0 then failwithf "%d failures" failures
