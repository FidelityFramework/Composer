#load "../../clef-lang-spec/tests/phg-saturation/Gates.fs"

open System
open System.IO
open System.Diagnostics
open PhgSaturation

let work = Directory.CreateTempSubdirectory("clef-proof-flow-").FullName
let mutable failures, count = 0, 0

let test name run =
    count <- count + 1
    try run ()
    with ex ->
        failures <- failures + 1
        eprintfn "FAIL %s %s" name ex.Message

let analyze body = compile work (source body "0") |> fst
let reject codes result =
    require (not result.Accepted && result.Errors |> List.exists (fun (code, _) -> List.contains code codes))
        $"expected {codes}, got {result}"

let build flags output =
    invoke work (["compile"; "Probe.clef"; "--no-cache"; "-o"; output] @ flags)

let native main expected body =
    let res, _ = compile work (source body main)
    require res.Accepted $"unexpected rejection {res}"
    for flags, file in [ ["--emit-ir"], "probe.mlir"; ["--target"; "jsir"; "--emit-ir"], "probe.jsir"
                         ["--target"; "jsir"], "probe.mjs"; [], "probe.exe" ] do
        let rc, _, err = build flags file
        require (rc = 0) err
        let path = Path.Combine(work, file)
        if flags.IsEmpty || file = "probe.mjs" then
            let start = ProcessStartInfo((if flags.IsEmpty then path else "node"), UseShellExecute = false)
            if not flags.IsEmpty then start.ArgumentList.Add path
            use child = Process.Start start
            child.WaitForExit()
            require (child.ExitCode = expected) $"{file} expected {expected}, got {child.ExitCode}"
        else
            let ir = File.ReadAllText path
            require (ir.Length > 0 && not (ir.Contains "unrealized_conversion_cast")) "invalid IR"

/// @spec-test: rule.shortcut.and@0030, rule.shortcut.or@0030, rule.mutable-storage.reads-same-value@0040, rule.premise.only-what-holds@0033, rule.saturation.closure@0239
let shortcuts () =
    let cond = "i = 0 && (i <- 1; true)"
    let body expr = $"let f () : int =\n    ensure fun r -> r = 0\n    let mutable i = 0\n    {expr}"
    for expr in [ $"if {cond} then i else 0"
                  "if i <> 0 || (i <- 1; false) then 0 else i"
                  $"if {cond} && i = 1 then i else 0"
                  "while i <> 0 || (i <- 1; false) do\n        i <- 0\n    i"
                  "if not (i <> 0 || (i <- 1; false)) then i else 0" ] do
        test expr (fun () -> analyze (body expr) |> rejected 3)
    test "reachable assertion" (fun () ->
        analyze $"let f () : int =\n    let mutable i = 0\n    if {cond} && i = 1 then\n        prove (false)\n        1\n    else 0" |> rejected 5)
    test "callee invalidates element" (fun () ->
        analyze "let set (a: int array) : bool =\n    require (a.Length > 0)\n    a.[0] <- 1\n    true\nlet f (a: int array) : int =\n    require (a.Length = 1)\n    ensure fun r -> r = 0\n    if a.[0] = 0 && set a then a.[0] else 0" |> rejected 8)
    for init, guard, expr in [ "0", cond, "a.[i]"; "1", "i = 1 && (i <- 0; true)", "4 / i" ] do
        test expr (fun () ->
            let res = analyze $"let f () : int =\n    let a = Array.create 1 7\n    let mutable i = {init}\n    if {guard} then {expr} else 0"
            require (res.Pending + res.Violated > 0) $"unsafe site lost {res}"
            let rc, _, err = build ["--emit-ir"] "bad.mlir"
            require (rc = 1 && (err.Contains "CCS8483" || err.Contains "CCS8350")) err)
    test "dynamic check" (fun () ->
        native "f ()" 9 $"let f () : int =\n    let mutable i = 0\n    if {cond} then (check i = 0 then 3 else 9) else 5")
    test "pure transfer" (fun () -> analyze (body "if i = 0 && true then i else 0") |> accepted 1 0)

/// @spec-test: rule.match.required@0043, rule.match.partial-unless-exhaustive@0043, rule.scope.innermost@0046, rule.saturation.projection@0239
let matches () =
    let arms = "    match x with\n    | 0 -> 5\n    | 1 -> 6"
    let f pre = $"let f (x: int) : int =\n{pre}    ensure fun r -> r > 0\n{arms}"
    test "uncovered integer" (fun () -> analyze (f "") |> reject ["CCS8483"])
    test "uncovered without ensure" (fun () -> analyze ("let f (x: int) : int =\n" + arms) |> reject ["CCS8483"])
    test "guard leaves hole" (fun () -> analyze (f "" + "\n    | k when k > 2 -> 7") |> reject ["CCS8483"])
    test "bounded match" (fun () -> analyze (f "    require (0 <= x && x <= 1)\n") |> accepted 2 1)
    test "exhaustive" (fun () -> native "f 2" 7 (f "" + "\n    | _ -> 7"))
    for name in ["k"; "j"] do
        test $"literal vs {name}" (fun () ->
            native "f 0 9" 9 $"let literal k = 70\nlet f (x: int) ({name}: int) : int =\n    require (x = 0 && {name} = 9)\n    ensure fun r -> r = 9\n    match x with\n    | 0 -> {name}\n    | 1 -> 2\n    | 2 -> 3\n    | _ -> 4")

/// @spec-test: rule.range.step-required@0183, rule.saturation.dependencies@0239, rule.saturation.identity@0239
let ranges () =
    let lemma range goal =
        $"prove test (a: int array) =\n    require (a.Length = 8)\n    require (for i in {range} -> a.[i] >= 0)\n    ensure ({goal})\n    ()"
    for range, memberIndex, hole in ["0 .. 2 .. 6", 2, 1; "1 .. 3 .. 7", 4, 3; "6 .. -2 .. 0", 4, 5] do
        test $"member {range}" (fun () -> analyze (lemma range $"a.[{memberIndex}] >= 0") |> accepted 3 2)
        test $"hole {range}" (fun () -> analyze (lemma range $"a.[{hole}] >= 0") |> rejected 5)
    test "sparse to dense" (fun () -> analyze (lemma "0 .. 2 .. 6" "for j in 0 .. 6 -> a.[j] >= 0") |> rejected 5)
    test "zero stride" (fun () -> analyze (lemma "0 .. 0 .. 6" "a.[0] >= 0") |> reject ["CCS8350"; "CCS8483"])
    test "unbound stride" (fun () -> analyze (lemma "0 .. missing .. 6" "a.[0] >= 0") |> reject ["CCS0039"])

/// @spec-test: rule.application.function-type@0036, rule.type.named.same-type@0132
let scalarTypes () =
    let pre = "type Color =\n    | Red = 1\n    | Green = 2\n"
    for ty, v in ["Color", "300"; "bool", "6"; "int", "true"; "char", "70000"] do
        test $"scalar {ty}" (fun () ->
            let code = pre + $"let useValue (x: {ty}) : int = 1"
            compile work (source code $"useValue {v}") |> fst |> reject ["CCS0001"])
    test "typed scalar" (fun () -> native "useValue Color.Red" 1 (pre + "let useValue (x: Color) : int = int x"))

/// @spec-test: rule.enumeration.open@0057, rule.match.required@0043, rule.range.step-type@0183, rule.range.step-required@0183
let domainTests () =
    // @spec-test: rule.enumeration.bitwise@0076, rule.type-trait.known@0074
    test "obsolete trait" (fun () -> analyze "type Color : flags =\n    | Red = 1\n    | Green = 2" |> reject ["CCS0041"; "CLEF3012"])
    for kind,arg in ["unnamed", "enum<Color>(7)"; "combined", "Color.Red ||| Color.Green"] do
        let code = "type Color =\n    | Red = 1\n    | Green = 2\nlet pick (x: Color) : int =\n    match x with\n    | Color.Red -> 1\n    | Color.Green -> 2"
        test $"open enum {kind}" (fun () -> compile work (source code $"pick ({arg})") |> fst |> reject ["CCS8483"])
        test $"enum default {kind}" (fun () -> native $"pick ({arg})" 8 (code + "\n    | _ -> 8"))
    test "partial bool" (fun () -> analyze "let f (x: bool) : int =\n    match x with\n    | true -> 1" |> reject ["CCS8483"])
    test "total bool" (fun () -> analyze "let f (x: bool) : int =\n    match x with\n    | true -> 1\n    | false -> 2" |> accepted 0 1)
    test "or-pattern hole" (fun () -> analyze "let f (x: int) : int =\n    require (x >= 1 && x <= 3)\n    match x with\n    | 1 | 3 -> 8" |> reject ["CCS8483"])
    for sign,range in ["+", "1 .. 3 .. 6"; "-", "7 .. -3 .. 1"] do
        let claim expr = analyze $"prove test =\n    ensure (for i in {range} -> {expr})\n    ()"
        test $"closed members {sign}" (fun () -> claim "i <> 3" |> accepted 1 1)
        test $"closed counterexample {sign}" (fun () -> claim "i <> 4" |> rejected 3)
    test "ill-typed step" (fun () -> analyze "prove test =\n    ensure (for i in 0 .. true .. 6 -> i >= 0)\n    ()" |> reject ["CCS0001"; "CCS8003"; "CLEF3049"])
    test "non-member endpoint" (fun () ->
        analyze "prove test (a: int array) =\n    require (a.Length = 8)\n    require (for i in 0 .. 3 .. 7 -> a.[i] >= 0)\n    ensure (a.[7] >= 0)\n    ()" |> rejected 5)

/// @spec-test: rule.saturation.revision@0239, rule.saturation.evidence@0239, rule.saturation.dependencies@0239
let revisions () =
    let replay name good bad =
        let cache = ["--cache-dir"; Path.Combine(work, name)]
        let expected, _ = compile work good
        require expected.Accepted $"invalid control {expected}"
        let refused, rejectedJson = compile work bad
        require (not refused.Accepted) $"accepted changed input {name}"
        let rejectedStop = label "stop" (field "saturation" rejectedJson)
        for program, wanted in [good, expected; good, expected; bad, refused; good, expected] do
            for flags in [cache; ["--no-cache"; "--jobs"; "2"; "--audit-proofs"]] do
                let result, json = compileWith work flags program
                require (result = wanted) $"stale standing {name} {flags} {result}"
                let trace = field "saturation" json
                let stop = if wanted.Accepted then "closure" else rejectedStop
                require (number "pendingDependencies" trace = 0 && label "stop" trace = stop) $"incomplete {name} {flags} {trace}"
    let mutation rhs = source $"let f () : int =\n    ensure fun r -> r = 0\n    let mutable i = 0\n    if i = 0 && ({rhs}) then i else 0" "0"
    let progression step = source $"prove test (a: int array) =\n    require (a.Length = 8)\n    require (for i in 0 .. {step} .. 6 -> a.[i] >= 0)\n    ensure (a.[1] >= 0)\n    ()" "0"
    let coverage last = source $"let f (x: int) : int =\n    match x with\n    | 0 -> 3\n    | {last} -> 4" "0"
    test "write revision" (fun () -> replay "write" (mutation "true") (mutation "i <- 1; true"))
    test "step revision" (fun () -> replay "step" (progression "1") (progression "2"))
    test "coverage revision" (fun () -> replay "arms" (coverage "_") (coverage "1"))
    test "shortcut dependencies" (fun () ->
        let result, json = compile work (source "let f () : int =\n    require (true)\n    let mutable i = 0\n    if i = 0 && (i <- 1; true) then (check i = 0 then 3 else 9) else 5" "f ()")
        require result.Accepted $"invalid check {result}"
        let trace = field "saturation" json
        validateEvidence trace
        let facts = trace.GetRawText()
        require (facts.Contains "shortcut-version/" && facts.Contains "shortcut-flow/") "missing shortcut relation")

/// @spec-test: rule.shortcut.and@0030, rule.shortcut.or@0030, rule.premise.only-what-holds@0033, rule.match.required@0043, rule.range.step-required@0183
let adversarial () =
    let local expr = analyze $"let f () : int =\n    ensure fun r -> r = 0\n    let mutable i = 0\n    {expr}"
    for expr in [ "let hit = i = 0 && (i <- 1; true)\n    if hit then i else 0"
                  "match 0 with\n    | _ when i = 0 && (i <- 1; true) -> i\n    | _ -> 0"
                  "if not (not (i = 0 && (i <- 1; true))) then i else 0"
                  "if (i <> 0 || (i <- 1; false)) || i <> 1 then 0 else i"
                  "if true && (i = 0 && (i <- 1; true)) then i else 0" ] do
        test expr (fun () -> local expr |> rejected 3)
    test "post-write evidence" (fun () -> local "if (i <- 1; true) && i = 0 then i else 0" |> accepted 1 0)
    test "preserve independent read" (fun () ->
        analyze "let f (x: int) : int =\n    ensure fun r -> r = 0\n    let mutable i = 0\n    if x = 0 && (i <- 1; true) then x else 0" |> accepted 1 0)
    test "two-hop alias" (fun () ->
        analyze "let put (a: int array) : bool =\n    require (a.Length = 1)\n    a.[0] <- 1\n    true\nlet pass (b: int array) : bool =\n    require (b.Length = 1)\n    put b\nlet f (a: int array) : int =\n    require (a.Length = 1)\n    ensure fun r -> r = 0\n    let b = a\n    if a.[0] = 0 && pass b then a.[0] else 0" |> rejected 11)
    test "residue retained through conjunction" (fun () ->
        analyze "prove test (a: int array) =\n    require (a.Length = 9)\n    require (for i in 8 .. -3 .. 0 -> a.[i] >= 0 && a.[i] <= 9)\n    ensure (a.[0] <= 9)\n    ()" |> rejected 5)
    test "negative sparse witness" (fun () ->
        analyze "prove test =\n    ensure (not (for i in 0 .. 2 .. 6 -> i <> 3))\n    ()" |> rejected 3)
    test "negated progression" (fun () ->
        analyze "prove test =\n    ensure (not (for i in 0 .. 2 .. 6 -> i <> 4))\n    ()" |> accepted 1 1)
    test "empty descending range" (fun () ->
        analyze "prove test =\n    ensure (for i in 0 .. -2 .. 3 -> false)\n    ()" |> accepted 1 1)
    let arms n = [for i in 0..n -> $"    | {i} -> 1"] |> String.concat "\n"
    let large n = analyze ("let f (x: int) : int =\n    require (0 <= x && x <= 256)\n    match x with\n" + arms n)
    test "large complete coverage" (fun () -> large 256 |> accepted 1 1)
    test "large uncovered endpoint" (fun () -> large 255 |> reject ["CCS8483"])
    test "named literal control" (fun () -> native "f 0" 70 "let literal k = 70\nlet f (x: int) : int =\n    match x with\n    | 0 -> k\n    | 1 -> 2\n    | 2 -> 3\n    | _ -> 4")

/// @spec-test: rule.prove.boolean-or-unit@0039, rule.prove.premise@0039, rule.sequential.type-is-second@0031, rule.for.body-is-unit@0041
let sequences () =
    let unitClause body = analyze $"let f () : int =\n    prove ({body})\n    1"
    test "unit proof" (fun () -> unitClause "()" |> accepted 0 0)
    test "unit cannot imply false" (fun () ->
        analyze "let f () : int =\n    prove (())\n    prove (false)\n    1" |> rejected 4)
    test "proof integer rejected" (fun () -> unitClause "1" |> reject ["CCS0001"])
    test "unit is not a Boolean guard" (fun () -> analyze "let f () : int = if () then 1 else 0" |> reject ["CCS0001"])
    test "unit is not a precondition" (fun () -> analyze "let f () : int =\n    require (())\n    1" |> reject ["CCS0001"])
    for loop in ["for i in 0 .. 1 .. 2 do ()"; "for i = 0 to 2 do ()"; "while false do ()"] do
        test loop (fun () ->
            native "f 1" 9 $"let f (n: int) : int =\n    match n with\n    | 1 when ({loop}; false) -> 3\n    | _ -> 9")
    let lemma arg = analyze $"prove pos (n: int) =\n    require (n > 0)\n    ensure (n > 0)\n    ()\nlet f (x: int) : int =\n    prove (pos {arg})\n    1"
    test "unit lemma invalid argument" (fun () -> lemma "0" |> rejected 7)
    test "unit lemma missing evidence" (fun () -> lemma "x" |> rejected 7)
    test "unit lemma proved argument" (fun () -> lemma "1" |> accepted 4 0)
    test "inline loop owns both assignments" (fun () ->
        native "f ()" 6 "let f () : int =\n    let mutable i = 0\n    let mutable n = 0\n    while i < 3 do i <- i + 1; n <- n + 2\n    n")
    test "inline range body owns both assignments" (fun () ->
        native "f ()" 9 "let f () : int =\n    let mutable n = 0\n    for i in 0 .. 2 do n <- n + 1; n <- n + 2\n    n")

/// @spec-test: rule.scope.innermost@0046, rule.scope.fixed-where-written@0046, rule.saturation.projection@0239
let bindingParity () =
    test "closure retains outer local" (fun () ->
        native "f 0" 1 "let f (n: int) : int =\n    let x = n + 1\n    let g = fun (y: int) -> x + y\n    let x = 100\n    g 0")
    test "shadow initializer uses previous value" (fun () ->
        native "f 4" 11 "let f (x: int) : int =\n    let x = x + 1\n    let x = x * 2\n    let x = x + 1\n    x")
    test "shadowed mutable capture" (fun () ->
        native "f 0" 2 "let f (n: int) : int =\n    let mutable s = 0\n    let add (k: int) : unit = s <- s + k\n    add 1\n    if n >= 0 then\n        let mutable s = 100\n        add 1\n        s <- s + 1\n    s")

try
    shortcuts ()
    matches ()
    ranges ()
    scalarTypes ()
    domainTests ()
    revisions ()
    adversarial ()
    sequences ()
    bindingParity ()
finally
    Directory.Delete(work, true)
printfn "Proof flow tests: %d passed, %d failed" (count - failures) failures
exit (if failures = 0 then 0 else 1)
