#load "../../clef-lang-spec/tests/phg-saturation/Gates.fs"

open System
open System.IO
open System.Diagnostics
open PhgSaturation

let work = Directory.CreateTempSubdirectory("clef-closure-").FullName
let mutable failures = 0
let mutable executed = 0
let test name body =
    executed <- executed + 1
    try body ()
    with ex ->
        failures <- failures + 1
        eprintfn "FAIL %s %s" name ex.Message

let analyze body = source body "0" |> compile work |> fst

/// @spec-test: rule.saturation.equivalence@0239, rule.saturation.identity@0239
let indices () =
    let expressions =
        [ "i+1"; "i*2"; "i+j"; "i-j"; "-i"; "b.Length-i"; "b.[i]"; "b.[i+1]"; "r.V"; "r.V+1"
          "i*j"; "i*j+1"; "i/2"; "(i+j)/2"; "i/(j+1)"; "i%7"; "i&&&7"; "i|||j"; "i^^^j"
          "~~~i"; "i>>>1"; "i<<<1"; "min i j"; "abs i"; "pick i j"; "pick i j + 1"
          "b.[i+j]"; "b.[i*2]"; "r.V*r.W" ]
    for expr in expressions do
        for named in [false; true] do
            test $"index {expr} named={named}" (fun () ->
                let index = if named then "k" else $"({expr})"
                let binding = if named then $"    let k = {expr}\n" else ""
                let pre =
                    if expr.StartsWith("b.[") then "    require (0 <= i && i <= 100 && 0 <= j && j <= 100 && b.Length > 200)\n"
                    elif expr = "i/(j+1)" then "    require (0 <= j && j <= 100)\n"
                    else ""
                let program =
                    $"type Pair = {{ V: int; W: int }}\nlet pick (x: int) (y: int) : int = if x < y then x else y\nlet read (a: int array) (b: int array) (i: int) (j: int) (r: Pair) : int =\n{pre}{binding}    if {index} >= 0 && {index} < a.Length then a.[{index}] else 0"
                analyze program |> accepted (if pre = "" then 0 else 1) 1)
    for other in ["i * k"; "i * (j + 1)"; "k * j"] do
        test $"distinct {other}" (fun () ->
            analyze $"prove distinct (i: int) (j: int) (k: int) (n: int) =\n    require (i * j < n)\n    ensure ({other} + 1 <= n)\n    ()"
            |> rejected 4)
    for name, premise, conclusion in
        [ "field", "r.V", "r.W"; "index", "b.[i+j]", "b.[i+k]" ] do
        test $"distinct {name}" (fun () ->
            let body = $"type Pair = {{ V: int; W: int }}\nprove test (r: Pair) (b: int array) (i: int) (j: int) (k: int) =\n    require (0 <= i && i <= 10 && 0 <= j && j <= 10 && 0 <= k && k <= 10 && b.Length > 20)\n    require ({premise} = 7)\n    ensure ({conclusion} = 7)\n    ()"
            analyze body |> rejected 6)
    test "aliased write invalidates indexed guard" (fun () ->
        let body = "let test (b: int array) (i: int) (j: int) : int =\n    require (0 <= i && i <= 10 && 0 <= j && j <= 10 && b.Length > 20)\n    ensure fun r -> r = 0\n    let alias = b\n    if b.[i+j] = 0 then\n        alias.[i+j] <- 1\n        b.[i+j]\n    else 0"
        analyze body |> rejected 4)
    for binding, index, guard, write in
        [ "let mutable i = 0", "i", "", "i <- 1"
          "let b : int array = Array.create 2 0", "b.[0]", "b.[0] = 0 && ", "b.[0] <- 1" ] do
        for offset in [""; " + 1"] do
            test $"reassigned index {index}{offset}" (fun () ->
                let body = $"let f (a: int array) : int =\n    require (a.Length > 2)\n    {binding}\n    if {guard}a.[{index}{offset}] = 1 then\n        {write}\n        prove (a.[{index}{offset}] = 1)\n    0"
                analyze body |> rejected 7)
    for term in ["i*j"; "i/2"; "i%7"; "i&&&7"; "i|||j"; "i^^^j"; "i<<<1"; "i>>>1"
                 "abs i"; "min i j"; "max i j"; "if i < j then i else j"; "pick i j"] do
        test $"opaque summand {term}" (fun () ->
            let body = $"let pick (x: int) (y: int) : int = if x < y then x else y\nprove test (i: int) (j: int) (n: int) =\n    require (({term}) < n)\n    ensure (({term}) + 1 <= n)\n    ()"
            analyze body |> accepted 2 0)

/// @spec-test: rule.saturation.equivalence@0239, rule.arithmetic.integer-exact@0044
let formulae () =
    let cases =
        [ "x % y", "m < y"; "x &&& y", "m <= y"; "x * x", "m >= 0"
          "x * y", "m % y = 0"; "x * 8", "m % 8 = 0"; "x / 8", "m = x >>> 3"
          "x / y", "m * y + x % y = x"; "x % y", "(x / y) * y + m = x"
          "x % y", "m = x"; "x * y", "m <= z * y"; "x * x", "m + y*y >= 2*x*y"
          "x * y", "m < y * 101"; "x % y", "y > m"; "x &&& y", "0 <= m"
          "x + y", "m = y + x"; "x - y", "m + y = x"; "x * y", "m = y * x" ]
    for term, goal in cases do
        let pre =
            if goal = "m = x" then "0 <= x && x < y"
            elif goal = "m >= 0" then "-100 <= x && x <= 100"
            else "0 <= x && x <= 100 && 1 <= y && y <= 10 && x <= z && z <= 100"
        for named in [true; false] do
            let binding, predicate = if named then $"    let m = {term}\n", goal else "", goal.Replace("m", $"({term})")
            test $"{term} in {goal} named={named}" (fun () ->
                analyze $"prove test (x: int) (y: int) (z: int) =\n    require ({pre})\n{binding}    ensure ({predicate})\n    ()"
                |> accepted 2 0)

let replay () =
    let effect = "(fun x -> (s <- s + 1; x))"
    let predicate = "(fun x -> (s <- s + 1; false))"
    for call in
        [ $"let m = Array.map {effect} a"; $"let m = Array.filter {predicate} a"
          $"let m = Array.exists {predicate} a"; $"let m = Array.init a.Length {effect}"
          $"let m = List.map {effect} (List.of a)"; $"let m = List.exists {predicate} (List.of a)"
          $"let m = a |> Array.map {effect}"
          "let g = fun (x: int) -> (s <- s + 1; x)\n    let m = Array.map g a"
          $"if a.Length > 0 then\n        let m = Array.map {effect} a\n        ()"
          $"let mutable i = 0\n    while i < 2 do\n        let m = Array.map {effect} a\n        i <- i + 1" ] do
        test call (fun () ->
            analyze $"let f (a: int array) : int =\n    ensure fun r -> r = 0\n    let mutable s = 0\n    {call}\n    s"
            |> rejected 3)
    test "callback array write" (fun () ->
        analyze "let f (a: int array) : int =\n    ensure fun r -> r = 0\n    let b : int array = Array.create 1 0\n    let m = Array.map (fun x -> (b.[0] <- b.[0] + 1; x)) a\n    b.[0]"
        |> rejected 3)
    test "read-only callback" (fun () ->
        analyze "let f (a: int array) : int =\n    ensure fun r -> r = 0\n    let mutable s = 0\n    let m = Array.map (fun x -> x + 1) a\n    s"
        |> accepted 1 0)
    test "nested binding preserves the result" (fun () ->
        analyze "let f () : int =\n    ensure fun r -> r = 3\n    let k =\n        let m = 3\n        m\n    k"
        |> accepted 1 0)
    let quantified =
        [ "a.[i] = b.[i]", "a.[k] >= 0", "b.[k] >= 0"
          "a.[i] = b.[i]", "b.[k] >= 0", "a.[k] >= 0" ]
    for fact, pre, goal in quantified do
        test $"quantified transfer {goal}" (fun () ->
            analyze $"prove transfer (a: int array) (b: int array) (k: int) =\n    require (a.Length = 8 && b.Length = 8 && 0 <= k && k < 8)\n    require (for i in 0 .. 7 -> {fact})\n    require ({pre})\n    ensure ({goal})\n    ()"
            |> accepted 4 2)
    for fact, goal in
        [ "for i in 1 .. 8 -> a.[i - 1] >= 0", "a.[k] >= 0"
          "for i in 0 .. a.Length - 1 -> a.[i] >= 0", "for x in a -> x >= 0"
          "for x in a -> x >= 0", "for i in 0 .. a.Length - 1 -> a.[i] >= 0" ] do
        test $"quantified translation {goal}" (fun () ->
            analyze $"prove transfer (a: int array) (k: int) =\n    require (a.Length = 8 && 0 <= k && k < 8)\n    require ({fact})\n    ensure ({goal})\n    ()"
            |> accepted 3 0)
    test "impure calls are distinct" (fun () ->
        analyze "let next (a: int array) : int =\n    require (a.Length > 0)\n    a.[0] <- a.[0] + 1\n    a.[0]\nlet read (b: int array) : int =\n    require (b.Length > 0)\n    let x = next b\n    let y = next b\n    prove (x = y)\n    0"
        |> rejected 10)
    test "one unsafe assigned arm" (fun () ->
        analyze "let f (c: int) : int =\n    ensure fun r -> r >= 0\n    let mutable r = 0\n    match c with\n    | 1 -> r <- 3\n    | _ -> r <- -1\n    r"
        |> rejected 3)
    for conclusion in ["walk i < n"; "walk i + 1 <= n"] do
        test conclusion (fun () ->
            analyze $"let rec walk (x: int) : int =\n    require (x >= 0)\n    decreases x\n    if x > 0 then walk (x - 1) else 0\nprove bound (i: int) (n: int) =\n    require (i >= 0)\n    require (walk i < n)\n    ensure ({conclusion})\n    ()"
            |> accepted 2 0)
    for fact in ["for i in 1 .. 7 -> a.[i - 1] >= 0"; "for i in 0 .. 7 -> a.[0] >= 0"] do
        test $"partial coverage {fact}" (fun () ->
            analyze $"prove partial (a: int array) =\n    require (a.Length = 8)\n    require ({fact})\n    ensure (for x in a -> x >= 0)\n    ()"
            |> rejected 5)
    for lower in [1; 2] do
        test $"shifted collection starts at {lower}" (fun () ->
            let result = analyze $"prove coverage (a: int array) =\n    require (a.Length > 1 && a.Length < 100)\n    require (for i in {lower} .. a.Length -> a.[i - 1] >= 0)\n    ensure (for x in a -> x >= 0)\n    ()"
            if lower = 1 then accepted 3 1 result else rejected 5 result)
    test "write at shifted lower endpoint" (fun () ->
        analyze "let change (a: int array) : int =\n    require (a.Length = 8)\n    require (for i in 1 .. 8 -> a.[i - 1] >= 0)\n    a.[0] <- -1\n    prove (for x in a -> x >= 0)\n    0"
        |> rejected 6)

/// @spec-test: rule.saturation.revision@0239, rule.saturation.closure@0239, rule.saturation.evidence@0239
/// @spec-test: rule.saturation.dependencies@0239, rule.index.required@0062
let solePremise () =
    // Only one operation needs a bound. The index is the literal zero, so
    // its sole nontrivial premise is a nonempty receiver. No caller supplies
    // a length. The unrelated theorem exercises a separate proof consumer.
    let program receiver =
        source $"""let read (a: int array) (b: int array) : int =
    if {receiver}.Length > 0 then a.[0] else 0
prove unrelated (x: int) =
    require (x > 0)
    ensure (x >= 0)
    ()""" "0"
    let original, withdrawn = program "a", program "b"
    test "sole bounds premise withdrawn and restored" (fun () ->
        let validate supported (result, json) =
            let expected =
                { Accepted = true; Contracts = 2; Proved = 2; Refuted = 0; Unsettled = 0
                  Obligations = 1; Discharged = if supported then 1 else 0
                  Pending = if supported then 0 else 1
                  Violated = 0; Errors = [] }
            require (result = expected) $"incorrect standings {result}"
            let summary = field "summary" json
            let contracts = field "contracts" summary
            let tables = field "proofTables" summary
            require (number "t2Proved" contracts = 2 &&
                     ["t3Kernel"; "t4Product"; "falsifiable"; "unknown"; "vacuous"]
                     |> List.forall (fun k -> number k contracts = 0)) "unrelated theorem changed"
            let judgments =
                [ for row in (field "judgments" tables).EnumerateArray() do
                      yield ["group"; "discharge"; "total"; "orderReplay"; "closedFormula"; "entryFormula"; "guardFormula"]
                            |> List.map (fun key -> number key row) ] |> List.sort
            require (judgments = [[1; 0; 1; 1; 0; 0; 0]; [13; 0; 1; 0; 0; 0; 0]] &&
                     number "requirementOrderT2" tables = 1) $"changed control evidence {judgments}"
            let trace = field "saturation" json
            let revision = label "revision" trace
            require (label "stop" trace = "closure" && number "remaining" trace = 0 &&
                     number "pendingDependencies" trace = 0 && number "scheduled" trace = number "taken" trace)
                    "incomplete closure"
            for consumer in ["analysis"; "proofKernel"; "projection"] do
                require (label consumer trace = revision) $"stale {consumer} revision"
            result, judgments, revision
        let originalRun = compile work original
        let changedRun = compile work withdrawn
        let clean = validate true originalRun
        let missing = validate false changedRun
        let _, _, a = clean
        let _, _, b = missing
        require (a <> b) "changed receiver retained the old revision"
        // Isolate staleness in either component. Matching a revision alone
        // must not authorize the verdict from the preceding program.
        let mustReject (reason: string) supported report =
            let refused =
                try
                    validate supported report |> ignore
                    false
                with Failure message -> message.StartsWith(reason, StringComparison.Ordinal)
            require refused $"expected rejection for {reason}"
        for supported, old, (now, json), prior in
            [false, fst originalRun, changedRun, a; true, fst changedRun, originalRun, b] do
            mustReject "incorrect standings" supported (old, json)
            for consumer in ["analysis"; "proofKernel"; "projection"] do
                let altered = Text.Json.Nodes.JsonNode.Parse(json.GetRawText())
                altered.["saturation"].[consumer] <- Text.Json.Nodes.JsonValue.Create(prior)
                use stale = Text.Json.JsonDocument.Parse(altered.ToJsonString())
                mustReject $"stale {consumer} revision" supported (now, stale.RootElement)
        let cache = ["--cache-dir"; Path.Combine(work, "sole-premise")]
        for supported, input, reference in [true, original, clean; false, withdrawn, missing; true, original, clean] do
            for flags in [cache; cache; ["--no-cache"; "--jobs"; "2"; "--audit-proofs"]] do
                let observed = compileWith work flags input |> validate supported
                require (observed = reference) $"stale verdict or revision {flags}")
    test "sole bounds premise required at the proof site" (fun () ->
        // Separate static rejection control. Never execute the unsupported access.
        let demand (text: string) =
            text.Replace("then a.[0] else 0", "then\n        prove (a.Length > 0)\n        a.[0]\n    else 0")
        compile work (demand original) |> fst |> accepted 3 1
        let result, _ = compile work (demand withdrawn)
        require (result.Errors = [("CCS8483", 4)] && result.Unsettled = 1 &&
                 result.Proved = 2 && result.Pending = 1 && not result.Accepted)
                $"expected only the missing bound to fail at line 4, got {result}")

/// @spec-test: rule.for.enumerable.is-match@0065, rule.saturation.closure@0239
let traversal () =
    let loop initial step =
        $"let count (xs: int array) : int =\n    ensure fun r -> 0 <= r && r <= xs.Length\n    let mutable c = {initial}\n    for x in xs do\n        {step}\n    c"
    let safe = loop "0" "if x > 0 then c <- c + 1"
    test "empty and populated arrays" (fun () ->
        let program = source safe "let empty : int array = Array.create 0 1\n    let full : int array = Array.create 9 1\n    if count empty = 0 && count full = 9 then 0 else 1"
        compile work program |> fst |> accepted 1 0
        let exe = Path.Combine(work, if OperatingSystem.IsWindows() then "loop.exe" else "loop")
        let rc, _, errors = invoke work ["compile"; Path.Combine(work, "Probe.clef"); "--no-cache"; "-o"; exe]
        require (rc = 0) errors
        use child = Process.Start(ProcessStartInfo(exe, UseShellExecute = false))
        child.WaitForExit()
        require (child.ExitCode = 0) "wrong native count")
    for initial, step in ["0", "c <- c + 2"; "0", "c <- c + x"; "1", "c <- c * 2"
                          "0", "if (c <- c + 2; false) then c <- c + 1"] do
        test step (fun () -> analyze (loop initial step) |> rejected 3)
    for binding in ["let t = bump a"; "c <- bump a"] do
        test $"loop RHS write {binding}" (fun () ->
            let body = $"let bump (a: int array) : int =\n    require (a.Length > 0)\n    a.[0] <- -1\n    0\nlet f (a: int array) : int =\n    require (a.Length > 0)\n    ensure fun r -> 0 <= r\n    let mutable c = 0\n    for x in a do\n        if a.[0] = 0 then\n            {binding}\n            c <- a.[0]\n    c"
            source body "f (Array.create 9 0)" |> compile work |> fst |> rejected 8)

try
    indices ()
    formulae ()
    replay ()
    solePremise ()
    traversal ()
finally
    Directory.Delete(work, true)
printfn "PHG proof closure completed with %d passed and %d failed" (executed - failures) failures
exit (if failures = 0 then 0 else 1)
