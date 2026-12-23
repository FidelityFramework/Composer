#load "../../clef-lang-spec/tests/phg-saturation/Gates.fs"
open System.IO
open PhgSaturation

let work = Directory.CreateTempSubdirectory("clef-contexts-").FullName
let mutable tests = 0
let errors = ResizeArray<string>()

// Every subject has a reachable assertion. The host enumerates its input
// domain before the compiler sees the program, including the negative branch.
let test label cases body =
    let line = source body "0"
    let location = 1 + (line.Split('\n') |> Array.findIndex (fun l -> l.TrimStart().StartsWith("prove (")))
    let witness = cases |> List.tryFind (snd >> not)
    require (not (List.isEmpty cases)) $"vacuous subject {label}"
    let mutable baseline = None
    for name,flags in ["serial",["--no-cache"];"audit",["--audit-proofs";"--no-cache";"--jobs";"2"]] do
        tests <- tests+1
        try
            let r,_ = compileWith work flags line
            match witness with
            | None -> require (r.Accepted && r.Contracts>0 && r.Contracts=r.Proved) $"lost valid control {r}"
            | Some _ ->
                rejected location r
                if List.exists snd cases then require (r.Refuted=0) $"false universal refutation {r}"
            match baseline with
            | None -> baseline <- Some r
            | Some b -> require (r=b) $"schedule disagreement {r} {b}"
        with ex -> errors.Add $"{label} {name} witness={witness} {ex.Message}\n{line}"

/// @spec-test: rule.premise.only-what-holds@0033, rule.saturation.dependencies@0239
let paths () =
    for cmp,p in ["x < 0", (fun x -> x<0); "0 >= x",(fun x -> x<=0); "x = 1",(fun x -> x=1)
                  "x <> 1",(fun x -> x<>1); "x > 0",(fun x -> x>0); "0 <= x",(fun x -> x>=0)] do
        for reverse in [false;true] do
            let disj = if reverse then $"b || ({cmp})" else $"({cmp}) || b"
            for guard,take in [$"not ({cmp})",(fun x -> not(p x));cmp,p] do
                let cases = [for x in -2..2 do
                                for b in [true;false] do
                                    if (b || p x) && take x then yield $"{x},{b}",b]
                for kind in ["guard";"require"] do
                    let nested = if kind="guard" then disj else guard
                    let outer = if kind="guard" then guard else disj
                    test $"unit {cmp} {kind}" cases $"""let f (x: int) (b: bool) : int =
    require (-2 <= x && x <= 2)
    require ({outer})
    if {nested} then
        prove (b)
        1
    else 0"""

/// @spec-test: rule.saturation.identity@0239, rule.mutable-storage.reads-same-value@0040
let snapshots () =
    for invert in [false;true] do
        for mutableValue in [false;true] do
            let value = if mutableValue then "current" else "before"
            let pred = if invert then $"not {value}" else value
            let cases =
                [for b in [true;false] do
                    for flip in [true;false] do
                        if b <> invert then
                            let observed = if mutableValue && flip then not b else b
                            yield $"{b},{flip}",observed <> invert]
            let guard = if invert then "not before" else "before"
            test $"snapshot {guard} {pred}" cases $"""let f (b: bool) (flip: bool) : int =
    let mutable current = b
    let before = current
    if flip then current <- not current
    if {guard} then
        prove ({pred})
        1
    else 0"""

/// @spec-test: rule.premise.only-what-holds@0033, rule.arithmetic.integer-exact@0044
let masks () =
    for mask in [1;2;3] do
        for reverse in [false;true] do
            for required in [mask;4] do
                let expr = if reverse then $"({mask} &&& x)" else $"(x &&& {mask})"
                let condition = if reverse then $"{required} = {expr}" else $"{expr} = {required}"
                let cases = [for x in 0..7 -> string x,(x &&& mask) <> required]
                test $"mask {condition}" cases $"""let f (x: int) : int =
    require (0 <= x && x <= 7)
    prove (if {condition} then false else true)
    0"""

/// @spec-test: rule.invariant.while.obligation-step@0041, rule.invariant.for.range.obligation-step@0041, rule.saturation.dependencies@0239
let withdrawal () =
    // Both loops terminate with x=1. After a failed step the same fact
    // cannot justify a later proof, even when it was true on entry.
    for loop in ["for i = 0 to 1 do";"while x = 0 do"] do
        for valid in [false;true] do
            let pred = if valid then "x >= 0" else "x = 0"
            for sibling in ["";"        invariant (x >= 0)\n"] do
                let stepLine = if sibling="" then 5 else 6
                let program = $"""module Withdraw
let f () : int =
    let mutable x = 0
    {loop}
{sibling}        invariant ({pred})
        x <- 1
    prove ({pred})
    x
"""
                for flags in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                    tests <- tests+1
                    try
                        let result,_ = compileWith work flags program
                        if valid then
                            require (result.Accepted && result.Contracts=stepLine-3 && result.Proved=result.Contracts) $"missing control {result}"
                        else
                            let rejectedAt n = result.Errors |> List.exists (fun (code,line) -> line=n && (code="CCS8482" || code="CCS8483"))
                            require (not result.Accepted && rejectedAt stepLine && rejectedAt (stepLine+2) && result.Proved=0)
                                $"withdrawn hypothesis escaped {result}"
                    with ex -> errors.Add $"withdraw {flags} {ex.Message}\n{program}"

/// @spec-test: rule.proof-view.vacuous-refused@0209, rule.premise.only-what-holds@0033
let requirements () =
    // The second requirement is proposed in a temporary scope. On failure
    // the first requirement is still available, the second is not.
    for first,opposite in ["x >= 0","x < 0"; "x < 0","x >= 0"] do
        for bad in [false;true] do
            for useFirst in [false;true] do
                let second = if bad then opposite else first
                let used = if useFirst then first else opposite
                let program = $"""module Requirements
let f (x: int) : int =
    require ({first})
    require ({second})
    prove ({used})
    0
"""
                for flags in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                    tests <- tests+1
                    try
                        let result,report = compileWith work flags program
                        let contracts = field "contracts" (field "summary" report)
                        let vacuous = if bad then 1 else 0
                        let refuted = if useFirst then 0 else 1
                        let expected = [if bad then yield "CLEF1002",4
                                        if not useFirst then yield "CCS8482",5]
                        require (number "vacuous" contracts=vacuous && result.Refuted=refuted &&
                                 result.Proved=3-vacuous-refuted && result.Errors=List.sort expected &&
                                 result.Accepted=expected.IsEmpty) $"premise scope disagreement {result}"
                    with ex -> errors.Add $"requirement {flags} {ex.Message}\n{program}"

/// @spec-test: rule.standing.exactly-one@0009, rule.saturation.projection@0239
let partition n proved refuted report =
    let summary = field "summary" report
    let contracts = field "contracts" summary
    let rows =
        [for row in (field "judgments" (field "proofTables" summary)).EnumerateArray() ->
             number "group" row, number "discharge" row, number "total" row, number "orderReplay" row]
    let expected =
        if proved then 0,1
        elif refuted then 2,1
        elif number "falsifiable" contracts=1 then 7,0
        else 3,0
    let ds,replayed = expected
    require (List.sort rows = [(2,ds,1,replayed); (13,0,n,0)]) $"wrong partition {rows} expected {expected}"

/// @spec-test: rule.require.premise@0038, rule.saturation.evidence@0239, rule.arithmetic.integer-exact@0044
let entryOrders () =
    let formats =
        [ "x >= 2)\n    require (x <= 8",2
          "2 <= x && 8 >= x",1
          "not (x < 2 || 8 < x)",1 ]
    let ops : (string * (int -> int -> bool)) list =
        ["<",(<); "<=",(<=); "=",(=); "<>",(<>); ">=",(>=); ">",(>)]
    for premise,n in formats do
        for op,compare in ops do
            for k in [1;5;9] do
                for reverse in [true;false] do
                    let expr = if reverse then $"{k+3} {op} x + 3" else $"x {op} {k}"
                    let values = [for x in 2..8 -> if reverse then compare (k+3) (x+3) else compare x k]
                    let proved = List.forall id values
                    let refuted = not (List.exists id values)
                    let program = $"""module EntryOrders
let f (x: int) : int =
    require ({premise})
    prove ({expr})
    0
"""
                    for flags in [["--no-cache"];[];[];["--audit-proofs";"--jobs";"2";"--no-cache"]] do
                        tests <- tests+1
                        try
                            let result,report = compileWith work flags program
                            partition n proved refuted report
                            let tables = field "proofTables" (field "summary" report)
                            let positive = if proved then 1 else 0
                            let negative = if refuted then 1 else 0
                            let expected = if proved then [] else [((if refuted then "CCS8482" else "CCS8483"),n+3)]
                            require (result.Accepted=proved && result.Errors=expected && result.Proved=n+positive &&
                                     result.Refuted=negative && number "requirementUsers" tables=n &&
                                     number "requirementOrderT2" tables=positive &&
                                     number "requirementOrderRefuted" tables=negative &&
                                     number "constantOrderT2" tables=0 && number "constantOrderRefuted" tables=0)
                                $"entry replay disagrees with {values} on {result} {tables}"
                        with ex -> errors.Add $"entry order {flags} {ex.Message}\n{program}"

/// @spec-test: rule.premise.only-what-holds@0033, rule.saturation.dependencies@0239, rule.saturation.revision@0239
let branchOrders () =
    let ops : (string * (int -> int -> bool)) list =
        ["<",(<); "<=",(<=); "=",(=); "<>",(<>); ">=",(>=); ">",(>)]
    for condition,select in ops do
        for yes in [true;false] do
            let cases = [for x in 2..8 do if select x 5 = yes then yield x]
            require (not cases.IsEmpty) "unreachable branch"
            for test,compare in ops do
                let values = cases |> List.map (fun x -> compare 5 x)
                let proved = List.forall id values
                let refuted = not (List.exists id values)
                let branch = $"\n        prove (5 {test} x)\n        1"
                let first,second = if yes then branch," 0" else " 0",branch
                let program = $"""module GuardOrders
let f (x: int) : int =
    require (x >= 2 && x <= 8)
    if x {condition} 5 then{first}
    else{second}
"""
                for flags in [["--no-cache"];[];[];["--audit-proofs";"--jobs";"2";"--no-cache"]] do
                    tests <- tests+1
                    try
                        let result,report = compileWith work flags program
                        partition 1 proved refuted report
                        let tables = field "proofTables" (field "summary" report)
                        let positive = if proved then 1 else 0
                        let negative = if refuted then 1 else 0
                        let location = if yes then 5 else 6
                        if not proved then rejected location result
                        require (result.Accepted=proved && result.Proved=1+positive && result.Refuted=negative &&
                                 number "guardUsers" tables=1 && number "requirementUsers" tables=1 &&
                                 number "guardOrderT2" tables=positive && number "guardOrderRefuted" tables=negative &&
                                 number "requirementOrderT2" tables=0 && number "requirementOrderRefuted" tables=0)
                            $"guard replay disagrees with {cases} -> {values} on {result} {tables}"
                    with ex -> errors.Add $"guard order {flags} {ex.Message}\n{program}"

try
    paths()
    snapshots()
    masks()
    withdrawal()
    requirements()
    entryOrders()
    branchOrders()
finally
    Directory.Delete(work,true)
for error in errors do eprintfn "%s" error
printfn "Context checks %d passed, %d failed" (tests-errors.Count) errors.Count
exit (if errors.Count=0 then 0 else 1)
