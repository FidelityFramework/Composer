#load "../../clef-lang-spec/tests/phg-saturation/Gates.fs"
open System
open System.IO
open PhgSaturation

// Enumerate the whole input domain in the host, independently of the proof engine.
// Do not execute submitted proof programs. Vary representation while holding the
// denotation fixed and compare each diagnostic with the concrete truth table.
let work = Directory.CreateTempSubdirectory("kernel-model-").FullName
let errors = ResizeArray<string>()
let mutable checkedCount, trueCount, falseCount, mixedCount = 0,0,0,0

/// @spec-test: rule.saturation.projection@0239, rule.saturation.revision@0239
let compareViews report path =
    let s = field "saturation" report
    let revision = label "revision" s
    for consumer in ["proofKernel";"projection"] do
        require (label consumer s = revision) $"stale {consumer}"
    let accepted = (field "ok" report).GetBoolean()
    // A static proof error aborts before the analysis pass can commit.
    if accepted then require (label "analysis" s=revision && label "stop" s="closure") "uncommitted acceptance"
    else require (label "analysis" s="0" && label "stop" s="incomplete") "rejected input advertised closure"
    require (number "remaining" s=0 && number "pendingDependencies" s=0) "open frontier"
    // These subjects have no provisional or withdrawn clauses. Every contract
    // event must survive into both projections, in exactly one category.
    let events =
        [ for round in (field "rounds" s).EnumerateArray() do
            for inference in (field "inferences" round).EnumerateArray() do
                if (label "inference" inference).StartsWith("contract/") then
                    require (label "consumer" inference="proofKernel") "non-kernel contract event"
                    yield number "result" inference ]
    let count kinds = events |> List.filter (fun k -> List.contains k kinds) |> List.length
    use doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText path)
    let d = field "summary" doc.RootElement
    let summary = field "contracts" (field "summary" report)
    require (events.Length=number "total" summary && events.Length=number "contractsTotal" d) $"event count {events} {summary}"
    for key,column,kinds in
        ["proved","Proved",[0;5;6]; "t2Proved","T2",[0]; "t3Kernel","T3",[5]; "t4Product","T4",[6]
         "refuted","Refuted",[2]; "unsettled","Unsettled",[3;7;8]; "unknown","Unknown",[3]
         "falsifiable","Falsifiable",[7]; "vacuous","Vacuous",[8]] do
        let expected = count kinds
        require (number key summary=expected && number ("contracts"+column) d=expected) $"inconsistent {key} {events} {summary} {d}"
    let disposition = label "admissionVerdict" doc.RootElement
    require ((disposition="rejected") = (count [2;3;7;8]>0)) $"wrong admission {disposition}"

let check shape (table:(string*bool) list) (program:string) =
    let site = 1 + (program.Split('\n') |> Array.findIndex (fun l -> l.TrimStart().StartsWith("prove (")))
    let satisfies = table |> List.tryFind snd
    let contradicts = table |> List.tryFind (snd >> not)
    require (not table.IsEmpty) "empty reference domain"
    match satisfies,contradicts with
    | _,None -> trueCount <- trueCount+1
    | None,_ -> falseCount <- falseCount+1
    | _ -> mixedCount <- mixedCount+1
    let mutable first = None
    for mode,args in ["serial",["--no-cache"]; "audited",["--jobs";"2";"--audit-proofs";"--no-cache"]] do
        checkedCount <- checkedCount+1
        try
            let path = Path.Combine(work,$"dossier-{checkedCount}.json")
            let result,report = compileWith work (if mode="serial" then args else args@["--emit-dossier";path]) program
            if mode<>"serial" then compareViews report path
            let summary = field "contracts" (field "summary" report)
            let unknown = number "unknown" summary
            let falsifiable = number "falsifiable" summary
            let vacuous = number "vacuous" summary
            require (vacuous=0 && unknown>=0 && falsifiable>=0 && unknown+falsifiable=result.Unsettled &&
                     result.Contracts=result.Proved+result.Refuted+result.Unsettled) $"inconsistent breakdown {summary}"
            let tags = [ for d in (field "diagnostics" report).EnumerateArray() do yield label "category" d ]
            require (tags |> List.filter ((=) "ContractFalsifiable") |> List.length = falsifiable) $"diagnostic disagreement {tags} {summary}"
            if contradicts.IsNone then
                require (result.Accepted && result.Contracts > 0 && result.Proved=result.Contracts) $"lost control {result}"
            else
                rejected site result
                if satisfies.IsSome then
                    require (result.Refuted=0 && result.Unsettled>0) $"mixed domain refuted {result}"
            match first with
            | None -> first <- Some (result,falsifiable)
            | Some other -> require ((result,falsifiable)=other) $"schedule disagreement {result} {other}"
        with ex ->
            errors.Add $"{shape} {mode} true={satisfies} false={contradicts} {ex.Message}\n{program}"

/// @spec-test: rule.saturation.equivalence@0239, rule.standing.exactly-one@0009
let boolean () =
    let bits = [false;true]
    let cases =
        [ for a in bits do
            for b in bits do
                let bit name enabled = if enabled then name else $"(not {name})"
                yield a,b,"("+bit "a" a+" && "+bit "b" b+")", (if a then 2 else 0)+(if b then 1 else 0) ]
    for mask in 0..15 do
        let holds k = (1 <<< k) &&& mask <> 0
        let table = [for a,b,_,k in cases -> $"{a},{b}",holds k]
        let terms = [for _,_,s,k in cases do if holds k then yield s]
        let formula = if terms.IsEmpty then "false" else String.concat " || " terms
        for axis in ["a";"b"] do
            let yes = if axis="a" then 2 else 1
            let other = if axis="a" then "b" else "a"
            let branch baseIndex =
                match holds baseIndex,holds (baseIndex+3-yes) with
                | true,true -> "true"
                | false,false -> "false"
                | true,false -> $"(not {other})"
                | false,true -> other
            let decision = $"(({axis} && {branch yes}) || ((not {axis}) && {branch 0}))"
            for expression,expect in [decision,table; $"({decision}) = ({formula})",List.map (fun (k,_) -> k,true) table] do
                check $"bool {mask} {axis}" expect (source $"let f (a: bool) (b: bool) : int =\n    prove ({expression})\n    0" "0")

/// @spec-test: rule.arithmetic.integer-exact@0044, rule.saturation.equivalence@0239
let arithmetic () =
    for lo,hi in [-2,2;0,3;1,4] do
        for name,formula,evaluate in
            [ "sum","x + y",(fun x y -> x+y)
              "difference","x - y",(fun x y -> x-y)
              "affine","2 * x - y",(fun x y -> 2*x-y)
              "product","x * y",(fun x y -> x*y) ] do
            let values = [ for x in lo..hi do for y in lo..hi -> $"{x},{y}",evaluate x y ]
            let smallest = List.map snd values |> List.min
            let largest = List.map snd values |> List.max
            for bound in [smallest-1;largest-1;largest] do
                let expected = values |> List.map (fun (k,v) -> k,v<=bound)
                for predicate in [$"({formula}) <= {bound}"; $"{bound} >= ({formula})"] do
                    check $"{name} {lo} {hi} {bound}" expected (source $"""let f (x: int) (y: int) : int =
    require ({lo} <= x && x <= {hi} && {lo} <= y && y <= {hi})
    prove ({predicate})
    0""" "0")

/// @spec-test: rule.saturation.dependencies@0239, rule.premise.only-what-holds@0033, rule.saturation.equivalence@0239
let transitive () =
    let bounds = "-3 <= x && x <= 3 && -3 <= y && y <= 3 && -3 <= z && z <= 3"
    for a,b in [0,0;1,-2;-1,2] do
        let delta = a+b
        let first = $"x <= y + ({a})"
        let second = $"y <= z + ({b})"
        for drop in [0;1;2] do
            let inputs =
                [for x in -3..3 do
                    for y in -3..3 do
                        for z in -3..3 do
                            if (drop=1 || x<=y+a) && (drop=2 || y<=z+b) then
                                yield x,y,z]
            let premises = [if drop<>1 then yield first
                            if drop<>2 then yield second]
            for order in [bounds::premises; List.rev (bounds::premises)] do
                let cond = String.concat " && " order
                for predicate,test in
                    [ $"x <= z + ({delta})", (fun x z -> x<=z+delta)
                      $"z + ({delta}) >= x", (fun x z -> x<=z+delta)
                      $"x < z + ({delta})", (fun x z -> x<z+delta)
                      $"not (z + ({delta}) < x)", (fun x z -> x<=z+delta) ] do
                    let table = [for x,y,z in inputs -> $"{x},{y},{z}",test x z]
                    check $"transitive {drop} {predicate}" table (source $"""let f (x: int) (y: int) (z: int) : int =
    require ({cond})
    prove ({predicate})
    0""" "0")

try
    boolean()
    arithmetic()
    transitive()
finally
    Directory.Delete(work,true)
for error in errors do eprintfn "%s" error
printfn "Finite models %d true, %d false, %d mixed. Checks %d passed, %d failed" trueCount falseCount mixedCount (checkedCount-errors.Count) errors.Count
exit (if errors.Count=0 then 0 else 1)
