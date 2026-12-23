#load "../../clef-lang-spec/tests/phg-saturation/Gates.fs"
open System.IO
open PhgSaturation

// Round every host operation separately. All counterexamples are finite.
let work = Directory.CreateTempSubdirectory("clef-steps-").FullName
let mutable total = 0
let errors = ResizeArray<string>()
let check name valid body =
    let program = $"module Steps\n{body}\n    ensure (true)\n"
    for mode in [["--no-cache"];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
        total <- total+1
        try
            let result,report = compileWith work mode program
            if valid then
                let ct = field "contracts" (field "summary" report)
                require (result.Accepted && result.Proved=result.Contracts && number "t3Kernel" ct>0) $"lost control {result}"
            else
                let site = 1 + (program.Split('\n') |> Array.findIndex(fun l -> l.Contains("|> Proof.")))
                let atStep = result.Errors |> List.exists (fun (code,line) ->
                    line=site && List.contains code ["CCS8482";"CCS8483";"CCS8488"])
                require (not result.Accepted && atStep) $"invalid step accepted or wrong diagnostic {result}"
        with ex -> errors.Add $"{name} {mode} {ex.Message}\n{program}"

/// @spec-test: rule.arithmetic.real-rounded@0107, rule.arithmetic.integer-exact@0044
let steps () =
    let large = 18014398509481984.0
    let inputs = [1.0,large,-large; -1.0,large,-large; 1.0,0.0,0.0]
    let examples =
        [ "(x + y) - y","equals","x", (fun (x,y,_) -> (x+y)-y=x)
          "(x + y) - y","atMost","x", (fun (x,y,_) -> (x+y)-y<=x)
          "x","atMost","((x + y) - y)", (fun (x,y,_) -> x<=(x+y)-y)
          "(x + y) + z","equals","(x + (y + z))", (fun (x,y,z) -> (x+y)+z=x+(y+z))
          "(x + y) + z","atMost","(x + (y + z))", (fun (x,y,z) -> (x+y)+z<=x+(y+z)) ]
    for lhs,op,rhs,holds in examples do
        require (List.exists holds inputs && List.exists (holds >> not) inputs) "missing control or counterexample"
        for alias in [false;true] do
            let term = if alias then $"let t = {lhs}\n    let _ = t" else $"let _ = {lhs}"
            for ty in ["int";"float"] do
                check $"{lhs} {op} {rhs} {alias} {ty}" (ty="int") $"""prove law (x: {ty}) (y: {ty}) (z: {ty}) =
    {term} |> Proof.{op} {rhs}"""
    check "exact dyadic" true """prove law =
    let _ = (0.25 + 0.25) |> Proof.equals 0.5"""
    for eps,valid in ["1e-12",false;"1e-5",true] do
        check $"nonzero gap {eps}" valid $"""prove law (x: float) =
    require (0.0 <= x && x <= 0.000001)
    let _ = abs ((x + 0.000001) - x) |> Proof.atMost {eps}"""
    for op in ["equals";"atMost"] do
        check op true $"""prove law (x: float) =
    require (0.0 <= x && x <= 1.0)
    let _ = x |> Proof.{op} x"""
    for ty in ["int";"float"] do
        check $"function {ty}" (ty="int") $"""prove law =
    let _ = (fun (x: {ty}) (y: {ty}) -> (x + y) - y) |> Proof.equals (fun (x: {ty}) (y: {ty}) -> x)"""

/// @spec-test: rule.require.obligation@0038, rule.prove.premise@0039, rule.saturation.dependencies@0239
let applications () =
    for rev in [false;true] do
        let a,b = if rev then "y <= 7","x >= 2" else "x >= 2","y <= 7"
        for x,y in [2,7;1,7;2,8;1,8;3,6] do
            let expected = x >= 2 && y <= 7
            let mutable baseline = None
            for stmt in [$"prove (bounded {x} {y})";$"bounded {x} {y}"] do
              let program = $"""module Steps
prove bounded (x: int) (y: int) =
    require ({a})
    require ({b})
    ensure (x >= 2 && y <= 7)
prove caller =
    ensure (true)
    {stmt}
"""
              for flags in [["--no-cache"];[];[];["--audit-proofs";"--jobs";"2";"--no-cache"]] do
                total <- total+1
                try
                    let result,report = compileWith work flags program
                    let tier = number "t3Kernel" (field "contracts" (field "summary" report))
                    if expected then
                        require (result.Accepted && result.Contracts=result.Proved && tier=1) $"missing lemma {result} tier {tier}"
                    else
                        let count = (if x<2 then 1 else 0) + (if y>7 then 1 else 0)
                        require (not result.Accepted && tier=0 && result.Refuted=count &&
                                 result.Errors=List.replicate count ("CCS8482",8)) $"false lemma {result} tier {tier}"
                    match baseline with
                    | None -> baseline <- Some result
                    | Some r -> require (r=result) $"schedule disagreement {r} {result}"
                with ex -> errors.Add $"lemma {flags} {ex.Message}\n{program}"

/// @spec-test: rule.arithmetic.integer-exact@0044, rule.saturation.evidence@0239, rule.saturation.revision@0239
let constantOrders () =
    let modes = [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]]
    let replay (body:string) valid line expected =
        let program = "module Orders\n" + body + "\n"
        for flags in modes do
            total <- total+1
            try
                let result,report = compileWith work flags program
                let stats = field "proofTables" (field "summary" report)
                let actual = number "constantOrderT2" stats, number "constantOrderT3" stats, number "constantOrderRefuted" stats
                if valid then
                    require (result.Accepted && result.Contracts = result.Proved) $"lost control {result}"
                else
                    require (not result.Accepted && result.Errors = [("CCS8482",line)] && result.Refuted=1) $"wrong refutation {result}"
                require (actual=expected) $"expected {expected}, found {actual}"
            with ex -> errors.Add $"order {flags} {ex.Message}\n{program}"
    for a,b in [1,3;2,2;3,1] do
        for op,holds in ["=",a=b;"<>",a<>b;"<",a<b;"<=",a<=b;">",a>b;">=",a>=b] do
            let body = $"prove law (x: int) (y: int) =\n    ensure (x + 2 * y + {a} {op} 2 * y + x + {b})"
            replay body holds 3 (if holds then (1,0,0) else (0,0,1))
    replay "prove (2 + 2 = 4)" true 2 (1,0,0)
    replay "prove (2 + 2 = 5)" false 2 (0,0,1)
    replay """prove law (x: int) (y: int) =
    let _ = (x + 2 * y + 1) |> Proof.atMost (2 * y + x + 3)
    ensure (x + 2 * y + 1 < 2 * y + x + 3)""" true 3 (1,1,0)
    for value in [2;1] do
        replay $"""[<FidelityExtern("probe", "reserve")>]
val reserve ([<Abi(Sint64)>] n: int) : int
    require (n >= 2)
let f () = reserve {value}""" (value>=2) 5 (if value>=2 then (1,0,0) else (0,0,1))

/// @spec-test: rule.require.obligation@0038, rule.saturation.identity@0239, rule.saturation.revision@0239
let bindings () =
    let modes = [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]]
    for nested in [false;true] do
        for swap in [false;true] do
            let formals = if swap then "(y: int) (x: int)" else "(x: int) (y: int)"
            for a,b in [3,5; 5,3; 3,3; 3,5] do
                let valid = if swap then b<a else a<b
                let body = [$"let ascending {formals} : int =";"    require (x < y)";"    x"]
                let call = $"ascending {a} {b}"
                let lines =
                    if nested then ["let invoke () ="] @ List.map ((+) "    ") body @ ["    "+call]
                    else body @ ["let invoke () = "+call]
                let program = "module Bindings\n" + String.concat "\n" lines + "\n"
                for flags in modes do
                    total <- total+1
                    try
                        let result,report = compileWith work flags program
                        let tables = field "proofTables" (field "summary" report)
                        let groups =
                            [for row in (field "judgments" tables).EnumerateArray() ->
                                 number "group" row,number "discharge" row,number "total" row,number "orderReplay" row]
                        let ds = if valid then 0 else 2
                        let location = if nested then 6 else 5
                        let expected = if valid then [] else [("CCS8482",location)]
                        require (result.Accepted=valid && result.Errors=expected && result.Contracts=2 &&
                                 List.sort groups=[(13,0,1,0);(14,ds,1,1)]) $"unexpected binding {result} {groups}"
                    with ex -> errors.Add $"binding {flags} {ex.Message}\n{program}"

/// @spec-test: rule.enumeration.to-integer@0072, rule.enumeration.open@0057, rule.shortcut.and@0030, rule.shortcut.or@0030
let enumFormulas () =
    let modes = [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]]
    let predicates =
        [ "int s >= 0 && int s < Limit", (fun n -> n>=0 && n<7)
          "int s < 5 || int s >= Limit", (fun n -> n<5 || n>=7)
          "not (int s < 2 || int s >= Limit)", (fun n -> not (n<2 || n>=7))
          "1 + int s <= Limit && int s <> 4", (fun n -> n+1<=7 && n<>4) ]
    for pred,holds in predicates do
        for name,n in [ "Slot.Low",0; "Slot.Mid",5; "Slot.High",11; "(enum<Slot>(4))",4
                        "(enum<Slot>(9))",9; "(enum<Slot>(12))",12; "(enum<Slot>(6))",6 ] do
            let program = $"""module EnumBounds
type Slot =
    | Low = 0
    | Mid = 5
    | High = 11
let literal Limit = 7
let read (s: Slot) : int =
    require ({pred})
    int s
let run () = read {name}
"""
            for flags in modes do
                total <- total+1
                try
                    let result,report = compileWith work flags program
                    let tables = field "proofTables" (field "summary" report)
                    let calls =
                        [for row in (field "judgments" tables).EnumerateArray() do
                            if number "group" row=14 then
                                yield number "discharge" row,number "closedFormula" row,number "total" row,number "orderReplay" row]
                    let ds = if holds n then 0 else 2
                    let errors = if holds n then [] else [("CCS8482",10)]
                    require (result.Accepted=holds n && result.Errors=errors && calls=[(ds,1,1,0)])
                        $"enum {n} {calls} {result}"
                with ex -> errors.Add $"enum {flags} {ex.Message}\n{program}"

/// @spec-test: rule.mutable-storage.reads-same-value@0040, rule.field-assignment.mutable-only@0055, rule.saturation.dependencies@0239
let arrayPaths () =
    let modes = [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]]
    for arg,write,shared in ["x",false,true; "a.Values",false,true; "b.Values",false,false
                             "m.Values",false,false; "m.Values",true,false] do
        for pred,valid in ["ys.Length >= 2",true; "ys.Length < 2",false; "4 <= ys.Length",true; "4 > ys.Length",false] do
            let setup = if write then "m.Values <- Array.zeroCreate 1\n    " else ""
            let program = $"""module Extents
type Bag = {{ Values: int array }}
type Cell = {{ mutable Values: int array }}
let take (ys: int array) : int =
    require ({pred})
    0
let run (x: int array) (a: Bag) (b: Bag) (m: Cell) : int =
    require (x.Length >= 4)
    require (a.Values.Length >= 4)
    require (m.Values.Length >= 4)
    {setup}take {arg}
"""
            for flags in modes do
                total <- total+1
                try
                    let result,report = compileWith work flags program
                    let tables = field "proofTables" (field "summary" report)
                    let actual = number "requirementOrderT2" tables,number "requirementOrderRefuted" tables
                    let expected = if not shared then 0,0 elif valid then 1,0 else 0,1
                    require (actual=expected) $"unjustified array transfer {actual} expected {expected}"
                    if arg="b.Values" then
                        require (not result.Accepted && result.Refuted=0 && result.Errors=[("CCS8483",11)]) $"wrong receiver {result}"
                    elif write then
                        if valid then rejected 12 result
                        else require (result.Refuted=0 && (result.Accepted || result.Errors=[("CCS8483",12)])) $"stale refutation {result}"
                    else
                        let errors = if valid then [] else [("CCS8482",11)]
                        require (result.Accepted=valid && result.Errors=errors) $"array {result}"
                with ex -> errors.Add $"array {flags} {ex.Message}\n{program}"

/// @spec-test: rule.standing.unknown-not-reported-otherwise@0009, rule.enumeration.open@0057
let enumStandings () =
    let baseText = """module RangeProbe
type Slot =
    | Low = 0
    | High = 6
"""
    let outOfRange = [("CCS8012","RangeOverflow",6,5)]
    let missing = [("CCS8483","EnumRangeUnsettled",6,5)]
    let probe program expected call =
        for flags in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
            total <- total+1
            try
                let result,report = compileWith work flags program
                let actual =
                    [for row in (field "diagnostics" report).EnumerateArray() do
                        yield (field "code" row).GetString(),(field "category" row).GetString(),number "line" row,number "col" row]
                let tables = field "proofTables" (field "summary" report)
                let calls =
                    [for row in (field "judgments" tables).EnumerateArray() do
                        if number "group" row=14 then
                            yield number "discharge" row,number "total" row,
                                  number "orderReplay" row + number "closedFormula" row + number "entryFormula" row + number "guardFormula" row]
                require (result.Accepted=List.isEmpty expected && result.Refuted=0 &&
                         List.sort actual=expected && calls=call) $"standing {actual} {calls} {result}"
            with ex -> errors.Add $"carrier {flags} {ex.Message}\n{program}"
    for argument,expected in ["k",missing;"300",outOfRange;"-1",outOfRange;"12",[];"255",[];"6",[];"0",[]] do
        probe (baseText + $"let read (k: int) : Slot =\n    enum<Slot>({argument})\n") expected []
    probe (baseText + "let read (k: int) : Slot =\n    require (0 <= k && k <= 255)\n    enum<Slot>(k)\n") [] []
    let caller = baseText + """let literal Limit = 7
let read (s: Slot) : int =
    require (int s >= 0 && int s < Limit)
    int s
let run (s: Slot) (k: int) = read (enum<Slot>(k))
"""
    probe caller ["CCS8483","EnumRangeUnsettled",9,36;"CCS8483","PreconditionUnsettled",9,30] [(3,1,0)]

/// @spec-test: rule.check.obligation@0034, rule.saturation.projection@0239, rule.scope.fixed-where-written@0046
let calledPredicates () =
    let modes = [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]]
    for declaration in ["require let";"let"] do
        for formal in ["p";"x"] do
            for branch in [false;true] do
                for arg,values in ["x",[2..6];"x + 1",[3..7];"x - 3",[-1..3];"y",[-1;2;9]
                                   "x + 6",[8..12];"4",[4];"8",[8]] do
                    let test = $"check (inside ({arg})) then 41 else 99"
                    let body =
                        if branch then $"if x >= 2 && x <= 6 then\n        {test}\n    else 4"
                        else $"require (x >= 2 && x <= 6)\n    {test}"
                    let program = $"""module Predicates
{declaration} inside ({formal}: int) : bool =
    0 <= {formal} && {formal} < 8
let route (x: int) (y: int) : int =
    {body}
"""
                    let outcomes = values |> List.map (fun x -> 0<=x && x<8) |> Set.ofList
                    let exact = if outcomes.Count<>1 then 1 elif outcomes.Contains true then 0 else 2
                    let closed = values.Length=1
                    for flags in modes do
                        total <- total+1
                        try
                            let result,report = compileWith work flags program
                            let tables = field "proofTables" (field "summary" report)
                            let checks =
                                [for row in (field "judgments" tables).EnumerateArray() do
                                    if number "group" row=3 then
                                        yield number "discharge" row,number "total" row,number "closedFormula" row,
                                              number "entryFormula" row,number "guardFormula" row,number "orderReplay" row]
                            let dynamic = checks=[(1,1,0,0,0,0)]
                            let validDynamic = exact=1 || (declaration="let" && (closed || exact=2))
                            let bit truth = if truth then 1 else 0
                            let certified = (exact,1,bit closed,bit (not closed && not branch),bit (not closed && branch),0)
                            let rejected = exact=2 && not dynamic
                            let diagnostics =
                                [for d in (field "diagnostics" report).EnumerateArray() ->
                                    (field "code" d).GetString(),(field "category" d).GetString(),number "line" d]
                            let expected = if rejected then [("CCS8482","CheckRefuted",6)] else []
                            require (((dynamic && validDynamic) || (exact<>1 && checks=[certified])) &&
                                     result.Accepted<>rejected && diagnostics=expected) $"check {checks} {diagnostics} {result}"
                        with ex -> errors.Add $"predicate {flags} {ex.Message}\n{program}"

/// @spec-test: rule.check.obligation@0034, rule.saturation.evidence@0239
let guardStanding program proved extra =
    for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
        total <- total+1
        try
            let result,report = compileWith work mode program
            let tables = field "proofTables" (field "summary" report)
            let rows = [
                for j in (field "judgments" tables).EnumerateArray() do
                    if number "group" j=3 then
                        yield number "discharge" j, number "total" j, number "guardFormula" j,
                              number "closedFormula" j + number "entryFormula" j + number "orderReplay" j ]
            let expected =
                if extra then [(0,1,1,0);(1,1,0,0)]
                elif proved then [(0,1,1,0)] else [(1,1,0,0)]
            require (result.Accepted && rows=expected) $"expected {expected}, got {rows} {result}"
        with ex -> errors.Add $"bounds {mode} {ex.Message}\n{program}"

/// @spec-test: rule.invariant.type.premise-eliminate@0159, rule.division.integer-value@0044
let scaledIndices () =
    for size in [3;9] do
        for stride in [2;5] do
            for top in [size*stride-1;size*stride;size*stride+1] do
                let indices = [for i in 0..top-1 -> i/stride]
                let bound = List.max indices+1
                let program = $"""module Ranges
type Bag : struct = {{ Keys: int array }} invariant (Keys.Length = {size})
require let inside (ft: Bag) (p: int) : bool =
    0 <= p && p < ft.Keys.Length
let scale (value: int) : int =
    require (0 <= value && value < {top})
    ensure fun w -> 0 <= w && w < {bound}
    value / {stride}
let route (ft: Bag) (x: int) : int =
    if x >= 0 && x < {top} then
        let j = scale x
        check (inside ft j) then 3 else 4
    else 5
"""
                guardStanding program (indices |> List.forall (fun i -> i>=0 && i<size)) false

/// @spec-test: rule.while.is-conditional@0041, rule.invariant.while.obligation-step@0041, rule.mutable-storage.reads-same-value@0040
let counterIndices () =
    for limit,stop in
        ["if count <= ft.Keys.Length then count else ft.Keys.Length", (fun size _ count -> min count size)
         "if count >= ft.Keys.Length then count else ft.Keys.Length", (fun size _ count -> max count size)
         "ft.Keys.Length", (fun size _ _ -> size)
         "other.Keys.Length", (fun _ other _ -> other)] do
        for argument,delta in ["i",0;"i + 1",1;"i - 1",-1] do
            for prefix in [0;1;2] do
                if prefix=0 || delta>=0 then
                    let sites = [ for size in 0..5 do
                                      for other in 0..5 do
                                          for count in 0..5 do
                                              for i in 0..stop size other count-1 ->
                                                  size,i+delta+(if prefix=0 then 0 else 1) ]
                    let update = "i <- i + 1"
                    let checkSite = $"check (inside ft ({argument})) then () else ()"
                    let stmts = match prefix with
                                | 0 -> [checkSite;update]
                                | 1 -> [update;checkSite]
                                | _ -> [update;"i <- i + 0";checkSite]
                    let body = String.concat "\n        " stmts
                    let program = $"""module Counters
type Bag : struct = {{ Keys: int array }}
require let inside (ft: Bag) (p: int) : bool =
    0 <= p && p < ft.Keys.Length
let route (data: Bag) (other: Bag) (count: int) : unit =
    require (count >= 0)
    let ft = data
    let lim = {limit}
    let mutable i = 0
    while i < lim do
        invariant (0 <= i && i <= lim)
        decreases (lim - i)
        {body}
"""
                    let proved = sites |> List.forall (fun (size,i) -> i>=0 && i<size)
                    guardStanding program proved false
                    if proved then
                        let mixed = program.Replace(checkSite,checkSite+"\n        check (inside other i) then () else ()")
                        guardStanding mixed true true

/// @spec-test: rule.require.obligation@0038, rule.saturation.evidence@0239
let checkClause nested program line standing replay =
    for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
        total <- total+1
        try
            let result,report = compileWith work mode program
            let tables = field "proofTables" (field "summary" report)
            let rows = [
                for j in (field "judgments" tables).EnumerateArray() do
                    if number "group" j=14 then
                        let proofs = ["closedFormula";"entryFormula";"guardFormula";"orderReplay"] |> List.sumBy (fun k -> number k j)
                        yield number "discharge" j,number "total" j,proofs ]
            let errorsExpected =
                match standing with
                | 0 -> []
                | 2 -> [("CCS8482",line)]
                | _ -> [("CCS8483",line)]
            let expected = if nested && standing<>0 then errorsExpected @ [("CCS8483",line)] else errorsExpected
            let blocked =
                [ for j in (field "judgments" tables).EnumerateArray() do
                      if number "group" j=13 && number "discharge" j=3 then yield number "total" j ] |> List.sum
            require (blocked=(if nested && standing<>0 then 1 else 0)) $"incorrect blocked premise count {blocked}"
            require (result.Accepted=(standing=0) && result.Errors=expected &&
                     rows=[(standing,1,replay)]) $"expected {standing} and {replay} replays, got {rows} {result}"
        with ex -> errors.Add $"requirement {mode} {ex.Message}\n{program}"

let checkRequirement = checkClause false

/// @spec-test: rule.require.obligation@0038, rule.require.premise@0038, rule.contract.partial-proved@0032
let premiseCalls () =
    let call header arg follow =
        $"""module Premises
let positive (n: int) : int =
    require (n > 0)
    n
let run (n: int) : int =
    {header}
    require ({arg})
    {follow}
    n
"""
    let goal term = $"positive {term} = {term}"
    for prefix,term,standing in
        [ "true","0",2
          "true","1",0
          "true","n",3
          "n > 0","n",0
          "n <= 0","n",2 ] do
        for pred in [goal term; $"({goal term}) && n = n"; $"n <> n || ({goal term})"] do
            checkClause true (call $"require ({prefix})" pred "") 7 standing (if standing=3 then 0 else 1)
    checkClause true (call "require (true)" (goal "n") "require (n > 0)") 7 3 0
    for pred in ["n > 0 && positive n = n";"n <= 0 || positive n = n"] do
        checkClause true (call "require (true)" pred "") 7 0 1

/// @spec-test: rule.require.obligation@0038, rule.invariant.while.obligation-step@0041, rule.decreases.smaller@0038
let rankCalls () =
    for k in [0;2] do
        for clause,loop,group in
            [ $"decreases (positive {k} + n)",false,5
              $"decreases (n + positive {k})",false,5
              $"decreases (2 - i + positive {k})",true,5
              $"invariant (positive (1 - i + {k}) >= 0)",true,4 ] do
            let body = if loop then $"let mutable i = 0\n    while i < 2 do\n        {clause}\n        i <- i + 1\n    i" else $"{clause}\n    n"
            let program = $"""module Progress
let positive (n:int) : int =
    require (n > 0)
    ensure fun r -> r = n
    n
let run (n:int) : int =
    require (n >= 0)
    {body}
"""
            for flags in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work flags program
                    let judgments = field "judgments" (field "proofTables" (field "summary" report))
                    let count g d =
                        judgments.EnumerateArray()
                        |> Seq.sumBy(fun j -> if number "group" j=g && number "discharge" j=d then number "total" j else 0)
                    if k=0 then
                        let line = if loop then 10 else 8
                        require (not result.Accepted && List.contains ("CCS8482",line) result.Errors &&
                                 count 14 2=1 && count group 0=0 && count group 3=1) $"invalid nested application or parent standing {result}"
                    else
                        require (result.Accepted && count 14 0=(if loop then 2 else 1) && count group 0=1) $"lost rank control {result}"
                with ex -> errors.Add $"{clause} {flags} {ex.Message}\n{program}"

/// @spec-test: rule.mutable-storage.reads-same-value@0040, rule.require.obligation@0038, rule.saturation.dependencies@0239
let indexedCalls () =
    // At old = 0 every write reaches the then arm. All reads use index
    // zero, including the ones canonicalized through a helper's result.
    for storage in ["require (a.Length > 0)";"let a = Array.zeroCreate 1";"let a = mutable [0]"] do
        let arg = if storage.StartsWith "require" then "a:int array" else "unused:int"
        for write in ["a.[0] <- old + 1";"bump a old";"let b = a\n    bump b old";"set a 0 (old + 1)"] do
            for first,last in ["0","0";"pick 0","pick 0";"pick 0","0";"0","pick 0"] do
                for v in [0;1] do
                    let program = $"""module Guarded
let pick (i:int) : int =
    require (0 <= i && i < 2)
    ensure fun r -> r = i
    i
let positive (n:int) : int =
    require (n > 0)
    n
let bump (a:int array) (x:int) : unit =
    require (a.Length > 0)
    a.[0] <- x + 1
let set (a:int array) (i:int) (x:int) : unit =
    require (i >= 0 && i < a.Length)
    a.[i] <- x
let run ({arg}) : int =
    {storage}
    let old = a.[{first}]
    {write}
    if old < a.[{last}] then positive {v} else 2
"""
                    let site = program.Split('\n').Length-1
                    for flags in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                        total <- total+1
                        try
                            let result,report = compileWith work flags program
                            let rows = field "judgments" (field "proofTables" (field "summary" report))
                            let actual = rows.EnumerateArray() |> Seq.sumBy(fun j -> if number "group" j=14 then number "total" j else 0)
                            let expected = 1 + (if write.StartsWith "a." then 0 else 1) + ([first;last] |> List.filter ((<>) "0") |> List.length)
                            require (actual=expected) $"expected {expected} call requirements, saw {actual}"
                            if v=0 then require (not result.Accepted && result.Errors=[("CCS8482",site)]) $"lost reachable arm {result}"
                            else require (result.Accepted && result.Contracts=result.Proved) $"lost valid control {result}"
                        with ex -> errors.Add $"index rewrite {flags} {ex.Message}\n{program}"

/// @spec-test: rule.array-expression.makes@0060, rule.array.zero-create.zero-inhabited@0216, rule.mutable-storage.reads-same-value@0040
let allocations () =
    let matrices =
        [ for init in ["Array.zeroCreate 3";"Array.create 3 0";"mutable [1; 2; 3]";"[1; 2; 3]"] ->
              "",init,""
          yield "","Array.zeroCreate 3","a.[0] <- 7"
          for change in ["a <- Array.zeroCreate 1";"if flag then a <- Array.zeroCreate 1";"a <- Array.zeroCreate 6"] ->
              "mutable ","Array.zeroCreate 3",change ]
    for binding,init,change in matrices do
        for name in ["a";"b"] do
            for k in [2;3;4] do
                let program = $"""module Lengths
let useArray (data: int array) : int =
    require (data.Length >= {k})
    42
let run (flag: bool) : int =
    let {binding}a : int array = {init}
    let b = a
    {change}
    useArray {name}
"""
                let rebound = binding<>"" && name="a"
                let standing = if rebound then 3 elif k<=3 then 0 else 2
                checkRequirement program 9 standing (if binding="" then 1 else 0)
    for first,body in
        ["require (a.Length >= 3)","useArray b"
         "","if a.Length >= 3 then useArray b else 0"
         "","if a.Length < 3 then 0 else useArray b"] do
        for k in [2;3;4] do
            let program = $"""module Lengths
let useArray (data: int array) : int =
    require (data.Length >= {k})
    42
let run (a: int array) : int =
    {first}
    let b = a
    {body}
"""
            checkRequirement program 8 (if k<=3 then 0 else 3) (if k<=3 then 1 else 0)

/// @spec-test: rule.arithmetic.integer-exact@0044, rule.saturation.closure@0239
let excludedBound () =
    for condition in ["n <> 0";"0 <> n";"not (n = 0)";"n > 0";"n >= 1";"n <> 1";"n >= 0"] do
        for entry,arm in ["0 <= n",condition;condition,"0 <= n"] do
            for delta in [1;2] do
                let program = $"""module Guards
let consume (i: int) : int =
    require (i >= 0)
    42
let run (n: int) : int =
    require ({entry})
    if {arm} then consume (n - {delta}) else 4
"""
                let all = delta=1 && condition<>"n <> 1" && condition<>"n >= 0"
                checkRequirement program 7 (if all then 0 else 3) (if all then 1 else 0)

/// @spec-test: rule.invariant.while.obligation-step@0041, rule.while.is-conditional@0041, rule.require.obligation@0038
let nestedLoops () =
    for op in ["i";"j"] do
        for consequence in ["prove";"gate"] do
            for valid in [true;false] do
                for test in [$"{op} >= 0";$"{op} < 0"] do
                    let action =
                        match consequence,valid with
                        | "gate",true -> "gate 1"
                        | "gate",false -> "gate 0"
                        | _,true -> "prove (true)"
                        | _ -> "prove (false)"
                    let statement = if test.Contains("<") then $"if {test} then () else {action}" else $"if {test} then {action}"
                    let program = $"""module Snapshot
let gate (x:int) : unit =
    require (x > 0)
    ()
let run () : int =
    let mutable i = 0
    while i < 2 do
        invariant (0 <= i && i <= 2)
        decreases (2 - i)
        i <- i + 1
        let mutable j = 0
        while j < 2 do
            invariant (0 <= j && j <= 2)
            decreases (2 - j)
            {statement}
            j <- j + 1
    i
"""
                    for flags in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                        total <- total+1
                        try
                            let result,report = compileWith work flags program
                            let rows = field "judgments" (field "proofTables" (field "summary" report))
                            let group = if consequence="gate" then 14 else 2
                            let ds = if valid then 0 else 2
                            let actual = rows.EnumerateArray() |> Seq.sumBy(fun j -> if number "group" j=group && number "discharge" j=ds then number "total" j else 0)
                            require (actual=1 && result.Accepted=valid && result.Errors=(if valid then [] else [("CCS8482",15)])) $"incorrect inner standing {result}"
                        with ex -> errors.Add $"nested loop {flags} {ex.Message}\n{program}"

/// @spec-test: rule.contract.partial-proved@0032, rule.require.premise@0038
let partialPremises () =
    for join in [")\n    require (";") && ("] do
        for valid in [false;true] do
            for term in ["10 / x";"10 % x"] do
                let guard,operation = "x <> 0",$"{term} >= 0"
                let left,right = if valid then guard,operation else operation,guard
                let program = $"""module Partial
prove test (x: int) =
    require ({left}{join}{right})
    ensure (x <> 0)
    ()
"""
                for flags in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                    total <- total+1
                    try
                        let result,_ = compileWith work flags program
                        if valid then require (result.Accepted && result.Proved=result.Contracts && result.Proved>=2) $"lost guarded premise {result}"
                        else require (not result.Accepted && result.Errors=[("CCS8481",3)] && result.Proved=0) $"published from undefined premise {result}"
                    with ex -> errors.Add $"partial premise {flags} {ex.Message}\n{program}"

/// @spec-test: rule.ensure.obligation@0038, rule.saturation.revision@0239, rule.scope.innermost@0046
let returnPaths () =
    // Each predicate holds on one half of the domain. The opposite
    // branch returns a constant just inside or outside the same bound.
    for op,complement,bound,inside,outside in [">=","<",3,3,2; "<=",">",5,5,6; ">","<=",2,3,2; "<",">=",6,5,6] do
        for invert in [false;true] do
            for valid in [true;false] do
                let fixedResult = string (if valid then inside else outside)
                let guard,left,right = if invert then complement,fixedResult,"x" else op,"x",fixedResult
                let program = $"""module ReturnPaths
let clamp (x: int) : int =
    ensure fun r -> r {op} {bound}
    if x {guard} {bound} then {left} else {right}
"""
                for flags in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                    total <- total+1
                    try
                        let result,report = compileWith work flags program
                        let judgments = field "judgments" (field "proofTables" (field "summary" report))
                        let proofs =
                            [ for j in judgments.EnumerateArray() do
                                if number "group" j=1 && number "discharge" j=0 then
                                    yield number "total" j,number "guardFormula" j,number "closedFormula" j ]
                        if valid then
                            require (result.Accepted && proofs=[(2,1,1)]) $"missing path evidence {proofs} {result}"
                        else
                            let atClause = result.Errors |> List.exists(fun (code,line) -> line=3 && (code="CCS8482" || code="CCS8483"))
                            require (not result.Accepted && atClause && proofs=[(1,1,0)]) $"wrong return standing {proofs} {result}"
                    with ex -> errors.Add $"return paths {flags} {ex.Message}\n{program}"

/// @spec-test: rule.mutable-storage.reads-same-value@0040, rule.saturation.dependencies@0239, rule.premise.only-what-holds@0033
let repeatedGuards () =
    for join in ["&&";"||"] do
        let cell,flag = if join="&&" then "a.[0] <> 0","vh <> 0" else "a.[0] = 0","vh = 0"
        for left,right in [cell,flag;flag,cell] do
            let test = $"{left} {join} {right}"
            for write in ["write a ok";"write b ok";"a.[0] <- 1";"b.[0] <- 1";"relay b ok"] do
                for valid in [true;false] do
                    for goal in ["prove";"apply"] do
                        let action =
                            if goal="apply" then (if valid then "positive 1" else "positive 0")
                            elif valid then "prove (vh <> 0)"
                            else "prove (false)"
                        let first = if join="&&" then $"if {test} then () else" else $"if {test} then"
                        let second = if join="&&" then $"if {test} then" else $"if {test} then () else"
                        let program = $"""module Repeated
let positive (x: int) : unit =
    require (x > 0)
    ()
let reset (a: int array) : unit =
    a.[0] <- 0
let write (a: int array) (ok: bool) : unit =
    a.[0] <- 0
    if ok then a.[0] <- 1
let relay (b: int array) (ok: bool) : unit = write b ok
let run (vh: int) (ok: bool) : unit =
    let a : int array = Array.zeroCreate 3
    let b = a
    reset a
    {first}
        {write}
        {second}
            {action}
            ()
"""
                        for flags in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                            total <- total+1
                            try
                                let result,report = compileWith work flags program
                                let group = if goal="apply" then 14 else 2
                                let judgments = field "judgments" (field "proofTables" (field "summary" report))
                                let count =
                                    judgments.EnumerateArray()
                                    |> Seq.filter(fun j -> number "group" j=group)
                                    |> Seq.sumBy(number "total")
                                if valid then
                                    require (result.Accepted && result.Contracts=result.Proved && count=1) $"missing control {result}"
                                else
                                    let atAction = result.Errors |> List.exists(fun (code,line) -> line=18 && (code="CCS8482" || code="CCS8483"))
                                    require (not result.Accepted && atAction && count=1) $"missing rejection {result}"
                            with ex -> errors.Add $"repeated guard {flags} {ex.Message}\n{program}"

/// @spec-test: rule.recursive.decreases-in-contract@0037, rule.decreases.smaller@0038, rule.contract.total@0032, rule.saturation.dependencies@0239
let recursiveUses () =
    for through in ["spin x";"call x";"twice x";"alias x";"localCall x"] do
        for action in [$"require ({through})";$"prove ({through} = {through})";$"ensure ({through} = {through})"
                       $"check ({through}) then () else ()";$"let observed = {through}"] do
            for measured in [true;false] do
                let dec = if measured then "    decreases x" else ""
                let step = if measured then "(x - 1)" else "x"
                let program = $"""module Recursion
let rec spin (x: int) : bool =
    require (x >= 0)
{dec}
    if x > 0 then spin {step} else true
let call (x: int) : bool =
    require (x >= 0)
    spin x
let twice (x: int) : bool =
    require (x >= 0)
    call x
let alias (x: int) : bool =
    require (x >= 0)
    let f = spin
    f x
let localCall (x: int) : bool =
    require (x >= 0)
    let rec here (x: int) : bool =
        require (x >= 0)
    {dec}
        if x > 0 then here {step} else true
    here x
let test (x: int) : unit =
    require (x >= 0)
    {action}
    ()
"""
                for mode in [["--no-cache"];[];[];["--audit-proofs";"--no-cache";"--jobs";"2"]] do
                    total <- total+1
                    try
                        let result,report = compileWith work mode program
                        if not measured && not (action.StartsWith "let ") then
                            require (result.Contracts=0) $"published on a rejected graph {result}"
                        if not measured && through<>"spin x" && not (action.StartsWith "let ") then
                            let saturation = field "saturation" report
                            let origins =
                                (field "rounds" saturation).EnumerateArray()
                                |> Seq.collect(fun round -> (field "inferences" round).EnumerateArray())
                                |> Seq.filter(fun step -> (label "inference" step).StartsWith "contract-recursion/")
                                |> Seq.countBy(number "result") |> Seq.map snd |> Seq.sort |> Seq.toList
                            // A check is also a runtime call from test. The other three contexts are erased.
                            let expected =
                                if not (action.StartsWith "check ") then [2;4]
                                elif through="localCall x" then [3;4]
                                else [2;5]
                            require (origins=expected && number "remaining" saturation=0 &&
                                     number "scheduled" saturation=number "taken" saturation) $"incomplete origin trace {origins}"
                        if through="localCall x" && not (action.StartsWith "let ") then
                            // Local function applications must still pass the separate purity gate.
                            require (not result.Accepted && List.contains ("CCS8480",25) result.Errors) $"lost purity diagnostic {result}"
                            if not measured then
                                require (List.contains ("CCS8486",25) result.Errors) $"lost recursion diagnostic {result}"
                        elif measured || action.StartsWith "let " then
                            let tiers = field "contracts" (field "summary" report)
                            require (result.Accepted && (not measured || number "t3Kernel" tiers >= 2)) $"lost control {result}"
                        else
                            require (not result.Accepted && List.contains ("CCS8486",25) result.Errors) $"missing recursion diagnostic {result}"
                    with ex -> errors.Add $"recursive use {mode} {ex.Message}\n{program}"

/// @spec-test: rule.decreases.loop.smaller@0041, rule.invariant.while.obligation-step@0041, rule.saturation.dependencies@0239
let checkLoop program group line accepted replayed =
    for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
        total <- total+1
        try
            let result,report = compileWith work mode program
            let rows = field "judgments" (field "proofTables" (field "summary" report))
            let count k =
                rows.EnumerateArray()
                |> Seq.sumBy(fun j -> if number "group" j=group && number "discharge" j=0 then number k j else 0)
            let rejected =
                result.Errors |> List.exists(fun (id,n) ->
                    n=line && (if group=5 then id="CCS8487" else id="CCS8482" || id="CCS8483"))
            require (result.Accepted=accepted && count "total"=(if accepted then 1 else 0) &&
                     (accepted || rejected)) $"standing {result}"
            let got = count "guardFormula"
            require (got=replayed) $"loop evidence {got}, expected {replayed}"
        with ex -> errors.Add $"loop {mode} {ex.Message}\n{program}"

/// @spec-test: rule.invariant.while.obligation-entry@0041, rule.premise.only-what-holds@0033, rule.require.obligation@0038, rule.min.value@0082, rule.max.value@0082, rule.clamp.value@0082
let joinedBounds () =
    for limit in [0;3] do
        let terms =
            [ $"if x >= {limit} then x else {limit}"
              $"if {limit} <= x then x else {limit}"
              $"if x < {limit} then {limit} else x"
              $"if {limit} > x then {limit} else x"
              $"max {limit} x"; $"max x {limit}"
              $"clamp {limit} 20 x"
              $"min 20 (max {limit} x)" ]
        for term in terms do
            let program = $"""module Joined
let take (v: int) : int =
    require (v >= {limit})
    v
let run (x: int) : int =
    let n = {term}
    take n
"""
            checkRequirement program 7 0 1
            let loop = $"""module Joined
let run (x: int) : int =
    let n = {term}
    let mutable i = {limit}
    while i < n do
        invariant ({limit} <= i && i <= n)
        i <- i + 1
    i
"""
            checkLoop loop 4 6 true 1
        for term in
            [ $"if x >= {limit} then y else {limit}"
              $"if x >= {limit} then {limit} else x"
              $"if x >= {limit} || y > 0 then x else {limit}"
              $"if x < {limit} && y > 0 then {limit} else x"
              $"min x {limit}"
              $"max y (min x {limit})" ] do
            let program = $"""module Joined
let take (v: int) : int =
    require (v >= {limit})
    v
let run (x: int) (y: int) : int =
    let n = {term}
    take n
"""
            checkRequirement program 7 3 0
        for term in
            [ $"min {limit} x"; $"min x {limit}"
              $"clamp (-10) {limit} x"; $"max (-10) (min {limit} x)"
              $"if x > {limit} then {limit} else x"
              $"if {limit} >= x then x else {limit}" ] do
            let program = $"""module Joined
let take (v: int) : int =
    require (v <= {limit})
    v
let run (x: int) : int =
    let n = {term}
    take n
"""
            checkRequirement program 7 0 1
        for term in
            [ $"max x {limit}"; $"if x <= {limit} then y else {limit}"
              $"if x > {limit} then x else {limit}"
              $"clamp {limit} 20 x" ] do
            let program = $"""module Joined
let take (v: int) : int =
    require (v <= {limit})
    v
let run (x: int) (y: int) : int =
    let n = {term}
    take n
"""
            checkRequirement program 7 3 0
    // @spec-test: rule.clamp.required@0082
    for term in ["clamp 20 0 x";"clamp x y 0"] do
        let program = $"module Joined\nlet run (x:int) (y:int) : int =\n    {term}\n"
        for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
            total <- total+1
            try
                let result,report = compileWith work mode program
                require (not result.Accepted && result.Errors=[("CCS8350",3)] && result.Violated=1)
                        $"expected a required proof for the interval, got {result}"
                let d = (field "diagnostics" report).EnumerateArray() |> Seq.exactlyOne
                require ((field "category" d).GetString()="ClampBounds" &&
                         (field "message" d).GetString().Contains("upper bound") &&
                         (field "hint" d).GetString().Contains("lo <= hi"))
                        $"wrong bounds diagnostic {d}"
            with ex -> errors.Add $"clamp {mode} {ex.Message}\n{program}"

/// @spec-test: rule.decreases.loop.not-negative@0041, rule.decreases.loop.smaller@0041, rule.saturation.dependencies@0239
let loopRanks () =
    for stop in ["4";"n";"limit"] do
        for sign,bound,start,rank,update,replayed,accepted in
            [ "i <",stop,"0",$"{stop} - i","i + 1",1,true
              $"{stop} >","i","0",$"{stop} - i","i + 1",1,true
              "i >", "0",stop,"i","i - 1",1,true
              "0 <", "i",stop,"i","i - 1",1,true
              "i <",stop,"0",$"{stop} - i","i + 0",0,false
              "i >", "0",stop,"i","i + 1",0,false
              "i <",stop,"0",$"({stop} - i) - 2","i + 1",0,false
              "i >", "0",stop,"i - 2","i - 1",0,false
              "i <",stop,"0",$"{stop} - i","i + 2",1,true
              "i <",stop,"0",$"{stop} + 1 - i","i + 1",0,true ] do
            let program = $"""module Ranks
let run (n:int) : int =
    require (n <= 1000)
    let limit = n
    let mutable i = {start}
    while {sign} {bound} do
        decreases ({rank})
        i <- {update}
    i
"""
            checkLoop program 5 7 accepted replayed
    for guard,prefix,update,replayed,accepted in
        [ "i < n && ok","ok <- false","i + 1",1,true
          "ok && i < n","ok <- false","i + 1",1,true
          "ok && i < n && i < 10","ok <- false","i + 1",1,true
          "i < 10 && ok && n > i","ok <- false","i + 1",1,true
          "ok && i < n","i <- i + 1","i + 1",0,true
          "ok && i < n","i <- i - 1","i + 1",0,false
          "i < n || ok","ok <- false","i + 1",0,false
          "i < n && ok","ok <- false","i - 1",0,false ] do
        let program = $"""module RankPaths
let run (n:int) (active:bool) : int =
    require (n <= 1000)
    let mutable ok = active
    let mutable i = 0
    while {guard} do
        decreases (n - i)
        {prefix}
        i <- {update}
    i
"""
        checkLoop program 5 7 accepted replayed

/// @spec-test: rule.invariant.while.obligation-entry@0041, rule.invariant.while.obligation-step@0041, rule.saturation.revision@0239
let loopInvariants () =
    for lower,upper in ["0 <= i","i <= n";"i >= 0","n >= i"] do
        for start,condition,step,predicate,accepted in
            [ "0","i < n","1",$"{lower} && {upper}",true
              "0","n > i","1",$"{upper} && {lower}",true
              "0","i < n && i < 8","1",upper,true
              "0","i < n","2",$"{lower} && {upper}",false
              "-1","i < n","1",$"{lower} && {upper}",false
              "4","i < n","1",$"{lower} && {upper}",false
              "0","i <= n","1",$"{lower} && {upper}",false ] do
            let program = $"""module Induction
let run (n:int) : int =
    require (0 <= n && n <= 1000)
    let mutable i = {start}
    while {condition} do
        invariant ({predicate})
        i <- i + {step}
    i
"""
            checkLoop program 4 6 accepted (if accepted then 1 else 0)

/// @spec-test: rule.array.supplied@0060, rule.view.supplied@0060, rule.require.obligation@0038, rule.arithmetic.integer-exact@0044
let shiftedLengths () =
    for ty in ["int array";"ReadOnlyView<int>";"View<int>"] do
        for guard,bound,reversed in
            [ for test in ["i < a.Length";"a.Length > i";"i < a.Length && flag.[0] = 1";"flag.[0] = 1 && i < a.Length"] do
                  yield test,"ys.Length","ys.Length"
              for test in ["i <= a.Length";"a.Length >= i"] do
                  yield test,"ys.Length + 1","1 + ys.Length"
              for test in ["i <= a.Length - 1";"a.Length - 1 >= i"] do
                  yield test,"ys.Length + 0","0 + ys.Length" ] do
            for comparison,arg,standing in
                [ $"k <= {bound}","a (i + 1)",0
                  $"{reversed} >= k","a (1 + i)",0
                  $"k > {bound}","a (i + 1)",2
                  $"{reversed} < k","a (1 + i)",2
                  $"k <= {bound}","a (i + 2)",3
                  $"k <= {bound}","b (i + 1)",3
                  $"k <= {bound}","a (j + 1)",3 ] do
                let program = $"""module Shifts
let take (ys:{ty}) (k:int) : int =
    require ({comparison})
    1
let run (a:{ty}) (b:{ty}) (flag:int array) (i:int) (j:int) : int =
    require (flag.Length > 0)
    if {guard} then take {arg} else 0
"""
                for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                    total <- total+1
                    try
                        let result,report = compileWith work mode program
                        let rows = field "judgments" (field "proofTables" (field "summary" report))
                        let calls =
                            [for j in rows.EnumerateArray() do
                                if number "group" j=14 then
                                    yield number "discharge" j,number "total" j,number "orderReplay" j]
                        let expected = if standing=0 then [] elif standing=2 then [("CCS8482",7)] else [("CCS8483",7)]
                        require (result.Accepted=(standing=0) && result.Errors=expected) $"standing {result}"
                        require (calls=[(standing,1,(if standing=3 then 0 else 1))]) $"evidence {calls}"
                    with ex -> errors.Add $"{ty} {guard} {comparison} {arg} {mode} {ex.Message}"

/// @spec-test: rule.decreases.smaller@0038, rule.decreases.not-negative@0038, rule.require.obligation@0038, rule.premise.only-what-holds@0033, rule.saturation.revision@0239
let capturedDescent () =
    for nested in [false;true] do
        for reversed in [false;true] do
            let arm = if reversed then "if i >= box.Length then 0\n    else" else "if i < box.Length then"
            let fallback = if reversed then "" else "    else 0\n"
            let inner = if nested then "let inner (k: int) : int =\n                " else ""
            let call = if nested then "\n            inner j" else ""
            for arg,error in ["i + 1","";"1 + i","";"i","CCS8487";"i + 2","CCS8483"] do
                let program = $"""module Capture
let rec walk (box: int array) (i: int) : int =
    require (0 <= i && i <= box.Length)
    decreases (box.Length - i)
    {arm}
        let step (j: int) : int =
            {inner}walk box ({arg}){call}
        step 1
{fallback}"""
                let line = program.Split('\n') |> Array.findIndex(fun s -> s.Contains("walk box")) |> (+) 1
                for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                    total <- total+1
                    try
                        let result,report = compileWith work mode program
                        let judgments = field "judgments" (field "proofTables" (field "summary" report))
                        let count group discharge key =
                            judgments.EnumerateArray()
                            |> Seq.filter(fun j -> number "group" j=group && number "discharge" j=discharge)
                            |> Seq.sumBy(number key)
                        if error="" then
                            require (result.Accepted && count 5 0 "orderReplay"=1 && count 5 5 "orderReplay"=1 &&
                                     count 14 0 "guardFormula"=1) $"missing captured edge {result}"
                        else
                            require (not result.Accepted && List.contains (error,line) result.Errors) $"wrong diagnostic {result}"
                            if error="CCS8487" then require (count 5 5 "total"=0) "unchanged measure earned a certificate"
                            else require (count 14 0 "total"=0) "strict descent hid an unproved precondition"
                    with ex -> errors.Add $"{mode} {ex.Message}\n{program}"


/// @spec-test: rule.scope.fixed-where-written@0046, rule.decreases.smaller@0038, rule.decreases.not-negative@0038, rule.require.obligation@0038, rule.saturation.dependencies@0239
let localDescent () =
    let mutable accepted,rejected = 0,0
    for nested,prefix in [false,false;true,false;false,true;true,true] do
        let localReq = if prefix then "require (j >= 0)\n                " else ""
        let innerReq = if nested && prefix then "require (k >= 0)\n                    " else ""
        let calls = if not prefix then 2 elif nested then 4 else 3
        let inner = if nested then "let inner (k: int) : int =\n                    " else ""
        let call = if nested then "\n                inner j" else ""
        for param,body,error in
            ["j","visit (n - 1)",""
             "j","if 0 <= j && j < n then visit j else 0",""
             "j","if 0 <= j && j <= n then visit j else 0","CCS8487"
             "j","visit n","CCS8487"
             "j","visit (n + 1)","CCS8487"
             "j","visit (n - 2)","CCS8483"
             "j","visit (j - 1)","CCS8487"
             "n","visit (n - 1)","CCS8487"
             "j","visit (n - 1)","CCS8486"] do
            let measure = if error="CCS8486" then "" else "        decreases n\n"
            let invoke = call.Replace("inner j","inner "+param)
            let helperReq = localReq.Replace("(j >=", "("+param+" >=")
            let program = $"""module LocalCapture
let run (start: int) : int =
    require (start >= 0)
    let rec visit (n: int) : int =
        require (n >= 0)
{measure}        if n = 0 then 0
        else
            let step ({param}: int) : int =
                {helperReq}{inner}{innerReq}{body}{invoke}
            step n
    visit start
"""
            let line = program.Split('\n') |> Array.findIndex(fun s -> s.Contains(body)) |> (+) 1
            for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work mode program
                    let judgments = field "judgments" (field "proofTables" (field "summary" report))
                    let count group discharge key =
                        judgments.EnumerateArray()
                        |> Seq.filter(fun j -> number "group" j=group && number "discharge" j=discharge)
                        |> Seq.sumBy(number key)
                    if error="" then
                        require (result.Accepted && count 5 0 "entryFormula"=1 && count 5 5 "orderReplay"=1 &&
                                 count 14 0 "orderReplay" + count 14 0 "guardFormula"=calls) $"incomplete local replay {result}"
                        accepted <- accepted+1
                    else
                        require (not result.Accepted && List.contains (error,line) result.Errors) $"wrong local diagnostic {result}"
                        if error="CCS8483" then require (count 14 0 "total"=calls-1) "invalid call precondition accepted"
                        else require (count 5 5 "total"=0) "invalid local descent accepted"
                        rejected <- rejected+1
                with ex -> errors.Add $"{mode} {ex.Message}\n{program}"

    printfn "Local recursive capture %d accepted, %d rejected" accepted rejected
    if (accepted,rejected)<>(32,112) then errors.Add "Incomplete local capture matrix"

/// @spec-test: rule.require.obligation@0038, rule.premise.only-what-holds@0033, rule.arithmetic.integer-exact@0044, rule.saturation.evidence@0239
let transitiveBounds () =
    let entries =
        ["0 <= a && a <= b","b >= 0",true
         "b >= a && a >= 0","0 <= b",true
         "b >= a && a > 0","b > 0",true
         "a >= 0 && a < b","b > 0",true
         "b < a && a <= 3","b <= 2",true
         "a <= 3 && a >= b","3 >= b",true
         "a >= 0 && a = b","b >= 0",true
         "0 <= a && b <= a","b >= 0",false
         "a >= 0 && a <= b","b > 0",false
         "a >= 0 || a <= b","b >= 0",false
         "a <= b && b <= a","b >= 0",false
         "a >= 0 && c <= b","b >= 0",false
         "a >= 0 && a <> b","b >= 0",false
         "a <= 3 && b <= a","b < 3",false]
    let guards =
        ["a < 0 || b < a","b >= 0",true
         "a < 0 || b <= a","b >= 0",true
         "a < 0 && b < a","b >= 0",false
         "a < 0 || b > a","b >= 0",false]
    let mutable accepted,rejected = 0,0
    for guarded,cases in [false,entries;true,guards] do
        for condition,goal,valid in cases do
            let body =
                if guarded then $"if {condition} then 0 else sink b"
                else $"require ({condition})\n    sink b"
            let program = $"""module Bounds
let sink (b: int) : int =
    require ({goal})
    b
let pass (a: int) (b: int) (c: int) : int =
    {body}
"""
            for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work mode program
                    let judgments = field "judgments" (field "proofTables" (field "summary" report))
                    let useRow = judgments.EnumerateArray() |> Seq.filter(fun j -> number "group" j=14) |> Seq.exactlyOne
                    let evidence = if guarded then "guardFormula" else "entryFormula"
                    require (number "total" useRow=1) "Duplicate application"
                    if valid then
                        require (result.Accepted && number "discharge" useRow=0 && number evidence useRow=1) $"missing bound {result}"
                        accepted <- accepted+1
                    else
                        let expected = if guarded then 6 else 7
                        require (not result.Accepted && List.contains ("CCS8483",expected) result.Errors &&
                                 number "discharge" useRow=3 && number evidence useRow=0) $"unsupported endpoint {result}"
                        rejected <- rejected+1
                with ex -> errors.Add $"{mode} {ex.Message}\n{program}"
    printfn "Transitive bounds %d accepted, %d rejected" accepted rejected
    if (accepted,rejected)<>(36,36) then errors.Add "Incomplete bound matrix"

/// @spec-test: rule.ensure.obligation@0038, rule.ensure.premise@0038, rule.require.obligation@0038, rule.saturation.dependencies@0239
let returnedBounds () =
    let cases =
        ["r >= 0","if a > 0 then a else 0","n >= 0",""
         "r >= 0","if a <= 0 then 0 else a","n >= 0",""
         "r <= 5","if a > 5 then 5 else a","n <= 5",""
         "0 <= r","if a > 0 then a else 0","n >= 0",""
         "r >= 0","if a >= 0 then\n        let k = b\n        if k > 0 then k else 0\n    else 0","n >= 0",""
         "r >= 0","if a >= 0 then\n        let k = source b\n        if k > 0 then k else 0\n    else 0","n >= 0",""
         "r >= 0","if a > 0 then a else 0","n > 0","use"
         "r >= 0","if a > 0 then a else -1","n >= 0","CCS8482"
         "r >= 0","if a <= 0 then -1 else a","n >= 0","CCS8482"
         "r >= 0","if a > 0 then b else 0","n >= 0","CCS8483"
         "r >= 0","if a >= 0 then\n        let k = source b\n        if k > 0 then b else 0\n    else 0","n >= 0","CCS8483"]
    let mutable accepted,rejected = 0,0
    for post,body,pre,error in cases do
        let program = $"""module Range
let source (v: int) : int = v + 3
let limited (a: int) (b: int) : int =
    ensure fun r -> {post}
    {body}
let accept (n: int) : int =
    require ({pre})
    n
let run (x: int) (y: int) : int =
    accept (limited x y)
"""
        for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
            total <- total+1
            try
                let result,report = compileWith work mode program
                let judgments = field "judgments" (field "proofTables" (field "summary" report))
                let useRow = judgments.EnumerateArray() |> Seq.filter(fun j -> number "group" j=14) |> Seq.exactlyOne
                require (number "total" useRow=1) "Duplicate application"
                if error="" then
                    require (result.Accepted && number "discharge" useRow=0 && number "closedFormula" useRow=1) $"missing return proof {result}"
                    accepted <- accepted+1
                else
                    let site = program.TrimEnd().Split('\n').Length
                    require (not result.Accepted && List.contains ("CCS8483",site) result.Errors &&
                             (error="use" || List.contains (error,4) result.Errors) &&
                             number "discharge" useRow=3 && number "closedFormula" useRow=0) $"unjustified guarantee {result}"
                    rejected <- rejected+1
            with ex -> errors.Add $"{mode} {ex.Message}\n{program}"
    // A rejected exit must not be imported through a separate consumer.
    for shape,group,badLine,useLine,count in ["forward",1,4,10,3;"let",14,4,11,1;"local",14,8,10,1;"premise",14,11,12,2] do
        for valid in [true;false] do
            let tail = if valid || shape="premise" then "0" else "-1"
            let clause = if shape="premise" then "require (a >= 0)\n    " else ""
            let callee = $"let limited (a: int) (b: int) : int =\n    {clause}ensure fun r -> r >= 0\n    if a > 0 then a else {tail}\n"
            let top = if shape="local" then "" else callee
            let application =
                match shape with
                | "forward" -> "ensure fun r -> r >= 0\n    limited x y"
                | "local" -> callee.Replace("\n","\n    ")+"accept (limited x y)"
                | "premise" ->
                    let argument = if valid then "1" else "(-1)"
                    $"let z = limited {argument} y\n    accept z"
                | _ -> "let z = limited x y\n    accept z"
            let program = $"""module Range
let source (v: int) : int = v + 3
{top}let accept (n: int) : int =
    require (n >= 0)
    n
let run (x: int) (y: int) : int =
    {application}
"""
            for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work mode program
                    let judgments = field "judgments" (field "proofTables" (field "summary" report))
                    let tally discharge =
                        judgments.EnumerateArray()
                        |> Seq.filter(fun j -> number "group" j=group && number "discharge" j=discharge)
                        |> Seq.sumBy (number "total")
                    if valid then
                        require (result.Accepted && tally 0=count) $"lost control {result}"
                        accepted <- accepted+1
                    else
                        require (not result.Accepted && List.contains ("CCS8482",badLine) result.Errors &&
                                 List.contains ("CCS8483",useLine) result.Errors && tally 3=1 &&
                                 tally 0=(if shape="forward" then 1 else 0)) $"reused rejected premise {result}"
                        rejected <- rejected+1
                with ex -> errors.Add $"{mode} {ex.Message}\n{program}"
    printfn "Return bounds %d accepted, %d rejected" accepted rejected
    if (accepted,rejected)<>(40,36) then errors.Add "Incomplete return matrix"

/// @spec-test: rule.require.obligation@0038, rule.arithmetic.integer-exact@0044, rule.saturation.identity@0239, rule.saturation.dependencies@0239
let nestedArithmetic () =
    let domain = "0 <= x && x < 8"
    let input = "0 <= i && i < 8"
    let range = "11 <= v && v < 19"
    let cases =
        [ domain,"x + 11",range,input,"i","entry"
          "8 > x && x >= 0","11 + x","19 > v && 11 <= v",input,"i","entry"
          domain,"11 - x","4 <= v && v <= 11",input,"i","entry"
          domain,"x * 3","0 <= v && v <= 21",input,"i","entry"
          domain,"x + 11",range,input,"3","closed"
          domain,"x + 11","11 <= v && v < 18",input,"i","overlap"
          domain,"x + 11","v > 20",input,"i","refuted"
          domain,"x + 11",range,"0 <= i && i <= 8","i","missing" ]
    let mutable accepted,rejected = 0,0
    for pre,term,goal,context,arg,expected in cases do
        let program = $"""module Arithmetic
let shift (x: int) : int =
    require ({pre})
    ensure fun r -> r = {term}
    {term}
let useValue (v: int) : int =
    require ({goal})
    v
let run (i: int) : int =
    require ({context})
    useValue (shift {arg})
"""
        for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
            total <- total+1
            try
                let result,report = compileWith work mode program
                let judgments = field "judgments" (field "proofTables" (field "summary" report))
                let calls = judgments.EnumerateArray() |> Seq.filter(fun j -> number "group" j=14) |> Seq.toArray
                let count code col = calls |> Array.filter(fun j -> number "discharge" j=code) |> Array.sumBy (number col)
                require (Array.sumBy (number "total") calls=2) "Missing use"
                if expected="entry" || expected="closed" then
                    require (result.Accepted && count 0 (expected+"Formula")=2) $"Unreplayed call {result}"
                    accepted <- accepted+1
                else
                    let fail = if expected="refuted" then "CCS8482" else "CCS8483"
                    let targets = if expected="missing" then 2 else 1
                    require (not result.Accepted && result.Errors=List.replicate targets (fail,11) &&
                             count 0 "entryFormula"=2-targets && count 2 "entryFormula"=(if expected="refuted" then 1 else 0) &&
                             count 3 "total"=(if expected="refuted" then 0 else targets)) $"Incorrect application {result}"
                    rejected <- rejected+1
            with ex -> errors.Add $"{mode} {ex.Message}\n{program}"
    printfn "Nested arithmetic %d accepted, %d rejected" accepted rejected
    if (accepted,rejected)<>(20,12) then errors.Add "Incomplete nested arithmetic checks"

/// @spec-test: rule.saturation.identity@0239, rule.saturation.equivalence@0239, rule.require.premise@0038, rule.array.supplied@0060
let pairedExtents () =
    let modes = [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]]
    // These predicates depend only on x-y, with thresholds at -1, 0 and 1.
    // Lengths 0..4 cover every equality point and both unbounded regions.
    let symbols = ["<";"<=";"=";"<>";">=";">"]
    let relation op (x:int) y =
        match op with
        | "<" -> x<y | "<=" -> x<=y | "=" -> x=y
        | "<>" -> x<>y | ">=" -> x>=y | ">" -> x>y
        | _ -> failwith op
    let mutable good,bad,unknown = 0,0,0
    for scalar in [false;true] do
        for shift in [-1;0;1] do
            for premise in symbols do
                for test in symbols do
                    for flip in [false;true] do
                        for guard in [false;true] do
                            let ty,x,y = if scalar then "int","a","b" else "int array","a.Length","b.Length"
                            let from = $"{x} {premise} {y}"
                            let left = if shift=1 then $"({x} + 1)" else x
                            let right = if shift= -1 then $"({y} + 1)" else y
                            let caller = if flip then "pass b a" else "pass a b"
                            let body =
                                if guard then $"    if {from} then {caller} else 0"
                                else $"    require ({from})\n    {caller}"
                            let program = $"module Lengths\nlet pass (a: {ty}) (b: {ty}) : int =\n    require ({left} {test} {right})\n    0\nlet send (a: {ty}) (b: {ty}) : int =\n{body}\n"
                            let outcomes =
                                set [for x in 0..4 do
                                         for y in 0..4 do
                                             if relation premise x y then
                                                 yield if flip then relation test (y+shift) x else relation test (x+shift) y]
                            let expected = if outcomes.Count=2 then 3 elif outcomes.Contains true then 0 else 2
                            let site = if guard then 6 else 7
                            for mode in modes do
                                total <- total+1
                                let label = $"{mode} {scalar} {shift} {premise} {test} {flip} {guard}"
                                try
                                    let result,doc = compileWith work mode program
                                    let calls =
                                        (field "judgments" (field "proofTables" (field "summary" doc))).EnumerateArray()
                                        |> Seq.filter(fun j -> number "group" j=14) |> Seq.exactlyOne
                                    let replay = number "orderReplay" calls
                                    let actual = number "discharge" calls
                                    let diag = if expected=0 then [] else [((if expected=2 then "CCS8482" else "CCS8483"),site)]
                                    require (actual=expected && number "total" calls=1 && replay=(if expected=3 then 0 else 1) &&
                                             result.Accepted=(expected=0) && result.Errors=diag) $"{expected} {actual} {replay} {result.Errors}"
                                    if expected=0 then good <- good+1 elif expected=2 then bad <- bad+1 else unknown <- unknown+1
                                with ex -> errors.Add $"{label} {ex.Message}"
    printfn "Paired orders %d accepted, %d refuted, %d unsettled" good bad unknown

    let mutable preserved,absent = 0,0
    for ty in ["int array";"View<int>";"ReadOnlyView<int>"] do
        for alias in [false;true] do
            for dependent in [true;false] do
                for swapped in [false;true] do
                    for entry in [true;false] do
                        let first = if swapped then "a" elif dependent then "b" else "c"
                        let second = if not swapped then "a" elif dependent then "b" else "c"
                        let goal = if swapped then "x.Length <= y.Length" else "x.Length >= y.Length"
                        let call = if alias then "pass aa bb" else $"pass {first} {second}"
                        let bind = if alias then $"    let aa = {first}\n    let bb = {second}\n" else ""
                        let body =
                            if entry then $"    require (a.Length <= b.Length)\n{bind}    {call}"
                            else $"{bind}    if a.Length > b.Length then 0 else {call}"
                        let program = $"module Lengths\nlet pass (x: {ty}) (y: {ty}) : int =\n    require ({goal})\n    0\nlet send (a: {ty}) (b: {ty}) (c: {ty}) : int =\n{body}\n"
                        for mode in modes do
                            total <- total+1
                            try
                                let result,doc = compileWith work mode program
                                let calls =
                                    (field "judgments" (field "proofTables" (field "summary" doc))).EnumerateArray()
                                    |> Seq.filter(fun j -> number "group" j=14) |> Seq.exactlyOne
                                let actual = number "discharge" calls
                                let replay = number "orderReplay" calls
                                let site = (if entry then 7 else 6)+(if alias then 2 else 0)
                                let diag = if dependent then [] else [("CCS8483",site)]
                                require (actual=(if dependent then 0 else 3) && replay=(if dependent then 1 else 0) &&
                                         result.Accepted=dependent && result.Errors=diag) $"{actual} {replay} {result.Errors}"
                                if dependent then preserved <- preserved+1 else absent <- absent+1
                            with ex -> errors.Add $"{ty} {alias} {dependent} {swapped} {entry} {ex.Message}"
    printfn "Extent receivers %d preserved, %d unrelated" preserved absent
    let mutable kept,discarded = 0,0
    for replaced in [false;true] do
        for fromLeft in [false;true] do
            let arg = if fromLeft then "alias b" else "a alias"
            let start = if fromLeft then "a" else "b"
            let bind = if replaced then "let mutable" else "let"
            let assign = if replaced then "    alias <- c" else "    alias.[0] <- 2"
            let program = $"module Lengths\nlet pass (a: int array) (b: int array) : int =\n    require (a.Length = b.Length)\n    0\nlet send (a: int array) (b: int array) (c: int array) : int =\n    require (a.Length = b.Length && a.Length > 0 && b.Length > 0)\n    {bind} alias = {start}\n{assign}\n    pass {arg}\n"
            for mode in modes do
                total <- total+1
                try
                    let result,doc = compileWith work mode program
                    let calls =
                        (field "judgments" (field "proofTables" (field "summary" doc))).EnumerateArray()
                        |> Seq.filter(fun j -> number "group" j=14) |> Seq.exactlyOne
                    let actual = number "discharge" calls
                    let replay = number "orderReplay" calls
                    let failures = if replaced then [("CCS8483",9)] else []
                    require (result.Accepted<>replaced && result.Errors=failures && actual=(if replaced then 3 else 0) &&
                             replay=(if replaced then 0 else 1)) $"Wrong write evidence {result} {replay}"
                    if replaced then discarded <- discarded+1 else kept <- kept+1
                with ex -> errors.Add $"{replaced} {fromLeft} {ex.Message}"
    printfn "Extent writes %d retained, %d replaced" kept discarded
    if (good,bad,unknown,preserved,absent,kept,discarded)<>(1024,1024,1408,96,96,8,8) then
        errors.Add "Incomplete comparison matrix"


/// @spec-test: rule.decreases.smaller@0038, rule.decreases.not-negative@0038, rule.saturation.dependencies@0239
let mutualDescent () =
    // Each side has a different binder. Change each edge independently,
    // including the forward reference whose target has no entry row yet.
    for size in [2;3] do
        for mask in 0..(1 <<< size)-1 do
            let unchanged i = mask &&& (1 <<< i) <> 0
            let render i =
                let keyword = if i=0 then "prove rec" else "and"
                let v = $"n{i}"
                let arg = if unchanged i then v else $"({v} - 1)"
                let target = (i+1)%size
                $"""{keyword} visit{i} ({v}: int) =
    require ({v} >= 0)
    decreases {v}
    ensure ({v} >= 0)
    if {v} = 0 then prove (0 >= 0)
    else visit{target} {arg}
"""
            let program = "module Mutual\n"+String.concat "" (List.init size render)
            let expected = [for i in 0..size-1 do if unchanged i then yield "CCS8487",7+6*i]
            for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work mode program
                    require (result.Accepted=expected.IsEmpty && result.Errors=expected) $"wrong mutual diagnostics {result}"
                    let judgments = field "judgments" (field "proofTables" (field "summary" report))
                    let retained =
                        judgments.EnumerateArray()
                        |> Seq.filter(fun j -> number "group" j=5 && number "discharge" j=5)
                        |> Seq.sumBy(number "orderReplay")
                    require (retained=size-expected.Length) $"wrong mutual evidence {retained}"
                with ex -> errors.Add $"mutual {size} {mask} {mode} {ex.Message}"

/// @spec-test: rule.decreases.smaller@0038, rule.mutable-storage.reads-same-value@0040, rule.saturation.dependencies@0239
let recursiveStorage () =
    // At i=0 a replacement changes the next rank from 1 to 3-1.
    // An element update alone preserves the length of the same array.
    for rank in ["b.Data.Length - i"; "if i < b.Data.Length then b.Data.Length - i else 0"] do
        for change,stable in
            [ "let temp = b",true
              "b.Data.[i] <- 1",true
              "touch b i",true
              "b.Data <- Array.zeroCreate 3",false
              "other.Data <- Array.zeroCreate 3",false
              "let alias = b\n        alias.Data <- Array.zeroCreate 3",false
              "replace b",false
              "relay b",false ] do
            let program = $"""module Steps
type Bag = {{ mutable Data: int array }}
let replace (b: Bag) : unit =
    b.Data <- Array.zeroCreate 3
let relay (b: Bag) : unit = replace b
let touch (b: Bag) (j: int) : unit =
    if j >= 0 && j < b.Data.Length then b.Data.[j] <- 1
let rec visit (b: Bag) (other: Bag) (i: int) : int =
    require (0 <= i && i <= b.Data.Length)
    decreases ({rank})
    if i = b.Data.Length then 0
    else
        {change}
        if i < b.Data.Length then visit b other (i + 1) else 0
"""
            let line = program.Split('\n') |> Array.findIndex (fun s -> s.Contains("then visit")) |> (+) 1
            for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work mode program
                    let kernels = number "t3Kernel" (field "contracts" (field "summary" report))
                    if stable then
                        require (result.Accepted && kernels=1) $"lost stable rank {result}"
                    else
                        require (not result.Accepted && List.contains ("CCS8487",line) result.Errors && kernels=0)
                            $"expected rejection at recursive edge {result}"
                with ex -> errors.Add $"{mode} {ex.Message}\n{program}"


/// @spec-test: rule.decreases.not-negative@0038, rule.decreases.smaller@0038, rule.require.obligation@0038
let entryAndStep () =
    for ty in ["int array"; "View<int>"; "ReadOnlyView<int>"] do
        for bound,start,guard,argument in
            [ "a.Length", "i <= a.Length", "i < a.Length", "i + 1"
              "a.Length", "a.Length >= i", "a.Length > i", "1 + i"
              "a.Length + 1", "i <= a.Length + 1", "i <= a.Length", "i + 1"
              "1 + a.Length", "a.Length + 1 >= i", "a.Length >= i", "1 + i"
              "a.Length - 1", "i <= a.Length - 1", "i < a.Length - 1", "1 + i" ] do
            let program = $"""module Steps
let rec walk (a:{ty}) (i:int) : int =
    require (0 <= i && {start})
    decreases ({bound} - i)
    if {guard} then walk a ({argument}) else i
"""
            for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work mode program
                    let rows = field "judgments" (field "proofTables" (field "summary" report))
                    let evidence =
                        [for j in rows.EnumerateArray() do
                            let group = number "group" j
                            if group=5 || group=14 then
                                yield group,number "discharge" j,number "total" j,number "orderReplay" j,number "guardFormula" j]
                        |> List.sort
                    require result.Accepted $"standing {result}"
                    require (evidence=[(5,0,1,1,0);(5,5,1,1,0);(14,0,1,0,1)]) $"evidence {evidence}"
                with ex -> errors.Add $"{ty} {start} {argument} {mode} {ex.Message}"

/// @spec-test: rule.decreases.not-negative@0038, rule.decreases.smaller@0038, rule.premise.only-what-holds@0033
let guardedWalk () =
    for ty in ["int array"; "View<int>"; "ReadOnlyView<int>"] do
        for condition,yes,no,ok in
            [ "0 <= next && next < n","walk a next","n",true
              "n > next && next >= 0","walk a next","n",true
              "next < 0 || next >= n","n","walk a next",true
              "0 <= next && next <= n","walk a next","n",false
              "n > next && next >= 0","walk a n","n",false
              "next < 0 || next > n","n","walk a next",false ] do
            let program = $"""module Steps
let rec walk (a:{ty}) (n:int) : int =
    require (n >= 0 && a.Length >= 1)
    decreases n
    let next = a.[0]
    if {condition} then {yes} else {no}
"""
            for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work mode program
                    let stats = field "proofTables" (field "summary" report)
                    let guards = number "guardOrderT3" stats
                    require (result.Accepted=ok && result.Errors=(if ok then [] else [("CCS8487",6)])) $"standing {result}"
                    require (guards=(if ok then 1 else 0)) $"guarded proofs {guards}"
                with ex -> errors.Add $"{ty} {condition} {yes} {mode} {ex.Message}"

/// @spec-test: rule.invariant.type.obligation-construct@0159, rule.invariant.type.required@0159
let constructed () =
    let forms =
        [ "type Positive = Positive of int invariant fun (Positive x) -> x > 0","Positive 2","Positive 0"
          "type Positive = Positive of int * int invariant fun (Positive (x,y)) -> x < y","Positive (1,2)","Positive (2,1)"
          "type Positive = Positive of int * int * int * int * int * int * int invariant fun (Positive (a,b,c,d,e,f,g)) -> a < g","Positive (1,2,3,4,5,6,7)","Positive (7,2,3,4,5,6,1)"
          "type Positive = { X:int; Y:int } invariant (X < Y)","{ Y = 2; X = 1 }","{ X = 2; Y = 1 }"
          "type Positive = { X:int; Y:int } invariant (X < Y)","{ X = 1; Y = 2 }","{ Y = 1; X = 2 }" ]
    for decl,good,bad in forms do
        for isValid in [true;false] do
            let expr = if isValid then good else bad
            let program = $"module Intro\n{decl}\nlet make () : Positive =\n    {expr}\n"
            for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work mode program
                    let stats = field "proofTables" (field "summary" report)
                    let rows = [for j in (field "judgments" stats).EnumerateArray() do
                                    if number "group" j=12 then yield number "discharge" j,number "total" j,number "closedFormula" j]
                    require (result.Accepted=isValid && result.Errors=(if isValid then [] else [("CCS8482",4)])) $"standing {result}"
                    require (rows=[((if isValid then 0 else 2),1,1)]) $"invariants {rows}"
                with ex -> errors.Add $"{expr} {mode} {ex.Message}"

/// @spec-test: rule.copy-and-update.is-record-expression@0051, rule.invariant.type.obligation-construct@0159
let recordUpdates () =
    for fields,valid in ["X = 2; Y = 3",true;"Y = 3; X = 2",true;"X = 2; Y = 1",false;"Y = 1; X = 2",false] do
        for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
            total <- total+1
            let program = $"""module Updates
type Ordered = {{ X:int; Y:int; Z:int }} invariant (X < Y)
let change (v:Ordered) : Ordered =
    {{ v with {fields} }}
"""
            try
                let result,report = compileWith work mode program
                let stats = field "proofTables" (field "summary" report)
                let rows = [for j in (field "judgments" stats).EnumerateArray() do
                                if number "group" j=12 then yield number "discharge" j,number "closedFormula" j]
                require (result.Accepted=valid && result.Errors=(if valid then [] else [("CCS8482",4)])) $"standing {result}"
                require (rows=[((if valid then 0 else 2),1)]) $"invariants {rows}"
            with ex -> errors.Add $"{fields} {mode} {ex.Message}"

/// @spec-test: rule.invariant.type.obligation-construct@0159, rule.array.zero-create.zero-inhabited@0216
let zeroFields () =
    let cases =
        [ "X = 0",true
          "Y <> 0",false
          "X = Y",true
          "X < Y",false
          "Y >= 0 && X <= 0",true
          "Y > 0 || X < 0",false ]
    for predicate,valid in cases do
        for order in ["X:int; Y:int";"Y:int; X:int"] do
            let program = $"module ZeroRecord\ntype Pair : struct = {{ {order} }} invariant ({predicate})\nlet make () : Pair array =\n    Array.zeroCreate 1\n"
            for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
                total <- total+1
                try
                    let result,report = compileWith work mode program
                    let stats = field "proofTables" (field "summary" report)
                    let rows = [for j in (field "judgments" stats).EnumerateArray() do
                                    if number "group" j=12 then yield number "discharge" j,number "total" j,number "closedFormula" j]
                    require (result.Accepted=valid && result.Errors=(if valid then [] else [("CCS8482",4);("CCS8530",4)])) $"standing {result}"
                    require (rows=[((if valid then 0 else 2),1,1)]) $"zero evidence {rows}"
                with ex -> errors.Add $"{predicate} {order} {mode} {ex.Message}"

/// @spec-test: rule.view.operations.supplied@0216, rule.view.same-elements@0060, rule.require.premise@0038, rule.arithmetic.integer-exact@0044, rule.saturation.identity@0239
/// @spec-test: rule.slice.required@0067, rule.slice.demand@0068, rule.slice.omitted-bounds@0067, rule.index.required@0062, rule.string.byte-conversions.snapshot@0219
let sliceBounds () =
    let modes = [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]]
    let checkTargets name (program:string) valid (diagnostics:string list) mode =
        total <- total+1
        try
            File.WriteAllText(Path.Combine(work,"Probe.clef"),program)
            let targets = if program.Contains("[<EntryPoint>]") then [(["--emit-ir"],".mlir")] else [["--emit-ir"],".mlir";["--target";"jsir"],".mjs"]
            for target,ext in targets do
                let path = Path.Combine(work,System.Guid.NewGuid().ToString("N")+ext)
                let rc,output,err = invoke work (["compile";"Probe.clef";"-o";path] @ target @ mode)
                let report = output+err
                if valid then
                    require (rc=0 && File.Exists path) $"{ext} lost control {report}"
                else
                    let matched = diagnostics |> List.exists(fun reason -> report.Contains($"[{reason}]"))
                    require (rc=1 && matched && not (File.Exists path)) $"{ext} expected refusal {rc} {report}"
        with ex -> errors.Add $"{name} {mode} {ex.Message}\n{program}"
    let bounds = ["ArrayIndexBounds";"ArrayBoundsUnsettled";"SliceBoundsUnsettled"]
    // A fresh nested receiver and a tuple projection have an exact source.
    // After a replacement with a non-prefix slice or a computed allocation,
    // the consumer can instead establish bounds on the returned storage.
    for mode in modes do
        for valid in [true;false] do
            for mutation in [true;false] do
                let useAt = if mutation then "v.[i] <- 9\n        0" else "v.[i]"
                let exact = ["(Array.create 1 [ 4 ]).[0]";"[ [ 4 ] ].[0]";"Array.copy ([ [ 4 ] ].[0])"
                             "fst ([ 4 ], 2)";"snd (2, [ 4 ])";"{ Data = [ [ 4 ] ].[0] }.Data"]
                let varying = ["View.toArray (a.[1..])";"Array.copy (a.[1..])";"View.toArray (a.[n..])"
                               "{ Data = View.toArray (a.[1..]) }.Data";"Array.create n 0";"Array.zeroCreate n"]
                for arg in exact @ varying do
                    let index = if valid then 0 else 1
                    let guard = if valid && List.contains arg varying then "0 <= i && i < v.Length" else "true"
                    let code = $"type Box = {{ Data:int array }}\nlet rec pass (a:int array) (n:int) : int array =\n    require (n >= 0)\n    decreases n\n    if n = 0 then a else pass ({arg}) (n - 1)\nlet get (a:int array) (i:int) : int =\n    let v = pass a 1\n    if {guard} then\n        {useAt}\n    else 0"
                    checkTargets arg (source code $"get [ 1; 2 ] {index}") valid bounds mode
    // The first call seeds the component. Every recursive argument and
    // return edge must preserve the bound, including the swapped arm.
    for mode in modes do
        for valid in [true;false] do
            for size in ["2";"if _argv.Length > 0 then 3 else 2";"_argv.Length + 2"] do
                let idx = if valid then "1" else "a.Length"
                for op in ["v.[i]";"v.[i] <- 9\n    0"] do
                    let code = $"let rec pass (a:int array) (n:int) : int array =\n    require (n >= 0)\n    decreases n\n    if n = 0 then a else pass a (n - 1)\nlet read (a:int array) (i:int) : int =\n    let v = pass a 1\n    {op}\nlet wrap (a:int array) (i:int) : int = read a i"
                    let program = source code $"let a : int array = Array.zeroCreate ({size})\n    wrap a ({idx})"
                    checkTargets size program valid bounds mode
            let swap = "let rec pick (a:int array) (b:int array) (n:int) : int array =\n    require (n >= 0)\n    decreases n\n    if n = 0 then a else pick b a (n - 1)"
            let count = if valid then 2 else 1
            checkTargets "swap" (source swap $"let v = pick [ 3; 4 ] (Array.zeroCreate {count}) 1\n    v.[1]") valid bounds mode
            let prefix = "let rec head (a:ReadOnlyView<int>) (b:ReadOnlyView<int>) (n:int) : ReadOnlyView<int> =\n    require (n >= 0)\n    decreases n\n    if n = 0 then a else head (View.slice 0 1 b) a (n - 1)"
            checkTargets "prefix" (source prefix $"let x = View.asReadOnly (View.ofArray [ 1; 2 ])\n    let y = View.asReadOnly (View.ofArray (Array.zeroCreate {count}))\n    View.length (head x y 2)") valid bounds mode
            for cond in ["2 > 1";"2 > 1 && 1 > 0";"2 < 1 || 2 > 1"] do
                for expr in ["a.[0..0]";"View.slice 0 0 a";"View.asReadOnly (View.slice 0 0 a)";"View.toArray (View.slice 0 0 a)"] do
                    let idx = if valid then 0 else 1
                    let code = $"let read () : int =\n    let a = if {cond} then [ 4; 5; 6 ] else [ 7 ]\n    let s = {expr}\n    s.[{idx}]"
                    checkTargets expr (source code "read ()") valid bounds mode
    // Follow the two recursive cycles without assuming node or edge IDs.
    // The input parameter and the two-arm return must each have both
    // predecessors. The final lower bound must name the checked join.
    let trace = source "let rec pass (a:int array) (n:int) : int array =\n    require (n >= 0)\n    decreases n\n    if n = 0 then a else pass a (n - 1)\nlet read (a:int array) (i:int) : int =\n    let v = pass a 1\n    v.[i]\nlet wrap (a:int array) (i:int) : int = read a i" "let a : int array = Array.zeroCreate (2)\n    wrap a (1)"
    let replay (steps:(string * int * int * int * int * string list) list) =
        let kinds = System.Collections.Generic.Dictionary<int,int>()
        let incoming = System.Collections.Generic.Dictionary<int,ResizeArray<int>>()
        let seen = System.Collections.Generic.HashSet<int>()
        let edges = System.Collections.Generic.HashSet<int>()
        let mutable baseNode = -1
        let mutable access = -1
        let mutable array = -1
        let mutable index = -1
        let mutable proved = false
        for rule,t,s,arg,value,links in steps do
            require (t>=0 && s>=0 && arg>=0) "invalid coordinate"
            match rule with
            | "extent-base" ->
                require (baseNode<0 && links=[] && s=14 && arg=0 && value=2) "expected exact allocation"
                baseNode <- t
                seen.Add t |> ignore
            | "extent-input" ->
                require (seen.Contains s && edges.Add arg && t<>baseNode && not (kinds.ContainsKey t)
                         && value=2 && links=[$"extent-root/{s}"]) "unrooted, duplicated or stale edge"
                if not (incoming.ContainsKey t) then incoming.Add(t,ResizeArray())
                incoming.[t].Add s
                seen.Add t |> ignore
            | "extent-join" ->
                require (incoming.ContainsKey t && incoming.[t].Count=s && links=[$"extent-root/{t}"]
                         && value=2 && kinds.TryAdd(t,arg)) "unverified join"
            | "extent" ->
                require (access<0 && kinds.ContainsKey s && links=[$"extent-join/{s}"] && value=2) "detached extent"
                access <- t
                array <- s
                index <- arg
            | "extent-discharge" ->
                require (not proved && t=access && s=index && arg=2 && value=1 && links=[$"extent/{t}"]) "wrong access"
                proved <- true
            | _ -> failwith "unexpected step"
        let sources site tag =
            require (kinds.ContainsKey site && kinds.[site]=tag) "wrong producer"
            incoming.[site] |> Seq.toList
        let one tag site = sources site tag |> List.exactlyOne
        let body = array |> one 14 |> one 21 |> one 18
        let choice = body |> one 26
        let arms = sources choice 24
        let returned tag = arms |> List.filter(fun x -> kinds.[x]=tag) |> List.exactlyOne |> one tag
        let param = returned 14
        let args = sources param 3
        let back = args |> List.filter ((<>) baseNode) |> List.exactlyOne
        require (proved && edges.Count=11 && kinds.Count=9 && seen.Count=10 && List.contains baseNode args
                 && returned 18=body && one 14 back=param) "open recursion or incomplete entry"
    for mode in modes do
        total <- total+1
        try
            let _,report = compileWith work mode trace
            let steps =
                (field "rounds" (field "saturation" report)).EnumerateArray()
                |> Seq.collect(fun round -> (field "inferences" round).EnumerateArray())
                |> Seq.filter(fun e -> (label "inference" e).StartsWith "extent")
                |> Seq.map(fun e ->
                    let links = (field "inputs" e).EnumerateArray() |> Seq.map(fun x -> x.GetString()) |> Seq.toList
                    let key = links.Head.Split([|'/';'@'|])
                    require (key.Length=4 && label "inference" e=key.[0]+"/"+key.[1]) "mismatched inference"
                    if key.[0]="extent" then require ((field "minimum" e).GetBoolean()) "minimum became exact"
                    key.[0],int key.[1],int key.[2],int key.[3],number "result" e,links.Tail)
                |> Seq.toList
            replay steps
            let reject altered =
                let refused = try replay altered; false with Failure _ -> true
                require refused "accepted an altered recursive derivation"
            let at rule = steps |> List.findIndex(fun (name,_,_,_,_,_) -> name=rule)
            let i = at "extent-input"
            let k,t,s,e,v,links = steps.[i]
            reject (List.removeAt i steps)
            reject (List.insertAt i steps.[i] steps)
            reject (List.updateAt i (k,t,s,e,v,[$"extent-root/{t}"]) steps)
            reject (List.updateAt i (k,t,s,e,v+1,links) steps)
            reject (List.updateAt i (k,s,t,e,v,[$"extent-root/{t}"]) steps)
            reject (List.removeAt (at "extent-base") steps)
            reject (List.removeAt (at "extent-join") steps)
            reject (List.removeAt (at "extent") steps)
        with ex -> errors.Add $"recursive trace {mode} {ex.Message}"
    for n in [1;3] do
        for lo in -2..4 do
            for hi in -2..4 do
                let valid = hi<lo || (0<=lo && hi<n)
                let program = source $"let span (a:int array) : int =\n    let v = View.slice ({lo}) ({hi}) a\n    v.Length" $"span (Array.zeroCreate {n})"
                checkTargets "span" program valid bounds ["--no-cache"]
    for mode in modes do
        for valid in [false;true] do
            for expr,writable in ["a.[0..1]",true; "View.slice 0 1 a",true; "View.ofArray a",true; "View.asReadOnly (View.ofArray a)",false; "View.toArray (View.ofArray a)",true] do
                for write in [false;true] do
                    if writable || not write then
                        let op = if write then "v.[i] <- 1\n    0" else "v.[i]"
                        let input = if valid then "0" else "a.Length"
                        let code = $"let get (a:int array) (i:int) : int =\n    let v = {expr}\n    {op}\nlet run (b:int array) (j:int) : int = get b j"
                        let program = source code $"let a : int array = Array.zeroCreate 2\n    run a ({input})"
                        checkTargets expr program valid bounds mode
            // Keep the allocation minimum distinct from an exact length.
            for size in ["_argv.Length + 2";"2 + _argv.Length"] do
                for access in ["a.[i * 2]";"let y = a in y.[i]";"let j = i + 1 in a.[j]";"a.[ident i]";"(copy a).[i]";"(View.ofArray a).[i]"] do
                    let input = if valid then "0" else "a.Length"
                    let code = $"let ident (i:int) : int = i\nlet copy (b:int array) : int array = b\nlet get (a:int array) (i:int) : int = {access}\nlet run (v:int array) (j:int) : int = get v j"
                    let program = source code $"let a : int array = Array.zeroCreate ({size})\n    run a ({input})"
                    checkTargets access program valid bounds mode
                let idx = if valid then "1" else "2"
                let program = source "let read (v:int array) (j:int) : int = v.[j]" $"let a : int array = Array.zeroCreate ({size})\n    read a {idx}"
                checkTargets size program valid bounds mode
            for simple in [false;true] do
                let qualifier = if simple then "" else "mutable "
                let guard = if valid || not simple then "t" else "u"
                let store = if valid || simple then "" else "    t.Items <- u.Items\n"
                let condition = if valid && not simple then "t.Items.Length >= 2" else "ok"
                let program = $"module Probe\ntype Bucket = {{ {qualifier}Items: int array }}\nlet get (t:Bucket) (u:Bucket) : int =\n    let ok = {guard}.Items.Length >= 2\n{store}    if {condition} then\n        let b = View.slice 0 1 t.Items\n        b.Length\n    else 0\n"
                checkTargets "snapshot" program valid ["SliceBoundsUnsettled"] mode
    for mode in modes do
        for order,scale,left,right,valid in
            ["i < t.Count","t.Stride >= 0","(i + 1)","t.Stride",true
             "t.Count > i","0 <= t.Stride","(i + 1)","t.Stride",true
             "i <= t.Count","0 <= t.Stride","i","t.Stride",true
             "i <= t.Count","t.Stride >= 0","(i + 1)","t.Stride",false
             "i < t.Count","t.Stride < 0","(i + 1)","t.Stride",false
             "i < t.Count","u.Stride >= 0","(i + 1)","t.Stride",false
             "i < u.Count","t.Stride >= 0","(i + 1)","t.Stride",false
             "i < t.Count","t.Stride >= 0","(i + 1)","u.Stride",false
             "i < t.Count","t.Stride >= 0","(i + 2)","t.Stride",false] do
            let program = $"module Probe\ntype Layout = {{ Count: int; Stride: int }}\nlet span (t:Layout) (u:Layout) (i:int) : int =\n    require ({order} && {scale})\n    prove ({left} * t.Stride <= t.Count * {right})\n    0\n"
            total <- total+1
            try
                let result,_ = compileWith work mode program
                if valid then require (result.Accepted && result.Proved>0 && result.Proved=result.Contracts) $"lost stride proof {result}"
                else rejected 5 result
            with ex -> errors.Add $"{mode} {ex.Message}\n{program}"
    // Independent finite domain, including both defaults and negative empty views.
    let endpoints = None::[for i in -2..4 -> Some i]
    let render v = v |> Option.map string |> Option.defaultValue ""
    for n in [1;3] do
        let values = String.concat "; " (List.replicate n "0")
        for lower in endpoints do
            for upper in endpoints do
                let lo,hi = defaultArg lower 0,defaultArg upper (n-1)
                let valid = hi<lo || (0<=lo && hi<n)
                let range = if lower.IsNone && upper.IsNone then "*" else $"{render lower}..{render upper}"
                let program = $"module Probe\nlet get () : int =\n    let a = [ {values} ]\n    let b = a.[{range}]\n    b.Length\n"
                checkTargets range program valid ["ArrayIndexBounds";"SliceBoundsUnsettled"] ["--no-cache"]
    for mode in modes do
        for valid in [false;true] do
            let premise = if valid then "    require (0 <= i && i < a.Length)\n" else ""
            for range in ["0..i";"..i";"i..";"i..0"] do
                let program = $"module Probe\nlet get (a:int array) (i:int) : int =\n{premise}    let b = a.[{range}]\n    b.Length\n"
                checkTargets range program valid ["SliceBoundsUnsettled"] mode
            for ty,prep in ["int array array","    require (a.Length > 0)\n    let b = a.[0]";"int array","    let b = a.[1..]"] do
                let op = if valid then "if 0 <= i && i < b.Length then b.[i] else 0" else "b.[i]"
                let program = $"module Probe\nlet get (a:{ty}) (i:int) : int =\n{prep}\n    {op}\n"
                checkTargets prep program valid ["ArrayBoundsUnsettled"] mode
            for from,length in ["[ 1; 2; 3 ]",3;"String.toBytes \"abc\"",3;"String.toBytes \"é\"",2] do
                let last = if valid then length-1 else length
                let program = source "let take (a:int array) : int =\n    let b = a.[1..2]\n    b.Length" $"take {from}"
                let direct = $"module Probe\nlet take () : int =\n    let a = {from}\n    let b = a.[1..{last}]\n    b.Length\n"
                checkTargets from direct valid ["ArrayIndexBounds";"SliceBoundsUnsettled"] mode
                if from.StartsWith "[" then
                    let caller = if valid then program else program.Replace(from,"[ 1; 2 ]")
                    checkTargets "caller" caller valid ["SliceBoundsUnsettled"] mode
                    let assume = if valid then "    require (a.Length >= 3)\n" else ""
                    let library = $"module Probe\nlet take (a:int array) : int =\n{assume}    let b = a.[1..2]\n    b.Length\nlet get () : int =\n    let xs = [ 1; 2; 3 ]\n    take xs\n"
                    checkTargets "open caller" library valid ["SliceBoundsUnsettled"] mode
        for start in [1;2;7] do
            for valid in [false;true] do
                let goal = if valid then "b.Length <= a.Length" else $"a.Length >= {start}"
                let program = $"module Probe\nlet get (a:int array) : int =\n    let b = a.[{start}..]\n    prove ({goal})\n    b.Length\n"
                total <- total+1
                try
                    let result,_ = compileWith work mode program
                    if valid then
                        require (result.Accepted && result.Proved=1 && result.Pending=0) $"lost {goal} {result}"
                    else
                        require (not result.Accepted && List.contains ("CCS8483",4) result.Errors) $"unjustified {goal} {result}"
                with ex -> errors.Add $"{goal} {mode} {ex.Message}"

/// @spec-test: rule.index.required@0062, rule.enforcement.static.unknown.rejected@0013, rule.saturation.projection@0239
let openBounds () =
    let verify ty op predicate valid program =
        for mode in [["--no-cache"];[];[];["--no-cache";"--audit-proofs";"--jobs";"2"]] do
            total <- total+1
            try
                let result,_ = compileWith work mode program
                require (result.Accepted && result.Pending=(if valid then 0 else 1) && result.Violated=0) $"analysis {result}"
                for target,ext in [["--emit-ir"],".mlir";["--target";"jsir"],".mjs"] do
                    let path = Path.Combine(work,System.Guid.NewGuid().ToString("N")+ext)
                    let rc,output,err = invoke work (["compile";"Probe.clef";"-o";path] @ target @ mode)
                    let report = output+err
                    if valid then
                        require (rc=0 && File.Exists path) $"lost {ext} control {report}"
                    else
                        require (rc=1 && report.Contains("[ArrayBoundsUnsettled]") && not (File.Exists path)) $"expected refusal for {ext}, got {rc} {report}"
            with ex -> errors.Add $"{ty} {op} {predicate} {mode} {ex.Message}"
    let sources =
        [ "int array","a.[i]","int"
          "int array","a.[i] <- 1","unit"
          "View<int>","a.[i]","int"
          "ReadOnlyView<int>","a.[i]","int"
          "int array","let b = a\n    b.[i]","int" ]
    for ty,op,out in sources do
        for predicate,valid in ["",false;"0 <= i",false;"i < a.Length",false;"0 <= i && i < a.Length",true] do
            let clause = if predicate="" then "" else $"    require ({predicate})\n"
            let program = $"module Probe\nlet get (a:{ty}) (i:int) : {out} =\n{clause}    {op}\n"
            verify ty op predicate valid program
    // The outer contract talks about a different binder from the index in inner.
    for op,out,otherwise in ["a.[i]","int","0";"a.[i] <- 1","unit","()"] do
        for valid in [false;true] do
            let expr = if valid then $"if 0 <= i && i < a.Length then {op} else {otherwise}" else op
            let program = $"module Probe\nlet get (a:int array) (i:int) : {out} =\n    require (0 <= i && i < a.Length)\n    let inner (i:int) : {out} = {expr}\n    inner a.Length\n"
            verify "nested" op expr valid program

try
    steps()
    applications()
    constantOrders()
    bindings()
    enumFormulas()
    arrayPaths()
    enumStandings()
    calledPredicates()
    scaledIndices()
    counterIndices()
    allocations()
    excludedBound()
    premiseCalls()
    rankCalls()
    indexedCalls()
    nestedLoops()
    partialPremises()
    returnPaths()
    repeatedGuards()
    recursiveUses()
    joinedBounds()
    loopRanks()
    loopInvariants()
    shiftedLengths()
    entryAndStep()
    recursiveStorage()
    capturedDescent()
    localDescent()
    transitiveBounds()
    returnedBounds()
    nestedArithmetic()
    pairedExtents()
    mutualDescent()
    guardedWalk()
    constructed()
    recordUpdates()
    zeroFields()
    openBounds()
    sliceBounds()
finally Directory.Delete(work,true)
for error in errors do eprintfn "%s" error
printfn "Calculational steps %d passed, %d failed" (total-errors.Count) errors.Count
exit (if errors.Count=0 then 0 else 1)
