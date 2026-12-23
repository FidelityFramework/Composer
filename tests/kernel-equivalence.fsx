#load "../../clef-lang-spec/tests/phg-saturation/Gates.fs"
open System
open System.IO
open System.Diagnostics
open PhgSaturation

let work = Directory.CreateTempSubdirectory("clef-kernel-equivalence-").FullName
let mutable count = 0
let failures = ResizeArray<string>()

let verify name expected body =
    let program = source body "0"
    let line = 1 + (program.Split('\n') |> Array.findIndexBack (fun s -> s.TrimStart().StartsWith("prove (")))
    for mode,args in ["uncached",["--no-cache"]; "audit",["--audit-proofs";"--no-cache"]] do
        count <- count + 1
        try
            let result,json = compileWith work args program
            if expected then
                require (result.Accepted && result.Proved > 0 && result.Contracts = result.Proved) $"expected proof, got {result}"
                let sat = field "saturation" json
                require (label "stop" sat = "closure" && number "remaining" sat = 0 && number "pendingDependencies" sat = 0) "incomplete"
            else rejected line result
        with ex -> failures.Add $"{name} {mode} {ex.Message}"

/// @spec-test: rule.saturation.equivalence@0239, rule.saturation.dependencies@0239, rule.mutable-storage.reads-same-value@0040
let storage () =
    for initial in [2;5] do
        for bad in [true;false] do
            let write = if bad then 0 else initial + 1
            for shape in ["direct";"alias";"callee";"nested";"array";"first";"last"] do
                let indexed = shape = "array"
                let cell = if indexed then "c.[0]" else "c.Pos"
                let parameter = if indexed then "int array" else "Cursor"
                let assumption = if indexed then "require (c.Length = 1)" else "let d = c"
                let high = initial + 2
                let store =
                    match shape with
                    | "alias" -> $"d.Pos <- {write}"
                    | "callee" -> "set c"
                    | "nested" -> "via d"
                    | "first" -> $"if flag then c.Pos <- {write} else d.Pos <- {high}"
                    | "last" -> $"if flag then d.Pos <- {high} else c.Pos <- {write}"
                    | _ -> $"{cell} <- {write}"
                for reversed in [true;false] do
                    let pred = if reversed then $"{cell} >= i" else $"i <= {cell}"
                    let step = if reversed then $"(if i = {initial} then 1 else 0)" else "i - 1"
                    // Independent concrete two-step witness, with flag chosen to reach the smaller store.
                    let second = if reversed then 1 else initial - 1
                    let valid = second <= write
                    verify $"loop {shape} {initial} {write} {reversed}" valid $"""type Cursor = {{ mutable Pos: int }}
let set (t: Cursor) : unit = t.Pos <- {write}
let via (u: Cursor) : unit = set u
let f (c: {parameter}) (flag: bool) : int =
    {assumption}
    let mutable i = {initial}
    if {pred} then
        while i > 0 do
            prove ({pred})
            {store}
            i <- {step}
        1
    else 0"""

/// @spec-test: rule.sqrt.value@0083, rule.elementary.exponential-value@0104, rule.arithmetic.real-rounded@0107
let rounded () =
    for op in ["sqrt";"log";"exp"] do
        for named in [true;false] do
            for cmp in ["<";"<=";">";">="] do
                let prefix,left,right =
                    if named then $"let a = {op} x\n    let b = {op} y", "a", "b"
                    else "let marker = 1", $"{op} x", $"{op} y"
                let pred = if cmp.[0] = '>' then $"{right} {cmp} {left}" else $"{left} {cmp} {right}"
                verify $"rounded {op} {named} {cmp}" (cmp.Length=2) $"""let f (x: float) (y: float) : int =
    require (0.0 < x && x < y)
    {prefix}
    prove ({pred})
    0"""

/// @spec-test: rule.literal.float-rounded@0107, rule.arithmetic.real-rounded@0107, rule.arithmetic.not-fused@0108
let envelopes () =
    for delta in ["0.0000001";"1e-7";"0.000000001";"1e-9"] do
        let atZero = Double.Parse(delta,Globalization.CultureInfo.InvariantCulture)
        require (abs atZero > 1e-12) "bad independent witness"
        for lhs,rhs,valid in [delta,"0.0",false; $"(x + {delta})","x",false
                              $"(x + {delta})",$"(x + {delta})",true] do
            let expression = $"abs ({lhs} - {rhs})"
            for pred in [$"{expression} <= 1e-12"; $"0.000000000001 >= {expression}"] do
                verify pred valid $"""let f (x: float) : int =
    require (0.0 <= x && x <= 1.0)
    prove ({pred})
    0"""
    for pred,expected in ["x * x - x >= -0.26",true; "x * x - x >= -0.24",false
                          "x * (2.0 - x) <= 1.01",true; "x * (2.0 - x) <= 0.99",false] do
        verify pred expected $"""let f (x: float) : int =
    require (0.0 <= x && x <= 1.0)
    prove ({pred})
    0"""

/// @spec-test: rule.saturation.revision@0239, rule.saturation.dependencies@0239, rule.check.backstopped@0034
let revisions () =
    let cache = ["--cache-dir"; Path.Combine(work,"reuse")]
    for mode in ["prove";"check"] do
        for write in [3;3;0;0;4] do
            let statement =
                if mode = "prove" then "prove (i <= c.Pos)"
                else "result <- (check (i <= c.Pos) then 1 else 9)"
            let body = $"""type Cursor = {{ mutable Pos: int }}
let reset (t: Cursor) : unit = t.Pos <- {write}
let helper (t: Cursor) : unit = reset t
let f (c: Cursor) : int =
    let mutable result = 0
    let mutable i = 3
    if i <= c.Pos then
        while i > 0 do
            {statement}
            helper c
            i <- i - 1
    result"""
            let program = source body "0"
            let baseline = compileWith work ["--no-cache";"--jobs";"1"] program |> fst
            for flags in [cache;["--no-cache";"--jobs";"2"];["--no-cache";"--jobs";"4"]] do
                count <- count + 1
                try
                    let r,_ = compileWith work flags program
                    if write <> 0 then
                        require (r.Accepted && r.Contracts > 0 && r.Proved = r.Contracts) $"missing proof {r}"
                    elif mode = "prove" then rejected 10 r
                    else require (r.Accepted && r.Contracts > r.Proved && r.Pending > 0) $"missing guard {r}"
                    require (r=baseline) $"serial {baseline} versus reused {r}"
                with ex -> failures.Add $"revision {mode} {write} {flags} {ex.Message}"

/// @spec-test: rule.check.backstopped@0034, rule.saturation.dependencies@0239, rule.invariant.while.obligation-step@0041
let frameProgram initial write shape =
    let entry = if shape="field" then "c.Other" elif shape="receiver" then "d.Pos" else "c.Pos"
    let update =
        match shape with
        | "direct" -> $"c.Pos <- {write}"
        | "helper" -> "set c"
        | "alias" -> "forward d"
        | "first" -> $"set c\n            c.Pos <- {initial}"
        | "last" -> $"c.Pos <- {initial}\n            set c"
        | _ -> "forward c"
    $"""type Cursor = {{ mutable Pos: int; mutable Other: int }}
let set (t: Cursor) : unit = t.Pos <- {write}
let via (u: Cursor) : unit = set u
let forward (v: Cursor) : unit = via v
let f (c: Cursor) (d: Cursor) : int =
    let mutable result = 0
    let mutable i = {initial}
    if i <= {entry} then
        while i > 0 do
            result <- (check (i <= c.Pos) then 1 else 9)
            {update}
            i <- i - 1
    result"""

let frameRevisions () =
    let cache = ["--cache-dir";Path.Combine(work,"frame-reuse")]
    for shape in ["direct";"helper";"alias";"nested";"first";"last";"receiver";"field"] do
        for initial in [2;5] do
            for write in [initial;0;initial+1] do
                let expected = write >= initial && shape <> "receiver" && shape <> "field"
                let program = source (frameProgram initial write shape) "0"
                for flags in [cache;cache;["--no-cache"];["--no-cache";"--jobs";"2"]] do
                    count <- count + 1
                    try
                        let r,_ = compileWith work flags program
                        require (r.Accepted && r.Contracts=1 && (if expected then r.Proved=1 else r.Proved=0 && r.Pending>0)) $"unexpected standing {r}"
                    with ex -> failures.Add $"frame {shape} {initial} {write} {flags} {ex.Message}"


/// @spec-test: rule.check.backstopped@0034, rule.saturation.projection@0239, rule.literal.float-rounded@0107, rule.slice.required@0067, rule.slice.demand@0068, rule.string.slice-gives-string@0068
/// @spec-test: rule.slice.required@0067, rule.view.operations.supplied@0216, rule.array.operations.supplied@0216
let differential () =
    let file name = Path.Combine(work,name)
    let execute program args =
        let p = ProcessStartInfo(program,WorkingDirectory=work,UseShellExecute=false)
        for a:string in args do p.ArgumentList.Add a
        use child = Process.Start p
        child.WaitForExit()
        child.ExitCode
    let run target name body expression expected =
        count <- count + 1
        try
            let js = target="jsir"
            let program =
                if js then $"module Probe\n{body}\nlet main (_arg: int) : int = {expression}\n"
                else source body expression
            File.WriteAllText(file "Probe.clef",program)
            let output = if js then "probe.mjs" else "probe.exe"
            let rc,_,err = invoke work (["compile";"Probe.clef";"--no-cache";"-o";output] @ if js then ["--target";target] else [])
            require (rc=0) err
            let actual =
                if js then
                    File.WriteAllText(file "host.mjs","import {main} from './probe.mjs'; process.exitCode=main(0);")
                    execute "node" ["host.mjs"]
                else execute (file output) []
            require (actual=expected) $"expected {expected}, got {actual}"
        with ex -> failures.Add $"differential {target} {name} {ex.Message}"
    for target in ["cpu";"jsir"] do
        // Check the same object through a second parameter. A store of
        // zero makes the second test fail unless a later store repairs it.
        for shape in ["direct";"helper";"alias";"nested";"first";"last"] do
            for write in [0;3] do
                let body = frameProgram 3 write shape + "\nlet test () : int =\n    let c = { Pos = 3; Other = 0 }\n    f c c"
                let expected = if write = 0 && shape <> "first" then 9 else 1
                run target $"loop {shape} {write}" body "test ()" expected
        for delta in ["0.0000001";"1e-9";"0.0"] do
            let expected = if delta="0.0" then 3 else 9
            for branch in ["if";"check"] do
                let body = $"""let f (x: float) (b: bool) : int =
    if 0.0 <= x && x <= 1.0 then
        {branch} (abs ((x + {delta}) - x) <= 1e-12) || b then 3 else 9
    else 7"""
                run target $"{delta} {branch}" body "f 0.0 false" expected
        // Follow the storage returned by a recursive call, including
        // argument replacement, a nested element and two distinct copies.
        for expr,expected in
            ["[ [ 7 ] ].[0]",7; "(Array.create 1 [ 8 ]).[0]",8
             "Array.copy (a.[1..])",12; "View.toArray (a.[1..])",12
             "Array.create n 14",14; "Array.zeroCreate n",0] do
            let body = $"""let rec pass (a:int array) (n:int) : int array =
    require (n >= 0)
    decreases n
    if n = 0 then a else pass ({expr}) (n - 1)
let useResult () : int =
    let a : int array = [ 11; 12 ]
    let v = pass a 1
    if v.Length > 0 then v.[0] else 21"""
            run target expr body "useResult ()" expected
        // Inclusive endpoints, omitted defaults, empty ranges and UTF-8 snapshots.
        for expr,expected in
            ["a.[1..2]",2; "a.[..1]",2; "a.[1..]",2; "a.[*]",3
             "a.[7..5]",0; "a.[3..]",0; "a.[0.. -1]",0; "a.[-1.. -2]",0
             "bytes.[1..1]",1; "s.[1..1]",1] do
            let body = $"""let length () : int =
    let a = [ 11; 12; 13 ]
    let s = "éx"
    let bytes = String.toBytes "é"
    let b = {expr}
    b.Length"""
            run target expr body "length ()" expected
        for expr,expected in
            ["View.ofArray a",3; "View.asReadOnly (View.ofArray a)",3
             "View.toArray (View.ofArray a)",3; "View.slice 1 2 a",2
             "View.slice 2 1 a",0; "View.slice (-1) (-2) a",0] do
            let body = $"""let extent () : int =
    let a = [ 11; 12; 13 ]
    let b = {expr}
    b.Length"""
            run target expr body "extent ()" expected
        for expr in ["a.[1..2]"; "View.slice 1 2 a"] do
            let body = $"""let read () : int =
    let a = [ 11; 12; 13 ]
    let b = {expr}
    b.[0] + b.[1]"""
            run target expr body "read ()" 25
        for left,right,expected in ["[ 4; 7 ]","[ 3 ]",64; "[]","[ 4; 7; 3 ]",64; "[ 4; 7; 3 ]","[]",64; "[]","[]",0] do
            let body = $"""let joined () : int =
    let a : int array = {left}
    let b : int array = {right}
    let r = Array.rev (Array.append a b)
    if r.Length = 3 then r.[0] * 13 + r.[1] * 3 + r.[2] else r.Length"""
            run target $"{left} {right}" body "joined ()" expected

/// @spec-test: rule.saturation.dependencies@0239, rule.saturation.identity@0239, rule.equality.array@0066
let callbacks () =
    for op,ty,decl in ["Array.map","int array","";"List.map","IntList","type IntList = Nil | Cons of int * IntList"] do
        for right in ["g";"h"] do
            for flip in [false;true] do
                let a,b = if flip then right,"f" else "f",right
                let body = $"""{decl}
let f (x: int) : int = (x + 1) * (x + 1)
let g (x: int) : int = x * x + 2 * x + 1
let h (x: int) : int = x
prove expand (x: int) =
    ensure ((x + 1) * (x + 1) = x * x + 2 * x + 1)
prove lift (xs: {ty}) =
    let _ = f |> Proof.equalsPointwise g (fun x ->
        prove (expand x)
        f x |> Proof.equals (g x))
    prove ({op} {a} xs = {op} {b} xs)
    ensure (true)"""
                // At input [0] the unrelated callback returns 0 instead of 1.
                verify $"{op} {a} {b}" (right="g") body
    for order in ["Zero | One";"One | Zero"] do
        for case in ["Zero";"One"] do
            verify $"nullary {order} {case}" (case="Zero") $"""type Flag = {order}
let f (x: Flag) : int =
    require (x = Zero)
    prove (x = {case})
    0"""

try
    storage ()
    callbacks ()
    rounded ()
    envelopes ()
    revisions ()
    frameRevisions ()
    if not (Array.contains "--static" fsi.CommandLineArgs) then differential ()
finally
    Directory.Delete(work,true)
for message in failures do eprintfn "%s" message
printfn "Kernel equivalence %d passed, %d failed" (count-failures.Count) failures.Count
exit (if failures.Count = 0 then 0 else 1)
