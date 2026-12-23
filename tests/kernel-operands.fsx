#load "../../clef-lang-spec/tests/phg-saturation/Gates.fs"
open System.Diagnostics
open System.IO
open PhgSaturation

// Keep the module and call sites fixed. Change one participant at a time,
// including a repeated value and a callee-only edit, and revisit old inputs.
let work = Directory.CreateTempSubdirectory("clef-roles-").FullName
let local name = Path.Combine(work,name)
let errors = ResizeArray<string>()
let mutable total = 0
let attempt name action =
    total <- total + 1
    try action()
    with ex -> errors.Add $"{name} {ex.Message}"

let execute program args =
    let info = ProcessStartInfo(program,WorkingDirectory=work,UseShellExecute=false,CreateNoWindow=true)
    for arg:string in args do info.ArgumentList.Add arg
    use child = Process.Start info
    child.WaitForExit()
    child.ExitCode

/// @spec-test: rule.check.backstopped@0034, rule.saturation.dependencies@0239, rule.saturation.revision@0239
let replay () =
    let cache = ["--cache-dir";local "reuse"]
    let inputs = [0,0;0,1;1,0;1,1]
    // The total is 45 plus six times the bitset of false outcomes, so a
    // swap cannot hide behind the same count. All exit codes fit in a byte.
    let calls = inputs |> List.mapi (fun i (x,y) -> $"({1 <<< i} * (observe {x} {y}))") |> String.concat " + "
    for left,right,returned in ["x","y","a";"y","x","a";"y","x","a";"y","x","b";"x","x","b";"x","y","b";"x","y","a"] do
        let value x y key = if key="x" then x else y
        let results =
            [ for x,y in inputs do
                let actual = value x y (if returned="a" then left else right)
                yield actual=x ]
        let always = List.forall id results
        let expected = results |> List.mapi (fun i b -> (1 <<< i) * (if b then 3 else 9)) |> List.sum
        let description = $"select {left} {right} -> {returned}"
        let prefix = $"""let select (a: int) (b: int) : int = {returned}
let observe (x: int) (y: int) : int ="""
        let pred = $"((select {left} {right}) = x)"
        let proof = source $"{prefix}\n    prove ({pred})\n    0" "0"
        let mutable baseline = None
        for flags in [["--no-cache"];cache;["--audit-proofs";"--jobs";"2";"--no-cache"]] do
            attempt $"prove {description} {flags}" (fun () ->
                let outcome,_ = compileWith work flags proof
                if always then
                    require (outcome.Accepted && outcome.Contracts>0 && outcome.Proved=outcome.Contracts) $"missing proof {outcome}"
                else
                    rejected 4 outcome
                    require (outcome.Refuted=0) $"universal refutation of a mixed result {outcome}"
                match baseline with
                | Some clean -> require (clean=outcome) $"different standing {clean} {outcome}"
                | None -> baseline <- Some outcome)
        for branch in ["if";"check"] do
            for target in ["cpu";"jsir"] do
                attempt $"{description} {branch} {target}" (fun () ->
                    let js = target="jsir"
                    let body = $"{prefix}\n    {branch} {pred} then 3 else 9"
                    let program =
                        if js then $"module Probe\n{body}\nlet main (_arg: int) : int = {calls}\n"
                        else source body calls
                    File.WriteAllText(local "Probe.clef",program)
                    let file = if js then "probe.mjs" else "probe.exe"
                    let args = ["compile";"Probe.clef";"-o";file;"--cache-dir";local (target+"-"+branch)]
                    let rc,_,err = invoke work (args @ if js then ["--target";target] else [])
                    require (rc=0) err
                    let seen =
                        if js then
                            File.WriteAllText(local "host.mjs","import {main} from './probe.mjs'; process.exitCode=main(0);")
                            execute "node" ["host.mjs"]
                        else execute (local file) []
                    require (seen=expected) $"expected {expected} got {seen}")

try replay()
finally Directory.Delete(work,true)
for err in errors do eprintfn "%s" err
printfn "Operand checks %d passed, %d failed" (total-errors.Count) errors.Count
exit (if errors.Count=0 then 0 else 1)
