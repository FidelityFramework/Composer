#load "../../clef-lang-spec/tests/phg-saturation/Gates.fs"
open System.IO
open PhgSaturation

// Synthetic declarations are checked through IR emission only. The host
// derives the expected ranges directly from signedness and width. Require
// the explicit solver receipt in addition to kernel and emission agreement.
let work = Directory.CreateTempSubdirectory("clef-abi-").FullName
let failures = ResizeArray<string>()
let mutable tests,queries = 0,0

/// @spec-test: rule.width-inference.boundary-coverage@0170, rule.width-inference.unbounded-refused@0170
let checkRange width signed =
    let ty = (if signed then "Sint" else "Uint") + string width
    let span = 1L <<< width
    let lo = if signed then -(span/2L) else 0L
    let hi = lo + span - 1L
    let test a b expected =
        let program = $"""module RangeProbe
[<FidelityExtern("c", "takes_two", Ret = Sint32)>]
val take ([<Abi({ty})>] a: int) ([<Abi({ty})>] b: int) : int
let f (x: int) : int =
    take ({a}) ({b})
"""
        File.WriteAllText(Path.Combine(work,"RangeProbe.clef"),program)
        for smt in [false;true] do
            tests <- tests+1
            let ir = Path.Combine(work,$"case{tests}.mlir")
            try
                let flags = ["compile";"RangeProbe.clef";"--no-cache";"--analysis";"--emit-ir";"-o";ir]
                let rc,stdout,stderr = invoke work (flags @ if smt then ["--smt"] else [])
                let output = stdout + stderr
                match expected with
                | Some(code:string) ->
                    require (rc=1 && not(File.Exists ir) && output.Contains(code)) output
                | None ->
                    require (rc=0 && File.Exists ir && output.Contains("2/2 discharged") && output.Contains("sat: 0")) output
                    if smt then
                        require (output.Contains("cvc5 checked 2 of 2 ABI intervals. Kernel results unchanged.")) output
                        queries <- queries+2
            with ex -> failures.Add $"{ty} ({a}, {b}) smt={smt} {ex.Message}"
    test (string lo) (string hi) None
    test (string hi) (string lo) None
    test (string (lo-1L)) (string hi) (Some "CLEF3064")
    test (string lo) (string (hi+1L)) (Some "CLEF3064")
    test "x" (string hi) (Some "CLEF3065")
    test (string lo) "x" (Some "CLEF3065")

try
    for width in [8;16;32] do
        for signed in [false;true] do checkRange width signed
finally Directory.Delete(work,true)
for failure in failures do eprintfn "%s" failure
printfn "ABI checks %d passed, %d failed. cvc5 checked %d intervals." (tests-failures.Count) failures.Count queries
exit (if failures.Count=0 && queries=24 then 0 else 1)
