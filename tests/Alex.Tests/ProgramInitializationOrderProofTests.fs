module Alex.Tests.ProgramInitializationOrderProofTests

open System.Diagnostics
open Xunit
open Clef.Compiler.PSGSaturation.SemanticGraph.Types

let private run executable arguments input =
    let start = ProcessStartInfo(executable)
    start.UseShellExecute <- false
    start.RedirectStandardInput <- true
    start.RedirectStandardOutput <- true
    start.RedirectStandardError <- true
    for argument in arguments do start.ArgumentList.Add argument
    use child = new Process(StartInfo = start)
    Assert.True(child.Start())
    let output, errors = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
    child.StandardInput.Write(input: string)
    child.StandardInput.Close()
    if not (child.WaitForExit 10000) then
        child.Kill true
        failwithf "%s timed out" executable
    Assert.True(child.ExitCode = 0, errors.GetAwaiter().GetResult())
    output.GetAwaiter().GetResult().Trim()

let private check ordinal count uses expected =
    let source: ObligationInfo =
        { Id = "program_initialization_order"; Kind = "program-initialization-order"; Logic = "QF_LIA"
          Statement = "finite initialization-before-read arithmetic only"; Source = "test"; Refs = []
          Body = ObligationBody.ProgramInitializationOrder(ordinal, count, uses) }
    let query = Clef.Compiler.Nanopass.ObligationDischarge.smtLib [source]
    let published = Clef.Compiler.Baker.Ingredients.PublishedFactRows.mapObligationInfo source
    let mlir = Alex.Traversal.SMTTransfer.transfer [published] |> Result.defaultWith failwith
    let exported = run "mlir-translate" ["--export-smtlib"] mlir
    Assert.Equal(expected, run "cvc5" ["--lang=smt2"; "--tlimit=5000"] query)
    Assert.Equal(expected, run "cvc5" ["--lang=smt2"; "--tlimit=5000"] exported)

[<Theory>]
[<InlineData(0, 3, 1, "unsat")>]
[<InlineData(0, 3, 3, "unsat")>]
[<InlineData(2, 3, 3, "unsat")>]
[<InlineData(1, 3, 1, "sat")>]
[<InlineData(2, 3, 1, "sat")>]
[<InlineData(0, 3, 4, "sat")>]
[<InlineData(-1, 3, 1, "sat")>]
[<InlineData(3, 3, 3, "sat")>]
[<InlineData(0, 0, 1, "sat")>]
[<InlineData(0, 3, -1, "sat")>]
[<InlineData(2147483646, 2147483647, 2147483647, "unsat")>]
let ``Source and MLIR dispatches agree on exact initialization order`` ordinal count useOrdinal expected =
    check ordinal count [useOrdinal] expected

[<Fact>]
let ``Every use is checked and an unused slot still requires a valid initializer phase`` () =
    check 0 3 [1; 2; 3] "unsat"
    check 1 3 [2; 1; 3] "sat"
    check 0 3 [] "unsat"
    check 3 3 [] "sat"
