module Alex.Tests.SequencePullProofTests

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

let private step label suspend successors remaining: FiniteSequencePullStep =
    { Label = label; Suspend = suspend; Successors = successors; Remaining = remaining }

let private model entry maximum steps: FiniteSequencePullModel =
    { Entry = entry; MaximumPulls = maximum; Steps = steps }

let private two =
    model 10 2I [step 10 true [20] 2I; step 20 true [30] 1I; step 30 false [] 0I]

let private certificate = function
    | "valid-two" -> two
    | "valid-branch" ->
        model 10 2I [step 10 false [20; 30] 2I; step 20 true [40] 2I; step 30 false [40] 1I; step 40 true [] 1I]
    | "valid-zero" -> model 10 0I [step 10 false [] 0I]
    | "valid-zero-weight-cycle" ->
        // No successful pull occurs on this cycle. The certificate bounds
        // pulls without proving termination; source admission is separate.
        model 10 0I [step 10 false [10] 0I]
    | "understated-count" -> { two with MaximumPulls = 1I }
    | "insufficient-step-budget" ->
        // The first successor fits; the second must also be checked.
        model 10 2I [step 10 false [20; 30] 1I; step 20 false [] 0I; step 30 true [40] 2I; step 40 true [] 1I]
    | "insufficient-terminal-budget" -> model 10 0I [step 10 true [] 0I]
    | "negative-budget" ->
        // A zero-weight self edge satisfies its edge inequality even at -1;
        // the explicit nonnegative budget premise must reject it.
        model 10 0I [step 10 false [10] (-1I)]
    | "negative-count" -> model 10 (-1I) [step 10 false [] 0I]
    | "dangling-edge" -> model 10 0I [step 10 false [99] 0I]
    | "duplicate-label" -> model 10 0I [step 10 false [] 0I; step 10 false [] 0I]
    | "missing-entry" -> model 99 0I [step 10 false [] 0I]
    | "empty-steps" -> model 10 0I []
    | "positive-yield-cycle" -> model 10 1I [step 10 true [20] 1I; step 20 false [10] 1I]
    | scenario -> failwithf "Unknown certificate scenario: %s" scenario

[<Theory>]
[<InlineData("valid-two", "unsat")>]
[<InlineData("valid-branch", "unsat")>]
[<InlineData("valid-zero", "unsat")>]
[<InlineData("valid-zero-weight-cycle", "unsat")>]
[<InlineData("understated-count", "sat")>]
[<InlineData("insufficient-step-budget", "sat")>]
[<InlineData("insufficient-terminal-budget", "sat")>]
[<InlineData("negative-budget", "sat")>]
[<InlineData("negative-count", "sat")>]
[<InlineData("dangling-edge", "sat")>]
[<InlineData("duplicate-label", "sat")>]
[<InlineData("missing-entry", "sat")>]
[<InlineData("empty-steps", "sat")>]
[<InlineData("positive-yield-cycle", "sat")>]
let ``Source and MLIR dispatches validate finite pull certificate arithmetic and shape`` scenario expected =
    // This checks the supplied finite certificate, not whether Baker's graph
    // inventory includes every source transition or proves native execution.
    let source: ObligationInfo =
        { Id = "finite_sequence_pull"; Kind = "finite-sequence-pull"; Logic = "QF_LIA"
          Statement = "finite pull certificate arithmetic and closed label shape only"
          Source = "test"; Refs = []; Body = ObligationBody.FiniteSequencePull(certificate scenario) }
    let query = Clef.Compiler.Nanopass.ObligationDischarge.smtLib [source]
    let published = Clef.Compiler.Baker.Ingredients.PublishedFactRows.mapObligationInfo source
    let mlir = Alex.Traversal.SMTTransfer.transfer [published] |> Result.defaultWith failwith
    let exported = run "mlir-translate" ["--export-smtlib"] mlir
    Assert.Equal(expected, run "cvc5" ["--lang=smt2"; "--tlimit=5000"] query)
    Assert.Equal(expected, run "cvc5" ["--lang=smt2"; "--tlimit=5000"] exported)
