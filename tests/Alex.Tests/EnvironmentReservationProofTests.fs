module Alex.Tests.EnvironmentReservationProofTests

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

[<Fact>]
let ``Environment reservations have matching source and exported MLIR counterexamples`` () =
    let full bytes alignment capacity space grain =
        ObligationBody.EnvironmentStorageReservation(Some bytes, Some alignment, Some capacity, Some space, Some grain)
    let cases = [full 17 8 32L 16 16, "unsat"; full 17 8 31L 16 16, "sat"
                 full 16 8 16L 16 16, "unsat"; full 8 16 1024L 8 16, "sat"
                 full 8 3 1024L 16 16, "sat"; full 8 8 1024L 16 0, "sat"
                 full 8 8 1024L 16 3, "sat"; full 0 8 1024L 16 16, "sat"
                 full -1 8 1024L 16 16, "sat"
                 full System.Int32.MaxValue 1 System.Int64.MaxValue 16 16, "unsat"
                 ObligationBody.EnvironmentStorageReservation(None, Some 8, Some 1024L, Some 16, Some 16), "sat"
                 ObligationBody.EnvironmentStorageReservation(Some 8, Some 8, None, None, None), "sat"]
    for index, (body, expected) in List.indexed cases do
        let source: ObligationInfo =
            { Id = "environment_reservation_transfer"; Kind = "environment-storage-reservation"; Logic = "QF_LIA"
              Statement = "individual reservation, no lifetime or aggregate claim"; Source = "test"; Refs = []; Body = body }
        let query = Clef.Compiler.Nanopass.ObligationDischarge.smtLib [source]
        let published = Clef.Compiler.Baker.Ingredients.PublishedFactRows.mapObligationInfo source
        let mlir = Alex.Traversal.SMTTransfer.transfer [published] |> Result.defaultWith failwith
        let exported = run "mlir-translate" ["--export-smtlib"] mlir
        let sourceResult = run "cvc5" ["--lang=smt2"; "--tlimit=5000"] query
        let mlirResult = run "cvc5" ["--lang=smt2"; "--tlimit=5000"] exported
        Assert.True((sourceResult = expected), sprintf "Source case %d: expected %s, got %s" index expected sourceResult)
        Assert.True((mlirResult = expected), sprintf "MLIR case %d: expected %s, got %s" index expected mlirResult)
