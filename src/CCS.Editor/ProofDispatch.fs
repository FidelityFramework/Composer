namespace Clef.Compiler.Editor

open System
open System.Diagnostics
open System.Threading
open System.Threading.Tasks

/// Evidence for the exact compiler-generated query, separate from its graph obligation.
type ProofResult = {
    State: string
    Detail: string
    Solver: string
    QueryHash: string option
}

module ProofDispatch =
    /// Refutation-style source obligations only. This does not attest to lowering.
    let private checkReadyAsync
            (collect: Process -> Task<string> -> Task<string> -> Task option -> CancellationToken -> Task<string * string>)
            (solver: string) (obligation: ObligationView) (query: string) (cancellation: CancellationToken) = task {
        use solverProcess = new Process()
        solverProcess.StartInfo <- ProcessStartInfo(solver)
        solverProcess.StartInfo.UseShellExecute <- false
        solverProcess.StartInfo.RedirectStandardInput <- true
        solverProcess.StartInfo.RedirectStandardOutput <- true
        solverProcess.StartInfo.RedirectStandardError <- true
        solverProcess.StartInfo.ArgumentList.Add("--lang=smt2")
        solverProcess.StartInfo.ArgumentList.Add("--tlimit-per=2000")
        use limit = CancellationTokenSource.CreateLinkedTokenSource(cancellation)
        limit.CancelAfter(TimeSpan.FromSeconds 5.)
        let result state detail = { State = state; Detail = detail; Solver = solver; QueryHash = obligation.QueryHash }
        try
            cancellation.ThrowIfCancellationRequested()
            if not (solverProcess.Start()) then return result "error" "Solver process did not start."
            else
                let output = solverProcess.StandardOutput.ReadToEndAsync()
                let errors = solverProcess.StandardError.ReadToEndAsync()
                let input: Task = task {
                    try do! solverProcess.StandardInput.WriteLineAsync(query)
                    finally solverProcess.StandardInput.Close()
                }
                let! stdout, stderr = collect solverProcess output errors (Some input) limit.Token
                let answer = stdout.Trim()
                if solverProcess.ExitCode <> 0 then
                    return result "error" (sprintf "Solver exited %d: %s" solverProcess.ExitCode (stderr.Trim()))
                else
                    match answer with
                    | "unsat" -> return result "proved" "cvc5 returned unsat for the negated source obligation."
                    | "sat" -> return result "counterexample" "cvc5 returned sat: the source obligation does not hold under these premises."
                    | "unknown" -> return result "unknown" "cvc5 could not decide this query within the configured limit."
                    | _ -> return result "error" (sprintf "Unexpected solver response: %s %s" answer (stderr.Trim()))
        with
        | :? OperationCanceledException ->
            cancellation.ThrowIfCancellationRequested()
            return result "unknown" "Solver execution exceeded the wall-clock limit."
        | ex ->
            return result "error" ex.Message
    }

    let internal checkAsyncWithCollector collect (solver: string) (obligation: ObligationView) (cancellation: CancellationToken) = task {
        cancellation.ThrowIfCancellationRequested()
        match obligation.SmtLib with
        | Some query -> return! checkReadyAsync collect solver obligation query cancellation
        | None ->
            return { State = "unavailable"
                     Detail = "Required source premises are unavailable: " + String.concat "; " obligation.MissingPremises
                     Solver = solver; QueryHash = None }
    }

    /// The editor's explicit owner can be supervised alongside compiler tools.
    let checkOwnedAsync (owner: Composer.Hosting.ToolOwner) solver (obligation: ObligationView) = async {
        let result state detail = { State = state; Detail = detail; Solver = solver; QueryHash = obligation.QueryHash }
        match obligation.SmtLib with
        | None -> return result "unavailable" ("Required source premises are unavailable: " + String.concat "; " obligation.MissingPremises)
        | Some query ->
            let request =
                { Composer.Hosting.ToolRequest.create solver ["--lang=smt2"; "--tlimit-per=2000"] with
                    StandardInput = Some (query + "\n"); TimeoutMilliseconds = Some 5000 }
            let! answer = Composer.Hosting.Tool.run owner request
            return match answer with
                   | Error error when error.Contains("exceeded its deadline") -> result "unknown" "Solver execution exceeded the wall-clock limit."
                   | Error error -> result "error" error
                   | Ok output when output.ExitCode <> 0 -> result "error" (sprintf "Solver exited %d: %s" output.ExitCode (output.StandardError.Trim()))
                   | Ok output ->
                       match output.StandardOutput.Trim() with
                       | "unsat" -> result "proved" "cvc5 returned unsat for the negated source obligation."
                       | "sat" -> result "counterexample" "cvc5 returned sat: the source obligation does not hold under these premises."
                       | "unknown" -> result "unknown" "cvc5 could not decide this query within the configured limit."
                       | answer -> result "error" (sprintf "Unexpected solver response: %s %s" answer (output.StandardError.Trim()))
    }

    /// CLR compatibility edge for existing LSP callers. The scoped owner is
    /// drained even when cancellation prevents entering the cold observation.
    let checkAsync solver obligation (cancellation: CancellationToken) = task {
        cancellation.ThrowIfCancellationRequested()
        let owner = Composer.Hosting.ManagedTools.create()
        let mutable failure = None
        let mutable outcome = None
        try
            let! result = Async.StartAsTask(checkOwnedAsync owner solver obligation, cancellationToken = cancellation)
            outcome <- Some result
        with error -> failure <- Some error
        owner.Seal()
        let! closed = Async.StartAsTask(owner.RetireAsync(), cancellationToken = CancellationToken.None)
        match failure, closed, outcome with
        | Some error, _, _ -> return raise error
        | _, Error error, _ -> return raise (InvalidOperationException error)
        | _, _, Some result -> return result
        | _ -> return failwith "Solver observation produced no result."
    }
