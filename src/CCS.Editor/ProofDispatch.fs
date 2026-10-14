namespace Clef.Compiler.Editor

open System
open System.Diagnostics
open System.Threading
open System.Threading.Tasks

/// Evidence for the exact compiler-generated query, separate from its graph obligation.
type ProofResult =
    {
        State: string
        Detail: string
        Solver: string
        QueryHash: string option
    }

module ProofDispatch =
    let private result solver (obligation: ObligationView) state detail =
        {
            State = state
            Detail = detail
            Solver = solver
            QueryHash = obligation.QueryHash
        }

    // Only classify checker responses. The compiler/public predicate owner
    // supplies both queries; no premise or conditional law is reconstructed here.
    let private dispatch run solver (obligation: ObligationView) =
        async {
            let outcome = result solver obligation

            match obligation.SmtLib with
            | None ->
                return
                    { outcome
                          (if obligation.Role.IsSome then "pending" else "unavailable")
                          ("Required source premises are unavailable: "
                           + String.concat "; " obligation.MissingPremises) with
                        QueryHash = None
                    }
            | Some _ when obligation.Role.IsSome && obligation.PremisesSmtLib.IsNone ->
                return
                    { outcome "pending" "The compiler supplied no conditional premise query." with
                        QueryHash = None
                    }
            | Some query ->
                let! readiness =
                    async {
                        match obligation.PremisesSmtLib with
                        | None -> return Ok()
                        | Some premises ->
                            let! observed = run premises

                            return
                                match observed with
                                | Error error -> Error error
                                | Ok "sat" -> Ok()
                                | Ok "unsat" ->
                                    Error(
                                        outcome
                                            "vacuous"
                                            "The stated conditional premises are inconsistent; no discharge is accepted."
                                    )
                                | Ok "unknown" ->
                                    Error(
                                        outcome "unknown" "cvc5 could not establish satisfiable conditional premises."
                                    )
                                | Ok answer -> Error(outcome "error" ("Unexpected premise solver response: " + answer))
                    }

                match readiness with
                | Error refusal -> return refusal
                | Ok() ->
                    let! observed = run query

                    return
                        match observed with
                        | Error error -> error
                        | Ok "unsat" when obligation.Role.IsSome ->
                            outcome
                                "proved"
                                "cvc5 returned unsat after satisfiable premises: the source claim holds under the stated hypotheses."
                        | Ok "unsat" -> outcome "proved" "cvc5 returned unsat for the negated source obligation."
                        | Ok "sat" when obligation.Role.IsSome ->
                            outcome "refuted" "cvc5 returned a counterexample under the stated hypotheses."
                        | Ok "sat" ->
                            outcome
                                "counterexample"
                                "cvc5 returned sat: the source obligation does not hold under these premises."
                        | Ok "unknown" ->
                            outcome "unknown" "cvc5 could not decide this query within the configured limit."
                        | Ok answer -> outcome "error" ("Unexpected solver response: " + answer)
        }

    let private processQuery
        (collect: Process -> Task<string> -> Task<string> -> Task option -> CancellationToken -> Task<string * string>)
        solver
        (obligation: ObligationView)
        (cancellation: CancellationToken)
        (query: string)
        =
        async {
            let outcome = result solver obligation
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

            try
                cancellation.ThrowIfCancellationRequested()

                if not (solverProcess.Start()) then
                    return Error(outcome "error" "Solver process did not start.")
                else
                    let output = solverProcess.StandardOutput.ReadToEndAsync()
                    let errors = solverProcess.StandardError.ReadToEndAsync()

                    let input: Task =
                        task {
                            try
                                do! solverProcess.StandardInput.WriteLineAsync(query)
                            finally
                                solverProcess.StandardInput.Close()
                        }
                    // The collector owns physical process completion. Explicit
                    // cancellation cannot abandon that join via an ambient async.
                    let! stdout, stderr =
                        Fidelity.FSharp.Incremental.Hosting.ClrInterop.fromUncancelledTask (fun () ->
                            collect solverProcess output errors (Some input) limit.Token)

                    if solverProcess.ExitCode <> 0 then
                        return
                            Error(
                                outcome "error" (sprintf "Solver exited %d: %s" solverProcess.ExitCode (stderr.Trim()))
                            )
                    else
                        return Ok(stdout.Trim())
            with
            | :? OperationCanceledException ->
                cancellation.ThrowIfCancellationRequested()
                return Error(outcome "unknown" "Solver execution exceeded the wall-clock limit.")
            | ex -> return Error(outcome "error" ex.Message)
        }

    let internal checkAsyncWithCollector collect solver (obligation: ObligationView) (cancellation: CancellationToken) =
        cancellation.ThrowIfCancellationRequested()

        dispatch (processQuery collect solver obligation cancellation) solver obligation
        |> fun work -> Async.StartAsTask(work, cancellationToken = CancellationToken.None)

    /// The editor's explicit owner can be supervised alongside compiler tools.
    let checkOwnedAsync (owner: Composer.Hosting.ToolOwner) solver (obligation: ObligationView) =
        let run query =
            async {
                let request =
                    { Composer.Hosting.ToolRequest.create solver [ "--lang=smt2"; "--tlimit-per=2000" ] with
                        StandardInput = Some(query + "\n")
                        TimeoutMilliseconds = Some 5000
                    }

                let! answer = Composer.Hosting.Tool.run owner request
                let outcome = result solver obligation

                return
                    match answer with
                    | Error error when error.Contains("exceeded its deadline") ->
                        Error(outcome "unknown" "Solver execution exceeded the wall-clock limit.")
                    | Error error -> Error(outcome "error" error)
                    | Ok output when output.ExitCode <> 0 ->
                        Error(
                            outcome
                                "error"
                                (sprintf "Solver exited %d: %s" output.ExitCode (output.StandardError.Trim()))
                        )
                    | Ok output -> Ok(output.StandardOutput.Trim())
            }

        dispatch run solver obligation

    let checkAsync solver (obligation: ObligationView) (cancellation: CancellationToken) : Task<ProofResult> =
        task {
            cancellation.ThrowIfCancellationRequested()
            let owner = Composer.Hosting.ManagedTools.create()
            let mutable outcome = None

            let mutable failure: System.Runtime.ExceptionServices.ExceptionDispatchInfo option =
                None

            try
                let! result =
                    Async.StartAsTask(
                        checkOwnedAsync owner solver obligation,
                        cancellationToken = cancellation
                    )

                outcome <- Some result
            with error ->
                failure <- Some(System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture error)

            owner.Seal()
            let! closed =
                Async.StartAsTask(owner.RetireAsync(), cancellationToken = CancellationToken.None)

            match failure, closed, outcome with
            | Some error, _, _ ->
                error.Throw()
                return Unchecked.defaultof<ProofResult>
            | _, Error error, _ -> return raise (InvalidOperationException error)
            | _, _, Some result -> return result
            | _ -> return failwith "Solver observation produced no result."
        }
