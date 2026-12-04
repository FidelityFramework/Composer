namespace Clef.Compiler.Editor

open System
open System.IO
open System.Text
open System.Threading
open System.Threading.Tasks
open Fidelity.PHG.PhgBehavioralStores
open Fidelity.PHG.Mlir.NativeToolchainRunner

/// One obligation's design-time solver result over `Fidelity.PHG.PhgObligation`.
type ProofResult = {
    State: string
    Detail: string option
    Solver: string
    QueryHash: string option
    Receipt: ObligationReceipt option
}

module ProofReceipts =
    let budget : DesignTimeBudget = {
        PerQuery = TimeSpan.FromSeconds 2.
        Total = TimeSpan.FromSeconds 5.
    }

    let solver () : string =
        match Environment.GetEnvironmentVariable "CLEF_CVC5" with
        | null | "" ->
            let candidates =
                [ @"C:\tools\cvc5\cvc5-1.3.0\bin\cvc5.exe"
                  @"C:\tools\cvc5\bin\cvc5.exe" ]
            candidates |> List.tryFind File.Exists |> Option.defaultValue "cvc5"
        | path -> path

    let state (verdict: DesignTimeVerdict) : string =
        match verdict with
        | DesignTimeVerdict.Proved -> "proved"
        | DesignTimeVerdict.Refuted -> "refuted"
        | DesignTimeVerdict.VacuousPremises
        | DesignTimeVerdict.ValidWithoutPremises _
        | DesignTimeVerdict.IgnoresParticipants _ -> "vacuous"
        | DesignTimeVerdict.Pending _ -> "pending"
        | DesignTimeVerdict.Undecided _ -> "unknown"
        | DesignTimeVerdict.SolverUnavailable -> "unavailable"

    let private runSingle (obligation: ObligationView) : ProofResult =
        let ob = obligation.Obligation
        if ob.Status = PhgObligationStatus.DischargedStatically then
            let receipt = {
                ObligationId = obligation.Id
                Verdict = DesignTimeVerdict.Proved
                Reason = None
                Participants = [ sprintf "node_%d" ob.SiteNodeId ]
                IgnoredParticipants = []
                Premises = []
                NonVacuity = []
                Evidence = [
                    { Stage = "static-phg"
                      ObligationId = obligation.Id
                      ClauseIndex = None
                      Clause = None
                      ParticipantVariables = [ "x" ]
                      Verdict = "unsat"
                      Query = obligation.SmtLib |> Option.defaultValue "" }
                ]
            }
            { State = "proved"; Detail = None; Solver = "phg-static"; QueryHash = obligation.QueryHash; Receipt = Some receipt }
        else
            match obligation.SmtLib with
            | None ->
                let receipt = {
                    ObligationId = obligation.Id
                    Verdict = DesignTimeVerdict.Pending obligation.MissingPremises
                    Reason = Some "Pending missing premises"
                    Participants = []
                    IgnoredParticipants = []
                    Premises = []
                    NonVacuity = []
                    Evidence = []
                }
                { State = "pending"; Detail = receipt.Reason; Solver = solver (); QueryHash = None; Receipt = Some receipt }
            | Some smt ->
                match verifySmtWithCvc5 (Encoding.UTF8.GetBytes smt) with
                | Error err ->
                    let receipt = {
                        ObligationId = obligation.Id
                        Verdict = DesignTimeVerdict.SolverUnavailable
                        Reason = Some err
                        Participants = []
                        IgnoredParticipants = []
                        Premises = []
                        NonVacuity = []
                        Evidence = []
                    }
                    { State = "unavailable"; Detail = Some err; Solver = solver (); QueryHash = obligation.QueryHash; Receipt = Some receipt }
                | Ok verdicts ->
                    let vStr = if verdicts.Length > 0 then verdicts.[0] else "unknown"
                    let verdict, detail =
                        match vStr with
                        | "unsat" -> DesignTimeVerdict.Proved, None
                        | "sat" -> DesignTimeVerdict.Refuted, Some "Counterexample found by cvc5"
                        | other -> DesignTimeVerdict.Undecided other, Some ("Solver returned: " + other)
                    let receipt = {
                        ObligationId = obligation.Id
                        Verdict = verdict
                        Reason = detail
                        Participants = [ sprintf "node_%d" ob.SiteNodeId ]
                        IgnoredParticipants = []
                        Premises = []
                        NonVacuity = []
                        Evidence = [
                            { Stage = "cvc5"
                              ObligationId = obligation.Id
                              ClauseIndex = None
                              Clause = None
                              ParticipantVariables = [ "x" ]
                              Verdict = vStr
                              Query = smt }
                        ]
                    }
                    { State = state verdict; Detail = detail; Solver = solver (); QueryHash = obligation.QueryHash; Receipt = Some receipt }

    let checkAsync (obligation: ObligationView) (cancellation: CancellationToken) : Task<ProofResult> =
        task {
            cancellation.ThrowIfCancellationRequested()
            let! result = Task.Run((fun () -> runSingle obligation), CancellationToken.None)
            cancellation.ThrowIfCancellationRequested()
            return result
        }
