namespace Clef.Compiler.Editor

open System
open System.IO
open System.Threading
open System.Threading.Tasks
module Discharge = Clef.Compiler.Nanopass.ObligationDischarge

/// One obligation's design-time result exactly as clef produced it (Composer #128).
/// `Receipt` is clef's `ObligationDischarge` receipt, unchanged: its typed verdict,
/// per-clause non-vacuity, premise and evidence stages and participants. `Detail`
/// is the receipt's reason verbatim, absent only when clef proved the obligation.
/// `State` classifies the typed verdict for the clefProofs v1 wire; it adds no
/// wording. The editor runs no solver and constructs no query or verdict.
type ProofResult =
    {
        State: string
        Detail: string option
        /// The solver clef resolves for its design-time run.
        Solver: string
        QueryHash: string option
        Receipt: Discharge.ObligationReceipt option
    }

module ProofReceipts =
    /// The editor's design-time budget: two seconds for each solver query and
    /// five seconds of wall clock for one obligation's run.
    let budget: Discharge.DesignTimeBudget =
        { PerQuery = TimeSpan.FromSeconds 2.
          Total = TimeSpan.FromSeconds 5. }

    /// The cvc5 executable selected by clef, including an explicit override.
    let solver () =
        match Environment.GetEnvironmentVariable "CLEF_CVC5" with
        | null | "" -> Discharge.resolveSolver (Environment.GetEnvironmentVariable "PATH") File.Exists
        | path -> path

    /// The clefProofs v1 display class of clef's typed verdict. Every vacuity
    /// refusal (inconsistent premises, a clause valid without premises, ignored
    /// participants) is `vacuous`; the receipt keeps which one and its detail.
    let state verdict =
        match verdict with
        | Discharge.DesignTimeVerdict.Proved -> "proved"
        | Discharge.DesignTimeVerdict.Refuted -> "refuted"
        | Discharge.DesignTimeVerdict.VacuousPremises
        | Discharge.DesignTimeVerdict.ValidWithoutPremises _
        | Discharge.DesignTimeVerdict.IgnoresParticipants _ -> "vacuous"
        | Discharge.DesignTimeVerdict.Pending _ -> "pending"
        | Discharge.DesignTimeVerdict.Undecided _ -> "unknown"
        | Discharge.DesignTimeVerdict.SolverUnavailable -> "unavailable"

    let private ofReceipt (obligation: ObligationView) (receipt: Discharge.ObligationReceipt) =
        {
            State = state receipt.Verdict
            Detail = receipt.Reason
            Solver = solver ()
            QueryHash = obligation.QueryHash
            Receipt = Some receipt
        }

    let internal receiptWith budget overrideProjection (obligation: ObligationView) =
        match Discharge.designTimeReceiptsWithProjectionOverride budget overrideProjection [ obligation.Obligation ] with
        | [ receipt ] when receipt.ObligationId = obligation.Id -> ofReceipt obligation receipt
        | receipts ->
            {
                State = "unavailable"
                Detail = Some (sprintf "clef returned %d design-time receipts for obligation '%s'" receipts.Length obligation.Id)
                Solver = solver ()
                QueryHash = obligation.QueryHash
                Receipt = None
            }

    /// clef's run is synchronous and bounded by the budget. A caller's
    /// cancellation is observed before it starts and again after it completes,
    /// so cancellation is never reported as a verdict and never abandons the
    /// solver work clef owns.
    let internal checkAsyncWith budget overrideProjection (obligation: ObligationView) (cancellation: CancellationToken) =
        task {
            cancellation.ThrowIfCancellationRequested()

            let! result =
                Task.Run((fun () -> receiptWith budget overrideProjection obligation), CancellationToken.None)

            cancellation.ThrowIfCancellationRequested()
            return result
        }

    let checkAsync (obligation: ObligationView) (cancellation: CancellationToken) : Task<ProofResult> =
        checkAsyncWith budget (fun _ -> None) obligation cancellation
