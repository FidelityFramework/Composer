/// Snapshot-scoped PHG proof & two-sided correspondence types.
///
/// Honors the Forgejo architecture contracts:
///   - Obligations reside in `Fidelity.PHG.PhgRevision.Obligations` above the witness boundary.
///   - Side 1 (source/graph) discharges Tier 1/2 obligations via `cvc5` and hands Tier 3/4 to Rocq.
///   - Side 2 (artifact) checks `{clef.obligations = [...]}` + `09_obligations.mlir` + zero `llvm.*`
///     immediately post-flattening, before any target lowering transform (*"Check first, then transform"*).
module Core.Types.WitnessArtifacts

open System
open Fidelity.PHG.PhgRevision

/// Actual external-tool evidence for one stage of this compile invocation.
/// These records describe solver-dependent checks, not Rocq certificates.
type ProofTool = {
    Executable: string
    Sha256: string
    Version: string
    Arguments: string list
}

type ProofOutcome = {
    Anchor: string
    Source: string
    Verdict: string
    Tier: string
    Logic: string
    PremiseSha256: string
}

type ProofStageEvidence = {
    Invocation: Guid
    Stage: string
    InputSha256: string
    QuerySha256: string
    Tools: ProofTool list
    Outcomes: ProofOutcome list
    StandardOutput: string
    StandardError: string
}

/// Content-addressed identity of a settled `PhgRevision` (`FPHGIDX4` binary SHA-256).
type RevisionDigest = {
    Sha256: string
    NodeCount: int
    ObligationCount: int
}

/// Created only by the current-invocation source solver dispatch.
/// Retaining the `PhgRevision` and its `FPHGIDX4` digest binds the receipt to one settled graph.
[<NoEquality; NoComparison>]
type SourceProofReceipt = {
    Revision: PhgRevision
    Digest: RevisionDigest
    Anchors: string[]
    Query: string
    Evidence: ProofStageEvidence
    Elision: Fidelity.PHG.Mlir.SmtElisionGate.SmtElisionResult
}

/// Created only immediately post-flattening (*"Check first, then transform"*) after verifying
/// zero `llvm.*` ops (`ALEX004`) and 1-for-1 obligation anchor correspondence in portable MLIR.
[<NoEquality; NoComparison>]
type PortableCorrespondenceReceipt = {
    Digest: RevisionDigest
    PortableMlirSha256: string
    VerifiedAnchorCount: int
    ObligationsSmt2Sha256: string option
    ArtifactEvidence: ProofStageEvidence option
}

/// Complete two-sided witness catalog carried into a target backend.
[<NoEquality; NoComparison>]
type Catalog = {
    Digest: RevisionDigest
    SourceProof: SourceProofReceipt option
    Correspondence: PortableCorrespondenceReceipt
    PortableMlirSha256: string
}
