/// Two-sided post-flattening correspondence validator for `Fidelity.PHG.Mlir` portable output.
///
/// Enforces:
///   1. Zero `llvm.*` / `!llvm` ops in portable witnessed MLIR (`ALEX004` / `Thin_Middle_End_Design` §2).
///   2. 1-for-1 obligation anchor correspondence between `PhgRevision.Obligations`,
///      `{clef.obligations = [...]}` in portable MLIR, and `09_obligations.mlir` SMT carrier.
///   3. Admission gate: no `Violated` or undischarged `PendingSolver` obligations may enter native codegen.
module Core.WitnessArtifacts

open System
open System.Security.Cryptography
open System.Text
open Fidelity.PHG.PhgBehavioralStores
open Fidelity.PHG.PhgRevision
open Fidelity.PHG.Mlir.PhgMlirEmitter
open Core.Types.WitnessArtifacts

let sha256Bytes (bytes: byte[]) : string =
    SHA256.HashData(bytes) |> Convert.ToHexString

let sha256Text (text: string) : string =
    Encoding.UTF8.GetBytes(text) |> sha256Bytes

let computeRevisionDigest (rev: PhgRevision) : RevisionDigest =
    let fphgBytes = ClefCompilerService.ProjectService.encodeRevisionBinary rev
    { Sha256 = sha256Bytes fphgBytes
      NodeCount = rev.TotalNodeCount
      ObligationCount = rev.Obligations.Count }

/// Verify source obligation readiness above the witness boundary:
/// any statically `Violated` obligation on a reachable node refuses native emission.
/// `PendingSolver` runtime-checked obligations (e.g., symbolic divisors/indices where `cvc5`
/// returned `sat`) retain their runtime `cf.assert` guards per `PhgInvariants.smt_elision_sound`.
let validateSourceReadiness (rev: PhgRevision) : Result<unit, string> =
    let obs = rev.Obligations
    let mutable err : string option = None
    let mutable i = 0
    while i < obs.Count && err.IsNone do
        let ob = obs.Items.[i]
        let reachable = ob.SiteNodeId < 0 || (ob.SiteNodeId < rev.TotalNodeCount && Fidelity.PHG.PhgRevision.Bitset.test rev.Reachable ob.SiteNodeId)
        if reachable && ob.Status = PhgObligationStatus.Violated then
            err <- Some $"Proof obligation '{ob.AnchorName}' ({PhgObligationKind.name ob.Kind} at node {ob.SiteNodeId}) is statically violated; native emission refused"
        i <- i + 1
    match err with
    | Some reason -> Error reason
    | None -> Ok ()

/// Check first, then transform (`Obligation_Residency_Design` §5):
/// validate portable MLIR immediately after flattening and before any target lowering pass.
let verifyPortableBundle
    (rev: PhgRevision)
    (digest: RevisionDigest)
    (sourceProof: SourceProofReceipt option)
    (bundle: PortableMlirBundle)
    : Result<Catalog, string> =
    match sourceProof with
    | Some receipt when receipt.Digest.Sha256 <> digest.Sha256 ->
        Error "Source proof receipt digest does not match the current settled PhgRevision"
    | _ ->
        validateSourceReadiness rev
        |> Result.bind (fun () ->
            verifyObligationCorrespondence rev bundle.PortableMlir bundle.ObligationsSmt2
            |> Result.map (fun verifiedCount ->
                let mlirHash = sha256Bytes bundle.PortableMlir
                let smtHash = bundle.ObligationsSmt2 |> Option.map sha256Bytes
                let correspondence =
                    { Digest = digest
                      PortableMlirSha256 = mlirHash
                      VerifiedAnchorCount = verifiedCount
                      ObligationsSmt2Sha256 = smtHash
                      ArtifactEvidence = None }
                { Digest = digest
                  SourceProof = sourceProof
                  Correspondence = correspondence
                  PortableMlirSha256 = mlirHash }))

/// Validate that a `Catalog` matches the exact `PortableMlir` byte payload entering a backend.
let validateForBackend (portableMlir: byte[]) (catalog: Catalog option) : Result<Catalog, string> =
    match catalog with
    | None -> Error "Target backend requires a current PHG witness catalog"
    | Some cat ->
        let actualHash = sha256Bytes portableMlir
        if actualHash <> cat.PortableMlirSha256 then
            Error "Portable MLIR payload hash differs from the verified witness catalog"
        else
            match verifyPortableMlirNoLlvmDialect (ReadOnlySpan<byte>(portableMlir)) with
            | Error e -> Error e
            | Ok () -> Ok cat
