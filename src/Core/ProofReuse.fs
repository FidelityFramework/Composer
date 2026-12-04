/// Content-addressed proof receipt caching keyed by `FPHGIDX4` digest + solver binary SHA-256.
/// Never reuses a receipt across changed graph structure or changed solver executable identity.
module Core.ProofReuse

open System
open System.IO
open System.Text
open Core.Types.WitnessArtifacts
module J = Core.JsonEncoding

let private cachePath (artifactsDir: string) (digestSha256: string) =
    Path.Combine(artifactsDir, "proof-cache", digestSha256 + ".json")

/// Persist a verified source proof receipt atomically under the artifacts directory.
let saveReceipt (artifactsDir: string) (receipt: SourceProofReceipt) : Result<string, string> =
    try
        let target = cachePath artifactsDir receipt.Digest.Sha256
        Directory.CreateDirectory(Path.GetDirectoryName target) |> ignore
        let payload =
            J.object [
                "schemaVersion", J.integer 2
                "revisionSha256", J.text receipt.Digest.Sha256
                "nodeCount", J.integer receipt.Digest.NodeCount
                "obligationCount", J.integer receipt.Digest.ObligationCount
                "anchors", J.array J.text receipt.Anchors
                "evidence", Core.ProofEvidenceJson.stage receipt.Evidence
            ]
            |> J.pretty
        let tmp = target + "." + Guid.NewGuid().ToString("N") + ".tmp"
        File.WriteAllText(tmp, payload, Encoding.UTF8)
        File.Move(tmp, target, true)
        Ok target
    with ex ->
        Error ("Failed to persist proof receipt: " + ex.Message)

/// Check whether a valid cached receipt exists for the exact `FPHGIDX4` digest and `cvc5` SHA-256.
let hasMatchingCachedReceipt (artifactsDir: string) (digestSha256: string) (expectedSolverSha256: string) : bool =
    let target = cachePath artifactsDir digestSha256
    if not (File.Exists target) then false
    else
        try
            let text = File.ReadAllText target
            match J.tryParse text with
            | Error _ -> false
            | Ok doc ->
                match J.tryField "revisionSha256" doc, J.tryField "evidence" doc with
                | Ok revNode, Ok evNode ->
                    match J.tryAsText revNode, J.tryField "Tools" evNode with
                    | Ok savedRev, Ok toolsNode when savedRev = digestSha256 ->
                        match J.tryAsArray toolsNode with
                        | Ok tools ->
                            tools |> List.exists (fun t ->
                                match J.tryField "Sha256" t |> Result.bind J.tryAsText with
                                | Ok sha -> String.Equals(sha, expectedSolverSha256, StringComparison.OrdinalIgnoreCase)
                                | Error _ -> false)
                        | Error _ -> false
                    | _ -> false
                | _ -> false
        with _ -> false
