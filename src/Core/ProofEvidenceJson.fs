/// The existing proof receipt schema, expressed without reflection serialization.
module Core.ProofEvidenceJson

open Core.Types.WitnessArtifacts
module J = Core.JsonEncoding

let tool (value: ProofTool) =
    J.object [ "Executable", J.text value.Executable; "Sha256", J.text value.Sha256
               "Version", J.text value.Version; "Arguments", J.list J.text value.Arguments ]

let outcome (value: ProofOutcome) =
    J.object [ "Anchor", J.text value.Anchor; "Source", J.text value.Source; "Verdict", J.text value.Verdict
               "Tier", J.text value.Tier; "Logic", J.text value.Logic; "PremiseSha256", J.text value.PremiseSha256 ]

let stage (value: ProofStageEvidence) =
    J.object [ "Invocation", J.guid value.Invocation; "Stage", J.text value.Stage
               "InputSha256", J.text value.InputSha256; "QuerySha256", J.text value.QuerySha256
               "Tools", J.list tool value.Tools; "Outcomes", J.list outcome value.Outcomes
               "StandardOutput", J.text value.StandardOutput; "StandardError", J.text value.StandardError ]
