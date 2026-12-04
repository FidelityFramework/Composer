/// Serialize settled PHG device-access / obligation evidence without reinterpreting declarations.
module Core.DeviceAccessEvidence

open System.IO
open Fidelity.PHG.PhgBehavioralStores
open Fidelity.PHG.PhgRevision
module J = Core.JsonEncoding

let write (path: string) (rev: PhgRevision) =
    let obs = rev.Obligations
    let sites =
        [ for i = 0 to obs.Count - 1 do
            let ob = obs.Items.[i]
            if ob.Kind = PhgObligationKind.NonNullHandle || ob.Kind = PhgObligationKind.RegionLifetime then
                yield J.object [
                    "anchor", J.text ob.AnchorName
                    "node", J.integer ob.SiteNodeId
                    "kind", J.text (PhgObligationKind.name ob.Kind)
                    "discharged", J.boolean ob.IsDischarged
                    "loBound", J.int64 ob.LoBound
                    "hiBound", J.int64 ob.HiBound
                ] ]
    J.object [
        "schemaVersion", J.integer 1
        "authority", J.text "Fidelity.PHG settled device-access evidence"
        "scope", J.text "Static declaration checks; external mapping/hardware premises are not proved. No runtime or solver certificate."
        "sites", J.list id sites
    ]
    |> J.pretty
    |> fun text -> File.WriteAllText(path, text)
