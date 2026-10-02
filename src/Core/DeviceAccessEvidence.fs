/// Serialize CCS's settled access evidence without reinterpreting declarations.
module Core.DeviceAccessEvidence

open System.IO
open Clef.Compiler.NativeTypedTree.NativeTypes
open Clef.Compiler.PSGSaturation.SemanticGraph.Types
module J = Core.JsonEncoding

let write path (graph: SemanticGraph) =
    let nodeId (NodeId n) = n
    let source id =
        let range = graph.Nodes.[id].Range
        J.object [ "node", J.integer (nodeId id); "file", J.text range.File
                   "line", J.integer range.Start.Line; "column", J.integer range.Start.Column ]
    let sites =
        graph.Codata.Value.Mmio |> Map.toList |> List.map (fun (id, site) ->
            let binding =
                site.Binding |> J.optional (fun binding ->
                    J.object [ "plan", J.text binding.Plan; "grant", J.text binding.Grant; "register", J.text binding.Register
                               "region", J.text binding.Region; "mapping", J.text binding.Mapping; "addressSpace", J.text binding.AddressSpace
                               "declarations", J.list source binding.DeclarationNodes
                               "externalPremises", J.list J.text binding.Premises
                               "predicates", binding.Predicates |> J.list (fun p ->
                                   J.object [ "name", J.text p.Name; "status", J.text (string p.Status); "source", J.text p.Source
                                              "message", J.text p.Message; "declaration", source p.Declaration
                                              "expression", source p.Expression; "dependencies", J.list source p.Dependencies ]) ])
            J.object [ "site", source id; "operation", J.text site.Operation; "address", J.text (string site.Address)
                       "transactionBits", J.integer site.Bits; "binding", binding ])
    J.object [ "schemaVersion", J.integer 1; "authority", J.text "CCS settled device-access evidence"
               "scope", J.text "Static declaration checks; external mapping/hardware premises are not proved. No runtime or solver certificate."
               "sites", J.list id sites ]
    |> J.pretty |> fun text -> File.WriteAllText(path, text)
