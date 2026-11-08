/// Complete public editor views for evidence and mutation regression checks.
/// Explicit fields ensure no compiler cells or reflection enter the encoding.
module EditorViewJson

open Clef.Compiler.Editor
module J = Core.JsonEncoding

let span (value: SourceSpan) =
    J.object [ "FilePath", J.text value.FilePath; "StartLine", J.integer value.StartLine
               "StartCharacter", J.integer value.StartCharacter; "EndLine", J.integer value.EndLine
               "EndCharacter", J.integer value.EndCharacter ]

let node (value: NodeView) =
    J.object [ "NodeId", J.integer value.NodeId; "Name", J.optional J.text value.Name
               "Kind", J.text value.Kind; "Type", J.text value.Type; "Range", J.optional span value.Range
               "IsReachable", J.boolean value.IsReachable; "ValueRange", J.optional J.text value.ValueRange ]

let hover (value: HoverView) =
    J.object [ "NodeId", J.integer value.NodeId; "Name", J.optional J.text value.Name
               "Kind", J.text value.Kind; "Type", J.text value.Type; "Range", span value.Range
               "Definition", J.optional span value.Definition; "IsReachable", J.boolean value.IsReachable
               "ValueRange", J.optional J.text value.ValueRange
               "SelectedRepresentation", J.optional J.text value.SelectedRepresentation
               "ObligationIds", J.list J.text value.ObligationIds ]

let diagnostic (value: DiagnosticView) =
    J.object [ "Severity", J.text value.Severity; "EffectiveSeverity", J.text value.EffectiveSeverity
               "Code", J.text value.Code; "Message", J.text value.Message; "Range", J.optional span value.Range
               "RelatedNodeIds", J.list J.integer value.RelatedNodeIds; "Reachability", J.text value.Reachability
               "IsUnnecessary", J.boolean value.IsUnnecessary ]

let initialization (value: ProgramInitializationView) =
    J.object [ "Entry", node value.Entry; "SourceEntry", node value.SourceEntry
               "SpineNodeId", J.integer value.SpineNodeId; "EntryCallNodeId", J.integer value.EntryCallNodeId
               "Initializers", value.Initializers |> J.list (fun row ->
                   J.object [ "Ordinal", J.integer row.Ordinal; "Module", node row.Module
                              "Binding", node row.Binding; "Value", node row.Value
                              "RequiresProgramStorage", J.boolean row.RequiresProgramStorage
                              "HasProgramAuthority", J.boolean row.HasProgramAuthority ]) ]

let pending (value: ProgramInitializationPendingView) =
    J.object [ "Site", node value.Site; "Sources", J.list node value.Sources; "Reason", J.text value.Reason ]

let snapshot (value: EditorSnapshot) =
    J.object [ "Revision", J.int64 value.Revision; "ProjectPath", J.text value.ProjectPath
               "CompilerIdentity", J.text value.CompilerIdentity
               "Sources", value.Sources |> J.list (fun row -> J.object [ "FilePath", J.text row.FilePath; "Content", J.text row.Content ])
               "InputFiles", J.list J.text value.InputFiles; "Diagnostics", J.list diagnostic value.Diagnostics
               "ParseFailures", value.ParseFailures |> J.list (fun row -> J.object [ "FilePath", J.text row.FilePath; "Messages", J.list J.text row.Messages ])
               "Obligations", value.Obligations |> J.list (fun row ->
                   J.object [ "Id", J.text row.Id; "NodeId", J.integer row.NodeId; "Kind", J.text row.Kind
                              "Logic", J.text row.Logic; "Statement", J.text row.Statement; "Source", J.text row.Source
                              "Refs", J.list J.text row.Refs; "Range", J.optional span row.Range; "Premises", J.list node row.Premises
                              "SmtLib", J.optional J.text row.SmtLib; "QueryHash", J.optional J.text row.QueryHash
                              "MissingPremises", J.list J.text row.MissingPremises
                              "PremisesSmtLib", J.optional J.text row.PremisesSmtLib
                              "Role", J.optional J.text row.Role
                              "TrustedBase", Fidelity.Data.JSON.JsonValue.Array row.TrustedBase ])
               "ProgramInitialization", J.optional initialization value.ProgramInitialization
               "ProgramInitializationPending", J.list pending value.ProgramInitializationPending
               "Failure", J.optional J.text value.Failure ]
