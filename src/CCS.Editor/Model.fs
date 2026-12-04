namespace Clef.Compiler.Editor

open System
open Fidelity.Data.JSON
open Fidelity.PHG.PhgBehavioralStores

/// Zero-based lines and UTF-16 columns, with an exclusive end. No dummy ranges.
type SourceSpan = {
    FilePath: string
    StartLine: int
    StartCharacter: int
    EndLine: int
    EndCharacter: int
}

type SourceFile = { FilePath: string; Content: string }

type DiagnosticView = {
    Severity: string
    EffectiveSeverity: string
    Code: string
    Message: string
    Range: SourceSpan option
    RelatedNodeIds: int list
    Reachability: string
    IsUnnecessary: bool
}

type ParseFailure = { FilePath: string; Messages: string list }

type NodeView = {
    NodeId: int
    Name: string option
    Kind: string
    Type: string
    Range: SourceSpan option
    IsReachable: bool
    ValueRange: string option
}

type HoverView = {
    NodeId: int
    Name: string option
    Kind: string
    Type: string
    Range: SourceSpan
    Definition: SourceSpan option
    IsReachable: bool
    ValueRange: string option
    SelectedRepresentation: string option
    ObligationIds: string list
}

/// Design-time solver budget for bounded editor proof queries.
type DesignTimeBudget = {
    PerQuery: TimeSpan
    Total: TimeSpan
}

/// Typed design-time verdict preserved verbatim over the clefProofs v1 JSON-RPC wire.
[<RequireQualifiedAccess>]
type DesignTimeVerdict =
    | Proved
    | Refuted
    | VacuousPremises
    | ValidWithoutPremises of clauseIndex: int * clause: string
    | IgnoresParticipants of variables: string list
    | Pending of blockers: string list
    | Undecided of stageName: string
    | SolverUnavailable

type ProofStageReceipt = {
    Stage: string
    ObligationId: string
    ClauseIndex: int option
    Clause: string option
    ParticipantVariables: string list
    Verdict: string
    Query: string
}

type ObligationReceipt = {
    ObligationId: string
    Verdict: DesignTimeVerdict
    Reason: string option
    Participants: string list
    IgnoredParticipants: string list
    Premises: ProofStageReceipt list
    NonVacuity: ProofStageReceipt list
    Evidence: ProofStageReceipt list
}

/// A PHG-resident proof obligation and its exact design-time SMT-LIB2 query.
type ObligationView = {
    Id: string
    NodeId: int
    Kind: string
    Logic: string
    Statement: string
    Source: string
    Refs: string list
    Range: SourceSpan option
    Premises: NodeView list
    SmtLib: string option
    QueryHash: string option
    MissingPremises: string list
    PremisesSmtLib: string option
    Role: string option
    TrustedBase: JsonValue list
    Obligation: PhgObligation
}

type ProgramInitializerView = {
    Ordinal: int
    Module: NodeView
    Binding: NodeView
    Value: NodeView
    RequiresProgramStorage: bool
    HasProgramAuthority: bool
}

type ProgramInitializationView = {
    Entry: NodeView
    SourceEntry: NodeView
    SpineNodeId: int
    EntryCallNodeId: int
    Initializers: ProgramInitializerView list
}

type ProgramInitializationPendingView = {
    Site: NodeView
    Sources: NodeView list
    Reason: string
}

type EditorSnapshot = {
    Revision: int64
    ProjectPath: string
    CompilerIdentity: string
    Sources: SourceFile list
    InputFiles: string list
    Diagnostics: DiagnosticView list
    ParseFailures: ParseFailure list
    Obligations: ObligationView list
    ProgramInitialization: ProgramInitializationView option
    ProgramInitializationPending: ProgramInitializationPendingView list
    Failure: string option
}
