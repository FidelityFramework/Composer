/// Snapshot-scoped correspondence. Semantic scope comes from the published PSG
/// revision; a backend partition is never authority to choose a source invalidation region.
module Core.Types.WitnessArtifacts

open System
open Fidelity.PSG
open Alex.Dialects.Core.Types

/// The scope, occurrence and emitted-definition records are Alex's: it produces them.
type SemanticScope = Alex.Correspondence.SemanticScope
type Occurrence = Alex.Correspondence.Occurrence
type EmittedDefinition = Alex.Correspondence.EmittedDefinition
type WitnessEmission = Alex.Correspondence.WitnessEmission<Alex.Traversal.TransferTypes.TransferResult>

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

/// Created only by the current-invocation source solver dispatch. Retaining the
/// exact published revision binds the receipt by checked revision value.
type SourceProofReceipt
    internal
    (
        revision: Revision,
        obligations: ObligationInfo list,
        query: string,
        evidence: ProofStageEvidence,
        premises: ProofStageEvidence list,
        nonVacuity: ProofStageEvidence list
    ) =
    internal new (revision, obligations, query, evidence, premises) =
        SourceProofReceipt(revision, obligations, query, evidence, premises, [])
    member _.Revision = revision
    member _.Obligations = obligations
    member _.Query = query
    member _.Evidence = evidence
    /// Conditional foreign claims require separately witnessed satisfiable
    /// premises; an unsatisfiable setup cannot discharge any conclusion.
    member _.Premises = premises
    /// Conditional claims also require separately witnessed non-vacuity
    /// (SAT(not C) without premises) so a tautological conclusion cannot pass.
    member _.NonVacuity = nonVacuity

/// Created only after the witnessed MLIR has been exported and checked by cvc5.
type MlirProofReceipt internal
    (scope: SemanticScope, source: SourceProofReceipt, operations: MLIROp list,
     text: string, query: string, evidence: ProofStageEvidence, probes: (string * ProofStageEvidence) list) =
    internal new (scope, source, operations, text, query, evidence) =
        MlirProofReceipt(scope, source, operations, text, query, evidence, [])
    member _.Scope = scope
    member _.Source = source
    member _.Operations = operations
    member _.Text = text
    member _.Query = query
    member _.Evidence = evidence
    member _.Probes = probes

/// The complete source obligation inventory and its passive typed transcription.
/// No target realization may change or omit a required obligation.
[<NoEquality; NoComparison>]
type ProofEnvelope = {
    Scope: SemanticScope
    Source: SourceProofReceipt option
    Obligations: ObligationInfo list
    Operations: MLIROp list
    Text: string
    Mlir: MlirProofReceipt option
}

/// Exact portable function declaration, including ABI attributes. Deferred
/// ResourceImport intent stays verbatim in Unit.Operations; this list is not
/// the complete native import inventory and invents no resource signature.
type FunctionImport = {
    Symbol: string
    Arguments: MLIRType list
    Results: MLIRType list
    Visibility: FuncVisibility
    Byval: ByvalParam list
    /// Retained verbatim from the revision; physical signless types cannot encode this ABI.
    Boundary: BoundaryImport option
    IntrinsicWrite: IntrinsicWriteImport option
}

type ActivationOwnership =
    | CheckedProgramStartup
    | TargetModuleActivation

[<NoEquality; NoComparison>]
type Unit = {
    Id: string
    Scope: SemanticScope
    Definitions: EmittedDefinition list
    Operations: MLIROp list
    Imports: FunctionImport list
    SpatialModules: SpatialModuleWitness list
    WritableStorage: (string * ProgramStorageEntry) list
    Startup: (NodeId * string) option
    /// Existing target-owned opaque modules have source/content correspondence,
    /// but their internals do not acquire a typed symbol inventory by being here.
    HasOpaqueTargetContent: bool
    ContentHash: string option
}

/// Passive source-issued claim consumption. Numeric citizens locate these
/// records but are not their identity or a retained-evidence key.
type ClaimConsumption =
    {
        Identity: string
        Premises: string
        Proposition: string
        HypothesisIdentity: string option
        HypothesisVersion: string option
        HypothesisSource: string option
        /// Current source incidence, never a durable declaration identity.
        Participants: Participant list
        AbiIdentity: string option
        DestinationIdentity: string option
        Reusable: bool
    }

type ProofConsumption =
    {
        Claim: ClaimConsumption
        Validity: string
    }

/// Exact Baker domain paired with Alex's current occurrence-bound output.
/// The complete catalog still owns shared proof, imports, storage and startup.
[<NoEquality; NoComparison>]
type RegionUnit =
    {
        Region: WitnessRegion
        Scope: SemanticScope
        Operations: MLIROp list
        Definitions: EmittedDefinition list
        ContentHash: string option
        Reused: bool
        ConsumedClaims: ClaimConsumption list
    }

[<NoEquality; NoComparison>]
type Catalog = {
    Scope: SemanticScope
    /// Host observation bookkeeping only. Never compared for graph or proof
    /// authority and never retained across build generations.
    RunLabel: Guid
    /// Actual successful fresh witness occurrences. Retained operations do not
    /// manufacture fresh result evidence for another checked graph.
    Emissions: WitnessEmission list
    Activation: ActivationOwnership
    /// Complete aggregate inventory, including shared proof obligations.
    Units: Unit list
    /// Empty for the whole traversal API. Selective witnessing carries an exact
    /// partition in the order its portable operations were assembled.
    Regions: RegionUnit list
    /// Isolated physical correspondence fixtures may omit this. Production
    /// requires it whenever the current revision carries proof obligations.
    Proof: ProofEnvelope option
}
