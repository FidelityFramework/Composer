/// Witnessing: the hand-off from the compiler service to Alex.
///
///   checked graph  ->  CCS publishes one PSG revision  ->  Alex witnesses the revision
///
/// This is the only place Composer asks CCS for a revision, and the only place it
/// calls Alex. Alex receives the revision and nothing else.
module Core.Witnessing

open Core.Types.Pipeline
open Core.Types.WitnessArtifacts
open Alex.Dialects.Core.Types

let private targetOf (platform: Core.Types.Dialects.TargetPlatform) : Alex.Target.TargetPlatform =
    match platform with
    | Core.Types.Dialects.TargetPlatform.CPU -> Alex.Target.TargetPlatform.CPU
    | Core.Types.Dialects.TargetPlatform.FPGA -> Alex.Target.TargetPlatform.FPGA
    | Core.Types.Dialects.TargetPlatform.GPU -> Alex.Target.TargetPlatform.GPU
    | Core.Types.Dialects.TargetPlatform.MCU -> Alex.Target.TargetPlatform.MCU
    | Core.Types.Dialects.TargetPlatform.NPU -> Alex.Target.TargetPlatform.NPU
    | Core.Types.Dialects.TargetPlatform.Library -> Alex.Target.TargetPlatform.Library

/// Ask CCS to publish the checked graph as one revision.
let publish
    (graph: Clef.Compiler.PSGSaturation.SemanticGraph.Types.SemanticGraph)
    : Result<Fidelity.PSG.Revision, string> =
    Clef.Compiler.PSGSaturation.Publication.RevisionPublication.publish graph
    |> Result.mapError (fun failures ->
        failures
        |> List.map (fun failure ->
            match failure.Occurrence with
            | Some (Clef.Compiler.NativeTypedTree.NativeTypes.NodeId node) -> sprintf "node %d: %s" node failure.Reason
            | None -> failure.Reason)
        |> String.concat "\n"
        |> sprintf "PSG publication refused:\n%s")

/// What one witnessing hands to the backend, with the intermediate layers it started.
[<NoEquality; NoComparison>]
type Outcome = {
    Input: BackEndInput
    Links: Set<string>
    Constraints: Alex.Generation.Artifact option
    Layers: Core.IntermediateSinks.Sink list
}

/// A refusal, with the layers started before it.
type Refusal = {
    Reason: string
    Layers: Core.IntermediateSinks.Sink list
}

/// Witness one published revision for the selected target.
let private witnessWith
    (generate: Alex.Generation.Request -> Result<Alex.Generation.Witnessed * Alex.Traversal.SelectiveTraversal.RegionOutput list * 'state, Alex.Generation.Refusal>)
    (revision: Fidelity.PSG.Revision)
    (targetPlatform: Core.Types.Dialects.TargetPlatform)
    (intermediatesDir: string option)
    (linkedLibraries: Set<string>)
    (sourceProof: SourceProofReceipt option)
    : Result<Outcome * 'state, Refusal> =
    let layer name render =
        intermediatesDir |> Option.map (fun directory -> Core.IntermediateSinks.start directory name render) |> Option.toList
    let portableLayer name text =
        intermediatesDir
        |> Option.map (fun directory -> Core.IntermediateSinks.startOptional directory name (fun () ->
            match text with Available value -> Some value | NeedsTargetRealization -> None))
        |> Option.toList
    let request : Alex.Generation.Request =
        { Revision = revision; Target = targetOf targetPlatform; LinkedLibraries = linkedLibraries }
    match generate request with
    | Error refusal ->
        let layers =
            if List.isEmpty refusal.Witnessed then []
            else
                match Alex.Generation.serialize refusal.PointerBits refusal.ModuleName refusal.Witnessed with
                | Ok text -> portableLayer "07_output.mlir" text
                | Error _ -> []
        Error { Reason = refusal.Reason; Layers = layers }
    | Ok (witnessed: Alex.Generation.Witnessed, regions, state) ->
        // Each layer has one writer. The obligation module and the backend's MLIR
        // input are written by the stage that feeds them to a tool, not here.
        let layers =
            portableLayer "07_output.mlir" witnessed.Text
            @ portableLayer "10_output.mlir" witnessed.Text
            @ (witnessed.Constraints |> Option.map (fun artifact -> layer artifact.Name (fun () -> artifact.Text)) |> Option.defaultValue [])
        let activation =
            match targetPlatform with
            | Core.Types.Dialects.TargetPlatform.FPGA | Core.Types.Dialects.TargetPlatform.NPU -> TargetModuleActivation
            | _ -> CheckedProgramStartup
        let proof : ProofEnvelope =
            { Scope = witnessed.Scope; Source = sourceProof; Obligations = witnessed.Proof.Obligations
              Operations = witnessed.Proof.Operations; Text = witnessed.Proof.Text; Mlir = None }
        Core.WitnessArtifacts.createWithProof proof witnessed.Scope activation witnessed.Definitions witnessed.Operations witnessed.Text witnessed.WritableStorage
        |> Result.bind (Core.WitnessArtifacts.withEmissions witnessed.Emissions)
        |> Result.bind (fun catalog ->
            if List.isEmpty regions then Ok catalog
            else Core.WitnessArtifacts.withRegions regions witnessed.Operations witnessed.Text witnessed.WritableStorage catalog)
        |> Result.map (fun catalog ->
            let outcome =
                { Input =
                    { Operations = witnessed.Operations; PointerBits = witnessed.PointerBits; Text = witnessed.Text
                      WritableStorage = witnessed.WritableStorage; Catalog = Some catalog; ModuleName = witnessed.ModuleName }
                  Links = witnessed.Links
                  Constraints = witnessed.Constraints
                  Layers = layers }
            outcome, state)
        |> Result.mapError (fun reason -> { Reason = reason; Layers = layers })

let internal witnessWithTiming (timing: Core.Timing.TimingSession option) revision target intermediates linkedLibraries sourceProof =
    witnessWith (fun request ->
        let result =
            match timing with
            | Some session -> session.Observe(Core.Timing.DebugPhase.Witnessing, fun () -> Alex.Generation.generate request)
            | None -> Alex.Generation.generate request
        result |> Result.map (fun witnessed -> witnessed, [], ()))
        revision target intermediates linkedLibraries sourceProof
    |> Result.map fst

let witness revision target intermediates linkedLibraries sourceProof =
    witnessWithTiming None revision target intermediates linkedLibraries sourceProof

[<NoEquality; NoComparison>]
type SelectiveOutcome = {
    Outcome: Outcome
    State: Alex.Traversal.SelectiveTraversal.State
    Statistics: Alex.Traversal.SelectiveTraversal.Statistics
}

/// A fresh current-source proof envelope accompanies retained operations. An
/// earlier graph's source or MLIR receipt is never part of selective state.
let witnessSelective revision target intermediates linkedLibraries sourceProof prior =
    witnessWith (fun request ->
        Alex.Generation.generateSelective request prior
        |> Result.map (fun output -> output.Witnessed, output.Regions, (output.State, output.Statistics)))
        revision target intermediates linkedLibraries sourceProof
    |> Result.map (fun (outcome, (state, statistics)) ->
        { Outcome = outcome; State = state; Statistics = statistics })
