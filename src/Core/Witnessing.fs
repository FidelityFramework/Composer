/// Witnessing: single-pass passive flattening from settled `PhgRevision` to portable MLIR.
///
///   checked & settled PhgRevision -> Fidelity.PHG.Mlir.PhgMlirEmitter -> portable MLIR + two-sided correspondence
///
/// Zero `Alex`, zero `Fidelity.PSG`, zero post-witness MLIR rewrites, zero `llvm.*` dialect ops.
module Core.Witnessing

open System.Text
open ClefCompilerService.CompilerTypes
open Fidelity.PHG.Mlir.PhgMlirEmitter
open Fidelity.PHG.Mlir.SmtElisionGate
open Core.Types.Pipeline
open Core.Types.WitnessArtifacts

/// What one witnessing hands to the backend, with the intermediate layers it started.
[<NoEquality; NoComparison>]
type Outcome = {
    Input: BackEndInput
    Links: Set<string>
    Layers: Core.IntermediateSinks.Sink list
    Stats: MlirEmitStats
}

/// A refusal, with the layers started before it.
type Refusal = {
    Reason: string
    Layers: Core.IntermediateSinks.Sink list
}

/// Single-pass passive flattening of a settled `CheckResult` into portable MLIR + `FPHGIDX4` witness catalog.
let internal witnessWithWorkspace
    (mlirWs: MlirEmitterWorkspace option)
    (timing: Core.Timing.TimingSession option)
    (check: CheckResult)
    (platform: PlatformProfile)
    (moduleName: string)
    (intermediatesDir: string option)
    (sourceProof: SourceProofReceipt option)
    : Result<Outcome, Refusal> =
    let layer name render =
        intermediatesDir
        |> Option.map (fun directory -> Core.IntermediateSinks.start directory name render)
        |> Option.toList

    let mutable elision =
        match sourceProof with
        | Some r -> r.Elision
        | None -> SmtElisionResult.Empty

    let runEmit () =
        let bundle =
            match mlirWs with
            | Some ws -> emitPortableMlirDetailedWithWorkspace ws check platform &elision moduleName
            | None -> emitPortableMlirDetailed check platform &elision moduleName
        Ok bundle

    let emitResult =
        match timing with
        | Some session -> session.Observe(Core.Timing.DebugPhase.Witnessing, runEmit)
        | None -> runEmit ()

    match emitResult with
    | Error reason -> Error { Reason = reason; Layers = [] }
    | Ok bundle ->
        let layers =
            match intermediatesDir with
            | None -> []
            | Some _ ->
                let mlirText = Encoding.UTF8.GetString(bundle.PortableMlir)
                layer "07_output.mlir" (fun () -> mlirText)
                @ layer "10_output.mlir" (fun () -> mlirText)
                @ (match bundle.ObligationsSmt2 with
                   | Some smtBytes -> layer "09_obligations.smt2" (fun () -> Encoding.UTF8.GetString(smtBytes))
                   | None -> [])

        let digest =
            match sourceProof with
            | Some r -> r.Digest
            | None -> Core.WitnessArtifacts.computeRevisionDigest check.Revision

        // Fail-closed witnessing gate (`clef-lang-spec/spec/conformance.md §5`):
        // refuse compilation immediately if any construct lacked a faithful portable MLIR lowering.
        if bundle.UnsupportedDiagnostics.Length > 0 then
            let summary = System.String.Join("; ", bundle.UnsupportedDiagnostics)
            Error { Reason = $"Fail-closed witnessing refusal ({bundle.UnsupportedDiagnostics.Length} unsupported construct(s)): {summary}"; Layers = layers }
        else
        // Check first, then transform (`Obligation_Residency_Design` §5)
        match Core.WitnessArtifacts.verifyPortableBundle check.Revision digest sourceProof bundle with
        | Error reason -> Error { Reason = reason; Layers = layers }
        | Ok catalog ->
            Ok {
                Input = {
                    PortableMlir = bundle.PortableMlir
                    ObligationsSmt2 = bundle.ObligationsSmt2
                    PointerBits = bundle.PointerBits
                    ModuleName = bundle.ModuleName
                    UsesStdout = bundle.UsesStdout
                    Revision = check.Revision
                    Catalog = Some catalog
                }
                Links = Set.ofArray bundle.ExternLibraries
                Layers = layers
                Stats = bundle.Stats
            }

let internal witnessWithTiming timing check platform moduleName intermediates sourceProof =
    witnessWithWorkspace None timing check platform moduleName intermediates sourceProof

let witness check platform moduleName intermediates sourceProof =
    witnessWithWorkspace None None check platform moduleName intermediates sourceProof
