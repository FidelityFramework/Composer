/// LLVM Pipeline - Composes MLIR lowering + native codegen into a BackEnd value
///
/// This is the LLVM backend: MLIR → mlir-opt → mlir-translate → opt (target bitcode) → ld.lld → native binary.
/// Assembled as a function value, consumed by the orchestrator without dispatch.
module BackEnd.LLVM.Pipeline

open System.IO
open Core.Types.Pipeline
open Core.Timing
open Clef.Compiler.NativeTypedTree.Infrastructure.PhaseConfig
open Alex.Dialects.Core.Types

/// The LLVM backend: witnessed portable module → target realization → native binary
let private implementation : BackEnd = {
    Name = "LLVM"
    Compile = fun witnessed ctx ->
        // The triple is the selected platform's declared core triple (or an
        // explicit --target). It is never the build host's triple.
        match ctx.TargetTripleOverride with
        | None ->
            Error "PSG settlement (platform resolution) did not settle the target triple for the LLVM backend: the selected platform declares no core triple and no --target was given"
        | Some targetTriple ->
        // Write MLIR to temp file for mlir-opt input
        let mlirPath =
            match ctx.IntermediatesDir with
            | Some dir -> Path.Combine(dir, artifactFilename ArtifactId.Mlir)
            | None -> Core.Utilities.IntermediateWriter.scratchPath "output.mlir"
        Core.IntermediateSinks.writeOptional mlirPath
            (match witnessed.Text with Available text -> Some text | NeedsTargetRealization -> None)

        // Phase 1: Lower MLIR → LLVM IR (mlir-opt + mlir-translate)
        let llPath =
            match ctx.IntermediatesDir with
            | Some dir -> Path.Combine(dir, artifactFilename ArtifactId.Llvm)
            | None -> Core.Utilities.IntermediateWriter.scratchPath "output.ll"

        EnvironmentArtifacts.prepareAsync witnessed
        |> Result.bind (fun asyncPlan ->
        let joins=asyncPlan |> Option.map EnvironmentArtifacts.asyncJoins |> Option.defaultValue []
        if not joins.IsEmpty && (TargetProfiles.linuxAmd64Syscalls ctx targetTriple).IsNone then
            Error "Async orchestration requires the admitted Linux AMD64 process runtime."
        else
        let ctx = if joins.IsEmpty then ctx else {ctx with ExternLibraries=Set.add ":libmlir_async_runtime.so.22.1" ctx.ExternLibraries}
        IntrinsicWriteRealization.realize ctx witnessed
        |> Result.bind (Lowering.realizeEntryStorage ctx)
        |> Result.bind (RequirementRealization.realize (RequirementRealization.selectRuntime ctx targetTriple))
        |> Result.bind (Lowering.realizeAsyncJoins joins)
        |> Result.bind (fun realized ->
            // Keep the portable artifact intact. Runtime realization is a
            // separate backend input, selected by the declared process ABI.
            Lowering.renderTargetModule ctx witnessed realized.Operations
            |> Result.bind (fun targetText ->
                let path = Path.ChangeExtension(mlirPath, ".runtime.mlir")
                File.WriteAllText(path, targetText)
                timePhase ctx.Timing "BackEnd.MLIRLower" "Lowering MLIR to LLVM IR" (fun () ->
                    Lowering.lowerToLLVMWithOwner ctx.NativeTools path llPath targetTriple ctx.TargetPointerBits)
                |> Result.map (fun () -> targetText)))
        |> Result.bind (fun runtimeText ->
            if ctx.EmitIntermediateOnly then
                printfn "Stopped after LLVM IR generation (--emit-llvm)"
                Ok (IntermediateOnly "LLVM IR")
            else
                // Phase 2: LLVM IR → native binary (target bitcode + LLD)
                ArtifactProof.publishObserved witnessed runtimeText ctx (fun observeBitcode provisional ->
                    match witnessed.Catalog with
                    | None -> Error "LLVM pipeline requires a current witness catalog"
                    | Some catalog ->
                        let pool = (Alex.Correspondence.graph catalog.Scope).StaticStringPool
                        timePhase ctx.Timing "BackEnd.Link" "Linking provisional native binary" (fun () ->
                            if (TargetProfiles.windowsAmd64Console ctx).IsSome then
                                WindowsAbi.admit witnessed ctx
                                |> Result.bind (fun _ -> WindowsAbi.compileOwnedSource ctx.NativeTools observeBitcode llPath provisional ctx.ExternLibraries ctx.NativeLink ctx.TargetCpu witnessed.WritableStorage pool (Codegen.immutableStorage witnessed.Operations))
                            else
                                Codegen.compileToNativeWithOwnedSourceObserver ctx.NativeTools observeBitcode llPath provisional targetTriple ctx.DeploymentMode ctx.ExternLibraries ctx.NativeLink ctx.TargetCpu witnessed.WritableStorage pool (Codegen.immutableStorage witnessed.Operations)))))
}

/// Current source/witness ownership is validated before target realization.
let backend: BackEnd =
    { implementation with Compile = WitnessedInput.compileWithBoundary BoundaryAdmission.validate implementation.Compile }
