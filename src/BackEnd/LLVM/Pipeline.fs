/// LLVM Pipeline — Composes stock MLIR lowering + target runtime realization + native codegen.
///
/// Pipeline:
///   Portable witnessed MLIR (07_output.mlir, zero llvm.*)
///     -> Two-sided correspondence validation ("Check first, then transform")
///     -> stock mlir-opt + mlir-translate -> LLVM IR (.ll)
///     -> target runtime realization (Windows kernel32 / Linux freestanding shims)
///     -> opt / LLVM-C / lld-link / ld.lld -> verified native binary
module BackEnd.LLVM.Pipeline

open System.IO
open Core.Types.Pipeline
open Core.Timing

let private implementation : BackEnd = {
    Name = "LLVM"
    Compile = fun witnessed ctx ->
        let targetResult =
            match ctx.TargetTripleOverride with
            | Some triple -> Ok triple
            | None -> Codegen.getDefaultTarget ()

        match targetResult with
        | Error e -> Error e
        | Ok targetTriple ->
            let pointerBits = ctx.TargetPointerBits |> Option.orElse (Some witnessed.PointerBits)
            let isWindowsZeroCrt =
                (targetTriple.Contains("windows", System.StringComparison.OrdinalIgnoreCase) || targetTriple.Contains("mingw", System.StringComparison.OrdinalIgnoreCase))
                && System.OperatingSystem.IsWindows()
                && ctx.NativeLink = NativeLinkOptions.Empty
                && Set.isEmpty ctx.ExternLibraries

            match ctx.IntermediatesDir with
            | Some dir ->
                Directory.CreateDirectory dir |> ignore
                File.WriteAllBytes(Path.Combine(dir, "07_output.mlir"), witnessed.PortableMlir)
            | None -> ()

            timePhase ctx.Timing "BackEnd.MLIRLower" "Lowering portable MLIR to LLVM IR" (fun () ->
                Lowering.lowerBytesToLlvmIrWithOwner ctx.NativeTools witnessed.PortableMlir targetTriple pointerBits
                |> Result.map (fun rawIr ->
                    Lowering.realizeTargetRuntimeLlvmText rawIr targetTriple ctx.DeploymentMode witnessed.UsesStdout))
            |> Result.bind (fun realizedIr ->
                let llPathOpt =
                    match ctx.IntermediatesDir with
                    | Some dir ->
                        let p = Path.Combine(dir, "08_output.ll")
                        File.WriteAllText(p, realizedIr, System.Text.UTF8Encoding(false))
                        Some p
                    | None when ctx.EmitIntermediateOnly || not isWindowsZeroCrt ->
                        let p = Core.Utilities.IntermediateWriter.scratchPath "output.ll"
                        File.WriteAllText(p, realizedIr, System.Text.UTF8Encoding(false))
                        Some p
                    | None -> None

                if ctx.EmitIntermediateOnly then
                    System.Console.WriteLine("Stopped after LLVM IR generation (--emit-llvm)")
                    Ok (IntermediateOnly "LLVM IR")
                elif isWindowsZeroCrt then
                    ArtifactProof.publishObserved witnessed targetTriple ctx (fun observeBitcode provisional ->
                        timePhase ctx.Timing "BackEnd.Link" "Linking provisional native binary" (fun () ->
                            observeBitcode (llPathOpt |> Option.defaultValue "in-memory:llvm-ir")
                            |> Result.bind (fun () ->
                                Codegen.compileWindowsZeroCrtExeFromIr ctx.NativeTools realizedIr provisional witnessed.UsesStdout)))
                else
                    let llPath = llPathOpt.Value
                    ArtifactProof.publishObserved witnessed targetTriple ctx (fun observeBitcode provisional ->
                        timePhase ctx.Timing "BackEnd.Link" "Linking provisional native binary" (fun () ->
                            Codegen.compileToNativeWithOwnedObserver
                                ctx.NativeTools observeBitcode llPath provisional targetTriple
                                ctx.DeploymentMode ctx.ExternLibraries ctx.NativeLink ctx.TargetCpu witnessed.UsesStdout)))
}

/// Two-sided portable correspondence is validated BEFORE any target lowering transform runs.
let backend : BackEnd =
    { implementation with Compile = WitnessedInput.compile implementation.Compile }
