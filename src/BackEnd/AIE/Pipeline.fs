/// AIE Pipeline — Portable PHG MLIR -> MLIR-AIE lowering -> xclbin + insts.bin.
module BackEnd.AIE.Pipeline

open System.IO
open Core.Types.Pipeline
open Core.Timing

let private implementation : BackEnd = {
    Name = "AIE"
    Compile = fun witnessed ctx ->
        match KernelRealization.realize ctx witnessed with
        | Error reason -> Error reason
        | Ok (mlirText, plan) ->
            let mlirPath =
                match ctx.IntermediatesDir with
                | Some dir ->
                    Directory.CreateDirectory dir |> ignore
                    Path.Combine(dir, "output.mlir")
                | None -> Core.Utilities.IntermediateWriter.scratchPath "output_aie.mlir"
            File.WriteAllText(mlirPath, mlirText)

            if ctx.EmitIntermediateOnly then
                printfn "Stopped after MLIR-AIE generation (--emit-mlir)"
                Ok (IntermediateOnly "MLIR-AIE")
            else
                let outputDir = Path.GetDirectoryName(ctx.OutputPath)
                let baseName = Path.GetFileNameWithoutExtension(ctx.OutputPath)
                let xclbinPath = Path.Combine(outputDir, baseName + ".xclbin")
                let instsPath = Path.Combine(outputDir, baseName + "_insts.bin")

                timePhase ctx.Timing "BackEnd.AIECompile" "Compiling MLIR-AIE to xclbin" (fun () ->
                    Lowering.lowerToXclbin ctx.NativeTools plan.Device plan.Tiles plan.Tiles.Length mlirPath xclbinPath instsPath)
                |> Result.map (fun () -> Xclbin (xclbinPath, instsPath))
}

let backend : BackEnd =
    { implementation with Compile = WitnessedInput.compileWithBoundary KernelRealization.validate implementation.Compile }
