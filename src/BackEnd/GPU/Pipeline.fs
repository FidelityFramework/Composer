/// GPU Pipeline — Portable PHG MLIR -> AMDGPU code object (.hsaco).
module BackEnd.GPU.Pipeline

open System.IO
open Core.Types.Pipeline
open Core.Timing

let private implementation : BackEnd = {
    Name = "GPU"
    Compile = fun witnessed ctx ->
        let mlirPath =
            match ctx.IntermediatesDir with
            | Some dir ->
                Directory.CreateDirectory dir |> ignore
                Path.Combine(dir, "output.mlir")
            | None -> Core.Utilities.IntermediateWriter.scratchPath "output_gpu.mlir"
        File.WriteAllBytes(mlirPath, witnessed.PortableMlir)

        if ctx.EmitIntermediateOnly then
            printfn "Stopped after MLIR generation (--emit-llvm)"
            Ok (IntermediateOnly "MLIR-GPU")
        else
            let outputDir = Path.GetDirectoryName(ctx.OutputPath)
            let baseName = Path.GetFileNameWithoutExtension(ctx.OutputPath)
            let hsacoPath = Path.Combine(outputDir, baseName + ".hsaco")
            Directory.CreateDirectory(outputDir) |> ignore

            timePhase ctx.Timing "BackEnd.GPUCompile" "Compiling MLIR to AMDGPU code object" (fun () ->
                Lowering.lowerToCodeObject ctx.NativeTools mlirPath hsacoPath)
            |> Result.map (fun () -> GpuCodeObject hsacoPath)
}

let backend : BackEnd =
    { implementation with Compile = WitnessedInput.compile implementation.Compile }
