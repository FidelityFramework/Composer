/// CIRCT Pipeline — Portable PHG MLIR -> CIRCT optimization -> SystemVerilog.
module BackEnd.CIRCT.Pipeline

open System.IO
open Core.Types.Pipeline
open Core.Timing

let private implementation : BackEnd = {
    Name = "CIRCT"
    Compile = fun witnessed ctx ->
        HardwareRealization.realize witnessed
        |> Result.bind (fun mlirText ->
            let intermediateFile name =
                match ctx.IntermediatesDir with
                | Some dir ->
                    Directory.CreateDirectory dir |> ignore
                    Path.Combine(dir, name)
                | None -> Core.Utilities.IntermediateWriter.scratchPath name

            let mlirPath = intermediateFile "output.mlir"
            File.WriteAllText(mlirPath, mlirText)

            let optimizedPath = intermediateFile "output.opt.mlir"
            timePhase ctx.Timing "BackEnd.CIRCTOptimize" "Optimizing hardware MLIR" (fun () ->
                Lowering.optimizeHW ctx.NativeTools mlirPath optimizedPath)
            |> Result.bind (fun () ->
                if ctx.EmitIntermediateOnly then
                    printfn "Stopped after CIRCT optimization"
                    Ok (IntermediateOnly "CIRCT hw/comb/seq optimized")
                else
                    let svPath =
                        match ctx.IntermediatesDir with
                        | Some dir -> Path.Combine(dir, "output.sv")
                        | None -> Path.ChangeExtension(ctx.OutputPath, ".sv")

                    timePhase ctx.Timing "BackEnd.VerilogExport" "Exporting SystemVerilog" (fun () ->
                        Lowering.exportToVerilog ctx.NativeTools optimizedPath svPath)
                    |> Result.map (fun () -> Verilog svPath)))
}

let backend : BackEnd =
    { implementation with Compile = WitnessedInput.compileWithBoundary HardwareRealization.validate implementation.Compile }
