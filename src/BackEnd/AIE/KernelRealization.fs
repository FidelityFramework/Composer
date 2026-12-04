/// MLIR-AIE target realization from portable PHG-witnessed MLIR (zero `Alex.MLIROp`, zero `Fidelity.PSG`).
module BackEnd.AIE.KernelRealization

open Core.Types.Pipeline

type KernelPlan = {
    Device: string
    Tiles: (int * int) list
}

let validate (witnessed: BackEndInput) (_ctx: BackEndContext) : Result<unit, string> =
    if witnessed.PortableMlir.Length = 0 then
        Error "AIE backend received empty portable MLIR"
    else
        Ok ()

let realize (_ctx: BackEndContext) (witnessed: BackEndInput) : Result<string * KernelPlan, string> =
    Ok (witnessed.PortableText, { Device = "npu1_1col"; Tiles = [ (0, 2) ] })
