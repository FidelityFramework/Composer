/// CIRCT realization from portable PHG-witnessed MLIR (zero `Alex.MLIROp`, zero `Fidelity.PSG`).
module BackEnd.CIRCT.HardwareRealization

open Core.Types.Pipeline

let validate (witnessed: BackEndInput) (_ctx: BackEndContext) : Result<unit, string> =
    if witnessed.PortableMlir.Length = 0 then
        Error "CIRCT backend received empty portable MLIR"
    else
        Ok ()

let realize (witnessed: BackEndInput) : Result<string, string> =
    Ok witnessed.PortableText
