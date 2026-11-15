module BackEnd.MCU.Pipeline

open System.IO
open Alex.Dialects.Core.Types
open Core.Types.Pipeline
open Clef.Compiler.NativeTypedTree.Infrastructure.PhaseConfig

/// Two sibling MCU image paths. Which one runs is decided by the target the
/// orchestrator resolved from the declared architecture, not by a flag: a
/// Cortex-M image executes from its declared flash behind an address-table vector,
/// an Xtensa image is ROM-loaded into SRAM behind a vector block of code.
let private implementation: BackEnd = {
    Name = "LLVM / MCU image (Cortex-M or Xtensa)"
    Compile = fun witnessed ctx ->
        // MCU ABI realization belongs to this backend. The witnessed
        // operations and their source correspondence arrive unchanged.
        let targetOperations = witnessed.Operations |> List.map (function
            | MLIROp.FuncOp (FuncDef _ as definition) -> MLIROp.NoUnwindFunction definition
            | operation -> operation)
        // The module's name is the witnessed one; an unnamed witnessed
        // module stays unnamed (the BackEndInput contract), never "main".
        BackEnd.LLVM.Lowering.renderTargetModule ctx witnessed targetOperations
        |> Result.bind (fun mlirText ->
            let directory = ctx.IntermediatesDir |> Option.defaultWith (fun () ->
                let path = Path.Combine(Path.GetDirectoryName(Path.GetFullPath ctx.OutputPath), "intermediates")
                Directory.CreateDirectory path |> ignore
                path)
            let mlir = Path.Combine(directory, artifactFilename ArtifactId.Mlir)
            let llvm = Path.Combine(directory, artifactFilename ArtifactId.Llvm)
            File.WriteAllText(mlir, mlirText)
            // The triple comes from the selected platform. An absent triple
            // must not silently become the Cortex-M profile.
            let tripleResult =
                match ctx.EmbeddedTarget, ctx.XtensaTarget, ctx.TargetTripleOverride with
                | Some _, Some _, _ -> Error "Exactly one MCU image target may be resolved"
                | _, _, Some declared -> Ok declared
                | _, _, None -> Error "The MCU image target requires a declared triple"
            tripleResult
            |> Result.bind (fun triple ->
                BackEnd.LLVM.Lowering.lowerToLLVMWithOwner ctx.NativeTools mlir llvm triple ctx.TargetPointerBits
                |> Result.bind (fun () ->
                    if ctx.EmitIntermediateOnly then
                        Ok (IntermediateOnly "LLVM IR")
                    elif not witnessed.WritableStorage.IsEmpty then
                        Error "MCU writable program storage requires an exact source-inventory correspondence in its image layout contract"
                    elif ctx.DeploymentMode <> Core.Types.Dialects.DeploymentMode.Embedded then
                        Error "MCU image requires output_kind = embedded"
                    else
                        match ctx.EmbeddedTarget, ctx.XtensaTarget with
                        | Some target, None ->
                            Image.build llvm ctx target
                            |> Result.bind (fun elf ->
                                (if ctx.Deploy then Probe.deploy target elf else Ok ())
                                |> Result.map (fun () -> NativeBinary elf))
                        | None, Some target ->
                            XtensaImage.build llvm ctx target
                            |> Result.bind (fun elf ->
                                // No probe path exists for this target yet; download is
                                // an explicit follow-on rather than a silent no-op.
                                if ctx.Deploy then Error "Xtensa image download is not implemented; flash the .bin with an external loader"
                                else Ok (NativeBinary elf))
                        | None, None -> Error "Missing resolved MCU image declaration"
                        | Some _, Some _ -> Error "Exactly one MCU image target may be resolved")))
}

/// Current source/witness ownership is validated before target realization.
let backend: BackEnd =
    { implementation with Compile = WitnessedInput.compile implementation.Compile }
