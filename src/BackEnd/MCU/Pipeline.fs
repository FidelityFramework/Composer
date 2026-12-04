module BackEnd.MCU.Pipeline

open System.IO
open Core.Types.Pipeline

/// Two sibling MCU image paths: Cortex-M (flash + address-table vectors) and Xtensa (ROM-loaded SRAM + code vectors).
/// Consumes pure portable PHG MLIR (32-bit `TargetConfig`) directly with zero `Alex` or `Clef.Compiler` dependencies.
let private implementation : BackEnd = {
    Name = "LLVM / MCU image (Cortex-M or Xtensa)"
    Compile = fun witnessed ctx ->
        let directory =
            ctx.IntermediatesDir
            |> Option.defaultWith (fun () ->
                let path = Path.Combine(Path.GetDirectoryName(Path.GetFullPath ctx.OutputPath), "intermediates")
                Directory.CreateDirectory path |> ignore
                path)
        Directory.CreateDirectory directory |> ignore
        let mlir = Path.Combine(directory, "07_output.mlir")
        let llvm = Path.Combine(directory, "08_output.ll")
        File.WriteAllBytes(mlir, witnessed.PortableMlir)

        let tripleResult =
            match ctx.EmbeddedTarget, ctx.XtensaTarget, ctx.TargetTripleOverride with
            | Some _, Some _, _ -> Error "Exactly one MCU image target may be resolved"
            | _, _, Some declared -> Ok declared
            | Some t, None, None -> Ok (Target.triple t.Profile)
            | None, Some _, None -> Ok "xtensa-esp32s3-elf"
            | None, None, None when ctx.DeploymentMode = Core.Types.Dialects.DeploymentMode.Freestanding ->
                Ok (Target.triple CortexMProfile.CortexM33SoftFloat)
            | None, None, None -> Error "The MCU image target requires a declared triple"

        tripleResult
        |> Result.bind (fun triple ->
            let pointerBits = ctx.TargetPointerBits |> Option.orElse (Some witnessed.PointerBits)
            BackEnd.LLVM.Lowering.lowerToLLVMWithOwner ctx.NativeTools mlir llvm triple pointerBits
            |> Result.bind (fun () ->
                if ctx.EmitIntermediateOnly then
                    Ok (IntermediateOnly "LLVM IR")
                elif ctx.DeploymentMode = Core.Types.Dialects.DeploymentMode.Freestanding && ctx.EmbeddedTarget.IsNone && ctx.XtensaTarget.IsNone then
                    let objPath =
                        if Path.HasExtension ctx.OutputPath then ctx.OutputPath
                        else ctx.OutputPath + ".o"
                    Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath objPath)) |> ignore
                    match Fidelity.PHG.Mlir.NativeToolchainRunner.discoverToolchain () with
                    | Error err -> Error err
                    | Ok tools ->
                        let llText = File.ReadAllText llvm
                        Fidelity.PHG.Mlir.NativeToolchainRunner.compileArmCortexM33Object tools llText directory
                        |> Result.map (fun objBytes ->
                            File.WriteAllBytes(objPath, objBytes)
                            NativeBinary objPath)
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
                            if ctx.Deploy then Error "Xtensa image download is not implemented; flash the .bin with an external loader"
                            else Ok (NativeBinary elf))
                    | None, None -> Error "Missing resolved MCU image declaration"
                    | Some _, Some _ -> Error "Exactly one MCU image target may be resolved"))
}

/// Two-sided portable correspondence is validated before any MCU target lowering transform.
let backend : BackEnd =
    { implementation with Compile = WitnessedInput.compile implementation.Compile }
