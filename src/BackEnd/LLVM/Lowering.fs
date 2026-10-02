/// LLVM Lowering - MLIR dialect lowering to LLVM dialect
///
/// This module handles MLIR-to-LLVM IR conversion:
/// - Dialect lowering via mlir-opt (memref, scf, cf, index, func, arith → llvm)
/// - mlir-translate to LLVM IR
///
/// When Composer becomes self-hosted, this module gets replaced with
/// native MLIR dialect lowering.
module BackEnd.LLVM.Lowering

open System.IO

/// Lower MLIR to LLVM IR using mlir-opt and mlir-translate
let lowerToLLVMWithOwner owner (mlirPath: string) (llvmPath: string) (triple: string) (pointerBits: int option) : Result<unit, string> =
    // Set index width BEFORE converting memrefs/functions. A late LLVM
    // target triple cannot repair already materialized i64 descriptors.
    // The width is the declared core's Pointer dimension, never assumed.
    match pointerBits with
    | None ->
        Error (sprintf "PSG settlement (platform resolution) did not settle the Pointer width for LLVM lowering of target %s: the declared core has no Pointer dimension, so no index bitwidth can be selected" triple)
    | Some width ->
    try
        let isCortexM = triple.StartsWith("thumbv8m.main-") || triple.StartsWith("thumbv7em-")
        let isXtensa = triple.StartsWith("xtensa")
        if (isCortexM || isXtensa) && width <> 32 then failwith "This MCU target requires a declared 32-bit Pointer dimension."
        let source = File.ReadAllText mlirPath
        // The data layout strings are the target's own, obtained from
        // `opt -mtriple=<triple> -passes=no-op-module` on an empty module rather
        // than hand-written; the Xtensa one was read from the 22.1.8 build.
        let attributes =
            if isCortexM then
                sprintf " attributes {llvm.target_triple = \"%s\", llvm.data_layout = \"e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64\"} " triple
            elif isXtensa then
                sprintf " attributes {llvm.target_triple = \"%s\", llvm.data_layout = \"e-m:e-p:32:32-i8:8:32-i16:16:32-i64:64-n32\"} " triple
            else " "
        let targetedPath = Path.ChangeExtension(mlirPath, ".target.mlir")
        let brace = source.IndexOf('{')
        if brace < 0 then failwith "Expected an MLIR module."
        File.WriteAllText(targetedPath, source.Substring(0, brace).TrimEnd() + attributes + source.Substring(brace))
        let mlirPath = targetedPath
        let indexPass name = sprintf "%s{index-bitwidth=%d}" name width
        // Target realization uses stock dialect conversions. Callable and FFI
        // semantics must already be settled in the PSG and witnessed faithfully.
        let passes =
            [ "expand-strided-metadata"; indexPass "finalize-memref-to-llvm"
              "convert-scf-to-cf"; "convert-cf-to-llvm"
              indexPass "convert-index-to-llvm"; indexPass "convert-func-to-llvm"
              indexPass "convert-arith-to-llvm"
              "reconcile-unrealized-casts"; "canonicalize" ]
        let pipeline = "builtin.module(" + String.concat "," passes + ")"
        let optimized = Composer.Hosting.Tool.runSynchronously owner (Composer.Hosting.ToolRequest.create "mlir-opt" ["--pass-pipeline=" + pipeline; mlirPath]) |> Result.defaultWith failwith
        if optimized.ExitCode <> 0 then
            Error (sprintf "mlir-opt failed: %s" optimized.StandardError)
        else
            let request = { Composer.Hosting.ToolRequest.create "mlir-translate" ["--mlir-to-llvmir"] with StandardInput = Some optimized.StandardOutput }
            let translated = Composer.Hosting.Tool.runSynchronously owner request |> Result.defaultWith failwith
            if translated.ExitCode <> 0 then
                Error (sprintf "mlir-translate failed: %s" translated.StandardError)
            else
                File.WriteAllText(llvmPath, translated.StandardOutput)
                Ok ()
    with ex ->
        Error (sprintf "MLIR lowering failed: %s" ex.Message)

let lowerToLLVM mlirPath llvmPath triple pointerBits =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> lowerToLLVMWithOwner owner mlirPath llvmPath triple pointerBits)
