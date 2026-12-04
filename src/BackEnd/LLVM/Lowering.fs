/// LLVM Lowering — Stock MLIR dialect lowering to LLVM IR (`mlir-opt` + `mlir-translate`)
/// plus target-specific runtime realization strictly below the portable witness boundary.
///
/// Zero `Alex.MLIROp` AST rewriting, zero `Fidelity.PSG`, zero custom MLIR plugins (`ARCH001`).
module BackEnd.LLVM.Lowering

open System
open System.IO
open System.Text
open Core.Types.Dialects

type RealizationError = string

module private Result =
    let bind f r = Microsoft.FSharp.Core.Result.bind f r
    let map f r = Microsoft.FSharp.Core.Result.map f r
    let mapError f r = Microsoft.FSharp.Core.Result.mapError f r
    let isOk r = Microsoft.FSharp.Core.Result.isOk r

type private ResultBuilder() =
    member _.Return(x) = Ok x
    member _.ReturnFrom(m: Result<'T, 'E>) = m
    member _.Bind(m: Result<'T, 'E>, f: 'T -> Result<'U, 'E>) = Result.bind f m
    member _.Zero() = Ok ()
    member _.Combine(a: Result<unit, 'E>, f: unit -> Result<'T, 'E>) =
        match a with
        | Ok () -> f ()
        | Error e -> Error e
    member _.Delay(f: unit -> Result<'T, string>) = f
    member _.Run(f: unit -> Result<'T, string>) =
        try f ()
        with error -> Error error.Message

let private result = ResultBuilder()

let private utf8NoBom = UTF8Encoding(false)

let private tryResolveMlirTool (name: string) : string =
    match Fidelity.PHG.Mlir.NativeToolchainRunner.discoverToolchain () with
    | Ok tools when name = "mlir-opt" -> tools.MlirOptPath
    | Ok tools when name = "mlir-translate" -> tools.MlirTranslatePath
    | _ ->
        let exeName = if OperatingSystem.IsWindows() then name + ".exe" else name
        let paths = Environment.GetEnvironmentVariable "PATH" |> Option.ofObj |> Option.defaultValue ""
        match Composer.Hosting.HostPlatform.tryFindInDirectories (Composer.Hosting.HostPlatform.pathDirectories paths) name with
        | Some found -> found
        | None ->
            let candidates =
                [ Path.Combine(@"C:\tools\llvm-22\bin", exeName)
                  Path.Combine(@"C:\Program Files\LLVM\bin", exeName) ]
            candidates |> List.tryFind File.Exists |> Option.defaultValue name

let private attachMcuAttributesIfNeeded (portableMlir: byte[]) (triple: string) (isCortexM: bool) (isXtensa: bool) : byte[] =
    if not (isCortexM || isXtensa) then portableMlir
    else
        let source = utf8NoBom.GetString(portableMlir)
        let dl =
            if isCortexM then "e-m:e-p:32:32-Fi8-i64:64-v128:64:128-a:0:32-n32-S64"
            else "e-m:e-p:32:32-i8:8:32-i16:16:32-i64:64-n32"
        let attrTag = "attributes {"
        let firstLineEnd =
            let nl = source.IndexOf('\n')
            if nl >= 0 then nl else source.Length
        let attrIdx = source.IndexOf(attrTag, 0, firstLineEnd, StringComparison.Ordinal)
        let targetedSource =
            if attrIdx >= 0 then
                let closeAttr = source.IndexOf('}', attrIdx + attrTag.Length)
                if closeAttr > attrIdx then
                    source.Substring(0, closeAttr)
                    + $", llvm.target_triple = \"{triple}\", llvm.data_layout = \"{dl}\""
                    + source.Substring(closeAttr)
                else source
            else
                let brace = source.IndexOf('{')
                if brace < 0 then source
                else
                    let header = source.Substring(0, brace).TrimEnd()
                    let tail = source.Substring(brace)
                    header + $" attributes {{llvm.target_triple = \"{triple}\", llvm.data_layout = \"{dl}\"}} " + tail
        utf8NoBom.GetBytes(targetedSource)

let private buildPipelineArg (portableMlir: byte[]) (width: int) : string =
    let hasAsync = ReadOnlySpan<byte>(portableMlir).IndexOf("async.execute "B) >= 0
    let indexPass name = $"{name}{{index-bitwidth={width}}}"
    let passes =
        (if hasAsync then
            ["async-to-async-runtime"; "async-runtime-ref-counting"; "convert-async-to-llvm"] else [])
        @ [ indexPass "finalize-memref-to-llvm"; "expand-strided-metadata"; indexPass "finalize-memref-to-llvm"
            "convert-scf-to-cf"; indexPass "convert-cf-to-llvm"
            indexPass "convert-index-to-llvm"; indexPass "convert-func-to-llvm"
            indexPass "convert-arith-to-llvm"
            "reconcile-unrealized-casts"; "canonicalize" ]
    "--pass-pipeline=builtin.module(" + String.concat "," passes + ")"

/// Lower portable MLIR UTF-8 bytes directly to LLVM IR text in memory, overlapping `mlir-opt` and `mlir-translate`!
let lowerBytesToLlvmIrWithOwner owner (portableMlir: byte[]) (triple: string) (pointerBits: int option) : Result<string, RealizationError> =
    match pointerBits with
    | None ->
        Error $"Platform resolution did not settle the Pointer width for LLVM lowering of target {triple}: no index bitwidth can be selected"
    | Some width ->
        result {
            let isCortexM = triple.StartsWith("thumbv8m.main-", StringComparison.Ordinal) || triple.StartsWith("thumbv7em-", StringComparison.Ordinal)
            let isXtensa = triple.StartsWith("xtensa", StringComparison.Ordinal)
            if (isCortexM || isXtensa) && width <> 32 then
                return! Error "MLIR lowering failed: This MCU target requires a declared 32-bit Pointer dimension."
            let targetedBytes = attachMcuAttributesIfNeeded portableMlir triple isCortexM isXtensa
            let pipelineArg = buildPipelineArg targetedBytes width
            match Fidelity.PHG.Mlir.NativeToolchainRunner.discoverToolchain () with
            | Ok tools ->
                return!
                    Fidelity.PHG.Mlir.NativeToolchainRunner.lowerMlirToLlvmIrOverlapped tools targetedBytes pipelineArg
                    |> Result.mapError (fun msg -> "MLIR lowering failed: " + msg)
            | Error _ ->
                let mlirOpt = tryResolveMlirTool "mlir-opt"
                let mlirTranslate = tryResolveMlirTool "mlir-translate"
                let optReq = { Composer.Hosting.ToolRequest.create mlirOpt [pipelineArg] with StandardInput = Some (utf8NoBom.GetString(targetedBytes)) }
                let! optimized =
                    Composer.Hosting.Tool.runSynchronously owner optReq
                    |> Result.mapError (fun msg -> "MLIR lowering failed: " + msg)
                if optimized.ExitCode <> 0 then
                    return! Error $"mlir-opt failed: {optimized.StandardError}"
                let trReq = { Composer.Hosting.ToolRequest.create mlirTranslate ["--mlir-to-llvmir"] with StandardInput = Some optimized.StandardOutput }
                let! translated =
                    Composer.Hosting.Tool.runSynchronously owner trReq
                    |> Result.mapError (fun msg -> "MLIR lowering failed: " + msg)
                if translated.ExitCode <> 0 then
                    return! Error $"mlir-translate failed: {translated.StandardError}"
                return translated.StandardOutput
        }

/// Lower portable MLIR file to LLVM IR file using stock `mlir-opt` and `mlir-translate`.
let lowerToLLVMWithOwner owner (mlirPath: string) (llvmPath: string) (triple: string) (pointerBits: int option) : Result<unit, RealizationError> =
    try
        let bytes = File.ReadAllBytes mlirPath
        lowerBytesToLlvmIrWithOwner owner bytes triple pointerBits
        |> Result.bind (fun ir ->
            try
                File.WriteAllText(llvmPath, ir, utf8NoBom)
                Ok ()
            with ex -> Error ("MLIR lowering failed: " + ex.Message))
    with ex -> Error ("MLIR lowering failed: " + ex.Message)

let lowerToLLVM mlirPath llvmPath triple pointerBits =
    Composer.Hosting.ManagedTools.withOwner (fun owner -> lowerToLLVMWithOwner owner mlirPath llvmPath triple pointerBits)

/// Realize target-specific zero-CRT runtime shims (`@__phg_write_stdout`, Windows `@_fltused`/`@__chkstk`,
/// or Linux freestanding `@_start` + `syscall`) strictly below the portable witness boundary in memory.
let realizeTargetRuntimeLlvmText (ir: string) (triple: string) (mode: DeploymentMode) (usesStdout: bool) : string =
    let isWindows = triple.Contains("windows", StringComparison.OrdinalIgnoreCase) || triple.Contains("mingw", StringComparison.OrdinalIgnoreCase)
    let isLinuxX64 = triple.StartsWith("x86_64", StringComparison.OrdinalIgnoreCase) && triple.Contains("linux", StringComparison.OrdinalIgnoreCase)
    let sb = StringBuilder(ir.Length + 1024)
    let lines = ir.Split('\n')
    let willDefineStdout = usesStdout && (isWindows || isLinuxX64)
    let mutable needsAbort = false
    let mutable needsPuts = false
    let mutable needsFree = false
    let mutable needsMalloc64 = false
    for line in lines do
        if willDefineStdout && line.Contains("declare ") && line.Contains("@__phg_write_stdout(") then ()
        elif (isWindows || mode = DeploymentMode.Freestanding) && line.Trim() = "declare void @abort()" then
            needsAbort <- true
        elif (isWindows || mode = DeploymentMode.Freestanding) && (line.Trim() = "declare void @puts(ptr)" || line.Trim() = "declare i32 @puts(ptr)") then
            needsPuts <- true
        elif (isWindows || mode = DeploymentMode.Freestanding) && line.Trim() = "declare void @free(ptr)" then
            needsFree <- true
        elif (isWindows || mode = DeploymentMode.Freestanding) && line.Trim() = "declare ptr @malloc(i64)" then
            needsMalloc64 <- true
        else
            sb.Append(line).Append('\n') |> ignore

    if needsAbort then
        sb.AppendLine("define void @abort() { unreachable }") |> ignore
    if needsPuts then
        if ir.Contains("declare i32 @puts(ptr)") then
            sb.AppendLine("define i32 @puts(ptr %s) { ret i32 0 }") |> ignore
        else
            sb.AppendLine("define void @puts(ptr %s) { ret void }") |> ignore
    if needsFree then
        sb.AppendLine("define void @free(ptr %p) { ret void }") |> ignore
    if needsMalloc64 then
        sb.AppendLine("@__phg_bump_buf = internal global [262144 x i8] zeroinitializer, align 16") |> ignore
        sb.AppendLine("@__phg_bump_pos = internal global i64 0, align 8") |> ignore
        sb.AppendLine("define ptr @malloc(i64 %n) {") |> ignore
        sb.AppendLine("  %cur = load i64, ptr @__phg_bump_pos") |> ignore
        sb.AppendLine("  %n7 = add i64 %n, 7") |> ignore
        sb.AppendLine("  %aligned = and i64 %n7, -8") |> ignore
        sb.AppendLine("  %next = add i64 %cur, %aligned") |> ignore
        sb.AppendLine("  store i64 %next, ptr @__phg_bump_pos") |> ignore
        sb.AppendLine("  %ptr = getelementptr inbounds [262144 x i8], ptr @__phg_bump_buf, i64 0, i64 %cur") |> ignore
        sb.AppendLine("  ret ptr %ptr") |> ignore
        sb.AppendLine("}") |> ignore

    if isWindows then
        if not (ir.Contains("@_fltused")) then
            sb.AppendLine("@_fltused = global i32 1") |> ignore
        if not (ir.Contains("@__chkstk")) then
            sb.AppendLine("define void @__chkstk() { ret void }") |> ignore
        if willDefineStdout then
            sb.AppendLine("declare ptr @GetStdHandle(i32)") |> ignore
            sb.AppendLine("declare i32 @WriteFile(ptr, ptr, i32, ptr, ptr)") |> ignore
            sb.AppendLine("define i32 @__phg_write_stdout(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %st, i64 %len) {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %h = call ptr @GetStdHandle(i32 -11)") |> ignore
            sb.AppendLine("  %p = getelementptr i8, ptr %aligned, i64 %off") |> ignore
            sb.AppendLine("  %n32 = trunc i64 %len to i32") |> ignore
            sb.AppendLine("  %written = alloca i32, align 4") |> ignore
            sb.AppendLine("  %ok = call i32 @WriteFile(ptr %h, ptr %p, i32 %n32, ptr %written, ptr null)") |> ignore
            sb.AppendLine("  ret i32 %ok") |> ignore
            sb.AppendLine("}") |> ignore
    elif isLinuxX64 then
        if willDefineStdout then
            sb.AppendLine("define i32 @__phg_write_stdout(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %st, i64 %len) {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %p = getelementptr i8, ptr %aligned, i64 %off") |> ignore
            sb.AppendLine("  %rc = call i64 asm sideeffect \"syscall\", \"={rax},{rax},{rdi},{rsi},{rdx},~{rcx},~{r11},~{memory}\"(i64 1, i64 1, ptr %p, i64 %len)") |> ignore
            sb.AppendLine("  %r32 = trunc i64 %rc to i32") |> ignore
            sb.AppendLine("  ret i32 %r32") |> ignore
            sb.AppendLine("}") |> ignore
        if mode = DeploymentMode.Freestanding && not (ir.Contains("define void @_start")) then
            sb.AppendLine("define void @_start() {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %rc = call i32 @main()") |> ignore
            sb.AppendLine("  %rc64 = sext i32 %rc to i64") |> ignore
            sb.AppendLine("  call void asm sideeffect \"syscall\", \"{rax},{rdi},~{rcx},~{r11}\"(i64 60, i64 %rc64)") |> ignore
            sb.AppendLine("  unreachable") |> ignore
            sb.AppendLine("}") |> ignore

    sb.ToString()

/// Realize target-specific zero-CRT runtime shims on an `.ll` file on disk.
let realizeTargetRuntimeLlvm (llvmPath: string) (triple: string) (mode: DeploymentMode) (usesStdout: bool) : Result<unit, RealizationError> =
    try
        let ir = File.ReadAllText(llvmPath)
        let realized = realizeTargetRuntimeLlvmText ir triple mode usesStdout
        File.WriteAllText(llvmPath, realized, utf8NoBom)
        Ok ()
    with ex ->
        Error ("Target runtime realization failed: " + ex.Message)
