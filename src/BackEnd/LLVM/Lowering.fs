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
            let hasAsyncDialect = ReadOnlySpan<byte>(targetedBytes).IndexOf("async.execute "B) >= 0
            match Fidelity.PHG.Mlir.NativeToolchainRunner.discoverToolchain () with
            | Ok tools ->
                let lowerRes =
                    if not hasAsyncDialect then
                        Fidelity.PHG.Mlir.NativeToolchainRunner.lowerMlirToLlvmIr tools targetedBytes width
                    else
                        let pipelineArg = buildPipelineArg targetedBytes width
                        Fidelity.PHG.Mlir.NativeToolchainRunner.lowerMlirToLlvmIrOverlapped tools targetedBytes pipelineArg
                return! lowerRes |> Result.mapError (fun msg -> "MLIR lowering failed: " + msg)
            | Error _ ->
                let pipelineArg = buildPipelineArg targetedBytes width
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
    let willDefineStdin = ir.Contains("@__phg_read_stdin(") && (isWindows || isLinuxX64)
    let willDefineTimeNow = ir.Contains("@__phg_time_now_ms(") && (isWindows || isLinuxX64)
    let willDefineTimeUtc = ir.Contains("@__phg_time_utc_offset_sec(") && (isWindows || isLinuxX64)
    let willDefineNanosleep = ir.Contains("@__phg_sys_nanosleep(") && (isWindows || isLinuxX64)
    let mutable needsAbort = false
    let mutable needsPuts = false
    let mutable needsFree = false
    let mutable needsFreeRaw64 = false
    let mutable needsMalloc64 = false
    let mutable needsViewFromRaw64 = false
    let mutable needsCstrZeroCopy64 = false
    let nullFnNames = System.Collections.Generic.List<string>()
    for line in lines do
        if willDefineStdout && line.Contains("declare ") && line.Contains("@__phg_write_stdout(") then ()
        elif willDefineStdin && line.Contains("declare ") && line.Contains("@__phg_read_stdin(") then ()
        elif willDefineTimeNow && line.Contains("declare ") && line.Contains("@__phg_time_now_ms(") then ()
        elif willDefineTimeUtc && line.Contains("declare ") && line.Contains("@__phg_time_utc_offset_sec(") then ()
        elif willDefineNanosleep && line.Contains("declare ") && line.Contains("@__phg_sys_nanosleep(") then ()
        elif line.Trim() = "declare { ptr, ptr, i64, [1 x i64], [1 x i64] } @__phg_view_from_raw(i64, i64)" then
            needsViewFromRaw64 <- true
        elif line.Trim() = "declare i64 @__phg_cstr_try_zero_copy(ptr, ptr, i64, i64, i64)" then
            needsCstrZeroCopy64 <- true
        elif line.Trim() = "declare void @__phg_free_raw(i64)" then
            needsFreeRaw64 <- true
            if isWindows || mode = DeploymentMode.Freestanding then needsFree <- true
        elif line.Contains("declare ptr @__phg_null_fn_") && line.Trim().EndsWith("()") then
            let tr = line.Trim()
            let atIdx = tr.IndexOf("@__phg_null_fn_", StringComparison.Ordinal)
            let parenIdx = tr.IndexOf('(', atIdx)
            if atIdx >= 0 && parenIdx > atIdx then
                nullFnNames.Add(tr.Substring(atIdx, parenIdx - atIdx))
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

    for nf in nullFnNames do
        sb.Append("define ptr ").Append(nf).AppendLine("() { ret ptr null }") |> ignore
    if needsViewFromRaw64 then
        sb.AppendLine("define { ptr, ptr, i64, [1 x i64], [1 x i64] } @__phg_view_from_raw(i64 %addr, i64 %len) {") |> ignore
        sb.AppendLine("  %p = inttoptr i64 %addr to ptr") |> ignore
        sb.AppendLine("  %s0 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } poison, ptr %p, 0") |> ignore
        sb.AppendLine("  %s1 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s0, ptr %p, 1") |> ignore
        sb.AppendLine("  %s2 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s1, i64 0, 2") |> ignore
        sb.AppendLine("  %s3 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s2, i64 %len, 3, 0") |> ignore
        sb.AppendLine("  %s4 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s3, i64 1, 4, 0") |> ignore
        sb.AppendLine("  ret { ptr, ptr, i64, [1 x i64], [1 x i64] } %s4") |> ignore
        sb.AppendLine("}") |> ignore
    if needsCstrZeroCopy64 then
        sb.AppendLine("define i64 @__phg_cstr_try_zero_copy(ptr %alloc, ptr %aligned, i64 %off, i64 %len, i64 %stride) {") |> ignore
        sb.AppendLine("  %base = getelementptr i8, ptr %aligned, i64 %off") |> ignore
        sb.AppendLine("  %endp = getelementptr i8, ptr %base, i64 %len") |> ignore
        sb.AppendLine("  %term = load i8, ptr %endp, align 1") |> ignore
        sb.AppendLine("  %isNul = icmp eq i8 %term, 0") |> ignore
        sb.AppendLine("  %addr = ptrtoint ptr %base to i64") |> ignore
        sb.AppendLine("  %res = select i1 %isNul, i64 %addr, i64 0") |> ignore
        sb.AppendLine("  ret i64 %res") |> ignore
        sb.AppendLine("}") |> ignore

    if needsAbort then
        sb.AppendLine("define void @abort() { unreachable }") |> ignore
    if needsPuts then
        if ir.Contains("declare i32 @puts(ptr)") then
            sb.AppendLine("define i32 @puts(ptr %s) { ret i32 0 }") |> ignore
        else
            sb.AppendLine("define void @puts(ptr %s) { ret void }") |> ignore
    if needsFree && not (isWindows && needsMalloc64) then
        if isWindows then
            sb.AppendLine("declare ptr @GetProcessHeap()") |> ignore
            sb.AppendLine("declare i32 @HeapFree(ptr, i32, ptr)") |> ignore
            sb.AppendLine("define void @free(ptr %p) {") |> ignore
            sb.AppendLine("  %isNull = icmp eq ptr %p, null") |> ignore
            sb.AppendLine("  br i1 %isNull, label %done, label %do_free") |> ignore
            sb.AppendLine("do_free:") |> ignore
            sb.AppendLine("  %h = call ptr @GetProcessHeap()") |> ignore
            sb.AppendLine("  %ok = call i32 @HeapFree(ptr %h, i32 0, ptr %p)") |> ignore
            sb.AppendLine("  br label %done") |> ignore
            sb.AppendLine("done:") |> ignore
            sb.AppendLine("  ret void") |> ignore
            sb.AppendLine("}") |> ignore
        else
            sb.AppendLine("define void @free(ptr %p) { ret void }") |> ignore
    if needsFreeRaw64 then
        if not needsFree && not (ir.Contains("declare void @free(ptr)")) && not (ir.Contains("define void @free(")) then
            sb.AppendLine("declare void @free(ptr)") |> ignore
        sb.AppendLine("define void @__phg_free_raw(i64 %addr) {") |> ignore
        sb.AppendLine("  %p = inttoptr i64 %addr to ptr") |> ignore
        sb.AppendLine("  call void @free(ptr %p)") |> ignore
        sb.AppendLine("  ret void") |> ignore
        sb.AppendLine("}") |> ignore
    if needsMalloc64 then
        if isWindows then
            sb.AppendLine("declare ptr @GetProcessHeap()") |> ignore
            sb.AppendLine("declare ptr @HeapAlloc(ptr, i32, i64)") |> ignore
            sb.AppendLine("define ptr @malloc(i64 %n) {") |> ignore
            sb.AppendLine("  %h = call ptr @GetProcessHeap()") |> ignore
            sb.AppendLine("  %isZero = icmp eq i64 %n, 0") |> ignore
            sb.AppendLine("  %sz = select i1 %isZero, i64 8, i64 %n") |> ignore
            sb.AppendLine("  %p = call ptr @HeapAlloc(ptr %h, i32 8, i64 %sz)") |> ignore
            sb.AppendLine("  ret ptr %p") |> ignore
            sb.AppendLine("}") |> ignore
            if needsFree then
                sb.AppendLine("declare i32 @HeapFree(ptr, i32, ptr)") |> ignore
                sb.AppendLine("define void @free(ptr %p) {") |> ignore
                sb.AppendLine("  %isNull = icmp eq ptr %p, null") |> ignore
                sb.AppendLine("  br i1 %isNull, label %done, label %do_free") |> ignore
                sb.AppendLine("do_free:") |> ignore
                sb.AppendLine("  %h = call ptr @GetProcessHeap()") |> ignore
                sb.AppendLine("  %ok = call i32 @HeapFree(ptr %h, i32 0, ptr %p)") |> ignore
                sb.AppendLine("  br label %done") |> ignore
                sb.AppendLine("done:") |> ignore
                sb.AppendLine("  ret void") |> ignore
                sb.AppendLine("}") |> ignore
        else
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
        if willDefineStdout || willDefineStdin then
            sb.AppendLine("declare ptr @GetStdHandle(i32)") |> ignore
        if willDefineStdout then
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
        if willDefineStdin then
            sb.AppendLine("declare i32 @ReadFile(ptr, ptr, i32, ptr, ptr)") |> ignore
            sb.AppendLine("define i64 @__phg_read_stdin(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %st, i64 %cap) {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %h = call ptr @GetStdHandle(i32 -10)") |> ignore
            sb.AppendLine("  %base = getelementptr i8, ptr %aligned, i64 %off") |> ignore
            sb.AppendLine("  %ch = alloca i8, align 1") |> ignore
            sb.AppendLine("  %got = alloca i32, align 4") |> ignore
            sb.AppendLine("  %cnt = alloca i64, align 8") |> ignore
            sb.AppendLine("  store i64 0, ptr %cnt, align 8") |> ignore
            sb.AppendLine("  br label %loop") |> ignore
            sb.AppendLine("loop:") |> ignore
            sb.AppendLine("  %i = load i64, ptr %cnt, align 8") |> ignore
            sb.AppendLine("  %hasRoom = icmp slt i64 %i, %cap") |> ignore
            sb.AppendLine("  br i1 %hasRoom, label %readb, label %done") |> ignore
            sb.AppendLine("readb:") |> ignore
            sb.AppendLine("  store i32 0, ptr %got, align 4") |> ignore
            sb.AppendLine("  %ok = call i32 @ReadFile(ptr %h, ptr %ch, i32 1, ptr %got, ptr null)") |> ignore
            sb.AppendLine("  %n = load i32, ptr %got, align 4") |> ignore
            sb.AppendLine("  %ok1 = icmp ne i32 %ok, 0") |> ignore
            sb.AppendLine("  %n1 = icmp sgt i32 %n, 0") |> ignore
            sb.AppendLine("  %good = and i1 %ok1, %n1") |> ignore
            sb.AppendLine("  br i1 %good, label %checkb, label %done") |> ignore
            sb.AppendLine("checkb:") |> ignore
            sb.AppendLine("  %b = load i8, ptr %ch, align 1") |> ignore
            sb.AppendLine("  %isLf = icmp eq i8 %b, 10") |> ignore
            sb.AppendLine("  br i1 %isLf, label %done, label %checkcr") |> ignore
            sb.AppendLine("checkcr:") |> ignore
            sb.AppendLine("  %isCr = icmp eq i8 %b, 13") |> ignore
            sb.AppendLine("  br i1 %isCr, label %loop, label %storeb") |> ignore
            sb.AppendLine("storeb:") |> ignore
            sb.AppendLine("  %dst = getelementptr i8, ptr %base, i64 %i") |> ignore
            sb.AppendLine("  store i8 %b, ptr %dst, align 1") |> ignore
            sb.AppendLine("  %ni = add i64 %i, 1") |> ignore
            sb.AppendLine("  store i64 %ni, ptr %cnt, align 8") |> ignore
            sb.AppendLine("  br label %loop") |> ignore
            sb.AppendLine("done:") |> ignore
            sb.AppendLine("  %res = load i64, ptr %cnt, align 8") |> ignore
            sb.AppendLine("  ret i64 %res") |> ignore
            sb.AppendLine("}") |> ignore
        if willDefineTimeNow then
            sb.AppendLine("declare void @GetSystemTimeAsFileTime(ptr)") |> ignore
            sb.AppendLine("define i64 @__phg_time_now_ms() {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %ft = alloca i64, align 8") |> ignore
            sb.AppendLine("  call void @GetSystemTimeAsFileTime(ptr %ft)") |> ignore
            sb.AppendLine("  %ticks = load i64, ptr %ft, align 8") |> ignore
            sb.AppendLine("  %unixTicks = sub i64 %ticks, 116444736000000000") |> ignore
            sb.AppendLine("  %ms = sdiv i64 %unixTicks, 10000") |> ignore
            sb.AppendLine("  ret i64 %ms") |> ignore
            sb.AppendLine("}") |> ignore
        if willDefineTimeUtc then
            sb.AppendLine("declare i32 @GetTimeZoneInformation(ptr)") |> ignore
            sb.AppendLine("define i64 @__phg_time_utc_offset_sec() {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %tzi = alloca [172 x i8], align 4") |> ignore
            sb.AppendLine("  %rc = call i32 @GetTimeZoneInformation(ptr %tzi)") |> ignore
            sb.AppendLine("  %bias32 = load i32, ptr %tzi, align 4") |> ignore
            sb.AppendLine("  %bias64 = sext i32 %bias32 to i64") |> ignore
            sb.AppendLine("  %neg = sub i64 0, %bias64") |> ignore
            sb.AppendLine("  %sec = mul i64 %neg, 60") |> ignore
            sb.AppendLine("  ret i64 %sec") |> ignore
            sb.AppendLine("}") |> ignore
        if willDefineNanosleep then
            sb.AppendLine("declare void @Sleep(i32)") |> ignore
            sb.AppendLine("define i32 @__phg_sys_nanosleep(i64 %ns) {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %ms64 = sdiv i64 %ns, 1000000") |> ignore
            sb.AppendLine("  %ms32 = trunc i64 %ms64 to i32") |> ignore
            sb.AppendLine("  call void @Sleep(i32 %ms32)") |> ignore
            sb.AppendLine("  ret i32 0") |> ignore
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
        if willDefineStdin then
            sb.AppendLine("define i64 @__phg_read_stdin(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %st, i64 %cap) {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %base = getelementptr i8, ptr %aligned, i64 %off") |> ignore
            sb.AppendLine("  %ch = alloca i8, align 1") |> ignore
            sb.AppendLine("  %cnt = alloca i64, align 8") |> ignore
            sb.AppendLine("  store i64 0, ptr %cnt, align 8") |> ignore
            sb.AppendLine("  br label %loop") |> ignore
            sb.AppendLine("loop:") |> ignore
            sb.AppendLine("  %i = load i64, ptr %cnt, align 8") |> ignore
            sb.AppendLine("  %hasRoom = icmp slt i64 %i, %cap") |> ignore
            sb.AppendLine("  br i1 %hasRoom, label %readb, label %done") |> ignore
            sb.AppendLine("readb:") |> ignore
            sb.AppendLine("  %n = call i64 asm sideeffect \"syscall\", \"={rax},{rax},{rdi},{rsi},{rdx},~{rcx},~{r11},~{memory}\"(i64 0, i64 0, ptr %ch, i64 1)") |> ignore
            sb.AppendLine("  %good = icmp sgt i64 %n, 0") |> ignore
            sb.AppendLine("  br i1 %good, label %checkb, label %done") |> ignore
            sb.AppendLine("checkb:") |> ignore
            sb.AppendLine("  %b = load i8, ptr %ch, align 1") |> ignore
            sb.AppendLine("  %isLf = icmp eq i8 %b, 10") |> ignore
            sb.AppendLine("  br i1 %isLf, label %done, label %checkcr") |> ignore
            sb.AppendLine("checkcr:") |> ignore
            sb.AppendLine("  %isCr = icmp eq i8 %b, 13") |> ignore
            sb.AppendLine("  br i1 %isCr, label %loop, label %storeb") |> ignore
            sb.AppendLine("storeb:") |> ignore
            sb.AppendLine("  %dst = getelementptr i8, ptr %base, i64 %i") |> ignore
            sb.AppendLine("  store i8 %b, ptr %dst, align 1") |> ignore
            sb.AppendLine("  %ni = add i64 %i, 1") |> ignore
            sb.AppendLine("  store i64 %ni, ptr %cnt, align 8") |> ignore
            sb.AppendLine("  br label %loop") |> ignore
            sb.AppendLine("done:") |> ignore
            sb.AppendLine("  %res = load i64, ptr %cnt, align 8") |> ignore
            sb.AppendLine("  ret i64 %res") |> ignore
            sb.AppendLine("}") |> ignore
        if willDefineTimeNow then
            sb.AppendLine("define i64 @__phg_time_now_ms() {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %tv = alloca [2 x i64], align 8") |> ignore
            sb.AppendLine("  %rc = call i64 asm sideeffect \"syscall\", \"={rax},{rax},{rdi},{rsi},~{rcx},~{r11},~{memory}\"(i64 96, ptr %tv, i64 0)") |> ignore
            sb.AppendLine("  %sec = load i64, ptr %tv, align 8") |> ignore
            sb.AppendLine("  %usecPtr = getelementptr i64, ptr %tv, i64 1") |> ignore
            sb.AppendLine("  %usec = load i64, ptr %usecPtr, align 8") |> ignore
            sb.AppendLine("  %sMs = mul i64 %sec, 1000") |> ignore
            sb.AppendLine("  %uMs = sdiv i64 %usec, 1000") |> ignore
            sb.AppendLine("  %tot = add i64 %sMs, %uMs") |> ignore
            sb.AppendLine("  ret i64 %tot") |> ignore
            sb.AppendLine("}") |> ignore
        if willDefineTimeUtc then
            sb.AppendLine("define i64 @__phg_time_utc_offset_sec() { ret i64 0 }") |> ignore
        if willDefineNanosleep then
            sb.AppendLine("define i32 @__phg_sys_nanosleep(i64 %ns) {") |> ignore
            sb.AppendLine("entry:") |> ignore
            sb.AppendLine("  %ts = alloca [2 x i64], align 8") |> ignore
            sb.AppendLine("  %sec = sdiv i64 %ns, 1000000000") |> ignore
            sb.AppendLine("  %rem = srem i64 %ns, 1000000000") |> ignore
            sb.AppendLine("  store i64 %sec, ptr %ts, align 8") |> ignore
            sb.AppendLine("  %nsecPtr = getelementptr i64, ptr %ts, i64 1") |> ignore
            sb.AppendLine("  store i64 %rem, ptr %nsecPtr, align 8") |> ignore
            sb.AppendLine("  %rc = call i64 asm sideeffect \"syscall\", \"={rax},{rax},{rdi},{rsi},~{rcx},~{r11},~{memory}\"(i64 35, ptr %ts, i64 0)") |> ignore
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
