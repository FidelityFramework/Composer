/// Realize the diagnostic effect of an already witnessed portable assertion.
/// This target pass consumes typed operations, never source nodes or MLIR text.
module BackEnd.LLVM.RequirementRealization

open System
open System.Text
open System.Text.RegularExpressions
open System.Collections.Generic
open Alex.Dialects.Core.Types
open Alex.Dialects.Core.Serialize
open Core.Types.Pipeline

/// Linux AMD64 process ABI, selected from checked platform/runtime facts.
/// Fidelity.Platform/Environments/Linux/x86_64/Environment.clef declares
/// sysWrite=1, sysExitGroup=231 and negative-return errno; Console.clef declares
/// STDERR=2. The syscall register convention belongs to this backend profile.
type LinuxX64Process = private | LinuxX64Process | WindowsX64Process

/// Exact Linux termination effect shared by realization and artifact checking.
let internal linuxFailureExit = "syscall", "={rax},0,{rdi},~{rcx},~{r11},~{memory},~{flags}", 231L, 1L

let selectRuntime (context: BackEndContext) (triple: string) =
    let processDeployment =
        match context.DeploymentMode with
        | Core.Types.Dialects.DeploymentMode.Console | Core.Types.Dialects.DeploymentMode.Library -> true
        | _ -> false
    if processDeployment && (TargetProfiles.libcAmd64 context triple).IsSome then
        Some LinuxX64Process
    elif (TargetProfiles.windowsAmd64Console context).IsSome && triple = "x86_64-pc-windows-msvc" then Some WindowsX64Process
    else None

/// UTF8 is encoded byte-for-byte, including NUL, quotes and newlines. A final
/// newline is the process diagnostic convention; no C string or format string
/// interpretation can truncate or reinterpret the specified diagnostic.
let private diagnosticBytes message =
    let encoding = UTF8Encoding(false, true)
    encoding.GetBytes(message + "\n")

/// Backend-owned target helper serialization. The condition is the original
/// witnessed i1; its success edge performs no diagnostic IO. RawMLIR here is
/// solely the output of this fixed target serializer, never parsed input text.
let private helper name dataName (bytes: byte array) =
    let data = bytes |> Array.map (fun value -> sprintf "\\%02X" value) |> String.concat ""
    let globalText = sprintf "llvm.mlir.global private constant @%s(\"%s\") : !llvm.array<%d x i8>" dataName data bytes.Length
    let body = """func.func private @$FUNCTION(%condition: i1) {
  cf.cond_br %condition, ^satisfied, ^failed
^satisfied:
  func.return
^failed:
  %data = llvm.mlir.addressof @$DATA : !llvm.ptr
  %length = llvm.mlir.constant($LENGTH : i64) : i64
  %write_number = llvm.mlir.constant(1 : i64) : i64
  %stderr = llvm.mlir.constant(2 : i64) : i64
  %zero = llvm.mlir.constant(0 : i64) : i64
  %eintr = llvm.mlir.constant(-4 : i64) : i64
  cf.br ^write(%data, %length : !llvm.ptr, i64)
^write(%cursor: !llvm.ptr, %remaining: i64):
  %written = llvm.inline_asm has_side_effects "syscall", "={rax},0,{rdi},{rsi},{rdx},~{rcx},~{r11},~{memory},~{flags}" %write_number, %stderr, %cursor, %remaining : (i64, i64, !llvm.ptr, i64) -> i64
  %interrupted = llvm.icmp "eq" %written, %eintr : i64
  cf.cond_br %interrupted, ^write(%cursor, %remaining : !llvm.ptr, i64), ^progress
^progress:
  %positive = llvm.icmp "sgt" %written, %zero : i64
  cf.cond_br %positive, ^advance, ^terminate
^advance:
  %next = llvm.getelementptr %cursor[%written] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %left = llvm.sub %remaining, %written : i64
  %complete = llvm.icmp "eq" %left, %zero : i64
  cf.cond_br %complete, ^terminate, ^write(%next, %left : !llvm.ptr, i64)
^terminate:
  %exit_number = llvm.mlir.constant($EXIT_NUMBER : i64) : i64
  %status = llvm.mlir.constant($EXIT_STATUS : i64) : i64
  %exited = llvm.inline_asm has_side_effects "$EXIT_ASM", "$EXIT_CONSTRAINTS" %exit_number, %status : (i64, i64) -> i64
  llvm.unreachable
}"""
    let asm, constraints, number, status = linuxFailureExit
    let body = body.Replace("$FUNCTION", name).Replace("$DATA", dataName).Replace("$LENGTH", string bytes.Length)
                   .Replace("$EXIT_NUMBER", string number).Replace("$EXIT_STATUS", string status).Replace("$EXIT_ASM", asm).Replace("$EXIT_CONSTRAINTS", constraints)
    [MLIROp.RawMLIR globalText; MLIROp.RawMLIR body]

let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs

let private mapOption (f: 'T -> Result<'U, string>) (opt: 'T option) : Result<'U option, string> =
    match opt with
    | None -> Ok None
    | Some x -> f x |> Result.map Some

let private realizeCore (runtime: LinuxX64Process option) (input: BackEndInput) : Result<BackEndInput * Set<string>, string> =
    // Reserve typed symbols, and the literal spelling in opaque backend ops
    // conservatively. This is collision avoidance only, not IR parsing or
    // semantic reconstruction; an opaque occurrence can only reserve a name.
    let names = HashSet<string>(StringComparer.Ordinal)
    let opaque = ResizeArray<string>()
    let reserveOpaque text =
        // Quoted MLIR symbols can encode ASCII bytes as \HH. Decoding
        // these solely for conservative name reservation also covers
        // escaped spellings, without interpreting any opaque operation.
        let decoded = Regex.Replace(text, @"\\([0-9a-fA-F]{2})",
                          MatchEvaluator(fun occurrence -> string (char (Convert.ToInt32(occurrence.Groups[1].Value, 16)))))
        opaque.Add decoded
    let rec inspect operation =
        match operation with
        | MLIROp.FuncOp(FuncDef(name, _, _, body, _))
        | MLIROp.NoUnwindFunction(FuncDef(name, _, _, body, _)) ->
            names.Add name |> ignore
            List.iter inspect body
        | MLIROp.FuncOp(BoundaryFuncDecl(declaration, _, _)) -> names.Add declaration.Symbol |> ignore
        | MLIROp.FuncOp(IntrinsicWriteDecl declaration) -> names.Add declaration.Symbol |> ignore
        | MLIROp.FuncOp(FuncDecl(name, _, _, _, _))
        | MLIROp.FuncOp(FuncCall(_, name, _))
        | MLIROp.FuncOp(FuncConstant(_, name, _))
        | MLIROp.MemRefOp(GetGlobal(_, name, _))
        | MLIROp.GlobalString(name, _, _, _)
        | MLIROp.GlobalBytePool(name, _, _, _)
        | MLIROp.GlobalMemref(name, _, _)
        | MLIROp.GlobalArray(name, _, _) -> names.Add name |> ignore
        | MLIROp.HWOp(HWModule(name, _, _, body)) ->
            names.Add name |> ignore
            List.iter inspect body
        | MLIROp.SCFOp(If(_, yes, no, _)) -> List.iter inspect yes; no |> Option.iter (List.iter inspect)
        | MLIROp.SCFOp(While(condition, body)) -> List.iter inspect condition; List.iter inspect body
        | MLIROp.SCFOp(For(_, _, _, _, body))
        | MLIROp.Block(_, body)
        | MLIROp.Region body
        | MLIROp.SMTOp(SMTSolver body) -> List.iter inspect body
        | MLIROp.SCFOp(IndexSwitch(_, cases, fallback, _)) ->
            cases |> List.iter (snd >> List.iter inspect)
            List.iter inspect fallback
        | MLIROp.RawMLIR text -> reserveOpaque text
        | _ -> ()
    List.iter inspect input.Operations
    let mutable next = 0
    let fresh () =
        let rec choose () =
            let name = sprintf "__clef_requirement_%d" next
            next <- next + 1
            let dataName = name + "_bytes"
            if names.Contains name || names.Contains dataName
               || (opaque |> Seq.exists (fun text -> text.Contains(name, StringComparison.Ordinal))) then choose ()
            else
                names.Add name |> ignore
                names.Add dataName |> ignore
                name, dataName
        choose ()
    let definitions = ResizeArray<MLIROp>()
    let diagnostics = Dictionary<string, string>(StringComparer.Ordinal)
    let rec transform operation : Result<MLIROp, string> =
        let map = mapList transform
        match operation with
        | MLIROp.Assert(condition, message) ->
            if runtime.IsNone then
                Error "LLVM requirement realization failed: The selected platform has no admitted diagnostic-and-termination realization for a required assertion."
            elif input.PointerBits <> Ok 64 then
                Error "LLVM requirement realization failed: Linux AMD64 diagnostic realization requires the witnessed 64-bit Pointer dimension."
            else
                let name =
                    match diagnostics.TryGetValue message with
                    | true, name -> name
                    | _ ->
                        let name, dataName = fresh ()
                        let render = if runtime = Some WindowsX64Process then WindowsRequirements.helper else helper
                        definitions.AddRange(render name dataName (diagnosticBytes message))
                        diagnostics.Add(message, name)
                        name
                Ok (MLIROp.FuncOp(FuncCall([], name, [{ SSA = condition; Type = TInt(IntWidth 1) }])))
        | MLIROp.FuncOp(FuncDef(name, arguments, results, body, visibility)) ->
            map body |> Result.map (fun b -> MLIROp.FuncOp(FuncDef(name, arguments, results, b, visibility)))
        | MLIROp.NoUnwindFunction(FuncDef(name, arguments, results, body, visibility)) ->
            map body |> Result.map (fun b -> MLIROp.NoUnwindFunction(FuncDef(name, arguments, results, b, visibility)))
        | MLIROp.SCFOp(If(condition, yes, no, result)) ->
            map yes |> Result.bind (fun y ->
                mapOption map no |> Result.map (fun n -> MLIROp.SCFOp(If(condition, y, n, result))))
        | MLIROp.SCFOp(While(condition, body)) ->
            map condition |> Result.bind (fun c ->
                map body |> Result.map (fun b -> MLIROp.SCFOp(While(c, b))))
        | MLIROp.SCFOp(For(induction, lower, upper, step, body)) ->
            map body |> Result.map (fun b -> MLIROp.SCFOp(For(induction, lower, upper, step, b)))
        | MLIROp.SCFOp(IndexSwitch(selector, cases, fallback, results)) ->
            cases |> mapList (fun (tag, body) -> map body |> Result.map (fun b -> tag, b))
            |> Result.bind (fun cs ->
                map fallback |> Result.map (fun fb -> MLIROp.SCFOp(IndexSwitch(selector, cs, fb, results))))
        | MLIROp.Block(label, body) ->
            map body |> Result.map (fun b -> MLIROp.Block(label, b))
        | MLIROp.Region body ->
            map body |> Result.map MLIROp.Region
        | MLIROp.HWOp(HWModule(name, inputs, outputs, body)) ->
            map body |> Result.map (fun b -> MLIROp.HWOp(HWModule(name, inputs, outputs, b)))
        | MLIROp.SMTOp(SMTSolver body) ->
            map body |> Result.map (fun b -> MLIROp.SMTOp(SMTSolver b))
        // Every operation kind that carries a body is traversed above, so
        // no required assertion can survive unrealized (as a stock
        // cf.assert) inside an untraversed region. Remaining kinds are leaves.
        | _ -> Ok operation
    match mapList transform input.Operations with
    | Error err -> Error err
    | Ok transformed ->
        if definitions.Count = 0 then Ok(input, Set.empty)
        else
            let imports = if runtime = Some WindowsX64Process then WindowsRequirements.declarations else []
            let operations = imports @ List.ofSeq definitions @ transformed
            Ok({ input with Operations = operations }, diagnostics.Values |> Set.ofSeq)

let realize runtime input = realizeCore runtime input |> Result.map fst
let helpers runtime input = realizeCore runtime input |> Result.map snd
