/// Linux AMD64 and Win32 AMD64 realization of the source-published bounded Sys.write boundary.
/// The backend preserves the portable call and realizes its exact declaration;
/// it neither inspects source expressions nor supplies missing source premises.
module BackEnd.LLVM.IntrinsicWriteRealization

open System
open Fidelity.PSG
open Alex.Dialects.Core.Types
open Alex.Dialects.Core.Serialize
open Core.Types.Pipeline

let private declarations (input: BackEndInput) =
    input.Operations |> List.choose (function
        | MLIROp.FuncOp(IntrinsicWriteDecl declaration) -> Some declaration
        | _ -> None)

let private win32Declarations = [
    MLIROp.RawMLIR "llvm.func @GetStdHandle(i32) -> !llvm.ptr"
    MLIROp.RawMLIR "llvm.func @WriteFile(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32"
]

let windowsHelpers (context: BackEndContext) (input: BackEndInput) : Set<string> =
    if (TargetProfiles.windowsAmd64Console context).IsSome then
        declarations input |> List.map _.Symbol |> Set.ofList
    else Set.empty

/// The source endpoint grants the operation; this profile checks its Linux
/// AMD64 or Win32 AMD64 realization. Neither libc nor a startup choice grants that capability.
let validate (input: BackEndInput) (context: BackEndContext) =
    let linux = context.TargetTripleOverride |> Option.bind (TargetProfiles.linuxAmd64Syscalls context)
    let windows = TargetProfiles.windowsAmd64Console context
    declarations input |> List.tryPick (fun declaration ->
        if linux.IsNone && windows.IsNone then
            Some $"Intrinsic '{declaration.Symbol}' has no admitted Linux AMD64 Sys.write or Win32 AMD64 WriteFile realization for the selected target"
        elif input.PointerBits <> Ok 64 then
            Some $"Intrinsic '{declaration.Symbol}' witnessed pointer dimension disagrees with the selected 64-bit Sys.write ABI"
        elif declaration.Fd <> BoundaryScalar.Integer(64, true)
             || declaration.Count <> BoundaryScalar.Integer(64, false)
             || declaration.Result <> BoundaryScalar.Integer(64, true) then
            Some $"Intrinsic '{declaration.Symbol}' requires unsupported scalar carriers; Sys.write realizes declared signed/unsigned/signed 64-bit fd/count/result"
        elif declaration.ByteRepresentation.Bits <> 8 || declaration.ByteRepresentation.Family <> "uint" then
            Some $"Intrinsic '{declaration.Symbol}' requires an explicitly declared unsigned octet buffer representation"
        elif linux.IsSome then
            if declaration.Target <> IntrinsicWriteEndpoint.SyscallNumber 1I then
                Some $"Intrinsic '{declaration.Symbol}' source endpoint does not declare Linux AMD64 write syscall 1"
            else None
        else
            let hasValidatedLoading =
                match input.Catalog with
                | None -> true
                | Some catalog ->
                    let revision = Alex.Correspondence.graph catalog.Scope
                    revision.Emission.Boundary.Loading
                    |> Option.exists (fun loading ->
                        loading.Contract.Os = "windows"
                        && loading.Contract.Runtime = "win32"
                        && loading.Contract.Library = "kernel32")
            if declaration.Target <> IntrinsicWriteEndpoint.HostApiSymbol "WriteFile" then
                Some $"Intrinsic '{declaration.Symbol}' source endpoint does not declare Win32 WriteFile host API"
            elif not (context.ExternLibraries.Contains "kernel32") then
                Some $"Intrinsic '{declaration.Symbol}' Win32 WriteFile realization requires explicit kernel32 link authority"
            elif not hasValidatedLoading then
                Some $"Intrinsic '{declaration.Symbol}' Win32 WriteFile realization requires the validated source kernel32 process-loading contract"
            else None)
    |> function Some message -> Error message | None -> Ok ()

/// One kernel write, with the caller's count and returned signed byte count or
/// negative errno. No retries, added newline, string scan or libc import belongs
/// to this operation. The descriptor's logical offset survives the boundary.
let private linuxHelper (declaration: IntrinsicWriteImport) =
    let body = """func.func private @$SYMBOL(%fd: i64, %buffer: memref<?xi8>, %count: i64) -> i64 {
  %base, %offset, %size, %stride = memref.extract_strided_metadata %buffer : memref<?xi8> -> memref<i8>, index, index, index
  %base_address = memref.extract_aligned_pointer_as_index %base : memref<i8> -> index
  %address = arith.addi %base_address, %offset : index
  %address_bits = arith.index_castui %address : index to i64
  %pointer = llvm.inttoptr %address_bits : i64 to !llvm.ptr
  %number = llvm.mlir.constant($NUMBER : i64) : i64
  %written = llvm.inline_asm has_side_effects "syscall", "={rax},0,{rdi},{rsi},{rdx},~{rcx},~{r11},~{memory},~{flags}" %number, %fd, %pointer, %count : (i64, i64, !llvm.ptr, i64) -> i64
  func.return %written : i64
}"""
    match declaration.Target with
    | IntrinsicWriteEndpoint.SyscallNumber number ->
        body.Replace("$SYMBOL", symbolName declaration.Symbol).Replace("$NUMBER", string number)
        |> MLIROp.RawMLIR
        |> Ok
    | IntrinsicWriteEndpoint.HostApiSymbol symbol ->
        Error $"LLVM Sys.write realization failed: Unexpected host API symbol '{symbol}' in Linux syscall helper"

/// Bounded Win32 WriteFile realization over GetStdHandle(-11/-12). Preserves the
/// descriptor's logical byte offset and returns the actual written byte count or -1.
let private windowsHelper (declaration: IntrinsicWriteImport) =
    let body = """func.func private @$SYMBOL(%fd: i64, %buffer: memref<?xi8>, %count: i64) -> i64 {
  %one32 = llvm.mlir.constant(1 : i32) : i32
  %written = llvm.alloca %one32 x i32 : (i32) -> !llvm.ptr
  %base, %offset, %size, %stride = memref.extract_strided_metadata %buffer : memref<?xi8> -> memref<i8>, index, index, index
  %base_address = memref.extract_aligned_pointer_as_index %base : memref<i8> -> index
  %address = arith.addi %base_address, %offset : index
  %address_bits = arith.index_castui %address : index to i64
  %pointer = llvm.inttoptr %address_bits : i64 to !llvm.ptr
  %stdout_fd = llvm.mlir.constant(1 : i64) : i64
  %stderr_fd = llvm.mlir.constant(2 : i64) : i64
  %is_stdout = llvm.icmp "eq" %fd, %stdout_fd : i64
  %is_stderr = llvm.icmp "eq" %fd, %stderr_fd : i64
  %valid_fd = llvm.or %is_stdout, %is_stderr : i1
  cf.cond_br %valid_fd, ^check_count, ^fail
^check_count:
  %max_count = llvm.mlir.constant(2147483647 : i64) : i64
  %fits = llvm.icmp "ule" %count, %max_count : i64
  cf.cond_br %fits, ^resolve_handle, ^fail
^resolve_handle:
  %stdout_id = llvm.mlir.constant(-11 : i32) : i32
  %stderr_id = llvm.mlir.constant(-12 : i32) : i32
  %std_id = arith.select %is_stdout, %stdout_id, %stderr_id : i32
  %handle = llvm.call @GetStdHandle(%std_id) : (i32) -> !llvm.ptr
  %handle_bits = llvm.ptrtoint %handle : !llvm.ptr to i64
  %zero64 = llvm.mlir.constant(0 : i64) : i64
  %minus_one64 = llvm.mlir.constant(-1 : i64) : i64
  %not_null = llvm.icmp "ne" %handle_bits, %zero64 : i64
  %not_invalid = llvm.icmp "ne" %handle_bits, %minus_one64 : i64
  %valid_handle = llvm.and %not_null, %not_invalid : i1
  cf.cond_br %valid_handle, ^do_write, ^fail
^do_write:
  %zero32 = llvm.mlir.constant(0 : i32) : i32
  %null = llvm.mlir.zero : !llvm.ptr
  %count32 = llvm.trunc %count : i64 to i32
  llvm.store %zero32, %written : i32, !llvm.ptr
  %ok = llvm.call @WriteFile(%handle, %pointer, %count32, %written, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
  %success = llvm.icmp "ne" %ok, %zero32 : i32
  cf.cond_br %success, ^done, ^fail
^done:
  %actual32 = llvm.load %written : !llvm.ptr -> i32
  %bounded = llvm.icmp "ule" %actual32, %count32 : i32
  cf.cond_br %bounded, ^return_actual, ^fail
^return_actual:
  %actual64 = llvm.zext %actual32 : i32 to i64
  func.return %actual64 : i64
^fail:
  %err = llvm.mlir.constant(-1 : i64) : i64
  func.return %err : i64
}"""
    body.Replace("$SYMBOL", symbolName declaration.Symbol)
    |> MLIROp.RawMLIR
    |> Ok

let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs

let realize (context: BackEndContext) (input: BackEndInput) : Result<BackEndInput, string> =
    validate input context |> Result.bind (fun () ->
        if List.isEmpty (declarations input) then Ok input
        else
            let isWindows = (TargetProfiles.windowsAmd64Console context).IsSome
            let render = if isWindows then windowsHelper else linuxHelper
            input.Operations
            |> mapList (function
                | MLIROp.FuncOp(IntrinsicWriteDecl declaration) -> render declaration
                | operation -> Ok operation)
            |> Result.map (fun transformed ->
                let imports =
                    if isWindows then
                        win32Declarations |> List.filter (fun decl -> not (List.contains decl transformed))
                    else []
                { input with Operations = imports @ transformed }))
