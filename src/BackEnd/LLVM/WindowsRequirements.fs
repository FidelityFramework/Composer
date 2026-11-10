module BackEnd.LLVM.WindowsRequirements

open Alex.Dialects.Core.Types

let declarations = [
    MLIROp.RawMLIR "llvm.func @GetStdHandle(i32) -> !llvm.ptr"
    MLIROp.RawMLIR "llvm.func @WriteFile(!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32"
    MLIROp.RawMLIR "llvm.func @ExitProcess(i32)"
]

let helper name dataName (bytes: byte array) =
    let data = bytes |> Array.map (fun value -> sprintf "\\%02X" value) |> String.concat ""
    let globalText = sprintf "llvm.mlir.global private constant @%s(\"%s\") : !llvm.array<%d x i8>" dataName data bytes.Length
    let body = """func.func private @$FUNCTION(%condition: i1) {
  %one = llvm.mlir.constant(1 : i32) : i32
  %written = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
  cf.cond_br %condition, ^satisfied, ^failed
^satisfied:
  func.return
^failed:
  %data = llvm.mlir.addressof @$DATA : !llvm.ptr
  %length = llvm.mlir.constant($LENGTH : i32) : i32
  %stderr = llvm.mlir.constant(-12 : i32) : i32
  %zero = llvm.mlir.constant(0 : i32) : i32
  %null = llvm.mlir.zero : !llvm.ptr
  %handle = llvm.call @GetStdHandle(%stderr) : (i32) -> !llvm.ptr
  cf.br ^write(%data, %length : !llvm.ptr, i32)
^write(%cursor: !llvm.ptr, %remaining: i32):
  llvm.store %zero, %written : i32, !llvm.ptr
  %ok = llvm.call @WriteFile(%handle, %cursor, %remaining, %written, %null) : (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr) -> i32
  %success = llvm.icmp "ne" %ok, %zero : i32
  cf.cond_br %success, ^progress, ^terminate
^progress:
  %count = llvm.load %written : !llvm.ptr -> i32
  %positive = llvm.icmp "ugt" %count, %zero : i32
  %bounded = llvm.icmp "ule" %count, %remaining : i32
  %advance = llvm.and %positive, %bounded : i1
  cf.cond_br %advance, ^advance, ^terminate
^advance:
  %next = llvm.getelementptr %cursor[%count] : (!llvm.ptr, i32) -> !llvm.ptr, i8
  %left = llvm.sub %remaining, %count : i32
  %complete = llvm.icmp "eq" %left, %zero : i32
  cf.cond_br %complete, ^terminate, ^write(%next, %left : !llvm.ptr, i32)
^terminate:
  llvm.call @ExitProcess(%one) : (i32) -> ()
  llvm.unreachable
}"""
    [MLIROp.RawMLIR globalText; MLIROp.RawMLIR(body.Replace("$FUNCTION",name).Replace("$DATA",dataName).Replace("$LENGTH",string bytes.Length))]
