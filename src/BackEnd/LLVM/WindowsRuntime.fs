module BackEnd.LLVM.WindowsRuntime

/// Explicit no-CRT AMD64 runtime. The caller supplies i32 main() in a separate
/// module. stdout accepts a borrowed buffer and a DWORD count; false includes
/// partial writes. It neither retries nor closes the process-owned handle.
let llvm = """
target triple = "x86_64-pc-windows-msvc"
declare i32 @main()
declare dllimport void @ExitProcess(i32) noreturn
declare dllimport ptr @GetStdHandle(i32)
declare dllimport i32 @WriteFile(ptr, ptr, i32, ptr, ptr)

define void @composer_entry() noreturn {
  %status = call i32 @main()
  call void @ExitProcess(i32 %status)
  unreachable
}

define i1 @composer_windows_stdout(ptr %buffer, i32 %length) {
  %written = alloca i32, align 4
  store i32 0, ptr %written, align 4
  %handle = call ptr @GetStdHandle(i32 -11)
  %missing = icmp eq ptr %handle, null
  %invalid = icmp eq ptr %handle, inttoptr (i64 -1 to ptr)
  %bad = or i1 %missing, %invalid
  br i1 %bad, label %failure, label %write
write:
  %result = call i32 @WriteFile(ptr %handle, ptr %buffer, i32 %length, ptr %written, ptr null)
  %success = icmp ne i32 %result, 0
  %count = load i32, ptr %written, align 4
  %complete = icmp eq i32 %count, %length
  %ok = and i1 %success, %complete
  ret i1 %ok
failure:
  ret i1 false
}
"""
