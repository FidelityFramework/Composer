#load "PlacementChecks.fsx"

open System
open System.IO
open System.Diagnostics
open System.Threading.Tasks
open PlacementChecks
open PhgSaturation

let win = OperatingSystem.IsWindows()
let path name = Path.Combine(work, name)
let write name (text:string) = File.WriteAllText(path name, text)
let start exe args configure =
    let p = ProcessStartInfo(exe, WorkingDirectory = work, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
    for arg in args do p.ArgumentList.Add arg
    configure p
    let child = Process.Start p
    let stdout, stderr = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
    fun () ->
        use child = child
        if not (child.WaitForExit 60000) then
            child.Kill(true)
            failwithf "timed out %A" args
        child.ExitCode, stdout.Result.Trim(), stderr.Result.Trim()
let compile name args = start "clef" (["compile";name+".clef";"--no-cache";"-o";name+".exe"] @ args) ignore
let run exe args = start (path exe) args ignore ()
let concurrent scripts count =
    let build name =
        if scripts then start "clef" ["x"; name+".clefx"] ignore
        else compile name []
    let mutable wrong = 0
    let mutable why = ""
    for _ in 1..count do
        let one, two = build "one", build "two"
        let check name (code, output, err) =
            let result = if scripts || code <> 0 then code, output, err else run (name+".exe") []
            if result <> (0, name, "") then why <- sprintf "%A" result; false else true
        let a, b = check "one" (one ()), check "two" (two ())
        if not (a && b) then wrong <- wrong + 1
    require (wrong = 0) $"wrong {wrong}/{count} {why}"
let foreign name library symbol ret =
    write (name+".clef") $"module Probe\n[<FidelityExtern(\"{library}\", \"{symbol}\", Ret = {ret})>]\nval probe () : int\n[<EntryPoint>]\nlet main (args: string array) : int =\n    Console.writeln (Format.int (probe ()))\n    0\n"
    compile name [] ()
try
    for name in ["one";"two"] do
        write (name+".clef") $"module Probe\n[<EntryPoint>]\nlet main (argv: string array) : int =\n    Console.writeln \"{name}\"\n    0\n"
        write (name+".clefx") $"do Console.writeln \"{name}\"\n"
    test "105 concurrent native 25 pairs" (fun () -> concurrent false 25)
    test "105 concurrent scripts 10 pairs" (fun () -> concurrent true 10)
    if not win then
        test "105 occupied legacy path" (fun () ->
            let legacy = "/tmp/clef_build.mlir"
            let existing = File.Exists legacy || Directory.Exists legacy
            if not existing then Directory.CreateDirectory legacy |> ignore
            try
                let rc, _, err = compile "one" [] ()
                require (rc = 0 && run "one.exe" [] = (0,"one","")) err
            finally
                if not existing then Directory.Delete legacy)
    test "107 foreign platform function is unresolved" (fun () ->
        let library, symbol, ret = if win then "c","fork","Sint32" else "kernel32","GetTickCount64","Uint64"
        let rc, stdout, stderr = foreign "wrong" library symbol ret
        require (rc <> 0 && (stdout+stderr).Contains symbol && not (File.Exists(path "wrong.exe"))) $"wrong link {rc} {stdout} {stderr}")
    for library, name in ["c","__composer_posix_fork";"kernel32","__composer_win_GetTickCount64";"composer_host","ordinary"] do
        test ("107 host import reserved " + name) (fun () ->
            write "private.clef" $"module Probe\n[<FidelityExtern(\"{library}\", \"{name}\", Ret = Sint32)>]\nval privateImport () : int\n"
            let rc, stdout, stderr = invoke work ["compile"; "private.clef"; "--check-only"; "--no-cache"]
            require (rc <> 0 && (stdout+stderr).Contains "CCS8428") (stdout+stderr))
    test "107 literal text is preserved" (fun () ->
        let name = "call i32 @__composer_win_GetTickCount64() @__composer_posix_fork()"
        write "literal.clef" $"module Probe\n[<EntryPoint>]\nlet main (args: string array) : int =\n    Console.writeln \"{name}\"\n    0\n"
        let rc, _, err = compile "literal" [] ()
        require (rc = 0 && run "literal.exe" [] = (0,name,"")) err)
    test "107 native platform function is available" (fun () ->
        let rc, _, stderr = if win then foreign "right" "kernel32" "GetTickCount64" "Uint64" else foreign "right" "c" "getpid" "Sint32"
        require (rc = 0) stderr
        let exit, output, err = run "right.exe" []
        require (exit = 0 && Int64.Parse(output) > 0L) err)
    let shim = if win then "bin/clefx.exe" else "bin/clefx"
    Directory.CreateDirectory(path "bin") |> ignore
    let install () = invoke work ["install-shims";"bin"]
    test "110 failed replacement preserves existing installation" (fun () ->
        Directory.CreateDirectory(path shim) |> ignore
        write (shim+"/sentinel") "owner"
        let rc, _, _ = install ()
        require (rc <> 0 && File.ReadAllText(path (shim+"/sentinel")) = "owner") "failed install changed existing directory"
        Directory.Delete(path shim,true))
    test "110 install and replace atomically" (fun () ->
        if win then write "bin/clefx" "owner"
        write shim "previous"
        for _ in 1..2 do
            let rc, _, err = install ()
            require (rc = 0) err
            require (run shim ["one.clefx"] = (0,"one","")) "shim did not run script"
        if win then require (File.ReadAllText(path "bin/clefx") = "owner") "extensionless file was changed")
    test "111 doctor resolves tools" (fun () ->
        let rc, stdout, stderr = invoke work ["doctor"]
        require (rc = 0 && stdout.Contains "mlir-opt:" && stdout.Contains "cvc5:" && not (stdout.Contains "[MISSING]")) (stdout+stderr))
    if not win then
        test "105 private directory cleaned on return" (fun () ->
            let tmp = path "private tmp"
            Directory.CreateDirectory tmp |> ignore
            let rc, _, err = start "clef" ["x"; "two.clefx"] (fun p -> p.Environment.["TMPDIR"] <- tmp) ()
            require (rc = 0 && Directory.GetFileSystemEntries(tmp).Length = 0) $"temp residue {err}")
        test "111 broken LLVM override fails" (fun () ->
            write "bad.so" "invalid library"
            let rc, stdout, _ = start "clef" ["doctor"] (fun p -> p.Environment.["CLEF_LLVM_SO"] <- path "bad.so") ()
            require (rc <> 0 && stdout.Contains "[MISSING] libLLVM.so" && stdout.Contains "bad.so") stdout)
        test "111 and 115 isolated PATH and late HOME" (fun () ->
            let tool = path ".local/toolchains/cvc5-1.3.0/bin/cvc5"
            Directory.CreateDirectory(Path.GetDirectoryName tool) |> ignore
            File.CreateSymbolicLink(tool, "/bin/true") |> ignore
            for n in [0; 30000; 96000] do
                let rc, stdout, _ = start "clef" ["doctor"] (fun p ->
                    p.Environment.Clear()
                    p.Environment.["PAD"] <- String('x', n)
                    p.Environment.["HOME"] <- work
                    p.Environment.["PATH"] <- "/nonexistent") ()
                require (stdout.Contains "[OK]      cvc5") $"padding {n} {stdout}"
                require (rc <> 0 && stdout.Contains "[MISSING] mlir-opt") $"expected missing tools to fail {stdout}")
finally
    Directory.Delete(work,true)
if failures > 0 then failwithf "%d host checks failed" failures
