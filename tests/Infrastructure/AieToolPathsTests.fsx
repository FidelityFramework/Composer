#load "../../src/Composer.Hosting/HostPlatform.fs"
#load "../../src/BackEnd/AIE/ToolPaths.fs"
open System
open System.IO
open BackEnd.AIE.ToolPaths

let root = Path.Combine(Path.GetTempPath(), "aie tools " + Guid.NewGuid().ToString("N"))
let install directory =
    Directory.CreateDirectory directory |> ignore
    for name in ["opt"; "llc"] do
        File.WriteAllText(Path.Combine(directory, Composer.Hosting.HostPlatform.executableName name), "fixture")
let check expected actual = if expected <> actual then failwithf "Expected %A, got %A" expected actual
try
    let windows = Path.Combine(root, "Lib", "site-packages", "llvm-aie", "bin")
    install windows
    check (Ok windows) (resolvePeanoBin root None)
    let unix = Path.Combine(root, "lib", "python3.14", "site-packages", "llvm-aie", "bin")
    install unix
    if resolvePeanoBin root None |> Result.isOk then failwith "Ambiguous installations were accepted"
    let explicitRoot = Path.Combine(root, "selected peano")
    install (Path.Combine(explicitRoot, "bin"))
    check (Ok(Path.Combine(explicitRoot, "bin"))) (resolvePeanoBin root (Some explicitRoot))
    if resolvePeanoBin root (Some(Path.Combine(root, "missing"))) |> Result.isOk then failwith "Missing explicit selection fell back"
    check (String.Join(string Path.PathSeparator, ["first"; "second"; "existing"])) (augmentPath "first" "second" "existing")
    printfn "AIE host installation checks passed."
finally
    if Directory.Exists root then Directory.Delete(root, true)
