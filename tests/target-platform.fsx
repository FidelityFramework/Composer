#load "PlacementChecks.fsx"

open System
open System.IO
open System.Text
open System.Text.RegularExpressions
open PhgSaturation
open PlacementChecks

let write name (s: string) = File.WriteAllText(Path.Combine(work, name), s)
let windows = OperatingSystem.IsWindows()
let hosted = "[<EntryPoint>]\nlet main (argv: string array) : int = pick 1"
let mcu = "[<EntryPoint>]\nlet main () : int = pick 1"
let source entry =
    let probe = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../clef/tests/loop_placement/PlatformGuards.clef"))
    write "Probe.clef" (probe + "\n" + entry + "\n")
let project target platform =
    source (if target = "mcu" then mcu else hosted)
    write "Probe.fidproj" $"[package]\nname = \"Probe\"\nversion = \"1.0.0\"\n[compilation]\ntarget = \"{target}\"\n[platform]\n{platform}\n[build]\nsources = [\"Probe.clef\"]\n"
let compileProject args = invoke work (["compile"; "Probe.fidproj"; "--no-cache"] @ args)
let accept args =
    let rc, stdout, stderr = compileProject args
    require (rc = 0) (stdout + stderr)
let reject name target settings args site value =
    test name (fun () ->
        project target settings
        let rc, stdout, stderr = compileProject args
        let msg = stdout + stderr
        require (rc = 1 && Regex.Matches(msg, @"error\[").Count = 1 && msg.Contains(string site) && msg.Contains(string value) && not (msg.Contains "LLVM ERROR")) $"exit {rc} {msg}")
let width name target platform args bits =
    test name (fun () ->
        project target platform
        accept (["--emit-ir"; "-o"; "result.mlir"] @ args)
        let ir = File.ReadAllText(Path.Combine(work, "result.mlir"))
        require (ir.Contains $"constant {bits} :") $"missing target width {bits}")
let obj name platform args core =
    test name (fun () ->
        project "mcu" platform
        accept (["-o"; name + ".o"] @ args)
        let bytes = File.ReadAllBytes(Path.Combine(work, name + ".o"))
        require (bytes.[4] = 1uy && BitConverter.ToUInt16(bytes,18) = 40us && (Encoding.ASCII.GetString bytes).Contains(string core)) $"wrong ELF machine or CPU for {core}")
try
    let check = ["--check-only"]
    let missing = ["-o"; "missing.o"]
    let bad key value = $"{key} = \"{value}\""
    let cpu = bad "cpu"
    let m7 = "arch = \"arm_cortex_m7\"\ncpu = \"cortex-m7\"\nword_size = 32"
    let m33 = "arch = \"arm_cortex_m33\"\ncpu = \"cortex-m33\""
    obj "M7" m7 [] "cortex-m7"
    obj "M33" m33 [] "cortex-m33"
    obj "M7-option" "" ["--mcpu"; "cortex-m7"] "cortex-m7"
    reject "100 missing core" "mcu" "" missing "Probe.fidproj" "cpu"
    reject "100 invalid core" "mcu" (cpu "cortex-m99") check "Probe.fidproj(7," "cortex-m99"
    reject "100 conflicting core" "mcu" (m33.Replace("cortex-m33", "cortex-m7")) check "Probe.fidproj(7," "arm_cortex_m33"
    reject "101 triple" "aarch64-unknown-linux-gnu" "" check "Probe.fidproj(5," "aarch64-unknown-linux-gnu"
    reject "101 arch" "cpu" (bad "arch" "aarch64") check "Probe.fidproj(7," "aarch64"
    reject "103 cpu" "executable" (cpu "x86-64-v9") check "Probe.fidproj(7," "x86-64-v9"
    for value in ["native"; "x86-64-v9"; "cortex-m33"] do
        reject ("103 option " + value) "cpu" "" ("--mcpu" :: value :: check) "--mcpu" value
    reject "103 option conflict" "cpu" (cpu "x86-64") ("--mcpu=x86-64-v2" :: check) "--override" "x86-64-v2"
    test "103 explicit override" (fun () ->
        project "cpu" (cpu "x86-64")
        let rc, _, msg = compileProject ["--mcpu=x86-64-v2"; "--override"; "--check-only"]
        require (rc = 0 && msg.Contains "--override" && msg.Contains "x86-64-v2") msg)
    let foreignOs, foreignRuntime = if windows then "linux","libc" else "windows","win32"
    for key, value in ["os",foreignOs; "runtime_model",foreignRuntime; "description","No.Such.Package.platform"] do
        reject ("106 " + key) "cpu" (bad key value) check "Probe.fidproj(7," value
    for target, bits in ["cpu",32; "mcu",64; "cpu",0] do
        reject $"114 {target} {bits}" target $"word_size = {bits}" check "Probe.fidproj(7," "CLEF1003"
    width "114 hosted" "cpu" "arch = \"x86_64\"\nword_size = 64" [] 64
    width "114 MCU" "mcu" m33 [] 32
    width "114 MCU with word size" "mcu" m7 [] 32
    test "114 standalone" (fun () ->
        source mcu
        build ["--target"; "mcu"; "--emit-ir"] "standalone.mlir" |> ignore
        require ((File.ReadAllText(Path.Combine(work, "standalone.mlir"))).Contains "constant 32 :") "wrong width")
    test "104 library CPU does not select the program CPU" (fun () ->
        write "Lib.clef" "module Lib\nlet seven () : int = 7\n"
        write "Lib.fidproj" "[package]\nname = \"Lib\"\nversion = \"1.0.0\"\n[compilation]\ntarget = \"library\"\n[platform]\ncpu = \"unsupported-library-cpu\"\n[build]\nsources = [\"Lib.clef\"]\n"
        project "cpu" "[dependencies]\nLib = {path = \"./Lib.fidproj\"}"
        accept check
        write "Lib.fidproj" ((File.ReadAllText(Path.Combine(work, "Lib.fidproj"))).Replace("unsupported-library-cpu", "x86-64"))
        write "Probe.clef" """module Probe
open Lib
[<EntryPoint>]
let main (argv: string array) : int =
    let a : int array = Array.zeroCreate 64
    a.[3] <- 1000000
    if a.[3] = 1000000 then 0 else seven ()
"""
        let binary name args =
            accept (["-o"; name] @ args)
            File.ReadAllBytes(Path.Combine(work, name))
        let defaultCpu = binary "dep.exe" []
        let v3 = binary "v3.exe" ["--mcpu"; "x86-64-v3"]
        let v1 = binary "v1.exe" ["--mcpu"; "x86-64"]
        require (defaultCpu = v3 && v3 <> v1) "dependent CPU changed target or controls did not distinguish CPUs")
    let platformFile relative =
        File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../../Fidelity.Platform", relative))
    let llvm = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../src/BackEnd/LLVM/LlvmLowering.clef"))
    let fieldValue key text =
        let m = Regex.Match(text, key + "\\s*=\\s*\"([^\"]+)\"")
        require m.Success $"missing platform field {key}"
        m.Groups.[1].Value
    let profile name =
        let manifest = platformFile (name + "/Fidelity.Platform.fidproj")
        let section = manifest.Split("[platform]").[1]
        ["description"; "arch"; "os"; "runtime_model"] |> List.map (fun key -> bad key (fieldValue key section)) |> String.concat "\n"
    for name, model in ["EK_RA6M5_HelloBlinky","M33"; "STM32H747I_DISCO_HelloDISCO","M7"; "STM32H747I_DISCO_HelloDISCO_Display","M7"; "STM32H747I_DISCO_HelloDISCO_Interactive","M7"; "STM32H747I_DISCO_HelloH7","M7"; "MeadowF7","M7"] do
        let dir = if name = "MeadowF7" then "Hardware/Products/WildernessLabs/" else "Profiles/"
        let core = platformFile $"Hardware/Silicon/CPU/Arm/Cortex{model}/Description.clef"
        let arch = fieldValue "architecture" core
        let env = platformFile $"Environments/Freestanding/{arch}/Description.clef"
        let cpuName, triple = fieldValue "cpuModel" core, fieldValue "Triple" env
        require (llvm.Contains($"cpu = \"{cpuName}\" then \"{triple}\"") && core.Contains("wordSizeBits = 32")) $"incompatible lowering for {name}"
        obj name (profile (dir + name)) [] cpuName
    let hostProfile = if windows then "Windows_x86_64_Console" else "Linux_x86_64_Default"
    test "106 native environment matches platform" (fun () ->
        let env = platformFile (if windows then "Environments/Windows/x86_64/Description.clef" else "Environments/Linux/x86_64/Environment.clef")
        let triple, entry = fieldValue "Triple" env, fieldValue "Entry" env
        require (llvm.Contains triple && env.Contains "WordSizeBits = 64") "native triple or word size disagrees"
        if windows then
            let linker = File.ReadAllText(Path.Combine(__SOURCE_DIRECTORY__, "../src/BackEnd/LLVM/DirectLinker.clef"))
            require (llvm.Contains($"define void @{entry}(") && linker.Contains($"/entry:{entry}")) "Windows entry disagrees"
        project "cpu" (profile ("Profiles/" + hostProfile))
        accept ["-o";"native.exe"]
        let bytes = File.ReadAllBytes(Path.Combine(work,"native.exe"))
        let machine = if windows then BitConverter.ToUInt16(bytes, BitConverter.ToInt32(bytes,60)+4) else BitConverter.ToUInt16(bytes,18)
        require (machine = (if windows then 0x8664us else 62us)) "wrong native image machine")
finally
    Directory.Delete(work,true)
if failures <> 0 then failwithf "%d platform failures" failures
