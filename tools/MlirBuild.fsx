open System
open System.Diagnostics
open System.IO
open System.IO.Compression
open System.Net.Http
open System.Security.Cryptography

let version = "22.1.8"
let sourceSha256 = "922f1817a0df7b1489272d18134ee0087a8b068828f87ac63b9861b1a9965888"
let hash path =
    use stream = File.OpenRead path
    SHA256.HashData stream |> Convert.ToHexString |> _.ToLowerInvariant()

let run (environment: (string * string) list) executable arguments capture =
    let start = ProcessStartInfo(executable, UseShellExecute = false, RedirectStandardOutput = capture)
    for argument in arguments do start.ArgumentList.Add argument
    for key, value in environment do start.Environment[key] <- value
    use child = Process.Start start
    let output = if capture then child.StandardOutput.ReadToEnd() else ""
    child.WaitForExit()
    if child.ExitCode <> 0 then failwithf "%s failed with exit %d" executable child.ExitCode
    output.Trim()

try
    match fsi.CommandLineArgs |> Array.skip 1 |> Array.toList with
    | [] | ["--help"] -> printfn "Usage: dotnet fsi tools/MlirBuild.fsx -- <build-directory>"
    | [directory] when not (directory.StartsWith("-", StringComparison.Ordinal)) ->
        if not (OperatingSystem.IsWindows()) || Runtime.InteropServices.RuntimeInformation.OSArchitecture <> Runtime.InteropServices.Architecture.X64 then
            failwith "This source recipe requires Windows x64 and Visual Studio C++ Build Tools."
        let root = Path.GetFullPath directory
        Directory.CreateDirectory root |> ignore
        let archive = Path.Combine(root, "llvm-project-" + version + ".src.tar.xz")
        if not (File.Exists archive) then
            use client = new HttpClient(Timeout = TimeSpan.FromMinutes 20.)
            use response = client.GetAsync("https://github.com/llvm/llvm-project/releases/download/llvmorg-" + version + "/llvm-project-" + version + ".src.tar.xz", HttpCompletionOption.ResponseHeadersRead).GetAwaiter().GetResult()
            response.EnsureSuccessStatusCode() |> ignore
            use target = File.Create(archive + ".partial")
            response.Content.CopyToAsync(target).GetAwaiter().GetResult()
            target.Dispose()
            File.Move(archive + ".partial", archive)
        if hash archive <> sourceSha256 then failwith "LLVM source archive checksum mismatch; no extraction or compilation attempted."
        let sourceName = "llvm-project-" + version + ".src"
        let source = Path.Combine(root, sourceName)
        if not (Directory.Exists source) then
            run [] "tar.exe" (["-xf"; archive; "-C"; root] @ (["llvm"; "mlir"; "cmake"; "third-party"] |> List.map (fun part -> sourceName + "/" + part))) false |> ignore
        let vswhere = Path.Combine(Environment.GetFolderPath Environment.SpecialFolder.ProgramFilesX86, "Microsoft Visual Studio", "Installer", "vswhere.exe")
        let visualStudio = run [] vswhere ["-latest"; "-products"; "*"; "-requires"; "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"; "-property"; "installationPath"] true
        if String.IsNullOrWhiteSpace visualStudio || visualStudio.IndexOfAny([|'"'; '\r'; '\n'; '%'|]) >= 0 then failwith "No usable Visual Studio C++ installation found."
        let devcmd = Path.Combine(visualStudio, "Common7", "Tools", "VsDevCmd.bat")
        let start = ProcessStartInfo("cmd.exe", UseShellExecute = false, RedirectStandardOutput = true)
        start.Arguments <- "/d /s /c \"\"" + devcmd + "\" -arch=x64 -host_arch=x64 >nul && set\""
        start.Environment["PATH"] <- Environment.SystemDirectory + ";" + Environment.GetFolderPath Environment.SpecialFolder.Windows
        use setup = Process.Start start
        let text = setup.StandardOutput.ReadToEnd()
        setup.WaitForExit()
        if setup.ExitCode <> 0 then failwithf "Visual Studio environment setup failed: %d" setup.ExitCode
        let environment =
            text.Split([|'\r'; '\n'|], StringSplitOptions.RemoveEmptyEntries)
            |> Array.choose (fun line -> let split = line.IndexOf '=' in if split > 0 then Some(line.Substring(0, split), line.Substring(split + 1)) else None)
            |> Array.toList
        let cmakeRoot = Path.Combine(visualStudio, "Common7", "IDE", "CommonExtensions", "Microsoft", "CMake")
        let cmake = Path.Combine(cmakeRoot, "CMake", "bin", "cmake.exe")
        let ninja = Path.Combine(cmakeRoot, "Ninja", "ninja.exe")
        let build = Path.Combine(root, "build")
        let options = ["-G"; "Ninja"; "-DCMAKE_MAKE_PROGRAM=" + ninja; "-DCMAKE_BUILD_TYPE=Release"; "-DLLVM_ENABLE_PROJECTS=mlir"; "-DLLVM_TARGETS_TO_BUILD=X86"; "-DLLVM_ENABLE_ASSERTIONS=OFF"; "-DLLVM_INCLUDE_TESTS=OFF"; "-DMLIR_INCLUDE_TESTS=OFF"; "-DLLVM_ENABLE_DIA_SDK=OFF"; "-DLLVM_ENABLE_ZLIB=OFF"; "-DLLVM_ENABLE_ZSTD=OFF"; "-DLLVM_ENABLE_LIBXML2=OFF"; "-DLLVM_ENABLE_TERMINFO=OFF"; "-DLLVM_PARALLEL_LINK_JOBS=2"]
        run environment cmake (["-S"; Path.Combine(source, "llvm"); "-B"; build] @ options) false |> ignore
        run environment cmake ["--build"; build; "--target"; "mlir-translate"; "mlir-opt"; "-j"; string (min 12 Environment.ProcessorCount)] false |> ignore
        let package = Path.Combine(root, "mlir-" + version + "-windows-x64.zip")
        let staging = package + "." + Guid.NewGuid().ToString("N") + ".partial"
        try
            use zip = ZipFile.Open(staging, ZipArchiveMode.Create)
            for name in ["mlir-opt"; "mlir-translate"] do
                let binary = Path.Combine(build, "bin", name + ".exe")
                run environment binary ["--version"] false |> ignore
                zip.CreateEntryFromFile(binary, "bin/" + name + ".exe", CompressionLevel.Optimal) |> ignore
                printfn "%s sha256: %s" name (hash binary)
            zip.CreateEntryFromFile(Path.Combine(source, "llvm", "LICENSE.TXT"), "LICENSE.TXT") |> ignore
            zip.Dispose()
            File.Move(staging, package, true)
        finally
            if File.Exists staging then File.Delete staging
        printfn "Package: %s\nsha256: %s\nBuild outputs require separate manifest review; this command does not admit or install them." package (hash package)
    | _ -> failwith "Expected one build directory; use --help for usage."
with error ->
    eprintfn "%s" error.Message
    exit 1
