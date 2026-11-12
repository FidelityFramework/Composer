open System
open System.IO
open System.Diagnostics
open System.Security.Cryptography

let run program args =
    let start = ProcessStartInfo(program, UseShellExecute = false, CreateNoWindow = true)
    for arg in args do start.ArgumentList.Add arg
    use child = Process.Start start
    child.WaitForExit()
    if child.ExitCode <> 0 then failwithf "%s failed (%d)" program child.ExitCode

try
    match fsi.CommandLineArgs |> Array.skip 1 |> Array.toList with
    | [archive; directory] ->
        if not (OperatingSystem.IsLinux()) || Runtime.InteropServices.RuntimeInformation.OSArchitecture <> Runtime.InteropServices.Architecture.X64 then
            failwith "Build this LLVM C API on Linux x64."
        let archive, directory = Path.GetFullPath archive, Path.GetFullPath directory
        use stream = File.OpenRead archive
        let digest = Convert.ToHexString(SHA256.HashData stream).ToLowerInvariant()
        if digest <> "c44186a7762ed28954be72e5ff6df9808e0779d4f1bf014ecc4e7e211d31ee34" then
            failwith "Expected the official llvm-project-23.1.3.src.tar.xz source archive."
        Directory.CreateDirectory directory |> ignore
        let source = Path.Combine(directory, "llvm-project-23.1.3.src")
        let build = Path.Combine(directory, "build")
        if not (Directory.Exists source) then run "tar" ["-xf"; archive; "-C"; directory]
        run "cmake" [
            "-S"; Path.Combine(source, "llvm"); "-B"; build; "-G"; "Ninja"
            "-DCMAKE_BUILD_TYPE=Release"; "-DLLVM_BUILD_LLVM_DYLIB=ON"
            "-DLLVM_TARGETS_TO_BUILD=X86"; "-DLLVM_INCLUDE_TESTS=OFF"
            "-DLLVM_INCLUDE_BENCHMARKS=OFF"; "-DLLVM_ENABLE_ASSERTIONS=OFF"
            "-DLLVM_ENABLE_ZLIB=OFF"; "-DLLVM_ENABLE_ZSTD=OFF"; "-DLLVM_ENABLE_LIBXML2=OFF"
        ]
        run "cmake" ["--build"; build; "--target"; "LLVM"; "--parallel"; "8"]
        let library = Path.Combine(build, "lib", "libLLVM.so")
        if not (File.Exists library) then failwith "LLVM shared library was not produced."
        printfn "Set COMPOSER_LLVM_LIBRARY=%s when running Composer or llvm-tests." library
    | [] | ["--help"] -> printfn "Usage: dotnet fsi tools/LlvmLibraryBuild.fsx -- <llvm-project-23.1.3.src.tar.xz> <build-directory>"
    | _ -> failwith "Expected a source archive and build directory."
with error ->
    eprintfn "%s" error.Message
    exit 1
