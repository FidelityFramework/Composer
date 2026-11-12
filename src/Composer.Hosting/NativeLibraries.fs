namespace Composer.Hosting

open System
open System.Reflection
open System.Runtime.InteropServices

/// Resolves the host LLVM C API; the inspected module still declares its own target.
module NativeLibraries =
    [<Literal>]
    let Llvm = "Composer.LLVM"

    let llvmCandidates explicitPath =
        match explicitPath with
        | Some path -> [path]
        | None when OperatingSystem.IsWindows() ->
            (HostPlatform.toolchainRoots () |> List.map (fun root -> System.IO.Path.Combine(root, "llvm-23.1.3", "bin", "LLVM-C.dll")))
            @ ["LLVM-C.dll"; "LLVM.dll"]
        | None -> ["libLLVM.so"]

    let private installed = System.Collections.Generic.HashSet<Assembly>()

    let registerLlvm (assembly: Assembly) =
        lock installed (fun () ->
            if not (installed.Contains assembly) then
                NativeLibrary.SetDllImportResolver(assembly, DllImportResolver(fun name owner search ->
                    if name <> Llvm then 0n
                    else
                        let selected = Environment.GetEnvironmentVariable "COMPOSER_LLVM_LIBRARY" |> Option.ofObj |> Option.filter (String.IsNullOrWhiteSpace >> not)
                        let candidates = llvmCandidates selected
                        candidates
                        |> List.tryPick (fun candidate ->
                            let mutable handle = 0n
                            if NativeLibrary.TryLoad(candidate, owner, search, &handle) then Some handle else None)
                        |> Option.defaultWith (fun () ->
                            raise (DllNotFoundException(sprintf "Cannot load host LLVM C API (%s). Set COMPOSER_LLVM_LIBRARY to a compatible library's absolute path." (String.concat ", " candidates))))))
                installed.Add assembly |> ignore)
