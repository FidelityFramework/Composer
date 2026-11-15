namespace Composer.Hosting

open System
open System.Reflection
open System.Runtime.InteropServices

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
    let mutable private loaded : (string * nativeint) option = None

    let loadedLlvm () =
        lock installed (fun () -> loaded)

    let tryLoadLlvm (owner: Assembly) (search: Nullable<DllImportSearchPath>) : Result<nativeint, string> =
        let selected = Environment.GetEnvironmentVariable "COMPOSER_LLVM_LIBRARY" |> Option.ofObj |> Option.filter (String.IsNullOrWhiteSpace >> not)
        let candidates = llvmCandidates selected
        match
            candidates
            |> List.tryPick (fun candidate ->
                let mutable handle = 0n
                if NativeLibrary.TryLoad(candidate, owner, search, &handle) then Some(candidate, handle) else None)
        with
        | Some (candidate, handle) ->
            lock installed (fun () -> loaded <- Some(candidate, handle))
            Ok handle
        | None ->
            lock installed (fun () -> loaded <- None)
            Error (sprintf "Cannot load host LLVM C API (%s). Set COMPOSER_LLVM_LIBRARY to a compatible library's absolute path." (String.concat ", " candidates))

    /// Registers the assembly's LLVM C API resolver and verifies that a configured
    /// or default host library can be loaded, returning a structured refusal before
    /// any P/Invoke against the synthetic "Composer.LLVM" import name executes.
    let registerLlvm (assembly: Assembly) : Result<unit, string> =
        lock installed (fun () ->
            if not (installed.Contains assembly) then
                NativeLibrary.SetDllImportResolver(assembly, DllImportResolver(fun name owner search ->
                    if name <> Llvm then 0n
                    else
                        match tryLoadLlvm owner search with
                        | Ok handle -> handle
                        | Error message ->
                            Console.Error.WriteLine message
                            0n))
                installed.Add assembly |> ignore)
        tryLoadLlvm assembly (Nullable()) |> Result.map ignore
