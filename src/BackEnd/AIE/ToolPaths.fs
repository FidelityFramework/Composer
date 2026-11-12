module BackEnd.AIE.ToolPaths

open System
open System.IO
open Composer.Hosting

let resolvePeanoBin toolchainRoot explicitRoot =
    let complete directory =
        ["opt"; "llc"] |> List.forall (fun name -> File.Exists(Path.Combine(directory, HostPlatform.executableName name)))
    match explicitRoot with
    | Some root ->
        let directory = Path.Combine(root, "bin")
        if complete directory then Ok directory
        else Error(sprintf "PEANO_INSTALL_DIR=%s must contain bin/opt and bin/llc for this host; no fallback is selected." root)
    | None ->
        let library = Path.Combine(toolchainRoot, "lib")
        let candidates =
            [ yield Path.Combine(toolchainRoot, "Lib", "site-packages", "llvm-aie", "bin")
              if Directory.Exists library then
                  for python in Directory.GetDirectories(library, "python*") do
                      yield Path.Combine(python, "site-packages", "llvm-aie", "bin") ]
            |> List.filter complete
        match candidates with
        | [directory] -> Ok directory
        | [] -> Error "No complete Peano installation found. Set PEANO_INSTALL_DIR to its installation root."
        | _ -> Error "Multiple Peano installations found. Select one with PEANO_INSTALL_DIR."

let augmentPath toolchainBin peanoBin (existing: string) =
    String.Join(string Path.PathSeparator, [toolchainBin; peanoBin; existing])
