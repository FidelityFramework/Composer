namespace Composer.Hosting

open System
open System.IO

module ProofTools =
    let resolveIn overridePath directories (executable: string) =
        let exact =
            if Path.IsPathRooted executable || executable.Contains(Path.DirectorySeparatorChar) || executable.Contains(Path.AltDirectorySeparatorChar) then Some executable
            elif HostPlatform.toolName executable = "rocq" then overridePath
            else None
        let candidate =
            match exact with
            | Some path -> if File.Exists path then Some(Path.GetFullPath path) else None
            | None -> HostPlatform.tryFindInDirectories directories executable |> Option.map Path.GetFullPath
        match candidate with
        | Some path -> Ok path
        | None -> Error ("Required proof tool is unavailable: " + (exact |> Option.defaultValue executable))

    let environment (executable: string) =
        let bin = Path.GetDirectoryName(Path.GetFullPath executable)
        let library = Path.GetFullPath(Path.Combine(bin, "..", "lib"))
        let config = Path.Combine(library, "findlib.conf")
        if OperatingSystem.IsWindows() && HostPlatform.toolName executable = "rocq" && File.Exists config then
            Map.ofList [
                "PATH", bin + string Path.PathSeparator + Environment.GetEnvironmentVariable("PATH")
                "OCAMLFIND_CONF", config
                "OCAMLPATH", library
            ]
        else Map.empty

    let resolve executable =
        let configured = Environment.GetEnvironmentVariable "COMPOSER_ROCQ" |> Option.ofObj
        let installed =
            if HostPlatform.toolName executable = "rocq" then
                HostPlatform.toolchainRoots () |> List.map (fun root -> Path.Combine(root, "rocq-9.1.0", "bin"))
            else []
        resolveIn configured (installed @ HostPlatform.pathDirectories (Environment.GetEnvironmentVariable "PATH")) executable
