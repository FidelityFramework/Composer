namespace Composer.Hosting

open System
open System.IO

/// Host paths never select a Clef target or its runtime/ABI.
module HostPlatform =
    let executableName (name: string) = name

    let toolName (path: string) = Path.GetFileName path

    let samePath left right =
        String.Equals(Path.GetFullPath left, Path.GetFullPath right, StringComparison.Ordinal)

    let pathDirectories (value: string) =
        if String.IsNullOrEmpty value then []
        else value.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries) |> Array.toList

    let tryFindInDirectories directories name =
        directories
        |> List.map (fun directory -> Path.Combine(directory, executableName name))
        |> List.tryFind File.Exists

    let toolchainRoots () =
        let home = Environment.GetFolderPath Environment.SpecialFolder.UserProfile
        Path.Combine(home, ".local", "toolchains") ::
            (["one"; "two"; "three"] |> List.map (fun node -> Path.Combine("/mnt/apps", "gpu-" + node, "toolchains")))

    let toolchainCandidates overrideDirectory directory name =
        let name = executableName name
        match overrideDirectory with
        | Some root -> [Path.Combine(root, name)]
        | None ->
            let installed = toolchainRoots () |> List.map (fun root -> Path.Combine(root, directory, "bin", name))
            installed @ (pathDirectories (Environment.GetEnvironmentVariable "PATH") |> List.map (fun root -> Path.Combine(root, name)))
