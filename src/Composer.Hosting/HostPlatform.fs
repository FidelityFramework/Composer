namespace Composer.Hosting

open System
open System.IO

/// Host paths never select a Clef target or its runtime/ABI.
module HostPlatform =
    let hasCanonicalExecutableSpelling (path: string) =
        not (OperatingSystem.IsWindows()) ||
            (path = path.Trim() && not (path.Contains '"') && not (path.EndsWith(".", StringComparison.Ordinal)))

    let executableName (name: string) =
        if OperatingSystem.IsWindows() && not (name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase)) then name + ".exe"
        else name

    let toolName (path: string) =
        let name = Path.GetFileName path
        if OperatingSystem.IsWindows() then
            let name = if name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) then name.Substring(0, name.Length - 4) else name
            name.ToLowerInvariant()
        else name

    let samePath left right =
        String.Equals(Path.GetFullPath left, Path.GetFullPath right,
                      if OperatingSystem.IsWindows() then StringComparison.OrdinalIgnoreCase else StringComparison.Ordinal)

    let pathDirectories (value: string) =
        if String.IsNullOrEmpty value then []
        else value.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries) |> Array.toList

    let tryFindInDirectories directories name =
        directories
        |> List.map (fun directory -> Path.Combine(directory, executableName name))
        |> List.tryFind File.Exists

    let toolchainRoots () =
        if OperatingSystem.IsWindows() then
            [Path.Combine(Environment.GetFolderPath Environment.SpecialFolder.LocalApplicationData, "Composer", "toolchains")]
        else
            let home = Environment.GetFolderPath Environment.SpecialFolder.UserProfile
            [ yield Path.Combine(home, ".local", "toolchains")
              if OperatingSystem.IsLinux() then
                  for node in ["one"; "two"; "three"] do
                      yield Path.Combine("/mnt/apps", "gpu-" + node, "toolchains") ]

    let toolchainCandidates overrideDirectory directory name =
        let name = executableName name
        match overrideDirectory with
        | Some root -> [Path.Combine(root, name)]
        | None ->
            let installed = toolchainRoots () |> List.map (fun root -> Path.Combine(root, directory, "bin", name))
            installed @ (pathDirectories (Environment.GetEnvironmentVariable "PATH") |> List.map (fun root -> Path.Combine(root, name)))
