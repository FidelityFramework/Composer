module Tests.Process

open System
open System.Diagnostics
open System.IO

type Outcome = { ExitCode: int; Output: string }

let private exeName (name: string) =
    if OperatingSystem.IsWindows() && not (name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase)) then name + ".exe"
    else name

let defaultCompiler (root: string) : string =
    let rid = if OperatingSystem.IsWindows() then "win-x64" else "linux-x64"
    let candidates =
        [ Path.Combine(root, "src/bin/Debug/net10.0", exeName "Composer")
          Path.Combine(root, "src/bin/Release/net10.0", exeName "Composer")
          Path.Combine(root, "src/bin/Release/net10.0", rid, exeName "Composer")
          Path.Combine(root, "src/Clef.Cli/bin/Release/net10.0", rid, exeName "clef") ]
    candidates
    |> List.tryFind File.Exists
    |> Option.defaultValue candidates.Head

let resolveExecutable (executable: string) : string =
    if String.IsNullOrWhiteSpace executable then executable
    elif executable.Contains '/' || executable.Contains '\\' then
        if OperatingSystem.IsWindows()
           && not (File.Exists executable)
           && not (executable.EndsWith(".exe", StringComparison.OrdinalIgnoreCase))
           && File.Exists (executable + ".exe") then
            executable + ".exe"
        else executable
    else
        let fileName = exeName executable
        let overrideCandidate =
            Environment.GetEnvironmentVariable "COMPOSER_NATIVE_TOOLCHAIN_DIR"
            |> Option.ofObj
            |> Option.filter (String.IsNullOrWhiteSpace >> not)
            |> Option.map (fun dir -> Path.Combine(dir, fileName))
            |> Option.filter File.Exists
        match overrideCandidate with
        | Some found -> found
        | None ->
            let roots =
                if OperatingSystem.IsWindows() then
                    let localAppData = Environment.GetFolderPath Environment.SpecialFolder.LocalApplicationData
                    [ Path.Combine(localAppData, "Composer", "toolchains")
                      Path.Combine(localAppData, "Clef", "toolchains") ]
                else
                    let home = Environment.GetFolderPath Environment.SpecialFolder.UserProfile
                    [ Path.Combine(home, ".local", "toolchains") ]
            let discovered =
                roots
                |> List.filter Directory.Exists
                |> List.collect (fun root -> Directory.GetDirectories root |> Array.sortDescending |> Array.toList)
                |> List.map (fun dir -> Path.Combine(dir, "bin", fileName))
                |> List.tryFind File.Exists
            discovered |> Option.defaultValue executable

/// Regression-test processes use direct argument arrays, never shell evaluation.
let run executable (arguments: string list) timeoutMs log =
    let resolved = resolveExecutable executable
    let info = ProcessStartInfo(resolved, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true)
    for argument in arguments do info.ArgumentList.Add argument
    use child = new Process(StartInfo = info)
    if not (child.Start()) then failwith ("Cannot start " + resolved)
    let stdout, stderr = child.StandardOutput.ReadToEndAsync(), child.StandardError.ReadToEndAsync()
    let timedOut = not (child.WaitForExit(timeoutMs: int))
    if timedOut then child.Kill(true); child.WaitForExit()
    let output = stdout.GetAwaiter().GetResult() + stderr.GetAwaiter().GetResult()
    log |> Option.iter (fun path -> File.WriteAllText(path, output))
    if timedOut then failwithf "%s timed out after %d ms; log: %A" resolved timeoutMs log
    { ExitCode = child.ExitCode; Output = output }

let requireSuccess executable args timeoutMs log =
    let result = run executable args timeoutMs log
    if result.ExitCode <> 0 then failwithf "%s failed (%d): %s" executable result.ExitCode result.Output
    result.Output
