module BackEnd.MCU.Tools

open System
open System.IO
open System.Diagnostics
open System.Security.Cryptography

let sha256 bytes = SHA256.HashData(bytes: byte array) |> Convert.ToHexStringLower
let writeJson path value = File.WriteAllText(path, Core.JsonEncoding.pretty value + "\n")

/// ArgumentList goes directly to the executable. No shell, script interpreter,
/// command substitutions, or per-application build hooks.
let run owner tool (args: string list) log : Result<string, string> =
    printfn "MCU: %s %s" tool (String.concat " " args)
    Composer.Hosting.Tool.runSynchronously owner (Composer.Hosting.ToolRequest.create tool args)
    |> Result.bind (fun result ->
        let output = result.StandardOutput + result.StandardError
        log |> Option.iter (fun path -> File.WriteAllText(path, output))
        if result.ExitCode <> 0 then Error (sprintf "%s failed (%d): %s" tool result.ExitCode output)
        else Ok output)

let private environment name = Environment.GetEnvironmentVariable name |> Option.ofObj |> Option.filter (String.IsNullOrWhiteSpace >> not)

/// The binutils directory is an explicit selection (embedded.tool_directory or
/// COMPOSER_ARM_GNU_BIN) or the one on PATH. No vendor install tree is scanned
/// for whichever version happens to sort last.
let armToolDirectory configured : Result<string, string> =
    let selected = configured |> Option.orElseWith (fun () -> environment "COMPOSER_ARM_GNU_BIN")
    match selected with
    | Some path -> Ok (Path.GetFullPath path)
    | None ->
        match
            (environment "PATH" |> Option.defaultValue "").Split(Path.PathSeparator)
            |> Array.tryFind (fun p -> File.Exists(Path.Combine(p, Composer.Hosting.HostPlatform.executableName "arm-none-eabi-as")))
        with
        | Some path -> Ok path
        | None ->
            Error "backend (MCU Cortex-M) did not receive an ARM GNU binutils selection: declare embedded.tool_directory, set COMPOSER_ARM_GNU_BIN, or put arm-none-eabi-as on PATH"

/// The J-Link library is an explicit selection (embedded.probe_library or
/// COMPOSER_JLINK_LIBRARY). No IDE install tree is scanned for one.
let probeLibrary configured : Result<string, string> =
    match configured |> Option.orElseWith (fun () -> environment "COMPOSER_JLINK_LIBRARY") with
    | Some path -> Ok path
    | None ->
        Error "backend (MCU Cortex-M probe) did not receive a SEGGER J-Link library selection: declare embedded.probe_library or set COMPOSER_JLINK_LIBRARY"
