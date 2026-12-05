module CLI.Commands.DoctorCommand

open System
open System.Runtime.InteropServices
open CLI.Diagnostics.Types
open CLI.Diagnostics

/// Parsed arguments for the doctor command (zero reflection, NativeAOT-ready).
type DoctorOptions = {
    Verbose: bool
    Quick: bool
    FixHints: bool
    HostOnly: bool
}

let parseDoctorArgs (args: string[]) : Result<DoctorOptions, string> =
    let mutable verbose = false
    let mutable quick = false
    let mutable fixHints = false
    let mutable hostOnly = false
    let mutable err : string option = None
    for a in args do
        if err.IsNone then
            match a with
            | "--help" | "-h" ->
                err <- Some "Usage: composer doctor [--verbose] [--quick] [--fix-hints] [--host-only]"
            | "--verbose" | "-v" -> verbose <- true
            | "--quick" -> quick <- true
            | "--fix-hints" -> fixHints <- true
            | "--host-only" -> hostOnly <- true
            | other -> err <- Some (sprintf "Unknown doctor option: %s" other)
    match err with
    | Some msg -> Error msg
    | None -> Ok { Verbose = verbose; Quick = quick; FixHints = fixHints; HostOnly = hostOnly }

/// Runs the doctor command to diagnose toolchain issues
let private doctorNative (args: DoctorOptions) =
    let verbose = args.Verbose
    let quick = args.Quick
    let showHints = args.FixHints || not quick

    printfn "Clef Toolchain Doctor - Checking System Health"
    printfn "=============================================="
    printfn ""

    printfn "System Information:"
    printfn "  OS: %s" RuntimeInformation.OSDescription
    printfn "  Architecture: %s" (RuntimeInformation.OSArchitecture.ToString())
    printfn "  .NET Runtime: %s" RuntimeInformation.FrameworkDescription

    if RuntimeInformation.IsOSPlatform(OSPlatform.Windows) then
        match Environment.GetEnvironmentVariable("MSYSTEM") with
        | null | "" ->
            printfn "  Environment: Windows (native)"
        | msysEnv ->
            printfn "  Environment: MSYS2 %s" msysEnv
            let msysRoot = Environment.GetEnvironmentVariable("MSYSTEM_PREFIX")
            if not (String.IsNullOrEmpty(msysRoot)) then
                printfn "  MSYS2 Root: %s" msysRoot

    printfn ""
    printfn "%s" (Clef.Interactive.HardwareBridge.formatHardwareBridgeReport ())
    printfn ""

    match ToolchainVerification.verifyToolchain verbose with
    | Success () ->
        printfn ""
        printfn "Backend executables found. Target admission, pinned-tool verification and runtime inputs are checked separately."

        if verbose then
            printfn ""
            printfn "You can compile or run Clef interactively with:"
            printfn "  clef compile Project.fidproj"
            printfn "  clefx                          (or: clef repl)"

        0

    | Failure errors ->
        printfn ""
        printfn "✗ Some issues were found that may prevent compilation."

        if showHints then
            printfn ""
            printfn "Suggested fixes:"
            errors |> List.iter (fun error ->
                match error with
                | ConversionError(phase, _, _, message) ->
                    printfn "  - %s: %s" phase message
                | SyntaxError(_, message, context) ->
                    printfn "  - %s: %s" (String.concat " > " context) message
                | TypeCheckError(construct, message, _) ->
                    printfn "  - %s: %s" construct message
                | InternalError(phase, message, details) ->
                    printfn "  - %s: %s" phase message
                    match details with
                    | Some d -> printfn "    %s" d
                    | None -> ()
                | ParseError(_, message) ->
                    printfn "  - Parse: %s" message
                | DependencyResolutionError(symbol, message) ->
                    printfn "  - Dependency '%s': %s" symbol message)

        1

let doctor (args: DoctorOptions) =
    if args.HostOnly then
        printfn "Composer managed host is running."
        printfn "OS: %s" RuntimeInformation.OSDescription
        printfn "Runtime: %s" RuntimeInformation.FrameworkDescription
        printfn "Run dotnet fsi tools/Dev.fsx -- test in the source checkout for process and library checks."
        printfn "Native backend tools and target executable/runtime support are not checked by --host-only."
        0
    else doctorNative args

/// Provides a quick check that can be called from other commands
let quickCheck() : bool =
    match ToolchainVerification.quickVerifyToolchain() with
    | true -> true
    | false ->
        printfn ""
        printfn "Toolchain issues detected. Run 'composer doctor' for details."
        false
