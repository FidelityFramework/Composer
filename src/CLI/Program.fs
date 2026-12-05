/// Composer CLI - Zero-reflection, NativeAOT-ready wrapper around CompilationOrchestrator + BuildDaemon.
module CLI.Program

open System
open System.Diagnostics
open System.IO
open Core.CompilationOrchestrator
open CLI.Commands.VerifyCommand
open CLI.Commands.DoctorCommand

// ═══════════════════════════════════════════════════════════════════════════
// Zero-Reflection CLI Parsers
// ═══════════════════════════════════════════════════════════════════════════

type private ParsedCompile = {
    Project: string option
    Output: string option
    ArtifactsDir: string option
    Target: string option
    KeepIntermediates: bool
    RetainSourceInputs: bool
    PruneIntermediates: bool
    Verbose: bool
    Timing: bool
    EmitMlir: bool
    EmitLlvm: bool
    WarnAsError: bool
    NoColor: bool
    NoDaemon: bool
    Sysroot: string option
    LibraryPaths: string list
    StartFiles: string list
    EndFiles: string list
    DynamicLinker: string option
    LinkerScript: string option
    Deploy: bool
}

let private compileUsage =
    """Usage: composer compile [<project.fidproj>] [options]

Options:
  -o, --output <path>              Output executable path
  --artifacts-dir <path>           Compilation artifact directory (default: project's targets)
  -t, --target <triple>            Target triple (default: host platform)
  -k, --keep-intermediates         Keep intermediate files (.mlir, .ll, .bc)
  --retain-source-inputs           Retain the checked source input receipt
  --prune-intermediates            Keep intermediates with reachable-only dumps
  -v, --verbose                    Enable verbose output
  -T, --timing                     Show timing for each compilation phase
  --emit-mlir                      Emit portable MLIR and stop
  --emit-llvm                      Emit LLVM IR and stop
  --warn-as-error, --warnaserror   Treat warnings as errors
  --no-color                       Disable colored output
  --no-daemon                      Force direct in-process compilation (bypass warm daemon)
  --sysroot <path>                 Target runtime root for direct ELF linking
  --link-library-path <path>       Target library directory (repeatable)
  --link-start-file <path>         Object before program bitcode (repeatable)
  --link-end-file <path>           Object after program libraries (repeatable)
  --dynamic-linker <path>          Runtime loader path recorded in the ELF
  --linker-script <path>           LLD script controlling target section/segment layout
  --deploy                         Build, verify, and deploy an MCU image"""

let private parseCompileArgs (args: string[]) : Result<ParsedCompile, int * string> =
    let mutable project : string option = None
    let mutable output : string option = None
    let mutable artifactsDir : string option = None
    let mutable target : string option = None
    let mutable keepIntermediates = false
    let mutable retainSourceInputs = false
    let mutable pruneIntermediates = false
    let mutable verbose = false
    let mutable timing = false
    let mutable emitMlir = false
    let mutable emitLlvm = false
    let mutable warnAsError = false
    let mutable noColor = false
    let mutable noDaemon = false
    let mutable sysroot : string option = None
    let libPaths = ResizeArray<string>()
    let startFiles = ResizeArray<string>()
    let endFiles = ResizeArray<string>()
    let mutable dynamicLinker : string option = None
    let mutable linkerScript : string option = None
    let mutable deploy = false
    let mutable err : (int * string) option = None
    let mutable i = 0

    let requireVal flag =
        if i + 1 < args.Length then
            let v = args.[i + 1]
            i <- i + 2
            Some v
        else
            err <- Some (1, $"Missing value for {flag}")
            None

    while i < args.Length && err.IsNone do
        let a = args.[i]
        match a with
        | "--help" | "-h" -> err <- Some (0, compileUsage)
        | "-o" | "--output" -> output <- requireVal a
        | "--artifacts-dir" -> artifactsDir <- requireVal a
        | "-t" | "--target" -> target <- requireVal a
        | "-k" | "--keep-intermediates" -> keepIntermediates <- true; i <- i + 1
        | "--retain-source-inputs" -> retainSourceInputs <- true; i <- i + 1
        | "--prune-intermediates" -> pruneIntermediates <- true; i <- i + 1
        | "-v" | "--verbose" -> verbose <- true; i <- i + 1
        | "-T" | "--timing" -> timing <- true; i <- i + 1
        | "--emit-mlir" -> emitMlir <- true; i <- i + 1
        | "--emit-llvm" -> emitLlvm <- true; i <- i + 1
        | "--warn-as-error" | "--warnaserror" -> warnAsError <- true; i <- i + 1
        | "--no-color" -> noColor <- true; i <- i + 1
        | "--no-daemon" -> noDaemon <- true; i <- i + 1
        | "--sysroot" -> sysroot <- requireVal a
        | "--link-library-path" -> requireVal a |> Option.iter libPaths.Add
        | "--link-start-file" -> requireVal a |> Option.iter startFiles.Add
        | "--link-end-file" -> requireVal a |> Option.iter endFiles.Add
        | "--dynamic-linker" -> dynamicLinker <- requireVal a
        | "--linker-script" -> linkerScript <- requireVal a
        | "--deploy" -> deploy <- true; i <- i + 1
        | flag when flag.StartsWith("-", StringComparison.Ordinal) ->
            err <- Some (1, $"Unknown compile option: {flag}")
        | positional ->
            if project.IsSome then
                err <- Some (1, $"Unexpected positional argument: {positional}")
            else
                project <- Some positional
                i <- i + 1

    match err with
    | Some e -> Error e
    | None ->
        Ok {
            Project = project
            Output = output
            ArtifactsDir = artifactsDir
            Target = target
            KeepIntermediates = keepIntermediates
            RetainSourceInputs = retainSourceInputs
            PruneIntermediates = pruneIntermediates
            Verbose = verbose
            Timing = timing
            EmitMlir = emitMlir
            EmitLlvm = emitLlvm
            WarnAsError = warnAsError
            NoColor = noColor
            NoDaemon = noDaemon
            Sysroot = sysroot
            LibraryPaths = Seq.toList libPaths
            StartFiles = Seq.toList startFiles
            EndFiles = Seq.toList endFiles
            DynamicLinker = dynamicLinker
            LinkerScript = linkerScript
            Deploy = deploy
        }

let private resolvePathFrom (cwd: string) (p: string) : string =
    if Path.IsPathRooted(p) then p else Path.GetFullPath(Path.Combine(cwd, p))

let private executeCompileParsed (session: WarmCompilationSession option) (cwd: string) (parsed: ParsedCompile) : int =
    if parsed.NoColor then CLI.Output.disableColor()

    let projectPathRes =
        match parsed.Project with
        | Some p -> Ok (resolvePathFrom cwd p)
        | None ->
            let fidprojs = Directory.GetFiles(cwd, "*.fidproj")
            if fidprojs.Length = 1 then Ok fidprojs.[0]
            elif fidprojs.Length > 1 then
                Error "Multiple .fidproj files found. Please specify which one to compile."
            else
                Error "No .fidproj file found and no project specified.\nUsage: composer compile <project.fidproj>"

    match projectPathRes with
    | Error msg ->
        Console.WriteLine($"Error: {msg}")
        1
    | Ok projectPath ->
        let options : CompilationOptions = {
            ProjectPath = projectPath
            OutputPath = parsed.Output |> Option.map (resolvePathFrom cwd)
            ArtifactsDirectory = parsed.ArtifactsDir |> Option.map (resolvePathFrom cwd)
            TargetTriple = parsed.Target
            NativeLink = {
                Sysroot = parsed.Sysroot |> Option.map (resolvePathFrom cwd)
                LibraryPaths = parsed.LibraryPaths |> List.map (resolvePathFrom cwd)
                StartFiles = parsed.StartFiles |> List.map (resolvePathFrom cwd)
                EndFiles = parsed.EndFiles |> List.map (resolvePathFrom cwd)
                DynamicLinker = parsed.DynamicLinker
                LinkerScript = parsed.LinkerScript |> Option.map (resolvePathFrom cwd)
                Archives = []
            }
            KeepIntermediates = parsed.KeepIntermediates
            PruneIntermediates = parsed.PruneIntermediates
            EmitMLIROnly = parsed.EmitMlir
            EmitLLVMOnly = parsed.EmitLlvm
            Verbose = parsed.Verbose
            ShowTiming = parsed.Timing
            TreatWarningsAsErrors = parsed.WarnAsError
            Deploy = parsed.Deploy
        }

        let debugOutput =
            if Environment.GetEnvironmentVariable("COMPOSER_COMPILER_DEBUG") = "1" then
                Some (fun (line: string) ->
                    try Console.Error.WriteLine(line)
                    with :? IOException -> ())
            else None
        compileProjectWithSession session parsed.RetainSourceInputs debugOutput options

let private executeCompileArgs (session: WarmCompilationSession option) (cwd: string) (compileArgs: string[]) : int =
    match parseCompileArgs compileArgs with
    | Error (code, msg) ->
        Console.WriteLine(msg)
        code
    | Ok parsed ->
        executeCompileParsed session cwd parsed

// ═══════════════════════════════════════════════════════════════════════════
// Device & Daemon Subcommands
// ═══════════════════════════════════════════════════════════════════════════

let private executeDeviceArgs (args: string[]) : int =
    let mutable project : string option = None
    let mutable action = "inspect"
    let mutable seconds = 5
    let mutable err : string option = None
    let mutable i = 0
    while i < args.Length && err.IsNone do
        match args.[i] with
        | "--help" | "-h" -> err <- Some "Usage: composer device <project.fidproj> [--action inspect|watch|capture|reset|restore] [--seconds 1..60]"
        | "--action" when i + 1 < args.Length -> action <- args.[i + 1]; i <- i + 2
        | "--seconds" when i + 1 < args.Length ->
            match Int32.TryParse(args.[i + 1]) with
            | true, v -> seconds <- v; i <- i + 2
            | false, _ -> err <- Some $"Invalid --seconds integer: {args.[i + 1]}"
        | flag when flag.StartsWith("-", StringComparison.Ordinal) ->
            err <- Some $"Unknown device option: {flag}"
        | pos ->
            project <- Some pos; i <- i + 1
    match err, project with
    | Some msg, _ -> Console.WriteLine(msg); 1
    | None, None -> Console.WriteLine("Error: MCU .fidproj path is required"); 1
    | None, Some p -> deviceProject p action seconds

let private executeDaemonArgs (args: string[]) : int =
    let sub = if args.Length > 0 then args.[0].ToLowerInvariant() else "status"
    match sub with
    | "run" ->
        Core.BuildDaemon.runServer (fun session cwd compileArgs -> executeCompileArgs (Some session) cwd compileArgs)
    | "start" ->
        if Core.BuildDaemon.ping () then
            Console.WriteLine("Composer build daemon is already running.")
            0
        else
            let exe = Environment.ProcessPath
            if String.IsNullOrEmpty exe then
                Console.Error.WriteLine("Error: unable to determine current composer executable path")
                1
            else
                let psi = ProcessStartInfo(exe)
                let entryAsm = AppContext.BaseDirectory
                let isDotnetHost = Path.GetFileNameWithoutExtension(exe).Equals("dotnet", StringComparison.OrdinalIgnoreCase)
                if OperatingSystem.IsWindows() then
                    // Detached launch via ShellExecute + Hidden avoids inheriting caller stdout/stderr pipes
                    psi.UseShellExecute <- true
                    psi.WindowStyle <- ProcessWindowStyle.Hidden
                    psi.Arguments <-
                        if isDotnetHost then
                            let dllPath = Path.Combine(entryAsm, "Composer.dll")
                            $"\"{dllPath}\" daemon run"
                        else "daemon run"
                else
                    if isDotnetHost then
                        psi.ArgumentList.Add(Path.Combine(entryAsm, "Composer.dll"))
                    psi.ArgumentList.Add("daemon")
                    psi.ArgumentList.Add("run")
                    psi.UseShellExecute <- false
                    psi.CreateNoWindow <- true
                    psi.RedirectStandardInput <- false
                    psi.RedirectStandardOutput <- false
                    psi.RedirectStandardError <- false
                let proc = Process.Start(psi)
                if isNull proc then
                    Console.Error.WriteLine("Error: failed to launch composer daemon process")
                    1
                else
                    let sw = Stopwatch.StartNew()
                    let mutable ready = false
                    while not ready && sw.ElapsedMilliseconds < 4000L do
                        if Core.BuildDaemon.ping () then ready <- true
                        else System.Threading.Thread.Sleep(25)
                    if ready then
                        Console.WriteLine($"Composer build daemon started (pid {proc.Id}, ready in {sw.ElapsedMilliseconds} ms).")
                        0
                    else
                        Console.Error.WriteLine($"Warning: daemon started (pid {proc.Id}) and is still warming up.")
                        0
    | "stop" ->
        if Core.BuildDaemon.stopDaemon () then
            Console.WriteLine("Composer build daemon stopped.")
            0
        else
            Console.WriteLine("Composer build daemon is not running.")
            0
    | "status" ->
        if Core.BuildDaemon.ping () then
            Console.WriteLine($"Composer build daemon is running (pipe: {Core.BuildDaemon.PipeName}).")
            0
        else
            Console.WriteLine("Composer build daemon is not running.")
            1
    | _ ->
        Console.WriteLine("Usage: composer daemon <start|run|stop|status>")
        1

// ═══════════════════════════════════════════════════════════════════════════
// Multi-Call Shim Installer (`clef` + `clefx` from one binary)
// ═══════════════════════════════════════════════════════════════════════════

module private ShimInterop =
    open System.Runtime.InteropServices

    [<DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)>]
    extern bool CreateHardLinkW(string lpFileName, string lpExistingFileName, IntPtr lpSecurityAttributes)

let private executeInstallShimsArgs (args: string[]) : int =
    let mutable targetDir : string option = None
    let mutable i = 0
    while i < args.Length do
        match args.[i] with
        | "--dir" | "-d" when i + 1 < args.Length ->
            targetDir <- Some args.[i + 1]
            i <- i + 2
        | "--help" | "-h" ->
            Console.WriteLine("Usage: clef install-shims [--dir <bin-directory>]")
            Console.WriteLine("Creates the 'clefx' command right next to 'clef' so both tools ship together.")
            i <- args.Length
            targetDir <- Some "__HELP__"
        | _ -> i <- i + 1
    if targetDir = Some "__HELP__" then 0
    else
        let procPath = Environment.ProcessPath
        if String.IsNullOrEmpty procPath || not (File.Exists procPath) then
            Console.Error.WriteLine("Error: unable to determine current clef executable path.")
            1
        elif Path.GetFileNameWithoutExtension(procPath).Equals("dotnet", StringComparison.OrdinalIgnoreCase) then
            Console.Error.WriteLine("Error: install-shims must be run from the published native 'clef' binary (or use scripts/install-clef.ps1).")
            1
        else
            let ext = if OperatingSystem.IsWindows() then ".exe" else ""
            let dir =
                match targetDir with
                | Some d -> Path.GetFullPath(d)
                | None -> Path.GetDirectoryName(procPath)
            Directory.CreateDirectory(dir) |> ignore
            let clefxPath = Path.Combine(dir, "clefx" + ext)
            try
                if File.Exists(clefxPath) then File.Delete(clefxPath)
                let linked =
                    if OperatingSystem.IsWindows() then
                        ShimInterop.CreateHardLinkW(clefxPath, procPath, IntPtr.Zero)
                    else
                        try
                            File.CreateSymbolicLink(clefxPath, procPath) |> ignore
                            true
                        with _ -> false
                if not linked then
                    File.Copy(procPath, clefxPath, true)
                    Console.WriteLine($"Installed clefx shim (copy): {clefxPath} -> {procPath}")
                else
                    let kind = if OperatingSystem.IsWindows() then "hardlink" else "symlink"
                    Console.WriteLine($"Installed clefx shim ({kind}): {clefxPath} -> {procPath}")
                0
            with ex ->
                Console.Error.WriteLine($"Error installing clefx shim at {clefxPath}: {ex.Message}")
                1

// ═══════════════════════════════════════════════════════════════════════════
// CLI Entry Point (Unified Multi-Call `clef` + `clefx`)
// ═══════════════════════════════════════════════════════════════════════════

let private showVersion() =
    Console.WriteLine("clef 0.1.0 (Composer + CCS + Alex + clefx) — Native Clef Compiler & Interactive Toolchain")
    Console.WriteLine("Copyright (c) 2025-2026 SpeakEZ Technologies, Inc.")
    0

let private showUsage() =
    Console.WriteLine("clef — Clef Native Compiler & Interactive Toolchain (includes clefx)")
    Console.WriteLine()
    Console.WriteLine("Usage:")
    Console.WriteLine("  clef compile [options]        Compile a Clef project (.fidproj) to native code")
    Console.WriteLine("  clef repl [options]           Launch interactive native REPL (alias: clef x, clefx)")
    Console.WriteLine("  clef <script.clefx> [opts]    Run a native .clefx script directly")
    Console.WriteLine("  clef daemon <cmd>             Manage warm resident build daemon (start|run|stop|status)")
    Console.WriteLine("  clef verify [options]         Verify binary meets constraints")
    Console.WriteLine("  clef doctor [options]         Diagnose CPU/JSIR/GPU/FPGA/NPU/MCU toolchain health")
    Console.WriteLine("  clef device [options]         Inspect, watch, back up or restore an MCU")
    Console.WriteLine("  clef install-shims [--dir d]  Link 'clefx' beside 'clef' in one installation")
    Console.WriteLine("  clef --version                Display version information")
    Console.WriteLine()
    Console.WriteLine("Use 'clef <subcommand> --help' for more information about a subcommand.")

let private isInvokedAsClefx () : bool =
    let procPath = Environment.ProcessPath
    if not (String.IsNullOrEmpty procPath) then
        let exeName = Path.GetFileNameWithoutExtension(procPath)
        exeName.Equals("clefx", StringComparison.OrdinalIgnoreCase)
    else false

let run (argv: string[]) : int =
    try
        if isInvokedAsClefx () then
            Clef.Interactive.ReplCli.run argv
        elif argv.Length = 0 then
            showUsage()
            0
        elif argv.[0] = "--version" || argv.[0] = "-V" then
            showVersion()
        elif argv.[0] = "repl" || argv.[0] = "interactive" || argv.[0] = "x" then
            Clef.Interactive.ReplCli.run (Array.skip 1 argv)
        elif argv.[0].EndsWith(".clefx", StringComparison.OrdinalIgnoreCase) then
            Clef.Interactive.ReplCli.run argv
        elif argv.[0] = "install-shims" then
            executeInstallShimsArgs (Array.skip 1 argv)
        elif argv.[0] = "compile" then
            let compileArgs = Array.skip 1 argv
            let bypassDaemon =
                compileArgs |> Array.exists (fun a -> a = "--no-daemon" || a = "--help" || a = "-h")
                || Environment.GetEnvironmentVariable("COMPOSER_NO_DAEMON") = "1"
            let cwd = Directory.GetCurrentDirectory()
            if not bypassDaemon then
                match Core.BuildDaemon.trySendRequest 40 cwd compileArgs with
                | Some (code, stdout, stderr) ->
                    if not (String.IsNullOrEmpty stdout) then Console.Out.Write(stdout)
                    if not (String.IsNullOrEmpty stderr) then Console.Error.Write(stderr)
                    code
                | None ->
                    executeCompileArgs None cwd compileArgs
            else
                executeCompileArgs None cwd compileArgs
        elif argv.[0] = "daemon" then
            executeDaemonArgs (Array.skip 1 argv)
        elif argv.[0] = "device" then
            executeDeviceArgs (Array.skip 1 argv)
        elif argv.[0] = "verify" then
            match parseVerifyArgs (Array.skip 1 argv) with
            | Ok opts -> verify opts
            | Error msg -> Console.WriteLine(msg); 1
        elif argv.[0] = "doctor" then
            match parseDoctorArgs (Array.skip 1 argv) with
            | Ok opts -> doctor opts
            | Error msg -> Console.WriteLine(msg); 1
        elif argv.[0] = "--help" || argv.[0] = "-h" then
            showUsage()
            0
        else
            Console.WriteLine($"Error: Unknown subcommand '{argv.[0]}'")
            Console.WriteLine()
            showUsage()
            1
    with ex ->
        Console.WriteLine($"Error: {ex.Message}")
        if argv |> Array.exists (fun arg -> arg = "-v" || arg = "--verbose") then
            Console.Error.WriteLine(ex.ToString())
        1

[<EntryPoint>]
let main argv = run argv
