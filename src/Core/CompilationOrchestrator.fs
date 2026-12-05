/// CompilationOrchestrator — Clean-slate PHG pipeline orchestration.
///
/// Pipeline (strictly honoring Forgejo wiki layer boundaries):
///   1. Capture exact project inputs (`Core.ProjectInputs.capture`)
///   2. FrontEnd check & saturation (`ClefArena` + `Fidelity.PHG` + `ClefCompilerService`)
///   3. Source diagnostic admission gate (`CLI.Output`)
///   4. Side 1 source proof dispatch (`Core.ProofDispatch.verifySourceWithOwner` -> `cvc5`, settling verdicts above the boundary)
///   5. Single-pass passive flattening (`Core.Witnessing.witnessWithTiming` -> `Fidelity.PHG.Mlir` portable MLIR + `FPHGIDX4`)
///   6. Side 2 two-sided correspondence check (*"Check first, then transform"*, zero `llvm.*`)
///   7. Selected backend target realization (`Core.PlatformPipeline.resolveBackEnd` -> LLVM / MCU / CIRCT / AIE / GPU)
module Core.CompilationOrchestrator

open System
open System.IO
open ClefCompilerService.ProjectService
open Core.Types.Dialects
open Core.Types.Pipeline
open Core.Timing
open Core.Observation

/// Compilation options supplied by CLI or host sessions.
type CompilationOptions = {
    ProjectPath: string
    OutputPath: string option
    ArtifactsDirectory: string option
    TargetTriple: string option
    NativeLink: NativeLinkOptions
    KeepIntermediates: bool
    PruneIntermediates: bool
    EmitMLIROnly: bool
    EmitLLVMOnly: bool
    Verbose: bool
    ShowTiming: bool
    TreatWarningsAsErrors: bool
    Deploy: bool
}

let private resolveArtifactsRoot (options: CompilationOptions) (projectDir: string) =
    options.ArtifactsDirectory
    |> Option.defaultValue (Path.Combine(projectDir, "targets"))

let private requireCleanDiagnostics (warnaserror: bool) (project: ProjectCheckResult) : Result<ProjectCheckResult, string> =
    let projectDir = Some project.Manifest.ProjectDirectory
    let errors, warnings, infos = CLI.Output.emitAllDiagnostics warnaserror projectDir project.Check
    if errors > 0 || warnings > 0 || infos > 0 then
        CLI.Output.emitSummary errors warnings infos
    if errors > 0 then
        Error $"Compilation refused: {errors} front-end error(s)"
    else
        Ok project

let private buildBackEndContext
    (tools: Composer.Hosting.ToolOwner)
    (observer: SolverSpawnObserver)
    (timing: TimingSession)
    (options: CompilationOptions)
    (project: ProjectCheckResult)
    (archives: NativeArchiveInput list)
    (intermediatesDir: string option)
    (outputPath: string)
    (externLibraries: Set<string>)
    : Result<BackEndContext, string> =
    let targetPlatform = FrontEnd.ProjectLoader.targetPlatformOf project.Manifest.Target
    let deploymentMode = FrontEnd.ProjectLoader.deploymentModeOf project.Manifest.OutputKind
    let triple =
        options.TargetTriple
        |> Option.orElse project.Manifest.TargetTriple
    let runtimeModel =
        project.Manifest.RuntimeModel
        |> Option.bind RuntimeModel.tryParse
    let embeddedRes =
        if targetPlatform = TargetPlatform.MCU && deploymentMode = DeploymentMode.Embedded && not options.EmitLLVMOnly && not (BackEnd.MCU.XtensaTarget.isXtensa triple) then
            BackEnd.MCU.Target.resolve project.Manifest.ProjectPath project.Platform |> Result.map Some
        else Ok None
    let xtensaRes =
        if targetPlatform = TargetPlatform.MCU && deploymentMode = DeploymentMode.Embedded && not options.EmitLLVMOnly && BackEnd.MCU.XtensaTarget.isXtensa triple then
            BackEnd.MCU.XtensaTarget.resolve project.Manifest.ProjectPath project.Platform |> Result.map Some
        else Ok None
    embeddedRes
    |> Result.bind (fun embedded ->
        xtensaRes
        |> Result.map (fun xtensa ->
            { NativeTools = tools
              SolverObserver = observer
              Timing = timing
              OutputPath = outputPath
              IntermediatesDir = intermediatesDir
              TargetTripleOverride = triple
              TargetPointerBits = Some project.Platform.PointerBits
              TargetCpu = None
              PlatformOS = project.Manifest.PlatformOS
              RuntimeModel = runtimeModel
              DeploymentMode = deploymentMode
              EmitIntermediateOnly = options.EmitLLVMOnly
              ExternLibraries = externLibraries
              NativeLink =
                  { options.NativeLink with
                      Archives = archives
                      LinkerScript = options.NativeLink.LinkerScript |> Option.orElse project.Manifest.LinkerScript }
              EmbeddedTarget = embedded
              XtensaTarget = xtensa
              Deploy = options.Deploy }))

/// Reusable warm-session pools (owned by a resident daemon or repeated in-process compiles).
[<Sealed>]
type WarmCompilationSession() =
    let compilerWs = ClefCompilerService.NativeTypeChecker.CompilerWorkspace(4096)
    let mlirWs = Fidelity.PHG.Mlir.PhgMlirEmitter.MlirEmitterWorkspace(4096, 65536)
    member _.CompilerWorkspace = compilerWs
    member _.MlirWorkspace = mlirWs

let compileProjectWithSession (session: WarmCompilationSession option) (retainSourceInputs: bool) (debugOutput: (string -> unit) option) (options: CompilationOptions) : int =
    if options.Deploy && (options.EmitMLIROnly || options.EmitLLVMOnly) then
        Console.Error.WriteLine("Error: --deploy cannot be combined with --emit-mlir or --emit-llvm")
        1
    else
        let timing = Core.Timing.TimingSession(options.ShowTiming, (fun s -> Console.WriteLine(s)), debugOutput, None)
        let observer = SolverSpawnObserver(None, Seq.empty)
        timing.Trace(DebugPhase.Compilation, DebugStatus.Started)

        let runResult =
            Composer.Hosting.ManagedTools.withOwner (fun tools ->
                timePhase timing "FrontEnd.Capture" "Capturing project inputs" (fun () ->
                    Core.ProjectInputs.capture options.ProjectPath)
                |> Result.bind (fun snapshot ->
                    let project =
                        timePhase timing "FrontEnd.Check" "Parsing, checking, and saturating PHG" (fun () ->
                            let resolved = Core.ProjectInputs.resolved snapshot
                            match session with
                            | Some s -> FrontEnd.ProjectLoader.checkResolvedPooled s.CompilerWorkspace resolved
                            | None -> FrontEnd.ProjectLoader.checkResolved resolved)
                    Core.ProjectInputs.validateChecked snapshot project
                    |> Result.bind (fun () -> requireCleanDiagnostics options.TreatWarningsAsErrors project)
                    |> Result.bind (fun project ->
                        let artifactsRoot = resolveArtifactsRoot options project.Manifest.ProjectDirectory
                        Directory.CreateDirectory artifactsRoot |> ignore
                        let needsIntermediates =
                            options.KeepIntermediates || options.PruneIntermediates || options.EmitMLIROnly || options.EmitLLVMOnly
                        let intermediatesDir =
                            if needsIntermediates then
                                let d = Path.Combine(artifactsRoot, "intermediates")
                                Directory.CreateDirectory d |> ignore
                                Some d
                            else None

                        if retainSourceInputs then
                            Core.ProjectInputs.writeReceipt (Path.Combine(artifactsRoot, "source-inputs.json")) snapshot

                        // Write optional PHG device-access evidence when intermediates are requested
                        match intermediatesDir with
                        | Some idir ->
                            Core.DeviceAccessEvidence.write (Path.Combine(idir, "05_device_access.json")) project.Check.Revision
                            let fphgBytes = ClefCompilerService.ProjectService.encodeRevisionBinary project.Check.Revision
                            File.WriteAllBytes(Path.Combine(idir, "05_revision.fphg"), fphgBytes)
                        | None -> ()

                        // Side 1: Source proof discharge above the witness boundary
                        let proofResult =
                            timePhase timing "Core.ProofDispatch" "Discharging PHG proof obligations (cvc5)" (fun () ->
                                Core.ProofDispatch.verifySourceWithOwner tools observer intermediatesDir project.Check.Revision)

                        proofResult
                        |> Result.bind (fun sourceProof ->
                            if intermediatesDir.IsSome then
                                Core.ProofReuse.saveReceipt artifactsRoot sourceProof |> ignore

                            // Single-pass passive flattening -> portable MLIR + Side 2 correspondence check
                            let mlirWs = session |> Option.map _.MlirWorkspace
                            match Core.Witnessing.witnessWithWorkspace mlirWs (Some timing) project.Check project.Platform project.Manifest.Name intermediatesDir (Some sourceProof) with
                            | Error refusal ->
                                Core.IntermediateSinks.awaitAll refusal.Layers |> ignore
                                Error refusal.Reason
                            | Ok outcome ->
                                Core.IntermediateSinks.awaitAll outcome.Layers |> ignore
                                if options.EmitMLIROnly then
                                    let mlirOut =
                                        options.OutputPath
                                        |> Option.defaultValue (Path.Combine(artifactsRoot, project.Manifest.OutputName + ".mlir"))
                                    Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath mlirOut)) |> ignore
                                    File.WriteAllBytes(mlirOut, outcome.Input.PortableMlir)
                                    if options.Verbose then
                                        Console.WriteLine($"Wrote portable MLIR ({outcome.Input.PortableMlir.Length} bytes) to {mlirOut}")
                                    Ok (IntermediateOnly "Portable MLIR")
                                else
                                    let targetPlatform = FrontEnd.ProjectLoader.targetPlatformOf project.Manifest.Target
                                    let outputPath =
                                        options.OutputPath
                                        |> Option.defaultValue (Path.Combine(artifactsRoot, project.Manifest.OutputName))
                                    let externLibs =
                                        Set.union outcome.Links (Set.ofList project.LinkedLibraries)
                                    let archives = Core.ProjectInputs.archives snapshot
                                    buildBackEndContext tools observer timing options project archives intermediatesDir outputPath externLibs
                                    |> Result.bind (fun ctx ->
                                        let backend = Core.PlatformPipeline.resolveBackEnd targetPlatform
                                        if options.Verbose then
                                            Console.WriteLine($"Compiling '{project.Manifest.Name}' via {backend.Name} backend -> {ctx.OutputPath}")
                                        timing.Observe(DebugPhase.BackendCompilation, fun () ->
                                            backend.Compile outcome.Input ctx))))))

        match runResult with
        | Ok artifact ->
            timing.Trace(DebugPhase.Compilation, DebugStatus.Accepted)
            if options.ShowTiming then Core.Timing.printSummary timing
            if options.Verbose then
                match artifact with
                | NativeBinary p -> Console.WriteLine($"Built native binary: {p}")
                | Verilog p -> Console.WriteLine($"Built Verilog: {p}")
                | Xclbin (x, i) -> Console.WriteLine($"Built AIE xclbin: {x} ({i})")
                | GpuCodeObject p -> Console.WriteLine($"Built GPU code object: {p}")
                | JavaScriptModule p -> Console.WriteLine($"Built JSIR module: {p}")
                | IntermediateOnly fmt -> Console.WriteLine($"Completed intermediate emission: {fmt}")
            0
        | Error reason ->
            timing.Trace(DebugPhase.Compilation, DebugStatus.Refused)
            Console.Error.WriteLine($"Error: {reason}")
            1

let compileProjectWithReceipt (retainSourceInputs: bool) (debugOutput: (string -> unit) option) (options: CompilationOptions) : int =
    compileProjectWithSession None retainSourceInputs debugOutput options

let compileProject (options: CompilationOptions) : int =
    compileProjectWithReceipt false None options

/// Device inspection / recovery command for Cortex-M MCU projects.
let deviceProject (projectPath: string) (action: string) (seconds: int) : int =
    match FrontEnd.ProjectLoader.load projectPath with
    | Error err ->
        eprintfn "Error: %s" err
        1
    | Ok project ->
        let targetPlatform = FrontEnd.ProjectLoader.targetPlatformOf project.Manifest.Target
        if targetPlatform <> TargetPlatform.MCU then
            eprintfn "Device commands require an MCU project; '%s' targets %A" project.Manifest.Name targetPlatform
            1
        else
            match BackEnd.MCU.Target.resolve project.Manifest.ProjectPath project.Platform with
            | Error err ->
                eprintfn "Error: %s" err
                1
            | Ok target ->
                let output = Path.Combine(project.Manifest.ProjectDirectory, "targets", project.Manifest.OutputName + ".elf")
                match BackEnd.MCU.Probe.device (action.Trim().ToLowerInvariant()) seconds target output with
                | Ok () -> 0
                | Error err -> eprintfn "Error: %s" err; 1
