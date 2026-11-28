/// CompilationOrchestrator - Top-level compiler pipeline coordination
///
/// Orchestrates the full compilation pipeline:
/// FrontEnd (CCS) → MiddleEnd (Alex) → BackEnd (resolved from target platform)
///
/// The orchestrator is backend-agnostic. It resolves the backend once at
/// pipeline assembly time and delegates to it. No dispatch, no branching
/// on target type.
module Core.CompilationOrchestrator

open System
open System.Diagnostics
open System.IO
open System.Reflection
open System.Threading
open Clef.Compiler.Project

open Core.Observation
open Core.Timing
open Core.CompilerConfig
open Core.Types.Pipeline
open Clef.Compiler.NativeTypedTree.Infrastructure.PhaseConfig

// ═══════════════════════════════════════════════════════════════════════════
// Types
// ═══════════════════════════════════════════════════════════════════════════

type CompilationOptions = {
    ProjectPath: string
    OutputPath: string option
    /// Optional per-invocation output/work directory; does not change source or runtime resolution.
    ArtifactsDirectory: string option
    TargetTriple: string option
    NativeLink: Core.Types.Pipeline.NativeLinkOptions
    KeepIntermediates: bool
    /// Select a diagnostic graph view; never change the graph supplied to Alex.
    PruneIntermediates: bool
    EmitMLIROnly: bool
    EmitLLVMOnly: bool
    Verbose: bool
    ShowTiming: bool
    TreatWarningsAsErrors: bool
    Deploy: bool
}

type CompilationContext = {
    ProjectName: string
    BuildDir: string
    IntermediatesDir: string option
    OutputPath: string
    TargetPlatform: Core.Types.Dialects.TargetPlatform
    DeploymentMode: Core.Types.Dialects.DeploymentMode
}

/// Diagnostic occurrence structure authored by CCS for one explicit project
/// demand. It contains neither the retained semantic graph nor proof/artifact
/// authority. The receiver owns encoding and persistence after handoff.
type BuildCapture = {
    Demand: string
    SourceVersion: string
    Delivery: Fidelity.PSG.OccurrenceDelivery
    ContextHeaders: Fidelity.PSG.SourceContextHeader list
    ContextRoots: Fidelity.PSG.NodeId list
}

// ═══════════════════════════════════════════════════════════════════════════
// Phase 1: FrontEnd - Compile Clef → PSG
// ═══════════════════════════════════════════════════════════════════════════

let private recordCheckPhase (timing: TimingSession) event =
    let phase = function
        | Clef.Compiler.NativeService.CheckPhase.ProgramStorage -> DebugPhase.ProgramStorage
        | Clef.Compiler.NativeService.CheckPhase.MemoryAndBoundarySettlement -> DebugPhase.MemoryAndBoundarySettlement
        | Clef.Compiler.NativeService.CheckPhase.FinalGraphReadiness -> DebugPhase.FinalGraphReadiness
        | Clef.Compiler.NativeService.CheckPhase.ObligationPublication -> DebugPhase.ObligationPublication
        | Clef.Compiler.NativeService.CheckPhase.CheckedWitnessPreparation -> DebugPhase.CheckedWitnessPreparation
    match event with
    | Clef.Compiler.NativeService.CheckPhaseEvent.PhaseStarted name ->
        timing.Trace(phase name, DebugStatus.Started)
    | Clef.Compiler.NativeService.CheckPhaseEvent.PhaseCompleted (name, outcome) ->
        let status =
            match outcome with
            | Clef.Compiler.NativeService.CheckPhaseOutcome.Completed -> DebugStatus.Completed
            | Clef.Compiler.NativeService.CheckPhaseOutcome.Accepted -> DebugStatus.Accepted
            | Clef.Compiler.NativeService.CheckPhaseOutcome.Refused -> DebugStatus.Refused
        timing.Trace(phase name, status)

/// The Zone B adapter that turns the Zone A driver's closed observations into
/// host budget events. The core never sees the capture or any sink.
let private driverObservationPort (capture: ObservationCapture option) : Clef.Compiler.ObservationPort.ObservationPort =
    { Emit = fun observation ->
        match capture with
        | None -> ()
        | Some recorder ->
            match observation with
            | Clef.Compiler.ObservationPort.CompilerObservation.Phase name ->
                recorder.Record (ObservationEvent.PhaseEvent name)
            | Clef.Compiler.ObservationPort.CompilerObservation.Pass name ->
                recorder.Record (ObservationEvent.PassEvent name)
            | Clef.Compiler.ObservationPort.CompilerObservation.ProjectionComputed (owner, _rows) ->
                let mapped =
                    match owner with
                    | Clef.Compiler.ObservationPort.ProjectionOwner.PlatformReading -> ProjectionOwner.PlatformReading
                    | Clef.Compiler.ObservationPort.ProjectionOwner.PlatformDescriptors -> ProjectionOwner.PlatformDescriptors
                    | Clef.Compiler.ObservationPort.ProjectionOwner.Numeric -> ProjectionOwner.Numeric
                    | Clef.Compiler.ObservationPort.ProjectionOwner.Memory -> ProjectionOwner.Memory
                    | Clef.Compiler.ObservationPort.ProjectionOwner.Spatial -> ProjectionOwner.Spatial
                    | Clef.Compiler.ObservationPort.ProjectionOwner.Boundary -> ProjectionOwner.Boundary
                    | Clef.Compiler.ObservationPort.ProjectionOwner.WitnessSegmentation -> ProjectionOwner.WitnessSegmentation
                recorder.Record (ObservationEvent.ProjectionComputedEvent mapped)
            | Clef.Compiler.ObservationPort.CompilerObservation.RootCensus (hardware, kernels) ->
                recorder.Record (ObservationEvent.RootCensusEvent (hardware, kernels))
                recorder.Record (ObservationEvent.BoundaryCounterEvent { Name = "hardwareModules"; Value = int64 hardware })
                recorder.Record (ObservationEvent.BoundaryCounterEvent { Name = "kernelModules"; Value = int64 kernels }) }

let private runFrontEnd (timing: TimingSession) (capture: ObservationCapture option) (observations: Clef.Compiler.ObservationPort.ObservationPort option) (projectPath: string) : Result<ProjectCheckResult, string> =
    timePhase timing "FrontEnd" "Clef → PSG (Type Checking & Semantic Graph)" (fun () ->
        Clef.Compiler.CheckExecution.synchronized (fun () ->
            match observations, capture with
            | Some port, Some recorder ->
                let onFailure (error: exn) =
                    recorder.Record (ObservationEvent.CaptureFailureEvent (sprintf "host observation adapter failed: %s" error.Message))
                if timing.DebugEnabled then
                    FrontEnd.ProjectLoader.loadWithPhaseSinkAndObservationPortAndFailures (recordCheckPhase timing) onFailure port projectPath
                else
                    FrontEnd.ProjectLoader.loadWithObservationPortAndFailures onFailure port projectPath
            | _ ->
                if timing.DebugEnabled then FrontEnd.ProjectLoader.loadWithPhaseSink (recordCheckPhase timing) projectPath
                else FrontEnd.ProjectLoader.load projectPath))

/// Diagnostic gate — emits all diagnostics with colored formatting, short-circuits on errors.
/// Tiered model: unreachable diagnostics are demoted to info by effective severity.
/// When warnaserror is set, warnings (from reachable code) promote to errors.
let private requireCleanDiagnostics (warnaserror: bool) (project: ProjectCheckResult) : Result<ProjectCheckResult, string> =
    let projectDir = Some project.Options.ProjectDirectory

    // A file that failed to parse is a hard error: the checker produced no graph for it, so its
    // absence would otherwise surface far downstream as a witness failure with no diagnostic.
    let parseErrors = CLI.Output.emitParseErrors projectDir project.ParseErrors
    if parseErrors > 0 then
        CLI.Output.emitSummary parseErrors 0 0
        Error (sprintf "Compilation failed with %d parse error(s)" parseErrors)
    else
        let diagnostics = project.CheckResult.Diagnostics

        // Emit all diagnostics with colored formatting (warnaserror elevates warnings to errors)
        let (errors, warnings, infos) = CLI.Output.emitAllDiagnostics warnaserror projectDir diagnostics
        CLI.Output.emitSummary errors warnings infos

        // Short-circuit on errors (includes elevated warnings when warnaserror is set)
        if errors > 0 then
            Error (sprintf "Compilation failed with %d error(s)" errors)
        else
            Ok project

/// A session caller has no terminal. Its refusal starts with the CLI's summary
/// reason and then carries every line the CLI writes to stderr for the same
/// input: each diagnostic's located code and message, its recorded source span,
/// and the count summary (Composer #126).
let private requireReportedDiagnostics (warnaserror: bool) (project: ProjectCheckResult) : Result<ProjectCheckResult, string> =
    requireCleanDiagnostics warnaserror project
    |> Result.mapError (fun summary ->
        let projectDir = Some project.Options.ProjectDirectory
        let parseLines, parseErrors = CLI.Output.renderParseErrors projectDir project.ParseErrors
        let lines =
            if parseErrors > 0 then parseLines
            else fst (CLI.Output.renderDiagnostics warnaserror projectDir project.CheckResult.Diagnostics)
        String.concat "\n" (summary :: lines))

// ═══════════════════════════════════════════════════════════════════════════
// Phase 2: MiddleEnd (Alex + PSGElaboration)
// ═══════════════════════════════════════════════════════════════════════════

/// Explicit CPU/MCU profiles fix the backend contract before any lowering.
/// An absent triple must not turn a selected target into the build host.
let private describeTargetPlatform = function
    | TargetPlatform.CPU -> "CPU"
    | TargetPlatform.GPU -> "GPU"
    | TargetPlatform.FPGA -> "FPGA"
    | TargetPlatform.MCU -> "MCU"
    | TargetPlatform.NPU -> "NPU"
    | TargetPlatform.Library -> "Library"

let private describeDialectTargetPlatform = function
    | Core.Types.Dialects.TargetPlatform.CPU -> "CPU"
    | Core.Types.Dialects.TargetPlatform.GPU -> "GPU"
    | Core.Types.Dialects.TargetPlatform.FPGA -> "FPGA"
    | Core.Types.Dialects.TargetPlatform.MCU -> "MCU"
    | Core.Types.Dialects.TargetPlatform.NPU -> "NPU"
    | Core.Types.Dialects.TargetPlatform.Library -> "Library"

let private describeWorkspaceError = function
    | Clef.Compiler.Project.ProjectWorkspaceError.Closed -> "Closed"
    | Clef.Compiler.Project.ProjectWorkspaceError.Superseded -> "Superseded"
    | Clef.Compiler.Project.ProjectWorkspaceError.Released -> "Released"
    | Clef.Compiler.Project.ProjectWorkspaceError.InvalidRevision -> "InvalidRevision"
    | Clef.Compiler.Project.ProjectWorkspaceError.ConflictingInputs -> "ConflictingInputs"
    | Clef.Compiler.Project.ProjectWorkspaceError.Busy -> "Busy"
    | Clef.Compiler.Project.ProjectWorkspaceError.LifetimeLimitReached -> "LifetimeLimitReached"
    | Clef.Compiler.Project.ProjectWorkspaceError.CheckFailed reason -> sprintf "CheckFailed \"%s\"" reason
    | Clef.Compiler.Project.ProjectWorkspaceError.HostFailed reason -> sprintf "HostFailed \"%s\"" reason

let private compatibleTargetSelection (capture: ObservationCapture option) (options: CompilationOptions) (project: ProjectCheckResult) =
    let graph = project.CheckResult.Graph
    let selected = graph.Platform |> Option.bind (fun p -> p.PlatformDescription)
    let requiresCore = project.Options.TargetPlatform = TargetPlatform.CPU || project.Options.TargetPlatform = TargetPlatform.MCU
    let compatibleBackend =
        match selected, project.PlatformTarget with
        | Some _, Some target ->
            if target = TargetPlatform.Library || target = project.Options.TargetPlatform then Ok ()
            else Error (sprintf "Workload backend %s disagrees with selected platform backend %s" (describeTargetPlatform project.Options.TargetPlatform) (describeTargetPlatform target))
        | _ -> Ok ()
    compatibleBackend |> Result.bind (fun () ->
    match selected, requiresCore with
    | Some export, true ->
        capture |> Option.iter (fun recorder ->
            recorder.Record (ObservationEvent.ProjectionComputedEvent ProjectionOwner.PlatformReading))
        let declaration = Clef.Compiler.PSGSaturation.SemanticGraph.PlatformResolution.resolve graph
        let core = declaration |> Option.bind (fun p -> p.Core)
        match core with
        | None -> Error (sprintf "Selected platform '%s' requires a declared TargetCore" export)
        | Some core when System.String.IsNullOrWhiteSpace core.Triple ->
            Error (sprintf "Selected platform '%s' requires a target triple; build-host fallback is unavailable" export)
        | Some core ->
            match options.TargetTriple with
            | Some requested when requested <> core.Triple ->
                Error (sprintf "CLI target triple '%s' disagrees with selected platform triple '%s'" requested core.Triple)
            | _ -> Ok (project, declaration |> Option.map (fun platform -> export, platform))
    | _ -> Ok (project, None))

let private requireCompatibleTarget options project =
    compatibleTargetSelection None options project |> Result.map fst

/// Ask CCS to publish the checked graph as one revision. Everything after this
/// point that concerns the program reads the revision.
let private publishRevision timing (project: ProjectCheckResult) : Result<Fidelity.PSG.Revision, string> =
    timePhase timing "FrontEnd.Publication" "PSG publication" (fun () ->
        ProjectChecker.publish project)

let private runMiddleEnd timing (ctx: CompilationContext) revision sourceProof =
    timePhase timing "MiddleEnd" "MLIR Generation" (fun () ->
        // Alex witnesses the published revision and its retained proof obligations.
        Core.Witnessing.witnessWithTiming
            (Some timing)
            revision
            ctx.TargetPlatform
            ctx.IntermediatesDir
            (Some sourceProof))

// ═══════════════════════════════════════════════════════════════════════════
// Context Setup
// ═══════════════════════════════════════════════════════════════════════════

let private buildDirectory (options: CompilationOptions) projectDirectory =
    options.ArtifactsDirectory
    |> Option.map Path.GetFullPath
    |> Option.defaultWith (fun () -> Path.Combine(projectDirectory, "targets"))

let private setupContext (options: CompilationOptions) (project: ProjectCheckResult) : CompilationContext =
    let config = project.Options
    let buildDir = buildDirectory options config.ProjectDirectory
    Directory.CreateDirectory(buildDir) |> ignore

    let intermediatesDir =
        if options.KeepIntermediates || options.PruneIntermediates || options.EmitMLIROnly || options.EmitLLVMOnly then
            let dir = Path.Combine(buildDir, "intermediates")
            Directory.CreateDirectory(dir) |> ignore
            Some dir
        else
            None

    let targetPlatform =
        match config.TargetPlatform with
        | TargetPlatform.CPU     -> Core.Types.Dialects.TargetPlatform.CPU
        | TargetPlatform.FPGA    -> Core.Types.Dialects.TargetPlatform.FPGA
        | TargetPlatform.GPU     -> Core.Types.Dialects.TargetPlatform.GPU
        | TargetPlatform.MCU     -> Core.Types.Dialects.TargetPlatform.MCU
        | TargetPlatform.NPU     -> Core.Types.Dialects.TargetPlatform.NPU
        | TargetPlatform.Library -> Core.Types.Dialects.TargetPlatform.Library

    let deploymentMode =
        match config.DeploymentMode with
        | DeploymentMode.Freestanding -> Core.Types.Dialects.DeploymentMode.Freestanding
        | DeploymentMode.Console -> Core.Types.Dialects.DeploymentMode.Console
        | DeploymentMode.Library -> Core.Types.Dialects.DeploymentMode.Library
        | DeploymentMode.Embedded -> Core.Types.Dialects.DeploymentMode.Embedded

    {
        ProjectName = config.Name
        BuildDir = buildDir
        IntermediatesDir = intermediatesDir
        OutputPath = options.OutputPath |> Option.defaultValue (Path.Combine(buildDir, config.OutputName |> Option.defaultValue config.Name))
        TargetPlatform = targetPlatform
        DeploymentMode = deploymentMode
    }

// ═══════════════════════════════════════════════════════════════════════════
// Main Pipeline
// ═══════════════════════════════════════════════════════════════════════════

/// Read the compiler process's kernel peak resident set size (VmHWM on Linux,
/// PeakWorkingSet64 elsewhere) without executing the emitted artifact.
let private readCompilePeakRssBytes () : int64 =
    let linuxVmHwm () =
        if OperatingSystem.IsLinux() && File.Exists "/proc/self/status" then
            File.ReadLines "/proc/self/status"
            |> Seq.tryPick (fun line ->
                if line.StartsWith("VmHWM:", StringComparison.Ordinal) then
                    let parts = line.Substring(6).Trim().Split([| ' '; '\t' |], StringSplitOptions.RemoveEmptyEntries)
                    if parts.Length >= 1 then
                        match Int64.TryParse parts.[0] with
                        | true, kib when kib > 0L -> Some (kib * 1024L)
                        | _ -> None
                    else None
                else None)
        else None
    match linuxVmHwm () with
    | Some bytes -> bytes
    | None ->
        use current = Process.GetCurrentProcess()
        current.Refresh()
        max 0L current.PeakWorkingSet64

let private backendContextWithCore tools observer timing (options: CompilationOptions) (project: ProjectCheckResult) (ctx: CompilationContext) externLibraries
        (declaredCore: Clef.Compiler.PSGSaturation.SemanticGraph.PlatformResolution.DeclaredCore option)
        (archives: NativeArchiveInput list) : Result<BackEndContext, string> =
    // Backends need disk inputs even without retained diagnostic
    // dumps. An explicit artifact root owns that working storage
    // too; this path does not enable CCS/Alex evidence emission.
    let backendWorkDirectory =
        ctx.IntermediatesDir |> Option.orElseWith (fun () ->
            options.ArtifactsDirectory |> Option.map (fun _ ->
                let directory = Path.Combine(ctx.BuildDir, "work")
                Directory.CreateDirectory directory |> ignore
                directory))
    let embeddedTargetResult =
        if ctx.TargetPlatform = Core.Types.Dialects.TargetPlatform.MCU
           && not options.EmitLLVMOnly
           && not (BackEnd.MCU.XtensaTarget.isXtensa declaredCore) then
            BackEnd.MCU.Target.resolve project.Options.ProjectPath project.CheckResult.Graph |> Result.map Some
        else Ok None
    let xtensaTargetResult =
        if ctx.TargetPlatform = Core.Types.Dialects.TargetPlatform.MCU
           && not options.EmitLLVMOnly
           && BackEnd.MCU.XtensaTarget.isXtensa declaredCore then
            BackEnd.MCU.XtensaTarget.resolve project.Options.ProjectPath project.CheckResult.Graph |> Result.map Some
        else Ok None
    embeddedTargetResult
    |> Result.bind (fun embeddedTarget ->
        xtensaTargetResult
        |> Result.map (fun xtensaTarget ->
            {
                NativeTools = tools
                SolverObserver = observer
                Timing = timing
                OutputPath = ctx.OutputPath
                IntermediatesDir = backendWorkDirectory
                TargetTripleOverride = options.TargetTriple |> Option.orElseWith (fun () -> declaredCore |> Option.map (fun c -> c.Triple) |> Option.filter (fun t -> t <> ""))
                TargetPointerBits = declaredCore |> Option.bind (fun c -> c.Widths |> List.tryFind (fun w -> w.Name = "Pointer") |> Option.map (fun w -> w.Bits))
                TargetCpu = declaredCore |> Option.map (fun c -> c.CpuModel) |> Option.filter (fun t -> t <> "")
                PlatformOS = declaredCore |> Option.map _.Os |> Option.filter (System.String.IsNullOrWhiteSpace >> not)
                RuntimeModel = declaredCore |> Option.bind Clef.Compiler.PSGSaturation.SemanticGraph.PlatformResolution.runtimeModel
                DeploymentMode = ctx.DeploymentMode
                EmitIntermediateOnly = options.EmitLLVMOnly
                ExternLibraries = externLibraries
                NativeLink = { options.NativeLink with Archives = archives }
                // Exactly one embedded target is resolved, chosen by the
                // declared architecture. The two MCU image paths are
                // siblings: Cortex-M executes from selected flash with an
                // address-table vector, Xtensa is ROM-loaded into SRAM
                // with a vector block of code.
                EmbeddedTarget = embeddedTarget
                XtensaTarget = xtensaTarget
                Deploy = options.Deploy
            }))

let private backendContext tools observer (capture: ObservationCapture option) timing options (project: ProjectCheckResult) ctx externLibraries =
    capture |> Option.iter (fun recorder ->
        recorder.Record (ObservationEvent.ProjectionComputedEvent ProjectionOwner.PlatformReading))
    let declaredCore =
        Clef.Compiler.PSGSaturation.SemanticGraph.PlatformResolution.resolve project.CheckResult.Graph
        |> Option.bind (fun platform -> platform.Core)
    BackEnd.LLVM.Codegen.resolveArchives project.Options.LinkedLibraries project.Options.LinkedArchives
    |> Result.bind (backendContextWithCore tools observer timing options project ctx externLibraries declaredCore)

let private compileProjectCore tools (observer: Observation.SolverSpawnObserver) (capture: ObservationCapture option) (budgetPolicy: Core.BudgetGate.BudgetPolicy) (wrapObservationPort: Clef.Compiler.ObservationPort.ObservationPort -> Clef.Compiler.ObservationPort.ObservationPort) retainSourceInputs (timing: TimingSession) (options: CompilationOptions) : int =
    if options.Deploy && (options.EmitMLIROnly || options.EmitLLVMOnly) then
        printfn "Error: Deployment requires a complete build; remove intermediate-only flags"
        1
    else
    // Setup
    disableEmission()
    if options.Verbose then
        enableVerboseMode()
        enableVerbose()

    let version = Assembly.GetExecutingAssembly().GetCustomAttribute<AssemblyInformationalVersionAttribute>()
                  |> Option.ofObj
                  |> Option.map (fun a -> a.InformationalVersion)
                  |> Option.defaultValue "dev"

    printfn "Composer Compiler v%s" version
    printfn "======================"
    printfn ""

    // Setup intermediates directory BEFORE loading project (enables CCS phase emission)
    let projectDirectory = Path.GetDirectoryName(Path.GetFullPath options.ProjectPath)
    let artifactsDirectory = buildDirectory options projectDirectory
    let intermediatesDirPath = Path.Combine(artifactsDirectory, "intermediates")
    let accessEvidence = Path.Combine(intermediatesDirPath, "device-access.json")
    let receipt = Path.Combine(intermediatesDirPath, "source-inputs.json")
    let needsIntermediates = options.KeepIntermediates || options.PruneIntermediates || options.EmitMLIROnly || options.EmitLLVMOnly
    let intermediatesPrepared =
        try
            if File.Exists accessEvidence then File.Delete accessEvidence
            if File.Exists receipt || (retainSourceInputs && Directory.Exists receipt) then
                File.Delete receipt
            if needsIntermediates then
                Directory.CreateDirectory(intermediatesDirPath) |> ignore
                enableAllPhases intermediatesDirPath
                if options.PruneIntermediates then enablePrunedGraphArtifacts()
            Ok ()
        with
        | :? OperationCanceledException -> reraise ()
        | error ->
            Error (sprintf "Unable to prepare intermediates directory '%s': %s" intermediatesDirPath error.Message)

    let observations =
        capture |> Option.map (fun _ -> wrapObservationPort (driverObservationPort capture))
    let mutable budgetUniqueObligations = 0
    let mutable publishedSourceProof = None
    let retainedInputs =
        intermediatesPrepared
        |> Result.bind (fun () ->
            if retainSourceInputs then
                Core.ProjectInputs.capture options.ProjectPath
                |> Result.map (fun snapshot -> Some(receipt, snapshot))
            else Ok None)

    // Run pipeline: FrontEnd → MiddleEnd → BackEnd
    // Run pipeline: FrontEnd → publication → Alex → BackEnd.
    // Each stage that keeps an intermediate layer starts that layer's sink and
    // moves on; the sinks are waited on once, after the pipeline has its result.
    let layers, result =
        // Phase 1: FrontEnd - Compile Clef to PSG
        let checkedProject =
            intermediatesPrepared
            |> Result.bind (fun () ->
                timing.Observe(DebugPhase.CheckedProject, fun () ->
                    runFrontEnd timing capture observations options.ProjectPath
                    |> Result.bind (requireCleanDiagnostics options.TreatWarningsAsErrors)
                    |> Result.bind (compatibleTargetSelection capture options)
                    |> Result.bind (fun (project, selected) ->
                        retainedInputs |> Result.bind (function
                            | None -> Ok (project, selected)
                            | Some (_, snapshot) ->
                                Core.ProjectInputs.validateChecked snapshot project |> Result.map (fun () -> project, selected)))))
        match checkedProject with
        | Error message -> [], Error message
        | Ok (project, selected) ->
            let ctx = setupContext options project
            ctx.IntermediatesDir |> Option.iter (fun directory ->
                Core.DeviceAccessEvidence.write (Path.Combine(directory, "device-access.json")) project.CheckResult.Graph)
            if options.Deploy && ctx.TargetPlatform <> Core.Types.Dialects.TargetPlatform.MCU then
                [], Error (sprintf "backend (%s) has no Composer-managed deployment: --deploy is implemented for MCU images only" (describeDialectTargetPlatform ctx.TargetPlatform))
            elif ctx.DeploymentMode = Core.Types.Dialects.DeploymentMode.Library
                 && (project.CheckResult.Graph.DeclarationRoots
                     |> List.forall (fun (_, purpose) -> purpose = Clef.Compiler.PSGSaturation.SemanticGraph.Types.DeclRoot.LibraryExport)) then
                if options.EmitMLIROnly || options.EmitLLVMOnly || options.Deploy then
                    [], Error "Library source packages have no standalone physical emission or deployment"
                else
                    printfn "Project:  %s" ctx.ProjectName
                    printfn "Platform: %s" (describeDialectTargetPlatform ctx.TargetPlatform)
                    printfn "Mode:     Library (source package check)"
                    printfn "  0 errors"
                    printfn ""
                    [], Ok ()
            else

            // Resolve backend from target platform (assembly time — once, not dispatch)
            let backEnd = PlatformPipeline.resolveBackEnd ctx.TargetPlatform

            printfn "Project:  %s" ctx.ProjectName
            printfn "Platform: %s" (describeDialectTargetPlatform ctx.TargetPlatform)
            printfn "Backend:  %s" backEnd.Name
            printfn "Output:   %s" ctx.OutputPath
            printfn ""

            // Source obligations discharge against the published revision before
            // Alex witnesses it. The MLIR and linked-artifact stages discharge
            // independently and retain their own evidence.
            let discharged =
                timing.Observe(DebugPhase.RevisionPublication, fun () -> publishRevision timing project)
                |> Result.bind (fun revision ->
                    timing.Observe(DebugPhase.SourceProofDischarge, fun () ->
                        timePhase timing "FrontEnd.ProofDischarge" "PSG proof discharge" (fun () ->
                            Core.ProofDispatch.dischargeSourceForInputsWithObservation retainSourceInputs tools revision ctx.IntermediatesDir observer))
                    |> Result.map (fun (sourceProof, seal) ->
                        budgetUniqueObligations <- sourceProof.Obligations |> List.length
                        publishedSourceProof <- seal |> Option.map (fun binding -> project, selected, sourceProof, binding)
                        revision, sourceProof))
            match discharged with
            | Error message -> [], Error message
            | Ok (revision, sourceProof) ->
            match runMiddleEnd timing ctx revision sourceProof with
            | Error refusal -> refusal.Layers, Error refusal.Reason
            | Ok outcome ->
                let witnessed = outcome.Input
                let externLibraries = Set.union outcome.Links (Set.ofList project.Options.LinkedLibraries)
                if options.EmitMLIROnly then
                    match witnessed.Text with
                    | Alex.Dialects.Core.Types.NeedsTargetRealization ->
                        outcome.Layers, Error "Portable MLIR text requires realization by the selected backend; --emit-mlir cannot realize MMIO"
                    | Alex.Dialects.Core.Types.Available portableText ->
                        // No backend follows, so these layers have no other writer.
                        let stopped =
                            ctx.IntermediatesDir
                            |> Option.map (fun directory ->
                                [ Core.IntermediateSinks.start directory (artifactFilename ArtifactId.Mlir) (fun () -> portableText) ]
                                @ (match witnessed.Catalog |> Option.bind _.Proof with
                                   | Some proof when not proof.Obligations.IsEmpty ->
                                       [ Core.IntermediateSinks.start directory "09_obligations.mlir" (fun () -> proof.Text) ]
                                   | _ -> []))
                            |> Option.defaultValue []
                        printfn "Stopped after MLIR generation (--emit-mlir)"
                        outcome.Layers @ stopped, Ok ()
                else
                    // Phase 3+: BackEnd — the backend function runs its own pipeline
                    outcome.Layers,
                    (backendContext tools observer capture timing options project ctx externLibraries
                     |> Result.bind (fun backEndCtx ->
                         timing.Observe(DebugPhase.BackendCompilation, fun () -> backEnd.Compile witnessed backEndCtx))
                     |> Result.bind (fun artifact ->
                        printfn ""
                        match artifact with
                        | NativeBinary path ->
                            printfn "Compilation successful: %s" path
                            Ok ()
                        | Verilog path ->
                            printfn "Verilog generated: %s" path
                            // Constraints are the revision's settled pin facts, as Alex
                            // transcribed them. They are a product written alongside the
                            // .sv and verified against it, whether or not intermediates
                            // were kept. A design that declares no pins has none.
                            match outcome.Constraints with
                            | None -> Ok ()
                            | Some constraints ->
                                let xdcDst = Path.ChangeExtension(path, ".xdc")
                                File.WriteAllText(xdcDst, constraints.Text)
                                printfn "XDC constraints: %s" xdcDst
                                // Closed-loop: verify HDL ports match constraint ports
                                BackEnd.ArtifactVerification.verifyArtifacts path xdcDst
                                |> Result.map (fun summary -> printfn "%s" summary)
                        | Xclbin (xclbinPath, instsPath) ->
                            printfn "Xclbin generated: %s" xclbinPath
                            printfn "NPU instructions: %s" instsPath
                            Ok ()
                        | GpuCodeObject path ->
                            printfn "GPU code object generated: %s" path
                            Ok ()
                        | IntermediateOnly fmt ->
                            printfn "Produced %s intermediate" fmt
                            Ok ()))

    // Every layer handed to a sink is accounted for before the result is reported.
    let unwritten = Core.IntermediateSinks.awaitAll layers
    for failure in unwritten do
        printfn "Error: intermediate layer '%s' was not written: %s" failure.Layer failure.Reason

    printSummary timing
    let timingWriteError =
        if options.ShowTiming && (options.ArtifactsDirectory.IsSome || needsIntermediates) then
            let timingPath = Path.Combine(artifactsDirectory, "timing.json")
            try
                Directory.CreateDirectory artifactsDirectory |> ignore
                Core.Timing.writeReport timingPath timing
                printfn "Timing observations: %s" timingPath
                None
            with
            | :? OperationCanceledException -> reraise ()
            | error ->
                Some (sprintf "Unable to write timing report '%s': %s" timingPath error.Message)
        else None
    let result =
        match result, unwritten, retainedInputs with
        | Ok (), [], Ok (Some (receipt, snapshot)) ->
            try
                Directory.CreateDirectory(Path.GetDirectoryName receipt) |> ignore
                let pending = receipt + "." + Path.GetRandomFileName()
                try
                    let written =
                        match publishedSourceProof with
                        | Some (project, selected, proof, seal) ->
                            Core.ProjectInputs.writeWithProof pending snapshot project selected proof seal
                        | None ->
                            Core.ProjectInputs.write pending snapshot
                            Ok ()
                    written |> Result.bind (fun () -> Core.ProjectInputs.validateCurrent snapshot)
                    |> Result.map (fun () -> File.Move(pending, receipt, true))
                finally File.Delete pending
            with
            | :? OperationCanceledException -> reraise ()
            | error -> Error (sprintf "Unable to publish the checked source receipt '%s': %s" receipt error.Message)
        | _ -> result
    let exitCode =
        let baseExit =
            match result with
            | Ok () -> if List.isEmpty unwritten then 0 else 1
            | Error msg ->
                printfn "Error: %s" msg
                1
        match timingWriteError with
        | None -> baseExit
        | Some msg ->
            eprintfn "Error: %s" msg
            if baseExit = 0 then 1 else baseExit
    // A budget breach is a refusal, not a warning. The verdict and the receipt
    // both have to land, and either failure changes the exit code.
    if budgetPolicy.Enabled then
        let budgetDir = Path.Combine(artifactsDirectory, "intermediates")
        capture |> Option.iter (fun recorder ->
            recorder.Record (ObservationEvent.CompilePeakRssEvent (readCompilePeakRssBytes ())))
        let effectivePolicy =
            { budgetPolicy with
                UniqueObligations = budgetUniqueObligations
                Cvc5SpawnLimit = Core.BudgetGate.cvc5SpawnLimit budgetPolicy.Target budgetUniqueObligations }
        let captured = capture |> Option.map (fun recorder -> recorder.Observations) |> Option.defaultValue []
        let prelim = Core.BudgetGate.evaluate effectivePolicy captured
        let closeReason =
            if prelim.Accepted then CloseReason.ProducerCompleted
            else CloseReason.BudgetBreach (String.concat "; " prelim.Breaches)
        let accounting =
            capture
            |> Option.map (fun recorder -> recorder.CloseAndDrain(closeReason, TimeSpan.FromSeconds 5.0))
            |> Option.defaultValue { Dropped = 0L; Drain = DrainOutcome.NotApplicable; Transport = "synchronous" }
        match Core.BudgetGate.emitReceipt (Path.Combine(budgetDir, "budget-receipt.json")) effectivePolicy None exitCode accounting (Some timing) captured with
        | Ok verdict ->
            for breach in verdict.Breaches do
                eprintfn "Budget breach: %s" breach
            if verdict.Accepted then exitCode
            else (if exitCode = 0 then 1 else exitCode)
        | Error reason ->
            eprintfn "Error: budget receipt was not written: %s" reason
            if exitCode = 0 then 1 else exitCode
    else exitCode

let private readEdgeFlag name =
    Environment.GetEnvironmentVariable name |> Option.ofObj |> Option.exists (fun value -> value = "1")

/// CLI and project sessions serialize CCS process-global checking state.
/// Run one compilation with the budget gate, an injectable Zone B observation
/// sink (#192 -> #196 transport seam), and an optional observation wrapper.
let compileProjectWithBudgetAndSink (retainSourceInputs: bool) (debugOutput: (string -> unit) option) (budgetPolicy: Core.BudgetGate.BudgetPolicy) (sink: ObservationSink) (wrapObservationPort: Clef.Compiler.ObservationPort.ObservationPort -> Clef.Compiler.ObservationPort.ObservationPort) (options: CompilationOptions) =
    let initialSolverPaths =
        if budgetPolicy.Enabled then
            match Composer.Hosting.ProofTools.resolve "cvc5" with
            | Ok path -> [ path ]
            | Error _ -> []
        else []
    let capture =
        if budgetPolicy.Enabled then
            Some (ObservationCapture(Thread.CurrentThread.ManagedThreadId, sink))
        else
            None
    let observer = Observation.SolverSpawnObserver(capture, initialSolverPaths)
    let exitCode =
        Composer.Hosting.ManagedTools.withOwner (fun tools ->
            let names = Composer.Hosting.NativeToolchain.manifest |> List.map _.Name
            Composer.Hosting.NativeToolchain.verify tools (Composer.Hosting.NativeToolchain.configuredOverride ()) names
            |> Result.map (fun receipt ->
                let bound = Composer.Hosting.NativeToolchain.bind receipt ignore tools
                Clef.Compiler.CheckExecution.run defaultConfig (fun () ->
                    let timing = Core.Timing.createCompilation options.ShowTiming debugOutput capture
                    timing.Trace(DebugPhase.Compilation, DebugStatus.Started)
                    let code = compileProjectCore bound observer capture budgetPolicy wrapObservationPort retainSourceInputs timing options
                    timing.Trace(DebugPhase.Compilation, if code = 0 then DebugStatus.Accepted else DebugStatus.Refused)
                    code)))
    match exitCode with
    | Ok code -> code
    | Error reason ->
        eprintfn "Error: %s" reason
        1

let compileProjectWithBudgetInstrumented (retainSourceInputs: bool) (debugOutput: (string -> unit) option) (budgetPolicy: Core.BudgetGate.BudgetPolicy) (wrapObservationPort: Clef.Compiler.ObservationPort.ObservationPort -> Clef.Compiler.ObservationPort.ObservationPort) (options: CompilationOptions) =
    compileProjectWithBudgetAndSink retainSourceInputs debugOutput budgetPolicy (synchronousSink ()) wrapObservationPort options

let compileProjectWithBudget retainSourceInputs debugOutput budgetPolicy options =
    compileProjectWithBudgetInstrumented retainSourceInputs debugOutput budgetPolicy (fun port -> port) options

let internal compileProjectWithReceipt retainSourceInputs debugOutput options =
    let canonicalTarget =
        if String.IsNullOrWhiteSpace options.ProjectPath then options.ProjectPath
        else Path.GetFullPath options.ProjectPath
    let budgetPolicy = Core.BudgetGate.defaultPolicy canonicalTarget (readEdgeFlag "CLEF_BUDGET_GATE")
    compileProjectWithBudget retainSourceInputs debugOutput budgetPolicy options

let compileProject options = compileProjectWithReceipt false None options

/// Join both owners even if either close fails. Check diagnostics remain a
/// separate channel; only failures of physical close are combined here.
module internal ProjectLifetime =
    let initializeWorkspace (native: Core.IncrementalBuild.Session) (create: unit -> ProjectWorkspace<'View>) =
        try create ()
        with failure ->
            try native.CloseAsync().GetAwaiter().GetResult()
            with cleanup ->
                raise (System.AggregateException("Project initialization and native cleanup failed.", failure, cleanup))
            reraise ()

    let joinAsync (sourceClose: System.Threading.Tasks.Task<Result<unit, string>>) (nativeClose: System.Threading.Tasks.Task) = task {
        let failures = System.Collections.Generic.List<exn>()
        try
            let! result = sourceClose
            match result with
            | Ok () -> ()
            | Error reason -> failures.Add(System.InvalidOperationException reason)
        with error -> failures.Add error
        try do! nativeClose
        with error -> failures.Add error
        match failures.Count with
        | 0 -> ()
        | 1 -> System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failures[0]).Throw()
        | _ -> raise (System.AggregateException("Project source and native close failed.", failures))
    }

/// A process-local project host. Every edit still receives fresh Baker checking
/// and publication. Published eligible Alex regions and their exact realized
/// bitcode survive between generations. Source proof verdicts survive per Baker
/// region in `proof-cache/` under this directory, also across sessions and
/// process restarts: a verdict is reused only while its owning regions' support
/// fingerprints, exact query and solver identity are unchanged (Composer #122).
/// MLIR and native artifact proof run fresh for every generation.
type ProjectSession internal (options: CompilationOptions, directory: string, reservationAdmitted: string -> unit,
                              tools: Composer.Hosting.ToolOwner, ownsTools: bool,
                              capture: (Result<BuildCapture, string> -> Async<unit>) option,
                              beforeArchiveWatch: unit -> unit,
                              precreatedSession: Core.IncrementalBuild.Session option) =
    let directory = Path.GetFullPath directory
    let projectPath = Path.GetFullPath options.ProjectPath
    let session =
        match precreatedSession with
        | Some existing -> existing
        | None -> new Core.IncrementalBuild.Session(directory, tools)
    // Opened after the native session holds this directory's lease: one writer.
    // Project sessions do not run the budget gate, so there is no capture,
    // solver-manifest identification, or spawn counting on this path.
    let solverObserver = Core.Observation.emptyObserver ()
    let proofCache = Core.ProofReuse.Cache.Open(Path.Combine(directory, "proof-cache"))
    let mutable proofReuse: Core.ProofReuse.Report option = None
    let snapshots = System.Collections.Concurrent.ConcurrentDictionary<string, Core.ProjectInputs.Snapshot>()
    let reservations = System.Collections.Concurrent.ConcurrentDictionary<Core.IncrementalBuild.Ticket, ProjectReservation>()
    let workspace = ProjectLifetime.initializeWorkspace session (fun () -> new ProjectWorkspace<_>(projectPath, fun project ->
        requireReportedDiagnostics options.TreatWarningsAsErrors project
        |> Result.bind (requireCompatibleTarget options)
        |> Result.bind (fun project ->
            ProjectChecker.publish project |> Result.map (fun revision ->
                let declaredCore =
                    Clef.Compiler.PSGSaturation.SemanticGraph.PlatformResolution.resolve project.CheckResult.Graph
                    |> Option.bind (fun platform -> platform.Core)
                // Freeze the optional reading while this workspace projector
                // owns the compiler gate. No source graph is revisited later.
                let occurrenceRows = capture |> Option.map (fun _ -> ProjectChecker.prepareOccurrences project)
                project, revision, declaredCore, occurrenceRows))))
    let closeGate = obj()
    let mutable closeTask: System.Threading.Tasks.Task option = None
    let inputChanged = Event<Core.IncrementalBuild.Ticket * Core.ProjectInputs.ArchiveChange>()
    let mutable archiveWatch: System.IDisposable option = None
    let stopArchiveWatch () =
        archiveWatch |> Option.iter _.Dispose()
        archiveWatch <- None
    let watchArchives ticket snapshot : Result<unit, string> =
        // Initial observation can synchronously publish to a provider whose
        // reservation owns another gate. Never publish while holding closeGate.
        Core.ProjectInputs.watchArchives snapshot (fun change ->
            let revoked = lock closeGate (fun () ->
                if closeTask.IsSome then false
                else
                    let observed = change.ObservedSha256 |> Option.defaultValue "missing/unreadable"
                    let reason = sprintf "Selected archive input changed: %s (expected %s, observed %s); reserve and build a new generation" change.Path change.ExpectedSha256 observed
                    session.InvalidateInputs(ticket, Core.ProjectInputs.identity snapshot, reason))
            if revoked then inputChanged.Trigger(ticket, change))
        |> Result.map (fun candidate ->
            lock closeGate (fun () ->
                if closeTask.IsNone && session.IsCurrent ticket then
                    stopArchiveWatch ()
                    archiveWatch <- Some candidate
                else candidate.Dispose()))
    let observed work = Async.StartAsTask(work, cancellationToken = System.Threading.CancellationToken.None)
    let workspaceError error = sprintf "Project checking refused: %s" (describeWorkspaceError error)

    new(options, directory, ?capture) =
        new ProjectSession(options, directory, ignore, Composer.Hosting.ManagedTools.create(), true, capture, ignore, None)
    new(options, directory, parentTools: Composer.Hosting.ToolOwner, ?capture) =
        let tools = parentTools.OpenScope() |> Result.defaultWith invalidOp
        new ProjectSession(options, directory, ignore, tools, true, capture, ignore, None)
    static member Create(options, directory, parentTools: Composer.Hosting.ToolOwner, ?capture) : Result<ProjectSession, string> =
        parentTools.OpenScope()
        |> Result.bind (fun tools ->
            let retireTools () =
                try
                    tools.Seal()
                    match Async.RunSynchronously(tools.RetireAsync(), cancellationToken = System.Threading.CancellationToken.None) with
                    | Ok () -> None
                    | Error reason -> Some reason
                with ex -> Some ex.Message
            try
                let fullDir = Path.GetFullPath directory
                let _ = Path.GetFullPath options.ProjectPath
                match Core.IncrementalBuild.Session.Create(fullDir, tools) with
                | Error reason ->
                    match retireTools () with
                    | None -> Error reason
                    | Some retireMsg -> Error (reason + "; tool scope cleanup failed: " + retireMsg)
                | Ok nativeSession ->
                    try Ok (new ProjectSession(options, fullDir, ignore, tools, true, capture, ignore, Some nativeSession))
                    with error ->
                        match retireTools () with
                        | None -> Error ("Project session initialization refused: " + error.Message)
                        | Some retireMsg -> Error ("Project session initialization refused: " + error.Message + "; tool scope cleanup failed: " + retireMsg)
            with error ->
                match retireTools () with
                | None -> Error ("Project session initialization refused: " + error.Message)
                | Some retireMsg -> Error ("Project session initialization refused: " + error.Message + "; tool scope cleanup failed: " + retireMsg))
    internal new(options, directory, reservationAdmitted) =
        new ProjectSession(options, directory, reservationAdmitted, Composer.Hosting.ManagedTools.create(), true, None, ignore, None)
    internal new(options, directory, reservationAdmitted, beforeArchiveWatch) =
        new ProjectSession(options, directory, reservationAdmitted, Composer.Hosting.ManagedTools.create(), true, None, beforeArchiveWatch, None)

    member _.Current = session.Current
    member _.ManifestPath = session.ManifestPath
    member _.InputChanged = inputChanged.Publish
    /// How the latest generation's source proof used the per-region verdict cache.
    member _.ProofReuse = proofReuse
    member _.ProofCacheDirectory = proofCache.Directory
    member _.DrainDiagnostics() : Fidelity.FSharp.Incremental.Hosting.HostDiagnostic list = workspace.DrainDiagnostics()

    /// Reserve before applying an editor change. This immediately withdraws the
    /// old executable. The label is replaced by the checked input content hash.
    member _.ReserveResultAsync(editLabel: string) = task {
        // One admission orders both authorities against every other reservation
        // and close. Acknowledgement and caller notification do not hold it.
        let admitted = lock closeGate (fun () ->
            if System.String.IsNullOrWhiteSpace editLabel then Error "A source version identity is required"
            elif closeTask.IsSome then Error "Project session is closing or closed"
            else
                stopArchiveWatch ()
                session.TryReserve editLabel
                |> Result.map (fun ticket -> ticket, workspace.BeginReserve()))
        match admitted with
        | Error reason -> return Error reason
        | Ok(ticket, sourceAdmission) ->
            reservationAdmitted editLabel
            match sourceAdmission with
            | Error error ->
                return session.TryReject(ticket, workspaceError error)
            | Ok reservation ->
                let! result = reservation.ObserveAsync() |> observed
                match result with
                | Error error ->
                    return session.TryReject(ticket, workspaceError error)
                | Ok _ ->
                    reservations[ticket] <- reservation
                    return Ok ticket
    }

    /// Reserve before applying an editor change. This immediately withdraws the
    /// old executable. The label is replaced by the checked input content hash.
    member _.ReserveAsync(editLabel: string) = task {
        // One admission orders both authorities against every other reservation
        // and close. Acknowledgement and caller notification do not hold it.
        let ticket, sourceAdmission = lock closeGate (fun () ->
            stopArchiveWatch ()
            let ticket = session.Reserve editLabel
            ticket, workspace.BeginReserve())
        reservationAdmitted editLabel
        match sourceAdmission with
        | Error error ->
            session.Reject(ticket, workspaceError error) |> ignore
            return failwith (workspaceError error)
        | Ok reservation ->
            let! result = reservation.ObserveAsync() |> observed
            match result with
            | Error error ->
                session.Reject(ticket, workspaceError error) |> ignore
                return failwith (workspaceError error)
            | Ok _ ->
                reservations[ticket] <- reservation
                return ticket
    }

    member this.Reserve(editLabel: string) = this.ReserveAsync(editLabel).GetAwaiter().GetResult()

    member _.BuildAsync(ticket: Core.IncrementalBuild.Ticket, cancellation: System.Threading.CancellationToken) =
      session.OwnAsync(cancellation, fun cancellation -> task {
        try
            if options.EmitMLIROnly || options.EmitLLVMOnly || options.Deploy then
                return session.Reject(ticket, "Project sessions require a complete CPU native build without deployment")
            else
                let timing = Core.Timing.create options.ShowTiming
                let proofDirectory = Path.Combine(directory, "checks", System.Guid.NewGuid().ToString("N"))
                Directory.CreateDirectory proofDirectory |> ignore
                let! prepared = System.Threading.Tasks.Task.Run<Result<_, string>>(System.Func<System.Threading.Tasks.Task<_>>(fun () -> task {
                    cancellation.ThrowIfCancellationRequested()
                    match reservations.TryRemove ticket with
                    | false, _ -> return Error "Project reservation is foreign, superseded, or already consumed"
                    | true, reservation ->
                        match Core.ProjectInputs.capture projectPath with
                        | Error reason -> return Error reason
                        | Ok snapshot ->
                            beforeArchiveWatch ()
                            match watchArchives ticket snapshot |> Result.bind (fun () -> workspace.BeginDemand(reservation.Revision, Map.empty) |> Result.mapError workspaceError) with
                            | Error reason -> return Error reason
                            | Ok demand ->
                                // The retained demand owns the check. Caller
                                // cancellation detaches this wait, then releases
                                // only this consumer; workspace close joins CCS.
                                let mutable result = None
                                let mutable failure: System.Runtime.ExceptionServices.ExceptionDispatchInfo option = None
                                try
                                    let! value = (demand.ObserveAsync() |> observed).WaitAsync(cancellation)
                                    result <- Some value
                                with error -> failure <- Some(System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture error)
                                let! released = demand.ReleaseAsync() |> observed
                                failure |> Option.iter (fun error -> error.Throw())
                                return
                                    released |> Result.mapError workspaceError
                                    |> Result.bind (fun () -> result.Value |> Result.mapError workspaceError)
                                    |> Result.bind id
                                    |> Result.bind (fun (project, revision, declaredCore, occurrenceRows) ->
                                        Core.ProjectInputs.validateChecked snapshot project
                                        |> Result.bind (fun () ->
                                            let context = setupContext { options with ArtifactsDirectory = Some proofDirectory; KeepIntermediates = false; PruneIntermediates = false } project
                                            if context.TargetPlatform <> Core.Types.Dialects.TargetPlatform.CPU then
                                                Error "Project sessions currently admit the CPU backend only"
                                            else Ok(snapshot, project, context, revision, declaredCore, demand.Identity, reservation.Revision, occurrenceRows)))
                }), cancellation)
                match prepared with
                | Error reason -> return session.Reject(ticket, reason)
                | Ok(snapshot, (project: ProjectCheckResult), context, revision, declaredCore, demand, sourceRevision, occurrenceRows) ->
                    let sourceVersion = Core.ProjectInputs.identity snapshot
                    let inputsDirectory = Path.Combine(directory, "inputs")
                    Directory.CreateDirectory inputsDirectory |> ignore
                    Core.ProjectInputs.write (Path.Combine(proofDirectory, "source-inputs.json")) snapshot
                    Core.ProjectInputs.write (Path.Combine(inputsDirectory, sourceVersion + ".json")) snapshot
                    match session.BindSourceVersion(ticket, sourceVersion) with
                    | Error reason -> return Error reason
                    | Ok bound ->
                        snapshots[sourceVersion] <- snapshot
                        match capture with
                        | None -> ()
                        | Some receive ->
                            // The source creates this optional reading only on
                            // demand. Once accepted, the sink's lifetime is not
                            // the compiler cancellation stream. Project close
                            // seals native tools independently while joining
                            // this bounded host handoff as owned work.
                            let handoff = async {
                                try
                                    let checkedRevision: Fidelity.PSG.CheckedRevisionId =
                                        { Session = workspace.Identity; Ordinal = uint64 sourceRevision }
                                    let value =
                                        occurrenceRows |> Option.defaultValue (Error "The requested occurrence reading is absent.")
                                        |> Result.bind (ProjectChecker.publishOccurrences checkedRevision demand)
                                        |> Result.map (fun (delivery, headers, roots) ->
                                            { Demand = demand; SourceVersion = sourceVersion; Delivery = delivery
                                              ContextHeaders = headers; ContextRoots = roots })
                                    do! receive value
                                with error -> eprintfn "Diagnostic occurrence capture failed: %s" error.Message
                            }
                            do! handoff |> observed
                        cancellation.ThrowIfCancellationRequested()
                        let! discharged = System.Threading.Tasks.Task.Run((fun () ->
                            Core.ProofDispatch.dischargeSourceReusingWithCapture proofCache (fun _ -> None) tools solverObserver revision (Some proofDirectory)), cancellation)
                        match discharged with
                        | Error reason -> return session.Reject(bound, reason)
                        | Ok(sourceProof, reuse) ->
                            File.WriteAllText(Path.Combine(proofDirectory, "proof-reuse.json"), Core.JsonEncoding.pretty (Core.ProofReuse.reportJson reuse))
                            proofReuse <- Some reuse
                            let libraries = Set.ofList project.Options.LinkedLibraries
                            match backendContextWithCore tools solverObserver timing options project context libraries declaredCore (Core.ProjectInputs.archives snapshot) with
                            | Error reason -> return session.Reject(bound, reason)
                            | Ok backEndCtx ->
                                let request: Core.IncrementalBuild.Request =
                                    { Revision = revision; SourceProof = sourceProof; Target = context.TargetPlatform
                                      Context = backEndCtx }
                                return! session.BuildValidatedAsync(bound, request, (fun () -> Core.ProjectInputs.validateCurrent snapshot), cancellation)
        with
        | :? System.OperationCanceledException -> return session.Reject(ticket, "Project generation was canceled")
        | error -> return session.Reject(ticket, "Project generation refused: " + error.Message)
      })

    /// Reserve immediately before reading files when the caller did not already
    /// reserve before an edit. Hosts with an editor should use the ticket overload.
    member this.BuildAsync(cancellation: System.Threading.CancellationToken) =
        this.BuildAsync(this.Reserve("checking-disk-inputs"), cancellation)

    member _.RunCurrentAsync(arguments: string list, cancellation: System.Threading.CancellationToken) =
        session.RunValidatedAsync(arguments, (fun accepted ->
            match snapshots.TryGetValue accepted.SourceVersion with
            | true, snapshot -> Core.ProjectInputs.validateCurrent snapshot
            | _ -> Error "Current artifact has no checked project input receipt"), cancellation)

    member _.CloseAsync() =
        lock closeGate (fun () ->
            match closeTask with
            | Some closing -> closing
            | None ->
                stopArchiveWatch ()
                // Register the source owner's physical close before retiring
                // native ownership: its checker must finish before lease release.
                let sourceClose = session.OwnAsync(System.Threading.CancellationToken.None, fun _ -> task {
                    let! result = workspace.CloseAsync() |> observed
                    return result |> Result.mapError workspaceError
                })
                // Withdrawal cascades to every project tool before joining
                // compiler work that may itself be blocked on one of them.
                if ownsTools then tools.Seal()
                let toolClose =
                    if ownsTools then tools.RetireAsync() |> observed
                    else System.Threading.Tasks.Task.FromResult(Ok ())
                let nativeClose = session.CloseAsync()
                let closing: System.Threading.Tasks.Task = task {
                    let failures = System.Collections.Generic.List<exn>()
                    try do! ProjectLifetime.joinAsync sourceClose nativeClose
                    with error -> failures.Add error
                    let! closed = toolClose
                    match closed with Error error -> failures.Add(System.InvalidOperationException error) | Ok () -> ()
                    match failures.Count with
                    | 0 -> ()
                    | 1 -> System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failures[0]).Throw()
                    | _ -> raise (System.AggregateException("Project close failed.", failures))
                }
                closeTask <- Some closing
                closing)

    member this.BeginClose() = this.CloseAsync() |> ignore

    interface System.IDisposable with
        member this.Dispose() = this.CloseAsync().GetAwaiter().GetResult()

/// Read the same checked project/platform declarations for device operations.
/// Deployment itself always goes through compileProject --deploy and a fresh build.
let deviceProject projectPath action seconds =
    match runFrontEnd (Core.Timing.silent()) None None (Path.GetFullPath projectPath) |> Result.bind (requireCleanDiagnostics false) with
    | Error e -> eprintfn "%s" e; 1
    | Ok project when project.Options.TargetPlatform <> TargetPlatform.MCU ->
        eprintfn "Device commands require an MCU project; '%s' targets %s" projectPath (describeTargetPlatform project.Options.TargetPlatform)
        1
    | Ok project ->
        let output = Path.Combine(project.Options.ProjectDirectory, "targets", project.Options.OutputName |> Option.defaultValue project.Options.Name)
        match BackEnd.MCU.Target.resolve project.Options.ProjectPath project.CheckResult.Graph
              |> Result.bind (fun target -> BackEnd.MCU.Probe.device action seconds target output) with
        | Ok () -> 0
        | Error e -> eprintfn "Error: %s" e; 1
