/// Pipeline Types - Backend abstraction for multi-target compilation
///
/// A backend is a function value: portable PHG-witnessed MLIR + context -> artifact.
/// Each target provides its own backend. The orchestrator composes and runs the
/// pipeline without knowing which backend it is.
module Core.Types.Pipeline

open Fidelity.PHG.PhgRevision
open Core.Types.Dialects
open Core.Types.WitnessArtifacts

/// The exact portable witnessed MLIR and its PHG correspondence catalog travel together.
/// Zero `Alex.MLIROp` AST, zero `Fidelity.PSG`, zero `llvm.*` ops above target realization.
[<NoEquality; NoComparison>]
type BackEndInput = {
    PortableMlir: byte[]
    ObligationsSmt2: byte[] option
    PointerBits: int
    ModuleName: string
    UsesStdout: bool
    Revision: PhgRevision
    Catalog: Catalog option
} with
    member this.PortableText : string =
        System.Text.Encoding.UTF8.GetString(this.PortableMlir)

/// Result of a backend compilation pass
type BackEndArtifact =
    | NativeBinary of path: string
    | Verilog of path: string
    | Xclbin of xclbinPath: string * instsPath: string
    | GpuCodeObject of path: string
    | JavaScriptModule of path: string
    | IntermediateOnly of format: string

/// The two accepted address-table Cortex-M image contracts.
[<RequireQualifiedAccess>]
type CortexMProfile =
    | CortexM33SoftFloat
    | Stm32H747HardFloat

/// Resolved declarations for Cortex-M MCU image targets (BAREWire hardware descriptors).
type EmbeddedTarget = {
    PlatformId: string
    Profile: CortexMProfile
    Image: BAREWire.Hardware.CortexMImageDescriptor
    Vectors: BAREWire.Hardware.StructDescriptor
    Flash: BAREWire.Platform.MemorySpace
    Ram: BAREWire.Platform.MemorySpace
    StartupSource: string
    ProvidedLibraries: Set<string>
    VectorHandlers: Map<int, string>
    RecoveryDirectory: string
    ToolDirectory: string option
    ProbeLibrary: string option
    WatchSymbols: Map<string, int>
}

/// Resolved declarations for the ROM-loaded Xtensa image path (BAREWire hardware descriptors).
type XtensaTarget = {
    PlatformId: string
    Image: BAREWire.Hardware.XtensaImageDescriptor
    Vectors: BAREWire.Hardware.StructDescriptor
    Sram0: BAREWire.Platform.MemorySpace
    Sram1: BAREWire.Platform.MemorySpace
    Sram1DataBase: int64
    DataLimit: int64
    Sram2: BAREWire.Platform.MemorySpace
    FlashStore: BAREWire.Platform.MemorySpace
    StartupSource: string
    ProvidedLibraries: Set<string>
    VectorEntries: Map<string, string>
    RecoveryDirectory: string
    ToolDirectory: string option
    Cpu: string option
    Features: string list
}

/// One explicitly selected archive, shared by input freshness and native linking.
type NativeArchiveInput = { Library: string; Path: string; Sha256: string }

/// Explicit target link inputs. Format recipes reject inapplicable options;
/// cross links never search host libraries.
type NativeLinkOptions = {
    Sysroot: string option
    LibraryPaths: string list
    StartFiles: string list
    EndFiles: string list
    DynamicLinker: string option
    LinkerScript: string option
    Archives: NativeArchiveInput list
} with
    static member Empty =
        { Sysroot = None; LibraryPaths = []; StartFiles = []; EndFiles = []
          DynamicLinker = None; LinkerScript = None; Archives = [] }

/// Context passed to a backend for compilation.
type BackEndContext = {
    NativeTools: Composer.Hosting.ToolOwner
    SolverObserver: Core.Observation.SolverSpawnObserver
    Timing: Core.Timing.TimingSession
    OutputPath: string
    IntermediatesDir: string option
    TargetTripleOverride: string option
    TargetPointerBits: int option
    TargetCpu: string option
    PlatformOS: string option
    RuntimeModel: RuntimeModel option
    DeploymentMode: DeploymentMode
    EmitIntermediateOnly: bool
    ExternLibraries: Set<string>
    NativeLink: NativeLinkOptions
    EmbeddedTarget: EmbeddedTarget option
    XtensaTarget: XtensaTarget option
    Deploy: bool
}

/// A backend compiles portable witnessed MLIR to a target artifact.
type BackEnd = {
    Name: string
    Compile: BackEndInput -> BackEndContext -> Result<BackEndArtifact, string>
}

/// All target pipelines validate two-sided portable witness correspondence before target
/// realization transforms operations or writes target files (*"Check first, then transform"*).
module WitnessedInput =
    let validate (input: BackEndInput) : Result<unit, string> =
        Core.WitnessArtifacts.validateForBackend input.PortableMlir input.Catalog
        |> Result.bind (fun _ ->
            Core.WitnessArtifacts.validateSourceReadiness input.Revision
            |> Result.bind (fun () ->
                Fidelity.PHG.Mlir.PhgMlirEmitter.verifyObligationCorrespondence
                    input.Revision input.PortableMlir input.ObligationsSmt2
                |> Result.map ignore))

    let compileWithBoundary admission implementation input context =
        validate input
        |> Result.bind (fun () -> admission input context)
        |> Result.bind (fun () -> implementation input context)

    let compile implementation input context =
        compileWithBoundary (fun _ _ -> Ok ()) implementation input context
