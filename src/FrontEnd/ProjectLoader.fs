/// ProjectLoader - FrontEnd entry point
///
/// Clean public API: .fidproj path -> ClefCompilerService.ProjectService.ProjectCheckResult
module FrontEnd.ProjectLoader

open ClefCompilerService.ProjectService
open Core.Types.Dialects

let targetPlatformOf (substrate: ClefCompilerService.CompilerTypes.TargetSubstrate) : TargetPlatform =
    match substrate with
    | ClefCompilerService.CompilerTypes.TargetSubstrate.Cpu -> TargetPlatform.CPU
    | ClefCompilerService.CompilerTypes.TargetSubstrate.Fpga -> TargetPlatform.FPGA
    | ClefCompilerService.CompilerTypes.TargetSubstrate.Gpu -> TargetPlatform.GPU
    | ClefCompilerService.CompilerTypes.TargetSubstrate.Npu -> TargetPlatform.NPU
    | ClefCompilerService.CompilerTypes.TargetSubstrate.Mcu -> TargetPlatform.MCU
    | ClefCompilerService.CompilerTypes.TargetSubstrate.Jsir -> TargetPlatform.JSIR
    | ClefCompilerService.CompilerTypes.TargetSubstrate.Library -> TargetPlatform.Library

let deploymentModeOf (outputKind: string) : DeploymentMode =
    match outputKind.Trim().ToLowerInvariant() with
    | "freestanding" -> DeploymentMode.Freestanding
    | "embedded" -> DeploymentMode.Embedded
    | "library" | "lib" -> DeploymentMode.Library
    | _ -> DeploymentMode.Console

/// Load and type-check a Composer project directly onto `Fidelity.PHG.PhgRevision`.
let load (projectPath: string) : Result<ProjectCheckResult, string> =
    checkProjectWithManifest projectPath

/// Type-check and saturate already-captured `ResolvedProjectInputs` (zero duplicate disk I/O).
let checkResolved (resolved: ResolvedProjectInputs) : ProjectCheckResult =
    checkResolvedInputs resolved

/// Type-check and saturate already-captured `ResolvedProjectInputs` reusing a pooled `CompilerWorkspace`.
let checkResolvedPooled (ws: ClefCompilerService.NativeTypeChecker.CompilerWorkspace) (resolved: ResolvedProjectInputs) : ProjectCheckResult =
    checkResolvedInputsPooled ws resolved

/// Load with phase timing/observation callback support.
let internal loadWithPhaseSink (emit: string -> unit) (projectPath: string) : Result<ProjectCheckResult, string> =
    emit "FrontEnd.Resolve"
    let result = checkProjectWithManifest projectPath
    emit "FrontEnd.CheckAndSaturate"
    result
