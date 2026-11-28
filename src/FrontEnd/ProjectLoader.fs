/// ProjectLoader - FrontEnd entry point
///
/// Clean public API: .fidproj path → PSG + PlatformContext
/// Wraps CCS project loading and type checking
module FrontEnd.ProjectLoader

open Clef.Compiler.Project

// ═══════════════════════════════════════════════════════════════════════════
// PUBLIC API
// ═══════════════════════════════════════════════════════════════════════════

/// Load and type-check a Composer project
/// This is the single entry point for the FrontEnd
let load (projectPath: string) : Result<ProjectCheckResult, string> =
    ProjectChecker.checkProject projectPath

let internal loadWithPhaseSink emit (projectPath: string) : Result<ProjectCheckResult, string> =
    ProjectChecker.checkProjectWithPhaseSink emit projectPath

/// Zone B host adapter: hand the Zone A driver an observation port so the host
/// can count driver-path projections without the core measuring itself.
let internal loadWithObservationPort port (projectPath: string) : Result<ProjectCheckResult, string> =
    ProjectChecker.checkProjectWithObservationPort port projectPath

let internal loadWithObservationPortAndFailures onFailure port (projectPath: string) : Result<ProjectCheckResult, string> =
    ProjectChecker.checkProjectWithObservationPortAndFailures onFailure port projectPath

let internal loadWithPhaseSinkAndObservationPort emit port (projectPath: string) : Result<ProjectCheckResult, string> =
    ProjectChecker.checkProjectWithPhaseSinkAndObservationPort emit port projectPath

let internal loadWithPhaseSinkAndObservationPortAndFailures emit onFailure port (projectPath: string) : Result<ProjectCheckResult, string> =
    ProjectChecker.checkProjectWithPhaseSinkAndObservationPortAndFailures emit onFailure port projectPath
