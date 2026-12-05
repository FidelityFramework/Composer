module Core.Types.Dialects

type MLIRDialect =
    | Standard | LLVM | Func | Arith | SCF
    | MemRef | Index | Affine | Builtin

/// Target platform — determines which compilation pipeline (backend) to use.
/// This is the orchestrator's vocabulary. Console vs freestanding, hosted vs
/// unikernel — those are deployment modes internal to each backend.
type TargetPlatform =
    | CPU           // General-purpose processor -> LLVM backend
    | FPGA          // Field-programmable gate array -> CIRCT backend
    | GPU           // Graphics/compute processor -> GPU backend
    | MCU           // Microcontroller -> MCU / LLVM backend
    | NPU           // Neural processing unit -> AIE backend
    | JSIR          // Managed JavaScript substrate -> JSIR backend
    | Library       // Pure library — substrate-neutral, no hardware affinity

/// Deployment mode — backend-internal concern from fidproj configuration.
/// Determines linker flags, runtime dependencies, entry point handling.
/// Does NOT affect pipeline selection.
type DeploymentMode =
    | Console       // Hosted executable startup
    | Freestanding  // Owned startup; runtime/library availability is declared separately
    | Embedded      // No OS, bare metal
    | Library       // Shared library (.so/.dll)

/// Declared process/runtime ABI model settled by platform/project configuration.
[<RequireQualifiedAccess>]
type RuntimeModel =
    | Freestanding
    | Libc
    | Win32
    | Embedded

module RuntimeModel =
    let tryParse (text: string) : RuntimeModel option =
        match text.Trim().ToLowerInvariant() with
        | "freestanding" -> Some RuntimeModel.Freestanding
        | "libc" | "glibc" | "musl" -> Some RuntimeModel.Libc
        | "win32" | "msvc" | "windows" -> Some RuntimeModel.Win32
        | "embedded" | "baremetal" | "bare-metal" -> Some RuntimeModel.Embedded
        | _ -> None
