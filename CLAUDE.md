# Composer Compiler - Agent Context

## Architecture Overview (Clean-Slate PHG Pipeline)

Composer compiles Clef source and `.fidproj` manifests directly through the standalone
`ClefArena` + `Fidelity.PHG` + `ClefCompilerService` + `Fidelity.PHG.Mlir` pipeline
(zero `Clef.Compiler.Service`, zero `Fidelity.PSG`, zero `Alex`, zero `XParsec`, zero `Argu`):

```text
Clef source + .fidproj inputs (Core.ProjectInputs.capture -> ResolvedProjectInputs)
  -> ClefArena (AVX2 lexer/parser -> flat ParseArena)
  -> ClefCompilerService + Fidelity.PHG (HM/NTU typecheck + S1-S8 saturation + B1-B5 behavioral lowering)
  -> Side 1 proof discharge (Core.ProofDispatch -> reachable-only SMT-LIB2 -> cvc5-1.3.0)
  -> Single-pass passive flattening (Fidelity.PHG.Mlir -> portable 07_output.mlir, zero llvm.*)
  -> Side 2 correspondence gate ("Check first, then transform": ALEX004 + clef.obligations <-> SMT)
  -> Selected backend realization (LLVM: overlapped mlir-opt | mlir-translate -> LLVM-C.dll -> lld-link/ld.lld; MCU / CIRCT / AIE / GPU)
```

### Golden Rules

1. **Baker/PHG settles; `Fidelity.PHG.Mlir` witnesses passively.** Do not reconstruct source
   semantics, captures, layout, or proof premises below the witness boundary.
2. **Never create an alternate emitter to bypass portable MLIR.** `07_output.mlir` MUST stay
   100% portable (`0` `llvm.*` / `!llvm` ops, enforced by `ALEX004` and `ARCH001`–`ARCH003` in
   `build/WitnessArchitecture.targets`).
3. **Create commits or push only when the user authorizes a checkpoint.** Verify the
   coordinated change first and follow the requested commit scope and message format.
4. **Fix the owning stage.** Trace defects to the first owning pass (`ClefArena`,
   `Fidelity.PHG`, `ClefCompilerService`, `Fidelity.PHG.Mlir`, or backend realization) rather
   than patching symptoms downstream.

### Layer Separation

| Layer | Does | Does NOT |
|---|---|---|
| `ClefArena` + `ClefCompilerService` | Parse/check Clef, resolve `.fidproj` closures, saturate `Fidelity.PHG` types/ranges/measures/layouts/callables/obligations. | Delegate Clef semantics to FCS or the CLR. |
| `Core.ProofDispatch` | Emit reachable-only SMT-LIB2 and settle `cvc5-1.3.0` verdicts above the witness boundary (`unsat` elides `cf.assert`, `sat` retains it, `Violated` refuses). | Rewrite MLIR after witnessing or emit unreachable platform obligations. |
| `Fidelity.PHG.Mlir` (`Core.Witnessing`) | Flatten settled `PhgRevision` once into portable MLIR + `clef.obligations` + `FPHGIDX4` catalog. | Emit `llvm.*` dialect ops or invent semantic analyses. |
| Backends (`BackEnd/LLVM`, `MCU`, `CIRCT`, `AIE`, `GPU`) | Validate `Catalog` + `ALEX004` before lowering, then realize target binary/image via stock MLIR/LLVM/LLD/BAREWire tools. | Bypass correspondence checks or mutate `07_output.mlir`. |
| Host / Editor (`CCS.Editor`, `Lattice.Server`, `Core.BuildDaemon`) | Pool workspaces, pre-warm `LLVM-C.dll` + persistent `cvc5-1.3.0`, serve incremental checks & builds. | Maintain a second semantic checker or emitter. |

## Key Files

| File | Purpose |
|---|---|
| `src/Composer.fsproj` | Zero-NuGet, NativeAOT-compatible compiler executable. |
| `src/Core/ProjectInputs.fs` | Deterministic SHA-256 input snapshot carrying in-memory `ResolvedProjectInputs`. |
| `src/Core/CompilationOrchestrator.fs` | End-to-end orchestration + `WarmCompilationSession` pooling. |
| `src/Core/ProofDispatch.fs` | Side 1 reachable-only `cvc5-1.3.0` dispatch & verdict settlement. |
| `src/Core/Witnessing.fs` & `Core/WitnessArtifacts.fs` | Single-pass flattening + Side 2 *"check first, then transform"* gate. |
| `src/Core/BuildDaemon.fs` | Warm resident Named Pipe build daemon (`composer daemon start\|run\|stop\|status`). |
| `src/BackEnd/LLVM/` | Overlapped `mlir-opt \| mlir-translate`, target runtime shims, in-process `LLVM-C.dll` + LLD linking. |
| `src/BackEnd/MCU/` | BAREWire hardware descriptors, Cortex-M / Xtensa layout & image verification. |
| `src/CCS.Editor/` & `src/Lattice.Server/` | Editor snapshot/hover/proof projection and LSP JSON-RPC server. |
| `build/WitnessArchitecture.targets` | Compile-time `ARCH001`–`ARCH003` boundary enforcement. |

## Build, NativeAOT & Test

Build `src/Composer.fsproj` directly for full Release optimization of external `ProjectReference`s:

```powershell
# Release JIT build
dotnet build src/Composer.fsproj -c Release

# Standalone NativeAOT build (~8.2 MB, zero NuGet deps)
dotnet publish src/Composer.fsproj -c Release -p:PublishAot=true -o .artifacts/aot

# Warm daemon + compile
.artifacts/aot/Composer.exe daemon start
.artifacts/aot/Composer.exe compile samples/console/FidelityHelloWorld/01_HelloWorldDirect/HelloWorld.fidproj --timing
.artifacts/aot/Composer.exe daemon stop
```

Key test suites under `tests/`:
- `tests/PhgWitness.Tests` (`dotnet test`) — `ALEX004`, two-sided `clef.obligations` correspondence, `Violated` refusal, `WarmCompilationSession` determinism.
- `tests/WindowsTarget.Tests` (`dotnet test`) — `WindowsLink`, `PeArtifact`, end-to-end zero-CRT Windows PE compilation & native execution.
- `tests/CCS.Editor.Tests` (`dotnet run`) — `EditorSession`, volatile edits/repair, `ProofTaskOwnership`, `FidelityJsonFormatter` / `StreamJsonRpc`.
- `tests/PlatformCatalog` & `tests/PlatformComposition` (`dotnet run`) — `.fidproj` catalog resolution, diamond dedup, cycle rejection.
- `tests/RocqTooling.Tests`, `tests/EspImage`, `tests/XtensaLayout`, `tests/IOMap`, `tests/MCU`, `tests/CortexMTargets`, `tests/DeviceAccess`.

### Intermediate Artifacts (`-k`)

| Artifact | Stage |
|---|---|
| `05_device_access.json` | PHG settled device-access / obligation ledger. |
| `05_revision.fphg` | Zero-copy `FPHGIDX4` binary revision image. |
| `06a_obligations.smt2` / `06b_cvc5_verdicts.txt` | Side 1 reachable SMT-LIB2 queries and `cvc5-1.3.0` verdicts. |
| `07_output.mlir` / `10_output.mlir` | Pure portable witnessed MLIR (`0` `llvm.*` ops, `{clef.obligations = [...]}`). |
| `09_obligations.smt2` | Side 2 obligation correspondence carrier. |
| `08_output.ll` | Lowered target LLVM IR (strictly below the witness boundary). |
| `11_artifact_receipt.json` | Final binary SHA-256 + correspondence receipt. |
