# Composer

Clef native compiler orchestrator and target backend pathways (LLVM with direct LLD, CIRCT, MLIR-AIE, GPU, MCU, JSIR). Composer obtains a settled Fidelity.PHG revision from clef, invokes passive Alex witnessing, and lowers portable MLIR mechanically for the selected target.

## Specification & Proofs

- **Normative Specification:** [`../clef-lang-spec/spec/backend-lowering-architecture.md`](../clef-lang-spec/spec/backend-lowering-architecture.md) & [`../clef-lang-spec/spec/Catalog.json`](../clef-lang-spec/spec/Catalog.json)
- **Mechanized Proofs:** `ClefSpec.EndToEnd.WorkspaceBridge` ([`../clef-lang-spec/theories/`](../clef-lang-spec/theories/))
- **Agent Rules:** [`AGENTS.md`](AGENTS.md) · **Contributor Tooling:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **Licensing:** [`Commercial.md`](Commercial.md), [`PATENTS.md`](PATENTS.md)

## Build & Verify

```powershell
dotnet build src/Composer.fsproj -p:FSharpCoreImplicitPackageVersion=10.1.401
& ..\clef-lang-spec\build.ps1 ci
```