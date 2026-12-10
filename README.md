# Composer

Clef native compiler orchestrator and target backend pathways (LLVM with direct LLD, CIRCT, MLIR-AIE, GPU, MCU, JSIR). Composer obtains a settled Fidelity.PHG revision from clef, invokes passive Alex witnessing, and lowers portable MLIR mechanically for the selected target.

## Specification & Proofs

- **Normative Specification:** [`../clef-lang-spec/spec/backend-lowering-architecture.md`](../clef-lang-spec/spec/backend-lowering-architecture.md) & [`../clef-lang-spec/spec/Catalog.json`](../clef-lang-spec/spec/Catalog.json)
- **Mechanized Proofs:** `ClefSpec.EndToEnd.WorkspaceBridge` ([`../clef-lang-spec/theories/`](../clef-lang-spec/theories/))
- **Agent Rules:** [`AGENTS.md`](AGENTS.md) · **Contributor Tooling:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **Licensing:** [`Commercial.md`](Commercial.md), [`PATENTS.md`](PATENTS.md)

## Build & Verify

```powershell
pwsh -NoProfile -File build.ps1 -VerifyFixedPoint -Install
& ..\clef-lang-spec\build.ps1 ci
```

## Cross-Platform Bootstrap from Portable MLIR (`artifacts/`)

Every valid `build.ps1` / `build.sh` run atomically refreshes the tracked last-valid portable compiler MLIR in [`artifacts/clef.mlir.gz`](artifacts/clef.mlir.gz) (with [`artifacts/clef.mlir.sha256`](artifacts/clef.mlir.sha256)). Bootstrap and dogfood on any machine with a system LLVM/MLIR toolchain — zero pre-existing `clef` binary required:

```powershell
# Windows (uses user-provided LLVM/MLIR or local Composer toolchain + lld-link)
pwsh -NoProfile -File artifacts\compile-mlir.ps1 -Dogfood -Install
```

```bash
# Linux / macOS (uses system LLVM/MLIR + ld.lld / ld64.lld)
./artifacts/compile-mlir.sh --dogfood --install
```

See [`artifacts/README.md`](artifacts/README.md) for `--llvm-dir`, `--mlir-dir`, optimization flags, and toolchain paths.