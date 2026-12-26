# Composer

Composer is the self-hosted native compiler for [Clef](https://clef-lang.com/). The [compiler service](https://forge.brdpt.dev/FidelityFramework/clef) checks the source and publishes a program hypergraph. [Alex](https://forge.brdpt.dev/FidelityFramework/Alex) translates that graph into portable MLIR. Composer then lowers it for the selected target.

Use the `clef` command to [run an example](samples/README.md#run-a-sample). To build the compiler without an existing installation, start with the [portable MLIR bootstrap](artifacts/README.md).

## Specification & Proofs

- **Normative Specification:** [backend-lowering-architecture.md](https://forge.brdpt.dev/FidelityFramework/clef-lang-spec/src/branch/main/spec/backend-lowering-architecture.md) & [Clef language specification](https://clef-lang.com/spec/)
- **Mechanized Proofs:** `ClefSpec.EndToEnd.WorkspaceBridge`
- **Agent Rules:** [`AGENTS.md`](AGENTS.md) · **Contributor Tooling:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · **Licensing:** [`Commercial.md`](Commercial.md), [`PATENTS.md`](PATENTS.md)

## Build the compiler

```powershell
pwsh -NoProfile -File build.ps1 -VerifyFixedPoint -Install
```

The fixed-point check and the language specification CI are separate verification steps. See [AGENTS.md](AGENTS.md) for the required gates. Running them requires a compatible specification checkout with the referenced verification runners.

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
