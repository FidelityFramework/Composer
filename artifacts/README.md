# Portable Clef Compiler MLIR Bootstrap Artifacts

This directory tracks the **last valid, proof-verified portable MLIR** of the self-hosted `Composer` (`clef`) compiler so any developer or CI runner on Windows, Linux, or macOS can compile a native `clef` executable from scratch using only a system-provided LLVM/MLIR toolchain — zero `.NET`, zero pre-existing `clef` binary, and zero Clang driver.

## Contents

- **`clef.mlir.gz`** — Deterministically gzip-compressed portable MLIR (`memref`/`func`/`arith`/`scf`/`cf`/`index`/`vector` dialects, target-triple-free and OS-independent). Refreshed atomically on every valid `build.ps1` / `build.sh` build (never overwritten by failed or emergency builds).
- **`clef.mlir.sha256`** — SHA-256 integrity hashes for `clef.mlir.gz`, uncompressed `clef.mlir`, and (when fixed-point verified) the fixed-point compiler SHA-256.
- **`compile-mlir.ps1`** — PowerShell bootstrap script for Windows (`mlir-opt` → `mlir-translate` → Windows PE stub patch → `llc` or `LLVM-C.dll` → `lld-link`). Automatically delegates to `compile-mlir.sh` when invoked under `pwsh` on Linux/macOS.
- **`compile-mlir.sh`** — POSIX `bash` + `awk` bootstrap script for Linux (`x86_64` / `aarch64`) and macOS (`arm64` / `x86_64`) (`mlir-opt` → `mlir-translate` → POSIX stub patch → `llc` → `ld.lld` / `ld64.lld`).

## Quick Start

### Windows (PowerShell)

Requirements: user-provided LLVM/MLIR (`mlir-opt.exe`, `mlir-translate.exe`, `llc.exe` or `LLVM-C.dll`, `lld-link.exe`) + Windows 10/11 SDK (`kernel32.Lib`, `ucrt.lib`).

```powershell
# Auto-detect LLVM/MLIR from PATH, C:\Program Files\LLVM\bin, or %LOCALAPPDATA%\Composer\toolchains
pwsh -NoProfile -File artifacts\compile-mlir.ps1 -Dogfood -Install

# Or specify your own system LLVM/MLIR directory explicitly
pwsh -NoProfile -File artifacts\compile-mlir.ps1 -LlvmDir "C:\llvm\bin" -Dogfood
```

### Linux & macOS (Bash)

Requirements: user-provided LLVM/MLIR (`mlir-opt`, `mlir-translate`, `llc`, `ld.lld` on Linux or `ld64.lld`/`ld` on macOS) + libc dev (`libc6-dev` on Debian/Ubuntu or Xcode CLT on macOS).

```bash
# Auto-detect LLVM/MLIR from PATH, /usr/lib/llvm-*/bin, or Homebrew LLVM
./artifacts/compile-mlir.sh --dogfood --install

# Or specify your own system LLVM/MLIR directory explicitly
./artifacts/compile-mlir.sh --llvm-dir /usr/lib/llvm-22/bin --dogfood
```

## Dogfooding Fixed-Point Verification

Once bootstrapped and installed, run a full 3-stage fixed-point build (which also refreshes `artifacts/clef.mlir.gz`):

```powershell
pwsh -NoProfile -File build.ps1 -VerifyFixedPoint -Install
```

```bash
./build.sh --verify-fixed-point --install
```
