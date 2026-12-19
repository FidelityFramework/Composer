# Composer — Agent Rules, Anti-Drift Contract & Specification Authority

- **Repository Role:** Pure-Clef top-level compiler driver, self-hosting orchestration (`src/Composer.fidproj`, `src/Composer.Hosting/Composer.Hosting.fidproj`), direct LLD linking (`src/BackEnd/LLVM/`), and target backends (`LLVM`, `JSIR`, `GPU`, `AIE`, `CIRCT`), plus end-to-end R2G/Red-Team test suites (`tests/`), modernized samples (`samples/`), and portable bootstrap MLIR artifact (`artifacts/clef.mlir.{gz,sha256}`).
- **Governing Spec Chapters (under `$SpecRoot`):** `spec/01-program-structure.md`, `spec/08-modules.md`, `spec/09-representation.md`, `spec/diagnostics-catalog.md`, `spine/FORMAT.md` §9 (`@spec-*` traceability).
- **Embedded Skill:** `.agents/skills/clef-proofkernel-dev/SKILL.md` — **mandatory read** before modifying driver, backend, or compiler orchestration passes (9 Cardinal Sins, Red-to-Green + Red-Team loops, 3-stage fixed point).
- **Repo-Specific Invariants:**
  - Direct LLD linking only (never Clang as a driver for generated IR); keep `LLVMCodeGenLevelNone` and zero opaque LLVM optimization/LTO flags (`NoOpaqueLlvmOptOrLto` in `extraction-drift-gate`).
  - Keep `build.ps1 -VerifyFixedPoint -Install` proving `Stage2 === Stage3` SHA-256 and updating `artifacts/clef.mlir.{gz,sha256}`.
  - Never combine `-EmergencyPreliminaryBootstrap` with `-Install` or `-VerifyFixedPoint` (requires explicit `CLEF_HUMAN_AUTHORIZED_BOOTSTRAP=1`).
- **Mandatory Verification:**
  - Fast check: `clef compile src/Composer.fidproj --check-only --analysis --no-cache` (`check: OK`, `0 violated`, `sat: 0`)
  - 3-stage fixed point: `.\build.ps1 -VerifyFixedPoint -Install`
  - Suites & runners: `tests/test_diagnostics_e2e.ps1`, `tests/test_spine_gaps_r2g.ps1`, `& "$SpecRoot\build.ps1" ci`, `& "$SpecRoot\build.ps1" runners run --name extraction-drift-gate`, `& "$SpecRoot\build.ps1" runners run --name composer-selfhost-fixedpoint`, `composer-samples-gate`, `composer-jsir-e2e`, `composer-cpu-vs-jsir-diff`, and `dotnet fsi --nologo --exec "$SpecRoot\scripts\trace-impl.fsx" -- --require-pins`.

## Critical Workspace Rules (Self-Contained)

1. **Anti-Drift & STOP-BEFORE-EDIT:** `$SpecRoot` (`clef-lang-spec`) is the sole normative authority. Read governing `spec/*.md` & `spine/NNNN-*.md` BEFORE editing. If any request contradicts a normative `SHALL`/`SHALL NOT` rule, Rocq theorem, or CI/drift gate, **STOP with ZERO edits**, cite the exact rule/gate, and require explicit human spec approval.
2. **Worktree-Resilient `$SpecRoot` Discovery:** Resolve in order: (1) `../clef-lang-spec` (if `spec/Catalog.json` exists), (2) git common-dir sibling (`$common = git -c safe.directory='*' rev-parse --path-format=absolute --git-common-dir`; `Join-Path (Split-Path (Split-Path $common -Parent) -Parent) 'clef-lang-spec'`), (3) `$env:CLEF_SPEC_ROOT`, (4) `C:\wk\ClefWorkspace\clef-lang-spec`.
3. **Proof-First & Traceability:** Attach inline Clef `require`/`ensure`/`decreases` contracts directly to runtime functions; never weaken ProofKernel or tests. New post-hoc Rocq `.v` authoring is opt-in only, and never call `rocq`/`coqc`/`rocqchk` directly. Keep `/// @spec-rule:` / `/// @spec-diag:` `@NNNN` pins accurate.
4. **Hard Invariants:** Native RFC 0008 syntax (no retired attributes `CCS0040`, no literal tab whitespace `CLEF2009`); no `AccessLattice` widening (`CCS8022`); no `.fbnd` format; PHG immutability & soft-delete `Reachable` bitset (`PHG001`–`PHG003`); no native exceptions (`try..with`/`try..finally`, `CCS8300`); no raw pointer math (`Ptr<T>`, `nativeptr`, `voidptr`, `nativeint`) or retired artifacts (`FSharp.Core`, `FSharpSymbol`, `SynExpr`, `Fidelity.PSG`, `FarscapeV2`, `Thuja`, `.serena`, `Firefly`, `Alloy`, `XParsec`).
5. **Keep `AGENTS.md` and `CLAUDE.md` byte-identical.**
