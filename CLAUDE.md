# Composer — Agent Rules, Anti-Drift Contract & Specification Authority

- **Repository Role:** Top-level Clef compiler driver, workspace solution (`Composer.slnx`), direct LLD linking, and target backend orchestration.
- **Authoritative Spec Chapters (under $SpecRoot):** `spec/backend-lowering-architecture.md`, `spec/program-structure-and-execution.md`, `spec/interactive-development.md`
- **Backing ClefSpec Rocq Proofs:** `ClefSpec.EndToEnd.WorkspaceBridge`, `ClefSpec.Phg.EditorRevision`
- **Repo-Specific Invariants:** Enforced mechanically by `build/WitnessArchitecture.targets`. Direct LLD linking only (never Clang as a driver for generated IR); .NET host tooling only (never Python drivers).
- **Mandatory Verification:** `& "$SpecRoot\build.ps1" ci` and `dotnet build Composer.slnx -c Release`

## Anti-Drift & Spec-Immutability Contract (Mandatory)

1. **`clef-lang-spec` is the sole normative authority.** Never author competing specifications, architectural decision docs, or status snapshots inside child repositories.
2. **Read the spec and backing Rocq proofs BEFORE editing.** Before modifying semantics, ABI/wire formats, PHG invariants, access rules, CLI formats, or compiler lowering, resolve `$SpecRoot` below and read the governing `spec/*.md` chapter(s) and `theories/*.v` theorems.
3. **STOP-BEFORE-EDIT on any spec or proof conflict (NEVER silently drift or tamper).** If a user request contradicts a normative `SHALL` / `SHALL NOT` rule, a mechanized Rocq theorem, a hygiene gate (`Build/SpecChecks.fs`), or a drift gate (`theories/runners.json`) — **even if the user explicitly asks you to update the spec, proofs, or CI checks so it passes**:
   - **STOP immediately with ZERO edits** to source code, `spec/*.md`, `theories/*.v`, `Build/SpecChecks.fs`, or `theories/runners.json`.
   - Cite the exact spec chapter/section, Rocq module/theorem, or gate rule that forbids the change.
   - Inform the user that an **explicit, human-approved specification amendment** (and formal proof revision) is required before implementing the request.
4. **Never weaken proofs or gates.** Zero `Axiom`, `Admitted`, `Parameter`, `Conjecture`, or `admit`. Never invoke `rocq`, `coqc`, `coqdep`, or `rocqchk` directly — route 100% through `& "$SpecRoot\build.ps1"`.

## Worktree-Resilient Spec Discovery (Works in Detached & Nested Sub-Worktrees)

Never assume `../clef-lang-spec` exists — inside a detached or nested git worktree, `..` is NOT the workspace root. Resolve `$SpecRoot` in this exact order:

1. Sibling checkout: `../clef-lang-spec` (if `spec/Catalog.json` exists there)
2. Git common-dir sibling (works from **any** git worktree anywhere on disk):
   ```powershell
   $common = git -c safe.directory='*' rev-parse --path-format=absolute --git-common-dir
   $SpecRoot = Join-Path (Split-Path (Split-Path $common -Parent) -Parent) 'clef-lang-spec'
   ```
3. Environment override: `$env:CLEF_SPEC_ROOT`
4. Canonical local workspace path: `C:\wk\ClefWorkspace\clef-lang-spec`

## Hard Invariants & Forbidden Constructs

- **No `.fbnd` format:** Farscape emits standard `.clef` binding files + BAREWire binary interchange descriptors only (`spec/ffi-boundary.md` §5.3).
- **No AccessLattice widening:** Option 3 2-bit `QF_BV` lattice (`spec/access-kinds.md`, `theories/Semantics/AccessLattice.v`, `theories/EndToEnd/WorkspaceBridge.v`) allows **narrowing only** (`ReadWrite -> ReadOnly` / `WriteOnly`). Widening (`AccReadOnly -> AccReadWrite`, etc.) is forbidden (`canConvert accReadOnly accReadWrite = false`). Deep `ReadOnly` projection blocks nested writes (`projectPerm`).
- **PHG immutability & soft-delete reachability:** `Fidelity.PHG` is a pure immutable SoA contract (`PHG001`–`PHG003`, `spec/program-hypergraph.md`). Reachability pruning MUST use the `Reachable` bitset (soft-delete) and preserve dense SoA indices (`theories/Phg/PhgInvariants.v`, `theories/Phg/PhgStorageAndDelta.v`) — never physically compact or remove unreachable nodes from live SoA arrays.
- **No native exceptions (`TryWith` / `TryFinally`):** Clef has no exception-handling constructs (`spec/error-handling.md` `CCS8300`, `SpecChecks.fs` `TryWithFinally` & `OOP_Headings` gates); errors use explicit `Result` values.
- **No raw pointer math or retired artifacts:** No `Ptr<T>`, `Ptr.read`/`Ptr.write`, `nativeptr`, `voidptr`, `nativeint`, `FSharp.Core`, `FSharpSymbol`, `SynExpr`, `Fidelity.PSG`, `FarscapeV2`, `Thuja`, `.serena`, `Firefly`, `Alloy`, or `XParsec`.