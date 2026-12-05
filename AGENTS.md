# Composer — Agent Rules Redirect

All normative architecture rules, language specifications, and mechanized Rocq proofs are governed centrally by:

- **Workspace Agent Rules:** [`../AGENTS.md`](../AGENTS.md)
- **Primary Specification:** [`../clef-lang-spec/spec/backend-lowering-architecture.md`](../clef-lang-spec/spec/backend-lowering-architecture.md)
- **Backing ClefSpec Proofs:** `ClefSpec.EndToEnd.WorkspaceBridge`
- **Central Verification & Fuzzing:** `& C:\wk\ClefWorkspace\clef-lang-spec\build.ps1 ci` and `build.ps1 runners run`

> Enforced mechanically by `build/WitnessArchitecture.targets`.
> Do **not** add competing architectural specs here or invoke ocq/coqc/coqdep/ocqchk directly; transpose proofs into clef-lang-spec per the clef-spec-proofs skill.