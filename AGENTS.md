# Required compiler architecture

These are owner requirements for all work in this repository.

- CCS/Baker settles source semantics in the PSG through elaboration and saturation.
  Preserve nanopass ingredients/recipes, joint constraints, complete premises and
  the intermediate rewrite record.
- Alex is a passive witness of settled PSG facts, using the Huet zipper and
  Elements/Patterns/Witnesses. Do not add semantic analysis, recursive emission,
  post-witness repair, declaration hoisting, or MLIR-to-MLIR transforms to the
  middle end. Emit declarations at their settled scope directly.
- The only thing transferred to Alex is the PSG. Alex is its own project
  (`../Alex`) and Composer holds no middle-end source. CCS publishes one
  revision as a value of `Fidelity.PSG`. Composer, as orchestrator, obtains it
  and hands it to Alex (`src/Core/Witnessing.fs`). Alex opens no CCS namespace
  and calls no CCS function. If Alex needs a fact it cannot read, either the
  PSG is not fully elaborated and saturated, or Alex is duplicating Baker's
  work. There are no exceptions.
- Remove all custom MLIR plugins, their loaders, pass injection, environment
  discovery and compatibility dependencies. Do not restore deleted plugin
  repositories or retain a plugin until its callers are migrated.
- Target-specific MLIR/LLVM transformations belong to the backend. They realize
  settled source contracts; they do not recover missing source semantics.
- Compile and link Composer-generated LLVM through the canonical backend and
  direct LLD path, including in native tests. Never use Clang as the driver for
  generated LLVM IR or bitcode. Clang may compile independent C/C++ fixtures or
  libraries to objects for static archives; that is not Alex's responsibility.
- A failing gate never authorizes violating these boundaries. Expose the failure,
  repair the owning PSG contract and witness, and retain a discriminating test.
  Do not weaken an oracle to preserve an obsolete implementation.
- Use .NET for host/tooling automation. Do not introduce or run Python drivers.
- Report actual compiler revisions, scope, failures and unrun gates, including
  live `.fidproj` canary receipts (`CLEF_PHASE_TIMING=1`, allocation/projection
  counts, `cvc5` spawn counts, `Scale_1x`/`Scale_4x` slope, peak RSS, native
  exit) per [Pipeline Guardrails and Canary Budgets](https://forge.spkez.dev/FidelityFramework/Composer/wiki/Pipeline-Guardrails-and-Canary-Budgets).
  Synthetic micro-tests or a compiler build alone do not establish acceptance.
- Load `fidelity-clef-core-boundary` before editing compiler/lowering core,
  `fidelity-mlir-boundary` before touching Alex or backend legs, and
  `fidelity-blind-audit` before any audit or checkpoint sign-off. Keep solver
  dispatch batched (`ProofDispatch.fs`) and keep pure lowering free of
  `ConditionalWeakTable` and `System.Reflection` / `Microsoft.FSharp.Reflection`.

`build/WitnessArchitecture.targets` rejects plugin-loading references and any
source under `src/MiddleEnd` during every Composer compilation. The retired
middle-end rewrite entry points are rejected where Alex now resides, by
`../Alex/build/Boundary.targets`, which also rejects any reference from Alex to
the compiler service. `../Fidelity.PSG/build/Contract.targets` rejects the same
from the contract. These mechanical checks supplement architectural review;
changing names does not make a prohibited design acceptable.
