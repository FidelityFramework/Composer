# How incremental compilation works here

Changing one function should not make the compiler repeat every successful step for the whole program. Fidelity makes an admitted PSG revision the authority for bounded computation: its settled facts, premises, relationships and segmentation justify what later stages may retain. Confidence in incremental compilation comes from maintaining that graph integrity across edits. The current implementation demonstrates this for a small cohort of scalar functions; extending language coverage and aligning proof work with those changes are ongoing work.

## The graph carries the segmentation

Baker owns the interpretation of Clef source: elaboration, source semantics, numeric and ABI settlement, and proof premises. It also writes the segmentation facts into graph codata—the facts attached to the semantic graph. Publication copies the settled facts into a revision of `Fidelity.PSG`, the contract passed to consumers.

Alex reads that revision and composes settled facts through its Element/Pattern/Witness machinery. It does not infer missing source meaning or repair an incomplete contract. Composer orchestrates checking and its backend realizes the witnessed program through LLVM, native objects and linking.

MLIR and LLVM provide representation, verification, lowering and code-generation facilities. The source authority remains in the PSG. Preserved region identity, dependencies and premises make reuse justifiable; current witness and artifact checks establish the supported correspondence to the resulting program. Merely retaining a graph or obtaining a successful lowering would not establish that integrity.

```mermaid
flowchart LR
    S[Clef source] --> B[Baker: semantics, premises, segmentation]
    B --> P[Fidelity.PSG revision]
    P --> A[Alex: witness settled regions]
    A --> C[Composer backend: LLVM, objects, link]
    P --> Q[Current proof checks]
    C --> G[Artifact checks and current-generation admission]
    Q --> G
    G --> E[Accepted executable]
```

The reusable cohort currently consists of named, independent, capture-free scalar leaf functions, including settled comparisons of two matching IEEE real operands. Baker requires their exact offered source format; the region key retains the complete declared numeric core and platform interface. Real arithmetic, ordinary calls, storage and captured environments need further admission work. Shared or unsupported structure belongs to a common region. Source fingerprints and current portable content help identify reusable work; native cache keys also include target/backend settings, tool identities and compiler assemblies. Reused objects and bitcode are checked by content hash. An unchanged source fragment alone is insufficient.

## A small edit with observable reuse

The `04d_IncrementalScalarRegions` sample has two functions, `stable` and `changeable`, plus common program structure. The recorded project sequence produced:

| Build | Retained objects | Compiled objects | Program output |
|---|---|---|---|
| Cold | None | stable, changeable, common | `stable`, then `before` |
| Fresh check of unchanged source | stable, changeable | common | `stable`, then `before` |
| Change `changeable () = false` to `true` | stable | changeable, common | `stable`, then `after` |

All three executions exited successfully. The retained objects had identical paths and hashes; this was more than a reuse counter. The [dated snapshot](2026-09-30-snapshot.md#what-actually-reused) summarizes the evidence. Baker still checked the complete source, and each generation still received the full required proof checks.

## Retaining code and retaining proof are distinct

A compiled object represents a computation. Evidence for a claim depends on the premises that justify that claim. Those dependencies overlap, but need not have identical boundaries: a shared invariant may involve several computation regions, and a declaration or previously absent use may matter even when the rendered solver query does not change.

The saved 04d edit illustrates this distinction. It changed an object and the program's output, yet all 43 source and 43 MLIR solver query blocks remained unchanged. That is a concrete opportunity to avoid repeated solver work. Query equality alone does not establish that every supporting premise stayed valid.

Baker now owns a proof-dispatch inventory. The next model adds complete support coverage for each required obligation, classified as local to a region, shared across regions, global, or explicitly unclassified. An unclassified partition requires full checking; missing semantic premises remain pending. This support model is proposed, not an implemented proof cache. It must include typed values, ordering, membership, relevant absences, declarations and checking identities. Invalidated groups can be batched without requiring a solver process per claim.

## Toward interactive development

In the bounded [solver experiment](2026-09-30-snapshot.md#solver-wall-time), rechecking roughly 10% of claims reduced combined source/MLIR solver time by about 88% and 82% for two samples. The measurements exclude dependency tracking and cache validation. They support pursuing selective proof work; they do not predict whole-build latency or the cost of harder proofs.

Lattice could use current, progressively completed evidence for design-time feedback. Execution still needs all required current checks. Reserving an edit already withdraws the accepted executable; stale completion cannot restore it. A REPL that replaces running code also needs contracts for live state, retained callbacks and code retirement. Present project sessions do not establish those HMR transitions.

Complete Baker parity and F/C acceptance remain open, and LLVM code generation remains trusted without an instruction-equivalence theorem. The [proof-scope model](../Proof_Composition_Architecture.md#incremental-proof-scope--september-30-model) defines the intended alignment; the [snapshot](2026-09-30-snapshot.md) records how much has been demonstrated so far.
