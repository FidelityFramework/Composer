# Independent assessment: the Fidelity.PSG component boundary

Written 2026-09-27 for the owner and the implementer, against the rewritten
[C/F checkpoint](C_F_Checkpoint_2026-09-26.md) and the revisions below.
This replaces the previous assessment in this file. The previous assessment,
including its inventory of the earlier Alex implementation, remains in Git at
Composer `a17795b` and its ancestors. Its finding counts are not counts of the
present implementation.

## 1. Verdict

**The audit standard is agreement between completion claims, implementation
and evidence, at the exact scope claimed.** An accurately reported unfinished
capability is a correct account of the work. An expected error when a required
condition is absent is evidence that validation works. Neither establishes an
incorrect completion claim. An audit discrepancy occurs when the implementation
or evidence does not support what the document says is complete.

**The extraction establishes a real compiler/component boundary. It does not
establish a completely frozen revision or a passive Alex implementation yet.**

The central improvement is substantive. Alex is independently compiled, its
current project has no compiler-service reference, and its readers use
`Fidelity.PSG` values. Published nodes carry frozen `TypeIdentity` values rather
than checker `TypeParam` cells. The revision replaces lazy graph fields and the
live `PlatformContext` with stored values. Composer
coordinates publication, witnessing, proof dispatch and backend work. This
addresses the former direct dependence on compiler analysis rather than merely
renaming its entry points.

The new checkpoint also explicitly records publication-time analysis and the
remaining Alex decisions as debt. That is a necessary correction to the earlier
account, which overstated several removals.

There are still material defects at the new boundary:

- A revision contains mutable arrays shared with the compiler. Its contents can
  change after publication.
- The exported edge set omits metadata-only specialization rewrite history.
- Alex still receives a target selector and additional link requirements
  outside the revision.
- Publication still computes facts, and existing Patterns, traversal and
  serialization still make decisions that the owner assigns to Baker or the
  backend.
- Passing component tests do not establish successful production-entry
  witnessing, complete preservation of earlier retraction assertions, or a
  complete compiler pipeline.

The extraction is an effective foundation for the remaining reimplementation.
It must not be described as completion of that reimplementation.

### Reconciliation of claims and evidence

| Claim or recorded state | Evidence found | Audit conclusion |
| --- | --- | --- |
| Alex is separately compiled and its current project does not reference CCS | Current project references and revision readers substantiate this | Completed at the stated scope. |
| Checker type cells have been removed from the published node types | Nodes carry `TypeIdentity`; live checker cells no longer cross | Completed at the stated scope. |
| The whole revision is immutable | Literal and writable-reservation arrays remain mutable and are shared with the producer | Claim exceeds implementation; A01 identifies the exact gap. |
| The revision preserves every required graph fact and intermediate record | The edge inventory is copied, but metadata-only specialization history is omitted | Edge-transfer claim holds; complete-preservation claim needs qualification, A02. The design document already records general rewrite-history debt. |
| Alex receives the revision and nothing else that determines witnessing | `Request.Target` also determines witness behavior and target admission | Claim exceeds implementation; A03. |
| Publication computations and Alex decisions remain to be moved or deleted | Current code contains the documented computations and decisions | Accurately disclosed open work; A04–A06 substantiate its location and scope. |
| Unsupported memory operations cause an error before the final executable can be produced | `ArtifactProof.prepare` reports the error before linking or generating the Rocq file | The check is functioning as intended. Implementing the missing artifact-proof contracts is separate future work. |
| Alex has 217 passing component cases; valid complete fixtures and public-entry expansion remain unfinished | Recorded TRX and test source agree | Accurate at component scope; A07 explains what is and is not established. |
| Some old assertion families and stale-duplicate checks remain uncovered | Test-port documents disclose them; current tests confirm the limits | Accurately disclosed coverage debt; A08 records the missing oracles. |
| Build checks make every forbidden assembly reference impossible | Checks cover source spellings and project references, not all resolved reference forms | Enforcement claim needs qualification; A09. Current projects still satisfy the checked boundary. |
| All ten Composer failures stop in CCS | Eight do; two reach Alex and report correspondence errors | Reporting discrepancy; A10. |
| Stable identities, binary transport and incremental artifact reuse are future work | Current implementation and design documents agree | Accurate open work, not a failed claim of implementation. |

The remaining-work inventory below records technical dependencies and useful
error conditions. Its size is not a measure of whether the implementer reported
the work honestly or whether the new infrastructure is functioning correctly.

## 2. Authority, revisions and method

The governing rule is the owner's current
[clef instructions](../../clef/AGENTS.md): the graph leaves CCS in one place and
one form, a `Fidelity.PSG` revision assembled in
`src/Compiler/PSGSaturation/Publication`. Publication copies Baker-written rows.
A computation moved into publication remains work owed to a Baker recipe.
Readers must not call the compiler assembly.

The [Alex instructions](../../Alex/AGENTS.md) require passive
Elements/Patterns/Witnesses, errors for missing facts, derived value identities
and no compiler dependency. The [contract instructions](../../Fidelity.PSG/AGENTS.md)
require immutable types. The
[Composer instructions](../AGENTS.md) place orchestration and target realization
outside Alex.

These requirements agree with the design oracles:

- [M-01 operation/pathway admission](PRDs/M-01-DialectAdmission.md): preserve the
  full expression, selected profile, complete premises and correlated evidence.
- [C-series acceptance](PRDs/C-Series-Acceptance.md): a component pass does not
  establish source-to-artifact semantic acceptance.
- [Backend lowering architecture](../../clef-lang-spec/spec/backend-lowering-architecture.md):
  portable witnessing and target commitment have different owners.
- [Program Hypergraph](../../clef-lang-spec/spec/program-hypergraph.md), sections
  3–5.1: retain ordered participants, complete dependencies, rewrite
  correspondence and revision authorization.
- [Baker Saturation Engine](../../clef-lang-site/hugo/content/docs/internals/pipeline/baker-saturation-engine.md)
  and [Nanopass Navigation](../../clef-lang-site/hugo/content/docs/internals/concepts/nanopass-navigation.md):
  Ingredients and Recipes establish executable structure and its joint facts
  before passive witnessing.
- [Weaving the Braid](../../clef-lang-site/hugo/content/blog/weaving-the-braid.md):
  an obligation, its discharge and preservation of its premises are distinct
  claims.

### Audited revisions

| Repository | Revision |
| --- | --- |
| clef | `157a4bd5a707797f5ca318976bb56516bb4c0845` |
| Fidelity.PSG | `5476a6ec122ff06e84a1bf7b366bd40758825545` |
| Alex | `9d3e87b037f26829e5cf8db0a28dcf8082b71195` |
| Composer | `a17795b2395ce74122b377316c365382b23fc176` |
| Fidelity.Platform | `d7cc3b77f20f80720cea6e79c2bed1e6ee756be1` |
| BAREWire | `61b0bf705da2735d87008dc6a103f4cf87ba46fe` |

All six working trees were clean at final revision capture, before writing this
assessment. The checkpoint's older HEAD/uncommitted table describes an earlier
state of the same work. This assessment changes only this document; it makes no
implementation change and creates no evidence directory.

### Method and limits

The checkpoint was read in full, as were the Alex boundary, revision, identity,
debt and test documents. The review examined the contract and its generators,
publication and selected source owners, current Alex entry and representative
remaining decision paths, Composer integration, proof correspondence and test
migration. Three separate review workstreams covered contract enforcement,
source publication, and integration/test evidence.

This was a read-only implementation audit. **No build, test, sample, solver or
full gate was run.** Existing test-result files were read where available.
Static inspection of a concrete mapper or branch is distinguished below from a
runtime demonstration. This is not a new exhaustive classification of every
Alex source line; it does not repeat the earlier 248-findings count as a current
measurement.

## 3. What the refactoring establishes

| Checkpoint claim | Independent assessment |
| --- | --- |
| Alex is a separate component with no current compiler reference | Holds for the inspected source/project references. Its project references the contract; normal package references are FSharp.Core and XParsec. Enforcement limitations are in A09. |
| Checker type cells no longer cross | Holds. `SemanticNode.Type` is `TypeIdentity`. Native kinds, nominal identities, dimensions and variable kinds remain explicit. This does not establish full settlement or deep immutability of every revision payload. |
| Direct calls to compiler readers have been removed from Alex | Holds for the migrated boundary. Alex reads the published projections. The corresponding computations still exist on the compiler side and are recorded as debt. |
| One source publication entry assembles the revision | Holds for the inspected production chain. Composer calls `RevisionPublication.publish` and passes that revision forward. |
| Structural integrity is checked at entry | Holds. `Generation.generate` checks the revision before witnessing. Backend catalog admission checks it again. These are structural checks, not proof of Baker derivation or semantic preservation. |
| The complete source edge inventory is exported | Holds for the inspected mapper: source participants, target, class, role and ordinal are copied; kind-derived and attached incidence are also exported. Intermediate metadata history is a separate omission, A02. |
| Generated identity closure is stronger than a hand-maintained list | Holds. Generated traversal covers the current supported NodeId-containing contract forms and has a regeneration comparison test. It does not prove every future container is supported. |
| Four duplicated callable tables are checked for agreement | Holds. Other duplicate forms, including sequence frame/protocol correspondence, are not generally checked. |
| Kernel ingress and unpinned hardware outputs no longer disappear silently | Source and discriminating test assertions substantiate both corrections. Their reported passing executions were not rerun. |
| Alex performs no file output; Composer owns sinks | Holds for the inspected entry/sink path. Alex still has environment/console/run-identity debt. Sinks are currently in-process and awaited before final status. |
| The LLVM backend requires PSG, MLIR SMT and Rocq checks before writing the final executable | Holds for the supported Linux AMD64 ELF path in section 5. The current Rocq checks concern static storage; they do not establish all artifact families or instruction equivalence. |

The two silent-failure repairs are concrete improvements. Kernel declaration
errors are collected and included in source diagnostics
(`clef/Nanopass/KernelDeclarations.fs:16–23`, `NativeService.fs:1122,1214,1383`);
the Composer test checks the declaration identity and absence of a fabricated
ingress row (`KernelModuleTests.fs:193–207`). Hardware scalar outputs without
pins now produce an error (`HardwareModuleRecipes.fs:163–177`), with a specific
missing-pin assertion (`HardwareModuleTests.fs:151–164`).

## 4. Claim discrepancies and confirmed open work

High and Medium below describe technical impact or priority. For entries marked
as disclosed open work, they do not mean that the checkpoint made an incorrect
completion claim. Sections A01–A03 and A09–A11 identify specific claim or
reporting discrepancies. A04–A08 substantiate disclosed implementation and test
limits. No entry counts an expected compiler error as a compiler defect merely
because it prevents a program from building.

### A01 — High: mutable payloads defeat the frozen revision guarantee

This is a newly identified contract defect, beyond the disclosed free-variable
and binary-format work.

[Fidelity.PSG TypeIdentity.fs:87](../../Fidelity.PSG/src/Fidelity.PSG/TypeIdentity.fs)
contains `NativeLiteral.ByteArray of byte[]` and `UInt16Array of uint16[]`.
[RevisionMappers.fs:1458–1459](../../clef/src/Compiler/PSGSaturation/Publication/RevisionMappers.fs)
passes those arrays directly into the corresponding contract cases. The same
literals can appear in node kinds, constant patterns and memory initializers.

A second path crosses the BAREWire dependency:

- `Fidelity.PSG/Codata.fs:363` publishes writable reservations.
- `BAREWire/src/Platform/StaticStorage.fs:126` gives a reservation a public
  `Requests: StorageRequest array` field.
- `RevisionMappers.fs:1741` copies the map while retaining each reservation
  value unchanged.

The compiler and revision therefore share mutable payload objects. A producer
or reader holding one of these arrays can change an already published value
without producing another revision. Immutable record fields and a source ban on
the keyword `mutable` do not prevent this.

The generator explains the literal case: `GenerateMappers.fsx:92` returns a
value unchanged when source and destination types match, before its later array
handling at lines 127–129. This is a direct aliasing mechanism visible in the
source. No mutation experiment was run by this audit.

**Required correction:** make the entire reachable contract type graph
immutable, including fields imported from BAREWire. Copying an array would
remove producer aliasing but still leave a reader-mutable revision. Use a
representation with an enforced immutable ownership contract and test both
producer and reader mutation isolation. Add a type-closure check that reports
an error for mutable payload containers, not only the `mutable` keyword.

### A02 — High: the entire edge set does not preserve the entire rewrite record

The source retains an immutable specialization record that publication drops.

`clef/PSGSaturation/SemanticGraph/Types.fs:1721–1744` defines
`SpecializationNodeSnapshot` and `SpecializationTrace`: scheme identity,
parameter kinds, code arguments, occurrence requests, retirement decision and
historical input/output snapshots. `Nanopass/Monomorphization.fs:396–414` stores
the trace in `node.Metadata[SchemeMetadata.Specialization]` and adds an identity
relation with role `SchemeSpecialization`.

[RevisionPublication.fs:48–65](../../clef/src/Compiler/PSGSaturation/Publication/RevisionPublication.fs)
publishes node metadata only as obligation anchors.
[Fidelity.PSG Node.fs:5–19](../../Fidelity.PSG/src/Fidelity.PSG/Node.fs) has no
specialization-trace field or equivalent retained record. The identity edge
survives; the historical transformation it names does not.

This violates the required preservation of the intermediate rewrite record and
limits future invalidation, proof correspondence and tooling. It qualifies the
checkpoint's statement that the revision contains every settled fact. The
revision design document already acknowledges missing rewrite history; the
specialization trace is a concrete instance.

The field-copy generator cannot catch this omission because
`GenerateMappers.fsx:34–39` excludes manually assembled records, including
`SemanticNode` and `Revision`, from twin-field checking.

**Required correction:** publish the existing immutable trace, or an explicit
versioned reference that every authorized reader can resolve. Retain its source,
result, retirement and premise identities. Test field-level preservation rather
than only edge counts and classes.

### A03 — High: Alex still receives program-affecting facts outside the revision

[Generation.fs:23–27](../../Alex/src/Alex/Generation.fs) defines a request with
three fields: `Revision`, `Target` and `LinkedLibraries`.

The target is operationally significant. It supplies `TransferCoeffects`
(lines 80–84), selects the module form, enables XDC generation (104–108) and
exempts FPGA from Register/Pointer admission (132–138). Additional libraries
are merged into the output at line 124. `Integrity.check` checks the revision,
not agreement of these extra fields with a source-published target contract.

The widths now come from `revision.Platform`, which is an improvement. The
selected target still arrives beside it. Consequently, the checkpoint's
"one value of type Fidelity.PSG.Revision" input claim is incomplete.

**Required correction:** settle and publish the selected profile and required
link facts, or retain purely host/backend execution settings outside Alex where
they cannot change its semantic admission or witness form. A test should prevent
the same admitted revision from acquiring another witness meaning through an
independent target argument. Host tracing, cancellation and resource budgets
need not become language facts; target admission and source link requirements
do.

### A04 — High-priority disclosed work: publication still computes facts

The new location makes the debt visible and removes direct Alex-to-CCS calls.
It does not satisfy "publication copies Baker-written rows."

`RevisionPublication.fs:120–150` discovers borrowed-view operations, mappings
and layouts. It uses readers that substitute types, find schema declarations,
follow annotation/reference chains and calculate spans/alignment:
`BorrowedViews.fs:66–88`, `MappedBindings.fs:166–176`,
`MappedSpans.fs:11–20`. Lines 152–173 derive demand tables.

A further item should be added to the debt inventory: `publishEdges:182–189`
uses `Baker.Ingredients.Closures.structuralIncidence` to derive relations from
node kinds and attached children. Calling a helper located under Baker does not
make those relations pre-existing Baker-written rows. The exported incidence
is useful; its derivation still needs the required owner and retained support.

There is an important correction to the checkpoint's description of reader
calls. `WitnessEmission.tryRead` itself is a retained-projection read.
`WitnessEmission.fs:10–31` computes projections, `prepare:45–64` materializes
them, and `NativeService.fs:1355` invokes preparation before final publication.
`RevisionPublication.publish:198` then reads that held projection. Similarly,
`ObligationDischarge.ofGraph:405–406` obtains existing obligations; it does not
invent their bodies. The debt is the actual derivation, not every helper name.

Frozen type identities also remain incompletely admitted.
`TypeIdentities.ofType:25–30` can publish unresolved carrier/type variables;
line 46 preserves an error type. Quantified forms are represented, but the
producer does not establish that every surviving variable has its proper binder
and scope. `Integrity.check` does not establish that property. This is disclosed
in Alex's D2/debt documentation.

**Required correction:** move each derivation into its owning Ingredient/Recipe,
retain roles, participants, scope and rewrite support, and have publication copy
those results. Report required unbound or unsettled identities as errors at the
owning source boundary. Moving the same calculation between readers is insufficient.

### A05 — High-priority disclosed work: decisions remain in Alex

Representative current paths were read directly. The following are current
findings, not an assumption that every old audit entry still applies:

| Current Alex anchor | Remaining work performed in Alex |
| --- | --- |
| `XParsec/PSGCombinators.fs:137–164` | Walks Sequential/annotation structure to rediscover an operand's Meet; a missing Meet returns the unchanged value. |
| `XParsec/PSGCombinators.fs:849–865` | Treats an optional absent adaptation as identity; matching absence alone is not a retained equality judgment. |
| `Traversal/CallableOperands.fs:64–69` | Defaults an absent demand row to an empty omitted-formal set. |
| `Patterns/MemoryPatterns.fs:348–352` | Selects signed/unsigned index conversion from a range. |
| `Patterns/MemoryPatterns.fs:438–442` | Supplies a fixed unsigned choice for Array extent transport. |
| `Patterns/ApplicationPatterns.fs:245–252,344–410` | Selects ordered floating comparisons, signed real/integer conversion and index casts; one conversion extracts a buffer base pointer. |
| `Patterns/MemoryPatterns.fs:198–232` | Selects allocation/residence paths for aggregate construction. |
| `Patterns/ControlFlowPatterns.fs:253 onward` | Constructs union-case elimination, comparisons and control structure. |
| `Traversal/NanopassArchitecture.fs:333–404` | Computes root sets and execution order from several published tables; the shared visited set makes placement depend on that order. |
| `Witnesses/ControlFlowWitness.fs:159–177` | Finds terminal value occurrences for conditions and branches by structural traversal. |
| `Traversal/Values.fs:16–40` | Uses a fixed 512-name family and arithmetic ordinal bands. `meetValue node 100` equals `returnMeetValue node`; the claimed disjointness is false without additional bounds. |

These mechanisms span calling convention, occurrence identity, adaptation,
residence, traversal and representation. They cannot be completed by rewriting
MemoryWitness alone. Shared Elements/Patterns/Witnesses remain the right reuse
structure once the needed decisions are explicit in the revision.

A missing row must remain distinguishable from a published empty set or an
explicit identity adaptation. This distinction is central to making failures
informative. Removing all validation would be a further error; validate the
held contract without reconstructing its semantic result.

### A06 — High-priority disclosed work: serialization and proof constructions

[Serialize.fs:482–502](../../Alex/src/Alex/Dialects/Core/Serialize.fs) turns a
typed `ReinterpretCast` into a constant plus `memref.view` when it inspects
particular element types or offsets. It also creates a new `_off` value name.
The text therefore is not a one-to-one spelling of the operation list returned
by Alex. This matters because Composer still validates and uses operation values
as well as their text.

Other confirmed paths are:

- `Serialize.fs:270–277`: hardware-body argument names are replaced in text.
- `Serialize.fs:517–525`: a portable MMIO operation becomes LLVM pointer and
  volatile-access operations, with alignment calculated there.
- `Serialize.fs:673–676`: `SCFOp.For(lower, upper, step, body)` lacks an explicit
  induction identity. The serializer uses `lower` as the induction variable,
  `upper` as the lower bound, and `step` as both the upper bound and step.

`Traversal/SMTTransfer.fs:31–100` constructs clauses and solver values from
obligation models. Lines 797–801 select QF_LIA for real-bound obligations whose
published logic is QF_LRA, using denominator clearing. The ground-rational
transformation can be mathematically valid under positive-denominator premises;
that does not make it a passive copy of a Baker-established encoding. Its
construction/preservation rule must have the required source authority.

**Required correction:** establish the operation and proof constructions,
including identities and admitted encodings, before passive transcription.
Place target-specific expansion in the backend. Keep serialization confined to
spelling those explicit operations. Keep all three discharge stages; one stage's
success does not eliminate the others or prove this correspondence by itself.

### A07 — Disclosed test scope: component passes and public-entry coverage

The recorded 217 passes are useful component evidence. Most tests invoke
Patterns or traversal directly.

`Alex/tests/Alex.Tests/Build.fs:62–64` starts with `Revision.empty` and adds
nodes. `Fixtures/ArrayRead.fs:23–45` explicitly supplies `NodeId -1` for
unheld requirement/extent facts. Such fixtures can exercise a selected Pattern
but are not revisions the complete entry would admit.

The two `Generation.generate` call sites are in
`Tests/TraversalOccurrenceTests.fs:123,131`. One requires an error for a malformed
revision. The other permits any error except the integrity error. It is not a
positive successful-entry oracle.

The checkpoint correctly records valid complete fixtures and public-entry test
expansion as unfinished. The architecture-state table should carry the same
qualification beside the 217-pass figure.

A related disclosed defect remains in `ControlFlowWitness.fs:65–91,169–200`
and `MatchWitness`: a bad branch records an error but returns an operation list,
after which the enclosing witness can still construct operations. The outer
transfer returns an error, so this audit does not claim publication of an
accepted executable. It does violate the component error contract of no output
or bound result for the occurrence that caused an error. The queued-declaration correction
in `NanopassArchitecture` is real but does not complete this separate case.

**Required correction:** valid fixtures should pass `Integrity.check`; malformed
ones should identify the single intended defect. Add a successful complete
`Generation.generate` oracle and error-path checks for no operations/bindings
from the occurrence that caused an error.

### A08 — Disclosed coverage debt: missing retraction oracles

The test-port documents disclose ten omitted assertion families. Some cover
multiple cases; these should not be flattened into an apparent one-for-one test
count.

A concrete weakening remains in
`Alex/tests/Alex.Tests/Tests/SequenceTransportTests.fs:274–324`. The tests change
a frame or signature and then replace the complete publication with
`Emission = Empty.emission`; they require an error. Those tests establish
failure without publication. They cannot establish that changing a frame while
retaining its stale published protocol is detected. The docs acknowledge that
this duplicate-form inconsistency can pass the current reader.

There is also a good repair pattern:
`Composer/tests/Alex.Tests/PublicationRefusalTests.fs:30–38` first establishes
that the original fixture successfully publishes, then tests the modified
fixture. This distinguishes the intended retraction from unrelated source
preparation failure.

**Required correction:** restore positive controls and mutate one named premise
while retaining the conflicting fact under test. Keep producer retraction and
reader error reporting as separate assertions. Where a fixture cannot reach its
baseline, record that missing oracle explicitly; do not substitute a different
missing-publication failure and call the original invariant covered.

### A09 — Medium: the gates do not cover every assembly-reference route

Current ordinary project references respect the intended boundary. The build
checks are narrower than a claim that a compiler dependency cannot compile.

`Alex/build/Boundary.targets:15,67` and
`Fidelity.PSG/build/Contract.targets:13,56` inspect source files and
`@(ProjectReference)`. They do not inspect ordinary DLL `Reference` items,
package dependencies or the resolved transitive assembly graph. The source
regex remains another protection, but spelling checks and project-reference
allowlists do not establish dependency closure.

Contract gate tests at `GateTests.fs:64,84` exercise forbidden source strings
and direct project references. There is no corresponding negative coverage for
DLL/package/transitive reference paths. This is an enforcement gap, not evidence
that the present Alex project secretly references CCS.

**Required correction:** check resolved/compiled references against the allowed
assembly identities and their closure, and test the other reference forms. The
same closure discipline should check reachable mutable contract payload types.

### A10 — Medium: the ten Composer failures are misclassified

The checkpoint's state table says all ten are compiler-service errors. The test
port document similarly says none is a finding about Alex. Existing final test
results support a narrower statement:

- Eight cases stop on compiler-service `CCS8403` errors.
- The aliased-extent case reaches Alex and reports `AX4001`: i64 witnessed where
  the publication requires i8.
- The independent toBytes case reaches Alex and reports two disagreements with
  the exact source numeric Meet.

The last two are source-to-witness contract disagreements. Their final repair
may belong to Baker's published correspondence, but the failure stage alone
does not prove the producer or witness correct. They must remain explicit
integration findings. The checkpoint's later open-failures table is more
accurate than its opening summary.

### A11 — Low: the checkpoint's sequence and revision table need correction

The sequence table places source discharge before publication. Actual production
code at `CompilationOrchestrator.fs:253–258` publishes the revision first, then
discharges that revision's obligations, then passes it to witnessing. This
binds the solver and witness to the same published value and should be described
accurately.

The checkpoint also says the latest work is uncommitted and records older
HEADs. The audited commits are in section 2. Its references to section numbers
of the previous independent assessment are historical references; they should
be pinned to the historical document rather than treated as sections of this
replacement assessment.

## 5. Proof and integration evidence

The inspected production chain is:

1. CCS/Baker checks, elaborates and saturates source, reporting source errors.
2. The compiler publishes the revision.
3. Composer discharges the revision's PSG obligations.
4. Alex checks structural integrity and witnesses the admitted revision.
5. Backend entry checks integrity/catalog correspondence and discharges the
   MLIR SMT obligations.
6. The LLVM backend links an ELF at a temporary path, generates `MemoryMap.v`
   from that ELF and the source storage claims, runs Rocq, and moves the ELF to
   the requested output path only after the checks below succeed.

Anchors are `CompilationOrchestrator.fs:254–262`, `Core/Witnessing.fs:63`,
`Core/Types/Pipeline.fs:157–183`, and
`BackEnd/LLVM/ArtifactProof.fs:571–589`.

`Core/WitnessArtifacts.fs:40–74` binds the source receipt to the exact revision
object, obligation inventory and query. It binds the MLIR receipt to scope,
operations, text, source receipt and invocation. This protects the current
in-process chain from exchanging an equal-looking query or receipt from another
revision. `ArtifactProofTests.fs:158–169` tests that distinction.

### Exactly what the Rocq stage does

`BackEnd/LLVM/Pipeline.fs:55` calls `ArtifactProof.publish` with the backend's
link operation. `ArtifactProof.publishWith:571–589` gives that operation a
temporary `.provisional` output path in the final executable's directory.

`ArtifactProof.verifyWith:526–538` reads the resulting ELF, extracts its
supported section, symbol, load-segment and static string-pool facts, and
generates a file named `MemoryMap.v`. `checkWith:482–498` then:

1. Removes any existing `MemoryMap.vo` from that proof directory.
2. Writes the newly generated `MemoryMap.v`.
3. Runs `rocq compile <proof-directory>/MemoryMap.v`.
4. Requires exit code zero and a newly created, nonempty `MemoryMap.vo`.
5. Checks that the Rocq executable and generated input file did not change
   during the check.

The generated propositions check the observed static pool's bytes against the
source pool, its size and containment, alignment, string terminators,
non-overlapping entry ranges, read-only section/load permissions and the
declared string-write counts against their storage bounds
(`ArtifactProof.fs:399–440`). Additional propositions account for the selected
section bytes and their load-segment correspondence (`:359–392`). Foreign
section contents are accounted for as bytes; their source semantics are trusted.

After Rocq succeeds, the backend checks that the ELF hash is unchanged and
calls `File.Move(provisional, output, true)` (`:584–586`). A failed check returns
an error and leaves the previous executable at the output path unchanged.
That file replacement is what earlier wording called artifact publication.
It is distinct from CCS publication of a PSG revision.

**This implementation supports Linux AMD64 ELF at this stage. Its Rocq checks
are limited to the supported storage properties.** Arithmetic and dimensional
claims remain in the PSG and MLIR solver stages. The generated `.v` does not
prove that the executable's machine instructions implement the source program
(`:349–353`). ELF extraction, compiler/backend realization and the declared
execution environment remain trusted components.

`ArtifactProofTests.fs:84–139` checks actual Hello World output and both stored
solver-stage records. This is a meaningful bounded positive.

For writable storage, arrays, address operations, lazy/sequence allocation and
constructed string snapshots, `ArtifactProof.prepare:61–75` returns an
unsupported-operation error. `publishWith:575` calls this check before invoking
the linker at line 583. **These programs are stopped before an ELF is linked or
a `.v` file is generated by this stage.** This is missing artifact-proof
capability, not a Rocq result showing that a generated proof disagrees with an
ELF. A program can pass source checking and MLIR witnessing and still fail this
backend check; native compilation then fails without writing a new executable.

The mandatory Rocq invocation must not be reported as complete third-stage
coverage for those unsupported capabilities.

The shared mutable payload finding is consequential to this design: reference
identity cannot by itself establish unchanged content when the referenced
revision exposes mutable arrays. This audit did not demonstrate an accepted
artifact after such mutation; it identified the broken snapshot precondition.

### Reported tests and independently inspected evidence

| Scope | Recorded result | What this audit established |
| --- | --- | --- |
| Fidelity.PSG | 53/53 | Source inventory reconciles 35 integrity, 2 generated-source, 4 empty-revision and 12 gate cases. Passing execution remains checkpoint evidence; not rerun. |
| Alex | 217/217 | Existing final TRX confirms the recorded execution. Input/admission limits are A07–A08. |
| Composer Alex integration | 290/300 | Existing final TRX confirms ten failures; eight source errors and two witness correspondence disagreements. |
| Complete clef suite | 1,419/1,753, 334 failures | Checkpoint report; not rerun or independently classified here. No causal regression count is inferred. |
| Publication cases | 8/8 | Source assertions read: four source programs, two edge censuses, and withdrawn-projection and changed-root admission checks. No mutable-payload isolation case. |
| Kernel/hardware | 21/21 | Source fixes and focused assertions read; executions not rerun. |
| SMT transfer | 163/163 | Checkpoint evidence of bounded encodings; not proof that Alex is passive. |
| Samples | 1/51 compiles and runs | Checkpoint evidence. No sample rerun, no attempt to raise the count. |
| HelloProof | 51/51 design-time obligations unsat; compile stops on three CCS8403 errors | Checkpoint evidence. No MLIR, native artifact or Rocq success for this current harness run. |

Existing TRX evidence read by the audit is under
`/tmp/claude-1000/-home-hhh-repos-clef/7ffcb8b0-af49-4aed-9734-e779f1615b5d/scratchpad/`:
`runs/alex-final.trx` (recorded 18:31) and `final/composer.trx` (recorded 18:32).
These are temporary historical evidence, not newly produced audit results.

The samples remain useful integration oracles for the intended architecture.
Their earlier successes with decisions in Alex do not authorize restoring those
decisions. Conversely, a source error identifies unfinished source capability;
it does not establish that the downstream pipeline would be correct if that
error disappeared. The assertion that fixing the six library-only samples also
makes HelloProof compile remains a hypothesis until that compilation succeeds.

## 6. Fitness for the future component pipeline

The project split enables independent contract, witness and host testing. A
reader can now be built without importing the compiler's inference machinery.
That is directly useful to Alex, Lattice, Bozzetto and future inspection tools.

The binary/mapped-buffer reader, source-stable identities and incremental object
pipeline are still plans. No criticism here depends on pretending they were
already promised as implemented. Their prerequisites are nevertheless concrete:

| Requirement | Present state | Needed before reuse across revisions/processes |
| --- | --- | --- |
| Immutable published content | Checker cells removed; shared mutable payloads remain | Close A01 across the complete reachable type graph. |
| Frozen, scoped native identities | Immutable identities; unbound variables still possible | Retain binders and source admission for every variable. |
| Source and generated node identity | Process-counter NodeId | Stable declaration/instantiation identity and derived generated-node identity. |
| Accepted revision identity | Schema/producer header; process-local object/run identity in correspondence | Distinct checked revision authorization, region identity and artifact identity, without depending on object addresses. |
| Rewrite/dependency preservation | Complete inspected edge inventory; specialization trace omitted | Retain intermediate history and ordered joint dependencies, including absence/lookup support. |
| One authoritative form per fact | Four duplicate tables checked; other duplicates remain | Eliminate duplicates or declare and verify their complete correspondence. |
| Reader/sink transport | In-memory F# revision; current sinks in-process | Declared BAREWire layout, shared read-only reader, position-independent addressing and versioned schema. |
| Backend boundary | Operation values plus text/correspondence | Implement the agreed text/bytecode boundary with sufficient correspondence, while preserving the proof chain. |

The checkpoint records an owner direction about Alex choosing zipper starts and
worker count, alongside earlier documents assigning semantic independence and
scope authorization to Baker. This assessment does not make that owner decision.
The implementation must distinguish scheduling already authorized work from
deriving new semantic independence. A worker budget or a graph scheduling
procedure cannot discard a crossing premise or alter a scope's meaning.

`PlanMeasure` finding that all five Hello World starts become connected when all
crossing relations are included is useful information. It is not evidence that
all programs are indivisible or that selected edge classes may be ignored.
The existing [incremental direction](Nanopass_Incremental_Contract_Direction.md)
requires complete interfaces, independent supports, source revision authority,
retraction and target-realization dependencies before reuse.

Preserve order and multiplicity in joint relations. A sorted set of participant
regions is insufficient as a complete identity for a role-sensitive relation
unless its ordered roles are retained separately. Likewise, a stable content
hash cannot replace accepted-revision authorization or proof of unchanged
external dependencies.

## 7. Recommended next work and reviewable acceptance

The next implementation should close the contract defects and expose remaining
semantic debt without recreating a compiler reader inside Alex.

| Priority | Concrete work | Reviewable acceptance |
| --- | --- | --- |
| 1 | Remove mutable shared payloads from Fidelity.PSG and its mapped BAREWire fields | Mutation isolation in both directions; recursive type-closure check; the revision remains unchanged after source checker/payload activity. |
| 2 | Complete the enforced boundary | Resolved dependency checks; DLL/package/transitive negative cases; target/profile authority travels in the admitted revision. |
| 3 | Preserve source scope and intermediate rewrite records | An actual specialization's historical input/output and ordered participants survive publication; bound/free variable controls are discriminating. |
| 4 | Correct silent fallback contracts and migrate publication derivations into Baker | Explicit identity/empty judgments, located missing-fact errors, typed Recipe-written rows with complete support; publication reduces to copying those rows. |
| 5 | Make component tests exercise valid revisions and preserve retractions | Positive public-entry success, an error with no output/binding from a failed occurrence, stale-duplicate tests retaining the conflicting row. |
| 6 | Remove remaining Pattern/traversal/serializer/proof constructions | Published operation/proof forms and identities; target realization in the backend; source and downstream preservation oracles. |
| 7 | Resume the staged identity/binary/incremental plan | Cross-process reader and revision authorization tests, complete region interfaces, unchanged-work evidence and atomic artifact publication. |

The three known array/toBytes/alias failures remain useful discriminating
controls during this work. Correct their owning contracts; do not change their
inputs or assertions simply to increase a passing count.

Focused checks should follow concrete contract corrections. The checkpoint
should report each completed invariant at its actual scope and keep
source-to-witness disagreements visible until resolved.
