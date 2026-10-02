# Nanopass boundaries, provenance and incremental restructuring

September 19, 2026; reachability and segmented-artifact criteria extended September
26. Design direction for the existing
[completion roadmap](Clef_Language_Completion_Analysis.md), following the owner's
request to defer a formal pass protocol until more of the pipeline and its
incremental restructuring have been exercised. This note records requirements
and acceptance cases. It does not declare selective recompilation, distributed
proof migration or a truth-maintenance engine implemented.

## 1. Existing boundaries to preserve

The [evaluation strategy contract](Evaluation_Strategy_Contract.md) distinguishes
runtime `Incremental<'T>` and observable delivery from compiler reuse after edits.
Alex's ctx pull and Huet observation do not select the source program's runtime
push/pull strategy.

Baker ingredients, patterns and recipes elaborate semantics through nanopass
fan-out and fold-in. Today a [Recipe](../../clef/src/Compiler/Nanopass/Recipe.fs)
names its original node, replacement root, new nodes and elaboration origin.
[Fan-out](../../clef/src/Compiler/Nanopass/FanOut.fs) deliberately allocates nodes
sequentially because the current fresh-ID allocator is global.
[Fold-in](../../clef/src/Compiler/Nanopass/FoldIn.fs) produces a fresh graph,
repoints structural and hyperedge references, and clears analyses that subsequent
passes rebuild. These are concrete starting points, not a persistent incremental
identity or dependency protocol.

The [Huet zipper](../src/MiddleEnd/Alex/Traversal/PSGZipper.fs) contains focus,
path and graph. It supplies structural attention and reconstruction. Dependency
selection, proof support, work scheduling and solver state have their own owners;
they must not become fields of a semantic accumulator hidden in the zipper.
Alex continues to pull settled facts through elements and patterns.

The current editor contract already requires immutable versioned observations,
current-query identity, cancellation and stale-result exclusion.
[Lattice integration](Lattice_Integration.md) explicitly starts with serialized
full-document checks. The current server invalidates its proof-task cache as a
whole. [Proof composition](Proof_Composition_Architecture.md) already calls for
stable semantic identities and dependencies among obligations, laws, premises,
encodings and target facts. Selective reuse extends those requirements.

## 2. Topology defines the recompilation frontier

Before stratifying segmented compilation, establish an overlay describing
candidate semantic regions and their interfaces. Whether that overlay is a new
hypergraph relation, an index over existing relations, or a combination remains
open. Physical dimension algebra does not acquire new meaning from this use of
the word dimension.

A region must account for every relationship crossing its boundary: resolved
bindings and callable identity; captures and storage identity; effects, access
and lifetime; target declarations; and the participants and ordered roles of
joint obligations. An AST subtree, lexical scope, or dominator alone does not
establish this boundary. A spanning hyperedge retains all its participants when
projected into separate checking procedures. Splitting its storage cannot split
away a premise of its judgment.

The exported interface includes the facts downstream work consumes and the
evidence dependencies supporting them. A local rebuild may stop propagating
only when that interface is equivalent under the applicable consumer contract
and its evidence remains valid. Equal numeric output alone is insufficient when
ownership, effects, callable identity or proof support changes. An unchanged
input at a join cannot conceal a changed independent input.

Recursive dependency components need a defined stabilization boundary. Their
interior may require a local fixed point before an interface can be published;
an acyclic partition must not be asserted by discarding cycles. Complete dependency
discovery, a conservative frontier and deterministic settlement precede finer
cuts. Region size and placement can then be tuned against measured recomputation,
proof-dispatch and transfer costs without changing semantic validity.

The existing [closure boundary](Closure_Nanopass_Architecture.md#4-why-flat-the-finiteness-lemma)
contributes enumerated crossing participants, extent and release requirements.
It does not by itself establish every dependency of an analysis. The corrected
[incremental contract](../../clef-lang-spec/spec/incremental-computation.md)
requires actual reads/effects and preserves independent invalidations at a join.
That application-language contract supplies useful acceptance pressure here;
it is not evidence that compiler-region reuse is implemented.

### 2.1 Reachability is a supported conclusion

Service delivery must respect the source frontend's reachability result and
incremental dependency account. An `open` changes name-resolution visibility;
it does not demand every member of that module or authorize mapping all library
bodies. Reconsider affected lookups, membership and absence judgments. Activate
only the newly demanded semantic region and its necessary settled boundaries.
An unused `open` must not expand delivered bodies; an `open` that changes an
actual binding must invalidate its dependent judgments.

Full retained graph transmission and soft-deleted bodies are prohibited for
attachment, update and reconnection. Settled unrelated regions remain resident
and require current source support authorization for reuse. Delivery carries
affected changes against an exact base. Debouncing a whole-graph push does not
meet this requirement.

The current whole-graph check supplies a reference execution of the analyses.
Incremental reuse must establish why a reachability conclusion still holds after
an edit. Record its roots, relevant execution/declaration relationships and
supporting derivations. Adding or removing a reference, startup effect, callback
origin or platform declaration can change this support beyond the edited scope.
Deleting one incoming relationship does not retire a node with another valid
support; a cycle detached from every applicable root cannot support itself.
Dead-to-live transitions require renewed elaboration and admission of the newly
demanded region, including facts that a prior executable did not need.

Fan-out proposals belong to their observed snapshot and dependencies. Fold-in
must validate those premises, reconcile competing/duplicate replacements, retire
unsupported generated structure and invalidate dependent facts before renewed
settlement. Source and generated identity correspondence must survive that
reconciliation. Deterministic allocation in today's complete run does not supply
stable identity across an edit or across independently scheduled regions.

The implemented [`--prune-intermediates`](Regression_Check_Policy.md#pruned-diagnostic-artifacts)
option is a serialization policy. It leaves the compiler graph, reachability
judgments and admission unchanged; the full view remains the default. A pruned
dump declares its selection policy and omitted-node counts and retains the
complete participant closure of joint evidence. Full dumps remain available for
investigating lost support and tree-shaking mistakes. Compact diagnostic output
cannot serve as the dependency closure for incremental compilation merely because
it contains the live nodes.

### 2.2 Settled regions through segmented MLIR, objects and ELF

The prospective CPU path is settled semantic regions → Alex's portable MLIR
segments → backend object segments → LLD → the final ELF. These are distinct
boundaries: a nanopass focus, a dependency region, an MLIR region/module and an
object file need not have the same partition. This direction does not claim that
the current compiler emits independently reusable object segments.

Before reusing a segment, validate its semantic interface and its realization
dependencies: exported/imported symbol identity and linkage, argument/result and
data representations, capture/environment/storage identity, initialization and
effect ordering, relevant platform facts, and proof/correspondence support.
Changing a callee body may leave a caller's interface valid; changing its range,
layout, capture protocol or a fact used to specialize the caller can invalidate
the caller too. Whole-program optimization, constant propagation, inlining and
link-time transformations add dependencies that the reuse decision must include.
Bind reuse to artifact content identity and the relevant compiler, component,
backend and linker versions/configuration, target features and optimization
options, and resolved runtime/library/startup/linker-script inputs as applicable.
Unchanged PSG facts do not establish that a changed realization input is reusable.

Alex receives the settled demanded region, admitted boundary facts and its actual
occurrence context. A node ID re-rooted without its Huet path is insufficient for
shared structure. Existing Element/Pattern/Witness composition remains the
emission path. CCS/Baker own semantic dependency discovery, retraction, saturation
and readiness; the backend owns realization/link dependency tracking and
invalidation, object partition realization and the link contract.
An absent semantic premise remains an owning-stage failure.

Publish a final artifact from a manifest identifying the exact object/bitcode
and evidence contents, their compatible interfaces/configurations and the accepted
ELF. An older segment can be reused in a new generation only after its
dependencies have been validated against that generation. Withdraw obsolete
objects and symbols when their source support disappears; a successful LLD run
alone cannot detect an accidentally retained initializer, stale constant or
invalidated proof. Publish the accepted manifest and ELF together so cancellation
or a late worker completion cannot expose a mixture of incompatible generations.

### 2.3 Joint constraints as candidate region boundaries

Investigate expressing a region's boundary judgment through joint PSG relations:
the exported/imported facts, their ordered participants and the derivations that
support their compatibility. Existing joint incidence is a starting point for
that experiment, not evidence that it already records the full dependency
footprint of each analysis. A segmentation proposal must explain what supports
every boundary summary and which changes invalidate it.

For example, a closure environment's representation depends jointly on its
capture participants, their types/ranges and storage requirements, and the
declared platform. A changed capture can invalidate that judgment and its
consumers even when an observed numeric output remains equal. Reconsider the
joint judgment and propagate through the affected exported facts; preserve an
independent valid support when another derivation is withdrawn. Cycles still
require an admitted stabilization boundary, including rejection of unsupported
self-justification after a root is removed.

Record semantic participants, roles, observed lookup/absence facts and derivation
support in or against the identified graph snapshot. Keep scheduling state—dirty
versions, queued tasks, cancellation and publication ownership—with the service
that executes those relationships. A change announcement can identify an affected
relation and revision without introducing an event loop into the PSG zipper or
making Alex infer the dependency. Pure structural incidence alone misses negative
observations, alternative selection and realization dependencies.

Exercise this candidate with a changed participant in a multi-input constraint,
an unchanged independent participant, alternative support, a newly present
declaration, and a region boundary crossed by a joint obligation. Check whether
the declared dependencies predict the necessary reconsideration and whether
unchanged valid interfaces stop further propagation. Several partitions may be
correct; recomputation and transfer measurements can choose among them after
semantic and evidence closure are established. No general region schema or new
nanopass protocol is selected by this experiment.

### 2.4 Rewrite independence and the intermediate tape

Numeric selection and arithmetic construction supply immediate acceptance
pressure for these primitives; see the
[PRD ownership assessment](PRDs/Numeric_Selection_PRD_Assessment.md).
Interaction-net lessons apply to the shape of admitted local rewrites. A rule's
readiness does not establish confluence or termination for arbitrary PSG rules.
Annihilation has to preserve demand, effects, shared identity, arithmetic meaning
and every surviving consumer's premises. Removing executable work and preserving
the account of its reduction are compatible requirements.

For each candidate, retain the matched rule/version, source snapshot, occurrence
and scope, ordered participants, semantic read dependencies and proposed
write/rewiring footprint. Reads include absence/lookup facts and supporting joint
constraints. Record introduced, transferred and invalidated evidence. Two candidates
with different roots may still conflict through an alias, shared premise, layout,
storage authority or result-publication location.

A tractable first scheduling component is deterministic greedy coloring over a
finite conservative conflict graph of eligible candidates. Minimum color count
is not required. A proper coloring can be checked against every materialized
conflict edge. This polynomial graph procedure does not establish a complexity
bound for discovering dependencies or solving numeric premises. Unknown safety
relationships keep candidates separate or pending under the owning rule.

Joint hyperedges preserve more than pairwise conflict. For example, three proposed
allocations can exceed one shared capacity even if each pair fits. Retain and check
the complete joint condition when forming a batch; converting an arbitrary
hyperedge to ordinary adjacency can change its meaning. Exclusive-use constraints
can use conservative pairwise edges. More permissive batching requires its own
admitted resource/independence judgment. Coloring rewrite interference, runtime
work, frame-slot liveness and target registers remains four distinct problems.

Fold-in validates the observed premises against the receiving snapshot before
applying a proposal. It reconciles overlaps, retains source/replacement
correspondence, retracts affected facts and resumes the owning analyses. Batches
with equal colors are only candidates for concurrent execution; validated
dependencies, joint constraints and consistent publication authorize execution.
Sequential integration remains valid when independence is not established.

Maintain a **rewrite tape** through fan-out, fold-in and intermediate serialization:

| Record | Required correspondence |
|---|---|
| Match/proposal | Rule identity, input snapshot and pass, source origins, exact participant roles, premises and proposed delta |
| Fold-in decision | Applied, deferred, rejected, superseded or cancelled; reason and applicable input generation; conflicts and their resolution |
| Applied change | Original/replacement identities, introduced and retired executable structure, affected interfaces, transferred/retracted facts and new obligations |
| Intermediate | Input/output revision and artifact identity, parent pass/trace references, serialization view and resolvable references for omitted participants |

The tape is compiler evidence. It does not require a runtime event log, retain
dead code in the executable, or make a retired node a reachability root. Physical
storage may use retained snapshots or a checked delta/manifest chain; the chosen
form must keep the promised history inspectable. A display flag is insufficient.
Pruned views retain the evidence closure or identify resolvable external trace
records. Full views expose retained source/rewrite history. A missing record
cannot be reported as an established absence in the source graph.

Tests follow a source occurrence through multiple rewrites and both serialized
views; include shared consumers, competing proposals, alternative proof support,
cancelled work, an old result arriving after a new revision, and semantic
retirement with surviving evidence references. Remove or alter a trace participant
and require the dependent validation to fail. Compare admissible integration orders
under their declared semantic/evidence correspondence, allowing consistent fresh-ID
renaming. Valid coloring alone does not prove the correspondence.

These are criteria for extending existing recipes and serializers. They select
no complete interaction-net evaluator, new pass API or optimal graph partition.
Baker owns the semantic work; Alex retains Huet Element/Pattern/Witness composition
over settled facts; target realization remains below that boundary.

### 2.5 Edit transactions, proof reuse and segmented publication

The normative [PHG scoped preservation contract](../../clef-lang-spec/spec/program-hypergraph.md#51-scoped-re-evaluation-and-witness-authorization)
governs revision authorization, complete dependencies, scope transport,
replacement and retained evidence. The following records the implementation
ownership and executable acceptance procedure.

The September 26 direction makes segmented compilation a delivery objective for
the existing compiler/workbench contracts. Establish the dependency and evidence
structure while the graph families are small; extend that same structure as
features compose. A source edit seeds a semantic frontier. Re-evaluate affected
owning nanopasses and cross-application judgments through their recorded reads,
joint constraints and exported interfaces. The frontier can cross lexical scopes
and can encompass an entire recursive component. Its size is a result of valid
dependency closure, never a promise that every edit is local.

The direction is **PSG hyperedge/dependency closure → affected settled semantic
regions → Alex re-witnessing at those occurrences → replacement backend units**.
Changes in crossing relations can change the semantic region partition itself.
Alex receives that new region/boundary judgment from CCS/Baker and preserves it
through its Huet traversal; object filenames and flat symbol adjacency cannot
determine the semantic frontier. Backend realization can map or coalesce witnessed
regions according to its own constraints, with the correspondence retained.
Alex **witnesses** the boundary already established in the PSG; it does not infer
or construct a second semantic boundary from the emitted operations. Imports
include every semantic fact consumed by specialization, inlining or proof use,
alongside their symbol/ABI interfaces. Checked equivalence of these consumed
contracts permits automatic reuse; a change propagates through their recorded
dependencies. Symbol resolution by the linker alone does not establish that
equivalence. The publication service performs the derived rebuild/relink actions.
Partitioning a fully emitted module establishes artifact organization only; the
scoped-recompilation gate requires actual selective Baker work and Alex re-witnessing.

The handoff is a versioned **worklist of witness scopes**. Each entry identifies
the accepted PSG revision, its affected region and authorized occurrences/paths,
settled boundary imports/exports and supporting obligations, and prior regions
to retain, replace or retire. Readiness announces an established graph judgment.
Alex uses the Huet zipper as structural attention over these entries; dependency
discovery and retraction remain in CCS/Baker. A whole-program check supplies the
whole-program entry. A selective check can supply several justified entries,
including a widened or merged region when crossing constraints require it.

Carry an opaque generation token with that scope contract and its resulting
proof/witness/artifact observations. A session identity plus monotonic revision
or an opaque identifier can serve; wall-clock ordering is unnecessary. A local
witness-run identifier identifies that traversal, not automatically the source
check revision. The accepting service validates the actual source generation
before publication. Reused contents acquire authorization for the new generation
through dependency revalidation; their old production token alone grants none.

Keep semantic identity, partition identity and artifact content identity distinct.
An edit can split, merge or replace a partition even when some source declarations
survive. Rebuilding that affected artifact area is an accepted tradeoff. A
partition transition identifies retained, replaced and retired contents, including
old symbols, initializers, storage owners, witness correspondence and evidence.
Do not retain an invalid boundary merely to preserve a filename or cache hit.
An immutable previous generation remains usable until the new generation commits;
its files and code are reclaimed only when their consumers have released them.

The segment manifest carries the following stage-owned correspondence:

| Owner | Required segment account |
|---|---|
| CCS/Baker | Checked source/configuration generation; semantic participants and occurrence context; import/export facts; rule and premise identities; joint constraints; support/retraction and boundary readiness |
| Alex | Accepted source region and boundary evidence; Huet occurrence/path correspondence; witnessed declarations, imports/exports and portable MLIR content identity; preservation checks |
| Backend | Realization profile, tool/configuration identity, symbol/linkage and concrete ABI/layout; object or other target artifact identity; runtime/storage/startup dependencies; artifact checks |
| Publication service | Compatible manifest generation; content reused with revalidated dependencies; partition replacement/retirement; current consumers and accepted executable/session publication |

MLIR module/function attributes can transport segment and origin references under
an explicit preservation contract. MLIR's [symbol scopes and isolation](https://mlir.llvm.org/docs/SymbolsAndSymbolTables/)
and [nested regions](https://mlir.llvm.org/docs/LangRef/#high-level-structure) still
apply to each unit. Lowering must map or check those references against actual
LLVM definitions and object contents; attaching an attribute alone supplies no
preservation evidence. The manifest retains authoritative correspondence across
renaming, coalescing, elimination and backends that use another metadata form.

Cross-application proof reuse records the instantiated claim, every premise used
to select and encode it, admitted law/rule versions, solver/certificate policy and
source-to-lowered correspondence. An identical query hash alone cannot validate
changed premises or a changed operation binding. A valid preservation argument
can avoid redispatch; otherwise recheck the affected claim at its owning boundary.
Retain independent supporting derivations and invalidate only unsupported results.
Required pending evidence holds the corresponding executable commitment; the
editor can already report that pending state for the current generation.

The current `SemanticGraph.FieldRanges`, `ElementRanges`, `Layouts` and
`StaticStringPool` illustrate required shared judgments. A record field joins
reachable constructions; an array element range joins applicable stores; layout
and pool placement consume those aggregate facts and declarations. Their support
includes membership and absence observations as well as current participants.
Adding a construction or store can change another region's representation even
without a direct call edge. Capture that joint support before enabling selective
reuse of its consumers. An analysis whose read footprint is not established
retains the conservative whole-input dependency; merely traversing existing
hyperedges cannot certify that every analysis read was recorded.

#### Current-code findings and first scoped reevaluation acceptance

The September 26 code audit found no accepted-check revision or stable
cross-check node identity in CCS. [`CheckResult`](../../clef/src/Compiler/PSGSaturation/SemanticGraph/Diagnostics.fs)
contains the graph, diagnostics and platform context.
[`NativeService.checkParsedInputsWithPlatformAndSources`](../../clef/src/Compiler/NativeTypedTree/NativeService.fs)
resets the process-global `NodeId` counter and rebuilds all inputs;
[`ProjectChecker.checkProjectWithVolatile`](../../clef/src/Compiler/Project/ProjectChecker.fs)
reparses and rechecks the ordered project inputs. Repeated numeric IDs therefore
do not identify retained semantic nodes. Type parameters also contain mutable
constraint and union-find cells. A retained checking session must isolate those
cells and allocation supplies before reusing a graph across checks.
[`EditorSession`](../src/CCS.Editor/Session.fs) already reserves request revisions
and excludes superseded publication, but retains projected editor values rather
than the typed graph and its derivations. Its request counter alone is not the
missing compiler state.

The implementation seams are the existing
[`FanOut` recipe selection](../../clef/src/Compiler/Nanopass/FanOut.fs),
[`FoldIn` replacement/derivation handling](../../clef/src/Compiler/Nanopass/FoldIn.fs)
and [`RangeAnalysis`](../../clef/src/Compiler/PSGSaturation/SemanticGraph/RangeAnalysis.fs)
transfer, ascent and narrowing functions. Fold-in currently clears all range,
layout, pool and codata analyses. Range analysis currently reads a whole-program
index and starts its fixed point from an empty state. Reuse these owning
algorithms with explicit supports and a dirty-component worklist; do not write
an alternate semantic evaluator in Alex or in the publication service.

Support must include complete lookup/bucket membership and negative observations:

- Reachability consumes declaration roots, structural/reference incidence,
  type-name and qualified-symbol lookups, mapped bindings and retained Lazy
  declarations. Adding a previously absent match can change its result.
- Range analysis consumes all actual supplies of a formal, mutable assignments,
  escapes, effects, guarded refinements, record constructions, array stores and
  declared boundary seeds. Its widening additionally reads `constantsOf` over
  **every singleton range in the current state**; an otherwise unrelated literal
  can change a widening component's precision. That bucket needs its own support.
- Placement joins tuple construction ranges and collects aggregate instances;
  static-string placement depends on the complete demanded literal set, ordering
  and deduplication plus the declared space. Writable storage groups all owned
  allocations by space for capacity reservation. A new member can invalidate a
  prior fit even when each old member is unchanged.
- Callable origins, complete ingress/use censuses, mutable writers, closure/Seq/
  Lazy residence and their joint proofs consume alternatives and absence of
  unsupported uses. Existing participant edges do not establish that these
  censuses were complete for a later revision.

The September 30 delegation repair makes that last distinction concrete.
`SequenceProgramBorrow` retains ordered startup and exact program-read support;
`SequenceSlotBorrow` retains validated current continuation accesses. Baker now
keeps each admitted allocation's complete recursive residence derivation,
including its borrowed templates and current slot uses. After sequence-machine
construction, program-storage preparation refreshes the stored borrow rows and
retains their participants through the storage inventory and witness contract.
Owned child frames retain both their original layout proof and the proof of the
extended frame; neither proof substitutes for the other. The focused regression
requires a valid unchanged final source graph before withdrawing or changing
these premises and checking that its stored program instance is refused.

Admission still compares the complete stored/current borrow inventories and
checks every relevant writer, reader and storage capture in the
current graph. Positive participant lists alone do not record the absence of an
extra consumer or unknown capture. These rows therefore support full source
revalidation; selective proof reuse must additionally retain and invalidate the
complete-use and absence dependencies described above.

The finite-sequence accumulation continuation follows the same boundary.
Baker reads the current producer control, successful-current guard, fresh iterator
acquisition, accumulator writers, captures and effects. For the admitted acyclic
producer, a nonnegative potential decreases at each successful suspension and
bounds the number of additive updates. The PSG carries that finite certificate
and the separate accumulator enclosure; Alex transcribes the supplied arithmetic
for MLIR proof dispatch. A successful-pull bound is not a termination proof.

`SequencePullBound` and `SequenceAccumulation` retain direct source support and
navigation identities. Their node lists are not complete cache keys: the absence
of another writer, escape or iterator consumer still depends on a fresh census.
Range reanalysis retracts the owned proof nodes, anchors and relations before
recognition. Before constructing a continuation machine, Baker rereads the
current source premises and validates the paired proof inventory. The runtime
rewrite must also preserve the numeric facts and source correspondence of
generated references. This is full source revalidation within the existing
pipeline, not selective reuse of these proofs across edits. A later incremental
implementation must retain the complete relation and absence dependencies before
skipping any of that work.

The first bounded implementation should accept a **validated edit transaction
against a retained CCS checked revision**, initially a scalar literal replacement
inside a closed monomorphic pure body whose logical type and dimensions, lexical
incidence and call/capture/storage membership remain established. This is an
initial admitted edit family, not a permanent restriction on incremental
compilation. Preserve explicit old/new node correspondence; do not match fresh
graphs by numeric ID, source line or symbol spelling. Invalidate the changed
facts and their supported consumers, retract affected derivations, and run the
owning transfers/recipes on the dirty components. Revalidate the consumed export
contract before stopping propagation. Any changed or incomplete global support
must widen work to its complete owning bucket or to the full source pipeline.
In particular, a closed scalar body does not justify ignoring an unrelated
widening consumer of the shared constant set.

Acceptance must demonstrate actual work, rather than a reduced manifest after a
full compilation: change one body in a program with independent functions and
record **zero transfer, recipe and witness executions for the unaffected
function**. Exercise an edit within the same admitted representation, one that
changes a consumer's range/representation, deletion/restoration of support,
addition of a previously absent bucket member and a stale result arriving after
a newer edit. CCS supplies the resulting authorized occurrence roots and full
enclosing paths with settled boundary imports/exports and obligations. Alex
enters those scopes with fresh operand/scope state and validated imports; it does
not obtain authority by arbitrary zipper re-rooting or reuse old SSA bindings.
Compare the resulting graph facts, diagnostics, emitted interfaces and native
behavior with a fresh check of the same inputs. The fresh run is the independent
oracle, not a hidden producer of the supposedly incremental result. These are
implementation and acceptance requirements; scoped reevaluation is not yet
established by the current whole-graph witness catalog.

The first CPU realization uses separately realized object units and LLD to form
an ELF. A later release mode may coalesce units or apply whole-program optimization;
that mode re-establishes affected correspondence and records its wider dependency
footprint. Reuse and partition granularity are implementation choices under one
semantic contract. Other targets provide their own segment/artifact realization
and admissible boundaries; they need not imitate ELF objects or native dynamic
loading. Circuit partitioning and target scheduling stay with their backends.

For the REPL, LLVM [ORC](https://llvm.org/docs/ORCv2.html) supplies materialization
and resource tracking; [JITLink](https://llvm.org/docs/JITLink.html) supplies runtime
object linking. This is a separate publication path from LLD's AOT executable.
Both consume checked segment contents and compatible interfaces. ORC's symbol
dependencies do not replace the PSG's semantic/proof dependencies, and lazy code
materialization does not define Clef's lazy evaluation or effect semantics.

The editing service uses a short, bounded, configurable debounce to coalesce a
burst and cancels superseded work. An upper coalescing bound and explicit run/flush
requests prevent indefinite postponement. Bound worker queues and retain the
latest requested snapshot. Every completion validates its generation and declared
dependencies before publication, even if cancellation could not stop the worker.
Diagnostics, proofs and executable readiness may arrive at different times, each
labelled with the checked generation and stage; an older executable remains
explicitly older while a current edit is pending or invalid. No edit or hover
implicitly repeats effectful REPL evaluation.

Measure edit-to-diagnostic, edit-to-proof, edit-to-ready-code and explicit
run-to-result separately, with queue/debounce/check/proof/witness/realization/link
times and cold/warm conditions. Record rebuilt/reused region and artifact counts,
including repartition costs. Choose feedback budgets from those observations and
test declared bounds; a timer interval alone establishes no latency guarantee.

Hot reload additionally checks live values, closure environments, stored callbacks,
active frames, initialization and effect ownership. ABI equality alone cannot
validate changed state meaning or facts cached from an earlier computation.
Compatible state requires an admitted transfer/reuse contract; otherwise restart
or reject that replacement. Publish new entry points consistently and retain old
code while an admitted live reference can invoke it. ORC resource removal occurs
after that lifetime condition; code unloading itself does not establish it.

Acceptance compares selective and fresh checks on identical inputs, including
diagnostics, settled interfaces, demand/effect traces and required proof results.
Exercise local edits; crossing hyperedges; unchanged alternative support; changed
numeric representation, capture or ABI; absent-to-present lookup; root removal;
partition split/merge; stale worker completion; edit storms; cancellation; and
link/materialization failure. Require unchanged independent object contents to be
reused only with validated dependencies, replaced symbols/initializers to vanish
from the new manifest, and failed publication to preserve the last accepted
generation. Runtime tests cover REPL redefinition, explicit effects, retained
closures/callbacks and safe retirement. The concrete numeric cases belong to
[F-11(d) and C-08(c/d)](PRDs/Numeric_Validation_Cases.md); workbench integration
uses the [registered WB milestones](Interactive_Compiler_Workbench.md#milestones).

### 2.6 Parallel full builds and comparative timing

Parallel execution applies to a complete compilation as well as an edit. The
full-build worklist covers every demanded region; the incremental worklist covers
the regions whose supported judgments require renewal. Both use the same source
settlement, witness and realization contracts. CCS/Baker establish independent
work and reconcile nanopass proposals. Alex receives sealed occurrence scopes and
settled imports/exports, then uses a separate Huet traversal, operand state and
operation accumulator for each admitted witness unit. Backend workers realize
those units in private artifact directories. The host bounds concurrency across
all levels so a group of segment workers cannot each allocate another full-machine
worker pool.

The .NET host may schedule independent in-memory work on multiple cores. Its
mutable state must belong to a compilation or worker, including identity supplies,
solver cells, witness registration, target selection, diagnostics and timing.
Process isolation remains an execution option for tool invocations and checks;
parallel independent regression jobs do not demonstrate parallelism inside one
compilation. Target-specific realization stays in the backend. Each CPU segment
can proceed through witnessing, `mlir-opt`, translation and LLVM object production
once its semantic dependencies are sealed. Final LLD linking consumes reconciled
objects and explicit link inputs, not partial worker output.

Reconciliation verifies the accepted source revision; exact required unit set;
source occurrence and interface correspondence; imported/exported symbol and ABI
compatibility; storage/startup ownership; proof dependencies; artifact hashes and
tool/configuration identities. Repartitioned or retired units cannot leak into
the accepted object set. Failed, cancelled or superseded work cannot publish a
mixed executable. Record reconciliation and final link/publication time as part
of end-to-end latency, including when little source work changes.

The evaluation compares the following modes on identical accepted inputs and
realization settings:

| Mode | Source and witness work | Purpose |
|---|---|---|
| Serial full | Complete demanded program; one worker | Correctness and elapsed-time baseline |
| Parallel full | Same complete demanded program; bounded worker count | Benefit and cost of concurrent execution |
| Serial incremental | Admitted edit and its complete affected closure; one worker | Benefit and cost of avoiding unaffected work |
| Parallel incremental | Same admitted edit and affected closure; bounded worker count | Combined reuse and concurrency |

Use unchanged input, a local same-representation edit, a representation-changing
edit, a spanning constraint, region split/merge and a deliberately broad edit.
Include small programs where worker overhead may dominate. An unchanged-input
result measures validation/reuse cost and is not a substitute for a changed-input
case. Baseline and candidate both include the same diagnostic artifact policy:
compare full and pruned intermediates as separate conditions, with semantic and
native equivalence required in each.

Retain raw observations before preparing a table for **Fearless parallelism in
the Composer compiler**. Each row identifies source/project contents, compiler
and toolchain contents/configuration, platform, physical/logical core counts,
worker bounds, cache condition, serialization policy, warm-up procedure and
repetition count. Report elapsed median and tail with the raw sample range;
keep first-run/cold observations separate from warmed runs. Alternating run order
reduces systematic bias from heating and caches. Define the compared boundary
explicitly: compiler process start, accepted edit, or explicit REPL run.

| Workload/edit | Workers | Serial full | Parallel full | Serial incremental | Parallel incremental | Regions/objects rebuilt and reused | Equivalence |
|---|---|---|---|---|---|---|---|
| One row per measured workload, edit and cache/artifact condition | Declared bound | Measured elapsed | Measured elapsed | Measured elapsed | Measured elapsed | Actual work counters and artifact identities | Diagnostics, proofs, interfaces and native behavior |

Time queue/debounce, checking, proof, witness, serialization, backend tools,
reconciliation and linking separately. Record CPU usage and peak memory as
separate resource measures. Summed overlapping phase spans are neither wall time
nor CPU time; report them under their own label. Speedup uses the paired measured
baseline, with no inferred percentage from core count or reused-node count. A
failure or missing comparison remains visible in the evaluation and cannot supply
a performance claim. The fresh full run is the independent correctness oracle;
its work must not produce the incremental candidate under measurement.

### 2.7 Source-owned value assignment and legal local renumbering

Owner clarification, September 30: **stability belongs to settled regions and
their interfaces. An invalidated region may legally relabel or renumber its
internal SSA values.** That work must not renumber or re-witness an unrelated
settled region. Changed interfaces propagate invalidation through their actual
dependencies. This does not require immortal global SSA numbers or an append-only
assignment table.

Baker's `SSAAssignment` responsibility must be an idempotent nanopass over the
current settled graph and explicit prior-to-current correspondence. Repeating
the same inputs produces the same assignments without new graph citizens or
duplicate rewrite records. Publication copies completed facts; Alex consumes
them. Keep four concerns distinct:

- **Identity:** region, owned occurrence and semantic value role identify what a
  value belongs to. Revision-local `NodeId` is its current address. Retention
  needs source/rewrite correspondence, not matching spelling, line numbers or
  equal subtrees. Clones and specialization instances retain distinct scope and
  instance paths, ordered incidence and multiplicity.
- **Representation:** dimensional type, carrier, ABI components and exact meets
  describe the current transport. An unchanged identity cannot preserve a stale
  width, adaptation or proof. A forwarded value and its enclosing evaluation
  remain connected without dropping guards or replaying effects.
- **Placement:** owner, activation, demand and ordered def/use premises establish
  where the definition is valid. Moving a value across control, capture or effect
  boundaries requires renewed placement and dominance evidence.
- **Names:** a rebuilt region may enumerate internal labels afresh. Baker-owned
  correspondence binds its current imports/exports to the validated typed
  boundary. That local renumbering must not disturb retained regions.

Deletion, lost support, changed aliases or failed settlement retract assignments
and dependent evidence. Historical nodes are retained history, not current
executable authority. Unsupported correspondence remains unresolved; full source
checking stays the reference until incremental dependency coverage is complete.

Current implementation is narrower. PSG `NodeId` is revision-local. Baker settles
`CallableEmission` alias endpoints and argument components, and
`WitnessSegmentation` supplies bounded scalar region membership, dependencies
and fingerprints independent of raw node numbering. Alex's `SelectiveTraversal`
rebinds retained scalar operations to current occurrences. However,
[`Values.fs`](../../Alex/src/Alex/Traversal/Values.fs) still derives names from
node/role ordinals; there is no published general Baker assignment/correspondence
ledger. Current scalar reuse does not establish incremental source saturation or
the complete assignment contract described here.

Acceptance must distinguish these cases:

1. Repeat assignment, then insert unrelated syntax: unchanged region interfaces,
   witnesses and objects persist without duplicated assignments or effects.
2. Renumber an edited region internally while retaining its typed boundary:
   current mappings and native behavior validate; an independent region remains
   unwitnessed and its object bytes unchanged.
3. Keep occurrence identity but change a carrier, ABI component or meet:
   dependent assignments and proof claims invalidate; old receipts refuse.
4. Clone a body into distinct scopes or move a read across a branch/write:
   multiplicity and current placement prevent cross-scope reuse and early reads.
5. Delete an export or break a premise, then repair it: obsolete assignments and
   current execution are withdrawn; recovery publishes only newly justified facts.

These are required checks, not a claim that the general mechanism exists today.

## 3. Direction for nanopass input and output

The eventual contract needs to make the following observable, without fixing
record layouts or scheduling machinery now:

| Boundary | Required account |
|---|---|
| Input | Graph snapshot and semantic region; observed facts and relationships; applicable rules, declarations and target facts; readiness requirements |
| Dependency footprint | Actual observations, including lookup scope, absent declarations, alternative selection and relevant rule availability; a newly added binding or rule can invalidate a prior conclusion |
| Output | Proposed replacements and additions, codata, obligations and diagnostics; source origins; participant roles; support for each derived fact; effects on the exported region interface |
| Fold-in | Validate that the input premises still hold, integrate the result consistently, preserve identity correspondence, and publish affected dependency/frontier information |
| Outcome | Distinguish not applicable, waiting for facts, a rejected construction and a settled result; record what can make waiting work ready |

An output's complete read dependencies govern whether its derivation can be
reused. Conflict explanations may expose a smaller supporting subset; an SMT
unsat core alone is not a complete dependency footprint for the nanopass that
selected and encoded the query.

Within a revision, each analysis retains its own refinement and settlement laws.
Source edits retract premises across revisions; they do not justify treating
every analysis as an arbitrary in-place update. Alternative derivations matter:
removing one justification need not invalidate a fact that still has an admitted
independent justification. Keep the withdrawn derivation available for explanation.

[Radul and Sussman's propagator report](https://groups.csail.mit.edu/mac/users/gjs/propagators/)
provides the relevant distinction: dependency-bearing partial information supports
retraction, while recorded inconsistent premise sets support dependency-directed
search. Incremental invalidation supplies part of that machinery. A full search
or truth-maintenance claim also requires explicit justifications, alternatives
and conflict handling; the nanopass label alone does not supply them.

## 4. Cross-family solver invalidation

Invalidate by dependency, across reasoning families. A changed range premise can
leave an independent dimensional derivation reusable while invalidating a layout
or relational theorem that used that range. Tier labels are not isolation walls.
Both premise withdrawal and replacement must reach the obligation's actual
participants, dependent projections and admitted composed proofs.

A reusable solver result needs the exact claim and assumptions, semantic input
fingerprints, encoding and rule versions, relevant target facts, and the accepted
solver/checker context. Snapshot and request generations govern publication;
they must not be confused with a reusable logical-result key. An unrelated edit
can retain a result only after its dependencies and correspondence have been
validated against the current snapshot.

Retraction marks affected results stale, withdraws their use from dependent
claims and cancels or supersedes pending requests. Late replies cannot settle
current work merely because an obligation name matches. An incremental solver
session must deactivate the withdrawn assumptions through its supported protocol
or rebuild from the current premise set. Solver frames are an implementation
choice, not the compiler's semantic dependency model.

Keep solver outcomes precise. For an encoding of assumptions and a negated claim,
a satisfiable result supplies a counterexample in the encoded model. A
conservative abstraction may admit assignments that are not executable source
states; source-level counterexample presentation needs that correspondence.
This differs from inconsistent premises. Unknown, timeout, cancelled, missing evidence,
solver verdict and independently checked derivation retain distinct meanings.
Premise consistency and the accepted trust context cannot disappear when results
are composed.

## 5. Lattice explains a dependency failure

Extend the compiler-owned proof projection with a trace from the failed claim to
its contributing source and platform declarations. The first presentation is a
source diagnostic plus a focused proof drawer, not a mandatory whole-graph view.
For example, a capacity failure should show:

1. The operation and required capacity judgment, with actual participants.
2. The derived range and the target's declared capacity, including units and
   representation where relevant.
3. The derivations and source sites supplying those facts; distinguish an exact
   conflicting support set from a larger explanatory dependency slice.
4. Dependent obligations awaiting repair and independent evidence still valid
   for the current snapshot.

Navigation follows semantic identities and elaboration origins through synthesized
nodes. An optional local graph view can show the crossing relationships at the
region frontier. Counterexample details, retained query and available certificate
remain inspectable without rerunning compilation. Lattice presents the result;
CCS owns the judgment, dependency closure and freshness decision.

## 6. Suspending or transferring work

For a future Composer actor, describe a suspended semantic work item explicitly:
graph snapshot identity; region/interface identity; focused node and structural
path; rule and nanopass continuation point; required dependency slice; premises,
pending obligations and evidence references; declared target; and request/ownership
generation. The schema and storage representation remain deferred.

Reconstruct the zipper against the identified immutable snapshot. A focus ID alone
does not recover the path through shared structure. Current process-local fresh
IDs are not a distributed identity scheme. A graph slice is sufficient only when
its omitted context is represented by an admitted boundary summary; otherwise
the receiving worker must obtain that context.

The suspended nanopass/proof work is separate from the zipper position. Transfer
an explicit continuation description and replayable solver request with retained
evidence, rather than depending on a live process stack or solver session being
portable. The receiving worker verifies schema, rule, target and dependency
compatibility. Publication returns through the owning snapshot's fold-in/admission
boundary, which excludes stale or duplicate completions. Worker placement does
not change the source program's target contract.

BAREWire is the existing candidate for the typed transport contract. Applying it
here needs an exercised schema and lifecycle; no actor migration or unikernel
deployment is established by this note.

## 7. Acceptance pressure before formalization

Add gates as these capabilities enter the pipeline: changed and unchanged region
interfaces; independent and shared proof supports; a withdrawn premise with a
remaining alternative derivation; a cross-family dependent claim; a newly added
binding/rule; cyclic stabilization; stale solver replies; wrong target/rule/query
identity; missing crossing hyperedge participants; and suspended work resumed
against an incompatible snapshot or path. Repeated scheduling and duplicate
completion must preserve the same admitted graph result.

Reachability and segmented-artifact gates include live→dead→live edits, deletion
of the last supporting root, deletion with an independent support remaining,
detached recursive components, changed capture/storage identity, a changed
exported representation, and changed startup ordering. Exercise undo/redo,
failed edits followed by repair, reordered/duplicate worker completions and
replacement of a segment during an in-flight link. Verify actual symbol sets,
relocations and startup behavior as applicable, including rejection of stale
object/evidence combinations. Cover both unchanged interfaces that permit reuse
and changed interfaces that force dependents to rebuild. Change a toolchain or
link input while keeping PSG facts unchanged and check the resulting invalidation.

Compare incremental results and diagnostics with a fresh check of the same inputs.
Measure affected-region size, unnecessary recomputation, retained evidence,
dispatch count, memory and latency on the FidelityHello variants and larger
application oracles. Equivalent artifacts or specified behavior remain a separate
gate after graph equivalence and proof freshness. These observations will inform
the eventual formal input/output and recompilation-boundary contracts.
Fresh/incremental agreement establishes consistency between the paths. Retain
independent source/specification, negative-admission and artifact/behavior gates
to detect a defect shared by both implementations.

## 8. Baker settlement and extensible Alex witnessing

Baker construction and Alex observation have different responsibilities and
topologies. Reusable navigation laws can serve both, but sharing one concrete
zipper type is not a requirement. Baker's ingredients and recipes construct and
relate facts; its pass machinery owns propagation, readiness and settlement.
Attention to a joint constraint may involve several graph participants beyond
the structural path. Alex's positional zipper serves the settled program
structure and scope required by its compositional pull witnesses. Neither
responsibility requires placing a solver or mutable semantic state in a zipper.

Baker saturation needs an explicit account of when applicable work has settled,
when progress depends on unavailable facts, and when constraints conflict.
Quiescence on a partial graph is not sufficient evidence of witness readiness.
An editor can retain that partial graph and expose its remaining prerequisites;
a required commitment boundary checks the readiness of the demanded region.
Budget exhaustion or cancellation cannot stand in for a fixed point. The laws
for refinement, cycles and termination remain obligations of the affected
analysis families, including dimension, range and placement separately.

A lazy fixed-point binding between witness functions connects compositional
references. It establishes neither a second semantic saturation engine nor
permission to build an imperative or recursive subtree emitter. Alex continues
to consume settled consequences. Preserving source claims through changed target
operations is a separate obligation with its own correspondence and checking.

Before witnessing, an eventual capability analysis should establish that the
selected Elements/Patterns/Witnesses cover the demanded settled constructs for
the selected target, and that their prerequisites are present. MLIR verification
and applicable lowering/correspondence checks remain subsequent gates. The
coverage analysis itself is subject to dependencies on the component catalogue,
target profile and rule versions.

External component assemblies can extend that catalogue under the same contracts
as built-in components. Their future admission record needs component/provider
identity and version, supported construct/target combinations, required settled
facts, consumed and produced evidence, applicable preservation method, and a
versioned documentation reference. This note does not select a loading ABI.
An assembly that needs a new semantic fact must identify the owning Baker
extension and its obligations; it cannot reconstruct that fact in a witness.

Lattice should preserve this distinction in failures:

| Failure | Explanation and attribution |
|---|---|
| A required PSG fact is unresolved or absent | Show the requested fact, its source/elaboration origin, participants, owning analysis and pending or failed premise; a boundary-contract defect may be in the compiler rather than in the source program |
| No applicable witness covers a settled construct | Show the construct and selected target, required capability, considered component identities and their declared applicability; do not report a false type error |
| A selected component fails verification or correspondence | Show its provider/version, element/pattern/witness identity, original PSG site, affected claim and generated operation/artifact location; link the component's matching documentation |

The compiler service supplies those structured causes and snapshot identities.
The editor can present a concise source diagnostic, related source/declaration
locations, and an expandable component trace. A deep MLIR location needs retained
origin correspondence to reach the correct Baker construction; guessing from an
operation name or source line is insufficient. Missing correspondence is itself
a boundary failure. Generated operations with multiple origins retain those
contributors rather than assigning an arbitrary single cause.

The ledger direction in [Obligation Residency](Obligation_Residency_Design.md)
comes from HelloProof's source/artifact reconciliation. A concrete current family
is [static-storage correspondence](../src/MiddleEnd/Alex/Traversal/StaticStorageValidation.fs),
with [artifact mutation tests](../tests/StaticStorageRegression.fsx). Such checks
cover their implemented families; the proposed external-component admission
must supply its own applicable coverage. The ledger is neither a general sandbox
nor a universal semantic proof.
An external or built-in lowering can proceed under an admitted preservation
argument or the applicable rechecking route; redispatch must establish the actual
lowered claim and its correspondence, not merely repeat the source query.
Upstreaming a component changes its maintenance home, not its proof status.
Add rejecting cases for absent coverage, incorrect prerequisites, dropped
participants/anchors, mismatched provider/rule versions and corrupted operations.

## 9. Native Incremental and bootstrap investigations

The owner's subsequent direction makes native `Incremental<'T>` the destination
for this language work and a prospective building block for Composer's own
incremental execution. REPL use, larger builds and CI supply future workloads.
The governing work already exists in [R-04](PRDs/R-04-IncrementalFoundations.md),
[R-05](PRDs/R-05-IncrementalDynamism.md),
[R-06](PRDs/R-06-IncrementalIntegration.md) and the
[incremental specification](../../clef-lang-spec/spec/incremental-computation.md).
That specification already acknowledges adaptive computation and IcedTasks'
cold-first influence. Influence is distinct from adopting a bootstrap package.

The capability gates are:

- Establish the ordinary functional surface and its NTU admission, captured
  behavior, derived/custom cutoff functions, tracked reads/effects, cached state,
  demand and ownership. A CE facade is a later expression of those same operations.
- Exercise native stabilization with static joins, independent invalidations,
  equal-output cutoff, cold construction and multiple instances. Then exercise
  dynamic dependencies and replacement with explicit retirement and bounded
  storage. Baker owns the plan and obligations; Alex witnesses its settled
  portable forms. Fidelity.UI supplies compositional pressure and FidelityHello
  variants supply precise positive and rejecting oracles.
- Before Composer consumes that machinery, supply the topological region
  interfaces, analysis read dependencies, proof supports and revision publication
  contracts above. Application-value equality alone cannot validate a cached
  compiler judgment. Keep a fresh-check reference for REPL edits and build/CI
  cache results. Any host/native boundary needs its own admitted representation
  and lifetime contract.

These are dependencies to establish, not a fixed calendar or a requirement to
complete every actor/CE feature before a useful native incremental slice.

The September 25 [interactive compiler workbench](Interactive_Compiler_Workbench.md)
adds a separate Composer-owned bootstrap investigation: evaluate SageFS as a
persistent host for the real CCS/Baker/Alex pipeline while coverage work proceeds.
Its [WB milestones](Interactive_Compiler_Workbench.md#milestones) distinguish the
host pilot, shared sessions/proof responsiveness, native ORC execution and client
integration. Keeping the compiler resident establishes neither selective
recompilation nor native retained-value semantics. Compiler hot patches require
generation-aware invalidation; fresh persisted-source checks remain the reference.
This work reuses the proof service and the contracts in this document rather than
introducing an alternative dependency engine or placing work/solver state in Alex.

Two requested .NET bootstrap candidates were reviewed on September 19:

| Candidate | Evidence and bounded role | Roadmap disposition |
|---|---|---|
| [Incremental.NET](https://github.com/fsprojects/Incremental.NET/tree/67c7e69cdbcb50ad5cce2b880d970356f131a96e) | The reviewed head is `67c7e69c`, September 6, 2018. Its [README](https://github.com/fsprojects/Incremental.NET/blob/67c7e69cdbcb50ad5cce2b880d970356f131a96e/README.md) leaves dynamic `Bind` and package publication on the roadmap. Its [implementation](https://github.com/fsprojects/Incremental.NET/blob/67c7e69cdbcb50ad5cce2b880d970356f131a96e/Core.fs) supplies fixed map arities and explicit stabilization, without compiler support/provenance or regional retraction contracts. | Retain as an evaluated reference. The observed failures below exclude production adoption for the proposed compiler substrate without substantial repair and new conformance evidence. |
| [IcedTasks](https://github.com/TheAngryByrd/IcedTasks/releases/tag/v0.11.9) | Latest release observed: v0.11.9, September 5, 2025. [Reviewed current source](https://github.com/TheAngryByrd/IcedTasks/tree/c51e9fc63fb0c78887f5c418b0530453a2b2cf80) is newer. Cold/cancellable builders can help host proof-worker composition; they do not supply dependency invalidation or Clef CE semantics. | A bounded optional experiment beneath the existing proof service, after package/toolchain compatibility and lifecycle tests. No package dependency was added. |

The Incremental.NET review loaded its unmodified pinned `Core.fs` into .NET SDK
10.0.401 FSI. Updating only one independent `map2` input raised
`NullReferenceException`; an initial mapped `.Value` of 5 had a
`.VersionedValue.Value` of 0; a throwing computation left the source updated and
its derived value old; and an acyclic 105-map chain hit the iteration guard.
These are observed characterization results, not upstream test-suite results.
The temporary probe, output and source-identity metadata are retained at
`/tmp/incremental-net-review-opsuvf21/`; no package install or project restore was
used. Its `netstandard2.0` source loaded in this host, but the original project
and old test toolchain were not compatibility-tested.

For IcedTasks, a useful experiment would compare a token-aware worker with the
current [ProofDispatch](../src/CCS.Editor/ProofDispatch.fs), preserving the
[server's](../src/Lattice.Server/Server.fs) generation-owned shared query tasks,
individually cancellable waits and final generation/version checks. Test solver
timeout/termination, queue admission, failed siblings, cleanup and late replies.
From the reviewed [task combinators](https://github.com/TheAngryByrd/IcedTasks/blob/c51e9fc63fb0c78887f5c418b0530453a2b2cf80/src/IcedTasks/CancellableTask.fs),
concurrent starts do not establish sibling cancellation and draining on failure.
Cooperative cancellation does not terminate cvc5; existing process ownership must
remain explicit. Keep multi-waiter cached results as started `Task` values;
pooling requires a separately demonstrated use case.

The [released project](https://github.com/TheAngryByrd/IcedTasks/blob/v0.11.9/src/IcedTasks/IcedTasks.fsproj)
targets .NET Standard, net6 and net9. Current upstream has net10 tests, but this
audit did not build the released package with Composer's net10.0/FSharp.Core
10.1.401 combination. Measure allocation and latency against the current host
before selecting it. Neither package changes Baker's semantic authority, the
positional zipper contract, or Alex's pull witnessing architecture.
