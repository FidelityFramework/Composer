# FidelityHello progress sentinel

September 30, 2026. Track language support by observable application behavior and
the contracts required to justify it. Internal test counts are supporting evidence,
not substitutes for an application completing its pipeline.

## Current measured position — September 30

Original `04a_ProgramClosures` now executes with its unchanged oracle: three
`formed` lines, then `start`, `first`, `second`, `alias`, `shared`; exit 0.
Admission covers program environments with one copied integer or Boolean field, exact source
reservation/order/layout premises, LLVM accesses and writable ELF objects.
Retained references, general capture lifetimes and instruction-equivalence
proofs remain outside this result. [Native evidence](/home/hhh/.codex/work/clef-2026-09-30-parity/artifact/IMPLEMENTATION-REVIEW.txt).

`04d_IncrementalScalarRegions` also executes through a live project session.
Cold and unchanged checks print `stable\nbefore\n`; changing only `changeable`
prints `stable\nafter\n`, all exit 0. Unchanged checks retain both scalar
witnesses/objects; the edit retains `stable` and rebuilds `changeable`.
The common region rebuilds on each fresh project check; every generation runs
the complete current proof envelope. See [project sessions](Incremental_Project_Sessions.md)
and [exact edit evidence](/home/hhh/.codex/work/clef-2026-09-30-parity/incremental/driver04d-after/accepted.tsv).

New `04e_RealComparisons` executes its six IEEE comparison oracles with measured
operands. A separate session experiment on a copy of that actual project compiles
7/1/2 objects and retains 0/6/5 across cold, unchanged and one-function-edit
generations. Every retained object keeps its actual path and SHA-256; the changed
object's bytes and the expected output line change. This extends bounded scalar
reuse to source-settled, same-format real comparisons. Real arithmetic and broader
capture/storage support remain separate work; every generation still receives
full source and MLIR proof dispatch.

The comparison continuation's full suites report Clef **1,765/1,985**, same 220
failing names; Alex **227/227**; Composer **329/339**, same ten failing names.
Compiler/test source hashes stayed fixed across validation; documentation was
authored separately. PSG is unchanged at schema 7; its preceding **91/91** suite
was not rerun for this slice. Lattice's final scheduling check also passes against
that compiler snapshot, including cancellation while awaiting a shared check.

The preceding complete census retained **3/52 native passes**
(01, 04a, 04d), 49 compile failures and no skips/timeouts. Its 14a result still
reported six source errors; 14b reached the single closed scalar environment
artifact limit.

The comparison continuation's completed full census, before the current lazy-source
repair, records **4/53 native passes**: 01, 04a, 04d and
new 04e, each matching its stdout oracle with exit 0. The other 49 refuse
compilation; none is skipped or timed out. All 52 prior manifest/input/oracle
records and compile/run outcomes remain unchanged; 04e is the only addition.
The run took 1,076.2 seconds with two jobs. Source and compiler snapshot checks
passed; this timing is a run observation, not a speed comparison.
[Census evidence](/home/hhh/.codex/work/clef-2026-09-30-coverage/census/SUMMARY.txt).

At that checkpoint, 04b reached a `dimension_application` source-proof refusal
(`sat`); 04c lacked an admitted typed memory `View` operation; 14b exceeded the
one-environment artifact contract. 14a aborted source preparation because a
retained generic lazy thunk had a `NodeId -1` unit formal. Its empty printed
source-error inventory was not evidence of source acceptance: the diagnostic
report never completed.

The lazy-source repair now creates resident unit formals before saturation and
preserves actual capture identities, including shadowed `_unit` bindings. The
subsequent frozen full suites reported Clef **1,775/1,995**, same 220 failing names,
and Composer **333/343**, same ten. All ten new source cases and four lease-release
cases pass. Unchanged Alex/PSG source bytes justify retaining their preceding
results without rerunning those suites.

That **six-sample** native check retained the same four passes, with no
skips/timeouts. 14a completed its source diagnostic report and discharged all
287 source obligations; Alex's PSG integrity gate then refused a lazy-thunk
declaration without its required `Emission.Storage.Lazies` row. 14b retained the
one-environment artifact refusal. Source and private compiler closure checks passed.
This moved 14a beyond the aborted check, but established neither native lazy
recovery nor a new full-53 census.
[Selected validation](/home/hhh/.codex/work/clef-2026-09-30-lazy/verify/final/native-comparison/summary.json).

The callable-publication follow-up keeps unreachable generic lazy templates as
source history without emitting runtime declarations for them; live thunks still
require validated layouts. All three new regressions pass. Current full suites
report Clef **1,778/1,998** and Composer **333/343**, with the same 220 and ten
failing names. The latest six-sample run again retains four native passes and two
refusals, without skips/timeouts. 14a now passes PSG integrity and both source and
MLIR discharge (**287 `unsat` each**), then reaches the same single closed scalar
environment artifact limit as 14b. Source, oracle and compiler closure checks pass;
the earlier full-53 census was not rerun.
[Latest validation](/home/hhh/.codex/work/clef-2026-09-30-lazy/callable-publication/final/native-comparison/summary.json).

The [compact incremental snapshot](incremental-compilation/2026-09-30-snapshot.md)
and [measurement walkthrough](incremental-compilation/method.md) explain current
reuse, proof-dispatch ratios and integrity checks. Full development receipts remain
outside the repository under `/home/hhh/.codex/work/clef-2026-09-30-coverage/`
and the preceding `clef-2026-09-30-proof-scope/` archive.
Complete F/C parity remains unestablished.

## Named Composer acceptance blockers — September 30 investigation

The observer checkpoint's complete run passed **342/352** and failed the ten
cases below. An unchanged failing-name set establishes no added regressions in
that run; it does not make the failures acceptable. All four groups concern the
compiler's current remit. Several stop in fixture setup, before the integrity
assertions named by the tests can execute.

| Baseline group | Actual failure and consequence | Owning repair |
| --- | --- | --- |
| Six `ProgramSequencePatternTests` cases | Complete source checking fails before Alex. The untruncated probe finds 12 generated continuation-PC bindings/references without value ranges, two dependent dispatch-carrier errors, and missing memory/spatial domains. Platform resolution has no findings. Template allocation identity, forwarding without replay and four authority-refusal assertions are unexercised. | Baker must retain the exact finite control range at construction and validate initialization, writes and reads before numeric settlement. |
| Two `SequenceBoundaryTests` cases | Guarded-loop and delegation fixtures fail complete source checking before provenance and frame-less-refusal assertions. Both expose the numeric problem; delegation also has three independent residence/copy refusals. | Sequence numeric construction first; diagnose allocation/activation and fresh-copy authority separately. Later placement cannot excuse missing lifetime premises. |
| `StringBoundaryTests`, `toBytes` | Source checks and proof dispatch succeed, but Alex rejects two adaptations. Baker's store operands name guarded blocks 230/277 while their exact numeric meets name resulting reads 314/336. Mutation-isolation execution and MLIR verification are not reached. | Baker's memory/copy settlement must consistently name the actual value and retain the original guarded evaluation and its participants. |
| `StringComparisonWitnessTests`, `alias` | Source checks and proof dispatch succeed. Call 105 holds `i64`; transparent block 106 forwards it, but its numeric publication independently requires `i8`. Alex's result-carrier gate refuses. | Baker's transparent-block carrier selection must preserve the actual result carrier; Alex must retain its strict comparison. |

The exact failing names under `Alex.Tests` are:

- `ProgramSequencePatternTests.program references read exact template code and allocation without replaying formation`
- `ProgramSequencePatternTests.program binding forwards the actual witnessed pair without allocation or replay`
- `ProgramSequencePatternTests.program sequence references refuse changed authority or occurrence without emitting operations`, with `defect: "storage"`, `"startup"`, `"foreign-focus"`, and `"foreign-graph"` (four cases).
- `SequenceBoundaryTests.checked delegation retains origin and ownership without authorizing frame-less witnessing`
- `SequenceBoundaryTests.checked guarded loop retains evaluation facts without authorizing frame-less witnessing`
- `StringBoundaryTests.actual string conversions retain independent snapshot storage before subsequent mutation`, with `direction: "toBytes"`.
- `StringComparisonWitnessTests.actual registry witnesses source string extents through callable forms`, with `form: "alias"`.

The nodes above are occurrences already present in the PSG. This failure is not
Alex inventing graph identities. The separate current SSA naming arrangement
and the owner's requirement for stable settled regions with legal internal
renumbering are recorded in the
[incremental assignment contract](Nanopass_Incremental_Contract_Direction.md#27-source-owned-value-assignment-and-legal-local-renumbering).

[Baseline results](/home/hhh/.codex/work/clef-2026-09-30-lazy/llvm-observer/final/composer.trx)
and complete diagnostic probes under
`/home/hhh/.codex/work/clef-2026-09-30-lazy/llvm-observer/failure-triage/`
retain the exact failures. Twelve new counter/memory source cases were run and
failed before their repairs; the original failing Composer alias test and its
frozen graph probe establish the transparent-carrier defect.

At the requested commit checkpoint, all ten original Composer cases have passed
their focused checks; the latest sequence-only run is **8/8**. The stronger Clef
residence/ingress run is **66/67**, with one new positive regression still failing:
`Program delegation retains exact ordered global read and current slot residence`.
Complete checking accepts that source, but re-reading the final graph refuses
the persistent-frame write at node 236 (`StoredAt`), leaving the expected program
sequence instance rows absent. Its negative variants are not accepted as
discriminating evidence until the unchanged baseline re-read succeeds. This is
unfinished Baker residence work, not an accepted fixture exception. The four full
suites and new native distribution validation remain unrun for this checkpoint;
Bozzetto continues to use the preceding pinned compiler.

## Historical measured position — September 29

The September 29 complete census compiled and ran **1 of 51** manifest
applications, unchanged: HelloWorldDirect matches its oracle. All 51 completed
within the existing limits in a 476.1-second run: one native pass, 50 compilation
failures and no timeouts. Forty-four source diagnostic multisets match the
reference exactly; seven differ only by verified one-to-one generated-identity
renaming after earlier obligation birth. Error codes, locations, counts and other
message text are unchanged. The exact 33 changed lines remain recorded.

16_SeqOperations completes in 312.875 seconds with exactly the prior 1,633 source
errors, byte-identical to the pinned completed isolated reference. The preceding
September 28 full census took 536.0 seconds and timed this sample out at 360
seconds; its same-limit isolated rerun completed in 328.23 seconds. Those failures
remain historical evidence. Completion here is not a diagnosis of compilation
cost or a performance claim. Final binaries, source hashes and exact comparisons
are in `/home/hhh/.codex/work/clef-2026-09-29-closure-lifetime/after/`.

| Oracle | Latest measured frontier | Observable progress |
| --- | --- | --- |
| 01_HelloWorldDirect | Native output matches; exit 0 | Existing baseline preserved |
| 04a_ProgramClosures | Zero source diagnostics; artifact admission refuses writable program storage | Earlier correction removed five source errors; native execution remains blocked |
| 04c_DefaultDemand | Zero source diagnostics; artifact admission refuses View | No end-to-end advance; binding-demand semantics also remain unresolved |
| 05_AddNumbers / 06_AddNumbersInteractive | 234 / 366 source errors | 05's integer union payload now retains `[42,42]`; neither runs |
| HelloProof | Three source errors | No advance in the latest correction |

Baker's union payload transfer passes eleven new regressions and recovers 114
existing source-suite failures, with no new failures: 1,608/1,828 pass, 220 fail.
PSG 91/91 and Alex 219/219 pass; Composer retains its same ten failures (294/304 pass).
Sample 05's exact 257→234 diagnostic delta removes 24
errors and adds one CCS8011 at an already-unbounded formatter subtraction; the
once-per-binding diagnostic moves after an earlier subtraction becomes bounded.
Sample 06's diagnostics are unchanged. For that recovery, all four complete revision-6 narrow gate
outputs were byte-identical to the preceding cohort, including Hello World execution.
Evidence: [checkpoint](C_F_Checkpoint_2026-09-26.md)
and `/home/hhh/.codex/work/clef-2026-09-28-coverage-recovery/PROGRESS.md`.

## Callable-slot initialization order, September 29

The owner approved the bounded proof-tier division: Baker retains complete
allocation/capture/use-scope premises, cvc5 checks supported finite containment
and order conditions, and reusable resource laws remain separate Rocq work.
Unsupported lifetime claims remain unresolved. This slice implements only the
callable-slot initialization-before-read condition.

A failing source mutation demonstrated that an earlier alias initializer could
read a later uninitialized closure slot while the startup plan remained valid.
Baker now births a required pending obligation from each callable value intent,
retains current role/ordinal/group read occurrences, and states complete finite
ordering arithmetic when the scopes are known. Renewal preserves the obligation
identity and birth record; a known early read yields a real solver counterexample.
Missing startup, invocation scope, references, direct operands and residual or
unidentified captures remain pending. Independent tests first reproduced the
capture and direct-operand census omissions before their fixes.

Native pending obligations have no solver term or query hash and cannot publish.
PSG schema 5 carries only ready order bodies; Alex transcribes their arithmetic.
The editor and VS Code client display unavailable premises without dispatching a
solver. All fifteen added source tests pass. Full Clef is 1,659/1,879 with the
same 220 failing names; PSG is 91/91, Alex 219/219 and Composer 307/317 with the
same ten failing names. Twelve added Composer cases check both actual cvc5
dispatch forms; the editor dispatch checks and 43 client tests pass.

Original 04a rises from 134 to 138 obligations, and its reduced case from 127 to
131: four order claims each, all unsat in both forms. The three distinct
environment reservations and shared alias remain. Both retain zero source errors
and writable-storage artifact refusal. Hello World's and 04c's complete narrow
gates are unchanged; HelloProof retains three source errors and gains one order
claim (52 to 53). Early obligation birth renumbers later static allocation symbols
in 04a's program text. Its original gate hash difference remains recorded; an
additional bijective SSA/static-symbol renaming comparison finds identical
operations, constants and types. This is not a lowering-equivalence proof.

Captured-storage lifetime, strictness/termination and initialization preservation
through lowering remain open. The new order family also remains unsupported at
artifact admission. Exact evidence and the next owning contract are in
`/home/hhh/.codex/work/clef-2026-09-29-closure-lifetime/after/README.md`
and its parent `NEXT.md`. No native coverage gain is established by these checks.

## Bounded construction on the 04a prerequisite path

The ownership walk now checks shared ancestry once per site/initializer query,
retaining universal parent checks and the first occurrence of each dependency.
A twelve-level branch diamond falls from 20,479 intermediate entries to its
40 distinct dependencies; 128 levels produce 388. Thirteen new cases pass, and
the complete suites retain the same failure sets: Clef 1,644/1,864, PSG 91/91,
Alex 219/219, Composer 295/305. All four complete narrow gate outputs are
byte-identical to the preceding reservation cohort, including native Hello World.
04a retains 134 discharged obligations in both forms and the writable-storage
artifact refusal. There is no new lifetime or native execution claim.

This closes hidden path expansion before downstream deduplication. It is a
temporal-history construction breadcrumb; repeated queries and shared premise
sets still preclude an overall linearity claim. Exact evidence and the remaining
source contract are in
`/home/hhh/.codex/work/clef-2026-09-28-bounded-ownership/after/README.md`
and its parent `NEXT.md`.

## Preceding 04a prerequisite: proposals before reservation acceptance

Baker now discovers reachable initializer environment proposals before accepted
startup, singleton execution, residence or writable-space coverage can filter them.
A missing layout/authority or failed capacity check retains an explicit reservation
obligation and located failure. The new PSG schema 4 carries role/ordinal/group
occurrences, including actual factory-call correspondence. Publication copies them;
Alex transcribes the already-stated arithmetic into SMT dialect.

Thirteen new source cases pass, including missing premises, repeated execution,
changed occurrence roles and a shared diamond that must not expand every path.
One new Composer test checks twelve valid/invalid reservations through both actual
cvc5 dispatch forms. Full clef is 1,631/1,851 with the same 220 failing names;
PSG is 91/91, Alex 219/219, and Composer is 295/305 with the same ten failing names.
04a now carries three individual environment reservations: its required inventory
rises from 131 to 134, all unsat in both source and MLIR dispatches. Its program
MLIR and writable-storage artifact refusal remain unchanged. HelloProof retains
three source errors and gains one reservation (51 to 52 obligations).

This follows the pushed late-inventory correction, which retained existing static
allocations when authority disappeared. Discovery here is bounded to retained
initializer relations; it does not reconstruct missing formation/startup relations
or settle transient storage for repeated initializer environments. Individual
capacity/alignment arithmetic is not lifetime, aggregate packing, initialization
order or MLIR-to-ELF preservation. Lifetime proof-tier classification remained open
at that checkpoint; the September 29 owner division is recorded above.
The current scope and next boundary are recorded in
`/home/hhh/.codex/work/clef-2026-09-28-environment-obligations/NEXT.md`;
final verification is in its sibling `final/` directory.

Temporal breadcrumb: proposal identity, current premises and prior acceptance are
separate. Equal node sets do not preserve changed roles, ordinals or groups. The
proposal walk stores direct initializer/allocation incidence and visits each node
once per initializer, with deferred bodies excluded. This avoids expanding shared
paths in this discovery step; it establishes neither general O(n) compilation nor
a temporal history engine. Existing admission paths and shared premises remain
scaling work. New anchors use recipe source occurrences, while their receipts
retain actual destination allocation identities.

## Historical recovery cohorts

Recovery means matching recorded observable behavior while moving its semantic
authority into CCS/Baker. Tightening Alex/backend alone cannot establish parity
where the previous lowering pipeline inferred missing source facts.

| Dated evidence | Recorded behavior | Current recovery frontier |
| --- | --- | --- |
| September 4 closure plan, 17/24 cohort | Includes native05 and several earlier console/control-flow samples |05's integer DU payload range is repaired; formatter loop ranges, dynamic strings and memory settlement remain blocked |
| September 26 v19/v20 waypoints | Lazy14/14a/14b, sequences16a/16h and selected matches have later native passing cohorts | Preserve these as recovery targets; September 4 failures do not establish their latest historical status |
| September 26 whole-graph correspondence |01/16h full/pruned:4/4 compile and execute | One artifact unit; no selective segment reuse established |

Exact cohort revisions and evidence references remain in
[Language coverage waypoints](Language_Coverage_Waypoints.md). Those historical
runs have not been reproduced by the current compiler. The September 29 51-entry
manifest and historical 24-entry cohort are not an exact sample-for-sample parity
measurement. A recovery entry must identify source, proof, artifact and execution
frontiers separately and retain remaining blockers even when diagnostics fall.

## Next boundary: local-cell and View artifacts

Preserve native 04a while closing source-owned local-cell residence and exact
stack-access correspondence. The last measured 04c boundary is View admission.
The [stack audit](/home/hhh/.codex/work/clef-2026-09-30-parity/default-demand/stack-audit/STACK-AUDIT.txt)
records missing premises; no general cell/view admission follows from 04a.

## Previous end-to-end sentinel plan — September 29

The existing work sequence already targets this application. Its next observable
milestone is native execution matching the manifest: three `formed` lines, then
`start`, `first`, `second`, `alias`, `shared`, with exit 0 and no `FAIL` output.
This exercises startup effects, distinct dimensional closure instances, shared
aliases, repeated calls and deferral of an unused argument's effect.

The critical path has two connected parts: Baker must finish complete allocation,
capture and use-scope lifetime premises and their supported containment claims;
the published facts and Composer backend must then establish writable-storage
accesses, initialization and affected lowering checks. The current artifact refusal is the first
visible stop, not evidence that the source proof inventory is already complete.
The current factory boundary is
`/home/hhh/.codex/work/clef-2026-09-29-closure-lifetime/NEXT.md`.

Track that same application through source settlement, published PSG integrity,
required proof checks, artifact admission, and expected execution. At each work
checkpoint record the exact frontier before and after, the command/evidence, and
the next blocking contract. If only an internal invariant advances, say explicitly
that the executable count has not increased and identify its dependency on this
application. Broader architecture work needs a concrete connection to that path.

After a family is supported, rerun the complete manifest to measure the benefit
to other applications and catch regressions. Keep application execution and fully
checked lowering as separate metrics: the general unchecked MLIR-to-executable
edge still prevents a complete proof-pipeline acceptance claim.

Temporal PSG/segmentation ideas remain captured research direction. A database,
general history engine or broader grade-axis work is not a prerequisite selected
for getting this sentinel through its current blockers.

The payload recovery adds a concrete temporal breadcrumb: a projection depends on
its ordered selectors and complete constructor/caller/write alternatives. A cached
payload range alone cannot justify reuse after those premises change. The new
stale-fact regression changes a literal while retaining old range annotations and
requires fresh facts to follow the current value. Future segmented provenance
should share those dependencies; this traversal establishes no linear cost bound
or persistent revision mechanism.
