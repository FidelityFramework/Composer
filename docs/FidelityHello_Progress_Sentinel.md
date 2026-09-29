# FidelityHello progress sentinel

September 28, 2026. Track language support by observable application behavior and
the contracts required to justify it. Internal test counts are supporting evidence,
not substitutes for an application completing its pipeline.

## Measured position

The fresh complete census compiled and ran **1 of 51** manifest applications,
unchanged from the preceding census. All 51 produced final PSG dumps. Only
HelloWorldDirect reaches execution and matches its oracle. The run completed in
536.0 seconds: 49 compilation failures and one 360-second timeout on
16_SeqOperations. The other 50 samples' source diagnostics match the preceding
census. The timed-out sample's final PSG differs only in its timestamp; its
obligation ledger and SMT query are byte-identical. This is an incomplete
diagnostic measurement, not source recovery. The ownership correction increases
no measured native coverage.

An isolated rerun with byte-identical compiler binaries and the same limit
completed in 328.23 seconds with exactly the previous 1,633 source errors.
Together the completed measurements reproduce all 51 diagnostic multisets;
the full-census timeout remains recorded. This establishes termination on the
isolated run, not a diagnosis of the compilation cost.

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

## Current 04a prerequisite: proposals before reservation acceptance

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
order or MLIR-to-ELF preservation. Lifetime proof-tier classification remains open.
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
runs have not been reproduced by the current compiler. The current 51-entry
manifest and historical 24-entry cohort are not an exact sample-for-sample parity
measurement. A recovery entry must identify source, proof, artifact and execution
frontiers separately and retain remaining blockers even when diagnostics fall.

## Next end-to-end sentinel: 04a_ProgramClosures

The existing work sequence already targets this application. Its next observable
milestone is native execution matching the manifest: three `formed` lines, then
`start`, `first`, `second`, `alias`, `shared`, with exit 0 and no `FAIL` output.
This exercises startup effects, distinct dimensional closure instances, shared
aliases, repeated calls and deferral of an unused argument's effect.

The critical path has two connected parts: Baker must form complete factory
allocation proposals and their required obligations before accepting residence;
the published facts and Composer backend must then establish the writable-storage
claims and affected lowering checks. The current artifact refusal is the first
visible stop, not evidence that the source proof inventory is already complete.
The current factory boundary is
`/home/hhh/.codex/work/clef-2026-09-28-environment-obligations/NEXT.md`.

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
