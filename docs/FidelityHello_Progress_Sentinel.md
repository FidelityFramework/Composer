# FidelityHello progress sentinel

September 28, 2026. Track language support by observable application behavior and
the contracts required to justify it. Internal test counts are supporting evidence,
not substitutes for an application completing its pipeline.

## Measured position

The fresh complete census compiled and ran **1 of 51** manifest applications,
unchanged from the preceding census. All 51 produced final PSG dumps. The remaining
50 fail compilation; only HelloWorldDirect reaches execution and matches its oracle.
The latest run completed in 491.0 seconds; every sample's source diagnostics match
the preceding census. The latest inventory correction does not increase native coverage.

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
Sample 06's diagnostics are unchanged. All four complete revision-6 narrow gate
outputs are byte-identical to the preceding cohort, including Hello World execution.
Evidence: [checkpoint](C_F_Checkpoint_2026-09-26.md)
and `/home/hhh/.codex/work/clef-2026-09-28-coverage-recovery/PROGRESS.md`.

## Current 04a prerequisite: retain failed storage authority

The writable inventory now retains an already-stated reachable static allocation
when its startup plan or writable authority disappears. It remains unresolved;
an empty copied inventory no longer validates by silently dropping that allocation.
Source storage validation also locates current allocations missing from the copy.
Ten closure/Lazy regressions pass. Full clef is 1,618/1,838 with the same 220
failures; PSG is 91/91, Alex 219/219, and Composer retains 294/304 with the same
ten failures. All four full narrow gate outputs are unchanged. Evidence is retained in
`/home/hhh/.codex/work/clef-2026-09-28-factory-proposals/after/`.

This is failure retention for existing residence claims. It does not enumerate
factory proposals rejected before a static claim exists, create their required
obligations, settle lifetime coverage, or admit writable native storage. Those
remain the next owning recipe and backend contracts on the 04a path.

Temporal breadcrumb: a failed or missing premise must not erase the allocation
whose validity depends on it. Keep current unresolved identities visible alongside
earlier accepted evidence; earlier acceptance cannot justify the current revision.
The current reading and comparison are cached once per graph. No general temporal
history or asymptotic bound is established.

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
The current factory review is
`/home/hhh/.codex/work/clef-2026-09-28-part2/factory-environments/NEXT.md`.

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
