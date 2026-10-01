# FidelityHello progress sentinel

October 1, 2026. Track language support by observable application behavior and
the contracts required to justify it. Internal test counts are supporting evidence,
not substitutes for an application completing its pipeline.

## Current measured position — October 1

Latest continuation: [finite local cells and current proof authority](#finite-local-cells-and-current-proof-authority--october-1)
reports **2,110/2,209 Clef tests passed, 99 failed**, with all 18 new controls
passing and no added failing identities. Four unchanged environment-factory
tests recover through bounded local-cell ranges. A fifth recovery corrects the
storage test's distinction between stale allocation proofs and fresh aggregate
overflow. Repeated numeric renewal cannot erase a withdrawn proof requirement.
The preceding PSG and Alex gates remain **103/103** and **227/227**; neither
contract nor middle-end source changed in this tranche. Composer now passes
**368/369**, including the new paired local-cell proof and foreign-revision
receipt check; missing
callable-Result transport remains the sole failure.
The chronological counts below describe earlier checkpoints.
The [October 1 provider promotion](#provider-promotion-and-lazy-artifact-boundary--october-1)
repeats six selected native samples and the live incremental workflow against a
fresh immutable distribution. It is not a new full native census.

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

At the synchronized commit checkpoint, all ten original Composer cases had passed
their focused checks; the sequence-only run was **8/8**. The stronger Clef
residence/ingress run was **66/67**, with one new positive regression still failing:
`Program delegation retains exact ordered global read and current slot residence`.
Complete checking accepted that source, but re-reading the final graph refused
the persistent-frame write at node 236 (`StoredAt`), leaving the expected program
sequence instance rows absent. Its negative variants were not counted as
discriminating evidence while that unchanged baseline failed.

The continuation repairs that source contract. Baker checks the persistent
iterator's complete current access census against its retained acquisition,
suspension cut and owned child region. A second defect was independent: the
program-storage validator assumed exactly two layout proofs. The outer frame
actually preserves its original 56-byte persistent layout and its scratch proof,
then adds an owned-region proof for a 16-byte child, yielding 72 bytes. Admission
now validates that exact chain, including the child frame and original alignment,
and retains the complete per-allocation residence derivation through the final
storage inventory and witness contract. Multi-member family envelopes remain
outside this admission path.

The focused run is **94/94**. Each mutation starts from full source checking and
both valid final program instances. Six layout mutations leave the stored instance
row intact while changing its supporting proof or region; the current reader must
refuse it. A separate withdrawal keeps residence valid but removes a stored borrow
row, which must also revoke the instance. Tests check retained edge tuples and
participant propagation, rather than treating a successful recomputation alone
as evidence that the graph carries its premises.

The following unfiltered suites completed against the frozen source vector:

| Suite | Passing / total | Change from the retained baseline |
|---|---:|---|
| Fidelity.PSG | 91 / 91 | Unchanged |
| Clef | 1,852 / 2,049 | 51 added tests pass; 23 former failures now pass; 197 failures remain |
| Alex | 227 / 227 | Unchanged |
| Composer | 352 / 352 | All ten failures listed above now pass |

Every baseline test identity remains present; there are no added failures. The
23 recovered Clef cases comprise ten continuation-call cases, nine program-sequence
cases, two demand-projection cases and two storage-witness cases. Remaining
failures include numeric range and memory/borrow contracts, nine stale ordinary
demand rows and six continuation-meet lookup failures. The four program-cell cases
still stop in fixture checking before their authority assertions; they do not
establish authority-validator coverage. Exact identities, diagnostics, source
diffs and tested assembly hashes are retained externally under
`failure-triage/repairs/final` and `failure-triage/clef-current-families`.

This establishes the bounded source repair and the complete Composer test result,
not general sequence-native acceptance or selective lifetime-proof reuse. The
stored/current borrow inventory is still revalidated as a whole; incremental
reuse of its completeness claims needs the
[complete-use and absence dependency contract](Nanopass_Incremental_Contract_Direction.md).
The subsequent six-sample native run preserved all four controls:
`01_HelloWorldDirect`, `04a_ProgramClosures`, `04d_IncrementalScalarRegions` and
`04e_RealComparisons` compiled and passed their unchanged execution oracles.
`14a_LazyScalarResults` and `14b_LazyStringViews` both still refuse native artifact
publication with `Only one closed scalar environment schema is currently admitted`.
There were no skipped or timed-out samples. The candidate is a hashed copy of
Runner's compiler snapshot, with its four principal assemblies matched against
the full Composer test closure; source vectors match across both runs.
Receipts are in `failure-triage/repairs/native-final`. This is a six-sample check,
not a new full census. Bozzetto continues to use its preceding pinned compiler;
the new candidate has not been deployed.

The same candidate was then checked against the unchanged `16g` sequence-startup
sample using the public RunnerCore harness. Its source diagnostic multiset fell
from **65 to 41**: 24 removed, 41 retained and none added, with no normalization.
The removed diagnostics are 23 missing finite-carrier reports and one dispatch
selector report. Accumulator/addition/call ranges and memory/spatial settlement
still block compilation. The process exited 1 after 24.4 seconds without a timeout;
no native execution occurred. Compiler, host, source, sample and oracle hashes
were checked. Two earlier wrapper-compilation failures did not launch the compiler
and are excluded. The exact comparison is retained in
`failure-triage/next-samples/16g-evidence-review`; this establishes a source-diagnostic
reduction, not a new native pass or a compilation-speed comparison.

The finite-sequence follow-through adds a bounded source contract for sums over
fresh, unescaped iterators with admitted acyclic producer control. Baker retains
the source control, consumer, writer and effect premises; PSG schema 9 carries
the finite-pull certificate and separate additive enclosure. Alex transcribes
the supplied arithmetic. A successful-pull bound is not a termination proof.
The direct `SequencePullBound` and `SequenceAccumulation` support rows are not
complete proof-cache keys: source reanalysis and the runtime handoff still
revalidate the current census and paired proof inventory. See the
[source revalidation contract](Nanopass_Incremental_Contract_Direction.md).

At that checkpoint, the focused source run passes **29/29**; **14/14** certificate
tests exercise both actual cvc5 paths, including source SMT and MLIR-exported
queries. Full suites report PSG **91/91**, Alex **227/227**, Clef **1,875/2,063**
and Composer **366/366**. All fourteen new source cases pass. The nine recovered
LoopRange cases now check their exact expected source refusals before exercising
the original residual assertions. The other **188 failures remain unresolved**;
no baseline test identity disappeared and no new failing identity was added.

The frozen **seven-sample** native check retains four passes—01, 04a, 04d and
04e—with unchanged output oracles. 14a and 14b retain their single closed scalar
environment artifact refusal. `16g_SequenceStartup` completes source checking
with **17 errors, down from 41**: exactly 24 removed and none added. The named
summation function and its caller diagnostics clear; main's two direct sums and
memory/spatial settlement still block compilation, so 16g does not run. No sample
is skipped or timed out. Source, sample, oracle and private compiler closure
checks pass. The fresh candidate remains undeployed; this selected check is not
a new full-53 census or a performance comparison. Receipts are retained under
`failure-triage/next-samples/16g-verification-prepared` and
`failure-triage/next-samples/16g-current-native-comparison` in the external work
directory used above.

The first repair cohort for those 188 failures has a separate full Clef result:
**1,901 passed / 2,067 total, 166 failed**. All 22 targeted failures now pass,
all prior identities remain, and four added negative controls pass. Nine tests
renew their ordinary-demand prerequisite after deliberate graph edits; three
lazy mutation tests now get past the same prerequisite to check stale-bound
retraction; six synthetic continuation tests declare their platform offerings;
and four residence tests use a bounded shared counter, with the original
unbounded recurrence retained as an explicit refusal test. Original contract
assertions remain. These are test-fixture and expectation repairs, not 22 new
language or native capabilities. The focused run is **102/110**, retaining eight
unrelated failures. The initial fixture edit failed to compile and is retained
as a failed attempt; the reported counts come from completed later runs.
Exact diagnostic contracts, unchanged test identities, source snapshots and the
tested binary closure are retained externally under
`/home/hhh/.codex/work/clef-2026-09-30-lazy/green-188/full-clef-run1`.

The next source-and-fixture cohort reports **1,977 passed / 2,109 total,
132 failed**. All 2,067 preceding test identities remain, all 42 new controls
pass, and no failing identity was added. This recovers 34 further failures,
or **56 of the original 188**. The remaining 132 are unresolved work, not an
acceptance allowance. Four unchanged `StaticStringLayoutTests` also recover,
including the test that keeps concrete layout counterexamples satisfiable.

Baker now retains the logical 0..255 range of string-comparison bytes, the byte
count of private inline valid UTF-8 `String.fromBytes` inputs, and lengths from
validated lazy-string origins. These facts grant no physical storage or target
carrier offering. Mutation controls first establish positive admission, then
damage current structure, uses or lazy protocol. In one control the node IDs
stay fixed while a valid byte becomes invalid UTF-8: fresh range analysis must
withdraw the resident length-one bound and issue CCS8011 at the length expression.
Kind and children supply native source incidence; optional recorded copies must
agree and be unique. Direct participant sets are not complete proof-reuse keys.

Other recoveries repair fixtures and oracles: explicit writable stack premises,
exact complete negative diagnostics, ordinary-demand renewal after deliberate
edits, primitive string-comparison execution, and allocation lineage back to the
original conversion span. These do not count as new native language features.
Two `StringEncodingCases` still assume pre-lowering read/copy nodes; the record
payload range gap and `NativeDefault.zeroed` declaration distinction have separate
unapplied proposals. The complete Clef receipt, source fingerprints and tested
binary closure are under `green-188/full-clef-run2` in the external archive above.
Composer passes **366/366** against that same source closure. Independent receipt
review found identical test identities and compiler/PSG binary hashes across the
Clef and Composer runs. Seven of the 34 further recoveries use unchanged fixture
paths; 27 also include fixture or oracle updates. That attribution does not isolate
which changes caused each recovery, and it must not be presented as 34 compiler
defects fixed. This is not a fresh native sample census or a compilation-performance
measurement.

The checkpoint audit also checks whether repaired test oracles still discriminate.
Finite/loop/lazy refusal cases retain their original absence-of-proof assertions
and now require complete located diagnostics. Some of those programs are bounded
but lack a currently supported certificate: their expected refusal records a
compiler capability limit, not a language prohibition to preserve indefinitely.
The string-match oracle executes
the generated primitive traversal against independently stated result and guard
order; structural recipe validation is supporting evidence, not that result's
oracle. Two supplementary invocations of the unchanged compiled theory pass for
late ASCII (`same`/`samy`) and UTF-8 (`é`/`ê`) byte mismatches, with result 30 and
guard trace `[2; 3]`. These are additional observations, not new suite identities
or native execution. The external `green-188/fixture-integrity-audit` retains the
audit, script and output. Lattice's separate client suite passes **43/43**; the
Bozzetto and Atelier checkpoint changes are documentation only. The source push
does not promote a new compiler distribution to the running provider.

## Immutable record payloads and guarded encoding fixtures — September 30

The next complete Clef run reports **1,997 passed / 2,126 total, 129 failed**.
All 2,109 preceding identities remain, all 17 new controls pass, and no failing
identity was added. Three further recoveries bring the total to **59 of the
original 188**. The remaining 129 still require repair.

One recovery is a compiler change: Baker's aggregate range reader now follows
immutable record fields into tuple/union payload paths, using the exact nominal
declaration, instantiated field type, construction and actual supplied values.
The original record-match test is byte-identical to the preceding baseline and
now reaches its unchanged result and guard-order oracle. Alex, publication and
the target backend acquire no new inference responsibilities.

The 17 controls cover direct, aliased, copied and returned records, actual-call
alternatives, changed values at stable node IDs, wrong union tags, damaged
incidence and missing immutability authority. Mutable stores, opaque inputs and
field addresses cannot inherit an initializer's finite bound. The semantic red
run was **32/47**; the same identities pass **47/47** after the repair. The reader
conservatively scans current reachable writes/addresses; this is not a complete
dependency certificate for selective proof reuse or a scaling claim.

The other two recoveries correct encoding fixtures. They trace the original
source span through the exact current memory guard to the actual read/write,
and distinguish zero-initialized allocation from copy construction. Original
byte-range, encoding, source-identity and independent-snapshot assertions remain.
Later-write support names the actual guarded writer; its retained guard relation
connects it back to the original source occurrence. These are two repaired test
observations, not two additional compiler features. The combined focused cohort
passes **84/84**.

Independent review verifies the full test identities, unchanged record-match
oracle, eight repositories' source captures and retained tested binary closure.
The initial invalid test-harness build and interrupted full run supply no semantic
acceptance evidence. Receipts remain external under `green-188/record-match-range`,
`green-188/string-encoding-guarded-sites` and `green-188/full-clef-run4`, alongside
`full-clef-run4-audit`. Composer passes **366/366** against this exact source
closure, with byte-identical tested compiler/PSG assemblies; its independently
reviewed receipts are `green-188/full-composer-run2` and `full-composer-run2-audit`.
There is no new native census or provider promotion.

The continuation below addresses captured-string origin and byte extent through
environment materialization, separately from physical borrow authority. Missing
target capabilities in declaration fixtures remain a different failure. Ordinary
integer `NativeDefault.zeroed` range support also remains deferred until Baker
retains declaration intent even when native descriptors are invalid; absence of
a successful ABI mapping cannot establish that a placeholder is executable code.

## Immutable captured-string origins — September 30

Baker's shared `CapturedStrings` ingredient now carries immutable string origins
through an `EnvironmentRead`. It checks the actual environment formal, containing
implementation, capture mode, initializer and complete supplied inputs. It keeps
the read occurrence as the runtime descriptor identity: shared closure code does
not identify an invocation's environment. Original source reads require exact
provenance; generated forwarding reads require exact constructor or sequence
formation incidence. PSG schema **10** carries the additional origin/snapshot
vocabulary for passive consumers.

All **15 new controls pass**. They check `é` as two bytes, unequal factory-input
lengths, empty strings, distinct caller destinations, unknown alternatives and
mutations with old derived rows retained. Relation-only changes invalidate
publication even when the node map is unchanged. The empty-string case verifies
length-only comparison and withdraws that shortcut after a same-ID change to
nonempty text. Logical byte extents, backing storage and residence remain separate
contracts; existing pool-byte and backing-declaration refusal tests stay intact.

Two source rewrites require explicit proof transfer. The comparison recipe
rederives zero-extent support after materialization; the factory-result owner
rederives it after inserting caller storage. Both require complete current
evidence; factory transfer also requires a previously valid proof and unchanged
construction. Removing prior evidence while leaving the current string empty
must still prevent transfer. No semantic repair moves into publication or Alex.

The first full run measured **2,017/2,141**, with 124 failures: six recoveries and
one added failure in an older test expecting an unresolved captured-string
lifetime. Its unchanged source declares immutable program backing and now has
validated caller storage. The corrected oracle keeps its identity and source,
checks actual pooled bytes and residence, then removes the pool, corrupts its
bytes or deletes its declaration. Each mutation retains the logical origin but
retracts physical residence and refuses boundary/witness preparation. No compiler
admission rule changed. The focused numeric/capture cohort passes **52/52**.

This distinction matters for design-time feedback: a value fact can remain true
while a changed premise invalidates permission to retain or read its storage.
Current validation conservatively rechecks the complete source observations,
including absent alternatives and conflicting relations. Direct participants
alone are not a sufficient key for selective proof reuse.

The final frozen Clef run reports **2,018/2,141 passed, 123 failed**. All 2,126
preceding identities remain, all 15 new controls pass, and no failing identity
was added. Six unchanged environment tests recover, bringing total recoveries to
**65 of the original 188**. The focused environment group still has four
`formations`/update range failures in setup, one stale ordinary-demand mutation,
and one storage test expecting two pending entries but observing zero. Their
later assertions remain unreached. Intermediate compilation failures supply no
semantic acceptance evidence; the first full failure and corrected rerun remain
separate receipts.

Downstream full suites pass **PSG 91/91, Alex 227/227 and Composer 366/366**,
preserving every preceding identity. Eight repositories' source captures stay
fixed across validation; the tested compiler/PSG assemblies match between Clef
and Composer, and the PSG assembly matches the separate PSG/Alex runs. Composer's
Alex assembly also matches the independently tested Alex closure. Canonical
mapper and integrity generation reproduce the checked-in source exactly.
The source anchor is Clef `fcdb5e9aed7a64e725c30a537d2ba11bcf8c3329`,
PSG `ec87be20c0e09405ce7718197fed62aa7f3904c9`, and unchanged Alex
`9d53b9e22ec13433097cc2631ff1f62169290adc`.
Receipts and independent audits remain external under
`green-188/captured-string-next-boundary/tranche`, with final runs in
`full-clef2`, `full-psg-alex` and `full-composer`. This checkpoint makes no new
native-census, provider-promotion, performance or selective-proof-reuse claim.

LAN-assisted triage identified explicit test-platform authority in
`ProgramLifetimeCases` as the next repair; the following continuation measures it.
The borrowed-view `NativeDefault.zeroed` range/declaration distinction remains
separate work.

## Program storage declaration admission — September 30

All **16 original program-lifetime cases now pass**, with their test bodies and
assertions unchanged. The fixture now declares CPU widths and representations
alongside its existing memory spaces. Its preceding FPGA context supplied neither
the carriers needed by its string comparison nor a clock/calibration contract.
Host dimensions and representations remain empty: source declarations supply the
authority. This correction does not establish FPGA or native-image support.

The fixture-only run recovered seven cases. The other nine exposed preparation
running before declaration validity was checked: invalid source authority caused
downstream witness failures alongside the original declaration error. Baker's
existing source-admission boundary now checks current selected-platform findings
and effective static-storage errors before admitting factory preparation and
witness publication. The final declaration check and diagnostic lists remain
unchanged, including checks on later generated carrier sites. No error is filtered
and no semantic repair moves into publication or Alex.

The focused run passes **25/25**: the original 16, seven new controls and two
existing target-free checks. Controls cover valid witness/revision publication,
exact declaration and capacity refusals, missing byte representation, missing FPGA
timing inputs at the temporal owner, and an unselected catalogue. The byte-removal
control follows NumericPublication's actual refusal; its first oracle incorrectly
expected a later memory-extent failure. The temporal controls invoke DepthAnalysis
directly and make no complete FPGA-admission claim. Intermediate syntax failures
and incorrect first-pass new oracles remain separate external receipts.

The full run reports **2,041/2,148 passed, 107 failed**, preserving every preceding
identity and adding no failing identity. All seven new controls pass and the
preceding six captured-string recoveries remain green. This brings recoveries to
**81 of the original 188 failing tests**, including fixture corrections; it is
not a count of 81 independent compiler defects. Downstream suites pass
**PSG 91/91, Alex 227/227 and Composer 366/366**. The initial binary-reuse audit
refused a changed PSG DLL despite unchanged source. Fresh PSG/Alex runs establish
matching tested dependencies; Clef/Composer compiler and PSG bytes, and
Composer/Alex bytes, agree exactly. Eight repository source captures remain fixed
through validation.

The source anchor is Clef `a5aade4463a38fb0c272e436afdf567a56d66ce3`, with PSG
`ec87be20c0e09405ce7718197fed62aa7f3904c9` and Alex
`9d53b9e22ec13433097cc2631ff1f62169290adc` unchanged. Receipts remain external under
`green-188/next-123/program-lifetime`, including the refused first binary audit
and successful `full-audit-current`. There is no new native census, provider
promotion or timing claim. Next work separates a missing nominal-layout fixture
contract from callable-origin and finite-activation defects in Result cases.

## Nominal-layout fixture — September 30

Clef `c8443d1f1e4b8bdf17ee00fc0944d9f7297e6290` supplies the explicit
`Offset=0; Count=1` omitted from an existing one-byte `u8` field descriptor.
BAREWire's descriptor contract requires these physical facts independently of
the representation's numeric range. All original nominal-isolation assertions
remain. New same-ID field-removal checks require the exact located malformed
descriptor finding and withdraw physical fields while retaining nominal identity;
the untouched graph still yields its original physical row.

The focused nominal group passes **12/12**, preserving all test identities and
recovering precisely one old failure. This changes only a test fixture and its
controls; no compiler, BAREWire, PSG or Alex rule changed. Receipts and independent
audit remain under `green-188/next-123/nominal-layout`. The full/native suites were
not rerun for this fixture-only correction.

## Final callable branch authority — September 30

Baker now records the callable selected by an exact typed Result guard and its
complete current constructor origins. Refinement runs after the earlier semantic
owners; default origin analysis stays conservative. Earlier range, string or
lifetime passes must not narrow a branch then retire its guard without retaining
those premises. Publication copies the final authority; Alex does not infer it.

PSG schema **11** carries ordered participant occurrences with explicit node,
role, ordinal and group. An existing generated-contract guard caught the initial
untyped participant set. The repair preserves selected-arm multiplicity and
constructor/payload association; the guard's allowlist remains unchanged.
Canonical mapper and integrity generation reproduce the corrected source.

The scope is explicitly `WholeRevision`. Direct participants are navigation,
not a complete key for transitive inputs, absent alternatives or selective proof
reuse. A new opaque origin outside those participants invalidates the authority.
Observed branches therefore retain one Common region. Required proofs still
receive complete fresh dispatch; cvc5 does not certify the DU-origin census or
supply missing callable semantics.

The corrected focused cohort passes **56/56**. Full Clef reports
**2,063/2,169 passed, 106 failed**: all 21 new Clef controls pass, every old identity
remains and no failing identity is added. The sole recovery from the latest
2,148-test baseline is the documented nominal-layout fixture. All eight original
ResultElimination failures remain. Fresh downstream results are **PSG 103/103,
Alex 227/227, Composer 366/367**. Eight repository source snapshots remain fixed
during validation; shared compiler, PSG and Alex assembly bytes match across
their tested closures. The new Composer failure remains in the suite's totals
and failing exit status; every preceding Composer case passes.

The new native case passes source checking, publication, fresh source-proof
dispatches and WholeRevision/Common checks for both variants. Its initial build
refuses `DUEliminate` occurrence 218 at TypeMapping: callable classification and a
selected implementation do not supply the missing code/environment carrier and
payload/conditional transport. Execution, edited output, object reuse, run
revocation and foreign-receipt assertions remain unreached. This is a concrete
source-owned transport boundary, not native recovery.

Source anchors are Clef `8aa114506144ef2230174c4eec28d4fbdc7e96dd`, PSG
`b187ae5ad3a2d636f5860ecdbe20b833f368ff9d`, and unchanged Alex
`9d53b9e22ec13433097cc2631ff1f62169290adc`. Exact receipts remain outside the
repository under `green-188/next-123/callable-tag-origin`: `full-clef-r2`,
`full-psg-alex-r2`, and `full-composer`, alongside the rejected pre-repair cohort.
No new native census, provider promotion, selective proof reuse or complete F/C
acceptance is claimed.

## Provider promotion and Lazy artifact boundary — October 1

Composer `7b6454d6cb75a9bec9f33e2c0623228161fcf951` was rebuilt with the
Clef/PSG/Alex source anchors above. The complete eight-repository source vector
remained unchanged through validation. The new Composer SHA-256 is
`995047939b5f228436e7b9a96409510eb661e8743c5225a369e951899b23f491`.
Its complete compiler manifest SHA-256 is
`f3e93076c4a8b5bd3fb1df546cc1453b3bdb89bd43784d19f1dbb64e41dcf34b`.
The checkpoint suites above tested these source bytes before their commits;
the new compiler, CCS and PSG binaries differ after rebuilding from those
commits. The following gates exercised the new closure itself.

The unchanged six-sample runner compiled and executed **01, 04a, 04d and 04e**
with their exact output oracles. **14a and 14b refused artifact admission**;
neither executed. No sample was skipped or timed out. Bozzetto's rebuilt worker
then passed its entire Composer provider tier: **29 registered, 29 run, 29
passed, zero failed/errored/ignored; Trusted**. This is the provider tier, not
another execution of Bozzetto's default suite.

The immutable worker was promoted after successful old-worker retirement and a
coordinated daemon restart. A fresh owned MCP session repeated cold, unchanged
and edited builds: compiled/reused objects were **3/0 → 1/2 → 2/1**. Human HTTP
reservation caused MCP execution to return `not_accepted` while source hashes
were still unchanged, before the single edit. The stable callable retained its
object and bitcode paths and hashes with zero witness visits; output changed
from `stable/before` to `stable/after`, exit 0. All three generations received
fresh **43 source + 43 MLIR** solver checks with distinct compilation invocation
identities, plus current artifact/Rocq evidence. This is object reuse, not proof
receipt reuse or a timing benchmark. Owned cleanup completed successfully.

The Lazy refusal is precise but its initial message is not a layout census:
`EnvironmentArtifacts.prepare` requires exactly one ordinary scalar environment
layout, so zero layouts also trigger it. Fresh typed source/publication readback
confirmed **zero ordinary environment layouts in both samples**, alongside
**8/2 Lazy layouts and contracts**, **17/5 memoization relations** and **9/3
residence relations** for 14a/14b. Each also has one program `BindingSlot`;
these are not ordinary environment allocations. This inventory does not add
solver or native acceptance. `ArtifactProof.prepare` additionally
excludes nonempty Lazy storage. Extending a scalar observer to more layouts would
not establish the demand/cache protocol, captured-cell or view lifetimes, or
native correspondence for Lazy storage. The current 14a receipts contain **287**
successful source and MLIR checks per stage; 14b contains **100** per stage.
These cover the current emitted obligations and do not establish native Lazy
acceptance. Lazy-specific artifact evidence remains a separate next boundary
from the callable-Result transport failure; neither is repaired by this promotion.
The governing [Lazy representation specification](https://forge.spkez.dev/FidelityFramework/clef-lang-spec/src/commit/746ef16232164a5ad2620a535b9fb521705f4226/spec/lazy-representation.md)
requires exact formation/instance identity, computed/value/capture field order,
covering storage lifetime, and the single-forcer memoization protocol (§§7, 9,
11–12). The next artifact observer must check those published facts against
actual native accesses and control flow. Shared thunk code cannot identify a
unique cache; an alias must retain its instance, while independent formations
remain distinct. Captured-cell and cached-view lifetimes need their own evidence.

Raw manifests, requests, responses, proof queries, retained objects and source
inventories remain outside the repositories under
`~/.local/state/bozzetto/checkpoints/2026-10-01-compiler-promotion/`.
The main receipts are `deployment.json`, `native/`, `provider-trust.jsonl`,
`activation/` and `live-replay/summary.json`; replay, verification and lease-release
exits are zero. See also the
[Bozzetto auditor assessment](https://forge.spkez.dev/FidelityFramework/Bozzetto/src/branch/main/docs/Bozzetto_Incremental_Workflow_Auditor_Assessment_2026-09-30.md).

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

## Closed Lazy thunk ingress and authority retraction — October 1

Source anchor: Clef `ed6346a`; PSG `b187ae5` (schema 11) and Alex `9d53b9e`
are unchanged. Composer's accompanying commit adds the integration case and this
record; it does not promote the installed compiler distribution.

The next Lazy artifact fixture keeps observable effects inside two distinct
Boolean thunks. It forces an alias and repeats both instances; the required
output remains `left-cold`, `left-first`, `right-cold`, `right-first`,
`left-cached`, `right-cached`, each on its own line. Before the repair, Baker
refused the Console writes because their string formals had no closed caller
ingress. `CallableIngress` recognized ordinary closure formation but lacked the
source association between a Lazy value and its thunk. This is a caller-authority
repair; the byte encoding and original output oracle are unchanged.

Baker now validates the existing formation and force relations before consuming
that association. The bounded path follows local immutable descriptor aliases
to their exact force operands and rejects extra thunk invocations, unknown
descriptor consumers and unsupported transport. The force inventory preserves
the real guard, instance operand, cached read, invocation, result store and
computed-bit publication. Source ingress does not force downstream codata.
Captured/factory descriptor transport, complete storage lifetime and native
memoization correspondence remain separate work.

The declared proof scope is **WholeCurrentGraph**. Complete consumer and relation
inventories include negative dependencies; named participant IDs alone do not
authorize selective reuse. Consumed force identities reach string-origin
participants, activating the existing exact source-node, ordered relation and
declaration-root snapshots. A relation-only edit must retract the old boundary
authority before another witness. `LazyResultCall` is included in that snapshot.
Array extents explicitly refuse this newly closed ingress path until their own
proof domain retains equivalent relation freshness. Ordinary array-call extents
remain admitted; no default extent or numeric width is substituted.

The full Clef gate passes **2,087/2,191**, with **104 failures**, compared with
**2,063/2,169 and 106 failures** at `8aa1145`. Exact test-ID/name inventories
match the preceding suite plus 22 additions; no failed identity was added.
All eight repository source vectors and the test binaries remained unchanged
during this run. The focused gate passes **36/36**, including **22 new controls**: ten ingress
cases, eight write-origin/freshness cases and four stale-demand cases. Each
mutation first establishes the undamaged contract. The extra-call and descriptor
escape cases preserve startup and otherwise valid memoization, while the write
cases preserve the exact node map and change only a relation. The descriptor
escape control first failed against the initial candidate and then passed after
the complete descriptor-use census was added. Early host-test compilation
errors are retained separately and are not counted as semantic red tests.

Two existing failures recovered in the focused comparison. An optional program
instance query now returns unavailable when its ordinary-demand prerequisite is
stale, preserving the owning diagnostic and refusing before codata evaluation.
The opaque foreign-marker fixture now declares the required physical field
`Offset` and `Count`; its original non-record oracle is retained and independently
removing either declaration still produces the exact located malformed-field
finding. This second recovery is fixture completion, not new layout inference.

The unchanged Console fixture now passes real-platform source checking, PSG
publication, Alex witnessing and **59 source + 59 MLIR solver checks**, all
`unsat`, with matching invocation identity and empty solver stderr. The candidate
emits LLVM IR, then refuses native publication with
`Unsupported artifact family: lazy, sequence or program allocation`. No
executable is produced and no output oracle is claimed as executed. A new
Composer integration test retains the source/proof stages, two distinct stack
instances with equal physical schemas, alias identity and four exact force
protocols. Native Lazy artifact correspondence is the next boundary.

The full Composer gate passes **367/368**, compared with **366/367** at
`0be797c`. Its exact test-ID/name inventory is the preceding suite plus this
one integration case, with the same sole failed identity:
`Result branch authority rebuilds its whole scope and rejects another revisions proof receipt`.
That test refuses value occurrence 218 because the callable Result payload lacks
its source-published code and environment components. It needs source-owned
payload transport, not a fallback pointer representation in Alex. Repository
source vectors and test binaries were unchanged throughout the full gate.

Raw source inventories, red/green receipts, worker proposals and reviews remain
outside the repositories under `~/.codex/work/clef-2026-10-01-lazy-artifacts/`
and `~/.codex/work/clef-2026-10-01-source-106/`. The governing Lazy clauses are
the pinned specification linked above (§§7.3, 9, 11–12). Hybrid retrieval and
the current repository index informed the work; worker suggestions were checked
against source and discriminating tests. The installed Bozzetto compiler remains
the previously validated immutable distribution.

## Finite local cells and current proof authority — October 1

Source anchor: Clef `bba4025`; PSG `b187ae5` (schema 11) and Alex `9d53b9e`
remain unchanged. Composer's accompanying commit records the paired-proof test
and the current versus required invalidation lifecycle.

This continuation extends Baker's finite-cell recurrence contract to ordinary
local integer cells. The declaration must have one structural placement, execute
a finite positive number of times, and precede every use in its enclosing
sequence. The proof counts actual writer activations, including repeated calls
and repeated occurrences of the same store. Captures, exposed addresses,
unproved initialization and uses before initialization remain refused. The
enclosure chooses no default width and establishes neither general loop
termination nor arbitrary captured-cell lifetime.

Numeric settlement now retains the exact finite recurrence obligations and
typed, ordered source relations, including duplicate rows and dependencies on
the absence of extra uses. Publication compares the retained facts with the
current graph. Before Baker renews a numeric domain, it rechecks current logical
ranges and the complete recurrence/constraint inventory. Copying held ranges
and taking a new snapshot cannot authorize an altered certificate. This extra
snapshot covers the whole current source graph when finite-cell evidence is
present; it does not implement selective proof caching.

An additional adversarial check deleted every finite-cell certificate and range
row while retaining the held ranges. Direct publication refused, but the first
numeric renewal initially forgot why those ranges needed review. The owner now
retains a typed pending-review requirement before retiring its old domain.
Both the first and second renewal must refuse until the owning recurrence
recipe restores current evidence; the test also checks successful admission
after that restoration. This closes a renewal defect, not just a diagnostic
path. The [invalidation lifecycle](Incremental_Project_Sessions.md#stale-evidence-and-re-analysis)
distinguishes these guards from the general owner-directed scheduler still to
be implemented.

Lazy ingress also checks every use of the extracted environment and its five
force-protocol operands. A valid descriptor inventory and force spine cannot
hide an additional consumer of the environment projection or a new reference
to its binding. Both escape controls first exposed improper admission before
the guard was added. This adds no `obj` transport or fallback representation.

One existing storage test had conflated stale evidence with a fresh capacity
calculation. Its original two 40-byte allocations really did exceed its 56-byte
mutant capacity; insufficient capacity was not the mistaken assumption.
Instead, the edit invalidated each retained allocation proof before aggregation,
leaving zero accepted entries and the same two unresolved allocation identities.
The corrected test retains that refusal and separately compiles fresh source:
two current 40-byte allocations each fit within 79 bytes but their aggregate
does not; an 80-byte payload reservation succeeds. It asserts both located
`CCS8403` capacity findings and their allocation identities. Exact source payload
fit does not assert that a linked section including padding fits. This recovery
is an oracle correction; the storage reservation implementation is unchanged.

The final full Clef gate passes **2,110/2,209**, with **99 failures**, compared
with **2,087/2,191 and 104 failures** at `ed6346a`. All preceding test identities
remain and all **18 additions** pass; no failing identity is added. Four
unchanged environment-factory tests recover through the local-cell repair:
distinct captured callback storage, ordinary argument demand frontiers, opaque
extra-use retraction and mixed known/opaque destination refusal. The fifth
recovery is the storage oracle described above. The focused final gate passes
**58/58**. Earlier host-test compilation errors are preserved separately and
are not semantic red-test evidence.

A new Composer integration check passes actual local-cell source through PSG
publication, complete source cvc5 dispatch, Alex witnessing and complete MLIR
cvc5 dispatch. It requires the original two-step recurrence and every ordered
proof outcome, all `unsat`, with matching invocation identity. A genuine
equal-query receipt from another revision must be rejected, while the original
receipt still validates. No native local-cell artifact or execution is claimed.
The full Composer gate passes **368/369**, retaining all 368 preceding identities
and adding this one passing integration case. The sole failure remains
`Result branch authority rebuilds its whole scope and rejects another revisions proof receipt`:
callable Result occurrence 218 lacks its source-published code/environment
transport. Source inventories and executable inputs stayed fixed throughout
this gate. The failure still requires Baker-owned payload and storage authority.

Raw evidence remains outside the repositories under
`~/.codex/work/clef-2026-10-01-source-106/local-cells/`. The final Clef gate's eight
repository source inventories and executable inputs stayed fixed. A test writes
`unused/05_psg2.json` beneath its output directory; that generated diagnostic
artifact is recorded separately from executable inputs. The earlier broad
directory comparison and its exact one-file difference are retained.
PSG schema 11 and Alex source are unchanged; their preceding **103/103** and
**227/227** results were not rerun. The installed compiler remains pinned.

`NativeDefault.zeroed` is a custom intrinsic whose established declaration
placeholder uses require owning elaboration. Its ordinary-value semantics remain
deferred: no general zero construction, F#/.NET default-value semantics or `obj`
widening is introduced by this continuation.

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
