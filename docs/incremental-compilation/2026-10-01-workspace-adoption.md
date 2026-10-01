# CCS workspace adoption — October 1, 2026

The repaired Composer run completed with **380 passing tests and one failing
test out of 381**, including the concurrent-reservation regression. That run
preceded the preview.6 package update; final gates for the new package closure
are pending. This checkpoint does not identify a promoted Bozzetto worker or a
new performance result.

## Ownership and inputs

CCS now owns `CheckExecution`, the process-wide gate for checker counters,
mutable type state and phase configuration. `ProjectWorkspace<'View>` schedules
whole-project checks through Fidelity.FSharp.Incremental. Consumers of one
workspace revision share its captured inputs and check; cancelling one observer
does not cancel another consumer's demand. A projector freezes graph-dependent
results while the CCS gate is held. Configuration is restored on return or
failure. This replaces independent host locks that could not serialize direct
CCS, CLI and editor calls against one another.

Composer's [ProjectSession](../../src/Core/CompilationOrchestrator.fs) uses retained
reservation and demand handles. `ReserveAsync` withdraws native run authority
immediately and waits for the CCS reservation acknowledgement before returning
the ticket. `Reserve` is its synchronous compatibility form. An editor must
receive that acknowledgement before writing project inputs. Releasing a demand
withdraws that consumer; it is not a claim that synchronous checking has stopped.

Auditor finding C1 exposed a split between native reservation and CCS admission.
A controlled test held caller A between them, allowed B to acknowledge, then
released A. B's native ticket was current but its CCS revision was obsolete:
its build failed with `Project checking refused: InvalidRevision`. The repair
orders both immediate admissions under one boundary shared with close, while
notification and acknowledgement waits stay outside it. The unchanged test
passed in the 381-test run: B builds and runs, while A remains refused.

The checker records the exact manifest, dependency, platform and source texts
consumed by its read-through capture in `ProjectCheckResult.InputFiles`. The
selected platform target comes from that same capture. Composer's
[ProjectInputs](../../src/Core/ProjectInputs.fs) compares actual reads, source
order and options against its pre-check input receipt, then revalidates disk
inputs at the existing acceptance and execution boundaries. It does not reread
a platform manifest to decide what the completed check meant. These checks
detect observed changes; they do not create a filesystem transaction.

## Physical lifetime and launch

[IncrementalBuild.Session](../../src/Core/IncrementalBuild.fs) records admitted
operation ownership before dispatch. Closing synchronously revokes current run
authority, then joins work and cancellation callbacks outside the publication
gate before releasing the session directory lease. Repeated `CloseAsync` calls
observe one task, including any original persistence failure. `IDisposable`
waits for that task outside the gate.

Cancelling an owned native run kills the process and then joins actual exit and
both output readers without a cancelled cleanup token. Forwarding cancellation
registrations are themselves joined, including a caller-triggered callback that
outlives the operation body. Current-input validation and actual `Process.Start`
remain under the reservation gate: deferred invocation is not launch authority.
Editor replacement, shutdown and disposal also join the CCS workspace outside
the server gate.

That checker join did not cover editor cvc5 jobs. Finding C4 prompted a shared
[process owner](../../src/Shared/ProcessLifetime.fs) for native runs and the
source, MLIR and linked-artifact proof-tool runners. Deadline cancellation kills
the child and then joins actual exit plus the exact uncancelled stdout, stderr
and optional stdin tasks. Lattice retains proof-task ownership across cache
invalidation, seals admission on shutdown and joins solver work outside its
server gate. A timeout requests termination; it is not evidence of completed
cleanup. The revised integration still needs its final gates.

## Pinned input and evidence

Both packages are pinned to `0.1.0-preview.6`, implementation commit
`3b86e2dac96ad55cb965341bfc04395061d09c46`. The vendored archives and full SHA-256
values are recorded in [SHA256SUMS](../../vendor/Fidelity.FSharp.Incremental/SHA256SUMS):

| Package | Archive SHA-256 |
| --- | --- |
| Fidelity.FSharp.Incremental | `cc017440e0fadd177b3ba8cc2ab0f809aa754728b52f45310d998271af9562f9` |
| Fidelity.FSharp.Incremental.Hosting | `1afaa709250d578b14bea8fa15a59ed8a227f86f003e3653017106db775522e5` |

The independent [preview.5 observation assessment](https://forge.spkez.dev/FidelityFramework/Fidelity.FSharp.Incremental/src/commit/deabc97/docs/Consumer_Observation_Auditor_Assessment_2026-10-01.md)
records its exact earlier revision: 102/102 tests and three additional
observation controls passed. Integration then exposed `Async.AwaitTask` wrapping
an original retired-job fault. Preview.6 adds cold
`ClrInterop.fromUncancelledTask`, sharing the attempt-aware bridge's exact Task
completion handling without inventing a mailbox attempt. Owners run it with
ambient cancellation disabled and join Tasks that include cleanup. The library
passed **108/108 tests**, including six new bridge controls. That library result
does not substitute for consumer validation against these new package hashes.

The original retirement regression ran before the lifetime fix: **0 passed,
1 failed**, expecting directory acquisition to throw `IOException` while the
old build callback remained held. It instead acquired ownership. The retained
receipt is `incremental-adoption-2026-10-01/validation/close-red.trx` in the external
evidence workspace. The first full run retained **all 369 prior test identities**
and added **nine tests**, all passing; there were no removed identities or added
failures (`composer-full.trx`). Its one failure is the existing
`Result branch authority rebuilds its whole scope and rejects another
revisions proof receipt` case: its initial native build lacks source-published
callable code/environment components for occurrence 218. Its later branch-edit
and cross-revision receipt assertions therefore remain unexercised.

The new tests for directory ownership, separate output drains, held cancellation
callbacks, joined source/native failures, exact metadata reads and both
reservation/actual-launch orderings passed in that first cohort. It predates the
C1 and C4 repair cohort and cannot validate those later changes. The controlled
C1 red run is retained as `reservation-red.trx`; the subsequent repaired full
run passed 380/381 with the same Result failure, before preview.6 was packaged.
Final Composer, editor/RPC and native provider results for the aligned package
closure remain pending. Initial build attempts required F#
task-overload/type annotations; those compiler diagnostics are separate from
executed behavioral results. An unchanged failure set establishes absence of
added test regressions, not acceptance of the remaining failure or full coverage.

On preview.6, the editor's focused proof-dispatch run passed its solver verdict
controls and four lifetime cases. The default editor harness then passed 18
groups before `closureEnvironmentChecks` failed its clean-source assertion:
`CCS8011` reports unobservable ranges for `total` at line 9, characters 16–21,
and the addition result at line 10, characters 36–49. Projection assertions and
later groups were not reached. There is no baseline comparison for this harness,
so this result cannot be classified as a preserved failure or a new regression.

That closure failure now has a source repair in Baker. Its exact source fixture
first reproduced CCS8011 (one failing test). The mapped iterator had lost its
finite successful-pull evidence. Baker now retains the acyclic inner certificate
and a bounded product of outer control occurrence and remaining inner pulls,
including all branches and resumptions. Product labels are proof states, not
new source or SSA identities. More than 4,096 reachable states remains unresolved;
this bound establishes neither callback termination nor arbitrary nested-sequence
coverage. `Fidelity.PSG` schema 12 carries the typed correspondence.

The first focused compiler run passed 42/42; the strengthened mapped cohort then
passed 15/15, including explicit eager formation before a captured-state write,
target-specific publication and state-cap refusal. The full editor now passes
22 groups, including closure, lazy-capture and sequence edit/repair checks. It
next stops in `callEffectRangeChecks` with CCS8403: ordinary-binding demand cannot
assign a unique linear activation scope to the two branch-local state reads.
This is under source-contract investigation, not an accepted baseline failure.

Separate adversarial publication checks exposed stale finite-sequence authority:
all seven fail on the unrepaired implementation, including repeated numeric
renewal after deletion of the complete retained sequence proof inventory.
Relationship-only mutations preserve the node map. Each test first establishes
that the original represented graph is accepted. The initial deletion-test
diagnostic-text assertion was corrected to test refusal itself, allowing renewal
to execute and expose the defect. The repair now passes the **52/52** combined
finite-sequence/loop cohort, including an eighth freshness control for a changed
protected continuation proof body. Baker alone records the checked handoff;
numeric renewal retains refusal when the complete source census or protected
proof bodies change. Full regression comparison and final native closure
validation remain pending at this anchor point.
Receipts are `mapped-first.trx`, `sequence-freshness-red-r2.trx`,
`editor-default-mapped.log` and `psg-schema12.trx` in the external validation
workspace; PSG's schema/integrity suite passed 103/103.
The repaired combined receipt is `sequence-freshness-checkpoint.trx`.

The next complete editor run, `editor-checkpoint.log`, passes **23 groups**,
including the corrected lexical-observation fixture and its pre-call `[1, 9]`
control. It stops in `programLifetimeChecks` with CCS8403 from BoundaryEmission:
the `string.Bytes` borrows lack complete write-use/comparison lifetime evidence,
and the local string comparison lacks admitted memory-access/bounds proofs.
Later editor groups are unexecuted. This is an open source-contract failure;
neither these 23 passes nor the focused compiler cohort establishes complete
editor acceptance. Source anchor inputs are Clef `6a5c836`, PSG `e2effe3` and
Incremental implementation `3b86e2d` (preview.6). Bozzetto's provider repair
checkpoint is `fd10e283`; its 40/40 native receipt precedes these Baker changes.

## Scope

The call-effect editor fixture now requests its intended lexical observations
explicitly: `eager state` before and after the call, and an eager saved predicate
before the write. An ordinary `let wasSmall = state < 10` is first demanded
after that write and cannot represent the earlier observation. The pre-call
hover must remain `[1, 9]` while post-call and post-predicate hovers widen from
`[1, 300]` to `[1, 700]` after the edit. All existing clean-diagnostic,
revision, retained-snapshot and unchanged-disk assertions remain. This corrected
fixture has not yet been rerun.

The exact original source is retained separately as a staged failing regression
in the external validation workspace's `branch-local-demand` directory.
`BindingDemand` currently discovers linear lambda sequences without descending
into conditional arms; the two legal branch-local lazy aliases therefore lack
recognized activation scopes and produce CCS8403. Their required support remains
an open Baker contract defect, not an accepted limitation or a repaired result
of adding eager markers elsewhere. A repair needs branch activation, outer-cell
dominance, demand and sharing evidence; flattening branch statements into the
enclosing sequence would change source semantics. The editor log records the
original failure; the separately staged compiler-test wrapper is not yet run.

Each new revision still receives fresh whole-project source checking and full
source/cvc5, MLIR and artifact checks. Existing Baker-published eligible regions
can retain Alex witnesses and native objects; the scheduling library does not
grant semantic, proof or executable acceptance. Selective Baker scheduling and
proof caching are not implemented by this adoption.

Editor and provider sessions remain separate workspace instances and may run in
different processes. The CCS gate serializes one process; it is not unified
cross-process authority. Native/provider promotion and end-to-end profiling
remain separate gates. No speedup ratio is claimed without measurements of this
exact closure and workflow.
