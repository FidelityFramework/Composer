# CCS workspace adoption — October 1, 2026

This checkpoint records source integration, with consumer validation still in
progress. It does not identify a promoted Bozzetto worker or a new performance
result.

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

## Pinned input and evidence

Both packages are pinned to `0.1.0-preview.5`, implementation commit
`87c77d91ab24c8e4d065e4e726f8c06abc3180c4`. The vendored archives and full SHA-256
values are recorded in [SHA256SUMS](../../vendor/Fidelity.FSharp.Incremental/SHA256SUMS):

| Package | Archive SHA-256 |
| --- | --- |
| Fidelity.FSharp.Incremental | `7f27688e98c2cee965b6ebf5f20073fb9d17b3f9d89e12511daf5e5a4eca3a88` |
| Fidelity.FSharp.Incremental.Hosting | `fb63ca9b638dde967958c032cce13e685dd78baf6b1e67766a764b00afa8e5e3` |

The independent [preview.5 observation assessment](https://forge.spkez.dev/FidelityFramework/Fidelity.FSharp.Incremental/src/commit/deabc97/docs/Consumer_Observation_Auditor_Assessment_2026-10-01.md)
accepts this library revision for integration: 102/102 tests and three additional
observation controls passed. The compiler and provider checks below test their
own use of that contract.

The original retirement regression ran before the lifetime fix: **0 passed,
1 failed**, expecting directory acquisition to throw `IOException` while the
old build callback remained held. It instead acquired ownership. The retained
receipt is `incremental-adoption-2026-10-01/validation/close-red.trx` in the external
evidence workspace. The updated Composer build passed. The focused consumer run
executed **21** tests: **20 passed, one failed, zero skipped**
(`composer-focused-r2.log` / `composer-focused-r2.trx`). The failure is the
existing `Result branch authority rebuilds its whole scope and rejects another
revisions proof receipt` case: its initial native build lacks source-published
callable code/environment components for occurrence 218. Its later branch-edit
and cross-revision receipt assertions therefore remain unexercised.

The new tests for directory ownership, separate output drains, held cancellation
callbacks, joined source/native failures, exact metadata reads and both
reservation/actual-launch orderings passed. Full Composer regression comparison,
editor and native provider results are still being completed. Initial build
attempts required F# task-overload/type annotations; those compiler diagnostics
are separate from the executed behavioral results above.

## Scope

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
