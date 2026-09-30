# Composer lease-release response — September 30, 2026

This implements the bounded cleanup change requested in the
[Bozzetto handoff](Bozzetto_Lease_Release_Handoff_2026-09-30.md).
The patch changes `src/Core/IncrementalBuild.fs` and adds regression cases in
`tests/Alex.Tests/ProjectSessionTests.fs` and `IncrementalBuildTests.fs`.
Its starting Composer revision is
`2a3d3ad4956f6eba62cda8d5a82e2e632bc544cf`; the implementation and regressions are
committed as `2688fba1206c82a9b24d2221a754eaf6d2c5bac5`.

## Disposal contract

The first disposal owns retirement under the existing session gate. It marks the
session disposed, advances the generation, and clears `Current` before attempting
to persist closed status. A `finally` attempts release of the private directory
lease even when status persistence throws. Logical retirement cannot be undone by
either failure.

Successful disposal remains idempotent. If cleanup fails, the first exception is
retained with `ExceptionDispatchInfo` and rethrown on that call and every repeated
disposal, preserving the exception instance and original stack. If status
persistence and lease release both fail, the status failure remains the first
reported failure. Repeated disposal performs no further persistence or lease
acquisition: a replacement session may already own the directory and its status
must not be overwritten by the retired session.

The existing generation checks continue to refuse reservations, current
execution, and publication from a retired session. A held backend operation can
still finish private generation files; disposal does not promise immediate tool
termination or an absence of private artifact I/O. Its result cannot become
`Current`, write `accepted.json`, or replace the new owner's `current.json`.
The project host's old-ticket check may still perform source checking before
rejecting the ticket. This patch does not alter that timing contract.

## Regression evidence

The tests replace a real session's `current.json` with a directory, producing a
deterministic `IOException` without relying on permissions. With production code
unchanged, the four new cases completed with **one pass and three expected
failures**: reopening the original directory failed in both the accepted-project
and held-build cases because the lease remained held; repeated disposal silently
returned instead of reporting the original failure. The successful-disposal
held-build control passed.

The corrected focused run covers both complete test modules, including their
existing native edit, input freshness, corruption, object reuse, and original
04a closure controls: **11/11 passed, zero skipped, exit 0, 3 minutes 1 second**.
New assertions require
the original directory to be reusable, the original error to survive repeated
disposal, a replacement's status to remain byte-identical, and a held native build
to finish without accepted publication after retirement.

Exact commands, TRX records, exits, hashes, and source diffs are retained outside
the repositories at
`/home/hhh/.codex/work/clef-2026-09-30-coverage/lease-release/`.
The source vector includes the coordinator's frozen, dirty Clef worktree; these
results are not attributed to its committed HEAD alone. No semantic checking,
solver dispatch, or proof/artifact admission rule changes in this patch. These
focused results do not establish full compiler or Bozzetto provider acceptance.

The final unfiltered Composer suite reports **333/343 passed**, with the same
ten failing test names as the baseline, no lost tests and all four new rows
passing. The accompanying Clef suite reports **1,775/1,995 passed**, with the same
220 failing names and all ten new lazy-identity rows passing. The selected native
gate compiles and executes 01, 04a, 04d and 04e successfully; 14a and 14b still
refuse compilation. There were no skipped samples or timeouts. This is complete
regression evidence for this checkpoint, not an all-green compiler acceptance.

## Bozzetto integration

**Validated distribution selection is complete.** Rebuild the worker with:

```text
-p:ComposerDistribution=/home/hhh/.codex/work/clef-2026-09-30-lazy/verify/composer-distribution
```

This is the exact private compiler snapshot used by the selected native gate,
copied and checked before and after validation. Its complete file/hash manifest is
`/home/hhh/.codex/work/clef-2026-09-30-lazy/verify/compiler.sha256`.
The manifest SHA-256 is
`2d134bda8b647c2a2c66a3d54f607513ea74bba7beb3b47d3dd65cba25680f7c`;
`Composer.dll` SHA-256 is
`f2b2cedad8f753d279bef5bc6e6d69a9319227d076c27fe9a0108f99ec5f626b`.
Verify every manifest entry from the distribution directory; a matching Composer
DLL alone does not identify the full closure.

The tested source bytes are now recorded in Composer implementation commit
`2688fba1206c82a9b24d2221a754eaf6d2c5bac5` and Clef commit
`026aa80dafbda2cdae57d280845a6fe159ec52f6`. Alex remains
`cfa74451fea4359d93299f1f00f7f1642c16da09`; Fidelity.PSG remains
`61c00190b18780bb15d49d17dd759747841854de`. Verification ran before those two
new commits against their frozen source bytes; full source manifests, diffs,
suite records, native receipts and closure checks are under
`/home/hhh/.codex/work/clef-2026-09-30-lazy/verify/final/`.
Its evidence and regression exits are both zero; its separate suite/native
failure records retain the limitations above.

Bozzetto should now rebuild against that explicit distribution and rerun its two-session worker
fault test. It must attempt cleanup for every owned session even when one throws;
repeated disposal intentionally continues to report the first failure. Composer's
private lease repair does not replace Bozzetto's provider-wide retirement,
cancellation, response identity, or supervision checks.

## Later compiler candidate — September 30

The sequence/carrier repair continuation has produced a newer validated candidate:
`/home/hhh/.codex/work/clef-2026-09-30-lazy/llvm-observer/failure-triage/repairs/newcomposer-distribution`.
It has **352/352 Composer tests passing** and preserves the same four native
controls; both Lazy samples still refuse artifact admission. Clef retains 197
failures. The [progress record](FidelityHello_Progress_Sentinel.md) describes the
scope and complete-suite comparison.

The candidate and its frozen source diffs are recorded under
`failure-triage/repairs/native-final/candidate.json`; the complete closure manifest
there is `compiler.sha256`, whose SHA-256 is
`c9e2b36d5f8dc134ef87d27acacab0c92dd947b6c930456448b0512a6ae737f1`.
The new `Composer.dll` SHA-256 is
`c95ee27caf0df11a7fd0a426232bbfddac15c1387808cc088f6b20baea843091`.
This candidate has **not been deployed**. The existing Bozzetto pin and the
earlier distribution above remain intact; any promotion still needs the provider
integration checks against this selected closure.
